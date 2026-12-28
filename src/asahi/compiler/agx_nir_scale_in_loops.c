/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A loop that steps through a texture scales each sample's position:
 *
 *    loop { sample((x + k) * s); x += step; }
 *
 * where the offset k and the scale s are the same in every pass. Scaled ahead,
 * the offset costs the loop nothing and the rest is one ffma for two
 * instructions:
 *
 *    loop { sample(x * s + k * s); x += step; }
 *
 * k * s stays in the loop here: the preamble takes it where the whole draw
 * knows it, agx_opt_loop_motion where the registers have room for it, and
 * where neither does the loop is as long as before. But several samples a pass
 * that step off the same x share its product, where k is a lane's own:
 *
 *    loop { xs = x * s; sample(xs); sample(k * s + xs); ...; x += step; }
 *
 * No register holds an offset then, and each sample but one costs one ffma.
 *
 * Where x and k nearly cancel, what is left has the rounding of k * s, not of
 * the sum: about x's own last bit, scaled. A sample's position bears that; a
 * distance or a compare may not, nor a gather, whose position is often the
 * corner between its four texels, where the last bit picks them. So only what
 * samples alone read is rewritten.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static bool
is_free_f32(const nir_alu_instr *alu, nir_op op)
{
   return alu->op == op && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 &&
          !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

static nir_loop *
innermost_loop(nir_block *block)
{
   nir_cf_node *node = block->cf_node.parent;

   while (node && node->type != nir_cf_node_loop)
      node = node->parent;

   return node ? nir_cf_node_as_loop(node) : NULL;
}

/* Whether a value the loop reads is the same in each of its passes: made before
 * it, or in it and invariant (nir_def::loop_invariant says no of the first)
 */
static bool
is_same_each_pass(nir_def *def, nir_loop *loop)
{
   nir_cf_node *node = &nir_def_block(def)->cf_node;

   while (node && node != &loop->cf_node)
      node = node->parent;

   return !node || def->loop_invariant;
}

/* An op of one use, or NULL */
static nir_alu_instr *
sole_op(nir_scalar s, nir_op op)
{
   if (!nir_scalar_is_alu(s) || !list_is_singular(&s.def->uses))
      return NULL;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   return is_free_f32(alu, op) ? alu : NULL;
}

/* Whether a sample reads it for its coordinates (nir_tex_src_backend1 once
 * agx_nir_lower_texture has run)
 */
static bool
is_coordinate(nir_src *use)
{
   nir_tex_instr *tex = nir_instr_as_tex(nir_src_use_instr(use));

   if (tex->op == nir_texop_tg4 || nir_tex_instr_is_query(tex))
      return false;

   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (use == &tex->src[i].src)
         return tex->src[i].src_type == nir_tex_src_coord ||
                tex->src[i].src_type == nir_tex_src_backend1;
   }

   return false;
}

static bool
is_exact(const nir_alu_instr *alu, nir_op op)
{
   return alu->op == op && (alu->fp_math_ctrl & nir_fp_exact) == nir_fp_exact;
}

/* The one op that reads a value, or NULL */
static nir_alu_instr *
sole_reader(nir_def *def)
{
   if (!list_is_singular(&def->uses))
      return NULL;

   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
      return NULL;

   return nir_instr_as_alu(nir_src_use_instr(use));
}

/* Whether the op makes a position in texels of the value, as agx_nir_read_texels
 * does: one ffma whose bits an integer op holds in the image's bounds
 */
static bool
is_in_texels(const nir_alu_instr *mad, const nir_def *p)
{
   if (!is_exact(mad, nir_op_ffma) || mad->src[2].src.ssa == p)
      return false;

   nir_alu_instr *bound = sole_reader((nir_def *)&mad->def);
   return bound && (bound->op == nir_op_imax || bound->op == nir_op_umin);
}

/* A position less its floor, which goes nowhere but into texels */
static bool
is_repeated(const nir_alu_instr *sub)
{
   nir_alu_instr *mad =
      is_exact(sub, nir_op_fadd) ? sole_reader((nir_def *)&sub->def) : NULL;

   return mad && is_in_texels(mad, &sub->def);
}

/* Whether the op begins a texel's place as agx_nir_read_texels makes it where a
 * sample was: the position in texels, or for a sampler that repeats the
 * position less its floor first. A program's own floor of the position may be
 * the same op by now, so each value on the way has one reader.
 */
static bool
is_texel_place(const nir_alu_instr *alu, const nir_def *p)
{
   if (is_exact(alu, nir_op_ffloor)) {
      nir_alu_instr *neg = sole_reader((nir_def *)&alu->def);
      nir_alu_instr *sub =
         neg && neg->op == nir_op_fneg ? sole_reader(&neg->def) : NULL;

      return sub && is_repeated(sub);
   }

   return is_repeated(alu) || is_in_texels(alu, p);
}

/* Whether samples alone read it, for a coordinate, or the loads of their texels
 * by address
 */
static bool
is_position(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);

         if (is_texel_place(alu, def))
            continue;

         if (!nir_op_is_vec_or_mov(alu->op) || !is_position(&alu->def))
            return false;
      } else if (instr->type != nir_instr_type_tex || !is_coordinate(use)) {
         return false;
      }
   }

   return true;
}

/* k * s, with what the whole draw knows of it in one product: the preamble's */
static nir_def *
scale_offset(nir_builder *b, nir_scalar k, nir_scalar s)
{
   nir_alu_instr *product = sole_op(k, nir_op_fmul);

   for (unsigned i = 0; product && !s.def->divergent && i < 2; ++i) {
      nir_scalar p = nir_scalar_chase_alu_src(k, i);
      nir_scalar q = nir_scalar_chase_alu_src(k, 1 - i);

      if (!q.def->divergent && p.def->divergent) {
         return nir_fmul(
            b, nir_mov_scalar(b, p),
            nir_fmul(b, nir_mov_scalar(b, q), nir_mov_scalar(b, s)));
      }
   }

   return nir_fmul(b, nir_mov_scalar(b, k), nir_mov_scalar(b, s));
}

static bool
scale(nir_builder *b, nir_alu_instr *mul, UNUSED void *data)
{
   nir_loop *loop = innermost_loop(mul->instr.block);

   if (!loop || !is_free_f32(mul, nir_op_fmul) || !is_position(&mul->def))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar res = nir_get_scalar(&mul->def, 0);
      nir_scalar s = nir_scalar_chase_alu_src(res, i);
      nir_scalar sum = nir_scalar_chase_alu_src(res, 1 - i);

      nir_alu_instr *add = sole_op(sum, nir_op_fadd);
      if (!add || !is_same_each_pass(s.def, loop))
         continue;

      for (unsigned j = 0; j < 2; ++j) {
         nir_scalar k = nir_scalar_chase_alu_src(sum, j);
         nir_scalar x = nir_scalar_chase_alu_src(sum, 1 - j);

         /* A product of x's own is in the add's ffma already */
         if (!is_same_each_pass(k.def, loop) ||
             is_same_each_pass(x.def, loop) || sole_op(x, nir_op_fmul))
            continue;

         b->cursor = nir_before_instr(&mul->instr);
         b->fp_math_ctrl = mul->fp_math_ctrl | add->fp_math_ctrl;
         nir_def_replace(&mul->def,
                         nir_ffma(b, nir_mov_scalar(b, x), nir_mov_scalar(b, s),
                                  scale_offset(b, k, s)));
         return true;
      }
   }

   return false;
}

/* A position x * s + d * c that scale made, d * c read by it alone */
struct step {
   nir_alu_instr *sum;
   nir_scalar x, s, d, c;
};

static bool
is_step(nir_alu_instr *sum, struct step *out)
{
   if (!is_free_f32(sum, nir_op_ffma) || !is_position(&sum->def))
      return false;

   nir_scalar res = nir_get_scalar(&sum->def, 0);
   nir_scalar offset = nir_scalar_chase_alu_src(res, 2);
   if (!sole_op(offset, nir_op_fmul) || !offset.def->divergent)
      return false;

   *out = (struct step){
      .sum = sum,
      .x = nir_scalar_chase_alu_src(res, 0),
      .s = nir_scalar_chase_alu_src(res, 1),
      .d = nir_scalar_chase_alu_src(offset, 0),
      .c = nir_scalar_chase_alu_src(offset, 1),
   };

   return true;
}

/* Whether the op is the product itself, a position too or not */
static bool
is_product(nir_alu_instr *mul, nir_scalar x, nir_scalar s)
{
   if (!is_free_f32(mul, nir_op_fmul))
      return false;

   nir_scalar res = nir_get_scalar(&mul->def, 0);
   nir_scalar a = nir_scalar_chase_alu_src(res, 0);
   nir_scalar b = nir_scalar_chase_alu_src(res, 1);

   return (nir_scalar_equal(a, x) && nir_scalar_equal(b, s)) ||
          (nir_scalar_equal(a, s) && nir_scalar_equal(b, x));
}

/* The positions of one block that step off the same x take its product once.
 * The first of them makes it, and common values are made one again after this.
 */
static bool
share_products(nir_builder *b, nir_block *block)
{
   bool progress = false;

   nir_foreach_instr_safe(instr, block) {
      struct step first, other;
      if (instr->type != nir_instr_type_alu ||
          !is_step(nir_instr_as_alu(instr), &first))
         continue;

      /* This one is ahead of the others: those before have been rewritten */
      bool shared = false;
      nir_foreach_instr(it, block) {
         if (it == instr || it->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(it);
         shared |=
            is_product(alu, first.x, first.s) ||
            (is_step(alu, &other) && nir_scalar_equal(other.x, first.x) &&
             nir_scalar_equal(other.s, first.s));
      }

      if (!shared)
         continue;

      b->cursor = nir_before_instr(instr);
      b->fp_math_ctrl = first.sum->fp_math_ctrl;
      nir_def *product =
         nir_fmul(b, nir_mov_scalar(b, first.x), nir_mov_scalar(b, first.s));
      nir_def_replace(&first.sum->def,
                      nir_ffma(b, nir_mov_scalar(b, first.d),
                               nir_mov_scalar(b, first.c), product));
      progress = true;
   }

   return progress;
}

bool
agx_nir_scale_in_loops(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_metadata_require(impl, nir_metadata_divergence);
   }

   if (!nir_shader_alu_pass(s, scale, nir_metadata_control_flow, NULL))
      return false;

   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool progress = false;

      nir_metadata_require(impl, nir_metadata_divergence);
      nir_foreach_block(block, impl) {
         if (innermost_loop(block))
            progress |= share_products(&b, block);
      }

      nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return true;
}
