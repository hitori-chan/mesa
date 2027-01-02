/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * The derivative of the pixel's position is a constant: a pixel is 1 from the
 * next along its own axis, 0 across. So is that of what is linear in the
 * position with factors and terms that are the same for the draw:
 *
 *    d(x * a + y * b + c)/dx = a,   d(...)/dy = b
 *
 * A fragment is a pixel (the driver has no shading rate), and a merged quad's
 * lanes, of two triangles, still are four neighbours. What a triangle sets (a
 * flat input, Z, W) may differ in such a quad and is left alone; so is the
 * sample's place in its pixel under sample shading, which the sample ID gives.
 *
 * Where a factor or a term is Inf or NaN the lanes' difference is NaN, and this
 * would give the factor, or 0. So arithmetic that must keep them is not walked.
 * The derivative itself does not say (nir_builder leaves its controls out): that
 * of a value the lanes share is 0, an Inf's too.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/* Operations walked from one derivative: what is linear in the position is
 * short, and a shared operand is walked at each of its uses */
#define MAX_STEPS 32

struct walk {
   nir_builder *b;
   nir_block *use;
   unsigned axis;
   unsigned steps;
   /* A first walk looks, and builds nothing: its values are any */
   bool build;
};

/* A derivative along the axis: none found, 0, or the value */
struct slope {
   bool known;
   nir_def *value;
};

static const struct slope unknown = {false, NULL};
static const struct slope flat = {true, NULL};

static struct slope slope_of(struct walk *w, nir_scalar s);

/* The same value in the quad's lanes, here as where it was made */
static bool
is_same(struct walk *w, nir_scalar s)
{
   return !nir_def_is_divergent_at_use_block(s.def, w->use);
}

/* A loop's lanes may leave it at different turns, each with that turn's
 * factors */
static bool
left_a_loop(nir_block *def, nir_block *use)
{
   for (nir_cf_node *n = def->cf_node.parent; n; n = n->parent) {
      if (n->type != nir_cf_node_loop)
         continue;

      nir_cf_node *m = use->cf_node.parent;
      while (m && m != n)
         m = m->parent;

      if (!m)
         return true;
   }

   return false;
}

static struct slope
add(struct walk *w, struct slope a, struct slope b)
{
   if (!a.known || !b.known)
      return unknown;

   if (!a.value || !b.value)
      return a.value ? a : b;

   if (w->build)
      a.value = nir_fadd(w->b, a.value, b.value);

   return a;
}

/* (u v)' = u v' where u is the same in the quad's lanes */
static struct slope
product(struct walk *w, nir_scalar u, nir_scalar v)
{
   if (!is_same(w, u))
      SWAP(u, v);

   if (!is_same(w, u))
      return unknown;

   struct slope d = slope_of(w, v);

   if (w->build && d.value)
      d.value = nir_fmul(w->b, d.value, nir_mov_scalar(w->b, u));

   return d;
}

/* The pixel's position as an integer, whatever its size */
static bool
is_pixel_coord(nir_scalar s, unsigned *axis)
{
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_u2u32)
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));

   if (!nir_scalar_is_intrinsic(s) ||
       nir_scalar_intrinsic_op(s) != nir_intrinsic_load_pixel_coord)
      return false;

   *axis = s.comp;
   return true;
}

static struct slope
slope_of(struct walk *w, nir_scalar s)
{
   if (w->steps++ >= MAX_STEPS)
      return unknown;

   if (is_same(w, s))
      return flat;

   s = nir_scalar_chase_movs(s);

   if (!nir_scalar_is_alu(s) || left_a_loop(nir_def_block(s.def), w->use))
      return unknown;

   if (nir_def_as_alu(s.def)->fp_math_ctrl &
       (nir_fp_preserve_inf | nir_fp_preserve_nan))
      return unknown;

   nir_scalar src[3];
   unsigned n = nir_op_infos[nir_scalar_alu_op(s)].num_inputs;
   for (unsigned i = 0; i < MIN2(n, ARRAY_SIZE(src)); ++i)
      src[i] = nir_scalar_chase_alu_src(s, i);

   switch (nir_scalar_alu_op(s)) {
   case nir_op_u2f16:
   case nir_op_u2f32: {
      unsigned axis;

      if (!is_pixel_coord(nir_scalar_chase_movs(src[0]), &axis))
         return unknown;

      if (axis != w->axis)
         return flat;

      return (struct slope){
         true,
         w->build ? nir_imm_floatN_t(w->b, 1.0, s.def->bit_size) : s.def,
      };
   }

   case nir_op_fneg: {
      struct slope d = slope_of(w, src[0]);

      if (w->build && d.value)
         d.value = nir_fneg(w->b, d.value);

      return d;
   }

   case nir_op_fadd:
      return add(w, slope_of(w, src[0]), slope_of(w, src[1]));

   case nir_op_fmul:
      return product(w, src[0], src[1]);

   case nir_op_ffma:
   case nir_op_ffma_weak:
      return add(w, product(w, src[0], src[1]), slope_of(w, src[2]));

   default:
      return unknown;
   }
}

static bool
fold(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   struct walk w = {.b = b, .use = intr->instr.block};

   switch (intr->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      w.axis = 0;
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      w.axis = 1;
      break;
   default:
      return false;
   }

   assert(intr->def.num_components == 1 && "scalarize_ddx");
   nir_scalar v = nir_get_scalar(intr->src[0].ssa, 0);

   if (!slope_of(&w, v).known)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   w.steps = 0;
   w.build = true;
   struct slope d = slope_of(&w, v);

   nir_def_replace(&intr->def,
                   d.value ? d.value
                           : nir_imm_floatN_t(b, 0.0, intr->def.bit_size));
   return true;
}

static bool
takes_derivatives(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_ddx:
            case nir_intrinsic_ddx_coarse:
            case nir_intrinsic_ddx_fine:
            case nir_intrinsic_ddy:
            case nir_intrinsic_ddy_coarse:
            case nir_intrinsic_ddy_fine:
               return true;
            default:
               break;
            }
         }
      }
   }

   return false;
}

bool
agx_nir_opt_position_derivs(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT || !takes_derivatives(s))
      return false;

   nir_divergence_analysis(s);
   return nir_shader_intrinsics_pass(s, fold, nir_metadata_control_flow, NULL);
}
