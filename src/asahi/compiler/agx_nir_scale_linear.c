/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A position is often rebuilt as a linear function of a pixel's place, with
 * constants of the draw's, times another of those and a depth:
 *
 *    (x * v - 1) * u * z
 *
 * With u taken into the linear function, u * v and -u are the constant
 * program's, and what is left is one multiply shorter:
 *
 *    (x * (u * v) - u) * z
 *
 * The constant added is a power of two, so u times it is exact and the sum is
 * rounded once, as before: the result differs in its last bits, by what u * v
 * is rounded.
 *
 * Runs before the preamble is formed, on the fmuls and fadds of the shader's
 * own that may be reassociated.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "agx_nir.h"

#define MAX_FACTORS 6

/* Whether the preamble can compute it: constants, the draw's words, and
 * arithmetic on those. In program order, the sources first.
 */
static bool
is_movable_src(nir_src *src, UNUSED void *data)
{
   return nir_def_instr(src->ssa)->pass_flags;
}

static bool
is_movable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;

   case nir_instr_type_alu:
      return nir_foreach_src(instr, is_movable_src, NULL);

   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_preamble:
         return true;
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_push_constant:
         return (instr->block == nir_start_block(nir_cf_node_get_function(
                                    &instr->block->cf_node)) ||
                 nir_instr_can_speculate(instr)) &&
                nir_foreach_src(instr, is_movable_src, NULL);
      default:
         return false;
      }

   default:
      return false;
   }
}

static bool
is_uniform(nir_scalar s)
{
   return nir_def_instr(s.def)->pass_flags;
}

static bool
is_free_f32(const nir_alu_instr *alu, nir_op op)
{
   return alu->op == op && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 &&
          !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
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

/* The use of a value read once, by an ALU instruction of this op that may be
 * reassociated */
static bool
goes_into(nir_def *def, nir_op op)
{
   if (!list_is_singular(&def->uses))
      return false;

   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));

   if (alu->op == nir_op_fneg)
      return goes_into(&alu->def, op);

   return is_free_f32(alu, op);
}

static bool
is_power_of_two(nir_scalar s)
{
   if (!nir_scalar_is_const(s))
      return false;

   int exp;
   float f = nir_scalar_as_float(s);
   return isfinite(f) && fabsf(frexpf(f, &exp)) == 0.5f && abs(exp) <= 32;
}

struct product {
   nir_scalar f[MAX_FACTORS];
   unsigned n;
   bool negate;
   unsigned fp_math_ctrl;
};

/* The factors of a product, through its block's multiplies that only it reads
 */
static bool
gather_factors(nir_scalar s, nir_block *block, struct product *p)
{
   nir_alu_instr *neg = sole_op(s, nir_op_fneg);
   if (neg) {
      p->negate ^= true;
      p->fp_math_ctrl |= neg->fp_math_ctrl;
      return gather_factors(nir_scalar_chase_alu_src(s, 0), block, p);
   }

   nir_alu_instr *mul = is_uniform(s) ? NULL : sole_op(s, nir_op_fmul);
   if (mul && mul->instr.block == block) {
      p->fp_math_ctrl |= mul->fp_math_ctrl;
      return gather_factors(nir_scalar_chase_alu_src(s, 0), block, p) &&
             gather_factors(nir_scalar_chase_alu_src(s, 1), block, p);
   }

   if (p->n == MAX_FACTORS)
      return false;

   p->f[p->n++] = s;
   return true;
}

/* x * v + c, x the shader's, v (or 1) the draw's and c a power of two */
struct linear {
   nir_scalar x, v, c;
   bool scaled, negate_x;
   unsigned fp_math_ctrl;
};

static bool
match_linear(nir_scalar s, nir_block *block, struct linear *l)
{
   nir_alu_instr *add = sole_op(s, nir_op_fadd);

   /* In a loop around the product it is computed once for many */
   if (!add || add->instr.block != block)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      nir_scalar x = nir_scalar_chase_alu_src(s, 1 - i);

      if (!is_power_of_two(c) || is_uniform(x))
         continue;

      *l = (struct linear){.x = x, .c = c, .fp_math_ctrl = add->fp_math_ctrl};

      nir_alu_instr *neg = sole_op(x, nir_op_fneg);
      if (neg && sole_op(nir_scalar_chase_alu_src(x, 0), nir_op_fmul)) {
         l->negate_x = true;
         l->fp_math_ctrl |= neg->fp_math_ctrl;
         x = nir_scalar_chase_alu_src(x, 0);
      }

      nir_alu_instr *mul = sole_op(x, nir_op_fmul);
      if (!mul)
         return true;

      l->fp_math_ctrl |= mul->fp_math_ctrl;
      for (unsigned j = 0; j < 2; ++j) {
         l->v = nir_scalar_chase_alu_src(x, j);

         if (is_uniform(l->v)) {
            l->x = nir_scalar_chase_alu_src(x, 1 - j);
            l->scaled = true;
            return true;
         }
      }

      /* The add's ffma holds a product of the shader's own already */
      return false;
   }

   return false;
}

static nir_def *
multiply(nir_builder *b, nir_def *x, nir_scalar y)
{
   nir_def *m = nir_mov_scalar(b, y);
   return x ? nir_fmul(b, x, m) : m;
}

static bool
scale(nir_builder *b, nir_alu_instr *mul, UNUSED void *data)
{
   if (!is_free_f32(mul, nir_op_fmul) || mul->instr.pass_flags ||
       goes_into(&mul->def, nir_op_fmul))
      return false;

   struct product p = {.fp_math_ctrl = mul->fp_math_ctrl};
   nir_scalar res = nir_get_scalar(&mul->def, 0);
   nir_block *block = mul->instr.block;
   if (!gather_factors(nir_scalar_chase_alu_src(res, 0), block, &p) ||
       !gather_factors(nir_scalar_chase_alu_src(res, 1), block, &p))
      return false;

   struct linear l;
   int at = -1;
   unsigned uniforms = 0, words = 0;

   for (unsigned i = 0; i < p.n; ++i) {
      if (is_uniform(p.f[i])) {
         ++uniforms;
         words += !nir_scalar_is_const(p.f[i]);

         /* u * c is as exact as c */
         if (nir_scalar_is_const(p.f[i]) && !is_power_of_two(p.f[i]))
            return false;
      } else if (at < 0 && match_linear(p.f[i], block, &l)) {
         at = i;
      }
   }

   if (at < 0 || !uniforms)
      return false;

   /* Constants alone are agx_nir_distribute_fmul's */
   if (!words && (!l.scaled || nir_scalar_is_const(l.v)))
      return false;

   /* (x * v + c) * u + e is two instructions already */
   if (p.n - uniforms == 1 && goes_into(&mul->def, nir_op_fadd))
      return false;

   b->cursor = nir_before_instr(&mul->instr);
   b->fp_math_ctrl = p.fp_math_ctrl | l.fp_math_ctrl;

   nir_def *u = NULL;
   for (unsigned i = 0; i < p.n; ++i) {
      if (is_uniform(p.f[i]))
         u = multiply(b, u, p.f[i]);
   }

   float c = nir_scalar_as_float(l.c);
   nir_def *k = c == 1.0    ? u
                : c == -1.0 ? nir_fneg(b, u)
                            : nir_fmul_imm(b, u, c);

   nir_def *x = nir_mov_scalar(b, l.x);
   nir_def *r = nir_ffma(b, l.negate_x ? nir_fneg(b, x) : x,
                         l.scaled ? multiply(b, u, l.v) : u, k);

   for (unsigned i = 0; i < p.n; ++i) {
      if ((int)i != at && !is_uniform(p.f[i]))
         r = multiply(b, r, p.f[i]);
   }

   nir_def_replace(&mul->def, p.negate ? nir_fneg(b, r) : r);
   return true;
}

bool
agx_nir_scale_linear(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            instr->pass_flags = is_movable(instr);
      }
   }

   return nir_shader_alu_pass(s, scale, nir_metadata_control_flow, NULL);
}
