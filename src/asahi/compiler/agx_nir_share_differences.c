/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A march that takes several samples a pass sets each against the ray's depth
 * there:
 *
 *    a = t - z;  b = t - (z + d);  c = t - (z + d * 2);
 *
 * The first difference is in the others too, and each is one ffma of it, not
 * two operations:
 *
 *    a = t - z;  b = a - d;  c = a - d * 2;
 *
 * nir_opt_reassociate, which shares the terms of sums, ends a sum at a
 * negation.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static bool
is_free_sum(const nir_alu_instr *alu)
{
   return alu->op == nir_op_fadd && alu->def.num_components == 1 &&
          !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

static bool
is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

/* Whether another sum of the block is t - z, sought from z: t may be a constant
 * that half the shader reads
 */
static bool
has_difference(const nir_alu_instr *sum, nir_scalar t, nir_scalar z)
{
   /* Many read a constant, and its negation is another one */
   if (nir_scalar_is_const(z))
      return false;

   nir_foreach_use(use, z.def) {
      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_alu ||
          nir_instr_as_alu(instr)->op != nir_op_fneg ||
          nir_instr_def(instr)->num_components != 1)
         continue;

      nir_scalar neg = nir_get_scalar(nir_instr_def(instr), 0);
      if (!nir_scalar_equal(nir_scalar_chase_alu_src(neg, 0), z))
         continue;

      nir_foreach_use(other, neg.def) {
         nir_instr *reader = nir_src_use_instr(other);
         if (reader == &sum->instr || reader->block != sum->instr.block ||
             reader->type != nir_instr_type_alu ||
             !is_free_sum(nir_instr_as_alu(reader)))
            continue;

         nir_scalar res = nir_get_scalar(nir_instr_def(reader), 0);
         if (nir_scalar_equal(nir_scalar_chase_alu_src(res, 0), t) ||
             nir_scalar_equal(nir_scalar_chase_alu_src(res, 1), t))
            return true;
      }
   }

   return false;
}

static bool
share(nir_builder *b, nir_alu_instr *sum, UNUSED void *data)
{
   if (!is_free_sum(sum))
      return false;

   nir_scalar res = nir_get_scalar(&sum->def, 0);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar t = nir_scalar_chase_alu_src(res, i);
      nir_scalar neg = nir_scalar_chase_alu_src(res, 1 - i);

      if (!is_op(neg, nir_op_fneg) || !list_is_singular(&neg.def->uses))
         continue;

      nir_scalar place = nir_scalar_chase_alu_src(neg, 0);
      if (!is_op(place, nir_op_fadd) || !list_is_singular(&place.def->uses) ||
          !is_free_sum(nir_def_as_alu(place.def)))
         continue;

      for (unsigned j = 0; j < 2; ++j) {
         nir_scalar z = nir_scalar_chase_alu_src(place, j);
         nir_scalar d = nir_scalar_chase_alu_src(place, 1 - j);

         if (!has_difference(sum, t, z))
            continue;

         /* Common values are made one after this */
         b->cursor = nir_before_instr(&sum->instr);
         b->fp_math_ctrl =
            sum->fp_math_ctrl | nir_def_as_alu(place.def)->fp_math_ctrl;
         nir_def *first = nir_fadd(b, nir_mov_scalar(b, t),
                                   nir_fneg(b, nir_mov_scalar(b, z)));
         nir_def_replace(&sum->def,
                         nir_fadd(b, first, nir_fneg(b, nir_mov_scalar(b, d))));
         return true;
      }
   }

   return false;
}

bool
agx_nir_share_differences(nir_shader *s)
{
   return nir_shader_alu_pass(s, share, nir_metadata_control_flow, NULL);
}
