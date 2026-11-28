/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "agx_debug.h"
#include "agx_nir.h"

/*
 * AGX generally flushes FP32 denorms. However, the min/max instructions do not
 * as they are implemented with cmpsel. We need to flush the results of fp32
 * min/max for correctness. Doing so naively will generate redundant flushes, so
 * this pass tries to be clever and elide flushes when possible.
 *
 * This pass is still pretty simple, it doesn't see through phis or bcsels yet.
 */
static bool
could_be_denorm(nir_scalar s, struct set *raw)
{
   /* Constants can be denorms only if they are denorms. */
   if (nir_scalar_is_const(s)) {
      return fpclassify(nir_scalar_as_float(s)) == FP_SUBNORMAL;
   }

   /* Floating-point instructions flush denormals, so ALU results can only be
    * denormal if they are not from a float instruction. Crucially fmin/fmax
    * flushes in NIR, so this pass handles chains of fmin/fmax properly.
    */
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      nir_alu_type T = nir_op_infos[op].output_type;

      if (op == nir_op_fmin_agx || op == nir_op_fmax_agx)
         return _mesa_set_search(raw, s.def) != NULL;

      return nir_alu_type_get_base_type(T) != nir_type_float;
   }

   /* Otherwise, assume it could be denormal (say, loading from a buffer). */
   return true;
}

/*
 * The one use of a min or max that is another 32-bit min or max (a chain: a
 * depth pyramid's max of eight fetches) needs no flush between them: the
 * compares flush their inputs, so the chain picks a value whose flush is the
 * flushed result, and the last of the chain flushes it. Each step of such a
 * chain was an fadd.
 */
static bool
feeds_one_minmax(nir_def *def)
{
   if (!list_is_singular(&def->uses))
      return false;

   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;

   nir_instr *instr = nir_src_parent_instr(use);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
          alu->def.bit_size == 32;
}

static bool
lower(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct set *raw = data;

   if ((alu->op != nir_op_fmin && alu->op != nir_op_fmax) ||
       (alu->def.bit_size != 32))
      return false;

   /* Lower the op, we'll fix up the denorms right after. */
   if (alu->op == nir_op_fmax)
      alu->op = nir_op_fmax_agx;
   else
      alu->op = nir_op_fmin_agx;

   /* The cmpsel orders -0 and +0 as equal, so signed zeros are not kept
    * (SPIR-V's FMin and FMax leave their order undefined)
    */
   alu->fp_math_ctrl &= nir_op_infos[alu->op].valid_fp_math_ctrl;

   /* We need to canonicalize the result if the output could be a denorm. That
    * occurs only when one of the sources could be a denorm. Check each source.
    * Swizzles don't affect denormalness so we can grab the def directly.
    */
   nir_scalar scalar = nir_get_scalar(&alu->def, 0);
   nir_scalar src0 = nir_scalar_chase_alu_src(scalar, 0);
   nir_scalar src1 = nir_scalar_chase_alu_src(scalar, 1);

   if (could_be_denorm(src0, raw) || could_be_denorm(src1, raw)) {
      if (feeds_one_minmax(&alu->def) &&
          !(agx_get_compiler_debug() & AGX_DBG_OLDMINMAX)) {
         _mesa_set_add(raw, &alu->def);
         return true;
      }

      b->cursor = nir_after_instr(&alu->instr);
      b->fp_math_ctrl = nir_fp_no_fast_math;

      nir_def *canonicalized = nir_fadd_imm(b, &alu->def, -0.0);
      nir_def_rewrite_uses_after(&alu->def, canonicalized);
   }

   return true;
}

bool
agx_nir_lower_fminmax(nir_shader *s)
{
   struct set *raw = _mesa_pointer_set_create(NULL);
   bool progress =
      nir_shader_alu_pass(s, lower, nir_metadata_control_flow, raw);
   _mesa_set_destroy(raw, NULL);
   return progress;
}
