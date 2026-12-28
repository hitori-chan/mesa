/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * An absolute value or a negation is free where a float op reads it, a source
 * modifier, but takes an instruction where a phi does. So
 *
 *    phi(|a|, |b|)  ->  |phi(a, b)|
 *
 * which a loop's results gain most from: the loop makes the absolute value in
 * each pass for the one after which it ends.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static nir_alu_instr *
as_modifier(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);

   if (!alu || (alu->op != nir_op_fabs && alu->op != nir_op_fneg) ||
       def->num_components != 1 || def->bit_size == 64)
      return NULL;

   return alu;
}

/* Whether what reads the value, but for that phi, takes a modifier */
static bool
is_free(nir_def *def, nir_phi_instr *phi)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *instr = nir_src_use_instr(use);
      if (phi && instr == &phi->instr)
         continue;

      if (instr->type != nir_instr_type_alu)
         return false;

      const nir_op_info *info = &nir_op_infos[nir_instr_as_alu(instr)->op];
      nir_alu_src *src = container_of(use, nir_alu_src, src);
      unsigned i = src - nir_instr_as_alu(instr)->src;

      if (nir_alu_type_get_base_type(info->input_types[i]) != nir_type_float)
         return false;
   }

   return true;
}

static bool
opt_phi(nir_builder *b, nir_phi_instr *phi, UNUSED void *data)
{
   nir_op op = nir_num_opcodes;
   unsigned mods = 0;
   unsigned fp_math_ctrl = nir_fp_fast_math;

   nir_foreach_phi_src(src, phi) {
      nir_alu_instr *alu = as_modifier(src->src.ssa);

      if (alu) {
         if ((mods && alu->op != op) || !is_free(&alu->def, phi))
            return false;

         /* A loop's sign that turns in each pass keeps its negation */
         if (alu->src[0].src.ssa == &phi->def)
            return false;

         op = alu->op;
         fp_math_ctrl |= alu->fp_math_ctrl;
         ++mods;
      } else if (!nir_src_is_const(src->src)) {
         return false;
      }
   }

   /* One modifier less, at most one more: that of the phi's own readers */
   if (mods + is_free(&phi->def, NULL) < 2)
      return false;

   uint64_t sign = BITFIELD64_BIT(phi->def.bit_size - 1);
   nir_foreach_phi_src(src, phi) {
      if (op == nir_op_fabs && nir_src_is_const(src->src) &&
          (nir_src_as_uint(src->src) & sign))
         return false;
   }

   nir_foreach_phi_src(src, phi) {
      nir_alu_instr *alu = as_modifier(src->src.ssa);
      nir_def *value;

      b->cursor = nir_after_block_before_jump(src->pred);
      if (alu)
         value = nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      else if (op == nir_op_fneg)
         value = nir_imm_intN_t(b, nir_src_as_uint(src->src) ^ sign,
                                phi->def.bit_size);
      else
         continue;

      nir_src_rewrite(&src->src, value);
   }

   b->cursor = nir_after_phis(phi->instr.block);
   b->fp_math_ctrl = fp_math_ctrl;
   nir_def *whole = nir_build_alu1(b, op, &phi->def);

   /* All other readers. nir_def_rewrite_uses_after would leave the phis beside
    * this one in a loop's header: they stand before the op but read the phi on
    * the way back, behind it.
    */
   nir_foreach_use_including_if_safe(use, &phi->def) {
      if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(whole))
         nir_src_rewrite(use, whole);
   }

   return true;
}

bool
agx_nir_opt_phi_mods(nir_shader *s)
{
   return nir_shader_phi_pass(s, opt_phi, nir_metadata_control_flow, NULL);
}
