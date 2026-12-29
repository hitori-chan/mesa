/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include <map>
#include <string>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"

/* The arithmetic that the backend makes of a compute shader, emitted and
 * optimized: how many instructions of each operation and size of result. The
 * test intrinsics become memory. Moves and constants are left out, and so are a
 * negate, an absolute value, a saturate and a conversion to more bits, which
 * are the same bits as a part of another instruction and as one of their own.
 * all: with what nothing reads. */
class NirEmit {
 public:
   typedef std::map<std::string, unsigned> ops;

   static ops count(const nir_shader *shader, unsigned ray_held = 0,
                    bool all = false)
   {
      nir_shader *nir = nir_shader_clone(NULL, shader);
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};

      key.dev.gpu_generation = 15;
      info.ray_held = ray_held;
      nir_shader_intrinsics_pass(nir, to_memory, nir_metadata_control_flow,
                                 NULL);

      agx_context *ctx = agx_translate_function(
         nir, nir_shader_get_entrypoint(nir), &key, &info);
      if (!all)
         agx_dce(ctx, true);

      ops r;
      agx_foreach_instr_global(ctx, I) {
         if (I->nr_dests != 1 || I->op == AGX_OPCODE_MOV ||
             I->op == AGX_OPCODE_MOV_IMM || I->op == AGX_OPCODE_COLLECT ||
             I->op == AGX_OPCODE_PHI)
            continue;

         bool exact = (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_HADD) &&
                      agx_is_equiv(I->src[1], agx_negzero()) &&
                      I->src[0].size <= I->dest[0].size;

         if (!exact) {
            ++r[std::string(agx_opcodes_info[I->op].name) + "." +
                std::to_string(16 * agx_size_align_16(I->dest[0].size))];
         }
      }

      ralloc_free(ctx);
      ralloc_free(nir);
      return r;
   }

 private:
   static bool to_memory(nir_builder *b, nir_intrinsic_instr *intr, void *)
   {
      if (intr->intrinsic == nir_intrinsic_load_constant_agx)
         nir_intrinsic_set_format(intr, PIPE_FORMAT_R32_UINT);

      if (intr->intrinsic != nir_intrinsic_unit_test_output &&
          intr->intrinsic != nir_intrinsic_unit_test_divergent_input)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *base = nir_imm_int64(b, 0x1000);

      if (intr->intrinsic == nir_intrinsic_unit_test_output) {
         nir_def *x = intr->src[0].ssa;
         nir_store_agx(b, x, base, nir_imm_int(b, 0),
                       .format = x->bit_size == 16 ? PIPE_FORMAT_R16_UINT
                                                   : PIPE_FORMAT_R32_UINT);
         nir_instr_remove(&intr->instr);
      } else {
         nir_def_replace(&intr->def,
                         nir_load_agx(b, 1, 32, base, nir_imm_int(b, 1),
                                      .format = PIPE_FORMAT_R32_UINT));
      }

      return true;
   }
};
