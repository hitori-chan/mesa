/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/macros.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"

/* Lower moves involving memory registers (created when spilling) to concrete
 * spills and fills.
 */

static void
spill_fill(agx_builder *b, agx_instr *I, enum agx_size size, unsigned channels,
           unsigned component_offset_el)
{
   unsigned size_B = agx_size_align_16(size) * 2;
   enum agx_format format = size_B == 2 ? AGX_FORMAT_I16 : AGX_FORMAT_I32;
   unsigned format_size_B = size_B == 2 ? 2 : 4;

   unsigned offset_B = component_offset_el * size_B;
   unsigned effective_chans = size == AGX_SIZE_64 ? (channels * 2) : channels;
   unsigned mask = BITFIELD_MASK(effective_chans);

   assert(effective_chans <= 4);

   /* Pick off the memory and register parts of the move */
   agx_index mem = I->dest[0].memory ? I->dest[0] : I->src[0];
   agx_index reg = I->dest[0].memory ? I->src[0] : I->dest[0];

   assert(mem.type == AGX_INDEX_REGISTER && mem.memory);
   assert(reg.type == AGX_INDEX_REGISTER && !reg.memory);

   /* Slice the register according to the part of the spill we're handling */
   if (component_offset_el > 0 || channels != agx_channels(reg)) {
      reg.value += component_offset_el * agx_size_align_16(reg.size);
      reg.channels_m1 = channels - 1;
   }

   /* Calculate stack offset in bytes. IR registers are 2-bytes each. */
   unsigned stack_offs_B = b->shader->spill_base_B + (mem.value * 2) + offset_B;
   unsigned stack_offs_end_B = stack_offs_B + (effective_chans * format_size_B);

   assert(stack_offs_end_B <= b->shader->scratch_size_B &&
          "RA allocates enough scratch");

   /* Emit the spill/fill */
   agx_instr *ins;
   if (I->dest[0].memory) {
      ins = agx_stack_store(b, reg, agx_immediate(stack_offs_B), format, mask);
   } else {
      ins = agx_stack_load_to(b, reg, agx_immediate(stack_offs_B), format,
                              mask);
   }

   /* G15 under AGX_G15_SPILL=st: through the stack registers, as Apple's
    * compiler spills (a3_stack_reg). A stack register is a 32-bit word or a
    * 16-bit half of one: a 32-bit value at an odd half (not seen: the spill
    * slots are aligned to their size) keeps the stack. The choice is the
    * value's, so its spills and fills take the same way. */
   unsigned value_B = b->shader->spill_base_B + (mem.value * 2);

   ins->g15_st = b->shader->key && b->shader->key->dev.gpu_generation >= 15 &&
                 (agx_g15_spill() & AGX_G15_SPILL_ST) &&
                 (value_B % format_size_B) == 0;
   b->shader->g15_st_spills |= ins->g15_st;
}

void
agx_lower_spill(agx_context *ctx)
{
   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_MOV || (!I->dest[0].memory && !I->src[0].memory))
         continue;

      enum agx_size size = I->dest[0].size;
      unsigned channels = agx_channels(I->dest[0]);

      assert(size == I->src[0].size);
      assert(channels == agx_channels(I->src[0]));

      /* Texture gradient sources can be vec6, and if such a vector is spilled,
       * we need to be able to spill/fill a vec6. Since stack_store/stack_load
       * only work up to vec4, we break up into (at most) vec4 components.
       */
      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));

      for (unsigned c = 0; c < channels; c += 4) {
         spill_fill(&b, I, size, MIN2(channels - c, 4), c);
      }

      agx_remove_instruction(I);
   }
}
