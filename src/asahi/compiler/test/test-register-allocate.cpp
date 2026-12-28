/*
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <gtest/gtest.h>

TEST(RegisterAllocate, ChainedPhiEviction)
{
   void *mem_ctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   struct agx_shader_key key = {};
   nir_shader nir = {};

   /* Limit allocation to 32 half-registers, with r0l reserved for control flow. */
   key.is_helper = true;
   nir.info.stage = MESA_SHADER_COMPUTE;
   nir.info.workgroup_size[0] = 1;
   nir.info.workgroup_size[1] = 1;
   nir.info.workgroup_size[2] = 1;
   ctx->nir = &nir;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->any_cf = true;

   agx_block *entry = agx_start_block(ctx);
   agx_block *left = agx_test_block(ctx);
   agx_block *right = agx_test_block(ctx);
   agx_block *merge = agx_test_block(ctx);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, merge);
   agx_block_add_successor(right, merge);

   agx_index values[AGX_NUM_REGS] = {};
   for (unsigned r = 2; r < 32; r += 2) {
      if (r == 6)
         continue;

      enum agx_size size = r == 8 ? AGX_SIZE_16 : AGX_SIZE_32;
      values[r] = agx_preload(b, agx_register(r, size));
   }

   b->cursor = agx_after_block(merge);
   agx_index value = agx_temp(ctx, AGX_SIZE_64);
   agx_instr *phi = agx_phi_to(b, value, 2);
   phi->src[0] = agx_immediate(0);
   phi->src[1] = agx_immediate(0);
   agx_unit_test(b, value);

   agx_instr *uses[AGX_NUM_REGS] = {};
   for (unsigned r = 2; r < 32; r += 2) {
      if (r != 6)
         uses[r] = agx_unit_test(b, values[r]);
   }

   /* The 64-bit phi needs h4..h7. Evict the 32-bit value at h4 to h8,
    * which first requires moving the 16-bit value originally at h8 to h1.
    * Updating the first phi too early makes the second move match it again.
    */
   agx_ra(ctx);

   /* Check the data carried by both incoming edges, independently of the
    * chosen registers. Each initial half-register contains its own number.
    */
   for (agx_block *pred : {left, right}) {
      unsigned regs[AGX_NUM_REGS];
      for (unsigned r = 0; r < AGX_NUM_REGS; ++r)
         regs[r] = r;

      agx_foreach_instr_in_block(pred, I) {
         if (I->op == AGX_OPCODE_MOV) {
            ASSERT_EQ(I->src[0].type, AGX_INDEX_REGISTER);
            unsigned src = I->src[0].value;
            unsigned dst = I->dest[0].value;
            unsigned saved[4];
            unsigned count = agx_index_size_16(I->dest[0]);
            ASSERT_LE(count, 4u);
            for (unsigned i = 0; i < count; ++i)
               saved[i] = regs[src + i];
            for (unsigned i = 0; i < count; ++i)
               regs[dst + i] = saved[i];
         } else if (I->op == AGX_OPCODE_MOV_IMM) {
            for (unsigned i = 0; i < agx_index_size_16(I->dest[0]); ++i)
               regs[I->dest[0].value + i] = 0;
         } else {
            FAIL() << "Unexpected instruction in phi copies";
         }
      }

      for (unsigned r = 2; r < 32; r += 2) {
         if (!uses[r])
            continue;

         agx_index src = uses[r]->src[0];
         ASSERT_EQ(src.type, AGX_INDEX_REGISTER);
         for (unsigned i = 0; i < agx_index_size_16(src); ++i)
            EXPECT_EQ(regs[src.value + i], r + i);
      }
   }

   ralloc_free(mem_ctx);
}

/* 106 halves live through a compare that reads four constants of 32 bits, and
 * eight constants: at 112 halves, a tier more, the constants are to be read
 * anew where they are used, but the compare's four take 8 halves, not the 6 the
 * estimate has. The program then takes the registers it needs of the file.
 */
TEST(RegisterAllocate, ConstantsPastTheirEstimate)
{
   void *mem_ctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   struct agx_shader_key key = {};
   nir_shader nir = {};

   nir.info.stage = MESA_SHADER_COMPUTE;
   nir.info.workgroup_size[0] = 1;
   nir.info.workgroup_size[1] = 1;
   nir.info.workgroup_size[2] = 1;
   ctx->nir = &nir;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;

   const unsigned NR_LIVE = 53, NR_CONST = 8;
   agx_index live[NR_LIVE], consts[NR_CONST];

   for (unsigned i = 0; i < NR_LIVE; ++i)
      live[i] = agx_preload(b, agx_register(2 * i, AGX_SIZE_32));

   for (unsigned i = 0; i < NR_CONST; ++i)
      consts[i] = agx_mov_imm(b, AGX_SIZE_32, 0x12345600 + i);

   agx_index sel = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *cmp = agx_icmpsel_to(b, sel, consts[0], consts[1], consts[2],
                                   consts[3], AGX_ICOND_UEQ);

   for (unsigned i = 0; i < NR_LIVE; ++i)
      agx_unit_test(b, live[i]);

   agx_unit_test(b, sel);
   for (unsigned i = 0; i < NR_CONST; ++i)
      agx_unit_test(b, consts[i]);

   agx_ra(ctx);

   /* Every constant in the registers the compare reads, none of them holding a
    * live value */
   uint32_t regs[AGX_NUM_REGS] = {};
   bool seen = false;

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].type == AGX_INDEX_REGISTER)
         regs[I->dest[0].value] = I->imm;

      if (I != cmp)
         continue;

      seen = true;
      for (unsigned s = 0; s < 4; ++s) {
         ASSERT_EQ(I->src[s].type, AGX_INDEX_REGISTER);
         EXPECT_GE(I->src[s].value, 2 * NR_LIVE);
         EXPECT_EQ(regs[I->src[s].value], 0x12345600 + s);
      }
   }

   EXPECT_TRUE(seen);
   ralloc_free(mem_ctx);
}
