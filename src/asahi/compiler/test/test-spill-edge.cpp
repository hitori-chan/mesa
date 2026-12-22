/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <map>
#include "agx_debug.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* A join that takes more values than there are registers: most of its phis are
 * spilled, and the edges copy between their slots. The code after agx_ra is
 * run and each value compared, by half (AGX_G15_SPILL=edge). */
class SpillEdge : public testing::TestWithParam<bool> {
 protected:
   SpillEdge()
   {
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = 15;

      /* 128 halves, not 188: the file ends at a multiple of 8, so the values
       * leave no pair free and the copies save one */
      key.ray_program = GetParam();

      nir.info.stage = MESA_SHADER_COMPUTE;
      nir.info.workgroup_size[0] = 1;
      nir.info.workgroup_size[1] = 1;
      nir.info.workgroup_size[2] = 1;

      b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->nir = &nir;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->any_cf = true;
   }

   ~SpillEdge()
   {
      ralloc_free(mem_ctx);
   }

   static const unsigned NR = 120;

   /* The first phis have one source on both sides, for the spiller to keep in
    * registers past the edges, as many as the smaller file holds */
   static const unsigned SAME = 63;

   void *mem_ctx;
   struct agx_shader_key key = {};
   nir_shader nir = {};
   agx_builder *b;
   agx_context *ctx;

   std::map<unsigned, unsigned> reg, stack;
   std::vector<unsigned> read;
   unsigned stores = 0;

   unsigned half(agx_index x, unsigned h)
   {
      switch (x.type) {
      case AGX_INDEX_REGISTER:
         EXPECT_FALSE(x.memory);
         return reg[x.value + h];
      case AGX_INDEX_UNIFORM:
         return 0x1000 + x.value + h;
      case AGX_INDEX_IMMEDIATE:
         return h ? 0 : x.value;
      default:
         ADD_FAILURE() << "operand";
         return 0;
      }
   }

   void run(agx_block *block)
   {
      agx_foreach_instr_in_block(block, I) {
         std::vector<unsigned> v;

         switch (I->op) {
         case AGX_OPCODE_MOV:
            for (unsigned h = 0; h < agx_index_size_16(I->dest[0]); ++h)
               v.push_back(half(I->src[0], h));
            break;
         case AGX_OPCODE_MOV_IMM:
            for (unsigned h = 0; h < agx_index_size_16(I->dest[0]); ++h)
               v.push_back((I->imm >> (16 * h)) & 0xffff);
            break;
         case AGX_OPCODE_STACK_LOAD:
            for (unsigned h = 0; h < agx_index_size_16(I->dest[0]); ++h) {
               ASSERT_TRUE(stack.count(I->src[0].value / 2 + h));
               v.push_back(stack[I->src[0].value / 2 + h]);
            }
            break;
         case AGX_OPCODE_STACK_STORE:
            for (unsigned h = 0; h < agx_index_size_16(I->src[0]); ++h)
               stack[I->src[1].value / 2 + h] = half(I->src[0], h);
            ASSERT_LE(I->src[1].value + agx_index_size_16(I->src[0]) * 2,
                      ctx->scratch_size_B);
            ++stores;
            continue;
         case AGX_OPCODE_SWAP:
            for (unsigned h = 0; h < agx_index_size_16(I->src[0]); ++h)
               std::swap(reg[I->src[0].value + h], reg[I->src[1].value + h]);
            continue;
         case AGX_OPCODE_UNIT_TEST:
            for (unsigned h = 0; h < agx_index_size_16(I->src[0]); ++h)
               read.push_back(half(I->src[0], h));
            continue;
         default:
            FAIL() << "instruction";
         }

         ASSERT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         for (unsigned h = 0; h < v.size(); ++h) {
            /* r0l, the nesting counter, is no value's */
            ASSERT_NE(I->dest[0].value + h, 0u);
            ASSERT_LE(I->dest[0].value + h, ctx->max_reg);
            reg[I->dest[0].value + h] = v[h];
         }
      }
   }
};

/* The slots' copies on one side are cycles of two and longer, on the other a
 * chain with constants and a uniform at its end */
TEST_P(SpillEdge, JoinOfMoreThanTheFile)
{
   agx_block *entry = agx_start_block(ctx);
   agx_block *left = agx_test_block(ctx);
   agx_block *right = agx_test_block(ctx);
   agx_block *join = agx_test_block(ctx);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   agx_index v[NR], phi[NR];
   for (unsigned i = 0; i < NR; ++i)
      v[i] = agx_mov(b, agx_uniform(2 * i, AGX_SIZE_32));

   unsigned from_left[NR], from_right[NR];
   b->cursor = agx_after_block(join);

   for (unsigned i = 0; i < NR; ++i) {
      from_left[i] = i < SAME ? i : SAME + (i - SAME + 7) % (NR - SAME);
      from_right[i] = i < SAME ? i : i + 1;

      phi[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *I = agx_phi_to(b, phi[i], 2);
      I->src[0] = v[from_left[i]];

      if (i + 1 == NR)
         I->src[1] = agx_uniform(2 * NR, AGX_SIZE_32);
      else if (i >= SAME && i % 30 == 29)
         I->src[1] = agx_immediate(i);
      else
         I->src[1] = v[from_right[i]];
   }

   for (unsigned i = 0; i < NR; ++i)
      agx_unit_test(b, phi[i]);

   if (!(agx_g15_spill() & AGX_G15_SPILL_EDGE))
      GTEST_SKIP() << "AGX_G15_SPILL without edge";

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);

   /* A slot past the allocator's is where a pair is saved */
   EXPECT_EQ(ctx->scratch_size_B > ctx->spill_base_B + ctx->edge_save_slot * 2,
             GetParam());

   for (unsigned side = 0; side < 2; ++side) {
      reg.clear();
      stack.clear();
      read.clear();
      stores = 0;

      run(entry);
      run(side ? right : left);
      run(join);

      EXPECT_GT(stores, 0u);
      ASSERT_EQ(read.size(), 2 * NR);

      for (unsigned i = 0; i < NR; ++i) {
         unsigned lo, hi;

         if (side && i >= SAME && i % 30 == 29 && i + 1 != NR) {
            lo = i;
            hi = 0;
         } else {
            unsigned u = 2 * (side ? from_right[i] : from_left[i]);
            lo = 0x1000 + u;
            hi = lo + 1;
         }

         EXPECT_EQ(read[2 * i], lo) << "side " << side << " phi " << i;
         EXPECT_EQ(read[2 * i + 1], hi) << "side " << side << " phi " << i;
      }
   }
}

INSTANTIATE_TEST_SUITE_P(File, SpillEdge, testing::Bool());
