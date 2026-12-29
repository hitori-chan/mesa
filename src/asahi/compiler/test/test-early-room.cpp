/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <vector>
#include "agx_test.h"

#include <gtest/gtest.h>

/* AGX_G15_LAT=raylive: a kernel that the early reads gave a stack is ordered
 * again with less room for them (agx_context.early_less) */
class EarlyRoom : public testing::Test {
 protected:
   ~EarlyRoom()
   {
      ralloc_free(mem_ctx);
   }

   /* The most halves live once a kernel of many reads, each used at once, is
    * ordered. held: what lives over all of them. */
   unsigned most(unsigned less, unsigned held = 0)
   {
      ralloc_free(mem_ctx);
      mem_ctx = ralloc_context(NULL);
      key = {};
      key.dev.gpu_generation = 15;

      agx_builder *b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->early_less = less;

      std::vector<agx_index> over;
      for (unsigned i = 0; i < held; ++i)
         over.push_back(agx_iadd(b, agx_uniform(8 + 2 * i, AGX_SIZE_32),
                                 agx_immediate(1), 0));

      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 60; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_index c[4];

         agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(i), AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *split = agx_split(b, 4, v);
         for (unsigned j = 0; j < 4; ++j) {
            split->dest[j] = c[j] = agx_temp(ctx, AGX_SIZE_32);
            sum = agx_iadd(b, sum, c[j], 0);
         }
      }

      for (agx_index o : over)
         sum = agx_iadd(b, sum, o, 0);
      agx_unit_test(b, sum);

      agx_pressure_schedule(ctx);
      return peak();
   }

   unsigned peak()
   {
      std::vector<unsigned> size(ctx->alloc);
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d)
            size[I->dest[d].value] = agx_index_size_16(I->dest[d]);
      }

      agx_compute_liveness(ctx);
      unsigned most = 0;
      agx_foreach_block(ctx, block) {
         struct u_sparse_bitset live;
         u_sparse_bitset_dup(&live, &block->live_out);

         agx_foreach_instr_in_block_rev(block, I) {
            unsigned sum = 0;
            U_SPARSE_BITSET_FOREACH_SET(&live, i)
               sum += size[i];
            most = MAX2(most, sum);
            agx_liveness_ins_update(&live, I);
         }
         u_sparse_bitset_free(&live);
      }

      return most;
   }

   void *mem_ctx = NULL;
   agx_context *ctx = NULL;
   agx_shader_key key;
   agx_shader_info info = {};
};

TEST_F(EarlyRoom, ReadsTakeWhatIsLeft)
{
   unsigned full = most(0);
   EXPECT_TRUE(ctx->own_fits);
   EXPECT_GT(full, 100u);

   unsigned less = most(32);
   EXPECT_LE(less + 24, full);
   EXPECT_GT(less, 60u);
}

/* A kernel over the registers by itself has a stack whatever the reads do */
TEST_F(EarlyRoom, NothingToGiveBack)
{
   unsigned full = most(0, 100);
   EXPECT_FALSE(ctx->own_fits);
   EXPECT_EQ(most(32, 100), full);
}
