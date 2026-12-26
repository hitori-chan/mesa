/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <vector>
#include "agx_debug.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* The scheduler and a kill: a quad whose last live pixel a sample_mask kills
 * ends there, so what reads other lanes must stay on its side of it. */
class ScheduleKill : public testing::TestWithParam<unsigned> {
 protected:
   ScheduleKill()
   {
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = GetParam();

      b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_FRAGMENT;
   }

   ~ScheduleKill()
   {
      ralloc_free(mem_ctx);
   }

   agx_index temp(enum agx_size size = AGX_SIZE_32)
   {
      return agx_temp(ctx, size);
   }

   agx_index input(unsigned i)
   {
      agx_index d = temp();
      agx_mov_to(b, d, agx_uniform(2 * i, AGX_SIZE_32));
      return d;
   }

   void kill(unsigned i)
   {
      agx_index mask = temp(AGX_SIZE_16);
      agx_mov_to(b, mask, agx_uniform(64 + i, AGX_SIZE_16));
      agx_sample_mask(b, mask, agx_immediate(0));
   }

   /* The kills and the reads of other lanes, in the block's order */
   std::vector<enum agx_opcode> order()
   {
      std::vector<enum agx_opcode> ops;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_SAMPLE_MASK || I->op == read)
            ops.push_back(I->op);
      }

      return ops;
   }

   /* Reads of lanes before, between and after two kills. What they read lives
    * on and their results are read at the end, so that the order with the
    * fewest registers takes each read as late as it may, and a chain only the
    * last read needs makes it wait */
   void expect_kept(std::function<agx_instr *(agx_index, agx_index)> make)
   {
      agx_index in[4], out[3];
      for (unsigned i = 0; i < 4; ++i)
         in[i] = input(i);

      for (unsigned i = 0; i < 3; ++i) {
         out[i] = temp();
         read = make(out[i], in[i])->op;

         if (i < 2)
            kill(i);
      }

      for (unsigned i = 0; i < 3; ++i) {
         agx_index sum = temp();
         agx_iadd_to(b, sum, in[i], in[3], 0);
         agx_unit_test(b, sum);
      }

      for (unsigned i = 0; i < 3; ++i)
         agx_unit_test(b, out[i]);

      auto was = order();
      ASSERT_EQ(was.size(), 5u);
      agx_validate(ctx, "test");
      agx_pressure_schedule(ctx);
      EXPECT_EQ(order(), was);
   }

   void *mem_ctx;
   struct agx_shader_key key = {};
   agx_builder *b;
   agx_context *ctx;
   enum agx_opcode read;
};

TEST_P(ScheduleKill, Ballot)
{
   expect_kept([&](agx_index d, agx_index s) {
      return agx_icmp_ballot_to(b, d, s, agx_immediate(0), AGX_ICOND_UEQ, true);
   });
}

TEST_P(ScheduleKill, Reduction)
{
   expect_kept([&](agx_index d, agx_index s) {
      return agx_simd_reduce_to(b, d, s, AGX_SIMD_OP_IADD);
   });
}

TEST_P(ScheduleKill, Scan)
{
   expect_kept([&](agx_index d, agx_index s) {
      return agx_simd_prefix_to(b, d, s, AGX_SIMD_OP_IADD);
   });
}

TEST_P(ScheduleKill, Shuffle)
{
   expect_kept([&](agx_index d, agx_index s) {
      return agx_shuffle_to(b, d, s, agx_immediate(3));
   });
}

TEST_P(ScheduleKill, QuadShuffle)
{
   expect_kept([&](agx_index d, agx_index s) {
      return agx_quad_shuffle_xor_to(b, d, s, agx_immediate(1));
   });
}

/* These have the coverage class */
TEST_P(ScheduleKill, Derivative)
{
   expect_kept([&](agx_index d, agx_index s) { return agx_dfdx_to(b, d, s); });
}

TEST_P(ScheduleKill, ActiveLanes)
{
   expect_kept([&](agx_index d, agx_index s) {
      return agx_get_sr_coverage_to(b, d, AGX_SR_IS_ACTIVE_THREAD);
   });
}

INSTANTIATE_TEST_SUITE_P(Generations, ScheduleKill, testing::Values(13u, 15u));
