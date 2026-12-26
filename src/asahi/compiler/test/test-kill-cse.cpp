/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* A read of other lanes from before a kill does not stand for one after it:
 * the later one no longer finds the lanes of a quad that the kill ended. */
class KillCSE : public testing::Test {
 protected:
   KillCSE()
   {
      glsl_type_singleton_init_or_ref();
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = 15;

      b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
   }

   ~KillCSE()
   {
      ralloc_free(mem_ctx);
      glsl_type_singleton_decref();
   }

   /* The reads that are still used, of two alike with a kill between or not */
   unsigned left(std::function<agx_instr *(agx_index)> make, bool kill)
   {
      agx_index out[2];
      enum agx_opcode op = AGX_OPCODE_PHI;

      for (unsigned i = 0; i < 2; ++i) {
         if (i == 1 && kill) {
            agx_sample_mask(b, agx_uniform(8, AGX_SIZE_16), agx_immediate(0));
         }

         out[i] = agx_temp(b->shader, AGX_SIZE_32);
         op = make(out[i])->op;
      }

      agx_unit_test(b, out[0]);
      agx_unit_test(b, out[1]);

      agx_opt_cse(b->shader);
      agx_dce(b->shader, true);

      unsigned n = 0;
      agx_foreach_instr_global(b->shader, I)
         n += I->op == op;
      return n;
   }

   /* The same in NIR, the kill any of those that a discard is lowered to */
   unsigned left_nir(std::function<void(nir_builder *)> kill)
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "kill cse");

      nir_def *was = nir_ballot(&nb, 1, 32, nir_imm_true(&nb));
      kill(&nb);
      nir_def *now = nir_ballot(&nb, 1, 32, nir_imm_true(&nb));
      nir_unit_test_output(&nb, was, .base = 0);
      nir_unit_test_output(&nb, now, .base = 4);

      nir_opt_cse(nb.shader);

      unsigned n = 0;
      nir_foreach_block(block, nb.impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_ballot;
         }
      }

      ralloc_free(nb.shader);
      return n;
   }

   void *mem_ctx;
   struct agx_shader_key key = {};
   agx_builder *b;
};

TEST_F(KillCSE, Ballot)
{
   auto ballot = [&](agx_index d) {
      return agx_icmp_ballot_to(b, d, agx_uniform(0, AGX_SIZE_32),
                                agx_immediate(0), AGX_ICOND_UEQ, true);
   };

   EXPECT_EQ(left(ballot, true), 2u);
}

TEST_F(KillCSE, BallotNoKill)
{
   auto ballot = [&](agx_index d) {
      return agx_icmp_ballot_to(b, d, agx_uniform(0, AGX_SIZE_32),
                                agx_immediate(0), AGX_ICOND_UEQ, true);
   };

   EXPECT_EQ(left(ballot, false), 1u);
}

TEST_F(KillCSE, Reduction)
{
   auto reduce = [&](agx_index d) {
      return agx_simd_reduce_to(b, d, agx_uniform(0, AGX_SIZE_32),
                                AGX_SIMD_OP_IADD);
   };

   EXPECT_EQ(left(reduce, true), 2u);
}

TEST_F(KillCSE, Shuffle)
{
   auto shuffle = [&](agx_index d) {
      return agx_shuffle_to(b, d, agx_uniform(0, AGX_SIZE_32),
                            agx_immediate(3));
   };

   EXPECT_EQ(left(shuffle, true), 2u);
}

/* Arithmetic is the same on both sides */
TEST_F(KillCSE, Arithmetic)
{
   auto add = [&](agx_index d) {
      return agx_iadd_to(b, d, agx_uniform(0, AGX_SIZE_32), agx_immediate(3),
                         0);
   };

   EXPECT_EQ(left(add, true), 1u);
}

TEST_F(KillCSE, NIR)
{
   EXPECT_EQ(left_nir([](nir_builder *) {}), 1u);

   EXPECT_EQ(left_nir([](nir_builder *nb) {
                nir_demote_samples(nb, nir_imm_intN_t(nb, 0xff, 16));
             }),
             2u);

   EXPECT_EQ(left_nir([](nir_builder *nb) {
                nir_sample_mask_agx(nb, nir_imm_intN_t(nb, 0xff, 16),
                                    nir_imm_intN_t(nb, 0, 16));
             }),
             2u);
}
