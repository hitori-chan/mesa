/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "agx_test.h"

#include <gtest/gtest.h>

/* What the main program reads in place of the uniforms its preamble wrote, and
 * what still goes through a register, once a block */
class LowerUniformSources : public testing::Test {
 protected:
   LowerUniformSources()
   {
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = 15;
      key.reserved_preamble = 16;

      b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   ~LowerUniformSources()
   {
      ralloc_free(mem_ctx);
   }

   /* rcp, rsqrt, log2 and exp2, each of a uniform of its own */
   void special_functions()
   {
      agx_rcp_to(b, agx_temp(b->shader, AGX_SIZE_32),
                 agx_uniform(64, AGX_SIZE_32));
      agx_rsqrt_to(b, agx_temp(b->shader, AGX_SIZE_32),
                   agx_uniform(66, AGX_SIZE_32));
      agx_log2_to(b, agx_temp(b->shader, AGX_SIZE_32),
                  agx_uniform(68, AGX_SIZE_32));
      agx_exp2_to(b, agx_temp(b->shader, AGX_SIZE_32),
                  agx_uniform(70, AGX_SIZE_32));
   }

   /* The register copies the pass makes */
   unsigned copies()
   {
      unsigned before = 0, after = 0;
      agx_foreach_instr_global(b->shader, I)
         before++;
      agx_lower_uniform_sources(b->shader);
      agx_foreach_instr_global(b->shader, I)
         after++;
      return after - before;
   }

   void *mem_ctx;
   agx_builder *b;
   struct agx_shader_key key = {};
};

TEST_F(LowerUniformSources, SpecialFunctions)
{
   special_functions();
   EXPECT_EQ(copies(), 0u);

   agx_srsqrt_to(b, agx_temp(b->shader, AGX_SIZE_32),
                 agx_uniform(64, AGX_SIZE_32));
   EXPECT_EQ(copies(), 1u);
}

/* An entry program does not read back what it wrote */
TEST_F(LowerUniformSources, PreambleCopies)
{
   b->shader->is_preamble = true;
   special_functions();
   EXPECT_EQ(copies(), 4u);
}

/* AGX_G15_PRE is read once a process: a switch turned off is tried in one of
 * its own, which ends with the number of copies */
#define EXPECT_COPIES(pre, n)                                                  \
   do {                                                                        \
      GTEST_FLAG_SET(death_test_style, "threadsafe");                          \
      EXPECT_EXIT(                                                             \
         {                                                                     \
            setenv("AGX_G15_PRE", pre, 1);                                     \
            exit(copies());                                                    \
         },                                                                    \
         testing::ExitedWithCode(n), "");                                      \
   } while (0)

TEST_F(LowerUniformSources, SpecialFunctionsSwitch)
{
   special_functions();
   EXPECT_COPIES("-usfu", 4);
}
