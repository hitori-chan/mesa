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
      b->shader->out = &info;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   ~LowerUniformSources()
   {
      ralloc_free(mem_ctx);
   }

   void load(unsigned base)
   {
      agx_device_load_to(b, agx_temp(b->shader, AGX_SIZE_32),
                         agx_uniform(base, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 1, 0, 0);
   }

   void store(unsigned base)
   {
      agx_device_store(b, agx_temp(b->shader, AGX_SIZE_32),
                       agx_uniform(base, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I32, 1, 0, 0);
   }

   void atomic(unsigned base)
   {
      agx_atomic_to(b, agx_null(), agx_temp(b->shader, AGX_SIZE_32),
                    agx_uniform(base, AGX_SIZE_64), agx_immediate(0),
                    AGX_ATOMIC_OPC_ADD);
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
   struct agx_shader_info info = {};
};

TEST_F(LowerUniformSources, BaseInPlace)
{
   load(64);
   load(252);
   store(64);
   store(252);
   atomic(64);
   atomic(252);
   EXPECT_EQ(copies(), 0u);
   EXPECT_EQ(info.bases_in_place, 6u);
}

/* The count is of the preamble's: what the entry program loaded is not in it,
 * nor a base that went through a register */
TEST_F(LowerUniformSources, BasesCounted)
{
   load(8);
   load(64);
   load(66);
   EXPECT_EQ(copies(), 1u);
   EXPECT_EQ(info.bases_in_place, 1u);
}

/* A base's field counts 64-bit words: one that begins in the middle of a word
 * is copied, the preamble's and the entry program's alike */
TEST_F(LowerUniformSources, BaseOffAWordCopied)
{
   load(66);
   store(70);
   atomic(74);
   load(10);
   load(22);
   load(402);
   EXPECT_EQ(copies(), 6u);
}

/* A base's field has the whole file, which the pass left at half 255 for the
 * other operands' sake: a load's up to half 504 and a store's up to 276, as
 * far as Apple's programs have them */
TEST_F(LowerUniformSources, HighBaseInPlace)
{
   load(256);
   load(504);
   store(256);
   store(276);
   EXPECT_EQ(copies(), 0u);
   EXPECT_EQ(info.bases_in_place, 4u);
}

/* Past those, and an atomic's from half 256 on, through a register */
TEST_F(LowerUniformSources, HighBasePastApplesCopied)
{
   load(508);
   store(280);
   atomic(256);
   EXPECT_EQ(copies(), 3u);
   EXPECT_EQ(info.bases_in_place, 0u);
}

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

/* A preamble's base is a pushed address, read in place on a word; off a word
 * the field cannot name it, there either */
TEST_F(LowerUniformSources, PreambleBaseOffAWordCopied)
{
   b->shader->is_preamble = true;
   load(180);
   load(182);
   store(186);
   atomic(190);
   EXPECT_EQ(copies(), 3u);
   EXPECT_EQ(info.bases_in_place, 0u);
}

/* The block write's and the image write's base are that field too: in place on
 * a word, through a register off one */
TEST_F(LowerUniformSources, ImageBaseOffAWordCopied)
{
   auto block = [&](unsigned base) {
      agx_block_image_store(b, agx_uniform(base, AGX_SIZE_64),
                            agx_immediate(0), agx_immediate(0),
                            agx_temp(b->shader, AGX_SIZE_32), AGX_FORMAT_I32,
                            AGX_DIM_2D, false);
   };
   auto write = [&](unsigned base) {
      agx_image_write(b, agx_temp(b->shader, AGX_SIZE_32),
                      agx_temp(b->shader, AGX_SIZE_32), agx_zero(),
                      agx_uniform(base, AGX_SIZE_64), agx_immediate(0),
                      AGX_DIM_2D, false);
   };

   block(0);
   block(4);
   write(12);
   EXPECT_EQ(copies(), 0u);

   block(6);
   write(14);
   EXPECT_EQ(copies(), 2u);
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

TEST_F(LowerUniformSources, BaseSwitch)
{
   load(64);
   store(68);
   atomic(72);
   EXPECT_COPIES("-ubase", 3);
}

/* One copy serves the block's loads */
TEST_F(LowerUniformSources, BaseSwitchOnceABlock)
{
   load(256);
   load(256);
   load(260);
   EXPECT_COPIES("-ubase", 2);
}

/* What the entry program loaded was read in place before */
TEST_F(LowerUniformSources, BaseSwitchKeepsPushed)
{
   load(8);
   EXPECT_COPIES("-ubase", 0);
}

/* From half 256 on a pushed base was copied before, each time, and is named
 * now */
TEST_F(LowerUniformSources, BaseSwitchCopiesHighPushed)
{
   key.reserved_preamble = 264;
   load(256);
   load(256);
   store(260);
   EXPECT_COPIES("-ubase", 3);
}

TEST_F(LowerUniformSources, HighPushedBaseInPlace)
{
   key.reserved_preamble = 264;
   load(256);
   store(260);
   EXPECT_EQ(copies(), 0u);
   EXPECT_EQ(info.bases_in_place, 0u);
}
