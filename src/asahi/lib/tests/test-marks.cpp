/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <random>
#include "agx_marks.h"

#include <gtest/gtest.h>

/*
 * Two images laid over one another alike, and what the GPU does to each of
 * their blocks: its mark, how its texels are laid out, and what they hold. A
 * read must find the last write, unless the contents were discarded since.
 */
namespace {

struct block {
   bool marked = false, compressed = false;
   bool undefined = true;
   unsigned holds = 0, expects = 0;
};

struct options {
   /* Of 100 steps, how many are a shader's writes, discards, clears */
   unsigned writes, discards, clears;
};

class Marks : public testing::Test {
 protected:
   void restart(unsigned seed)
   {
      rng.seed(seed);
      marks = {};
      for (agx_marks_image &i : images)
         i = {};
      for (block &b : blocks)
         b = {};
      renders = stored_compressed = decompressed = filled = 0;
   }

   unsigned rnd(unsigned n)
   {
      return rng() % n;
   }

   void put(block &b, bool compressed)
   {
      b.compressed = compressed;
      b.undefined = false;
      b.holds = b.expects = ++version;
   }

   void work(agx_marks_work w)
   {
      for (block &b : blocks) {
         /* What is laid out as its mark does not say is lost */
         if (w == AGX_MARKS_DECOMPRESS && b.marked) {
            if (!b.compressed)
               b.holds = 0;
            b.compressed = false;
         }
         if (w != AGX_MARKS_NOTHING)
            b.marked = false;
      }

      decompressed += w == AGX_MARKS_DECOMPRESS;
      filled += w == AGX_MARKS_FILL;
   }

   void transition(agx_marks_image &i, bool to_raw, agx_marks_contents c)
   {
      work(agx_marks_transition(&marks, &i, to_raw, c));

      for (block &b : blocks) {
         if (c == AGX_MARKS_DISCARDED)
            b.undefined = true;
         if (c == AGX_MARKS_MEMORY)
            put(b, false);
      }
   }

   /* Some of the blocks, as a small render area or an empty tile leaves the
    * others alone */
   void render(agx_marks_image &i, bool counts = true)
   {
      const bool plain = agx_marks_render(&marks, &i, counts);

      for (block &b : blocks) {
         if (rnd(4)) {
            b.marked |= !plain;
            put(b, !plain);
         }
      }

      renders++;
      stored_compressed += !plain;
   }

   void shader_write(agx_marks_image &i)
   {
      if (!i.raw)
         transition(i, true, AGX_MARKS_KEPT);

      put(blocks[rnd(BLOCKS)], false);
   }

   /* vkCmdClearColorImage: plain texels everywhere */
   void clear()
   {
      work(agx_marks_make_plain(&marks, AGX_MARKS_DISCARDED));

      for (block &b : blocks)
         put(b, false);
   }

   bool right()
   {
      for (const block &b : blocks) {
         if (b.marked && marks.raw)
            return false;
         if (!b.undefined &&
             (b.marked != b.compressed || b.holds != b.expects))
            return false;
      }

      return true;
   }

   void step(options o)
   {
      agx_marks_image &i = images[rnd(2)];
      const unsigned what = rnd(100);

      if (what < o.writes)
         shader_write(i);
      else if (what < o.writes + o.discards)
         transition(i, rnd(2), rnd(8) ? AGX_MARKS_DISCARDED : AGX_MARKS_MEMORY);
      else if (what < o.writes + o.discards + o.clears)
         clear();
      else if (i.raw && rnd(4))
         transition(i, false, AGX_MARKS_KEPT);
      else
         render(i, rnd(2));
   }

   static constexpr unsigned BLOCKS = 6;

   std::mt19937 rng;
   agx_marks marks;
   agx_marks_image images[2];
   block blocks[BLOCKS];
   unsigned version = 0;
   unsigned renders, stored_compressed, decompressed, filled;
};

TEST_F(Marks, ReadsFindTheLastWrite)
{
   unsigned all_compressed = 0, all_decompressed = 0, all_filled = 0;

   for (unsigned seed = 0; seed < 2000; ++seed) {
      restart(seed);
      images[0].always = images[0].compresses = seed & 1;

      const options o = {
         .writes = seed % 7 * 5,
         .discards = seed % 3 * 10,
         .clears = seed % 5,
      };

      for (unsigned i = 0; i < 2000; ++i) {
         step(o);
         ASSERT_TRUE(right()) << "seed " << seed << ", step " << i;
      }

      all_compressed += stored_compressed;
      all_decompressed += decompressed;
      all_filled += filled;
   }

   EXPECT_GT(all_compressed, 1000);
   EXPECT_GT(all_decompressed, 1000);
   EXPECT_GT(all_filled, 1000);
}

/* One image rests where shaders may write it, with no barrier when they do:
 * the other's renders leave the marks alone */
TEST_F(Marks, ATwinInARawLayout)
{
   restart(0);
   images[0].always = images[0].compresses = true;

   render(images[0]);
   EXPECT_EQ(stored_compressed, 1);

   transition(images[1], true, AGX_MARKS_KEPT);
   EXPECT_EQ(decompressed, 1);

   render(images[0]);
   EXPECT_EQ(stored_compressed, 1);
   shader_write(images[1]);
   EXPECT_TRUE(right());

   agx_marks_leave(&marks, &images[1]);
   render(images[0]);
   EXPECT_EQ(stored_compressed, 2);
}

/* A frame: a render, then its texels in a shader's hands every so often */
TEST_F(Marks, CompressesWhatSeldomReturns)
{
   for (unsigned renders_a_return : {1, 4, 7, 8, 16, 1000}) {
      restart(0);

      for (unsigned i = 0; i < 1000; ++i) {
         render(images[0]);

         if ((i + 1) % renders_a_return == 0) {
            shader_write(images[0]);
            transition(images[0], false, AGX_MARKS_KEPT);
         }
         ASSERT_TRUE(right());
      }

      EXPECT_EQ(images[0].compresses, renders_a_return >= 8);
      if (renders_a_return >= 8)
         EXPECT_GT(stored_compressed, 900);
      else
         EXPECT_EQ(stored_compressed + decompressed, 0);
   }
}

/* A render suspended and resumed is one: four for each return are too few,
 * though each has two parts */
TEST_F(Marks, ARenderInPartsCountsOnce)
{
   for (unsigned renders_a_return : {4, 8}) {
      restart(0);

      for (unsigned i = 0; i < 1000; ++i) {
         render(images[0]);
         render(images[0], false);

         if ((i + 1) % renders_a_return == 0) {
            shader_write(images[0]);
            transition(images[0], false, AGX_MARKS_KEPT);
         }
         ASSERT_TRUE(right());
      }

      EXPECT_EQ(images[0].compresses, renders_a_return == 8);
   }
}

/* What a frame discards before a shader writes it is no return */
TEST_F(Marks, ADiscardIsNoReturn)
{
   restart(0);

   for (unsigned i = 0; i < 1000; ++i) {
      transition(images[0], false, AGX_MARKS_DISCARDED);
      render(images[0]);
      transition(images[0], false, AGX_MARKS_DISCARDED);
      transition(images[0], true, AGX_MARKS_KEPT);
      shader_write(images[0]);
      ASSERT_TRUE(right());
   }

   EXPECT_TRUE(images[0].compresses);
   EXPECT_EQ(decompressed, 0);
   EXPECT_GT(filled, 900);
}

} /* namespace */
