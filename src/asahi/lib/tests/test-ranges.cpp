/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <gtest/gtest.h>
#include "ranges.h"

#define GiB (1ull << 30)

/* G15 buffers start at 128 GiB (agx_device.c) */
static const uint64_t BUF = 0x2000000000;

static struct range_draw
direct(uint64_t range_B, unsigned index_size_B, uint32_t first)
{
   return {BUF, range_B, first, 3, index_size_B, false};
}

static struct range_draw
indirect(uint64_t range_B, unsigned index_size_B, uint64_t buffer = BUF)
{
   return {buffer, range_B, 0, 0, index_size_B, true};
}

/* A range of 4 GiB was 0 in 32 bits: every index read as 0 */
TEST(Ranges, IndexListSize)
{
   EXPECT_EQ(index_list_size(direct(12, 4, 0)), 8);
   EXPECT_EQ(index_list_size(direct(4 * GiB - 4, 4, 0)), 0xfffffff8);
   EXPECT_EQ(index_list_size(direct(4 * GiB, 4, 0)), 0xfffffffc);
   EXPECT_EQ(index_list_size(direct(4 * GiB + 12, 4, 0)), 0xfffffffc);

   /* From the first index on */
   EXPECT_EQ(index_list_size(direct(4 * GiB + 12, 4, 1u << 30)), 8);
   EXPECT_EQ(index_list_size(direct(16 * GiB, 4, 0xfffffffd)), 8);

   /* Both ends inside a word */
   EXPECT_EQ(index_list_size(direct(4 * GiB + 3, 1, 1)), 0xfffffffc);
}

TEST(Ranges, IndirectIndices)
{
   EXPECT_TRUE(index_range_fits(indirect(4 * GiB, 4)));
   EXPECT_FALSE(index_range_fits(indirect(4 * GiB + 4, 4)));
   EXPECT_TRUE(index_range_fits(indirect(4 * GiB - 2, 2, BUF + 2)));
   EXPECT_FALSE(index_range_fits(indirect(4 * GiB, 2, BUF + 2)));
   EXPECT_EQ(index_list_size(indirect(4 * GiB - 2, 2, BUF + 2)), 0xfffffffc);

   /* A direct draw's count from its first index */
   EXPECT_TRUE(index_range_fits(direct(16 * GiB, 4, 0)));
}

TEST(Ranges, IndexCount)
{
   EXPECT_EQ(index_range_el(direct(4 * GiB, 4, 0)), 1u << 30);
   EXPECT_EQ(index_range_el(direct(4 * GiB + 12, 4, 1u << 30)), 3);
   EXPECT_EQ(index_range_el(direct(4 * GiB, 1, 0)), UINT32_MAX);

   EXPECT_EQ(buffer_range_el(4 * GiB, 1), UINT32_MAX);
   EXPECT_EQ(buffer_range_el(8 * GiB, 2), UINT32_MAX);
   EXPECT_EQ(buffer_range_el(4 * GiB, 2), 1u << 31);
}

/* An index past its buffer reads as 0, and a point or a line there is drawn */
TEST(Ranges, RobustIndexCount)
{
   EXPECT_EQ(robust_points(100, 1), 100);
   EXPECT_EQ(robust_lines(100, 1), 100);
   EXPECT_EQ(robust_points(UINT32_MAX, 1), UINT32_MAX);

   EXPECT_EQ(robust_strip(100, 1), 33);
   EXPECT_EQ(robust_strip(20, 1), 20);
   EXPECT_EQ(robust_strip(UINT32_MAX, UINT32_MAX - 8), UINT32_MAX);
}

/* Transform feedback has two reports a query, the statistics eleven */
TEST(Ranges, QueryReports)
{
   EXPECT_EQ(query_first_report(3, 2), 6);
   EXPECT_EQ(query_first_report(1u << 31, 2), 1ull << 32);
   EXPECT_EQ(query_first_report(UINT32_MAX, 11), UINT32_MAX * 11ull);
}

/* Bytes: a block of more has its 4 GiB earlier */
TEST(Ranges, CopyParts)
{
   EXPECT_EQ(copy_parts(1, 1, 1, 1, 1), 1);
   EXPECT_EQ(copy_parts(16384, 16384, 15, 16384, 1u << 28), 1);
   EXPECT_EQ(copy_parts(16384, 16384, 16, 16384, 1u << 28), 1);
   EXPECT_EQ(copy_parts(16384, 16384, 2048, 16384, 1u << 28), 128);

   /* Rows 1 GiB apart, then layers 4 GiB apart, then both */
   EXPECT_EQ(copy_parts(8, 4, 1, 1u << 30, 4 * GiB), 1);
   EXPECT_EQ(copy_parts(8, 5, 1, 1u << 30, 5 * GiB), 2);
   EXPECT_EQ(copy_parts(8, 3, 2, 65536, 4 * GiB), 2);
   EXPECT_EQ(copy_parts(8, 9, 3, 1u << 30, 16 * GiB), 9);
   EXPECT_EQ(copy_parts(8, 2, 1, UINT32_MAX, 8 * GiB), 2);
}

TEST(Ranges, VertexClamp)
{
   bool zeros;

   EXPECT_EQ(vbo_clamp(4 * GiB, 16, 16, 0, &zeros), (1u << 28) - 1);
   EXPECT_FALSE(zeros);

   EXPECT_EQ(vbo_clamp(4 * GiB + 32, 4, 32, 12, &zeros), 1u << 27);
   EXPECT_FALSE(zeros);

   /* More vertices than an index counts */
   EXPECT_EQ(vbo_clamp(16 * GiB, 1, 1, 0, &zeros), UINT32_MAX);
   EXPECT_FALSE(zeros);

   EXPECT_EQ(vbo_clamp(8, 16, 16, 0, &zeros), 0);
   EXPECT_TRUE(zeros);
}

/* A linear 2D view had 2^28 samples: more rows spilt into its other fields */
TEST(Ranges, MultisampledView)
{
   const enum pipe_format formats[] = {
      PIPE_FORMAT_R8_UINT, PIPE_FORMAT_R16_UINT, PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32B32A32_UINT};

   for (enum pipe_format f : formats) {
      EXPECT_TRUE(ms_view_reaches(f, 1, 1, 1, 2));
      EXPECT_TRUE(ms_view_reaches(f, 1, 16384, 1, 2));
      EXPECT_TRUE(ms_view_reaches(f, 100, 300, 5, 4));
      EXPECT_TRUE(ms_view_reaches(f, 8192, 8192, 1, 4));
      EXPECT_TRUE(ms_view_reaches(f, 8192, 8192, 3, 4));
      EXPECT_TRUE(ms_view_reaches(f, 4096, 4096, 9, 2));
      EXPECT_TRUE(ms_view_reaches(f, 16384, 16384, 1, 2));
      EXPECT_TRUE(ms_view_reaches(f, 16384, 16384, 2, 4));
      EXPECT_TRUE(ms_view_reaches(f, 16384, 16, 2048, 4));
   }
}
