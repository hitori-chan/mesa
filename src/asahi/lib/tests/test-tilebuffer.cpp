/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/format/u_format.h"
#include "agx_tilebuffer.h"

#include <gtest/gtest.h>

struct test {
   const char *name;
   uint8_t nr_samples;
   enum pipe_format formats[8];
   struct agx_tilebuffer_layout layout;
   uint32_t total_size;
};

/* clang-format off */
struct test tests[] = {
   {
      "Simple test",
      1,
      { PIPE_FORMAT_R8G8B8A8_UNORM },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      8192
   },
   {
      "MSAA 2x",
      2,
      { PIPE_FORMAT_R8G8B8A8_UNORM },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 2,
         .tile_size = 32 * 32,
      },
      16384
   },
   {
      "MSAA 4x",
      4,
      { PIPE_FORMAT_R8G8B8A8_UNORM },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 4,
         .tile_size = 32 * 16,
      },
      16384
   },
   {
      "MRT",
      1,
      {
         PIPE_FORMAT_R16_SINT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R8_SINT,
         PIPE_FORMAT_R32G32_SINT,
      },
      {
         ._offset_B = { 16, 0, 18, 8 },
         .sample_size_B = 24,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      24576
   },
   {
      "MRT with MSAA 2x",
      2,
      {
         PIPE_FORMAT_R16_SINT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R8_SINT,
         PIPE_FORMAT_R32G32_SINT,
      },
      {
         ._offset_B = { 16, 0, 18, 8 },
         .sample_size_B = 24,
         .nr_samples = 2,
         .tile_size = 32 * 16,
      },
      24576
   },
   {
      "MRT with MSAA 4x",
      4,
      {
         PIPE_FORMAT_R16_SINT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R8_SINT,
         PIPE_FORMAT_R32G32_SINT,
      },
      {
         ._offset_B = { 16, 0, 18, 8 },
         .sample_size_B = 24,
         .nr_samples = 4,
         .tile_size = 16 * 16,
      },
      24576
   },
   {
      "MRT test requiring 2 alignment on the second RT",
      1,
      { PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R16G16_SNORM },
      {
         ._offset_B = { 4, 0 },
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      8192
   },
   {
      "Simple MRT test requiring 4 alignment on the second RT",
      1,
      { PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM },
      {
         ._offset_B = { 4, 0 },
         .sample_size_B = 8,
         .nr_samples = 1,
         .tile_size = 32 * 32,
      },
      8192
   },
   {
      "MRT test that requires spilling to consider alignment requirements",
      4,
      {
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32_FLOAT,
      },
      {
         .spilled = { false, false, false, false, false, false, true, true },
         ._offset_B = { 0, 4, 8, 12, 16, 20, 0, 0},
         .sample_size_B = 24,
         .nr_samples = 4,
         .tile_size = 16 * 16,
      },
      24576
   },
   /* G15: the tile from the sample count, halved while over 32 KiB down to
    * 16x16, up to 128 B a sample */
   {
      "G15 MSAA 4x",
      4,
      {
         PIPE_FORMAT_R8G8B8A8_UNORM,
      },
      {
         ._offset_B = { 0 },
         .sample_size_B = 8,
         .nr_samples = 4,
         .g15 = true,
         .tile_size = 32 * 16,
      },
      16384
   },
   {
      "G15 six RGBA16F",
      1,
      {
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R16G16B16A16_FLOAT,
      },
      {
         ._offset_B = { 0, 8, 16, 24, 32, 40 },
         .sample_size_B = 48,
         .nr_samples = 1,
         .g15 = true,
         .tile_size = 32 * 16,
      },
      24576
   },
   {
      "G15 two RGBA32F at 2x, Metal's 64 KiB tile halved",
      2,
      {
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
      },
      {
         ._offset_B = { 0, 16 },
         .sample_size_B = 32,
         .nr_samples = 2,
         .g15 = true,
         .tile_size = 32 * 16,
      },
      32768
   },
   {
      "G15 eight RGBA32F",
      1,
      {
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
      },
      {
         ._offset_B = { 0, 16, 32, 48, 64, 80, 96, 112 },
         .sample_size_B = 128,
         .nr_samples = 1,
         .g15 = true,
         .tile_size = 16 * 16,
      },
      32768
   },
   {
      "G15 eight RGBA32F at 2x",
      2,
      {
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
      },
      {
         ._offset_B = { 0, 16, 32, 48, 64, 80, 96, 112 },
         .sample_size_B = 128,
         .nr_samples = 2,
         .g15 = true,
         .tile_size = 16 * 16,
      },
      65536
   },
   {
      "G15 eight RGBA32F at 4x",
      4,
      {
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
      },
      {
         ._offset_B = { 0, 16, 32, 48, 64, 80, 96, 112 },
         .sample_size_B = 128,
         .nr_samples = 4,
         .g15 = true,
         .tile_size = 16 * 16,
      },
      131072
   }
};
/* clang-format on */

TEST(Tilebuffer, Layouts)
{
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      unsigned nr_cbufs;

      for (nr_cbufs = 0; nr_cbufs < ARRAY_SIZE(tests[i].formats) &&
                         tests[i].formats[nr_cbufs] != PIPE_FORMAT_NONE;
           ++nr_cbufs)
         ;

      struct agx_tilebuffer_layout actual = agx_build_tilebuffer_layout(
         tests[i].formats, nr_cbufs, tests[i].nr_samples, false,
         tests[i].layout.g15);

      ASSERT_EQ(tests[i].layout.sample_size_B, actual.sample_size_B)
         << tests[i].name;
      ASSERT_EQ(tests[i].layout.nr_samples, actual.nr_samples) << tests[i].name;
      ASSERT_EQ(tests[i].layout.tile_size, actual.tile_size) << tests[i].name;
      ASSERT_EQ(tests[i].total_size, agx_tilebuffer_total_size(&tests[i].layout))
         << tests[i].name;

      for (unsigned j = 0; j < 8; ++j) {
         ASSERT_EQ(tests[i].layout._offset_B[j], actual._offset_B[j])
            << tests[i].name << ", render target " << j;
         ASSERT_EQ(tests[i].layout.spilled[j], actual.spilled[j])
            << tests[i].name << ", render target " << j;
      }
   }
}

/* agx_tilebuffer_mark_units: `written` is a nibble a render target */
static uint32_t
mark(std::initializer_list<enum pipe_format> formats, uint32_t written,
     bool split)
{
   struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout(
      formats.begin(), formats.size(), 1, false, true);

   bool actual;
   uint32_t word = agx_tilebuffer_mark_units(&tib, written, &actual);
   EXPECT_EQ(actual, split) << std::hex << written;
   return word;
}

/* What Metal's driver sent for five BGRA8 targets on macOS 27.2.1 */
TEST(Tilebuffer, MarksAsMetalCaptured)
{
   const enum pipe_format f = PIPE_FORMAT_B8G8R8A8_UNORM;

   EXPECT_EQ(mark({f, f, f, f, f}, 0x77777, false), 0x036dbu);
   EXPECT_EQ(mark({f, f, f, f, f}, 0x07777, false), 0x006dbu);
   EXPECT_EQ(mark({f, f, f, f, f}, 0x11111, false), 0x01249u);
   EXPECT_EQ(mark({f, f, f, f, f}, 0x88888, false), 0x1c924u);
   EXPECT_EQ(mark({f, f, f, f, f}, 0x22222, true), 0x02492u);
   EXPECT_EQ(mark({f, f, f, f, f}, 0x44444, true), 0x02492u);
   EXPECT_EQ(mark({f, f, f, f, f}, 0x33333, true), 0x036dbu);
   EXPECT_EQ(mark({f}, 0xf, false), 0x1ffffu);
}

/* The other levels, by the same function's code (agxsGetShaderPassInfo) */
TEST(Tilebuffer, MarksMergeUntilTheyFit)
{
   const enum pipe_format none = PIPE_FORMAT_NONE;
   const enum pipe_format r = PIPE_FORMAT_R32_FLOAT;
   const enum pipe_format rg = PIPE_FORMAT_R8G8_UNORM;
   const enum pipe_format rgb = PIPE_FORMAT_R11G11B10_FLOAT;
   const enum pipe_format rgba = PIPE_FORMAT_R16G16B16A16_FLOAT;

   EXPECT_EQ(mark({}, 0, false), 0u);
   EXPECT_EQ(mark({rgba, rgba}, 0, false), 0u);

   /* 0: a component each, in the targets' order, over a hole */
   EXPECT_EQ(mark({rgba}, 0x7, false), 0x7u);
   EXPECT_EQ(mark({r, none, rg, rgba}, 0x0301, false), 0x7u);
   EXPECT_EQ(mark({r, none, rg, rgba}, 0xf001, false), 0x1fff9u);

   /* 1: Elden Ring's G-buffer, its first three targets of five */
   EXPECT_EQ(mark({PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
                   PIPE_FORMAT_R8G8B8A8_SRGB, rg, rgba},
                  0x00fff, false),
             0x1ffu);

   /* 2 */
   EXPECT_EQ(mark({rgb, rgb, rgb, rgb, rgb, rgb}, 0x000777, false), 0x3fu);
   EXPECT_EQ(mark({rgb, rgb, rgb, rgb, rgb, rgb}, 0x333333, true), 0x1ffffu);

   /* 3 */
   EXPECT_EQ(mark({rgba, rgba, rgba, rgba, rgba, rgba, rgba, rgba}, 0x77777777,
                  false),
             0x5555u);
   EXPECT_EQ(mark({rgba, rgba, rgba, rgba, rgba, rgba, rgba, rgba}, 0x0000ffff,
                  false),
             0xffu);
   EXPECT_EQ(mark({rgba, rgba, rgba, rgba, rgba, rgba, rgba, rgba}, 0x00000001,
                  true),
             0x1u);
}
