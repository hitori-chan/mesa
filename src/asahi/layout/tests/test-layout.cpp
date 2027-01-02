/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "layout.h"

TEST(Cubemap, Nonmipmapped)
{
   struct ail_layout layout = {
      .width_px = 512,
      .height_px = 512,
      .depth_px = 6,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, ALIGN_POT(512 * 512 * 4, 0x4000));
   EXPECT_EQ(layout.size_B, ALIGN_POT(512 * 512 * 4 * 6, 0x4000));
}

TEST(Cubemap, RoundsToOnePage)
{
   struct ail_layout layout = {
      .width_px = 63,
      .height_px = 63,
      .depth_px = 6,
      .sample_count_sa = 1,
      .levels = 6,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_FLOAT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.level_offsets_B[0], 0);
   EXPECT_EQ(layout.level_offsets_B[1], 0x4000);
   EXPECT_EQ(layout.level_offsets_B[2], 0x5000);
   EXPECT_EQ(layout.level_offsets_B[3], 0x5400);
   EXPECT_EQ(layout.level_offsets_B[4], 0x5500);
   EXPECT_TRUE(layout.page_aligned_layers);
   EXPECT_EQ(layout.layer_stride_B, 0x8000);
   EXPECT_EQ(layout.size_B, 0x30000);
}

TEST(Linear, SmokeTestBuffer)
{
   struct ail_layout layout = {
      .width_px = 81946,
      .height_px = 1,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_LINEAR,
      .format = PIPE_FORMAT_R8_UINT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.size_B, ALIGN_POT(81946, AIL_CACHELINE));
}

TEST(Miptree, AllMipLevels)
{
   struct ail_layout layout = {
      .width_px = 1024,
      .height_px = 1024,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 11,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UINT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.size_B, 0x555680);
   EXPECT_EQ(layout.sparse_folios_per_layer, 2);
   EXPECT_EQ(layout.sparse_table_size_B, 0x1000);
}

TEST(Miptree, SomeMipLevels)
{
   struct ail_layout layout = {
      .width_px = 1024,
      .height_px = 1024,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 4,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UINT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.size_B, 0x555680);
   EXPECT_EQ(layout.sparse_folios_per_layer, 2);
   EXPECT_EQ(layout.sparse_table_size_B, 0x1000);
}

TEST(Miptree, SmallPartialMiptree2DArray)
{
   struct ail_layout layout = {
      .width_px = 32,
      .height_px = 16,
      .depth_px = 64,
      .sample_count_sa = 1,
      .levels = 4,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_FLOAT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, 0xc00);
   EXPECT_EQ(layout.size_B, 0x30000);
   EXPECT_EQ(layout.sparse_folios_per_layer, 1);
   EXPECT_EQ(layout.sparse_table_size_B, 0x20000);
}

TEST(Miptree, SmallPartialMiptree3D)
{
   struct ail_layout layout = {
      .width_px = 32,
      .height_px = 16,
      .depth_px = 64,
      .sample_count_sa = 1,
      .levels = 4,
      .mipmapped_z = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_FLOAT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, 0xc80);
   EXPECT_EQ(layout.size_B, 0x32000);
   EXPECT_EQ(layout.sparse_folios_per_layer, 1);
   EXPECT_EQ(layout.sparse_table_size_B, 0x20000);
}

/* A sparse array's tile address past 4 GiB: hk binds its pages there */
TEST(Sparse, TwiddledBlockPast4GiB)
{
   struct ail_layout layout = {
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 8,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, 1ull << 30);
   EXPECT_EQ(ail_get_twiddled_block_B(&layout, 0, 0, 0, 5), 5ull << 30);
   EXPECT_EQ(ail_get_twiddled_block_B(&layout, 0, 128, 128, 7),
             (7ull << 30) + ail_get_twiddled_block_B(&layout, 0, 128, 128, 0));
   EXPECT_EQ(ail_bytes_to_pages(5ull << 30), (5ull << 30) / AIL_PAGESIZE);
}

/* A layer of 4 GiB or more: its size and its levels' offsets in 64 bits */
TEST(Miptree, LayerPast4GiB)
{
   struct ail_layout layout = {
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };

   ail_make_miptree(&layout);
   EXPECT_EQ(layout.size_B, 1ull << 32);
   EXPECT_EQ(ail_get_level_size_B(&layout, 0), 1ull << 32);

   layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 2,
      .sample_count_sa = 1,
      .levels = 15,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };

   ail_make_miptree(&layout);
   EXPECT_EQ(ail_get_level_offset_B(&layout, 1), 1ull << 32);
   EXPECT_GT(layout.layer_stride_B, 1ull << 32);
   EXPECT_EQ(ail_get_layer_offset_B(&layout, 1), layout.layer_stride_B);
   EXPECT_EQ(layout.size_B, 2 * layout.layer_stride_B);
}

/* The metadata follows the pixels, 4 GiB of them or more too */
TEST(Miptree, MetadataPast4GiB)
{
   struct ail_layout layout = {
      .width_px = 8192,
      .height_px = 8192,
      .depth_px = 5,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };

   ail_make_miptree(&layout);
   EXPECT_EQ(layout.metadata_offset_B, 5ull << 30);
   EXPECT_GT(layout.size_B, layout.metadata_offset_B);
}
