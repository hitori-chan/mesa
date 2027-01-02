/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */
#include "agx_pack.h"

#pragma once

struct libagx_decompress_images {
   struct agx_texture_packed compressed;
   struct agx_pbe_packed uncompressed;
};
static_assert(sizeof(struct libagx_decompress_images) == 48);

/* G15 indexes tables of 32 B entries: the texture, its uncompressed PBE with
 * the software word a multisampled image's store reads (PBE G15 software
 * MSAA), and the txf sampler its loads fetch with */
struct libagx_decompress_images_g15 {
   struct agx_texture_packed compressed;
   uint32_t pad0[2];
   struct agx_pbe_packed uncompressed;
   uint32_t uncompressed_sw[2];
   struct agx_sampler_packed txf;
   uint32_t pad1[6];
};
static_assert(sizeof(struct libagx_decompress_images_g15) == 96);

/* G15: the side of the view a multisampled image is stored to through */
#define AGX_MS_VIEW_SIZE_LOG2 (14)

struct agx_ms_view_coord {
   uint32_t x, y, layer;
};

/*
 * G15: where in its view (agx_pbe_g15_ms_view) a multisampled image's sample is,
 * by its place in memory from the view's start, counted in samples. The view is
 * an array of single-sampled layers in tiles of a page: the place gives the
 * tile, and its low bits, x's and y's in turn from x's on, the place in there.
 */
static inline struct agx_ms_view_coord
agx_ms_view_coord(uint64_t index_sa, uint32_t sample_size_log2)
{
   uint32_t tile_log2 = 14 - sample_size_log2;
   uint32_t tile_w_log2 = (tile_log2 + 1) >> 1;
   uint32_t tile_h_log2 = tile_log2 >> 1;
   uint32_t row_log2 = AGX_MS_VIEW_SIZE_LOG2 - tile_w_log2;
   uint32_t column_log2 = AGX_MS_VIEW_SIZE_LOG2 - tile_h_log2;

   uint32_t tile = (uint32_t)(index_sa >> tile_log2);
   uint32_t offs = (uint32_t)index_sa & ((1u << tile_log2) - 1);

   /* x's bits in the low half, y's in the high one */
   uint32_t v = (offs & 0x5555) | ((offs & 0xaaaa) << 15);
   v = (v | (v >> 1)) & 0x33333333;
   v = (v | (v >> 2)) & 0x0f0f0f0f;
   v = (v | (v >> 4)) & 0x00ff00ff;

   struct agx_ms_view_coord c;
   c.x = ((tile & ((1u << row_log2) - 1)) << tile_w_log2) + (v & 0xffff);
   c.y = (((tile >> row_log2) & ((1u << column_log2) - 1)) << tile_h_log2) +
         (v >> 16);
   c.layer = tile >> (row_log2 + column_log2);
   return c;
}
