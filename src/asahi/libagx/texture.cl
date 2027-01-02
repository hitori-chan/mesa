/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */
#include "asahi/lib/agx_abi.h"
#include "compiler/libcl/libcl.h"
#include "compiler/shader_enums.h"
#include "compression.h"
#include "libagx_intrinsics.h"
#include <agx_pack.h>

/* The fields the queries read. G15's descriptor keeps the size fields where
 * G13's does, the levels in the extended word (set with several levels or a
 * first level) and the sample count at bits 56:57, where G13 keeps its
 * levels.
 */
struct texture_query {
   uint64_t address;
   uint3 size;
   uint depth_2d_array;
   uint first_level, last_level;
   uint samples;
};

/* A linear or interchange texture of G15 has its stride where the others count
 * their layers: Vulkan has one layer of either
 */
static uint
g15_layers(struct AGX_TEXTURE_G15 d)
{
   return d.layout == AGX_LAYOUT_LINEAR || d.layout == AGX_LAYOUT_INTERCHANGE
             ? 1
             : d.depth;
}

static struct texture_query
unpack_texture_query(constant struct agx_texture_packed *ptr, bool g15)
{
   struct texture_query q;

   if (g15) {
      agx_unpack(NULL, ptr, TEXTURE_G15, d);
      q.address = d.address;
      q.size = (uint3)(d.width, d.height, g15_layers(d));
      q.depth_2d_array = q.size.z;
      q.first_level = d.extended ? d.first_level : 0;
      q.last_level = d.extended ? d.last_level : 0;
      q.samples = d.samples;
   } else {
      agx_unpack(NULL, ptr, TEXTURE, d);
      q.address = d.address;
      q.size = (uint3)(d.width, d.height, d.depth);

      /* Linear 2D arrays are special.
       *
       * TODO: Optimize this, since linear 2D arrays aren't needed for APIs and
       * this just gets used internally for blits.
       */
      q.depth_2d_array =
         d.layout == AGX_LAYOUT_LINEAR ? d.depth_linear : d.depth;
      q.first_level = d.first_level;
      q.last_level = d.last_level;
      q.samples = d.samples;
   }

   return q;
}

uint4
libagx_txs(constant struct agx_texture_packed *ptr, uint16_t lod,
           unsigned nr_comps, enum glsl_sampler_dim dim, bool is_array,
           bool g15)
{
   struct texture_query d = unpack_texture_query(ptr, g15);

   /* From the Vulkan spec:
    *
    *    OpImageQuery*...  return 0 if the bound descriptor is a null descriptor
    */
   if (d.address == AGX_ZERO_PAGE_ADDRESS)
      return 0;

   /* Buffer textures are lowered to 2D so the original size is irrecoverable.
    * Instead, we stash it in the software-defined section, G13's bytes 16-23
    * on G15 too.
    */
   if (dim == GLSL_SAMPLER_DIM_BUF) {
      agx_unpack(NULL, ptr, TEXTURE, sw);
      return (uint4)(sw.buffer_size_sw, 0, 0, 1);
   }

   /* Load standard dimensions */
   uint nr_levels = d.last_level - d.first_level + 1;
   uint4 size = (uint4)(d.size, nr_levels);
   lod += d.first_level;

   if (dim == GLSL_SAMPLER_DIM_2D && is_array)
      size.z = d.depth_2d_array;

   /* 1D Arrays have their second component as the layer count */
   if (dim == GLSL_SAMPLER_DIM_1D && is_array)
      size.y = size.z;

   /* Adjust for LOD, do not adjust array size */
   size.x = max(size.x >> lod, 1u);

   if (nr_comps - (uint)is_array >= 2)
      size.y = max(size.y >> lod, 1u);

   if (nr_comps - (uint)is_array >= 3)
      size.z = max(size.z >> lod, 1u);

   /* Cube maps have equal width and height, we save some instructions by only
    * reading one. Dead code elimination will remove the redundant instructions.
    */
   if (dim == GLSL_SAMPLER_DIM_CUBE)
      size.y = size.x;

   return size;
}

uint
libagx_texture_samples(constant struct agx_texture_packed *ptr, bool g15)
{
   struct texture_query d = unpack_texture_query(ptr, g15);

   /* As above */
   if (d.address == AGX_ZERO_PAGE_ADDRESS)
      return 0;

   /* We may assume the input is multisampled, so just check the samples */
   return (d.samples == AGX_SAMPLE_COUNT_2) ? 2 : 4;
}

/*
 * Fix robustness behaviour of txf with out-of-bounds LOD. The hardware
 * returns the correct out-of-bounds colour for out-of-bounds coordinates,
 * just not LODs. So translate out-of-bounds LOD into an out-of-bounds
 * coordinate to get correct behaviour in 1 instruction.
 *
 * Returns the fixed X-coordinate.
 *
 * TODO: This looks like it might be an erratum workaround on G13 (Apple does
 * it), maybe check if G15 is affected.
 */
uint
libagx_lower_txf_robustness(constant struct agx_texture_packed *ptr,
                            bool check_lod, uint lod, bool check_min_lod,
                            ushort min_lod, bool check_layer, uint layer,
                            uint x)
{
   agx_unpack(NULL, ptr, TEXTURE, d);

   bool valid = true;

   if (check_lod)
      valid &= lod <= (d.last_level - d.first_level);

   if (check_min_lod)
      valid &= lod >= min_lod;

   if (check_layer) {
      bool linear = (d.layout == AGX_LAYOUT_LINEAR);
      valid &= layer < (linear ? d.depth_linear : d.depth);
   }

   /* The maximum tail offset is 0xF so by returning 0xFFF0 for out-of-bounds we
    * stay under 0xFFFF and keep robustness after offsetting.
    */
   return valid ? x : 0xFFF0;
}

/* The channels a G15 descriptor's swizzle makes 1, as bits */
uint
libagx_txf_out_of_bounds_ones_g15(constant struct agx_texture_packed *ptr)
{
   agx_unpack(NULL, ptr, TEXTURE_G15, d);

   return (d.swizzle_r == AGX_CHANNEL_1 ? 1 : 0) |
          (d.swizzle_g == AGX_CHANNEL_1 ? 2 : 0) |
          (d.swizzle_b == AGX_CHANNEL_1 ? 4 : 0) |
          (d.swizzle_a == AGX_CHANNEL_1 ? 8 : 0);
}

/*
 * G15's check for the same, its descriptor laid out differently: the shader
 * fetches with LOD and layer 0 instead and replaces the result
 * (txf_out_of_bounds_g15). A cube's depth counts cubes.
 */
bool
libagx_txf_in_bounds_g15(constant struct agx_texture_packed *ptr,
                         bool check_lod, uint lod, bool check_min_lod,
                         ushort min_lod, bool check_layer, uint layer)
{
   agx_unpack(NULL, ptr, TEXTURE_G15, d);

   bool valid = true;

   if (check_lod)
      valid &= lod <= (d.extended ? d.last_level - d.first_level : 0);

   if (check_min_lod)
      valid &= lod >= min_lod;

   if (check_layer) {
      bool cube = d.dimension == AGX_TEXTURE_DIMENSION_CUBE ||
                  d.dimension == AGX_TEXTURE_DIMENSION_CUBE_ARRAY;
      valid &= layer < (cube ? d.depth * 6 : g15_layers(d));
   }

   return valid;
}

/*
 * Whether a store to this layer may reach the hardware, by the image's PBE. It
 * drops a store past the layers of an image in tiles itself, but not by the
 * whole layer: 32768 and 65536 are layer 0. No image has over 2048. A linear or
 * interchange image has its stride where others count their layers, and one
 * layer.
 */
bool
libagx_store_to_layer_g15(constant struct agx_pbe_packed *ptr, uint layer)
{
   agx_unpack(NULL, ptr, PBE_G15, d);

   bool one =
      d.layout == AGX_LAYOUT_LINEAR || d.layout == AGX_LAYOUT_INTERCHANGE;

   return layer < (one ? 1 : 2048);
}

uint32_t
libagx_twiddle_coordinates(ushort2 coord, uint16_t tile_w_px,
                           uint16_t tile_h_px, uint32_t aligned_width_px)
{
   /* Modulo by the tile width/height to get the offsets within the tile */
   ushort2 tile_mask_vec = (ushort2)(tile_w_px - 1, tile_h_px - 1);
   uint32_t tile_mask = upsample(tile_mask_vec.y, tile_mask_vec.x);
   uint32_t coord_xy = upsample(coord.y, coord.x);
   ushort2 offs_px = as_ushort2(coord_xy & tile_mask);
   uint32_t offset_within_tile_px = nir_interleave(offs_px.x, offs_px.y);

   /* Get the coordinates of the corner of the tile */
   ushort2 tile_px = as_ushort2(coord_xy & ~tile_mask);

   /* tile row start (px) =
    *   (y // tile height) * (# of tiles/row) * (# of pix/tile) =
    *   align_down(y, tile height) / tile height * width_tl *tile width *
    *        tile height =
    *   align_down(y, tile height) * width_tl * tile width
    */
   uint32_t tile_row_start_px = tile_px.y * aligned_width_px;

   /* tile column start (px) =
    *   (x // tile width) * (# of pix/tile) =
    *   align_down(x, tile width) / tile width * tile width * tile height =
    *   align_down(x, tile width) * tile height
    */
   uint32_t tile_col_start_px = tile_px.x * tile_h_px;

   /* Get the total offset */
   return tile_row_start_px + tile_col_start_px + offset_within_tile_px;
}

/* The fields the texel address crawls read. G15's PBE holds the image's VA
 * (the one its texture descriptor holds; a buffer's offset is in it) and the
 * level in the extended word; the software words sit in the slot's fourth
 * word (PBE G15 software). A multisampled image is bound as a view of its
 * samples (agx_pbe_g15_ms_view) with its own software words (PBE G15 software
 * MSAA). Word 4, which the hardware ignores in a buffer's PBE, holds the
 * elements Honeykrisp's view starts after its 16 B aligned address (Gallium's
 * is 0).
 */
struct pbe_query {
   uint64_t buffer;
   uint width, level;
   uint tile_width, tile_height, aligned_width_msaa;
   uint sample_count_log2;
   uint level_offset, buffer_offset;
   uint64_t layer_stride;
};

static struct pbe_query
unpack_pbe_query(constant const struct agx_pbe_packed *ptr, bool g15)
{
   struct pbe_query q;

   if (g15) {
      constant uint8_t *sw_ptr = (constant uint8_t *)ptr + 24;
      agx_unpack(NULL, ptr, PBE_G15, d);
      agx_unpack(NULL, sw_ptr, PBE_G15_SOFTWARE, sw);
      agx_unpack(NULL, sw_ptr, PBE_G15_SOFTWARE_MSAA, ms);
      q.buffer = d.buffer;
      q.width = d.width;
      q.level = d.extended ? d.level : 0;
      q.tile_width = sw.tile_width;
      q.tile_height = sw.tile_height;
      q.aligned_width_msaa = ms.aligned_width;
      q.sample_count_log2 = ms.sample_count_log2;
      q.layer_stride = sw.layer_stride;
      q.level_offset = sw.level_offset;
      q.buffer_offset = ((constant uint32_t *)ptr)[4];
   } else {
      agx_unpack(NULL, ptr, PBE, d);
      q.buffer = d.buffer;
      q.width = d.width;
      q.level = d.level;
      q.tile_width = d.tile_width_sw;
      q.tile_height = d.tile_height_sw;
      q.aligned_width_msaa = d.aligned_width_msaa_sw;
      q.sample_count_log2 = d.sample_count_log2_sw;
      q.layer_stride = d.layer_stride_sw;
      q.level_offset = d.level_offset_sw;
      q.buffer_offset = d.buffer_offset_sw;
   }

   return q;
}

uint64_t
libagx_texel_address(constant const struct agx_pbe_packed *ptr, uint4 coord,
                     uint sample_idx, uint bytes_per_sample_B,
                     enum glsl_sampler_dim dim, bool is_array,
                     bool return_index, bool g15)
{
   struct pbe_query d = unpack_pbe_query(ptr, g15);

   if (dim == GLSL_SAMPLER_DIM_BUF) {
      uint32_t x_el = d.buffer_offset + coord.x;
      return return_index ? coord.x
                          : d.buffer + (uint64_t)(x_el * bytes_per_sample_B);
   }

   /* We do not allow atomics on linear 2D or linear 2D arrays, as there are no
    * known use cases. So we're twiddled in this path, unless we're handling a
    * 1D image which will be always linear, even if it uses a twiddled layout
    * degrading to linear-equivalent 1x1 tiles. (1D uses this path, not the
    * buffer path, for 1D arrays.)
    */
   uint total_px;
   if (dim == GLSL_SAMPLER_DIM_1D) {
      total_px = coord.x;
   } else {
      uint aligned_width_px;
      if (dim == GLSL_SAMPLER_DIM_MS) {
         aligned_width_px = d.aligned_width_msaa;
      } else {
         uint width_px = max(d.width >> d.level, 1u);
         aligned_width_px = align(width_px, d.tile_width);
      }

      total_px =
         libagx_twiddle_coordinates(convert_ushort2(coord.xy), d.tile_width,
                                    d.tile_height, aligned_width_px);
   }

   uint samples_log2 = dim == GLSL_SAMPLER_DIM_MS ? d.sample_count_log2 : 0;
   uint total_sa = (total_px << samples_log2) + sample_idx;

   uint layer = 0;
   if (is_array || dim == GLSL_SAMPLER_DIM_CUBE || dim == GLSL_SAMPLER_DIM_3D)
      layer = coord[dim == GLSL_SAMPLER_DIM_1D ? 1 : 2];

   /* G13's multisampled store, whose linear view counts in 32 bits */
   if (return_index)
      return total_sa + layer * ((uint)d.layer_stride / bytes_per_sample_B);

   /* The layers hold 2^32 texels and more between them, and may be 4 GiB apart:
    * the stride is taken in its units of 128 B, for a multiply of 32 bits */
   uint64_t layer_B = ((uint64_t)layer * (uint)(d.layer_stride >> 7)) << 7;

   return (d.buffer + (dim == GLSL_SAMPLER_DIM_MS ? 0 : d.level_offset)) +
          layer_B + (uint64_t)total_sa * bytes_per_sample_B;
}

/*
 * G15: the coordinates in its view that a multisampled image's store writes a
 * sample at (agx_pbe_g15_ms_view)
 */
uint4
libagx_ms_store_coord_g15(constant const struct agx_pbe_packed *ptr,
                          uint4 coord, uint sample_idx, bool is_array)
{
   constant uint8_t *sw_ptr = (constant uint8_t *)ptr + 24;
   agx_unpack(NULL, sw_ptr, PBE_G15_SOFTWARE_MSAA, d);

   uint px = libagx_twiddle_coordinates(convert_ushort2(coord.xy), d.tile_width,
                                        d.tile_height, d.aligned_width);
   uint64_t index_sa = ((uint64_t)px << d.sample_count_log2) + sample_idx;

   /* No layer is smaller than 128 B, nor a sample larger than 16 B */
   if (is_array)
      index_sa += ((uint64_t)coord.z * (uint32_t)(d.layer_stride >> 7))
                  << (7 - d.sample_size_log2);

   struct agx_ms_view_coord c = agx_ms_view_coord(index_sa, d.sample_size_log2);

   return (uint4)(c.x, c.y, c.layer, 0);
}

/* Buffer texture lowerings */
bool
libagx_texture_is_rgb32(constant struct agx_texture_packed *ptr)
{
   agx_unpack(NULL, ptr, TEXTURE, d);
   return d.channels == AGX_CHANNELS_R32G32B32_EMULATED;
}

uint4
libagx_texture_load_rgb32(constant struct agx_texture_packed *ptr, uint coord,
                          bool is_float)
{
   agx_unpack(NULL, ptr, TEXTURE, d);

   /* This is carefully written to let us do the * 3 with a 32-bit operation but
    * still use the free 64-bit add-extend-shift for the rest.
    */
   uint64_t addr = d.address + ((uint64_t)(coord * 3)) * 4;

   /* vload3: the texel's three words. A uint3 has a uint4's size, so *(uint3 *)
    * may read the word past the texel, past the buffer at its end. */
   uint3 data = vload3(0, (constant uint *)addr);

   return (uint4)(data, is_float ? as_uint(1.0f) : 1);
}

uint
libagx_buffer_texture_offset(constant struct agx_texture_packed *ptr, uint x)
{
   agx_unpack(NULL, ptr, TEXTURE, d);

   return x + d.buffer_offset_sw;
}

uint
libagx_buffer_image_offset(constant struct agx_pbe_packed *ptr, uint x)
{
   agx_unpack(NULL, ptr, PBE, d);

   return x + d.buffer_offset_sw;
}

/*
 * Honeykrisp's G15 sparse texel buffers (hk_descriptor_set.h): the residency
 * code of a view's texel x, 1 where its 16 KiB page (AIL_PAGESIZE) is unbound
 * in its buffer's bitmap, a set bit a page unbound. A texel past the view and
 * a view of a buffer without a bitmap (address 0) read as resident, as the
 * texture unit's fetch of such a linear texture does.
 */
static uint
texel_buffer_unbound(constant struct agx_texture_packed *ptr, uint64_t bitmap,
                     uint64_t head_B, uint texel_B, uint page_mask, uint x)
{
   agx_unpack(NULL, ptr, TEXTURE, sw);

   if (bitmap == 0 || x >= sw.buffer_size_sw)
      return 0;

   uint64_t x_B = head_B + (uint64_t)(x + sw.buffer_offset_sw) * texel_B;
   uint page = (uint)(x_B / 16384) & page_mask;

   return (((constant uint *)bitmap)[page / 32] >> (page % 32)) & 1;
}

uint
libagx_texel_buffer_unbound(constant struct agx_texture_packed *ptr,
                            constant uint64_t *bitmap_ptr,
                            constant uint64_t *view_ptr, uint x)
{
   /* The view's 16 B aligned start in bytes, and its texel size at bit 48 */
   uint64_t view = *view_ptr;

   return texel_buffer_unbound(ptr, *bitmap_ptr, view & BITFIELD64_MASK(48),
                               view >> 48, ~0, x);
}

/* The same for a descriptor heap's, in one word (hk_heap_pack_residency) */
uint
libagx_heap_texel_buffer_unbound(constant struct agx_texture_packed *ptr,
                                 constant uint64_t *word_ptr, uint x)
{
   uint64_t word = *word_ptr;
   uint size = word >> 61;

   return texel_buffer_unbound(ptr, (word & BITFIELD64_MASK(28)) << 14,
                               ((word >> 28) & BITFIELD64_MASK(33)) << 4,
                               size == 5 ? 12 : (1u << size),
                               BITFIELD_MASK(37 - 14), x);
}
