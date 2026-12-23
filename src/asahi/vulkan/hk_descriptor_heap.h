/*
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "hk_descriptor_set.h"
#include "vk_sampler.h"

/*
 * VK_EXT_descriptor_heap on G15.
 *
 * G15's texture instructions index a table of 32 B entries at a uniform pair,
 * for the texture and for the sampler alike (hk_descriptor_set.h), so a heap
 * is such a table: the shader's byte offset over 32 is the entry's index. The
 * application writes and copies descriptors in its own memory, and a shader
 * reads nothing of the driver's but the two heap addresses in the root table
 * (HK_HEAP_RESOURCE, HK_HEAP_SAMPLER) and the constants below.
 *
 * The layouts are the heaps' own. The extension caps a sampler at 32 B and an
 * image or a texel buffer at 64 B, less than the sets' take, as those hold a
 * fetch's sampler and a sampler's sRGB twin.
 */
#define HK_HEAP_ENTRY_B   32
#define HK_HEAP_ALIGNMENT 64

/* The indices are 32-bit; the limits are what the extension requires, with
 * room. */
#define HK_MAX_RESOURCE_HEAP_SIZE (1ull << 30)
#define HK_MAX_SAMPLER_HEAP_SIZE  (1ull << 21)

/* The samplers a pipeline's shader embeds, of two entries each */
#define HK_MAX_EMBEDDED_SAMPLERS 2048

/* A heap shader's bases, in the place of the descriptor sets' in the root
 * table and in the uniforms. The third is no heap: the shader's own table of
 * embedded samplers, which the shader's USC words push (hk_fast_link). */
#define HK_HEAP_RESOURCE 0
#define HK_HEAP_SAMPLER  1
#define HK_HEAP_EMBEDDED 2
#define HK_HEAP_SETS     2

/* The descriptor set index that stands for the root table itself: the table
 * its txf sampler (hk_root_descriptor_table::txf_sampler) is in */
#define HK_HEAP_ROOT HK_MAX_SETS

/*
 * An image or a texel buffer: the texture entry, then the entry of a storage
 * image's or a texel buffer's PBE. A sampled image has its fetch entry there
 * (hk_sampled_image_descriptor_g15_fetch), which a fetch of level 0 reads on a
 * device with the view's minimum LOD.
 *
 * The second entry's last word is the shader's:
 *
 * - A sampled image: its minimum LOD relative to the view's first level, 0
 *   without one. A texture's fourth word names its compression, in its low
 *   bits.
 * - A storage image: its PBE G15 software.
 * - A texel buffer: hk_heap_pack_residency, 0 without a residency bitmap.
 */
struct hk_heap_image_descriptor {
   struct agx_texture_packed tex;
   uint32_t tex_pad[2];

   union {
      struct {
         struct agx_texture_packed fetch;
         uint32_t fetch_pad;

         /* Together: 32-bit aligned */
         uint16_t min_lod_fp16;
         uint16_t min_lod_uint16;
      };

      struct {
         struct agx_pbe_packed pbe;

         union {
            struct agx_pbe_g15_software_packed pbe_sw;
            uint32_t residency[2];
         };
      };
   };
};
static_assert(sizeof(struct hk_heap_image_descriptor) == 64,
              "two 32 B entries, the most the extension allows");
static_assert(offsetof(struct hk_heap_image_descriptor, fetch) == 32,
              "the fetch entry is the second entry");
static_assert(offsetof(struct hk_heap_image_descriptor, pbe) == 32,
              "the PBE is the second entry");
static_assert(offsetof(struct hk_heap_image_descriptor, residency) == 56,
              "the software words are the second entry's last");

/*
 * A sampler, one entry: the state, the custom border the hardware reads at +8,
 * and the words a sample takes in its LOD (load_bias_step_g15's).
 */
struct hk_heap_sampler_descriptor {
   struct agx_sampler_packed sampler;
   struct agx_border_packed border;
   uint16_t lod_bias_fp16;

   /* Direct3D's level step of a nearest mip filter, or 0 */
   uint16_t level_step_fp16;
   uint32_t pad;
};
static_assert(sizeof(struct hk_heap_sampler_descriptor) == HK_HEAP_ENTRY_B,
              "one 32 B entry, the most the extension allows");

/* A sparse texel buffer's residency in one word: its buffer's bitmap (a BO,
 * 16 KiB aligned) at bit 0, the view's 16 B aligned start in the buffer at bit
 * 28, modulo 2^37 (hk_texel_buffer_tail_el: it may be before the buffer), and
 * its texel size's log2 at bit 61, 5 for 12 B (libagx_heap_texel_buffer_unbound)
 */
static inline uint64_t
hk_heap_pack_residency(uint64_t bitmap, uint64_t head_B, unsigned blocksize_B)
{
   static_assert(HK_MAX_BUFFER_SIZE <= (1ull << 37), "33 bits of 16 B");
   assert(!(bitmap & BITFIELD64_MASK(14)) && (bitmap >> 42) == 0);
   assert(!(head_B & 0xf));

   uint64_t size = blocksize_B == 12 ? 5 : util_logbase2(blocksize_B);
   return (bitmap >> 14) | ((head_B & BITFIELD64_MASK(37)) << (28 - 4)) | (size << 61);
}

/* The handle of the root table's txf sampler */
struct nir_builder;
struct nir_def;
struct nir_def *hk_heap_txf_sampler(struct nir_builder *b);

/* One sampler as a heap holds it, for an sRGB view or any other: a border
 * without a format is packed for one of them (g15_srgb_sampler_entry) */
void hk_pack_heap_sampler(const struct hk_physical_device *pdev,
                          const struct vk_sampler_state *state, bool srgb,
                          struct hk_heap_sampler_descriptor *out);

/* The two table entries of an embedded sampler: for a YCbCr conversion the
 * luma's and the chroma's, else a view's and an sRGB view's */
void hk_pack_embedded_sampler(const struct hk_physical_device *pdev,
                              const struct vk_sampler_state *state,
                              struct hk_heap_sampler_descriptor out[2]);

/* Whether an embedded sampler's two entries differ by the view's sRGB */
static inline bool
hk_embedded_sampler_has_srgb(const struct vk_sampler_state *state)
{
   return vk_border_color_is_custom(state->border_color) &&
          !vk_border_color_is_int(state->border_color) &&
          state->format == VK_FORMAT_UNDEFINED &&
          (state->address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
           state->address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
           state->address_mode_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
}
