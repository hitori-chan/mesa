/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "vk_descriptor_update_template.h"
#include "vk_object.h"

#include "util/list.h"
#include "util/vma.h"

struct hk_descriptor_set_layout;

struct hk_sampled_image_descriptor {
   struct agx_texture_packed tex;
   struct agx_sampler_packed sampler;
   uint16_t sampler_index;

   /* Negative if there is no border colour, else the clamp=0 sampler index used
    * for custom border colour emulation.
    */
   int16_t clamp_0_sampler_index_or_negative;

   /* We want LOD bias and min LOD together as fp16 in this order and 32-bit
    * aligned. This lets us keep everything vectorized on the shader side, since
    * this matches the AGX2 lod_bias + min_lod descriptor.
    */
   uint16_t lod_bias_fp16;
   uint16_t min_lod_fp16;

   /* This is only used for txf, it can be separate from the other stuff */
   uint16_t min_lod_uint16;
   uint16_t pad;
   /* TODO: This should probably be a heap! */
   uint32_t border[4];
   uint8_t pad2[4];
};
static_assert(sizeof(struct hk_sampled_image_descriptor) == 64,
              "hk_sampled_image_descriptor has no holes");

/*
 * G15's: its texture instructions index tables of 32 B entries at a uniform
 * pair, the texture (its last 8 bytes, compression, zero) and the sampler (its
 * 8 B state at +0) alike. With the set as both tables, a combined descriptor
 * at offset o is texture o / 32 and sampler o / 32 + 1, immediates for a
 * fixed binding. A custom border colour is the hardware's: border class 3 in
 * the state and the border packed for the view's format right after it, at
 * +8 in the sampler's entry, as Gallium places it (dEQP-GLES31's border_clamp
 * and dEQP-VK's custom border cases pass). The shader's words follow;
 * sampler_back is how many entries before a separate sampler's second one the
 * view takes (hk_sampler_descriptor_g15).
 */
struct hk_sampled_image_descriptor_g15 {
   struct agx_texture_packed tex;
   uint32_t tex_pad[2];
   struct agx_sampler_packed sampler;
   struct agx_border_packed border;
   uint16_t lod_bias_fp16;

   /* A separate sampler's own descriptor has Direct3D's level step here, with
    * the bias: both are loaded at once */
   uint16_t min_lod_uint16;

   /* Together: a sample through a separate sampler loads both at once.
    * sampler_back is last: where a texel buffer's descriptor is sampled as a
    * texture, it is the top of residency_bitmap, an address, and 0. */
   uint16_t min_lod_fp16;
   int16_t sampler_back;
};
static_assert(sizeof(struct hk_sampled_image_descriptor_g15) == 64,
              "the G15 layout takes the same space");
static_assert(offsetof(struct hk_sampled_image_descriptor_g15, sampler) == 32,
              "the sampler is the next 32 B entry");
static_assert(offsetof(struct hk_sampled_image_descriptor_g15, border) == 40,
              "the custom border follows the sampler state");

/*
 * A G15 sampler of its own: the sampler by the view it samples, which the
 * sampler does not know. The view's sampler_back picks the entry: 0 the
 * second, where a combined descriptor has its sampler; 1 the first, for an sRGB
 * view (g15_srgb_sampler_entry); -1 the third, for a view of one mip level, and
 * -2 the last, for an sRGB one. The last two are the ones before without
 * anisotropy, and only there with the driconf hk_disable_aniso_single_level.
 */
struct hk_sampler_descriptor_g15 {
   struct hk_sampled_image_descriptor_g15 sampler;
   uint32_t one_level[8];
   uint32_t one_level_srgb[8];
};
static_assert(sizeof(struct hk_sampler_descriptor_g15) == 128,
              "four 32 B entries");

struct hk_storage_image_descriptor {
   struct agx_texture_packed tex;
   struct agx_pbe_packed pbe;
};
static_assert(sizeof(struct hk_storage_image_descriptor) == 48,
              "hk_storage_image_descriptor has no holes");

/*
 * G15's storage image and texel buffer descriptor, three 32 B entries: the
 * texture (reads and queries), the txf sampler (G15 has no image load: a read
 * is a fetch, which names a sampler), and the PBE (writes and atomics). The
 * texture and sampler sit where hk_sampled_image_descriptor_g15 has them, so
 * a texel buffer's fetch finds its sampler as a sampled image's does.
 *
 * A texel buffer's sparse residency takes two words the hardware does not
 * read: the sampler entry's last (a sampled image's shader words) and the
 * PBE's fourth (read for multisampled and compressed images only). The first
 * is its buffer's residency bitmap (hk_buffer::residency), 0 for a buffer
 * without one; the second the view's 16 B aligned start in the buffer in
 * bytes, with its texel size in bytes at bit 48
 * (libagx_texel_buffer_unbound).
 */
struct hk_storage_image_descriptor_g15 {
   struct agx_texture_packed tex;
   uint32_t tex_pad[2];
   struct agx_sampler_packed txf_sampler;
   uint32_t sampler_pad[4];
   uint64_t residency_bitmap;
   struct agx_pbe_packed pbe;

   /* An image's PBE G15 software, a texel buffer's residency view */
   uint32_t pbe_pad[2];
};
static_assert(sizeof(struct hk_storage_image_descriptor_g15) == 96,
              "three 32 B entries");
static_assert(offsetof(struct hk_storage_image_descriptor_g15, txf_sampler) ==
                 offsetof(struct hk_sampled_image_descriptor_g15, sampler),
              "the sampler is the entry after the texture");
static_assert(offsetof(struct hk_storage_image_descriptor_g15,
                       residency_bitmap) ==
                 offsetof(struct hk_sampled_image_descriptor_g15,
                          lod_bias_fp16),
              "the residency bitmap is where a sampled image's words are");
static_assert(offsetof(struct hk_storage_image_descriptor_g15, pbe) == 64,
              "the PBE is the third entry");

/*
 * G15, a sampled image in a mutable binding of 96 B (a storage image's size:
 * vkd3d-proton's heaps) on a device with the view's minimum LOD (the driconf
 * hk_image_view_min_lod): a third entry, the fetch entry, which a fetch of
 * level 0 reads (AGX_G15_MINLOD's entry, hk_nir_lower_descriptors.c). It is
 * the texture where the view's integer minimum LOD is 0, else the texture with
 * each channel the constant a fetch past its edge reads (robustImageAccess2's
 * value through the swizzle: 1 where the swizzle reads 1, else 0), which is
 * what that fetch must read. So such a fetch selects no coordinate, and
 * fetches at one coordinate share it; D3DMetal's carry no check at all.
 */
struct hk_sampled_image_descriptor_g15_fetch {
   struct hk_sampled_image_descriptor_g15 sampled;
   struct agx_texture_packed fetch;
   uint32_t fetch_pad[2];
};
static_assert(sizeof(struct hk_sampled_image_descriptor_g15_fetch) == 96,
              "three 32 B entries");
static_assert(offsetof(struct hk_sampled_image_descriptor_g15_fetch, fetch) ==
                 offsetof(struct hk_storage_image_descriptor_g15, pbe),
              "the fetch entry is the third entry");

/* Whether a binding's sampled images hold the fetch entry, once the device
 * reads the view's minimum LOD */
static inline bool
hk_binding_has_fetch_entry_g15(const struct hk_descriptor_set_binding_layout *b)
{
   return b->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          b->stride >= sizeof(struct hk_sampled_image_descriptor_g15_fetch);
}

/* The fetch entry of a texture whose integer minimum LOD is min_lod */
void hk_g15_fetch_entry(struct agx_texture_packed *fetch,
                        const struct agx_texture_packed *tex, uint16_t min_lod);

/* A view of one plane as a sampled image's descriptor, its fetch entry too */
struct hk_image_view;
void hk_pack_sampled_view_g15(const struct hk_image_view *view,
                              struct hk_sampled_image_descriptor_g15_fetch *out);

/* A custom border whose view's format is not known */
void hk_g15_pack_border_no_format(struct agx_border_packed *out,
                                  const uint32_t in[4]);

/* This has to match nir_address_format_64bit_bounded_global */
struct hk_buffer_address {
   uint64_t base_addr;
   uint32_t size;
   uint32_t zero; /* Must be zero! */
};

struct hk_descriptor_set_chunk {
   struct hk_descriptor_set_chunk *next;
   uint64_t size;
   uint8_t data[];
};

struct hk_descriptor_pool {
   struct vk_object_base base;

   struct list_head sets;

   /* Host-only pools have no BO, only mapped_ptr */
   struct agx_bo *bo;
   uint8_t *mapped_ptr;

   /* The addresses the heap hands out: the BO's, or in a host-only pool, which
    * has none, offsets
    */
   uint64_t base_addr, size;
   struct util_vma_heap heap;

   /* Without FREE_DESCRIPTOR_SET_BIT sets only go all at once, with a reset:
    * their structs (chunks) and their memory (used) are taken in order,
    * neither malloc nor the heap asked for each. What an application frees all
    * the same is in the heap and in freed, for when what is in order is taken.
    * NULL and 0 with the bit.
    *
    * The first chunk has room for maxSets, and others follow: DXVK announces
    * 1,024 sets a pool and goes on while there is memory for their
    * descriptors, up to 5,900 in Grim Dawn. Kept until the pool goes.
    */
   struct hk_descriptor_set_chunk *chunks, *chunk;
   struct list_head freed;
   uint64_t chunk_used, used;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct hk_descriptor_set {
   struct vk_object_base base;

   /* Link in hk_descriptor_pool::sets */
   struct list_head link;

   struct hk_descriptor_set_layout *layout;
   void *mapped_ptr;
   uint64_t addr;
   uint32_t size;

   struct hk_buffer_address dynamic_buffers[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline uint64_t
hk_descriptor_set_addr(const struct hk_descriptor_set *set)
{
   return set->addr;
}

struct hk_push_descriptor_set {
   uint8_t data[HK_PUSH_DESCRIPTOR_SET_SIZE];

   /* What a flush uploads: the largest layout pushed through so far */
   uint32_t size;
};

void hk_push_descriptor_set_update(struct hk_push_descriptor_set *push_set,
                                   struct hk_descriptor_set_layout *layout,
                                   uint32_t write_count,
                                   const VkWriteDescriptorSet *writes);

void hk_push_descriptor_set_update_template(
   struct hk_push_descriptor_set *push_set,
   struct hk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data);
