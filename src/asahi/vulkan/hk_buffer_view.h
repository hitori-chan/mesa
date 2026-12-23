/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "agx_pack.h"
#include "hk_private.h"

#include "util/format/u_formats.h"
#include "vk_buffer_view.h"

struct hk_physical_device;

VkFormatFeatureFlags2
hk_get_buffer_format_features(struct hk_physical_device *pdevice,
                              VkFormat format);

struct hk_buffer_view {
   struct vk_buffer_view vk;
   struct agx_texture_packed tex;
   struct agx_pbe_packed pbe;

   /* G15: the residency words of its descriptor (hk_descriptor_set.h), zero
    * unless its buffer has a residency bitmap */
   uint64_t residency_bitmap;
   uint64_t residency_view;
};

/* A texel buffer's base is 16 B aligned: the rest of its offset is texels that
 * the shader adds. The offset is a multiple of the texel, of its component where
 * it has three: a 12 B texel at 4 B past the alignment is three texels past the
 * boundary 32 B before, at 8 B two past the one 16 B before. The base may then
 * be before the buffer, where no texel of the view is.
 */
static inline uint32_t
hk_texel_buffer_tail_el(uint64_t offset_B, uint32_t blocksize_B)
{
   uint32_t tail_B = offset_B & 0xf;

   for (unsigned i = 0; i < 2 && tail_B % blocksize_B; ++i)
      tail_B += 16;

   assert(tail_B % blocksize_B == 0 && "must be texel or component aligned");
   return tail_B / blocksize_B;
}

/* G15's texture and PBE of a texel buffer at an address, read through ro_addr
 * and written through rw_addr */
void hk_pack_texel_buffer_g15(enum pipe_format format, uint64_t ro_addr,
                              uint64_t rw_addr, uint32_t elements,
                              struct agx_texture_packed *tex,
                              struct agx_pbe_packed *pbe);

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)
