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

/* G15's texture and PBE of a texel buffer at an address, read through ro_addr
 * and written through rw_addr */
void hk_pack_texel_buffer_g15(enum pipe_format format, uint64_t ro_addr,
                              uint64_t rw_addr, uint32_t elements,
                              struct agx_texture_packed *tex,
                              struct agx_pbe_packed *pbe);

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)
