/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "agx_pack.h"
#include "hk_descriptor_set.h"
#include "hk_private.h"
#include "vk_image.h"

struct hk_device;

#define HK_MAX_PLANES      3
#define HK_MAX_IMAGE_DESCS (10 * HK_MAX_PLANES)

struct hk_image_view {
   struct vk_image_view vk;

   uint8_t plane_count;
   struct {
      uint8_t image_plane;

      struct agx_texture_packed ia, sampled, ro_storage, background,
         layered_background, emrt_texture;

      struct agx_pbe_packed storage, eot, layered_eot, emrt_pbe;

      /* Of an image with marks (hk_marks.h): the end-of-tile stores of plain
       * texels, which leave the marks alone */
      struct agx_pbe_packed eot_plain, layered_eot_plain;

      /* G15: the fourth word of the storage and spilled render target PBEs'
       * 32 B slots (pack_pbe_g15) */
      struct agx_pbe_g15_software_packed storage_g15_sw, emrt_g15_sw;
   } planes[3];

   /* G15: a view of one plane as a sampled image's descriptor, for a write to
    * copy as it is, with the fetch entry a device reading the minimum LOD
    * takes after it. Made with the view: a write through an x86 program's
    * memory order waits for the words it has just stored one by one before it
    * loads them for the copy. */
   struct hk_sampled_image_descriptor_g15_fetch sampled_g15;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_image_view, vk.base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

/* A view for one heap descriptor, on the caller's stack: only what a
 * descriptor of that type holds is packed. vk_image_view_finish ends it. */
void hk_image_view_init_heap(struct hk_device *dev, struct hk_image_view *view,
                             const VkImageViewCreateInfo *pCreateInfo,
                             VkDescriptorType type);

VkResult hk_image_view_init(struct hk_device *dev, struct hk_image_view *view,
                            const VkImageViewCreateInfo *pCreateInfo);

/* The format the hardware descriptors of a view plane name */
enum pipe_format hk_image_view_plane_format(struct hk_image_view *view,
                                            unsigned view_plane);
