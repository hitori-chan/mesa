/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include "util/format/u_formats.h"
#include "util/list.h"
#include "vulkan/vulkan_core.h"
#include "agx_marks.h"

struct agx_bo;
struct hk_device;
struct hk_image;

/*
 * The compression metadata of a colour target that shaders write too
 * (hk_image::storage_compressed), in memory of the driver's own: what the
 * application lays over the texels never reaches it, so it always says
 * something true or, over another resource's texels, something harmless.
 * agx_marks.h has the rule that lets an image write see plain texels, taken in
 * the order of submissions.
 *
 * Images of one address, format and size that may alias read what the others
 * wrote, so they share one. All fields are under hk_device::marks.lock.
 */
struct hk_marks {
   /* hk_device::marks.list or, with no image left, marks.unused */
   struct list_head link;

   struct agx_marks state;
   struct agx_bo *bo;

   uint64_t texels;
   enum pipe_format format;
   uint32_t width, height;

   /* Images that may alias share it */
   bool alias;

   /* Images bound to it */
   uint32_t images;
};

void hk_marks_init(struct hk_device *dev);
void hk_marks_finish(struct hk_device *dev);

VkResult hk_image_bind_marks(struct hk_device *dev, struct hk_image *image);
void hk_image_unbind_marks(struct hk_device *dev, struct hk_image *image);
