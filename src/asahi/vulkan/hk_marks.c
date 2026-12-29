/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_marks.h"

#include "asahi/compiler/agx_debug.h"
#include "asahi/layout/layout.h"
#include "util/format/u_format.h"
#include "util/simple_mtx.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "hk_device.h"
#include "hk_image.h"

static struct hk_marks *
hk_marks_find(struct hk_device *dev, uint64_t texels,
              const struct ail_layout *layout)
{
   list_for_each_entry(struct hk_marks, m, &dev->marks.list, link) {
      if (m->alias && m->texels == texels && m->format == layout->format &&
          m->width == layout->width_px && m->height == layout->height_px)
         return m;
   }

   return NULL;
}

/* On the CPU: nothing the GPU runs uses them */
static void
hk_marks_make_plain(struct hk_marks *m)
{
   memset(agx_bo_map(m->bo), ail_subtile_uncompressed_mode(m->format),
          m->bo->size);
}

/* An entry for a new place, its marks all plain. The memory of one whose images
 * are gone serves again, and is never given back: a game's stale descriptor
 * then reads marks of another image, where it would stop the GPU at an address
 * no longer mapped. */
static struct hk_marks *
hk_marks_create(struct hk_device *dev, uint64_t texels,
                const struct ail_layout *layout)
{
   const uint32_t size_B = layout->compression_layer_stride_B;
   struct hk_marks *m = NULL;

   list_for_each_entry(struct hk_marks, it, &dev->marks.unused, link) {
      if (it->bo->size >= size_B && it->bo->size / 2 <= size_B) {
         m = it;
         list_del(&m->link);
         break;
      }
   }

   if (!m) {
      m = calloc(1, sizeof(*m));
      if (!m)
         return NULL;

      m->bo = agx_bo_create(&dev->dev, size_B, 0, 0, "Image marks");
      if (!m->bo) {
         free(m);
         return NULL;
      }
   }

   *m = (struct hk_marks){
      .bo = m->bo,
      .texels = texels,
      .format = layout->format,
      .width = layout->width_px,
      .height = layout->height_px,
   };
   hk_marks_make_plain(m);

   return m;
}

VkResult
hk_image_bind_marks(struct hk_device *dev, struct hk_image *image)
{
   struct hk_image_plane *plane = &image->planes[0];
   const bool alias = image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT;

   assert(image->plane_count == 1 && plane->layout.depth_px == 1);

   simple_mtx_lock(&dev->marks.lock);

   /* What an image bound here before holds stays as it is */
   struct hk_marks *m =
      alias ? hk_marks_find(dev, plane->addr, &plane->layout) : NULL;

   if (!m) {
      m = hk_marks_create(dev, plane->addr, &plane->layout);

      if (m) {
         m->alias = alias;
         list_add(&m->link, &dev->marks.list);
         perf_debug_dev(&dev->dev, "Storage target %ux%u %s may compress",
                        m->width, m->height, util_format_short_name(m->format));
      }
   }

   if (m) {
      m->images++;
      image->marks = m;
      image->marked = (struct agx_marks_image){0};
      plane->metadata_addr = m->bo->va->addr;
   }

   simple_mtx_unlock(&dev->marks.lock);

   return m ? VK_SUCCESS : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

void
hk_image_unbind_marks(struct hk_device *dev, struct hk_image *image)
{
   struct hk_marks *m = image->marks;
   if (!m)
      return;

   simple_mtx_lock(&dev->marks.lock);

   agx_marks_leave(&m->state, &image->marked);

   if (--m->images == 0) {
      list_del(&m->link);
      list_add(&m->link, &dev->marks.unused);
   }

   simple_mtx_unlock(&dev->marks.lock);
   image->marks = NULL;
}

void
hk_marks_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->marks.lock, mtx_plain);
   list_inithead(&dev->marks.list);
   list_inithead(&dev->marks.unused);
}

void
hk_marks_finish(struct hk_device *dev)
{
   list_for_each_entry_safe(struct hk_marks, m, &dev->marks.unused, link) {
      agx_bo_unreference(&dev->dev, m->bo);
      free(m);
   }

   simple_mtx_destroy(&dev->marks.lock);
}
