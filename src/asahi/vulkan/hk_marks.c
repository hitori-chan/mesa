/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_marks.h"

#include "asahi/compiler/agx_debug.h"
#include "asahi/layout/layout.h"
#include "util/format/u_format.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "util/u_atomic.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_usc.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

bool
hk_storage_targets_compress(const struct agx_device *dev,
                            const struct hk_instance *instance)
{
   const uint64_t perftest = hk_perftest_env();

   if (dev->params.gpu_generation < 15 || (perftest & HK_PERF_NOSTCOMP))
      return false;

   return instance->drirc.misc.compress_storage_targets ||
          (perftest & HK_PERF_STCOMPALL);
}

/* Whether a shader may write an image in this layout (VkImageLayout's usage
 * table): all but these */
static bool
hk_layout_is_raw(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return false;
   default:
      return true;
   }
}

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
      image->marked = (struct agx_marks_image){
         .compresses = HK_PERF(dev, STCOMPALL),
         .always = HK_PERF(dev, STCOMPALL),
      };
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

/* Record one step of an image with marks; its number from 1, 0 without marks.
 * A secondary command buffer's commands are recorded again, in its primary one
 * (vk_cmd_queue): what it begins itself never runs. */
static uint32_t
hk_marks_step(struct hk_cmd_buffer *cmd, struct hk_marks_step step)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return 0;

   util_dynarray_append(&cmd->marks_steps, step);
   return util_dynarray_num_elements(&cmd->marks_steps, struct hk_marks_step);
}

/* The work a step may ask for, in a stream of its own: the submission keeps it
 * or leaves it out */
static void
hk_marks_work(struct hk_cmd_buffer *cmd, struct hk_image *image, uint32_t step,
              enum agx_marks_work work)
{
   const VkImageSubresourceRange all = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = 1,
      .layerCount = 1,
   };

   /* Left out, it keeps no two passes apart, and kept it is found between them
    * (hk_chain_xmerges) */
   const bool open = cmd->xrpm.open;

   hk_cmd_buffer_end_compute(cmd);

   if (work == AGX_MARKS_FILL)
      hk_fill_metadata(cmd, image, &all);
   else
      hk_decompress_image(cmd, image);

   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->marks_step = step;
      cmd->current_cs.cs->marks_work = work;
   }

   hk_cmd_buffer_end_compute(cmd);
   cmd->xrpm.open = open;
}

static void
hk_marks_maybe_plain(struct hk_cmd_buffer *cmd, struct hk_image *image,
                     uint32_t step, enum agx_marks_contents contents)
{
   if (!step)
      return;

   /* Kept contents may have been discarded by then */
   hk_marks_work(cmd, image, step, AGX_MARKS_FILL);
   if (contents == AGX_MARKS_KEPT)
      hk_marks_work(cmd, image, step, AGX_MARKS_DECOMPRESS);
}

uint32_t
hk_marks_render(struct hk_cmd_buffer *cmd, const struct hk_image_view *view,
                bool counts)
{
   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);

   if (likely(!image->marks))
      return 0;

   return hk_marks_step(cmd, (struct hk_marks_step){
                                .image = image,
                                .kind = HK_MARKS_RENDER,
                                .counts = counts,
                             });
}

bool
hk_marks_clear(struct hk_cmd_buffer *cmd, struct hk_image *image)
{
   if (likely(!image->marks))
      return false;

   const uint32_t step = hk_marks_step(cmd, (struct hk_marks_step){
                                               .image = image,
                                               .kind = HK_MARKS_PLAIN,
                                               .contents = AGX_MARKS_DISCARDED,
                                            });
   hk_marks_maybe_plain(cmd, image, step, AGX_MARKS_DISCARDED);

   return true;
}

void
hk_marks_spill(struct hk_cmd_buffer *cmd, struct hk_image *image)
{
   if (unlikely(image->marks)) {
      hk_marks_step(cmd, (struct hk_marks_step){
                            .image = image,
                            .kind = HK_MARKS_PLAIN,
                            .contents = AGX_MARKS_KEPT,
                         });
   }
}

void
hk_marks_transition(struct hk_cmd_buffer *cmd,
                    const VkImageMemoryBarrier2 *barrier)
{
   VK_FROM_HANDLE(hk_image, image, barrier->image);
   const VkImageLayout from = barrier->oldLayout, to = barrier->newLayout;

   if (likely(!image->marks))
      return;

   /* Where shaders are to write, an optimal layout's name is not trusted:
    * vkd3d-proton gives one to Direct3D 12's layouts of a single queue, common
    * and for unordered access */
   const bool to_raw =
      hk_layout_is_raw(to) ||
      (barrier->dstAccessMask &
       (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_MEMORY_WRITE_BIT));

   /* Equal layouts keep the contents, undefined ones too. In a render pass
    * object they are all a barrier may have, and what the pass stores is chosen
    * as it begins. */
   if (from == to && (cmd->vk.render_pass || hk_layout_is_raw(from) == to_raw))
      return;

   const struct hk_marks_step t = {
      .image = image,
      .kind = HK_MARKS_TRANSITION,
      .to_raw = to_raw,
      .contents = from == VK_IMAGE_LAYOUT_UNDEFINED ? AGX_MARKS_DISCARDED
                  : from == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
                        from == VK_IMAGE_LAYOUT_PREINITIALIZED
                     ? AGX_MARKS_MEMORY
                     : AGX_MARKS_KEPT,
   };

   const uint32_t step = hk_marks_step(cmd, t);

   if (to_raw || t.contents == AGX_MARKS_MEMORY)
      hk_marks_maybe_plain(cmd, image, step, t.contents);
}

static uint8_t
hk_marks_take(struct hk_device *dev, const struct hk_marks_step *step)
{
   struct hk_image *image = step->image;
   struct agx_marks *state = &image->marks->state;

   switch (step->kind) {
   case HK_MARKS_TRANSITION:
      return agx_marks_transition(state, &image->marked, step->to_raw,
                                  step->contents);

   case HK_MARKS_PLAIN:
      return agx_marks_make_plain(state, step->contents);

   case HK_MARKS_RENDER: {
      const bool before = image->marked.compresses;
      const bool plain = agx_marks_render(state, &image->marked, step->counts);

      if (before != image->marked.compresses) {
         perf_debug_dev(&dev->dev, "Storage target %ux%u %s %s from now on",
                        image->marks->width, image->marks->height,
                        util_format_short_name(image->marks->format),
                        before ? "stays plain" : "compresses");
      }

      return plain;
   }
   }

   UNREACHABLE("a step's kind");
}

bool
hk_marks_submit(struct hk_device *dev, struct vk_command_buffer *const *cmds,
                unsigned count, struct hk_marks_taken *taken)
{
   unsigned n = 0;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_cmd_buffer *cmd =
         container_of(cmds[i], struct hk_cmd_buffer, vk);
      n += util_dynarray_num_elements(&cmd->marks_steps, struct hk_marks_step);
   }

   *taken = (struct hk_marks_taken){0};
   if (likely(!n))
      return true;

   taken->steps = malloc(n);
   if (!taken->steps)
      return false;

   simple_mtx_lock(&dev->marks.lock);

   /* The GPU lost work, another process's fault, and the device goes on
    * (hk_queue_check_status): a fill or a decompression may never have run. No
    * later loss shows, so from now on no marks are taken for plain, but where an
    * image rests in a raw layout: those are made so once. */
   const bool lost = unlikely(p_atomic_read(&dev->marks.lost));
   if (lost && !dev->marks.mended) {
      list_for_each_entry(struct hk_marks, m, &dev->marks.list, link) {
         if (m->state.raw)
            hk_marks_make_plain(m);
      }

      dev->marks.mended = true;
   }

   for (unsigned i = 0; i < count; ++i) {
      const struct hk_cmd_buffer *cmd =
         container_of(cmds[i], struct hk_cmd_buffer, vk);

      util_dynarray_foreach(&cmd->marks_steps, struct hk_marks_step, step) {
         struct agx_marks *state = &step->image->marks->state;
         state->dirty |= lost && !state->raw;

         taken->steps[taken->count++] = hk_marks_take(dev, step);
      }
   }

   simple_mtx_unlock(&dev->marks.lock);
   assert(taken->count == n);

   return true;
}

bool
hk_write_marked_eot(struct hk_device *dev, struct util_dynarray *out,
                    const struct hk_marked_eot *eot,
                    const struct hk_marks_taken *taken, unsigned base)
{
   alignas(16) uint8_t usc[sizeof(eot->usc)];
   memcpy(usc, eot->usc, sizeof(usc));

   for (unsigned i = 0; i < eot->count; ++i) {
      const struct hk_marked_store *s = &eot->stores[i];
      struct agx_usc_builder b =
         agx_usc_builder(usc + s->usc_offset, AGX_USC_UNIFORM_LENGTH);

      agx_usc_uniform(&b, s->start, 4,
                      s->slots[taken->steps[base + s->step - 1]]);
   }

   return agx_esl_from_usc(out, usc, dev->dev.shader_base, &eot->code,
                           AGX_ESL_END_OF_TILE);
}
