/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include "util/format/u_formats.h"
#include "util/list.h"
#include "vulkan/vulkan_core.h"
#include "agx_esl.h"
#include "agx_marks.h"
#include "agx_tilebuffer.h"

struct agx_bo;
struct agx_device;
struct hk_cmd_buffer;
struct hk_device;
struct hk_image;
struct hk_image_view;
struct hk_instance;
struct util_dynarray;
struct vk_command_buffer;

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

/* Whether colour targets that shaders write may compress: an application that
 * does sets a layout for each use, so VK_KHR_unified_image_layouts is hidden */
bool hk_storage_targets_compress(const struct agx_device *dev,
                                 const struct hk_instance *instance);

void hk_marks_init(struct hk_device *dev);
void hk_marks_finish(struct hk_device *dev);

VkResult hk_image_bind_marks(struct hk_device *dev, struct hk_image *image);
void hk_image_unbind_marks(struct hk_device *dev, struct hk_image *image);

enum hk_marks_kind {
   HK_MARKS_RENDER,
   HK_MARKS_TRANSITION,
   HK_MARKS_PLAIN,
};

/* What a command buffer does to an image with marks (hk_cmd_buffer::
 * marks_steps), in the order of its commands. What the step asks for is known
 * only as the command buffer is submitted, after those before it: until then
 * each work it may ask for is recorded in a stream of its own
 * (hk_cs::marks_step). */
struct hk_marks_step {
   struct hk_image *image;
   enum hk_marks_kind kind;

   /* Of a render: it is not the rest of one that is counted already */
   bool counts;

   /* Of a transition */
   bool to_raw;
   enum agx_marks_contents contents;
};

/* What the steps of a submission came to, its command buffers' one after the
 * other: a render's whether it stores plain texels, the others' enum
 * agx_marks_work */
struct hk_marks_taken {
   uint8_t *steps;
   unsigned count;
};

/* A render pass that stores the view: its step from 1, 0 without marks */
uint32_t hk_marks_render(struct hk_cmd_buffer *cmd,
                         const struct hk_image_view *view, bool counts);

/* Ahead of a clear by compute, in any layout. True if the image has marks: the
 * clear must write its texels and no mark then. */
bool hk_marks_clear(struct hk_cmd_buffer *cmd, struct hk_image *image);

/* A target that spills: its decompression always runs, and its draws write
 * texels and no mark */
void hk_marks_spill(struct hk_cmd_buffer *cmd, struct hk_image *image);

void hk_marks_transition(struct hk_cmd_buffer *cmd,
                         const VkImageMemoryBarrier2 *barrier);

/* Take the steps of command buffers to submit, in order and at once: no other
 * submission's fall between. False without memory, nothing taken. */
bool hk_marks_submit(struct hk_device *dev,
                     struct vk_command_buffer *const *cmds, unsigned count,
                     struct hk_marks_taken *taken);

/* An end-of-tile program's store of an image with marks */
struct hk_marked_store {
   uint32_t step;

   /* Its uniform word: where in the USC words, and the first uniform */
   uint16_t usc_offset, start;

   /* Where the program finds its descriptor's address, by whether the render
    * stores plain texels */
   uint64_t slots[2];
};

/* An end-of-tile program with such stores, but for which of them are plain */
struct hk_marked_eot {
   alignas(16) uint8_t usc[AGX_ESL_USC_MAX];
   struct agx_esl_code code;
   struct agx_tilebuffer_layout tib;

   unsigned count;
   struct hk_marked_store stores[16];
};

/* Whether a store is one of plain texels, by the steps taken */
static inline bool
hk_marks_plain_store(const struct hk_marks_taken *taken, unsigned base,
                     const struct hk_marked_store *store)
{
   return taken->steps[base + store->step - 1];
}

/* Append the program to out for the steps taken, those of its command buffer
 * from base on. False if G15 cannot build it. */
bool hk_write_marked_eot(struct hk_device *dev, struct util_dynarray *out,
                         const struct hk_marked_eot *eot,
                         const struct hk_marks_taken *taken, unsigned base);
