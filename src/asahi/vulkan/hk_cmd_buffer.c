/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_video.h"

#include <inttypes.h>
#include <stdio.h>

#include "bvh/hk_bvh_g15.h"
#include "agx_abi.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_esl.h"
#include "agx_linker.h"
#include "agx_tilebuffer.h"
#include "agx_usc.h"
#include "hk_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_geometry_heap.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_marks.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#include "libagx_dgc.h"
#include "pool.h"
#include "shader_enums.h"
#include "vk_pipeline_layout.h"
#include "vk_render_pass.h"
#include "vk_synchronization.h"

#include "util/list.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

static void
hk_descriptor_state_fini(struct hk_cmd_buffer *cmd,
                         struct hk_descriptor_state *desc)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < HK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

struct hk_cs *
hk_cs_create(struct hk_cmd_buffer *cmd)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   if (list_is_empty(&pool->free_cs))
      return calloc(1, sizeof(struct hk_cs));

   struct hk_cs *cs = list_first_entry(&pool->free_cs, struct hk_cs, node);
   list_del(&cs->node);

   util_dynarray_clear(&cs->imm_writes);
   util_dynarray_clear(&cs->held);
   util_dynarray_clear(&cs->scissor);
   util_dynarray_clear(&cs->depth_bias);
   util_dynarray_clear(&cs->vp_words);
   return cs;
}

void
hk_cs_destroy(struct hk_cs *cs)
{
   list_add(&cs->node, &hk_cmd_buffer_pool(cs->cmd)->free_cs);
}

void
hk_cmd_pool_destroy_cs(struct hk_cmd_pool *pool)
{
   list_for_each_entry_safe(struct hk_cs, cs, &pool->free_cs, node) {
      util_dynarray_fini(&cs->imm_writes);
      util_dynarray_fini(&cs->held);
      util_dynarray_fini(&cs->scissor);
      util_dynarray_fini(&cs->depth_bias);
      util_dynarray_fini(&cs->vp_words);
      free(cs);
   }

   list_inithead(&pool->free_cs);
}

static void
hk_free_resettable_cmd_buffer(struct hk_cmd_buffer *cmd)
{
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
   struct hk_device *dev = hk_cmd_pool_device(pool);

   hk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   hk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   hk_descriptor_state_fini(cmd, &cmd->state.rt.descriptors);

   hk_cmd_pool_free_bo_list(pool, &cmd->uploader.main.bos);
   hk_cmd_pool_free_usc_bo_list(pool, &cmd->uploader.usc.bos);

   list_for_each_entry_safe(struct hk_cs, it, &cmd->control_streams, node) {
      list_del(&it->node);
      hk_cs_destroy(it);
   }

   hk_video_cmd_free(cmd);

   util_dynarray_foreach(&cmd->large_bos, struct agx_bo *, bo) {
      agx_bo_unreference(&dev->dev, *bo);
   }

   util_dynarray_clear(&cmd->large_bos);
   util_dynarray_clear(&cmd->marks_steps);

   util_dynarray_foreach(&cmd->marked_eots, struct hk_marked_eot *, eot)
      free(*eot);

   util_dynarray_clear(&cmd->marked_eots);

   hk_geometry_heap_unref(dev, cmd->heap);
   cmd->heap = NULL;

   util_dynarray_clear(&cmd->cdm_in_job);
}

static void
hk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct hk_cmd_buffer, vk);
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   hk_free_resettable_cmd_buffer(cmd);
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->marks_steps);
   util_dynarray_fini(&cmd->marked_eots);
   util_dynarray_fini(&cmd->xrpm.bars);
   util_dynarray_fini(&cmd->cdm_in_job);
   vk_command_buffer_finish(&cmd->vk);
   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
hk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct hk_cmd_pool *pool = container_of(vk_pool, struct hk_cmd_pool, vk);
   struct hk_device *dev = hk_cmd_pool_device(pool);
   struct hk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(&cmd->vk,
                                               &(struct vk_command_buffer_init_params) {
                                                  .pool = &pool->vk,
                                                  .ops = &hk_cmd_buffer_ops,
                                                  .level = level,
                                                  .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                               });
   if (result != VK_SUCCESS) {
      vk_free(&pool->vk.alloc, cmd);
      return result;
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;
   cmd->marks_steps = UTIL_DYNARRAY_INIT;
   cmd->marked_eots = UTIL_DYNARRAY_INIT;
   cmd->cdm_in_job = UTIL_DYNARRAY_INIT;
   cmd->xrpm.bars = UTIL_DYNARRAY_INIT;

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.main.bos);
   list_inithead(&cmd->uploader.usc.bos);
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->video.ops);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;
}

static void
hk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct hk_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd->vk);
   hk_free_resettable_cmd_buffer(cmd);

   cmd->uploader.main.map = NULL;
   cmd->uploader.main.base = 0;
   cmd->uploader.main.offset = 0;
   cmd->uploader.usc.map = NULL;
   cmd->uploader.usc.base = 0;
   cmd->uploader.usc.offset = 0;

   cmd->current_cs.gfx = NULL;
   cmd->current_cs.cs = NULL;
   cmd->current_cs.post_gfx = NULL;
   cmd->current_cs.pre_gfx = NULL;
   cmd->resume_apart = false;
   memset(&cmd->rpm, 0, sizeof(cmd->rpm));
   cmd->xrpm.open = true;
   cmd->xrpm.refused = cmd->xrpm.resume_end = false;
   cmd->xrpm.bars_at_resume = 0;
   util_dynarray_clear(&cmd->xrpm.bars);

   assert(!cmd->in_meta);
   cmd->geom_index_buffer = 0;
   cmd->geom_index_count = 0;
   cmd->geom_instance_count = 0;
   cmd->uses_heap = false;

   memset(&cmd->state, 0, sizeof(cmd->state));
}

const struct vk_command_buffer_ops hk_cmd_buffer_ops = {
   .create = hk_create_cmd_buffer,
   .reset = hk_reset_cmd_buffer,
   .destroy = hk_destroy_cmd_buffer,
};

static VkResult
hk_cmd_buffer_alloc_bo(struct hk_cmd_buffer *cmd, bool usc,
                       struct hk_cmd_bo **bo_out)
{
   VkResult result = hk_cmd_pool_alloc_bo(hk_cmd_buffer_pool(cmd), usc, bo_out);
   if (result != VK_SUCCESS)
      return result;

   if (usc)
      list_addtail(&(*bo_out)->link, &cmd->uploader.usc.bos);
   else
      list_addtail(&(*bo_out)->link, &cmd->uploader.main.bos);

   return VK_SUCCESS;
}

struct agx_ptr
hk_pool_alloc_internal(struct hk_cmd_buffer *cmd, uint64_t size,
                       uint32_t alignment, bool usc)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_uploader *uploader =
      usc ? &cmd->uploader.usc : &cmd->uploader.main;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size > HK_CMD_BO_SIZE) {
      uint32_t flags = usc ? AGX_BO_LOW_VA : 0;
      struct agx_bo *bo =
         agx_bo_create(&dev->dev, size, 0, flags, "Large pool allocation");
      if (unlikely(bo == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return (struct agx_ptr){0};
      }

      util_dynarray_append(&cmd->large_bos, bo);
      return (struct agx_ptr){
         .gpu = bo->va->addr,
         .cpu = agx_bo_map(bo),
      };
   }

   assert(size <= HK_CMD_BO_SIZE);
   assert(alignment > 0);

   uint32_t offset = align(uploader->offset, alignment);

   assert(offset <= HK_CMD_BO_SIZE);
   if (uploader->map != NULL && size <= HK_CMD_BO_SIZE - offset) {
      uploader->offset = offset + size;

      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   struct hk_cmd_bo *bo;
   VkResult result = hk_cmd_buffer_alloc_bo(cmd, usc, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct agx_ptr){0};
   }

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->map == NULL || size < uploader->offset) {
      uploader->map = agx_bo_map(bo->bo);
      uploader->base = bo->bo->va->addr;
      uploader->offset = size;
   }

   return (struct agx_ptr){
      .gpu = bo->bo->va->addr,
      .cpu = bo->map,
   };
}

uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint64_t size,
               uint32_t alignment)
{
   struct agx_ptr T = hk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return 0;

   /* An empty upload may come from an empty array, whose data is NULL */
   if (size)
      memcpy(T.cpu, data, size);

   return T.gpu;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_reset_cmd_buffer(&cmd->vk, 0);

   perf_debug(cmd, "Begin command buffer");

   cmd->simultaneous =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

   /* G15: what the command buffers before this one left for its first render
    * is the queue's to add at submission (hk_queue_head; HK_PERFTEST=headwait:
    * the first render waits, as nothing before is known here) */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool headwait = HK_PERF(dev, HEADWAIT);

   cmd->vertex_dep = headwait;
   cmd->vertex_dep_image = cmd->vertex_dep_exec = false;
   cmd->avail_mem = cmd->avail_img = 0;
   cmd->head = cmd->head_live = !headwait;
   cmd->head_src = cmd->head_dst = cmd->head_mem = cmd->head_img = 0;

   hk_cmd_buffer_begin_compute(cmd, pBeginInfo);
   hk_cmd_buffer_begin_graphics(cmd, pBeginInfo);
   hk_cmd_buffer_begin_heaps(cmd, pBeginInfo);

   return VK_SUCCESS;
}

/* Whether stream cs copies or resets the timestamp that stream last starts
 * with. The firmware writes it once the stream's command is done, so cs must be
 * a command of its own, which the queue holds back (hk_ts_owed). */
static bool
hk_reads_start(const struct hk_cs *last, const struct hk_cs *cs)
{
   uint64_t addr = last->timestamp.start.addr;

   return last->timestamp.start.handle &&
          hk_ts_ranges_overlap(&cs->cr.ts_touch, addr, addr + sizeof(uint64_t));
}

/*
 * Merge adjacent compute control streams. Except for reading timestamps, there
 * is no reason to submit two CDM streams back-to-back in the same command
 * buffer. However, it is challenging to avoid constructing such sequences due
 * to the gymnastics required to reorder compute around graphics. Merging at
 * EndCommandBuffer is cheap O(# of control streams) and lets us get away with
 * the sloppiness.
 */
static void
merge_control_streams(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *last = NULL;

   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM && last && last->type == HK_CS_CDM &&
          !last->timestamp.end.handle && !cs->timestamp.start.handle &&
          !hk_reads_start(last, cs) && !last->marks_step && !cs->marks_step) {

         hk_cs_merge_cdm(last, cs);
         list_del(&cs->node);
         hk_cs_destroy(cs);
      } else {
         last = cs;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   assert(cmd->current_cs.gfx == NULL && cmd->current_cs.pre_gfx == NULL &&
          "must end rendering before ending the command buffer");

   perf_debug(cmd, "End command buffer");
   hk_cmd_buffer_end_compute(cmd);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   /* G15: what the barriers after the last render leave for the next
    * command buffer's first render (hk_queue_head) */
   cmd->tail_dep = cmd->vertex_dep;
   cmd->tail_soft = cmd->vertex_dep_image || cmd->vertex_dep_exec;
   cmd->tail_avail = cmd->avail_mem | cmd->avail_img;
   cmd->rendered = false;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node)
      cmd->rendered |= cs->type == HK_CS_VDM;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (likely(!(dev->dev.debug & AGX_DBG_NOMERGE))) {
      merge_control_streams(cmd);
   }

   hk_xrpm_tail(cmd);

   /* We cannot terminate CDM control streams until after merging, since merging
    * needs to append stream links late. Now that we've merged, insert all the
    * missing stream terminates.
    */
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM) {
         hk_cdm_end_job(dev, cs);
         cs->current = agx_cdm_terminate(cs->current);
      }
   }

   return vk_command_buffer_get_record_result(&cmd->vk);
}

/* The graphics pipelines' stages in logical order, the mesh pipeline's beside
 * the primitive one's (a stage is then taken as later than some it is not,
 * which only widens the scopes) */
static const VkPipelineStageFlags2 hk_stage_order[] = {
   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
   VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
   VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT,
   VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
   VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT,
   VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT,
   VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT,
   VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT,
   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
};

static VkPipelineStageFlags2
hk_graphics_stages(void)
{
   VkPipelineStageFlags2 all = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(hk_stage_order); ++i)
      all |= hk_stage_order[i];

   return all;
}

/* A first scope: its stages and those logically earlier, with the indirect
 * read before a dispatch */
static VkPipelineStageFlags2
hk_first_scope(VkPipelineStageFlags2 src)
{
   if (src & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
              VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT))
      return ~(VkPipelineStageFlags2)0;

   src = vk_expand_pipeline_stage_flags2(src);

   VkPipelineStageFlags2 out = src & ~hk_graphics_stages();
   bool on = false;
   for (int i = ARRAY_SIZE(hk_stage_order) - 1; i >= 0; --i) {
      on |= !!(src & hk_stage_order[i]);
      if (on)
         out |= hk_stage_order[i];
   }

   if (src & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      out |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;

   return out;
}

/* A second scope: its stages and those logically later */
VkPipelineStageFlags2
hk_second_scope(VkPipelineStageFlags2 dst)
{
   if (dst & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
              VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT))
      return ~(VkPipelineStageFlags2)0;

   dst = vk_expand_pipeline_stage_flags2(dst);

   VkPipelineStageFlags2 out = dst & ~hk_graphics_stages();
   bool on = false;
   for (unsigned i = 0; i < ARRAY_SIZE(hk_stage_order); ++i) {
      on |= !!(dst & hk_stage_order[i]);
      if (on)
         out |= hk_stage_order[i];
   }

   return out;
}

/* A barrier's stages as it names them, the scopes they make, by which barriers
 * chain, and whether it makes writes available */
struct hk_barrier_stages {
   VkPipelineStageFlags2 src, dst, first, second;
   bool writes;
};

/*
 * Whether a stage mask names work a render runs: anything but the host's and
 * compute's (transfers included, as blits and copies may be draws). Compute's
 * order against renders has its own barriers.
 */
static bool
hk_render_stages(VkPipelineStageFlags2 stages, VkPipelineStageFlags2 none)
{
   return stages & ~(none | VK_PIPELINE_STAGE_2_HOST_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
}

/*
 * Whether a destination stage mask reaches no render stage before the
 * fragment stage, so that the next render's vertex stage waits for nothing.
 */
static bool
hk_fragment_side(VkPipelineStageFlags2 dst)
{
   return !(dst & ~(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |
                    VK_PIPELINE_STAGE_2_HOST_BIT |
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
}

bool
hk_reaches_vertex_stage(VkPipelineStageFlags2 dst)
{
   return !hk_fragment_side(dst) &&
          hk_render_stages(dst, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
}

/*
 * Whether a source stage mask names no stage a render runs from its fragment
 * stage on: the next render's vertex stage follows those either way, as the
 * vertex stages run in order.
 */
static bool
hk_vertex_side(VkPipelineStageFlags2 src)
{
   return !(src & ~(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                    VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_HOST_BIT |
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
}

/* The accesses that read only; any other is taken as a write */
#define HK_READ_ACCESSES                                                       \
   (VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |       \
    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |     \
    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |      \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                            \
    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |                \
    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |        \
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT |                                      \
    VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT |                                    \
    VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT)

/*
 * Whether a dependency reaches the next render's vertex stage: one into the
 * fragment stage alone leaves it free, as the fragment stages run in order,
 * each on the previous one's retire. A layout change records no render work
 * (one out of VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT records a compute fill,
 * which a render waits for as for any compute work), so it does not count.
 */
static bool
hk_render_to_render(VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst)
{
   if (hk_fragment_side(dst))
      return false;

   return hk_render_stages(src, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) &&
          hk_render_stages(dst, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
}

/*
 * A barrier chained to writes (hk_chain) that reaches the next render's
 * vertex stage. Writes chained as memory reach it as memory through a memory
 * or buffer barrier, whose visibility covers all memory; an image barrier's
 * covers its image alone, so through one (or when the writes were an
 * image's) they reach the vertex stage only through images, and the chain
 * orders its writes after the earlier reads (HK_PERFTEST=imgchain: an image
 * barrier passes them as memory).
 */
static void
hk_chained_vertex_dep(struct hk_cmd_buffer *cmd, unsigned chained, bool image)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (chained == 2 && (!image || HK_PERF(dev, IMGCHAIN))) {
      cmd->vertex_dep = true;
   } else {
      cmd->vertex_dep_image = true;
      cmd->vertex_dep_exec = true;
   }
}

/*
 * A barrier whose source names no render stage (compute's alone, say) that
 * chains to a render's writes and reaches the next render's vertex stage: the
 * chain runs through stages with no work recorded between its barriers (a
 * dispatch would order the renders itself), so it keeps that stage waiting as
 * a render-to-render barrier would.
 */
static void
hk_chained_dependency(struct hk_cmd_buffer *cmd, unsigned chained,
                      VkPipelineStageFlags2 dst, bool image)
{
   if (!chained || hk_fragment_side(dst) ||
       !hk_render_stages(dst, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT))
      return;

   hk_chained_vertex_dep(cmd, chained, image);
}

/*
 * Follow the writes that barriers leaving the next render's vertex stage free
 * made available, through the barriers chained to them (whose first scope
 * meets their second: ALL_COMMANDS or COLOR_ATTACHMENT_OUTPUT chains to
 * FRAGMENT_SHADER). Returns whether this one chains to writes as memory (2) or
 * as an image's (1), or to neither (0).
 */
static unsigned
hk_chain(struct hk_cmd_buffer *cmd, const struct hk_barrier_stages *b)
{
   unsigned chained = 0;

   if (b->first & cmd->avail_img) {
      cmd->avail_img |= b->second;
      chained = 1;
   }
   if (b->first & cmd->avail_mem) {
      cmd->avail_mem |= b->second;
      chained = 2;
   }
   return chained;
}

/*
 * A memory or buffer barrier from render work to render work. Without a write
 * on its source side (nor one chained to it) it orders the next writes after
 * the previous reads only: from the vertex side, whose stages run in order,
 * that holds anyway; from the fragment side the next render's vertex stage
 * must wait only if it stores (or accesses images, for writes chained from an
 * image's). A write keeps the next vertex stage waiting.
 */
static void
hk_memory_dependency(struct hk_cmd_buffer *cmd,
                     const struct hk_barrier_stages *b)
{
   unsigned chained = hk_chain(cmd, b);

   if (!hk_render_to_render(b->src, b->dst)) {
      if (b->writes &&
          hk_render_stages(b->src, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT))
         cmd->avail_mem |= b->second;
      hk_chained_dependency(cmd, chained, b->dst, false);
      return;
   }

   if (b->writes)
      cmd->vertex_dep = true;
   else if (chained)
      hk_chained_vertex_dep(cmd, chained, false);
   else if (!hk_vertex_side(b->src))
      cmd->vertex_dep_exec = true;
}

/* An image barrier concerns that image alone, which the next render's vertex
 * side reaches only through an image or texture instruction */
static void
hk_image_dependency(struct hk_cmd_buffer *cmd,
                    const struct hk_barrier_stages *b)
{
   unsigned chained = hk_chain(cmd, b);

   if (!hk_render_to_render(b->src, b->dst)) {
      if (b->writes &&
          hk_render_stages(b->src, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT))
         cmd->avail_img |= b->second;
      hk_chained_dependency(cmd, chained, b->dst, true);
      return;
   }

   if (chained)
      hk_chained_vertex_dep(cmd, chained, true);
   else
      cmd->vertex_dep_image = true;
}

/*
 * G15: a barrier recorded before any render of the command buffer waited
 * (head_live) may chain to writes that the command buffers before made
 * available, which are known only at submission (hk_queue_head): keep its
 * stages, and its source stages by what it asks of the next render's vertex
 * stage if it chains, as hk_chained_dependency and hk_chained_vertex_dep
 * decide (taking such writes as memory).
 */
static void
hk_head_dependency(struct hk_cmd_buffer *cmd, const struct hk_barrier_stages *b,
                   bool image)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   cmd->head_src |= b->first;
   cmd->head_dst |= b->second;

   if (hk_fragment_side(b->dst) ||
       !hk_render_stages(b->dst, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT))
      return;

   if (image && !HK_PERF(dev, IMGCHAIN))
      cmd->head_img |= b->first;
   else
      cmd->head_mem |= b->first;
}

static void
hk_barrier(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 src,
           VkAccessFlags2 src_access, VkPipelineStageFlags2 dst, bool image)
{
   const struct hk_barrier_stages b = {
      .src = src,
      .dst = dst,
      .first = hk_first_scope(src),
      .second = hk_second_scope(dst),
      .writes = src_access & ~HK_READ_ACCESSES,
   };

   if (cmd->head_live)
      hk_head_dependency(cmd, &b, image);

   if (image)
      hk_image_dependency(cmd, &b);
   else
      hk_memory_dependency(cmd, &b);
}

/*
 * G15: a dependency from render work to render work keeps the next render's
 * vertex stage behind the previous render's fragment stage, as without
 * DRM_ASAHI_RENDER_OVERLAP_VERTEX every render's is. The fragment stages run
 * in order either way, but a fragment stage that reads what the one before
 * stored then starts right at that one's retire, before its stores are
 * visible, where the vertex stage between them otherwise gives them time.
 */
void
hk_cmd_buffer_dependency(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *m = &info->pMemoryBarriers[i];
      hk_barrier(cmd, m->srcStageMask, m->srcAccessMask, m->dstStageMask,
                 false);
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *m = &info->pBufferMemoryBarriers[i];
      hk_barrier(cmd, m->srcStageMask, m->srcAccessMask, m->dstStageMask,
                 false);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *m = &info->pImageMemoryBarriers[i];
      hk_barrier(cmd, m->srcStageMask, m->srcAccessMask, m->dstStageMask, true);
   }
}

/*
 * rpmerge (unless HK_PERFTEST=norpmerge): a render pass instance and the next
 * one on the same attachments run as one render, when only barriers the render honours sit
 * between them. vkd3d-proton ends each pass with a barrier from the
 * attachments' writes to their next accesses (its tiler path,
 * d3d12_command_list_sync_tiler_renderpass_writes) and clears a render
 * target's rectangle in a pass of its own before the pass that draws on it
 * (d3d12_command_list_load_attachment). In a Cyberpunk 2077 frame about 32
 * passes load what the pass before them stored with only such barriers
 * between, 30 of them after a rectangle's clear (a pass log's count).
 *
 * One render runs the first pass's background program and loads, the passes'
 * draws in order and the last one's end-of-tile program and stores. Each
 * tile's pixels see the first pass's fragment work before the next one's,
 * as the barrier's attachment accesses need: those are a pixel's own (an
 * attachment read through memory, sampled or as an input attachment, is
 * not, and ends the merge). What else a barrier orders the render does not:
 * the next pass's vertex stage, and its fragment stage on a tile, may run
 * before the first pass's fragment stage on another tile. Those must store
 * nothing when the barrier's destination stages reach them, since the
 * barrier orders them after the earlier reads; and the earlier passes must
 * store nothing when it makes writes other than the attachments' visible
 * (hk_queue.c checks both: the shaders are known at submission).
 *
 * At the next pass's start (hk_rp_merge_begin) its attachments must be the
 * same views of the same memory in the same formats, its load ops none of a
 * clear in the background program, and none of its store ops one that would
 * lose what the pass before stored (hk_rp_merge_ops). A submission then links
 * the two passes' streams as a render chain's (hk_queue.c), as long as no
 * other stream sits between them.
 */
#define HK_RPM_ATT_ACCESS                                                      \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                            \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |                           \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT)

/* Destination stages of the fragment shader and before it on a tile */
#define HK_RPM_FS_STAGES                                                       \
   (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |             \
    VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT)

/* Destination stages that reach no shader of the next pass: its tiles' last
 * stages, or work outside a render, which waits for the render before it */
#define HK_RPM_LATE_STAGES                                                     \
   (VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |                          \
    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |                                   \
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_HOST_BIT |       \
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |                                   \
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |      \
    VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |           \
    VK_PIPELINE_STAGE_2_CLEAR_BIT |                                            \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |                 \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |                  \
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |                           \
    VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR |                                 \
    VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR)

/*
 * rpmerge2 (unless HK_PERFTEST=norpmerge2): a barrier between the passes
 * concerns their attachments' memory only through its first scope (its stages and those
 * logically earlier), which must meet the stages their accesses reach: the
 * attachments' own (a depth write at the early tests, which a fragment-shader
 * source takes in), and the destination stages (and those logically later) of
 * the barriers recorded since whose first scope met them. A barrier naming
 * the attachments' memory (an image barrier on a view's subresources or
 * aliasing them, a buffer barrier on it) concerns it whatever its stages. And
 * one that concerns it orders a non-attachment access only at a stage the
 * render runs: work outside a render (compute, copies, the host) is recorded
 * after the later pass, as no stream sits between the two, and waits for the
 * whole render (each command waits on those before it, hk_queue.c).
 *
 * Metal on G15 keeps the same in one render: AGXMetalG15X 27.2's render
 * encoder emits a VDM barrier word for a barrier from the vertex stage to the
 * vertex stage, nothing from it to the fragment stage, and ends the render
 * (restartRenderPass) only for one from the fragment stage; D3DMetal 4.0b3
 * tracks a barrier per resource and ends a render encoder only when the
 * resource's producer is that encoder (MPLCommandList::
 * CheckBarrierDependencies). rp-merge2.md.
 */
#define HK_RPM_ATT_STAGES                                                      \
   (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)

/* Destination stages of work outside a render (the end of the pipe: none) */
#define HK_RPM_OUTSIDE_STAGES                                                  \
   (VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |    \
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |      \
    VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |           \
    VK_PIPELINE_STAGE_2_CLEAR_BIT |                                            \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |                 \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |                  \
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |                           \
    VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR |                                 \
    VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR |                                 \
    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)

void
hk_rp_merge_count(struct hk_device *dev, enum hk_rpm what)
{
   if (HK_PERF(dev, RPMSTATS))
      p_atomic_inc(&dev->rpm.count[what]);
}

/*
 * The counts on stderr: every 5 s from a submission and at the device's end,
 * cumulative, so that a run's last line is its whole.
 */
void
hk_rp_merge_report(struct hk_device *dev, bool final)
{
   if (!HK_PERF(dev, RPMSTATS) || dev->dev.params.gpu_generation < 15)
      return;

   uint64_t now = os_time_get_nano();
   uint64_t then = p_atomic_read(&dev->rpm.printed_ns);

   if (!final && now < then + 5000000000ull)
      return;

   if (p_atomic_cmpxchg(&dev->rpm.printed_ns, then, now) != then && !final)
      return;

   uint64_t c[HK_RPM_COUNT], any = 0;
   for (unsigned i = 0; i < HK_RPM_COUNT; ++i) {
      c[i] = p_atomic_read(&dev->rpm.count[i]);
      any |= c[i];
   }

   if (!any)
      return;

   fprintf(stderr,
           "hk-exp: rpmerge: joined %" PRIu64 " of %" PRIu64
           " candidates (%" PRIu64
           " after a suspension); refused: barrier %" PRIu64 " event %" PRIu64
           " pass %" PRIu64 " targets %" PRIu64 " clear %" PRIu64
           " store-none %" PRIu64 " stream %" PRIu64 " stores %" PRIu64
           " inputs %" PRIu64 " resolves %" PRIu64 " release %" PRIu64
           "; across command buffers joined %" PRIu64 " of %" PRIu64
           " candidates; refused: head %" PRIu64 " barrier %" PRIu64
           " pass %" PRIu64 " render %" PRIu64 " release %" PRIu64
           "; on some of the targets joined %" PRIu64 " of %" PRIu64
           " candidates; refused: reads %" PRIu64 "%s\n",
           c[HK_RPM_JOINED], c[HK_RPM_CANDIDATE], c[HK_RPM_RESUMED],
           c[HK_RPM_BARRIER], c[HK_RPM_EVENT], c[HK_RPM_PASS],
           c[HK_RPM_TARGETS], c[HK_RPM_CLEAR], c[HK_RPM_STORE_NONE],
           c[HK_RPM_STREAM], c[HK_RPM_STORES], c[HK_RPM_INPUTS],
           c[HK_RPM_RESOLVES], c[HK_RPM_RELEASE], c[HK_RPM_XJOINED],
           c[HK_RPM_XCANDIDATE], c[HK_RPM_XHEAD], c[HK_RPM_XBARRIER],
           c[HK_RPM_XPASS], c[HK_RPM_XSTREAM], c[HK_RPM_XRELEASE],
           c[HK_RPM_SUBJOINED], c[HK_RPM_SUBSET], c[HK_RPM_SUBREADS], final ? " (end)" : "");
}

/* The pass that ended last is not continued by the next one */
void
hk_rp_merge_refuse(struct hk_cmd_buffer *cmd, enum hk_rpm why)
{
   /* xrpm: nor, before the command buffer's first stream (an event there),
    * the last pass of a command buffer before */
   if (cmd->xrpm.open)
      cmd->xrpm.refused = true;

   if (!cmd->rpm.cs)
      return;

   cmd->rpm.cs = NULL;
   hk_rp_merge_count(hk_cmd_buffer_device(cmd), why);
}

/* The memory of a view's image, its planes' span */
static void
hk_rp_merge_image_range(const struct hk_image *image, uint64_t *lo,
                        uint64_t *hi)
{
   *lo = UINT64_MAX;
   *hi = 0;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      uint64_t addr = hk_image_base_address(image, p);
      *lo = MIN2(*lo, addr);
      *hi = MAX2(*hi, addr + image->planes[p].layout.size_B);
   }
}

static bool
hk_rp_merge_overlaps(const struct hk_rpm_state *rpm, uint64_t lo, uint64_t hi,
                     const struct vk_image *skip)
{
   for (unsigned i = 0; i < ARRAY_SIZE(rpm->views); ++i) {
      const struct hk_image_view *view = rpm->views[i];

      if (view && view->vk.image != skip && lo < rpm->mem[i].hi &&
          rpm->mem[i].lo < hi)
         return true;
   }

   return false;
}

/* The attachments (by slot) of the pass that ended whose subresources an
 * image barrier names; *alias: it names memory they alias */
static uint16_t
hk_rp_merge_image_slots(const struct hk_rpm_state *rpm,
                        const struct hk_image *image,
                        const VkImageSubresourceRange *r, bool *alias)
{
   uint16_t slots = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(rpm->views); ++i) {
      const struct hk_image_view *view = rpm->views[i];
      if (!view || view->vk.image != &image->vk)
         continue;

      uint32_t levels = vk_image_subresource_level_count(&image->vk, r);
      uint32_t layers = vk_image_subresource_layer_count(&image->vk, r);
      uint32_t level = view->vk.base_mip_level;
      uint32_t layer = view->vk.base_array_layer;

      if (level >= r->baseMipLevel && level < r->baseMipLevel + levels &&
          (image->vk.image_type == VK_IMAGE_TYPE_3D ||
           (layer < r->baseArrayLayer + layers &&
            r->baseArrayLayer < layer + view->vk.layer_count)))
         slots |= BITFIELD_BIT(i);
   }

   uint64_t lo, hi;
   hk_rp_merge_image_range(image, &lo, &hi);
   *alias = hk_rp_merge_overlaps(rpm, lo, hi, &image->vk);
   return slots;
}

/* A barrier of a command, the memory, buffer and image barriers in order */
static unsigned
hk_rpm_bar_count(const VkDependencyInfo *info)
{
   return info->memoryBarrierCount + info->bufferMemoryBarrierCount +
          info->imageMemoryBarrierCount;
}

static struct hk_rpm_bar
hk_rpm_bar_get(const VkDependencyInfo *info, unsigned i)
{
   struct hk_rpm_bar out = {.first = i == 0};
   const void *pNext;

   if (i < info->memoryBarrierCount) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];

      out.src = b->srcStageMask;
      out.dst = b->dstStageMask;
      out.src_access = b->srcAccessMask;
      out.dst_access = b->dstAccessMask;
      out.memory = true;
      pNext = b->pNext;
   } else if ((i -= info->memoryBarrierCount) <
              info->bufferMemoryBarrierCount) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      VK_FROM_HANDLE(hk_buffer, buffer, b->buffer);
      uint64_t size = vk_buffer_range(&buffer->vk, b->offset, b->size);

      out.src = b->srcStageMask;
      out.dst = b->dstStageMask;
      out.src_access = b->srcAccessMask;
      out.dst_access = b->dstAccessMask;
      out.lo = hk_buffer_address(buffer, b->offset, false);
      out.hi = out.lo + size;
      out.refuse = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      pNext = b->pNext;
   } else {
      i -= info->bufferMemoryBarrierCount;
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, b->image);

      out.src = b->srcStageMask;
      out.dst = b->dstStageMask;
      out.src_access = b->srcAccessMask;
      out.dst_access = b->dstAccessMask;
      out.image = image;
      out.range = b->subresourceRange;
      out.refuse = b->srcQueueFamilyIndex != b->dstQueueFamilyIndex;
      pNext = b->pNext;
   }

   const VkMemoryBarrierAccessFlags3KHR *access3 =
      vk_find_struct_const(pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
   if (access3 && (access3->srcAccessMask3 || access3->dstAccessMask3))
      out.refuse = true;

   return out;
}

/* What a barrier names: no attachment, an attachment's memory, or all memory
 * (a memory barrier) */
enum hk_rpm_covers {
   HK_RPM_COVERS_NONE,
   HK_RPM_COVERS_NAMED,
   HK_RPM_COVERS_ALL,
};

/* One barrier between the passes: whether one render honours it, and what it
 * asks of the passes' shaders then (rpm->order). reach: the stages the
 * attachments' accesses reached before its command (rpmerge2) */
static bool
hk_rp_merge_dependency(struct hk_device *dev, struct hk_rpm_state *rpm,
                       const struct hk_rpm_bar *b, VkPipelineStageFlags2 reach)
{
   if (b->refuse)
      return false;

   /* The attachments it names, and whether it names other memory of theirs
    * (another image or a buffer aliasing it) */
   enum hk_rpm_covers covers;
   uint16_t slots = 0;
   bool alias = false;
   if (b->memory) {
      covers = HK_RPM_COVERS_ALL;
      for (unsigned i = 0; i < ARRAY_SIZE(rpm->views); ++i)
         slots |= rpm->views[i] ? BITFIELD_BIT(i) : 0;
   } else if (b->image) {
      slots = hk_rp_merge_image_slots(rpm, b->image, &b->range, &alias);
      covers = slots || alias ? HK_RPM_COVERS_NAMED : HK_RPM_COVERS_NONE;
   } else {
      alias = b->hi > b->lo && hk_rp_merge_overlaps(rpm, b->lo, b->hi, NULL);
      covers = alias ? HK_RPM_COVERS_NAMED : HK_RPM_COVERS_NONE;
   }

   bool att = covers != HK_RPM_COVERS_NONE;
   bool inside = true;

   if (!HK_PERF(dev, NORPMERGE2)) {
      if (covers == HK_RPM_COVERS_ALL)
         att = hk_first_scope(b->src) & reach;

      inside = vk_expand_pipeline_stage_flags2(b->dst) & ~HK_RPM_OUTSIDE_STAGES;
   }

   /* The attachments accessed through memory (sampled, as storage) inside a
    * render. xrpm: but for an alias, the next pass may not access them so
    * if it writes each by its ops (hk_rp_merge_writes), which it must then */
   if (att && inside && (b->dst_access & ~HK_RPM_ATT_ACCESS)) {
      if (alias || HK_PERF(dev, NOXRPMERGE))
         return false;

      rpm->release |= slots;
   }

   if (b->src_access & ~(HK_RPM_ATT_ACCESS | HK_READ_ACCESSES))
      rpm->order |= HK_RPM_ORDER_A;

   if (b->dst & HK_RPM_FS_STAGES)
      rpm->order |= HK_RPM_ORDER_B_FS;

   if (b->dst & ~(HK_RPM_FS_STAGES | HK_RPM_LATE_STAGES))
      rpm->order |= HK_RPM_ORDER_B_ALL;

   return true;
}

/* Barriers between the passes, by command (hk_rpm_bar's first): the barriers
 * of one command take effect together, each meeting the stages reached
 * before it, and those it reaches count from the next command */
static bool
hk_rp_merge_weigh(struct hk_device *dev, struct hk_rpm_state *rpm,
                  const struct hk_rpm_bar *bars, unsigned n)
{
   VkPipelineStageFlags2 reached = 0;

   for (unsigned i = 0; i < n; ++i) {
      if (bars[i].first) {
         rpm->reach |= reached;
         reached = 0;
      }

      if (!hk_rp_merge_dependency(dev, rpm, &bars[i], rpm->reach))
         return false;

      if (hk_first_scope(bars[i].src) & rpm->reach)
         reached |= hk_second_scope(bars[i].dst);
   }

   rpm->reach |= reached;
   return true;
}

void
hk_rp_merge_barrier(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info)
{
   if (!cmd->rpm.cs)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VkPipelineStageFlags2 reach = cmd->rpm.reach, reached = 0;
   unsigned n = hk_rpm_bar_count(info);

   for (unsigned i = 0; i < n; ++i) {
      struct hk_rpm_bar b = hk_rpm_bar_get(info, i);

      if (!hk_rp_merge_dependency(dev, &cmd->rpm, &b, reach)) {
         hk_rp_merge_refuse(cmd, HK_RPM_BARRIER);
         return;
      }

      if (hk_first_scope(b.src) & reach)
         reached |= hk_second_scope(b.dst);
   }

   cmd->rpm.reach |= reached;
}

/* xrpm: a command buffer's barriers before its first stream, kept for a
 * submission to weigh (hk_xrpm_joins) */
void
hk_xrpm_barrier(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info)
{
   if (!cmd->xrpm.open || cmd->xrpm.refused)
      return;

   unsigned n = hk_rpm_bar_count(info);
   unsigned have = util_dynarray_num_elements(&cmd->xrpm.bars,
                                              struct hk_rpm_bar);

   if (have + n > HK_XRPM_MAX_BARS) {
      cmd->xrpm.refused = true;
      return;
   }

   for (unsigned i = 0; i < n; ++i) {
      struct hk_rpm_bar b = hk_rpm_bar_get(info, i);
      util_dynarray_append(&cmd->xrpm.bars, b);
   }
}

static bool
hk_rp_merge_has_flags(const struct hk_rendering_state *render)
{
   bool flags = render->depth_att.flags || render->stencil_att.flags;

   for (unsigned i = 0; i < render->color_att_count; ++i)
      flags |= render->color_att[i].flags;

   return flags;
}

static const struct hk_image_view *
hk_rp_merge_view(const struct hk_rendering_state *render, unsigned i)
{
   if (i == HK_MAX_RTS)
      return render->depth_att.iview;
   else if (i == HK_MAX_RTS + 1)
      return render->stencil_att.iview;
   else
      return i < render->color_att_count ? render->color_att[i].iview : NULL;
}

/* The attachments' memory, by their views */
static void
hk_rp_merge_fill_mem(struct hk_rpm_state *rpm)
{
   for (unsigned i = 0; i < ARRAY_SIZE(rpm->views); ++i) {
      rpm->mem[i].lo = rpm->mem[i].hi = 0;

      if (rpm->views[i]) {
         hk_rp_merge_image_range(
            container_of(rpm->views[i]->vk.image, struct hk_image, vk),
            &rpm->mem[i].lo, &rpm->mem[i].hi);
      }
   }
}

/* Whether the next pass may continue the one that ends with its last
 * stream cs as one render (out: its views and shape): it leaves nothing for
 * after its end-of-tile program (a resolve) and reads its attachments only
 * through its tiles. A suspension is the caller's. */
static bool
hk_rp_merge_ends(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                 struct hk_rpm_state *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (HK_PERF(dev, NORPMERGE) || dev->dev.params.gpu_generation < 15 || !cs ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || cmd->in_meta ||
       cmd->resolving ||
       (render->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
       render->eot_resolve || agx_tilebuffer_spills(&render->tilebuffer) ||
       hk_rp_merge_has_flags(render) ||
       render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;

   bool any = false;
   for (unsigned i = 0; i < ARRAY_SIZE(out->views); ++i) {
      const struct hk_image_view *view = hk_rp_merge_view(render, i);

      if (i < render->color_att_count &&
          render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;

      out->views[i] = view;
      any |= view != NULL;
   }

   if (!any)
      return false;

   hk_rp_merge_fill_mem(out);
   out->color_count = render->color_att_count;
   out->layer_count = render->layer_count;
   out->view_mask = render->view_mask;
   out->samples = render->tilebuffer.nr_samples;
   out->tib = render->tilebuffer;
   for (unsigned i = 0; i < HK_MAX_RTS; ++i)
      out->marks_step[i] = render->color_att[i].marks_step;
   out->stored = render->stored;
   out->order = 0;
   out->reach = HK_RPM_ATT_STAGES;
   out->susp = out->resumed = false;
   out->release = 0;
   out->cs = cs;
   return true;
}

/* xrpm: a stream's pass shape, and as a tail what it stored and what the
 * barriers after it ask */
static void
hk_xrpm_keep(struct hk_cs *cs, const struct hk_rpm_state *rpm)
{
   cs->xrpm.color_count = rpm->color_count;
   cs->xrpm.layer_count = rpm->layer_count;
   cs->xrpm.view_mask = rpm->view_mask;
   cs->xrpm.samples = rpm->samples;
   cs->xrpm.stored = rpm->stored;
   cs->xrpm.order = rpm->order;
   cs->xrpm.release = rpm->release;
   cs->xrpm.reach = rpm->reach;
}

/* Two views that render to the same memory the same way */
static bool
hk_rp_merge_same_view(const struct hk_image_view *a,
                      const struct hk_image_view *b)
{
   if (a == b)
      return true;

   return a && b && a->vk.image == b->vk.image &&
          a->vk.view_type == b->vk.view_type && a->vk.format == b->vk.format &&
          a->vk.base_mip_level == b->vk.base_mip_level &&
          a->vk.base_array_layer == b->vk.base_array_layer &&
          a->vk.layer_count == b->vk.layer_count;
}

/* The command buffer's last stream but for works that a submission may leave out
 * (hk_cs::marks_step): one it keeps, it finds between two passes itself */
static struct hk_cs *
hk_last_stream(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_rev(struct hk_cs, cs, &cmd->control_streams, node) {
      if (!cs->marks_step)
         return cs;
   }

   return NULL;
}

/* A pass that resumed the suspended one of prev ends with no stream: the
 * suspended pass ended with prev->cs, if that is still the command buffer's
 * last stream and the two parts agree (Vulkan has them agree) */
static void
hk_rp_merge_resumed(struct hk_cmd_buffer *cmd, const struct hk_rpm_state *prev)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   VkRenderingFlags sr =
      render->flags & (VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT);

   /* Suspended again with nothing drawn: still pending */
   if (sr == (VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT)) {
      cmd->rpm = *prev;
      return;
   }

   struct hk_rpm_state now;
   if (sr != VK_RENDERING_RESUMING_BIT ||
       !prev->cs || prev->cs != hk_last_stream(cmd) ||
       !hk_rp_merge_ends(cmd, prev->cs, &now) ||
       now.stored != prev->stored || now.color_count != prev->color_count ||
       now.layer_count != prev->layer_count ||
       now.view_mask != prev->view_mask || now.samples != prev->samples)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(now.views); ++i) {
      if (!hk_rp_merge_same_view(now.views[i], prev->views[i]))
         return;
   }

   cmd->rpm = *prev;
   cmd->rpm.susp = false;
   cmd->rpm.resumed = true;
   cmd->rpm.cs->xrpm_susp = false;
}

/* A pass ends with its last stream cs: the next may continue it as one
 * render (hk_rp_merge_ends) */
void
hk_rp_merge_end(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_rpm_state prev = cmd->rpm;
   struct hk_rpm_state st;

   cmd->rpm.cs = NULL;

   /* rpsubset: a pass in the tiles of the one before is the last of their
    * render: its layout is not that of a pass on its targets alone */
   if (render->subset.taken)
      return;

   if (render->subset.prev)
      hk_rp_merge_count(dev, HK_RPM_TARGETS);

   /* xrpm: vkd3d-proton suspends every pass it begins, in case the list
    * ends in it, and ends one the list goes past by resuming it with
    * nothing drawn */
   if (!cs) {
      if (prev.cs && prev.susp)
         hk_rp_merge_resumed(cmd, &prev);

      return;
   }

   if (!hk_rp_merge_ends(cmd, cs, &st))
      return;

   /* xrpm: a suspended pass goes on where it resumes. A pass that resumes it
    * with no stream ends it: in this command buffer (vkd3d-proton's end of a
    * pass inside a list), the next pass here may continue it; in a later one
    * (vkd3d-proton's fix-up, when the next list begins with a barrier), a
    * submission may join it to a later command buffer's first pass
    * (hk_queue.c) */
   if (render->flags & VK_RENDERING_SUSPENDING_BIT) {
      if (!HK_PERF(dev, NOXRPMERGE)) {
         hk_xrpm_keep(cs, &st);
         cs->xrpm_susp = true;
         st.susp = true;
         cmd->rpm = st;
      }

      return;
   }

   cmd->rpm = st;
}

/* A pass that may not continue another: meta, a resolve, a resumption, one
 * recorded in secondaries, a spilled tilebuffer, attachment flags */
static bool
hk_rp_merge_alone(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   return cmd->in_meta || cmd->resolving ||
          (render->flags &
           (VK_RENDERING_RESUMING_BIT |
            VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)) ||
          agx_tilebuffer_spills(&render->tilebuffer) ||
          hk_rp_merge_has_flags(render);
}

/* A pass's attachments loaded by a clear in its background program (a clear
 * by draw, an incomplete render area's, runs in the pass), and its colour
 * attachments whose store op leaves a render without what the pass before
 * stored: STORE_OP_NONE, and with an incomplete render area DONT_CARE, which
 * gives up the texels inside the area alone */
static void
hk_rp_merge_ops(const VkRenderingInfo *info, bool incomplete_render_area,
                bool *clear, uint8_t *store_none)
{
   const VkRenderingAttachmentInfo *atts[HK_MAX_RTS + 2] = {
      [HK_MAX_RTS] = info->pDepthAttachment,
      [HK_MAX_RTS + 1] = info->pStencilAttachment,
   };
   for (unsigned i = 0; i < info->colorAttachmentCount; ++i)
      atts[i] = &info->pColorAttachments[i];

   *clear = false;
   *store_none = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(atts); ++i) {
      if (!atts[i] || atts[i]->imageView == VK_NULL_HANDLE)
         continue;

      if (atts[i]->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          !incomplete_render_area)
         *clear = true;

      /* The render's stores are the last pass's: depth and stencil are
       * stored whatever the op (hk_trim_zls), a colour attachment not */
      if (i < HK_MAX_RTS &&
          (atts[i]->storeOp == VK_ATTACHMENT_STORE_OP_NONE ||
           (atts[i]->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
            incomplete_render_area)))
         *store_none |= BITFIELD_BIT(i);
   }
}

/*
 * xrpm: the attachments (by slot, as hk_rp_merge_view's) a pass writes by its
 * ops alone (a store op other than NONE, a clear, a resolve) with no
 * feedback loop possible: no attachment flags, and its image made without
 * VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT (which a feedback loop
 * needs: VUID-VkRenderingAttachmentInfo-imageView-10780). None of the pass's
 * commands may access such an attachment other than as an attachment
 * (VUID-vkCmdDraw-None-10795, 10796, 10797; as an input attachment they may,
 * which hk_chain_reads_attachments sees), and a later command that does
 * waits for the pass's own stores through a barrier after the pass: a
 * barrier before it that makes the attachment's memory available to such
 * accesses orders nothing that joining the pass to the one before moves
 * (Elden Ring's lists hand each render target to the shaders after their
 * pass and back to the next pass's head, vkd3d-proton's G-buffer).
 */
static uint16_t
hk_rp_merge_writes(const VkRenderingInfo *info)
{
   const VkRenderingAttachmentInfo *atts[HK_MAX_RTS + 2] = {
      [HK_MAX_RTS] = info->pDepthAttachment,
      [HK_MAX_RTS + 1] = info->pStencilAttachment,
   };
   for (unsigned i = 0; i < MIN2(info->colorAttachmentCount, HK_MAX_RTS); ++i)
      atts[i] = &info->pColorAttachments[i];

   uint16_t writes = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(atts); ++i) {
      const VkRenderingAttachmentInfo *a = atts[i];
      if (!a || a->imageView == VK_NULL_HANDLE)
         continue;

      VK_FROM_HANDLE(hk_image_view, view, a->imageView);
      VkImageUsageFlags2KHR usage =
         view->vk.usage | view->vk.image->usage | view->vk.image->stencil_usage;

      if ((a->storeOp != VK_ATTACHMENT_STORE_OP_NONE ||
           a->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
           a->resolveMode != VK_RESOLVE_MODE_NONE) &&
          !(usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT) &&
          !vk_get_rendering_attachment_flags(a))
         writes |= BITFIELD_BIT(i);
   }

   return writes;
}

/* Whether two attachments of the pass that ended share texels, as a pass that
 * writes both may not have them */
static bool
hk_rp_merge_shares(const struct hk_rpm_state *rpm, unsigned i, unsigned j)
{
   const struct hk_image_view *a = rpm->views[i], *b = rpm->views[j];

   if (a->vk.image != b->vk.image)
      return rpm->mem[i].lo < rpm->mem[j].hi && rpm->mem[j].lo < rpm->mem[i].hi;

   return a->vk.base_mip_level == b->vk.base_mip_level &&
          a->vk.base_array_layer < b->vk.base_array_layer + b->vk.layer_count &&
          b->vk.base_array_layer < a->vk.base_array_layer + a->vk.layer_count;
}

/*
 * rpsubset (unless HK_PERFTEST=norpsubset): a pass on some of the attachments
 * of the one before it, in any order, may run in that one's render too, as its
 * last pass. Elden Ring's light pass writes two targets and tests the depth;
 * the next pass draws on one of them with the same depth, and its render
 * loaded and stored both again.
 *
 * The render has the tilebuffer layout of the pass before, which that one's
 * programs hold. So the next pass takes it: its draws' epilogs, and the
 * programs of its own render for a submission that does not join the two, find
 * each target at its slot there (hk_rp_subset::slot). A target the pass leaves
 * alone (rest) is one no draw of it writes, as VK_ATTACHMENT_UNUSED in
 * vkCmdSetRenderingAttachmentLocations makes one: an epilog marks the
 * components it writes (agx_tilebuffer_mark_units), so that a draw over the
 * whole layout does not hide what an earlier one left in it. The joined
 * render's end-of-tile program stores the rest with what the pass stores
 * (hk_cs::joined_eot), where the pass before stored it; the depth and stencil
 * a pass has not are stored as the pass before stores them (hk_chain_zls).
 *
 * What the join changes for the application is when the rest reach memory:
 * after the pass, not before it. Vulkan lets the pass access them, or what
 * aliases their memory, as a pass on all of them may not:
 *
 * - its shaders may read them, after a barrier that gives their memory to
 *   accesses other than as attachments inside a render (rpm->release), and
 *   with no barrier where the pass before left what was there (a colour target
 *   it does not store; of the depth and stencil no record is kept). Then its
 *   shaders must access no image: a buffer over the memory of an image that is
 *   not linear reads nothing defined (Vulkan, Memory Aliasing). A pass with a
 *   linear target is not followed so.
 * - its shaders may write that memory as another resource's, over which the
 *   store at the end would land: they must write none, whatever the barriers.
 * - the barriers between make the rest visible to the vertex stage of a later
 *   render, which follows them no more: they hold the next render as if they
 *   came after the pass (hk_rp_subset_admits).
 *
 * The draws are not known as the pass begins, and a layout for more targets
 * than the pass has is only worth its join: the first draw decides, by its
 * shaders. The rest of the pass's are weighed at submission (hk_queue.c).
 *
 * A pass with a target the one before has not is refused: a target's place in
 * the layout is compiled into the draws already recorded.
 */
static bool
hk_rp_subset_offer(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                   bool incomplete_render_area)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const struct hk_rpm_state *rpm = &cmd->rpm;
   const struct hk_render_registers *a = &rpm->cs->cr, *b = &render->cr;
   struct hk_rp_subset sub = {.tib = rpm->tib, .order = rpm->order};

   if (HK_PERF(hk_cmd_buffer_device(cmd), NORPSUBSET) ||
       render->layer_count != rpm->layer_count ||
       render->view_mask != rpm->view_mask ||
       render->tilebuffer.nr_samples != rpm->samples || a->width != b->width ||
       a->height != b->height || a->layers != b->layers ||
       a->linear_attachment || rpm->tib.depth_slot ||
       render->tilebuffer.tile_size != rpm->tib.tile_size ||
       render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE ||
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      return false;

   bool clear;
   uint8_t store_none;
   hk_rp_merge_ops(info, incomplete_render_area, &clear, &store_none);
   if (clear)
      return false;

   /* The attachments the pass writes by its ops, by the slots of the pass
    * before */
   const uint16_t zs = BITFIELD_RANGE(HK_MAX_RTS, 2);
   const uint16_t ops = hk_rp_merge_writes(info);
   uint16_t writes = ops & zs;
   uint8_t used = 0;

   for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
      const struct hk_image_view *view = hk_rp_merge_view(render, i);
      sub.slot[i] = HK_NO_SLOT;
      if (!view)
         continue;

      for (unsigned s = 0; s < HK_MAX_RTS && sub.slot[i] == HK_NO_SLOT; ++s) {
         if (!(used & BITFIELD_BIT(s)) &&
             hk_rp_merge_same_view(rpm->views[s], view))
            sub.slot[i] = s;
      }

      if (sub.slot[i] == HK_NO_SLOT ||
          render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE)
         return false;

      const uint8_t bit = BITFIELD_BIT(sub.slot[i]);
      if ((store_none & BITFIELD_BIT(i)) && (rpm->stored & bit))
         return false;

      used |= bit;
      writes |= ops & BITFIELD_BIT(i) ? bit : 0;
   }

   /* The depth and stencil of the pass before, or neither */
   const struct hk_image_view *z = render->depth_att.iview;
   const struct hk_image_view *s = render->stencil_att.iview;
   const struct hk_image_view *was_z = rpm->views[HK_MAX_RTS];
   const struct hk_image_view *was_s = rpm->views[HK_MAX_RTS + 1];

   if ((z || s) &&
       (!hk_rp_merge_same_view(was_z, z) || !hk_rp_merge_same_view(was_s, s)))
      return false;

   if (!used && !z && !s)
      return false;

   uint8_t rest = 0;
   for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
      if (!rpm->views[i] || (used & BITFIELD_BIT(i)))
         continue;

      u_foreach_bit(j, used) {
         if (hk_rp_merge_shares(rpm, i, j))
            return false;
      }

      rest |= BITFIELD_BIT(i);
      sub.views[i] = rpm->views[i];
      sub.marks_step[i] = rpm->marks_step[i];
   }

   sub.rest = rest & rpm->stored;
   sub.no_images = (rpm->release & ~writes) || (rest & ~rpm->stored) ||
                   (!z && !s && (was_z || was_s));
   sub.prev = rpm->cs;
   render->subset = sub;
   return true;
}

/* The first draw of a pass that hk_rp_subset_offer offered: whether the pass
 * joins the one before, which its stream then follows (the caller lays out the
 * tilebuffer anew: hk_rp_subset_decide) */
bool
hk_rp_subset_admits(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rp_subset *sub = &gfx->render.subset;
   struct hk_cs *cs = cmd->current_cs.gfx, *prev = sub->prev;

   sub->prev = NULL;

   /* Only the pass's first stream follows the pass before, with no other
    * between: nor one of the draw's own stages run by compute */
   bool ok = cs && gfx->render.nr_gfx_cs == 1 && !cs->stats.cmds &&
             !cmd->current_cs.pre_gfx && !prev->timestamp.end.handle &&
             !gfx->shaders[MESA_SHADER_TESS_CTRL] &&
             !gfx->shaders[MESA_SHADER_TESS_EVAL] &&
             !gfx->shaders[MESA_SHADER_GEOMETRY] &&
             !gfx->shaders[MESA_SHADER_TASK] && !gfx->shaders[MESA_SHADER_MESH];

   if (ok) {
      const struct list_head *n = cs->node.prev;
      while (n != &cmd->control_streams &&
             list_entry(n, struct hk_cs, node)->marks_step)
         n = n->prev;

      ok = n == &prev->node;
   }

   if (ok) {
      const struct hk_shader *fs =
         hk_main_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT]);
      const struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];

      ok = vs && !gfx->xfb_enabled &&
           !vs->variants[HK_VS_VARIANT_HW].b.info.writes_memory &&
           !(fs && (fs->info.fs.writes_memory ||
                    fs->info.fs.reads_input_attachments));

      if (ok && sub->no_images)
         ok = !vs->variants[HK_VS_VARIANT_HW].info.vs.accesses_images &&
              !(fs && fs->info.fs.accesses_images);
   }

   if (!ok) {
      hk_rp_merge_count(dev, HK_RPM_TARGETS);
      return false;
   }

   sub->taken = true;
   prev->merge_next = true;
   cs->merge_prev = cs->subset = true;
   cs->merge_order = sub->order;
   cs->subset_no_images = sub->no_images;

   /* The rest are stored after the pass: the barriers since the pass before
    * hold a later render's vertex stage as they would this one's */
   cmd->vertex_dep |= cs->cr.vertex_dep;
   cmd->vertex_dep_image |= cs->cr.vertex_dep_image;
   cmd->vertex_dep_exec |= cs->cr.vertex_dep_exec;
   cmd->avail_mem |= sub->avail_mem;
   cmd->avail_img |= sub->avail_img;
   cmd->head_live |= sub->head_live;

   hk_rp_merge_count(dev, HK_RPM_CANDIDATE);
   hk_rp_merge_count(dev, HK_RPM_SUBSET);
   return true;
}

/* A pass begins (render filled in from info): it may continue the pass that
 * ended last, which its first stream then follows in one render */
void
hk_rp_merge_begin(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                  bool incomplete_render_area)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_cs *prev = cmd->rpm.cs;

   if (!prev)
      return;

   /* A suspended pass: only its resumption may follow (Vulkan), which ends
    * it with no stream or goes on in a chain (hk_rp_merge_end) */
   if (cmd->rpm.susp) {
      if (!(render->flags & VK_RENDERING_RESUMING_BIT))
         cmd->rpm.cs = NULL;

      return;
   }

   if (hk_rp_merge_alone(cmd)) {
      hk_rp_merge_refuse(cmd, HK_RPM_PASS);
      return;
   }

   bool same = render->color_att_count == cmd->rpm.color_count &&
               render->layer_count == cmd->rpm.layer_count &&
               render->view_mask == cmd->rpm.view_mask &&
               render->tilebuffer.nr_samples == cmd->rpm.samples;

   for (unsigned i = 0; i < ARRAY_SIZE(cmd->rpm.views) && same; ++i)
      same =
         hk_rp_merge_same_view(cmd->rpm.views[i], hk_rp_merge_view(render, i));

   if (!same) {
      if (hk_rp_subset_offer(cmd, info, incomplete_render_area))
         cmd->rpm.cs = NULL;
      else
         hk_rp_merge_refuse(cmd, HK_RPM_TARGETS);

      return;
   }

   bool clear;
   uint8_t store_none;
   hk_rp_merge_ops(info, incomplete_render_area, &clear, &store_none);

   if (clear) {
      hk_rp_merge_refuse(cmd, HK_RPM_CLEAR);
      return;
   }

   if (store_none & cmd->rpm.stored) {
      hk_rp_merge_refuse(cmd, HK_RPM_STORE_NONE);
      return;
   }

   if (cmd->rpm.release & ~hk_rp_merge_writes(info)) {
      hk_rp_merge_refuse(cmd, HK_RPM_RELEASE);
      return;
   }

   render->merge = true;
   render->merge_order = cmd->rpm.order;
   prev->merge_next = true;
   cmd->rpm.cs = NULL;
   hk_rp_merge_count(hk_cmd_buffer_device(cmd), HK_RPM_CANDIDATE);
   if (cmd->rpm.resumed)
      hk_rp_merge_count(hk_cmd_buffer_device(cmd), HK_RPM_RESUMED);
}

/*
 * xrpm (unless HK_PERFTEST=noxrpmerge): rpmerge across a submission's command
 * buffers. vkd3d-proton chains a Direct3D 12 list's last pass to the next
 * list's first by suspending and resuming it (hk_queue.c's render chains),
 * but not when the next list begins with a barrier (its block_resume): the
 * pass then ends, in a fix-up command buffer that resumes it with nothing
 * drawn when it was suspended, and the next list's pass begins anew on the
 * same attachments. Elden Ring's shadow atlas and light targets split so
 * (r312's pass log). D3DMetal joins those lists' render encoders when the
 * barriers between do not need the encoder to end (MPLCommandList::
 * CheckBarrierDependencies, MergeEncoders); rpmerge's rule tells the same
 * here, with the barriers kept until the submission sees both passes.
 *
 * A command buffer keeps, until its first stream, the barriers it records
 * (hk_xrpm_barrier) and a stream-less pass that ends a resumed one
 * (hk_xrpm_resume_end); anything else that orders work there (an event)
 * refuses. Its first pass, beginning its first stream, records its shape and
 * ops (hk_xrpm_first); its last stream, if it ends a pass rpmerge would let
 * the next continue, the pass's shape, stores and the barriers since
 * (hk_xrpm_tail).
 */
void
hk_xrpm_first(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
              const VkRenderingInfo *info, bool incomplete_render_area)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (HK_PERF(dev, NOXRPMERGE) || HK_PERF(dev, NORPMERGE) ||
       dev->dev.params.gpu_generation < 15 || cmd->xrpm.refused ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       hk_rp_merge_alone(cmd))
      return;

   bool clear;
   hk_rp_merge_ops(info, incomplete_render_area, &clear,
                   &cs->xrpm_store_none);
   cs->xrpm_clear = clear;
   cs->xrpm_writes = hk_rp_merge_writes(info);
   cs->xrpm.color_count = render->color_att_count;
   cs->xrpm.layer_count = render->layer_count;
   cs->xrpm.view_mask = render->view_mask;
   cs->xrpm.samples = render->tilebuffer.nr_samples;
   cs->xrpm_first = true;
}

/* A pass ended with no stream: in a command buffer's head, one that resumed
 * a suspended pass and ends it (a fix-up); anything else there refuses */
void
hk_xrpm_resume_end(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (!cmd->xrpm.open || cmd->xrpm.refused)
      return;

   if (!(render->flags & VK_RENDERING_RESUMING_BIT) ||
       (render->flags & VK_RENDERING_SUSPENDING_BIT) || cmd->xrpm.resume_end) {
      cmd->xrpm.refused = true;
      return;
   }

   cmd->xrpm.resume_end = true;
   cmd->xrpm.bars_at_resume =
      util_dynarray_num_elements(&cmd->xrpm.bars, struct hk_rpm_bar);
}

/* At the command buffer's end: its last stream, if it ends a pass a later
 * command buffer's first may continue (rpmerge's, with the barriers since,
 * or a suspended one's) */
void
hk_xrpm_tail(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   struct hk_cs *last = hk_last_stream(cmd);

   if (HK_PERF(dev, NOXRPMERGE) || !last)
      return;

   if (last == cmd->rpm.cs && !cmd->rpm.susp) {
      hk_xrpm_keep(last, &cmd->rpm);
      last->xrpm_tail = true;
   } else if (last->type == HK_CS_VDM && last->xrpm_susp && last->suspends) {
      last->xrpm.order = 0;
      last->xrpm.release = 0;
      last->xrpm.reach = HK_RPM_ATT_STAGES;
      last->xrpm_tail = true;
   }
}

/*
 * At submission: whether b, a command buffer's first stream, continues the
 * pass that a, an earlier command buffer's last, ends, with the command
 * buffers between[] (no stream) between them. Their heads and b's must hold
 * only barriers one render honours (as hk_rp_merge_barrier weighs them,
 * after those recorded after a in its command buffer), and for a suspended
 * a first a pass that resumes and ends it; b's pass must begin on the same
 * attachments with no clear and store what a stored. order: what the
 * barriers ask of the shaders (HK_RPM_ORDER_*), which the caller weighs with
 * the passes' stores.
 */
bool
hk_xrpm_joins(struct hk_device *dev, const struct hk_cs *a,
              const struct hk_cs *b, struct vk_command_buffer *const *between,
              unsigned nr_between, uint8_t *order)
{
   struct hk_rpm_state st = {
      .cs = (struct hk_cs *)a,
      .color_count = a->xrpm.color_count,
      .layer_count = a->xrpm.layer_count,
      .view_mask = a->xrpm.view_mask,
      .samples = a->xrpm.samples,
      .stored = a->xrpm.stored,
      .order = a->xrpm.order,
      .reach = a->xrpm.reach,
      .release = a->xrpm.release,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(st.views); ++i)
      st.views[i] = a->att_views[i];

   hk_rp_merge_fill_mem(&st);

   bool resumed = !a->xrpm_susp;

   for (unsigned k = 0; k <= nr_between; ++k) {
      const struct hk_cmd_buffer *cmd =
         k < nr_between ? container_of(between[k], struct hk_cmd_buffer, vk)
                        : b->cmd;

      /* A command buffer between with a stream gone (a pass begun and
       * dropped) recorded more than its head says */
      if (cmd->xrpm.refused || (k < nr_between && !cmd->xrpm.open)) {
         hk_rp_merge_count(dev, HK_RPM_XHEAD);
         return false;
      }

      const struct hk_rpm_bar *bars = util_dynarray_begin(&cmd->xrpm.bars);
      unsigned n = util_dynarray_num_elements(&cmd->xrpm.bars,
                                              struct hk_rpm_bar);

      /* A suspended pass resumes before anything else (Vulkan) */
      if (cmd->xrpm.resume_end) {
         if (resumed || cmd->xrpm.bars_at_resume) {
            hk_rp_merge_count(dev, HK_RPM_XHEAD);
            return false;
         }

         resumed = true;
      }

      if (n && !resumed) {
         hk_rp_merge_count(dev, HK_RPM_XHEAD);
         return false;
      }

      if (!hk_rp_merge_weigh(dev, &st, bars, n)) {
         hk_rp_merge_count(dev, HK_RPM_XBARRIER);
         return false;
      }
   }

   if (!resumed) {
      hk_rp_merge_count(dev, HK_RPM_XHEAD);
      return false;
   }

   bool same = !b->xrpm_clear && !(b->xrpm_store_none & a->xrpm.stored) &&
               b->xrpm.color_count == a->xrpm.color_count &&
               b->xrpm.layer_count == a->xrpm.layer_count &&
               b->xrpm.view_mask == a->xrpm.view_mask &&
               b->xrpm.samples == a->xrpm.samples;

   for (unsigned i = 0; i < ARRAY_SIZE(st.views) && same; ++i)
      same = hk_rp_merge_same_view(st.views[i], b->att_views[i]);

   if (!same) {
      hk_rp_merge_count(dev, HK_RPM_XPASS);
      return false;
   }

   if (st.release & ~b->xrpm_writes) {
      hk_rp_merge_count(dev, HK_RPM_XRELEASE);
      return false;
   }

   *order = st.order;
   return true;
}

/* G15's ray unit: inside a structure build, a barrier between
 * its passes (vk_bvh_build_barrier_compute_to_compute and the builder's own,
 * from compute or a transfer to compute or an indirect launch) keeps the
 * compute stream: the CDM barrier after the pass's launches (hk_cdm_order)
 * makes the next launch wait for their writes, as Metal's builder orders its
 * passes inside one encoder (encodeBarrier between them, AGXMetalG15X_M1_272
 * encodeBuildMediumBVHs 0x24c009e44, encodeTopDownBuilds 0x24c00cac0). Every
 * launch of a build is a compute one of this stream, hk's fills and copies
 * too; one with an image or a buffer barrier, or a render open, ends it.
 */
static bool
hk_bvh_barrier_in_stream(struct hk_cmd_buffer *cmd, const VkDependencyInfo *dep)
{
   const VkPipelineStageFlags2 src_ok =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
   const VkPipelineStageFlags2 dst_ok =
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;

   if (!cmd->bvh_stream || cmd->current_cs.gfx || !dep->memoryBarrierCount ||
       dep->bufferMemoryBarrierCount || dep->imageMemoryBarrierCount)
      return false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if ((b->srcStageMask & ~src_ok) || (b->dstStageMask & ~dst_ok) ||
          !b->dstStageMask)
         return false;
   }

   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* The video queue runs on the CPU in submission order: its decodes and
    * queries finish before the next command */
   if (hk_cmd_buffer_is_video(cmd))
      return;

   hk_rp_merge_barrier(cmd, pDependencyInfo);
   hk_xrpm_barrier(cmd, pDependencyInfo);
   hk_cmd_buffer_dependency(cmd, pDependencyInfo);

   if (HK_PERF(dev, NOBARRIER)) {
      hk_image_transitions(cmd, pDependencyInfo);
      return;
   }

   perf_debug(cmd, "Pipeline barrier");

   if (hk_bvh_barrier_in_stream(cmd, pDependencyInfo)) {
      if (cmd->current_cs.cs)
         hk_cdm_order(cmd, cmd->current_cs.cs);
      return;
   }

   /* The big hammer. We end both compute and graphics batches. Ending compute
    * here is necessary to properly handle graphics->compute dependencies.
    *
    * XXX: perf. */
   hk_cmd_buffer_end_compute(cmd);
   hk_cmd_buffer_end_graphics(cmd);

   /* In a render pass, what follows may read its attachments from memory */
   cmd->state.gfx.render.barrier = true;

   hk_image_transitions(cmd, pDependencyInfo);
}

void
hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct hk_api_shader *shader =
         container_of(shaders[i], struct hk_api_shader, vk);

      /* A pipeline's stages may still be compiling (hk_compile_shaders) */
      if (shader != NULL) {
         hk_api_shader_wait(shader);

         if (shader->result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, shader->result);
            continue;
         }
      }

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         hk_cmd_bind_compute_shader(cmd, shader);
      else
         hk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

static void
hk_bind_descriptor_sets(UNUSED struct hk_cmd_buffer *cmd,
                        struct hk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   desc->heap = false;

   /* Fro the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   /* A bind that changes nothing leaves the root clean: a dirty root is
    * uploaded again and has every graphics stage's words packed again.
    */
   bool changed = false;
   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(hk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         if (set != NULL) {
            desc->root.sets[s] = hk_descriptor_set_addr(set);
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;
         desc->sets_dirty |= BITFIELD_BIT(s);

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
         changed = true;
      }

      if (desc->root.set_dynamic_buffer_start[s] != dyn_buffer_start) {
         desc->root.set_dynamic_buffer_start[s] = dyn_buffer_start;
         changed = true;
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct hk_descriptor_set_layout *set_layout =
            vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count; j++) {
               struct hk_buffer_address addr = set->dynamic_buffers[j];
               addr.base_addr += info->pDynamicOffsets[next_dyn_offset + j];

               struct hk_buffer_address *dst =
                  &desc->root.dynamic_buffers[dyn_buffer_start + j];
               if (memcmp(dst, &addr, sizeof(addr))) {
                  *dst = addr;
                  changed = true;
               }
            }
            next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= HK_MAX_DYNAMIC_BUFFERS);

   /* The root's upload copies the dynamic buffers up to here */
   if (dyn_buffer_start > desc->dynamic_end) {
      desc->dynamic_end = dyn_buffer_start;
      changed = true;
   }
   assert(next_dyn_offset <= info->dynamicOffsetCount);

   desc->root_dirty |= changed;
}

/* Task and mesh shaders use the graphics descriptors */
#define HK_GRAPHICS_STAGES                                                     \
   (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT |              \
    VK_SHADER_STAGE_MESH_BIT_EXT)

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & HK_GRAPHICS_STAGES) {
      hk_bind_descriptor_sets(cmd, &cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      hk_bind_descriptor_sets(cmd, &cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & HK_SHADER_STAGE_ALL_RT) {
      hk_bind_descriptor_sets(cmd, &cmd->state.rt.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

static void
hk_push_constants(UNUSED struct hk_cmd_buffer *cmd,
                  struct hk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   if (memcmp(desc->root.push + info->offset, info->pValues, info->size)) {
      memcpy(desc->root.push + info->offset, info->pValues, info->size);
      desc->root_dirty = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & HK_GRAPHICS_STAGES)
      hk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      hk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & HK_SHADER_STAGE_ALL_RT)
      hk_push_constants(cmd, &cmd->state.rt.descriptors, pPushConstantsInfo);
}

static struct hk_push_descriptor_set *
hk_cmd_push_descriptors(struct hk_cmd_buffer *cmd,
                        struct hk_descriptor_state *desc, uint32_t set)
{
   assert(set < HK_MAX_SETS);
   if (unlikely(desc->push[set] == NULL)) {
      desc->push[set] =
         vk_zalloc(&cmd->vk.pool->alloc, sizeof(*desc->push[set]), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->push[set] == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->heap = false;
   desc->sets[set] = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);

   return desc->push[set];
}

static void
hk_push_descriptor_set(struct hk_cmd_buffer *cmd,
                       struct hk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct hk_push_descriptor_set *push_set =
      hk_cmd_push_descriptors(cmd, desc, info->set);
   if (unlikely(push_set == NULL))
      return;

   struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   hk_push_descriptor_set_update(push_set, set_layout,
                                 info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & HK_GRAPHICS_STAGES) {
      hk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      hk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & HK_SHADER_STAGE_ALL_RT) {
      hk_push_descriptor_set(cmd, &cmd->state.rt.descriptors,
                             pPushDescriptorSetInfo);
   }
}

void
hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                     struct hk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct hk_push_descriptor_set *push_set = desc->push[set_idx];
      uint64_t push_set_addr = hk_pool_upload(
         cmd, push_set->data, push_set->size, HK_MIN_UBO_ALIGNMENT);

      desc->root.sets[set_idx] = push_set_addr;
      desc->set_sizes[set_idx] = push_set->size;
   }

   desc->root_dirty = true;
   desc->push_dirty = 0;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct hk_descriptor_state *desc =
      hk_get_descriptors_state(cmd, template->bind_point);
   struct hk_push_descriptor_set *push_set = hk_cmd_push_descriptors(
      cmd, desc, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   struct hk_descriptor_set_layout *set_layout = vk_to_hk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);

   hk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

uint64_t
hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   struct hk_root_descriptor_table *root = &desc->root;

   /* The vi32 arrays and the depth bounds, last, only for a vertex shader that
    * reads them or a draw that tests, and the dynamic buffers before them up to
    * the last one bound or in reach of a bound shader
    */
   size_t size =
      bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
            (cmd->state.gfx.vi32 ||
             (cmd->state.gfx.depth_bounds & HK_DBT_TEST))
         ? sizeof(*root)
         : offsetof(struct hk_root_descriptor_table, dynamic_buffers) +
              desc->dynamic_end * sizeof(root->dynamic_buffers[0]);

   struct agx_ptr root_ptr;

   if (cmd->state.dgc_roots_left) {
      root_ptr = cmd->state.dgc_roots;
      cmd->state.dgc_roots.cpu = (uint8_t *)root_ptr.cpu + sizeof(*root);
      cmd->state.dgc_roots.gpu += sizeof(*root);
      cmd->state.dgc_roots_left--;
   } else {
      root_ptr = hk_pool_alloc(cmd, size, HK_ROOT_ALIGNMENT);
   }

   if (!root_ptr.gpu)
      return 0;

   root->root_desc_addr = root_ptr.gpu;
   root->atomic64_locks = hk_cmd_buffer_device(cmd)->atomic64_locks->va->addr;
   agx_pack_txf_sampler(&root->txf_sampler);

   memcpy(root_ptr.cpu, root, size);
   return root_ptr.gpu;
}

/* G15's spill table (AGX_SPILL_TABLE_G15_B bytes at dst) */
void
hk_spilled_rt_descs_g15(struct hk_cmd_buffer *cmd, uint8_t *dst)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const unsigned entry_B = AGX_SPILL_ENTRY_G15_B;

   static_assert(HK_MAX_RTS == AGX_MAX_RENDER_TARGETS, "spill table layout");
   memset(dst, 0, AGX_SPILL_TABLE_G15_B);
   agx_pack_txf_sampler(
      (struct agx_sampler_packed *)(dst + AGX_SPILL_TXF_G15 * entry_B));

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      struct hk_image_view *iview = render->color_att[i].iview;
      uint8_t *pbe = dst + (2 * i + 1) * entry_B;
      if (!iview)
         continue;

      memcpy(dst + 2 * i * entry_B, &iview->planes[0].emrt_texture,
             sizeof(struct agx_texture_packed));
      memcpy(pbe, &iview->planes[0].emrt_pbe, sizeof(struct agx_pbe_packed));
      memcpy(pbe + sizeof(struct agx_pbe_packed), &iview->planes[0].emrt_g15_sw,
             sizeof(struct agx_pbe_g15_software_packed));
   }
}

void
hk_usc_upload_spilled_rt_descs(struct agx_usc_builder *b,
                               struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15) {
      struct agx_ptr t = hk_pool_alloc(cmd, AGX_SPILL_TABLE_G15_B, 64);
      if (!t.cpu)
         return;

      hk_spilled_rt_descs_g15(cmd, t.cpu);
      agx_usc_uniform(b, 0, 4, hk_pool_upload(cmd, &t.gpu, 8, 8));
      return;
   }

   /* Upload texture/PBE descriptors for each render target so we can clear
    * spilled render targets.
    */
   struct agx_ptr descs =
      hk_pool_alloc(cmd, AGX_TEXTURE_LENGTH * 2 * render->color_att_count, 64);
   struct agx_texture_packed *desc = descs.cpu;
   if (!desc)
      return;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      struct hk_image_view *iview = render->color_att[i].iview;
      if (!iview) {
         /* XXX: probably should emit a null descriptor here...? */
         continue;
      }

      memcpy(&desc[(i * 2) + 0], &iview->planes[0].emrt_texture, sizeof(*desc));
      memcpy(&desc[(i * 2) + 1], &iview->planes[0].emrt_pbe, sizeof(*desc));
   }

   desc = descs.cpu;

   /* Bind the base as u0_u1 for bindless access */
   agx_usc_uniform(b, 0, 4, hk_pool_upload(cmd, &descs.gpu, 8, 8));
}

void
hk_reserve_scratch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   struct hk_shader *s)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t max_scratch_size =
      MAX2(s->b.info.scratch_size, s->b.info.preamble_scratch_size);

   /* Not scratch but this is the most convenient place for this... */
   cs->uses_sampler_heap |= s->b.info.uses_sampler_heap;
   cs->uses_ray_unit |= s->b.info.uses_ray_unit;
   if (s->b.info.uses_ray_unit) {
      /* the hardware stage: a render's vertex or fragment stage, or compute */
      uint32_t stack = s->b.info.stack_size;
      cs->ray_unit_vs |= s->b.info.stage == MESA_SHADER_VERTEX;
      cs->ray_unit_fs |= s->b.info.stage == MESA_SHADER_FRAGMENT;
      cs->ray_unit_stack = MAX2(cs->ray_unit_stack, stack);
      if (s->b.info.stage == MESA_SHADER_VERTEX)
         cs->ray_unit_vs_stack = MAX2(cs->ray_unit_vs_stack, stack);
      if (s->b.info.stage == MESA_SHADER_FRAGMENT)
         cs->ray_unit_fs_stack = MAX2(cs->ray_unit_fs_stack, stack);
   }

   if (max_scratch_size == 0)
      return;

   unsigned preamble_size = (s->b.info.preamble_scratch_size > 0) ? 1 : 0;

   /* Note: this uses the hardware stage, not the software stage */
   hk_device_alloc_scratch(dev, s->b.info.stage, max_scratch_size);
   perf_debug(cmd, "Reserving %u (%u) bytes of scratch for stage %s",
              s->b.info.scratch_size, s->b.info.preamble_scratch_size,
              _mesa_shader_stage_to_abbrev(s->b.info.stage));

   switch (s->b.info.stage) {
   case MESA_SHADER_FRAGMENT:
      cs->scratch.fs.main = true;
      cs->scratch.fs.preamble = MAX2(cs->scratch.fs.preamble, preamble_size);
      break;
   case MESA_SHADER_VERTEX:
      cs->scratch.vs.main = true;
      cs->scratch.vs.preamble = MAX2(cs->scratch.vs.preamble, preamble_size);
      break;
   default:
      cs->scratch.cs.main = true;
      cs->scratch.cs.preamble = MAX2(cs->scratch.cs.preamble, preamble_size);
      break;
   }
}

/* G15: the entry program for a USC word list (agx_esl.h): its VA, 0 when G15
 * cannot build it yet */
uint64_t
hk_upload_esl_va(struct hk_cmd_buffer *cmd, const struct agx_esl_code *code,
                 enum agx_esl_stage stage, const uint8_t *usc)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct agx_esl_tmpl *tmpl =
      agx_esl_find(usc, dev->dev.shader_base, code, stage);

   if (likely(tmpl)) {
      struct agx_ptr t = hk_pool_usc_alloc(cmd, agx_esl_size(tmpl), 64);
      if (t.cpu)
         agx_esl_write(tmpl, usc, t.cpu);

      return t.gpu;
   }

   uint8_t stack[1024];
   struct util_dynarray esl;
   util_dynarray_init_from_stack(&esl, stack, sizeof(stack));

   uint64_t va = 0;
   if (agx_esl_from_usc(&esl, usc, dev->dev.shader_base, code, stage)) {
      struct agx_ptr t = hk_pool_usc_alloc(cmd, esl.size, 64);
      if (t.cpu) {
         memcpy(t.cpu, esl.data, esl.size);
         va = t.gpu;
      }
   }

   util_dynarray_fini(&esl);
   return va;
}

/* The same as a USC address */
static uint32_t
hk_upload_esl_code(struct hk_cmd_buffer *cmd, const struct agx_esl_code *code,
                   enum agx_esl_stage stage, const uint8_t *usc)
{
   uint64_t va = hk_upload_esl_va(cmd, code, stage, usc);
   return va ? agx_usc_addr(&hk_cmd_buffer_device(cmd)->dev, va) : 0;
}

static uint32_t
hk_upload_esl(struct hk_cmd_buffer *cmd, struct hk_shader *s,
              struct hk_linked_shader *linked, const uint8_t *usc)
{
   struct agx_esl_code code = agx_esl_code_for_shader(
      s->bo ? s->bo->va->addr : 0, s->b.binary, &s->b.info, &linked->b);

   if (s->b.info.stage == MESA_SHADER_FRAGMENT)
      code.tib = &cmd->state.gfx.render.tilebuffer;

   /* A dispatcher kernel's frames follow its own stack, up to the end its
    * dispatch set (hk_rt_pipeline.c)
    */
   if (s->info.stage == MESA_SHADER_COMPUTE && s->info.cs.rt_stack) {
      const struct hk_root_descriptor_table *root =
         &cmd->state.rt.descriptors.root;

      /* with a user slot, the payload's copy past the last frame's end,
       * room hk_rt_stack_end left
       */
      code.stack_size = root->cs.rt_stack[1];
      if (root->cs.rt_user)
         code.stack_size += 4 * HK_RAY_PAYLOAD_WORDS;
      assert(code.stack_size <= AGX_ESL_MAX_STACK_B);
   }

   return hk_upload_esl_code(cmd, &code, agx_esl_stage_for(s->b.info.stage),
                             usc);
}

/* Experimental knobs, read once, for hk_cmd_draw.c: HK_G15_STUB=1 gives a
 * direct draw's per-draw vertex uniforms a stub branching to a shared entry
 * program, ldshdr and specTPR in the shared program; 2 puts them in the stub,
 * before its branch. HK_G15_VDMCALL=1 moves a direct draw's VDM words into a
 * sub-stream the render stream calls. */
DEBUG_GET_ONCE_NUM_OPTION(hk_g15_stub, "HK_G15_STUB", 0)
DEBUG_GET_ONCE_BOOL_OPTION(hk_g15_vdmcall, "HK_G15_VDMCALL", false)

/* HK_G15_MDI: vkCmdDraw(Indexed)Indirect of more than one draw and
 * vkCmdDraw(Indexed)IndirectCount as one VDM call into records a kernel writes
 * (hk_g15_mdi). On by default; HK_G15_MDI=0, a debug switch, turns it off. */
DEBUG_GET_ONCE_BOOL_OPTION(hk_g15_mdi, "HK_G15_MDI", true)

bool
hk_g15_mdi_mode(void)
{
   return debug_get_option_hk_g15_mdi();
}

unsigned
hk_g15_stub_mode(void)
{
   return debug_get_option_hk_g15_stub();
}

bool
hk_g15_vdmcall(void)
{
   return debug_get_option_hk_g15_vdmcall();
}

/* HK_G15_STUB, HK_G15_MDI: the shared entry program for the vertex program's
 * USC words at usc, built when the words or the program change. Returns
 * false where a stub cannot provide the words (the caller then takes the
 * uploaded parameters' path). */
static bool
hk_g15_shared(struct hk_cmd_buffer *cmd, struct hk_shader *s,
              struct hk_linked_shader *linked, const uint8_t *usc,
              size_t usc_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_g15_stub *st = &cmd->state.gfx.g15_stub;

   if (!st->valid || st->shader != s || st->linked != linked ||
       st->usc_size != usc_size || memcmp(st->usc, usc, usc_size)) {
      struct agx_esl_code code = agx_esl_code_for_shader(
         s->bo ? s->bo->va->addr : 0, s->b.binary, &s->b.info, &linked->b);

      uint8_t stack[1024], tail_stack[sizeof(st->tail)];
      struct util_dynarray esl, tail;
      util_dynarray_init_from_stack(&esl, stack, sizeof(stack));
      util_dynarray_init_from_stack(&tail, tail_stack, sizeof(tail_stack));

      struct agx_esl_shared shared = {
         .tail = hk_g15_stub_mode() == 2 ? &tail : NULL,
      };

      for (unsigned i = 0; i < st->nr_words; i++)
         shared.provided[st->words[i] / 64] |= 1ull << (st->words[i] % 64);

      st->valid = true;
      st->shared = 0;
      st->shader = s;
      st->linked = linked;
      st->usc_size = usc_size;
      memcpy(st->usc, usc, usc_size);

      if (agx_esl_shared_from_usc(&esl, usc, dev->dev.shader_base, &code,
                                  agx_esl_stage_for(s->b.info.stage),
                                  &shared) &&
          tail.size <= sizeof(st->tail)) {
         struct agx_ptr t = hk_pool_usc_alloc(cmd, esl.size, 64);
         if (t.cpu) {
            memcpy(t.cpu, esl.data, esl.size);
            st->shared = t.gpu;
            st->tail_size = tail.size;
            memcpy(st->tail, tail.data, tail.size);
         }
      }

      util_dynarray_fini(&esl);
      util_dynarray_fini(&tail);
   }

   return st->shared != 0;
}

/* HK_G15_STUB: this draw's stub (hk_g15_stub_draw's values), branching to the
 * shared entry program. Returns its USC address, 0 on failure. */
static uint32_t
hk_upload_g15_stub(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_g15_stub *st = &cmd->state.gfx.g15_stub;

   /* The pipeline pointer is VA >> 6: a stub a 64 B line */
   struct agx_ptr t = hk_pool_usc_alloc(cmd, AGX_ESL_STUB_MAX, 64);
   if (!t.cpu)
      return 0;

   uint8_t stack[AGX_ESL_STUB_MAX];
   struct util_dynarray stub;
   util_dynarray_init_from_stack(&stub, stack, sizeof(stack));

   agx_esl_stub(&stub, st->words, st->values, st->nr_words, st->tail,
                st->tail_size, st->shared, NULL);

   assert(stub.size <= AGX_ESL_STUB_MAX);
   memcpy(t.cpu, stub.data, stub.size);

   util_dynarray_fini(&stub);

   return agx_usc_addr(&dev->dev, t.gpu);
}

/* What hk_usc_words makes of a shader's USC words */
enum hk_usc_mode {
   /* A G15 entry program, or a G13 word list: its USC address */
   HK_USC_PROGRAM,

   /* HK_G15_STUB: the vertex program's per-draw ranges provided by a stub
    * (hk_upload_g15_stub), the stub's USC address */
   HK_USC_STUB,

   /* HK_G15_MDI: the same ranges provided, the shared program alone: 1 */
   HK_USC_SHARED,
};

/* The USC words of a shader, as the mode wants them, 0 where they cannot be */
static uint32_t
hk_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
             struct hk_linked_shader *linked, enum hk_usc_mode mode)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_g15_stub *st = &cmd->state.gfx.g15_stub;
   bool stub = mode != HK_USC_PROGRAM;

   mesa_shader_stage sw_stage = s->info.stage;

   unsigned constant_push_ranges = DIV_ROUND_UP(s->b.info.rodata.size_16, 64);
   unsigned push_ranges = 2;

   /* More than 16 vertex slots' bases take a second word */
   unsigned stage_ranges =
      sw_stage == MESA_SHADER_VERTEX && hk_vi32(hk_vs_attrib_slots(s)) ? 4 : 3;

   /* A heap shader's embedded samplers (hk_descriptor_heap.h) */
   unsigned embedded_ranges = s->embedded_size ? 1 : 0;

   size_t usc_size = agx_usc_size(constant_push_ranges + push_ranges +
                                  stage_ranges + embedded_ranges + 4);

   /* G15 reads the words back to build the entry program and the GPU never
    * sees them. The pool's mapping is write-combined, each read a trip to
    * memory, so they stay on the stack.
    */
   alignas(16) uint8_t stack[HK_USC_WORDS_STACK];
   bool g15 = dev->dev.params.gpu_generation >= 15;
   struct agx_ptr t = {0};

   if (stub && (!g15 || usc_size > sizeof(stack)))
      return 0;

   if (g15 && usc_size <= sizeof(stack))
      t.cpu = stack;
   else
      t = hk_pool_usc_alloc(cmd, usc_size, 64);

   if (!t.cpu)
      return 0;

   struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);

   uint64_t root_ptr;

   if (sw_stage == MESA_SHADER_COMPUTE && s->info.cs.ray_tracing) {
      root_ptr =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   } else if (sw_stage == MESA_SHADER_COMPUTE) {
      root_ptr = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   } else {
      root_ptr = cmd->state.gfx.root;
   }

   static_assert(offsetof(struct hk_root_descriptor_table, root_desc_addr) == 0,
                 "self-reflective");

   unsigned root_unif = 0;
   if (sw_stage == MESA_SHADER_VERTEX) {
      unsigned count =
         DIV_ROUND_UP(BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);

      if (count) {
         bool vi32 = hk_vi32(count);
         uint64_t bases = root_ptr + hk_root_attrib_base_B(vi32);

         /* A word loads 64 halves at most: 16 slots' bases */
         for (unsigned i = 0; i < count; i += 16) {
            agx_usc_uniform(&b, AGX_ABI_VUNI_VBO_BASE(i),
                            4 * MIN2(count - i, 16), bases + 8 * i);
         }

         agx_usc_uniform(&b, AGX_ABI_VUNI_VBO_CLAMP(count, 0), 2 * count,
                         root_ptr + hk_root_attrib_clamps_B(vi32));
      }

      /* A stub's ranges are in its registers: their buffer is not read, and
       * 0 keeps the words the same from draw to draw (hk_g15_shared's key) */
      if (stub)
         st->nr_words = 0;

      if (stub ? st->base_param : cmd->state.gfx.draw_params != 0) {
         agx_usc_uniform(&b, AGX_ABI_VUNI_FIRST_VERTEX(count), 4,
                         stub ? 0 : cmd->state.gfx.draw_params);

         if (stub) {
            st->words[st->nr_words++] = AGX_ABI_VUNI_FIRST_VERTEX(count) / 2;
            st->words[st->nr_words++] = AGX_ABI_VUNI_BASE_INSTANCE(count) / 2;
         }
      }

      if (stub ? st->draw_id : cmd->state.gfx.draw_id_ptr != 0) {
         agx_usc_uniform(&b, AGX_ABI_VUNI_DRAW_ID(count), 2,
                         stub ? 0 : cmd->state.gfx.draw_id_ptr);

         if (stub)
            st->words[st->nr_words++] = AGX_ABI_VUNI_DRAW_ID(count) / 2;
      }

      if (linked->sw_indexing) {
         agx_usc_uniform(
            &b, AGX_ABI_VUNI_VERTEX_PARAMS(count), 4,
            root_ptr + hk_root_descriptor_offset(draw.vertex_params));
      }

      root_unif = AGX_ABI_VUNI_COUNT_VK(count);
   } else if (sw_stage == MESA_SHADER_FRAGMENT) {
      if (agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer)) {
         hk_usc_upload_spilled_rt_descs(&b, cmd);
      }

      if (cmd->state.gfx.uses_blend_constant) {
         agx_usc_uniform(
            &b, 4, 8,
            root_ptr + hk_root_descriptor_offset(draw.blend_constant));
      }

      /* The SHARED state is baked into linked->usc for non-fragment shaders. We
       * don't pass around the information to bake the tilebuffer layout.
       *
       * TODO: We probably could with some refactor.
       */
      agx_usc_push_packed(&b, SHARED, &cmd->state.gfx.render.tilebuffer.usc);
      root_unif = AGX_ABI_FUNI_ROOT;
   }

   /* Address for the root and each set */
   agx_usc_uniform(&b, root_unif, 4 * (1 + s->info.set_count), root_ptr);

   agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);

   if (stub) {
      if (!hk_g15_shared(cmd, s, linked, t.cpu, b.head - (uint8_t *)t.cpu))
         return 0;

      return mode == HK_USC_SHARED ? 1 : hk_upload_g15_stub(cmd);
   }

   if (g15)
      return hk_upload_esl(cmd, s, linked, t.cpu);

   return agx_usc_addr(&dev->dev, t.gpu);
}

uint32_t
hk_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                    struct hk_linked_shader *linked)
{
   return hk_usc_words(cmd, s, linked, HK_USC_PROGRAM);
}

uint32_t
hk_upload_g15_stub_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                         struct hk_linked_shader *linked)
{
   assert(s->info.stage == MESA_SHADER_VERTEX);
   return hk_usc_words(cmd, s, linked, HK_USC_STUB);
}

bool
hk_g15_mdi_shared(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                  struct hk_linked_shader *linked)
{
   assert(s->info.stage == MESA_SHADER_VERTEX);
   return hk_usc_words(cmd, s, linked, HK_USC_SHARED) != 0;
}

void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                    enum agx_barrier barrier, enum libagx_program idx,
                    void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   struct agx_precompiled_shader *prog = agx_get_precompiled(&dev->bg_eot, idx);

   if (!prog) {
      fprintf(stderr, "G15: libagx kernel %u has no G15 build, skipped\n", idx);
      return;
   }

   struct hk_cs **target = (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
                           : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                    : &cmd->current_cs.cs;

   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, target, true);
   if (!cs)
      return;

   uint64_t uploaded_data = hk_pool_upload(cmd, data, data_size, 4);
   uint32_t usc;

   /* G15 launches the kernel's entry program, built from the words */
   if (dev->dev.params.gpu_generation >= 15) {
      uint32_t words[HK_USC_WORDS_STACK / sizeof(uint32_t)];
      assert(agx_usc_size(15) <= sizeof(words));

      agx_usc_words_precomp(words, &prog->b, uploaded_data, data_size);

      struct agx_esl_code code =
         agx_esl_code_for_precomp(prog->ptr, dev->dev.libagx_programs[idx],
                                  &prog->esl);

      usc = hk_upload_esl_code(cmd, &code, AGX_ESL_COMPUTE,
                               (const uint8_t *)words);
   } else {
      struct agx_ptr t = hk_pool_usc_alloc(cmd, agx_usc_size(15), 64);

      agx_usc_words_precomp(t.cpu, &prog->b, uploaded_data, data_size);
      usc = agx_usc_addr(&dev->dev, t.gpu);
   }

   /* AGX_BARRIER_NONE: an application's transfer, or launches that only the
    * render after the stream reads (the robust index draws)
    */
   hk_dispatch_with_usc_launch(dev, cs, prog->b.launch, usc, grid,
                               prog->b.workgroup, barrier & AGX_BARRIER_ALL);
}

/*
 * A graphics stream's first word, a barrier that invalidates the USC cache or
 * does nothing. G13 and G14 invalidate: a batch back to back with this one may
 * have cached what the CPU wrote since. On G15 every job drops those lines,
 * and invalidating again takes the code and constants of the renders still
 * running (0.5 % of a Cyberpunk 2077 frame at 2560x1600), so only a device
 * with memory at two addresses does (hk_va_alias_patch), as Metal for its
 * resource aliases alone. Without a bit the word is what Metal fills an
 * indirect command buffer's unused slots with (isa/draws.md).
 */
void
hk_vdm_start(struct hk_cs *cs, bool usc_inval)
{
   assert(cs->type == HK_CS_VDM);

   agx_pack((struct agx_vdm_barrier_packed *)cs->start, VDM_BARRIER, cfg) {
      cfg.usc_cache_inval = usc_inval;
   }
}

void
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   uint8_t *map = cs->current;

   cs->tib = render->tilebuffer;

   /* The first stream of a render pass instance that resumes one suspended
    * before it: a submission may run the two as one render (hk_queue.c) */
   cs->resumes = (render->flags & VK_RENDERING_RESUMING_BIT) &&
                 render->nr_gfx_cs == 0 && !render->barrier;
   cs->merge_prev = render->merge && render->nr_gfx_cs == 0;
   cs->merge_order = render->merge_order;
   render->nr_gfx_cs++;

   for (unsigned i = 0; i < render->color_att_count; ++i)
      cs->att_views[i] = render->color_att[i].iview;
   cs->att_views[HK_MAX_RTS] = render->depth_att.iview;
   cs->att_views[HK_MAX_RTS + 1] = render->stencil_att.iview;

   /* Assume this is not the first control stream of the render pass, so
    * initially use the partial background/EOT program and ZLS control.
    * hk_BeginRendering/hk_EndRendering will override.
    */
   cs->cr = render->cr;
   cs->cr.vertex_dep = cmd->vertex_dep;
   cs->cr.vertex_dep_image = cmd->vertex_dep_image;
   cs->cr.vertex_dep_exec = cmd->vertex_dep_exec;
   cs->cr.vertex_dep_head = cmd->head;
   cmd->head = false;
   if (render->subset.prev) {
      render->subset.avail_mem = cmd->avail_mem;
      render->subset.avail_img = cmd->avail_img;
      render->subset.head_live = cmd->head_live;
   }
   /* A vertex stage that waits follows every render before it; one in the
    * render of the pass it continues (rpmerge) does not follow that pass */
   if (cmd->vertex_dep && !cs->merge_prev) {
      cmd->avail_mem = cmd->avail_img = 0;
      cmd->head_live = false;
   }
   cmd->vertex_dep = cmd->vertex_dep_image = cmd->vertex_dep_exec = false;
   cs->cr.bg.main = render->cr.bg.partial;
   cs->cr.eot.main = render->cr.eot.store;
   cs->cr.eot.partial = render->cr.eot.store;
   cs->cr.zls_control = render->cr.zls_control_partial;
   cs->zls_full = render->cr.zls_control_partial;
   cs->zs_use = HK_ZS_ALL;
   cs->goes_on = true;

   assert(map == cs->start);
   hk_vdm_start(cs, hk_cmd_buffer_device(cmd)->dev.params.gpu_generation < 15);
   map += AGX_VDM_BARRIER_LENGTH;

   struct AGX_PPP_HEADER present = {
      .w_clamp = true,
      .occlusion_query_2 = true,
      .output_unknown = true,
      .varying_word_2 = true,
      .viewport_count = 1, /* irrelevant */
   };

   size_t size = agx_ppp_update_size(&present);
   struct agx_ptr T = hk_pool_alloc(cmd, size, AGX_PPP_HEADER_ALIGN);
   if (!T.cpu)
      return;

   struct agx_ppp_update ppp = agx_new_ppp_update(
      agx_vdm_ptr(&hk_cmd_buffer_device(cmd)->dev, T), size, &present);

   /* clang-format off */
   agx_ppp_push(&ppp, W_CLAMP, cfg) cfg.w_clamp = 1e-10;
   agx_ppp_push(&ppp, FRAGMENT_OCCLUSION_QUERY_2, cfg);
   cmd->state.gfx.tib_written = 0;
   agx_ppp_push(&ppp, OUTPUT_UNKNOWN, cfg);
   agx_ppp_push(&ppp, VARYING_2, cfg);
   /* clang-format on */

   agx_ppp_fini(&map, &ppp);
   cs->current = map;

   /* All graphics state must be reemited in each control stream */
   hk_cmd_buffer_dirty_all(cmd);
}

void
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       size_t space)
{
   bool vdm = cs->type == HK_CS_VDM;

   size_t link_length =
      vdm ? AGX_VDM_STREAM_LINK_LENGTH : AGX_CDM_STREAM_LINK_LENGTH;

   /* Assert that we have space for a link tag */
   assert((cs->current + link_length) <= cs->end && "Encoder overflowed");

   /* Always leave room for a link tag, in case we run out of space later,
    * plus padding because VDM apparently overreads?
    *
    * 0x200 is not enough. 0x400 seems to work. 0x800 for safety.
    */
   space += link_length + 0x800;

   /* If there is room in the command buffer, we're done */
   if (likely((cs->end - cs->current) >= space))
      return;

   /* Otherwise, we need to allocate a new command buffer. We use memory owned
    * by the batch to simplify lifetime management for the BO.
    */
   size_t size = 65536;
   struct agx_ptr T = hk_pool_alloc(cmd, size, 256);

   /* Jump from the old control stream to the new control stream */
   agx_cs_jump(cs->current,
               vdm ? agx_vdm_va(&hk_cmd_buffer_device(cmd)->dev, T.gpu) : T.gpu,
               vdm);

   /* Swap out the control stream */
   cs->current = T.cpu;
   cs->end = cs->current + size;
   cs->chunk = T;
}

/* A depth/stencil attachment is both of its image's aspects: the view's own
 * aspects are ignored for one (Vulkan, VkImageSubresourceRange), and a view of
 * the depth alone may be the stencil attachment, its clear with it. */
static VkImageAspectFlags
hk_attachment_aspects(const struct hk_image_view *view,
                      VkImageAspectFlags aspect)
{
   const VkImageAspectFlags zs =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

   return (aspect & ~zs) ? view->vk.aspects : view->vk.image->aspects & aspect;
}

static void
clear_attachment_as_image(struct hk_cmd_buffer *cmd,
                          struct hk_rendering_state *render,
                          struct hk_attachment *att, unsigned aspect)
{
   struct hk_image_view *view = att->iview;
   if (!att->clear || !view || !hk_attachment_aspects(view, aspect))
      return;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   const VkImageSubresourceRange range = {
      .layerCount = layer_count,
      .levelCount = 1,
      .baseArrayLayer = view->vk.base_array_layer,
      .baseMipLevel = view->vk.base_mip_level,
      .aspectMask = hk_attachment_aspects(view, aspect),
   };

   assert(util_bitcount(range.aspectMask) == 1);
   VkFormat format = att->vk_format;

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      format = vk_format_depth_only(format);
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      format = vk_format_stencil_only(format);
   }

   struct hk_image *image = container_of(view->vk.image, struct hk_image, vk);
   hk_clear_image(cmd, image, vk_format_to_pipe_format(format),
                  att->clear_colour, &range, false /* partially clear 3D */,
                  false);
}

void
hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      clear_attachment_as_image(cmd, render, &render->color_att[i], ~0);
   }

   clear_attachment_as_image(cmd, render, &render->depth_att,
                             VK_IMAGE_ASPECT_DEPTH_BIT);

   clear_attachment_as_image(cmd, render, &render->stencil_att,
                             VK_IMAGE_ASPECT_STENCIL_BIT);

   /* Remove the VDM control stream from the command buffer, now that it is
    * replaced by equivalent other operations.
    */
   hk_cmd_buffer_drop_graphics(cmd, cs);
}

/*
 * clearfast (G15, unless HK_PERFTEST=noclearfast): a render pass with no draw
 * whose stored clears are all on compressed levels clears them by compute and
 * is dropped. Metal
 * does so: endRenderPassCommon turns an empty render whose attachments are
 * all compressed (FramebufferGen3::isFastClearConversionAllowedForEmptyRender)
 * into a fast clear that sets their tiles solid (AGXMetalG15X_M1_272
 * 0x24c3ebf0c, 0x24bf36280), where the render ran the background and
 * end-of-tile programs on every tile: 28 us for a 2560x1600 one-target clear
 * whatever its format, 343 us for Cyberpunk 2077's 4096x4096 Z16 shadow map.
 * libagx_fast_clear writes a 16x16 tile's 8 B of metadata and 8 copies of the
 * colour, as vkCmdClearColorImage does (hk_clear_image). With
 * HK_PERFTEST=clearfill an uncompressed level is filled by compute too
 * (libagx_fill_uint4), as G13's hk_optimize_empty_vdm does; Metal keeps the
 * render for one.
 *
 * Only a pass begun and ended in this command buffer as one stream with no
 * compute of its own: the clears' compute stream takes the render's place,
 * and a render after it waits for it (hk_queue.c, compute_pending).
 */
static enum hk_cf
hk_clear_fast_kind(const struct hk_attachment *att, VkImageAspectFlags aspect,
                   bool fill, bool goes_on)
{
   const struct hk_image_view *view = att->iview;

   /* Nothing to clear: not cleared, or not kept, nor needed by the rest of
    * the pass */
   if (!att->clear || (!att->store && !goes_on) || !view ||
       !hk_attachment_aspects(view, aspect))
      return HK_CF_COUNT;

   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);

   if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.samples > 1 ||
       (aspect == VK_IMAGE_ASPECT_COLOR_BIT && image->plane_count > 1))
      return HK_CF_SHAPE;

   const struct ail_layout *layout =
      &image->planes[hk_image_aspects_to_plane(image, aspect)].layout;

   if (layout->tiling == AIL_TILING_LINEAR ||
       layout->tiling == AIL_TILING_INTERCHANGE)
      return HK_CF_SHAPE;

   /* Whether solid marks are right is known only at submission (hk_marks.h) */
   if (att->marks_step)
      return HK_CF_SHAPE;

   if (ail_is_level_logically_compressed(layout, view->vk.base_mip_level))
      return HK_CF_FAST;

   return fill ? HK_CF_FILL : HK_CF_UNCOMPRESSED;
}

static inline void
hk_clear_fast_count(struct hk_device *dev, uint64_t *count)
{
   if (HK_PERF(dev, CFSTATS))
      p_atomic_inc(count);
}

bool
hk_clear_fast(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (HK_PERF(dev, NOCLEARFAST))
      return false;

   bool clears = render->depth_att.clear || render->stencil_att.clear;
   for (unsigned i = 0; i < render->color_att_count; ++i)
      clears |= render->color_att[i].clear;

   /* A pass with no clear only loads and stores: dropped as it was */
   if (!clears)
      return false;

   struct hk_attachment *atts[HK_MAX_RTS + 2];
   VkImageAspectFlags aspects[HK_MAX_RTS + 2];
   unsigned n = 0;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      atts[n] = &render->color_att[i];
      aspects[n++] = VK_IMAGE_ASPECT_COLOR_BIT;
   }

   atts[n] = &render->depth_att;
   aspects[n++] = VK_IMAGE_ASPECT_DEPTH_BIT;
   atts[n] = &render->stencil_att;
   aspects[n++] = VK_IMAGE_ASPECT_STENCIL_BIT;

   enum hk_cf why = HK_CF_PASSES;

   /* An image clear covers the attachment's every texel and the pass's
    * layers 0 to the last view: a smaller render area, or views with a gap,
    * clear less (hk_CmdBeginRendering clears those by a draw anyway) */
   bool incomplete =
      render->area.offset.x > 0 || render->area.offset.y > 0 ||
      render->area.extent.width < render->cr.width ||
      render->area.extent.height < render->cr.height ||
      (render->view_mask &&
       render->view_mask != BITFIELD64_MASK(render->cr.layers));

   if (incomplete || (render->flags & (VK_RENDERING_SUSPENDING_BIT |
                         VK_RENDERING_RESUMING_BIT |
                         VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)) ||
       render->nr_gfx_cs != 1 || render->eot_resolve ||
       cs->timestamp.end.handle ||
       agx_tilebuffer_spills(&render->tilebuffer) ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx)
      why = HK_CF_PASS;

   enum hk_cf kind[HK_MAX_RTS + 2] = {0};
   bool fill = HK_PERF(dev, CLEARFILL);

   for (unsigned i = 0; i < n && why == HK_CF_PASSES; ++i) {
      kind[i] = hk_clear_fast_kind(atts[i], aspects[i], fill, cs->goes_on);

      if (kind[i] == HK_CF_SHAPE || kind[i] == HK_CF_UNCOMPRESSED)
         why = kind[i];
   }

   if (why != HK_CF_PASSES) {
      hk_clear_fast_count(dev, &dev->cf.count[why]);
      return false;
   }

   perf_debug(cmd, "Empty render pass cleared by compute");

   struct hk_cs *before = cmd->current_cs.cs;
   uint32_t cmds = before ? before->stats.cmds : 0;

   for (unsigned i = 0; i < n; ++i) {
      if (kind[i] != HK_CF_FAST && kind[i] != HK_CF_FILL)
         continue;

      clear_attachment_as_image(
         cmd, render, atts[i],
         aspects[i] == VK_IMAGE_ASPECT_COLOR_BIT ? ~0 : aspects[i]);
      hk_clear_fast_count(dev, &dev->cf.count[kind[i]]);
   }

   struct hk_cs *clears_cs = cmd->current_cs.cs;
   if (clears_cs) {
      clears_cs->clear_cmds +=
         clears_cs->stats.cmds - (clears_cs == before ? cmds : 0);
   }

   /* The stream is replaced by the clears' */
   bool goes_on = cs->goes_on;
   hk_cmd_buffer_drop_graphics(cmd, cs);
   hk_clear_fast_count(dev, &dev->cf.count[HK_CF_PASSES]);

   /* The rest of the pass follows the clears: what is recorded after it, a
    * timestamp or a copy of its queries, must not join them */
   if (goes_on)
      hk_cmd_buffer_end_compute(cmd);

   return true;
}

void
hk_clear_fast_report(struct hk_device *dev, bool final)
{
   if (!HK_PERF(dev, CFSTATS) || dev->dev.params.gpu_generation < 15)
      return;

   uint64_t now = os_time_get_nano();
   uint64_t then = p_atomic_read(&dev->cf.printed_ns);

   if (!final && now < then + 5000000000ull)
      return;

   if (p_atomic_cmpxchg(&dev->cf.printed_ns, then, now) != then && !final)
      return;

   uint64_t c[HK_CF_COUNT], any = 0;
   for (unsigned i = 0; i < HK_CF_COUNT; ++i) {
      c[i] = p_atomic_read(&dev->cf.count[i]);
      any |= c[i];
   }

   if (!any)
      return;

   fprintf(stderr,
           "hk-exp: clearfast: %" PRIu64 " passes by compute (%" PRIu64
           " attachments set solid, %" PRIu64 " filled); kept: uncompressed %"
           PRIu64 " shape %" PRIu64 " pass %" PRIu64 "%s\n",
           c[HK_CF_PASSES], c[HK_CF_FAST], c[HK_CF_FILL],
           c[HK_CF_UNCOMPRESSED], c[HK_CF_SHAPE], c[HK_CF_PASS],
           final ? " (end)" : "");
}
