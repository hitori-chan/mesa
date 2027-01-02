/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 * SPDX-License-Identifier: MIT
 */
#include "hk_queue.h"

#include <errno.h>
#include <string.h>
#include "hk_video.h"
#include "hk_buffer.h"

#include "agx_bg_eot.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_esl.h"
#include "agx_pack.h"
#include "decode.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_marks.h"
#include "hk_physical_device.h"
#include "hk_sync.h"

#include <xf86drm.h>
#include "util/bitset.h"
#include "util/list.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

#include "hk_private.h"
#include "layout.h"
#include "vk_common_entrypoints.h"
#include "vk_drm_syncobj.h"
#include "vk_sync.h"

/* The ray unit's state for a command (or a render stage) whose programs that
 * issue the unit's walk hold at most stack bytes a thread of thread-private
 * stack: the device's, with that stack for the kernel to size the compute or
 * render pool by, as Metal sizes a pass's pool for its kernel's stack
 * (SpillInfoGen3::checkSpillParamsForCompute, AGXMetalG15X_M1_272
 * 0x24c077094). The stacks share the pool with the unit's SCS: with the pool
 * sized for the SCS alone, rqbench's query on the unit took 1.3-2.6 ms with
 * no stack and 11-18 with 1 KiB at 2^20 rays, the shader walk unmoved
 * (hwrt-cp77-q, #773). Without DRM_ASAHI_FEATURE_RAY_QUERY_STACK the field
 * stays 0, and the kernel sizes the pool as before.
 */
static struct drm_asahi_cmd_compute_ray_query
hk_ray_unit_state_for(struct hk_device *dev, uint32_t stack)
{
   struct drm_asahi_cmd_compute_ray_query q = dev->ray_unit.state;

   if (dev->dev.params.features & DRM_ASAHI_FEATURE_RAY_QUERY_STACK)
      q.thread_stack = MIN2(stack, AGX_ESL_MAX_STACK_B);

   return q;
}

/*
 * We need to specially handle submits with no control streams. The kernel
 * can't accept empty submits, but we can end up here in Vulkan for
 * synchronization purposes only. Rather than submit a no-op job (slow),
 * we simply tie the fences together.
 */
static VkResult
queue_submit_empty(struct hk_device *dev, struct hk_queue *queue,
                   struct vk_queue_submit *submit)
{
   int fd = dev->dev.fd;

   /* Transfer the waits into the queue timeline. */
   for (unsigned i = 0; i < submit->wait_count; ++i) {
      struct vk_sync_wait *wait = &submit->waits[i];

      assert(vk_sync_type_is_drm_syncobj(wait->sync->type));
      const struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(wait->sync);

      /* A transfer lost leaves a point nothing signals (the main timeline's)
       * or a wait nothing honours: the queue is not what it says */
      if (drmSyncobjTransfer(fd, queue->drm.syncobj,
                             ++queue->drm.timeline_value, syncobj->syncobj,
                             wait->wait_value, 0))
         return vk_queue_set_lost(&queue->vk, "a wait's transfer failed: %m");

      /* A wait holds back every command after it in submission order
       * (Vulkan's semaphore wait, its second synchronization scope), and
       * no command of the queue's waits on its own timeline: the next
       * submission's commands wait for this point. With one queue the
       * waits were for its own work; with a compute queue beside it, a
       * copy that waited for the compute queue this way read the words
       * before they were written (tools/clients/vkqwait.c). */
      if (drmSyncobjTransfer(fd, queue->drm.wait_syncobj,
                             ++queue->drm.wait_value, syncobj->syncobj,
                             wait->wait_value, 0))
         return vk_queue_set_lost(&queue->vk, "a wait's transfer failed: %m");
   }

   /* Transfer the queue timeline into each out fence. They will all be
    * signalled when we reach this point.
    */
   for (unsigned i = 0; i < submit->signal_count; ++i) {
      struct vk_sync_signal *signal = &submit->signals[i];

      assert(vk_sync_type_is_drm_syncobj(signal->sync->type));
      const struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(signal->sync);

      if (drmSyncobjTransfer(fd, syncobj->syncobj, signal->signal_value,
                             queue->drm.syncobj, queue->drm.timeline_value, 0))
         return vk_queue_set_lost(&queue->vk, "a signal's transfer failed: %m");
   }

   return VK_SUCCESS;
}

static bool
g15_barrier_retire(struct hk_device *dev)
{
   return dev->dev.params.gpu_generation >= 15 && !HK_PERF(dev, HOSTBARRIER);
}

/* Whether a read through another address may miss what the queue's renders
 * stored */
static bool
hk_owes_alias_stores(struct hk_device *dev, const struct hk_queue *queue)
{
   return queue->shader_stores && p_atomic_read(&dev->va_alias);
}

/* A BO a submission holds: a render chain's arrays, or a scratch buffer
 * (hk_queue_hold_scratch) */
struct hk_held_bo {
   struct agx_bo *bo;

   /* The queue's timeline point after which the BO is free */
   uint64_t point;
};

/*
 * The base of scratch s for a command of queue's submission, its buffer held
 * until the submission is done. A shader bound at record time can grow a
 * scratch buffer (hk_device_alloc_scratch), which frees the old one while the
 * jobs submitted before still spill into it, and the BO cache hands it out
 * again (agx_bo_cache_fetch does not wait). The device's scratch lock is held.
 */
static uint64_t
hk_queue_hold_scratch(struct hk_device *dev, struct hk_queue *queue,
                      struct agx_scratch *s)
{
   struct agx_bo *bo = s->buf;
   uint64_t point = queue->drm.timeline_value;

   util_dynarray_foreach_reverse(&queue->held_bos, struct hk_held_bo, it) {
      if (it->point != point)
         break;
      if (it->bo == bo)
         return bo->va->addr;
   }

   agx_bo_reference(bo);
   struct hk_held_bo held = {.bo = bo, .point = point};
   util_dynarray_append(&queue->held_bos, held);
   return bo->va->addr;
}

/*
 * The compute scratch for a command of queue. The helper program hands out a
 * core's spill blocks with plain loads and stores (libagx/helper.cl): one job
 * at a time per buffer, as the render's stages each have one. The kernel runs
 * a compute-family queue's jobs beside the graphics queue's
 * (asahi/g15_cl_order 2), whose helpers could then give out the same
 * blocks. So such a queue has its own, as each of Asahi's GL contexts does,
 * grown to the device's need.
 */
static uint64_t
hk_queue_scratch_cs(struct hk_device *dev, struct hk_queue *queue)
{
   simple_mtx_lock(&dev->scratch.lock);

   struct agx_scratch *s = &dev->scratch.cs;
   if (queue->own_scratch) {
      agx_scratch_alloc(&queue->scratch_cs, s->size_dwords, s->subgroups);
      s = &queue->scratch_cs;
   }

   uint64_t va = hk_queue_hold_scratch(dev, queue, s);
   simple_mtx_unlock(&dev->scratch.lock);
   return va;
}

/* The device's scratch s for a render of queue */
static uint64_t
hk_queue_scratch(struct hk_device *dev, struct hk_queue *queue,
                 struct agx_scratch *s)
{
   simple_mtx_lock(&dev->scratch.lock);
   uint64_t va = hk_queue_hold_scratch(dev, queue, s);
   simple_mtx_unlock(&dev->scratch.lock);
   return va;
}

static void
asahi_fill_cdm_command(struct hk_device *dev, struct hk_queue *queue,
                       struct hk_cs *cs, struct drm_asahi_cmd_compute *cmd)
{
   *cmd = (struct drm_asahi_cmd_compute){
      .cdm_ctrl_stream_base = cs->addr,
      .cdm_ctrl_stream_end = hk_cs_current_addr(cs),

      .ts.start.handle = cs->timestamp.start.handle,
      .ts.start.offset = cs->timestamp.start.offset_B,
      .ts.end.handle = cs->timestamp.end.handle,
      .ts.end.offset = cs->timestamp.end.offset_B,
   };

   if (cs->uses_sampler_heap) {
      cmd->sampler_heap = dev->samplers.table.bo->va->addr;
      cmd->sampler_count = dev->samplers.table.alloc;
   }

   if (cs->scratch.cs.main || cs->scratch.cs.preamble) {
      cmd->helper.data = hk_queue_scratch_cs(dev, queue);
      cmd->helper.cfg = cs->scratch.cs.preamble ? (1 << 16) : 0;
      cmd->helper.binary = agx_helper_program(&dev->bg_eot);
   }
}

/*
 * Whether a compute stream only clears passes with no draw (hk_clear_fast). It
 * writes compressed levels of attachments and reads nothing of the
 * application's.
 */
static bool
hk_clears_only(const struct hk_cs *cs)
{
   assert(cs->type == HK_CS_CDM);

   return cs->stats.cmds && cs->clear_cmds == cs->stats.cmds &&
          !cs->timestamp.start.handle && !cs->timestamp.end.handle;
}

static void
asahi_fill_vdm_command(struct hk_device *dev, struct hk_queue *queue,
                       struct hk_cs *cs, struct drm_asahi_cmd_render *c)
{
   memset(c, 0, sizeof(*c));

   c->vdm_ctrl_stream_base = cs->addr;

   agx_pack(&c->ppp_ctrl, CR_PPP_CONTROL, cfg) {
      cfg.enable_w_clamp = true;
      cfg.fixed_point_format = 1;
   }

   c->width_px = cs->cr.width;
   c->height_px = cs->cr.height;

   uint32_t zls_width = cs->cr.zls_width, zls_height = cs->cr.zls_height;

   /* Without attachments a pass is no larger than its draws' scissors.
    * vkd3d-proton gives such a pass the largest framebuffer there is, whose
    * tilemaps alone take 2.5 GiB of the kernel's 4 GiB for all clients: the
    * submission fails when they do not fit. With no scissor known it keeps
    * the application's size.
    */
   if (cs->cr.no_attachments && cs->clip_width && cs->clip_height) {
      c->width_px = MIN2(c->width_px, cs->clip_width);
      c->height_px = MIN2(c->height_px, cs->clip_height);
      zls_width = c->width_px;
      zls_height = c->height_px;
   }

   c->isp_bgobjdepth = cs->cr.isp_bgobjdepth;
   c->isp_bgobjvals = cs->cr.isp_bgobjvals;

   static_assert(sizeof(c->zls_ctrl) == sizeof(cs->cr.zls_control));
   memcpy(&c->zls_ctrl, &cs->cr.zls_control, sizeof(cs->cr.zls_control));

   agx_pack(&c->isp_zls_pixels, CR_ISP_ZLS_PIXELS, cfg) {
      cfg.x = zls_width;
      cfg.y = zls_height;
   }

   c->depth.base = cs->cr.depth.buffer;
   c->depth.stride = cs->cr.depth.stride;
   c->depth.comp_base = cs->cr.depth.meta;
   c->depth.comp_stride = cs->cr.depth.meta_stride;
   c->stencil.base = cs->cr.stencil.buffer;
   c->stencil.stride = cs->cr.stencil.stride;
   c->stencil.comp_base = cs->cr.stencil.meta;
   c->stencil.comp_stride = cs->cr.stencil.meta_stride;

   if (cs->cr.dbias_is_int == U_TRISTATE_YES) {
      c->flags |= DRM_ASAHI_RENDER_DBIAS_IS_INT;
   }

   if (dev->dev.debug & AGX_DBG_NOCLUSTER) {
      c->flags |= DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING;
   }

   agx_tilebuffer_set_drm_cmd(c, &cs->tib);

   /* Can be 0 for attachmentless rendering with no draws */
   c->samples = MAX2(cs->tib.nr_samples, 1);
   c->layers = cs->cr.layers;

   /* Drawing max size will OOM and fail submission. But vkd3d-proton does this
    * for emulating no-attachment rendering. Each layer of it is a tile pointer
    * cache of 40 MiB on five clusters, and 32 do not fit the kernel's heap
    * (test_rasterizer_ordered_views: ENOSPC), so a pass whose draws cannot pick
    * a layer gets one. Clamp the rest to something reasonable and hope this is
    * good enough in practice.
    *
    * XXX: Hack for vkd3d-proton.
    */
   if (c->layers == 2048 && cs->cr.width == 16384 && cs->cr.height == 16384) {
      mesa_log(MESA_LOG_WARN, MESA_LOG_TAG, "Clamping massive framebuffer");
      c->layers = cs->writes_layer ? 32 : 1;
   }

   c->ppp_multisamplectl = cs->ppp_multisamplectl;
   c->sample_size_B = cs->tib.sample_size_B;

   float tan_60 = 1.732051f;
   c->isp_merge_upper_x = fui(tan_60 / c->width_px);
   c->isp_merge_upper_y = fui(tan_60 / c->height_px);

   c->bg.usc = cs->cr.bg.main.usc | 4;
   c->eot.usc = cs->cr.eot.main.usc | 4;
   c->partial_bg.usc = cs->cr.bg.partial.usc | 4;
   c->partial_eot.usc = cs->cr.eot.partial.usc | 4;

   memcpy(&c->bg.rsrc_spec, &cs->cr.bg.main.counts,
          sizeof(struct agx_counts_packed));

   memcpy(&c->eot.rsrc_spec, &cs->cr.eot.main.counts,
          sizeof(struct agx_counts_packed));

   memcpy(&c->partial_bg.rsrc_spec, &cs->cr.bg.partial.counts,
          sizeof(struct agx_counts_packed));

   memcpy(&c->partial_eot.rsrc_spec, &cs->cr.eot.partial.counts,
          sizeof(struct agx_counts_packed));

   c->isp_scissor_base = cs->uploaded_scissor;
   c->isp_dbias_base = cs->uploaded_zbias;

   if (cs->uses_sampler_heap) {
      c->sampler_heap = dev->samplers.table.bo->va->addr;
      c->sampler_count = dev->samplers.table.alloc;
   }

   c->isp_oclqry_base = dev->occlusion_queries.bo->va->addr;

   /* What a pass that goes on in another render cleared, it loads there */
   if (cs->cr.process_empty_tiles || (cs->goes_on && cs->clears))
      c->flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;

   /* A render with no dependency on render work before it may run its vertex
    * stage under the earlier renders' fragment stages: one through images or
    * of execution only counts only if its vertex side accesses images or
    * stores (hk_cmd_buffer_dependency). A command buffer's first render adds
    * what the command buffers before it left (head_carry, hk_queue_head).
    *
    * One on memory carries what the renders before wrote. A buffer read sees
    * their shaders' stores and a linear attachment; an attachment of another
    * layout is seen through an image only. With none of the first two since a
    * render last waited (dep_stores), it counts as one through images. Compute
    * work orders the renders around it itself.
    *
    * One that did not count stays pending for the renders after it until a
    * render waits, as the kernel may run a vertex stage several renders ahead.
    */
   bool dep = cs->cr.vertex_dep || (queue->head_carry & HK_HEAD_DEP);
   bool pending = dep || cs->cr.vertex_dep_image || cs->cr.vertex_dep_exec ||
                  queue->vertex_dep_pending ||
                  (queue->head_carry & HK_HEAD_SOFT);

   /* A render's shaders' stores reach memory after its retire. Until then only
    * the address they were made at finds them, in the GPU's caches: with
    * aliases (hk_va_alias_on), the next command waits for them, whatever the
    * barriers, which keep no count of a dependency on the fragment stage alone.
    */
   bool wait_stores = cs->cr.wait_stores || hk_owes_alias_stores(dev, queue);
   bool overlap =
      !(dep && (queue->dep_stores || HK_PERF(dev, DEPWAIT))) &&
      !(pending && (cs->cr.vertex_images || cs->cr.vertex_stores)) &&
      !wait_stores && dev->dev.params.gpu_generation >= 15 &&
      !HK_PERF(dev, NOOVERLAP);

   /* Only G15's kernel knows the flags; G13's rejects them */
   if (wait_stores && dev->dev.params.gpu_generation >= 15) {
      c->flags |= DRM_ASAHI_RENDER_WAIT_STORES;
      queue->shader_stores = false;
   }

   if (overlap)
      c->flags |= DRM_ASAHI_RENDER_OVERLAP_VERTEX;

   /* Behind the driver's own clears of empty passes alone (hk_clears_only) the
    * fragment stage waits and an overlapping vertex stage does not. To the
    * application they are renders that wrote attachments: a barrier that makes
    * them the vertex stage's counts above as any render's does, and holds the
    * stage behind the previous render's fragment stage, which waited for them.
    */
   bool clears = queue->compute_pending && !queue->vertex_compute_pending &&
                 overlap && !HK_PERF(dev, CLEARWAIT);
   if (clears) {
      c->flags |= DRM_ASAHI_RENDER_COMPUTE_FRAGMENT;
      perf_debug_dev(&dev->dev, "Vertex stage ahead of the clears before it");
   }

   /* A vertex stage that waits for compute work follows every render before
    * that work, which are all before this one (hk_submit_cs) */
   bool follows = queue->compute_pending && !clears;
   queue->vertex_dep_pending = overlap && pending && !follows;
   queue->dep_stores = (overlap && queue->dep_stores) || cs->fs_stores ||
                       cs->cr.vertex_stores || cs->cr.linear_attachment;

   if (cs->scratch.vs.main || cs->scratch.vs.preamble) {
      c->flags |= DRM_ASAHI_RENDER_VERTEX_SCRATCH;
      c->vertex_helper.data = hk_queue_scratch(dev, queue, &dev->scratch.vs);
      c->vertex_helper.cfg = cs->scratch.vs.preamble ? (1 << 16) : 0;
      c->vertex_helper.binary = agx_helper_program(&dev->bg_eot);
   }

   if (cs->scratch.fs.main || cs->scratch.fs.preamble) {
      c->fragment_helper.data = hk_queue_scratch(dev, queue, &dev->scratch.fs);
      c->fragment_helper.cfg = cs->scratch.fs.preamble ? (1 << 16) : 0;
      c->fragment_helper.binary = agx_helper_program(&dev->bg_eot);
   }

   if (cs->timestamp.end.handle) {
      c->ts_frag.end.handle = cs->timestamp.end.handle;
      c->ts_frag.end.offset = cs->timestamp.end.offset_B;
   }
}

static void
asahi_fill_sync(struct drm_asahi_sync *sync, struct vk_sync *vk_sync,
                uint64_t value)
{
   if (unlikely(!vk_sync_type_is_drm_syncobj(vk_sync->type))) {
      UNREACHABLE("Unsupported sync type");
      return;
   }

   const struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(vk_sync);
   *sync = (struct drm_asahi_sync){.handle = syncobj->syncobj};

   if (vk_sync->flags & VK_SYNC_IS_TIMELINE) {
      sync->sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ;
      sync->timeline_value = value;
   } else {
      sync->sync_type = DRM_ASAHI_SYNC_SYNCOBJ;
   }
}

/* G15: the background and end-of-tile programs (agx_cmd_render_g15) */
static void
asahi_fill_vdm_command_g15(struct hk_cs *cs, struct drm_asahi_cmd_render_g15 *g)
{
   *g = agx_cmd_render_g15(cs->cr.bg.main.usc, cs->cr.eot.main.usc,
                           cs->cr.bg.partial.usc, cs->cr.eot.partial.usc);
}

union drm_asahi_cmd {
   struct drm_asahi_cmd_compute compute;
   struct drm_asahi_cmd_render render;
};

/* XXX: Batching multiple commands per submission is causing rare (7ppm) flakes
 * on the CTS once lossless compression is enabled. This needs to be
 * investigated before we can reenable this mechanism. We are likely missing a
 * cache flush or barrier somewhere.
 *
 * G15 batches by default: dEQP-VK flaked no more batched than not over
 * three alternated runs. Each ioctl is a round trip to the host under muvm.
 */
static inline unsigned
max_commands_per_submit(struct hk_device *dev)
{
   if (HK_PERF(dev, NOBATCH))
      return 1;

   return HK_PERF(dev, BATCH) || dev->dev.params.gpu_generation >= 15 ? 64 : 1;
}

static VkResult
queue_submit_single(struct hk_device *dev, struct drm_asahi_submit *submit,
                    unsigned ring_idx)
{
   struct agx_submit_virt virt = {.ring_idx = ring_idx};

   if (dev->dev.is_virtio) {
      u_rwlock_rdlock(&dev->external_bos.lock);
      virt.extres_count = util_dynarray_num_elements(
         &dev->external_bos.list, struct asahi_ccmd_submit_res);
      virt.extres = util_dynarray_begin(&dev->external_bos.list);
   }

   int ret = dev->dev.ops.submit(&dev->dev, submit, &virt);

   if (dev->dev.is_virtio)
      u_rwlock_rdunlock(&dev->external_bos.lock);

   /* The kernel took none of the work: its syncobjs never signal, so the
    * queue is lost rather than left for a wait that never ends.
    */
   if (ret) {
      return vk_errorf(dev, VK_ERROR_DEVICE_LOST,
                       "DRM_IOCTL_ASAHI_SUBMIT failed: %s", strerror(errno));
   }

   return VK_SUCCESS;
}

/*
 * The kernel/firmware jointly impose a limit on commands per submit ioctl, but
 * we can build up arbitrarily large command buffers. We handle this here by
 * looping the ioctl, submitting slices of the command buffers that are within
 * bounds.
 */
static VkResult
queue_submit_looped(struct hk_device *dev, struct drm_asahi_submit *submit,
                    unsigned command_count, unsigned ring_idx)
{
   uint8_t *cmdbuf = (uint8_t *)(uintptr_t)submit->cmdbuf;
   uint32_t offs = 0;
   unsigned commands_remaining = command_count;

   uint64_t out_syncs =
      submit->syncs + sizeof(struct drm_asahi_sync) * submit->in_sync_count;

   while (commands_remaining) {
      bool first = commands_remaining == command_count;
      bool last = commands_remaining <= max_commands_per_submit(dev);

      unsigned count = MIN2(commands_remaining, max_commands_per_submit(dev));
      commands_remaining -= count;

      assert(!last || commands_remaining == 0);
      assert(count > 0);

      unsigned base_offs = offs;
      unsigned cdm_count = 0, vdm_count = 0;

      /* Barriers are ioctl-relative, and every command waits on all those
       * before it: that is its index in this ioctl. Its index in the whole
       * buffer may not fit the header's 16 bits. A command's attachments go
       * before it, in the same ioctl.
       */
      for (unsigned i = 0; i < count;) {
         struct drm_asahi_cmd_header *cmd = (void *)(cmdbuf + offs);
         offs += sizeof(*cmd) + cmd->size;

         if (cmd->cmd_type != DRM_ASAHI_CMD_RENDER &&
             cmd->cmd_type != DRM_ASAHI_CMD_COMPUTE)
            continue;

         /* One that waits on no work of a kind keeps it: a render behind
          * reports alone (hk_submit_cs)
          */
         if (cmd->vdm_barrier != DRM_ASAHI_BARRIER_NONE)
            cmd->vdm_barrier = vdm_count;
         if (cmd->cdm_barrier != DRM_ASAHI_BARRIER_NONE)
            cmd->cdm_barrier = cdm_count;

         if (cmd->cmd_type == DRM_ASAHI_CMD_RENDER)
            vdm_count++;
         else
            cdm_count++;

         i++;
      }

      /* We can't signal the out-syncobjs until all prior work finishes. Since
       * only the last ioctl will signal, make sure it waits on prior ioctls.
       *
       * TODO: there might be a more performant way to do this.
       */
      if (last && !first) {
         struct drm_asahi_cmd_header *cmd = (void *)(cmdbuf + base_offs);
         while (cmd->cmd_type != DRM_ASAHI_CMD_RENDER &&
                cmd->cmd_type != DRM_ASAHI_CMD_COMPUTE)
            cmd = (void *)((uint8_t *)cmd + sizeof(*cmd) + cmd->size);

         if (cmd->vdm_barrier == DRM_ASAHI_BARRIER_NONE)
            cmd->vdm_barrier = 0;

         if (cmd->cdm_barrier == DRM_ASAHI_BARRIER_NONE)
            cmd->cdm_barrier = 0;
      }

      bool has_in_syncs = first;
      bool has_out_syncs = last;

      struct drm_asahi_submit submit_ioctl = {
         .flags = submit->flags,
         .queue_id = submit->queue_id,
         .cmdbuf = submit->cmdbuf + base_offs,
         .cmdbuf_size = offs - base_offs,

         .syncs = has_in_syncs ? submit->syncs : out_syncs,
         .in_sync_count = has_in_syncs ? submit->in_sync_count : 0,
         .out_sync_count = has_out_syncs ? submit->out_sync_count : 0,
      };

      VkResult result = queue_submit_single(dev, &submit_ioctl, ring_idx);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

struct hk_bind_builder {
   /* Initialized */
   struct hk_device *dev;
   struct vk_object_base *obj_base;
   struct agx_va *va;
   struct hk_image *image;

   /* A sparse buffer's residency bitmap (hk_buffer::residency), or NULL */
   struct agx_bo *residency;

   /* An unbound page's read-write alias stays unmapped
    * (hk_buffer::unbound_unmapped, hk_image_plane_alloc_vma) */
   bool unbound_unmapped;

   /* State */
   struct hk_device_memory *mem;
   VkDeviceSize resourceOffset;
   VkDeviceSize size;
   VkDeviceSize memoryOffset;
   VkResult result;

   /* Array of drm_asahi_gem_bind_op's */
   struct util_dynarray binds;
};

static inline struct hk_bind_builder
hk_bind_builder(struct hk_device *dev, struct vk_object_base *obj_base,
                struct agx_va *va, struct hk_image *image)
{
   struct hk_bind_builder b = {
      .dev = dev,
      .obj_base = obj_base,
      .va = va,
      .image = image,
      .unbound_unmapped =
         image &&
         (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
         hk_unbound_unmapped(dev),
   };

   b.binds = UTIL_DYNARRAY_INIT;
   return b;
}

static VkResult
hk_flush_bind(struct hk_bind_builder *b)
{
   if (b->result != VK_SUCCESS || b->size == 0) {
      return b->result;
   }

   perf_debug(b->dev, "Sparse bind");

   uint64_t va_addr = b->va->addr + b->resourceOffset;

   /* If we have an image with sparse residency, we have a userspace-managed
    * sparse page table map, which we need to keep in sync with the real
    * kernel-managed page table.  This ensures textures get strict residency
    * semantics, using the hardware sparse support.
    */
   if (b->image && b->image->planes[0].sparse_map != NULL) {
      assert(b->image->plane_count == 1 && "multiplane sparse not supported");

      uint32_t *map = agx_bo_map(b->image->planes[0].sparse_map);
      uint64_t size_page = ail_bytes_to_pages(b->size);

      struct ail_layout *layout = &b->image->planes[0].layout;
      uint64_t layer_stride_page = ail_bytes_to_pages(layout->layer_stride_B);

      for (unsigned offs_page = 0; offs_page < size_page; offs_page++) {
         /* Determine the target page to bind */
         uint64_t target_page =
            ail_bytes_to_pages(b->resourceOffset) + offs_page;

         /* The page table is per-layer. Fortunately, layers are page-aligned,
          * so we can divide to find the layer & the page relative to the start
          * of the layer, which give us the index into the sparse map.
          *
          * Note that we can end up out-of-bounds since the hardware page size
          * (16k) is smaller than the Vulkan standard sparse block size (65k).
          * Just clamp out-of-bounds maps - there is sufficient VA space for
          * them but not sufficient sparse map space for them.
          */
         uint64_t z = target_page / layer_stride_page;
         if (z >= layout->depth_px)
            break;

         uint64_t page_in_layer = target_page % layer_stride_page;
         unsigned idx = ail_page_to_sparse_index_el(layout, z, page_in_layer);

         agx_pack(map + idx, SPARSE_BLOCK, cfg) {
            cfg.enabled = b->mem != NULL;
            cfg.unknown = cfg.enabled;

            if (cfg.enabled) {
               cfg.address = va_addr + ((uint64_t)offs_page * AIL_PAGESIZE);
            }
         }
      }
   }

   /* Keep the buffer's residency bitmap with its pages: a set bit is unbound.
    * A bind's offset is page aligned, its size too but at the buffer's end.
    */
   if (b->residency) {
      BITSET_WORD *map = agx_bo_map(b->residency);
      unsigned first = b->resourceOffset / AIL_PAGESIZE;
      unsigned last = DIV_ROUND_UP(b->resourceOffset + b->size, AIL_PAGESIZE);

      assert((uint64_t)last * AIL_PAGESIZE <= b->va->size_B);

      if (b->mem)
         BITSET_CLEAR_RANGE(map, first, last - 1);
      else
         BITSET_SET_RANGE(map, first, last - 1);
   }

   /* An unbind of a resource whose unbound pages read 0 through soft faults:
    * unmap the read-write alias, the read-only one maps the zero page.
    */
   if (!b->mem && b->unbound_unmapped) {
      uint64_t range_B = align64(b->size, AIL_PAGESIZE);
      assert(b->resourceOffset + range_B <= b->va->size_B);

      struct drm_asahi_gem_bind_op unbind = {
         .flags = DRM_ASAHI_BIND_UNBIND,
         .addr = va_addr,
         .range = range_B,
      };
      struct drm_asahi_gem_bind_op zero = {
         .handle = b->dev->dev.zero_bo->uapi_handle,
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_SINGLE_PAGE,
         .addr = agx_rw_addr_to_ro(&b->dev->dev, va_addr),
         .range = range_B,
      };

      util_dynarray_append(&b->binds, unbind);
      util_dynarray_append(&b->binds, zero);
      return VK_SUCCESS;
   }

   /* The last bind of a buffer may end with the buffer, inside a page, and the
    * kernel takes whole pages. The VA's and the memory's are.
    */
   uint64_t range_B = align64(b->size, AIL_PAGESIZE);

   /* When the app wants to unbind, replace the bound pages with scratch pages
    * so we don't leave a gap.
    */
   struct drm_asahi_gem_bind_op op;
   if (!b->mem) {
      op = (struct drm_asahi_gem_bind_op){
         .handle = b->dev->dev.scratch_bo->uapi_handle,
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE |
                  DRM_ASAHI_BIND_SINGLE_PAGE,
         .addr = b->va->addr + b->resourceOffset,
         .range = range_B,
      };
   } else {
      op = (struct drm_asahi_gem_bind_op){
         .handle = b->mem->bo->uapi_handle,
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
         .addr = va_addr,
         .offset = b->memoryOffset,
         .range = range_B,
      };
   }

   util_dynarray_append(&b->binds, op);

   /* Shadow a read-only mapping to the upper half */
   op.flags &= ~DRM_ASAHI_BIND_WRITE;
   op.addr = agx_rw_addr_to_ro(&b->dev->dev, op.addr);

   if (!b->mem) {
      op.handle = b->dev->dev.zero_bo->uapi_handle;
   }

   util_dynarray_append(&b->binds, op);

   return VK_SUCCESS;
}

static VkResult
hk_bind_builder_finish(struct hk_bind_builder *b)
{
   hk_flush_bind(b);

   /* Submit everything to the kernel at once */
   if (b->binds.size > 0 &&
       b->dev->dev.ops.bo_bind(
          &b->dev->dev, b->binds.data,
          util_dynarray_num_elements(&b->binds,
                                     struct drm_asahi_gem_bind_op))) {
      /* The kernel stops at the op that fails, and the residency maps are
       * ahead of its tables: the queue is lost with this */
      b->result = vk_errorf(b->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "DRM_IOCTL_ASAHI_VM_BIND failed: %m");
   }

   util_dynarray_fini(&b->binds);
   return b->result;
}

static void
hk_add_bind(struct hk_bind_builder *b, struct hk_device_memory *mem,
            VkDeviceSize resourceOffset, VkDeviceSize size,
            VkDeviceSize memoryOffset)
{
   /* Discard trivial binds to simplify the below logic. */
   if (size == 0)
      return;

   /* Try to merge with the previous bind */
   if (b->size && b->mem == mem &&
       resourceOffset == b->resourceOffset + b->size &&
       (!mem || memoryOffset == b->memoryOffset + b->size)) {

      b->size += size;
      return;
   }

   /* Otherwise, flush the previous bind and replace with the new one */
   hk_flush_bind(b);
   b->mem = mem;
   b->resourceOffset = resourceOffset;
   b->size = size;
   b->memoryOffset = memoryOffset;
}

static VkResult
hk_sparse_buffer_bind_memory(struct hk_device *device,
                             const VkSparseBufferMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(hk_buffer, buffer, bind->buffer);

   struct hk_bind_builder b =
      hk_bind_builder(device, &buffer->vk.base, buffer->va, NULL);
   b.residency = buffer->residency;
   b.unbound_unmapped = buffer->unbound_unmapped;

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct hk_device_memory *cur_mem = NULL;

      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         cur_mem = hk_device_memory_from_handle(bind->pBinds[i].memory);

      hk_add_bind(&b, cur_mem, bind->pBinds[i].resourceOffset,
                  bind->pBinds[i].size, bind->pBinds[i].memoryOffset);
   }

   return hk_bind_builder_finish(&b);
}

static VkResult
hk_sparse_image_opaque_bind_memory(
   struct hk_device *device, const VkSparseImageOpaqueMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(hk_image, image, bind->image);

   struct hk_bind_builder b =
      hk_bind_builder(device, &image->vk.base, image->planes[0].va, image);

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct hk_device_memory *mem = NULL;
      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         mem = hk_device_memory_from_handle(bind->pBinds[i].memory);

      VkDeviceSize resourceOffset = bind->pBinds[i].resourceOffset;

      /* Conceptually, the miptail is a single region at the end of the image,
       * possibly layered. However, due to alignment requirements we need to
       * use a non-layered miptail and internally fan out to each of the layers.
       * This is facilitated by the HK_MIP_TAIL_START_OFFSET magic offset, see
       * the comment where that is defined for more detail.
       */
      if (resourceOffset >= HK_MIP_TAIL_START_OFFSET) {
         assert(resourceOffset == HK_MIP_TAIL_START_OFFSET &&
                "must bind whole miptail... maybe...");

         const struct ail_layout *layout = &image->planes[0].layout;
         uint64_t tail_offset_B =
            layout->level_offsets_B[layout->mip_tail_first_lod];

         for (unsigned z = 0; z < layout->depth_px; ++z) {
            uint64_t image_offs = tail_offset_B + (z * layout->layer_stride_B);
            uint64_t mem_offs =
               bind->pBinds[i].memoryOffset + (z * layout->mip_tail_stride);

            hk_add_bind(&b, mem, image_offs, layout->mip_tail_stride, mem_offs);
         }
      } else {
         hk_add_bind(&b, mem, bind->pBinds[i].resourceOffset,
                     bind->pBinds[i].size, bind->pBinds[i].memoryOffset);
      }
   }

   return hk_bind_builder_finish(&b);
}

static void
bind_hw_tile(struct hk_bind_builder *b, struct hk_device_memory *mem,
             struct ail_layout *layout, unsigned layer, unsigned level,
             VkOffset3D offset, VkExtent3D extent, struct ail_tile std_size_el,
             uint64_t mem_offset, unsigned x, unsigned y, unsigned z)
{
   uint64_t bo_offset_B = ail_get_twiddled_block_B(
      layout, level, offset.x + x, offset.y + y, layer + offset.z + z);

   /* Consider the standard tiles in the bound memory to be in raster order, and
    * address accordingly in standard tiles.
    */
   unsigned mem_x_stl = x / std_size_el.width_el;
   unsigned mem_y_stl = y / std_size_el.height_el;
   unsigned extent_w_stl = DIV_ROUND_UP(extent.width, std_size_el.width_el);
   unsigned extent_y_stl = DIV_ROUND_UP(extent.height, std_size_el.height_el);
   unsigned mem_offs_stl = (extent_y_stl * extent_w_stl * z) +
                           (extent_w_stl * mem_y_stl) + mem_x_stl;

   /* There are 4 hardware tiles per standard tile, so offset
    * accordingly for each hardware tile.
    */
   uint64_t mem_offset_B =
      mem_offset + ((uint64_t)mem_offs_stl * 4 * AIL_PAGESIZE);

   if (x % std_size_el.width_el)
      mem_offset_B += AIL_PAGESIZE;

   if (y % std_size_el.height_el)
      mem_offset_B += (2 * AIL_PAGESIZE);

   hk_add_bind(b, mem, bo_offset_B, AIL_PAGESIZE, mem_offset_B);
}

static VkResult
hk_sparse_image_bind_memory(struct hk_device *device,
                            const VkSparseImageMemoryBindInfo *bind)
{
   VK_FROM_HANDLE(hk_image, image, bind->image);
   struct ail_layout *layout = &image->planes[0].layout;

   struct hk_bind_builder b =
      hk_bind_builder(device, &image->vk.base, image->planes[0].va, image);

   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      struct hk_device_memory *mem = NULL;
      if (bind->pBinds[i].memory != VK_NULL_HANDLE)
         mem = hk_device_memory_from_handle(bind->pBinds[i].memory);

      uint64_t mem_offset = bind->pBinds[i].memoryOffset;
      const uint32_t layer = bind->pBinds[i].subresource.arrayLayer;
      const uint32_t level = bind->pBinds[i].subresource.mipLevel;

      VkExtent3D bind_extent = bind->pBinds[i].extent;
      bind_extent.width = DIV_ROUND_UP(
         bind_extent.width, vk_format_get_blockwidth(image->vk.format));
      bind_extent.height = DIV_ROUND_UP(
         bind_extent.height, vk_format_get_blockheight(image->vk.format));

      VkOffset3D bind_offset = bind->pBinds[i].offset;
      bind_offset.x /= vk_format_get_blockwidth(image->vk.format);
      bind_offset.y /= vk_format_get_blockheight(image->vk.format);

      /* Hardware tiles are exactly one page (16K) */
      struct ail_tile tilesize_el = layout->tilesize_el[level];
      unsigned size_B = tilesize_el.width_el * tilesize_el.height_el *
                        ail_get_blocksize_B(layout);

      assert(size_B == AIL_PAGESIZE && "fundamental to AGX");

      /* Standard tiles are exactly 4 pages (65K), consisting of a 2x2 grid of
       * hardware tiles.
       */
      struct ail_tile std_size_el = tilesize_el;
      std_size_el.width_el *= 2;
      std_size_el.height_el *= 2;

      for (unsigned z = 0; z < bind_extent.depth; z += 1) {
         for (unsigned y = 0; y < bind_extent.height;
              y += tilesize_el.height_el) {
            for (unsigned x = 0; x < bind_extent.width;
                 x += tilesize_el.width_el) {
               bind_hw_tile(&b, mem, layout, layer, level, bind_offset,
                            bind_extent, std_size_el, mem_offset, x, y, z);
            }
         }
      }
   }

   return hk_bind_builder_finish(&b);
}

static VkResult
hk_bind_sparse_memory_locked(struct hk_device *device,
                             struct vk_queue_submit *submission)
{
   assert(submission->command_buffer_count == 0);
   simple_mtx_assert_locked(&device->bind_lock);

   for (uint32_t i = 0; i < submission->buffer_bind_count; ++i) {
      VkResult result =
         hk_sparse_buffer_bind_memory(device, submission->buffer_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submission->image_opaque_bind_count; ++i) {
      VkResult result = hk_sparse_image_opaque_bind_memory(
         device, submission->image_opaque_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submission->image_bind_count; ++i) {
      VkResult result =
         hk_sparse_image_bind_memory(device, submission->image_binds + i);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

/* Two queues may bind pages of one resource at once, and pages share a word of
 * a buffer's residency bitmap
 */
static VkResult
hk_queue_submit_bind_sparse_memory(struct hk_device *device,
                                   struct vk_queue_submit *submission)
{
   simple_mtx_lock(&device->bind_lock);
   VkResult result = hk_bind_sparse_memory_locked(device, submission);
   simple_mtx_unlock(&device->bind_lock);

   return result;
}

/*
 * Render chains. A render pass instance suspended at the end of a command
 * buffer (VK_RENDERING_SUSPENDING_BIT) and resumed in the next one
 * (VK_RENDERING_RESUMING_BIT) is one instance, and Vulkan lets nothing run
 * between its parts. Each command buffer records its part as a VDM stream of
 * its own, which would run as a render each: the tiles stored at the
 * suspension and loaded again at the resumption. vkd3d-proton suspends a
 * Direct3D 12 command list's last render pass and resumes it in the next
 * list's first (its tiler_suspend_resume, on for Honeykrisp), so a pass that
 * a game records in parallel lists (Cyberpunk 2077's G-buffer: 8-9 lists)
 * would run as that many renders. Metal 4's G15 driver joins suspended and
 * resumed render encoders the same way at commit (AGXMetalG15X 27.2,
 * mergeRenderEncoders:count:options:commitFeedback:queue:error: and
 * appendSubEncoderToChain: a stream link from one encoder's end to the next
 * one's start, their scissor and depth bias counts summed), and D3DMetal joins
 * a submission's lists' render encoders on the same targets
 * (MPLCommandReplayer::MergeColorAttachments, IsIdenticalRenderTarget).
 *
 * Here the suspending stream's terminate becomes a link to the resuming
 * stream, and the chain runs as one render command: the first stream's
 * background program and depth and stencil loads, the last one's end-of-tile
 * program and stores. Each stream indexed its own scissor and depth bias
 * arrays: the chain's are their concatenation, the later streams' indices
 * rebased. Between two streams of a chain, only streams that may run after it:
 * post_gfx streams, which report what the render before them did, and buffer
 * markers' writes (vkd3d-proton writes a list's first marker outside its
 * pass). They run after the chain's render.
 */

/* Streams all[first..last]: one, or a render chain's (its VDM streams) with
 * the movable streams between them */
struct hk_chain_span {
   unsigned first, last;

   /* A link joins two render pass instances (rpmerge) */
   bool joins;

   /* A chain's arrays, the concatenation of its streams' */
   uint64_t scissor, zbias;

   /* The end-of-tile programs written for this submission alone (0: those
    * recorded): of the last stream's, and of the first's partial renders */
   uint64_t eot, partial_eot;
};

/* The held BOs of the submissions the GPU has finished */
static void
hk_queue_reclaim_held(struct hk_device *dev, struct hk_queue *queue)
{
   if (!queue->held_bos.size)
      return;

   uint64_t point = 0;
   if (drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &point, 1))
      return;

   struct hk_held_bo *kept = queue->held_bos.data;
   util_dynarray_foreach(&queue->held_bos, struct hk_held_bo, it) {
      if (it->point <= point)
         agx_bo_unreference(&dev->dev, it->bo);
      else
         *(kept++) = *it;
   }

   queue->held_bos.size =
      (uint8_t *)kept - (uint8_t *)queue->held_bos.data;
}

void
hk_queue_free_held(struct hk_device *dev, struct hk_queue *queue)
{
   util_dynarray_foreach(&queue->held_bos, struct hk_held_bo, it)
      agx_bo_unreference(&dev->dev, it->bo);

   util_dynarray_fini(&queue->held_bos);
   util_dynarray_fini(&queue->ts_owed);
}

/* An end timestamp (or a compute command's start) of a command submitted */
struct hk_owed_ts {
   uint64_t addr;

   /* The timeline point of its submission */
   uint64_t point;
   bool render;
};

static uint32_t
hk_ts_owed_count(const struct hk_queue *queue)
{
   return queue->ts_owed.size / sizeof(struct hk_owed_ts);
}

/* The owed timestamps of the submissions the GPU has finished: a submission's
 * fence follows its jobs' post-process, so they are in memory
 */
static void
hk_ts_owed_prune(struct hk_device *dev, struct hk_queue *queue)
{
   uint64_t point = 0;
   if (drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &point, 1))
      return;

   struct hk_owed_ts *kept = queue->ts_owed.data;
   util_dynarray_foreach(&queue->ts_owed, struct hk_owed_ts, it) {
      if (it->point > point)
         *(kept++) = *it;
   }

   queue->ts_owed.size = (uint8_t *)kept - (uint8_t *)queue->ts_owed.data;
}

static void
hk_ts_owed_add(struct hk_device *dev, struct hk_queue *queue, uint64_t addr,
               bool render)
{
   if (hk_ts_owed_count(queue) >= MAX2(queue->ts_prune, 64)) {
      hk_ts_owed_prune(dev, queue);
      queue->ts_prune = 2 * hk_ts_owed_count(queue);
   }

   struct hk_owed_ts owed = {
      .addr = addr,
      .point = queue->drm.timeline_value,
      .render = render,
   };
   util_dynarray_append(&queue->ts_owed, owed);
}

/* A command waits for every timestamp of a kind before it */
static void
hk_ts_owed_clear(struct hk_queue *queue, bool render)
{
   if (!queue->ts_owed.size)
      return;

   struct hk_owed_ts *kept = queue->ts_owed.data;
   util_dynarray_foreach(&queue->ts_owed, struct hk_owed_ts, it) {
      if (it->render != render)
         *(kept++) = *it;
   }

   queue->ts_owed.size = (uint8_t *)kept - (uint8_t *)queue->ts_owed.data;
}

static void
hk_ts_owed_find(const struct hk_queue *queue, const struct hk_ts_ranges *touch,
                bool *rd, bool *cdm)
{
   *rd = *cdm = false;
   util_dynarray_foreach(&queue->ts_owed, struct hk_owed_ts, it) {
      if (hk_ts_ranges_overlap(touch, it->addr, it->addr + sizeof(uint64_t)))
         *(it->render ? rd : cdm) = true;
   }
}

/* Whether a compute stream that resets or copies timestamp queries touches one
 * that a render, or a compute command, before it may still write
 */
static void
hk_ts_owed(struct hk_device *dev, struct hk_queue *queue,
           const struct hk_ts_ranges *touch, bool *rd, bool *cdm)
{
   *rd = *cdm = false;
   if (!touch->count)
      return;

   hk_ts_owed_find(queue, touch, rd, cdm);
   if (*rd || *cdm) {
      hk_ts_owed_prune(dev, queue);
      hk_ts_owed_find(queue, touch, rd, cdm);
   }
}

/* A stream that a render chain may continue: one that suspends its pass, or
 * the last of a pass the next one continues (rpmerge). Not one in the tiles of
 * the pass before (rpsubset): it ends that one's render, and what resumes or
 * follows its pass has the layout of its own targets. */
static bool
hk_chain_links(struct hk_device *dev, const struct hk_cs *cs)
{
   if (cs->subset)
      return false;

   return (cs->suspends && !HK_PERF(dev, NOCHAIN)) || cs->merge_next ||
          cs->xrpm_tail;
}

static bool
hk_chain_starts(struct hk_device *dev, struct hk_cs *cs)
{
   return dev->dev.params.gpu_generation >= 15 && cs->type == HK_CS_VDM &&
          hk_chain_links(dev, cs) && !cs->cmd->simultaneous &&
          !cs->timestamp.end.handle && !agx_tilebuffer_spills(&cs->tib);
}

/* A stream whose launches may all run after a later render */
static bool
hk_chain_movable(const struct hk_cs *cs)
{
   return cs->type == HK_CS_CDM && cs->stats.cmds &&
          cs->movable_cmds == cs->stats.cmds && !cs->timestamp.end.handle &&
          !cs->timestamp.start.handle && !cs->uses_ray_unit;
}

/* Whether a draw of cs reads one of its attachments as an input attachment. It
 * reads it as a texture, from memory (hk_shader.c), where a chain stores only
 * at its end: what an earlier pass or part wrote is there for cs only if cs
 * starts a render of its own. The barrier such a read needs does not tell: it
 * may lie ahead of a part between, and one that allows the read may have none
 * after it. */
static bool
hk_chain_reads_attachments(const struct hk_cs *cs)
{
   if (likely(!cs->fs_input_attachments))
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(cs->att_views); ++i) {
      const struct hk_image_view *view = cs->att_views[i];

      if (view && ((view->vk.image->usage | view->vk.image->stencil_usage) &
                   VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
         return true;
   }

   return false;
}

/* Whether cs resolves in its end-of-tile program what the passes before its own
 * in the chain, the streams all[first..end - 1], may read. One render resolves a
 * tile before their fragments on another have read it, and in parts (the
 * parameter buffer full) before their vertices have: cs has to start a render
 * of its own, which follows them as the barriers between ask. Those do not
 * tell: one on the attachments alone orders every earlier stage before the
 * resolve. Nor do the shaders' images: a buffer may lie over the resolve's
 * image, or share its memory in turn. */
static bool
hk_chain_resolve_read(struct hk_cs **all, unsigned first, unsigned end,
                      const struct hk_cs *cs)
{
   if (likely(!cs->resolves))
      return false;

   for (unsigned j = first; j < end; ++j) {
      if (all[j]->type == HK_CS_VDM && all[j]->app_draws)
         return true;
   }

   return false;
}

/* Whether cs resumes the render pass instance whose chain starts at first, of
 * which dbias is the depth bias kind so far. Vulkan has the resuming instance
 * take the suspended one's attachments; they are checked all the same.
 */
static bool
hk_chain_resumes(const struct hk_cs *first, struct hk_cs *cs,
                 enum u_tristate dbias)
{
   const struct hk_render_registers *a = &first->cr, *b = &cs->cr;

   return cs->type == HK_CS_VDM && cs->resumes && !cs->cmd->simultaneous &&
          !hk_chain_reads_attachments(cs) &&
          !agx_tilebuffer_spills(&cs->tib) && !cs->tib.depth_slot &&
          !memcmp(first->att_views, cs->att_views, sizeof(cs->att_views)) &&
          !memcmp(&first->tib, &cs->tib, sizeof(cs->tib)) &&
          a->width == b->width && a->height == b->height &&
          a->layers == b->layers && a->zls_width == b->zls_width &&
          a->zls_height == b->zls_height &&
          a->depth.buffer == b->depth.buffer &&
          a->stencil.buffer == b->stencil.buffer &&
          first->ppp_multisamplectl == cs->ppp_multisamplectl &&
          (dbias == U_TRISTATE_UNSET || b->dbias_is_int == U_TRISTATE_UNSET ||
           dbias == b->dbias_is_int);
}

/* rpsubset: whether the stream's pass has neither the depth nor the stencil
 * of the pass whose render it joins, if that has any */
static bool
hk_chain_without_zs(const struct hk_cs *cs)
{
   return cs->subset && !cs->att_views[HK_MAX_RTS] &&
          !cs->att_views[HK_MAX_RTS + 1];
}

/* Whether cs may run in the render of the chain that starts at head, of
 * which dbias is the depth bias kind so far: the same render shape */
static bool
hk_chain_same_render(const struct hk_cs *head, struct hk_cs *cs,
                     enum u_tristate dbias)
{
   const struct hk_render_registers *a = &head->cr, *b = &cs->cr;
   const bool same_zs =
      hk_chain_without_zs(cs) ||
      (a->zls_width == b->zls_width && a->zls_height == b->zls_height &&
       a->depth.buffer == b->depth.buffer &&
       a->stencil.buffer == b->stencil.buffer);

   /* The stored depth's copy is loaded by a stream's own background program */
   return !agx_tilebuffer_spills(&cs->tib) && !cs->tib.depth_slot &&
          !memcmp(&head->tib, &cs->tib, sizeof(cs->tib)) &&
          a->width == b->width && a->height == b->height &&
          a->layers == b->layers && same_zs &&
          head->ppp_multisamplectl == cs->ppp_multisamplectl &&
          (dbias == U_TRISTATE_UNSET || b->dbias_is_int == U_TRISTATE_UNSET ||
           dbias == b->dbias_is_int);
}

/* Whether the barriers between the chain's all[first..last] and cs, the
 * first stream of the pass that continues it, order shader stores that one
 * render would run out of that order (HK_RPM_ORDER_*) */
static bool
hk_chain_ordered_stores(struct hk_cs **all, unsigned first, unsigned last,
                        const struct hk_cs *cs, uint8_t order)
{
   bool stores = false;
   for (unsigned j = first; j <= last; ++j) {
      if (all[j]->type == HK_CS_VDM)
         stores |= all[j]->fs_stores || all[j]->cr.vertex_stores;
   }

   return ((order & HK_RPM_ORDER_A) && stores) ||
          ((order & (HK_RPM_ORDER_B_FS | HK_RPM_ORDER_B_ALL)) &&
           cs->fs_stores) ||
          ((order & HK_RPM_ORDER_B_ALL) && cs->cr.vertex_stores);
}

/* Whether all[next], the stream after the chain's all[first..last] whose last
 * is a pass's last that the next pass continues (rpmerge), is that pass's
 * first and may run in the chain's render: with no stream between, the same
 * render shape as the chain's, and none of the shader stores the barriers
 * between order (HK_RPM_ORDER_*) */
static bool
hk_chain_merges(struct hk_device *dev, struct hk_cs **all, unsigned n,
                unsigned first, unsigned last, enum u_tristate dbias)
{
   const struct hk_cs *head = all[first], *prev = all[last];

   unsigned next = last + 1;
   while (next < n && all[next]->type != HK_CS_VDM)
      ++next;

   /* The next pass had no stream (nothing to draw or clear) */
   if (next == n || !all[next]->merge_prev || all[next]->cmd != prev->cmd)
      return false;

   struct hk_cs *cs = all[next];

   if (next != last + 1 || !hk_chain_same_render(head, cs, dbias)) {
      hk_rp_merge_count(dev, HK_RPM_STREAM);
      return false;
   }

   if (hk_chain_ordered_stores(all, first, last, cs, cs->merge_order)) {
      hk_rp_merge_count(dev, HK_RPM_STORES);
      return false;
   }

   if (hk_chain_reads_attachments(cs)) {
      hk_rp_merge_count(dev, HK_RPM_INPUTS);
      return false;
   }

   if (hk_chain_resolve_read(all, first, next, cs)) {
      hk_rp_merge_count(dev, HK_RPM_RESOLVES);
      return false;
   }

   /* rpsubset: what the render stores after the pass and not before it, the
    * pass's shaders may not reach (hk_rp_subset_offer) */
   if (cs->subset &&
       (cs->fs_stores || cs->cr.vertex_stores || cs->fs_input_attachments ||
        (cs->subset_no_images && (cs->fs_images || cs->cr.vertex_images)))) {
      hk_rp_merge_count(dev, HK_RPM_SUBREADS);
      return false;
   }

   return true;
}

/* xrpm: whether all[last + 1], the first stream of a later command buffer
 * (cbi: the streams' command buffers' indices in cmds), continues the pass
 * that all[last] ends as its command buffer's last stream, with only
 * stream-less command buffers between (hk_xrpm_joins), in the chain's
 * render */
static bool
hk_chain_xmerges(struct hk_device *dev, struct hk_cs **all, unsigned n,
                 struct vk_command_buffer *const *cmds, const unsigned *cbi,
                 unsigned first, unsigned last, enum u_tristate dbias)
{
   const struct hk_cs *a = all[last];
   unsigned next = last + 1;

   if (!a->xrpm_tail || next == n || all[next]->type != HK_CS_VDM ||
       !all[next]->xrpm_first || cbi[next] <= cbi[last])
      return false;

   struct hk_cs *b = all[next];
   hk_rp_merge_count(dev, HK_RPM_XCANDIDATE);

   /* A stream patched for the chain is submitted once at a time */
   if (a->cmd->simultaneous || b->cmd->simultaneous) {
      hk_rp_merge_count(dev, HK_RPM_XSTREAM);
      return false;
   }

   uint8_t order;
   if (!hk_xrpm_joins(dev, a, b, &cmds[cbi[last] + 1],
                      cbi[next] - cbi[last] - 1, &order))
      return false;

   if (!hk_chain_same_render(all[first], b, dbias) ||
       hk_chain_ordered_stores(all, first, last, b, order)) {
      hk_rp_merge_count(dev, HK_RPM_XSTREAM);
      return false;
   }

   if (hk_chain_reads_attachments(b)) {
      hk_rp_merge_count(dev, HK_RPM_INPUTS);
      return false;
   }

   if (hk_chain_resolve_read(all, first, next, b)) {
      hk_rp_merge_count(dev, HK_RPM_RESOLVES);
      return false;
   }

   hk_rp_merge_count(dev, HK_RPM_XJOINED);
   return true;
}

/* Whether a part with no stream, between a suspended stream in the command
 * buffer from and the one that resumes its pass in the command buffer to,
 * keeps the two apart (hk_cmd_buffer::resume_apart) */
static bool
hk_chain_apart(struct vk_command_buffer *const *cmds, unsigned from,
               unsigned to)
{
   for (unsigned i = from; i < to; ++i) {
      if (container_of(cmds[i], struct hk_cmd_buffer, vk)->resume_apart)
         return true;
   }

   return false;
}

/* The submission's streams in spans: each stream alone, or a render chain */
static unsigned
hk_plan_chains(struct hk_device *dev, struct hk_cs **all, unsigned n,
               struct vk_command_buffer *const *cmds, const unsigned *cbi,
               struct hk_chain_span *spans)
{
   unsigned nr = 0;

   for (unsigned i = 0; i < n;) {
      unsigned last = i;

      /* The first stream of the pass that last is of */
      unsigned pass = i;

      if (hk_chain_starts(dev, all[i])) {
         struct hk_cs *first = all[i];
         size_t scissors = first->scissor.size / AGX_SCISSOR_LENGTH;
         size_t zbias = first->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
         enum u_tristate dbias = first->cr.dbias_is_int;

         bool joins = false;

         while (hk_chain_links(dev, all[last]) &&
                !all[last]->timestamp.end.handle) {
            unsigned k = last + 1;
            bool merge = !all[last]->suspends;

            /* A suspended stream that the next pass continues was ended by
             * a stream-less resumption (xrpm): a join */
            if (all[last]->merge_next) {
               if (!hk_chain_merges(dev, all, n, i, last, dbias))
                  break;

               merge = true;
            } else {
               bool resumed = false;

               if (all[last]->suspends && !HK_PERF(dev, NOCHAIN)) {
                  while (k < n && hk_chain_movable(all[k]))
                     ++k;

                  resumed = k < n && hk_chain_resumes(first, all[k], dbias) &&
                            !hk_chain_apart(cmds, cbi[last], cbi[k]) &&
                            !hk_chain_resolve_read(all, i, pass, all[k]);
               }

               /* Else the next command buffer's first pass may continue
                * it (xrpm) */
               if (!resumed) {
                  k = last + 1;
                  merge = true;

                  if (!hk_chain_xmerges(dev, all, n, cmds, cbi, i, last,
                                        dbias))
                     break;
               } else {
                  merge = false;
               }
            }

            /* The indices are 16 bits */
            size_t s = scissors + all[k]->scissor.size / AGX_SCISSOR_LENGTH;
            size_t z = zbias + all[k]->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
            if (s > (1 << 16) || z > (1 << 16)) {
               if (merge)
                  hk_rp_merge_count(dev, HK_RPM_STREAM);
               break;
            }

            if (merge && all[last]->merge_next)
               hk_rp_merge_count(dev, HK_RPM_JOINED);
            if (merge && all[k]->subset)
               hk_rp_merge_count(dev, HK_RPM_SUBJOINED);

            joins |= merge;
            pass = merge ? k : pass;
            scissors = s;
            zbias = z;
            if (dbias == U_TRISTATE_UNSET)
               dbias = all[k]->cr.dbias_is_int;
            last = k;
         }

         spans[nr] =
            (struct hk_chain_span){.first = i, .last = last, .joins = joins};
      } else {
         spans[nr] = (struct hk_chain_span){.first = i, .last = last};
      }

      nr++;
      i = last + 1;
   }

   return nr;
}

/* A stream's terminate and indices as recorded */
static void
hk_chain_unlink(struct hk_cs *cs, bool terminate, bool indices)
{
   if (terminate && cs->term_linked) {
      agx_vdm_terminate(cs->terminate);
      cs->term_linked = false;
   }

   if (indices && cs->vp_rebased) {
      util_dynarray_foreach(&cs->vp_words, struct hk_vp_word, w)
         *(w->map) = w->value;

      cs->vp_rebased = false;
   }
}

/* A chain's scissor and depth bias arrays in its BO, each at least one entry
 * (zeroed), so that the render's bases point into the BO whatever an empty
 * array's index reads, as a stream's own upload of nothing does */
static void
hk_chain_sizes(struct hk_cs **all, const struct hk_chain_span *span,
               size_t *scissor_B, size_t *zbias_B)
{
   size_t scissor = 0, zbias = 0;

   for (unsigned j = span->first; j <= span->last; ++j) {
      if (all[j]->type == HK_CS_VDM) {
         scissor += all[j]->scissor.size;
         zbias += all[j]->depth_bias.size;
      }
   }

   *scissor_B = align(MAX2(scissor, AGX_SCISSOR_LENGTH), 64);
   *zbias_B = align(MAX2(zbias, AGX_DEPTH_BIAS_LENGTH), 64);
}

/* Each chain's arrays, links and indices; the streams alone as recorded */
static bool
hk_patch_chains(struct hk_device *dev, struct hk_queue *queue,
                struct hk_cs **all, unsigned n, struct hk_chain_span *spans,
                unsigned nr_spans)
{
   size_t size = 0;

   for (unsigned s = 0; s < nr_spans; ++s) {
      struct hk_chain_span *span = &spans[s];

      if (span->first == span->last) {
         struct hk_cs *cs = all[span->first];
         if (cs->type == HK_CS_VDM)
            hk_chain_unlink(cs, true, true);
         continue;
      }

      size_t scissor_B, zbias_B;
      hk_chain_sizes(all, span, &scissor_B, &zbias_B);
      size += scissor_B + zbias_B;
   }

   uint8_t *map = NULL;
   uint64_t va = 0;
   size_t offset = 0;

   if (size) {
      struct agx_bo *bo =
         agx_bo_create(&dev->dev, size, 0, 0, "Render chains");
      if (!bo)
         return false;

      struct hk_held_bo record = {.bo = bo,
                                   .point = queue->drm.timeline_value};
      util_dynarray_append(&queue->held_bos, record);

      map = agx_bo_map(bo);
      if (!map)
         return false;
      va = bo->va->addr;
   }

   for (unsigned s = 0; s < nr_spans; ++s) {
      struct hk_chain_span *span = &spans[s];
      if (span->first == span->last)
         continue;

      size_t scissor_B, zbias_B;
      hk_chain_sizes(all, span, &scissor_B, &zbias_B);

      span->scissor = va + offset;
      span->zbias = va + offset + scissor_B;

      uint8_t *scissor_map = map + offset;
      uint8_t *zbias_map = scissor_map + scissor_B;
      memset(scissor_map, 0, scissor_B + zbias_B);
      unsigned scissor_base = 0, zbias_base = 0;
      struct hk_cs *prev = NULL;

      for (unsigned j = span->first; j <= span->last; ++j) {
         struct hk_cs *cs = all[j];
         if (cs->type != HK_CS_VDM)
            continue;

         if (cs->scissor.size) {
            memcpy(scissor_map + scissor_base * AGX_SCISSOR_LENGTH,
                   cs->scissor.data, cs->scissor.size);
         }

         if (cs->depth_bias.size) {
            memcpy(zbias_map + zbias_base * AGX_DEPTH_BIAS_LENGTH,
                   cs->depth_bias.data, cs->depth_bias.size);
         }

         /* A stream with no depth bias of its own points at entry 0 (the
          * value unread: its draws set none), kept in the chain's array */
         unsigned zb = cs->depth_bias.size ? zbias_base : 0;

         if (scissor_base || zb) {
            util_dynarray_foreach(&cs->vp_words, struct hk_vp_word, w) {
               agx_unpack(NULL, &w->value, DEPTH_BIAS_SCISSOR, v);

               agx_pack(w->map, DEPTH_BIAS_SCISSOR, cfg) {
                  cfg.scissor = v.scissor + scissor_base;
                  cfg.depth_bias = v.depth_bias + zb;
               }
            }

            cs->vp_rebased = true;
         } else {
            hk_chain_unlink(cs, false, true);
         }

         /* G15's VDM reads its stream links 64 GiB below the VA, as the
          * stream's own chunk links (hk_ensure_cs_has_space) */
         if (prev) {
            agx_vdm_jump(prev->terminate, agx_vdm_va(&dev->dev, cs->addr));
            prev->term_linked = true;
         }

         scissor_base += cs->scissor.size / AGX_SCISSOR_LENGTH;
         zbias_base += cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
         prev = cs;
      }

      /* The last stream ends the render */
      hk_chain_unlink(prev, true, false);

      offset += scissor_B + zbias_B;
   }

   assert(offset == size);
   return true;
}

/* The depth and stencil loads and stores of a chain, of joined passes or of
 * one pass's suspended parts: the first stream's loads and the last one's
 * stores (genxml's ZLS Control), each aspect loaded only if a stream of the
 * chain reads or writes it, and stored only if one writes it, as hk_trim_zls
 * does for one stream. The streams' words before that trim, which knew only
 * their own part: a part that only wrote depth and a later one that only
 * tested stencil left neither the depth's store nor the stencil's load. A last
 * pass with neither aspect (rpsubset) leaves the stores to the one before. */
static void
hk_chain_zls(struct agx_zls_control_packed *out, struct hk_cs **all,
             const struct hk_chain_span *span)
{
   const struct hk_cs *first = all[span->first], *last = NULL;
   uint8_t use = 0;

   for (unsigned j = span->first; j <= span->last; ++j) {
      if (all[j]->type == HK_CS_VDM && !hk_chain_without_zs(all[j])) {
         use |= all[j]->zs_use;
         last = all[j];
      }
   }

   agx_unpack(NULL, &first->zls_full, ZLS_CONTROL, f);
   agx_unpack(NULL, &last->zls_full, ZLS_CONTROL, l);

   l.z_load = f.z_load && (use & (HK_ZS_READ_Z | HK_ZS_WRITE_Z));
   l.z_load_tiling = f.z_load_tiling;
   l.z_load_compress = f.z_load_compress;
   l.s_load = f.s_load && (use & (HK_ZS_READ_S | HK_ZS_WRITE_S));
   l.s_load_tiling = f.s_load_tiling;
   l.s_load_compress = f.s_load_compress;
   l.z_store = l.z_store && (use & HK_ZS_WRITE_Z);
   l.s_store = l.s_store && (use & HK_ZS_WRITE_S);

   AGX_ZLS_CONTROL_pack((uint32_t *)out, &l);
}

/* A chain's render command, as one stream's: the first's, which links to the
 * others */
/*
 * G15: what the command buffers submitted before leave for a command buffer's
 * first render, and what it leaves for the next. A dependency that the
 * barriers after their last render recorded stands; so does a chain from the
 * writes they made available (avail) into the barriers this one records
 * before a render waits, which may chain to each other's (their destination
 * stages taken whole). A chain into those that reach the vertex stage as
 * memory is a dependency, through an image one through images.
 * A render that waited at recording follows every render before it, so the
 * writes made available before it end there; one that waits only for the
 * carried dependency leaves them, which is no less safe.
 */
static uint8_t
hk_queue_head(struct hk_queue *queue, const struct hk_cmd_buffer *cmd)
{
   VkPipelineStageFlags2 avail = queue->avail;

   if (avail & cmd->head_src)
      avail |= cmd->head_dst;

   bool dep = queue->tail_dep || (avail & cmd->head_mem);
   bool soft = queue->tail_soft || (avail & cmd->head_img);

   if (cmd->rendered) {
      queue->avail = (cmd->head_live ? avail : 0) | cmd->tail_avail;
      queue->tail_dep = cmd->tail_dep;
      queue->tail_soft = cmd->tail_soft;
   } else {
      /* No render: what it leaves adds to what was left before it */
      queue->avail = avail | cmd->tail_avail;
      queue->tail_dep = dep || cmd->tail_dep;
      queue->tail_soft = soft || cmd->tail_soft;
   }

   return (dep ? HK_HEAD_DEP : 0) | (soft ? HK_HEAD_SOFT : 0);
}

/* The device's queue in struct hk_sync, neither HK_SYNC_UNKNOWN nor
 * HK_SYNC_MANY */
static uint32_t
hk_queue_sync_id(const struct hk_queue *queue)
{
   assert(queue->vk.index_in_family < 0x100);
   return ((queue->vk.queue_family_index + 1) << 8) | queue->vk.index_in_family;
}

/*
 * G15: the semaphores of this queue's own work that a submission waits for, as
 * a barrier before its first command buffer. The kernel orders another queue's
 * job before both stages of the first render, but of the queue's own it lets
 * an overlapping vertex stage pass earlier renders.
 *
 * Its first scope is all the queue ran before the signal, its writes included,
 * whatever the barriers since made available. So a wait into the vertex stage
 * is a dependency on memory (tail_dep), as a barrier with a write on its
 * source side is: the next render waits if a shader stored or an attachment
 * was linear since a render last waited, or if its vertex side accesses images
 * or stores, which tail_soft alone would ask and tail_dep does too; if neither,
 * the dependency stays pending as one through images (vertex_dep_pending).
 *
 * A wait into later stages alone, or compute's, leaves the vertex stage free,
 * but those writes are available to these stages (avail): a barrier from one
 * of them to the vertex stage chains to them (hk_queue_head).
 *
 * Without a render in the submission both stay for the next one, as what
 * command buffers without one leave does.
 */
static void
hk_queue_take_waits(struct hk_device *dev, struct hk_queue *queue,
                    const struct vk_queue_submit *submit)
{
   if (HK_PERF(dev, NOSEMDEP))
      return;

   for (unsigned i = 0; i < submit->wait_count; ++i) {
      const struct vk_sync_wait *wait = &submit->waits[i];

      if (!hk_sync_may_be_own(wait->sync, hk_queue_sync_id(queue)))
         continue;

      if (hk_reaches_vertex_stage(wait->stage_mask))
         queue->tail_dep = true;
      else
         queue->avail |= hk_second_scope(wait->stage_mask);
   }
}

/*
 * Before a submission's semaphores are signalled: by this queue. One without a
 * command signals the queue's timeline, and with it what it and those like it
 * before waited for: a fence of the queue that then waits for this one's
 * semaphore may be among them, as no job of this queue's stands between.
 */
static void
hk_queue_give_signals(struct hk_queue *queue,
                      const struct vk_queue_submit *submit, bool empty)
{
   uint32_t id = hk_queue_sync_id(queue);

   if (!empty)
      queue->hands_on = false;

   for (unsigned i = 0; empty && i < submit->wait_count; ++i) {
      const struct vk_sync *sync = submit->waits[i].sync;

      queue->hands_on |= !hk_sync_is_of(sync, id);
   }

   for (unsigned i = 0; i < submit->signal_count; ++i) {
      hk_sync_signalled(submit->signals[i].sync,
                        queue->hands_on ? HK_SYNC_MANY : id);
   }
}

/* The end-of-tile program of a stream's render, or a chain's: the last
 * stream's, which has another for the render of the pass before (rpsubset) */
static const struct hk_bg_eot *
hk_chain_eot(struct hk_cs **all, const struct hk_chain_span *span)
{
   const struct hk_cs *last = all[span->last];

   return last->subset && span->first != span->last ? &last->joined_eot
                                                    : &last->cr.eot.main;
}

/* The stream whose end-of-tile program a chain's render runs at the end of a
 * part, if the firmware splits it: the last one's where it resolves, else the
 * first's, which has all the render's targets (rpsubset) */
static unsigned
hk_chain_partial(struct hk_cs **all, const struct hk_chain_span *span)
{
   return all[span->last]->resolves ? span->last : span->first;
}

static void
hk_merge_chain(struct hk_cs **all, const struct hk_chain_span *span,
               struct hk_cs *merged)
{
   const struct hk_cs *first = all[span->first], *last = all[span->last];

   *merged = *first;
   merged->cr.eot.main = *hk_chain_eot(all, span);
   merged->cr.eot.partial = all[hk_chain_partial(all, span)]->cr.eot.partial;
   hk_chain_zls(&merged->cr.zls_control, all, span);

   /* G15: depth-only (bit 0) only if each of its passes' streams is */
   bool depth_only = true;
   for (unsigned j = span->first; j <= span->last; ++j) {
      if (all[j]->type == HK_CS_VDM)
         depth_only &= !!(all[j]->cr.zls_control.opaque[0] & 1);
   }

   if (!depth_only)
      merged->cr.zls_control.opaque[0] &= ~1;

   merged->goes_on = last->goes_on;
   merged->timestamp = last->timestamp;
   merged->uploaded_scissor = span->scissor;
   merged->uploaded_zbias = span->zbias;

   for (unsigned j = span->first + 1; j <= span->last; ++j) {
      const struct hk_cs *cs = all[j];
      if (cs->type != HK_CS_VDM)
         continue;

      merged->writes_layer |= cs->writes_layer;

      /* One part's unknown is the render's */
      if (!merged->clip_width || !cs->clip_width || !merged->clip_height ||
          !cs->clip_height) {
         merged->clip_width = merged->clip_height = 0;
      } else {
         merged->clip_width = MAX2(merged->clip_width, cs->clip_width);
         merged->clip_height = MAX2(merged->clip_height, cs->clip_height);
      }

      merged->cr.no_attachments &= cs->cr.no_attachments;
      merged->mesh_hw_barrier |= cs->mesh_hw_barrier;
      merged->fs_stores |= cs->fs_stores;
      merged->uses_sampler_heap |= cs->uses_sampler_heap;
      merged->ray_unit_vs |= cs->ray_unit_vs;
      merged->ray_unit_fs |= cs->ray_unit_fs;
      merged->ray_unit_vs_stack =
         MAX2(merged->ray_unit_vs_stack, cs->ray_unit_vs_stack);
      merged->ray_unit_fs_stack =
         MAX2(merged->ray_unit_fs_stack, cs->ray_unit_fs_stack);
      merged->scratch.vs.main |= cs->scratch.vs.main;
      merged->scratch.vs.preamble |= cs->scratch.vs.preamble;
      merged->scratch.fs.main |= cs->scratch.fs.main;
      merged->scratch.fs.preamble |= cs->scratch.fs.preamble;

      merged->cr.process_empty_tiles |= cs->cr.process_empty_tiles;
      merged->clears |= cs->clears;
      merged->cr.wait_stores |= cs->cr.wait_stores;
      merged->cr.vertex_stores |= cs->cr.vertex_stores;
      merged->cr.linear_attachment |= cs->cr.linear_attachment;
      merged->cr.vertex_images |= cs->cr.vertex_images;

      /* A joined pass's vertex stage waited for the renders before it, but
       * for the passes it joins: the render waits for those (rpmerge; a
       * command buffer's first pass in a chain joins one, xrpm) */
      if (cs->merge_prev || cs->xrpm_first) {
         merged->cr.vertex_dep |= cs->cr.vertex_dep;
         merged->cr.vertex_dep_image |= cs->cr.vertex_dep_image;
         merged->cr.vertex_dep_exec |= cs->cr.vertex_dep_exec;
      }

      if (merged->cr.dbias_is_int == U_TRISTATE_UNSET)
         merged->cr.dbias_is_int = cs->cr.dbias_is_int;

      merged->stats.calls += cs->stats.calls;
      merged->stats.cmds += cs->stats.cmds;
      merged->stats.merged++;
   }
}

/* Append one of a chain's programs, 64 B aligned; its offset from 1 */
static bool
hk_append_marked_eot(struct hk_device *dev, struct util_dynarray *code,
                     const struct hk_marked_eot *eot,
                     const struct hk_marks_taken *marks, unsigned base,
                     uint64_t *offset)
{
   if (!eot)
      return true;

   while (code->size % 64)
      util_dynarray_append(code, (uint8_t)0);

   *offset = code->size + 1;
   return hk_write_marked_eot(dev, code, eot, marks, base);
}

/* The end-of-tile programs of the renders that store images with marks, in
 * memory of this submission: how each target is stored was chosen just now
 * (marks), and what the GPU has read before stays as it is. bases: the steps
 * before each stream's command buffer. */
static bool
hk_write_marked_eots(struct hk_device *dev, struct hk_queue *queue,
                     struct hk_cs **all, const unsigned *bases,
                     const struct hk_marks_taken *marks,
                     struct hk_chain_span *spans, unsigned nr_spans)
{
   if (likely(!marks->count))
      return true;

   struct util_dynarray code = UTIL_DYNARRAY_INIT;
   bool ok = true;

   for (unsigned s = 0; s < nr_spans && ok; ++s) {
      struct hk_chain_span *span = &spans[s];
      const struct hk_cs *first = all[span->first], *last = all[span->last];

      if (first->type != HK_CS_VDM)
         continue;

      const struct hk_marked_eot *eot = hk_chain_eot(all, span)->marked;
      const unsigned part = hk_chain_partial(all, span);
      const struct hk_marked_eot *partial = all[part]->cr.eot.partial.marked;

      ok = hk_append_marked_eot(dev, &code, eot, marks, bases[span->last],
                                &span->eot);

      if (ok && partial == eot && first == last)
         span->partial_eot = span->eot;
      else if (ok)
         ok = hk_append_marked_eot(dev, &code, partial, marks,
                                   bases[part], &span->partial_eot);

      /* A partial render's compressed store under the last one's plain texels:
       * only work between the two could ask for that, and it ends a chain */
      for (unsigned i = 0; eot && partial && i < eot->count; ++i) {
         for (unsigned j = 0; j < partial->count; ++j) {
            assert(eot->stores[i].start != partial->stores[j].start ||
                   !hk_marks_plain_store(marks, bases[span->last],
                                         &eot->stores[i]) ||
                   hk_marks_plain_store(marks, bases[part],
                                        &partial->stores[j]));
         }
      }
   }

   if (ok && code.size) {
      struct agx_bo *bo = agx_bo_create(&dev->dev, code.size, 0, AGX_BO_LOW_VA,
                                        "End-of-tile programs");
      ok = bo && agx_bo_map(bo);

      if (bo) {
         struct hk_held_bo record = {.bo = bo,
                                      .point = queue->drm.timeline_value};
         util_dynarray_append(&queue->held_bos, record);
      }

      if (ok) {
         memcpy(agx_bo_map(bo), code.data, code.size);
         perf_debug_dev(&dev->dev, "End-of-tile programs at %" PRIx64,
                        bo->va->addr);

         for (unsigned s = 0; s < nr_spans; ++s) {
            if (spans[s].eot)
               spans[s].eot += bo->va->addr - 1;
            if (spans[s].partial_eot)
               spans[s].partial_eot += bo->va->addr - 1;
         }
      }
   }

   util_dynarray_fini(&code);
   return ok;
}

/* One control stream's command (and a render's attachments before it) */
static void
hk_submit_cs(struct hk_device *dev, struct hk_queue *queue,
             struct util_dynarray *payload, struct hk_cs *cs, unsigned *nr_vdm,
             unsigned *nr_cdm)
{
   /* Each barrier waits on all commands of its kind before it:
    * queue_submit_looped sets its index in its ioctl, unless it is NONE */
   struct drm_asahi_cmd_header header =
      agx_cmd_header(cs->type == HK_CS_CDM, 0, 0);

   bool g15_render =
      dev->dev.params.gpu_generation >= 15 && cs->type == HK_CS_VDM;
   if (g15_render)
      header.size += sizeof(struct drm_asahi_cmd_render_g15);

   /* G15: the pass's attachments, for the next render command */
   if (g15_render && cs->cr.slc_count) {
      struct drm_asahi_cmd_header att = {
         .cmd_type = DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
         .size = sizeof(struct drm_asahi_attachment) * cs->cr.slc_count,
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      util_dynarray_append(payload, att);

      for (unsigned j = 0; j < cs->cr.slc_count; ++j) {
         struct drm_asahi_attachment a = {
            .pointer = cs->cr.slc[j].va,
            .size = cs->cr.slc[j].size_B,
         };
         util_dynarray_append(payload, a);
      }
   }

   /* A report behind the last render would hold this one back until that
    * render's post-process, and this one cannot read it.
    */
   if (g15_render && g15_barrier_retire(dev) && !queue->compute_pending)
      header.cdm_barrier = DRM_ASAHI_BARRIER_NONE;

   /* The ray unit's state follows the compute command, in its size */
   bool ray_unit = cs->type == HK_CS_CDM && cs->uses_ray_unit;
   assert(!ray_unit || dev->ray_unit.table);
   if (ray_unit)
      header.size += sizeof(struct drm_asahi_cmd_compute_ray_query);

   /* and a render's G15 part, once for each stage that uses the unit,
    * the vertex stage's first (the shaders' lowering asked for the
    * kernel's DRM_ASAHI_FEATURE_RENDER_RAY_QUERY)
    */
   uint32_t ray_stages = 0;
   if (g15_render && cs->ray_unit_vs)
      ray_stages |= DRM_ASAHI_RENDER_RAY_QUERY_VERTEX;
   if (g15_render && cs->ray_unit_fs)
      ray_stages |= DRM_ASAHI_RENDER_RAY_QUERY_FRAGMENT;
   assert(!ray_stages ||
          (dev->ray_unit.table &&
           (dev->dev.params.features &
            DRM_ASAHI_FEATURE_RENDER_RAY_QUERY)));
   header.size += util_bitcount(ray_stages) *
                  sizeof(struct drm_asahi_cmd_compute_ray_query);

   util_dynarray_append(payload, header);

   if (cs->type == HK_CS_CDM) {
      perf_debug(
         cs->cmd,
         "%u: Submitting CDM with %u API calls, %u dispatches, %u flushes, %u merged",
         *nr_cdm, cs->stats.calls, cs->stats.cmds, cs->stats.flushes,
         cs->stats.merged);

      assert(cs->stats.cmds > 0 || cs->stats.flushes > 0 ||
             cs->timestamp.start.handle || cs->timestamp.end.handle);

      struct drm_asahi_cmd_compute cmd;
      asahi_fill_cdm_command(dev, queue, cs, &cmd);

      /* A wait for the render before it, across kinds, lasts until the
       * firmware's post-process, which the frames of a game with dozens
       * of switches spend most of their time in. A retired render's
       * attachments are as good as a later pass sees them; its end
       * timestamps and its vertex stage's stores are not there yet, nor its
       * fragment stage's at another address.
       */
      bool g15 = dev->dev.params.gpu_generation >= 15;
      bool owed_rd = false, owed_cdm = false;
      if (g15)
         hk_ts_owed(dev, queue, &cs->cr.ts_touch, &owed_rd, &owed_cdm);

      if (g15_barrier_retire(dev) && !cs->cr.wait_stores &&
          !queue->vertex_stores && !hk_owes_alias_stores(dev, queue) &&
          !owed_rd)
         cmd.flags |= DRM_ASAHI_COMPUTE_BARRIER_RETIRE;

      /* The queue's next compute command starts at the last one's
       * retire, before the firmware has written its end timestamps.
       */
      if (owed_cdm)
         cmd.flags |= DRM_ASAHI_COMPUTE_WAIT_STORES;

      /* Every compute command waits for the renders before it: past their
       * post-process without the retire flag, and past the compute
       * commands' with the stores flag. Its own end timestamp comes later.
       */
      if (!(cmd.flags & DRM_ASAHI_COMPUTE_BARRIER_RETIRE)) {
         hk_ts_owed_clear(queue, true);
         queue->shader_stores = false;
      }
      if (owed_cdm)
         hk_ts_owed_clear(queue, false);

      /* The start a compute command writes counts as its end does */
      if (g15 && cs->timestamp.start.handle)
         hk_ts_owed_add(dev, queue, cs->timestamp.start.addr, false);
      if (g15 && cs->timestamp.end.handle)
         hk_ts_owed_add(dev, queue, cs->timestamp.end.addr, false);

      if (ray_unit)
         cmd.flags |= DRM_ASAHI_COMPUTE_RAY_QUERY;

      queue->vertex_stores = false;
      if (!cs->post_gfx || cs->marker) {
         queue->compute_pending = true;
         queue->vertex_compute_pending |= !hk_clears_only(cs);
      }
      util_dynarray_append(payload, cmd);
      if (ray_unit) {
         struct drm_asahi_cmd_compute_ray_query rq =
            hk_ray_unit_state_for(dev, cs->ray_unit_stack);
         util_dynarray_append(payload, rq);
      }
      (*nr_cdm)++;
   } else {
      assert(cs->type == HK_CS_VDM);
      perf_debug(cs->cmd, "%u: Submitting VDM with %u API draws, %u draws",
                 *nr_vdm, cs->stats.calls, cs->stats.cmds);
      assert(cs->stats.cmds > 0 || cs->cr.process_empty_tiles ||
             cs->timestamp.end.handle);

      struct drm_asahi_cmd_render cmd;
      asahi_fill_vdm_command(dev, queue, cs, &cmd);

      if (g15_barrier_retire(dev))
         cmd.flags |= DRM_ASAHI_RENDER_BARRIER_RETIRE;

      cmd.flags |= ray_stages;

      queue->vertex_stores |= cs->cr.vertex_stores;
      queue->shader_stores |= cs->fs_stores || cs->cr.vertex_stores;
      queue->compute_pending = queue->vertex_compute_pending = false;
      if (dev->dev.params.gpu_generation >= 15 && cs->timestamp.end.handle)
         hk_ts_owed_add(dev, queue, cs->timestamp.end.addr, true);
      util_dynarray_append(payload, cmd);

      if (g15_render) {
         struct drm_asahi_cmd_render_g15 g;
         asahi_fill_vdm_command_g15(cs, &g);
         util_dynarray_append(payload, g);

         /* every stage takes the device's one state: the same table,
          * programs and SCS layout as compute
          */
         if (ray_stages & DRM_ASAHI_RENDER_RAY_QUERY_VERTEX) {
            struct drm_asahi_cmd_compute_ray_query rq =
               hk_ray_unit_state_for(dev, cs->ray_unit_vs_stack);
            util_dynarray_append(payload, rq);
         }
         if (ray_stages & DRM_ASAHI_RENDER_RAY_QUERY_FRAGMENT) {
            struct drm_asahi_cmd_compute_ray_query rq =
               hk_ray_unit_state_for(dev, cs->ray_unit_fs_stack);
            util_dynarray_append(payload, rq);
         }
      }

      (*nr_vdm)++;
   }
}

static void
hk_set_marked_eots(struct hk_cs *cs, const struct hk_chain_span *span)
{
   if (span->eot)
      cs->cr.eot.main.usc = span->eot;
   if (span->partial_eot)
      cs->cr.eot.partial.usc = span->partial_eot;
}

static unsigned
hk_marks_steps(const struct hk_cmd_buffer *cmd)
{
   return util_dynarray_num_elements(&cmd->marks_steps, struct hk_marks_step);
}

/* Whether a stream runs in this submission: any but the works its step did not
 * ask for. base: the steps before its command buffer's. */
static bool
hk_marks_keeps(const struct hk_marks_taken *taken, unsigned base,
               const struct hk_cs *cs)
{
   return !cs->marks_step ||
          taken->steps[base + cs->marks_step - 1] == cs->marks_work;
}

static VkResult
queue_submit(struct hk_device *dev, struct hk_queue *queue,
             struct vk_queue_submit *submit)
{
   hk_geometry_heap_trim(dev);

   /* The kernel's binds take effect in the ioctl and know no syncobj: the waits
    * are complete by now (vk_queue::host_binds) */
   if (vk_queue_submit_has_bind(submit)) {
      VkResult result = hk_queue_submit_bind_sparse_memory(dev, submit);
      if (result != VK_SUCCESS)
         return result;
   }

   /* What the images with marks ask for now, before anything is counted: a
    * failure after this loses the queue, as the state is ahead of the GPU */
   struct hk_marks_taken marks;
   if (!hk_marks_submit(dev, submit->command_buffers,
                        submit->command_buffer_count, &marks))
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   unsigned command_count = 0, marks_base = 0;

   /* Gather the number of individual commands to submit up front */
   for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmdbuf =
         (struct hk_cmd_buffer *)submit->command_buffers[i];

      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node)
         command_count += hk_marks_keeps(&marks, marks_base, cs);

      marks_base += hk_marks_steps(cmdbuf);
   }

   perf_debug_dev(&dev->dev,
                  "Submitting %u control streams (%u command buffers)",
                  command_count, submit->command_buffer_count);

   hk_queue_take_waits(dev, queue, submit);
   hk_queue_give_signals(queue, submit, command_count == 0);

   if (command_count == 0) {
      /* A command buffer with barriers alone has no stream, and the next render
       * waits for what it left all the same */
      for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
         hk_queue_head(queue, container_of(submit->command_buffers[i],
                                           struct hk_cmd_buffer, vk));
      }

      free(marks.steps);
      return queue_submit_empty(dev, queue, submit);
   }

   unsigned wait_count = 0;
   struct drm_asahi_sync *syncs =
      alloca((submit->wait_count + submit->signal_count + 2) *
             sizeof(struct drm_asahi_sync));

   /* The waits of the submissions with no command before this one */
   if (queue->drm.wait_value != queue->drm.wait_taken) {
      syncs[wait_count++] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
         .handle = queue->drm.wait_syncobj,
         .timeline_value = queue->drm.wait_value,
      };
      queue->drm.wait_taken = queue->drm.wait_value;
   }

   for (unsigned i = 0; i < submit->wait_count; ++i) {
      /* The kernel rejects the submission if we try to wait on the same
       * timeline semaphore at multiple points.
       *
       * TODO: Can we relax the UAPI?
       *
       * XXX: This is quadratic time.
       */
      bool skip = false;
      if (submit->waits[i].sync->flags & VK_SYNC_IS_TIMELINE) {
         uint64_t v1 = submit->waits[i].wait_value;
         for (unsigned j = 0; j < submit->wait_count; ++j) {
            uint64_t v2 = submit->waits[j].wait_value;
            if (i != j && submit->waits[i].sync == submit->waits[j].sync &&
                (v1 < v2 || (v1 == v2 && i < j))) {
               skip = true;
               break;
            }
         }

         if (skip)
            continue;
      }

      asahi_fill_sync(&syncs[wait_count++], submit->waits[i].sync,
                      submit->waits[i].wait_value);
   }

   for (unsigned i = 0; i < submit->signal_count; ++i) {
      asahi_fill_sync(&syncs[wait_count + i], submit->signals[i].sync,
                      submit->signals[i].signal_value);
   }

   /* Signal progress on the queue itself */
   syncs[wait_count + submit->signal_count] = (struct drm_asahi_sync){
      .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
      .handle = queue->drm.syncobj,
      .timeline_value = ++queue->drm.timeline_value,
   };

   /* Now setup the command structs */
   struct util_dynarray payload = UTIL_DYNARRAY_INIT;

   unsigned nr_vdm = 0, nr_cdm = 0;

   hk_queue_reclaim_held(dev, queue);

   struct hk_cs **all = malloc(sizeof(*all) * command_count);
   struct hk_chain_span *spans = malloc(sizeof(*spans) * command_count);
   uint8_t *heads = calloc(command_count, 1);
   if (!all || !spans || !heads) {
      free(marks.steps);
      free(all);
      free(spans);
      free(heads);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* Each stream's command buffer, for xrpm's joins across them, and the
    * marks' steps before it */
   unsigned *cbi = malloc(sizeof(*cbi) * 2 * command_count);
   if (!cbi) {
      free(marks.steps);
      free(all);
      free(spans);
      free(heads);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   unsigned *bases = cbi + command_count;

   /* G15: each command buffer's first render takes what the ones before it
    * left (hk_queue_head) */
   unsigned n = 0;
   marks_base = 0;
   for (unsigned i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmdbuf =
         (struct hk_cmd_buffer *)submit->command_buffers[i];
      uint8_t head = hk_queue_head(queue, cmdbuf);

      hk_va_alias_patch(dev, cmdbuf);

      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         if (!hk_marks_keeps(&marks, marks_base, cs))
            continue;

         if (cs->type == HK_CS_VDM && cs->cr.vertex_dep_head)
            heads[n] = head;
         cbi[n] = i;
         bases[n] = marks_base;
         all[n++] = cs;
      }

      marks_base += hk_marks_steps(cmdbuf);
   }
   assert(n == command_count);

   unsigned nr_spans =
      hk_plan_chains(dev, all, n, submit->command_buffers, cbi, spans);

   bool ok = hk_patch_chains(dev, queue, all, n, spans, nr_spans) &&
             hk_write_marked_eots(dev, queue, all, bases, &marks, spans,
                                  nr_spans);
   free(cbi);
   free(marks.steps);

   if (!ok) {
      free(all);
      free(spans);
      free(heads);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   for (unsigned s = 0; s < nr_spans; ++s) {
      struct hk_chain_span *span = &spans[s];

      if (span->first == span->last) {
         queue->head_carry = heads[span->first];

         if (span->eot || span->partial_eot) {
            struct hk_cs marked = *all[span->first];
            hk_set_marked_eots(&marked, span);
            hk_submit_cs(dev, queue, &payload, &marked, &nr_vdm, &nr_cdm);
         } else {
            hk_submit_cs(dev, queue, &payload, all[span->first], &nr_vdm,
                         &nr_cdm);
         }

         queue->head_carry = 0;
         continue;
      }

      /* The chain's render, then what ran between its streams; the render
       * takes what its streams' command buffers took */
      struct hk_cs merged;
      hk_merge_chain(all, span, &merged);
      hk_set_marked_eots(&merged, span);
      perf_debug_dev(&dev->dev, "Render chain: %u streams as one render%s%s",
                     merged.stats.merged + 1,
                     span->joins ? ", joining passes (rpmerge)" : "",
                     all[span->last]->subset
                        ? ", the last on some of the targets (rpsubset)"
                        : "");
      for (unsigned j = span->first; j <= span->last; ++j)
         queue->head_carry |= heads[j];
      hk_submit_cs(dev, queue, &payload, &merged, &nr_vdm, &nr_cdm);
      queue->head_carry = 0;

      for (unsigned j = span->first + 1; j < span->last; ++j) {
         if (all[j]->type == HK_CS_CDM)
            hk_submit_cs(dev, queue, &payload, all[j], &nr_vdm, &nr_cdm);
      }
   }

   free(all);
   free(spans);
   free(heads);
   hk_rp_merge_report(dev, false);

   /* Fewer commands than streams when render chains merged */
   command_count = nr_vdm + nr_cdm;

   if (dev->dev.debug & AGX_DBG_TRACE) {
      agxdecode_drm_cmdbuf(dev->dev.agxdecode, &dev->dev.params, &payload,
                           true);

      agxdecode_next_frame();
   }

   struct drm_asahi_submit submit_ioctl = {
      .flags = 0,
      .queue_id = queue->drm.id,
      .in_sync_count = wait_count,
      .out_sync_count = submit->signal_count + 1,
      .cmdbuf_size = payload.size,
      .syncs = (uint64_t)(uintptr_t)(syncs),
      .cmdbuf = (uint64_t)(uintptr_t)(payload.data),
   };

   VkResult result;
   if (command_count <= max_commands_per_submit(dev)) {
      result =
         queue_submit_single(dev, &submit_ioctl, queue->drm.virt_ring_idx);
   } else {
      result = queue_submit_looped(dev, &submit_ioctl, command_count,
                                   queue->drm.virt_ring_idx);
   }

   util_dynarray_fini(&payload);
   return result;
}

/* Loses the queue, and so the device, once the kernel has killed a job of it:
 * no wait tells (agx_command_queue_state).
 *
 * A job lost for another reason (a reset for another process's, or one that
 * is laid to none) goes to the log alone where the device shows its work, in a
 * swapchain or through memory it shares: a frame is wrong and the next is
 * right. A device that never did either computes, or draws to read back, and
 * would take what was never made for its results: it is lost too. A program's
 * uploads before its swapchain are such work, wrong until it ends.
 */
VkResult
hk_queue_check_status(struct hk_device *dev, struct hk_queue *queue)
{
   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   if (queue->host)
      return VK_SUCCESS;

   uint32_t state = agx_command_queue_state(&dev->dev, queue->drm.id);

   if (unlikely(state & DRM_ASAHI_QUEUE_LOST_OWN)) {
      /* A release build's vk_log reaches debug messengers alone */
      if (!p_atomic_xchg(&queue->lost_own_logged, 1))
         mesa_loge("hk: the GPU faulted or hung: the device is lost");

      return vk_queue_set_lost(&queue->vk, "The GPU faulted or hung");
   }

   if (likely(!(state & DRM_ASAHI_QUEUE_LOST_OTHER)))
      return VK_SUCCESS;

   /* The work that keeps marks right may be among what was lost */
   p_atomic_set(&dev->marks.lost, true);

   bool shows = p_atomic_read(&dev->shows);

   if (!p_atomic_xchg(&queue->lost_other_logged, 1)) {
      p_atomic_set(&dev->lost_other_ns, os_time_get_nano());

      if (shows)
         mesa_logw("hk: the GPU was reset: work was lost");
      else
         mesa_loge("hk: the GPU was reset and work was lost: the device, which "
                   "shows none of it, is lost");
   }

   return shows ? VK_SUCCESS
                : vk_queue_set_lost(&queue->vk, "The GPU was reset");
}

/* A program may poll and never wait. One that shows its work learns of a loss
 * from its next submission, and pays nothing here. */
VKAPI_ATTR VkResult VKAPI_CALL
hk_GetFenceStatus(VkDevice device, VkFence fence)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult result = vk_common_GetFenceStatus(device, fence);

   if (result == VK_SUCCESS && !p_atomic_read(&dev->shows))
      result = vk_device_check_status(&dev->vk);

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore,
                            uint64_t *pValue)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult result =
      vk_common_GetSemaphoreCounterValue(device, semaphore, pValue);

   if (result == VK_SUCCESS && !p_atomic_read(&dev->shows))
      result = vk_device_check_status(&dev->vk);

   return result;
}

static VkResult
hk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
   struct hk_device *dev = hk_queue_device(queue);

   /* Before the kernel has the job, as the runtime signals on the host what a
    * failed submission owes
    */
   VkResult result = hk_queue_check_status(dev, queue);
   if (result != VK_SUCCESS)
      return result;

   result = queue_submit(dev, queue, submit);
   if (result != VK_SUCCESS)
      result = vk_queue_set_lost(&queue->vk, "Submit failed");

   hk_clear_fast_report(dev, false);

   /* A failed submission may have taken a timeline point it never armed */
   if (result == VK_SUCCESS && (dev->dev.debug & AGX_DBG_SYNC)) {
      /* Wait for completion */
      int err = drmSyncobjTimelineWait(
         dev->dev.fd, &queue->drm.syncobj, &queue->drm.timeline_value, 1,
         INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL);

      if (err) {
         result = vk_queue_set_lost(&queue->vk, "Wait failed");
      } else {
         VkResult res = dev->vk.check_status(&dev->vk);
         if (result == VK_SUCCESS)
            result = res;
      }
   }

   return result;
}

static enum drm_asahi_priority
translate_priority(VkQueueGlobalPriorityKHR prio)
{
   switch (prio) {
   case VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR:
      return DRM_ASAHI_PRIORITY_REALTIME;

   case VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR:
      return DRM_ASAHI_PRIORITY_HIGH;

   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR:
      return DRM_ASAHI_PRIORITY_MEDIUM;

   case VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR:
      return DRM_ASAHI_PRIORITY_LOW;

   default:
      UNREACHABLE("Invalid VkQueueGlobalPriorityKHR");
   }
}

/* The sparse family's queue: the binds and their signals. The runtime has
 * waited for the batch's semaphores (vk_queue::host_submits)
 */
static VkResult
hk_sparse_queue_submit(struct vk_queue *vk_queue,
                       struct vk_queue_submit *submit)
{
   struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
   struct hk_device *dev = hk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   assert(submit->command_buffer_count == 0);

   if (hk_queue_submit_bind_sparse_memory(dev, submit) != VK_SUCCESS)
      return vk_queue_set_lost(&queue->vk, "sparse: a bind failed");

   if (vk_sync_signal_many(&dev->vk, submit->signal_count, submit->signals) !=
       VK_SUCCESS)
      return vk_queue_set_lost(&queue->vk, "sparse: a signal failed");

   return VK_SUCCESS;
}

VkResult
hk_queue_init(struct hk_device *dev, const VkDeviceQueueCreateInfo *pCreateInfo,
              uint32_t index_in_family)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   VkResult result;

   assert(pCreateInfo->queueFamilyIndex < pdev->queue_family_count);

   struct hk_queue *queue = vk_zalloc(&dev->vk.alloc, sizeof(struct hk_queue),
                                      8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   /* A decode queue runs on the CPU and the AVD, a sparse queue on the CPU: no
    * GPU command queue */
   const VkQueueFlags flags =
      pdev->queue_families[pCreateInfo->queueFamilyIndex].queue_flags;
   if (!(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
      result =
         vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
      if (result != VK_SUCCESS) {
         vk_free(&dev->vk.alloc, queue);
         return result;
      }

      queue->host = true;
      if (flags & VK_QUEUE_SPARSE_BINDING_BIT) {
         queue->vk.driver_submit = hk_sparse_queue_submit;
         queue->vk.host_submits = true;
         return VK_SUCCESS;
      }

      queue->vk.driver_submit = hk_video_queue_submit;

      /* A decode waits for the AVD on the CPU */
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS) {
         vk_queue_finish(&queue->vk);
         vk_free(&dev->vk.alloc, queue);
      }
      return result;
   }

   /* HIGH and REALTIME need CAP_SYS_NICE or the DRM master: the kernel says
    * EACCES otherwise.
    */
   enum drm_asahi_priority drm_priority = translate_priority(priority);
   int ret =
      agx_create_command_queue(&dev->dev, drm_priority, &queue->drm.id);
   if (ret) {
      vk_free(&dev->vk.alloc, queue);
      if (ret == -EACCES)
         return VK_ERROR_NOT_PERMITTED_KHR;

      return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                       "DRM_IOCTL_ASAHI_QUEUE_CREATE failed: %s",
                       strerror(-ret));
   }

   result = vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS) {
      agx_destroy_command_queue(&dev->dev, queue->drm.id);
      vk_free(&dev->vk.alloc, queue);
      return result;
   }

   queue->vk.driver_submit = hk_queue_submit;
   queue->vk.host_binds = true;
   queue->drm.virt_ring_idx = drm_priority + 1;

   queue->own_scratch =
      !(pdev->queue_families[pCreateInfo->queueFamilyIndex].queue_flags &
        VK_QUEUE_GRAPHICS_BIT);
   agx_scratch_init(&dev->dev, &queue->scratch_cs);

   /* hk_queue_finish frees the queue: a syncobj not made is 0, which
    * drmSyncobjDestroy refuses */
   if (drmSyncobjCreate(dev->dev.fd, 0, &queue->drm.syncobj) ||
       drmSyncobjCreate(dev->dev.fd, 0, &queue->drm.wait_syncobj)) {
      VkResult result = vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                                  "DRM_IOCTL_SYNCOBJ_CREATE failed: %m");
      hk_queue_finish(dev, queue);
      return result;
   }

   uint64_t initial_value = 1;
   if (drmSyncobjTimelineSignal(dev->dev.fd, &queue->drm.syncobj,
                                &initial_value, 1)) {
      hk_queue_finish(dev, queue);
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_TIMELINE_SYNCOBJ_SIGNAL failed: %m");
   }

   /* The first submission's point past the signalled one: at point 1 it read
    * as done from the start, so what it held went back to the BO cache at the
    * next submission while it ran
    */
   queue->drm.timeline_value = initial_value;

   return VK_SUCCESS;
}

void
hk_queue_finish(struct hk_device *dev, struct hk_queue *queue)
{
   /* The application may be idle by a signal of the last submission while the
    * thread still asks the kernel for the queue's state
    */
   if (queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED)
      vk_queue_stop_submit_thread(&queue->vk);

   if (!queue->host) {
      drmSyncobjDestroy(dev->dev.fd, queue->drm.syncobj);
      drmSyncobjDestroy(dev->dev.fd, queue->drm.wait_syncobj);
      agx_destroy_command_queue(&dev->dev, queue->drm.id);
      hk_queue_free_held(dev, queue);
      agx_scratch_fini(&queue->scratch_cs);
   }
   vk_queue_finish(&queue->vk);
   vk_free(&dev->vk.alloc, queue);
}
