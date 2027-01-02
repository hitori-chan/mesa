/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "agx_scratch.h"
#include "vk_queue.h"
#include "util/u_dynarray.h"

struct hk_device;

/* G15: what a command buffer's first render takes from the command buffers
 * submitted before it: a dependency, or one through images or of execution
 * only (hk_queue_head) */
#define HK_HEAD_DEP  (1 << 0)
#define HK_HEAD_SOFT (1 << 1)

struct hk_queue {
   struct vk_queue vk;

   /* No GPU queue, its work done on the CPU: the video decode queue's, by its
    * submit thread (hk_video.c), and the binds of the sparse family's */
   bool host;

   struct {
      /* Asahi kernel queue ID */
      uint32_t id;

      /* Timeline syncobj backing the queue */
      uint32_t syncobj;

      /* Ring-idx used with virtgpu, equal to priority + 1 */
      uint32_t virt_ring_idx;

      /* Current maximum timeline value for the queue's syncobj. If the
       * syncobj's value equals timeline_value, then all work is complete.
       */
      uint64_t timeline_value;

      /* The waits of submissions with no command (queue_submit_empty), which
       * hold back the commands submitted after them: a timeline syncobj
       * whose point wait_value follows them all, and the point the queue's
       * commands last waited for */
      uint32_t wait_syncobj;
      uint64_t wait_value, wait_taken;
   } drm;

   /* A compute-family queue's compute scratch, its own (hk_queue_scratch_cs);
    * the graphics queue takes the device's */
   bool own_scratch;
   struct agx_scratch scratch_cs;

   /* G15: the queue's last render stored from its vertex stage, and no compute
    * command has waited for those stores yet */
   bool vertex_stores;

   /* G15: a shader of the queue's renders stored, and no command has waited for
    * the stores to reach memory yet (hk_owes_alias_stores) */
   bool shader_stores;

   /* G15: the timestamps the firmware may still owe (struct hk_owed_ts,
    * hk_queue.c), a render pass's end, a compute command's start and end, since
    * the last compute command that waited for them: a reset or copy of one of
    * those queries waits. Each has its submission's timeline point: one the
    * queue has reached owes nothing. Past ts_prune of them the done ones go. */
   struct util_dynarray ts_owed;
   uint32_t ts_prune;

   /* G15: a dependency through images or of execution only came
    * before a render that ran its vertex stage under the earlier renders'
    * fragment stages, and no render has waited since (asahi_fill_vdm_command)
    */
   bool vertex_dep_pending;

   /* G15: since a render last waited, a shader of the queue's renders stored or
    * one of their attachments was linear: what a memory dependency on render
    * work can carry to a vertex stage that accesses no image
    * (asahi_fill_vdm_command) */
   bool dep_stores;

   /* G15: what the command buffers submitted before leave for the next one's
    * first render: a dependency (tail_dep), one through images or of
    * execution only (tail_soft), and the stages that the writes they made
    * available reach since a render last waited (avail); the next render's
    * share of it (head_carry, HK_HEAD_*), set while it is submitted
    * (hk_queue_head) */
   bool tail_dep, tail_soft;
   VkPipelineStageFlags2 avail;
   uint8_t head_carry;

   /* Since the last submission with a command, one without waited for what may
    * be another queue's work: the queue's timeline, which the next one without
    * hands on to its semaphores, stands for that too (hk_queue_give_signals) */
   bool hands_on;

   /* G15: compute work no later render has waited for, a report behind a
    * render not counted */
   bool compute_pending;

   /* G15: some of it is no fast clear of an empty pass, so the next render's
    * vertex stage waits for it (hk_clears_only) */
   bool vertex_compute_pending;

   /* The BOs the submissions in flight hold (struct hk_held_bo, hk_queue.c) */
   struct util_dynarray held_bos;

   /* The log has the queue's own loss, and the jobs lost to another queue's
    * (hk_queue_check_status) */
   uint32_t lost_own_logged, lost_other_logged;
};

static inline struct hk_device *
hk_queue_device(struct hk_queue *queue)
{
   return (struct hk_device *)queue->vk.base.device;
}

VkResult hk_queue_init(struct hk_device *dev,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family);

void hk_queue_finish(struct hk_device *dev, struct hk_queue *queue);

VkResult hk_queue_check_status(struct hk_device *dev, struct hk_queue *queue);

void hk_queue_free_held(struct hk_device *dev, struct hk_queue *queue);
