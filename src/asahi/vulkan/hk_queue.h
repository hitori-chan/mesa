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
 * submitted before it: a dependency, one through images or of execution
 * only, or a barrier that may order a marker's write before it, before its
 * vertex stage or its fragment stage alone (hk_queue_head) */
#define HK_HEAD_DEP    (1 << 0)
#define HK_HEAD_SOFT   (1 << 1)
#define HK_HEAD_MARKER (1 << 2)
#define HK_HEAD_MARKER_FS (1 << 3)

struct hk_queue {
   struct vk_queue vk;

   /* The video decode queue: no GPU queue, its work run by its submit
    * thread on the CPU (hk_video.c) */
   bool video;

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

   /* G15: a dependency through images or of execution only came
    * before a render that ran its vertex stage under the earlier renders'
    * fragment stages, and no render has waited since (asahi_fill_vdm_command)
    */
   bool vertex_dep_pending;

   /* G15: what the command buffers submitted before leave for the next one's
    * first render: a dependency (tail_dep), one through images or of
    * execution only (tail_soft), and the stages that the writes they made
    * available reach since a render last waited (avail); the next render's
    * share of it (head_carry, HK_HEAD_*), set while it is submitted
    * (hk_queue_head); a barrier that may order a marker's write before it
    * (tail_marker, HK_MDEP_*) */
   bool tail_dep, tail_soft;
   uint8_t tail_marker;
   VkPipelineStageFlags2 avail;
   uint8_t head_carry;

   /* G15: compute work no later render has waited for, a report behind a
    * render and a buffer marker's write not counted; streams of markers'
    * writes no render's vertex stage (marker_pending) or fragment stage
    * (marker_pending_fs) has waited for, which a render waits for only behind
    * a barrier that may order them before it (marker_dep) */
   bool compute_pending, marker_pending, marker_pending_fs;

   /* The BOs the submissions in flight hold (struct hk_held_bo, hk_queue.c) */
   struct util_dynarray held_bos;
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

void hk_queue_free_held(struct hk_device *dev, struct hk_queue *queue);
