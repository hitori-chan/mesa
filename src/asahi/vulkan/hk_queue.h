/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "vk_queue.h"

struct hk_device;

struct hk_queue {
   struct vk_queue vk;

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
   } drm;

   /* G15: the queue's last render stored from its vertex stage, and no compute
    * command has waited for those stores yet */
   bool vertex_stores;

   /* G15, FRAGOVERLAP: a dependency through images or of execution only came
    * before a render that ran its vertex stage under the earlier renders'
    * fragment stages, and no render has waited since (asahi_fill_vdm_command)
    */
   bool vertex_dep_pending;

   /* G15: what the command buffers submitted before leave for the next
    * render, which is a command buffer's first: a dependency (tail_dep), one
    * through images or of execution only (tail_soft), and the stages that the
    * writes they made available reach since a render last waited (avail);
    * what the command buffer being submitted makes of them for its first
    * render (head_dep, head_soft) and whether that render waited (head_waited)
    */
   bool tail_dep, tail_soft, head_dep, head_soft, head_waited;
   bool tr_head_chained; /* [tr] HK_TR_VDEP */
   VkPipelineStageFlags2 avail;

   /* G15: compute work no later render has waited for, a report behind a
    * render not counted */
   bool compute_pending;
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
