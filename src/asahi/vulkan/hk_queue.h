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

/* G15: one stage pair of a recorded dependency (a pipeline barrier's or an
 * event wait's), its stages expanded (hk_cmd_buffer_dependency). The pairs of
 * one call share its number: they apply together, not chained to each other.
 */
struct hk_dep {
   VkPipelineStageFlags2 src, dst;
   uint32_t call;
};

/* The two kinds of control streams, as their waits name each other's work */
enum hk_xk_kind {
   HK_XK_RENDER,
   HK_XK_COMPUTE,
};

/*
 * G15: what a control stream must wait for of the other kind's work before
 * it, in submission order (hk_xk_stream). A kind's commands run in order on
 * their channels; one that waits does so for the other kind's last command,
 * and so for all of its work before. Indexed by the kind waited for.
 */
struct hk_xk {
   /* The stages that dependencies put after the kind's work, until a stream
    * of the other kind waits for it */
   VkPipelineStageFlags2 need[2];

   /* The stages the kind's work since a stream of the other kind last waited
    * for it runs in (its streams' xk_dst): none, none pending */
   VkPipelineStageFlags2 src[2];

   /* Of which query work (HK_XK_QUERY) or work hk orders before the other
    * kind's next stream (HK_XK_ORDER) */
   bool query[2], order[2];
};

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

   /* G15: a dependency through images or of execution only came
    * before a render that ran its vertex stage under the earlier renders'
    * fragment stages, and no render has waited since (asahi_fill_vdm_command)
    */
   bool vertex_dep_pending;

   /* G15: compute work no later render has waited for, a report behind a
    * render not counted */
   bool compute_pending;

   /* G15: what the next control stream waits for (hk_xk_stream) */
   struct hk_xk xk;

   /* [tr] a render since the last compute stream (the pass log's xw=) */
   bool tr_render_since;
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
