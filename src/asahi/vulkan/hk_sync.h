/*
 * SPDX-License-Identifier: GPL-2.0-only
 */
#pragma once

#include "vk_drm_syncobj.h"
#include "vk_sync.h"

/* A syncobj that knows whose work its payload stands for: the vertex stage of
 * a submission's first render waits for what a semaphore of its own queue
 * orders only if told to (hk_queue_take_waits), while the kernel has it wait
 * for another queue's job whatever it reads.
 *
 * signaller: the ID of the one queue that signalled it (hk_queue_sync_id).
 * HK_SYNC_UNKNOWN, as created, for a payload that came from elsewhere, and
 * HK_SYNC_MANY for a timeline that a second queue or the host has signalled,
 * for good: no point of it tells whose it is. Both count as any queue's own.
 */
struct hk_sync {
   struct vk_drm_syncobj drm;
   uint32_t signaller;
};

#define HK_SYNC_UNKNOWN 0u
#define HK_SYNC_MANY    UINT32_MAX

/* The runtime's syncobj type and ours, which calls it */
struct hk_sync_type {
   struct vk_sync_type vk;
   struct vk_sync_type base;
};

void hk_sync_type_init(struct hk_sync_type *type, struct vk_sync_type base);

/* Before a queue's submission signals it: by whom, or HK_SYNC_MANY */
void hk_sync_signalled(struct vk_sync *sync, uint32_t signaller);

/* Whether its payload is the work of the queue id alone, for certain */
bool hk_sync_is_of(const struct vk_sync *sync, uint32_t id);

/* Whether its payload may stand for the work of the queue id */
bool hk_sync_may_be_own(const struct vk_sync *sync, uint32_t id);
