/*
 * SPDX-License-Identifier: GPL-2.0-only
 */
#include "hk_sync.h"

#include "util/macros.h"
#include "util/u_atomic.h"

static const struct vk_sync_type *
base_type(const struct vk_sync *sync)
{
   return &container_of(sync->type, const struct hk_sync_type, vk)->base;
}

static struct hk_sync *
to_hk_sync(struct vk_sync *sync)
{
   return container_of(sync, struct hk_sync, drm.base);
}

/* A payload from elsewhere, or none. A timeline keeps its points: another's
 * beside a queue's are nobody's alone. */
static void
hk_sync_foreign(struct vk_sync *sync)
{
   p_atomic_set(&to_hk_sync(sync)->signaller, sync->flags & VK_SYNC_IS_TIMELINE
                                                 ? HK_SYNC_MANY
                                                 : HK_SYNC_UNKNOWN);
}

static VkResult
hk_sync_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   hk_sync_foreign(sync);
   return base_type(sync)->signal(device, sync, value);
}

static VkResult
hk_sync_signal_many(struct vk_device *device, uint32_t signal_count,
                    const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; ++i)
      hk_sync_foreign(signals[i].sync);

   return base_type(signals[0].sync)->signal_many(device, signal_count, signals);
}

static VkResult
hk_sync_reset(struct vk_device *device, struct vk_sync *sync)
{
   hk_sync_foreign(sync);
   return base_type(sync)->reset(device, sync);
}

static VkResult
hk_sync_reset_many(struct vk_device *device, uint32_t sync_count,
                   struct vk_sync *const *syncs)
{
   for (uint32_t i = 0; i < sync_count; ++i)
      hk_sync_foreign(syncs[i]);

   return base_type(syncs[0])->reset_many(device, sync_count, syncs);
}

static VkResult
hk_sync_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *src)
{
   uint32_t signaller = p_atomic_read(&to_hk_sync(src)->signaller);

   VkResult result = base_type(dst)->move(device, dst, src);
   hk_sync_foreign(src);
   p_atomic_set(&to_hk_sync(dst)->signaller,
                result == VK_SUCCESS ? signaller : HK_SYNC_UNKNOWN);
   return result;
}

static VkResult
hk_sync_import_opaque_fd(struct vk_device *device, struct vk_sync *sync, int fd)
{
   hk_sync_foreign(sync);
   return base_type(sync)->import_opaque_fd(device, sync, fd);
}

static VkResult
hk_sync_import_syncobj(struct vk_device *device, struct vk_sync *sync, int fd)
{
   hk_sync_foreign(sync);
   return base_type(sync)->import_syncobj(device, sync, fd);
}

static VkResult
hk_sync_import_sync_file(struct vk_device *device, struct vk_sync *sync,
                         int sync_file)
{
   hk_sync_foreign(sync);
   return base_type(sync)->import_sync_file(device, sync, sync_file);
}

void
hk_sync_type_init(struct hk_sync_type *type, struct vk_sync_type base)
{
   type->base = base;
   type->vk = base;

   if (!base.features)
      return;

   /* A sync is allocated by this size and zeroed: HK_SYNC_UNKNOWN */
   assert(base.size == sizeof(struct vk_drm_syncobj));
   type->vk.size = sizeof(struct hk_sync);

   /* finish stays: it tells a syncobj (vk_sync_type_is_drm_syncobj) */
   type->vk.signal = hk_sync_signal;
   type->vk.signal_many = hk_sync_signal_many;
   type->vk.reset = hk_sync_reset;
   type->vk.reset_many = hk_sync_reset_many;
   type->vk.move = hk_sync_move;
   type->vk.import_opaque_fd = hk_sync_import_opaque_fd;
   type->vk.import_syncobj = hk_sync_import_syncobj;
   type->vk.import_sync_file = hk_sync_import_sync_file;
}

void
hk_sync_signalled(struct vk_sync *sync, uint32_t signaller)
{
   assert(sync->type->signal == hk_sync_signal);
   uint32_t *by = &to_hk_sync(sync)->signaller;

   /* A binary semaphore has the last signal's payload alone */
   if (!(sync->flags & VK_SYNC_IS_TIMELINE)) {
      p_atomic_set(by, signaller);
      return;
   }

   uint32_t before = p_atomic_cmpxchg(by, HK_SYNC_UNKNOWN, signaller);
   if (before != HK_SYNC_UNKNOWN && before != signaller)
      p_atomic_set(by, HK_SYNC_MANY);
}

/* Whose the payload is: HK_SYNC_UNKNOWN or HK_SYNC_MANY where it may be
 * anyone's. Another device or process may signal one that was shared. */
static uint32_t
hk_sync_by(const struct vk_sync *sync)
{
   if (sync->type->signal != hk_sync_signal ||
       (sync->flags & VK_SYNC_IS_SHARED))
      return HK_SYNC_UNKNOWN;

   return p_atomic_read(
      &container_of(sync, const struct hk_sync, drm.base)->signaller);
}

bool
hk_sync_is_of(const struct vk_sync *sync, uint32_t id)
{
   return hk_sync_by(sync) == id;
}

bool
hk_sync_may_be_own(const struct vk_sync *sync, uint32_t id)
{
   uint32_t by = hk_sync_by(sync);

   return by == HK_SYNC_UNKNOWN || by == HK_SYNC_MANY || by == id;
}
