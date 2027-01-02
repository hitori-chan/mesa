/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * The memory that the GPU allocates from for indirect geometry, tessellation
 * and mesh draws (struct poly_heap): what a render's draws take is free again
 * when the next one starts.
 *
 * It grows. The GPU leaves out a draw the heap has no room for, and notes what
 * would have held it (poly_heap_refuse). The next command buffer recorded finds
 * that and gets a heap of the next power of two, so a program that needs one
 * pays for it, no other, and nothing waits.
 *
 * It shrinks. Each render notes what the one before it took, under the window
 * it was recorded in. Two windows (30 s each at first) that took half of a
 * grown heap at most let go of it, and the next command buffer that needs one
 * gets the size they took. The windows double when it then has to grow again,
 * as that leaves out a draw each time.
 *
 * A command buffer holds a reference on the heap whose address it recorded
 * until it is reset or freed, which an application may do only once no
 * submission of it is pending (VUID-vkResetCommandBuffer-commandBuffer-00045
 * and its like), so a heap let go of outlives all that read it.
 */

#include "hk_geometry_heap.h"

#include <inttypes.h>
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "agx_bo.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

/* The largest: what a direct mesh draw's records may take on the CPU
 * (HK_MESH_RECORDS_MAX_B), or on a small machine a share of the memory */
#define HK_HEAP_MAX_B (1ull << 30)

#define HK_HEAP_WINDOW_NS (30ull * 1000 * 1000 * 1000)

static struct hk_heap_tail *
heap_tail(const struct hk_geometry_heap *heap)
{
   return agx_bo_map(heap->bo) + heap->size_B;
}

static uint64_t
heap_base_B(struct hk_device *dev)
{
   struct hk_instance *instance =
      hk_physical_device_instance(hk_device_physical(dev));

   return (uint64_t)instance->drirc.misc.geometry_heap_size_mb << 20;
}

static struct hk_geometry_heap *
heap_create(struct hk_device *dev, uint64_t size_B)
{
   struct hk_geometry_heap *heap = calloc(1, sizeof(*heap));
   if (!heap)
      return NULL;

   heap->bo =
      agx_bo_create(&dev->dev, size_B, 0, AGX_BO_NOT_CACHED, "Geometry heap");
   if (!heap->bo || !agx_bo_map(heap->bo)) {
      if (heap->bo)
         agx_bo_unreference(&dev->dev, heap->bo);

      free(heap);
      return NULL;
   }

   heap->refcnt = 1;
   heap->size_B = heap->bo->size - sizeof(struct hk_heap_tail);

   *heap_tail(heap) = (struct hk_heap_tail){
      .heap.base = heap->bo->va->addr,
      .heap.size = heap->size_B,
   };

   /* The application's, in VK_EXT_memory_budget too */
   p_atomic_add(&hk_device_physical(dev)->mem_heaps[0].used,
                (int64_t)heap->bo->size);
   return heap;
}

void
hk_geometry_heap_unref(struct hk_device *dev, struct hk_geometry_heap *heap)
{
   if (!heap || !p_atomic_dec_zero(&heap->refcnt))
      return;

   p_atomic_add(&hk_device_physical(dev)->mem_heaps[0].used,
                -(int64_t)heap->bo->size);
   agx_bo_unreference(&dev->dev, heap->bo);
   free(heap);
}

/* The bytes that would have held the draws left out, 0 without any */
static uint64_t
heap_wanted_B(const struct hk_geometry_heap *heap)
{
   return (uint64_t)p_atomic_read(&heap_tail(heap)->heap.wanted) *
          POLY_HEAP_UNIT_B;
}

static void
heap_tell(const struct hk_geometry_heap *heap, const char *what)
{
   mesa_logw("hk: draws that needed %" PRIu64 " MiB of the %" PRIu64
             " MiB geometry heap were left out%s",
             DIV_ROUND_UP(heap_wanted_B(heap), 1 << 20),
             (uint64_t)heap->bo->size >> 20, what);
}

/* The heap that command buffers take from now on, NULL for none yet */
static void
heap_set(struct hk_device *dev, struct hk_geometry_heap *heap)
{
   hk_geometry_heap_unref(dev, dev->heap.current);
   dev->heap.current = heap;
   p_atomic_set(&dev->heap.window, 0);

   /* Before G15 no window is noted (hk_heap): what grew stays */
   bool trims = heap && heap->bo->size > heap_base_B(dev) &&
                dev->dev.params.gpu_generation >= 15;

   p_atomic_set(&dev->heap.window_end_ns,
                trims ? os_time_get_nano() + dev->heap.window_ns : 0);
}

static void
heap_grow(struct hk_device *dev)
{
   struct hk_geometry_heap *old = dev->heap.current;
   uint64_t memory_B = hk_device_physical(dev)->mem_heaps[0].size;
   uint64_t max_B = MIN2(HK_HEAP_MAX_B, 1ull << util_logbase2_64(memory_B / 8));
   uint64_t need_B = heap_wanted_B(old) + sizeof(struct hk_heap_tail);
   uint64_t size_B =
      MIN2(util_next_power_of_two64(MAX2(need_B, old->bo->size + 1)), max_B);

   if (size_B <= old->bo->size) {
      heap_tell(old, ": it is as large as it gets");
      old->largest = old->told = true;
      return;
   }

   struct hk_geometry_heap *heap = heap_create(dev, size_B);
   if (!heap) {
      if (!old->told)
         heap_tell(old, ": there is no memory for more");

      old->told = true;
      old->retry_ns = os_time_get_nano() + dev->heap.window_ns;
      return;
   }

   heap_tell(old, ": it grows");

   if (dev->heap.shrunk) {
      dev->heap.window_ns *= 2;
      dev->heap.shrunk = false;
   }

   heap_set(dev, heap);
}

/* A reference on the heap, for a command buffer; NULL without memory */
struct hk_geometry_heap *
hk_geometry_heap_take(struct hk_device *dev)
{
   simple_mtx_lock(&dev->heap.lock);

   struct hk_geometry_heap *heap = dev->heap.current;

   if (!heap) {
      uint64_t base_B = heap_base_B(dev);

      if (dev->heap.shrunk_B > base_B)
         heap = heap_create(dev, dev->heap.shrunk_B);

      heap_set(dev, heap ? heap : heap_create(dev, base_B));
   } else if (unlikely(heap_wanted_B(heap)) && !heap->largest &&
              (!heap->retry_ns || os_time_get_nano() >= heap->retry_ns)) {
      heap_grow(dev);
   }

   heap = dev->heap.current;
   if (heap)
      p_atomic_inc(&heap->refcnt);

   simple_mtx_unlock(&dev->heap.lock);
   return heap;
}

/* The end of a window of a grown heap (hk_geometry_heap_trim) */
void
hk_geometry_heap_end_window(struct hk_device *dev)
{
   if (os_time_get_nano() < p_atomic_read(&dev->heap.window_end_ns))
      return;

   simple_mtx_lock(&dev->heap.lock);

   struct hk_geometry_heap *heap = dev->heap.current;
   int64_t end_ns = dev->heap.window_end_ns;

   if (end_ns && os_time_get_nano() >= end_ns) {
      struct hk_heap_tail *tail = heap_tail(heap);
      uint64_t peak_B = (uint64_t)MAX2(p_atomic_read(&tail->peak[0]),
                                       p_atomic_read(&tail->peak[1])) *
                        POLY_HEAP_UNIT_B;

      /* A quarter more than it took */
      uint64_t size_B =
         peak_B ? util_next_power_of_two64(peak_B + peak_B / 4 + sizeof(*tail))
                : 0;

      uint32_t window = dev->heap.window + 1;

      if (window >= 2 && size_B <= heap->bo->size / 2) {
         dev->heap.shrunk = true;
         dev->heap.shrunk_B = size_B;
         heap_set(dev, NULL);
      } else {
         p_atomic_set(&tail->peak[window & 1], 0);
         p_atomic_set(&dev->heap.window, window);
         p_atomic_set(&dev->heap.window_end_ns,
                      os_time_get_nano() + dev->heap.window_ns);
      }
   }

   simple_mtx_unlock(&dev->heap.lock);
}

void
hk_geometry_heap_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->heap.lock, mtx_plain);
   simple_mtx_init(&dev->heap.turn_lock, mtx_plain);
   dev->heap.window_ns = HK_HEAP_WINDOW_NS;
}

void
hk_geometry_heap_finish(struct hk_device *dev)
{
   struct hk_geometry_heap *heap = dev->heap.current;

   /* A program that recorded once has not heard of it */
   if (heap && !heap->told && heap_wanted_B(heap))
      heap_tell(heap, "");

   hk_geometry_heap_unref(dev, heap);
   simple_mtx_destroy(&dev->heap.lock);
   simple_mtx_destroy(&dev->heap.turn_lock);
}
