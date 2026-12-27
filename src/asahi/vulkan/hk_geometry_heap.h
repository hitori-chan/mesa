/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "poly/geometry.h"

struct agx_bo;
struct hk_device;

/* What follows the memory the GPU allocates from, at the end of the BO: a
 * command buffer that recorded the one's address has the other's */
struct hk_heap_tail {
   /* The GPU's to write but for its making */
   struct poly_heap heap;

   /* The most that a render took or was refused, in POLY_HEAP_UNIT_B, for the
    * two last windows (libagx_heap_reset) */
   uint32_t peak[2];
} __attribute__((aligned(64)));

struct hk_geometry_heap {
   struct agx_bo *bo;

   /* What the GPU allocates from; its tail follows */
   uint32_t size_B;
   uint32_t refcnt;

   /* No larger one is made */
   bool largest;

   /* The log has it that draws are left out for good or for lack of memory,
    * after which a larger one is tried again from retry_ns on */
   bool told;
   int64_t retry_ns;
};

void hk_geometry_heap_init(struct hk_device *dev);
void hk_geometry_heap_finish(struct hk_device *dev);
struct hk_geometry_heap *hk_geometry_heap_take(struct hk_device *dev);
void hk_geometry_heap_unref(struct hk_device *dev,
                            struct hk_geometry_heap *heap);
void hk_geometry_heap_end_window(struct hk_device *dev);
