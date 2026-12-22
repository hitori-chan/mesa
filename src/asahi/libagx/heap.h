/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

/* Most vertices, or patch control points, of a draw whose vertex stages run as
 * compute: every grid, count and size of one then fits its 32-bit field. No
 * heap holds the outputs of so many.
 */
#define LIBAGX_MAX_UNROLLED (1u << 28)

#ifdef __OPENCL_VERSION__
#include "poly/geometry.h"

/* Whether the heap holds size_B more, alignment included. One filled to its
 * last byte aborts in poly_heap_alloc_offs.
 */
static inline bool
libagx_heap_fits(global struct poly_heap *heap, uint64_t size_B)
{
   return heap->bottom < heap->size && size_B < heap->size - heap->bottom;
}

/* Allocate from the heap, or return 0 if it would overflow: the draw is then
 * dropped instead of faulting.
 */
static inline uint64_t
libagx_heap_alloc(global struct poly_heap *heap, uint64_t size_B)
{
   if (size_B == 0 || !libagx_heap_fits(heap, size_B + 16))
      return 0;

   return (uintptr_t)poly_heap_alloc(heap, size_B, 16);
}
#endif
