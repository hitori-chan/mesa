/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "util/format/u_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

/* agx_helpers.h and libagx_dgc.h are C: what test-ranges.cpp asks of them */

struct range_draw {
   uint64_t buffer, range_B;
   uint32_t first, count;
   unsigned index_size_B;
   bool indirect;
};

/* The last byte offset an index list's words bound, from the word holding the
 * first index (G15) */
uint64_t index_list_size(struct range_draw d);
bool index_range_fits(struct range_draw d);
uint32_t index_range_el(struct range_draw d);

/* The same of a whole buffer, as the statistics of many draws take it */
uint32_t buffer_range_el(uint64_t range_B, unsigned index_size_B);

/* The indices kept of a list of points, of lines or of a strip of triangles */
uint32_t robust_points(uint32_t count, uint32_t valid);
uint32_t robust_lines(uint32_t count, uint32_t valid);
uint32_t robust_strip(uint32_t count, uint32_t valid);

uint64_t query_first_report(uint32_t query, uint32_t reports_per_query);

/* Whether a copy's parts cover its rows once and each fits 32 bits, and how
 * many there are */
unsigned copy_parts(uint32_t width_el, uint32_t height_el, uint32_t layers,
                    uint32_t row_stride_el, uint64_t layer_stride_el);

uint32_t vbo_clamp(uint64_t size_B, uint32_t elsize_B, uint32_t stride_B,
                   uint32_t offset_B, bool *zeros);

/* Whether the view a multisampled image is stored to through fits its
 * descriptor and has each sample where the image has it */
bool ms_view_reaches(enum pipe_format format, unsigned width, unsigned height,
                     unsigned layers, unsigned samples);

#ifdef __cplusplus
}
#endif
