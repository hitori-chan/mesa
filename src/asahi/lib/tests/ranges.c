/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "ranges.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/libagx/query.h"

static struct agx_draw
draw_of(struct range_draw d)
{
   enum agx_index_size size = agx_translate_index_size(d.index_size_B);

   return d.indirect ? agx_draw_indexed_indirect(0x100000, d.buffer, d.range_B,
                                                 size, false)
                     : agx_draw_indexed(d.count, 1, d.first, 0, 0, d.buffer,
                                        d.range_B, size, false);
}

uint64_t
index_list_size(struct range_draw d)
{
   struct agx_draw draw = draw_of(d);
   uint32_t words[32] = {0};
   uint32_t *end =
      agx_vdm_draw(words, AGX_CHIP_G15X, draw, AGX_PRIMITIVE_TRIANGLES);

   /* The size's word, in units of 4 bytes, and after it the address's top */
   static_assert(AGX_INDEX_LIST_BUFFER_TOP_LENGTH == 4);
   return (uint64_t)end[-2] << 2;
}

bool
index_range_fits(struct range_draw d)
{
   return agx_draw_index_range_fits(draw_of(d));
}

uint32_t
index_range_el(struct range_draw d)
{
   return agx_draw_index_range_el(draw_of(d));
}

uint32_t
buffer_range_el(uint64_t range_B, unsigned index_size_B)
{
   return agx_index_range_el(range_B, agx_translate_index_size(index_size_B));
}

uint32_t
robust_points(uint32_t count, uint32_t valid)
{
   return agx_robust_index_count(AGX_PRIMITIVE_POINTS, count, valid);
}

uint32_t
robust_lines(uint32_t count, uint32_t valid)
{
   return agx_robust_index_count(AGX_PRIMITIVE_LINES, count, valid);
}

uint32_t
robust_strip(uint32_t count, uint32_t valid)
{
   return agx_robust_index_count(AGX_PRIMITIVE_TRIANGLE_STRIP, count, valid);
}

uint64_t
query_first_report(uint32_t query, uint32_t reports_per_query)
{
   return libagx_query_first_report(query, reports_per_query);
}

unsigned
copy_parts(uint32_t width_el, uint32_t height_el, uint32_t layers,
           uint32_t row_stride_el, uint64_t layer_stride_el)
{
   uint32_t layer = 0, row = 0;
   unsigned i = 0;

   struct agx_copy_part p;
   for (; (p = agx_copy_part(width_el, height_el, layers, row_stride_el,
                             layer_stride_el, i))
             .layers;
        ++i) {
      uint64_t last = (uint64_t)(p.layers - 1) * layer_stride_el +
                      (uint64_t)(p.rows - 1) * row_stride_el + width_el - 1;

      if (p.layer != layer || p.row != row || last > UINT32_MAX ||
          p.offset_el != layer * layer_stride_el + (uint64_t)row * row_stride_el)
         return 0;

      row += p.rows;
      if (row == height_el) {
         row = 0;
         layer += p.layers;
      } else if (p.layers != 1) {
         return 0;
      }
   }

   return layer == layers && row == 0 ? i : 0;
}

uint32_t
vbo_clamp(uint64_t size_B, uint32_t elsize_B, uint32_t stride_B,
          uint32_t offset_B, bool *zeros)
{
   uint64_t base;
   uint32_t clamp = agx_calculate_vbo_clamp(0x2000000000, elsize_B, size_B,
                                            stride_B, offset_B, &base);

   *zeros = base == AGX_ZERO_PAGE_ADDRESS;
   return clamp;
}

unsigned
ms_view_rows(unsigned width, unsigned height, unsigned layers, unsigned samples,
             unsigned layer)
{
   struct ail_layout layout = {
      .width_px = width,
      .height_px = height,
      .depth_px = layers,
      .sample_count_sa = samples,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .writeable_image = true,
   };
   ail_make_miptree(&layout);

   struct AGX_PBE_G15 pbe = {0};
   agx_pbe_g15_ms_view(&pbe, &layout, layer, 0, layout.format);
   return pbe.height;
}
