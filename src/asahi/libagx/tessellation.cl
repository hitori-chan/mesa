/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "heap.h"
#include "libagx_dgc.h"

KERNEL(1)
libagx_tess_setup_indirect(
   global struct poly_tess_params *p,
   global uint32_t *grids /* output: VS then TCS then tess */,
   global struct poly_vertex_params *vp /* output */, global uint32_t *indirect,
   uint64_t in_index_buffer,
   uint32_t in_index_buffer_range_el, uint32_t in_index_size_B,
   uint64_t vertex_outputs /* bitfield */,

   /* Tess control invocation counter if active, else zero */
   global uint64_t *tcs_statistic,

   /* A sequence's index buffer, else null */
   constant uint32_t *dgc_index, uint32_t dgc_index_dx)
{
   if (dgc_index) {
      in_index_size_B = libagx_dgc_index_size_B(dgc_index[3], dgc_index_dx);
      in_index_buffer = (((uint64_t)dgc_index[1]) << 32) | dgc_index[0];
      in_index_buffer_range_el = dgc_index[2] / in_index_size_B;
      vp->index_size_B = in_index_size_B;
   }

   uint count = indirect[0], instance_count = indirect[1];
   unsigned in_patches = count / p->input_patch_size;

   uint64_t verts = (uint64_t)count * instance_count;
   uint64_t patches = (uint64_t)in_patches * instance_count;
   uint64_t vb_size = verts * poly_tcs_in_size(1, vertex_outputs);
   uint64_t alloc =
      (patches * (p->tcs_stride_el * 4 + 2 * sizeof(uint32_t))) + vb_size;

   /* Allocate all patch calculations in one go. A draw the heap or a grid
    * cannot hold is dropped. The bound keeps the sizes above in 64 bits.
    */
   bool fits = verts <= LIBAGX_MAX_UNROLLED &&
               patches * p->output_patch_size <= LIBAGX_MAX_UNROLLED;
   uint64_t blob = fits ? libagx_heap_alloc(p->heap, alloc) : 0;

   if (!fits || (alloc && !blob))
      count = instance_count = in_patches = patches = 0;

   /* TCS invocation counter increments once per-patch of each instance */
   if (tcs_statistic) {
      *tcs_statistic += patches;
   }

   size_t draw_stride = 5 * sizeof(uint32_t);
   unsigned unrolled_patches = patches;

   uint64_t patch_coord_offs = patches * p->tcs_stride_el * 4;
   uint64_t count_offs = patch_coord_offs + patches * sizeof(uint32_t);
   uint64_t vb_offs = count_offs + patches * sizeof(uint32_t);

   p->tcs_buffer = (global float *)blob;
   p->patches_per_instance = in_patches;
   p->coord_allocs = (global uint *)(blob + patch_coord_offs);
   p->nr_patches = unrolled_patches;

   vp->output_buffer = blob + vb_offs;
   vp->outputs = vertex_outputs;
   p->counts = (global uint32_t *)(blob + count_offs);

   if (vp) {
      vp->verts_per_instance = count;
   }

   /* If indexing is enabled, the third word is the offset into the index buffer
    * in elements. Apply that offset now that we have it. For a hardware
    * indirect draw, the hardware would do this for us, but for software input
    * assembly we need to do it ourselves.
    *
    * XXX: Deduplicate?
    */
   if (in_index_size_B) {
      vp->index_buffer =
         poly_index_buffer(in_index_buffer, in_index_buffer_range_el,
                           indirect[2], in_index_size_B,
                           nir_load_ro_sink_address_poly());

      vp->index_buffer_range_el =
         poly_index_buffer_range_el(in_index_buffer_range_el, indirect[2]);
   }

   /* VS grid size */
   grids[0] = count;
   grids[1] = instance_count;
   grids[2] = 1;

   /* VS workgroup size */
   grids[3] = 64;
   grids[4] = 1;
   grids[5] = 1;

   /* TCS grid size */
   grids[6] = in_patches * p->output_patch_size;
   grids[7] = instance_count;
   grids[8] = 1;

   /* TCS workgroup size */
   grids[9] = p->output_patch_size;
   grids[10] = 1;
   grids[11] = 1;

   /* Tess grid size */
   grids[12] = unrolled_patches;
   grids[13] = 1;
   grids[14] = 1;

   /* Tess workgroup size */
   grids[15] = 64;
   grids[16] = 1;
   grids[17] = 1;
}
