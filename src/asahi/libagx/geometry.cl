/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/cl/restart.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "heap.h"
#include "libagx_dgc.h"

/* Free all of a heap's allocations, once the most that a render took or was
 * refused has them (struct hk_heap_tail) */
KERNEL(1)
libagx_heap_reset(global struct poly_heap *heap, global uint32_t *peak)
{
   uint taken = min(heap->bottom, heap->size) / POLY_HEAP_UNIT_B;
   uint refused = min(heap->refused, POLY_HEAP_WANTED_MAX);

   *peak = max(*peak, taken + refused);
   heap->bottom = 0;
   heap->refused = 0;
}

KERNEL(1)
libagx_increment_ia(global uint64_t *ia_vertices,
                    global uint64_t *ia_primitives,
                    global uint64_t *vs_invocations, global uint64_t *c_prims,
                    global uint64_t *c_invs, constant uint32_t *draw,
                    enum mesa_prim prim, unsigned verts_per_patch)
{
   poly_increment_ia(ia_vertices, ia_primitives, vs_invocations, c_prims,
                     c_invs, draw, prim, verts_per_patch);
}

KERNEL(1024)
libagx_increment_ia_restart(global uint64_t *ia_vertices,
                            global uint64_t *ia_primitives,
                            global uint64_t *vs_invocations,
                            global uint64_t *c_prims, global uint64_t *c_invs,
                            constant uint32_t *draw, uint64_t index_buffer,
                            uint32_t index_buffer_range_el,
                            uint32_t restart_index, uint32_t index_size_B,
                            enum mesa_prim prim, unsigned verts_per_patch)
{
   uint tid = cl_global_id.x;
   unsigned count = draw[0];
   local uint scratch;

   uint start = draw[2];
   uint partial = 0;

   /* Count non-restart indices */
   for (uint i = tid; i < count; i += 1024) {
      uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                   start + i, index_size_B);

      if (index != restart_index)
         partial++;
   }

   /* Accumulate the partials across the workgroup */
   scratch = 0;
   barrier(CLK_LOCAL_MEM_FENCE);
   atomic_add(&scratch, partial);
   barrier(CLK_LOCAL_MEM_FENCE);

   /* Elect a single thread from the workgroup to increment the counters */
   if (tid == 0) {
      poly_increment_counters(ia_vertices, vs_invocations, NULL,
                              (uint64_t)scratch * draw[1]);
   }

   /* TODO: We should vectorize this */
   if ((ia_primitives || c_prims || c_invs) && tid == 0) {
      uint accum = 0;
      int last_restart = -1;
      for (uint i = 0; i < count; ++i) {
         uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                      start + i, index_size_B);

         if (index == restart_index) {
            accum += poly_decomposed_prims_for_vertices_with_tess(
               prim, i - last_restart - 1, verts_per_patch);
            last_restart = i;
         }
      }

      {
         accum += poly_decomposed_prims_for_vertices_with_tess(
            prim, count - last_restart - 1, verts_per_patch);
      }

      poly_increment_counters(ia_primitives, c_prims, c_invs,
                              (uint64_t)accum * draw[1]);
   }
}

/* Several threads add to a 64-bit counter, with 32-bit atomics: the one whose
 * count wraps the low word carries */
static void
libagx_add_counters(global uint64_t *a, global uint64_t *b, global uint64_t *c,
                    uint64_t count)
{
   global uint64_t *ptr[] = {a, b, c};
   uint lo = count, hi = count >> 32;

   for (uint i = 0; i < 3; ++i) {
      if (ptr[i] && count) {
         volatile global atomic_uint *word =
            (volatile global atomic_uint *)(ptr[i]);
         uint before = atomic_fetch_add(&word[0], lo);
         uint carry = hi + (before + lo < before);

         if (carry)
            atomic_fetch_add(&word[1], carry);
      }
   }
}

/* The workgroup's sum of x, up to 2^44 each, in two parts that cannot wrap */
static uint64_t
libagx_work_group_sum(uint64_t x, local uint *scratch)
{
   uint64_t lo = poly_work_group_scan_inclusive_add(x & 0x3fffff, scratch)[1];
   uint64_t hi = poly_work_group_scan_inclusive_add(x >> 22, scratch)[1];

   return lo + (hi << 22);
}

/*
 * A multi-draw's input assembly counters in one launch (hk_ia_update_multi),
 * as libagx_increment_ia counts each draw: the first n draws, their arguments
 * stride_el words apart (the first *count of them when count is set), each
 * counted views times; none when cond is set and conditional rendering's
 * predicate fails (libagx_predicate_indirect's test). The grid is threads (a
 * whole number of workgroups), a thread counting every threads-th draw; the
 * workgroups add their sums.
 */
KERNEL(1024)
libagx_increment_ia_multi(global uint64_t *ia_vertices,
                          global uint64_t *ia_primitives,
                          global uint64_t *vs_invocations,
                          global uint64_t *c_prims, global uint64_t *c_invs,
                          constant uint32_t *draws, uint32_t stride_el,
                          constant uint32_t *count, constant uint32_t *cond,
                          uint32_t cond_inv, uint32_t n, uint32_t threads,
                          uint32_t views, enum mesa_prim prim,
                          unsigned verts_per_patch)
{
   local uint scratch[32];
   uint64_t verts = 0, prims = 0;

   if (cond && (*cond != 0) == (cond_inv != 0))
      return;

   if (count)
      n = min(n, *count);

   /* The step stops at n rather than wrap past 2^32 */
   for (uint i = cl_global_id.x; i < n; i += min(threads, n - i)) {
      constant uint32_t *draw = draws + ((uint64_t)i * stride_el);

      verts += (uint64_t)draw[0] * draw[1];
      prims += (uint64_t)poly_decomposed_prims_for_vertices_with_tess(
                  prim, draw[0], verts_per_patch) *
               draw[1];
   }

   verts = libagx_work_group_sum(verts, scratch);
   prims = libagx_work_group_sum(prims, scratch);

   if (cl_local_id.x == 0) {
      libagx_add_counters(ia_vertices, vs_invocations, NULL, verts * views);
      libagx_add_counters(ia_primitives, c_prims, c_invs, prims * views);
   }
}

/*
 * The same with primitive restart, as libagx_increment_ia_restart counts each
 * draw: a subgroup a draw, every groups-th draw.
 */
KERNEL(32)
libagx_increment_ia_restart_multi(
   global uint64_t *ia_vertices, global uint64_t *ia_primitives,
   global uint64_t *vs_invocations, global uint64_t *c_prims,
   global uint64_t *c_invs, constant uint32_t *draws, uint32_t stride_el,
   constant uint32_t *count, constant uint32_t *cond, uint32_t cond_inv,
   uint32_t n, uint32_t groups, uint32_t views, uint64_t index_buffer,
   uint32_t index_buffer_range_el, uint32_t restart_index,
   uint32_t index_size_B, enum mesa_prim prim, unsigned verts_per_patch)
{
   uint lane = get_sub_group_local_id();

   if (cond && (*cond != 0) == (cond_inv != 0))
      return;

   if (count)
      n = min(n, *count);

   for (uint d = cl_group_id.x; d < n; d += min(groups, n - d)) {
      constant uint32_t *draw = draws + ((uint64_t)d * stride_el);
      uint index_count = draw[0], instances = draw[1], start = draw[2];

      if (index_count == 0 || instances == 0)
         continue;

      /* Count non-restart indices */
      uint partial = 0;
      for (uint i = lane; i < index_count; i += 32) {
         uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                      start + i, index_size_B);

         if (index != restart_index)
            partial++;
      }

      uint verts =
         sub_group_broadcast(sub_group_scan_inclusive_add(partial), 31);

      /* The primitives a run of indices between restarts, in order: one
       * thread, as libagx_increment_ia_restart */
      if (lane == 0) {
         libagx_add_counters(ia_vertices, vs_invocations, NULL,
                             (uint64_t)verts * instances * views);

         if (ia_primitives || c_prims || c_invs) {
            uint accum = 0;
            int last_restart = -1;
            for (uint i = 0; i < index_count; ++i) {
               uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                            start + i, index_size_B);

               if (index == restart_index) {
                  accum += poly_decomposed_prims_for_vertices_with_tess(
                     prim, i - last_restart - 1, verts_per_patch);
                  last_restart = i;
               }
            }

            accum += poly_decomposed_prims_for_vertices_with_tess(
               prim, index_count - last_restart - 1, verts_per_patch);

            libagx_add_counters(ia_primitives, c_prims, c_invs,
                                (uint64_t)accum * instances * views);
         }
      }
   }
}

KERNEL(1024)
libagx_unroll_restart(global struct poly_heap *heap, uint64_t index_buffer,
                      constant uint *in_draw, global uint32_t *out_draw,
                      uint32_t max_draws, uint32_t restart_index,
                      uint32_t index_buffer_size_el, uint32_t index_size_log2,
                      uint32_t flatshade_first, uint mode__11,
                      constant uint32_t *dgc_index, uint32_t dgc_index_dx)
{
   uint32_t index_size_B = 1 << index_size_log2;
   enum mesa_prim mode = poly_uncompact_prim(mode__11);

   if (dgc_index) {
      index_size_B = libagx_dgc_index_size_B(dgc_index[3], dgc_index_dx);
      index_buffer = (((uint64_t)dgc_index[1]) << 32) | dgc_index[0];
      index_buffer_size_el = dgc_index[2] / index_size_B;
      restart_index = 0xffffffff >> (32 - (index_size_B * 8));
   }

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);
   poly_unroll_restart(out_draw, heap, in_draw, index_buffer,
                       index_buffer_size_el, index_size_B, restart_index,
                       flatshade_first, mode, scratch);
}

KERNEL(1)
libagx_gs_setup_indirect(
   uint64_t index_buffer, constant uint *draw,
   global struct poly_vertex_params *vp /* output */,
   global struct poly_geometry_params *p /* output */,
   global struct poly_heap *heap,
   uint64_t vs_outputs /* Vertex (TES) output mask */,
   uint32_t index_size_B /* 0 if no index bffer */,
   uint32_t index_buffer_range_el,
   uint32_t prim /* Input primitive type, enum mesa_prim */,
   int is_prefix_summing, uint max_indices, enum poly_gs_shape shape,
   constant uint32_t *dgc_index /* A sequence's index buffer, else null */,
   uint32_t dgc_index_dx,
   uint32_t dgc_unrolled /* Restarts unrolled to the heap */)
{
   if (dgc_index) {
      uint32_t el_B = libagx_dgc_index_size_B(dgc_index[3], dgc_index_dx);

      if (dgc_unrolled) {
         index_buffer_range_el =
            (((uint64_t)index_buffer_range_el) * index_size_B) / el_B;
      } else {
         index_buffer = (((uint64_t)dgc_index[1]) << 32) | dgc_index[0];
         index_buffer_range_el = dgc_index[2] / el_B;
      }

      index_size_B = el_B;
      vp->index_size_B = el_B;
   }

   uint count = draw[0], instance_count = draw[1];

   /* What poly_gs_setup_indirect_inner allocates. A draw the heap cannot hold
    * is dropped.
    */
   uint64_t verts = (uint64_t)count * instance_count;
   uint64_t prims =
      (uint64_t)u_decomposed_prims_for_vertices(prim, count) * instance_count;
   bool fits = verts <= LIBAGX_MAX_UNROLLED;

   if (fits) {
      uint64_t size_B = (verts * poly_tcs_in_size(1, vs_outputs)) + (3 * 16);

      if (is_prefix_summing)
         size_B += prims * p->count_buffer_stride;

      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED)
         size_B += prims * max_indices * 4;

      fits = libagx_heap_fits(heap, size_B);
   }

   poly_gs_setup_indirect_inner(
      index_buffer, fits ? count : 0, fits ? instance_count : 0, draw[2], vp, p,
      heap, vs_outputs, index_size_B, index_buffer_range_el, prim,
      is_prefix_summing, max_indices, shape);
}

KERNEL(1024)
libagx_prefix_sum_geom(constant struct poly_geometry_params *p)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->count_buffer, p->input_primitives,
                   p->count_buffer_stride / 4, cl_group_id.x, 1024);
}

KERNEL(1024)
libagx_prefix_sum_tess(global struct poly_tess_params *p,
                       global uint64_t *c_prims, global uint64_t *c_invs,
                       uint increment_stats__2)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->counts, p->nr_patches, 1 /* words */,
                   0 /* word */, 1024);

   /* After prefix summing, we know the total # of indices, so allocate the
    * index buffer now. Elect a thread for the allocation.
    */
   barrier(CLK_LOCAL_MEM_FENCE);
   if (cl_local_id.x != 0)
      return;

   /* The last element of an inclusive prefix sum is the total sum */
   uint total = p->nr_patches > 0 ? p->counts[p->nr_patches - 1] : 0;

   /* Allocate 4-byte indices. Without room the draw is dropped: no index
    * buffer tells the tessellator's second pass.
    */
   uint32_t elsize_B = sizeof(uint32_t);
   uint alloc_B = 0;

   if (!libagx_heap_fits(p->heap, ((uint64_t)total * elsize_B) + 16))
      total = 0;

   if (total)
      alloc_B = poly_heap_alloc_offs(p->heap, total * elsize_B, 16);

   p->index_buffer =
      total ? (global uint32_t *)(p->heap->base + alloc_B) : NULL;

   /* ...and now we can generate the API indexed draw */
   global uint32_t *desc = p->out_draws;

   desc[0] = total;              /* count */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */

   /* If necessary, increment clipper statistics too. This is only used when
    * there's no geometry shader following us. See poly_nir_lower_gs.c for more
    * info on the emulation. We just need to calculate the # of primitives
    * tessellated.
    */
   if (increment_stats__2) {
      uint prims = p->points_mode ? total
                   : p->isolines  ? (total / 2)
                                  : (total / 3);

      poly_increment_counters(c_prims, c_invs, NULL, prims);
   }
}

/*
 * An indirect mesh draw: the first stage's grid and allocation. Without a task
 * shader, also the rasterization draw.
 */
KERNEL(1)
libagx_mesh_setup_indirect(global struct poly_mesh_params *p,
                           global struct poly_heap *heap, constant uint *in,
                           uint wg_x, uint wg_y, uint wg_z, uint stride_B,
                           uint draw_vertices, uint task__2)
{
   uint count[3] = {in[0], in[1], in[2]};
   uint wg[3] = {wg_x, wg_y, wg_z};

   uint64_t total = 0;
   if (count[0] <= 65535 && count[1] <= 65535 && count[2] <= 65535)
      total = (uint64_t)count[0] * count[1] * count[2];

   uint64_t stride = task__2 ? (p->payload_stride + 16) : stride_B;
   uint64_t alloc = 0;

   if (total <= POLY_MAX_MESH_WORKGROUPS)
      alloc = libagx_heap_alloc(heap, total * stride);

   if (!alloc)
      count[0] = count[1] = count[2] = 0;

   poly_mesh_params_set_grid(p, count, wg, alloc, task__2, draw_vertices);
}

/*
 * After a task shader: the mesh workgroups' grid, allocation and rasterization
 * draw, from the launches the task workgroups wrote.
 */
KERNEL(1024)
libagx_mesh_setup_from_task(global struct poly_mesh_params *p,
                            global struct poly_heap *heap, uint wg_x, uint wg_y,
                            uint wg_z, uint stride_B, uint draw_vertices)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->launches, p->task_count, 4 /* words */,
                   3 /* word */, 1024);

   barrier(CLK_LOCAL_MEM_FENCE);
   if (cl_local_id.x != 0)
      return;

   /* The last element of an inclusive prefix sum is the total sum */
   uint total = p->task_count ? p->launches[(p->task_count * 4) - 1] : 0;
   uint64_t alloc = 0;

   /* A direct draw whose launches are bounded has its records allocated */
   if (total <= POLY_MAX_MESH_WORKGROUPS)
      alloc = p->outputs ? (uintptr_t)p->outputs
                         : libagx_heap_alloc(heap, (uint64_t)total * stride_B);

   if (!alloc)
      total = 0;

   /* One dimension: the mesh shader finds its workgroup ID in the launches */
   uint wg[3] = {wg_x, wg_y, wg_z};
   for (unsigned i = 0; i < 3; ++i) {
      p->mesh_grid[i] = (i == 0 ? total : 1) * wg[i];
      p->mesh_grid[3 + i] = wg[i];
   }

   p->outputs = (global uchar *)alloc;
   p->draw.vertex_count = draw_vertices;
   p->draw.instance_count = total;
}

/*
 * The same for the mesh hardware (hk_nir_lower_mesh_hw.c), which needs no
 * records: grid = {x, y, z, total}, the launched workgroups the first total of
 * a grid at least as large, whose sides are within the hardware's.
 */
KERNEL(1024)
libagx_mesh_setup_hw_from_task(global struct poly_mesh_params *p,
                               global uint *grid)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->launches, p->task_count, 4 /* words */,
                   3 /* word */, 1024);

   barrier(CLK_LOCAL_MEM_FENCE);
   if (cl_local_id.x != 0)
      return;

   uint total = p->task_count ? p->launches[(p->task_count * 4) - 1] : 0;
   if (total > POLY_MAX_MESH_WORKGROUPS)
      total = 0;

   bool line = total <= 65535;
   grid[0] = line ? total : 1024;
   grid[1] = line ? 1 : DIV_ROUND_UP(total, 1024);
   grid[2] = 1;
   grid[3] = total;
}

/*
 * A mesh draw's queries, after its mesh stage: the task and mesh invocations
 * are its grids' threads; the primitives, counted for the mesh primitives
 * generated query and the clipping statistics, are what each mesh workgroup's
 * record holds (poly_nir_lower_mesh.c), as many as it rasterizes. A null
 * counter is not counted.
 */
KERNEL(1024)
libagx_mesh_queries(global struct poly_mesh_params *p,
                    global uint64_t *ts_invocations,
                    global uint64_t *ms_invocations,
                    global uint64_t *prims_generated, global uint64_t *c_prims,
                    global uint64_t *c_invs, uint record_stride_B,
                    uint max_primitives)
{
   uint tid = cl_global_id.x;
   local uint scratch;
   uint partial = 0;

   /* A record's second word is its primitive count */
   if (prims_generated || c_prims || c_invs) {
      for (uint i = tid; i < p->draw.instance_count; i += 1024) {
         global uint *record =
            (global uint *)(p->outputs + (uint64_t)i * record_stride_B);

         partial += min(record[1], max_primitives);
      }
   }

   scratch = 0;
   barrier(CLK_LOCAL_MEM_FENCE);
   atomic_add(&scratch, partial);
   barrier(CLK_LOCAL_MEM_FENCE);

   if (tid == 0) {
      poly_increment_counters(prims_generated, c_prims, c_invs, scratch);

      if (ts_invocations)
         *ts_invocations +=
            (uint64_t)p->task_grid[0] * p->task_grid[1] * p->task_grid[2];

      if (ms_invocations)
         *ms_invocations +=
            (uint64_t)p->mesh_grid[0] * p->mesh_grid[1] * p->mesh_grid[2];
   }
}
