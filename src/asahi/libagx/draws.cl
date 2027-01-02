/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */
#include "asahi/lib/agx_abi.h"
#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "agx_pack.h"
#include "libagx_dgc.h"

/*
 * To implement drawIndirectCount generically, we dispatch a kernel to
 * clone-and-patch the indirect buffer, predicating out draws as appropriate.
 * A draw is 4 words, 5 indexed, 3 for mesh tasks or a dispatch. Without a
 * count every draw is enabled. Under VK_EXT_conditional_rendering (cond not
 * 0) a zero word at cond, or a nonzero one if inverted, disables them all.
 */
KERNEL(32)
libagx_predicate_indirect(global uint32_t *out, constant uint32_t *in,
                          constant uint32_t *draw_count,
                          constant uint32_t *cond, uint32_t cond_inv,
                          uint32_t stride_el, uint32_t words)
{
   uint draw = cl_global_id.x;
   bool enabled = (!draw_count || draw < *draw_count) &&
                  (!cond || (*cond != 0) != (cond_inv != 0));
   out += (uint64_t)draw * words;
   in += (uint64_t)draw * stride_el;

   /* Copy enabled draws, zero predicated draws. */
   for (uint i = 0; i < words; ++i) {
      out[i] = enabled ? in[i] : 0;
   }
}

/*
 * VK_EXT_device_generated_commands: hk_cmd_dgc.c records a draw or dispatch for
 * each possible sequence, on its own root table and arguments. These kernels
 * fill those from the application's sequences before the first of them runs.
 */
static uint
libagx_dgc_sequences(constant struct libagx_dgc_params *p)
{
   if (p->cond && (*((constant uint32_t *)p->cond) != 0) == (p->cond_inv != 0))
      return 0;
   else if (p->count)
      return min(*((constant uint32_t *)p->count), p->max_sequences);
   else
      return p->max_sequences;
}

static uint64_t
libagx_dgc_read64(constant uint32_t *p)
{
   return ((uint64_t)p[1] << 32) | p[0];
}

/* Sequences past the count draw or dispatch nothing */
KERNEL(32)
libagx_dgc_args(constant struct libagx_dgc_params *p)
{
   uint seq = cl_global_id.x;
   global uint32_t *out = (global uint32_t *)p->args;
   out += (uint64_t)seq * p->draw_words;

   if (seq < libagx_dgc_sequences(p)) {
      constant uint8_t *in = (constant uint8_t *)p->stream;
      in += ((uint64_t)seq * p->stride_B) + p->draw_src_B;

      for (uint i = 0; i < p->draw_words; ++i) {
         out[i] = ((constant uint32_t *)in)[i];
      }
   } else {
      for (uint i = 0; i < p->draw_words; ++i) {
         out[i] = 0;
      }
   }
}

/* A root table for each view of each sequence, in order */
KERNEL(32)
libagx_dgc_roots(constant struct libagx_dgc_params *p)
{
   uint id = cl_global_id.x;
   uint seq = id / p->views;

   if (seq >= libagx_dgc_sequences(p))
      return;

   global uint8_t *root = (global uint8_t *)p->roots;
   root += (uint64_t)id * p->root_size_B;

   constant uint8_t *in = (constant uint8_t *)p->stream;
   in += (uint64_t)seq * p->stride_B;

   global uint8_t *push = root + p->push_B;

   for (uint i = 0; i < p->nr_copies; ++i) {
      constant struct libagx_dgc_copy *c = &p->copies[i];

      for (uint b = 0; b < c->size_B; b += 4) {
         *((global uint32_t *)(push + c->dst_B + b)) =
            *((constant uint32_t *)(in + c->src_B + b));
      }
   }

   if (p->sequence_index_B >= 0)
      *((global uint32_t *)(push + p->sequence_index_B)) = seq;

   /* As agx_calculate_vbo_clamp */
   for (uint i = 0; i < p->nr_attribs; ++i) {
      constant struct libagx_dgc_attrib *a = &p->attribs[i];
      constant uint32_t *vb = (constant uint32_t *)(in + a->src_B);
      uint64_t addr = libagx_dgc_read64(vb);
      uint32_t size_B = vb[2], stride_B = vb[3];
      uint32_t subtracted_B = a->offset_B + a->element_B;
      uint64_t base = AGX_ZERO_PAGE_ADDRESS;
      uint32_t clamp = 0;

      if (size_B >= subtracted_B) {
         base = addr + a->offset_B;
         clamp = stride_B ? ((size_B - subtracted_B) / stride_B) : 0xffffffff;
      }

      global uint64_t *bases = (global uint64_t *)(root + p->attrib_base_B);
      global uint32_t *clamps = (global uint32_t *)(root + p->attrib_clamps_B);
      global uint32_t *strides =
         (global uint32_t *)(root + p->attrib_strides_B);

      bases[a->slot] = base;
      clamps[a->slot] = clamp;
      strides[a->slot] = stride_B / a->interchange_B;
   }
}

/* A sequence's index buffer from its token: the zero page for an empty one or
 * a sequence past the count */
static void
libagx_dgc_index(constant struct libagx_dgc_params *p,
                 constant struct libagx_dgc_vdm *e, uint64_t *addr,
                 uint32_t *size_B, enum agx_index_size *index_size)
{
   constant uint8_t *in = (constant uint8_t *)p->stream;
   constant uint32_t *ib =
      (constant uint32_t *)(in + ((uint64_t)e->sequence * p->stride_B) +
                            p->index_src_B);

   *addr = AGX_ZERO_PAGE_ADDRESS;
   *size_B = 4;
   *index_size = AGX_INDEX_SIZE_U32;

   if (e->sequence < libagx_dgc_sequences(p)) {
      uint32_t el_B = libagx_dgc_index_size_B(ib[3], p->index_dx);

      if (ib[2]) {
         *addr = libagx_dgc_read64(ib);
         *size_B = ib[2];
      }

      *index_size = el_B == 2   ? AGX_INDEX_SIZE_U16
                    : el_B == 4 ? AGX_INDEX_SIZE_U32
                                : AGX_INDEX_SIZE_U8;
   }
}

/* The restart index of the token's index size, ahead of the draw: the
 * LIBAGX_DGC_RESTART_B bytes libagx_dgc_vdm_size counts */
static global uint32_t *
libagx_dgc_restart(global uint32_t *out, enum agx_index_size index_size)
{
   agx_push(out, VDM_STATE, cfg) {
      cfg.restart_index_present = true;
   }

   agx_push(out, VDM_STATE_RESTART_INDEX, cfg) {
      cfg.value = index_size == AGX_INDEX_SIZE_U16   ? 0xffff
                  : index_size == AGX_INDEX_SIZE_U32 ? 0xffffffff
                                                     : 0xff;
   }

   return out;
}

KERNEL(32)
libagx_dgc_vdm(constant struct libagx_dgc_params *p,
               constant struct libagx_dgc_vdm *vdm, uint32_t restart,
               enum agx_chip chip)
{
   constant struct libagx_dgc_vdm *e = &vdm[cl_global_id.x];

   uint64_t addr;
   uint32_t size_B;
   enum agx_index_size index_size;
   libagx_dgc_index(p, e, &addr, &size_B, &index_size);

   global uint32_t *out = (global uint32_t *)e->target;

   if (restart)
      out = libagx_dgc_restart(out, index_size);

   struct agx_draw draw =
      agx_draw_indexed_indirect(e->args, addr, size_B, index_size, restart);

   agx_vdm_draw(out, chip, draw, e->topology);
}

/*
 * Indexing/offseting is in software if necessary so we strip all
 * indexing/offset information.
 */
KERNEL(1)
libagx_draw_without_adj(global VkDrawIndirectCommand *out,
                        global VkDrawIndirectCommand *in,
                        global struct poly_vertex_params *vp,
                        uint64_t index_buffer, uint64_t index_buffer_range_el,
                        int index_size_B, enum mesa_prim prim,
                        constant uint32_t *dgc_index, uint32_t dgc_index_dx,
                        uint32_t dgc_unrolled)
{
   if (dgc_index) {
      uint32_t el_B = libagx_dgc_index_size_B(dgc_index[3], dgc_index_dx);

      index_buffer_range_el = dgc_unrolled
                                 ? (index_buffer_range_el * index_size_B) / el_B
                                 : dgc_index[2] / el_B;
      if (!dgc_unrolled)
         index_buffer = (((uint64_t)dgc_index[1]) << 32) | dgc_index[0];

      index_size_B = el_B;
      vp->index_size_B = el_B;
   }

   *out = (VkDrawIndirectCommand){
      .vertexCount = libagx_remap_adj_count(in->vertexCount, prim),
      .instanceCount = in->instanceCount,
   };

   /* TODO: Deduplicate */
   if (index_size_B) {
      uint offs = in->firstVertex;

      vp->index_buffer = poly_index_buffer(index_buffer, index_buffer_range_el,
                                           offs, index_size_B,
                                           nir_load_ro_sink_address_poly());

      vp->index_buffer_range_el =
         poly_index_buffer_range_el(index_buffer_range_el, offs);
   }
}

/* Precondition: len must be < the group size */
static void
libagx_memcpy_small(global uchar *dst, constant uchar *src, uint len, uint tid)
{
   if (tid < len) {
      dst[tid] = src[tid];
   }
}

static void
libagx_memcpy_aligned_uint4(global uint *dst, constant uint *src, uint len,
                            uint tid, uint group_size)
{
   for (uint i = tid; i < len; i += group_size) {
      vstore4(vload4(i, src), i, dst);
   }
}

/* The source is aligned to an index, the destination to 16 bytes */
static void
libagx_copy_indices(global uchar *dst, constant uchar *src,
                    enum agx_index_size size, uint count, uint tid,
                    uint group_size)
{
   uint len = agx_indices_to_B(count, size);

   if (((uintptr_t)src) & 3) {
      /* An index at a time: G15 has no 32-bit store to an address that is not
       * aligned, and one of the two never is.
       */
      for (uint i = tid; i < count; i += group_size) {
         if (size == AGX_INDEX_SIZE_U16)
            ((global ushort *)dst)[i] = ((constant ushort *)src)[i];
         else
            dst[i] = src[i];
      }

      return;
   }

   /* A few bytes at the end, 16 at a time before them */
   uint tail = len & 0xf;
   len -= tail;
   libagx_memcpy_small(dst + len, src + len, tail, tid);
   libagx_memcpy_aligned_uint4((global uint *)dst, (constant uint *)src,
                               len / 16, tid, group_size);
}

/* Precondition: count must be <= the group size */
static void
libagx_zero_indices(global uchar *dst, enum agx_index_size size, uint count,
                    uint tid)
{
   if (tid >= count)
      return;

   if (size == AGX_INDEX_SIZE_U32)
      ((global uint *)dst)[tid] = 0;
   else if (size == AGX_INDEX_SIZE_U16)
      ((global ushort *)dst)[tid] = 0;
   else
      dst[tid] = 0;
}

/*
 * AGX does not implement robustBufferAccess2 semantics for
 * index buffers, where out-of-bounds indices read as zero. When we
 * dynamically detect index buffer overread (this if-statement), we need
 * to clone the index buffer and zero-extend it to get robustness.
 *
 * We do this dynamically (generating a VDM draw to consume the result) to avoid
 * expensive allocations & memcpys in the happy path where no out-of-bounds
 * access occurs. Otherwise we could use a hardware indirect draw, rather than
 * generating VDM words directly in shader.
 *
 * A multi-draw's draws run in parallel, a subgroup each
 * (libagx_draw_robust_index_multi).
 */
static void
libagx_robust_index_draw(global uint32_t *vdm, global struct poly_heap *heap,
                         constant VkDrawIndexedIndirectCommand *cmd,
                         uint64_t in_buf_ptr, uint64_t in_buf_range_B,
                         ushort restart, enum agx_primitive topology,
                         enum agx_chip chip, enum agx_index_size index_size)
{
   uint tid = get_sub_group_local_id();
   bool first = tid == 0;

   struct agx_draw draw = agx_draw_indexed(
      cmd->indexCount, cmd->instanceCount, cmd->firstIndex, cmd->vertexOffset,
      cmd->firstInstance, in_buf_ptr, in_buf_range_B, index_size, restart);

   if (agx_indices_to_B(cmd->firstIndex, index_size) >= in_buf_range_B) {
      /* If the entire draw is out-of-bounds, skip it. We handle this specially
       * for both performance and to avoid integer wrapping issues in the main
       * code path (where cmd->firstIndex could get treated as a negative).
       */
      draw.index_buffer = AGX_ZERO_PAGE_ADDRESS;
      draw.index_buffer_range_B = 4;
      draw.start = 0;
   } else if (agx_direct_draw_overreads_indices(draw)) {
      constant void *in_buf = (constant void *)agx_draw_index_buffer(draw);
      uint in_size_el = agx_draw_index_range_el(draw);
      uint in_size_B = agx_indices_to_B(in_size_el, index_size);

      /* After a small number of zeroes at the end, extra zeroes cannot change
       * rendering since they will duplicate the same degenerate primitive many
       * times. Therefore we clamp the number of zeroes we need to extend with.
       * This makes the memset constant time.
       */
      draw.b.count[0] =
         min((uint64_t)draw.b.count[0], (uint64_t)in_size_el + 32);

      uint out_size_el = draw.b.count[0];
      uint64_t out_size_B = (uint64_t)out_size_el << index_size;

      /* Allocate memory for the shadow index buffer. Without room the draw is
       * left out.
       */
      uint padded_B;
      if (first) {
         padded_B = poly_heap_try_alloc_offs(heap, out_size_B, 16);
      }
      padded_B = sub_group_broadcast(padded_B, 0);

      if (padded_B == POLY_HEAP_FULL) {
         if (first) {
            draw.index_buffer = AGX_ZERO_PAGE_ADDRESS;
            draw.index_buffer_range_B = 4;
            draw.start = 0;
            draw.b.count[0] = draw.b.count[1] = 0;
            agx_vdm_draw(vdm, chip, draw, topology);
         }

         return;
      }

      global uchar *padded = heap->base + padded_B;

      draw.index_buffer = (uintptr_t)padded;
      draw.index_buffer_range_B = out_size_B;
      draw.start = 0;

      /* Clone the index buffer. The destination is aligned as a post-condition
       * of poly_heap_try_alloc_offs.
       */
      libagx_copy_indices(padded, in_buf, index_size, in_size_el, tid, 32);

      /* Extend with up to 32 zero indices, one a thread */
      libagx_zero_indices(padded + in_size_B, index_size,
                          out_size_el - in_size_el, tid);
   }

   if (first) {
      agx_vdm_draw(vdm, chip, draw, topology);
   }
}

KERNEL(32)
libagx_draw_robust_index(global uint32_t *vdm, global struct poly_heap *heap,
                         constant VkDrawIndexedIndirectCommand *cmd,
                         uint64_t in_buf_ptr, uint64_t in_buf_range_B,
                         ushort restart, enum agx_primitive topology,
                         enum agx_chip chip, enum agx_index_size index_size__3)
{
   libagx_robust_index_draw(vdm, heap, cmd, in_buf_ptr, in_buf_range_B, restart,
                            topology, chip, index_size__3);
}

/* A multi-draw's robust draws, one workgroup (a subgroup) each */
KERNEL(32)
libagx_draw_robust_index_multi(constant struct libagx_robust_index *draws,
                               global struct poly_heap *heap,
                               uint64_t in_buf_ptr, uint64_t in_buf_range_B,
                               ushort restart, enum agx_primitive topology,
                               enum agx_chip chip,
                               enum agx_index_size index_size__3)
{
   constant struct libagx_robust_index *d = &draws[cl_group_id.x];

   libagx_robust_index_draw(
      (global uint32_t *)d->target, heap,
      (constant VkDrawIndexedIndirectCommand *)d->args, in_buf_ptr,
      in_buf_range_B, restart, topology, chip, index_size__3);
}

/*
 * libagx_dgc_vdm under robustness (hk_needs_index_robustness): each sequence's
 * draw through the robust index draw against its token's buffer, so an index
 * past it reads as 0, not past the buffer. One workgroup (a subgroup) a
 * sequence; its words fill libagx_dgc_vdm_robust_size.
 */
KERNEL(32)
libagx_dgc_vdm_robust(constant struct libagx_dgc_params *p,
                      constant struct libagx_dgc_vdm *vdm,
                      global struct poly_heap *heap, uint32_t restart,
                      enum agx_chip chip)
{
   constant struct libagx_dgc_vdm *e = &vdm[cl_group_id.x];

   uint64_t addr;
   uint32_t size_B;
   enum agx_index_size index_size;
   libagx_dgc_index(p, e, &addr, &size_B, &index_size);

   global uint32_t *out = (global uint32_t *)e->target;

   if (restart) {
      if (get_sub_group_local_id() == 0)
         libagx_dgc_restart(out, index_size);

      out += LIBAGX_DGC_RESTART_B / 4;
   }

   libagx_robust_index_draw(out, heap,
                            (constant VkDrawIndexedIndirectCommand *)e->args,
                            addr, size_B, restart, e->topology, chip,
                            index_size);
}

/*
 * G15 multi-draws (libagx_dgc.h's struct libagx_mdi, hk_cmd_draw.c): draw i's
 * record and stub, one thread each, and the return after the last draw. The
 * grid is draw_count + 1 threads, so the return has its thread when the count
 * reaches draw_count.
 */
KERNEL(32)
libagx_mdi_g15(constant struct libagx_mdi *p)
{
   uint i = cl_global_id.x;
   uint n =
      libagx_mdi_count(p, (constant uint *)p->count, (constant uint *)p->cond);
   global uint32_t *record =
      (global uint32_t *)(p->records + (uint64_t)i * p->record_B);

   if (i < n) {
      uint64_t args = p->args + (uint64_t)i * p->stride_B;

      libagx_mdi_write(
         p, i, (constant uint32_t *)args, args, record,
         (global uint32_t *)(p->stubs + (uint64_t)i * LIBAGX_MDI_STUB_B));
   } else if (i == n) {
      agx_vdm_return(record);
   }
}

/* The robust index form: a subgroup each (libagx_robust_index_draw), over
 * draw_count + 1 subgroups, a launch's from first on */
KERNEL(32)
libagx_mdi_g15_robust(constant struct libagx_mdi *p,
                      global struct poly_heap *heap, uint32_t first_draw)
{
   uint i = first_draw + cl_group_id.x;
   bool first = get_sub_group_local_id() == 0;
   uint n =
      libagx_mdi_count(p, (constant uint *)p->count, (constant uint *)p->cond);
   global uint32_t *record =
      (global uint32_t *)(p->records + (uint64_t)i * p->record_B);

   if (i < n) {
      constant VkDrawIndexedIndirectCommand *cmd =
         (constant VkDrawIndexedIndirectCommand *)(p->args +
                                                   (uint64_t)i * p->stride_B);
      global uint32_t *list = record + p->vs_B / 4;

      if (first && p->vs_B) {
         list = libagx_mdi_write_vs(
            p, i, (constant uint32_t *)cmd, record,
            (global uint32_t *)(p->stubs + (uint64_t)i * LIBAGX_MDI_STUB_B));
      }

      libagx_robust_index_draw(
         list, heap, cmd, p->index_buffer, p->index_buffer_range_B, p->restart,
         (enum agx_primitive)p->topology, (enum agx_chip)p->chip,
         (enum agx_index_size)p->index_size);

      if (first)
         libagx_mdi_pad(p, record);
   } else if (i == n && first) {
      agx_vdm_return(record);
   }
}
