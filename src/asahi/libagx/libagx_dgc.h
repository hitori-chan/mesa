/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/libcl/libcl.h"
#include "compiler/shader_enums.h"
#include "agx_pack.h"

#define agx_push(ptr, T, cfg)                                                  \
   for (unsigned _loop = 0; _loop < 1;                                         \
        ++_loop, ptr = (GLOBAL void *)(((uintptr_t)ptr) + AGX_##T##_LENGTH))   \
      agx_pack(ptr, T, cfg)

#define agx_push_packed(ptr, src, T)                                           \
   static_assert(sizeof(src) == AGX_##T##_LENGTH);                             \
   memcpy(ptr, &src, sizeof(src));                                             \
   ptr = (GLOBAL void *)(((uintptr_t)ptr) + sizeof(src));

static inline enum agx_index_size
agx_translate_index_size(uint8_t size_B)
{
   /* Index sizes are encoded logarithmically */
   static_assert(__builtin_ctz(1) == AGX_INDEX_SIZE_U8);
   static_assert(__builtin_ctz(2) == AGX_INDEX_SIZE_U16);
   static_assert(__builtin_ctz(4) == AGX_INDEX_SIZE_U32);

   assert((size_B == 1) || (size_B == 2) || (size_B == 4));
   return __builtin_ctz(size_B);
}

static inline uint64_t
agx_indices_to_B(uint64_t x, enum agx_index_size size)
{
   return x << size;
}

static inline uint8_t
agx_index_size_to_B(enum agx_index_size size)
{
   return agx_indices_to_B(1, size);
}

struct agx_workgroup {
   uint32_t x, y, z;
};

static inline struct agx_workgroup
agx_workgroup(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct agx_workgroup){.x = x, .y = y, .z = z};
}

static inline unsigned
agx_workgroup_threads(struct agx_workgroup wg)
{
   return wg.x * wg.y * wg.z;
}

struct agx_grid {
   enum agx_cdm_mode mode;
   union {
      uint32_t count[3];
      uint64_t ptr;
   };
};

static struct agx_grid
agx_3d(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct agx_grid){.mode = AGX_CDM_MODE_DIRECT, .count = {x, y, z}};
}

static struct agx_grid
agx_1d(uint32_t x)
{
   return agx_3d(x, 1, 1);
}

static struct agx_grid
agx_2d(uint32_t x, uint32_t y)
{
   return agx_3d(x, y, 1);
}

static struct agx_grid
agx_grid_indirect(uint64_t ptr)
{
   return (struct agx_grid){.mode = AGX_CDM_MODE_INDIRECT_GLOBAL, .ptr = ptr};
}

static struct agx_grid
agx_grid_indirect_local(uint64_t ptr)
{
   return (struct agx_grid){.mode = AGX_CDM_MODE_INDIRECT_LOCAL, .ptr = ptr};
}

static inline bool
agx_is_indirect(struct agx_grid grid)
{
   return grid.mode != AGX_CDM_MODE_DIRECT;
}

enum agx_barrier {
   /* No barrier/cache operations needed */
   AGX_BARRIER_NONE = 0,

   /* Catch-all for all defined barriers. Because we have not yet
    * reverse-engineered the finer details here, this is the only barrier we
    * have....
    */
   AGX_BARRIER_ALL = (1 << 0),

   /* Specifies ordering requirements for the compute job to happen before/after
    * the concurrent enqueued graphics on a graphical command buffer.
    */
   AGX_PREGFX = (1 << 1),
   AGX_POSTGFX = (1 << 2),
};

struct agx_draw {
   struct agx_grid b;
   uint64_t index_buffer;
   uint64_t index_buffer_range_B;
   uint32_t start;
   uint32_t index_bias;
   uint32_t start_instance;

   /* Primitive restart enabled. If true, implies indexed */
   bool restart;
   enum agx_index_size index_size;

   /* TODO: Optimize this boolean. We can't just check if index_buffer != 0
    * because that breaks with null index buffers.
    */
   bool indexed;
};

static inline struct agx_draw
agx_draw_indirect(uint64_t ptr)
{
   return (struct agx_draw){.b = agx_grid_indirect(ptr)};
}

static inline struct agx_draw
agx_draw_indexed(uint32_t index_count, uint32_t instance_count,
                 uint32_t first_index, uint32_t index_bias,
                 uint32_t first_instance, uint64_t buf, uint64_t range_B,
                 enum agx_index_size index_size, bool restart)
{
   return (struct agx_draw){
      .b = agx_3d(index_count, instance_count, 1),
      .index_buffer = buf,
      .index_buffer_range_B = range_B,
      .start = first_index,
      .index_bias = index_bias,
      .start_instance = first_instance,
      .index_size = index_size,
      .restart = restart,
      .indexed = true,
   };
}

static inline struct agx_draw
agx_draw_indexed_indirect(uint64_t ptr, uint64_t buf, uint64_t range_B,
                          enum agx_index_size index_size, bool restart)
{
   return (struct agx_draw){
      .b = agx_grid_indirect(ptr),
      .index_buffer = buf,
      .index_buffer_range_B = range_B,
      .index_size = index_size,
      .restart = restart,
      .indexed = true,
   };
}

static inline uint64_t
agx_draw_index_range_B(struct agx_draw d)
{
   uint64_t start_B =
      agx_is_indirect(d.b) ? 0 : agx_indices_to_B(d.start, d.index_size);

   /* None is left for a draw that starts past the end */
   return start_B < d.index_buffer_range_B ? d.index_buffer_range_B - start_B
                                           : 0;
}

/* At most what 32 bits count: an index's number is 32 bits */
static inline uint32_t
agx_index_range_el(uint64_t range_B, enum agx_index_size size)
{
   return MIN2(range_B >> size, UINT32_MAX);
}

static inline uint32_t
agx_draw_index_range_el(struct agx_draw d)
{
   assert(d.indexed);
   return agx_index_range_el(agx_draw_index_range_B(d), d.index_size);
}

static inline uint64_t
agx_draw_index_buffer(struct agx_draw d)
{
   assert(d.indexed);

   uint64_t ib = d.index_buffer;
   if (!agx_is_indirect(d.b))
      ib += agx_indices_to_B(d.start, d.index_size);

   return ib;
}

/* The most bytes of indices an index list's words bound (in OpenCL 1ull has 128
 * bits) */
#define AGX_INDEX_RANGE_MAX_B ((uint64_t)1 << 32)

/* Whether the words can bound an indexed draw's buffer: an indirect draw's
 * first index counts from the buffer's start, so they must reach its end */
static inline bool
agx_draw_index_range_fits(struct agx_draw d)
{
   return !agx_is_indirect(d.b) ||
          d.index_buffer_range_B <= AGX_INDEX_RANGE_MAX_B - (d.index_buffer & 3);
}

static bool
agx_direct_draw_overreads_indices(struct agx_draw d)
{
   uint64_t range_B =
      agx_indices_to_B((uint64_t)d.start + d.b.count[0], d.index_size);
   return range_B > d.index_buffer_range_B;
}

/* The indices a direct draw keeps when only the first `valid` of its count lie
 * in the index buffer, the rest reading as 0. After a small number of zeroes,
 * more only repeat a triangle of one vertex, which covers nothing: 32 do. A
 * point is drawn each time, and what the hardware makes of a line without
 * length is not known.
 */
static inline uint32_t
agx_robust_index_count(enum agx_primitive topology, uint32_t count,
                       uint32_t valid)
{
   bool triangles = topology == AGX_PRIMITIVE_TRIANGLES ||
                    topology == AGX_PRIMITIVE_TRIANGLE_STRIP ||
                    topology == AGX_PRIMITIVE_TRIANGLE_FAN;

   return triangles ? MIN2((uint64_t)count, (uint64_t)valid + 32) : count;
}

enum agx_chip {
   AGX_CHIP_G13G,
   AGX_CHIP_G13X,
   AGX_CHIP_G14G,
   AGX_CHIP_G14X,
   AGX_CHIP_G15G,
   AGX_CHIP_G15X,
};

/* G15: an entry program's VA as its pipeline words split it (cmdbuf.xml).
 * The bound is tested as va >> 48: on a sum (a GPU-written stub's VA, as
 * libagx_mdi_write_vs has it) clang folds va < (1 << 48) into a 128-bit
 * compare, which the SPIR-V translator refuses. */
static inline uint32_t
agx_g15_pipeline_hi(uint64_t va)
{
   assert((va & 63) == 0 && (va >> 48) == 0);
   return va >> 38;
}

static inline uint32_t
agx_g15_pipeline_lo(uint64_t va)
{
   return va >> 6;
}

static inline uint64_t
agx_g15_pipeline_va(uint32_t hi, uint32_t lo)
{
   return ((uint64_t)hi << 38) | ((uint64_t)lo << 6);
}

/* G15: the launch points at the entry program, a full VA, which loads what
 * G13's launch word counts (metal-compute.md). Indirect launches have not run
 * on the hardware.
 */
static inline GLOBAL uint32_t *
agx_cdm_launch(GLOBAL uint32_t *out, enum agx_chip chip, struct agx_grid grid,
               struct agx_workgroup wg,
               struct agx_cdm_launch_word_0_packed launch, uint64_t shader_base,
               uint32_t usc)
{
   if (chip >= AGX_CHIP_G15G) {
      agx_push(out, CDM_LAUNCH_G15, cfg) {
         cfg.mode = grid.mode;
         cfg.multidimensional =
            agx_is_indirect(grid) || grid.count[1] > 1 || grid.count[2] > 1;
         cfg.pipeline_hi = agx_g15_pipeline_hi(shader_base + usc);
         cfg.pipeline_lo = agx_g15_pipeline_lo(shader_base + usc);
      }

      agx_push(out, CDM_DISTRIBUTION_G15, cfg) {
         cfg.cluster_group = 1;
         cfg.unknown_30 = true;
      }
   } else {
#ifndef __OPENCL_VERSION__
      struct agx_cdm_launch_word_0_packed mode;
      agx_pack(&mode, CDM_LAUNCH_WORD_0, cfg) {
         cfg.mode = grid.mode;
      }

      agx_merge(launch, mode, CDM_LAUNCH_WORD_0);
#endif

      agx_push_packed(out, launch, CDM_LAUNCH_WORD_0);

      agx_push(out, CDM_LAUNCH_WORD_1, cfg) {
         cfg.pipeline = usc;
      }

      if (chip == AGX_CHIP_G14X) {
         agx_push(out, CDM_UNK_G14X, cfg)
            ;
      }
   }

   if (agx_is_indirect(grid) && chip >= AGX_CHIP_G15G) {
      agx_push(out, CDM_INDIRECT_G15, cfg) {
         cfg.address_hi = grid.ptr >> 32;
         cfg.address_lo = grid.ptr & BITFIELD_MASK(32);
      }
   } else if (agx_is_indirect(grid)) {
      agx_push(out, CDM_INDIRECT, cfg) {
         cfg.address_hi = grid.ptr >> 32;
         cfg.address_lo = grid.ptr;
      }
   } else {
      agx_push(out, CDM_GLOBAL_SIZE, cfg) {
         cfg.x = grid.count[0];
         cfg.y = grid.count[1];
         cfg.z = grid.count[2];
      }
   }

   if (grid.mode != AGX_CDM_MODE_INDIRECT_LOCAL) {
      agx_push(out, CDM_LOCAL_SIZE, cfg) {
         cfg.x = wg.x;
         cfg.y = wg.y;
         cfg.z = wg.z;
      }
   }

   return out;
}

/* Always inline: a call would copy the draw from the words it was just stored
 * in, for which an x86 program's memory order waits */
static inline __attribute__((always_inline)) GLOBAL uint32_t *
agx_vdm_draw(GLOBAL uint32_t *out, enum agx_chip chip, struct agx_draw draw,
             enum agx_primitive topology)
{
   uint64_t ib = draw.indexed ? agx_draw_index_buffer(draw) : 0;

   agx_push(out, INDEX_LIST, cfg) {
      cfg.primitive = topology;

      if (agx_is_indirect(draw.b)) {
         cfg.indirect_buffer_present = true;
      } else {
         cfg.instance_count_present = true;
         cfg.index_count_present = true;
         cfg.start_present = true;
      }

      if (draw.indexed) {
         cfg.restart_enable = draw.restart;
         cfg.index_buffer_hi = ib >> 32;
         cfg.index_size = draw.index_size;

         cfg.index_buffer_present = true;
         cfg.index_buffer_size_present = true;
      }
   }

   if (draw.indexed) {
      agx_push(out, INDEX_LIST_BUFFER_LO, cfg) {
         cfg.buffer_lo = ib;
      }
   }

   if (agx_is_indirect(draw.b)) {
      agx_push(out, INDEX_LIST_INDIRECT_BUFFER, cfg) {
         cfg.address_hi = draw.b.ptr >> 32;
         cfg.address_lo = draw.b.ptr & BITFIELD_MASK(32);
      }
   } else {
      agx_push(out, INDEX_LIST_COUNT, cfg) {
         cfg.count = draw.b.count[0];
      }

      agx_push(out, INDEX_LIST_INSTANCES, cfg) {
         cfg.count = draw.b.count[1];
      }

      agx_push(out, INDEX_LIST_START, cfg) {
         cfg.start = draw.indexed ? draw.index_bias : draw.start;
      }
   }

   if (draw.indexed) {
      /* G15: the index of the last word the fetch may read, counted from the
       * word holding the first index, as Apple's drawIndexedPrimitives writes
       * it. A count reads one word past the buffer, into the guard page when
       * the buffer ends its BO. The words' bytes are 32 bits: 4 GiB from a
       * direct draw's first index, or from the buffer's start, past which an
       * indirect draw takes libagx_draw_robust_index
       * (agx_draw_index_range_fits).
       */
      uint64_t range_B =
         MIN2(agx_draw_index_range_B(draw), AGX_INDEX_RANGE_MAX_B - (ib & 3));

      agx_push(out, INDEX_LIST_BUFFER_SIZE, cfg) {
         if (chip >= AGX_CHIP_G15G) {
            uint32_t words = DIV_ROUND_UP(range_B + (ib & 3), 4);
            cfg.size = words ? (words - 1) * 4 : 0;
         } else {
            cfg.size = MIN2(ALIGN_POT(range_B, 4), AGX_INDEX_RANGE_MAX_B - 4);
         }
      }

      if (chip >= AGX_CHIP_G15G) {
         agx_push(out, INDEX_LIST_BUFFER_TOP, cfg) {
            cfg.buffer_top = ib >> 40;
         }
      }
   }

   return out;
}

static inline uint32_t
agx_vdm_draw_size(enum agx_chip chip, struct agx_draw draw)
{
   uint32_t size = AGX_INDEX_LIST_LENGTH;

   if (agx_is_indirect(draw.b)) {
      size += AGX_INDEX_LIST_INDIRECT_BUFFER_LENGTH;
   } else {
      size += AGX_INDEX_LIST_COUNT_LENGTH;
      size += AGX_INDEX_LIST_INSTANCES_LENGTH;
      size += AGX_INDEX_LIST_START_LENGTH;
   }

   if (draw.indexed) {
      size += AGX_INDEX_LIST_BUFFER_LO_LENGTH;
      size += AGX_INDEX_LIST_BUFFER_SIZE_LENGTH;

      if (chip >= AGX_CHIP_G15G)
         size += AGX_INDEX_LIST_BUFFER_TOP_LENGTH;
   }

   return size;
}

static inline GLOBAL uint32_t *
agx_vdm_barrier(GLOBAL uint32_t *out, enum agx_chip chip)
{
   /* G15: Metal's barrier word is 0x21000960. Without bit 24, a transform
    * feedback draw's buffer reads as stale in a later indirect draw's command
    * fetch, and bit 20 does not stand in for it.
    */
   agx_push(out, VDM_BARRIER, cfg) {
      cfg.unk_4 = (chip == AGX_CHIP_G13X);
      cfg.unk_5 = true;
      cfg.unk_6 = true;
      cfg.unk_8 = true;
      cfg.unk_11 = true;
      cfg.unk_20 = chip < AGX_CHIP_G15G;
      cfg.unk_24 = (chip == AGX_CHIP_G13X) || (chip == AGX_CHIP_G14X) ||
                   (chip >= AGX_CHIP_G15G);
      cfg.unk_26 = (chip == AGX_CHIP_G13X);
   }

   return out;
}

/*
 * G15: the barrier between two launches of one job. Bit 4 writes the GPU's
 * caches back to memory, about 1.9 us at the top state for each MiB the
 * launches before it wrote (vkdchain), which a launch of the same job does
 * not need: the job's last barrier keeps it (agx_cdm_barrier) for what reads
 * the job's results outside it, the CPU and the next job's texture fetches.
 * A read through another address of the memory a launch wrote needs it too
 * (a sparse resource's): hk keeps bit 4 on every barrier once a device has
 * one (hk_device's va_alias). Metal's barrier between two dispatches,
 * 0x60000160, has no bit 4. Bits 0 and 1 stay: they cost nothing measured.
 */
static inline GLOBAL uint32_t *
agx_cdm_barrier_in_job(GLOBAL uint32_t *out)
{
   agx_push(out, CDM_BARRIER, cfg) {
      cfg.unk_0 = true;
      cfg.unk_1 = true;
      cfg.unk_5 = true;
      cfg.unk_6 = true;
      cfg.unk_8 = true;
   }

   return out;
}

static inline GLOBAL uint32_t *
agx_cdm_barrier(GLOBAL uint32_t *out, enum agx_chip chip)
{
   /* G15: Metal's barrier after a launch is 0x60000160. Without bit 4 an
    * image a launch writes reads as stale in the next job's texture fetches;
    * without bits 0 and 1 a launch can read what the launch before it has
    * not finished writing, mostly while other processes keep the GPU busy
    * (metal-compute.md).
    */
   if (chip >= AGX_CHIP_G15G) {
      agx_push(out, CDM_BARRIER, cfg) {
         cfg.unk_0 = true;
         cfg.unk_1 = true;
         cfg.unk_4 = true;
         cfg.unk_5 = true;
         cfg.unk_6 = true;
         cfg.unk_8 = true;
      }

      return out;
   }

   agx_push(out, CDM_BARRIER, cfg) {
      cfg.unk_5 = true;
      cfg.unk_6 = true;
      cfg.unk_8 = true;
      // cfg.unk_11 = true;
      // cfg.unk_20 = true;
      // cfg.unk_24 = true; if clustered?
      if (chip == AGX_CHIP_G13X) {
         cfg.unk_4 = true;
         // cfg.unk_26 = true;
      }

      /* With multiple launches in the same CDM stream, we can get cache
       * coherency (? or sync?) issues. We hit this with blits, which need - in
       * between dispatches - need the PBE cache to be flushed and the texture
       * cache to be invalidated. Until we know what bits mean what exactly,
       * let's just set these after every launch to be safe. We can revisit in
       * the future when we figure out what the bits mean.
       */
      cfg.unk_0 = true;
      cfg.unk_1 = true;
      cfg.unk_2 = true;
      cfg.usc_cache_inval = true;
      cfg.unk_4 = true;
      cfg.unk_5 = true;
      cfg.unk_6 = true;
      cfg.unk_7 = true;
      cfg.unk_8 = true;
      cfg.unk_9 = true;
      cfg.unk_10 = true;
      cfg.unk_11 = true;
      cfg.unk_12 = true;
      cfg.unk_13 = true;
      cfg.unk_14 = true;
      cfg.unk_15 = true;
      cfg.unk_16 = true;
      cfg.unk_17 = true;
      cfg.unk_18 = true;
      cfg.unk_19 = true;
   }

   return out;
}

static inline GLOBAL uint32_t *
agx_vdm_return(GLOBAL uint32_t *out)
{
   agx_push(out, VDM_BARRIER, cfg) {
      cfg.returns = true;
   }

   return out;
}

static inline GLOBAL uint32_t *
agx_cdm_return(GLOBAL uint32_t *out)
{
   agx_push(out, CDM_STREAM_RETURN, cfg)
      ;

   return out;
}

static inline GLOBAL uint32_t *
agx_cdm_terminate(GLOBAL uint32_t *out)
{
   agx_push(out, CDM_STREAM_TERMINATE, _)
      ;

   return out;
}

static inline GLOBAL uint32_t *
agx_vdm_terminate(GLOBAL uint32_t *out)
{
   agx_push(out, VDM_STREAM_TERMINATE, _)
      ;

   return out;
}

static inline GLOBAL uint32_t *
agx_cdm_jump(GLOBAL uint32_t *out, uint64_t target)
{
   agx_push(out, CDM_STREAM_LINK, cfg) {
      cfg.target_lo = target & BITFIELD_MASK(32);
      cfg.target_hi = target >> 32;
   }

   return out;
}

static inline GLOBAL uint32_t *
agx_vdm_jump(GLOBAL uint32_t *out, uint64_t target)
{
   agx_push(out, VDM_STREAM_LINK, cfg) {
      cfg.target_lo = target & BITFIELD_MASK(32);
      cfg.target_hi = target >> 32;
   }

   return out;
}

static inline GLOBAL uint32_t *
agx_cs_jump(GLOBAL uint32_t *out, uint64_t target, bool vdm)
{
   return vdm ? agx_vdm_jump(out, target) : agx_cdm_jump(out, target);
}

static inline GLOBAL uint32_t *
agx_cdm_call(GLOBAL uint32_t *out, uint64_t target)
{
   agx_push(out, CDM_STREAM_LINK, cfg) {
      cfg.target_lo = target & BITFIELD_MASK(32);
      cfg.target_hi = target >> 32;
      cfg.with_return = true;
   }

   return out;
}

static inline GLOBAL uint32_t *
agx_vdm_call(GLOBAL uint32_t *out, uint64_t target)
{
   agx_push(out, VDM_STREAM_LINK, cfg) {
      cfg.target_lo = target & BITFIELD_MASK(32);
      cfg.target_hi = target >> 32;
      cfg.with_return = true;
   }

   return out;
}

#define AGX_MAX_LINKED_USC_SIZE                                                \
   (AGX_USC_PRESHADER_LENGTH + AGX_USC_FRAGMENT_PROPERTIES_LENGTH +            \
    AGX_USC_REGISTERS_LENGTH + AGX_USC_SHADER_LENGTH + AGX_USC_SHARED_LENGTH + \
    AGX_USC_SAMPLER_LENGTH + (AGX_USC_UNIFORM_LENGTH * 9))

/*
 * This data structure contains everything needed to dispatch a compute shader
 * (and hopefully eventually graphics?).
 *
 * It is purely flat, no CPU pointers. That makes it suitable for sharing
 * between CPU and GPU. The intention is that it is packed on the CPU side and
 * then consumed on either host or device for dispatching work.
 */
struct agx_shader {
   struct agx_cdm_launch_word_0_packed launch;
   struct agx_workgroup workgroup;

   struct {
      uint32_t size;
      uint8_t data[AGX_MAX_LINKED_USC_SIZE];
   } usc;
};

/* Opaque structure representing a USC program being constructed */
struct agx_usc_builder {
   GLOBAL uint8_t *head;

#ifndef NDEBUG
   uint8_t *begin;
   size_t size;
#endif
} PACKED;

static struct agx_usc_builder
agx_usc_builder(GLOBAL void *out, ASSERTED size_t size)
{
   return (struct agx_usc_builder){
      .head = out,

#ifndef NDEBUG
      .begin = out,
      .size = size,
#endif
   };
}

static bool
agx_usc_builder_validate(struct agx_usc_builder *b, size_t size)
{
#ifndef NDEBUG
   assert(((b->head - b->begin) + size) <= b->size);
#endif

   return true;
}

#define agx_usc_pack(b, struct_name, template)                                 \
   for (bool it =                                                              \
           agx_usc_builder_validate((b), AGX_USC_##struct_name##_LENGTH);      \
        it; it = false, (b)->head += AGX_USC_##struct_name##_LENGTH)           \
      agx_pack((b)->head, USC_##struct_name, template)

#define agx_usc_push_blob(b, blob, length)                                     \
   for (bool it = agx_usc_builder_validate((b), length); it;                   \
        it = false, (b)->head += length)                                       \
      memcpy((b)->head, blob, length);

#define agx_usc_push_packed(b, struct_name, packed)                            \
   agx_usc_push_blob(b, packed.opaque, AGX_USC_##struct_name##_LENGTH);

static void
agx_usc_uniform(struct agx_usc_builder *b, unsigned start_halfs,
                unsigned size_halfs, uint64_t buffer)
{
   assert((start_halfs + size_halfs) <= (1 << 9) && "uniform file overflow");
   assert(size_halfs <= 64 && "caller's responsibility to split");
   assert(size_halfs > 0 && "no empty uniforms");

   if (start_halfs & BITFIELD_BIT(8)) {
      agx_usc_pack(b, UNIFORM_HIGH, cfg) {
         cfg.start_halfs = start_halfs & BITFIELD_MASK(8);
         cfg.size_halfs = size_halfs;
         cfg.buffer = buffer;
      }
   } else {
      agx_usc_pack(b, UNIFORM, cfg) {
         cfg.start_halfs = start_halfs;
         cfg.size_halfs = size_halfs;
         cfg.buffer = buffer;
      }
   }
}

static inline void
agx_usc_words_precomp(GLOBAL uint32_t *out, CONST struct agx_shader *s,
                      uint64_t data, unsigned data_size)
{
   /* Map the data directly as uniforms starting at u0, if the kernel takes
    * any (libagx_nop takes none) */
   struct agx_usc_builder b = agx_usc_builder(out, sizeof(s->usc.data));
   if (data_size)
      agx_usc_uniform(&b, 0, DIV_ROUND_UP(data_size, 2), data);
   agx_usc_push_blob(&b, s->usc.data, s->usc.size);
}

/* VK_EXT_device_generated_commands (hk_cmd_dgc.c) */
#define LIBAGX_DGC_MAX_COPIES  (32)
#define LIBAGX_DGC_MAX_ATTRIBS (32)

/* DXGI_FORMAT_R16_UINT and R32_UINT, or VkIndexType */
static inline uint32_t
libagx_dgc_index_size_B(uint32_t type, uint32_t dx)
{
   if (dx)
      return type == 57 ? 2 : 4;

   return type == 0 ? 2 : type == 1 ? 4 : 1;
}

struct libagx_dgc_copy {
   uint16_t dst_B;
   uint16_t src_B;
   uint16_t size_B;
   uint16_t pad;
};
static_assert(sizeof(struct libagx_dgc_copy) == 8);

struct libagx_dgc_attrib {
   /* The sequence's VkBindVertexBufferIndirectCommandEXT */
   uint16_t src_B;
   uint16_t slot;
   uint16_t offset_B;
   uint8_t element_B;
   uint8_t interchange_B;
};
static_assert(sizeof(struct libagx_dgc_attrib) == 8);

struct libagx_dgc_params {
   uint64_t stream;
   uint64_t count;
   uint64_t roots;
   uint64_t args;

   /* VK_EXT_conditional_rendering's predicate or 0, as in
    * libagx_predicate_indirect
    */
   uint64_t cond;
   uint32_t stride_B;
   uint32_t max_sequences;
   uint32_t views;
   uint32_t root_size_B;
   uint32_t push_B;
   int32_t sequence_index_B;
   uint32_t draw_src_B;
   uint32_t draw_words;
   uint32_t index_src_B;
   uint32_t index_dx;
   uint32_t attrib_base_B;
   uint32_t attrib_clamps_B;
   uint32_t attrib_strides_B;
   uint32_t nr_copies;
   uint32_t nr_attribs;
   uint32_t cond_inv;
   struct libagx_dgc_copy copies[LIBAGX_DGC_MAX_COPIES];
   struct libagx_dgc_attrib attribs[LIBAGX_DGC_MAX_ATTRIBS];
};

/* A draw whose index buffer comes from the sequence: its VDM words */
struct libagx_dgc_vdm {
   uint64_t target;
   uint64_t args;
   uint32_t sequence;
   uint32_t topology;
};
static_assert(sizeof(struct libagx_dgc_vdm) == 24);

/* The restart index a sequence's draw sets first (libagx_dgc_restart) */
#define LIBAGX_DGC_RESTART_B                                                   \
   (AGX_VDM_STATE_LENGTH + AGX_VDM_STATE_RESTART_INDEX_LENGTH)
static_assert(LIBAGX_DGC_RESTART_B % 4 == 0, "whole words ahead of the draw");

static inline unsigned
libagx_dgc_vdm_size(enum agx_chip chip, bool restart)
{
   struct agx_draw draw = agx_draw_indexed_indirect(0, 0, 0, 0, 0);
   return agx_vdm_draw_size(chip, draw) + (restart ? LIBAGX_DGC_RESTART_B : 0);
}

/* This prototype is sufficient for sizing the output */
static inline unsigned
libagx_draw_robust_index_vdm_size(enum agx_chip chip)
{
   struct agx_draw draw = agx_draw_indexed(0, 0, 0, 0, 0, 0, 0, 0, 0);
   return agx_vdm_draw_size(chip, draw);
}

/* libagx_dgc_vdm_robust's words: the restart index, then a direct draw */
static inline unsigned
libagx_dgc_vdm_robust_size(enum agx_chip chip, bool restart)
{
   return libagx_draw_robust_index_vdm_size(chip) +
          (restart ? LIBAGX_DGC_RESTART_B : 0);
}

/* A robust indexed indirect draw of a multi-draw: where its VDM words go and
 * its VkDrawIndexedIndirectCommand (libagx_draw_robust_index_multi) */
struct libagx_robust_index {
   uint64_t target;
   uint64_t args;
};
static_assert(sizeof(struct libagx_robust_index) == 16);

/*
 * G15 multi-draws written on the GPU (Honeykrisp's HK_G15_MDI,
 * hk_cmd_draw.c): a kernel writes draw i's record at records + i * record_B,
 * a sub-stream the render stream calls, and the return after the last draw
 * the count allows. A record holds, for a vertex program that reads its
 * draw's parameters, the vertex state block with word 1 at draw i's stub (a
 * copy of the CPU's template, its mov_imm immediates deposited: first vertex
 * or vertex offset, first instance, draw ID), then the index list (indirect,
 * or the robust form's direct one), then barriers without bits (Apple's
 * indirect command buffers' no-op) to the record's end. Without a stub a
 * record is the index list alone.
 */
#define LIBAGX_MDI_STUB_B     64
#define LIBAGX_MDI_MAX_IMM    3
#define LIBAGX_MDI_MAX_FIELDS 8

enum libagx_mdi_value {
   LIBAGX_MDI_FIRST,
   LIBAGX_MDI_BASE_INSTANCE,
   LIBAGX_MDI_DRAW_ID,
};

struct libagx_mdi {
   /* The first draw's arguments, the next stride_B on */
   uint64_t args;

   /* The draw count's word (0: draw_count draws) and conditional rendering's
    * (0: none), as libagx_predicate_indirect reads them */
   uint64_t count;
   uint64_t cond;

   uint64_t records;

   /* Draw i's stub at stubs + i * LIBAGX_MDI_STUB_B (0: no stub) */
   uint64_t stubs;

   uint64_t index_buffer;
   uint64_t index_buffer_range_B;

   /* drawCount or maxDrawCount: the records' slots but the return's */
   uint32_t draw_count;
   uint32_t stride_B;
   uint32_t record_B;
   uint32_t cond_inv;
   uint32_t indexed;
   uint32_t restart;
   uint32_t index_size;
   uint32_t topology;
   uint32_t chip;

   /* The vertex state block (0 B without a stub), its word 1's offset; the
    * index list's bytes */
   uint32_t vs_B;
   uint32_t vs_word1_B;
   uint32_t list_B;
   uint32_t vs_state[8];

   /* The stub's template and its mov_imms: their offsets in it, their values
    * (enum libagx_mdi_value), mov_imm's immediate fields (agx3_mov_imm_fields)
    */
   uint32_t stub_B;
   uint32_t nr_imm;
   uint32_t imm_offset[LIBAGX_MDI_MAX_IMM];
   uint32_t imm_value[LIBAGX_MDI_MAX_IMM];
   uint32_t nr_fields;
   uint8_t field_start[LIBAGX_MDI_MAX_FIELDS];
   uint8_t field_size[LIBAGX_MDI_MAX_FIELDS];
   uint8_t field_vpos[LIBAGX_MDI_MAX_FIELDS];
   uint32_t stub[LIBAGX_MDI_STUB_B / 4];
};
static_assert(sizeof(struct libagx_mdi) == 264);

/* The draws the records run: the count's, at most draw_count, none if the
 * conditional rendering predicate fails (libagx_predicate_indirect's) */
static inline uint32_t
libagx_mdi_count(CONST struct libagx_mdi *p, CONST uint32_t *count,
                 CONST uint32_t *cond)
{
   uint32_t n = count ? MIN2(*count, p->draw_count) : p->draw_count;

   if (cond && ((*cond != 0) == (p->cond_inv != 0)))
      n = 0;

   return n;
}

/* imm as agx3_emit_mov_imm deposits it in a mov_imm's first 8 bytes */
static inline uint64_t
libagx_mdi_scatter(CONST struct libagx_mdi *p, uint32_t imm)
{
   uint64_t word = 0;

   for (uint32_t f = 0; f < p->nr_fields; ++f) {
      word |=
         (uint64_t)((imm >> p->field_vpos[f]) & BITFIELD_MASK(p->field_size[f]))
         << p->field_start[f];
   }

   return word;
}

/* Draw i's stub, its vertex state block: returns where the index list goes.
 * Each word is stored once, whole: a command buffer pending on two queues has
 * its records made again while the other queue's draws read them.
 */
static inline GLOBAL uint32_t *
libagx_mdi_write_vs(CONST struct libagx_mdi *p, uint32_t i,
                    CONST uint32_t *args, GLOBAL uint32_t *record,
                    GLOBAL uint32_t *stub)
{
   /* The template's immediates are 0 */
   uint64_t bits[LIBAGX_MDI_MAX_IMM];

   for (uint32_t k = 0; k < LIBAGX_MDI_MAX_IMM; ++k) {
      /* first vertex or vertex offset, then first instance */
      uint32_t first = p->indexed ? 3 : 2;
      uint32_t imm = p->imm_value[k] == LIBAGX_MDI_DRAW_ID ? i
                     : p->imm_value[k] == LIBAGX_MDI_FIRST ? args[first]
                                                           : args[first + 1];

      bits[k] = k < p->nr_imm ? libagx_mdi_scatter(p, imm) : 0;
   }

   for (uint32_t w = 0; w < DIV_ROUND_UP(p->stub_B, 4); ++w) {
      uint32_t word = p->stub[w];

      for (uint32_t k = 0; k < LIBAGX_MDI_MAX_IMM; ++k) {
         /* This word's first bit in the immediate's */
         int32_t at = (int32_t)(32 * w) - (int32_t)(8 * p->imm_offset[k]);

         if (at > -32 && at < 64)
            word |= (uint32_t)(at >= 0 ? bits[k] >> at : bits[k] << -at);
      }

      stub[w] = word;
   }

   for (uint32_t w = 0; w < p->vs_B / 4; ++w) {
      if (w - p->vs_word1_B / 4 >=
          AGX_VDM_STATE_VERTEX_SHADER_WORD_1_G15_LENGTH / 4)
         record[w] = p->vs_state[w];
   }

   uint64_t va = p->stubs + (uint64_t)i * LIBAGX_MDI_STUB_B;
   GLOBAL uint32_t *word1 = record + p->vs_word1_B / 4;
   agx_push(word1, VDM_STATE_VERTEX_SHADER_WORD_1_G15, cfg) {
      cfg.pipeline_hi = agx_g15_pipeline_hi(va);
      cfg.pipeline_lo = agx_g15_pipeline_lo(va);
   }

   return record + p->vs_B / 4;
}

/* No-ops from the index list's end to the record's */
static inline void
libagx_mdi_pad(CONST struct libagx_mdi *p, GLOBAL uint32_t *record)
{
   GLOBAL uint32_t *out = record + (p->vs_B + p->list_B) / 4;
   GLOBAL uint32_t *end = record + p->record_B / 4;

   while (out < end) {
      agx_push(out, VDM_BARRIER, cfg)
         ;
   }
}

/* Draw i's record, the plain forms: args at its GPU address args_va */
static inline void
libagx_mdi_write(CONST struct libagx_mdi *p, uint32_t i, CONST uint32_t *args,
                 uint64_t args_va, GLOBAL uint32_t *record,
                 GLOBAL uint32_t *stub)
{
   GLOBAL uint32_t *out = record;

   if (p->vs_B)
      out = libagx_mdi_write_vs(p, i, args, record, stub);

   struct agx_draw draw =
      p->indexed ? agx_draw_indexed_indirect(
                      args_va, p->index_buffer, p->index_buffer_range_B,
                      (enum agx_index_size)p->index_size, p->restart)
                 : agx_draw_indirect(args_va);

   agx_vdm_draw(out, (enum agx_chip)p->chip, draw,
                (enum agx_primitive)p->topology);
   libagx_mdi_pad(p, record);
}

static inline unsigned
libagx_remap_adj_count(unsigned count, enum mesa_prim prim)
{
   if (prim == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) {
      /* Spec gives formula for # of primitives in a tri strip adj */
      unsigned c4 = count >= 4 ? count - 4 : 0;
      return 3 * (c4 / 2);
   } else if (prim == MESA_PRIM_LINE_STRIP_ADJACENCY) {
      return 2 * (count >= 3 ? count - 3 : 0);
   } else {
      /* Adjacency lists just drop half the vertices. */
      return count / 2;
   }
}
