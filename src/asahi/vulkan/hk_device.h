/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "asahi/lib/agx_device.h"
#include "util/rwlock.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_idalloc.h"
#include "util/u_queue.h"
#include "agx_bg_eot.h"
#include "agx_pack.h"
#include "agx_scratch.h"
#include "decode.h"
#include "vk_cmd_queue.h"
#include "vk_dispatch_table.h"

#include "hk_private.h"

#include "hk_descriptor_table.h"
#include "hk_geometry_heap.h"
#include "hk_queue.h"
#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct hk_physical_device;
struct vk_pipeline_cache;

typedef void (*hk_internal_builder_t)(struct nir_builder *b, const void *key);

struct hk_internal_key {
   hk_internal_builder_t builder;
   size_t key_size;
   uint8_t key[];
};

struct hk_internal_shaders {
   simple_mtx_t lock;
   struct hash_table *ht;
};

struct hk_rc_sampler {
   struct agx_sampler_packed key;

   /* Reference count for this hardware sampler, protected by the heap mutex */
   uint16_t refcount;

   /* Index of this hardware sampler in the hardware sampler heap */
   uint16_t index;
};

struct hk_sampler_heap {
   simple_mtx_t lock;

   struct hk_descriptor_table table;

   /* Map of agx_sampler_packed to hk_rc_sampler */
   struct hash_table *ht;
};

/* Results by the hash of their input, up to a size, then cleared */
struct hk_result_cache {
   simple_mtx_t lock;
   struct hash_table *ht;
   size_t bytes;
};

/* The user slots: the driver table's rows 2-111, a slot's entry 8 s + 2 (a
 * quad leaf's), which no driver program takes (spec ray-tracing.md, User
 * intersection functions: slot 2 started its entry; 0x80, in the window's
 * page 1, started nothing). Rows 0 and 1 are D 0's and D 1's.
 */
#define HK_RAY_USER_SLOTS 110
#define HK_RAY_USER_FIRST 2

/*
 * The render pass joins' counts (HK_PERFTEST=rpmstats) (hk_cmd_buffer.c, hk_queue.c): the render
 * passes that may continue the one before them as one render, the joins a
 * submission made, and why the others were refused.
 */
enum hk_rpm {
   /* A pass whose recording allows it to continue the pass before */
   HK_RPM_CANDIDATE,
   /* Of those, ones whose pass before suspended and was resumed with no
    * stream (xrpm: vkd3d-proton ends every pass so) */
   HK_RPM_RESUMED,
   /* A submission ran it with the pass before as one render */
   HK_RPM_JOINED,
   /* Refused at the next pass's start: a barrier between needs memory (the
    * attachments read through memory, a queue transfer), an event wait,
    * another kind of pass (meta, resuming, secondary contents), other
    * attachments or shape, a clear in its background program, a store op of
    * none after a store */
   HK_RPM_BARRIER,
   HK_RPM_EVENT,
   HK_RPM_PASS,
   HK_RPM_TARGETS,
   HK_RPM_CLEAR,
   HK_RPM_STORE_NONE,
   /* Refused at submission: another stream between them, another render
    * shape or the chain's limits, shader stores that the barriers between
    * order, a read of the attachments as input attachments, a resolve into
    * what the earlier passes may read (these last two across command buffers
    * too) */
   HK_RPM_STREAM,
   HK_RPM_STORES,
   HK_RPM_INPUTS,
   HK_RPM_RESOLVES,
   /* xrpm: a barrier between made the attachments' memory available to
    * other accesses inside a render, and the second pass may make them
    * (it does not store each such attachment, or has a feedback loop) */
   HK_RPM_RELEASE,
   /* xrpm, across command buffers: a command buffer's last pass and a later
    * one's first, with no stream between, weighed at submission; joined, or
    * refused for the heads' commands (an event, a stream-less pass that does
    * not end the first, too many barriers), a barrier, the second pass's
    * attachments, shape or ops, or the render shape and shader stores */
   HK_RPM_XCANDIDATE,
   HK_RPM_XJOINED,
   HK_RPM_XHEAD,
   HK_RPM_XBARRIER,
   HK_RPM_XPASS,
   HK_RPM_XSTREAM,
   HK_RPM_XRELEASE,
   /* rpsubset: of the candidates, the passes on some of the targets of the
    * one before; joined, or refused at submission as their shaders may reach
    * what the join leaves unstored until its end */
   HK_RPM_SUBSET,
   HK_RPM_SUBJOINED,
   HK_RPM_SUBREADS,
   HK_RPM_COUNT,
};

/*
 * The fast clears' counts (HK_PERFTEST=cfstats, hk_cmd_buffer.c): the render passes with no
 * draw whose clears ran by compute, their attachments by kind, and why the
 * others kept their render.
 */
enum hk_cf {
   /* A pass dropped, its clears by compute */
   HK_CF_PASSES,
   /* Its attachments: a compressed level's tiles set solid
    * (libagx_fast_clear), an uncompressed one filled (libagx_fill_uint4,
    * HK_PERFTEST=clearfill)
    */
   HK_CF_FAST,
   HK_CF_FILL,
   /* Kept: a stored clear on an uncompressed level (without clearfill), an
    * image of another shape (multisampled, 3D, multi-planar, linear or
    * interchange), another kind of pass (suspending or resuming, secondary
    * contents, a timestamp, a resolve in its end-of-tile program, spilled
    * render targets, compute streams of its own)
    */
   HK_CF_UNCOMPRESSED,
   HK_CF_SHAPE,
   HK_CF_PASS,
   HK_CF_COUNT,
};

struct hk_device {
   struct vk_device vk;
   struct agx_device dev;

   /* Whether a swapchain's memory, or memory shared with another process or
    * API, was ever made (hk_queue_check_status) */
   uint32_t shows;

   /* When a queue was first told that work of its own was lost to another's
    * fault, which the device outlived (os_time_get_nano), 0 if none was */
   int64_t lost_other_ns;

   struct agxdecode_ctx *decode_ctx;

   struct hk_descriptor_table occlusion_queries;
   struct hk_sampler_heap samplers;

   struct vk_meta_device meta;
   struct agx_bg_eot_cache bg_eot;

   struct {
      struct agx_bo *bo;
   } rodata;

   /* HK_ATOMIC64_LOCKS 32-bit locks for 64-bit atomics, zeroed */
   struct agx_bo *atomic64_locks;

   /* HK_G15_ROBUST=store,atomic: the page robust stores and atomics write out
    * of bounds (hk_g15_robust_bind_sink); NULL without them */
   struct agx_bo *g15_rob_sink;

   struct hk_internal_shaders prolog_epilog;
   struct hk_internal_shaders kernels;
   struct hk_api_shader *null_fs;

   /* Indirected for common secondary emulation */
   struct vk_device_dispatch_table cmd_dispatch;

   /* Heap used for GPU-side memory allocation for geometry/tessellation.
    *
    * Control streams accessing the heap must be serialized: only draws take
    * it, and the graphics family has one queue (hk_physical_device.c), whose
    * commands run in order.
    *
    * Made at its first use; it grows and shrinks (hk_geometry_heap.c).
    */
   struct {
      simple_mtx_t lock;

      /* The one that command buffers take */
      struct hk_geometry_heap *current;

      /* A grown one's windows: how many have ended, their length, and the
       * current one's end, 0 when there is nothing to shrink */
      uint32_t window;
      uint64_t window_ns;
      int64_t window_end_ns;

      /* It shrank since it grew last, to be made this large at its next use */
      bool shrunk;
      uint64_t shrunk_B;
   } heap;

   struct {
      struct agx_scratch vs, fs, cs;
      simple_mtx_t lock;
   } scratch;

   /* G15's ray unit under hwrt with the kernel's DRM_ASAHI_FEATURE_RAY_QUERY:
    * the driver table, the state a compute command that uses the unit
    * carries, and the BVH heap, an entry an acceleration structure's tree
    * (hk_ray_unit_init); table and heap NULL without them
    */
   struct {
      struct agx_bo *table;
      /* the driver programs and their stubs (hk_ray_programs.h) */
      struct agx_bo *programs;
      struct drm_asahi_cmd_compute_ray_query state;
      struct agx_bo *heap;
      /* the heap's slots, 0 reserved (none), and those in use */
      simple_mtx_t lock;
      struct util_idalloc slots;
      unsigned live;
      /* the user slots (hk_ray_user_install), a bit each in use, under
       * lock; slot s's entry the table's 8 s + 2
       */
      uint32_t user[DIV_ROUND_UP(HK_RAY_USER_SLOTS, 32)];
   } ray_unit;

   uint64_t perftest;

   /* G15: a resource with GPU addresses of its own exists (a sparse one, a
    * capture-replay buffer). The GPU's caches miss a write made through
    * another address of the same memory, so from then on every compute
    * barrier writes them back and every render invalidates the USC cache as
    * it starts (hk_va_alias_on, hk_va_alias_patch). Set once, never cleared.
    */
   uint32_t va_alias;

   /* Held over the binds of a vkQueueBindSparse */
   simple_mtx_t bind_lock;

   /* Every struct hk_marks's fields, those of images and those whose images are
    * gone; whether the GPU lost work, and the marks right then were mended
    * (hk_marks_submit) */
   struct {
      simple_mtx_t lock;
      struct list_head list, unused;
      bool lost, mended;
   } marks;

   /* HK_PERFTEST=rpmstats: the render passes joined and refused, by
    * enum hk_rpm (hk_cmd_buffer.h), and when they were last printed */
   struct {
      uint64_t count[HK_RPM_COUNT];
      uint64_t printed_ns;
   } rpm;

   /* HK_PERFTEST=cfstats: the passes cleared by compute and kept, by enum
    * hk_cf, and when they were last printed */
   struct {
      uint64_t count[HK_CF_COUNT];
      uint64_t printed_ns;
   } cf;

   /* A pipeline's stages but its last, compiled beside the calling thread
    * (hk_compile_shaders): started at the first pipeline of several stages,
    * busy counting the stages it holds */
   struct {
      struct util_queue queue;
      util_once_flag once;
      bool ok;
      uint32_t busy;
   } compile;

   /* A graphics pipeline's stages, compiled on these threads after its
    * creation returns (hk_compile_shaders_later): started at the first such
    * pipeline. A full queue makes the creating thread wait for room. */
   struct {
      struct util_queue queue;
      util_once_flag once;
      bool ok;

      /* Under lock, the pipelines given to the threads and not compiled yet,
       * and what waits until there is none (hk_colours_job): the thread done
       * with the last one hands it on */
      simple_mtx_t lock;
      uint32_t pending;
      struct list_head parked;
   } later;

   /* Fragment shaders' second variants, with their pipelines' blending in them,
    * compiled at the lowest priority once no pipeline waits to be ready
    * (hk_colours_job) */
   struct {
      struct util_queue queue;
      util_once_flag once;
      bool ok;
   } colours;

   struct {
      struct u_rwlock lock;
      struct util_dynarray list;
      struct util_dynarray counts;
   } external_bos;

   /* The live sparse buffers by address (hk_find_sparse_range), kept for
    * VK_EXT_descriptor_heap alone */
   struct {
      struct u_rwlock lock;
      struct rb_tree tree;
      uint32_t count;
   } sparse_buffers;

   /* Results by the hash of their input (hk_shader.c): the backend's
    * (hk_compile_nir) and the stages lowered (hk_compile_shaders) */
   struct hk_result_cache backend_cache, lower_cache;
};

VK_DEFINE_HANDLE_CASTS(hk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

enum hk_perftest {
   HK_PERF_NOTESS = BITFIELD_BIT(0),
   HK_PERF_NOBORDER = BITFIELD_BIT(1),
   HK_PERF_NOBARRIER = BITFIELD_BIT(2),
   HK_PERF_BATCH = BITFIELD_BIT(3),
   HK_PERF_NOROBUST = BITFIELD_BIT(4),
   HK_PERF_NOBATCH = BITFIELD_BIT(5),
   HK_PERF_NOEOTRESOLVE = BITFIELD_BIT(6),
   HK_PERF_NOSLC = BITFIELD_BIT(7),
   HK_PERF_HOSTBARRIER = BITFIELD_BIT(8),
   HK_PERF_ALLEXT = BITFIELD_BIT(9),
   HK_PERF_NOOVERLAP = BITFIELD_BIT(10),
   HK_PERF_ZSSTORE = BITFIELD_BIT(11),
   HK_PERF_IMGCHAIN = BITFIELD_BIT(12),
   HK_PERF_SWTESS = BITFIELD_BIT(13),
   HK_PERF_HWTESS32 = BITFIELD_BIT(14),
   /* Not an option: on G15 unless swtess is set */
   HK_PERF_HWTESS = BITFIELD_BIT(15),
   HK_PERF_SERIALCOMPILE = BITFIELD_BIT(16),
   HK_PERF_NOBACKENDCACHE = BITFIELD_BIT(17),
   HK_PERF_NOLOWERCACHE = BITFIELD_BIT(18),
   HK_PERF_SYNCCOMPILE = BITFIELD_BIT(19),
   HK_PERF_SWMESH = BITFIELD_BIT(20),
   /* Not an option: on G15 unless swmesh is set */
   HK_PERF_HWMESH = BITFIELD_BIT(21),
   HK_PERF_CDMSERIAL = BITFIELD_BIT(22),
   HK_PERF_NOUPDATE = BITFIELD_BIT(23),
   HK_PERF_NOCHAIN = BITFIELD_BIT(24),
   HK_PERF_NOAHUNIT = BITFIELD_BIT(25),
   HK_PERF_TRI1 = BITFIELD_BIT(26),
   HK_PERF_INSTCULL = BITFIELD_BIT(27),
   HK_PERF_VARCLAMP = BITFIELD_BIT(28),
   HK_PERF_NORPMERGE = BITFIELD_BIT(29),
   HK_PERF_RPMSTATS = BITFIELD_BIT(30),
   HK_PERF_CLEARFILL = BITFIELD64_BIT(31),
   HK_PERF_NOCLEARFAST = BITFIELD64_BIT(32),
   HK_PERF_CFSTATS = BITFIELD64_BIT(33),
   HK_PERF_NORPMERGE2 = BITFIELD64_BIT(34),
   HK_PERF_HEADWAIT = BITFIELD64_BIT(35),
   HK_PERF_NOMFCOMP = BITFIELD64_BIT(36),
   HK_PERF_NOXRPMERGE = BITFIELD64_BIT(37),
   HK_PERF_AHULOOP = BITFIELD64_BIT(38),
   HK_PERF_AHUSTATS = BITFIELD64_BIT(39),
   HK_PERF_CDMWB = BITFIELD64_BIT(40),
   HK_PERF_CDMSTATS = BITFIELD64_BIT(41),
   HK_PERF_KEEPVARY = BITFIELD64_BIT(42),
   HK_PERF_NOTRISUB = BITFIELD64_BIT(43),
   HK_PERF_NODESCHEAP = BITFIELD64_BIT(45),
   HK_PERF_NOREGROUP = BITFIELD64_BIT(46),
   HK_PERF_DEPWAIT = BITFIELD64_BIT(47),
   HK_PERF_NOGATHERCAP = BITFIELD64_BIT(48),
   HK_PERF_NOSTCOMP = BITFIELD64_BIT(49),
   HK_PERF_STCOMPALL = BITFIELD64_BIT(50),
   HK_PERF_CLEARWAIT = BITFIELD64_BIT(51),
   HK_PERF_NOSEMDEP = BITFIELD64_BIT(52),
   HK_PERF_NOPREBATCH = BITFIELD64_BIT(53),
   HK_PERF_NOPREPACK = BITFIELD64_BIT(54),
   HK_PERF_NORPSUBSET = BITFIELD64_BIT(55),
   HK_PERF_BLENDMAIN = BITFIELD64_BIT(56),
   HK_PERF_NOBLENDMAIN = BITFIELD64_BIT(57),
   HK_PERF_NOTESSMERGE = BITFIELD64_BIT(58),
   HK_PERF_NOFILLWIDE = BITFIELD64_BIT(59),
};

/* HK_PERF(dev, A | HK_PERF_B): either */
#define HK_PERF(dev, flags) unlikely((dev)->perftest &(HK_PERF_##flags))

/* The options that change the code compiled, part of the shader cache's key:
 * a shader compiled under one is never loaded under another */
#define HK_PERF_SHADER_CODE                                                    \
   (HK_PERF_NOBORDER | HK_PERF_NOROBUST | HK_PERF_HWTESS | HK_PERF_HWTESS32)

/* HK_PERFTEST, with the driconf options and the defaults that set its bits */
uint64_t hk_parse_perftest(const struct hk_physical_device *pdev);

void hk_va_alias_on(struct hk_device *dev);

/* HK_PERFTEST as the process's environment gives it, for code that has only
 * an agx_device at hand (hk_can_compress) */
uint64_t hk_perftest_env(void);

static inline struct hk_physical_device *
hk_device_physical(struct hk_device *dev)
{
   return (struct hk_physical_device *)dev->vk.physical;
}

VkResult hk_device_init_meta(struct hk_device *dev);
void hk_device_init_accel_struct(struct hk_device *dev);
VkResult hk_ray_unit_init(struct hk_device *dev);

/* G15's ray-unit driver programs (hk_ray_programs.c) */
enum hk_ray_program {
   HK_RAY_PROGRAM_MISS,
   HK_RAY_PROGRAM_PUSH,
   HK_RAY_PROGRAM_POP,
   HK_RAY_PROGRAM_QUAD,
   /* the box leaf's, on the candidate path only */
   HK_RAY_PROGRAM_BOX,
   HK_RAY_PROGRAMS,
};

struct agx_shader_part;
void hk_ray_program_compile(struct hk_device *dev, enum hk_ray_program p,
                            struct agx_shader_part *bin);

/* A ray-tracing pipeline's user slot (hk_acceleration_structure.c): the unit
 * starts the table's entry 8 slot + 2 at a quad leaf it does not take
 * as opaque, slot the token's +0x80 word (the push's: the record's
 * InstanceData +4) plus the leaf's bits 15:8 (spec ray-tracing.md, User
 * intersection functions). The slots are rows of the driver table; bo holds
 * the program and its stub. The kernel reads its slot from the root table
 * (rt_user), so it and the program are cached together.
 */
struct hk_ray_user {
   struct agx_bo *bo;
   uint16_t slot;

   /* The program, and the coordinate registers its stub backs */
   void *code;
   uint32_t code_size, cr_count;
};

/* Whether pipelines run their any-hits in a slot's program */
bool hk_ray_user_enabled(const struct hk_device *dev);
bool hk_ray_user_install(struct hk_device *dev, struct hk_ray_user *u);
void hk_ray_user_release(struct hk_device *dev, struct hk_ray_user *u);
void hk_ray_unit_finish(struct hk_device *dev);
void hk_device_finish_meta(struct hk_device *dev);

VkResult hk_sampler_heap_add(struct hk_device *dev,
                             struct agx_sampler_packed desc,
                             struct hk_rc_sampler **out);

void hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc);

/* Lets go of a grown geometry heap that is no longer needed, at a submission */
static inline void
hk_geometry_heap_trim(struct hk_device *dev)
{
   if (unlikely(p_atomic_read(&dev->heap.window_end_ns)))
      hk_geometry_heap_end_window(dev);
}

static inline struct agx_scratch *
hk_device_scratch(struct hk_device *dev, mesa_shader_stage stage)
{
   /* One base for the whole vertex pipeline: the render job's helper takes
    * the vs pool's (hk_queue.c), whatever the stage, so every vertex-family
    * stage allocates from it. A tessellation evaluation shader's ray-query
    * walk allocates from the cs pool and reads the walk's state back from
    * the vs pool's (zero), as the dEQP ray_query builtin tese cases saw.
    */
   switch (stage) {
   case MESA_SHADER_FRAGMENT:
      return &dev->scratch.fs;
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_TESS_EVAL:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_TASK:
   case MESA_SHADER_MESH:
      return &dev->scratch.vs;
   default:
      return &dev->scratch.cs;
   }
}

static inline void
hk_device_alloc_scratch(struct hk_device *dev, mesa_shader_stage stage,
                        unsigned size)
{
   struct agx_scratch *scratch = hk_device_scratch(dev, stage);

   /* It only grows, and a submission takes its buffer under the lock, so after
    * the growth of whoever wrote this size.
    */
   if (size <= p_atomic_read_relaxed(&scratch->size_dwords))
      return;

   simple_mtx_lock(&dev->scratch.lock);
   agx_scratch_alloc(scratch, size, 0);
   simple_mtx_unlock(&dev->scratch.lock);
}
