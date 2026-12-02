/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_NIR_RAY_TRACING_H
#define HK_NIR_RAY_TRACING_H

#include "nir/nir.h"
#include "nir/nir_builder.h"

#include <vulkan/vulkan_core.h>

nir_def *hk_mul_vec3_mat(nir_builder *b, nir_def *vec, nir_def *matrix[],
                         bool translation);

void hk_load_wto_matrix(nir_builder *b, nir_def *instance_addr,
                        nir_def **node_data, nir_def **out);

nir_def *hk_load_vertex_position(nir_builder *b, nir_def *primitive_addr,
                                 uint32_t index);

struct hk_ray_traversal_args;

struct hk_ray_flags {
   nir_def *force_opaque;
   nir_def *force_not_opaque;
   nir_def *terminate_on_first_hit;
   nir_def *no_cull_front;
   nir_def *no_cull_back;
   nir_def *no_cull_opaque;
   nir_def *no_cull_no_opaque;
   nir_def *no_skip_triangles;
   nir_def *no_skip_aabbs;
};

struct hk_leaf_intersection {
   nir_def *node_addr;
   nir_def *primitive_id;
   nir_def *geometry_id_and_flags;
   nir_def *opaque;
};

typedef void (*hk_aabb_intersection_cb)(
   nir_builder *b, struct hk_leaf_intersection *intersection,
   const struct hk_ray_traversal_args *args,
   const struct hk_ray_flags *ray_flags);

struct hk_triangle_intersection {
   struct hk_leaf_intersection base;

   nir_def *t;
   nir_def *frontface;
   nir_def *barycentrics;
};

typedef void (*hk_triangle_intersection_cb)(
   nir_builder *b, struct hk_triangle_intersection *intersection,
   const struct hk_ray_traversal_args *args,
   const struct hk_ray_flags *ray_flags);

struct hk_ray_traversal_vars {
   /* For each accepted hit, tmax will be set to the t value. This allows for
    * automatic intersection culling.
    */
   nir_deref_instr *tmax;

   /* Those variables change when entering and exiting BLASes. */
   nir_deref_instr *origin;
   nir_deref_instr *dir;
   nir_deref_instr *inv_dir;

   /* The base address of the current TLAS/BLAS. */
   nir_deref_instr *bvh_base;

   nir_deref_instr *current_node;

   nir_deref_instr *stack_base;
   nir_deref_instr *stack_ptr;
   nir_deref_instr *stack;

   /* Information about the current instance used for culling. */
   nir_deref_instr *instance_addr;
   nir_deref_instr *sbt_offset_and_flags;
};

struct hk_ray_traversal_args {
   nir_def *root_bvh_base;
   nir_def *flags;
   nir_def *cull_mask;
   nir_def *origin;
   nir_def *tmin;
   nir_def *dir;

   struct hk_ray_traversal_vars vars;

   /* vars.stack's entries */
   unsigned stack_size;

   hk_aabb_intersection_cb aabb_cb;
   hk_triangle_intersection_cb triangle_cb;

   void *data;
};

/* Builds the ray traversal loop and returns whether traversal is incomplete,
 * similar to rayQueryProceedEXT. Traversal will only be considered incomplete,
 * if one of the specified callbacks breaks out of the traversal loop.
 */
nir_def *hk_build_ray_traversal(nir_builder *b,
                                const struct hk_ray_traversal_args *args);

/* How ray queries run: Honeykrisp's walk over its BVH; under hwrt G15's ray
 * unit over its own, in compute shaders (the ray unit's state rides on a
 * compute command), or a miss elsewhere and without the kernel's
 * DRM_ASAHI_FEATURE_RAY_QUERY, since nothing else walks that BVH
 */
enum hk_rq_mode {
   HK_RQ_SOFTWARE,
   HK_RQ_UNIT,
   HK_RQ_MISS,
};

bool hk_nir_lower_ray_queries(struct nir_shader *shader, enum hk_rq_mode mode);

/* The ray query a ray-tracing pipeline's trace is lowered to
 * (hk_nir_rt_pipeline.c, HK_RT_TRACE_QUERY): the query lowering knows it by
 * its name, and on G15's candidate path hands it each candidate while the
 * walk waits (ray_query_buf_size)
 */
#define HK_RT_TRACE_QUERY_NAME "trace.query"
/* The same when the walk meets no box: the pipeline has no intersection
 * shader or skips AABBs, and its flags skip them, so the unit culls every
 * box and G15's candidate path tests triangles alone
 */
#define HK_RT_TRACE_QUERY_TRI_NAME "trace.query.tri"

/* A ray's word 7 for G15's ray unit, from its origin, direction and the
 * structure's bounds (hk_nir_lower_ray_queries.c): the query's, and the
 * object-space copy's in the instance leaf's push (hk_ray_programs.c)
 */
nir_def *hk_nir_ray_word7(nir_builder *b, nir_def *o, nir_def *d,
                          nir_def *bmin, nir_def *bmax, nir_def *options);

/* G15's ray unit's candidate path, the default under hwrt: non-opaque
 * triangles and boxes as candidates, the ray's and the instances' forced
 * opacity and the culls. HK_HWRT_CAND=0 takes the opaque path instead, which
 * forces every triangle opaque and culls every box (a control). In the
 * shader cache's key
 */
bool hk_hwrt_cand(void);

/* A ray-tracing pipeline's traces as ray queries (hk_nir_rt_pipeline.c),
 * which G15's ray unit walks: under hwrt (hwrt true) unless HK_HWRT_PIPE=0,
 * where a trace misses, since the software walk cannot read G15's format;
 * without hwrt only with HK_HWRT_PIPE=1, on the ray query's software walk
 * (a control).
 */
bool hk_hwrt_pipe(bool hwrt);

/* HK_HWRT_ELECT=1: one lane a SIMD group writes the unit's DriverParameters
 * and clique words (hk_nir_lower_ray_queries.c, rq_unit_params). Not in the
 * shader cache's key: an A/B runs with the cache off.
 */
bool hk_hwrt_elect(void);

/* [tr] rt-utable (work/scratch/agents/rt-anyhit-unit.md, sections 8 and 9):
 * HK_TR_UTABLE=1 makes the ray-query window two 16 KiB pages, 4 GiB-aligned
 * as Metal's, the driver table in the first and a user intersection table in
 * the second; every entry of both but the driver programs' is a marker
 * program that logs its start and answers code 1 (hk_ray_programs.c,
 * rp_marker), and the driver programs log theirs. The issuing kernel's
 * operands (hk_nir_lower_ray_queries.c, rq_unit_start):
 *   HK_TR_UTABLE_C=1    C the user table's low 32 bits (default 0)
 *   HK_TR_UTABLE_D=N    D (default 1)
 *   HK_TR_UTABLE_U53=X  the flags, cr4096 23:16 and the Header's 6:1
 *                       (default the driver's)
 *   HK_TR_UTABLE_ID4=1  InstanceData +4 = C, as Metal's kernel stores it
 *                       (agx.intersect.ray %333); the push adds it to the
 *                       token's +0x80 word
 * and the tables:
 *   HK_TR_UTABLE_HDR=1  the user table's first 0x80 bytes Metal's header
 *                       (+0x78 the slot count, 4), not markers
 *   HK_TR_UTABLE_TEX=1  every marker also samples a texture whose table
 *                       and sampler table bases are in registers
 * HK_TR_LEAFOFF=MASK (hk_acceleration_structure.c) gives the quad leaves of
 * the geometries in MASK (0-3) bits 15:8 = 1, Metal's geometry
 * function-table offset 1.
 *
 * The log (rp_tr_log) takes no atomic's result: G15 returns a device
 * atomic's result through the thread-private stack (agx3_stack_size), which
 * a ray program's stub does not give it. Starts counted by kind, page and
 * entry, and by ray (sr105 11:0) and kind, with result-less atomics; a
 * record for each (ray, kind, lane index in the ray's group), its last
 * start's. hk_ray_unit_finish prints them.
 */
struct hk_tr_utable {
   /* cr: HK_TR_UTABLE_CR=1, the markers' stubs back their coordinate
    * registers (specTPR's 41:31), as a compute entry program does
    */
   bool on, c, idata, hdr, tex, cr;
   unsigned d;
   /* HK_TR_UTABLE_ID4: 1 the user table's C, else the value itself (a
    * slot count: 0x80 the window's page 1)
    */
   uint32_t id4;
   int u53;
   /* set by hk_ray_unit_init */
   uint32_t c_val;
   uint64_t log;
};

/* the kinds: a marker, the quad's program, the push, the pop */
#define HK_TR_KINDS       4
#define HK_TR_RAYS        4096
#define HK_TR_LANES       4
/* u32 [kind][page][1025], entry 1024 the page's stray marker */
#define HK_TR_LOG_HIST    0x0
/* u32 [ray][kind] */
#define HK_TR_LOG_CNT     0x10000
/* 64 bytes [ray][kind][lane] */
#define HK_TR_LOG_REC     0x20000
/* a 32-byte texture descriptor, a 32-byte sampler entry, the texels: an
 * RGBA32F row, texel i (100 + i, 200 + i, 300 + i, 400 + i)
 */
#define HK_TR_LOG_TEX     0x430000
#define HK_TR_LOG_SMP     0x430040
#define HK_TR_LOG_TEXELS  0x431000
/* the issuing kernel's own sample of texel 3 (HK_TR_UTABLE_TEX), x and y */
#define HK_TR_LOG_KSAMPLE 0x430100
#define HK_TR_LOG_SIZE    0x440000
/* record word 0: the start's kind in 31:24 (M a marker, P the push, O the
 * pop, Q the quad's program), the table page in 23:16, the entry in 15:0
 * (0xFFFF for a stray marker, one past the distinct ones)
 */
#define HK_TR_TAG(kind, page, entry)                                           \
   (((uint32_t)(kind) << 24) | ((page) << 16) | (entry))

const struct hk_tr_utable *hk_tr_utable(void);
void hk_tr_utable_set(uint32_t c_val, uint64_t log);
bool hk_tr_utable_ksample(struct nir_shader *nir);

/* G15's instance leaf's getters (the ray query's on the unit: instance and
 * custom index, the transforms by column, the object-space ray from the
 * world one); NULL for a value the leaf does not hold
 */
nir_def *hk_nir_g15_instance_value(nir_builder *b, nir_def *leaf,
                                   nir_ray_query_value value, unsigned column,
                                   nir_def *origin, nir_def *direction);

/* A triangle's vertex positions from its G15 quad leaf (the address with the
 * triangle in bit 0), 0 for an address of 0
 */
nir_def *hk_nir_g15_positions(nir_builder *b, nir_def *addr, unsigned column);

/* A quad leaf's triangle tri (0: v0 v1 v2, 1: v2 v1 v3) against a ray in
 * Woop, Benthin and Wald's form (hk_ray_programs.c), the quad program's test:
 * the issuing kernel's candidate test is the same code
 */
struct hk_g15_wbw {
   nir_def *o[3], *s[3], *row[3];
   nir_def *cull_back, *cull_front, *flip;
};

struct hk_g15_tri {
   nir_def *hit, *t, *u, *v, *front, *prim, *geom;
};

void hk_g15_wbw_init(nir_builder *b, nir_def *o, nir_def *d, nir_def *w7,
                     nir_def *header, struct hk_g15_wbw *r);
struct hk_g15_tri hk_g15_tri_test(nir_builder *b, nir_def *leaf, nir_def *tri,
                                  const struct hk_g15_wbw *r, nir_def *tmin,
                                  nir_def *tmax);

/* A box leaf against a ray (inv the direction's reciprocal, FLT_MAX for a
 * zero component), the box program's test and the issuing kernel's: a hit,
 * the entry t (hk_ray_programs.c); its opacity and whether the ray's flags
 * in the Header cull it
 */
struct hk_g15_box {
   nir_def *hit, *t;
};

struct hk_g15_box hk_g15_box_test(nir_builder *b, nir_def *leaf, nir_def *o,
                                  nir_def *inv, nir_def *tmin, nir_def *tmax);
void hk_g15_box_flags(nir_builder *b, nir_def *gw, nir_def *header,
                      nir_def **opaque, nir_def **culled);

/* A ray-tracing pipeline's kernel (hk_nir_rt_pipeline.c) */

/* A group handle: the IDs of its general or closest-hit, any-hit and
 * intersection shaders, 0 for none, and a zero. The shader record follows.
 */
#define HK_RT_HANDLE_SIZE 32

#define HK_RT_UNUSED (~0u)

struct hk_rt_stage {
   nir_shader *nir;
   uint64_t id;
};

/* Indices into hk_rt_kernel_info::stages, or HK_RT_UNUSED */
struct hk_rt_group {
   uint32_t general;
   uint32_t closest_hit;
   uint32_t any_hit;
   uint32_t intersection;
};

struct hk_rt_kernel_info {
   /* One a shader ID */
   const struct hk_rt_stage *stages;
   uint32_t stage_count;

   const struct hk_rt_group *groups;
   uint32_t group_count;

   bool skip_triangles;
   bool skip_aabbs;

   /* How a trace walks: hk's software walk over its own BVH; as a ray
    * query, lowered with the kernel's other queries (hk_hwrt_pipe: on G15's
    * ray unit under hwrt); or not at all, a miss (hwrt with HK_HWRT_PIPE=0:
    * no software walk reads G15's format)
    */
   enum hk_rt_trace {
      HK_RT_TRACE_WALK,
      HK_RT_TRACE_QUERY,
      HK_RT_TRACE_MISS,
   } trace;

   /* The structures are G15's (hwrt): its instance and quad leaves */
   bool g15;

   /* maxPipelineRayRecursionDepth */
   uint32_t max_recursion_depth;
};

/* Whether a pipeline needs the dispatcher (tier 2) rather than one inlined
 * kernel (tier 1): a callable shader that calls or traces, or a closest-hit
 * or miss shader that traces deeper than the first level.
 */
bool hk_nir_rt_needs_dispatcher(const struct hk_rt_kernel_info *info);

/* Tier 1: every stage inlined where it is called */
nir_shader *hk_nir_build_rt_kernel(const nir_shader_compiler_options *options,
                                   const struct hk_rt_kernel_info *info);

/* Tier 2: a loop over the stages split at their calls */
nir_shader *
hk_nir_build_rt_dispatcher(const nir_shader_compiler_options *options,
                           const struct hk_rt_kernel_info *info);

/* The bytes of thread-private stack a stage's frame takes in the dispatcher:
 * its locals, payloads and spills, and a return slot when it calls. The
 * stage's VkShader stack size.
 */
unsigned hk_nir_rt_stage_stack_size(const nir_shader *nir);

/* A ray-tracing stage's hit objects (hk_nir_lower_hit_objects.c), lowered
 * before the stage is inlined or split: a struct of values each, and the
 * intrinsics below for the traces and runs; g15: the structures are G15's
 * (hwrt).
 */
bool hk_nir_lower_hit_objects(nir_shader *nir, bool g15);

/* The kernel's hit state, by load_hit_state_agx and store_hit_state_agx's
 * BASE: what a trace leaves (hit_object_trace_ray_agx) and what the run of a
 * recorded closest-hit or miss shader takes (hit_object_execute_agx), with
 * the ray in the intrinsic's sources. The hit attributes are its last words.
 */
enum hk_hit_state {
   HK_HIT_STATE_HIT,                   /* 1-bit: a hit, not a miss */
   HK_HIT_STATE_INSTANCE_ADDR,         /* 64-bit */
   HK_HIT_STATE_PRIMITIVE_ADDR,        /* 64-bit */
   HK_HIT_STATE_PRIMITIVE_ID,
   HK_HIT_STATE_GEOMETRY_ID_AND_FLAGS,
   HK_HIT_STATE_HIT_KIND,
   HK_HIT_STATE_SBT_INDEX,             /* the hit group's or the miss shader's */
   HK_HIT_STATE_TMAX,
   HK_HIT_STATE_ATTRIB,                /* + i: the hit attributes' word i */
};

#define HK_HIT_ATTRIB_WORDS 8

/* Tier 2: the ray flags' bits that make a trace_ray one of the two above in
 * the traversal's case, cleared there
 */
#define HK_RAY_FLAG_NO_SHADE (1u << 30)
#define HK_RAY_FLAG_REPLAY   (1u << 31)

#endif
