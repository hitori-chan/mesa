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

/* [tr] HK_HWRT_TRACE (hk_ray_unit_init): the trace buffer's VA, 0 without;
 * the driver programs' records a program HK_RAY_TRACE_PROG apart, each a
 * ray's (slot x 4 + its group lane, 32 B), the queries' after them, an
 * invocation's 32 B. The shaders take the VA as an immediate: the shader
 * cache must be off while it is set.
 */
extern uint64_t hk_hwrt_trace_va;
#define HK_RAY_TRACE_PROG  0x80000
#define HK_RAY_TRACE_QUERY (5 * HK_RAY_TRACE_PROG)
/* [tr] a query's ray read back before intersect_ray, an invocation's 16 B:
 * tmax and word 7 through the register base (build 13's form), tmax through
 * build 12's (offset 0x8018), and a mark
 */
#define HK_RAY_TRACE_QUERY2 (HK_RAY_TRACE_QUERY + 4096 * 32)
/* [tr] the candidate path's issue, an invocation's 32 B: a mark (0x5c00 <<
 * 16 | HK_HWRT_CANDX), the record's SCS address, the Header stored, the
 * Header read back before intersect_ray; the ray's tmax and InstanceData
 * read back then, the word read right after intersect_ray (~0 without), and
 * at the walk's end the push's record's first word for the slot (its starts
 * so far: 0 while the walk had reached no instance)
 */
#define HK_RAY_TRACE_QUERY3 (HK_RAY_TRACE_QUERY2 + 4096 * 16)
/* [tr] what the push read, a ray and group lane's 16 B (slot x 4 + lane):
 * the Header (~0 when it skipped the instance), InstanceData, the world
 * ray's tmax (+0x18) and the record's SCS address
 */
#define HK_RAY_TRACE_PUSH2  (HK_RAY_TRACE_QUERY3 + 4096 * 32)
/* [tr] walks left in the unit (hwrt-pipe blocker 3): word 0 the shader's
 * terminates (or accept-firsts after a confirm) that left a walk suspended,
 * word 1 the issues on a slot so left, then a slot's word (1 while its walk
 * is left) from +64
 */
#define HK_RAY_TRACE_LEFT   (HK_RAY_TRACE_PUSH2 + 4096 * 4 * 16)
#define HK_RAY_TRACE_SIZE   (HK_RAY_TRACE_LEFT + 64 + 4096 * 4)

/* [tr] HK_HWRT_HIST=1 (hk_ray_unit_init): the histograms' VA, 0 without, an
 * immediate in the shaders (the shader cache off). In 32-bit words: each
 * driver program's (HK_RAY_HIST_PROG apart) launches by their active lanes
 * (0-32) and its lanes by their ray's leaf count (40-47, 7 for 7 or more);
 * the queries' (HK_RAY_HIST_QUERY): the bit-62 loop's resumes, lanes (2),
 * and the SIMD groups at intersect_ray by their active lanes (3-35). Printed
 * as the device ends.
 */
extern uint64_t hk_hwrt_hist_va;
#define HK_RAY_HIST_PROG   64
#define HK_RAY_HIST_QUERY  (5 * HK_RAY_HIST_PROG)
#define HK_RAY_HIST_SIZE   (4 * (HK_RAY_HIST_QUERY + 64))

/* [tr] one atomic a SIMD group: word + the group's active lanes, + 1 */
static inline void
hk_nir_hist_by_lanes(nir_builder *b, unsigned word)
{
   if (!hk_hwrt_hist_va)
      return;
   nir_def *n = nir_bit_count(b, nir_ballot(b, 1, 32, nir_imm_true(b)));
   nir_push_if(b, nir_elect(b, 1));
   {
      nir_def *at = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, n, 4)),
                                 hk_hwrt_hist_va + 4 * word);
      nir_global_atomic(b, 32, at, nir_imm_int(b, 1),
                        .atomic_op = nir_atomic_op_iadd);
   }
   nir_pop_if(b, NULL);
}

/* [tr] one atomic a SIMD group: word + the lanes where cond holds */
static inline void
hk_nir_hist_count(nir_builder *b, unsigned word, nir_def *cond)
{
   if (!hk_hwrt_hist_va)
      return;
   nir_def *n = nir_bit_count(b, nir_ballot(b, 1, 32, cond));
   nir_push_if(b, nir_elect(b, 1));
   {
      nir_global_atomic(b, 32, nir_imm_int64(b, hk_hwrt_hist_va + 4 * word),
                        n, .atomic_op = nir_atomic_op_iadd);
   }
   nir_pop_if(b, NULL);
}

/* [tr] HK_HWRT_CAND_PROG=N: the candidate path's programs apart from its
 * kernel (HK_HWRT_CAND): bit 0 its push, bit 1 its quad program; unset,
 * HK_HWRT_CAND's (hk_ray_programs.c)
 */
bool hk_hwrt_cand_prog(unsigned bit);

/* [tr] HK_HWRT_CANDX=N: build 4's candidate kernel back a piece at a time
 * (hk_nir_lower_ray_queries.c): bit 0 its hand-back word cleared by 4-byte
 * stores, bit 1 no read right after intersect_ray and continue_ray (the
 * loop reads the word at its top); 3 is build 4's kernel. Build 2's flags
 * a piece at a time: bit 2 without u53 bit 5, bit 3 without bit 0 (12:
 * build 1's u53 16), bit 5 untraced the Header read back and stored again
 * before intersect_ray (the issue record's read). Build 2's back: bit 6 the
 * single opacity culls in u53; bit 7 (the release at each walk's end) is
 * gone since build 5's buffer, and bit 0 holds only at the walk's start.
 * Build 3's back: bit 4 the push's reply with the instance's forced opacity
 * in flags 1:0 (Apple's). Build 6's controls: bit 8 u53 bit 4 always (build
 * 5's: every box culled in the unit), bit 9 skip triangles without u53's
 * 0x0C.
 * AGX_G15_RAYWAIT=0 (agx_pack3.c) drops the wait after intersect_ray and
 * continue_ray. Not in the shader cache's key: the cache off
 * (MESA_SHADER_CACHE_DISABLE=true)
 */
bool hk_hwrt_candx(unsigned bit);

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

/* HK_HWRT_PIPE=1: a ray-tracing pipeline's traces as ray queries
 * (hk_nir_rt_pipeline.c), so G15's ray unit walks them under hwrt; without
 * hwrt the ray query's software walk (a control). Not the default: the
 * unit's walk has not run a pipeline. Under hwrt without it a trace misses,
 * since the software walk cannot read G15's format.
 */
bool hk_hwrt_pipe(void);

/* HK_HWRT_ELECT=1: one lane a SIMD group writes the unit's DriverParameters
 * and clique words (hk_nir_lower_ray_queries.c, rq_unit_params). Not in the
 * shader cache's key: an A/B runs with the cache off.
 */
bool hk_hwrt_elect(void);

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
    * query, lowered with the kernel's other queries (HK_HWRT_PIPE: on G15's
    * ray unit under hwrt); or not at all, a miss (hwrt without
    * HK_HWRT_PIPE: no software walk reads G15's format)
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
