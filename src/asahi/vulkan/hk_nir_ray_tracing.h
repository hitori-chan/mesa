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
/* The same when the any-hits run in a user slot's program too
 * (HK_RQ_USER_FLAG): nothing is handed back, so the first proceed walks to
 * the end
 */
#define HK_RT_TRACE_QUERY_USER_NAME "trace.query.user"

/* A ray's word 7 for G15's ray unit, from its origin, direction and the
 * structure's bounds (hk_nir_lower_ray_queries.c): the query's, and the
 * object-space copy's in the instance leaf's push (hk_ray_programs.c)
 */
nir_def *hk_nir_ray_word7(nir_builder *b, nir_def *o, nir_def *d,
                          nir_def *bmin, nir_def *bmax, nir_def *options);

/* Its first part, what the push's test of the instance's box also reads: the
 * origin less the bounds' corners, and reach, how far the bounds' far corner
 * is from the origin: along kz, plus the farther of the other two axes
 */
struct hk_ray_axes {
   nir_def *y, *z, *kz, *lo[3], *hi[3], *reach;
};

struct hk_ray_axes hk_nir_ray_axes(nir_builder *b, nir_def *o, nir_def *d,
                                   nir_def *bmin, nir_def *bmax);
nir_def *hk_nir_ray_axes_word7(nir_builder *b, const struct hk_ray_axes *a,
                               nir_def *d, nir_def *options);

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
 * and clique words (hk_nir_lower_ray_queries.c, rq_unit_params). In the
 * shader cache's key.
 */
bool hk_hwrt_elect(void);

/* HK_HWRT_CLIQUE=1: intersect_ray's D is Metal's, 0x0FE00000 with the
 * instanced variant's bit 0, where it is 1 without it: its high half is the
 * mask that takes a slot to its clique's first (Metal's kernels' and t8's
 * u62; spec ray-tracing.md, The uniforms), which the unit may read too (not
 * known). In the shader cache's key.
 */
bool hk_hwrt_clique(void);

/* The threads a core keeps of a kernel that issues the unit's walk
 * (hk_shader.c, hk_hwrt_shared_pad), 0 for no cap: HK_HWRT_CAP, 1,024 without
 * it. In the shader cache's key when it is not 1,024.
 */
#define HK_HWRT_CAP 1024
unsigned hk_hwrt_cap(void);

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

/* A non-opaque hit in a user-slot program (hk_ray_user_quad): t, the
 * barycentrics, the primitive and geometry IDs, the front face, the quad
 * leaf with the triangle in bit 0, the instance leaf, the ray's tmin, the
 * world ray and the trace's HK_RAY_USER_DATA words
 */
/* A pipeline trace with a user slot (build_walk_query): bits past Vulkan's
 * in its query's ray flags, 24 set, the trace's SBT record offset in 19:16
 * and stride in 23:20, which rq_unit_start puts in the record
 * (HK_RAY_USER_DATA), the slot (load_rt_user_agx) in InstanceData +4
 */
#define HK_RQ_USER_FLAG (1u << 24)

struct hk_ray_user_hit {
   nir_def *t, *u, *v, *prim, *geom, *front;
   nir_def *leaf, *inst, *tmin, *origin, *dir, *udata;
};

/* The pipeline's any-hit on a hit: accept and terminate, booleans */
typedef void (*hk_ray_user_hit_fn)(nir_builder *b, void *data,
                                   const struct hk_ray_user_hit *hit,
                                   nir_def **accept, nir_def **terminate);

void hk_ray_user_quad(nir_builder *b, hk_ray_user_hit_fn hit_fn, void *data);

/* The SCS address of word w of a ray's payload (HK_RAY_PAYLOAD), ray its
 * 12-bit ID: a program's sr105 & 0xfff, the issuing kernel's sr106
 */
nir_def *hk_ray_payload_addr(nir_builder *b, nir_def *ray, unsigned w);
bool hk_ray_user_lower_uniforms(nir_shader *nir);
struct hk_device;
struct agx_shader_part;
const char *hk_ray_user_compile(struct hk_device *dev, nir_shader *nir,
                                struct agx_shader_part *bin);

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

   /* Whether the pipeline has a user-slot program (hk_ray_user_install): its
    * traces' any-hits run there, in the slot it holds (load_rt_user_agx),
    * and the kernel has none
    */
   bool ray_user;

   /* With a program, the payload words its program reads or writes, which the
    * trace copies to the ray's SCS payload before the walk (in), and those
    * it writes, copied back after it (out): a bit a 32-bit word
    */
   uint8_t ray_payload_in, ray_payload_out;
};

/* Whether a pipeline needs the dispatcher (tier 2) rather than one inlined
 * kernel (tier 1): a callable shader that calls or traces, or a closest-hit
 * or miss shader that traces deeper than the first level.
 */
bool hk_nir_rt_needs_dispatcher(const struct hk_rt_kernel_info *info);

/* Why a pipeline's any-hits cannot run in a user slot's program, or NULL */
const char *hk_nir_rt_user_refusal(const struct hk_rt_kernel_info *info);

/* The user slot's program: the quad leaf's test with the any-hits inlined,
 * their payload the ray's in SCS. NULL and why when it cannot be built; else
 * the payload words it reads or writes and those it writes (in, out).
 */
nir_shader *hk_nir_build_rt_user_program(const nir_shader_compiler_options *options,
                                         const struct hk_rt_kernel_info *info,
                                         uint8_t *payload_in,
                                         uint8_t *payload_out,
                                         const char **why);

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
