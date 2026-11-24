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

/* [tr] HK_HWRT_TRACE (hk_ray_unit_init): the trace buffer's VA, 0 without;
 * the driver programs' records a program HK_RAY_TRACE_PROG apart, each a
 * ray's (slot x 4 + its group lane, 32 B), the queries' after them, an
 * invocation's 32 B. The shaders take the VA as an immediate: the shader
 * cache must be off while it is set.
 */
extern uint64_t hk_hwrt_trace_va;
#define HK_RAY_TRACE_PROG  0x80000
#define HK_RAY_TRACE_QUERY (4 * HK_RAY_TRACE_PROG)
/* [tr] a query's ray read back before intersect_ray, an invocation's 16 B:
 * tmax and word 7 through the register base (build 13's form), tmax through
 * build 12's (offset 0x8018), and a mark
 */
#define HK_RAY_TRACE_QUERY2 (HK_RAY_TRACE_QUERY + 4096 * 32)
#define HK_RAY_TRACE_SIZE   (HK_RAY_TRACE_QUERY2 + 4096 * 16)

/* A ray's word 7 for G15's ray unit, from its origin, direction and the
 * structure's bounds (hk_nir_lower_ray_queries.c): the query's, and the
 * object-space copy's in the instance leaf's push (hk_ray_programs.c)
 */
nir_def *hk_nir_ray_word7(nir_builder *b, nir_def *o, nir_def *d,
                          nir_def *bmin, nir_def *bmax, nir_def *options);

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

#endif
