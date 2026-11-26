/*
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <float.h>

#include "bvh/hk_bvh_defines.h"
#include "bvh/hk_bvh_g15.h"
#include "util/os_misc.h"
#include "util/u_math.h"
#include "hk_nir_ray_tracing.h"

#include "spirv/spirv.h"

#include "util/hash_table.h"

typedef struct {
   nir_variable *variable;
   unsigned array_length;
} rq_variable;

static rq_variable *
rq_variable_create(void *ctx, nir_shader *shader, unsigned array_length,
                   const struct glsl_type *type, const char *name)
{
   rq_variable *result = ralloc(ctx, rq_variable);
   result->array_length = array_length;

   const struct glsl_type *variable_type = type;
   if (array_length != 1)
      variable_type =
         glsl_array_type(type, array_length, glsl_get_explicit_stride(type));

   result->variable =
      nir_variable_create(shader, nir_var_shader_temp, variable_type, name);

   return result;
}

static nir_def *
nir_load_array(nir_builder *b, nir_variable *array, nir_def *index)
{
   return nir_load_deref(
      b, nir_build_deref_array(b, nir_build_deref_var(b, array), index));
}

static void
nir_store_array(nir_builder *b, nir_variable *array, nir_def *index,
                nir_def *value, unsigned writemask)
{
   nir_store_deref(
      b, nir_build_deref_array(b, nir_build_deref_var(b, array), index), value,
      writemask);
}

static nir_deref_instr *
rq_deref_var(nir_builder *b, nir_def *index, rq_variable *var)
{
   if (var->array_length == 1)
      return nir_build_deref_var(b, var->variable);

   return nir_build_deref_array(b, nir_build_deref_var(b, var->variable),
                                index);
}

static nir_def *
rq_load_var(nir_builder *b, nir_def *index, rq_variable *var)
{
   if (var->array_length == 1)
      return nir_load_var(b, var->variable);

   return nir_load_array(b, var->variable, index);
}

static void
rq_store_var(nir_builder *b, nir_def *index, rq_variable *var, nir_def *value,
             unsigned writemask)
{
   if (var->array_length == 1) {
      nir_store_var(b, var->variable, value, writemask);
   } else {
      nir_store_array(b, var->variable, index, value, writemask);
   }
}

static void
rq_copy_var(nir_builder *b, nir_def *index, rq_variable *dst, rq_variable *src,
            unsigned mask)
{
   rq_store_var(b, index, dst, rq_load_var(b, index, src), mask);
}

static nir_def *
rq_load_array(nir_builder *b, nir_def *index, rq_variable *var,
              nir_def *array_index)
{
   if (var->array_length == 1)
      return nir_load_array(b, var->variable, array_index);

   return nir_load_deref(
      b,
      nir_build_deref_array(
         b,
         nir_build_deref_array(b, nir_build_deref_var(b, var->variable), index),
         array_index));
}

static void
rq_store_array(nir_builder *b, nir_def *index, rq_variable *var,
               nir_def *array_index, nir_def *value, unsigned writemask)
{
   if (var->array_length == 1) {
      nir_store_array(b, var->variable, array_index, value, writemask);
   } else {
      nir_store_deref(b,
                      nir_build_deref_array(
                         b,
                         nir_build_deref_array(
                            b, nir_build_deref_var(b, var->variable), index),
                         array_index),
                      value, writemask);
   }
}

struct ray_query_traversal_vars {
   rq_variable *origin;
   rq_variable *direction;

   rq_variable *bvh_base;
   rq_variable *current_node;

   rq_variable *stack_base;
   rq_variable *stack_ptr;
   rq_variable *stack;

   /* The stack's entries */
   unsigned stack_size;
};

struct ray_query_intersection_vars {
   rq_variable *primitive_addr;
   rq_variable *primitive_id;
   rq_variable *geometry_id_and_flags;
   rq_variable *instance_addr;
   rq_variable *intersection_type;
   rq_variable *opaque;
   rq_variable *frontface;
   rq_variable *sbt_offset_and_flags;
   rq_variable *barycentrics;
   rq_variable *t;
};

struct ray_query_vars {
   rq_variable *root_bvh_base;
   rq_variable *flags;
   rq_variable *cull_mask;
   rq_variable *origin;
   rq_variable *tmin;
   rq_variable *direction;

   rq_variable *incomplete;

   /* G15's candidate path (HK_HWRT_CAND): the walk's state in the unit
    * (enum rq_unit_state), the next of the triangles handed back and their
    * count (two a leaf), the slot's epoch at the walk's start (the shader's
    * epoch counts every start in the invocation: another query's start takes
    * the slot), the last hand-back's key (its first leaf and instance), the
    * resumes
    */
   bool cand;
   nir_variable *epoch;
   rq_variable *unit_state;
   rq_variable *hb_next;
   rq_variable *hb_count;
   rq_variable *unit_epoch;
   rq_variable *hb_last;
   rq_variable *resumes;
   /* the buffer of candidates (lower_rq_proceed_unit_cand): buf_size
    * entries of two uvec4 (t, u, v, the primitive ID; the geometry ID with
    * front facing in bit 31, the low words of the primitive's address, the
    * triangle in bit 0, and of the instance leaf's, their bits 47:32), their
    * count and the next to hand on
    */
   unsigned buf_size;
   rq_variable *buf_count;
   rq_variable *buf_next;
   rq_variable *buf;

   struct ray_query_intersection_vars closest;
   struct ray_query_intersection_vars candidate;

   struct ray_query_traversal_vars trav;
};

#define VAR_NAME(name)                                                         \
   strcat(strcpy(ralloc_size(ctx, strlen(base_name) + strlen(name) + 1),       \
                 base_name),                                                   \
          name)

static struct ray_query_traversal_vars
init_ray_query_traversal_vars(void *ctx, nir_shader *shader,
                              unsigned array_length, unsigned stack_size,
                              const char *base_name)
{
   struct ray_query_traversal_vars result;

   const struct glsl_type *vec3_type = glsl_vector_type(GLSL_TYPE_FLOAT, 3);

   result.origin = rq_variable_create(ctx, shader, array_length, vec3_type,
                                      VAR_NAME("_origin"));
   result.direction = rq_variable_create(ctx, shader, array_length, vec3_type,
                                         VAR_NAME("_direction"));

   result.bvh_base = rq_variable_create(
      ctx, shader, array_length, glsl_uint64_t_type(), VAR_NAME("_bvh_base"));
   result.current_node = rq_variable_create(
      ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_current_node"));
   result.stack_base = rq_variable_create(
      ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_stack_base"));
   result.stack_ptr = rq_variable_create(
      ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_stack_ptr"));
   result.stack = rq_variable_create(
      ctx, shader, array_length,
      glsl_array_type(glsl_uint_type(), stack_size, 0), VAR_NAME("_stack"));
   result.stack_size = stack_size;
   return result;
}

static struct ray_query_intersection_vars
init_ray_query_intersection_vars(void *ctx, nir_shader *shader,
                                 unsigned array_length, const char *base_name)
{
   struct ray_query_intersection_vars result;

   const struct glsl_type *vec2_type = glsl_vector_type(GLSL_TYPE_FLOAT, 2);

   result.primitive_addr =
      rq_variable_create(ctx, shader, array_length, glsl_uint64_t_type(),
                         VAR_NAME("_primitive_addr"));
   result.primitive_id = rq_variable_create(
      ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_primitive_id"));
   result.geometry_id_and_flags =
      rq_variable_create(ctx, shader, array_length, glsl_uint_type(),
                         VAR_NAME("_geometry_id_and_flags"));
   result.instance_addr =
      rq_variable_create(ctx, shader, array_length, glsl_uint64_t_type(),
                         VAR_NAME("_instance_addr"));
   result.intersection_type =
      rq_variable_create(ctx, shader, array_length, glsl_uint_type(),
                         VAR_NAME("_intersection_type"));
   result.opaque = rq_variable_create(ctx, shader, array_length,
                                      glsl_bool_type(), VAR_NAME("_opaque"));
   result.frontface = rq_variable_create(
      ctx, shader, array_length, glsl_bool_type(), VAR_NAME("_frontface"));
   result.sbt_offset_and_flags =
      rq_variable_create(ctx, shader, array_length, glsl_uint_type(),
                         VAR_NAME("_sbt_offset_and_flags"));
   result.barycentrics = rq_variable_create(
      ctx, shader, array_length, vec2_type, VAR_NAME("_barycentrics"));
   result.t = rq_variable_create(ctx, shader, array_length, glsl_float_type(),
                                 VAR_NAME("_t"));

   return result;
}

static void
init_ray_query_vars(nir_shader *shader, unsigned array_length,
                    unsigned stack_size, struct ray_query_vars *dst,
                    const char *base_name, nir_variable *epoch,
                    unsigned buf_size)
{
   void *ctx = dst;
   const struct glsl_type *vec3_type = glsl_vector_type(GLSL_TYPE_FLOAT, 3);

   dst->root_bvh_base =
      rq_variable_create(dst, shader, array_length, glsl_uint64_t_type(),
                         VAR_NAME("_root_bvh_base"));
   dst->flags = rq_variable_create(dst, shader, array_length, glsl_uint_type(),
                                   VAR_NAME("_flags"));
   dst->cull_mask = rq_variable_create(
      dst, shader, array_length, glsl_uint_type(), VAR_NAME("_cull_mask"));
   dst->origin = rq_variable_create(dst, shader, array_length, vec3_type,
                                    VAR_NAME("_origin"));
   dst->tmin = rq_variable_create(dst, shader, array_length, glsl_float_type(),
                                  VAR_NAME("_tmin"));
   dst->direction = rq_variable_create(dst, shader, array_length, vec3_type,
                                       VAR_NAME("_direction"));

   dst->incomplete = rq_variable_create(
      dst, shader, array_length, glsl_bool_type(), VAR_NAME("_incomplete"));

   dst->closest = init_ray_query_intersection_vars(dst, shader, array_length,
                                                   VAR_NAME("_closest"));
   dst->candidate = init_ray_query_intersection_vars(dst, shader, array_length,
                                                     VAR_NAME("_candidate"));

   dst->trav = init_ray_query_traversal_vars(dst, shader, array_length,
                                             stack_size, VAR_NAME("_top"));

   dst->cand = epoch != NULL;
   dst->epoch = epoch;
   if (dst->cand) {
      const struct glsl_type *u = glsl_uint_type();
      dst->unit_state = rq_variable_create(dst, shader, array_length, u,
                                           VAR_NAME("_unit_state"));
      dst->hb_next = rq_variable_create(dst, shader, array_length, u,
                                        VAR_NAME("_hb_next"));
      dst->hb_count = rq_variable_create(dst, shader, array_length, u,
                                         VAR_NAME("_hb_count"));
      dst->unit_epoch = rq_variable_create(dst, shader, array_length, u,
                                           VAR_NAME("_unit_epoch"));
      dst->hb_last = rq_variable_create(dst, shader, array_length, u,
                                        VAR_NAME("_hb_last"));
      dst->resumes = rq_variable_create(dst, shader, array_length, u,
                                        VAR_NAME("_resumes"));
      dst->buf_size = buf_size;
      dst->buf_count = rq_variable_create(dst, shader, array_length, u,
                                          VAR_NAME("_buf_count"));
      dst->buf_next = rq_variable_create(dst, shader, array_length, u,
                                         VAR_NAME("_buf_next"));
      /* one uvec4 past the entries: above 256 B, so that the compiler puts
       * it in scratch (nir_lower_vars_to_scratch) rather than if-else trees
       * of its dynamic indices, which took rqcand's kernel from 719 to 1,803
       * instructions with 88 spills (the shim)
       */
      dst->buf = rq_variable_create(
         dst, shader, array_length,
         glsl_array_type(glsl_uvec4_type(), 2 * buf_size + 1, 0),
         VAR_NAME("_buf"));
   }
}

#undef VAR_NAME

static unsigned
ray_query_count(const nir_variable *ray_query)
{
   return glsl_type_is_array(ray_query->type) ? glsl_get_length(ray_query->type)
                                              : 1;
}

/* G15's thread-private stack holds 16 KiB a thread (the specTPR's 12-bit word
 * count, agx_esl.c), where dynamically indexed ray queries live: about 200 B
 * of state each besides their traversal stacks. A shader's queries share
 * 12 KiB of it, so many queries get shorter stacks (48 in the CTS's
 * misc.dynamic_indexing: 16 entries); a deeper tree loses nodes past the
 * stack (hk_build_push_stack's clamp).
 */
static unsigned
ray_query_stack_size(unsigned queries)
{
   unsigned per_query_B = (12 * 1024) / MAX2(queries, 1);

   if (per_query_B <= 200 + 16 * 4)
      return 16;

   return MIN2((per_query_B - 200) / 4, HK_BVH_STACK_SIZE);
}

/* The candidate path's buffer (lower_rq_proceed_unit_cand), 32 B an entry
 * in the same 12 KiB as the queries' state (the unit walks, so the software
 * walk's stack goes unused): 8 entries, fewer with many queries (one with
 * the CTS's 48). A ray with more candidates waits in the unit, where another
 * query of the invocation may take its slot.
 */
static unsigned
ray_query_buf_size(unsigned queries)
{
   unsigned per_query_B = (12 * 1024) / MAX2(queries, 1);

   /* [tr] HK_HWRT_BUF=N: N entries at most (1: a walk waits in the unit at
    * every candidate, so a terminate leaves it there; hwrt-pipe2's rung)
    */
   unsigned cap = os_get_option("HK_HWRT_BUF") ? atoi(os_get_option("HK_HWRT_BUF")) : 8;
   cap = CLAMP(cap, 1, 8);

   if (per_query_B <= 200 + 48)
      return 1;

   return MIN2((per_query_B - 216) / 32, cap);
}

/* One entry when the query is the invocation's only one, a ray-tracing
 * pipeline's trace (HK_RT_TRACE_QUERY_NAME) included: each candidate goes
 * to its any-hit shader, or back to the shader's proceed loop, while the
 * walk waits in the unit, in the walk's order, so an accepted one commits in
 * the record before the walk resumes and the unit culls past it, as the
 * shader walk does and as Metal's intersection functions, which the unit
 * starts at each leaf, commit at once (AGCLLVMUserIntersectionShader's
 * serial loop). Eight entries defer every candidate to the walk's end or a
 * full buffer, with no accept to prune by meanwhile, and put the buffer
 * (272 B) in the thread's stack: the samples' kernels on the unit ran 1.2-4.6
 * times as fast with one entry, their stacks 0-172 B against 272-416, also
 * where no leaf is handed back (raytracingshadows 4.6, raytracingbasic 1.6:
 * hwrt-pipe2-q, #771). A stack of 1 KiB took rqbench's query on the unit
 * from 1.3-2.6 ms to 11-18 at 2^20 rays, the walk's unmoved (hwrt-cp77-q,
 * #773). With another query in the shader (an any-hit's or an intersection
 * shader's own, under a trace; several of the shader's, interleaved), that
 * one would issue on the slot while this walk waits there, and the walk
 * would be lost: such shaders keep the buffer, so their walks wait in the
 * unit only when it is full (at one entry for every query, dEQP-VK.ray_query's
 * 14 builtin.rayqueryterminate cases, eight queries proceeding in turn, fail,
 * the passing query's walk lost by inference: the 448 terminated walks are
 * drained, none left; hwrt-cp77-q, #773). A terminate drains the walk
 * (rq_unit_abandon).
 */
static unsigned
ray_query_var_buf_size(const nir_variable *var, unsigned queries,
                       unsigned buf_size)
{
   /* [tr] HK_HWRT_PIPEBUF=N: the trace's entries (1-8; 8 r331's);
    * HK_HWRT_BUF=N: every other query's (ray_query_buf_size's, N at most),
    * the shader's only one included
    */
   bool trace = var->name && !strcmp(var->name, HK_RT_TRACE_QUERY_NAME);
   const char *pb = os_get_option("HK_HWRT_PIPEBUF");
   if (trace && pb)
      return CLAMP(atoi(pb), 1, 8);
   if (!trace && os_get_option("HK_HWRT_BUF"))
      return buf_size;

   return queries == 1 ? 1 : buf_size;
}

static void
lower_ray_query(nir_shader *shader, nir_variable *ray_query,
                unsigned stack_size, struct hash_table *ht,
                nir_variable *epoch, unsigned buf_size)
{
   struct ray_query_vars *vars = ralloc(ht, struct ray_query_vars);

   init_ray_query_vars(shader, ray_query_count(ray_query), stack_size, vars,
                       ray_query->name == NULL ? "" : ray_query->name, epoch,
                       buf_size);

   _mesa_hash_table_insert(ht, ray_query, vars);
}

static void
copy_candidate_to_closest(nir_builder *b, nir_def *index,
                          struct ray_query_vars *vars)
{
   rq_copy_var(b, index, vars->closest.primitive_addr,
               vars->candidate.primitive_addr, 0x1);
   rq_copy_var(b, index, vars->closest.barycentrics,
               vars->candidate.barycentrics, 0x3);
   rq_copy_var(b, index, vars->closest.geometry_id_and_flags,
               vars->candidate.geometry_id_and_flags, 0x1);
   rq_copy_var(b, index, vars->closest.instance_addr,
               vars->candidate.instance_addr, 0x1);
   rq_copy_var(b, index, vars->closest.intersection_type,
               vars->candidate.intersection_type, 0x1);
   rq_copy_var(b, index, vars->closest.opaque, vars->candidate.opaque, 0x1);
   rq_copy_var(b, index, vars->closest.frontface, vars->candidate.frontface,
               0x1);
   rq_copy_var(b, index, vars->closest.sbt_offset_and_flags,
               vars->candidate.sbt_offset_and_flags, 0x1);
   rq_copy_var(b, index, vars->closest.primitive_id,
               vars->candidate.primitive_id, 0x1);
   rq_copy_var(b, index, vars->closest.t, vars->candidate.t, 0x1);
}

static void
insert_terminate_on_first_hit(nir_builder *b, nir_def *index,
                              struct ray_query_vars *vars,
                              bool break_on_terminate)
{
   nir_def *terminate_on_first_hit =
      nir_test_mask(b, rq_load_var(b, index, vars->flags),
                    SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_push_if(b, terminate_on_first_hit);
   {
      rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
      if (break_on_terminate)
         nir_jump(b, nir_jump_break);
   }
   nir_pop_if(b, NULL);
}

static void rq_unit_confirm(nir_builder *b, nir_def *index,
                            struct ray_query_vars *vars);
static void rq_unit_commit(nir_builder *b, nir_def *index,
                           struct ray_query_vars *vars, nir_def *t, bool box);
static void rq_unit_abandon(nir_builder *b, nir_def *index,
                            struct ray_query_vars *vars);
static nir_def *rq_unit_positions(nir_builder *b, nir_def *addr,
                                  unsigned column);

static void
lower_rq_confirm_intersection(nir_builder *b, nir_def *index,
                              nir_intrinsic_instr *instr,
                              struct ray_query_vars *vars)
{
   copy_candidate_to_closest(b, index, vars);
   if (vars->cand)
      rq_unit_confirm(b, index, vars);
   insert_terminate_on_first_hit(b, index, vars, false);
   if (vars->cand) {
      nir_push_if(b, nir_inot(b, rq_load_var(b, index, vars->incomplete)));
      rq_unit_abandon(b, index, vars);
      nir_pop_if(b, NULL);
   }
}

/* A box candidate's hit at the shader's t, inside [tmin, the committed t];
 * on G15's unit also in the walk's record (rq_unit_commit), CommittedCommon's
 * type a box, which the end's readback gives as generated, and with
 * terminate-on-first-hit the walk left, as a confirm leaves it
 */
static void
lower_rq_generate_intersection(nir_builder *b, nir_def *index,
                               nir_intrinsic_instr *instr,
                               struct ray_query_vars *vars)
{
   nir_def *t = instr->src[1].ssa;
   nir_push_if(
      b,
      nir_iand(
         b,
         nir_fge(b, rq_load_var(b, index, vars->closest.t), t),
         nir_fge(b, t, rq_load_var(b, index, vars->tmin))));
   {
      copy_candidate_to_closest(b, index, vars);
      if (vars->cand)
         rq_unit_commit(b, index, vars, t, true);
      insert_terminate_on_first_hit(b, index, vars, false);
      rq_store_var(b, index, vars->closest.t, t, 0x1);
      if (vars->cand) {
         nir_push_if(b, nir_inot(b, rq_load_var(b, index, vars->incomplete)));
         rq_unit_abandon(b, index, vars);
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);
}

enum rq_intersection_type {
   intersection_type_none,
   intersection_type_triangle,
   intersection_type_aabb
};

static void
lower_rq_initialize(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
                    struct ray_query_vars *vars)
{
   rq_store_var(b, index, vars->flags, instr->src[2].ssa, 0x1);
   rq_store_var(b, index, vars->cull_mask,
                nir_ishl_imm(b, instr->src[3].ssa, 24), 0x1);

   rq_store_var(b, index, vars->origin, instr->src[4].ssa, 0x7);
   rq_store_var(b, index, vars->trav.origin, instr->src[4].ssa, 0x7);

   rq_store_var(b, index, vars->tmin, instr->src[5].ssa, 0x1);

   rq_store_var(b, index, vars->direction, instr->src[6].ssa, 0x7);
   rq_store_var(b, index, vars->trav.direction, instr->src[6].ssa, 0x7);

   rq_store_var(b, index, vars->closest.t, instr->src[7].ssa, 0x1);
   rq_store_var(b, index, vars->closest.intersection_type,
                nir_imm_int(b, intersection_type_none), 0x1);

   nir_def *accel_struct = instr->src[1].ssa;

   rq_store_var(b, index, vars->root_bvh_base, accel_struct, 0x1);
   rq_store_var(b, index, vars->trav.bvh_base, accel_struct, 1);

   rq_store_var(b, index, vars->trav.current_node,
                nir_imm_int(b, HK_BVH_ROOT_NODE), 0x1);
   rq_store_var(b, index, vars->trav.stack_ptr, nir_imm_int(b, 0), 0x1);
   rq_store_var(b, index, vars->trav.stack_base, nir_imm_int(b, -1), 0x1);

   rq_store_var(b, index, vars->incomplete, nir_ine_imm(b, accel_struct, 0),
                0x1);
   if (vars->cand)
      rq_store_var(b, index, vars->unit_state, nir_imm_int(b, 0), 0x1);
}

/* The getters that read G15's instance leaf (encode_g15.comp's
 * write_instance_leaf): the instance index at +0x60, the custom index at
 * +0x64, the world-to-object transform by columns at +0x10, the
 * object-to-world one by columns at the offset at +0x68. NULL for the others.
 */
static nir_def *
lower_rq_load_unit(nir_builder *b, nir_def *leaf, nir_ray_query_value value,
                   uint32_t column, nir_def *origin, nir_def *direction)
{
   switch (value) {
   case nir_ray_query_value_intersection_instance_custom_index:
      return nir_iand_imm(b, nir_load_global(b, 1, 32, nir_iadd_imm(b, leaf, 0x64)),
                          0xFFFFFF);
   case nir_ray_query_value_intersection_instance_id:
      return nir_load_global(b, 1, 32, nir_iadd_imm(b, leaf, 0x60));
   case nir_ray_query_value_intersection_world_to_object:
      return nir_load_global(b, 3, 32,
                             nir_iadd_imm(b, leaf, 0x10 + column * 12));
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *offset = nir_load_global(b, 1, 64, nir_iadd_imm(b, leaf, 0x68));
      return nir_load_global(
         b, 3, 32, nir_iadd_imm(b, nir_iadd(b, leaf, offset), column * 12));
   }
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_object_ray_origin: {
      bool o = value == nir_ray_query_value_intersection_object_ray_origin;
      nir_def *cols[4], *rows[3];
      for (unsigned c = 0; c < 4; ++c)
         cols[c] =
            nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x10 + c * 12));
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_vec4(b, nir_channel(b, cols[0], r),
                            nir_channel(b, cols[1], r),
                            nir_channel(b, cols[2], r),
                            nir_channel(b, cols[3], r));
      return hk_mul_vec3_mat(b, o ? origin : direction, rows, o);
   }
   /* not kept: the unit's commit leaves no vertex address */
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return nir_imm_zero(b, 3, 32);
   default:
      return NULL;
   }
}

static nir_def *
lower_rq_load(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
              struct ray_query_vars *vars, enum hk_rq_mode mode)
{
   bool committed = nir_intrinsic_committed(instr);
   struct ray_query_intersection_vars *intersection =
      committed ? &vars->closest : &vars->candidate;

   uint32_t column = nir_intrinsic_column(instr);

   nir_ray_query_value value = nir_intrinsic_ray_query_value(instr);
   /* a ray-tracing pipeline's trace (hk_nir_rt_pipeline.c, HK_HWRT_PIPE):
    * the addresses in whichever format the walk has
    */
   if (value == nir_ray_query_value_intersection_instance_addr)
      return rq_load_var(b, index, intersection->instance_addr);
   if (value == nir_ray_query_value_intersection_primitive_addr)
      return rq_load_var(b, index, intersection->primitive_addr);
   if (vars->cand &&
       value == nir_ray_query_value_intersection_triangle_vertex_positions) {
      return rq_unit_positions(
         b, rq_load_var(b, index, intersection->primitive_addr), column);
   }
   if (mode != HK_RQ_SOFTWARE) {
      nir_def *v = lower_rq_load_unit(
         b, rq_load_var(b, index, intersection->instance_addr), value, column,
         rq_load_var(b, index, vars->origin),
         rq_load_var(b, index, vars->direction));
      if (v)
         return v;
   }

   switch (value) {
   case nir_ray_query_value_flags:
      return rq_load_var(b, index, vars->flags);
   case nir_ray_query_value_intersection_barycentrics:
      return rq_load_var(b, index, intersection->barycentrics);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_iand(
         b, rq_load_var(b, index, vars->candidate.opaque),
         nir_ieq_imm(b,
                     rq_load_var(b, index, vars->candidate.intersection_type),
                     intersection_type_aabb));
   case nir_ray_query_value_intersection_front_face:
      return rq_load_var(b, index, intersection->frontface);
   case nir_ray_query_value_intersection_geometry_index:
      return nir_iand_imm(
         b, rq_load_var(b, index, intersection->geometry_id_and_flags),
         0xFFFFFF);
   case nir_ray_query_value_intersection_instance_custom_index: {
      nir_def *instance_node_addr =
         rq_load_var(b, index, intersection->instance_addr);
      return nir_iand_imm(
         b,
         nir_load_global(b, 1, 32,
                         nir_iadd_imm(b, instance_node_addr,
                                      offsetof(struct hk_bvh_instance_node,
                                               custom_instance_and_mask))),
         0xFFFFFF);
   }
   case nir_ray_query_value_intersection_instance_id: {
      nir_def *instance_node_addr =
         rq_load_var(b, index, intersection->instance_addr);
      return nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, instance_node_addr,
                      offsetof(struct hk_bvh_instance_node, instance_id)));
   }
   case nir_ray_query_value_intersection_instance_sbt_index:
      return nir_iand_imm(
         b, rq_load_var(b, index, intersection->sbt_offset_and_flags),
         0xFFFFFF);
   case nir_ray_query_value_intersection_object_ray_direction: {
      nir_def *instance_node_addr =
         rq_load_var(b, index, intersection->instance_addr);
      nir_def *wto_matrix[3];
      hk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      return hk_mul_vec3_mat(b, rq_load_var(b, index, vars->direction),
                             wto_matrix, false);
   }
   case nir_ray_query_value_intersection_object_ray_origin: {
      nir_def *instance_node_addr =
         rq_load_var(b, index, intersection->instance_addr);
      nir_def *wto_matrix[3];
      hk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      return hk_mul_vec3_mat(b, rq_load_var(b, index, vars->origin), wto_matrix,
                             true);
   }
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *instance_node_addr =
         rq_load_var(b, index, intersection->instance_addr);
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_load_global(
            b, 4, 32,
            nir_iadd_imm(
               b, instance_node_addr,
               offsetof(struct hk_bvh_instance_node, otw_matrix) + r * 16));

      return nir_vec3(b, nir_channel(b, rows[0], column),
                      nir_channel(b, rows[1], column),
                      nir_channel(b, rows[2], column));
   }
   case nir_ray_query_value_intersection_primitive_index:
      return rq_load_var(b, index, intersection->primitive_id);
   case nir_ray_query_value_intersection_t:
      return rq_load_var(b, index, intersection->t);
   case nir_ray_query_value_intersection_type: {
      nir_def *intersection_type =
         rq_load_var(b, index, intersection->intersection_type);
      if (!committed)
         intersection_type = nir_iadd_imm(b, intersection_type, -1);

      return intersection_type;
   }
   case nir_ray_query_value_intersection_world_to_object: {
      nir_def *instance_node_addr =
         rq_load_var(b, index, intersection->instance_addr);

      nir_def *wto_matrix[3];
      hk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);

      nir_def *vals[3];
      for (unsigned i = 0; i < 3; ++i)
         vals[i] = nir_channel(b, wto_matrix[i], column);

      return nir_vec(b, vals, 3);
   }
   case nir_ray_query_value_tmin:
      return rq_load_var(b, index, vars->tmin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load_var(b, index, vars->direction);
   case nir_ray_query_value_world_ray_origin:
      return rq_load_var(b, index, vars->origin);
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return hk_load_vertex_position(
         b, rq_load_var(b, index, intersection->primitive_addr), column);
   case nir_ray_query_value_intersection_instance_node_agx:
      return rq_load_var(b, index, intersection->instance_addr);
   case nir_ray_query_value_intersection_primitive_node_agx:
      return rq_load_var(b, index, intersection->primitive_addr);
   default:
      UNREACHABLE("Invalid nir_ray_query_value!");
   }

   return NULL;
}

struct traversal_data {
   struct ray_query_vars *vars;
   nir_def *index;
};

static void
handle_candidate_aabb(nir_builder *b, struct hk_leaf_intersection *intersection,
                      const struct hk_ray_traversal_args *args,
                      const struct hk_ray_flags *ray_flags)
{
   struct traversal_data *data = args->data;
   struct ray_query_vars *vars = data->vars;
   nir_def *index = data->index;

   rq_store_var(b, index, vars->candidate.primitive_id,
                intersection->primitive_id, 1);
   rq_store_var(b, index, vars->candidate.geometry_id_and_flags,
                intersection->geometry_id_and_flags, 1);
   rq_store_var(b, index, vars->candidate.opaque, intersection->opaque, 0x1);
   rq_store_var(b, index, vars->candidate.intersection_type,
                nir_imm_int(b, intersection_type_aabb), 0x1);

   nir_jump(b, nir_jump_break);
}

static void
handle_candidate_triangle(nir_builder *b,
                          struct hk_triangle_intersection *intersection,
                          const struct hk_ray_traversal_args *args,
                          const struct hk_ray_flags *ray_flags)
{
   struct traversal_data *data = args->data;
   struct ray_query_vars *vars = data->vars;
   nir_def *index = data->index;

   rq_store_var(b, index, vars->candidate.barycentrics,
                intersection->barycentrics, 3);
   rq_store_var(b, index, vars->candidate.primitive_addr,
                intersection->base.node_addr, 1);
   rq_store_var(b, index, vars->candidate.primitive_id,
                intersection->base.primitive_id, 1);
   rq_store_var(b, index, vars->candidate.geometry_id_and_flags,
                intersection->base.geometry_id_and_flags, 1);
   rq_store_var(b, index, vars->candidate.t, intersection->t, 0x1);
   rq_store_var(b, index, vars->candidate.opaque, intersection->base.opaque,
                0x1);
   rq_store_var(b, index, vars->candidate.frontface, intersection->frontface,
                0x1);
   rq_store_var(b, index, vars->candidate.intersection_type,
                nir_imm_int(b, intersection_type_triangle), 0x1);

   nir_push_if(b, intersection->base.opaque);
   {
      copy_candidate_to_closest(b, index, vars);
      insert_terminate_on_first_hit(b, index, vars, true);
   }
   nir_push_else(b, NULL);
   {
      nir_jump(b, nir_jump_break);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
lower_rq_proceed(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   nir_variable *inv_dir = nir_local_variable_create(
      b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "inv_dir");
   nir_store_var(b, inv_dir,
                 nir_frcp(b, rq_load_var(b, index, vars->trav.direction)), 0x7);

   struct hk_ray_traversal_vars trav_vars = {
      .tmax = rq_deref_var(b, index, vars->closest.t),
      .origin = rq_deref_var(b, index, vars->trav.origin),
      .dir = rq_deref_var(b, index, vars->trav.direction),
      .inv_dir = nir_build_deref_var(b, inv_dir),
      .bvh_base = rq_deref_var(b, index, vars->trav.bvh_base),
      .current_node = rq_deref_var(b, index, vars->trav.current_node),
      .stack_ptr = rq_deref_var(b, index, vars->trav.stack_ptr),
      .stack_base = rq_deref_var(b, index, vars->trav.stack_base),
      .stack = rq_deref_var(b, index, vars->trav.stack),
      .instance_addr = rq_deref_var(b, index, vars->candidate.instance_addr),
      .sbt_offset_and_flags =
         rq_deref_var(b, index, vars->candidate.sbt_offset_and_flags),
   };

   struct traversal_data data = {
      .vars = vars,
      .index = index,
   };

   struct hk_ray_traversal_args args = {
      .root_bvh_base = rq_load_var(b, index, vars->root_bvh_base),
      .flags = rq_load_var(b, index, vars->flags),
      .cull_mask = rq_load_var(b, index, vars->cull_mask),
      .origin = rq_load_var(b, index, vars->origin),
      .tmin = rq_load_var(b, index, vars->tmin),
      .dir = rq_load_var(b, index, vars->direction),
      .vars = trav_vars,
      .stack_size = vars->trav.stack_size,
      .aabb_cb = handle_candidate_aabb,
      .triangle_cb = handle_candidate_triangle,
      .data = &data,
   };

   nir_push_if(b, rq_load_var(b, index, vars->incomplete));
   {
      nir_def *incomplete = hk_build_ray_traversal(b, &args);
      rq_store_var(
         b, index, vars->incomplete,
         nir_iand(b, rq_load_var(b, index, vars->incomplete), incomplete), 1);
   }
   nir_pop_if(b, NULL);

   return rq_load_var(b, index, vars->incomplete);
}

/* G15's ray unit: Metal's instanced ray query (spec agx-g15c/ray-tracing.md,
 * The kernel; its trace-inst2ff kernel's order and values), one call that
 * walks to the end: every hit is opaque and committed by the driver programs,
 * so a query never stops at a candidate (not done: non-opaque geometry and
 * boxes, which Vulkan hands the shader).
 */
static nir_def *
rq_scs_load(nir_builder *b, nir_def *addr, unsigned offset, unsigned n)
{
   return nir_load_scs_agx(b, n, 32, addr, .base = offset);
}

static void
rq_scs_store(nir_builder *b, nir_def *value, nir_def *addr, unsigned offset)
{
   nir_store_scs_agx(b, value, addr, .base = offset,
                     .write_mask = nir_component_mask(value->num_components));
}

static void
rq_scs_release(nir_builder *b, nir_def *addr, unsigned offset, unsigned mask)
{
   nir_release_scs_agx(b, addr, .base = offset, .flags = mask);
}

/* The ray's word 7: kz, the axis of the direction's largest component, and
 * kx, ky the other two (swapped when the direction along kz is negative),
 * Woop, Benthin and Wald's watertight test's permutation; the key, a bound on
 * the error from the origin's distance to the structure's bounds; the
 * options (rt-lowering's reading of agx.intersection_query.next)
 */
nir_def *
hk_nir_ray_word7(nir_builder *b, nir_def *o, nir_def *d, nir_def *bmin,
                 nir_def *bmax, nir_def *options)
{
   nir_def *zero = nir_imm_float(b, 0.0);
   nir_def *below = nir_imm_float(b, uif(0x3F7FFFFE));
   nir_def *above = nir_imm_float(b, uif(0x3F800001));
   nir_def *ad[3], *av[3];

   for (unsigned i = 0; i < 3; ++i) {
      nir_def *oi = nir_channel(b, o, i);
      ad[i] = nir_fabs(b, nir_channel(b, d, i));

      nir_def *lo = nir_fsub(b, oi, nir_channel(b, bmin, i));
      lo = nir_fmul(b, lo, nir_bcsel(b, nir_flt(b, zero, lo), below, above));
      nir_def *hi = nir_fsub(b, oi, nir_channel(b, bmax, i));
      hi = nir_fmul(b, hi, nir_bcsel(b, nir_flt(b, zero, hi), above, below));

      nir_def *v = nir_bcsel(b, nir_flt(b, nir_fabs(b, lo), nir_fabs(b, hi)),
                             hi, lo);
      av[i] = nir_fabs(b, v);
   }

   /* ties go to the lower axis */
   nir_def *y = nir_flt(b, ad[0], ad[1]);
   nir_def *a1 = nir_bcsel(b, y, ad[1], ad[0]);
   nir_def *z = nir_flt(b, a1, ad[2]);
   nir_def *kz = nir_bcsel(b, z, nir_imm_int(b, 2),
                           nir_bcsel(b, y, nir_imm_int(b, 1), nir_imm_int(b, 0)));

   nir_def *v_kz = nir_bcsel(b, z, av[2], nir_bcsel(b, y, av[1], av[0]));
   nir_def *v_other =
      nir_bcsel(b, z, nir_fmax(b, av[0], av[1]),
                nir_bcsel(b, y, nir_fmax(b, av[2], av[0]),
                          nir_fmax(b, av[1], av[2])));
   nir_def *f = nir_fmul_imm(b, nir_fadd(b, v_other, v_kz), uif(0x34A00000));
   nir_def *key = nir_iand_imm(
      b, nir_ushr_imm(b, nir_iadd_imm(b, f, 0x1FFFF), 17), 0x3FFF);

   /* (kx, ky): kz 0 (1, 2), 1 (2, 0), 2 (0, 1) */
   nir_def *kx = nir_bcsel(b, z, nir_imm_int(b, 0),
                           nir_bcsel(b, y, nir_imm_int(b, 2), nir_imm_int(b, 1)));
   nir_def *ky = nir_bcsel(b, z, nir_imm_int(b, 1),
                           nir_bcsel(b, y, nir_imm_int(b, 0), nir_imm_int(b, 2)));
   nir_def *d_kz = nir_bcsel(b, z, nir_channel(b, d, 2),
                             nir_bcsel(b, y, nir_channel(b, d, 1),
                                       nir_channel(b, d, 0)));
   nir_def *neg = nir_flt(b, d_kz, zero);
   nir_def *sx = nir_bcsel(b, neg, ky, kx);
   nir_def *sy = nir_bcsel(b, neg, kx, ky);

   nir_def *w7 = nir_ior(b, kz, nir_ishl_imm(b, key, 2));
   w7 = nir_ior(b, w7, options);
   w7 = nir_ior(b, w7, nir_ishl_imm(b, sx, 20));
   return nir_ior(b, w7, nir_ishl_imm(b, sy, 22));
}

/* DriverParameters, the core's, as each of Metal's threads writes them:
 * zeros, the packed layout, the binding tables (none here, zero), the heap
 * at 0x6030 (where our push reads it), DriverData's start at 0x6050; then
 * the clique's {0, 1} at 0x6100 + 48 a clique. Metal stores its descriptor's
 * first words at 0x6040 and 0x6034-0x603f's own values; zeros there are not
 * verified. HK_HWRT_ELECT=1: one lane a SIMD group writes them (every lane's
 * values are the same; the group's intersect_ray comes after in its own
 * program order), 11 stores a group instead of 11 a lane.
 */
/* The committed triangle's quad leaf (HK_RAY_PRIM_LO, _HI: the quad
 * programs' commits and the confirm's keep it), the triangle in bit 0; 0 but
 * for a triangle (type 1), as the positions' reader expects
 */
static nir_def *
rq_unit_load_prim(nir_builder *b, nir_def *rec, nir_def *lane, nir_def *type)
{
   nir_def *rec4 = nir_iadd(b, rec, nir_imul_imm(b, lane, 4));
   nir_def *lo = rq_scs_load(b, rec4, HK_RAY_PRIM_LO, 1);
   nir_def *hi = nir_iand_imm(b, rq_scs_load(b, rec4, HK_RAY_PRIM_HI, 1), 0xffff);
   return nir_bcsel(b, nir_ieq_imm(b, type, 1), nir_pack_64_2x32_split(b, lo, hi),
                    nir_imm_int64(b, 0));
}

static void
rq_unit_params(nir_builder *b, nir_def *heap, nir_def *slot, nir_def *z,
               nir_def *z4)
{
   bool elect = hk_hwrt_elect();
   if (elect)
      nir_push_if(b, nir_elect(b, 1));

   rq_scs_store(b, nir_imm_ivec4(b, 0, 0, HK_RAY_LAYOUT_LO, HK_RAY_LAYOUT_HI),
                z, HK_RAY_PARAMS);
   rq_scs_store(b, z4, z, HK_RAY_PARAMS + 0x10);
   rq_scs_store(b, z4, z, HK_RAY_PARAMS + 0x20);
   rq_scs_store(b, nir_vec4(b, nir_unpack_64_2x32_split_x(b, heap),
                            nir_unpack_64_2x32_split_y(b, heap), z, z),
                z, HK_RAY_PARAMS + 0x30);
   rq_scs_store(b, z4, z, HK_RAY_PARAMS + 0x40);
   rq_scs_store(b, nir_imm_ivec4(b, HK_RAY_RECORDS, 0, 0, 0), z,
                HK_RAY_PARAMS + 0x50);
   rq_scs_store(b, z4, z, HK_RAY_PARAMS + 0x60);
   rq_scs_store(b, z4, z, HK_RAY_PARAMS + 0x70);

   nir_def *clique = nir_imul_imm(b, nir_ushr_imm(b, slot, 5), 48);
   /* [tr] HK_HWRT_CLIQUE=1: the clique's first words as Metal's instanced
    * kernel leaves them, {0, 1, u56, 0}: {0, 0, u56, 0} at trace-inst2ff
    * 0x106, then {0, 1} over the first two at 0x388 (r6, r7 = mov_imm 1 at
    * 0x304), u56 the packed layout's low word (0x600100E8 there, 0x60000070
    * in trace-t8)
    */
   bool tr_clique = hk_hwrt_trace_va && os_get_option("HK_HWRT_CLIQUE") &&
                    atoi(os_get_option("HK_HWRT_CLIQUE"));
   rq_scs_store(b,
                tr_clique ? nir_imm_ivec4(b, 0, 1, HK_RAY_LAYOUT_LO, 0)
                          : nir_imm_ivec4(b, 0, 1, 0, 0),
                clique, HK_RAY_PARAMS + 0x100);
   rq_scs_store(b, z4, clique, HK_RAY_PARAMS + 0x110);
   rq_scs_store(b, nir_imm_ivec2(b, 0, 0), clique, HK_RAY_PARAMS + 0x120);

   if (elect)
      nir_pop_if(b, NULL);
}

/* Metal's intersector Header and cr4096 flags (spec, The options: u52, u53)
 * for its default: every triangle forced opaque, no function table
 */
#define HK_RQ_HEADER 0x4922
#define HK_RQ_FLAGS  17

static void
rq_unit_query(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   nir_def *as = rq_load_var(b, index, vars->root_bvh_base);
   nir_def *unit = nir_load_global(b, 4, 32, nir_iadd_imm(b, as, HK_G15_UNIT));
   nir_def *as_slot = nir_channel(b, unit, 0);
   nir_def *heap = nir_pack_64_2x32(b, nir_channels(b, unit, 0xc));
   nir_def *tree = nir_iand_imm(
      b, nir_iadd_imm(b, as, HK_G15_PREFIX + HK_G15_ALIGN - 1),
      ~(uint64_t)(HK_G15_ALIGN - 1));
   nir_def *bmin =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, tree, HK_G15_B1_BOUNDS));
   nir_def *bmax =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, tree, HK_G15_B1_BOUNDS + 12));

   nir_def *flags = rq_load_var(b, index, vars->flags);
   nir_def *origin = rq_load_var(b, index, vars->origin);
   nir_def *dir = rq_load_var(b, index, vars->direction);
   nir_def *tmin = rq_load_var(b, index, vars->tmin);
   nir_def *tmax = rq_load_var(b, index, vars->closest.t);
   nir_def *mask = nir_ushr_imm(b, rq_load_var(b, index, vars->cull_mask), 24);

   /* sr106: the lane in 4:0, the clique above; the record a clique's, each
    * segment its 32 lanes together
    */
   nir_def *slot = nir_u2u32(b, nir_load_ray_slot_agx(b));
   nir_def *lane = nir_iand_imm(b, slot, 31);
   nir_def *first = nir_iand_imm(b, slot, 0xFE0);
   nir_def *rec = nir_iadd_imm(b, nir_imul_imm(b, first, HK_RAY_DRIVER_DATA),
                               HK_RAY_RECORDS);
   nir_def *rec8 = nir_iadd(b, rec, nir_imul_imm(b, lane, 8));
   /* The ray's SCS address whole in a register, as Metal's kernel takes it
    * (RayCorePairs in a uniform) and our driver programs do: an SCS
    * instruction's 16-bit offset is signed, as device memory's, so 0x8000
    * cannot be one (Metal's compiler never emits one past 0x7fff, and
    * materializes 32768 for its release, trace-inst2ff 0x5a4)
    */
   nir_def *ray = nir_iadd_imm(b, nir_imul_imm(b, slot, 32), HK_RAY_RAYS);
   nir_def *z = nir_imm_int(b, 0);
   nir_def *z4 = nir_imm_ivec4(b, 0, 0, 0, 0);

   rq_unit_params(b, heap, slot, z, z4);
   bool tr_d = hk_hwrt_trace_va && os_get_option("HK_HWRT_D") &&
               atoi(os_get_option("HK_HWRT_D"));
   bool tr_clique = hk_hwrt_trace_va && os_get_option("HK_HWRT_CLIQUE") &&
                    atoi(os_get_option("HK_HWRT_CLIQUE"));

   /* The record: the Header, keeping the bits Metal keeps, the minimum
    * distance in its high word; CommittedCommon cleared; InstanceData the
    * ray's mask, no function-table addend
    */
   nir_def *h = rq_scs_load(b, rec8, HK_RAY_HEADER, 1);
   h = nir_ior_imm(b, nir_iand_imm(b, h, 0x1F010000), HK_RQ_HEADER);
   rq_scs_store(b, nir_vec2(b, h, tmin), rec8, HK_RAY_HEADER);
   rq_scs_store(b, nir_imm_ivec2(b, 0, 0), rec8, HK_RAY_COMMITTED);
   nir_def *inst = rq_scs_load(b, rec8, HK_RAY_INSTANCE, 1);
   inst = nir_ior(b, nir_iand_imm(b, inst, ~0x100FFu), mask);
   rq_scs_store(b, nir_vec2(b, inst, z), rec8, HK_RAY_INSTANCE);

   /* The ray: accept the first hit (word 7 bit 16), cull back (18) or front
    * (19) faces, Vulkan's front face being Metal's (clockwise)
    */
   nir_def *options = nir_imm_int(b, 0);
   options = nir_bcsel(
      b, nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
      nir_ior_imm(b, options, 1 << 16), options);
   options = nir_bcsel(
      b, nir_test_mask(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask),
      nir_ior_imm(b, options, 1 << 18), options);
   options = nir_bcsel(
      b, nir_test_mask(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask),
      nir_ior_imm(b, options, 1 << 19), options);
   nir_def *w7 = hk_nir_ray_word7(b, origin, dir, bmin, bmax, options);

   rq_scs_store(b,
                nir_vec4(b, nir_channel(b, origin, 0), nir_channel(b, dir, 0),
                         nir_channel(b, origin, 1), nir_channel(b, dir, 1)),
                ray, 0);
   rq_scs_store(b,
                nir_vec4(b, nir_channel(b, origin, 2), nir_channel(b, dir, 2),
                         tmax, w7),
                ray, 0x10);

   /* [tr] the ray read back before the unit takes it: tmax and word 7 through
    * the register base, tmax through build 12's form (offset 0x8018); the
    * mark's bits 8 and 9 the arms compiled in (HK_HWRT_D, HK_HWRT_CLIQUE)
    */
   nir_def *tr_back = NULL;
   if (hk_hwrt_trace_va) {
      nir_def *reg = rq_scs_load(b, ray, 0x18, 2);
      nir_def *off = rq_scs_load(b, nir_imul_imm(b, slot, 32), 0x8018, 1);
      tr_back = nir_vec4(b, nir_channel(b, reg, 0), nir_channel(b, reg, 1), off,
                         nir_imm_int(b, 0x5e0000b0 | (tr_d ? 0x100 : 0) |
                                         (tr_clique ? 0x200 : 0)));
   }

   /* cr4096 the flags and the slot, cr4097 0; D 1, the instanced variant */
   nir_def *cr4096 =
      nir_ior_imm(b, nir_iand_imm(b, slot, 0xFFFF), HK_RQ_FLAGS << 16);
   /* the packer puts Metal's barrier after the control-register moves.
    * [tr] HK_HWRT_D=1: D as Metal's instanced kernel passes it, u62 =
    * 0x0FE00001 (the high half the clique mask), in a register; otherwise the
    * immediate 1, whose field has 8 bits
    */
   /* [tr] HK_HWRT_HIST: the group at intersect_ray by its active lanes */
   hk_nir_hist_by_lanes(b, HK_RAY_HIST_QUERY + 3);
   nir_intersect_ray_agx(b, heap, as_slot, z,
                         nir_imm_int(b, tr_d ? 0x0FE00001 : 1), cr4096, z);

   /* While bit 62 of CommittedCommon is set, the unit waits on the kernel */
   nir_variable *loops = NULL, *last = NULL;
   if (hk_hwrt_trace_va) {
      loops = nir_local_variable_create(b->impl, glsl_uint_type(), "tr_loops");
      last = nir_local_variable_create(b->impl, glsl_uint_type(), "tr_last");
      nir_store_var(b, loops, nir_imm_int(b, 0), 1);
   }
   nir_push_loop(b);
   {
      nir_def *w = rq_scs_load(b, rec8, HK_RAY_COMMITTED + 4, 1);
      if (hk_hwrt_trace_va) {
         nir_store_var(b, last, w, 1);
         nir_store_var(b, loops, nir_iadd_imm(b, nir_load_var(b, loops), 1), 1);
      }
      nir_break_if(b, nir_ieq_imm(b, nir_iand_imm(b, w, 1u << 30), 0));
      /* Metal clears the bit with an i8 store at +0x107 (not verified that a
       * word's store is the same to the unit)
       */
      rq_scs_store(b, nir_iand_imm(b, w, ~(1u << 30)), rec8,
                   HK_RAY_COMMITTED + 4);
      /* [tr] HK_HWRT_HIST: the lanes resumed */
      hk_nir_hist_count(b, HK_RAY_HIST_QUERY + 2, nir_imm_true(b));
      nir_continue_ray_agx(b, slot);
   }
   nir_pop_loop(b, NULL);

   /* The result: CommittedCommon's type (31:30) and primitive, its high
    * word's front facing (31) and geometry; t where tmax was, in the copy
    * Header bit 19 names; the barycentrics; the committed instance leaf, 48
    * bits in three halves
    */
   nir_def *h0 = rq_scs_load(b, rec8, HK_RAY_HEADER, 1);
   nir_def *copy = nir_bcsel(b, nir_test_mask(b, h0, 1 << 19),
                             nir_imm_int(b, HK_RAY_OBJECT), z);
   nir_def *t = rq_scs_load(b, nir_iadd(b, ray, copy), 0x18, 1);
   nir_def *cc = rq_scs_load(b, rec8, HK_RAY_COMMITTED, 2);
   nir_def *type = nir_ushr_imm(b, nir_channel(b, cc, 0), 30);

   nir_push_if(b, nir_ine_imm(b, type, 0));
   {
      nir_def *cc1 = nir_channel(b, cc, 1);
      nir_def *rec6 = nir_iadd(b, rec, nir_imul_imm(b, lane, 6));
      nir_def *halves[3];
      for (unsigned i = 0; i < 3; ++i) {
         halves[i] = nir_u2u64(
            b, nir_load_scs_agx(b, 1, 16, rec6, .base = HK_RAY_LEAF + 2 * i));
      }
      nir_def *leaf = nir_ior(
         b, nir_ior(b, halves[0], nir_ishl_imm(b, halves[1], 16)),
         nir_ishl_imm(b, halves[2], 32));

      rq_store_var(b, index, vars->closest.t, t, 0x1);
      rq_store_var(b, index, vars->closest.intersection_type,
                   nir_bcsel(b, nir_ieq_imm(b, type, 1),
                             nir_imm_int(b, intersection_type_triangle),
                             nir_imm_int(b, intersection_type_aabb)),
                   0x1);
      rq_store_var(b, index, vars->closest.primitive_id,
                   nir_iand_imm(b, nir_channel(b, cc, 0), 0x3FFFFFFF), 0x1);
      rq_store_var(b, index, vars->closest.geometry_id_and_flags,
                   nir_iand_imm(b, cc1, 0x3FFFFFFF), 0x1);
      rq_store_var(b, index, vars->closest.frontface,
                   nir_test_mask(b, cc1, 1u << 31), 0x1);
      rq_store_var(b, index, vars->closest.barycentrics,
                   rq_scs_load(b, rec8, HK_RAY_TRIANGLE, 2), 0x3);
      rq_store_var(b, index, vars->closest.instance_addr, leaf, 0x1);
      rq_store_var(
         b, index, vars->closest.sbt_offset_and_flags,
         nir_ushr_imm(b, nir_load_global(b, 1, 32, nir_iadd_imm(b, leaf, 8)), 4),
         0x1);
      rq_store_var(b, index, vars->closest.primitive_addr,
                   rq_unit_load_prim(b, rec, lane, type), 0x1);
   }
   nir_pop_if(b, NULL);

   /* [tr] the query's record, an invocation's: the loop's turns, sr106,
    * CommittedCommon, the Header, t, the last +0x104 the loop read, word 7
    */
   if (hk_hwrt_trace_va) {
      nir_def *inv = nir_iand_imm(
         b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0), 4095);
      nir_def *at = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, inv, 32)),
                                 hk_hwrt_trace_va + HK_RAY_TRACE_QUERY);
      nir_store_global(
         b,
         nir_vec4(b, nir_ior_imm(b, nir_load_var(b, loops), 0x5e000000), slot,
                  nir_channel(b, cc, 0), nir_channel(b, cc, 1)),
         at, .align_mul = 32);
      nir_store_global(b,
                       nir_vec4(b, h0, t, nir_load_var(b, last), w7),
                       nir_iadd_imm(b, at, 16), .align_mul = 16);
      nir_store_global(
         b, tr_back,
         nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, inv, 16)),
                      hk_hwrt_trace_va + HK_RAY_TRACE_QUERY2),
         .align_mul = 16);
   }

   /* The release, as Metal's: both copies of the clique's rays and its
    * record, each lane its share. Metal passes the lane as C, shifted; here
    * it is folded into B (not verified to be the same to the unit).
    */
   nir_barrier_ray_agx(b, .base = 2376);
   nir_def *rays = nir_iadd_imm(
      b, nir_iadd(b, nir_imul_imm(b, first, 32), nir_imul_imm(b, lane, 16)),
      HK_RAY_RAYS);
   rq_scs_release(b, rays, 0, 0xf);
   rq_scs_release(b, rays, 0x200, 0xf);
   nir_def *objs = nir_iadd_imm(b, rays, HK_RAY_OBJECT);
   rq_scs_release(b, objs, 0, 0xf);
   rq_scs_release(b, objs, 0x200, 0xf);
   nir_def *rec16 = nir_iadd(b, rec, nir_imul_imm(b, lane, 16));
   for (unsigned i = 0; i < 5; ++i)
      rq_scs_release(b, rec16, 0x200 * i, 0xf);
   rq_scs_release(b, rec8, 0xA00, 0x3);
   rq_scs_release(b, nir_iadd(b, rec, nir_imul_imm(b, lane, 4)), 0xB00, 0x1);
}

/* rayQueryProceedEXT on the unit: the first call walks to the end, so every
 * call returns false
 */
static nir_def *
lower_rq_proceed_unit(nir_builder *b, nir_def *index,
                      struct ray_query_vars *vars, enum hk_rq_mode mode)
{
   nir_push_if(b, rq_load_var(b, index, vars->incomplete));
   {
      if (mode == HK_RQ_UNIT)
         rq_unit_query(b, index, vars);
      rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
   }
   nir_pop_if(b, NULL);

   return nir_imm_false(b);
}

/* G15's ray unit's candidate path, the default (HK_HWRT_CAND=0: the opaque
 * path, lower_rq_proceed_unit). The walk is the opaque one's (rq_unit_query)
 * but for three things: the Header and cr4096's flags come from the ray flags;
 * the quad program commits only opaque triangles and hands back the quad
 * leaves of non-opaque ones it hits (hk_ray_programs.c, rp_quad_cand), the box
 * program every box leaf the ray enters (rp_box_cand); the walk spans proceed
 * calls: each proceed tests the leaves handed back with the programs' own
 * tests and returns at the first hit, a candidate, and resumes the walk when
 * none is left. A confirm commits the candidate in the record, a generated
 * box hit too, at the shader's t, where the unit's walk and its programs read
 * the nearest t.
 *
 * Metal's intersection query does otherwise (rt-driver-programs/ir/d5.ll,
 * variant 5): its triangle program keeps the hits themselves, 20 bytes each in
 * RayQueryCandidates with their count in RayQueryMetadata 24:21, and hands the
 * ray back (code 3, metadata bit 0, no bit 62) only when they near the
 * segment's end; the rest wait for the walk's end. That needs a larger record,
 * more SCS pages than the kernel's pool allows at 96 cliques.
 *
 * One slot an invocation: a walk left in the unit (a proceed loop left early)
 * is lost when another query starts (the epoch), and released only at the
 * entry point's end (Metal's abort does nothing either). A hand-back of the
 * leaf the last one began with, in the same instance, would mean the unit
 * restarts a group after code 3: the query then ends (not verified that it
 * does not).
 */
enum rq_unit_state {
   RQ_IDLE,
   RQ_ISSUED,
   RQ_SUSPENDED,
   RQ_DONE,
   RQ_LOST,
};

/* The issuing thread's SCS addresses (rq_unit_query's) */
struct rq_unit_at {
   nir_def *slot, *lane, *rec, *rec8, *rec6, *ray;
};

static struct rq_unit_at
rq_unit_at(nir_builder *b)
{
   struct rq_unit_at u;
   u.slot = nir_u2u32(b, nir_load_ray_slot_agx(b));
   u.lane = nir_iand_imm(b, u.slot, 31);
   nir_def *first = nir_iand_imm(b, u.slot, 0xFE0);
   u.rec = nir_iadd_imm(b, nir_imul_imm(b, first, HK_RAY_DRIVER_DATA),
                        HK_RAY_RECORDS);
   u.rec8 = nir_iadd(b, u.rec, nir_imul_imm(b, u.lane, 8));
   u.rec6 = nir_iadd(b, u.rec, nir_imul_imm(b, u.lane, 6));
   u.ray = nir_iadd_imm(b, nir_imul_imm(b, u.slot, 32), HK_RAY_RAYS);
   return u;
}

/* The Header and cr4096's flags from Vulkan's ray flags as Metal's ray
 * query issues them (agx.intersection_query.next, state 0: the runtime
 * library's l_next1.ll; spec ray-tracing.md, The options). The flags (u53)
 * are 0x21 always, 0x0C to skip triangles (Metal's with triangles and
 * curves culled: the unit's opacity culls, which take every triangle under
 * bit 0 and no box, whose opacity only the box program reads), bit 4 to
 * skip boxes (the unit then starts no box program; without it the box
 * program hands the boxes back, hk_ray_programs.c, rp_box_cand). A ray's
 * forced opacity is not in them: it is the Header's 15:14 (its copy in
 * 12:11), which the quad and box programs read with the leaf's. Without
 * bit 0 or 5 (Metal's intersector without a function table, u53 16) the
 * unit starts no program at a non-opaque leaf: Metal's intersector forces
 * opaque there, its query sets both. The Header: the flags << 1 (skip
 * triangles in 4:3, which the quad program reads too), bit 8 (the
 * barycentrics), the forced opacity, 18:17 the ray's opacity cull alone
 * (1 opaque, 2 non-opaque: Metal's cull mode there, which the box program
 * reads as Apple's does, so a box keeps it under skip triangles), 31 skip
 * boxes (Metal's).
 */
static void
rq_unit_flags(nir_builder *b, nir_def *flags, nir_def **header, nir_def **u53)
{
   nir_def *z = nir_imm_int(b, 0);
   nir_def *opq = nir_test_mask(b, flags, SpvRayFlagsOpaqueKHRMask);
   nir_def *noopq = nir_test_mask(b, flags, SpvRayFlagsNoOpaqueKHRMask);
   nir_def *skip = nir_test_mask(b, flags, SpvRayFlagsSkipTrianglesKHRMask);
   nir_def *skip_boxes = nir_test_mask(b, flags, SpvRayFlagsSkipAABBsKHRMask);
   nir_def *cullopq = nir_test_mask(b, flags, SpvRayFlagsCullOpaqueKHRMask);
   nir_def *cullno = nir_test_mask(b, flags, SpvRayFlagsCullNoOpaqueKHRMask);

   /* the single opacity culls are the programs' (the Header's 17 and 18):
    * with bit 0 the unit takes every triangle as opaque, and bit 2 then
    * culled every one (#757: cull opaque, 0 candidates of 10)
    */
   nir_def *u = nir_bcsel(b, skip, nir_imm_int(b, 0x2d), nir_imm_int(b, 0x21));
   /* [tr] HK_HWRT_CANDX bit 9: skip triangles without 0x0C in u53 (the
    * quad program culls them by the Header's 4:3 alone, set below)
    */
   if (hk_hwrt_candx(9))
      u = nir_imm_int(b, 0x21);
   u = nir_ior(b, u, nir_bcsel(b, skip_boxes, nir_imm_int(b, 0x10), z));
   /* [tr] HK_HWRT_CANDX bit 8: u53 bit 4 always, build 5's flags (every box
    * culled in the unit: the control of the box program)
    */
   if (hk_hwrt_candx(8))
      u = nir_ior_imm(b, u, 0x10);
   /* [tr] HK_HWRT_CANDX bits 2 and 3: without bit 5, without bit 0; bit 6
    * the single opacity culls back (build 2's)
    */
   u = nir_iand_imm(b, u, (hk_hwrt_candx(2) ? ~0x20 : ~0) &
                             (hk_hwrt_candx(3) ? ~0x01 : ~0));
   if (hk_hwrt_candx(6)) {
      u = nir_ior(b, u, nir_bcsel(b, cullopq, nir_imm_int(b, 4), z));
      u = nir_ior(b, u, nir_bcsel(b, cullno, nir_imm_int(b, 8), z));
   }

   nir_def *h = nir_ior_imm(b, nir_ishl_imm(b, u, 1), 0x100);
   h = nir_ior(b, h, nir_bcsel(b, skip_boxes, nir_imm_int(b, 1u << 31), z));
   h = nir_ior(b, h, nir_bcsel(b, opq, nir_imm_int(b, 0x4800), z));
   h = nir_ior(b, h, nir_bcsel(b, noopq, nir_imm_int(b, 0x9000), z));
   h = nir_ior(b, h, nir_bcsel(b, cullopq, nir_imm_int(b, 1 << 17), z));
   h = nir_ior(b, h, nir_bcsel(b, cullno, nir_imm_int(b, 1 << 18), z));
   if (hk_hwrt_candx(9))
      h = nir_ior(b, h, nir_bcsel(b, skip, nir_imm_int(b, 0x18), z));
   *header = h;
   *u53 = u;
}

/* The walk's start: rq_unit_query's stores and intersect_ray, the Header and
 * flags from the ray flags, the hand-back's word cleared; returns
 * CommittedCommon's high word read right after intersect_ray, as the opaque
 * walk (rq_unit_query) and Metal's kernel (trace-inst2ff 0x3c6-0x3d2) read
 * it: no other instruction between the two
 */
static nir_def *
rq_unit_start(nir_builder *b, nir_def *index, struct ray_query_vars *vars,
              const struct rq_unit_at *u)
{
   nir_def *as = rq_load_var(b, index, vars->root_bvh_base);
   nir_def *unit = nir_load_global(b, 4, 32, nir_iadd_imm(b, as, HK_G15_UNIT));
   nir_def *as_slot = nir_channel(b, unit, 0);
   nir_def *heap = nir_pack_64_2x32(b, nir_channels(b, unit, 0xc));
   nir_def *tree = nir_iand_imm(
      b, nir_iadd_imm(b, as, HK_G15_PREFIX + HK_G15_ALIGN - 1),
      ~(uint64_t)(HK_G15_ALIGN - 1));
   nir_def *bmin =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, tree, HK_G15_B1_BOUNDS));
   nir_def *bmax =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, tree, HK_G15_B1_BOUNDS + 12));

   nir_def *flags = rq_load_var(b, index, vars->flags);
   nir_def *origin = rq_load_var(b, index, vars->origin);
   nir_def *dir = rq_load_var(b, index, vars->direction);
   nir_def *tmin = rq_load_var(b, index, vars->tmin);
   nir_def *tmax = rq_load_var(b, index, vars->closest.t);
   nir_def *mask = nir_ushr_imm(b, rq_load_var(b, index, vars->cull_mask), 24);
   nir_def *z = nir_imm_int(b, 0);
   nir_def *z4 = nir_imm_ivec4(b, 0, 0, 0, 0);

   rq_unit_params(b, heap, u->slot, z, z4);

   nir_def *header, *u53;
   rq_unit_flags(b, flags, &header, &u53);
   nir_def *h = rq_scs_load(b, u->rec8, HK_RAY_HEADER, 1);
   h = nir_ior(b, nir_iand_imm(b, h, 0x1F010000), header);
   rq_scs_store(b, nir_vec2(b, h, tmin), u->rec8, HK_RAY_HEADER);
   rq_scs_store(b, nir_imm_ivec2(b, 0, 0), u->rec8, HK_RAY_COMMITTED);
   /* the hand-back's word and its fifth leaf, a lane's 8 bytes in one
    * store, as every record store of Metal's kernels before intersect_ray
    * (trace-inst2ff 0x1d2-0x3b2: the Header, CommittedCommon, InstanceData)
    */
   /* [tr] HK_HWRT_CANDX bit 0: build 4's 4-byte store */
   if (hk_hwrt_candx(0))
      rq_scs_store(b, z, u->rec8, HK_RAY_HB_META);
   else
      rq_scs_store(b, nir_imm_ivec2(b, 0, 0), u->rec8, HK_RAY_HB_META);
   nir_def *inst = rq_scs_load(b, u->rec8, HK_RAY_INSTANCE, 1);
   inst = nir_ior(b, nir_iand_imm(b, inst, ~0x100FFu), mask);
   rq_scs_store(b, nir_vec2(b, inst, z), u->rec8, HK_RAY_INSTANCE);

   nir_def *options = nir_imm_int(b, 0);
   options = nir_bcsel(
      b, nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
      nir_ior_imm(b, options, 1 << 16), options);
   options = nir_bcsel(
      b, nir_test_mask(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask),
      nir_ior_imm(b, options, 1 << 18), options);
   options = nir_bcsel(
      b, nir_test_mask(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask),
      nir_ior_imm(b, options, 1 << 19), options);
   nir_def *w7 = hk_nir_ray_word7(b, origin, dir, bmin, bmax, options);

   /* [tr] HK_HWRT_TNUDGE: with tmax = tmin the unit's tmax one step past
    * it (FLT_MIN from 0), in the ray core only: the programs' and the
    * kernel's tests see it, the query's committed t does not; no float lies
    * strictly between, so no triangle can hit (a test of whether the unit's
    * node test drops a zero-length ray)
    */
   if (os_get_option("HK_HWRT_TNUDGE")) {
      nir_def *up = nir_bcsel(b, nir_fgt_imm(b, tmax, 0.0),
                              nir_iadd_imm(b, tmax, 1),
                              nir_imm_float(b, FLT_MIN));
      tmax = nir_bcsel(b, nir_feq(b, tmax, tmin), up, tmax);
   }

   rq_scs_store(b,
                nir_vec4(b, nir_channel(b, origin, 0), nir_channel(b, dir, 0),
                         nir_channel(b, origin, 1), nir_channel(b, dir, 1)),
                u->ray, 0);
   rq_scs_store(b,
                nir_vec4(b, nir_channel(b, origin, 2), nir_channel(b, dir, 2),
                         tmax, w7),
                u->ray, 0x10);

   nir_def *cr4096 = nir_ior(b, nir_iand_imm(b, u->slot, 0xFFFF),
                             nir_ishl_imm(b, u53, 16));
   /* [tr] the issue record (HK_RAY_TRACE_QUERY3): the Header stored and,
    * read back before intersect_ray, the Header, tmax and InstanceData
    */
   nir_def *tr_at = NULL, *tr_tmax = NULL, *tr_inst = NULL;
   /* [tr] HK_HWRT_CANDX bit 5, untraced: the Header read back and stored
    * again before intersect_ray, as the traced issue record reads it (on
    * #757 the push read the Header's flags only in traced runs, I)
    */
   if (!hk_hwrt_trace_va && hk_hwrt_candx(5))
      rq_scs_store(b, rq_scs_load(b, u->rec8, HK_RAY_HEADER, 2), u->rec8,
                   HK_RAY_HEADER);
   if (hk_hwrt_trace_va) {
      const char *x = os_get_option("HK_HWRT_CANDX");
      unsigned long xv = x ? strtoul(x, NULL, 0) : 0;
      /* CANDX's bits 7:0 in 7:0, 11:8 in 23:20 */
      unsigned mark = 0x5c000000 | (xv & 0xff) | ((xv >> 8) & 0xf) << 20;
      /* the slot in 19:8 */
      nir_def *inv = nir_iand_imm(
         b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0), 4095);
      tr_at = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, inv, 32)),
                           hk_hwrt_trace_va + HK_RAY_TRACE_QUERY3);
      nir_def *hdr = rq_scs_load(b, u->rec8, HK_RAY_HEADER, 1);
      tr_tmax = rq_scs_load(b, u->ray, 0x18, 1);
      tr_inst = rq_scs_load(b, u->rec8, HK_RAY_INSTANCE, 1);
      nir_def *w0 = nir_ior_imm(b, nir_ishl_imm(b, nir_iand_imm(b, u->slot, 0xfff), 8),
                                mark);
      nir_store_global(b, nir_vec4(b, w0, u->rec8, h, hdr), tr_at,
                       .align_mul = 32);
   }
   /* [tr] HK_HWRT_HIST: the group at intersect_ray by its active lanes */
   hk_nir_hist_by_lanes(b, HK_RAY_HIST_QUERY + 3);
   nir_intersect_ray_agx(b, heap, as_slot, z, nir_imm_int(b, 1), cr4096, z);
   /* [tr] HK_HWRT_CANDX bit 1: build 4's, no read here */
   nir_def *answer =
      hk_hwrt_candx(1) ? NULL : rq_scs_load(b, u->rec8, HK_RAY_COMMITTED + 4, 1);
   if (tr_at) {
      nir_store_global(b,
                       nir_vec3(b, tr_tmax, tr_inst,
                                answer ? answer : nir_imm_int(b, ~0)),
                       nir_iadd_imm(b, tr_at, 16), .align_mul = 16);
   }
   return answer;
}

/* The committed hit in the record (the opaque walk's readback) into the
 * query's committed variables, t in the copy the Header's bit 19 names
 */
static void
rq_unit_read_committed(nir_builder *b, nir_def *index,
                       struct ray_query_vars *vars, const struct rq_unit_at *u)
{
   nir_def *h0 = rq_scs_load(b, u->rec8, HK_RAY_HEADER, 1);
   nir_def *copy = nir_bcsel(b, nir_test_mask(b, h0, 1 << 19),
                             nir_imm_int(b, HK_RAY_OBJECT), nir_imm_int(b, 0));
   nir_def *t = rq_scs_load(b, nir_iadd(b, u->ray, copy), 0x18, 1);
   nir_def *cc = rq_scs_load(b, u->rec8, HK_RAY_COMMITTED, 2);
   nir_def *type = nir_ushr_imm(b, nir_channel(b, cc, 0), 30);

   nir_push_if(b, nir_ine_imm(b, type, 0));
   {
      nir_def *cc1 = nir_channel(b, cc, 1);
      nir_def *halves[3];
      for (unsigned i = 0; i < 3; ++i) {
         halves[i] = nir_u2u64(
            b, nir_load_scs_agx(b, 1, 16, u->rec6, .base = HK_RAY_LEAF + 2 * i));
      }
      nir_def *leaf = nir_ior(
         b, nir_ior(b, halves[0], nir_ishl_imm(b, halves[1], 16)),
         nir_ishl_imm(b, halves[2], 32));

      rq_store_var(b, index, vars->closest.primitive_addr,
                   rq_unit_load_prim(b, u->rec, u->lane, type), 0x1);
      rq_store_var(b, index, vars->closest.t, t, 0x1);
      rq_store_var(b, index, vars->closest.intersection_type,
                   nir_bcsel(b, nir_ieq_imm(b, type, 1),
                             nir_imm_int(b, intersection_type_triangle),
                             nir_imm_int(b, intersection_type_aabb)),
                   0x1);
      rq_store_var(b, index, vars->closest.primitive_id,
                   nir_iand_imm(b, nir_channel(b, cc, 0), 0x3FFFFFFF), 0x1);
      rq_store_var(b, index, vars->closest.geometry_id_and_flags,
                   nir_iand_imm(b, cc1, 0x3FFFFFFF), 0x1);
      rq_store_var(b, index, vars->closest.frontface,
                   nir_test_mask(b, cc1, 1u << 31), 0x1);
      rq_store_var(b, index, vars->closest.barycentrics,
                   rq_scs_load(b, u->rec8, HK_RAY_TRIANGLE, 2), 0x3);
      rq_store_var(b, index, vars->closest.instance_addr, leaf, 0x1);
      rq_store_var(
         b, index, vars->closest.sbt_offset_and_flags,
         nir_ushr_imm(b, nir_load_global(b, 1, 32, nir_iadd_imm(b, leaf, 8)), 4),
         0x1);
   }
   nir_pop_if(b, NULL);
}

/* The release: each lane a share of its clique's rays (both copies) and
 * records, at the walk's end on the opaque path (rq_unit_query, where the
 * walk ends within the call), at the entry point's end on the candidate path
 * (every lane's walk over: Metal's kernel releases after its continue_ray
 * loop, trace-inst2ff 0x59e-0x662)
 */
static void
rq_unit_release(nir_builder *b, const struct rq_unit_at *u)
{
   nir_barrier_ray_agx(b, .base = 2376);
   nir_def *first = nir_iand_imm(b, u->slot, 0xFE0);
   nir_def *rays = nir_iadd_imm(
      b, nir_iadd(b, nir_imul_imm(b, first, 32), nir_imul_imm(b, u->lane, 16)),
      HK_RAY_RAYS);
   rq_scs_release(b, rays, 0, 0xf);
   rq_scs_release(b, rays, 0x200, 0xf);
   nir_def *objs = nir_iadd_imm(b, rays, HK_RAY_OBJECT);
   rq_scs_release(b, objs, 0, 0xf);
   rq_scs_release(b, objs, 0x200, 0xf);
   nir_def *rec16 = nir_iadd(b, u->rec, nir_imul_imm(b, u->lane, 16));
   for (unsigned i = 0; i < 5; ++i)
      rq_scs_release(b, rec16, 0x200 * i, 0xf);
   rq_scs_release(b, u->rec8, 0xA00, 0x3);
   rq_scs_release(b, nir_iadd(b, u->rec, nir_imul_imm(b, u->lane, 4)), 0xB00,
                  0x1);
}

/* The walk still this query's: suspended on a hand-back, no other query
 * issued on the slot since
 */
static nir_def *
rq_unit_ours(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   return nir_iand(
      b, nir_ieq_imm(b, rq_load_var(b, index, vars->unit_state), RQ_SUSPENDED),
      nir_ieq(b, nir_load_var(b, vars->epoch),
              rq_load_var(b, index, vars->unit_epoch)));
}

/* A commit's quad leaf in the record (rq_unit_load_prim's) */
static void
rq_unit_store_prim(nir_builder *b, const struct rq_unit_at *u, nir_def *addr)
{
   nir_def *rec4 = nir_iadd(b, u->rec, nir_imul_imm(b, u->lane, 4));
   rq_scs_store(b, nir_unpack_64_2x32_split_x(b, addr), rec4, HK_RAY_PRIM_LO);
   rq_scs_store(b, nir_unpack_64_2x32_split_y(b, addr), rec4, HK_RAY_PRIM_HI);
}

/* A commit: the candidate committed in the record as the quad program
 * commits (CommittedCommon, its type in 31:30: 1 a triangle, 2 a box; the
 * barycentrics; t over the current copy's tmax; the candidate instance leaf
 * as the committed one; the Header's 28:24 = 1), so the walk's later tests
 * and the end's readback see it: a confirm's t the triangle's, a generated
 * box's the shader's. Metal's commit (agx.intersection_query.commit) keeps
 * it in the query's own state and takes the unit's commit at the walk's end
 * only when nearer; ours prunes the walk with it.
 */
static void
rq_unit_commit(nir_builder *b, nir_def *index, struct ray_query_vars *vars,
               nir_def *t, bool box)
{
   /* another query's record is not ours to write */
   nir_push_if(b, rq_unit_ours(b, index, vars));
   struct rq_unit_at u = rq_unit_at(b);
   nir_def *front = box ? nir_imm_false(b)
                        : rq_load_var(b, index, vars->candidate.frontface);
   rq_scs_store(
      b,
      nir_vec2(b,
               nir_ior_imm(b, rq_load_var(b, index, vars->candidate.primitive_id),
                           (box ? 2u : 1u) << 30),
               nir_ior(b,
                       nir_iand_imm(b,
                                    rq_load_var(b, index,
                                                vars->candidate.geometry_id_and_flags),
                                    0x3FFFFFFF),
                       nir_bcsel(b, front, nir_imm_int(b, 1u << 31),
                                 nir_imm_int(b, 0)))),
      u.rec8, HK_RAY_COMMITTED);
   if (!box) {
      rq_scs_store(b, rq_load_var(b, index, vars->candidate.barycentrics),
                   u.rec8, HK_RAY_TRIANGLE);
   }
   /* the triangle's quad leaf (a box keeps none: positions are a
    * triangle's), as the quad programs' commits keep it
    */
   nir_def *pa = box ? nir_imm_int64(b, 0)
                     : rq_load_var(b, index, vars->candidate.primitive_addr);
   rq_unit_store_prim(b, &u, pa);
   nir_def *h = rq_scs_load(b, u.rec8, HK_RAY_HEADER, 1);
   nir_def *copy = nir_bcsel(b, nir_test_mask(b, h, 1 << 19),
                             nir_imm_int(b, HK_RAY_OBJECT), nir_imm_int(b, 0));
   rq_scs_store(b, t, nir_iadd(b, u.ray, copy), 0x18);
   /* the candidate's instance leaf: a buffered candidate's may be another
    * than the one the walk now waits in (CandidateInstanceLeaf)
    */
   nir_def *ia = rq_load_var(b, index, vars->candidate.instance_addr);
   for (unsigned j = 0; j < 3; ++j) {
      rq_scs_store(b, nir_u2u16(b, nir_ushr_imm(b, ia, 16 * j)), u.rec6,
                   HK_RAY_LEAF + 2 * j);
   }
   rq_scs_store(b, nir_ior_imm(b, nir_iand_imm(b, h, ~0x1f000000u), 0x01000000),
                u.rec8, HK_RAY_HEADER);
   nir_pop_if(b, NULL);
}

static void
rq_unit_confirm(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   rq_unit_commit(b, index, vars, rq_load_var(b, index, vars->candidate.t),
                  false);
}

/* A triangle's vertex positions from its quad leaf (the address with the
 * triangle in bit 0, a committed one's from the record, HK_RAY_PRIM_LO; 0
 * for none): the original's vertex j is the stored triangle's (j - r) mod 3
 * (r its primitive word's 31:30), T0 = v0 v1 v2, T1 = v2 v1 v3; a leaf's x,
 * y and z rows at +0x04, +0x14, +0x24
 */
static nir_def *
rq_unit_positions(nir_builder *b, nir_def *addr, unsigned column)
{
   /* the else value before the if: nir_if_phi's sources come from its
    * branches (a constant built after the if breaks nir_validate)
    */
   nir_def *zero = nir_imm_zero(b, 3, 32);
   nir_def *pos;
   nir_push_if(b, nir_ine_imm(b, addr, 0));
   {
      nir_def *leaf = nir_iand_imm(b, addr, ~63ull);
      nir_def *tri = nir_u2u32(b, nir_iand_imm(b, addr, 1));
      nir_def *id = nir_load_global(
         b, 1, 32, nir_iadd(b, leaf, nir_u2u64(b, nir_iadd_imm(b, nir_imul_imm(b, tri, 4), 0x38))));
      nir_def *rot = nir_ushr_imm(b, id, 30);
      nir_def *k = nir_umod_imm(b, nir_isub(b, nir_imm_int(b, column + 3), rot), 3);
      nir_def *n = nir_bcsel(b, nir_ieq_imm(b, k, 0), nir_imul_imm(b, tri, 2),
                             nir_bcsel(b, nir_ieq_imm(b, k, 1), nir_imm_int(b, 1),
                                       nir_iadd_imm(b, tri, 2)));
      nir_def *c[3];
      for (unsigned i = 0; i < 3; ++i) {
         c[i] = nir_load_global(
            b, 1, 32,
            nir_iadd(b, leaf, nir_u2u64(b, nir_iadd_imm(b, nir_imul_imm(b, n, 4),
                                                         4 + 16 * i))));
      }
      pos = nir_vec(b, c, 3);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, pos, zero);
}

/* G15's instance leaf's getters and a quad leaf's vertex positions for a
 * ray-tracing pipeline's stages (hk_nir_ray_tracing.h)
 */
nir_def *
hk_nir_g15_instance_value(nir_builder *b, nir_def *leaf,
                          nir_ray_query_value value, unsigned column,
                          nir_def *origin, nir_def *direction)
{
   return lower_rq_load_unit(b, leaf, value, column, origin, direction);
}

nir_def *
hk_nir_g15_positions(nir_builder *b, nir_def *addr, unsigned column)
{
   return rq_unit_positions(b, addr, column);
}

/* A walk the shader leaves while it waits on a hand-back, ended in the unit:
 * both copies' tmax below any entry, so that every node and leaf the walk has
 * left fails its test, and the walk resumed until the unit answers without a
 * hand-back (at most 64 times: the unit's own requests). The committed hit is
 * already the query's (rq_unit_read_committed, the confirms), and nothing
 * reads the record after. Left suspended, the walk was still in the unit when
 * the invocation's next query issued on the slot: at one entry, each of
 * traversal_control.ahit_terminate_ray's 36 terminated walks is drained, none
 * left (36 left without the drain; hwrt-cp77-q, #773).
 * Metal's abort only marks its query done (agx.intersection_query.abort):
 * its walk waits in the unit only when its candidates fill their segment.
 */
static void
rq_unit_drain(nir_builder *b, const struct rq_unit_at *u)
{
   nir_def *below = nir_imm_float(b, -FLT_MAX);
   rq_scs_store(b, below, u->ray, 0x18);
   rq_scs_store(b, below, nir_iadd_imm(b, u->ray, HK_RAY_OBJECT), 0x18);

   nir_variable *n =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rq_drain");
   nir_store_var(b, n, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *w = rq_scs_load(b, u->rec8, HK_RAY_COMMITTED + 4, 1);
      nir_def *i = nir_load_var(b, n);
      nir_break_if(b, nir_ior(b, nir_inot(b, nir_test_mask(b, w, 1u << 30)),
                              nir_uge_imm(b, i, 64)));
      nir_store_var(b, n, nir_iadd_imm(b, i, 1), 1);
      rq_scs_store(b, nir_imm_ivec2(b, 0, 0), u->rec8, HK_RAY_HB_META);
      rq_scs_store(b, nir_iand_imm(b, w, ~(1u << 30)), u->rec8,
                   HK_RAY_COMMITTED + 4);
      nir_continue_ray_agx(b, u->slot);
   }
   nir_pop_loop(b, NULL);
}

/* [tr] the candidate path's query record at the walk's end, an
 * invocation's: 0x5d000000 | the resumes, sr106, CommittedCommon; the
 * Header, the committed t, the state (3 the end, 4 lost: another query took
 * the slot, the unit restarted a group, or 65536 resumes; 5 left by the
 * shader), the last hand-back's key
 */
static void
rq_unit_trace_end(nir_builder *b, nir_def *index, struct ray_query_vars *vars,
                  const struct rq_unit_at *u, nir_def *state)
{
   if (!hk_hwrt_trace_va)
      return;
   nir_def *inv = nir_iand_imm(
      b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0), 4095);
   nir_def *at = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, inv, 32)),
                              hk_hwrt_trace_va + HK_RAY_TRACE_QUERY);
   nir_def *cc = rq_scs_load(b, u->rec8, HK_RAY_COMMITTED, 2);
   nir_store_global(
      b,
      nir_vec4(b,
               nir_ior_imm(b, nir_umin(b, rq_load_var(b, index, vars->resumes),
                                       nir_imm_int(b, 0xffff)),
                           0x5d000000),
               u->slot, nir_channel(b, cc, 0), nir_channel(b, cc, 1)),
      at, .align_mul = 32);
   nir_store_global(b,
                    nir_vec4(b, rq_scs_load(b, u->rec8, HK_RAY_HEADER, 1),
                             rq_load_var(b, index, vars->closest.t), state,
                             rq_load_var(b, index, vars->hb_last)),
                    nir_iadd_imm(b, at, 16), .align_mul = 16);
   /* the push's records for the slot (program 1, its four group lanes), as
    * they stand now: their starts summed into the issue record's last word
    */
   nir_def *pr = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, u->slot, 128)),
                              hk_hwrt_trace_va + 1 * HK_RAY_TRACE_PROG);
   nir_def *starts = nir_imm_int(b, 0);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *w0 = nir_load_global(b, 1, 32, nir_iadd_imm(b, pr, 32 * i),
                                    .align_mul = 32,
                                    .access = ACCESS_COHERENT | ACCESS_VOLATILE);
      starts = nir_iadd(b, starts, nir_iand_imm(b, w0, 0xffff));
   }
   nir_def *at3 = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, inv, 32)),
                               hk_hwrt_trace_va + HK_RAY_TRACE_QUERY3 + 28);
   nir_store_global(b, starts, at3, .align_mul = 4);
}

/* The shader leaves a walk (terminate, or accept-first after a confirm):
 * no release, as Metal's abort; a walk that waits on a hand-back drained
 */
static void
rq_unit_abandon(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   nir_push_if(b, rq_unit_ours(b, index, vars));
   {
      struct rq_unit_at u = rq_unit_at(b);
      rq_unit_trace_end(b, index, vars, &u, nir_imm_int(b, 5));
      /* [tr] HK_HWRT_DRAIN=0: no drain (r331's abandon) */
      const char *dr = os_get_option("HK_HWRT_DRAIN");
      const bool drain = !dr || atoi(dr);
      /* [tr] a walk left in the unit, counted, its slot marked (a drained
       * one counted in word 2, its slot not marked)
       */
      if (hk_hwrt_trace_va && drain) {
         nir_global_atomic(b, 32, nir_imm_int64(b, hk_hwrt_trace_va + HK_RAY_TRACE_LEFT + 8),
                           nir_imm_int(b, 1), .atomic_op = nir_atomic_op_iadd);
      } else if (hk_hwrt_trace_va) {
         nir_global_atomic(b, 32, nir_imm_int64(b, hk_hwrt_trace_va + HK_RAY_TRACE_LEFT),
                           nir_imm_int(b, 1), .atomic_op = nir_atomic_op_iadd);
         nir_store_global(
            b, nir_imm_int(b, 1),
            nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, nir_iand_imm(b, u.slot, 4095), 4)),
                         hk_hwrt_trace_va + HK_RAY_TRACE_LEFT + 64),
            .align_mul = 4);
      }
      if (drain)
         rq_unit_drain(b, &u);
   }
   nir_pop_if(b, NULL);
   rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_DONE), 0x1);
}

/* [tr] an issue on a slot whose last walk was left in the unit, counted */
static void
rq_unit_trace_left_issue(nir_builder *b, const struct rq_unit_at *u)
{
   if (!hk_hwrt_trace_va)
      return;
   nir_def *at =
      nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, nir_iand_imm(b, u->slot, 4095), 4)),
                   hk_hwrt_trace_va + HK_RAY_TRACE_LEFT + 64);
   nir_def *left = nir_load_global(b, 1, 32, at, .align_mul = 4,
                                   .access = ACCESS_COHERENT | ACCESS_VOLATILE);
   nir_push_if(b, nir_ine_imm(b, left, 0));
   {
      nir_global_atomic(b, 32, nir_imm_int64(b, hk_hwrt_trace_va + HK_RAY_TRACE_LEFT + 4),
                        nir_imm_int(b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_store_global(b, nir_imm_int(b, 0), at, .align_mul = 4);
   }
   nir_pop_if(b, NULL);
}

/* rayQueryProceedEXT on the candidate path (above). The walk runs on in the
 * unit while the buffer has room: each leaf handed back is tested at once
 * and its hits kept in the query's buffer, then the walk resumes; the
 * buffer is handed to the shader one candidate a proceed once the walk has
 * ended, or when it is full (the walk then waits in the unit, as Metal's
 * query waits when its RayQueryCandidates segment is full). A candidate
 * whose t is no longer below the committed t (a nearer opaque hit or a
 * confirm since) is dropped, and with terminate-on-first-hit none is handed
 * on once a hit is committed.
 */
static nir_def *
lower_rq_proceed_unit_cand(nir_builder *b, nir_def *index,
                           struct ray_query_vars *vars)
{
   nir_variable *found =
      nir_local_variable_create(b->impl, glsl_bool_type(), "rq_found");
   nir_store_var(b, found, nir_imm_false(b), 1);
   /* CommittedCommon's high word as read right after intersect_ray or
    * continue_ray (the walk's answer, bit 62 a hand-back)
    */
   nir_variable *answer = NULL;
   if (!hk_hwrt_candx(1)) {
      answer = nir_local_variable_create(b->impl, glsl_uint_type(), "rq_answer");
      nir_store_var(b, answer, nir_imm_int(b, 0), 1);
   }

   nir_push_if(b, rq_load_var(b, index, vars->incomplete));
   {
      struct rq_unit_at u = rq_unit_at(b);

      nir_push_if(b, nir_ieq_imm(b, rq_load_var(b, index, vars->unit_state),
                                 RQ_IDLE));
      {
         rq_unit_trace_left_issue(b, &u);
         nir_def *a = rq_unit_start(b, index, vars, &u);
         if (answer)
            nir_store_var(b, answer, a, 1);
         nir_def *e = nir_iadd_imm(b, nir_load_var(b, vars->epoch), 1);
         nir_store_var(b, vars->epoch, e, 1);
         rq_store_var(b, index, vars->unit_epoch, e, 0x1);
         rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_ISSUED), 0x1);
         rq_store_var(b, index, vars->hb_next, nir_imm_int(b, 0), 0x1);
         rq_store_var(b, index, vars->hb_count, nir_imm_int(b, 0), 0x1);
         rq_store_var(b, index, vars->hb_last, nir_imm_int(b, ~0), 0x1);
         rq_store_var(b, index, vars->resumes, nir_imm_int(b, 0), 0x1);
         rq_store_var(b, index, vars->buf_count, nir_imm_int(b, 0), 0x1);
         rq_store_var(b, index, vars->buf_next, nir_imm_int(b, 0), 0x1);
      }
      nir_pop_if(b, NULL);

      nir_loop *loop = nir_push_loop(b);
      {
         /* a continue needs the construct (nir_validate) */
         nir_loop_add_continue_construct(loop);

         /* Another query issued on the slot while this walk waited: its
          * record is no longer this walk's (the leaves, the meta word), so
          * nothing of it is read; the buffer is still handed on
          */
         nir_push_if(b, nir_iand(b, nir_ieq_imm(b, rq_load_var(b, index, vars->unit_state),
                                                RQ_SUSPENDED),
                                 nir_ine(b, nir_load_var(b, vars->epoch),
                                         rq_load_var(b, index, vars->unit_epoch))));
         {
            rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_LOST), 0x1);
         }
         nir_pop_if(b, NULL);

         /* The unit's answer after intersect_ray or continue_ray: bit 62 a
          * hand-back (leaves, or the unit's own request), else the end, its
          * committed hit read while the record is still this walk's
          */
         nir_push_if(b, nir_ieq_imm(b, rq_load_var(b, index, vars->unit_state),
                                    RQ_ISSUED));
         {
            nir_def *w = answer ? nir_load_var(b, answer)
                                : rq_scs_load(b, u.rec8, HK_RAY_COMMITTED + 4, 1);
            nir_push_if(b, nir_test_mask(b, w, 1u << 30));
            {
               nir_def *meta = rq_scs_load(b, u.rec8, HK_RAY_HB_META, 1);
               nir_def *n = nir_iand_imm(b, meta, 0xf);
               nir_def *lo0 = rq_scs_load(b, u.rec8, HK_RAY_HB_AT(0), 1);
               nir_def *il = nir_u2u32(b, nir_load_scs_agx(
                                             b, 1, 16, u.rec6,
                                             .base = HK_RAY_LEAF + 0xc0));
               nir_def *key = nir_ixor(b, lo0, nir_ishl_imm(b, il, 16));
               nir_def *last = rq_load_var(b, index, vars->hb_last);
               nir_def *restart =
                  nir_iand(b, nir_ine_imm(b, n, 0), nir_ieq(b, key, last));
               rq_store_var(b, index, vars->hb_last,
                            nir_bcsel(b, nir_ine_imm(b, n, 0), key, last), 0x1);
               rq_store_var(b, index, vars->unit_state,
                            nir_bcsel(b, restart, nir_imm_int(b, RQ_LOST),
                                      nir_imm_int(b, RQ_SUSPENDED)),
                            0x1);
               rq_store_var(b, index, vars->hb_count,
                            nir_bcsel(b, restart, nir_imm_int(b, 0), n), 0x1);
               rq_store_var(b, index, vars->hb_next, nir_imm_int(b, 0), 0x1);
               rq_unit_read_committed(b, index, vars, &u);
            }
            nir_push_else(b, NULL);
            {
               rq_unit_read_committed(b, index, vars, &u);
               rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_DONE),
                            0x1);
               rq_store_var(b, index, vars->hb_count, nir_imm_int(b, 0), 0x1);
               rq_store_var(b, index, vars->hb_next, nir_imm_int(b, 0), 0x1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);

         nir_def *st = rq_load_var(b, index, vars->unit_state);
         nir_def *bc = rq_load_var(b, index, vars->buf_count);
         nir_def *room =
            nir_iand(b, nir_ieq_imm(b, st, RQ_SUSPENDED),
                     nir_ult_imm(b, bc, vars->buf_size));

         /* The next triangle of the leaves handed back, or the next box
          * (a box leaf's second turn does nothing), against the ray in the
          * copy the walk is on and its tmax, the nearest committed t; a hit
          * goes to the buffer: a box with its entry t, its opacity in the
          * geometry word's bit 31 and bit 1 of its address
          */
         nir_def *k = rq_load_var(b, index, vars->hb_next);
         nir_push_if(b, nir_iand(b, room,
                                 nir_ult(b, k, nir_imul_imm(b, rq_load_var(b, index, vars->hb_count), 2))));
         {
            rq_store_var(b, index, vars->hb_next, nir_iadd_imm(b, k, 1), 0x1);
            nir_def *j = nir_ushr_imm(b, k, 1);
            nir_def *tri = nir_iand_imm(b, k, 1);
            nir_def *at = nir_bcsel(
               b, nir_ult_imm(b, j, 2), nir_iadd_imm(b, nir_imul_imm(b, j, 4), 0x400),
               nir_bcsel(b, nir_ult_imm(b, j, 4),
                         nir_iadd_imm(b, nir_imul_imm(b, j, 4), 0x500 - 8),
                         nir_imm_int(b, HK_RAY_HB_AT(4))));
            nir_def *lo = rq_scs_load(b, nir_iadd(b, u.rec8, at), 0, 1);
            nir_def *hi = nir_ushr_imm(b, rq_scs_load(b, u.rec8, HK_RAY_HB_META, 1), 16);
            nir_def *leaf = nir_pack_64_2x32_split(b, lo, hi);

            nir_def *h = rq_scs_load(b, u.rec8, HK_RAY_HEADER, 1);
            nir_def *copy = nir_bcsel(b, nir_test_mask(b, h, 1 << 19),
                                      nir_imm_int(b, HK_RAY_OBJECT),
                                      nir_imm_int(b, 0));
            nir_def *ray = nir_iadd(b, u.ray, copy);
            nir_def *r0 = rq_scs_load(b, ray, 0, 4);
            nir_def *r1 = rq_scs_load(b, ray, 0x10, 4);
            nir_def *o = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                                  nir_channel(b, r1, 0));
            nir_def *d = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                                  nir_channel(b, r1, 1));
            nir_def *tmin = rq_load_var(b, index, vars->tmin);
            nir_def *type = nir_load_global(b, 1, 32, leaf, .align_mul = 16);
            nir_def *box = nir_ieq_imm(b, nir_iand_imm(b, type, 0xff), HK_G15_LEAF_BOX);

            struct hk_g15_tri x;
            nir_def *paddr;
            nir_push_if(b, box);
            {
               nir_def *inv = nir_bcsel(b, nir_feq_imm(b, d, 0.0),
                                        nir_imm_vec3(b, FLT_MAX, FLT_MAX, FLT_MAX),
                                        nir_frcp(b, d));
               struct hk_g15_box y =
                  hk_g15_box_test(b, leaf, o, inv, tmin, nir_channel(b, r1, 2));
               nir_def *ids = nir_load_global(b, 2, 32, nir_iadd_imm(b, leaf, 0x1c),
                                              .align_mul = 4);
               nir_def *opaque, *culled;
               hk_g15_box_flags(b, nir_channel(b, ids, 0), h, &opaque, &culled);
               nir_def *zf = nir_imm_float(b, 0.0);
               x.hit = nir_iand(b, y.hit, nir_ieq_imm(b, tri, 0));
               x.t = y.t;
               x.u = zf;
               x.v = zf;
               x.prim = nir_iand_imm(b, nir_channel(b, ids, 1), 0x3fffffff);
               x.geom = nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff);
               x.front = opaque;
               paddr = nir_ior_imm(b, leaf, 2);
            }
            nir_push_else(b, NULL);
            struct hk_g15_tri xt;
            nir_def *tpaddr;
            {
               struct hk_g15_wbw r;
               hk_g15_wbw_init(b, o, d, nir_channel(b, r1, 3), h, &r);
               xt = hk_g15_tri_test(b, leaf, tri, &r, tmin, nir_channel(b, r1, 2));
               tpaddr = nir_ior(b, leaf, nir_u2u64(b, tri));
            }
            nir_pop_if(b, NULL);
            x.hit = nir_if_phi(b, x.hit, xt.hit);
            x.t = nir_if_phi(b, x.t, xt.t);
            x.u = nir_if_phi(b, x.u, xt.u);
            x.v = nir_if_phi(b, x.v, xt.v);
            x.prim = nir_if_phi(b, x.prim, xt.prim);
            x.geom = nir_if_phi(b, x.geom, xt.geom);
            x.front = nir_if_phi(b, x.front, xt.front);
            paddr = nir_if_phi(b, paddr, tpaddr);

            nir_push_if(b, x.hit);
            {
               nir_def *halves[3];
               for (unsigned i = 0; i < 3; ++i) {
                  halves[i] = nir_u2u64(
                     b, nir_load_scs_agx(b, 1, 16, u.rec6,
                                         .base = HK_RAY_LEAF + 0xc0 + 2 * i));
               }
               nir_def *inst = nir_ior(
                  b, nir_ior(b, halves[0], nir_ishl_imm(b, halves[1], 16)),
                  nir_ishl_imm(b, halves[2], 32));
               /* bit 31: a triangle's front facing, a box's opacity */
               nir_def *geom = nir_ior(b, x.geom,
                                       nir_bcsel(b, x.front, nir_imm_int(b, 1u << 31),
                                                 nir_imm_int(b, 0)));
               nir_def *his = nir_ior(
                  b, nir_iand_imm(b, nir_unpack_64_2x32_split_y(b, paddr), 0xffff),
                  nir_ishl_imm(b, nir_unpack_64_2x32_split_y(b, inst), 16));
               nir_def *e = nir_imul_imm(b, bc, 2);
               rq_store_array(b, index, vars->buf, e,
                              nir_vec4(b, x.t, x.u, x.v, x.prim), 0xf);
               rq_store_array(b, index, vars->buf, nir_iadd_imm(b, e, 1),
                              nir_vec4(b, geom, nir_unpack_64_2x32_split_x(b, paddr),
                                       nir_unpack_64_2x32_split_x(b, inst), his),
                              0xf);
               rq_store_var(b, index, vars->buf_count, nir_iadd_imm(b, bc, 1), 0x1);
            }
            nir_pop_if(b, NULL);
            nir_jump(b, nir_jump_continue);
         }
         nir_pop_if(b, NULL);

         /* The leaves done and room left: the walk resumes */
         nir_push_if(b, room);
         {
            nir_def *resumes = rq_load_var(b, index, vars->resumes);
            nir_push_if(b, nir_uge_imm(b, resumes, 1 << 16));
            {
               rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_LOST), 0x1);
            }
            nir_push_else(b, NULL);
            {
               rq_store_var(b, index, vars->resumes, nir_iadd_imm(b, resumes, 1), 0x1);
               rq_scs_store(b, nir_imm_ivec2(b, 0, 0), u.rec8, HK_RAY_HB_META);
               nir_def *w = rq_scs_load(b, u.rec8, HK_RAY_COMMITTED + 4, 1);
               rq_scs_store(b, nir_iand_imm(b, w, ~(1u << 30)), u.rec8,
                            HK_RAY_COMMITTED + 4);
               /* [tr] HK_HWRT_HIST: the lanes resumed */
               hk_nir_hist_count(b, HK_RAY_HIST_QUERY + 2, nir_imm_true(b));
               nir_continue_ray_agx(b, u.slot);
               if (answer) {
                  nir_store_var(b, answer,
                                rq_scs_load(b, u.rec8, HK_RAY_COMMITTED + 4, 1), 1);
               }
               rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_ISSUED),
                            0x1);
            }
            nir_pop_if(b, NULL);
            nir_jump(b, nir_jump_continue);
         }
         nir_pop_if(b, NULL);

         /* The buffer, one candidate a proceed: the walk is over (or lost),
          * or it waits with the buffer full. A candidate still nearer than
          * the nearest committed t, which starts as the ray's tmax: a
          * triangle strictly (the walk's, hk_nir_ray_tracing.c), a box while
          * its entry is not past it, Vulkan's closed interval as the box
          * test's (hk_g15_box_test), so that a ray with tmin = tmax inside a
          * box still meets it
          */
         nir_def *bn = rq_load_var(b, index, vars->buf_next);
         nir_push_if(b, nir_ult(b, bn, bc));
         {
            rq_store_var(b, index, vars->buf_next, nir_iadd_imm(b, bn, 1), 0x1);
            nir_def *e = nir_imul_imm(b, bn, 2);
            nir_def *e0 = rq_load_array(b, index, vars->buf, e);
            nir_def *e1 = rq_load_array(b, index, vars->buf, nir_iadd_imm(b, e, 1));
            nir_def *t = nir_channel(b, e0, 0);
            /* a box: bit 1 of its address, its opacity in bit 31 */
            nir_def *box = nir_test_mask(b, nir_channel(b, e1, 1), 2);
            nir_def *ct = rq_load_var(b, index, vars->closest.t);
            nir_def *nearer = nir_bcsel(b, box, nir_fge(b, ct, t), nir_flt(b, t, ct));
            nir_def *tofh = nir_iand(
               b,
               nir_test_mask(b, rq_load_var(b, index, vars->flags),
                             SpvRayFlagsTerminateOnFirstHitKHRMask),
               nir_ine_imm(b, rq_load_var(b, index, vars->closest.intersection_type),
                           intersection_type_none));
            nir_push_if(b, nir_iand(b, nearer, nir_inot(b, tofh)));
            {
               nir_def *geom = nir_channel(b, e1, 0);
               nir_def *his = nir_channel(b, e1, 3);
               nir_def *inst = nir_pack_64_2x32_split(b, nir_channel(b, e1, 2),
                                                      nir_ushr_imm(b, his, 16));
               nir_def *b31 = nir_test_mask(b, geom, 1u << 31);
               rq_store_var(b, index, vars->candidate.t, t, 0x1);
               rq_store_var(b, index, vars->candidate.primitive_id,
                            nir_channel(b, e0, 3), 0x1);
               rq_store_var(b, index, vars->candidate.geometry_id_and_flags,
                            nir_iand_imm(b, geom, 0x3FFFFFFF), 0x1);
               rq_store_var(b, index, vars->candidate.frontface,
                            nir_iand(b, b31, nir_inot(b, box)), 0x1);
               rq_store_var(b, index, vars->candidate.barycentrics,
                            nir_channels(b, e0, 0x6), 0x3);
               rq_store_var(b, index, vars->candidate.opaque,
                            nir_iand(b, b31, box), 0x1);
               rq_store_var(b, index, vars->candidate.intersection_type,
                            nir_bcsel(b, box, nir_imm_int(b, intersection_type_aabb),
                                      nir_imm_int(b, intersection_type_triangle)),
                            0x1);
               rq_store_var(b, index, vars->candidate.primitive_addr,
                            nir_pack_64_2x32_split(b, nir_channel(b, e1, 1),
                                                   nir_iand_imm(b, his, 0xffff)),
                            0x1);
               rq_store_var(b, index, vars->candidate.instance_addr, inst, 0x1);
               rq_store_var(
                  b, index, vars->candidate.sbt_offset_and_flags,
                  nir_ushr_imm(b, nir_load_global(b, 1, 32, nir_iadd_imm(b, inst, 8)),
                               4),
                  0x1);
               nir_store_var(b, found, nir_imm_true(b), 1);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);
            nir_jump(b, nir_jump_continue);
         }
         nir_pop_if(b, NULL);

         /* The buffer handed on: the walk goes on if it waits, else the
          * query ends. No release here: each lane releases a share of its
          * clique's rays and records, not its own, and the other lanes'
          * walks may still wait on a hand-back (#757: a lane done zeroed its
          * neighbours' tmax and instance leaves). The entry point's end
          * releases, as Metal's kernel does after its loop
          * (hk_nir_lower_ray_queries)
          */
         rq_store_var(b, index, vars->buf_count, nir_imm_int(b, 0), 0x1);
         rq_store_var(b, index, vars->buf_next, nir_imm_int(b, 0), 0x1);
         nir_push_if(b, nir_ine_imm(b, st, RQ_SUSPENDED));
         {
            rq_unit_trace_end(b, index, vars, &u, st);
            rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
            rq_store_var(b, index, vars->unit_state, nir_imm_int(b, RQ_DONE), 0x1);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, found);
}

static void
lower_rq_terminate(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
                   struct ray_query_vars *vars)
{
   rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
   if (vars->cand)
      rq_unit_abandon(b, index, vars);
}

bool
hk_nir_lower_ray_queries(struct nir_shader *shader, enum hk_rq_mode mode)
{
   bool progress = false;
   struct hash_table *query_ht = _mesa_pointer_hash_table_create(NULL);
   unsigned queries = 0;

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query)
         queries += ray_query_count(var);
   }

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_variable_in_list(var, &impl->locals) {
         if (var->data.ray_query)
            queries += ray_query_count(var);
      }
   }

   unsigned stack_size = ray_query_stack_size(queries);
   unsigned buf_size = ray_query_buf_size(queries);

   /* The candidate path: the invocation's epoch, 0 at the entry point's start */
   nir_variable *epoch = NULL;
   if (mode == HK_RQ_UNIT && queries && hk_hwrt_cand()) {
      epoch = nir_variable_create(shader, nir_var_shader_temp, glsl_uint_type(),
                                  "hk_rq_epoch");
      nir_builder eb =
         nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(shader)));
      nir_store_var(&eb, epoch, nir_imm_int(&eb, 0), 1);
   }

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (!var->data.ray_query)
         continue;

      lower_ray_query(shader, var, stack_size, query_ht, epoch,
                      ray_query_var_buf_size(var, queries, buf_size));

      progress = true;
   }

   nir_foreach_function(function, shader) {
      if (!function->impl)
         continue;

      nir_builder builder = nir_builder_create(function->impl);

      nir_foreach_variable_in_list(var, &function->impl->locals) {
         if (!var->data.ray_query)
            continue;

         lower_ray_query(shader, var, stack_size, query_ht, epoch,
                         ray_query_var_buf_size(var, queries, buf_size));

         progress = true;
      }

      nir_foreach_block(block, function->impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);

            if (!nir_intrinsic_is_ray_query(intrinsic->intrinsic))
               continue;

            nir_deref_instr *ray_query_deref =
               nir_def_as_deref(intrinsic->src[0].ssa);
            nir_def *index = NULL;

            if (ray_query_deref->deref_type == nir_deref_type_array) {
               index = ray_query_deref->arr.index.ssa;
               ray_query_deref = nir_def_as_deref(ray_query_deref->parent.ssa);
            }

            assert(ray_query_deref->deref_type == nir_deref_type_var);

            struct ray_query_vars *vars =
               (struct ray_query_vars *)_mesa_hash_table_search(
                  query_ht, ray_query_deref->var)
                  ->data;

            builder.cursor = nir_before_instr(instr);

            nir_def *new_dest = NULL;

            switch (intrinsic->intrinsic) {
            case nir_intrinsic_rq_confirm_intersection:
               lower_rq_confirm_intersection(&builder, index, intrinsic, vars);
               break;
            case nir_intrinsic_rq_generate_intersection:
               lower_rq_generate_intersection(&builder, index, intrinsic, vars);
               break;
            case nir_intrinsic_rq_initialize:
               lower_rq_initialize(&builder, index, intrinsic, vars);
               break;
            case nir_intrinsic_rq_load:
               new_dest =
                  lower_rq_load(&builder, index, intrinsic, vars, mode);
               break;
            case nir_intrinsic_rq_proceed:
               new_dest =
                  mode == HK_RQ_SOFTWARE
                     ? lower_rq_proceed(&builder, index, vars)
                  : mode == HK_RQ_UNIT && vars->cand
                     ? lower_rq_proceed_unit_cand(&builder, index, vars)
                     : lower_rq_proceed_unit(&builder, index, vars, mode);
               break;
            case nir_intrinsic_rq_terminate:
               lower_rq_terminate(&builder, index, intrinsic, vars);
               break;
            default:
               UNREACHABLE("Unsupported ray query intrinsic!");
            }

            if (new_dest)
               nir_def_rewrite_uses(&intrinsic->def, new_dest);

            nir_instr_remove(instr);
            nir_instr_free(instr);

            progress = true;
         }
      }

      nir_progress(true, function->impl, nir_metadata_none);
   }

   ralloc_free(query_ht);

   /* The candidate path's release, once every lane's walk is over */
   if (epoch) {
      nir_builder eb =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(shader)));
      struct rq_unit_at u = rq_unit_at(&eb);
      rq_unit_release(&eb, &u);
   }

   if (progress) {
      NIR_PASS(_, shader, nir_lower_continue_constructs);
      NIR_PASS(_, shader, nir_lower_global_vars_to_local);
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);

      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_cse);
      NIR_PASS(_, shader, nir_opt_dce);
   }

   return progress;
}
