/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_compile.h"
#include "agx_uvs.h"
#include "hk_private.h"
#include "hk_shader.h"
#include "nir.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"

/*
 * G15's mesh stages in hardware, as Apple's compiler builds them
 * (spec/agx-g15c/mesh.md). Both stages are compute-form programs the VDM
 * runs; nothing goes through memory of the driver's.
 *
 * The mesh program keeps its outputs in threadgroup memory, after the
 * shader's own: the u8 indices, then each UVS slot as an array of
 * max_vertices dwords rounded up to 16 B, as each uvst's address is (see
 * pad_threadgroup), the slots in the order of the vertex shader's UVS
 * (agx_nir_lower_uvs: position, the varyings, the point size, the clip
 * distances). Its epilogue, Apple's agc.mesh.write_uvb, runs on SIMD group 0
 * after a barrier: it clamps the indices, puts the position through G15's
 * guard band and clamps the point size, allocates the vertex buffer
 * (allocate_uvb) and moves the indices and every slot there (uvst), the
 * group's lanes (32, or the threadgroup's size under 32) at a time.
 *
 * The object (task) program writes its payload at the pointer the hardware
 * gives each object threadgroup (sr96:sr97), after the mesh grid it launches
 * (HK_MESH_HW_PAYLOAD_GRID_B), then writes the grid itself: thread t its
 * component t (a uvsw with no slot), after a barrier. Without a task shader
 * a passthrough object program of three threads writes the draw's grid; a
 * draw past HK_MESH_HW_MAX_CHILDREN runs it as several object threadgroups,
 * each launching a slice whose base the mesh program adds to its workgroup
 * ID (hk_build_mesh_hw_passthrough).
 *
 * Not covered, so drawn as compute: per-primitive outputs (user ones, the
 * primitive ID, layer, viewport, culling: Apple's go through memory the
 * fragment shader reads, mesh.md), cull distances, outputs other than
 * 32-bit, more than Metal's 256 vertices or 512 primitives, a payload past
 * 16 KiB with the grid, threadgroup memory past 32 KiB, a task workgroup of
 * fewer than 3 threads.
 */

static nir_def *
load_param(nir_builder *b, unsigned offset, unsigned components,
           unsigned bit_size)
{
   nir_def *p = nir_load_mesh_param_buffer_poly(b);
   return nir_load_global_constant(b, components, bit_size,
                                   nir_iadd_imm(b, p, offset), .align_mul = 4);
}

/* Apple's barriers for the payload's handoff, as its compiler sets them
 * (mesh.md's captured object and mesh programs; AGX3.xml's barrier flags):
 * the object program's execution barrier after its body, with threadgroup
 * memory and bit 11 (0x961); its device-memory release, bit 11 again,
 * before the child counts (0xA44); the mesh program's device-memory acquire
 * before its payload loads (0x2C4). Bit 11 is a scope or a cache control
 * (not known which); ours had neither. */
#define HK_MESH_HW_BARRIER_OBJECT_END     0x961
#define HK_MESH_HW_BARRIER_OBJECT_RELEASE 0xa44
#define HK_MESH_HW_BARRIER_MESH_ACQUIRE   0x2c4

#define LOAD_PARAM(b, field, components, bit_size)                             \
   load_param(b, offsetof(struct hk_mesh_hw_params, field), components,        \
              bit_size)

/* The first stage's grid: the draw's, or its indirect buffer's */
static nir_def *
load_grid(nir_builder *b)
{
   return nir_load_global_constant(b, 3, 32, LOAD_PARAM(b, grid, 1, 64),
                                   .align_mul = 4);
}

static nir_def *
payload_base(nir_builder *b)
{
   nir_def *lo = nir_load_mesh_payload_lo_agx(b);
   nir_def *hi = nir_u2u32(b, nir_load_mesh_payload_hi_agx(b));
   return nir_pack_64_2x32_split(b, lo, hi);
}

/* [tr] HK_TR_PAYNULL: a payload read through a null address returns
 * 0x7fffffff in every component, so vkmeshgrid's records tell a null
 * payload pointer (base past the tasks, ID past the grid) from a slot that
 * holds zeros */
static nir_def *
tr_paynull(nir_builder *b, nir_def *payload, nir_def *v)
{
   if (!getenv("HK_TR_PAYNULL"))
      return v;

   unsigned n = v->num_components;
   nir_def *null = nir_replicate(b, nir_ieq_imm(b, payload, 0), n);
   nir_def *mark =
      nir_replicate(b, nir_imm_intN_t(b, 0x7fffffff, v->bit_size), n);
   return nir_bcsel(b, null, mark, v);
}

static nir_def *
payload_address(nir_builder *b, nir_def *payload, nir_intrinsic_instr *intr)
{
   nir_def *offset =
      nir_iadd_imm(b, nir_get_io_offset_src(intr)->ssa,
                   nir_intrinsic_base(intr) + HK_MESH_HW_PAYLOAD_GRID_B);

   return nir_iadd(b, payload, nir_u2u64(b, offset));
}

/* The workgroup ID, plus a mesh-only draw's slice base (base, or none) */
static nir_def *
workgroup_id(nir_builder *b, nir_variable *base)
{
   nir_def *id = nir_load_workgroup_id(b);

   return base ? nir_iadd(b, id, nir_load_var(b, base)) : id;
}

static nir_def *
global_invocation_id(nir_builder *b, nir_variable *base)
{
   const uint16_t *wg = b->shader->info.workgroup_size;

   return nir_iadd(
      b, nir_imul(b, workgroup_id(b, base), nir_imm_ivec3(b, wg[0], wg[1], wg[2])),
      nir_load_local_invocation_id(b));
}

/* The shared lowering of the system values both stages read */
static bool
lower_sysval(nir_builder *b, nir_intrinsic_instr *intr, nir_def *grid,
             nir_variable *base)
{
   nir_def *repl;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_num_workgroups:
      repl = grid;
      break;
   case nir_intrinsic_load_draw_id:
      repl = LOAD_PARAM(b, draw_id, 1, 32);
      break;
   case nir_intrinsic_load_global_invocation_id:
      repl = global_invocation_id(b, base);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, nir_u2uN(b, repl, intr->def.bit_size));
   return true;
}

struct mesh_hw_state {
   struct hk_mesh_hw_info *info;
   struct agx_unlinked_uvs_layout *uvs;
   uint8_t components[VARYING_SLOT_MAX];
   unsigned vpp;
   unsigned idx_base, vtx_base;

   /* A slot's array in vertices: max_vertices, 16 B aligned */
   unsigned vtx_stride;
   bool task, points, single_vary, psiz_written, unsupported;
   nir_variable *vertex_count, *primitive_count;

   /* Without a task shader, the slice's base (hk_build_mesh_hw_passthrough) */
   nir_variable *base;
};

/* Gather the per-vertex outputs' components, as agx_nir_lower_uvs, and what
 * the hardware path does not cover */
static bool
gather(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct mesh_hw_state *s = data;
   bool store = false;

   switch (intr->intrinsic) {
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_load_per_primitive_output:
      if (nir_intrinsic_io_semantics(intr).location !=
          VARYING_SLOT_PRIMITIVE_INDICES)
         s->unsupported = true;
      return false;

   case nir_intrinsic_store_per_vertex_output:
      store = true;
      break;
   case nir_intrinsic_load_per_vertex_output:
      break;
   default:
      return false;
   }

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned bit_size =
      store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;

   if (bit_size != 32 || sem.location == VARYING_SLOT_LAYER ||
       sem.location == VARYING_SLOT_VIEWPORT ||
       sem.location == VARYING_SLOT_PRIMITIVE_ID ||
       sem.location == VARYING_SLOT_CULL_DIST0 ||
       sem.location == VARYING_SLOT_CULL_DIST1 ||
       sem.location + sem.num_slots > 64) {
      s->unsupported = true;
      return false;
   }

   if (sem.location == VARYING_SLOT_PSIZ) {
      s->psiz_written |= store;
      return false;
   }

   unsigned components = nir_intrinsic_component(intr) +
                         (store ? util_last_bit(nir_intrinsic_write_mask(intr))
                                : intr->def.num_components);

   nir_src *offset = nir_get_io_offset_src(intr);
   if (nir_src_is_const(*offset)) {
      unsigned loc = sem.location + nir_src_as_uint(*offset);
      s->components[loc] = MAX2(s->components[loc], components);
   } else {
      for (unsigned i = 0; i < sem.num_slots; ++i)
         s->components[sem.location + i] = 4;
   }

   return false;
}

/* The UVS layout, as agx_nir_lower_uvs computes a vertex shader's */
static void
layout_uvs(nir_shader *nir, struct mesh_hw_state *s)
{
   struct agx_unlinked_uvs_layout *layout = s->uvs;
   memset(layout, 0, sizeof(*layout));

   unsigned sizes[UVS_NUM_GROUP] = {
      [UVS_POSITION] = 4,
      [UVS_PSIZ] = s->points,
      [UVS_CLIP_DIST] = nir->info.clip_distance_array_size,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(s->components); ++i) {
      if (i != VARYING_SLOT_POS && i != VARYING_SLOT_PSIZ && s->components[i]) {
         layout->components[i] = s->components[i];
         layout->written |= BITFIELD64_BIT(i);
         sizes[UVS_VARYINGS] += s->components[i];
      }
   }

   unsigned offs = 0;
   for (enum uvs_group g = 0; g < UVS_NUM_GROUP; ++g) {
      layout->group_offs[g] = offs;
      offs += sizes[g];
   }

   layout->size = offs;
   layout->user_size = sizes[UVS_VARYINGS];
   s->single_vary = util_is_power_of_two_nonzero64(layout->written);

   agx_pack(&layout->osel, OUTPUT_SELECT, cfg) {
      cfg.point_size = sizes[UVS_PSIZ];
      cfg.clip_distance_plane_0 = sizes[UVS_CLIP_DIST] > 0;
      cfg.clip_distance_plane_1 = sizes[UVS_CLIP_DIST] > 1;
      cfg.clip_distance_plane_2 = sizes[UVS_CLIP_DIST] > 2;
      cfg.clip_distance_plane_3 = sizes[UVS_CLIP_DIST] > 3;
      cfg.clip_distance_plane_4 = sizes[UVS_CLIP_DIST] > 4;
      cfg.clip_distance_plane_5 = sizes[UVS_CLIP_DIST] > 5;
      cfg.clip_distance_plane_6 = sizes[UVS_CLIP_DIST] > 6;
      cfg.clip_distance_plane_7 = sizes[UVS_CLIP_DIST] > 7;
   }

   agx_pack(&layout->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
      cfg.output_count_1 = offs;
      cfg.output_count_2 = offs;
   }
}

/* A UVS slot's index (16-bit), as agx_nir_lower_uvs's for a vertex shader */
static nir_def *
uvs_index(nir_builder *b, struct mesh_hw_state *s, nir_io_semantics sem,
          unsigned component, nir_def *offset)
{
   enum uvs_group group = sem.location == VARYING_SLOT_POS    ? UVS_POSITION
                          : sem.location == VARYING_SLOT_PSIZ ? UVS_PSIZ
                                                              : UVS_VARYINGS;
   nir_def *base;

   if (group == UVS_VARYINGS && !s->single_vary)
      base = nir_load_uvs_index_agx(b, .io_semantics = sem);
   else
      base = nir_imm_intN_t(b, s->uvs->group_offs[group], 16);

   return nir_iadd(b, nir_iadd_imm(b, base, component),
                   nir_imul_imm(b, nir_u2u16(b, offset), 4));
}

/* The threadgroup address of a slot's dword for a vertex */
static nir_def *
vertex_address(nir_builder *b, struct mesh_hw_state *s, nir_def *index,
               nir_def *vertex)
{
   nir_def *el = nir_iadd(
      b, nir_imul_imm(b, nir_u2u32(b, index), s->vtx_stride),
      nir_u2u32(b, vertex));

   return nir_iadd_imm(b, nir_imul_imm(b, el, 4), s->vtx_base);
}

static unsigned
static_vertex_address(struct mesh_hw_state *s, unsigned slot, unsigned vertex)
{
   return s->vtx_base + 4 * (slot * s->vtx_stride + vertex);
}

static void
lower_vertex_output(nir_builder *b, nir_intrinsic_instr *intr,
                    struct mesh_hw_state *s)
{
   bool store = intr->intrinsic == nir_intrinsic_store_per_vertex_output;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_def *vertex = intr->src[store ? 1 : 0].ssa;
   nir_def *offset = nir_get_io_offset_src(intr)->ssa;
   unsigned component = nir_intrinsic_component(intr);

   /* Only points have a point size */
   if (sem.location == VARYING_SLOT_PSIZ && !s->points) {
      if (!store) {
         nir_def_rewrite_uses(&intr->def,
                              nir_imm_floatN_t(b, 1.0, intr->def.bit_size));
      }

      return;
   }

   if (!store) {
      nir_def *comps[4];

      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         nir_def *index = uvs_index(b, s, sem, component + i, offset);
         comps[i] = nir_load_shared(b, 1, 32, vertex_address(b, s, index, vertex),
                                    .align_mul = 4);
      }

      nir_def_rewrite_uses(&intr->def,
                           nir_vec(b, comps, intr->def.num_components));
      return;
   }

   u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
      unsigned c = component + i;
      nir_def *value = nir_channel(b, intr->src[0].ssa, i);
      nir_def *index = uvs_index(b, s, sem, c, offset);

      nir_store_shared(b, value, vertex_address(b, s, index, vertex),
                       .align_mul = 4);

      /* The clip distances go to their varyings and to the clip group, as a
       * vertex shader's (agx_nir_lower_uvs) */
      if (sem.location == VARYING_SLOT_CLIP_DIST0 ||
          sem.location == VARYING_SLOT_CLIP_DIST1) {
         unsigned cd = 4 * (sem.location - VARYING_SLOT_CLIP_DIST0) + c;

         if (cd < b->shader->info.clip_distance_array_size) {
            nir_def *clip = nir_iadd_imm(
               b, nir_imul_imm(b, nir_u2u16(b, offset), 4),
               s->uvs->group_offs[UVS_CLIP_DIST] + cd);

            nir_store_shared(b, value, vertex_address(b, s, clip, vertex),
                             .align_mul = 4);
         }
      }
   }
}

/* The indices, a byte per corner, primitive after primitive */
static void
lower_indices(nir_builder *b, nir_intrinsic_instr *intr,
              struct mesh_hw_state *s)
{
   bool store = intr->intrinsic == nir_intrinsic_store_per_primitive_output;
   nir_def *primitive = intr->src[store ? 1 : 0].ssa;
   unsigned component = nir_intrinsic_component(intr);

   nir_def *base = nir_iadd_imm(b, nir_imul_imm(b, primitive, s->vpp),
                                s->idx_base + component);

   if (store) {
      u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
         nir_def *value = nir_channel(b, intr->src[0].ssa, i);
         nir_store_shared(b, nir_u2u8(b, value), nir_iadd_imm(b, base, i),
                          .align_mul = 1);
      }
   } else {
      nir_def *comps[4];

      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         comps[i] = nir_u2uN(
            b,
            nir_load_shared(b, 1, 8, nir_iadd_imm(b, base, i), .align_mul = 1),
            intr->def.bit_size);
      }

      nir_def_rewrite_uses(&intr->def,
                           nir_vec(b, comps, intr->def.num_components));
   }
}

static bool
lower_mesh(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct mesh_hw_state *s = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_load_per_vertex_output:
      lower_vertex_output(b, intr, s);
      nir_instr_remove(&intr->instr);
      return true;

   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_load_per_primitive_output:
      lower_indices(b, intr, s);
      nir_instr_remove(&intr->instr);
      return true;

   case nir_intrinsic_set_vertex_and_primitive_count:
      nir_store_var(b, s->vertex_count, intr->src[0].ssa, 1);
      nir_store_var(b, s->primitive_count, intr->src[1].ssa, 1);
      nir_instr_remove(&intr->instr);
      return true;

   case nir_intrinsic_barrier: {
      /* The outputs live in threadgroup memory */
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_shader_out))
         return false;

      nir_intrinsic_set_memory_modes(
         intr, (modes & ~nir_var_shader_out) | nir_var_mem_shared);
      return true;
   }

   case nir_intrinsic_load_task_payload: {
      nir_def *repl = nir_load_global(
         b, intr->def.num_components, intr->def.bit_size,
         payload_address(b, payload_base(b), intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      repl = tr_paynull(b, payload_base(b), repl);

      nir_def_replace(&intr->def, repl);
      return true;
   }

   case nir_intrinsic_load_num_workgroups:
      /* After a task shader, the grid it launched heads the payload */
      s->info->reads_grid = true;
      if (s->task) {
         nir_def *grid =
            nir_load_global(b, 3, 32, payload_base(b), .align_mul = 16);

         nir_def_replace(&intr->def, nir_u2uN(b, grid, intr->def.bit_size));
         return true;
      }

      return lower_sysval(b, intr, load_grid(b), s->base);

   case nir_intrinsic_load_workgroup_id:
      if (!s->base)
         return false;

      /* The new load sits before this one: the pass does not see it */
      nir_def_replace(&intr->def, nir_u2uN(b, workgroup_id(b, s->base),
                                           intr->def.bit_size));
      return true;

   default:
      return lower_sysval(b, intr, NULL, s->base);
   }
}

/* A padded threadgroup's IDs (pad_threadgroup): the shader's own, from the
 * index the hardware gives in the 32 x 1 x 1 it runs */
static bool
lower_padded_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const uint16_t *wg = data;
   nir_def *repl;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_local_invocation_id: {
      nir_def *i = nir_u2u32(b, nir_load_local_invocation_index(b));

      repl = nir_vec3(b, nir_umod_imm(b, i, wg[0]),
                      nir_umod_imm(b, nir_udiv_imm(b, i, wg[0]), wg[1]),
                      nir_udiv_imm(b, i, wg[0] * wg[1]));
      break;
   }
   case nir_intrinsic_load_workgroup_size:
      repl = nir_imm_ivec3(b, wg[0], wg[1], wg[2]);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, nir_u2uN(b, repl, intr->def.bit_size));
   return true;
}

/*
 * A threadgroup under a SIMD group's 32 threads runs as one of 32: its
 * epilogue then moves the vertices 32 a uvst, the form Apple's compiler
 * emits at 256 vertices (mesh.md), each uvst's threadgroup address 128 B
 * after the last. A uvst from an address not 16 B aligned draws nothing
 * (inferred: a line or a triangle stored a vertex a uvst from one thread,
 * or from slots 12 B apart, drew nothing; a point, one uvst, drew). The
 * shader's invocations keep their IDs and the others skip its body, so they
 * reach only the epilogue. Not with quad derivatives, whose IDs the hardware
 * lays out.
 */
static bool
pad_threadgroup(nir_shader *nir, struct hk_mesh_hw_info *info)
{
   const uint16_t *wg = info->workgroup_size;
   unsigned threads = wg[0] * wg[1] * wg[2];

   /* [tr] HK_MESHHW_NOPAD: no padding, for the A/B */
   if (threads >= 32 || nir->info.derivative_group != DERIVATIVE_GROUP_NONE ||
       getenv("HK_MESHHW_NOPAD"))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_shader_intrinsics_pass(nir, lower_padded_id, nir_metadata_control_flow,
                              (void *)wg);

   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_push_if(&b, nir_ult_imm(&b, nir_load_local_invocation_index(&b), threads));
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, NULL);

   info->workgroup_size[0] = 32;
   info->workgroup_size[1] = 1;
   info->workgroup_size[2] = 1;
   nir->info.workgroup_size[0] = 32;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   return true;
}

/* Apple's agc.mesh.write_uvb (mesh.md), on SIMD group 0 */
static void
emit_epilogue(nir_builder *b, struct mesh_hw_state *s)
{
   const struct hk_mesh_hw_info *info = s->info;
   const struct agx_unlinked_uvs_layout *uvs = s->uvs;

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   nir_push_if(b, nir_ieq_imm(b, nir_load_subgroup_id(b), 0));
   {
      /* The counts are the first invocation's (OpSetMeshOutputsEXT), which
       * a padded threadgroup's other lanes never set */
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *verts = nir_umin(
         b, nir_read_invocation(b, nir_load_var(b, s->vertex_count), zero),
         nir_imm_int(b, info->max_vertices));
      nir_def *prims = nir_umin(
         b, nir_read_invocation(b, nir_load_var(b, s->primitive_count), zero),
         nir_imm_int(b, info->max_primitives));
      prims = nir_bcsel(b, nir_ieq_imm(b, verts, 0), nir_imm_int(b, 0), prims);

      nir_def *nidx = nir_imul_imm(b, prims, s->vpp);
      nir_def *ndw = nir_ushr_imm(b, nir_iadd_imm(b, nidx, 3), 2);
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *last = nir_iadd_imm(b, verts, -1);

      /* SIMD group 0's lanes: a threadgroup under 32 threads has fewer, and
       * each uvst moves only the active lanes' dwords (Apple's 8-thread,
       * 4-vertex capture needs no more) */
      const uint16_t *wg = b->shader->info.workgroup_size;
      unsigned lanes = MIN2(32, wg[0] * wg[1] * wg[2]);

      unsigned idx_chunks =
         DIV_ROUND_UP(DIV_ROUND_UP(info->max_primitives * s->vpp, 4), lanes);
      unsigned vtx_chunks = DIV_ROUND_UP(info->max_vertices, lanes);

      /* Each lane's dword of indices: clamped to the vertices, the bytes past
       * the count zeroed, as Apple's epilogue */
      for (unsigned c = 0; c < idx_chunks; ++c) {
         nir_def *d = nir_iadd_imm(b, lane, lanes * c);

         nir_push_if(b, nir_ult(b, d, ndw));
         {
            nir_def *addr = nir_iadd_imm(b, nir_imul_imm(b, d, 4), s->idx_base);
            nir_def *w = nir_load_shared(b, 1, 32, addr, .align_mul = 4);
            nir_def *out = nir_imm_int(b, 0);

            for (unsigned k = 0; k < 4; ++k) {
               nir_def *index = nir_ubitfield_extract_imm(b, w, 8 * k, 8);
               nir_def *corner = nir_iadd_imm(b, nir_imul_imm(b, d, 4), k);

               index = nir_bcsel(b, nir_ult(b, corner, nidx),
                                 nir_umin(b, index, last), nir_imm_int(b, 0));
               out = nir_ior(b, out, nir_ishl_imm(b, index, 8 * k));
            }

            nir_store_shared(b, out, addr, .align_mul = 4);
         }
         nir_pop_if(b, NULL);
      }

      /* Each lane's vertex: the position through the guard band (hk_shader.c,
       * lower_guard_band) and the point size clamped (pointSizeRange), here
       * so that the shader read its own outputs back */
      unsigned psiz = uvs->group_offs[UVS_PSIZ];

      for (unsigned c = 0; c < vtx_chunks; ++c) {
         nir_def *v = nir_iadd_imm(b, lane, lanes * c);

         nir_push_if(b, nir_ult(b, v, verts));
         {
            for (unsigned k = 0; k < 2; ++k) {
               nir_def *addr = vertex_address(b, s, nir_imm_int(b, k), v);
               nir_def *x = nir_load_shared(b, 1, 32, addr, .align_mul = 4);

               nir_store_shared(b, nir_fmul_imm(b, x, 1.0 / HK_GUARD_BAND), addr,
                                .align_mul = 4);
            }

            if (s->points) {
               nir_def *addr = vertex_address(b, s, nir_imm_int(b, psiz), v);
               nir_def *size = nir_imm_float(b, 1.0);

               if (s->psiz_written) {
                  size = nir_fclamp(b, nir_load_shared(b, 1, 32, addr, .align_mul = 4),
                                    nir_imm_float(b, 1.0),
                                    nir_imm_float(b, 511.95));
               }

               nir_store_shared(b, size, addr, .align_mul = 4);
            }
         }
         nir_pop_if(b, NULL);
      }

      nir_allocate_uvb_agx(b, nir_u2u16(b, prims), nir_u2u16(b, verts));

      /* The indices, a dword a lane: the pair is {element of lane 0 << 16,
       * its address}, and the wait follows each */
      for (unsigned c = 0; c < idx_chunks; ++c) {
         nir_push_if(b, nir_ult(b, nir_iadd_imm(b, lane, lanes * c), ndw));
         {
            uint64_t pair = ((uint64_t)(s->idx_base + 4 * lanes * c) << 32) |
                            ((lanes * c) << 16);

            nir_store_uvb_agx(b, nir_imm_int64(b, pair),
                              .base = AGX_UVB_STORE_INDICES |
                                      AGX_UVB_STORE_WAIT);
         }
         nir_pop_if(b, NULL);
      }

      /* The vertices, a vertex a lane, slot by slot: {slot | first vertex <<
       * 16, its dword's address} */
      for (unsigned c = 0; c < vtx_chunks; ++c) {
         nir_push_if(b, nir_ult(b, nir_iadd_imm(b, lane, lanes * c), verts));
         {
            for (unsigned slot = 0; slot < uvs->size; ++slot) {
               uint64_t pair =
                  ((uint64_t)static_vertex_address(s, slot, lanes * c) << 32) |
                  ((lanes * c) << 16) | slot;

               bool wait = slot + 1 == uvs->size && c + 1 < vtx_chunks;

               nir_store_uvb_agx(b, nir_imm_int64(b, pair),
                                 .base = AGX_UVB_STORE_VERTEX |
                                         (wait ? AGX_UVB_STORE_WAIT : 0));
            }
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);
}

bool
hk_nir_lower_mesh_hw(nir_shader *nir, bool task, struct hk_mesh_hw_info *info,
                     struct agx_unlinked_uvs_layout *uvs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   enum mesa_prim prim = nir->info.mesh.primitive_type;

   *info = (struct hk_mesh_hw_info){
      .max_vertices = nir->info.mesh.max_vertices_out,
      .max_primitives = nir->info.mesh.max_primitives_out,
      .prim = prim,
      .workgroup_size = {nir->info.workgroup_size[0],
                         nir->info.workgroup_size[1],
                         nir->info.workgroup_size[2]},
   };

   struct mesh_hw_state s = {
      .info = info,
      .uvs = uvs,
      .vpp = mesa_vertices_per_prim(prim),
      .task = task,
      .points = prim == MESA_PRIM_POINTS,
   };

   if (!info->max_vertices || !info->max_primitives ||
       info->max_vertices > HK_MESH_HW_MAX_VERTICES ||
       info->max_primitives > HK_MESH_HW_MAX_PRIMITIVES ||
       nir->info.cull_distance_array_size || nir->info.workgroup_size_variable)
      return false;

   nir_shader_intrinsics_pass(nir, gather, nir_metadata_all, &s);

   /* [tr] HK_TR_MESHNIR: the shader the hardware path is given, and the
    * verdict of gather */
   if (getenv("HK_TR_MESHNIR")) {
      fprintf(stderr, "meshnir: task %u unsupported %u per_primitive_outputs %#" PRIx64 "\n",
              task, s.unsupported, (uint64_t)nir->info.per_primitive_outputs);
      nir_print_shader(nir, stderr);
   }

   if (s.unsupported)
      return false;

   layout_uvs(nir, &s);

   s.idx_base = align(nir->info.shared_size, 16);
   s.vtx_base = s.idx_base + align(info->max_primitives * s.vpp, 16);
   /* [tr] HK_MESHHW_NOALIGN: the slots max_vertices apart, for the A/B */
   s.vtx_stride = getenv("HK_MESHHW_NOALIGN") ? info->max_vertices
                                              : align(info->max_vertices, 4);
   unsigned shared_B = s.vtx_base + uvs->size * s.vtx_stride * 4;

   if (uvs->size > 128 || shared_B > HK_MESH_HW_MAX_SHARED_B)
      return false;

   /* Every invocation reaches the epilogue's barrier */
   NIR_PASS(_, nir, nir_lower_returns);

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   s.vertex_count = nir_local_variable_create(impl, glsl_uint_type(), NULL);
   s.primitive_count = nir_local_variable_create(impl, glsl_uint_type(), NULL);
   nir_store_var(&b, s.vertex_count, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, s.primitive_count, nir_imm_int(&b, 0), 1);

   /* Apple's mesh stage reads its payload after an acquire; [tr]
    * HK_MESHHW_OLDBAR: build 9's NIR acquire, for the A/B */
   if (task && getenv("HK_MESHHW_OLDBAR")) {
      nir_barrier(&b, .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQUIRE,
                  .memory_modes = nir_var_mem_global);
   } else if (task) {
      nir_barrier_g15_agx(&b, .flags = HK_MESH_HW_BARRIER_MESH_ACQUIRE);
   }

   /* A split mesh-only draw's slice base, at the head of the payload */
   if (!task) {
      s.base = nir_local_variable_create(impl, glsl_uvec_type(3), "base");
      nir_store_var(&b, s.base, nir_imm_zero(&b, 3, 32), 0x7);

      /* [tr] HK_MESHHW_TOPBAR: the acquire outside the branch, as the task
       * path has it; HK_MESHHW_BASE16: the base past a 16-byte head */
      bool topbar = getenv("HK_MESHHW_TOPBAR");
      unsigned base_off = getenv("HK_MESHHW_BASE16") ? 16 : 0;
      if (topbar)
         nir_barrier_g15_agx(&b, .flags = HK_MESH_HW_BARRIER_MESH_ACQUIRE);

      nir_push_if(&b, nir_ine_imm(&b, LOAD_PARAM(&b, split, 1, 32), 0));
      {
         if (!topbar)
            nir_barrier_g15_agx(&b, .flags = HK_MESH_HW_BARRIER_MESH_ACQUIRE);
         /* [tr] HK_MESHHW_SPIN: wait (by atomic reads, up to 2^20) for
          * the object's w = 1, and say how long; HK_MESHHW_COHLOAD: the base
          * by atomic reads */
         nir_def *pb = nir_iadd_imm(&b, payload_base(&b), base_off);
         if (getenv("HK_MESHHW_SPIN")) {
            nir_variable *i = nir_local_variable_create(impl, glsl_uint_type(), "spin");
            nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
            nir_def *w;
            nir_push_loop(&b);
            {
               w = nir_global_atomic(&b, 32, nir_iadd_imm(&b, pb, 12),
                                     nir_imm_int(&b, 0),
                                     .atomic_op = nir_atomic_op_iadd);
               nir_def *n = nir_load_var(&b, i);
               nir_break_if(&b, nir_ior(&b, nir_ieq_imm(&b, w, 1),
                                        nir_uge_imm(&b, n, 1 << 20)));
               nir_store_var(&b, i, nir_iadd_imm(&b, n, 1), 1);
            }
            nir_pop_loop(&b, NULL);
            nir_def *n = nir_load_var(&b, i);
            nir_def *wg = nir_load_workgroup_id(&b);
            nir_push_if(&b, nir_iand(&b, nir_ine_imm(&b, n, 0),
                                     nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, nir_channel(&b, wg, 0), 63), 0),
                                              nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0))));
            nir_printf_fmt(&b, 64, "spin %u pay %x wg %u %u %u nwg %u %u %u\n", n,
                           nir_unpack_64_2x32_split_x(&b, payload_base(&b)),
                           nir_channel(&b, wg, 0), nir_channel(&b, wg, 1), nir_channel(&b, wg, 2),
                           nir_channel(&b, nir_load_num_workgroups(&b), 0),
                           nir_channel(&b, nir_load_num_workgroups(&b), 1),
                           nir_channel(&b, nir_load_num_workgroups(&b), 2));
            nir_pop_if(&b, NULL);
         }

         nir_def *bv;
         if (getenv("HK_MESHHW_COHLOAD") || getenv("HK_MESHHW_SPIN")) {
            nir_def *c[3];
            for (unsigned j = 0; j < 3; ++j)
               c[j] = nir_global_atomic(&b, 32, nir_iadd_imm(&b, pb, 4 * j),
                                        nir_imm_int(&b, 0),
                                        .atomic_op = nir_atomic_op_iadd);
            bv = nir_vec(&b, c, 3);
         } else {
            bv = nir_load_global(&b, 3, 32, pb, .align_mul = 16);
         }
         nir_store_var(&b, s.base, tr_paynull(&b, payload_base(&b), bv), 0x7);

      /* [tr] HK_TR_SLICE: the mesh groups at x 0, z 0 and every 16th row
       * (their IDs with the base added): the payload and what they read */
      if (getenv("HK_TR_SLICE")) {
         nir_def *wg = nir_load_workgroup_id(&b);
         nir_def *wy = nir_channel(&b, wg, 1);
         nir_def *sel = nir_iand(&b, nir_ieq_imm(&b, nir_channel(&b, wg, 0), 0),
                                 nir_ieq_imm(&b, nir_channel(&b, wg, 2), 0));
         sel = nir_iand(&b, sel, nir_ieq_imm(&b, nir_iand_imm(&b, wy, 15), 0));
         sel = nir_iand(&b, sel, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
         nir_push_if(&b, sel);
         nir_def *w = nir_load_global(&b, 4, 32, payload_base(&b), .align_mul = 16);
         nir_printf_fmt(&b, 64, "slicewg y %u pay %x read %u %u %u %u\n", wy,
                        nir_unpack_64_2x32_split_x(&b, payload_base(&b)),
                        nir_channel(&b, w, 0), nir_channel(&b, w, 1),
                        nir_channel(&b, w, 2), nir_channel(&b, w, 3));
         nir_pop_if(&b, NULL);
      }
      }
      nir_pop_if(&b, NULL);
   }

   /* [tr] HK_TR_MESHWG: each mesh threadgroup launched, its grid (the
    * failures that expect a draw and get none)
    */
   if (getenv("HK_TR_MESHWG")) {
      nir_def *grid = nir_load_num_workgroups(&b);
      nir_def *wg = nir_load_workgroup_id(&b);
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
      nir_def *pay = task ? payload_base(&b) : nir_imm_int64(&b, 0);
      nir_def *first = task ? nir_load_global(&b, 1, 32, nir_iadd_imm(&b, pay, HK_MESH_HW_PAYLOAD_GRID_B),
                                              .align_mul = 16)
                            : nir_imm_int(&b, 0);
      nir_printf_fmt(&b, 64, "meshwg task %u wg %u %u %u grid %u %u %u pay %x first %u\n",
                     nir_imm_int(&b, task), nir_channel(&b, wg, 0),
                     nir_channel(&b, wg, 1), nir_channel(&b, wg, 2),
                     nir_channel(&b, grid, 0), nir_channel(&b, grid, 1),
                     nir_channel(&b, grid, 2), nir_unpack_64_2x32_split_x(&b, pay),
                     first);
      nir_pop_if(&b, NULL);
   }

   nir_shader_intrinsics_pass(nir, lower_mesh, nir_metadata_none, &s);
   pad_threadgroup(nir, info);

   b.cursor = nir_after_impl(impl);
   emit_epilogue(&b, &s);

   nir->info.shared_size = shared_B;

   /* A compute-form program */
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.outputs_written = 0;
   nir->info.per_primitive_outputs = 0;

   return nir_progress(true, impl, nir_metadata_none);
}

struct task_hw_state {
   nir_def *payload, *grid_only;

   /* The counts a launch set, written at the end (emit_launch) */
   nir_variable *launch;
};

/* Apple's object program writes its payload only where sr101 is not 1, and
 * its grid in either case (mesh.md): an access of the payload is skipped
 * there */
static nir_def *
payload_access(nir_builder *b, struct task_hw_state *s, nir_intrinsic_instr *intr)
{
   nir_def *addr = payload_address(b, s->payload, intr);
   bool store = intr->intrinsic == nir_intrinsic_store_task_payload;
   nir_def *zero =
      store ? NULL
            : nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
   nir_def *repl = NULL;

   nir_push_if(b, nir_inot(b, s->grid_only));
   {
      switch (intr->intrinsic) {
      case nir_intrinsic_store_task_payload:
         nir_store_global(b, intr->src[0].ssa, addr,
                          .write_mask = nir_intrinsic_write_mask(intr),
                          .align_mul = nir_intrinsic_align_mul(intr),
                          .align_offset = nir_intrinsic_align_offset(intr));
         break;
      case nir_intrinsic_load_task_payload:
         repl = nir_load_global(
            b, intr->def.num_components, intr->def.bit_size, addr,
            .align_mul = nir_intrinsic_align_mul(intr),
            .align_offset = nir_intrinsic_align_offset(intr));
         break;
      case nir_intrinsic_task_payload_atomic:
         repl = nir_global_atomic(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                  .atomic_op = nir_intrinsic_atomic_op(intr));
         break;
      case nir_intrinsic_task_payload_atomic_swap:
         repl = nir_global_atomic_swap(
            b, intr->def.bit_size, addr, intr->src[1].ssa, intr->src[2].ssa,
            .atomic_op = nir_intrinsic_atomic_op(intr));
         break;
      default:
         UNREACHABLE("not a payload access");
      }
   }
   nir_pop_if(b, NULL);

   return repl ? nir_if_phi(b, repl, zero) : NULL;
}

static bool
lower_task(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct task_hw_state *s = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_store_task_payload:
      payload_access(b, s, intr);
      nir_instr_remove(&intr->instr);
      return true;

   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap:
      nir_def_replace(&intr->def, payload_access(b, s, intr));
      return true;

   case nir_intrinsic_launch_mesh_workgroups:
      /* Its halt ends the invocation; the launch itself is written once
       * every invocation is done (emit_launch) */
      nir_store_var(b, s->launch, intr->src[0].ssa, 0x7);
      nir_instr_remove(&intr->instr);
      return true;

   case nir_intrinsic_barrier: {
      /* The payload lives in memory the hardware allocates */
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_mem_task_payload))
         return false;

      nir_intrinsic_set_memory_modes(
         intr, (modes & ~nir_var_mem_task_payload) | nir_var_mem_global);
      return true;
   }

   case nir_intrinsic_load_num_workgroups:
      return lower_sysval(b, intr, load_grid(b), NULL);

   default:
      return lower_sysval(b, intr, NULL, NULL);
   }
}

/* The launch, after every invocation is done (a padded threadgroup's
 * other lanes included): the barrier, then thread t writes the grid's
 * component t. The payload's address is taken again here: the body may sit
 * in the padding's branch. */
static void
emit_launch(nir_builder *b, struct task_hw_state *s)
{
   nir_def *payload = payload_base(b);
   nir_def *grid_only = nir_ieq_imm(b, nir_load_object_grid_only_agx(b), 1);

   /* The counts are invocation 0's (OpEmitMeshTasksEXT), the others' may
    * differ. A launch past the limits is undefined: launch nothing, as the
    * compute path does. */
   nir_def *grid = nir_read_invocation(b, nir_load_var(b, s->launch),
                                       nir_imm_int(b, 0));
   nir_def *xy = nir_imul(b, nir_channel(b, grid, 0), nir_channel(b, grid, 1));
   nir_def *size = nir_imul_2x32_64(b, xy, nir_channel(b, grid, 2));

   nir_def *valid = nir_ball(b, nir_ule_imm(b, grid, 65535));
   valid = nir_iand(b, valid, nir_ule_imm(b, size, POLY_MAX_MESH_WORKGROUPS));
   grid = nir_bcsel(b, valid, grid, nir_imm_zero(b, 3, 32));

   nir_def *t = nir_load_local_invocation_index(b);

   /* The grid for the mesh stage's num_workgroups */
   nir_push_if(b, nir_iand(b, nir_ieq_imm(b, t, 0), nir_inot(b, grid_only)));
   {
      nir_store_global(b, grid, payload, .align_mul = 16);
   }
   nir_pop_if(b, NULL);

   /* Apple's: every thread done, then agc.object.write_childcount: the
    * payload released, then thread t writes component t */
   /* [tr] HK_TR_GRIDONLY: each launch's run (sr101), its grid and the
    * payload's header as it finds it, in the order they run */
   if (getenv("HK_TR_GRIDONLY")) {
      nir_push_if(b, nir_ieq_imm(b, t, 0));
      nir_def *hdr = nir_load_global(b, 3, 32, payload, .align_mul = 16);
      nir_def *wg = nir_load_workgroup_id(b);
      nir_printf_fmt(b, 64, "launch wg %u gridonly %u grid %u %u %u header %u %u %u pay %x\n",
                     nir_channel(b, wg, 0), nir_b2i32(b, grid_only),
                     nir_channel(b, grid, 0), nir_channel(b, grid, 1),
                     nir_channel(b, grid, 2), nir_channel(b, hdr, 0),
                     nir_channel(b, hdr, 1), nir_channel(b, hdr, 2),
                     nir_unpack_64_2x32_split_x(b, payload));
      nir_pop_if(b, NULL);
   }

   /* [tr] HK_MESHHW_OLDBAR: build 9's barrier, for the A/B */
   if (getenv("HK_MESHHW_OLDBAR")) {
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global | nir_var_mem_shared);
   } else {
      nir_barrier_g15_agx(b, .flags = HK_MESH_HW_BARRIER_OBJECT_END);
      nir_barrier_g15_agx(b, .flags = HK_MESH_HW_BARRIER_OBJECT_RELEASE);
   }

   nir_push_if(b, nir_ult_imm(b, t, 3));
   {
      /* [tr] HK_MESHHW_GRIDDUMMY: the grid-only run writes Apple's dummy
       * grid (32, 1, 1), the full run the real one: which one launches */
      nir_def *g = grid;
      if (getenv("HK_MESHHW_GRIDDUMMY"))
         g = nir_bcsel(b, grid_only, nir_imm_ivec3(b, 32, 1, 1), grid);

      nir_def *c = nir_bcsel(
         b, nir_ieq_imm(b, t, 0), nir_channel(b, g, 0),
         nir_bcsel(b, nir_ieq_imm(b, t, 1), nir_channel(b, g, 1),
                   nir_channel(b, g, 2)));

      nir_store_mesh_child_count_agx(b, c);
   }
   nir_pop_if(b, NULL);
}

static void
halts_to_returns(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_halt)
         nir_instr_as_jump(last)->type = nir_jump_return;
   }
}

/* [tr] HK_MESHHW_ONCE: a device side effect of the user's object program,
 * which Apple's compiler runs in the first full run alone (mesh-gridonly.md:
 * sr101's run has none, sr103 is 1 on the first full run) */
static bool
task_device_side_effect(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_global:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return true;
   default:
      return false;
   }
}

/* [tr] HK_MESHHW_ONCE: each device side effect behind sr103, unless one's
 * result is used (then, as Apple's v110, every full run keeps them all) */
static bool
task_side_effects_once(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray list;
   util_dynarray_init(&list, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!task_device_side_effect(intr))
            continue;
         if (nir_intrinsic_infos[intr->intrinsic].has_dest &&
             !nir_def_is_unused(&intr->def)) {
            util_dynarray_fini(&list);
            return false;
         }
         util_dynarray_append(&list, intr);
      }
   }

   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&list, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *first = nir_ieq_imm(&b, nir_load_object_first_full_agx(&b), 1);
      nir_instr_remove(&intr->instr);
      nir_push_if(&b, first);
      nir_builder_instr_insert(&b, &intr->instr);
      nir_pop_if(&b, NULL);
   }

   bool progress = util_dynarray_num_elements(&list, nir_intrinsic_instr *);
   util_dynarray_fini(&list);
   return nir_progress(progress, impl, nir_metadata_none);
}

bool
hk_nir_lower_task_hw(nir_shader *nir, struct hk_mesh_hw_info *info)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned payload_B = HK_MESH_HW_PAYLOAD_GRID_B + nir->info.task_payload_size;

   /* Threads 0 to 2 write the grid's components: a threadgroup under 3
    * threads runs as 32 (pad_threadgroup), not with quad derivatives */
   const uint16_t *wg = nir->info.workgroup_size;
   bool pad = wg[0] * wg[1] * wg[2] < 3;
   if (payload_B > HK_MESH_HW_MAX_PAYLOAD_B ||
       nir->info.workgroup_size_variable ||
       (pad && (nir->info.derivative_group != DERIVATIVE_GROUP_NONE ||
                getenv("HK_MESHHW_NOPAD"))))
      return false;

   *info = (struct hk_mesh_hw_info){
      .payload_B = payload_B,
      .workgroup_size = {nir->info.workgroup_size[0],
                         nir->info.workgroup_size[1],
                         nir->info.workgroup_size[2]},
   };

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct task_hw_state s = {
      .payload = payload_base(&b),
      .grid_only = nir_ieq_imm(&b, nir_load_object_grid_only_agx(&b), 1),
      .launch = nir_local_variable_create(impl, glsl_uvec_type(3), "launch"),
   };
   nir_store_var(&b, s.launch, nir_imm_zero(&b, 3, 32), 0x7);

   nir_shader_intrinsics_pass(nir, lower_task, nir_metadata_none, &s);

   if (getenv("HK_MESHHW_ONCE"))
      task_side_effects_once(nir);

   /* Every invocation reaches the launch */
   halts_to_returns(impl);
   NIR_PASS(_, nir, nir_lower_returns);

   if (pad)
      pad_threadgroup(nir, info);

   b.cursor = nir_after_impl(impl);
   emit_launch(&b, &s);

   /* A compute-form program */
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));

   return nir_progress(true, impl, nir_metadata_none);
}

/*
 * A split draw's slice k of the grid g (hk_build_mesh_hw_passthrough): whole
 * planes of g's x by y when a plane fits in HK_MESH_HW_MAX_CHILDREN, else
 * rows of one plane. Of Vulkan's 2^22 groups at most, 8 slices hold either
 * form: planes of over half the limit number at most 7, and rows of a plane
 * over the limit fill each slice past 2^20 - 2^16 but the last of up to 4
 * planes. A slice past the grid is empty, as is the whole of a grid past the
 * limits (undefined: launch nothing, as the compute path).
 */
static void
mesh_slice(nir_builder *b, nir_def *g, nir_def *k, nir_def **base,
           nir_def **count)
{
   /* [tr] HK_MESHHW_SLICECAP: a slice's children at most (so that no slice
    * needs more than one full run) */
   const char *cap_env = getenv("HK_MESHHW_SLICECAP");
   const unsigned cap = cap_env ? strtoul(cap_env, NULL, 0) : HK_MESH_HW_MAX_CHILDREN;
   nir_def *x = nir_channel(b, g, 0);
   nir_def *y = nir_channel(b, g, 1);
   nir_def *z = nir_channel(b, g, 2);
   nir_def *xy = nir_imul(b, x, y);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_imm_int(b, 1);

   nir_def *valid = nir_ball(b, nir_ule_imm(b, g, 65535));
   valid = nir_iand(b, valid, nir_ule_imm(b, nir_imul_2x32_64(b, xy, z),
                                          POLY_MAX_MESH_WORKGROUPS));

   /* Planes: zc of them a slice */
   nir_def *planes = nir_ule_imm(b, xy, cap);
   nir_def *zc = nir_udiv(b, nir_imm_int(b, cap),
                          nir_umax(b, xy, one));
   /* [tr] HK_MESHHW_BALANCE: slices of equal size, the last not smaller */
   if (getenv("HK_MESHHW_BALANCE")) {
      nir_def *ns = nir_udiv(b, nir_iadd(b, z, nir_iadd_imm(b, zc, -1)),
                             nir_umax(b, zc, one));
      zc = nir_udiv(b, nir_iadd(b, z, nir_iadd_imm(b, ns, -1)),
                    nir_umax(b, ns, one));
   }
   nir_def *z0 = nir_imul(b, k, zc);
   nir_def *zn = nir_umin(b, zc, nir_usub_sat(b, z, z0));

   /* Rows: yc of them a slice, spp slices a plane */
   nir_def *yc = nir_udiv(b, nir_imm_int(b, cap),
                          nir_umax(b, x, one));
   nir_def *spp = nir_umax(b, nir_udiv(b, nir_iadd(b, y, nir_iadd_imm(b, yc, -1)),
                                       yc), one);
   if (getenv("HK_MESHHW_BALANCE"))
      yc = nir_udiv(b, nir_iadd(b, y, nir_iadd_imm(b, spp, -1)), spp);
   nir_def *zr = nir_udiv(b, k, spp);
   nir_def *y0 = nir_imul(b, nir_umod(b, k, spp), yc);
   nir_def *yn = nir_bcsel(b, nir_ult(b, zr, z),
                           nir_umin(b, yc, nir_usub_sat(b, y, y0)), zero);

   nir_def *n = nir_bcsel(b, planes, zn, yn);
   *base = nir_bcsel(b, planes, nir_vec3(b, zero, zero, z0),
                     nir_vec3(b, zero, y0, zr));
   *count = nir_bcsel(b, nir_iand(b, valid, nir_ine_imm(b, n, 0)),
                      nir_bcsel(b, planes, nir_vec3(b, x, y, zn),
                                nir_vec3(b, x, yn, one)),
                      nir_imm_zero(b, 3, 32));
}

/* Without a task shader, Metal's passthrough object program: three threads,
 * thread t writes the grid's component t (mesh.md). A split draw runs it as
 * HK_MESH_HW_SPLIT_MAX object threadgroups, each writing its slice's base to
 * its payload, then the slice (mesh_slice); the barriers are Apple's for a
 * payload (emit_launch). */
nir_shader *
hk_build_mesh_hw_passthrough(const nir_shader_compiler_options *options)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                  "mesh passthrough object");
   nir_shader *s = b.shader;

   s->info.io_lowered = true;
   s->info.internal = true;
   s->info.workgroup_size[0] = 3;
   s->info.workgroup_size[1] = 1;
   s->info.workgroup_size[2] = 1;

   nir_def *t = nir_load_local_invocation_index(&b);
   nir_def *grid = LOAD_PARAM(&b, grid, 1, 64);

   nir_def *g = nir_load_global(&b, 3, 32, grid, .align_mul = 4);
   nir_def *k = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *base, *count;
   mesh_slice(&b, g, k, &base, &count);

   /* [tr] HK_TR_MESHWG: the grid each passthrough read, and its slice */
   if (getenv("HK_TR_MESHWG")) {
      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      nir_printf_fmt(&b, 64,
                     "meshpass grid %u %u %u k %u base %u %u %u count %u %u %u\n",
                     nir_channel(&b, g, 0), nir_channel(&b, g, 1),
                     nir_channel(&b, g, 2), k, nir_channel(&b, base, 0),
                     nir_channel(&b, base, 1), nir_channel(&b, base, 2),
                     nir_channel(&b, count, 0), nir_channel(&b, count, 1),
                     nir_channel(&b, count, 2));
      nir_pop_if(&b, NULL);
   }

   /* A grid-only run (sr101) has no payload (its address reads 0): it writes
    * the grid alone. A store there kept the other object threadgroups of
    * the draw from launching (meshgrid6). */
   nir_def *grid_only = nir_ieq_imm(&b, nir_load_object_grid_only_agx(&b), 1);

   /* [tr] HK_TR_SLICE: each run of each passthrough, its payload's address */
   if (getenv("HK_TR_SLICE")) {
      nir_push_if(&b, nir_ieq_imm(&b, t, 0));
      nir_printf_fmt(&b, 64, "slice k %u gridonly %u first %u pay %x base %u %u %u count %u %u %u\n", k,
                     nir_b2i32(&b, grid_only),
                     nir_u2u32(&b, nir_load_object_first_full_agx(&b)),
                     nir_unpack_64_2x32_split_x(&b, payload_base(&b)),
                     nir_channel(&b, base, 0), nir_channel(&b, base, 1),
                     nir_channel(&b, base, 2), nir_channel(&b, count, 0),
                     nir_channel(&b, count, 1), nir_channel(&b, count, 2));
      nir_pop_if(&b, NULL);
   }
   nir_def *store = nir_ine_imm(&b, LOAD_PARAM(&b, split, 1, 32), 0);
   store = nir_iand(&b, store, nir_inot(&b, grid_only));
   /* [tr] HK_MESHHW_NOEMPTYSTORE: an empty slice stores no base */
   if (getenv("HK_MESHHW_NOEMPTYSTORE"))
      store = nir_iand(&b, store, nir_ine_imm(&b, nir_channel(&b, count, 0), 0));
   nir_push_if(&b, nir_iand(&b, nir_ieq_imm(&b, t, 0), store));
   {
      /* [tr] HK_MESHHW_SPIN: w = 1 marks the base written;
       * HK_MESHHW_ATOMICSTORE: the words by atomic exchange */
      nir_def *v = getenv("HK_MESHHW_SPIN")
                      ? nir_vec4(&b, nir_channel(&b, base, 0),
                                 nir_channel(&b, base, 1),
                                 nir_channel(&b, base, 2), nir_imm_int(&b, 1))
                      : nir_pad_vec4(&b, base);
      /* [tr] HK_MESHHW_NONCE: the fourth word 0x100 + the slice, so a read of
       * zeros tells an unwritten slot from one another slice wrote */
      if (getenv("HK_MESHHW_NONCE"))
         v = nir_vector_insert_imm(&b, v, nir_iadd_imm(&b, k, 0x100), 3);
      nir_def *at = nir_iadd_imm(&b, payload_base(&b),
                                 getenv("HK_MESHHW_BASE16") ? 16 : 0);
      if (getenv("HK_MESHHW_ATOMICSTORE")) {
         for (unsigned c = 0; c < 4; ++c)
            nir_global_atomic(&b, 32, nir_iadd_imm(&b, at, 4 * c),
                              nir_channel(&b, v, c),
                              .atomic_op = nir_atomic_op_xchg);
      } else {
         nir_store_global(&b, v, at, .align_mul = 16);
      }
   }
   nir_pop_if(&b, NULL);

   nir_barrier_g15_agx(&b, .flags = HK_MESH_HW_BARRIER_OBJECT_END);
   nir_barrier_g15_agx(&b, .flags = HK_MESH_HW_BARRIER_OBJECT_RELEASE);

   nir_push_if(&b, nir_ult_imm(&b, t, 3));
   {
      nir_store_mesh_child_count_agx(&b, nir_vector_extract(&b, count, t));
   }
   nir_pop_if(&b, NULL);

   return s;
}
