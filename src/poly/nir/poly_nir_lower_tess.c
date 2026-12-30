/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "poly/cl/libpoly.h"
#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"

static nir_def *
tcs_unrolled_id(nir_builder *b)
{
   return poly_tcs_unrolled_id(b, nir_load_tess_param_buffer_poly(b),
                               nir_load_workgroup_id(b));
}

uint64_t
poly_tcs_per_vertex_outputs(const nir_shader *nir)
{
   return nir->info.outputs_written &
          ~(VARYING_BIT_TESS_LEVEL_INNER | VARYING_BIT_TESS_LEVEL_OUTER |
            VARYING_BIT_BOUNDING_BOX0 | VARYING_BIT_BOUNDING_BOX1);
}

unsigned
poly_tcs_output_stride(const nir_shader *nir)
{
   return poly_tcs_out_stride(util_last_bit(nir->info.patch_outputs_written),
                              nir->info.tess.tcs_vertices_out,
                              poly_tcs_per_vertex_outputs(nir));
}

static bool
is_tess_level(gl_varying_slot location)
{
   return location == VARYING_SLOT_TESS_LEVEL_OUTER ||
          location == VARYING_SLOT_TESS_LEVEL_INNER;
}

/*
 * The slot of a TCS output that poly_tcs_out_offs_el is asked for. An output
 * counts its offset in slots, so the slot is the location plus the offset.
 *
 * The tessellation levels are compact arrays (compact_arrays in
 * agx_nir_options): their elements are floats packed into one slot, outer[4]
 * and inner[2]. nir_lower_io gives a constant index as a component of slot
 * offset 0, and an indirect one as the element's index in the offset (with
 * num_slots, the array's length), so the offset counts floats and is no slot:
 * the slot stays the array's, and tess_io_offset gives the float's place.
 */
static nir_def *
tess_io_slot(nir_builder *b, nir_intrinsic_instr *intr)
{
   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (is_tess_level(location))
      return nir_imm_int(b, location);

   nir_src *offset_src = nir_get_io_offset_src(intr);
   nir_def *offset = offset_src ? offset_src->ssa : nir_imm_int(b, 0);
   return nir_iadd_imm(b, offset, location);
}

/* The bytes from the start of the slot's address to the output's own */
static nir_def *
tess_io_offset(nir_builder *b, nir_intrinsic_instr *intr)
{
   unsigned component =
      nir_intrinsic_has_component(intr) ? nir_intrinsic_component(intr) : 0;

   if (is_tess_level(nir_intrinsic_io_semantics(intr).location)) {
      nir_src *offset_src = nir_get_io_offset_src(intr);
      if (offset_src && !nir_src_is_const(*offset_src)) {
         nir_def *offset = nir_u2u64(b, offset_src->ssa);
         return nir_iadd_imm(b, nir_imul_imm(b, offset, 4), component * 4);
      }

      unsigned element = offset_src ? nir_src_as_uint(*offset_src) : 0;
      return nir_imm_int64(b, (element + component) * 4);
   }

   return nir_imm_int64(b, component * 4);
}

static nir_def *
tcs_out_addr(nir_builder *b, nir_intrinsic_instr *intr, nir_def *vertex_id)
{
   nir_def *addr = poly_tcs_out_address(
      b, nir_load_tess_param_buffer_poly(b), tcs_unrolled_id(b), vertex_id,
      tess_io_slot(b, intr),
      nir_imm_int(b, util_last_bit(b->shader->info.patch_outputs_written)),
      nir_imm_int(b, b->shader->info.tess.tcs_vertices_out),
      nir_imm_int64(b, poly_tcs_per_vertex_outputs(b->shader)));

   return nir_iadd(b, addr, tess_io_offset(b, intr));
}

static nir_def *
lower_tes_load(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *vertex = nir_imm_int(b, 0);

   if (intr->intrinsic == nir_intrinsic_load_per_vertex_input)
      vertex = intr->src[0].ssa;

   nir_def *addr = poly_tes_in_address(b, nir_load_tess_param_buffer_poly(b),
                                       nir_load_vertex_id(b), vertex,
                                       tess_io_slot(b, intr));
   addr = nir_iadd(b, addr, tess_io_offset(b, intr));

   return nir_load_global_constant(b, intr->def.num_components,
                                   intr->def.bit_size, addr, .align_mul = 4);
}

static nir_def *
tcs_load_input(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *base = nir_imul(
      b, tcs_unrolled_id(b),
      poly_tcs_patch_vertices_in(b, nir_load_tess_param_buffer_poly(b)));
   nir_def *vertex = nir_iadd(b, base, intr->src[0].ssa);

   return poly_load_per_vertex_input(b, intr, vertex);
}

static nir_def *
lower_tcs_impl(nir_builder *b, nir_intrinsic_instr *intr,
               bool can_ignore_shader_out_barriers)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      /* We lowered the TCS outputs from shader_out to global memory,
       * preserve barriers if they don't target shader outputs or modify their
       * execution/memory scopes and modes accordingly to match subgroups since
       * a patch fits in a subgroup. */
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);

      /* Skip barriers that don't handle shader outputs */
      if (!(modes & nir_var_shader_out))
         return NULL;

      modes &= ~nir_var_shader_out;

      /* A barrier that only targeted shader outputs can be dropped entirely by
       * drivers that don't need it. */
      if (can_ignore_shader_out_barriers && !modes)
         return NIR_LOWER_INSTR_PROGRESS_REPLACE;

      /* Keep the original scopes while the barrier still targets other modes;
       * otherwise a subgroup scope suffices since a patch fits in a subgroup.
       * Drivers that can't ignore the shader-output barrier must preserve it
       * against the lowered global memory. */
      mesa_scope execution_scope =
         modes ? nir_intrinsic_execution_scope(intr) : SCOPE_SUBGROUP;
      mesa_scope memory_scope =
         modes ? nir_intrinsic_memory_scope(intr) : SCOPE_SUBGROUP;
      if (!can_ignore_shader_out_barriers)
         modes |= nir_var_mem_global;

      nir_barrier(b, .execution_scope = execution_scope,
                  .memory_scope = memory_scope,
                  .memory_semantics = nir_intrinsic_memory_semantics(intr),
                  .memory_modes = modes);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_load_primitive_id:
      return nir_channel(b, nir_load_workgroup_id(b), 0);

   case nir_intrinsic_load_instance_id:
      return nir_channel(b, nir_load_workgroup_id(b), 1);

   case nir_intrinsic_load_invocation_id:
      if (b->shader->info.tess.tcs_vertices_out == 1)
         return nir_imm_int(b, 0);
      else
         return nir_channel(b, nir_load_local_invocation_id(b), 0);

   case nir_intrinsic_load_per_vertex_input:
      return tcs_load_input(b, intr);

   case nir_intrinsic_load_patch_vertices_in:
      return poly_tcs_patch_vertices_in(b, nir_load_tess_param_buffer_poly(b));

   case nir_intrinsic_load_tess_level_outer_default:
      return poly_tess_level_outer_default(b,
                                           nir_load_tess_param_buffer_poly(b));

   case nir_intrinsic_load_tess_level_inner_default:
      return poly_tess_level_inner_default(b,
                                           nir_load_tess_param_buffer_poly(b));

   case nir_intrinsic_load_output: {
      nir_def *addr = tcs_out_addr(b, intr, nir_undef(b, 1, 32));
      return nir_load_global(b, intr->def.num_components, intr->def.bit_size,
                             addr, .align_mul = 4);
   }

   case nir_intrinsic_load_per_vertex_output: {
      nir_def *addr = tcs_out_addr(b, intr, intr->src[0].ssa);
      return nir_load_global(b, intr->def.num_components, intr->def.bit_size,
                             addr, .align_mul = 4);
   }

   case nir_intrinsic_store_output: {
      /* Only vec2, make sure we can't overwrite */
      assert(intr->src[0].ssa->num_components <= 2 ||
             nir_intrinsic_io_semantics(intr).location !=
                VARYING_SLOT_TESS_LEVEL_INNER);

      nir_store_global(b, intr->src[0].ssa,
                       tcs_out_addr(b, intr, nir_undef(b, 1, 32)),
                       .write_mask = nir_intrinsic_write_mask(intr));
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_store_per_vertex_output: {
      nir_store_global(b, intr->src[0].ssa,
                       tcs_out_addr(b, intr, intr->src[1].ssa),
                       .write_mask = nir_intrinsic_write_mask(intr));
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   default:
      return NULL;
   }
}

static bool
lower_tcs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *repl = lower_tcs_impl(b, intr, !!(uintptr_t)data);
   if (!repl)
      return false;

   if (repl != NIR_LOWER_INSTR_PROGRESS_REPLACE)
      nir_def_rewrite_uses(&intr->def, repl);

   nir_instr_remove(&intr->instr);
   return true;
}

bool
poly_nir_lower_tcs(nir_shader *tcs, bool can_ignore_shader_out_barriers)
{
   return nir_shader_intrinsics_pass(
      tcs, lower_tcs, nir_metadata_control_flow,
      (void *)(uintptr_t)can_ignore_shader_out_barriers);
}

/*
 * A TCS lowered as above wants a workgroup a patch, one invocation for each of
 * the patch's output vertices. Hardware that gives every workgroup SIMD groups
 * of its own then leaves most of their lanes idle. So take the patch, the
 * instance and the vertex from the place in the grid, which is the same (the
 * instance's patches' vertices, then the instances): a driver may then give a
 * workgroup several patches and instances. A workgroup must hold whole patches
 * and fit a subgroup, as what drops the barriers of shader outputs counts on
 * (the invocations of a patch branch alike, and so run in step). A barrier that
 * stays, for its buffers or images, is the patch's too, not the workgroup's: a
 * patch beside it may never come to it. Runs after poly_nir_lower_tcs and
 * poly_nir_lower_tcs_hw_factors.
 */
static bool
lower_tcs_any_workgroup(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic == nir_intrinsic_barrier &&
       nir_intrinsic_execution_scope(intr) > SCOPE_SUBGROUP) {
      nir_intrinsic_set_execution_scope(intr, SCOPE_SUBGROUP);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_workgroup_id &&
       intr->intrinsic != nir_intrinsic_load_local_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned verts = b->shader->info.tess.tcs_vertices_out;
   nir_def *place = nir_load_global_invocation_id(b, 32);
   nir_def *x = nir_channel(b, place, 0);
   nir_def *repl;

   if (intr->intrinsic == nir_intrinsic_load_workgroup_id) {
      repl = nir_vec3(b, nir_udiv_imm(b, x, verts), nir_channel(b, place, 1),
                      nir_imm_int(b, 0));
   } else {
      repl = nir_vec3(b, nir_umod_imm(b, x, verts), nir_imm_int(b, 0),
                      nir_imm_int(b, 0));
   }

   nir_def_replace(&intr->def, nir_u2uN(b, repl, intr->def.bit_size));
   return true;
}

bool
poly_nir_lower_tcs_any_workgroup(nir_shader *tcs)
{
   return nir_shader_intrinsics_pass(tcs, lower_tcs_any_workgroup,
                                     nir_metadata_control_flow, NULL);
}

/*
 * For a hardware tessellator, mirror each store of a tessellation level into
 * the factor buffer as well (poly_tcs_store_hw_factor), which does nothing
 * unless the draw gives one. Runs before poly_nir_lower_tcs, which lowers the
 * store itself to the TCS output buffer, where the TCS and TES read the levels
 * back.
 */
static bool
lower_tcs_hw_factor(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location != VARYING_SLOT_TESS_LEVEL_OUTER &&
       location != VARYING_SLOT_TESS_LEVEL_INNER)
      return false;

   b->cursor = nir_after_instr(&intr->instr);

   nir_def *value = intr->src[0].ssa;
   nir_def *p = nir_load_tess_param_buffer_poly(b);
   nir_def *patch = tcs_unrolled_id(b);
   nir_def *inner =
      nir_imm_int(b, location == VARYING_SLOT_TESS_LEVEL_INNER);

   /* The levels are compact arrays: the offset counts floats (tess_io_slot) */
   nir_def *base = nir_iadd_imm(b, nir_get_io_offset_src(intr)->ssa,
                                nir_intrinsic_component(intr));

   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      poly_tcs_store_hw_factor(b, p, patch, inner, nir_iadd_imm(b, base, c),
                               nir_f2f32(b, nir_channel(b, value, c)));
   }

   return true;
}

bool
poly_nir_lower_tcs_hw_factors(nir_shader *tcs)
{
   return nir_shader_intrinsics_pass(tcs, lower_tcs_hw_factor,
                                     nir_metadata_none, NULL);
}

static nir_def *
lower_tes_impl(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_tess_coord_xy:
      return poly_load_tess_coord(b, nir_load_tess_param_buffer_poly(b),
                                  nir_load_vertex_id(b));

   case nir_intrinsic_load_primitive_id:
      return poly_tes_patch_id(b, nir_load_tess_param_buffer_poly(b),
                               nir_load_vertex_id(b));

   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_tess_level_inner:
   case nir_intrinsic_load_tess_level_outer:
      return lower_tes_load(b, intr);

   case nir_intrinsic_load_patch_vertices_in:
      return poly_tes_patch_vertices_in(b, nir_load_tess_param_buffer_poly(b));

   default:
      return NULL;
   }
}

static bool
lower_tes(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *repl = lower_tes_impl(b, intr, data);

   if (repl) {
      nir_def_replace(&intr->def, repl);
      return true;
   } else {
      return false;
   }
}

static bool
lower_tes_indexing(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *p = nir_load_tess_param_buffer_poly(b);
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_replace(&intr->def, poly_load_tes_index(b, p, id));
   return true;
}

/*
 * After tessellation, what later stages read as the primitive ID is the patch's
 * index: write it for them, as the primitives do not tell.
 */
void
poly_nir_tes_write_primitive_id(nir_shader *tes)
{
   /* GL's is a vertex shader by then */
   assert(tes->info.stage == MESA_SHADER_TESS_EVAL ||
          (tes->info.stage == MESA_SHADER_VERTEX && tes->info.vs.tes_poly));

   if (tes->info.outputs_written & VARYING_BIT_PRIMITIVE_ID)
      return;

   nir_builder b =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(tes)));

   nir_store_output(&b, nir_load_primitive_id(&b), nir_imm_int(&b, 0),
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_PRIMITIVE_ID,
                    .io_semantics.num_slots = 1);
   tes->info.outputs_written |= VARYING_BIT_PRIMITIVE_ID;
   nir_progress(true, b.impl, nir_metadata_control_flow);
}

bool
poly_nir_lower_tes(nir_shader *tes, bool to_hw_vs)
{
   nir_lower_tess_coord_z(
      tes, tes->info.tess._primitive_mode == TESS_PRIMITIVE_TRIANGLES);

   /* A TES compiled alone does not know what follows it. */
   if (!to_hw_vs && (tes->info.next_stage == MESA_SHADER_GEOMETRY ||
                     tes->info.next_stage == MESA_SHADER_NONE))
      poly_nir_tes_write_primitive_id(tes);

   nir_shader_intrinsics_pass(tes, lower_tes, nir_metadata_control_flow, NULL);

   /* Points mode renders as points, make sure we write point size for the HW */
   if (tes->info.tess.point_mode && to_hw_vs) {
      nir_lower_default_point_size(tes);
   }

   if (to_hw_vs) {
      /* We lower to a HW VS, so update the shader info so the compiler does the
       * right thing.
       */
      tes->info.stage = MESA_SHADER_VERTEX;
      memset(&tes->info.vs, 0, sizeof(tes->info.vs));
      tes->info.vs.tes_poly = true;
   } else {
      /* If we're running as a compute shader, we need to load from the index
       * buffer manually. Fortunately, this doesn't require a shader key:
       * tess-as-compute always use U32 index buffers.
       */
      nir_shader_intrinsics_pass(tes, lower_tes_indexing,
                                 nir_metadata_control_flow, NULL);
   }

   nir_lower_idiv(tes, &(nir_lower_idiv_options){.allow_fp16 = true});
   return nir_progress(true, nir_shader_get_entrypoint(tes), nir_metadata_none);
}

/*
 * A TES run by a hardware tessellator as the hardware vertex shader (hk on
 * G15). The draw unrolls its instances into one run of patches, so the patch
 * ID the hardware gives (load_primitive_id in the vertex shader, which the
 * backend reads from a special register) is the unrolled patch, as the TCS
 * output's. load_tess_coord_xy stays for the backend, which reads the
 * hardware's u and v. The levels are read from the TCS output as in software.
 *
 * The replacements load the hardware's patch ID before the instruction they
 * replace, which nir_shader_intrinsics_pass does not visit again.
 */
static nir_def *
lower_tes_hw_load(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *vertex = nir_imm_int(b, 0);

   if (intr->intrinsic == nir_intrinsic_load_per_vertex_input)
      vertex = intr->src[0].ssa;

   nir_def *addr = poly_tes_hw_in_address(
      b, nir_load_tess_param_buffer_poly(b), nir_load_primitive_id(b), vertex,
      tess_io_slot(b, intr));
   addr = nir_iadd(b, addr, tess_io_offset(b, intr));

   return nir_load_global_constant(b, intr->def.num_components,
                                   intr->def.bit_size, addr, .align_mul = 4);
}

static bool
lower_tes_hw(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *repl;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_primitive_id:
      repl = poly_tes_hw_patch_id(b, nir_load_tess_param_buffer_poly(b),
                                  nir_load_primitive_id(b));
      break;

   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_tess_level_inner:
   case nir_intrinsic_load_tess_level_outer:
      repl = lower_tes_hw_load(b, intr);
      break;

   case nir_intrinsic_load_patch_vertices_in:
      repl = poly_tes_patch_vertices_in(b, nir_load_tess_param_buffer_poly(b));
      break;

   default:
      return false;
   }

   nir_def_replace(&intr->def, repl);
   return true;
}

bool
poly_nir_lower_tes_hw(nir_shader *tes)
{
   assert(!tes->info.tess.point_mode &&
          tes->info.tess._primitive_mode != TESS_PRIMITIVE_ISOLINES);

   nir_lower_tess_coord_z(
      tes, tes->info.tess._primitive_mode == TESS_PRIMITIVE_TRIANGLES);

   nir_shader_intrinsics_pass(tes, lower_tes_hw, nir_metadata_control_flow,
                              NULL);

   tes->info.stage = MESA_SHADER_VERTEX;
   memset(&tes->info.vs, 0, sizeof(tes->info.vs));
   tes->info.vs.tes_poly = true;

   nir_lower_idiv(tes, &(nir_lower_idiv_options){.allow_fp16 = true});
   return nir_progress(true, nir_shader_get_entrypoint(tes), nir_metadata_none);
}
