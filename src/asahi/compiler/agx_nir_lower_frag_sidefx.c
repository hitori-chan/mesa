/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compiler.h"

/* Fragment shaders with side effects require special handling to ensure the
 * side effects execute as intended. By default, they require late depth
 * testing, to ensure the side effects happen even for killed pixels. To handle,
 * the driver inserts a dummy `gl_FragDepth = gl_Position.z` in shaders that
 * don't otherwise write their depth, forcing a late depth test.
 *
 * That write is the pixel centre's depth where the shader runs once per pixel,
 * and a multisampled depth buffer holds each sample's own. On G15 the shader
 * writes none and tests by a sample mask, on the hardware's own depth
 * (agx_nir_lower_late_tests_g15).
 *
 * For side effects with force early testing forced, the sample mask is written
 * at the *beginning* of the shader.
 */

#define ALL_SAMPLES (0xFF)

static void
insert_z_write(nir_builder *b)
{
   /* When forcing depth test to NEVER, force Z to NaN.  This works around the
    * hardware discarding depth=NEVER.
    *
    * TODO: Check if Apple has a better way of handling this.
    */
   nir_def *bias = nir_bcsel(b, nir_ine_imm(b, nir_load_depth_never_agx(b), 0),
                             nir_imm_float(b, NAN), nir_imm_float(b, -0.0));

   nir_def *z = nir_fadd(b, bias, nir_load_frag_coord_z(b));

   nir_store_output(b, z, nir_imm_int(b, 0),
                    .io_semantics.location = FRAG_RESULT_DEPTH,
                    .src_type = nir_type_float32);

   b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   b->shader->info.fs.writes_interpolated_depth = true;
}

static bool
pass(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   /* Only lower once */
   bool *done = data;
   if (*done)
      return false;
   *done = true;

   b->cursor = nir_before_instr(&intr->instr);
   insert_z_write(b);
   return true;
}

static bool
stencil_with_z(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_STENCIL)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   insert_z_write(b);
   return true;
}

/* G15's zs_emit writes no stencil alone (its stencil-only code, 0, leaves the
 * stencil as it was on the hardware), so a shader that writes only stencil
 * also writes its own depth, as for side effects above; the epilog interpolates
 * it for each sample (writes_interpolated_depth).
 */
bool
agx_nir_lower_stencil_only_g15(nir_shader *s)
{
   uint64_t zs =
      s->info.outputs_written &
      (BITFIELD64_BIT(FRAG_RESULT_STENCIL) | BITFIELD64_BIT(FRAG_RESULT_DEPTH));
   if (zs != BITFIELD64_BIT(FRAG_RESULT_STENCIL))
      return false;

   return nir_shader_intrinsics_pass(s, stencil_with_z,
                                     nir_metadata_control_flow, NULL);
}

static bool
remove_z_write(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/* G15: the late tests of a shader with side effects, by a sample mask at its
 * end that kills nothing. The hardware tests and stores its own depth, each
 * sample's, as under a shader without side effects: a depth the shader
 * interpolates is up to 3 ULP away in 0.4 % of the samples (M3 Max), which an
 * equal test against such a shader's prepass drops. The side effects of the
 * fragments that fail happen as long as the draw's conservative depth is
 * "any", as with a depth output (agx_compile_shader_nir_impl): with
 * "unchanged" the hardware drops 2 to 13 % of overlapping triangles' fragments
 * before their shading.
 */
bool
agx_nir_lower_late_tests_g15(nir_shader *s)
{
   if (!s->info.fs.writes_interpolated_depth ||
       (s->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_STENCIL)))
      return false;

   nir_shader_intrinsics_pass(s, remove_z_write, nir_metadata_control_flow,
                              NULL);
   s->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   s->info.fs.writes_interpolated_depth = false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_demote_samples(&b, nir_imm_intN_t(&b, 0, 16));
   s->info.fs.uses_discard = true;
   return nir_progress(true, impl, nir_metadata_control_flow);
}

bool
agx_nir_lower_frag_sidefx(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   /* If there are no side effects, there's nothing to lower */
   if (!s->info.writes_memory)
      return false;

   /* Lower writes from helper invocations with the common pass. The hardware
    * will predicate simple writes for us, but that fails with sample shading so
    * we do that in software too.
    */
   NIR_PASS(_, s, nir_lower_helper_writes, s->info.fs.uses_sample_shading);

   bool writes_zs =
      s->info.outputs_written &
      (BITFIELD64_BIT(FRAG_RESULT_STENCIL) | BITFIELD64_BIT(FRAG_RESULT_DEPTH));

   /* If the shader wants early fragment tests, the sample mask lowering pass
    * will trigger an early test at the beginning of the shader. This lets us
    * use a Passthrough punch type, instead of Opaque which may result in the
    * shader getting skipped incorrectly and then the side effects not kicking
    * in. But this happens there to avoid it happening twice with a discard.
    */
   if (s->info.fs.early_fragment_tests)
      return false;

   /* If depth/stencil feedback is already used, we're done */
   if (writes_zs)
      return false;

   bool done = false;
   nir_shader_intrinsics_pass(s, pass, nir_metadata_control_flow, &done);

   /* If there's no render targets written, just put the write at the end */
   if (!done) {
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      insert_z_write(&b);
      nir_progress(true, impl, nir_metadata_control_flow);
   }

   return true;
}
