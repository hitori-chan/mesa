/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2023 Advanced Micro Devices, Inc.
 * Copyright 2018 Intel Corporation
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "util/detect_arch.h"
#include "util/disk_cache.h"
#include "util/u_cpu_detect.h"
#include "util/u_call_once.h"
#include "util/u_debug.h"
#include "util/u_queue.h"

#include "poly/nir/poly_nir.h"
#include "agx_debug.h"
#include "agx_device.h"
#include "agx_helpers.h"
#include "agx_nir_lower_vbo.h"
#include "glsl_types.h"
#include "hk_instance.h"
#include "hk_nir_ray_tracing.h"
#include "libagx.h"
#include "nir.h"
#include "nir_builder.h"

#include "agx_bo.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_heap.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_shader.h"

#include "nir_builder_opcodes.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "nir_xfb_info.h"
#include "shader_enums.h"
#include "vk_blend.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_physical_device_features.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_shader.h"
#include "vk_shader_module.h"
#include "vk_ycbcr_conversion.h"

#include "asahi/compiler/agx_compiler.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/compiler/agx_nir_texture.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_linker.h"
#include "asahi/lib/agx_tilebuffer.h"
#include "asahi/lib/agx_uvs.h"
#include "asahi/isa/disasm.h"

#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include "compiler/spirv/nir_spirv.h"

#include "util/blob.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "nir_serialize.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "vulkan/vulkan_core.h"

struct hk_fs_key {
   bool zs_self_dep;

   /** True if sample shading is forced on via an API knob such as
    * VkPipelineMultisampleStateCreateInfo::minSampleShading
    */
   bool force_sample_shading;

   /* The pipeline draws one sample, with alpha to coverage on or off, both
    * static: a main shader that builds a coverage word is built for its
    * one-sample target (fs.nr_samples 1) and runs the tests unless the epilog
    * writes depth or stencil (hk_compile_nir), as Apple's program knows its
    * pipeline's sample count
    */
   bool one_sample;

   /* With one_sample: alpha to coverage is on, and the main shader runs it
    * (hk_lower_alpha_to_coverage_main), as Apple's program takes it from its
    * pipeline state
    */
   bool alpha_to_coverage;

   /* With one_sample, hk_blend_in_main: the pipeline's colour state is static
    * and blends, colours: a second variant is compiled with it
    * (HK_FS_VARIANT_COLOURS)
    */
   bool in_main;
   bool pad[3];
   struct hk_fs_colours colours;
};
static_assert(sizeof(struct hk_fs_key) == 84, "packed");

struct hk_vs_key {
   struct agx_velem_key attribs[32];
   bool skip_prolog;
   bool static_strides;
   bool kill_psiz;
   bool pad[1];
};
static_assert(sizeof(struct hk_vs_key) == 260, "packed");

union hk_key {
   struct hk_vs_key vs;
   struct hk_fs_key fs;
};

/* A core's threadgroup memory: how many workgroups it holds
 * (hk_residency_pad) */
#define HK_G15_SHARED_A_CORE (80 * 1024)

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

uint64_t
hk_physical_device_compiler_flags(const struct hk_physical_device *pdev)
{
   /* This could be optimized but it doesn't matter. The device's debug flags
    * take the low 32 bits and the compiler's (AGX_MESA_DEBUG, many of which
    * change the code) bits 0-23 the next ones and bit 24 bit 60, so that a
    * cache never hands a shader compiled under other flags; HK_PERFTEST's
    * that change the code take bits 56-59, compiler flags 24 and 25 bits 60
    * and 61, and driconf options that change
    * the code bits 62-63 */
   const struct hk_instance *instance =
      hk_physical_device_instance((struct hk_physical_device *)pdev);
   const uint32_t perf = pdev->perftest & HK_PERF_SHADER_CODE;
   const uint64_t perf_key = (uint64_t)!!(perf & HK_PERF_NOBORDER) |
                             ((uint64_t)!!(perf & HK_PERF_NOROBUST) << 1) |
                             ((uint64_t)!!(perf & HK_PERF_HWTESS) << 2) |
                             ((uint64_t)!!(perf & HK_PERF_HWTESS32) << 3);

   const uint64_t cdbg = agx_get_compiler_debug();

   /* under hwrt the kernel's ray-query feature picks the queries' lowering,
    * HK_HWRT_CAND their path, HK_HWRT_ELECT=0 their unit words a lane each,
    * HK_HWRT_PIPE the pipelines' traces and HK_PERFTEST=noahunit their
    * any-hits, ahuloop their slot program's form; varclamp, descriptor
    * indices; notessmerge, a vertex shader's variants. Every bit of the key
    * is taken (the compiler's flags 0-25 and 60-61), so each is a 64-bit
    * tag of its own XORed in, no tag in the key when it is off. */
   const uint64_t rq_unit =
      !!(pdev->dev.params.features & DRM_ASAHI_FEATURE_RAY_QUERY);
   const bool hwrt = pdev->dev.params.gpu_generation >= 15 &&
                     (pdev->dev.debug & AGX_DBG_HWRT);
   const uint64_t rq_knobs = (rq_unit ? 0x9e3779b97f4a7c15ull : 0) ^
                             (hk_hwrt_cand() ? 0xc2b2ae3d27d4eb4full : 0) ^
                             (hk_hwrt_pipe(hwrt) ? 0x165667b19e3779f9ull : 0) ^
                             (pdev->perftest & HK_PERF_NOAHUNIT
                                 ? 0x27d4eb2f165667c5ull : 0) ^
                             (pdev->perftest & HK_PERF_VARCLAMP
                                 ? 0x85ebca77c2b2ae63ull : 0) ^
                             (pdev->perftest & HK_PERF_AHULOOP
                                 ? 0x94d049bb133111ebull : 0) ^
                             (pdev->perftest & HK_PERF_NOTESSMERGE
                                 ? 0x2545f4914f6cdd1dull : 0) ^
                             (!hk_hwrt_elect() ? 0xbf58476d1ce4e5b9ull : 0) ^
                             (instance->drirc.misc.disable_aniso_single_level
                                 ? 0xd6e8feb86659fd93ull : 0);

   return (pdev->dev.debug | ((cdbg & BITFIELD64_MASK(24)) << 32) |
           (perf_key << 56) | (((cdbg >> 24) & 1) << 60) |
           (((cdbg >> 25) & 1) << 61) |
           ((uint64_t)pdev->sampled_views_as_arrays << 63) |
           ((uint64_t)instance->drirc.misc.d3d_nearest_mip << 62)) ^
          rq_knobs;
}

/* What G15 has instructions or a lowering of its own for (AGX_G15_UNPACK's f32,
 * vtx and dot8): agx_emit_alu and agx_compile_shader_nir take the ops. They
 * lower the unpacks as NIR would before G15, where the packed dot products are
 * left to NIR */
static void
keep_for_g15(nir_shader_compiler_options *options, bool g15)
{
   const uint32_t unpack =
      agx_g15_unpack() & (g15 ? ~0u : ~(uint32_t)AGX_G15_UNPACK_DOT8);

   options->lower_unpack_unorm_4x8 = !(unpack & AGX_G15_UNPACK_F32);
   options->lower_unpack_snorm_2x16 = !(unpack & AGX_G15_UNPACK_VTX);
   options->lower_unpack_unorm_2x16 = !(unpack & AGX_G15_UNPACK_VTX);
   options->has_sdot_4x8 = unpack & AGX_G15_UNPACK_DOT8;
   options->has_udot_4x8 = unpack & AGX_G15_UNPACK_DOT8;
   options->has_sudot_4x8 = unpack & AGX_G15_UNPACK_DOT8;
}

/* Before G15 and from it on */
static nir_shader_compiler_options hk_unpack_options[2];

static void
hk_unpack_options_init(void)
{
   for (unsigned g15 = 0; g15 < ARRAY_SIZE(hk_unpack_options); ++g15) {
      hk_unpack_options[g15] = agx_nir_options;
      keep_for_g15(&hk_unpack_options[g15], g15);
   }
}

const nir_shader_compiler_options *
hk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;

   if (!agx_g15_unpack())
      return &agx_nir_options;

   util_call_once(&once, hk_unpack_options_init);

   const struct hk_physical_device *pdev =
      container_of(vk_pdev, struct hk_physical_device, vk);
   return &hk_unpack_options[pdev->dev.params.gpu_generation >= 15];
}

static struct spirv_to_nir_options
hk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options){
      .ssbo_addr_format = hk_buffer_addr_format(rs->storage_buffers),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = hk_buffer_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = HK_MIN_SSBO_ALIGNMENT,
      .min_ubo_alignment = HK_MIN_UBO_ALIGNMENT,
   };
}

/* Before the buffers are lowered and after: most loops that take turns by a
 * value from a buffer show only then that no store can change it */
static void
preprocess_nir(const struct agx_device *dev, nir_shader *nir)
{
   if (agx_preprocess_nir_for(nir, dev->params.gpu_generation)) {
      perf_debug_dev(dev, "No turns: a loop of a %s shader",
                     _mesa_shader_stage_to_string(nir->info.stage));
   }
}

void
hk_preprocess_nir_internal(struct vk_physical_device *vk_pdev, nir_shader *nir)
{
   /* Must lower before io to temps */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   /* Unroll loops before lowering indirects via
    * nir_lower_io_vars_to_temporaries */
   UNUSED bool progress = false;
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   struct set *skip = _mesa_pointer_set_create(NULL);
   do {
      progress = false;
      NIR_LOOP_PASS(progress, skip, nir, nir_lower_vars_to_ssa);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);

      /* Else nir_opt_loop peels a loop it left behind a constant condition
       * again each round, without end
       */
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dead_cf);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_loop);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_loop_unroll);
   } while (progress);
   _mesa_set_destroy(skip, NULL);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      struct nir_lower_sysvals_to_varyings_options sysvals_opts = {
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };

      nir_lower_sysvals_to_varyings(nir, &sysvals_opts);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct hk_physical_device *pdev =
      container_of(vk_pdev, struct hk_physical_device, vk);
   if (hk_nir_uses_doubles(nir))
      hk_nir_lower_doubles(pdev, nir);

   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);

   /* Into a walk whose state and stack are local variables, which
    * agx_preprocess_nir puts in registers or scratch.
    */
   enum hk_rq_mode rq = HK_RQ_SOFTWARE;
   if (pdev->dev.params.gpu_generation >= 15 &&
       (pdev->dev.debug & AGX_DBG_HWRT)) {
      /* A graphics stage runs as compute or in a render's vertex or
       * fragment stage (its hardware stage, known only when it is compiled):
       * on the unit only when a render command takes the unit's state too
       */
      const uint64_t features = pdev->dev.params.features;
      bool unit = (features & DRM_ASAHI_FEATURE_RAY_QUERY) &&
                  (nir->info.stage == MESA_SHADER_COMPUTE ||
                   (features & DRM_ASAHI_FEATURE_RENDER_RAY_QUERY));
      rq = unit ? HK_RQ_UNIT : HK_RQ_MISS;
   }
   NIR_PASS(_, nir, hk_nir_lower_ray_queries, rq);

   if (pdev->dev.params.gpu_generation >= 15)
      NIR_PASS(_, nir, agx_nir_lower_branch_lod_g15);

   /* Optimize but allow copies because we haven't lowered them yet */
   preprocess_nir(&pdev->dev, nir);

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);
}

/* A ray-tracing stage stays NIR until its pipeline is linked
 * (hk_rt_pipeline.c), lowered only as far as inlining needs; its ray queries
 * are lowered in the kernel.
 */
static void
hk_preprocess_rt_stage(struct vk_physical_device *vk_pdev, nir_shader *nir)
{
   const struct hk_physical_device *pdev =
      container_of(vk_pdev, struct hk_physical_device, vk);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_system_values);

   /* Into variables of plain values, before they go to SSA; under hwrt the
    * structures are G15's (hk_rt_pipeline.c)
    */
   NIR_PASS(_, nir, hk_nir_lower_hit_objects,
            pdev->dev.params.gpu_generation >= 15 &&
               (pdev->dev.debug & AGX_DBG_HWRT));

   NIR_PASS(_, nir, nir_lower_var_copies);

   /* The shader record: a cast of load_shader_record_ptr */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_constant,
            nir_address_format_64bit_global);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
   } while (progress);

   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);
}

/* The hardware's global ID runs x-fastest over the dispatch, so a compute
 * shader with quad derivatives builds it from the local ID, which
 * nir_lower_compute_system_values then lays out in 2x2 quads. The base
 * workgroup is not in load_workgroup_id.
 */
static bool
lower_global_id_for_quads(nir_builder *b, nir_intrinsic_instr *intr,
                          UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   unsigned bit_size = intr->def.bit_size;
   nir_def *group = nir_iadd(b, nir_u2uN(b, nir_load_workgroup_id(b), bit_size),
                             nir_load_base_workgroup_id(b, bit_size));
   nir_def *size = nir_u2uN(b, nir_load_workgroup_size(b), bit_size);
   nir_def *local = nir_u2uN(b, nir_load_local_invocation_id(b), bit_size);

   nir_def_replace(&intr->def, nir_iadd(b, nir_imul(b, group, size), local));
   return true;
}

static void
hk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   if (mesa_shader_stage_is_rt(nir->info.stage)) {
      hk_preprocess_rt_stage(vk_pdev, nir);
      return;
   }

   hk_preprocess_nir_internal(vk_pdev, nir);
   nir_lower_compute_system_values_options csv_options = {
      /* Task and mesh shaders use the graphics root, without a base */
      .has_base_workgroup_id = !mesa_shader_stage_is_mesh(nir->info.stage),
      .shuffle_local_ids_for_quad_derivatives = true,
      .lower_local_invocation_index =
         nir->info.derivative_group == DERIVATIVE_GROUP_QUADS,
   };
   if (nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_global_id_for_quads,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
}

static void
hk_populate_vs_key(struct hk_vs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));

   /* A dynamic topology keeps the pipeline's class
    * (dynamicPrimitiveTopologyUnrestricted is false), as Metal's pipelines fix
    * theirs (inputPrimitiveTopology), so only a point pipeline writes the
    * point size: one output word a vertex less and the TA's point size off for
    * the rest. vkd3d-proton's pipelines are all of this kind, their topology
    * type a Direct3D 12 pipeline's own.
    */
   if (state && state->ia)
      key->kill_psiz = state->ia->primitive_topology != MESA_PRIM_POINTS;

   if (state && state->vi && !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI) &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI_BINDINGS_VALID)) {

      agx_fill_velem_keys(state->vi, ~0 /* compacted on use */, key->attribs,
                          ARRAY_SIZE(key->attribs));
      key->skip_prolog = true;
      key->static_strides =
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI_BINDING_STRIDES);

      if (!key->static_strides) {
         for (unsigned i = 0; i < ARRAY_SIZE(key->attribs); ++i) {
            key->attribs[i].stride = 0;
         }
      }
   }
}

/* An attachment's blend state as the epilog's key has it */
void
hk_blend_rt_key(struct agx_blend_rt_key *key,
                const struct vk_color_blend_attachment_state *cb,
                bool write_enable)
{
   unsigned write_mask = write_enable ? cb->write_mask : 0;

   /* nir_lower_blend always blends, so use a default blend state when
    * blending is disabled at an API level.
    */
   if (!cb->blend_enable) {
      *key = (struct agx_blend_rt_key){
         .colormask = write_mask,
         .mode = agx_pack_blend_standard(
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
      };
   } else if (cb->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
      *key = (struct agx_blend_rt_key){
         .colormask = write_mask,
         .advanced_blend = 1,
         .mode = agx_pack_blend_advanced(
            vk_advanced_blend_op_to_pipe(cb->color_blend_op),
            vk_blend_overlap_to_pipe(cb->blend_overlap), cb->src_premultiplied,
            cb->dst_premultiplied, cb->clamp_results),
      };

      assert(cb->clamp_results == false);
   } else {
      *key = (struct agx_blend_rt_key){
         .colormask = write_mask,
         .mode = agx_pack_blend_standard(
            vk_blend_op_to_pipe(cb->color_blend_op),
            vk_blend_factor_to_pipe(cb->src_color_blend_factor),
            vk_blend_factor_to_pipe(cb->dst_color_blend_factor),
            vk_blend_op_to_pipe(cb->alpha_blend_op),
            vk_blend_factor_to_pipe(cb->src_alpha_blend_factor),
            vk_blend_factor_to_pipe(cb->dst_alpha_blend_factor)),
      };
   }
}

/* The epilog of a draw with a fragment shader's colour state, but for what the
 * main shader gives it */
static struct agx_fs_epilog_key
hk_colours_epilog(const struct hk_fs_colours *c)
{
   struct agx_fs_epilog_key epilog = {
      .blend = c->blend,
      .nr_samples = 1,
      .g15 = true,
      .marks = agx_fs_marks(true),
   };

   typed_memcpy(epilog.remap, c->remap, ARRAY_SIZE(c->remap));
   typed_memcpy(epilog.rt_formats, c->rt_formats, ARRAY_SIZE(c->rt_formats));
   return epilog;
}

/* Whether a fragment shader may have its pipeline's blending in it at all: its
 * epilog has no depth, stencil or samples to see to
 */
static bool
hk_fs_may_have_colours(const nir_shader *nir)
{
   return !nir->info.internal &&
          (nir->info.outputs_written >> FRAG_RESULT_DATA0) &&
          !(nir->info.outputs_written &
            (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
             BITFIELD64_BIT(FRAG_RESULT_STENCIL))) &&
          !nir->info.fs.uses_sample_shading &&
          !(nir->info.fs.early_fragment_tests &&
            (nir->info.fs.uses_discard || nir->info.writes_memory));
}

/* hk_blend_in_main: a pipeline's colour state, where every part of it that the
 * epilog is built from is static, it is known (a library without the fragment
 * output state has none), and a target is blended: its tile load is then issued
 * early. No gain was shown without a blend (Cyberpunk 2077's opaque passes). The
 * blend constants may be dynamic: the program reads them from its uniforms. The
 * parameters of
 * an advanced blend cannot be (extendedDynamicState3ColorBlendAdvanced is off),
 * though the runtime calls them so for a pipeline that has a dynamic state and
 * a device without advancedBlendCoherentOperations: it then fills in Vulkan's
 * defaults.
 */
static bool
hk_populate_fs_colours(struct hk_fs_colours *c,
                       const struct hk_physical_device *pdev,
                       const struct vk_graphics_pipeline_state *state)
{
   static const enum mesa_vk_dynamic_graphics_state part[] = {
      MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE,
      MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE,
      MESA_VK_DYNAMIC_CB_LOGIC_OP,
      MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT,
      MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES,
      MESA_VK_DYNAMIC_CB_BLEND_ENABLES,
      MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS,
      MESA_VK_DYNAMIC_CB_WRITE_MASKS,
      MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP,
   };

   if (!(pdev->perftest & HK_PERF_BLENDMAIN) || !state->ms || !state->rp ||
       !vk_render_pass_state_has_attachment_info(state->rp) ||
       (state->rp->color_attachment_count > 0 && !state->cb) ||
       state->ms->alpha_to_one_enable)
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(part); ++i) {
      if (BITSET_TEST(state->dynamic, part[i]))
         return false;
   }

   if (state->cb) {
      c->blend.logicop_enable = state->cb->logic_op_enable;
      c->blend.logicop_func = vk_logic_op_to_pipe(state->cb->logic_op);
   }

   for (unsigned rt = 0; rt < ARRAY_SIZE(c->remap); ++rt) {
      unsigned map = state->cal ? state->cal->color_map[rt] : rt;
      c->remap[rt] = map == MESA_VK_ATTACHMENT_UNUSED ? -1 : map;
   }

   for (unsigned i = 0; i < state->rp->color_attachment_count; ++i) {
      c->rt_formats[i] =
         hk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      hk_blend_rt_key(&c->blend.rt[i], &state->cb->attachments[i],
                      state->cb->color_write_enables & BITFIELD_BIT(i));
   }

   struct agx_fs_epilog_key epilog = hk_colours_epilog(c);

   for (unsigned rt = 0; rt < ARRAY_SIZE(c->rt_formats); ++rt) {
      if (agx_fs_epilog_reads_target(&epilog, rt))
         return true;
   }

   return false;
}

static void
hk_populate_fs_key(struct hk_fs_key *key,
                   const struct hk_physical_device *pdev,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));

   if (state == NULL)
      return;

   if (state->pipeline_flags &
       VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)
      key->zs_self_dep = true;

   /* We force per-sample interpolation whenever sampleShadingEnable is set
    * regardless of minSampleShading or rasterizationSamples.
    *
    * When sampleShadingEnable is set, few guarantees are made about the
    * location of interpolation of the inputs.  The only real guarantees are
    * that the inputs are interpolated within the pixel and that you get at
    * least `rasterizationSamples * minSampleShading` unique positions.
    * Importantly, it does not require that when `rasterizationSamples *
    * minSampleShading <= 1.0` that those positions are at the fragment
    * center.  Therefore, it's valid to just always do per-sample all the time.
    *
    * The one caveat here is that we have to be careful about gl_SampleMaskIn.
    * When `hk_fs_key::force_sample_shading = true` we also turn any reads of
    * gl_SampleMaskIn into `1 << gl_SampleID` because the hardware sample mask
    * is actually per-fragment, not per-pass.  We handle this by smashing
    * minSampleShading to 1.0 whenever gl_SampleMaskIn is read.
    */
   const struct vk_multisample_state *ms = state->ms;
   if (ms != NULL && ms->sample_shading_enable)
      key->force_sample_shading = true;

   if (ms != NULL &&
       !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) &&
       !BITSET_TEST(state->dynamic,
                    MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) &&
       ms->rasterization_samples <= VK_SAMPLE_COUNT_1_BIT &&
       !(agx_get_compiler_debug() & AGX_DBG_OLDCOVWORD)) {
      key->one_sample = true;
      key->alpha_to_coverage = ms->alpha_to_coverage_enable;
      key->in_main = hk_populate_fs_colours(&key->colours, pdev, state);

      if (!key->in_main)
         memset(&key->colours, 0, sizeof(key->colours));
   }
}

enum hk_feature_key {
   HK_FEAT_CUSTOM_BORDER = BITFIELD_BIT(0),
   HK_FEAT_BORDER_WITHOUT_FORMAT = BITFIELD_BIT(1),
};

static enum hk_feature_key
hk_make_feature_key(const struct vk_features *feats)
{
   enum hk_feature_key key = 0;

   if (!feats || feats->customBorderColors)
      key |= HK_FEAT_CUSTOM_BORDER;

   if (!feats || (feats->customBorderColors &&
                  feats->customBorderColorWithoutFormat))
      key |= HK_FEAT_BORDER_WITHOUT_FORMAT;

   return key;
}

/*
 * Conservative rasterization runs the vertex shader (or TES) as compute before
 * a passthrough geometry shader, so it needs the software variant. Shader
 * objects take the mode dynamically whatever the pipeline state says.
 */
static bool
hk_may_rasterize_conservative(const struct hk_device *dev,
                              const struct vk_graphics_pipeline_state *state)
{
   if (state == NULL)
      return dev && dev->vk.enabled_extensions.EXT_conservative_rasterization;

   return state->rs &&
          (BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CONSERVATIVE_MODE) ||
           state->rs->conservative_mode !=
              VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
}

/* G15's mesh stage in hardware (hk_nir_lower_mesh_hw.c), unless
 * HK_PERFTEST=swmesh */
static bool
hk_mesh_hw_enabled(const struct hk_device *dev)
{
   return dev->dev.params.gpu_generation >= 15 &&
          (dev->perftest & HK_PERF_HWMESH);
}

/* Whether a pipeline's last vertex stage drops its varyings: the pipeline has
 * the fragment shader state (the runtime then fills the depth/stencil state,
 * vk_graphics_state.c) and no fragment shader, so it rasterizes with hk's
 * empty one and nothing reads them. A pre-rasterization library has no
 * depth/stencil state and shader objects no state, so they keep them; a
 * geometry or mesh stage, or transform feedback, keeps them too.
 */
static bool
hk_drops_varyings(uint64_t perftest,
                  const struct vk_graphics_pipeline_state *state)
{
   return !(perftest & HK_PERF_KEEPVARY) && state && state->ds &&
          !(state->shader_stages &
            (VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_GEOMETRY_BIT |
             VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT));
}

/* The vertices of a patch where the pipeline has them, else 0 */
static uint8_t
hk_static_patch_size(const struct vk_graphics_pipeline_state *state)
{
   return state && state->ts &&
                !BITSET_TEST(state->dynamic,
                             MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)
             ? state->ts->patch_control_points
             : 0;
}

static void
hk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);
   if (state && (stages & VK_SHADER_STAGE_VERTEX_BIT)) {
      struct hk_vs_key key;
      hk_populate_vs_key(&key, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   /* Not only a fragment shader alone: a monolithic pipeline compiles its
    * stages as one part (vk_pipeline.c), whose fragment shader is built for
    * this key too (sample shading, a one-sample coverage word), so that two
    * pipelines of the same shaders and another key do not share it through
    * the pipeline cache */
   if (state && (stages & VK_SHADER_STAGE_FRAGMENT_BIT)) {
      const struct hk_physical_device *pdev =
         container_of(device, struct hk_physical_device, vk);
      struct hk_fs_key key;
      hk_populate_fs_key(&key, pdev, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   if (state &&
       (stages & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                  VK_SHADER_STAGE_MESH_BIT_EXT))) {
      const bool is_multiview = state->mv->view_mask != 0;
      _mesa_blake3_update(&blake3_ctx, &is_multiview, sizeof(is_multiview));
   }

   if (state && (stages & (VK_SHADER_STAGE_VERTEX_BIT |
                           VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                           VK_SHADER_STAGE_MESH_BIT_EXT))) {
      const bool conservative = hk_may_rasterize_conservative(NULL, state);
      _mesa_blake3_update(&blake3_ctx, &conservative, sizeof(conservative));
   }

   /* A vertex shader built with its control shader behind it, or without
    * (hk_pair_tcs) */
   if (stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
      const uint8_t patch_size = hk_static_patch_size(state);
      _mesa_blake3_update(&blake3_ctx, &patch_size, sizeof(patch_size));
   }

   /* A last vertex stage built with or without its varyings */
   if (stages & (VK_SHADER_STAGE_VERTEX_BIT |
                 VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) {
      const struct hk_physical_device *pdev =
         container_of(device, struct hk_physical_device, vk);
      const bool drops = hk_drops_varyings(pdev->perftest, state);
      _mesa_blake3_update(&blake3_ctx, &drops, sizeof(drops));
   }

   /* Whether a mesh shader gets its hardware variants */
   if (stages & VK_SHADER_STAGE_MESH_BIT_EXT) {
      const struct hk_physical_device *pdev =
         container_of(device, struct hk_physical_device, vk);
      const bool mesh_hw = pdev->perftest & HK_PERF_HWMESH;
      _mesa_blake3_update(&blake3_ctx, &mesh_hw, sizeof(mesh_hw));
   }

   enum hk_feature_key feature_key = hk_make_feature_key(features);
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));

   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

static nir_def *
bounds_check(nir_builder *b, nir_def *data, nir_def *offs, nir_def *bound)
{
   if (data->bit_size == 32) {
      /* One icmpsel a word, where a bcsel of the vector adds the compare */
      unsigned n = data->num_components;
      return nir_bounds_agx(b, data, nir_replicate(b, offs, n),
                            nir_replicate(b, bound, n));
   } else {
      /* TODO: Optimize */
      return nir_bcsel(b, nir_uge(b, bound, offs), data,
                       nir_imm_zero(b, data->num_components, data->bit_size));
   }
}

static bool
is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

static nir_def *
check_in_bounds(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *offset = intr->src[1].ssa;
   nir_def *bound = intr->src[2].ssa;

   unsigned bit_size = intr->def.bit_size;
   assert(bit_size >= 8 && bit_size % 8 == 0);
   unsigned byte_size = bit_size / 8;
   unsigned load_size = byte_size * intr->num_components;

   /* Try to bounds check in terms of elements */
   nir_scalar offset_s = nir_scalar_resolved(offset, 0);
   if (is_op(offset_s, nir_op_amul)) {
      nir_scalar srcs[] = {nir_scalar_chase_alu_src(offset_s, 0),
                           nir_scalar_chase_alu_src(offset_s, 1)};
      unsigned i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      if (nir_scalar_is_const(srcs[1 - i]) &&
          nir_scalar_as_uint(srcs[1 - i]) == load_size) {

         nir_def *index = nir_mov_scalar(b, srcs[i]);
         return nir_ult(b, index, nir_udiv_imm(b, bound, load_size));
      }
   }

   /* TODO: handle also the iadd(amul) pattern, this is important */

   /* Otherwise bounds check in bytes: offset + load_size - 1 < bound without
    * the sum wrapping is offset < bound - (load_size - 1), and no offset where
    * bound < load_size - 1. The limit is the buffer's (CSE, or the preamble),
    * where a clamp and an add were each load's. */
   unsigned k = load_size - 1;
   nir_def *lim = bound;
   if (k) {
      lim = nir_bcsel(b, nir_uge_imm(b, bound, k), nir_iadd_imm(b, bound, -k),
                      nir_imm_int(b, 0));
   }

   return nir_ult(b, offset, lim);
}

static nir_def *
bound_offset(nir_builder *b, nir_def *valid, nir_scalar offset)
{
   /* If we can, clamp the source of an amul instead of the result, to remain
    * compatible with the hardware address mode.
    */
   if (is_op(offset, nir_op_amul)) {
      nir_scalar srcs[] = {
         nir_scalar_chase_alu_src(offset, 0),
         nir_scalar_chase_alu_src(offset, 1),
      };
      unsigned i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      nir_def *x = nir_mov_scalar(b, srcs[i]);
      nir_def *y = nir_mov_scalar(b, srcs[1 - i]);

      return nir_amul(b, nir_bcsel(b, valid, x, nir_imm_int(b, 0)), y);
   }

   /* Similar case for when there's an addition (chain) in the way */
   if (is_op(offset, nir_op_iadd)) {
      nir_scalar x = nir_scalar_chase_alu_src(offset, 0);
      nir_scalar y = nir_scalar_chase_alu_src(offset, 1);

      if (is_op(x, nir_op_amul) || is_op(y, nir_op_amul)) {
         return nir_iadd(b, bound_offset(b, valid, x),
                         bound_offset(b, valid, y));
      }
   }

   nir_def *def = nir_mov_scalar(b, offset);

   /* If the offset fits within the zero page, clamping is pointless */
   if (nir_scalar_is_const(offset) &&
       (nir_scalar_as_uint(offset) + 16) < AGX_ZERO_PAGE_SIZE)
      return def;

   /* Otherwise, fallback on clamping the offset */
   return nir_bcsel(b, valid, def, nir_imm_int(b, 0));
}

static void
lower_load_global_bounded(nir_builder *b, nir_intrinsic_instr *intr)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = intr->src[0].ssa;
   nir_def *offset = intr->src[1].ssa;

   /* Bounds check compatibly with the hardware address mode */
   nir_def *valid = check_in_bounds(b, intr);
   base = nir_bcsel(b, valid, base, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   offset = bound_offset(b, valid, nir_scalar_resolved(offset, 0));

   enum gl_access_qualifier access = nir_intrinsic_access(intr);

   if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      access |= ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
   }

   nir_def *val = nir_load_global(
      b, intr->def.num_components, intr->def.bit_size,
      nir_iadd(b, base, nir_u2u64(b, offset)),
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr), .access = access);

   nir_def_replace(&intr->def, val);
}

/* HK_G15_ROBUST (default all but addr; empty, none): G15's
 * storage buffer access as Apple's compiler does it (D3DMetal's Cyberpunk 2077
 * shaders, macOS 27.2.1): a load whose index is out of bounds keeps its offset
 * and takes a base that points at unmapped memory, where a soft fault reads
 * zeros, so a check is two selects of the base's words for the access, the
 * hardware adding the offset, not a clamp and selects of the base and the
 * offset; and vectors stay whole. A store or an atomic out of bounds goes to a
 * sink page, with no branch.
 *
 *    vec     storage buffer accesses vectorized: at the deref level without
 *            robustness (the 32-bit offset is zero-extended only after the
 *            vectorizer ran), the bounded loads after explicit IO with it
 *            (with load); a buffer descriptor's offset word known zero
 *    load    robust loads: the base selected, vectors whole, a select a
 *            component for a vector that straddles the end
 *    store   robust stores without their branch, out of bounds to the sink
 *            (the base and the index selected)
 *    atomic  robust atomics the same
 *    ubow    a uniform buffer descriptor's offset word known zero in a mutable
 *            binding too
 *    amul    robust loads of one array merged where the index does not wrap,
 *            whatever its product with the stride does (with vec and load)
 *    addr    (off by default) a robust load whose components share one check
 *            selects its base before the read, nothing after it: a storage
 *            buffer's vector as the shader loaded it (the object is out of
 *            bounds whole), any storage vector of up to 16 bytes under
 *            robustBufferAccess (its 16-byte rule), and a uniform buffer's
 *            dynamically indexed load (checked whole on its 64-B granule)
 */
/* clang-format off */
static const struct debug_named_value hk_g15_robust_options[] = {
   {"vec",    HK_G15_ROB_VEC,    "G15: storage buffer loads and stores vectorized (robust: with load)"},
   {"load",   HK_G15_ROB_LOAD,   "G15, soft faults: a robust load out of bounds reads unmapped memory, one select of its base"},
   {"store",  HK_G15_ROB_STORE,  "G15: a robust store out of bounds goes to a sink page, no branch"},
   {"atomic", HK_G15_ROB_ATOMIC, "G15: a robust atomic out of bounds goes to a sink page, no branch"},
   {"ubow",   HK_G15_ROB_UBOW,   "G15: a uniform buffer descriptor's offset word known zero in a mutable binding too"},
   {"amul",   HK_G15_ROB_AMUL,   "G15: robust storage buffer loads of x * S and (x + n) * S merge where x + n does not wrap"},
   {"addr",   HK_G15_ROB_ADDR,   "G15, soft faults: a robust load checked whole selects its base before the read, no select after it"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(hk_g15_robust_opt, "HK_G15_ROBUST", hk_g15_robust_options,
                 HK_G15_ROB_DEFAULT)

uint32_t
hk_g15_robust(void)
{
   return debug_get_option_hk_g15_robust_opt();
}

/* The base an out-of-bounds load takes: 256 GiB (high word 0x40, low word
 * 0). With its 32-bit offset, which the address mode shifts by up to 4 and
 * adds a constant under 8 KiB to (agx_nir_lower_address), it lands in [256 GiB,
 * 256 GiB + 64 GiB + that constant + its size).
 * On G15 user memory ends at 256 GiB (the read-only alias of the sparse heap,
 * agx_device.c) and the kernel's range starts at 512 GiB, so nothing is mapped
 * there; checked on the device (hk_g15_oob_free). A soft fault reads zeros
 * there. Apple's base is 0, below which macOS maps nothing; ours has the zero
 * and scratch pages at 4 GiB.
 *
 * An out-of-bounds store or atomic does not go there: a store that soft-faults
 * is not dropped for the loads after it. A load of its address, from the same
 * thread or a later one, reads what it wrote (dEQP-VK.robustness.robustness2's
 * readwrite cases, r241: the bounded load and the branchless store each pass
 * alone, together they fail). It goes to the sink instead, a page of its own
 * at 448 GiB (high word 0x70) that nothing reads, its offset selected to 0
 * (hk_rob_branchless_if): three selects, no fault, nothing for a load to see.
 */
#define HK_G15_OOB_HI  0x40u
#define HK_G15_SINK_HI 0x70u

static bool
hk_g15_oob_free(const struct agx_device *dev)
{
   const uint64_t start = (uint64_t)HK_G15_OOB_HI << 32;
   const uint64_t end = start + (1ull << 36) + AIL_PAGESIZE;
   const uint64_t sink = (uint64_t)HK_G15_SINK_HI << 32;
   return dev->user_va_end <= start && end <= sink &&
          sink + AIL_PAGESIZE <= dev->kernel_va_start;
}

/* The arms in force on this device: the bounds' arms need the window and the
 * sink free, the loads' G15's soft faults too */
uint32_t
hk_g15_robust_in_force(const struct agx_device *dev)
{
   uint32_t flags = hk_g15_robust();
   if (!flags || dev->params.gpu_generation < 15)
      return 0;

   if (!hk_g15_oob_free(dev))
      return flags & (HK_G15_ROB_VEC | HK_G15_ROB_UBOW);

   if (!agx_has_soft_fault((struct agx_device *)dev))
      flags &= ~(HK_G15_ROB_LOAD | HK_G15_ROB_ADDR);

   return flags;
}

/* The sink, where the stores and atomics in force go out of bounds: bound
 * read-write in the device's VM. False where it could not be. */
bool
hk_g15_robust_bind_sink(struct agx_device *dev, struct agx_bo **sink)
{
   *sink = NULL;
   if (!(hk_g15_robust_in_force(dev) & (HK_G15_ROB_STORE | HK_G15_ROB_ATOMIC)))
      return true;

   struct agx_bo *bo =
      agx_bo_create(dev, AIL_PAGESIZE, 0, 0, "G15 robust sink");
   if (!bo)
      return false;

   if (agx_bo_bind(dev, bo, (uint64_t)HK_G15_SINK_HI << 32, AIL_PAGESIZE, 0,
                   DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE)) {
      agx_bo_unreference(dev, bo);
      return false;
   }

   *sink = bo;
   return true;
}

/* What a robust access's check compares, so that the address the hardware
 * forms is the one checked:
 *
 * - an offset amul(x, S), or amul(x, S) + c for a member (hk_rob_member): x,
 *   against (B - c - end) / S + 1, the bound in elements. The check holds the
 *   unwrapped x * S + c, and agx_nir_lower_address forms the address from x
 *   (x << s with the shift, or x * S / 2^s << s), not from a wrapped product.
 * - any other offset: the 32-bit offset itself, against B - (end - 1). Its
 *   root amul is made an imul, or agx_nir_fuse_lea's relaxed rules (which
 *   assume no wrap) would form the address from x and the constant, not from
 *   the offset compared.
 */
struct hk_rob_offset {
   nir_def *offset, *x;
   uint32_t stride, c;
};

/* A member of an array element: amul(x, S) + c with S and c constant and
 * c < S, so x is the element's index and c the member's offset in it (explicit
 * IO's form for d[x].w; no algebraic rule moves a constant out of an amul).
 * Checked by x, so an index whose x * S wraps 32 bits is out, as
 * robustBufferAccess2 wants, not the wrapped offset's element.
 */
static bool
hk_rob_member(nir_scalar s, nir_scalar *x, uint32_t *stride, uint32_t *c)
{
   if (!is_op(s, nir_op_iadd))
      return false;

   for (unsigned j = 0; j < 2; ++j) {
      nir_scalar m = nir_scalar_chase_alu_src(s, j);
      nir_scalar k = nir_scalar_chase_alu_src(s, 1 - j);
      if (!nir_scalar_is_const(k) || !is_op(m, nir_op_amul))
         continue;

      nir_scalar ms[] = {nir_scalar_chase_alu_src(m, 0),
                         nir_scalar_chase_alu_src(m, 1)};
      unsigned i = nir_scalar_is_const(ms[0]) ? 1 : 0;
      if (!nir_scalar_is_const(ms[1 - i]))
         continue;

      uint32_t S = nir_scalar_as_uint(ms[1 - i]), C = nir_scalar_as_uint(k);
      if (S != 0 && C < S && C < 4096) {
         *x = ms[i];
         *stride = S;
         *c = C;
         return true;
      }
   }

   return false;
}

static nir_def *
hk_rob_unrelax(nir_builder *b, nir_scalar s)
{
   if (is_op(s, nir_op_amul)) {
      return nir_imul(b, nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 0)),
                      nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 1)));
   }

   return nir_mov_scalar(b, s);
}

static struct hk_rob_offset
hk_rob_offset(nir_builder *b, nir_def *offset)
{
   nir_scalar s = nir_scalar_resolved(offset, 0);

   if (is_op(s, nir_op_amul)) {
      nir_scalar srcs[] = {nir_scalar_chase_alu_src(s, 0),
                           nir_scalar_chase_alu_src(s, 1)};
      unsigned i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      if (nir_scalar_is_const(srcs[1 - i]) &&
          nir_scalar_as_uint(srcs[1 - i]) != 0) {
         return (struct hk_rob_offset){
            .offset = offset,
            .x = nir_mov_scalar(b, srcs[i]),
            .stride = nir_scalar_as_uint(srcs[1 - i]),
         };
      }

      nir_def *o = hk_rob_unrelax(b, s);
      return (struct hk_rob_offset){.offset = o, .x = o};
   }

   nir_scalar mx;
   uint32_t ms, mc;
   if (hk_rob_member(s, &mx, &ms, &mc)) {
      return (struct hk_rob_offset){
         .offset = offset,
         .x = nir_mov_scalar(b, mx),
         .stride = ms,
         .c = mc,
      };
   }

   if (is_op(s, nir_op_iadd)) {
      nir_scalar srcs[] = {nir_scalar_chase_alu_src(s, 0),
                           nir_scalar_chase_alu_src(s, 1)};
      if (is_op(srcs[0], nir_op_amul) || is_op(srcs[1], nir_op_amul)) {
         nir_def *o = nir_iadd(b, hk_rob_unrelax(b, srcs[0]),
                               hk_rob_unrelax(b, srcs[1]));
         return (struct hk_rob_offset){.offset = o, .x = o};
      }
   }

   return (struct hk_rob_offset){.offset = offset, .x = offset};
}

/* The elements of stride bytes whose first end bytes lie below the bound: an
 * index is in bounds while below this, none where the bound is under end.
 * Where end is the stride this is bound / stride, a shift for the usual power
 * of two, for every bound.
 */
static nir_def *
hk_rob_elements(nir_builder *b, nir_def *bound, uint32_t stride, unsigned end)
{
   assert(end > 0 && stride > 0);

   if (end == stride)
      return nir_udiv_imm(b, bound, stride);

   nir_def *lim = nir_iadd_imm(
      b, nir_udiv_imm(b, nir_iadd_imm(b, bound, -(int64_t)end), stride), 1);
   return nir_bcsel(b, nir_uge_imm(b, bound, end), lim, nir_imm_int(b, 0));
}

/* In bounds while x is below this, for the bytes up to end past the offset */
static nir_def *
hk_rob_limit(nir_builder *b, nir_def *bound, uint32_t stride, unsigned end)
{
   assert(end > 0);

   /* x * S + end <= B  <=>  x < (B - end) / S + 1; none where B < end */
   if (stride)
      return hk_rob_elements(b, bound, stride, end);

   /* o + end - 1 < B  <=>  o < B - (end - 1); none where B < end - 1 */
   unsigned k = end - 1;
   if (k == 0)
      return bound;

   return nir_bcsel(b, nir_uge_imm(b, bound, k),
                    nir_iadd_imm(b, bound, -(int64_t)k), nir_imm_int(b, 0));
}

/* The base, out of bounds the high word hi's (the window's or the sink's).
 * Both words selected, as Apple's compiler does: a select of the high word
 * alone leaves the low word to be copied next to it for the 64-bit register
 * pair, two moves (drm-shim). */
static nir_def *
hk_rob_base(nir_builder *b, nir_def *base, nir_def *valid, uint32_t hi_oob)
{
   nir_def *lo = nir_bcsel(b, valid, nir_unpack_64_2x32_split_x(b, base),
                           nir_imm_int(b, 0));
   nir_def *hi = nir_bcsel(b, valid, nir_unpack_64_2x32_split_y(b, base),
                           nir_imm_int(b, hi_oob));
   return nir_pack_64_2x32_split(b, lo, hi);
}

/* A robust load (any width, kept whole by explicit IO) from the selected base.
 * Component c is in bounds while its last byte is: robustBufferAccess2 per
 * component at robustStorageBufferAccessSizeAlignment = 4, the same bytes as
 * the per-component loads before. The base is selected on the first, the
 * others select their value; out of bounds the first reads the window's zero.
 *
 * whole (HK_G15_ROBUST=addr): the components share one check, the last
 * component's, so the base is selected on it and nothing after the read, as
 * Apple's code is. That is exact for a vector the shader loaded as one (the
 * object is out of bounds when any byte is, and reads zero whole: robustness2's
 * expectedOOB for a straddling vector, its partial vector being the other
 * allowed result) and for up to 16 bytes under robustBufferAccess (accesses
 * within 16 bytes of one out of bounds may be too). A vector the vectorizer
 * merged from separate loads keeps a check a component: each is an object of
 * its own. Apple's code checks the first word alone and reads the rest past the
 * end (554055f7's bone palette, u34 = the size in words): not robustness2.
 */
static void
lower_load_global_bounded_g15(nir_builder *b, nir_intrinsic_instr *intr,
                              bool whole)
{
   b->cursor = nir_before_instr(&intr->instr);

   unsigned n = intr->def.num_components, bit_size = intr->def.bit_size;
   unsigned sz = bit_size / 8;
   nir_def *bound = intr->src[2].ssa;
   struct hk_rob_offset o = hk_rob_offset(b, intr->src[1].ssa);

   if (whole && n > 1) {
      nir_def *valid =
         nir_ult(b, o.x, hk_rob_limit(b, bound, o.stride, o.c + n * sz));
      nir_def *base = hk_rob_base(b, intr->src[0].ssa, valid, HK_G15_OOB_HI);
      nir_def *val = nir_load_global(
         b, n, bit_size, nir_iadd(b, base, nir_u2u64(b, o.offset)),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr),
         .access = nir_intrinsic_access(intr));
      nir_def_replace(&intr->def, val);
      return;
   }

   nir_def *valid[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < n; ++c)
      valid[c] = nir_ult(b, o.x, hk_rob_limit(b, bound, o.stride,
                                                  o.c + (c + 1) * sz));

   nir_def *base = hk_rob_base(b, intr->src[0].ssa, valid[0], HK_G15_OOB_HI);
   nir_def *val = nir_load_global(
      b, n, bit_size, nir_iadd(b, base, nir_u2u64(b, o.offset)),
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr),
      .access = nir_intrinsic_access(intr));

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < n; ++c) {
      comps[c] = nir_channel(b, val, c);
      if (c)
         comps[c] = nir_bcsel(b, valid[c], comps[c],
                              nir_imm_zero(b, 1, bit_size));
   }

   nir_def_replace(&intr->def, nir_vec(b, comps, n));
}

/* An address's 32-bit offset as the sum of a value and a constant */
static nir_scalar
hk_rob_split_add(nir_scalar s, uint32_t *k)
{
   *k = 0;
   if (nir_scalar_is_const(s)) {
      *k = nir_scalar_as_uint(s);
      return (nir_scalar){NULL, 0};
   }

   if (is_op(s, nir_op_iadd)) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c)) {
            *k = nir_scalar_as_uint(c);
            nir_scalar y = nir_scalar_chase_alu_src(s, 1 - i);
            return nir_scalar_resolved(y.def, y.comp);
         }
      }
   }

   return s;
}

static bool
hk_rob_scalar_eq(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && (a.def == NULL || a.comp == b.comp);
}

/* nir_lower_explicit_io's robust store or atomic,
 *
 *    if (ult(o + size - 1, B)) { [its address's ALU] store_global or
 *       global_atomic(X + u2u64(o)) }   [an atomic: phi(result, undef)]
 *
 * taken out of its branch, out of bounds to the sink. Anything else stays.
 */
static bool
hk_rob_branchless_if(nir_builder *b, nir_if *nif, uint32_t flags)
{
   nir_block *then_b = nir_if_first_then_block(nif);
   nir_block *else_b = nir_if_first_else_block(nif);
   if (then_b != nir_if_last_then_block(nif) ||
       else_b != nir_if_last_else_block(nif) ||
       !exec_list_is_empty(&else_b->instr_list))
      return false;

   nir_intrinsic_instr *intr = NULL;
   nir_foreach_instr(instr, then_b) {
      if (instr->type == nir_instr_type_alu ||
          instr->type == nir_instr_type_load_const)
         continue;

      if (instr->type != nir_instr_type_intrinsic || intr)
         return false;

      intr = nir_instr_as_intrinsic(instr);
   }

   if (!intr)
      return false;

   unsigned addr_src, size;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_global:
      if (!(flags & HK_G15_ROB_STORE) || intr->num_components != 1)
         return false;
      addr_src = 1;
      size = nir_src_bit_size(intr->src[0]) / 8;
      break;
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      if (!(flags & HK_G15_ROB_ATOMIC))
         return false;
      addr_src = 0;
      size = intr->def.bit_size / 8;
      break;
   default:
      return false;
   }

   /* An atomic's result's phi, the block's only one; none for a store */
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_phi_instr *phi = NULL;
   nir_foreach_phi(p, after) {
      if (phi || intr->intrinsic == nir_intrinsic_store_global)
         return false;
      phi = p;
   }

   if (phi) {
      nir_foreach_phi_src(src, phi) {
         if (src->pred == then_b && src->src.ssa != &intr->def)
            return false;
         if (src->pred == else_b &&
             nir_def_instr(src->src.ssa)->type != nir_instr_type_undef)
            return false;
      }
   }

   /* The condition, ult(o + size - 1, B) */
   nir_alu_instr *cond = nir_src_as_alu(nif->condition);
   if (!cond || cond->op != nir_op_ult)
      return false;

   uint32_t k_cond, k_addr;
   nir_scalar y_cond =
      hk_rob_split_add(nir_scalar_resolved(cond->src[0].src.ssa,
                                           cond->src[0].swizzle[0]),
                       &k_cond);
   nir_scalar bound_s =
      nir_get_scalar(cond->src[1].src.ssa, cond->src[1].swizzle[0]);

   /* The address, X + u2u64(o) or X + a 64-bit constant below 2^32 */
   nir_alu_instr *add = nir_src_as_alu(intr->src[addr_src]);
   if (!add || add->op != nir_op_iadd || add->def.bit_size != 64)
      return false;

   nir_scalar base_s = {NULL, 0}, offset_s = {NULL, 0};
   bool const_offset = false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_alu_instr *z = nir_src_as_alu(add->src[i].src);
      nir_scalar s =
         nir_get_scalar(add->src[i].src.ssa, add->src[i].swizzle[0]);

      if (z && z->op == nir_op_u2u64 &&
          nir_src_bit_size(z->src[0].src) == 32) {
         offset_s = nir_get_scalar(z->src[0].src.ssa, z->src[0].swizzle[0]);
      } else if (nir_scalar_is_const(s) &&
                 nir_scalar_as_uint(s) <= UINT32_MAX) {
         offset_s = s;
         const_offset = true;
      } else {
         continue;
      }

      base_s = nir_get_scalar(add->src[1 - i].src.ssa,
                              add->src[1 - i].swizzle[0]);
      break;
   }

   if (!offset_s.def)
      return false;

   nir_scalar y_addr = const_offset
                          ? hk_rob_split_add(offset_s, &k_addr)
                          : hk_rob_split_add(nir_scalar_resolved(
                                                offset_s.def, offset_s.comp),
                                             &k_addr);

   if (!hk_rob_scalar_eq(y_cond, y_addr) ||
       k_cond != (uint32_t)(k_addr + size - 1))
      return false;

   /* Out of the branch: its ALU first, then the access with its base selected
    */
   nir_foreach_instr_safe(instr, then_b) {
      nir_instr_remove(instr);
      nir_instr_insert(nir_before_cf_node(&nif->cf_node), instr);
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = const_offset
                        ? nir_imm_int(b, nir_scalar_as_uint(offset_s))
                        : nir_mov_scalar(b, offset_s);
   struct hk_rob_offset o = hk_rob_offset(b, offset);
   nir_def *valid = nir_ult(b, o.x,
                            hk_rob_limit(b, nir_mov_scalar(b, bound_s),
                                         o.stride, o.c + size));

   /* Out of bounds the sink's first bytes: its base, x 0 (an amul's x, so the
    * address mode still shifts it in bounds) */
   nir_def *base =
      hk_rob_base(b, nir_mov_scalar(b, base_s), valid, HK_G15_SINK_HI);
   nir_def *x = nir_bcsel(b, valid, o.x, nir_imm_int(b, 0));
   nir_def *off =
      o.stride ? nir_iadd_imm(b, nir_amul_imm(b, x, o.stride), o.c) : x;
   nir_src_rewrite(&intr->src[addr_src], nir_iadd(b, base, nir_u2u64(b, off)));

   if (phi) {
      nir_def_rewrite_uses(&phi->def, &intr->def);
      nir_instr_remove(&phi->instr);
   }

   nir_cf_node_remove(&nif->cf_node);
   return true;
}

static bool
hk_rob_branchless(nir_shader *nir, uint32_t flags)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray ifs;
      util_dynarray_init(&ifs, NULL);

      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (nif)
            util_dynarray_append(&ifs, nif);
      }

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      util_dynarray_foreach(&ifs, nir_if *, nif)
         impl_progress |= hk_rob_branchless_if(&b, *nif, flags);

      util_dynarray_fini(&ifs);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}

/* The robust vectorizer's data: agx_mem_vectorize_cb's, and with
 * HK_G15_ROBUST=addr the bounded vector loads as the shader loaded them */
struct hk_rob_vec {
   bool g15;
   struct set *whole;
};

/* The vectorizer's test for robust loads: a component checked as before, so no
 * new bit size. A load merged (or about to be) is no longer one object. */
static bool
hk_rob_vectorize_cb(unsigned align_mul, unsigned align_offset,
                    unsigned bit_size, unsigned num_components,
                    int64_t hole_size, nir_intrinsic_instr *low,
                    nir_intrinsic_instr *high, void *data)
{
   struct hk_rob_vec *ctx = data;
   if (low->intrinsic == nir_intrinsic_load_global_bounded &&
       (low->def.bit_size != bit_size || high->def.bit_size != bit_size))
      return false;

   if (!agx_mem_vectorize_cb(align_mul, align_offset, bit_size,
                             num_components, hole_size, low, high, &ctx->g15))
      return false;

   if (ctx->whole) {
      _mesa_set_remove_key(ctx->whole, low);
      _mesa_set_remove_key(ctx->whole, high);
   }

   return true;
}

/* The vectorizer's test for hk_vectorize_constant_loads: load_global_constant
 * only, as agx_optimize_nir merges it */
static bool
hk_const_vectorize_cb(unsigned align_mul, unsigned align_offset,
                      unsigned bit_size, unsigned num_components,
                      int64_t hole_size, nir_intrinsic_instr *low,
                      nir_intrinsic_instr *high, void *data)
{
   if (low->intrinsic != nir_intrinsic_load_global_constant ||
       high->intrinsic != nir_intrinsic_load_global_constant)
      return false;

   return agx_mem_vectorize_cb(align_mul, align_offset, bit_size,
                               num_components, hole_size, low, high, data);
}

/* nir_opt_sink moves load_global_constant with nir_move_load_ubo, and two
 * sinks run before agx_optimize_nir's vectorizer: hk_lower_nir's and
 * agx_preprocess_nir's. The constant loads are merged before each, as that
 * vectorizer merged them where they stood: sunk one by one into the blocks of
 * their uses, they no longer merge, and the preamble loads them apart (a vec3
 * as a vec2 and a scalar). */
static void
hk_vectorize_constant_loads(nir_shader *nir, bool g15)
{
   NIR_PASS(_, nir, nir_opt_load_store_vectorize,
            &(const nir_load_store_vectorize_options){
               .modes = nir_var_mem_global,
               .callback = hk_const_vectorize_cb,
               .cb_data = &g15,
            });
}

/* HK_G15_ROBUST=addr: the robust storage loads the shader made as vectors,
 * before any merge */
static void
hk_rob_gather_whole(nir_shader *nir, struct set *whole)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_bounded &&
                intr->def.num_components > 1)
               _mesa_set_add(whole, intr);
         }
      }
   }
}

/* Those still unmerged, lowered checked whole before CSE could give an
 * identical merged load (separate objects, a check a component) their value */
static bool
hk_rob_lower_whole_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct set *whole = data;
   if (intr->intrinsic != nir_intrinsic_load_global_bounded ||
       !_mesa_set_search(whole, intr))
      return false;

   lower_load_global_bounded_g15(b, intr, true);
   return true;
}

static bool
hk_rob_lower_whole(nir_shader *nir, struct set *whole)
{
   return nir_shader_intrinsics_pass(nir, hk_rob_lower_whole_instr,
                                     nir_metadata_control_flow, whole);
}

/* agx_nir_options, with explicit IO keeping a robust SSBO vector load whole */
static nir_shader_compiler_options hk_rob_options;

static void
hk_rob_options_init(void)
{
   hk_rob_options = agx_nir_options;
   hk_rob_options.has_load_global_bounded_vectors = true;
   keep_for_g15(&hk_rob_options, true);
}

static const nir_shader_compiler_options *
hk_rob_nir_options(void)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;
   util_call_once(&once, hk_rob_options_init);
   return &hk_rob_options;
}

/* A bounded constant-offset load's check covers the 64-B granule of its last
 * byte. Where the loads of one granule of one buffer select three or more
 * words, the granule's base address is selected instead, out of bounds the
 * zero page: two selects (a 64-bit one) and shared, where each word took one.
 * The heaviest of Grim Dawn's light shaders select 40 words from three
 * granules, all in the entry program (e4cap, 2026-11-20).
 */
struct hk_ubo_granule {
   nir_def *base, *bound;
   unsigned first, words;
};

struct hk_ubo_lower {
   bool soft_fault;
   struct util_dynarray granules;

   /* HK_G15_ROBUST=load: robust SSBO loads lowered by
    * lower_load_global_bounded_g15 */
   bool g15_rob_load;

   /* HK_G15_ROBUST=addr: a robust load checked whole selects its base: a
    * storage load of up to 16 bytes under robustBufferAccess (rob_v1), and a
    * dynamically indexed uniform buffer load (rob_ubo_addr). The storage
    * vectors as the shader loaded them went before (hk_rob_lower_whole). */
   bool rob_v1, rob_ubo_addr;
};

static unsigned
hk_ubo_granule_first(nir_intrinsic_instr *intrin)
{
   nir_scalar offs = nir_scalar_resolved(intrin->src[1].ssa, 0);
   if (!nir_scalar_is_const(offs))
      return 0;

   /* An offset whose last byte wraps (a constant negative index) is left to
    * the per-load path */
   uint64_t last = nir_scalar_as_uint(offs) +
                   (intrin->def.bit_size / 8) * intrin->num_components - 1;
   if (last > UINT32_MAX)
      return 0;

   return (unsigned)last & ~63u;
}

static struct hk_ubo_granule *
hk_ubo_granule_get(struct hk_ubo_lower *ctx, nir_intrinsic_instr *intrin,
                   bool add)
{
   unsigned first = hk_ubo_granule_first(intrin);
   if (!first)
      return NULL;

   nir_def *base = intrin->src[0].ssa, *bound = intrin->src[2].ssa;
   util_dynarray_foreach(&ctx->granules, struct hk_ubo_granule, g) {
      if (g->base == base && g->bound == bound && g->first == first)
         return g;
   }

   if (!add)
      return NULL;

   struct hk_ubo_granule g = {base, bound, first, 0};
   util_dynarray_append(&ctx->granules, g);
   return util_dynarray_top_ptr(&ctx->granules, struct hk_ubo_granule);
}

/* nir_lower_explicit_io keeps UBO vector loads whole
 * (has_load_global_constant_bounded_vectors), and one check covers a vector
 * only within one 64-B granule: the check is on the granule of its last byte.
 * A vector that may straddle one, and with exact bounds (no soft faults) any
 * vector, is split into the per-component loads explicit IO made before. A
 * scalar that straddles is out of bounds as a whole, as robustness2 allows.
 */
static bool
hk_ubo_load_in_one_granule(nir_intrinsic_instr *intrin)
{
   unsigned size = (intrin->def.bit_size / 8) * intrin->num_components;
   unsigned m = MIN2(nir_intrinsic_align_mul(intrin), HK_MIN_UBO_ALIGNMENT);
   return (nir_intrinsic_align_offset(intrin) % m) + size <= m;
}

static bool
split_ubo_vector(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const bool *soft_fault = data;
   if (intrin->intrinsic != nir_intrinsic_load_global_constant_bounded ||
       intrin->num_components == 1 ||
       (*soft_fault && hk_ubo_load_in_one_granule(intrin)))
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   unsigned bit_size = intrin->def.bit_size;
   unsigned align_mul = nir_intrinsic_align_mul(intrin);
   unsigned align_offset = nir_intrinsic_align_offset(intrin);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < intrin->num_components; ++c) {
      unsigned off = c * (bit_size / 8);
      comps[c] = nir_load_global_constant_bounded(
         b, 1, bit_size, intrin->src[0].ssa,
         nir_iadd_imm(b, intrin->src[1].ssa, off), intrin->src[2].ssa,
         .access = nir_intrinsic_access(intrin), .align_mul = align_mul,
         .align_offset = (align_offset + off) % align_mul);
   }

   nir_def_replace(&intrin->def, nir_vec(b, comps, intrin->num_components));
   return true;
}

static void
hk_ubo_count_granules(nir_shader *nir, struct hk_ubo_lower *ctx)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_global_constant_bounded)
               continue;

            struct hk_ubo_granule *g = hk_ubo_granule_get(ctx, intrin, true);
            if (g) {
               g->words += intrin->num_components *
                           DIV_ROUND_UP(intrin->def.bit_size, 32);
            }
         }
      }
   }
}

/* A dynamically indexed uniform buffer load's check: in bounds while x < lim,
 * or x <= lim with le */
struct hk_ubo_check {
   nir_def *x, *lim;
   bool le;
};

static struct hk_ubo_check
hk_ubo_dyn_check(nir_builder *b, nir_def *offset, nir_def *bound,
                 unsigned load_size)
{
   /* Against the range rounded up to the 64-B granule, as the constant
    * case's check: robustness2 rounds it so for its bounds checks
    * (robustUniformBufferAccessSizeAlignment), and a vector the
    * vectorizer merged then reads what its components did. Once a
    * buffer after CSE; a range that would wrap stays as it is.
    */
   nir_def *rounded =
      nir_iand_imm(b, nir_iadd_imm(b, bound, HK_MIN_UBO_ALIGNMENT - 1),
                   ~(HK_MIN_UBO_ALIGNMENT - 1));
   rounded = nir_umax(b, rounded, bound);

   /* An element of an array, amul(x, stride) as check_in_bounds',
    * checks its index: x * stride + load_size <= R, amul not wrapping,
    * is x < (R - load_size) / stride + 1, and no x where R < load_size.
    * The limit is uniform and x the load's own, so the end offset's
    * arithmetic a load goes (Direct3D 9 rows i, i + 1, i + 2).
    */
   nir_scalar offs = nir_scalar_resolved(offset, 0);
   nir_scalar srcs[2], mx;
   unsigned i = 0;
   uint32_t stride = 0, c = 0;
   if (is_op(offs, nir_op_amul)) {
      srcs[0] = nir_scalar_chase_alu_src(offs, 0);
      srcs[1] = nir_scalar_chase_alu_src(offs, 1);
      i = nir_scalar_is_const(srcs[0]) ? 1 : 0;
      if (nir_scalar_is_const(srcs[1 - i])) {
         stride = nir_scalar_as_uint(srcs[1 - i]);
         mx = srcs[i];
      }
   } else if (!hk_rob_member(offs, &mx, &stride, &c)) {
      stride = 0;
   }

   /* A member's c is part of the bytes it needs (hk_rob_member) */
   if (stride != 0) {
      unsigned end = c + load_size;
      nir_def *x = nir_mov_scalar(b, mx);
      return (struct hk_ubo_check){
         .x = x, .lim = hk_rob_elements(b, rounded, stride, end)};
   }

   /* Bounds checks are `offset > bound ? 0 : val`: offset + load_size <= R */
   return (struct hk_ubo_check){
      .x = nir_iadd_imm(b, offset, load_size),
      .lim = rounded,
      .le = true,
   };
}

static bool
lower_load_global_constant_offset_instr(nir_builder *b,
                                        nir_intrinsic_instr *intrin, void *data)
{
   struct hk_ubo_lower *ctx = data;
   bool *has_soft_fault = &ctx->soft_fault;

   if (intrin->intrinsic == nir_intrinsic_load_global_bounded &&
       ctx->g15_rob_load) {
      unsigned bytes = intrin->def.num_components * intrin->def.bit_size / 8;
      lower_load_global_bounded_g15(b, intrin, ctx->rob_v1 && bytes <= 16);
      return true;
   }

   if (intrin->intrinsic == nir_intrinsic_load_global_bounded ||
       (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded &&
        !(*has_soft_fault))) {

      lower_load_global_bounded(b, intrin);
      return true;
   }

   if (intrin->intrinsic != nir_intrinsic_load_global_constant_offset &&
       intrin->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *base_addr = intrin->src[0].ssa;
   nir_def *offset = intrin->src[1].ssa;
   nir_def *bound = NULL;

   unsigned bit_size = intrin->def.bit_size;
   assert(bit_size >= 8 && bit_size % 8 == 0);
   unsigned byte_size = bit_size / 8;
   unsigned load_size = byte_size * intrin->num_components;

   if (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      bound = intrin->src[2].ssa;
   }

   unsigned align_mul = nir_intrinsic_align_mul(intrin);
   unsigned align_offset = nir_intrinsic_align_offset(intrin);

   /* The granule's base selected, its words loaded as they are */
   struct hk_ubo_granule *g =
      bound ? hk_ubo_granule_get(ctx, intrin, false) : NULL;
   bool select_base =
      g && g->words >= 3 && g->first <= AGX_ZERO_PAGE_SIZE - 64;

   if (select_base) {
      assert(align_mul == 64);
      nir_def *valid = nir_uge(b, bound, nir_imm_int(b, g->first + 1));
      base_addr = nir_bcsel(b, valid, base_addr,
                            nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   }

   /* HK_G15_ROBUST=addr: a dynamically indexed load's check (the select after
    * the read below) selects its base's words to the window instead, where a
    * soft fault reads zeros, as Apple's code bounds its reads: the vector is
    * checked whole either way, so nothing changes but where the check is */
   bool addr = ctx->rob_ubo_addr && bound && !select_base &&
               !nir_scalar_is_const(nir_scalar_resolved(offset, 0));
   if (addr) {
      struct hk_ubo_check k = hk_ubo_dyn_check(b, offset, bound, load_size);
      nir_def *valid = k.le ? nir_uge(b, k.lim, k.x) : nir_ult(b, k.x, k.lim);
      base_addr = hk_rob_base(b, base_addr, valid, HK_G15_OOB_HI);
   }

   nir_def *val = nir_load_global_constant(
      b, intrin->def.num_components, intrin->def.bit_size,
      nir_iadd(b, base_addr, nir_u2u64(b, offset)), .align_mul = align_mul,
      .align_offset = align_offset, .access = nir_intrinsic_access(intrin));

   if (intrin->intrinsic == nir_intrinsic_load_global_constant_bounded &&
       !select_base && !addr) {
      nir_scalar offs = nir_scalar_resolved(offset, 0);
      if (nir_scalar_is_const(offs)) {
         /* The last byte loaded */
         unsigned last = nir_scalar_as_uint(offs) + load_size - 1;

         /* Simplify the bounds check. Uniform buffers are bounds checked at
          * K = 64B granularity (robustUniformBufferAccessSizeAlignment), so a
          * load may return data while last < round_up(bound, K). Then
          *
          * last < round_up(bound, K) <==> round_down(last, K) < bound. Proof:
          *
          *      Let a, c be integers s.t. round_down(last, K) = Ka and
          *      round_up(bound, K) = Kc, so Ka <= last < K(a + 1).
          *
          *      last < Kc <==> a < c, since Kc is a multiple of K.
          *      a < c = ceil(bound / K) <==> Ka < bound.
          *
          * The end of the load, last + 1, does not work in place of last: a
          * load of bytes [64, 72) would pass with bound = 64.
          */
         assert(align_mul == 64);
         unsigned first = last & ~(align_mul - 1);

         /* Bounds checks are `offset > bound ? 0 : val`, so the check is
          * first + 1 <= bound. With first = 0 it holds for any descriptor but
          * a null one, whose zero page reads 0, so it is useless.
          */
         if (first) {
            val = bounds_check(b, val, nir_imm_int(b, first + 1), bound);
         }
      } else {
         struct hk_ubo_check k = hk_ubo_dyn_check(b, offset, bound, load_size);
         if (k.le) {
            val = bounds_check(b, val, k.x, k.lim);
         } else {
            val = nir_bcsel(b, nir_ult(b, k.x, k.lim), val,
                            nir_imm_zero(b, val->num_components, bit_size));
         }
      }
   }

   nir_def_replace(&intrin->def, val);
   return true;
}


static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct vk_shader_compile_info *state = _state;

   /* A descriptor heap's embedded sampler, by its number */
   if (set == VK_NIR_YCBCR_SET_IMMUTABLE_SAMPLERS) {
      assert(binding < state->embedded_sampler_count);
      const struct vk_sampler_state *sampler =
         &state->embedded_samplers[binding];

      return sampler->has_ycbcr_conversion ? &sampler->ycbcr_conversion : NULL;
   }

   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct hk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   /* The layout's copy: the samplers may be destroyed by now */
   if (bind_layout->ycbcr == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct vk_ycbcr_conversion_state *ycbcr =
      &bind_layout->ycbcr[array_index];

   return ycbcr->format != VK_FORMAT_UNDEFINED ? ycbcr : NULL;
}

static unsigned
glsl_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * This is the world's worst multiview implementation. We simply duplicate each
 * draw on the CPU side, changing a uniform in between, and then plumb the view
 * index into the layer ID here. Whatever, it works.
 *
 * The "proper" implementation on AGX would use vertex amplification, but a
 * MacBook is not a VR headset.
 */
static void
hk_lower_multiview(nir_shader *nir)
{
   /* If there's an existing layer ID write, ignore it. This avoids validation
    * splat with vk_meta.
    */
   nir_variable *existing = nir_find_variable_with_location(
      nir, nir_var_shader_out, VARYING_SLOT_LAYER);

   if (existing) {
      existing->data.mode = nir_var_shader_temp;
      existing->data.location = 0;
      nir_fixup_deref_modes(nir);
   }

   /* Now write the view index as the layer */
   nir_builder b =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));

   nir_variable *layer =
      nir_variable_create(nir, nir_var_shader_out, glsl_uint_type(), NULL);

   layer->data.location = VARYING_SLOT_LAYER;

   nir_store_var(&b, layer, nir_load_view_index(&b), nir_component_mask(1));
   b.shader->info.outputs_written |= VARYING_BIT_LAYER;
}

static nir_def *
query_custom_border(nir_builder *b, nir_tex_instr *tex)
{
   return nir_build_texture_query(b, tex, nir_texop_custom_border_color_agx, 4,
                                  tex->dest_type, false, false);
}

static nir_def *
has_custom_border(nir_builder *b, nir_tex_instr *tex)
{
   return nir_build_texture_query(b, tex, nir_texop_has_custom_border_color_agx,
                                  1, nir_type_bool1, false, false);
}

static bool
lower(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (!nir_tex_instr_need_sampler(tex) || nir_tex_instr_is_query(tex))
      return false;

   /* XXX: this is a really weird edge case, is this even well-defined? */
   if (tex->is_shadow)
      return false;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *has_custom = has_custom_border(b, tex);

   nir_instr *orig = nir_instr_clone(b->shader, &tex->instr);
   nir_builder_instr_insert(b, orig);
   nir_def *clamp_to_1 = &nir_instr_as_tex(orig)->def;

   nir_push_if(b, has_custom);
   nir_def *replaced = NULL;
   {
      /* Sample again, this time with clamp-to-0 instead of clamp-to-1 */
      nir_instr *clone_instr = nir_instr_clone(b->shader, &tex->instr);
      nir_builder_instr_insert(b, clone_instr);

      nir_tex_instr *tex_0 = nir_instr_as_tex(clone_instr);
      nir_def *clamp_to_0 = &tex_0->def;

      tex_0->backend_flags |= AGX_TEXTURE_FLAG_CLAMP_TO_0;

      /* Grab the border colour */
      nir_def *border = query_custom_border(b, tex_0);

      if (tex->op == nir_texop_tg4) {
         border = nir_replicate(b, nir_channel(b, border, tex->component), 4);
      }

      /* Combine together with the border */
      if (nir_alu_type_get_base_type(tex->dest_type) == nir_type_float &&
          tex->op != nir_texop_tg4) {

         /* For floats, lerp together:
          *
          * For border texels:  (1 * border) + (0 * border      ) = border
          * For regular texels: (x * border) + (x * (1 - border)) = x.
          *
          * Linear filtering is linear (duh), so lerping is compatible.
          */
         replaced = nir_flrp(b, clamp_to_0, clamp_to_1, border);
         b->shader->info.flrp_lowered = false;
      } else {
         /* For integers, just select componentwise since there is no linear
          * filtering. Gathers also use this path since they are unfiltered in
          * each component.
          */
         replaced = nir_bcsel(b, nir_ieq(b, clamp_to_0, clamp_to_1), clamp_to_0,
                              border);
      }
   }
   nir_pop_if(b, NULL);

   /* Put it together with a phi */
   nir_def *phi = nir_if_phi(b, replaced, clamp_to_1);
   nir_def_replace(&tex->def, phi);
   return true;
}

static bool
agx_nir_lower_custom_border(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, lower, nir_metadata_none, NULL);
}

static nir_def *
query_min_lod(nir_builder *b, nir_tex_instr *tex, bool int_coords)
{
   nir_alu_type T = int_coords ? nir_type_uint16 : nir_type_float16;
   return nir_build_texture_query(b, tex, nir_texop_image_min_lod_agx, 1, T,
                                  false, false);
}

void
hk_nir_gather_min_lod(nir_builder *b, nir_tex_instr *tex, nir_def *min_lod)
{
   b->cursor = nir_after_instr(&tex->instr);

   /* The Vulkan spec section "Texel Gathering" says:
    *
    *    If levelbase < minLodIntegerimageView, then any values fetched are
    *    zero if the robustImageAccess2 feature is enabled.
    *
    * We currently always enable robustImageAccess2, so implement that
    * semantic here.
    */
   nir_def *old = &tex->def;
   nir_def *oob = nir_ine_imm(b, min_lod, 0);
   nir_def *zero = nir_imm_zero(b, old->num_components, old->bit_size);
   nir_def *new_ = nir_bcsel(b, oob, zero, old);
   nir_def_rewrite_uses_after(old, new_);
}

static bool
lower_min_lod(nir_builder *b, nir_tex_instr *tex, void *data)
{
   bool g15 = *(bool *)data;

   if (nir_tex_instr_is_query(tex))
      return false;

   /* Buffer textures don't have levels-of-detail */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return false;

   if (tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)
      return false;

   bool int_coords = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms ||
                     tex->op == nir_texop_tg4;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *min_lod = query_min_lod(b, tex, int_coords);
   nir_def *other_min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);

   /* G15 has no minimum-LOD form for a cube read: a fragment shader's
    * implicit-LOD cube sample with a minimum takes an explicit LOD from its
    * derivatives (cube_min_lod_to_txd), about 50 instructions and no
    * anisotropy. A view's minimum is 0 unless Direct3D clamps the resource,
    * so through a uniform descriptor the sample branches on it, uniformly,
    * and samples as it is where it is 0. Both copies are marked NO_CLAMP, as
    * the cube lowering marks every cube, so this pass leaves them. */
   if (g15 && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !other_min_lod &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
       !tex->texture_non_uniform &&
       nir_shader_supports_implicit_lod(b->shader)) {

      nir_push_if(b, nir_fneu_imm(b, min_lod, 0.0));
      nir_tex_instr *clamped =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      clamped->backend_flags |= AGX_TEXTURE_FLAG_NO_CLAMP;
      nir_builder_instr_insert(b, &clamped->instr);
      nir_tex_instr_add_src(clamped, nir_tex_src_min_lod, min_lod);
      nir_push_else(b, NULL);
      nir_tex_instr *plain =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      plain->backend_flags |= AGX_TEXTURE_FLAG_NO_CLAMP;
      nir_builder_instr_insert(b, &plain->instr);
      nir_pop_if(b, NULL);

      nir_def_replace(&tex->def, nir_if_phi(b, &clamped->def, &plain->def));
      return true;
   }

   if (tex->op == nir_texop_tg4) {
      const uint32_t arms = AGX_G15_MINLOD_ENTRY | AGX_G15_MINLOD_GATHER;

      /* G15: the descriptor's fetch entry may hold the zeros, which the
       * descriptors' lowering knows. Not under a compare (the entry's constants
       * replace what is compared, inferred) nor with a residency.
       */
      if (g15 && (agx_g15_minlod() & arms) == arms && !tex->is_shadow &&
          !tex->is_sparse && tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
         nir_tex_instr_add_src(tex, nir_tex_src_min_lod, min_lod);
      else
         hk_nir_gather_min_lod(b, tex, min_lod);
   } else if (tex->op == nir_texop_txl) {
      assert(other_min_lod == NULL && "txl doesn't have an API min lod");

      nir_def *lod = nir_steal_tex_src(tex, nir_tex_src_lod);
      if (lod) {
         min_lod = nir_fmax(b, nir_f2fN(b, lod, min_lod->bit_size), min_lod);
      }

      nir_tex_instr_add_src(tex, nir_tex_src_lod, min_lod);
   } else {
      if (other_min_lod) {
         assert(!int_coords && "no API min lod");
         min_lod = nir_fmax(b, min_lod, nir_f2f16(b, other_min_lod));
      }

      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, min_lod);
   }

   return true;
}

static bool
agx_nir_lower_image_view_min_lod(nir_shader *nir, bool g15)
{
   return nir_shader_tex_pass(nir, lower_min_lod, nir_metadata_none, &g15);
}

/*
 * In Vulkan, the VIEWPORT should read 0 in the fragment shader if it is not
 * written by the vertex shader, but in our implementation, the varying would
 * otherwise be undefined. This small pass predicates VIEWPORT reads based on
 * whether the hardware vertex shader writes the VIEWPORT (nonzero UVS index).
 */
static bool
lower_viewport_fs(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_VIEWPORT)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *orig = &intr->def;

   nir_def *uvs = nir_load_uvs_index_agx(b, .io_semantics = sem);
   nir_def *def = nir_bcsel(b, nir_ine_imm(b, uvs, 0), orig, nir_imm_int(b, 0));

   nir_def_rewrite_uses_after(orig, def);
   return true;
}

/*
 * 16-bit inputs and outputs (storageInputOutput16) are carried as 32-bit ones,
 * in every stage and on both sides of an interface: a value converts there and
 * back exactly, and interpolation, blending and the vertex formats keep their
 * 32-bit paths. A shader without them is not changed.
 */
static bool
widen_16bit_io(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_input_vertex:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output: {
      if (intr->def.bit_size != 16)
         return false;

      nir_alu_type base =
         nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));

      b->cursor = nir_after_instr(&intr->instr);
      intr->def.bit_size = 32;
      nir_intrinsic_set_dest_type(intr, base | 32);
      nir_def_rewrite_uses_after(
         &intr->def, nir_convert_to_bit_size(b, &intr->def, base, 16));
      return true;
   }

   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output: {
      nir_def *value = intr->src[0].ssa;
      if (value->bit_size != 16)
         return false;

      nir_alu_type base =
         nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));

      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0],
                      nir_convert_to_bit_size(b, value, base, 32));
      nir_intrinsic_set_src_type(intr, base | 32);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

static bool
should_lower_robust(const nir_intrinsic_instr *intr, const void *_)
{
   /* The hardware is robust, but our software image atomics are not. Unlike the
    * GL driver, we don't use the common buffer image lowering, using the
    * agx_nir_lower_texture lowering for robustImageAccess2 semantics.
    */
   return intr->intrinsic == nir_intrinsic_image_deref_atomic ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap ||
          intr->intrinsic == nir_intrinsic_image_heap_atomic ||
          intr->intrinsic == nir_intrinsic_image_heap_atomic_swap;
}

/*
 * G15 reads every level of a texture as level 0, fetched or sampled, when the
 * texture instruction and the descriptor disagree on being an array
 * (vkdimprobe), and Direct3D reads a plain view through an array declaration
 * and the reverse. So for Direct3D 12 (driconf hk_sampled_views_as_arrays) a
 * sampled 1D or 2D view is an array of one on G15 (pack_texture_g15), and a
 * plain read of one becomes an array read of layer 0, as a cube is a cube
 * array of one.
 */
static bool
lower_2d_as_array(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->is_array || (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
                         tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
                         tex->sampler_dim != GLSL_SAMPLER_DIM_MS))
      return false;

   switch (tex->op) {
   case nir_texop_lod:
      /* An array's LOD query takes no layer */
      tex->is_array = true;
      return true;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
      break;

   default:
      return false;
   }

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   bool integer = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms;
   nir_def *zero = integer ? nir_imm_intN_t(b, 0, coord->bit_size)
                           : nir_imm_floatN_t(b, 0.0, coord->bit_size);
   nir_def *comps[4];

   for (unsigned i = 0; i < coord->num_components; ++i)
      comps[i] = nir_channel(b, coord, i);

   comps[coord->num_components] = zero;
   nir_tex_instr_add_src(tex, nir_tex_src_coord,
                         nir_vec(b, comps, coord->num_components + 1));
   tex->coord_components++;
   tex->is_array = true;
   tex->backend_flags |= AGX_TEXTURE_FLAG_LAYER_ZERO;
   return true;
}

/*
 * A store too: an array's layer is in the coordinate register where a plain
 * store has its data's second component (a3_imgw_slot), so G15 takes the one
 * for the other and drops the store, or puts it into another layer. Direct3D 12
 * lets a shader write an array view of one layer as a plain texture (Godot's
 * sky does) and the reverse: every plain view is stored to as an array of one
 * (pack_pbe_g15). A multisampled store goes by the texel's address.
 */
static bool
lower_2d_store_as_array(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_bindless_image_store ||
       nir_intrinsic_image_array(intr))
      return false;

   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *coord = intr->src[1].ssa;
   nir_src_rewrite(
      &intr->src[1],
      nir_vector_insert_imm(b, coord, nir_imm_intN_t(b, 0, coord->bit_size),
                            glsl_get_sampler_dim_coordinate_components(dim)));
   nir_intrinsic_set_image_array(intr, true);
   return true;
}

/* What sums of differences of bytes read of threadgroup memory is kept there
 * split, while the variables still say what reads it. The sums are made floats
 * here for that, rather than by the compiler. A core keeps its 1,024 threads. */
static void
hk_split_shared_bytes(struct hk_device *dev, nir_shader *nir)
{
   const uint32_t want = AGX_G15_UNPACK_SAD | AGX_G15_UNPACK_SADTG;
   const unsigned threads = nir->info.workgroup_size[0] *
                            nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];

   bool shared = false, sums = false, split = false;

   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
      shared = true;

   if (!shared || nir->info.workgroup_size_variable ||
       (agx_g15_unpack() & want) != want)
      return;

   NIR_PASS(sums, nir, agx_nir_lower_sad);
   if (!sums)
      return;

   perf_debug_dev(&dev->dev, "Differences of bytes in floats: a %s shader",
                  _mesa_shader_stage_to_string(nir->info.stage));

   unsigned most = HK_G15_SHARED_A_CORE / 1024 * align(threads, 32);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(split, nir, agx_nir_split_shared_bytes,
            MIN2(most, HK_MAX_SHARED_SIZE));
   if (split) {
      NIR_PASS(_, nir, nir_opt_dce);
      perf_debug_dev(&dev->dev,
                     "Bytes kept apart in threadgroup memory: a %s shader",
                     _mesa_shader_stage_to_string(nir->info.stage));
   }
}

/* info: what binds the shader's resources (sets or descriptor heaps) and its
 * robustness */
static void
hk_lower_nir(struct hk_device *dev, nir_shader *nir,
             const struct vk_shader_compile_info *info, bool is_multiview,
             enum hk_feature_key features)
{
   const struct vk_pipeline_robustness_state *rs = info->robustness;
   const bool heap = hk_uses_heaps(info);

   if (HK_PERF(dev, NOROBUST)) {
      rs = &vk_robustness_disabled;
   }

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      bool reads_input_attachments = false;
      NIR_PASS(reads_input_attachments, nir, nir_lower_input_attachments,
               &(nir_input_attachment_options){
                  .use_view_id_for_layer = is_multiview,
               });
      nir->info.fs.reads_input_attachments = reads_input_attachments;

      NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
               NULL);
      NIR_PASS(_, nir, nir_lower_wpos_center);
   }

   /* XXX: should be last geometry stage, how do I get to that? */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      if (is_multiview)
         hk_lower_multiview(nir);
   }

   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      NIR_PASS(_, nir, nir_lower_patch_vertices,
               nir->info.tess.tcs_vertices_out, NULL);
   }

   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion, info);

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   // NIR_PASS(_, nir, nir_opt_large_constants, NULL, 32);

   /* Turn cache flushes into image coherency bits while we still have derefs */
   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_lower_robust_access, should_lower_robust, NULL);

   /* We must do early lowering before hk_nir_lower_descriptors, since this will
    * create lod_bias instructions.
    */
   NIR_PASS(_, nir, agx_nir_lower_texture_early, true /* support_lod_bias */);

   struct hk_instance *instance = hk_physical_device_instance(
      (struct hk_physical_device *)dev->vk.physical);

   /* Before G15's cube lowering: that marks a cube's read
    * AGX_TEXTURE_FLAG_NO_CLAMP (its layer word holds the face), which
    * lower_min_lod skips, and takes a cube's minimum LOD only as a source it
    * already has (cube_min_lod_to_txd) */
   if (instance->drirc.misc.image_view_min_lod) {
      NIR_PASS(_, nir, agx_nir_lower_image_view_min_lod,
               dev->dev.params.gpu_generation >= 15);
   }

   /* G15 samples a cube in cube array mode (pack_texture_g15), seamless */
   if (dev->dev.params.gpu_generation >= 15)
      NIR_PASS(_, nir, agx_nir_lower_cube_g15);

   /* ... and with Direct3D 12 a plain 1D or 2D view as an array of one */
   if (hk_device_physical(dev)->sampled_views_as_arrays) {
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_2d_as_array,
               nir_metadata_control_flow, NULL);
   }

   /* G15 takes custom borders from the descriptor (hk_descriptor_set.h) */
   if ((features & HK_FEAT_CUSTOM_BORDER) && !HK_PERF(dev, NOBORDER) &&
       dev->dev.params.gpu_generation < 15) {
      NIR_PASS(_, nir, agx_nir_lower_custom_border);
   }

   /* HK_G15_ROBUST's arms in force here */
   const uint32_t rob = hk_g15_robust_in_force(&dev->dev);
   const bool robust_ssbo = rs->storage_buffers !=
                            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
   bool g15 = dev->dev.params.gpu_generation >= 15;

   /* Then no set is left, but the system values and the push data are */
   if (heap) {
      NIR_PASS(_, nir, hk_nir_lower_descriptor_heap, info,
               instance->drirc.misc.d3d_nearest_mip);
   }

   NIR_PASS(_, nir, hk_nir_lower_descriptors, rs,
            heap ? 0 : info->set_layout_count, info->set_layouts,
            dev->dev.params.gpu_generation >= 15,
            instance->drirc.misc.d3d_nearest_mip,
            (features & HK_FEAT_BORDER_WITHOUT_FORMAT) ||
               instance->drirc.misc.disable_aniso_single_level,
            rob & HK_G15_ROB_VEC,
            rob & HK_G15_ROB_UBOW, !HK_PERF(dev, VARCLAMP));

   /* The stores' handles are there now */
   if (hk_device_physical(dev)->sampled_views_as_arrays) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_2d_store_as_array,
               nir_metadata_control_flow, NULL);
   }

   if (g15 && (agx_g15_cf() & AGX_G15_CF_LODFOLD))
      NIR_PASS(_, nir, hk_nir_fold_lod_g15);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);

   /* HK_G15_ROBUST=vec without robustness: the accesses merged on their derefs,
    * where the offsets are the deref chain's; after explicit IO each address
    * adds a 32-bit offset zero-extended, whose parts the vectorizer cannot see
    * (Cyberpunk 2077's light record: 30 dword loads, cp77-isa) */
   if ((rob & HK_G15_ROB_VEC) && !robust_ssbo) {
      NIR_PASS(_, nir, nir_opt_load_store_vectorize,
               &(const nir_load_store_vectorize_options){
                  .modes = nir_var_mem_ssbo,
                  .callback = agx_mem_vectorize_cb,
                  .cb_data = &g15,
               });
   }

   /* HK_G15_ROBUST=load: explicit IO keeps a robust load's vector whole, its
    * components checked by lower_load_global_bounded_g15 */
   const nir_shader_compiler_options *nir_options = nir->options;
   if ((rob & HK_G15_ROB_LOAD) && robust_ssbo)
      nir->options = hk_rob_nir_options();

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            hk_buffer_addr_format(rs->storage_buffers));
   nir->options = nir_options;

   /* One load a vector before the bounds go in: Direct3D 9 shaders through
    * DXVK read a constant a component at a time, and each component's load
    * took its own address, base and bounds check (Grim Dawn's skinned vertex
    * shader: 48 loads for 12 rows, e4cap 2026-11-20).
    */
   bool robust_ubo = rs->uniform_buffers !=
                     VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;

   /* Robust, only where the bounds are checked on the rounded range (the
    * soft-fault path below): with check_in_bounds's exact range
    * split_ubo_vector splits every vector again */
   if (!robust_ubo || agx_has_soft_fault(&dev->dev)) {
      NIR_PASS(_, nir, nir_opt_load_store_vectorize,
               &(const nir_load_store_vectorize_options){
                  .modes = nir_var_mem_ubo,
                  .callback = agx_mem_vectorize_cb,
                  .cb_data = &g15,
                  .robust_modes = robust_ubo ? nir_var_mem_ubo : 0,
               });
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            hk_buffer_addr_format(rs->uniform_buffers));

   /* Before inserting bounds checks, we want to do a fair bit of optimization.
    * lower_load_global_constant_offset_instr has special optimizations for
    * constant offsets, so we want as many offsets to be constant as possible.
    */
   struct set *skip = _mesa_pointer_set_create(NULL);
   bool progress;
   do {
      progress = false;
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
   } while (progress);
   _mesa_set_destroy(skip, NULL);

   /* HK_G15_ROBUST=store,atomic: robust stores and atomics out of their
    * branches; =vec,load: robust loads merged (the vectorizer's check for
    * robustness keeps apart what a wrapped 32-bit offset could split) */
   if (robust_ssbo && (rob & (HK_G15_ROB_STORE | HK_G15_ROB_ATOMIC)))
      NIR_PASS(_, nir, hk_rob_branchless, rob);

   /* HK_G15_ROBUST=addr: the vectors as the shader loaded them, followed
    * through the merges */
   const bool rob_addr = (rob & HK_G15_ROB_ADDR) && (rob & HK_G15_ROB_LOAD);
   struct hk_rob_vec rob_vec = {.g15 = g15};
   if (robust_ssbo && rob_addr)
      rob_vec.whole = _mesa_pointer_set_create(NULL);

   if (robust_ssbo && (rob & HK_G15_ROB_VEC) && (rob & HK_G15_ROB_LOAD)) {
      NIR_PASS(_, nir, nir_opt_cse);
      if (rob_vec.whole)
         hk_rob_gather_whole(nir, rob_vec.whole);

      NIR_PASS(_, nir, nir_opt_load_store_vectorize,
               &(const nir_load_store_vectorize_options){
                  .modes = nir_var_mem_global,
                  .callback = hk_rob_vectorize_cb,
                  .cb_data = &rob_vec,
                  .robust_modes = nir_var_mem_global,
                  .robust_amul = rob & HK_G15_ROB_AMUL,
               });
   } else if (rob_vec.whole) {
      hk_rob_gather_whole(nir, rob_vec.whole);
   }

   hk_vectorize_constant_loads(nir, g15);

   nir_move_options opts = nir_move_load_ssbo | nir_move_load_ubo;
   NIR_PASS(progress, nir, nir_opt_sink, opts);
   NIR_PASS(progress, nir, nir_opt_move, opts);

   if (rob_vec.whole) {
      NIR_PASS(_, nir, hk_rob_lower_whole, rob_vec.whole);
      _mesa_set_destroy(rob_vec.whole, NULL);
   }

   struct hk_ubo_lower ubo = {
      .soft_fault = agx_has_soft_fault(&dev->dev),
      .g15_rob_load = robust_ssbo && (rob & HK_G15_ROB_LOAD),
      .rob_v1 = robust_ssbo && rob_addr &&
                rs->storage_buffers ==
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .rob_ubo_addr = robust_ubo && (rob & HK_G15_ROB_ADDR),
   };
   util_dynarray_init(&ubo.granules, NULL);
   bool split = false;
   NIR_PASS(split, nir, nir_shader_intrinsics_pass, split_ubo_vector,
            nir_metadata_control_flow, &ubo.soft_fault);
   if (split)
      NIR_PASS(_, nir, nir_opt_constant_folding);

   if (ubo.soft_fault) {
      /* nir_lower_explicit_io gives each load its own base and bound: one
       * buffer's loads share them only after CSE, which the granules key on */
      NIR_PASS(_, nir, nir_opt_cse);
      hk_ubo_count_granules(nir, &ubo);
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            lower_load_global_constant_offset_instr, nir_metadata_none, &ubo);
   util_dynarray_fini(&ubo.granules);

   assert(nir->info.shared_size == 0);
   if (g15 && nir->info.stage == MESA_SHADER_COMPUTE)
      hk_split_shared_bytes(dev, nir);

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   if (dev->dev.params.gpu_generation >= 15)
      NIR_PASS(_, nir, hk_nir_lower_shared_atomic64);

   /* The payload lives in global memory (poly_nir_lower_mesh.c) */
   if (mesa_shader_stage_is_mesh(nir->info.stage)) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_task_payload, shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
               nir_address_format_32bit_offset);
   }

   if (nir->info.stage == MESA_SHADER_TASK) {
      NIR_PASS(_, nir, nir_lower_task_shader,
               (nir_lower_task_shader_options){0});
   }

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* Align everything up to 16B so we can write whole vec4s. */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   /* TODO: we can do indirect VS output */
   nir_variable_mode lower_indirect_modes = 0;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      lower_indirect_modes |= nir_var_shader_out;

      /* G15's iter takes its coefficient register as an immediate only */
      if (dev->dev.params.gpu_generation >= 15)
         lower_indirect_modes |= nir_var_shader_in;
   } else if (nir->info.stage == MESA_SHADER_VERTEX)
      lower_indirect_modes |= nir_var_shader_in | nir_var_shader_out;

   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            lower_indirect_modes, UINT32_MAX);

   /* Mesh outputs stay indirect: a vector component must not read as a slot */
   if (nir->info.stage == MESA_SHADER_MESH) {
      NIR_PASS(_, nir, nir_lower_array_deref_of_vec, nir_var_shader_out, NULL,
               nir_lower_direct_array_deref_of_vec_load |
                  nir_lower_indirect_array_deref_of_vec_load |
                  nir_lower_direct_array_deref_of_vec_store |
                  nir_lower_indirect_array_deref_of_vec_store);
   }

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, widen_16bit_io,
            nir_metadata_control_flow, NULL);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_viewport_fs,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, hk_nir_lower_fully_covered);
   }

   if (dev->dev.params.gpu_generation >= 15) {
      NIR_PASS(_, nir, hk_nir_lower_image_r64);
      NIR_PASS(_, nir, hk_nir_lower_sparse_texel_buffers_g15, heap);
   }
   NIR_PASS(_, nir, agx_nir_lower_texture_gen,
            dev->dev.params.gpu_generation >= 15);
   if (dev->dev.params.gpu_generation >= 15)
      NIR_PASS(_, nir, hk_nir_lower_image_loads_g15, heap);
   /* A geometry shader's atomics are lowered after poly_nir_lower_gs splits
    * it: that strips every atomic whose result is unused from the main
    * variant, and a lock's release is one (the lock stayed held, and the
    * rasterization variant, which keeps the shader's side effects, spun on it
    * until the GPU was stopped) */
   if (nir->info.stage != MESA_SHADER_GEOMETRY)
      NIR_PASS(_, nir, hk_nir_lower_atomic64);
   NIR_PASS(_, nir, agx_nir_lower_multisampled_image_store,
            dev->dev.params.gpu_generation >= 15);

   hk_vectorize_constant_loads(nir, g15);
   preprocess_nir(&dev->dev, nir);

   nir_opt_peephole_select_options peephole_select_options = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_opt_if,
            nir_opt_if_optimize_phi_true_false | nir_opt_if_avoid_64bit_phis);
}

/* The table a heap shader's embedded samplers are in, kept with the binary */
static bool
hk_pack_embedded_samplers(struct hk_device *dev,
                          const struct vk_shader_compile_info *info,
                          struct hk_shader *shader)
{
   const uint32_t count = info->embedded_sampler_count;
   struct hk_heap_sampler_descriptor *table =
      malloc(2 * count * sizeof(*table));
   if (table == NULL)
      return false;

   for (uint32_t i = 0; i < count; ++i) {
      hk_pack_embedded_sampler(hk_device_physical(dev),
                               &info->embedded_samplers[i], &table[2 * i]);
   }

   shader->embedded = table;
   shader->embedded_size = 2 * count * sizeof(*table);
   return true;
}

static void
hk_upload_shader(struct hk_device *dev, struct hk_shader *shader)
{
   if (shader->b.info.has_preamble || shader->b.info.rodata.size_16 ||
       shader->embedded_size) {
      /* TODO: Do we wnat to compact? Revisit when we rework prolog/epilogs. */
      size_t size = shader->b.info.binary_size;
      assert(size > 0 || shader->embedded_size);

      /* The embedded samplers, then the table's address for the uniform */
      size_t embedded_offs = align(size, HK_HEAP_ALIGNMENT);
      size_t bo_size = shader->embedded_size
                          ? embedded_offs + shader->embedded_size + 8
                          : size;

      shader->bo = agx_bo_create(&dev->dev, bo_size, 0,
                                 AGX_BO_EXEC | AGX_BO_LOW_VA, "Preamble");
      memcpy(agx_bo_map(shader->bo), shader->b.binary, size);

      if (shader->embedded_size) {
         uint8_t *map = (uint8_t *)agx_bo_map(shader->bo) + embedded_offs;

         shader->embedded_addr = shader->bo->va->addr + embedded_offs;
         memcpy(map, shader->embedded, shader->embedded_size);
         memcpy(map + shader->embedded_size, &shader->embedded_addr, 8);
      }

      shader->preamble_addr =
         shader->bo->va->addr + shader->b.info.preamble_offset;
   }

   if (!shader->linked.ht) {
      /* If we only have a single variant, link now. */
      shader->only_linked = hk_fast_link(dev, false, shader, NULL, NULL, 0, 1);
   }

   if (shader->info.stage == MESA_SHADER_FRAGMENT) {
      agx_pack_fragment_face_2(&shader->frag_face, 0, &shader->b.info);
   }

   agx_pack(&shader->counts, COUNTS, cfg) {
      cfg.uniform_register_count = shader->b.info.push_count;
      cfg.preshader_register_count = shader->b.info.nr_preamble_gprs;
      cfg.sampler_state_register_count = agx_translate_sampler_state_count(
         shader->b.info.sampler_state_count, false);
      cfg.texture_state_register_count = shader->b.info.texture_state_count;
   }
}

DERIVE_HASH_TABLE(hk_fast_link_key_vs);
DERIVE_HASH_TABLE(hk_fast_link_key_fs);

static VkResult
hk_init_link_ht(struct hk_shader *shader, mesa_shader_stage sw_stage)
{
   simple_mtx_init(&shader->linked.lock, mtx_plain);
   shader->linked.last = NULL;

   bool multiple_variants =
      sw_stage == MESA_SHADER_VERTEX || sw_stage == MESA_SHADER_FRAGMENT;

   if (!multiple_variants)
      return VK_SUCCESS;

   if (sw_stage == MESA_SHADER_VERTEX)
      shader->linked.ht = hk_fast_link_key_vs_table_create(NULL);
   else
      shader->linked.ht = hk_fast_link_key_fs_table_create(NULL);

   return (shader->linked.ht == NULL) ? VK_ERROR_OUT_OF_HOST_MEMORY
                                      : VK_SUCCESS;
}

static bool
lower_uniforms(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   /* Root is first, descriptor sets follow immediately. */
   unsigned *root_ = data;
   unsigned root = *root_;
   unsigned sets = root + 4;

   if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      /* Change of units from sets to uniforms */
      unsigned set = nir_intrinsic_desc_set(intr);
      nir_intrinsic_set_desc_set(intr,
                                 set == HK_HEAP_ROOT ? root : sets + (set * 4));
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_root_agx &&
       intr->intrinsic != nir_intrinsic_load_descriptor_set_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *rep;

   if (intr->intrinsic == nir_intrinsic_load_descriptor_set_agx) {
      unsigned s = nir_intrinsic_desc_set(intr);
      rep = nir_load_preamble(b, 1, 64, .base = sets + (4 * s));
   } else {
      rep = nir_load_preamble(b, 1, 64, .base = root);
   }

   nir_def_replace(&intr->def, rep);
   return true;
}

static bool
kill_psiz_write(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
      return false;

   if (nir_remove_sysval_output(intr, MESA_SHADER_FRAGMENT)) {
      b->shader->info.outputs_written &= ~VARYING_BIT_PSIZ;
   }

   return true;
}

/* G15 clips at 1.5 times the clip volume and gives the new vertices the
 * provoking vertex's flat values, so a clipped primitive's fragments read wrong
 * barycentrics and per-vertex inputs. Every draw gets a guard band:
 * gl_Position.xy over the draw's factor here and the viewport's scale times it
 * (hk_flush_vp_state), so the hardware clips that much further out and the
 * implicit scissor keeps the viewport. The factor is a power of two, and only as
 * large as the rasterizer's bounds leave it (hk_guard_band): past them it moves
 * vertices. Every draw, not only those that read their vertices: the same
 * primitive must cover the same pixels whatever its fragment shader.
 */
static bool
lower_guard_band(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS ||
       nir_intrinsic_component(intr) > 1)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(
      &intr->src[0],
      nir_fmul(b, intr->src[0].ssa, hk_load_inv_guard_band(b)));
   return true;
}

static void
hk_lower_hw_vs(nir_shader *nir, struct hk_shader *shader, bool kill_psiz,
               bool g15)
{
   /* Point size must be clamped, excessively large points don't render
    * properly on G13.
    *
    * Must be synced with pointSizeRange.
    */
   NIR_PASS(_, nir, nir_lower_point_size, 1.0f, 511.95f);

   if (kill_psiz) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, kill_psiz_write,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   if (g15) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_guard_band,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);

   NIR_PASS(_, nir, agx_nir_lower_uvs, &shader->info.uvs);
}

static bool
remove_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const gl_varying_slot *slot = data;

   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != *slot)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/*
 * The UVS holds 128 words. The conservative variant writes 7 more than the
 * rasterization variant: the fragment test's bounding box and edges. Drop the
 * edges, then the box, when they do not fit. The rasterization variant's pad
 * word is not counted: the conservative one pads its own total.
 */
static void
hk_lower_conservative_budget(nir_shader *nir, struct hk_shader *shader,
                             const struct agx_unlinked_uvs_layout *rast_uvs)
{
   static const gl_varying_slot box = POLY_VARYING_SLOT_CONSERVATIVE_BOX;
   static const gl_varying_slot edges = POLY_VARYING_SLOT_CONSERVATIVE_EDGES;
   unsigned rast_uvs_size = rast_uvs->size - rast_uvs->pad_words;

   if (rast_uvs_size + 7 <= 128) {
      shader->info.conservative = AGX_CONSERVATIVE_BOX_EDGES;
      return;
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, remove_output,
            nir_metadata_control_flow, (void *)&edges);
   nir->info.outputs_written &= ~BITFIELD64_BIT(edges);
   shader->info.conservative = AGX_CONSERVATIVE_BOX;

   if (rast_uvs_size + 4 > 128) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, remove_output,
               nir_metadata_control_flow, (void *)&box);
      nir->info.outputs_written &= ~BITFIELD64_BIT(box);
      shader->info.conservative = AGX_CONSERVATIVE_NONE;
   }
}

static nir_def *
load_flat_dword(nir_builder *b, gl_varying_slot slot)
{
   return nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                         .dest_type = nir_type_uint32,
                         .io_semantics = {.location = slot, .num_slots = 1});
}

static nir_def *
load_uvs_index(nir_builder *b, unsigned slot)
{
   nir_io_semantics sem = {.location = slot, .num_slots = 1};
   return nir_u2u32(b, nir_load_uvs_index_agx(b, .io_semantics = sem));
}

/* Where a mesh draw in G15's hardware has the per-primitive data
 * (hk_nir_lower_mesh_hw.c, mesh.md): the primitive's ID is there the offset of
 * its dwords from base */
struct hk_primdata {
   nir_def *base, *dword;
};

static struct hk_primdata
load_primdata_base(nir_builder *b)
{
   nir_def *hi = nir_u2u64(b, load_flat_dword(b, AGX_VARYING_SLOT_PRIMDATA));

   return (struct hk_primdata){
      .base = nir_ishl_imm(b, hi, 16),
      .dword = load_flat_dword(b, VARYING_SLOT_PRIMITIVE_ID),
   };
}

/* Dwords of the primitive's, from the one that the root's table has for a slot
 * on (offset) */
static nir_def *
load_primdata(nir_builder *b, struct hk_primdata data, nir_def *offset,
              unsigned components)
{
   nir_def *dw = nir_iadd(b, data.dword, offset);

   return nir_load_global_constant(
      b, components, 32,
      nir_iadd(b, data.base, nir_u2u64(b, nir_ishl_imm(b, dw, 2))),
      .align_mul = 4);
}

/* The per-primitive inputs a shader reads that a hardware mesh draw has in
 * memory: the user's, by slot from VAR0 on, then the primitive's ID */
#define HK_PRIMDATA_ID    32
#define HK_PRIMDATA_SLOTS 33

struct hk_primitive_inputs {
   uint8_t components[HK_PRIMDATA_SLOTS];
   nir_def *value[HK_PRIMDATA_SLOTS];
};

static unsigned
primdata_slot(gl_varying_slot location)
{
   return location == VARYING_SLOT_PRIMITIVE_ID ? HK_PRIMDATA_ID
                                                : location - VARYING_SLOT_VAR0;
}

static gl_varying_slot
primdata_location(unsigned slot)
{
   return slot == HK_PRIMDATA_ID ? VARYING_SLOT_PRIMITIVE_ID
                                 : VARYING_SLOT_VAR0 + slot;
}

static bool
is_primdata_input(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_per_primitive_input ||
       intr->def.bit_size != 32)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   return sem.location == VARYING_SLOT_PRIMITIVE_ID ||
          (sem.location >= VARYING_SLOT_VAR0 &&
           sem.location + sem.num_slots <= VARYING_SLOT_VAR0 + 32);
}

static bool
gather_per_primitive_input(nir_builder *b, nir_intrinsic_instr *intr,
                           void *data)
{
   struct hk_primitive_inputs *in = data;

   if (is_primdata_input(intr) && nir_src_is_const(intr->src[0])) {
      unsigned slot = primdata_slot(nir_intrinsic_io_semantics(intr).location) +
                      nir_src_as_uint(intr->src[0]);

      in->components[slot] =
         MAX2(in->components[slot],
              nir_intrinsic_component(intr) + intr->def.num_components);
   }

   return false;
}

static bool
lower_per_primitive_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct hk_primitive_inputs *in = data;

   if (intr->intrinsic != nir_intrinsic_load_per_primitive_input)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned c = nir_intrinsic_component(intr), n = intr->def.num_components;
   nir_def *memory = NULL;

   if (in && is_primdata_input(intr)) {
      if (nir_src_is_const(intr->src[0])) {
         unsigned slot =
            primdata_slot(sem.location) + nir_src_as_uint(intr->src[0]);

         nir_def_replace(&intr->def, nir_channels(b, in->value[slot],
                                                  nir_component_mask(n) << c));
         return true;
      }

      nir_push_if(
         b, nir_ine_imm(b, load_uvs_index(b, AGX_VARYING_SLOT_PRIMDATA), 0));

      /* An output reached by an index in the mesh shader has four dwords a
       * slot, but one reached by an index here alone may have fewer: ask for
       * each */
      nir_def *offset = load_uvs_index(b, sem.location);
      for (unsigned i = 1; i < sem.num_slots; ++i) {
         offset = nir_bcsel(b, nir_ieq_imm(b, intr->src[0].ssa, i),
                            load_uvs_index(b, sem.location + i), offset);
      }

      memory =
         load_primdata(b, load_primdata_base(b), nir_iadd_imm(b, offset, c), n);
      nir_push_else(b, NULL);
   }

   nir_def *repl = nir_load_input(
      b, n, intr->def.bit_size, intr->src[0].ssa,
      .base = nir_intrinsic_base(intr), .range = sem.num_slots, .component = c,
      .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = sem);

   if (memory) {
      nir_pop_if(b, NULL);
      repl = nir_if_phi(b, memory, repl);
   }

   nir_def_replace(&intr->def, repl);
   return true;
}

static bool
find_flat_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_input &&
       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PRIMITIVE_ID)
      *(bool *)data = true;

   return false;
}

/*
 * A mesh shader's per-primitive outputs reach the rasterizer on every corner
 * (poly_nir_lower_mesh.c), so they read as flat inputs. Where the draw runs in
 * G15's mesh hardware the user's and the primitive's ID are in memory instead:
 * this shader may meet either, and finds out once, at its start, where it takes
 * all it reads.
 */
static bool
hk_lower_per_primitive_inputs(nir_shader *nir, bool g15)
{
   struct hk_primitive_inputs in = {0};

   if (!g15) {
      return nir_shader_intrinsics_pass(nir, lower_per_primitive_input,
                                        nir_metadata_none, NULL);
   }

   nir_shader_intrinsics_pass(nir, gather_per_primitive_input, nir_metadata_all,
                              &in);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b_ = nir_builder_at(nir_before_impl(impl)), *b = &b_;
   nir_if *nif = NULL;
   struct hk_primdata data;

   for (unsigned i = 0; i < ARRAY_SIZE(in.components); ++i) {
      if (!in.components[i])
         continue;

      if (!nif) {
         nif = nir_push_if(
            b, nir_ine_imm(b, load_uvs_index(b, AGX_VARYING_SLOT_PRIMDATA), 0));
         data = load_primdata_base(b);
      }

      in.value[i] = load_primdata(
         b, data, load_uvs_index(b, primdata_location(i)), in.components[i]);
   }

   if (nif) {
      nir_def *flat[ARRAY_SIZE(in.components)];
      nir_push_else(b, nif);

      for (unsigned i = 0; i < ARRAY_SIZE(in.components); ++i) {
         if (in.components[i]) {
            flat[i] =
               nir_load_input(b, in.components[i], 32, nir_imm_int(b, 0),
                              .dest_type = nir_type_uint32,
                              .io_semantics = {.location = primdata_location(i),
                                               .num_slots = 1});
         }
      }

      nir_pop_if(b, nif);

      for (unsigned i = 0; i < ARRAY_SIZE(in.components); ++i) {
         if (in.components[i])
            in.value[i] = nir_if_phi(b, in.value[i], flat[i]);
      }
   }

   return nir_shader_intrinsics_pass(nir, lower_per_primitive_input,
                                     nir_metadata_none, &in);
}

/* Whether the shader has any texture or image instruction */
static bool
hk_accesses_images(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               return true;

            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_has_image_dim(nir_instr_as_intrinsic(instr)))
               return true;
         }
      }
   }

   return false;
}

/* Results by the hash of their input. A pipeline's stage often comes in as
 * another pipeline's did: pipelines that share a vertex shader but not their
 * fragment shader (the runtime keys a stage on every stage it is linked
 * with), or modules that differ in nothing the compile reads. Elden Ring's
 * 8,825 startup pipelines lower 9,939 stages from 2,744 inputs and reach the
 * backend 10,248 times with 3,484. The lowering and the backend are functions
 * of their input, so the device keeps each result, up to
 * HK_RESULT_CACHE_BYTES a cache (then starts again). Asserts-on builds
 * compute a hit anyway and check that both agree.
 */
#define HK_RESULT_CACHE_BYTES (64 << 20)

struct hk_result_entry {
   blake3_hash hash;
   size_t size;
   uint8_t data[];
};

static uint32_t
hk_result_entry_hash(const void *key)
{
   uint32_t h;
   memcpy(&h, key, sizeof(h));
   return h;
}

static bool
hk_result_entry_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(blake3_hash)) == 0;
}

void
hk_result_cache_init(struct hk_result_cache *cache)
{
   simple_mtx_init(&cache->lock, mtx_plain);
   cache->ht = _mesa_hash_table_create(NULL, hk_result_entry_hash,
                                       hk_result_entry_equal);
}

static void
hk_result_cache_clear(struct hk_result_cache *cache)
{
   hash_table_foreach(cache->ht, entry)
      free(entry->data);

   _mesa_hash_table_clear(cache->ht, NULL);
   cache->bytes = 0;
}

void
hk_result_cache_finish(struct hk_result_cache *cache)
{
   if (cache->ht) {
      hk_result_cache_clear(cache);
      _mesa_hash_table_destroy(cache->ht, NULL);
   }

   simple_mtx_destroy(&cache->lock);
}

/* A copy of the result kept for the hash, or NULL */
static void *
hk_result_cache_get(struct hk_result_cache *cache, const blake3_hash hash,
                    size_t *size)
{
   void *data = NULL;

   simple_mtx_lock(&cache->lock);
   struct hash_entry *he = _mesa_hash_table_search(cache->ht, hash);
   if (he) {
      const struct hk_result_entry *e = he->data;
      data = malloc(e->size);
      if (data) {
         memcpy(data, e->data, e->size);
         *size = e->size;
      }
   }
   simple_mtx_unlock(&cache->lock);

   return data;
}

/* Keeps A followed by B as the result for the hash */
static void
hk_result_cache_put(struct hk_result_cache *cache, const blake3_hash hash,
                    const void *a, size_t a_size, const void *b, size_t b_size)
{
   size_t size = sizeof(struct hk_result_entry) + a_size + b_size;
   struct hk_result_entry *e = malloc(size);
   if (!e)
      return;

   memcpy(e->hash, hash, sizeof(e->hash));
   e->size = a_size + b_size;
   memcpy(e->data, a, a_size);
   if (b_size)
      memcpy(e->data + a_size, b, b_size);

   simple_mtx_lock(&cache->lock);
   if (cache->bytes + size > HK_RESULT_CACHE_BYTES)
      hk_result_cache_clear(cache);

   /* Another thread may have put the same result meanwhile */
   if (_mesa_hash_table_search(cache->ht, e->hash)) {
      free(e);
   } else {
      _mesa_hash_table_insert(cache->ht, e->hash, e);
      cache->bytes += size;
   }
   simple_mtx_unlock(&cache->lock);
}

/* The NIR as a pass reads it: no names or debug information, no source hash
 * (modules that preprocess alike share it), with the locations that
 * stripping drops */
static void
hk_hash_nir(struct mesa_blake3 *ctx, nir_shader *nir)
{
   blake3_hash source;
   memcpy(source, nir->info.source_blake3, sizeof(source));
   memset(nir->info.source_blake3, 0, sizeof(nir->info.source_blake3));

   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   memcpy(nir->info.source_blake3, source, sizeof(source));

   _mesa_blake3_update(ctx, blob.data, blob.size);
   blob_finish(&blob);

   nir_foreach_variable_in_shader(var, nir) {
      const int32_t loc[2] = {var->data.mode, var->data.location};
      _mesa_blake3_update(ctx, loc, sizeof(loc));
   }
}

/* The backend's input: the NIR and the key's fields, its padding left out.
 * A hit leaves the NIR as the backend found it, so nothing after the backend
 * may read what the backend changes in it. */
static void
hk_backend_hash(nir_shader *nir, const struct agx_shader_key *key,
                blake3_hash out)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   hk_hash_nir(&ctx, nir);

   /* A field added to the key is added here too */
   STATIC_ASSERT(sizeof(struct agx_shader_key) == 28);
   const uint32_t k[] = {
      key->dev.needs_g13x_coherency,
      key->dev.soft_fault,
      key->dev.gpu_generation,
      key->reserved_preamble,
      key->has_scratch,
      key->is_helper,
      key->promote_constants,
      key->promote_textures,
      key->no_stop,
      key->secondary,
      key->ray_program,
      key->vs_prolog,
      key->places_vertices,
      key->rt_kernel,
      key->fs.ignore_tib_dependencies,
      key->fs.inside_sample_loop,
      key->fs.cf_base,
      key->fs.nr_samples,
   };
   _mesa_blake3_update(&ctx, k, sizeof(k));
   _mesa_blake3_final(&ctx, out);
}

static bool
hk_backend_cache_get(struct hk_device *dev, const blake3_hash hash,
                     struct agx_shader_part *out)
{
   size_t size;
   uint8_t *data = hk_result_cache_get(&dev->backend_cache, hash, &size);
   if (!data)
      return false;

   memcpy(&out->info, data, sizeof(out->info));
   assert(size == sizeof(out->info) + out->info.binary_size);
   out->binary = malloc(out->info.binary_size);
   if (out->binary)
      memcpy(out->binary, data + sizeof(out->info), out->info.binary_size);

   free(data);
   return out->binary != NULL;
}

static void
hk_backend_cache_put(struct hk_device *dev, const blake3_hash hash,
                     const struct agx_shader_part *part)
{
   hk_result_cache_put(&dev->backend_cache, hash, &part->info,
                       sizeof(part->info), part->binary,
                       part->info.binary_size);
}

/* hk_lower_nir's input: the stage's NIR and the rest the lowering reads */
static void
hk_lower_hash(nir_shader *nir, const struct vk_shader_compile_info *info,
              bool is_multiview, enum hk_feature_key features, blake3_hash out)
{
   const struct vk_pipeline_robustness_state *rs = info->robustness;
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   hk_hash_nir(&ctx, nir);

   const uint32_t k[] = {
      rs->storage_buffers,
      rs->uniform_buffers,
      rs->vertex_inputs,
      rs->images,
      rs->null_uniform_buffer_descriptor,
      rs->null_storage_buffer_descriptor,
      is_multiview,
      features,
      info->set_layout_count,
      hk_uses_heaps(info),
      info->embedded_sampler_count,
   };
   _mesa_blake3_update(&ctx, k, sizeof(k));

   for (uint32_t i = 0; i < info->set_layout_count; i++) {
      static const blake3_hash none = {0};
      _mesa_blake3_update(
         &ctx, info->set_layouts[i] ? info->set_layouts[i]->blake3 : none,
         sizeof(blake3_hash));
   }

   if (info->embedded_sampler_count) {
      _mesa_blake3_update(
         &ctx, info->embedded_samplers,
         info->embedded_sampler_count * sizeof(*info->embedded_samplers));
   }

   _mesa_blake3_final(&ctx, out);
}

/* hk_lower_nir, or its result for the same input. Either way the stage goes
 * on from the lowered NIR as serialized, so that a hit compiles as a miss
 * does. Returns the lowered NIR, which replaces (and frees) the input. */
static nir_shader *
hk_lower_nir_cached(struct hk_device *dev, nir_shader *nir,
                    const struct vk_shader_compile_info *info,
                    bool is_multiview, enum hk_feature_key features)
{
   if (HK_PERF(dev, NOLOWERCACHE) || !dev->lower_cache.ht) {
      hk_lower_nir(dev, nir, info, is_multiview, features);
      return nir;
   }

   blake3_hash hash;
   hk_lower_hash(nir, info, is_multiview, features, hash);

   struct blob blob;
   blob_init(&blob);

   size_t size;
   void *data = hk_result_cache_get(&dev->lower_cache, hash, &size);
   bool hit = data != NULL;

   if (!hit) {
      hk_lower_nir(dev, nir, info, is_multiview, features);
      nir_serialize(&blob, nir, false);
      if (blob.out_of_memory) {
         blob_finish(&blob);
         return nir;
      }

      hk_result_cache_put(&dev->lower_cache, hash, blob.data, blob.size,
                          NULL, 0);
      data = blob.data;
      size = blob.size;
   }

   struct blob_reader reader;
   blob_reader_init(&reader, data, size);
   nir_shader *lowered = nir_deserialize(NULL, nir->options, &reader);
   memcpy(lowered->info.source_blake3, nir->info.source_blake3,
          sizeof(lowered->info.source_blake3));

#ifndef NDEBUG
   if (hit) {
      hk_lower_nir(dev, nir, info, is_multiview, features);
      blake3_hash a, b;
      struct mesa_blake3 ctx;
      _mesa_blake3_init(&ctx);
      hk_hash_nir(&ctx, nir);
      _mesa_blake3_final(&ctx, a);
      _mesa_blake3_init(&ctx);
      hk_hash_nir(&ctx, lowered);
      _mesa_blake3_final(&ctx, b);
      assert(memcmp(a, b, sizeof(a)) == 0);
   }
#endif

   if (hit)
      free(data);
   else
      blob_finish(&blob);

   ralloc_free(nir);
   return lowered;
}

/* agx_compile_shader_nir, or its result for the same input */
static void
hk_compile_backend(struct hk_device *dev, nir_shader *nir,
                   struct agx_shader_key *key, struct agx_shader_part *out)
{
   if (HK_PERF(dev, NOBACKENDCACHE) || !dev->backend_cache.ht) {
      agx_compile_shader_nir(nir, key, out);
      return;
   }

   blake3_hash hash;
   hk_backend_hash(nir, key, hash);

   if (hk_backend_cache_get(dev, hash, out)) {
#ifndef NDEBUG
      /* On a clone: a hit leaves the NIR as the backend found it, here too */
      nir_shader *clone = nir_shader_clone(NULL, nir);
      struct agx_shader_part check;
      agx_compile_shader_nir(clone, key, &check);
      ralloc_free(clone);
      assert(memcmp(&check.info, &out->info, sizeof(check.info)) == 0);
      assert(check.info.binary_size == 0 ||
             memcmp(check.binary, out->binary, check.info.binary_size) == 0);
      free(check.binary);
#endif
      return;
   }

   agx_compile_shader_nir(nir, key, out);
   hk_backend_cache_put(dev, hash, out);
}

/* The main shader of a pipeline drawn with alpha to coverage off or run in the
 * main, and no depth or stencil output in the epilog, runs the tests itself
 * (no_epilog_discard ~0 at every draw, hk_flush_dynamic_state): the switch
 * folds, and a discard's coverage word targets every sample.
 */
static bool
lower_tests_zs_main(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 0xffff, 16));
   return true;
}

static bool
writes_coverage_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_sample_mask_agx ||
       intr->intrinsic == nir_intrinsic_store_zs_agx)
      *(bool *)data = true;

   return false;
}

/* Whether the main shader builds a coverage word (a discard, a sample mask, or
 * depth and stencil output it emits itself): only such a shader's code depends
 * on the sample count, so only it is built for its pipeline's, and the others
 * keep their backend cache entries across pipelines.
 */
static bool
writes_coverage(nir_shader *nir)
{
   bool found = false;
   nir_shader_intrinsics_pass(nir, writes_coverage_intr, nir_metadata_all,
                              &found);
   return found;
}

/* Whether an instruction may follow alpha to coverage's demote, run where the
 * alpha is known rather than at the shader's end: it does and reads the same
 * either way. A demoted invocation is a helper, which writes no memory and
 * reads its helper state, subgroup and coverage otherwise; reorderable
 * intrinsics, textures, arithmetic and the outputs are the same.
 */
static bool
hk_a2c_may_follow(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_call:
      return false;
   case nir_instr_type_intrinsic:
      break;
   default:
      return true;
   }

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
      return true;
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_sample_mask:
      /* The coverage register on G15, which the demote changes */
      return false;
   default:
      return nir_intrinsic_infos[intr->intrinsic].flags &
             NIR_INTRINSIC_CAN_REORDER;
   }
}

static bool
hk_is_discard(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
      return true;
   default:
      return false;
   }
}

/* The first top-level block at or after a node of the impl's body */
static nir_block *
hk_top_block_after(nir_cf_node *node)
{
   while (node->parent->type != nir_cf_node_function)
      node = node->parent;

   return node->type == nir_cf_node_block
             ? nir_cf_node_as_block(node)
             : nir_cf_node_as_block(nir_cf_node_next(node));
}

/*
 * Alpha to coverage in a main shader built for its pipeline's one sample, as
 * Apple's G15 compiler takes it from its pipeline state (AGXCompilerCore 27.2:
 * the fragment key's alphaToCoverage, ANDed into the sample mask by
 * AGCLLVMUserFragmentShader::addWrapperPostfix at 0x229307324; at one sample
 * AGCLLVMGen3TargetLowerer::buildCoverageMask's alpha > 0.5). Its test then
 * runs in the main, right after the shader's discards and the alpha, where
 * Apple's programs run it (Grim Dawn's G-buffer, 27.2.1: a discard's kill,
 * wait_pix 1, the test's movmsk and signal_pix 1 after the first sample), and
 * the main's discards kill without waiting on fence 1; the epilog runs none.
 * In the epilog the main's kill waited on fence 1 (the tests switch is a draw
 * uniform there) and held it through the main and the epilog, so the later
 * fragments on a pixel waited for this one's whole program.
 *
 * Only where the demote changes nothing else: no forced early tests, memory
 * writes, sample shading, depth or stencil output, and location 0 written as a
 * four-component colour; placed after the alpha and every discard at the top
 * level when every instruction after it may follow a demote, else before the
 * colour's store, as nir_lower_alpha_to_coverage_single_sample does.
 */
static bool
hk_lower_alpha_to_coverage_main(nir_shader *nir)
{
   if (nir->info.fs.early_fragment_tests || nir->info.writes_memory ||
       nir->info.fs.uses_sample_shading ||
       (nir->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                     BITFIELD64_BIT(FRAG_RESULT_STENCIL))))
      return false;

   /* nir_lower_io_vars_to_temporaries leaves the stores in the last block */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *store = NULL;
   nir_foreach_instr_reverse(instr, nir_impl_last_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_output)
         continue;

      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      if (sem.location == FRAG_RESULT_DATA0 &&
          sem.dual_source_blend_index == 0) {
         store = intr;
         break;
      }
   }

   if (store == NULL || store->src[0].ssa->num_components < 4 ||
       nir_intrinsic_component(store) != 0 ||
       (nir_intrinsic_write_mask(store) & 0x8) == 0)
      return false;

   nir_metadata_require(impl, nir_metadata_dominance);
   nir_scalar alpha = nir_scalar_resolved(store->src[0].ssa, 3);
   nir_instr *def = nir_def_instr(alpha.def);

   /* After the alpha, then after the last discard at or after it */
   nir_block *block = hk_top_block_after(&def->block->cf_node);
   nir_instr *after = block == def->block && def->type != nir_instr_type_phi
                         ? def
                         : NULL;

   for (nir_cf_node *node = &block->cf_node; node != NULL;
        node = nir_cf_node_next(node)) {
      if (node->type == nir_cf_node_block) {
         nir_block *b = nir_cf_node_as_block(node);
         bool past = b != block || after == NULL;

         nir_foreach_instr(instr, b) {
            if (!past) {
               past = instr == after;
               continue;
            }

            if (hk_is_discard(instr)) {
               block = b;
               after = instr;
            }
         }
      } else {
         bool discards = false;
         nir_foreach_block_in_cf_node(b, node) {
            nir_foreach_instr(instr, b)
               discards |= hk_is_discard(instr);
         }

         if (discards) {
            block = nir_cf_node_as_block(nir_cf_node_next(node));
            after = NULL;
         }
      }
   }

   /* Everything from there to the end may follow the demote */
   bool early = nir_block_dominates(def->block, block);
   for (nir_cf_node *node = &block->cf_node; early && node != NULL;
        node = nir_cf_node_next(node)) {
      nir_foreach_block_in_cf_node(b, node) {
         bool past = b != block || after == NULL;

         nir_foreach_instr(instr, b) {
            if (!past) {
               past = instr == after;
               continue;
            }

            if (instr->type == nir_instr_type_phi && b == block)
               continue;

            early &= hk_a2c_may_follow(instr);
         }
      }
   }

   nir_cursor cursor = nir_before_instr(&store->instr);
   if (early) {
      cursor = after != NULL ? nir_after_instr(after)
                             : nir_after_phis(block);
   }

   /* Every sample killed unless alpha > 0.5, as a discard's (the select
    * folds into the test's live mask, Apple's cmpsel of 1 and 0) */
   nir_builder b = nir_builder_at(cursor);
   nir_def *a = nir_channel(&b, alpha.def, alpha.comp);
   nir_demote_samples(&b, nir_bcsel(&b, nir_fgt_imm(&b, a, 0.5),
                                    nir_imm_intN_t(&b, 0, 16),
                                    nir_imm_intN_t(&b, 0xFF, 16)));

   nir->info.fs.uses_discard = true;
   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

static VkResult
hk_compile_nir(struct hk_device *dev, const VkAllocationCallbacks *pAllocator,
               nir_shader *nir, const struct vk_shader_compile_info *info,
               const union hk_key *key, enum hk_feature_key features,
               struct hk_shader *shader, mesa_shader_stage sw_stage, bool hw,
               bool hw_tess, bool rt_kernel, nir_xfb_info *xfb_info)
{
   const VkShaderCreateFlagsMESA internal_flags = info->internal_flags;
   const unsigned set_count =
      hk_uses_heaps(info) ? HK_HEAP_SETS : info->set_layout_count;
   unsigned nr_vbos = 0;
   bool kill_psiz = false;

   const bool in_main =
      sw_stage == MESA_SHADER_FRAGMENT && shader->info.fs.in_main;

   /* For now, only shader objects are supported */
   if (sw_stage == MESA_SHADER_VERTEX) {
      nr_vbos = DIV_ROUND_UP(
         BITSET_LAST_BIT(shader->info.vs.attrib_components_read), 4);
      kill_psiz = key->vs.kill_psiz;
      shader->info.vs.accesses_images = hk_accesses_images(nir);
   } else if (sw_stage == MESA_SHADER_FRAGMENT) {
      bool g15 = dev->dev.params.gpu_generation >= 15;
      nir_shader_intrinsics_pass(nir, find_flat_primitive_id, nir_metadata_all,
                                 &shader->info.fs.flat_primitive_id);
      NIR_PASS(_, nir, hk_lower_per_primitive_inputs, g15);

      shader->info.fs.writes_memory = nir->info.writes_memory;
      shader->info.fs.accesses_images = hk_accesses_images(nir);
      shader->info.fs.reads_input_attachments =
         nir->info.fs.reads_input_attachments;
      shader->info.fs.interp.linear = nir->info.linear_varyings;
      shader->info.fs.interp.flat =
         ~(nir->info.linear_varyings | nir->info.perspective_varyings);

      if (dev->dev.params.gpu_generation >= 15)
         NIR_PASS(_, nir, agx_nir_lower_late_tests_g15);

      /* A one-sample pipeline's alpha to coverage, in the main shader */
      bool a2c_main = false;
      if (key && key->fs.one_sample && key->fs.alpha_to_coverage &&
          !nir->info.internal && dev->dev.params.gpu_generation >= 15)
         NIR_PASS(a2c_main, nir, hk_lower_alpha_to_coverage_main);

      /* The variant with its pipeline's blending in it, or none (code_size 0)
       * where the epilog does more than blend and store */
      if (shader->info.fs.in_main) {
         struct agx_fs_epilog_key epilog = hk_colours_epilog(&key->fs.colours);
         bool lowered = false;

         if (hk_fs_may_have_colours(nir) &&
             (!key->fs.alpha_to_coverage || a2c_main))
            NIR_PASS(lowered, nir, agx_nir_lower_fs_colours_in_main, &epilog);

         if (!lowered)
            return VK_SUCCESS;

         shader->info.fs.colours = key->fs.colours;
      }

      /* Discards must be lowering before lowering MSAA to handle discards */
      NIR_PASS(_, nir, agx_nir_lower_discard_zs_emit);
      NIR_PASS(_, nir, agx_nir_lower_fs_output_to_epilog,
               &shader->info.fs.epilog_key);
      NIR_PASS(_, nir, agx_nir_lower_sample_mask);

      /* Not Honeykrisp's own meta shaders: a meta draw is not bound by its
       * pipeline's sample count (under the drm-shim, build 2 drew one baked
       * to one sample at a two-sample render's: dEQP-VK.pipeline.
       * shader_object_linked_binary.multisample.resolve.renderpass_renderarea.
       * parallelogram_samples_2) */
      if (key && key->fs.one_sample &&
          (!key->fs.alpha_to_coverage || a2c_main) && !nir->info.internal &&
          writes_coverage(nir)) {
         shader->info.fs.one_sample = true;
         shader->info.fs.alpha_to_coverage = a2c_main;

         /* With side effects the epilog may write a depth for the draw's test
          * (agx_fs_epilog_key::depth_never)
          */
         if (!shader->info.fs.epilog_key.write_z &&
             !shader->info.fs.epilog_key.write_s && !nir->info.writes_memory) {
            NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_tests_zs_main,
                     nir_metadata_control_flow, NULL);
         }
      }

      if (nir->info.fs.uses_sample_shading) {
         /* Ensure the sample mask is preserved in register */
         nir_builder b =
            nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));

         nir_def *mask =
            nir_load_exported_agx(&b, 1, 16, .base = AGX_ABI_FIN_SAMPLE_MASK);

         nir_export_agx(&b, mask, .base = AGX_ABI_FOUT_SAMPLE_MASK);
         nir_progress(true, b.impl, nir_metadata_control_flow);

         NIR_PASS(_, nir, agx_nir_lower_to_per_sample);
      }

      NIR_PASS(_, nir, agx_nir_lower_fs_active_samples_to_register);
      NIR_PASS(_, nir, agx_nir_lower_interpolation,
               dev->dev.params.gpu_generation >= 15);
   } else if (sw_stage == MESA_SHADER_TESS_EVAL ||
              sw_stage == MESA_SHADER_TESS_CTRL) {

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      if (sw_stage == MESA_SHADER_TESS_CTRL) {
         shader->info.tess.tcs_output_patch_size =
            nir->info.tess.tcs_vertices_out;
         shader->info.tess.tcs_per_vertex_outputs =
            poly_tcs_per_vertex_outputs(nir);
         shader->info.tess.tcs_nr_patch_outputs =
            util_last_bit(nir->info.patch_outputs_written);
         shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
      } else if (hw_tess) {
         /* As below, for the hardware tessellator */
         NIR_PASS(_, nir, poly_nir_lower_tes_hw);
      } else {
         /* This destroys info so it needs to happen after the gather */
         NIR_PASS(_, nir, poly_nir_lower_tes, hw);
      }
   }

   /* Normally, vertex shaders need to write a default point size. However, if
    * we have a geometry/tessellation shader, the hardware vertex (software
    * GS/TES) will handle this itself instead.
    */
   if (sw_stage == MESA_SHADER_VERTEX && hw && !kill_psiz) {
      NIR_PASS(_, nir, nir_lower_default_point_size);
   }

   uint64_t outputs = nir->info.outputs_written;
   if (sw_stage == MESA_SHADER_VERTEX || sw_stage == MESA_SHADER_TESS_EVAL) {
      if (hw) {
         hk_lower_hw_vs(nir, shader, kill_psiz,
                        dev->dev.params.gpu_generation >= 15);
      } else {
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      }
   }

   unsigned root = 0;
   if (sw_stage == MESA_SHADER_FRAGMENT)
      root = AGX_ABI_FUNI_ROOT;
   else if (sw_stage == MESA_SHADER_VERTEX)
      root = AGX_ABI_VUNI_COUNT_VK(nr_vbos);

   shader->info.set_count = set_count;

   /* The embedded samplers' table takes the pair after the sets'
    * (HK_HEAP_EMBEDDED), which the shader's own words push */
   unsigned pushed = 1 + set_count;
   if (hk_uses_heaps(info) && info->embedded_sampler_count) {
      static_assert(HK_HEAP_EMBEDDED == HK_HEAP_SETS, "the next pair");
      shader->info.embedded_uniform = root + (4 * pushed);
      pushed++;

      if (!hk_pack_embedded_samplers(dev, info, shader))
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* XXX: rename */
   NIR_PASS(_, nir, hk_lower_uvs_index, sw_stage, nr_vbos,
            dev->dev.params.gpu_generation >= 15);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_uniforms,
            nir_metadata_control_flow, &root);

#if 0
   /* TODO */
   nir_variable_mode robust2_modes = 0;
   if (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
      robust2_modes |= nir_var_mem_ubo;
   if (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
      robust2_modes |= nir_var_mem_ssbo;
#endif

   struct agx_shader_key backend_key = {
      .reserved_preamble = root + (4 * pushed),
      .dev = agx_gather_device_key(&dev->dev),
      .no_stop = nir->info.stage == MESA_SHADER_FRAGMENT && !in_main,
      .vs_prolog = sw_stage == MESA_SHADER_VERTEX && hw,
      .places_vertices = sw_stage != MESA_SHADER_COMPUTE &&
                         sw_stage != MESA_SHADER_FRAGMENT,
      .rt_kernel = rt_kernel,
      .has_scratch = !nir->info.internal,
      .promote_constants = true,
      .promote_textures = true,
   };

   /* For now, sample shading is always dynamic. Indicate that. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.fs.uses_sample_shading)
      backend_key.fs.inside_sample_loop = true;

   /* The pipeline's one sample, which the coverage words and tile accesses
    * take literally */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       (shader->info.fs.one_sample || in_main))
      backend_key.fs.nr_samples = 1;

   /* The epilog reads the colours where the main shader leaves them */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       !backend_key.fs.inside_sample_loop &&
       !(agx_get_compiler_debug() & AGX_DBG_OLDEPILOG))
      backend_key.fs.float_colour_exports = true;

   /* Ahead of the compile, which may put another copy of the NIR in this one's
    * place, and xfb_info may be the NIR's own
    */
   if (xfb_info) {
      assert(xfb_info->output_count < ARRAY_SIZE(shader->info.xfb_outputs));

      memcpy(&shader->info.xfb_info, xfb_info,
             nir_xfb_info_size(xfb_info->output_count));

      typed_memcpy(shader->info.xfb_stride, nir->info.xfb_stride, 4);
   }

   simple_mtx_t *lock = NULL;
   if (agx_get_compiler_debug())
      lock = &hk_device_physical(dev)->debug_compile_lock;

   if (lock)
      simple_mtx_lock(lock);

   /* A pipeline that captures its internal representations prints the NIR as
    * the backend left it: compile it every time */
   assert(nir->info.io_lowered);
   if (lock || (internal_flags & VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA))
      agx_compile_shader_nir(nir, &backend_key, &shader->b);
   else
      hk_compile_backend(dev, nir, &backend_key, &shader->b);

   if (lock)
      simple_mtx_unlock(lock);

   if (shader->b.info.ray_held) {
      perf_debug_dev(&dev->dev, "Past the rays: %u halves held over one, %u left",
                     shader->b.info.ray_held, shader->b.info.ray_left);
   }

   shader->code_ptr = shader->b.binary;
   shader->code_size = shader->b.info.binary_size;

   if (shader->b.info.record_loops) {
      perf_debug_dev(&dev->dev, "Bounds once a record: %u loops of a %s shader",
                     shader->b.info.record_loops,
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.mem_offsets) {
      perf_debug_dev(
         &dev->dev, "Constant offsets in loads and stores: %u of a %s shader",
         shader->b.info.mem_offsets, _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.loop_bases) {
      perf_debug_dev(&dev->dev,
                     "Table bases ahead of their loops: %u of a %s shader",
                     shader->b.info.loop_bases,
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.helpers_end_pop) {
      perf_debug_dev(&dev->dev,
                     "Helper lanes end at the pop_exec after a loop: a %s shader",
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.helpers_end_active) {
      perf_debug_dev(&dev->dev,
                     "Helper lanes end before a read of the active lane: a %s shader",
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.helpers_end_grad) {
      perf_debug_dev(&dev->dev,
                     "Helper lanes end before a sample with gradients: a %s shader",
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.byte_dots) {
      perf_debug_dev(&dev->dev, "Dot products of bytes in floats: a %s shader",
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.byte_sads) {
      perf_debug_dev(&dev->dev,
                     "Differences of bytes in floats: a %s shader",
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.interleaves) {
      perf_debug_dev(&dev->dev, "Interleaves in one instruction: %u of a %s shader",
                     shader->b.info.interleaves,
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.tested_reads) {
      perf_debug_dev(&dev->dev, "Reads before their edge test: %u of a %s shader",
                     shader->b.info.tested_reads,
                     _mesa_shader_stage_to_string(sw_stage));
   }

   if (shader->b.info.bases_in_place) {
      perf_debug_dev(&dev->dev, "Bases in place: %u of a %s shader",
                     shader->b.info.bases_in_place,
                     _mesa_shader_stage_to_string(sw_stage));
   }

   /* The prolog stores every read slot past the registers' to the stack
    * (agx_nir_lower_vs_input_to_prolog), read by the main shader or not: its
    * stack holds them all */
   if (sw_stage == MESA_SHADER_VERTEX && shader->info.vs.use_prolog &&
       nr_vbos > AGX_ABI_VIN_REG_SLOTS) {
      shader->b.info.stack_size =
         MAX2(shader->b.info.stack_size,
              AGX_ABI_VIN_STACK_B(shader->info.vs.vin_stack_B, 4 * nr_vbos));
   }

   /* A G15 thread's stack is what its entry program's specTPR word count can
    * say (AGX_ESL_MAX_STACK_B): a graphics program past it, by its own
    * scratch or by the prolog's slots above, cannot run. A ray-tracing kernel
    * past it takes the dispatcher instead (hk_rt_pipeline.c), so compute is
    * left to its caller.
    */
   if (dev->dev.params.gpu_generation >= 15 &&
       sw_stage != MESA_SHADER_COMPUTE &&
       shader->b.info.stack_size > AGX_ESL_MAX_STACK_B) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "the %s program's stack takes %u B of the %u a "
                       "thread can have",
                       _mesa_shader_stage_to_abbrev(sw_stage),
                       shader->b.info.stack_size, AGX_ESL_MAX_STACK_B);
   }

   shader->info.stage = sw_stage;
   shader->info.clip_distance_array_size = nir->info.clip_distance_array_size;
   shader->info.cull_distance_array_size = nir->info.cull_distance_array_size;
   shader->b.info.outputs = outputs;

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      typed_memcpy(shader->info.fs.epilog_key.colour_src,
                   shader->b.info.colour_src,
                   ARRAY_SIZE(shader->info.fs.epilog_key.colour_src));
   }

   if (nir->constant_data_size > 0) {
      uint32_t data_size = align(nir->constant_data_size, HK_MIN_UBO_ALIGNMENT);

      void *data = malloc(data_size);
      if (data == NULL) {
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      memcpy(data, nir->constant_data, nir->constant_data_size);

      assert(nir->constant_data_size <= data_size);
      memset(data + nir->constant_data_size, 0,
             data_size - nir->constant_data_size);

      shader->data_ptr = data;
      shader->data_size = data_size;
   }

   VkResult result = hk_init_link_ht(shader, sw_stage);
   if (result != VK_SUCCESS)
      return vk_error(dev, result);

   hk_upload_shader(dev, shader);
   return VK_SUCCESS;
}

static const struct vk_shader_ops hk_shader_ops;

static void
hk_destroy_linked_shader(struct hk_device *dev, struct hk_linked_shader *linked)
{
   agx_esl_cache_fini(&linked->b.esl);
   agx_bo_unreference(&dev->dev, linked->b.bo);
   ralloc_free(linked);
}

static void
hk_shader_destroy(struct hk_device *dev, struct hk_shader *s)
{
   free((void *)s->code_ptr);
   free((void *)s->data_ptr);
   free(s->embedded);
   agx_bo_unreference(&dev->dev, s->bo);

   simple_mtx_destroy(&s->linked.lock);

   if (s->only_linked)
      hk_destroy_linked_shader(dev, s->only_linked);

   if (s->linked.ht) {
      hash_table_foreach(s->linked.ht, entry) {
         hk_destroy_linked_shader(dev, entry->data);
      }
      _mesa_hash_table_destroy(s->linked.ht, NULL);
   }

   while (s->linked.retired) {
      struct hk_linked_shader *linked = s->linked.retired;
      s->linked.retired = linked->next;
      hk_destroy_linked_shader(dev, linked);
   }
}

static struct hk_api_shader *
hk_api_shader_alloc(struct hk_device *dev, mesa_shader_stage stage,
                    const VkAllocationCallbacks *pAllocator)
{
   size_t size = sizeof(struct hk_api_shader) +
                 sizeof(struct hk_shader) * hk_num_variants(stage);
   struct hk_api_shader *obj =
      vk_shader_zalloc(&dev->vk, &hk_shader_ops, stage, pAllocator, size);

   if (obj != NULL) {
      util_queue_fence_init(&obj->ready);
      simple_mtx_init(&obj->later_lock, mtx_plain);
   }

   return obj;
}

/* A fragment shader's variant with its pipeline's blending in it
 * (HK_FS_VARIANT_COLOURS), which no draw needs: it would make a pipeline's
 * compile half as long again (Cyberpunk 2077's take 1.58 times the CPU time),
 * so it is compiled once no pipeline waits to be ready, on a few threads of the
 * lowest priority, from what the main variant's compile took. A draw recorded
 * before links the main variant with its epilog.
 *
 * What it is compiled from waits serialized: a game may create its pipelines
 * without a pause. Its hash names the variant in the main one's cache entry,
 * which is thus whole, and no larger later, while the variant is still to come.
 *
 * The shader and the queue, or the list of what is parked, hold the job. No
 * thread waits for one: exit() takes the queues' threads away with jobs left.
 */
enum hk_colours_state {
   /* Not begun: the shader is its destroyer's */
   HK_COLOURS_WAITING,
   /* Its thread has the shader */
   HK_COLOURS_RUNNING,
   HK_COLOURS_DONE,
   /* The shader is gone, or goes once the thread that has it is done */
   HK_COLOURS_DOOMED,
};

struct hk_colours_job {
   struct hk_device *dev;
   struct hk_api_shader *obj;

   /* In hk_device::later.parked */
   struct list_head link;

   /* hk_colours_write_inputs, NULL where they are in the disk cache alone */
   void *inputs;
   size_t inputs_size;

   uint32_t refs;
   uint32_t state;
};

static void
hk_colours_job_unref(struct hk_colours_job *job)
{
   if (job && p_atomic_dec_zero(&job->refs)) {
      free(job->inputs);
      free(job);
   }
}

static struct hk_colours_job *
hk_colours_job_create(struct hk_device *dev, struct hk_api_shader *obj)
{
   struct hk_colours_job *job = calloc(1, sizeof(*job));
   if (job != NULL) {
      job->dev = dev;
      job->obj = obj;
      job->refs = 1;
      job->state = HK_COLOURS_WAITING;
   }

   return job;
}

/* What the variant is compiled from: the NIR, and what hk_compile_nir reads of
 * the shader's info and key */
static void
hk_colours_write_inputs(struct blob *blob, const nir_shader *nir,
                        const struct vk_shader_compile_info *info,
                        const struct hk_fs_key *key,
                        enum hk_feature_key features)
{
   blob_write_uint32(blob, info->flags);
   blob_write_uint32(blob, info->internal_flags);
   blob_write_uint32(blob, info->next_stage_mask);
   blob_write_uint32(blob, info->set_layout_count);
   blob_write_uint32(blob, features);
   blob_write_bytes(blob, key, sizeof(*key));
   blob_write_uint32(blob, info->embedded_sampler_count);
   blob_write_bytes(
      blob, info->embedded_samplers,
      info->embedded_sampler_count * sizeof(*info->embedded_samplers));
   nir_serialize(blob, nir, false);
}

/* The variant (code_size 0: hk_compile_nir has none for this shader), or an
 * error */
static VkResult
hk_colours_compile(struct hk_device *dev, const void *inputs, size_t size,
                   struct hk_shader *shader)
{
   struct blob_reader blob;
   blob_reader_init(&blob, inputs, size);

   struct vk_shader_compile_info info = {.stage = MESA_SHADER_FRAGMENT};
   info.flags = blob_read_uint32(&blob);
   info.internal_flags = blob_read_uint32(&blob);
   info.next_stage_mask = blob_read_uint32(&blob);
   info.set_layout_count = blob_read_uint32(&blob);
   enum hk_feature_key features = blob_read_uint32(&blob);

   union hk_key key = {};
   blob_copy_bytes(&blob, &key.fs, sizeof(key.fs));

   struct vk_sampler_state *samplers = NULL;
   info.embedded_sampler_count = blob_read_uint32(&blob);
   if (info.embedded_sampler_count > 0) {
      size_t samplers_size = info.embedded_sampler_count * sizeof(*samplers);

      samplers = malloc(samplers_size);
      if (samplers == NULL)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      blob_copy_bytes(&blob, samplers, samplers_size);
      info.embedded_samplers = samplers;
   }

   /* From the disk */
   if (blob.overrun) {
      free(samplers);
      return VK_ERROR_UNKNOWN;
   }

   const nir_shader_compiler_options *options = hk_get_nir_options(
      dev->vk.physical, MESA_SHADER_FRAGMENT, NULL);
   nir_shader *nir = nir_deserialize(NULL, options, &blob);

   shader->info.fs.in_main = true;
   VkResult result =
      hk_compile_nir(dev, NULL, nir, &info, &key, features, shader,
                     MESA_SHADER_FRAGMENT, true, false, false, NULL);

   ralloc_free(nir);
   free(samplers);
   return result;
}

/* The variants' disk cache, where the application has not turned it off
 * (VkDevicePipelineBinaryInternalCacheControlKHR) */
static struct disk_cache *
hk_colours_disk_cache(const struct hk_device *dev)
{
   return dev->vk.disable_internal_cache ? NULL : dev->vk.physical->disk_cache;
}

/* An entry of a variant's: the variant, or what it is compiled from, for a
 * process that finds the main one and not it (the one before ended first). The
 * second stays once the first is there: a cache rewrites itself whole to remove
 * an entry, and replaces none. */
static void
hk_colours_entry(struct disk_cache *cache, const blake3_hash hash, bool inputs,
                 cache_key key)
{
   struct {
      char what[16];
      blake3_hash hash;
   } data = {};

   snprintf(data.what, sizeof(data.what), "hk colours %s", inputs ? "in" : "");
   memcpy(data.hash, hash, sizeof(data.hash));
   disk_cache_compute_key(cache, &data, sizeof(data), key);
}

/* A fragment shader's job, from what its main variant is about to be compiled
 * from. Without one (no memory) every draw takes the epilog. */
static void
hk_api_shader_init_colours(struct hk_device *dev, struct hk_api_shader *obj,
                           const nir_shader *nir,
                           const struct vk_shader_compile_info *info,
                           const struct hk_fs_key *key,
                           enum hk_feature_key features)
{
   struct hk_colours_job *job = hk_colours_job_create(dev, NULL);
   if (job == NULL)
      return;

   assert(nir->options ==
          hk_get_nir_options(dev->vk.physical, MESA_SHADER_FRAGMENT, NULL));

   struct blob blob;
   blob_init(&blob);
   hk_colours_write_inputs(&blob, nir, info, key, features);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      hk_colours_job_unref(job);
      return;
   }

   blob_finish_get_buffer(&blob, &job->inputs, &job->inputs_size);
   _mesa_blake3_compute(job->inputs, job->inputs_size, obj->colours_hash);
   obj->has_colours = true;
   obj->colours_job = job;

   struct disk_cache *cache = hk_colours_disk_cache(dev);
   if (cache != NULL) {
      cache_key entry;
      hk_colours_entry(cache, obj->colours_hash, true, entry);
      disk_cache_put(cache, entry, job->inputs, job->inputs_size, NULL);
   }
}

static void
hk_api_shader_free(struct hk_device *dev, struct hk_api_shader *obj,
                   const VkAllocationCallbacks *pAllocator)
{
   hk_foreach_variant(obj, shader) {
      hk_shader_destroy(dev, shader);
   }

   hk_ray_user_release(dev, &obj->ray_user);
   free(obj->debug_nir_dump);
   free(obj->debug_agx_dump);

   hk_colours_job_unref(obj->colours_job);
   util_queue_fence_destroy(&obj->ready);
   simple_mtx_destroy(&obj->later_lock);
   vk_shader_free(&dev->vk, pAllocator, &obj->vk);
}

void
hk_api_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                      const VkAllocationCallbacks *pAllocator)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   /* A pipeline destroyed while its stages compile waits for them */
   hk_api_shader_wait(obj);

   /* Not for the variant compiled after: it is not begun any more, or its
    * thread frees the shader, a pipeline's, allocated from the device's
    * allocator */
   struct hk_colours_job *job = obj->colours_job;
   if (job != NULL) {
      uint32_t state = p_atomic_xchg(&job->state, HK_COLOURS_DOOMED);

      if (state == HK_COLOURS_RUNNING)
         return;

      /* The queue may hold it for long yet */
      if (state == HK_COLOURS_WAITING) {
         free(job->inputs);
         job->inputs = NULL;
      }
   }

   hk_api_shader_free(dev, obj, pAllocator);
}

/* Compile a hardware mesh stage's variant; a shader the hardware path does
 * not cover keeps none (code_size 0) and draws as compute */
static VkResult
hk_compile_mesh_hw_variant(struct hk_device *dev,
                           const VkAllocationCallbacks *pAllocator,
                           struct vk_shader_compile_info *info, nir_shader *nir,
                           enum hk_feature_key features,
                           struct hk_shader *shader, mesa_shader_stage sw_stage)
{
   agx_preprocess_nir(nir);

   VkResult result = hk_compile_nir(dev, pAllocator, nir, info, NULL, features,
                                    shader, sw_stage, true, false, false, NULL);

   ralloc_free(nir);
   return result;
}

static void dump_shader_ir(
      struct hk_api_shader *obj, struct hk_shader* shader, nir_shader* nir,
      FILE *debug_nir_stream, FILE *debug_agx_stream);

/* hk_api_shader::dynamic_end: where a lower set's layout is not known, the
 * shader reads its start from the root (load_dynamic_buffer_start) and may reach
 * any
 */
static uint8_t
hk_dynamic_end(const struct vk_shader_compile_info *info)
{
   const uint32_t set_count = hk_uses_heaps(info) ? 0 : info->set_layout_count;
   uint32_t end = 0;
   bool known = true;

   for (uint32_t s = 0; s < set_count; s++) {
      if (info->set_layouts[s] == NULL) {
         known = false;
         continue;
      }

      uint32_t count = info->set_layouts[s]->dynamic_descriptor_count;
      if (count > 0 && !known)
         return HK_MAX_DYNAMIC_BUFFERS;

      end += count;
   }

   return MIN2(end, HK_MAX_DYNAMIC_BUFFERS);
}

/* A pipeline's tessellation control shader for its vertex shader's
 * HK_VS_VARIANT_TCS: its NIR ahead of any lowering, NULL for none, and the
 * hash of it that both shaders keep. A draw takes the variant only with the
 * control shader of the same hash: a shader from a cache, or bound beside
 * another pipeline's, may meet one linked otherwise.
 */
struct hk_tcs_pair {
   nir_shader *tcs;
   const struct vk_shader_compile_info *info;
   uint64_t id;
};

static struct hk_tcs_pair
hk_pair_tcs(struct hk_device *dev, uint32_t count,
            const struct vk_shader_compile_info *infos,
            const struct vk_graphics_pipeline_state *state)
{
   struct hk_tcs_pair pair = {0};

   if (dev->dev.params.gpu_generation < 15 || HK_PERF(dev, NOTESSMERGE))
      return pair;

   for (uint32_t i = 0; i + 1 < count; ++i) {
      if (infos[i].stage != MESA_SHADER_VERTEX ||
          infos[i + 1].stage != MESA_SHADER_TESS_CTRL)
         continue;

      const nir_shader *tcs = infos[i + 1].nir;

      /* Another patch size for good: no draw could use it */
      const uint8_t patch_size = hk_static_patch_size(state);
      if (patch_size && patch_size != tcs->info.tess.tcs_vertices_out)
         continue;

      struct blob blob;
      blake3_hash hash;

      blob_init(&blob);
      nir_serialize(&blob, tcs, true);

      if (!blob.out_of_memory) {
         _mesa_blake3_compute(blob.data, blob.size, hash);
         memcpy(&pair.id, hash, sizeof(pair.id));
         pair.tcs = nir_shader_clone(NULL, tcs);
         pair.info = &infos[i + 1];
      }

      blob_finish(&blob);
      break;
   }

   return pair;
}

static void
hk_lower_tcs(struct hk_device *dev, nir_shader *nir)
{
   /* With the hardware tessellator, every TCS also writes the levels where
    * the hardware reads them, for the draws that use it
    */
   if (HK_PERF(dev, HWTESS))
      NIR_PASS(_, nir, poly_nir_lower_tcs_hw_factors);

   NIR_PASS(_, nir, poly_nir_lower_tcs, true);

   /* A launch may put several patches in a workgroup
    * (hk_prerast_workgroup)
    */
   if (dev->dev.params.gpu_generation >= 15)
      NIR_PASS(_, nir, poly_nir_lower_tcs_any_workgroup);
}

/* tessmerge (G15, unless HK_PERFTEST=notessmerge): the pair's control shader
 * behind the vertex shader VS, with the vertex shader's attributes lowered:
 * what the one hands the other stays in registers and threadgroup memory
 * instead of going to memory and back (poly_nir_append_tcs). INFO, a copy,
 * gets what the program needs for both. Returns false, and leaves VS alone,
 * where they do not go together.
 */
static bool
hk_append_tcs(struct hk_device *dev, nir_shader *vs,
              struct vk_shader_compile_info *info,
              const struct hk_tcs_pair *pair)
{
   bool heaps = hk_uses_heaps(pair->info);

   if (hk_uses_heaps(info) != heaps ||
       (heaps && pair->info->embedded_sampler_count))
      return false;

   nir_shader *tcs = nir_shader_clone(NULL, pair->tcs);
   NIR_PASS(_, tcs, nir_opt_constant_folding);

   bool ok = poly_nir_can_append_tcs(vs, tcs);

   if (ok) {
      struct poly_tcs_inputs in;

      NIR_PASS(_, tcs, poly_nir_lower_tcs_inputs, &in);
      hk_lower_tcs(dev, tcs);
      NIR_PASS(_, vs, poly_nir_append_tcs, tcs, &in);
      NIR_PASS(_, vs, agx_nir_lower_shared_bitsize);

      info->set_layout_count =
         MAX2(info->set_layout_count, pair->info->set_layout_count);
   }

   ralloc_free(tcs);
   return ok;
}

/* RT_KERNEL: a ray-tracing pipeline's kernel, which hk_rt_pipeline.c runs as
 * the dispatcher when its stack passes what a thread can have, so its stack
 * is not refused here
 */
static VkResult
hk_compile_shader_any(struct hk_device *dev,
                      struct vk_shader_compile_info *info,
                      const struct vk_graphics_pipeline_state *state,
                      const struct vk_features *vk_features,
                      const VkAllocationCallbacks *pAllocator, bool rt_kernel,
                      const struct hk_tcs_pair *pair,
                      struct hk_api_shader **shader_out)
{
   VkResult result;
   enum hk_feature_key features = hk_make_feature_key(vk_features);

   /* We consume the NIR, regardless of success or failure */
   nir_shader *nir = info->nir;

   struct hk_api_shader *obj = hk_api_shader_alloc(dev, info->stage, pAllocator);

   if (obj == NULL) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   obj->dynamic_end = hk_dynamic_end(info);

   if (!nir->info.io_lowered) {
      hk_lower_nir(dev, nir, info, false, features);
   }

   mesa_shader_stage sw_stage = nir->info.stage;

   union hk_key key_tmp, *key = NULL;
   if (sw_stage == MESA_SHADER_FRAGMENT) {
      hk_populate_fs_key(&key_tmp.fs, hk_device_physical(dev), state);
      key = &key_tmp;

      nir->info.fs.uses_sample_shading |= key->fs.force_sample_shading;

      /* Force late-Z for Z/S self-deps. TODO: There's probably a less silly way
       * to do this.
       */
      if (key->fs.zs_self_dep) {
         nir_builder b =
            nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
         nir_discard_if(&b, nir_imm_false(&b));
         nir_progress(true, b.impl, nir_metadata_control_flow);
         nir->info.fs.uses_discard = true;
      }

      /* Its depth is the sample's under sample shading (the lowering below) */
      if (dev->dev.params.gpu_generation >= 15)
         NIR_PASS(_, nir, agx_nir_lower_stencil_only_g15);

      NIR_PASS(_, nir, agx_nir_lower_bary_coord);
      NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);

      /* AGX_G15_FS=centre: the pipeline's one sample is at the pixel centre,
       * so its centroid and interpolateAtSample inputs are the centre's,
       * which G15 iterates and projects as Apple's (agx_emit_load_vary)
       * where an off-centre input loads its coefficients and tests its plane
       * (agx_nir_lower_interpolation), as GL's one-sample programs do. Not
       * Honeykrisp's own shaders, which a draw at another count may run.
       */
      if (key->fs.one_sample && !nir->info.internal &&
          !nir->info.fs.uses_sample_shading &&
          dev->dev.params.gpu_generation >= 15 &&
          (agx_g15_fs() & AGX_G15_FS_CENTRE)) {
         const nir_lower_single_sampled_options lss_opts = {
            .lower_sample_mask_in = false,
         };
         NIR_PASS(_, nir, nir_lower_single_sampled, &lss_opts);
      }
   } else if (sw_stage == MESA_SHADER_VERTEX) {
      hk_populate_vs_key(&key_tmp.vs, state);
      key = &key_tmp;
   } else if (sw_stage == MESA_SHADER_TESS_CTRL) {
      obj->variants[0].info.tess.hw_factors = HK_PERF(dev, HWTESS);
      obj->variants[0].info.tess.tcs_id = pair ? pair->id : 0;
      hk_lower_tcs(dev, nir);
   } else if (sw_stage == MESA_SHADER_TASK) {
      NIR_PASS(_, nir, poly_nir_lower_task, &obj->variants[0].info.mesh);
      NIR_PASS(_, nir, hk_nir_lower_atomic64);
      agx_preprocess_nir(nir);
   }

   const bool dump_vk =
      info->internal_flags & VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA;

   size_t debug_agx_size = 0;
   char *debug_agx_buffer = NULL;
   FILE *debug_agx_stream = NULL;
   size_t debug_nir_size = 0;
   char *debug_nir_buffer = NULL;
   FILE *debug_nir_stream = NULL;

   if (dump_vk) {
      debug_agx_stream = open_memstream(&debug_agx_buffer, &debug_agx_size);
      debug_nir_stream = open_memstream(&debug_nir_buffer, &debug_nir_size);
   }

   /* Compile all variants up front */
   if (sw_stage == MESA_SHADER_GEOMETRY) {
      struct hk_shader *main_variant = hk_main_gs_variant(obj);
      struct hk_shader *count_variant = hk_count_gs_variant(obj);

      nir_shader *count = NULL, *rast = NULL, *rast_cons = NULL;
      nir_shader *pre_gs = NULL;

      /* Only the passthrough geometry shader rasterizes conservatively */
      bool conservative =
         nir->info.internal &&
         dev->vk.enabled_extensions.EXT_conservative_rasterization;

      poly_nir_lower_gs(nir, &count, &rast, conservative ? &rast_cons : NULL,
                        &pre_gs, &count_variant->info.gs);

      /* What 64-bit atomics the split left take G15's lock now, in each
       * variant that has them (the rasterization one keeps the shader's) */
      NIR_PASS(_, nir, hk_nir_lower_atomic64);
      if (count)
         NIR_PASS(_, count, hk_nir_lower_atomic64);
      NIR_PASS(_, rast, hk_nir_lower_atomic64);
      if (rast_cons)
         NIR_PASS(_, rast_cons, hk_nir_lower_atomic64);

      agx_preprocess_nir(count);
      agx_preprocess_nir(rast);
      agx_preprocess_nir(pre_gs);

      struct hk_shader *shader = &obj->variants[HK_GS_VARIANT_RAST];
      hk_lower_hw_vs(rast, shader, false, dev->dev.params.gpu_generation >= 15);
      shader->info.gs = count_variant->info.gs;
      main_variant->info.gs = count_variant->info.gs;

      struct hk_shader *cons_variant =
         &obj->variants[HK_GS_VARIANT_RAST_CONSERVATIVE];

      if (rast_cons) {
         agx_preprocess_nir(rast_cons);
         hk_lower_conservative_budget(rast_cons, cons_variant,
                                      &shader->info.uvs);
         hk_lower_hw_vs(rast_cons, cons_variant, false,
                        dev->dev.params.gpu_generation >= 15);
         cons_variant->info.gs = count_variant->info.gs;
      }

      struct {
         nir_shader *in;
         struct hk_shader *out;
      } variants[] = {
         {nir, hk_main_gs_variant(obj)},
         {pre_gs, hk_pre_gs_variant(obj)},
         {count, count_variant},
         {rast, &obj->variants[HK_GS_VARIANT_RAST]},
         {rast_cons, cons_variant},
      };

      for (unsigned v = 0; v < ARRAY_SIZE(variants); ++v) {
         if (variants[v].in) {
            result = hk_compile_nir(dev, pAllocator, variants[v].in, info, NULL,
                                    features, variants[v].out, sw_stage, true,
                                    false, false, NULL);

            if (result != VK_SUCCESS) {
               /* Each variant before v was freed once it compiled */
               for (unsigned w = v; w < ARRAY_SIZE(variants); ++w)
                  ralloc_free(variants[w].in);
               hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
               return result;
            }

            if (dump_vk) {
               dump_shader_ir(obj, variants[v].out, variants[v].in, debug_nir_stream, debug_agx_stream);
            }

            ralloc_free(variants[v].in);
         }
      }
   } else if (sw_stage == MESA_SHADER_MESH) {
      struct hk_shader *main_variant = &obj->variants[HK_MESH_VARIANT_MAIN];
      struct hk_shader *rast_variant = &obj->variants[HK_MESH_VARIANT_RAST];
      struct hk_shader *cons_variant =
         &obj->variants[HK_MESH_VARIANT_RAST_CONSERVATIVE];
      nir_shader *rast = NULL, *rast_cons = NULL;

      bool task = !(info->flags & VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT);
      bool multiview = state && state->mv && state->mv->view_mask;
      bool conservative = hk_may_rasterize_conservative(dev, state);

      /* The hardware variants too, from the shader before the compute
       * lowering: the mesh program and Metal's passthrough object program */
      if (hk_mesh_hw_enabled(dev)) {
         nir_shader *hw = nir_shader_clone(NULL, nir);
         struct hk_shader *variant = &obj->variants[HK_MESH_VARIANT_HW];

         if (hk_nir_lower_mesh_hw(hw, task, &variant->info.mesh_hw,
                                  &variant->info.uvs)) {
            result = hk_compile_mesh_hw_variant(dev, pAllocator, info, hw,
                                                features, variant, sw_stage);

            if (result == VK_SUCCESS) {
               result = hk_compile_mesh_hw_variant(
                  dev, pAllocator, info,
                  hk_build_mesh_hw_passthrough(nir->options, task), features,
                  &obj->variants[HK_MESH_VARIANT_HW_OBJECT], sw_stage);
            }

            if (result != VK_SUCCESS) {
               hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
               ralloc_free(nir);
               return result;
            }
         } else {
            ralloc_free(hw);
         }
      }

      NIR_PASS(_, nir, poly_nir_lower_mesh, task, multiview, &rast,
               conservative ? &rast_cons : NULL, &main_variant->info.mesh);

      /* The payload's atomics are global ones now: a 64-bit one other than
       * max or min takes the lock (G15 has no other native form) */
      NIR_PASS(_, nir, hk_nir_lower_atomic64);

      agx_preprocess_nir(nir);
      agx_preprocess_nir(rast);

      rast_variant->info.mesh = main_variant->info.mesh;
      hk_lower_hw_vs(rast, rast_variant,
                     main_variant->info.mesh.prim != MESA_PRIM_POINTS,
                     dev->dev.params.gpu_generation >= 15);

      if (rast_cons) {
         agx_preprocess_nir(rast_cons);
         hk_lower_conservative_budget(rast_cons, cons_variant,
                                      &rast_variant->info.uvs);
         hk_lower_hw_vs(rast_cons, cons_variant, true,
                        dev->dev.params.gpu_generation >= 15);
         cons_variant->info.mesh = main_variant->info.mesh;
      }

      struct {
         nir_shader *in;
         struct hk_shader *out;
      } variants[] = {
         {nir, main_variant},
         {rast, rast_variant},
         {rast_cons, cons_variant},
      };

      for (unsigned v = 0; v < ARRAY_SIZE(variants); ++v) {
         if (!variants[v].in)
            continue;

         result = hk_compile_nir(dev, pAllocator, variants[v].in, info, NULL,
                                 features, variants[v].out, sw_stage, true,
                                 false, false, NULL);

         if (result != VK_SUCCESS) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            ralloc_free(nir);
            ralloc_free(rast);
            ralloc_free(rast_cons);
            return result;
         }

         if (dump_vk) {
            dump_shader_ir(obj, variants[v].out, variants[v].in,
                           debug_nir_stream, debug_agx_stream);
         }
      }

      ralloc_free(nir);
      ralloc_free(rast);
      ralloc_free(rast_cons);
   } else if (sw_stage == MESA_SHADER_VERTEX ||
              sw_stage == MESA_SHADER_TESS_EVAL) {

      VkShaderStageFlags next_stage = info->next_stage_mask;

      /* Transform feedback and conservative rasterization are layered on top
       * of geometry shaders. If there is not a geometry shader in the
       * pipeline, we will compile a geometry shader for the purpose. Update
       * the next_stage mask accordingly.
       */
      if (nir->xfb_info != NULL || hk_may_rasterize_conservative(dev, state) ||
          (dev->dev.debug & AGX_DBG_PASSTHROUGH_GS)) {
         next_stage |= VK_SHADER_STAGE_GEOMETRY_BIT;
      }

      if (sw_stage == MESA_SHADER_VERTEX) {
         assert(
            !(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
            "Fixed-function attributes not used in Vulkan");

         NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
      }

      /* Fold constant offset srcs for IO. */
      NIR_PASS(_, nir, nir_opt_constant_folding);

      /* Only compile the software variant if we might use this shader with
       * geometry/tessellation. We need to compile the hardware variant
       * unconditionally to handle the VS -> null FS case, which does not
       * require setting the FRAGMENT bit.
       */
      bool compile_sw =
         next_stage & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                       VK_SHADER_STAGE_GEOMETRY_BIT);

      /* G15's hardware tessellator runs the TES as a hardware vertex shader
       * of its own. The domain and points mode may be the TCS's alone, which
       * the draw checks.
       */
      bool compile_hw_tess =
         sw_stage == MESA_SHADER_TESS_EVAL && HK_PERF(dev, HWTESS) &&
         !nir->info.tess.point_mode &&
         nir->info.tess._primitive_mode != TESS_PRIMITIVE_ISOLINES;

      /* The control shader behind the vertex shader, in one program */
      bool compile_tcs =
         sw_stage == MESA_SHADER_VERTEX && compile_sw && pair && pair->tcs;

      unsigned last_variant = compile_hw_tess ? HK_TES_VARIANT_HW_TESS
                              : compile_tcs   ? HK_VS_VARIANT_TCS
                              : compile_sw    ? HK_VS_VARIANT_SW
                                              : HK_VS_VARIANT_HW;

      for (unsigned v = 0; v < hk_num_variants(sw_stage); ++v) {
         if (v == HK_VS_VARIANT_SW && !compile_sw)
            continue;

         bool with_tcs =
            sw_stage == MESA_SHADER_VERTEX && v == HK_VS_VARIANT_TCS;
         bool hw_tess =
            sw_stage == MESA_SHADER_TESS_EVAL && v == HK_TES_VARIANT_HW_TESS;

         if ((with_tcs && !compile_tcs) || (hw_tess && !compile_hw_tess))
            continue;

         struct hk_shader *shader = &obj->variants[v];
         bool hw = v == HK_VS_VARIANT_HW || hw_tess;
         bool last = v == last_variant;

         /* Each variant gets its own NIR. To save an extra clone, we use the
          * original NIR for the last variant that is compiled, so that it is
          * freed exactly once, as that variant's clone.
          */
         nir_shader *clone = last ? nir : nir_shader_clone(NULL, nir);

         /* The attributes a vertex shader reads. A TES's inputs are the TCS's
          * outputs, which poly_nir_lower_tes lowers: the offset of one may
          * be indirect, which this pass does not take.
          */
         if (sw_stage == MESA_SHADER_VERTEX) {
            NIR_PASS(_, clone, agx_nir_gather_vs_inputs,
                     shader->info.vs.attrib_components_read);
         }

         if (sw_stage == MESA_SHADER_VERTEX) {
            shader->info.vs.use_prolog = !(key && key->vs.skip_prolog);
            shader->info.vs.attribs_read =
               nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;

            if (shader->info.vs.use_prolog) {
               /* G15 only takes a slot past the registers' (its stack) */
               unsigned vin_stack_B = 0;
               NIR_PASS(
                  _, clone, agx_nir_lower_vs_input_to_prolog,
                  dev->dev.params.gpu_generation >= 15 ? &vin_stack_B : NULL);
               shader->info.vs.vin_stack_B = vin_stack_B;
            } else {
               /* key->vs.attribs holds the 32 locations
                * (agx_fill_velem_keys): the read ones go to the shader's
                * slots in order, as nir_recompute_io_bases compacted them,
                * a location past 15 or one the vertex input does not
                * describe included.
                */
               struct agx_velem_key attribs[AGX_MAX_ATTRIBS] = {0};
               unsigned slot = 0;
               u_foreach_bit64(a, shader->info.vs.attribs_read) {
                  if (a >= ARRAY_SIZE(key->vs.attribs) ||
                      slot >= ARRAY_SIZE(attribs))
                     break;

                  attribs[slot++] = key->vs.attribs[a];
               }

               struct agx_robustness agx_rs = {
                  .soft_fault = agx_has_soft_fault(&dev->dev),

                  /* Correctly handling GPL + pipeline-robustness requires
                   * runtime changes, and I don't care enough to optimize this.
                   */
                  .level = AGX_ROBUSTNESS_D3D,
               };

               agx_nir_lower_vbo(clone, attribs, agx_rs,
                                 !key->vs.static_strides);

               unsigned nr = DIV_ROUND_UP(
                  BITSET_LAST_BIT(shader->info.vs.attrib_components_read), 4);
               agx_nir_lower_non_monolithic_uniforms(clone, nr);
            }
         }

         struct vk_shader_compile_info vinfo = *info;

         if (with_tcs && !hk_append_tcs(dev, clone, &vinfo, pair)) {
            memset(&shader->info, 0, sizeof(shader->info));
            ralloc_free(clone);
            continue;
         }

         /* hk_compile_nir does not free the NIR, even on failure */
         result =
            hk_compile_nir(dev, pAllocator, clone, &vinfo, key, features,
                           shader, sw_stage, hw, hw_tess, false, nir->xfb_info);

         /* The two programs do without it (a stack past what a thread has) */
         if (with_tcs && result != VK_SUCCESS) {
            hk_shader_destroy(dev, shader);
            memset(shader, 0, sizeof(*shader));
            ralloc_free(clone);
            continue;
         }

         if (with_tcs)
            shader->info.vs.tcs_id = pair->id;

         if (result != VK_SUCCESS) {
            ralloc_free(clone);
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);

            /* For the last variant, clone is nir and was freed above */
            if (!last)
               ralloc_free(nir);

            return result;
         }


         if (dump_vk) {
            dump_shader_ir(obj, shader, clone, debug_nir_stream, debug_agx_stream);
         }

         ralloc_free(clone);
      }
   } else {
      struct hk_shader *shader = sw_stage == MESA_SHADER_FRAGMENT
                                    ? hk_main_fs_variant(obj)
                                    : hk_only_variant(obj);

      if (sw_stage == MESA_SHADER_FRAGMENT && key->fs.in_main &&
          hk_fs_may_have_colours(nir)) {
         hk_api_shader_init_colours(dev, obj, nir, info, &key->fs, features);
      }

      /* hk_compile_nir does not free the NIR, even on failure */
      result = hk_compile_nir(dev, pAllocator, nir, info, key, features, shader,
                              sw_stage, true, false, rt_kernel, NULL);
      if (result != VK_SUCCESS) {
         ralloc_free(nir);
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }

      if (dump_vk) {
         dump_shader_ir(obj, shader, nir, debug_nir_stream, debug_agx_stream);
      }

      ralloc_free(nir);

      /* A G15 compute program's stack is what its entry program's specTPR
       * word count can say, as a graphics one's (hk_compile_nir)
       */
      if (sw_stage == MESA_SHADER_COMPUTE && !rt_kernel &&
          dev->dev.params.gpu_generation >= 15 &&
          shader->b.info.stack_size > AGX_ESL_MAX_STACK_B) {
         result = vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "the compute program's stack takes %u B of the %u "
                            "a thread can have",
                            shader->b.info.stack_size, AGX_ESL_MAX_STACK_B);
         if (dump_vk) {
            fclose(debug_agx_stream);
            fclose(debug_nir_stream);
            free(debug_agx_buffer);
            free(debug_nir_buffer);
         }
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (dump_vk) {
      fflush(debug_agx_stream);
      fclose(debug_agx_stream);
      obj->debug_agx_dump = debug_agx_buffer;
      fflush(debug_nir_stream);
      fclose(debug_nir_stream);
      obj->debug_nir_dump = debug_nir_buffer;
   }

   *shader_out = obj;
   return VK_SUCCESS;
}

VkResult
hk_compile_shader(struct hk_device *dev, struct vk_shader_compile_info *info,
                  const struct vk_graphics_pipeline_state *state,
                  const struct vk_features *vk_features,
                  const VkAllocationCallbacks *pAllocator,
                  const struct hk_tcs_pair *pair,
                  struct hk_api_shader **shader_out)
{
   return hk_compile_shader_any(dev, info, state, vk_features, pAllocator,
                                false, pair, shader_out);
}

static void
nir_opts(nir_shader *nir, void *data)
{
   /* A pass runs again only once another has changed the shader */
   struct set *skip = _mesa_pointer_set_create(NULL);
   bool progress;

   do {
      progress = false;

      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_loop);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_remove_phis);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);

      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_if, 0);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dead_cf);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_cse);

      NIR_LOOP_PASS(progress, skip, nir, nir_opt_peephole_select,
                    &(nir_opt_peephole_select_options){
                       .limit = agx_g15_if_limit(),
                       .expensive_alu_ok = true,
                       .discard_ok = true,
                    });

      NIR_LOOP_PASS(progress, skip, nir, nir_opt_phi_precision);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);

      NIR_LOOP_PASS(progress, skip, nir, nir_opt_undef);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_loop_unroll);
   } while (progress);

   _mesa_set_destroy(skip, NULL);
}

/* A pipeline's stages are compiled beside each other once linked: an
 * application that creates its pipelines on one thread (Elden Ring's startup
 * set) otherwise waits for each stage in turn. hk_compile_shader is already
 * called from several threads at once by applications that compile in
 * parallel, so a stage is safe on another thread. Four threads take a
 * pipeline's stages but the last, which the calling thread compiles meanwhile;
 * a stage that finds them all busy is compiled on the calling thread, so
 * applications that compile on many threads themselves do not queue behind
 * them. So is one that no thread took: exit() ends the queue's threads, and a
 * thread of the application's may still create pipelines.
 */
#define HK_COMPILE_THREADS 4

struct hk_compile_job {
   struct hk_device *dev;
   struct vk_shader_compile_info *info;
   const struct vk_graphics_pipeline_state *state;
   const struct vk_features *features;
   const VkAllocationCallbacks *pAllocator;
   const struct hk_tcs_pair *pair;
   struct hk_api_shader **out;
   struct util_queue_fence fence;
   bool queued, done;
   VkResult result;
};

static void
hk_compile_queue_init(const void *data)
{
   struct hk_device *dev = (struct hk_device *)data;

   dev->compile.ok =
      util_queue_init(&dev->compile.queue, "hk_compile", 32,
                      HK_COMPILE_THREADS,
                      UTIL_QUEUE_INIT_RESIZE_IF_FULL |
                         UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY,
                      NULL);
}

/* A game under FEX runs with the CPU's total store order (x86's), and a thread
 * started from one of its threads takes that over. The compiler is arm64 code
 * for arm64's own order: its workers go back to it, which costs up to 3 % less.
 * Only for the two libraries that such games come through: a sandboxed process
 * (Chromium's GPU process) may be killed for a prctl its filter does not know.
 */
static void
hk_worker_memory_order(struct hk_device *dev)
{
#if defined(__linux__) && DETECT_ARCH_AARCH64
   static thread_local bool done;

   if (done)
      return;
   done = true;

   const char *engine = dev->vk.physical->instance->app_info.engine_name;
   if (engine == NULL || (strcmp(engine, "DXVK") && strcmp(engine, "vkd3d")))
      return;

   /* A kernel without them answers EINVAL and has no other order to leave */
   const int get = 0x6d4d444c /* PR_GET_MEM_MODEL */;
   int before = prctl(get, 0, 0, 0, 0);
   prctl(0x4d4d444c /* PR_SET_MEM_MODEL */, 0 /* the default */, 0, 0, 0);

   if (unlikely(dev->dev.debug & AGX_DBG_PERF)) {
      fprintf(stderr, "hk: a compile worker's memory order: %d, was %d\n",
              prctl(get, 0, 0, 0, 0), before);
   }
#endif
}

static void
hk_compile_job_run(struct hk_compile_job *job)
{
   job->result =
      hk_compile_shader(job->dev, job->info, job->state, job->features,
                        job->pAllocator, job->pair, job->out);
   job->done = true;
}

static void
hk_compile_job_execute(void *data, UNUSED void *gdata, UNUSED int thread_index)
{
   struct hk_compile_job *job = data;

   hk_worker_memory_order(job->dev);
   hk_compile_job_run(job);
   p_atomic_dec(&job->dev->compile.busy);
}

/* A generic varying's store (hk_drops_varyings) */
static bool
hk_drop_varying(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_store_per_view_output)
      return false;

   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   if ((loc < VARYING_SLOT_VAR0 || loc > VARYING_SLOT_VAR31) &&
       loc < VARYING_SLOT_VAR0_16BIT)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/* SERIAL keeps every stage on the calling thread (a pool job's) */
static VkResult
hk_compile_shaders_now(struct hk_device *dev, uint32_t shader_count,
                       struct vk_shader_compile_info *infos,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *features,
                       const VkAllocationCallbacks *pAllocator,
                       struct vk_shader **shaders_out, bool serial)
{
   /* The runtime compiles ray-tracing stages one by one, without
    * get_rt_group_linking
    */
   if (shader_count > 0 && mesa_shader_stage_is_rt(infos[0].stage)) {
      return hk_compile_rt_stages(dev, shader_count, infos, pAllocator,
                                  shaders_out);
   }

   nir_shader *shaders[shader_count];
   bool mesh = false;

   /* Lower shaders, notably lowering I/O. This is a prerequisite for
    * intershader optimization.
    */
   for (uint32_t i = 0; i < shader_count; i++) {
      const struct vk_shader_compile_info *info = &infos[i];
      /* TODO: Multiview with ESO */
      const bool is_multiview = state && state->mv->view_mask != 0;
      enum hk_feature_key hk_features = hk_make_feature_key(features);
      nir_shader *nir = info->nir;

      mesh |= nir->info.stage == MESA_SHADER_MESH;

      /* As NVK: after a mesh shader these inputs are per-primitive, which
       * nir_opt_varyings needs both sides to agree on.
       */
      if (nir->info.stage == MESA_SHADER_FRAGMENT && mesh) {
         nir_foreach_shader_in_variable(var, nir) {
            if (var->data.location == VARYING_SLOT_PRIMITIVE_ID ||
                var->data.location == VARYING_SLOT_VIEWPORT ||
                var->data.location == VARYING_SLOT_LAYER)
               var->data.per_primitive = true;
         }
      }

      /* A captured stage prints its own NIR, names included */
      if (info->internal_flags &
          VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA) {
         hk_lower_nir(dev, nir, info, is_multiview, hk_features);
      } else {
         nir = hk_lower_nir_cached(dev, nir, info, is_multiview, hk_features);
         infos[i].nir = nir;
      }

      if (nir->xfb_info) {
         /* Fold constant offset srcs for IO. */
         NIR_PASS(_, nir, nir_opt_constant_folding);

         nir_io_add_intrinsic_xfb_info(nir);
      }

      shaders[i] = nir;
   }

   /* With no fragment shader the last vertex stage's varyings have no
    * reader: their stores go, and what computed them only for those */
   nir_shader *last = shader_count ? shaders[shader_count - 1] : NULL;
   bool unread = hk_drops_varyings(dev->perftest, state);
   if (last &&
       (last->info.stage == MESA_SHADER_VERTEX ||
        last->info.stage == MESA_SHADER_TESS_EVAL) &&
       !last->xfb_info && unread &&
       nir_shader_intrinsics_pass(last, hk_drop_varying,
                                  nir_metadata_control_flow, NULL)) {
      nir_opts(last, NULL);
      nir_shader_gather_info(last, nir_shader_get_entrypoint(last));
   }

   nir_opt_varyings_bulk(shaders, shader_count, true, UINT32_MAX, UINT32_MAX,
                         nir_opts, NULL, NULL);

   /* A fragment shader without a geometry shader before it reads the primitive
    * ID one would have been given, after tessellation the patch's index: the
    * hardware's own counts the tessellated primitives.
    */
   for (uint32_t i = 0; i < shader_count; i++) {
      if (shaders[i]->info.stage != MESA_SHADER_TESS_EVAL)
         continue;

      nir_shader *next = i + 1 < shader_count ? shaders[i + 1] : NULL;
      VkShaderStageFlags mask = infos[i].next_stage_mask;

      if (next ? next->info.stage == MESA_SHADER_FRAGMENT &&
                    (next->info.inputs_read & VARYING_BIT_PRIMITIVE_ID)
               : (mask & VK_SHADER_STAGE_FRAGMENT_BIT) && !unread)
         poly_nir_tes_write_primitive_id(shaders[i]);

      /* Nor does poly_nir_lower_tes write one for a geometry shader that
       * cannot follow */
      if (!next && !(mask & VK_SHADER_STAGE_GEOMETRY_BIT))
         shaders[i]->info.next_stage = MESA_SHADER_FRAGMENT;
   }

   struct hk_tcs_pair pair = hk_pair_tcs(dev, shader_count, infos, state);

   if (shader_count > 1 && !serial && !HK_PERF(dev, SERIALCOMPILE)) {
      util_call_once_data(&dev->compile.once, hk_compile_queue_init, dev);

      if (dev->compile.ok) {
         struct hk_compile_job jobs[shader_count];
         VkResult result = VK_SUCCESS;

         /* The last stage (the fragment shader, usually the largest) stays on
          * this thread, the others go to the queue while it has room */
         for (uint32_t i = 0; i < shader_count; i++) {
            jobs[i] = (struct hk_compile_job){
               .dev = dev,
               .info = &infos[i],
               .state = state,
               .features = features,
               .pAllocator = pAllocator,
               .pair = &pair,
               .out = (struct hk_api_shader **)&shaders_out[i],
            };

            if (i + 1 < shader_count &&
                p_atomic_inc_return(&dev->compile.busy) <= HK_COMPILE_THREADS) {
               jobs[i].queued = true;
               util_queue_fence_init(&jobs[i].fence);
               util_queue_add_job(&dev->compile.queue, &jobs[i], &jobs[i].fence,
                                  hk_compile_job_execute, NULL, 0);
            } else if (i + 1 < shader_count) {
               p_atomic_dec(&dev->compile.busy);
            }
         }

         for (uint32_t i = 0; i < shader_count; i++) {
            if (!jobs[i].queued)
               hk_compile_job_run(&jobs[i]);
         }

         for (uint32_t i = 0; i < shader_count; i++) {
            if (jobs[i].queued) {
               util_queue_fence_wait(&jobs[i].fence);
               util_queue_fence_destroy(&jobs[i].fence);

               if (!jobs[i].done)
                  hk_compile_job_run(&jobs[i]);
            }

            if (jobs[i].result != VK_SUCCESS && result == VK_SUCCESS)
               result = jobs[i].result;
         }

         /* Each stage consumed its NIR: on a failure, destroy the ones built */
         if (result != VK_SUCCESS) {
            for (uint32_t i = 0; i < shader_count; i++) {
               if (jobs[i].result == VK_SUCCESS)
                  hk_api_shader_destroy(&dev->vk, shaders_out[i], pAllocator);
            }

            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         }

         ralloc_free(pair.tcs);
         return result;
      }
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      VkResult result =
         hk_compile_shader(dev, &infos[i], state, features, pAllocator, &pair,
                           (struct hk_api_shader **)&shaders_out[i]);
      if (result != VK_SUCCESS) {
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            hk_api_shader_destroy(&dev->vk, shaders_out[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < shader_count; j++)
            ralloc_free(infos[j].nir);

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         ralloc_free(pair.tcs);
         return result;
      }
   }

   ralloc_free(pair.tcs);
   return VK_SUCCESS;
}

/* A graphics pipeline's stages compile on the device's pool after its creation
 * returns: an application that creates its pipelines on one thread (Elden
 * Ring's startup set, 8,825 pipelines) otherwise waits for each in turn, and
 * Elden Ring letterboxes only once its set is created. The objects returned
 * are allocated now and filled by the job; each reader of their variants
 * waits for it (hk_api_shader_wait: binding, serializing, the executables'
 * queries, destroying), and the runtime's disk cache takes a shader once it is
 * compiled (put_when_compiled). The queue holds as many jobs waiting as it has
 * threads: a full queue makes the creating thread wait, which bounds the
 * memory the jobs hold. The inputs that outlive the call only as the pipeline's
 * (its state, robustness, set layouts, samplers) are copied or referenced.
 *
 * A reader compiles a job that no worker has begun itself: it does not wait for
 * the jobs before it, nor for a worker that never comes (exit() ends the
 * queue's threads and drops its jobs, and a destructor of the application's
 * that runs after may still destroy a pipeline).
 */
static bool hk_api_shader_serialize_compiled(struct vk_device *vk_dev,
                                             struct hk_api_shader *obj,
                                             struct blob *blob);

struct hk_later_job {
   struct hk_device *dev;

   /* The queue's, and that of each reader that may compile it. A shader's
    * pointer (hk_api_shader::later_job) needs none: the thread that compiles,
    * which holds one, clears it. */
   uint32_t refs;

   /* A thread has it: only the first compiles */
   uint32_t begun;

   uint32_t count;
   struct vk_shader_compile_info infos[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES];
   struct vk_pipeline_robustness_state rs[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES];
   VkPushConstantRange push[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES];
   struct vk_sampler_state *samplers[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES];
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *set_layouts[MESA_VK_MAX_DESCRIPTOR_SETS];
   struct vk_graphics_pipeline_state state;
   void *state_mem;
   struct hk_api_shader *out[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES];
};

/* Enough to be done with a game's set of pipelines (some 1,300 of Cyberpunk
 * 2077's blend) seconds after it, few enough to leave its frames the cores */
#define HK_COLOURS_THREADS 4

static void
hk_colours_queue_init(const void *data)
{
   struct hk_device *dev = (struct hk_device *)data;

   dev->colours.ok =
      util_queue_init(&dev->colours.queue, "hk_colours", 256,
                      HK_COLOURS_THREADS,
                      UTIL_QUEUE_INIT_RESIZE_IF_FULL |
                         UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY |
                         UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY,
                      NULL);
}

/* Started by the application's thread, ahead of any other that uses it: a queue
 * is made under the lock with which exit() waits for the other queues' threads
 */
static void
hk_colours_start(struct hk_device *dev)
{
   if (HK_PERF(dev, BLENDMAIN))
      util_call_once_data(&dev->colours.once, hk_colours_queue_init, dev);
}

/* A key of the draws' so far that the variant matches and that has no link of
 * the variant's among those built. Under linked.lock.
 */
static bool
hk_colours_next_key(const struct hk_shader *shader,
                    const struct hk_shader *colours,
                    const struct hk_linked_shader *links,
                    struct hk_fast_link_key_fs *key)
{
   hash_table_foreach(shader->linked.ht, entry) {
      const struct hk_linked_shader *link = links;

      while (link && memcmp(link->key, entry->key, sizeof(*key)))
         link = link->next;

      if (!link && hk_fs_colours_match(shader, colours, entry->key)) {
         memcpy(key, entry->key, sizeof(*key));
         return true;
      }
   }

   return false;
}

/* What the hardware is told of a program's colours: whether it hides earlier
 * work and needs what is behind it, and which components it writes */
static inline bool
hk_links_tell_the_same(const struct agx_linked_shader *a,
                       const struct agx_linked_shader *b)
{
   agx_unpack(NULL, &a->fragment_control, FRAGMENT_CONTROL, x);
   agx_unpack(NULL, &b->fragment_control, FRAGMENT_CONTROL, y);

   return x.pass_type == y.pass_type &&
          x.tag_write_disable == y.tag_write_disable && a->no_op == b->no_op &&
          a->tib_written == b->tib_written &&
          a->writes_memory == b->writes_memory;
}

/* The variant, in its place beside the main one, is there for the draws. The
 * links the draws so far made for its colour state give their places to links of
 * the variant, but live as long as the shader: command buffers hold them. The
 * new ones are built without the lock, which a draw takes and this thread, of
 * the lowest priority, may lose the CPU with.
 */
static void
hk_shader_publish_colours(struct hk_device *dev, struct hk_api_shader *obj)
{
   struct hk_shader *shader = hk_main_fs_variant(obj);
   struct hk_shader *colours = &obj->variants[HK_FS_VARIANT_COLOURS];
   struct hk_linked_shader *links = NULL;
   struct hk_fast_link_key_fs key;

   simple_mtx_lock(&shader->linked.lock);
   while (hk_colours_next_key(shader, colours, links, &key)) {
      simple_mtx_unlock(&shader->linked.lock);

      struct hk_linked_shader *link = hk_link_fs(dev, shader, colours, &key);
      link->next = links;
      links = link;

      simple_mtx_lock(&shader->linked.lock);
   }

   while (links) {
      struct hk_linked_shader *link = links;
      struct hash_entry *entry =
         _mesa_hash_table_search(shader->linked.ht, link->key);
      struct hk_linked_shader *old = entry->data;

      links = link->next;
      link->next = NULL;
      assert(hk_links_tell_the_same(&old->b, &link->b));
      entry->key = link->key;
      entry->data = link;

      if (p_atomic_read(&shader->linked.last) == old)
         p_atomic_set(&shader->linked.last, link);

      old->next = shader->linked.retired;
      shader->linked.retired = old;
   }

   shader->linked.colours = colours;
   simple_mtx_unlock(&shader->linked.lock);
}

static VkResult hk_deserialize_shader(struct hk_device *dev,
                                      struct blob_reader *blob,
                                      struct hk_shader *shader);
static void hk_shader_serialize(struct vk_device *vk_dev,
                                const struct hk_shader *shader,
                                struct blob *blob);

/* The variant from the disk cache: false where it is not there, code_size 0
 * where it says there is none */
static bool
hk_colours_load(struct hk_device *dev, const blake3_hash hash,
                struct hk_shader *shader)
{
   struct disk_cache *cache = hk_colours_disk_cache(dev);
   if (cache == NULL)
      return false;

   cache_key entry;
   size_t size;
   hk_colours_entry(cache, hash, false, entry);
   void *data = disk_cache_get(cache, entry, &size);
   if (data == NULL)
      return false;

   struct blob_reader blob;
   blob_reader_init(&blob, data, size);

   bool ok = true;
   if (blob_read_uint8(&blob) &&
       hk_deserialize_shader(dev, &blob, shader) != VK_SUCCESS) {
      hk_shader_destroy(dev, shader);
      memset(shader, 0, sizeof(*shader));
      ok = false;
   }

   free(data);
   return ok;
}

static void
hk_colours_store(struct hk_device *dev, const blake3_hash hash,
                 const struct hk_shader *shader)
{
   struct disk_cache *cache = hk_colours_disk_cache(dev);
   if (cache == NULL)
      return;

   struct blob blob;
   blob_init(&blob);
   blob_write_uint8(&blob, shader->code_size != 0);
   if (shader->code_size)
      hk_shader_serialize(&dev->vk, shader, &blob);

   if (!blob.out_of_memory) {
      cache_key entry;
      hk_colours_entry(cache, hash, false, entry);
      disk_cache_put(cache, entry, blob.data, blob.size, NULL);
   }

   blob_finish(&blob);
}

/* Bring the variant to its shader, from the disk cache or compiled. Of the two
 * that may have the shader, one that finds the other there does not touch it.
 */
static void
hk_colours_job_run(struct hk_colours_job *job)
{
   if (p_atomic_cmpxchg(&job->state, HK_COLOURS_WAITING, HK_COLOURS_RUNNING) !=
       HK_COLOURS_WAITING)
      return;

   struct hk_device *dev = job->dev;
   struct hk_api_shader *obj = job->obj;
   struct hk_shader *shader = &obj->variants[HK_FS_VARIANT_COLOURS];
   bool store = false;

   /* No draw reads the variant before it is published */
   if (!hk_colours_load(dev, obj->colours_hash, shader)) {
      struct disk_cache *cache = hk_colours_disk_cache(dev);

      if (job->inputs == NULL && cache != NULL) {
         cache_key entry;
         hk_colours_entry(cache, obj->colours_hash, true, entry);
         job->inputs = disk_cache_get(cache, entry, &job->inputs_size);
      }

      if (job->inputs != NULL) {
         store = hk_colours_compile(dev, job->inputs, job->inputs_size,
                                    shader) == VK_SUCCESS;
         if (!store) {
            hk_shader_destroy(dev, shader);
            memset(shader, 0, sizeof(*shader));
         }
      }
   }

   if (shader->code_size)
      hk_shader_publish_colours(dev, obj);

   if (store)
      hk_colours_store(dev, obj->colours_hash, shader);

   /* The shader keeps the job, not what it compiled from */
   free(job->inputs);
   job->inputs = NULL;

   if (p_atomic_cmpxchg(&job->state, HK_COLOURS_RUNNING, HK_COLOURS_DONE) ==
       HK_COLOURS_DOOMED)
      hk_api_shader_free(dev, obj, &dev->vk.alloc);
}

static void
hk_colours_job_execute(void *data, UNUSED void *gdata, UNUSED int thread_index)
{
   struct hk_colours_job *job = data;

   hk_worker_memory_order(job->dev);
   hk_colours_job_run(job);
   hk_colours_job_unref(job);
}

/* Not by the inputs' size: past 256 MB of them the queue would make a thread
 * that adds one wait */
static void
hk_colours_queue_job(struct hk_device *dev, struct hk_colours_job *job)
{
   util_queue_add_job(&dev->colours.queue, job, NULL, hk_colours_job_execute,
                      NULL, 0);
}

/* The shader is in its place, and nobody else has it yet: its job goes to the
 * threads, behind every pipeline (the lowest priority alone leaves a variant the
 * second thread of a core that compiles one, and the time until they are all
 * ready grew by a third and more), or is done here where nothing is to come
 * later.
 */
static void
hk_api_shader_start_colours(struct hk_device *dev, struct hk_api_shader *obj)
{
   struct hk_colours_job *job = obj->colours_job;

   if (job == NULL)
      return;

   job->obj = obj;

   if (HK_PERF(dev, SYNCCOMPILE) || !dev->colours.ok) {
      hk_colours_job_run(job);
      return;
   }

   p_atomic_inc(&job->refs);

   simple_mtx_lock(&dev->later.lock);
   bool parked = dev->later.pending > 0;
   if (parked)
      list_addtail(&job->link, &dev->later.parked);
   simple_mtx_unlock(&dev->later.lock);

   if (!parked)
      hk_colours_queue_job(dev, job);
}

/* A pipeline is compiled: with none left, what is parked goes to the threads */
static void
hk_later_done(struct hk_device *dev)
{
   struct list_head parked;
   list_inithead(&parked);

   simple_mtx_lock(&dev->later.lock);
   assert(dev->later.pending > 0);
   if (--dev->later.pending == 0) {
      list_splicetail(&dev->later.parked, &parked);
      list_inithead(&dev->later.parked);
   }
   simple_mtx_unlock(&dev->later.lock);

   list_for_each_entry_safe(struct hk_colours_job, job, &parked, link) {
      list_del(&job->link);
      hk_colours_queue_job(dev, job);
   }
}

static void
hk_later_queue_init(const void *data)
{
   struct hk_device *dev = (struct hk_device *)data;
   int threads = debug_get_num_option(
      "HK_LATER_THREADS", MAX2(util_get_cpu_caps()->nr_cpus - 2, 1));

   /* u_queue starts one thread and adds the others from the thread that
    * queues a job, which a game may pin (Elden Ring pins the one creating its
    * pipelines to a core): each worker takes the process's CPUs instead */
   dev->later.ok = threads > 0 &&
                   util_queue_init(&dev->later.queue, "hk_later", threads,
                                   threads,
                                   UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY,
                                   NULL);
}

/* An hk_shader holds no pointer to itself or to its api shader: the
 * variants move by copy */
static void
hk_api_shader_take(struct hk_device *dev, struct hk_api_shader *obj,
                   struct hk_api_shader *built)
{
   obj->is_passthrough = built->is_passthrough;
   obj->dynamic_end = built->dynamic_end;
   obj->has_colours = built->has_colours;
   memcpy(obj->colours_hash, built->colours_hash, sizeof(obj->colours_hash));
   obj->colours_job = built->colours_job;
   obj->debug_nir_dump = built->debug_nir_dump;
   obj->debug_agx_dump = built->debug_agx_dump;
   memcpy(obj->variants, built->variants,
          sizeof(struct hk_shader) * hk_num_variants(obj->vk.stage));

   util_queue_fence_destroy(&built->ready);
   simple_mtx_destroy(&built->later_lock);
   vk_shader_free(&dev->vk, NULL, &built->vk);
}

/* The shader is compiled: it goes to the disk cache the runtime gave it, then
 * its readers go on */
static void
hk_api_shader_compiled(struct hk_device *dev, struct hk_api_shader *obj)
{
   simple_mtx_lock(&obj->later_lock);
   obj->later_job = NULL;
   struct disk_cache *disk_cache = obj->disk_cache;
   obj->disk_cache = NULL;
   simple_mtx_unlock(&obj->later_lock);

   if (disk_cache != NULL && obj->result == VK_SUCCESS) {
      struct blob blob;
      blob_init(&blob);

      if (hk_api_shader_serialize_compiled(&dev->vk, obj, &blob) &&
          !blob.out_of_memory)
         disk_cache_put(disk_cache, obj->disk_key, blob.data, blob.size, NULL);

      blob_finish(&blob);
   }

   /* Ahead of the readers, one of which may destroy it */
   if (obj->result == VK_SUCCESS)
      hk_api_shader_start_colours(dev, obj);

   util_queue_fence_signal(&obj->ready);
}

/* Compile the job's shaders, unless another thread has it: then false. Each is
 * its readers' as soon as it is compiled: they may destroy it.
 */
static bool
hk_later_job_run(struct hk_later_job *job)
{
   struct hk_device *dev = job->dev;
   struct vk_shader *built[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES];

   if (p_atomic_xchg(&job->begun, 1))
      return false;

   VkResult result =
      hk_compile_shaders_now(dev, job->count, job->infos, &job->state,
                             &dev->vk.enabled_features, NULL, built, true);

   for (uint32_t i = 0; i < job->count; i++) {
      struct hk_api_shader *obj = job->out[i];

      if (result == VK_SUCCESS) {
         hk_api_shader_take(dev, obj,
                            container_of(built[i], struct hk_api_shader, vk));
      } else {
         mesa_loge("hk: a pipeline's %s shader failed to compile after its "
                   "creation returned (%d)",
                   _mesa_shader_stage_to_string(obj->vk.stage), result);
      }

      obj->result = result;
      hk_api_shader_compiled(dev, obj);
   }

   hk_later_done(dev);
   return true;
}

static void
hk_later_job_unref(struct hk_later_job *job)
{
   struct hk_device *dev = job->dev;

   if (!p_atomic_dec_zero(&job->refs))
      return;

   for (uint32_t i = 0; i < job->set_layout_count; i++) {
      if (job->set_layouts[i])
         vk_descriptor_set_layout_unref(&dev->vk, job->set_layouts[i]);
   }

   for (uint32_t i = 0; i < job->count; i++)
      free(job->samplers[i]);

   vk_free(&dev->vk.alloc, job->state_mem);
   free(job);
}

static void
hk_later_job_execute(void *data, UNUSED void *gdata, UNUSED int thread_index)
{
   struct hk_later_job *job = data;

   hk_worker_memory_order(job->dev);
   hk_later_job_run(job);
   hk_later_job_unref(job);
}

/* A reader's wait for a shader that is not compiled yet (hk_api_shader_wait) */
void
hk_api_shader_wait_later(struct hk_api_shader *obj)
{
   simple_mtx_lock(&obj->later_lock);
   struct hk_later_job *job = obj->later_job;
   if (job != NULL)
      p_atomic_inc(&job->refs);
   simple_mtx_unlock(&obj->later_lock);

   if (job != NULL) {
      struct hk_device *dev = job->dev;
      int64_t start = os_time_get_nano();
      bool ran = hk_later_job_run(job);

      hk_later_job_unref(job);
      util_queue_fence_wait(&obj->ready);

      perf_debug_dev(&dev->dev, "A pipeline's reader waited %" PRIi64 " us, %s",
                     (os_time_get_nano() - start) / 1000,
                     ran ? "compiling it" : "another thread compiling it");
      return;
   }

   util_queue_fence_wait(&obj->ready);
}

static bool
hk_compile_later_ok(struct hk_device *dev, uint32_t shader_count,
                    const struct vk_shader_compile_info *infos,
                    const struct vk_graphics_pipeline_state *state)
{
   /* Monolithic graphics pipelines only (may_complete_later): shader objects'
    * binaries are read at once, compute and ray tracing pipelines are few */
   if (state == NULL || shader_count == 0 || HK_PERF(dev, SYNCCOMPILE) ||
       shader_count > MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES)
      return false;

   for (uint32_t i = 0; i < shader_count; i++) {
      if (!infos[i].may_complete_later ||
          mesa_shader_stage_is_rt(infos[i].stage) ||
          mesa_shader_stage_is_compute(infos[i].stage) ||
          infos[i].nir->info.internal ||
          infos[i].set_layout_count > MESA_VK_MAX_DESCRIPTOR_SETS ||
          infos[i].push_constant_range_count > 1 ||
          infos[i].set_layouts != infos[0].set_layouts ||
          infos[i].set_layout_count != infos[0].set_layout_count ||
          (infos[i].internal_flags &
           VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA))
         return false;
   }

   util_call_once_data(&dev->later.once, hk_later_queue_init, dev);
   return dev->later.ok;
}

static VkResult
hk_compile_shaders_later(struct hk_device *dev, uint32_t shader_count,
                         struct vk_shader_compile_info *infos,
                         const struct vk_graphics_pipeline_state *state,
                         const VkAllocationCallbacks *pAllocator,
                         struct vk_shader **shaders_out)
{
   struct hk_later_job *job = calloc(1, sizeof(*job));
   if (job == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   job->dev = dev;
   job->refs = 1;
   job->count = shader_count;

   if (vk_graphics_pipeline_state_copy(&dev->vk, &job->state, state, NULL,
                                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
                                       &job->state_mem) != VK_SUCCESS) {
      free(job);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      job->out[i] = hk_api_shader_alloc(dev, infos[i].stage, pAllocator);

      if (job->out[i] != NULL && infos[i].embedded_sampler_count > 0) {
         size_t size =
            infos[i].embedded_sampler_count * sizeof(*infos[i].embedded_samplers);
         job->samplers[i] = malloc(size);

         if (job->samplers[i] != NULL)
            memcpy(job->samplers[i], infos[i].embedded_samplers, size);
      }

      if (job->out[i] == NULL || (infos[i].embedded_sampler_count > 0 &&
                                  job->samplers[i] == NULL)) {
         for (uint32_t j = 0; j <= i; j++) {
            if (job->out[j] != NULL)
               hk_api_shader_destroy(&dev->vk, &job->out[j]->vk, pAllocator);
         }

         job->count = i + 1;
         hk_later_job_unref(job);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   }

   job->set_layout_count = infos[0].set_layout_count;
   for (uint32_t i = 0; i < job->set_layout_count; i++) {
      job->set_layouts[i] = infos[0].set_layouts[i];
      if (job->set_layouts[i])
         vk_descriptor_set_layout_ref(job->set_layouts[i]);
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      struct hk_api_shader *obj = job->out[i];

      job->infos[i] = infos[i];
      job->rs[i] = *infos[i].robustness;
      job->infos[i].robustness = &job->rs[i];
      job->infos[i].set_layouts = job->set_layouts;
      job->infos[i].embedded_samplers = job->samplers[i];

      if (infos[i].push_constant_range_count > 0) {
         job->push[i] = infos[i].push_constant_ranges[0];
         job->infos[i].push_constant_ranges = &job->push[i];
      }

      obj->later_job = job;
      util_queue_fence_reset(&obj->ready);
      shaders_out[i] = &obj->vk;
   }

   simple_mtx_lock(&dev->later.lock);
   dev->later.pending++;
   simple_mtx_unlock(&dev->later.lock);

   util_queue_add_job(&dev->later.queue, job, NULL, hk_later_job_execute, NULL,
                      0);
   return VK_SUCCESS;
}

static VkResult
hk_compile_shaders(struct vk_device *vk_dev, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);

   hk_colours_start(dev);

   if (hk_compile_later_ok(dev, shader_count, infos, state) &&
       hk_compile_shaders_later(dev, shader_count, infos, state, pAllocator,
                                shaders_out) == VK_SUCCESS)
      return VK_SUCCESS;

   VkResult result =
      hk_compile_shaders_now(dev, shader_count, infos, state, features,
                             pAllocator, shaders_out, false);

   for (uint32_t i = 0; i < shader_count && result == VK_SUCCESS; i++) {
      if (shaders_out[i] && !mesa_shader_stage_is_rt(shaders_out[i]->stage)) {
         hk_api_shader_start_colours(
            dev, container_of(shaders_out[i], struct hk_api_shader, vk));
      }
   }

   return result;
}

void
hk_lower_rt_user_program(struct hk_device *dev, nir_shader *nir,
                         const struct vk_shader_compile_info *info)
{
   hk_lower_nir(dev, nir, info, false,
                hk_make_feature_key(&dev->vk.enabled_features));
}

/* A ray-tracing pipeline's kernel (hk_rt_pipeline.c), lowered as an API
 * compute shader
 */
VkResult
hk_compile_rt_kernel(struct hk_device *dev, struct vk_shader_compile_info *info,
                     const VkAllocationCallbacks *pAllocator,
                     struct hk_api_shader **shader_out)
{
   const struct vk_features *features = &dev->vk.enabled_features;

   hk_lower_nir(dev, info->nir, info, false, hk_make_feature_key(features));

   return hk_compile_shader_any(dev, info, NULL, features, pAllocator, true,
                                NULL, shader_out);
}

static VkResult
hk_deserialize_shader(struct hk_device *dev, struct blob_reader *blob,
                      struct hk_shader *shader)
{
   struct hk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));

   struct agx_shader_info b_info;
   blob_copy_bytes(blob, &b_info, sizeof(b_info));

   const uint32_t code_size = blob_read_uint32(blob);
   const uint32_t data_size = blob_read_uint32(blob);
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   VkResult result = hk_init_link_ht(shader, info.stage);
   if (result != VK_SUCCESS)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   simple_mtx_init(&shader->linked.lock, mtx_plain);

   shader->b.info = b_info;
   shader->info = info;
   shader->code_size = code_size;
   shader->data_size = data_size;
   shader->b.info.binary_size = code_size;

   shader->code_ptr = malloc(code_size);
   if (shader->code_ptr == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   shader->data_ptr = malloc(data_size);
   if (shader->data_ptr == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   blob_copy_bytes(blob, (void *)shader->code_ptr, shader->code_size);
   blob_copy_bytes(blob, (void *)shader->data_ptr, shader->data_size);

   const uint32_t embedded_size = blob_read_uint32(blob);
   const void *embedded = blob_read_bytes(blob, embedded_size);
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   if (embedded_size) {
      shader->embedded = malloc(embedded_size);
      if (shader->embedded == NULL)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      memcpy(shader->embedded, embedded, embedded_size);
      shader->embedded_size = embedded_size;
   }

   shader->b.binary = (void *)shader->code_ptr;
   hk_upload_shader(dev, shader);
   return VK_SUCCESS;
}

/* The variant a cache has only the name of (hk_colours_job) */
static bool
hk_is_colours_variant(const struct hk_api_shader *obj,
                      const struct hk_shader *shader)
{
   return obj->vk.stage == MESA_SHADER_FRAGMENT &&
          shader == &obj->variants[HK_FS_VARIANT_COLOURS];
}

/* The variant of a shader read from a cache: from the disk cache at once, or
 * else, where the process before this one did not come to it, by a job */
static void
hk_api_shader_load_colours(struct hk_device *dev, struct hk_api_shader *obj)
{
   struct hk_shader *shader = &obj->variants[HK_FS_VARIANT_COLOURS];

   if (hk_colours_load(dev, obj->colours_hash, shader)) {
      if (shader->code_size)
         hk_main_fs_variant(obj)->linked.colours = shader;
   } else if (hk_colours_disk_cache(dev) != NULL) {
      hk_colours_start(dev);
      obj->colours_job = hk_colours_job_create(dev, obj);
      hk_api_shader_start_colours(dev, obj);
   }
}

static VkResult
hk_deserialize_api_shader(struct vk_device *vk_dev, struct blob_reader *blob,
                          uint32_t binary_version,
                          const VkAllocationCallbacks *pAllocator,
                          struct vk_shader **shader_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);

   mesa_shader_stage stage = blob_read_uint8(blob);
   if (blob->overrun)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   if (mesa_shader_stage_is_rt(stage))
      return hk_rt_stage_deserialize(dev, blob, stage, pAllocator, shader_out);

   struct hk_api_shader *obj = hk_api_shader_alloc(dev, stage, pAllocator);

   if (obj == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* MIN2 would read it twice */
   const uint8_t dynamic_end = blob_read_uint8(blob);
   obj->dynamic_end = MIN2(dynamic_end, HK_MAX_DYNAMIC_BUFFERS);

   hk_foreach_variant(obj, shader) {
      if (hk_is_colours_variant(obj, shader)) {
         obj->has_colours = blob_read_uint8(blob);
         if (obj->has_colours)
            blob_copy_bytes(blob, obj->colours_hash, sizeof(obj->colours_hash));
         continue;
      }

      VkResult result = hk_deserialize_shader(dev, blob, shader);

      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return result;
      }
   }

   if (mesa_shader_stage_is_compute(stage)) {
      struct hk_ray_user *u = &obj->ray_user;
      uint32_t code_size = blob_read_uint32(blob);
      u->cr_count = blob_read_uint32(blob);
      const void *code = blob_read_bytes(blob, code_size);
      VkResult result = VK_SUCCESS;

      if (blob->overrun)
         result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
      else if (code_size && (u->code = malloc(code_size)) == NULL)
         result = VK_ERROR_OUT_OF_HOST_MEMORY;

      if (result != VK_SUCCESS) {
         hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
         return vk_error(dev, result);
      }

      /* The kernel has no any-hit of its own: with every slot taken it is
       * linked again, without the program. The blob is read to its end, so
       * the disk cache keeps the entry for a process with a slot free
       * (vk_pipeline_cache_object_ops::deserialize).
       */
      if (code_size) {
         memcpy(u->code, code, code_size);
         u->code_size = code_size;
         if (!hk_ray_user_install(dev, u)) {
            hk_api_shader_destroy(&dev->vk, &obj->vk, pAllocator);
            return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
         }
      }
   }

   if (obj->has_colours && !blob->overrun)
      hk_api_shader_load_colours(dev, obj);

   *shader_out = &obj->vk;
   return VK_SUCCESS;
}

static void
hk_shader_serialize(struct vk_device *vk_dev, const struct hk_shader *shader,
                    struct blob *blob)
{
   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   blob_write_bytes(blob, &shader->b.info, sizeof(shader->b.info));

   blob_write_uint32(blob, shader->code_size);
   blob_write_uint32(blob, shader->data_size);
   blob_write_bytes(blob, shader->code_ptr, shader->code_size);
   blob_write_bytes(blob, shader->data_ptr, shader->data_size);

   blob_write_uint32(blob, shader->embedded_size);
   blob_write_bytes(blob, shader->embedded, shader->embedded_size);
}

static bool
hk_api_shader_serialize_compiled(struct vk_device *vk_dev,
                                 struct hk_api_shader *obj, struct blob *blob)
{
   if (obj->ray_user_full)
      return false;

   blob_write_uint8(blob, obj->vk.stage);
   blob_write_uint8(blob, obj->dynamic_end);

   hk_foreach_variant(obj, shader) {
      if (hk_is_colours_variant(obj, shader)) {
         blob_write_uint8(blob, obj->has_colours);
         if (obj->has_colours)
            blob_write_bytes(blob, obj->colours_hash, sizeof(obj->colours_hash));
         continue;
      }

      hk_shader_serialize(vk_dev, shader, blob);
   }

   /* A ray-tracing pipeline's kernel and its user-slot program, which takes a
    * slot of this device's when it is read back
    */
   if (mesa_shader_stage_is_compute(obj->vk.stage)) {
      blob_write_uint32(blob, obj->ray_user.code_size);
      blob_write_uint32(blob, obj->ray_user.cr_count);
      blob_write_bytes(blob, obj->ray_user.code, obj->ray_user.code_size);
   }

   return !blob->out_of_memory;
}

static bool
hk_api_shader_serialize(struct vk_device *vk_dev,
                        const struct vk_shader *vk_shader, struct blob *blob)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   hk_api_shader_wait(obj);

   /* A stage whose compile failed after its pipeline's creation returned has
    * no variants: none goes in a pipeline cache's data.
    */
   if (obj->result != VK_SUCCESS)
      return false;

   return hk_api_shader_serialize_compiled(vk_dev, obj, blob);
}

static bool
hk_api_shader_put_when_compiled(UNUSED struct vk_device *vk_dev,
                                struct vk_shader *vk_shader,
                                struct disk_cache *disk_cache,
                                const unsigned char *cache_key)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   simple_mtx_lock(&obj->later_lock);
   bool compiling = obj->later_job != NULL;
   if (compiling) {
      obj->disk_cache = disk_cache;
      memcpy(obj->disk_key, cache_key, sizeof(obj->disk_key));
   }
   simple_mtx_unlock(&obj->later_lock);

   return compiling;
}

static VkResult
hk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props)
   {
      props->stages = mesa_to_vk_shader_stage(obj->vk.stage);
      props->subgroupSize = 32;
      VK_COPY_STR(props->name, _mesa_shader_stage_to_string(obj->vk.stage));
      VK_PRINT_STR(props->description, "%s shader",
                   _mesa_shader_stage_to_string(obj->vk.stage));
   }

   return vk_outarray_status(&out);
}

static VkResult
hk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   hk_api_shader_wait(obj);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics,
                          statistic_count);

   assert(executable_index == 0);

   /* TODO: find a sane way to report multiple variants and have that play nice
    * with zink.
    */
   struct hk_shader *shader = hk_any_variant(obj);
   vk_add_agx2_stats(out, &shader->b.info.stats);
   return vk_outarray_status(&out);
}

static void dump_shader_ir(
   struct hk_api_shader *obj, struct hk_shader* shader, nir_shader* nir,
   FILE *debug_nir_stream, FILE *debug_agx_stream)
{
   const char* shader_name = hk_variant_name(obj, shader);
   if (!shader_name) shader_name = "";

   fprintf(debug_nir_stream, "nir %s\n", shader_name);
   nir_print_shader_annotated(nir, debug_nir_stream, NULL);
   fprintf(debug_nir_stream, "\n");

   fprintf(debug_agx_stream, "agx %s\n", shader_name);

   unsigned preamble_size = 0;
   if (shader->b.info.has_preamble) {
      if (shader->b.info.preamble_offset > shader->b.info.main_offset) {
         preamble_size = shader->b.info.binary_size - shader->b.info.preamble_offset;
      } else {
         preamble_size = shader->b.info.main_offset - shader->b.info.preamble_offset;
      }
      fprintf(debug_agx_stream, "preamble:\n");
      agx2_disassemble((uint8_t*)shader->code_ptr + shader->b.info.preamble_offset, preamble_size, debug_agx_stream);
   }

   fprintf(debug_agx_stream, "entrypoint:\n");
   agx2_disassemble((uint8_t*)shader->code_ptr + shader->b.info.main_offset, shader->b.info.main_size, debug_agx_stream);
   fprintf(debug_agx_stream, "\n");
}

static bool
write_ir_text(VkPipelineExecutableInternalRepresentationKHR *ir,
              const char *data)
{
   ir->isText = VK_TRUE;

   size_t data_len = strlen(data) + 1;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   strncpy(ir->pData, data, ir->dataSize);
   if (ir->dataSize < data_len)
      return false;

   ir->dataSize = data_len;
   return true;
}

static VkResult
hk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   assert(executable_index == 0);

   struct hk_api_shader *obj =
      container_of(vk_shader, struct hk_api_shader, vk);

   hk_api_shader_wait(obj);

   VkPipelineExecutableInternalRepresentationKHR *p = internal_representations;
   VkPipelineExecutableInternalRepresentationKHR *end =
      p + (internal_representations ? *internal_representation_count : 0);

   VkResult result = VK_SUCCESS;
   if (p < end) {
      VK_COPY_STR(p->name, "NIR Shader(s)");
      VK_COPY_STR(p->description, "The optimized NIR shader(s)");
      if (obj->debug_nir_dump) {
         if (!write_ir_text(p, obj->debug_nir_dump))
            result = VK_INCOMPLETE;
      } else {
         if (!write_ir_text(p, "Set AGX_MESA_DEBUG=dump_vk to dump NIR shaders\n")) 
            result = VK_INCOMPLETE;
      }
   }
   p++;

   if (p < end) {
      VK_COPY_STR(p->name, "AGX Shader(s)");
      VK_COPY_STR(p->description, "The final optimized AGX shader(s)");
      if (obj->debug_nir_dump) {
         if (!write_ir_text(p, obj->debug_agx_dump))
            result = VK_INCOMPLETE;
      } else {
         if (!write_ir_text(p, "Set AGX_MESA_DEBUG=dump_vk to dump AGX shaders\n")) 
            result = VK_INCOMPLETE;
      }
   }
   p++;

   if (!internal_representations)
      *internal_representation_count = p - internal_representations;
   else if (p > end) {
      result = VK_INCOMPLETE;
      *internal_representation_count = end - internal_representations;
   } else {
      *internal_representation_count = p - internal_representations;
   }

   return result;
}

static const struct vk_shader_ops hk_shader_ops = {
   .destroy = hk_api_shader_destroy,
   .serialize = hk_api_shader_serialize,
   .put_when_compiled = hk_api_shader_put_when_compiled,
   .get_executable_properties = hk_shader_get_executable_properties,
   .get_executable_statistics = hk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      hk_shader_get_executable_internal_representations,
};

const struct vk_device_shader_ops hk_device_shader_ops = {
   .get_nir_options = hk_get_nir_options,
   .get_spirv_options = hk_get_spirv_options,
   .preprocess_nir = hk_preprocess_nir,
   .hash_state = hk_hash_graphics_state,
   .compile = hk_compile_shaders,
   .deserialize = hk_deserialize_api_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = hk_cmd_bind_shaders,
   .write_rt_shader_group = hk_write_rt_shader_group,
   .write_rt_shader_group_replay_handle =
      hk_write_rt_shader_group_replay_handle,
   .replay_rt_shader_group = hk_replay_rt_shader_group,
   .cmd_set_rt_state = hk_cmd_set_rt_state,
   .cmd_set_stack_size = hk_cmd_set_rt_stack_size,
   .link_rt_pipeline = hk_link_rt_pipeline,
   .cmd_bind_rt_shader = hk_cmd_bind_rt_shader,
};

/* G15's ray unit walks a kernel's rays fastest with about 640-1,280 of them
 * in flight a core: rqbench's queries over 10^6 rays (#757, hwrt-wave,
 * 2026-11-26) took 4.1-10.5 ms with 2,200-2,470 a core resident (no
 * threadgroup memory, workgroups of 32-256), 0.89 ms at 640, 1.05 ms at
 * 1,280 and 1.7-2.0 ms at 320, against the shader walk's 1.7-2.1. Metal's
 * ray-query kernels carry no occupancy field (their specLM asks for no
 * threadgroup memory, their specTPR's OMU cost is 0). A core's threadgroup
 * memory sets how many workgroups it holds: 80 KiB (40 workgroups of 2 KiB,
 * 20 of 4, 10 of 8 and 5 of 16 at 32 threads; 5 of 16 KiB at 256), so a
 * kernel that issues the unit's walk takes enough of it that a core holds
 * about HK_HWRT_CAP of its threads. 1,024 is the best over coherent and
 * incoherent rays (hwrt-cap, #757, 2^17-2^20 rays on s2's scene, medians of
 * three cycles): 2^20 incoherent 1.72 ms against 640's 2.32 and 1,280's
 * 1.69, coherent 0.76-1.69 against 0.98 and 1.08; 2^18 coherent 0.30 against
 * 0.34 and 0.54; uncapped 7.2 and 10.9 ms at 2^20, the shader walk 1.73 and
 * 3.66.
 */
#define HK_HWRT_CAP 1024

/* The threads a core keeps of a kernel that issues the unit's walk, 0 for
 * no cap */
static unsigned
hk_hwrt_cap(void)
{
   return HK_HWRT_CAP;
}

/* The threadgroup memory added to a kernel's own so that a core holds
 * about cap of its threads (*threads: the workgroups' threads that fit), 0
 * to leave it as compiled: no cap, a workgroup of cap threads or more, or
 * its own already that large. Workgroups under 32 threads are not measured.
 */
static unsigned
hk_residency_pad(const struct agx_shader_info *info, unsigned cap,
                 unsigned *threads)
{
   unsigned wg = info->workgroup_size[0] * info->workgroup_size[1] *
                 info->workgroup_size[2];

   if (!cap || !wg || wg >= cap || info->imageblock_stride)
      return 0;

   /* The workgroups a core, rounded up (1,280 a core cost less than 320),
    * each its share of the core's memory in the USC word's 256 B units,
    * within the API's limit
    */
   unsigned groups = DIV_ROUND_UP(cap, wg);
   unsigned bytes = ROUND_DOWN_TO(HK_G15_SHARED_A_CORE / groups, 256);
   bytes = MIN2(bytes, HK_MAX_SHARED_SIZE);

   if (bytes <= info->local_size)
      return 0;

   if (threads)
      *threads = (HK_G15_SHARED_A_CORE / bytes) * wg;

   return bytes - info->local_size;
}

struct hk_linked_shader *
hk_fast_link(struct hk_device *dev, bool fragment, struct hk_shader *main,
             struct agx_shader_part *prolog, struct agx_shader_part *epilog,
             unsigned nr_samples_shaded, unsigned nr_samples)
{
   struct hk_linked_shader *s = rzalloc(NULL, struct hk_linked_shader);
   agx_fast_link(&s->b, &dev->dev, fragment, &main->b, prolog, epilog,
                 nr_samples_shaded, nr_samples);

   if (fragment) {
      unsigned samplers = main->b.info.sampler_state_count;
      if (s->b.uses_txf)
         samplers = MAX2(samplers, 1);

      agx_pack(&s->fs_counts, FRAGMENT_SHADER_WORD_0, cfg) {
         cfg.cf_binding_count = s->b.cf.nr_bindings;
         cfg.uniform_register_count = main->b.info.push_count;
         cfg.preshader_register_count = main->b.info.nr_preamble_gprs;
         cfg.texture_state_register_count = main->b.info.texture_state_count;
         cfg.sampler_state_register_count =
            agx_translate_sampler_state_count(samplers, false);
      }
   }

   /* Now that we've linked, bake the USC words to bind this program */
   struct agx_usc_builder b = agx_usc_builder(s->usc.data, sizeof(s->usc.data));

   if (main && main->b.info.rodata.size_16) {
      agx_usc_immediates(&b, &main->b.info.rodata, main->bo->va->addr);
   }

   if (main && main->embedded_size) {
      agx_usc_uniform(&b, main->info.embedded_uniform, 4,
                      main->embedded_addr + main->embedded_size);
   }

   /* G15 has no sampler state registers: a fetch's sampler is a descriptor
    * entry (hk_descriptor_set.h), and an entry program has no sampler word */
   if (s->b.uses_txf && dev->dev.params.gpu_generation < 15)
      agx_usc_push_packed(&b, SAMPLER, dev->dev.txf_sampler);

   /* A kernel on G15's ray unit, or one that searches a texture: its residency
    * capped */
   unsigned pad = 0;
   if (!fragment && main->b.info.uses_ray_unit)
      pad = hk_residency_pad(&main->b.info, hk_hwrt_cap(), NULL);
   else if (!fragment && hk_gather_cap(dev, &main->b.info))
      pad = hk_residency_pad(&main->b.info, hk_gather_cap(dev, &main->b.info),
                             NULL);

   agx_usc_shared_non_fragment(&b, &main->b.info, pad);
   agx_usc_push_packed(&b, SHADER, s->b.shader);
   agx_usc_push_packed(&b, REGISTERS, s->b.regs);

   if (fragment)
      agx_usc_push_packed(&b, FRAGMENT_PROPERTIES, s->b.fragment_props);

   if (main && main->b.info.has_preamble) {
      agx_usc_pack(&b, PRESHADER, cfg) {
         cfg.code = agx_usc_addr(&dev->dev, main->preamble_addr);
      }
   } else {
      agx_usc_pack(&b, NO_PRESHADER, cfg)
         ;
   }

   s->usc.size = b.head - s->usc.data;
   return s;
}
