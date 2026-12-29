/*
 * Copyright 2024 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/macros.h"
#include "agx_bo.h"
#include "agx_compile.h"
#include "agx_esl.h"
#include "agx_nir_lower_vbo.h"
#include "agx_pack.h"
#include "nir_lower_blend.h"

struct agx_linked_shader {
   /* Mapped executable memory */
   struct agx_bo *bo;

   /* Set if the linked SW vertex shader reads base vertex/instance. The VS
    * prolog can read base instance even when the API VS does not, which is why
    * this needs to be aggregated in the linker.
    */
   bool uses_base_param;

   /* Set if the linked shader uses txf. The epilog may even if the main shader
    * does not, in the case of spilled render targets.
    */
   bool uses_txf;

   /* Whether the program is a no-op and can be skipped. */
   bool no_op;

   /* G15: the pixel fences the program waits on (it signals them at its end;
    * its entry program releases the others)
    */
   uint16_t pix_wait_mask;

   /* G15: the fences of pix_wait_mask a part releases itself before the end */
   uint16_t pix_signal_mask;

   /* Whether the program writes depth or stencil (G15's fragment state) */
   bool writes_zs;

   /* Whether the program writes memory (side effects) */
   bool writes_memory;

   /* G15: the colour components the program writes, or without
    * AGX_G15_FS=marks the tile buffer words it overwrites in full: its
    * occlusion query 2 word (agx_fs_link_marks)
    */
   uint32_t tib_written;

   /* Size in bytes of the linked program (G15's entry program wants it) */
   unsigned main_size;

   /* G15: coefficient registers the linked program writes (specTPR) */
   unsigned cr_count;

   /* Coefficient register bindings */
   struct agx_varyings_fs cf;

   /* G15: the entry programs built for this program (agx_esl_cache_fini) */
   struct agx_esl_cache esl;

   /* Data structures packed for the linked program */
   struct agx_usc_shader_packed shader;
   struct agx_usc_registers_packed regs;
   struct agx_usc_fragment_properties_packed fragment_props;
   struct agx_output_select_packed osel;
   struct agx_fragment_control_packed fragment_control;
};

/* A linked fragment program's, from whether a part reads the tile buffer or
 * leaves some of it, and whether one kills samples or writes their depth
 */
static inline enum agx_pass_type
agx_link_pass_type(bool reads_tib, bool writes_sample_mask)
{
   if (reads_tib && writes_sample_mask)
      return AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH;
   else if (reads_tib)
      return AGX_PASS_TYPE_TRANSLUCENT;
   else if (writes_sample_mask)
      return AGX_PASS_TYPE_PUNCH_THROUGH;
   else
      return AGX_PASS_TYPE_OPAQUE;
}

void agx_fast_link(struct agx_linked_shader *linked, struct agx_device *dev,
                   bool fragment, struct agx_shader_part *main,
                   struct agx_shader_part *prolog,
                   struct agx_shader_part *epilog, unsigned nr_samples_shaded,
                   unsigned nr_samples);

/* The code of a shader at va, its binary at cpu. A shader linked into a
 * program (linked, NULL for none) loads the program's main part. */
static inline struct agx_esl_code
agx_esl_code_for_shader(uint64_t va, const uint8_t *cpu,
                        const struct agx_shader_info *info,
                        const struct agx_linked_shader *linked)
{
   bool l = linked && linked->bo;

   return (struct agx_esl_code){
      .va = va,
      .cpu = cpu,
      .size = info->binary_size,
      .preamble_offset = info->preamble_offset,
      .preamble_size = info->preamble_size,
      .main_size = l ? linked->main_size : info->main_size,
      .stack_size = info->stack_size,
      .cr_count = l ? MAX2(linked->cr_count, info->cr_count) : info->cr_count,
      .pix_wait_mask = linked ? linked->pix_wait_mask : (uint16_t)0,
      .cache = linked ? (struct agx_esl_cache *)&linked->esl : NULL,
   };
}

/* The code of a libagx kernel at va, bin as asahi_clc stores it, its entry
 * programs in cache (the kernel's) */
static inline struct agx_esl_code
agx_esl_code_for_precomp(uint64_t va, const uint32_t *bin,
                         struct agx_esl_cache *cache)
{
   const struct agx_precompiled_kernel_info *info =
      (const struct agx_precompiled_kernel_info *)bin;

   return (struct agx_esl_code){
      .va = va,
      .cpu = (const uint8_t *)(info + 1),
      .size = info->binary_size,
      .preamble_offset = info->preamble_offset,
      .preamble_size = info->preamble_size,
      .main_size = info->main_size,
      .stack_size = info->stack_size,
      .cr_count = info->cr_count,
      .cache = cache,
   };
}

/* The hardware stage of a shader: geometry and tessellation run as compute
 * kernels and a hardware vertex shader */
static inline enum agx_esl_stage
agx_esl_stage_for(mesa_shader_stage stage)
{
   return stage == MESA_SHADER_FRAGMENT ? AGX_ESL_FRAGMENT
          : stage == MESA_SHADER_VERTEX ? AGX_ESL_VERTEX
                                        : AGX_ESL_COMPUTE;
}

/* These parts of the vertex element affect the generated code */
struct agx_velem_key {
   uint32_t divisor;
   uint16_t stride;
   uint8_t format;
   bool instanced;
};

#define AGX_SW_INDEX_SIZE_DYNAMIC (0xff)

struct agx_vs_prolog_key {
   struct agx_velem_key attribs[AGX_MAX_VBUFS];

   /* Bit mask of attribute components to load */
   BITSET_DECLARE(component_mask, AGX_MAX_ATTRIBS * 4);

   /* Whether running as a hardware vertex shader (versus compute) */
   bool hw;

   /* Whether the shader uses static vertex input and the prolog just fixes up
    * the vertex ID.
    */
   bool static_vi;

   /* If !hw and the draw call is indexed, the index size, or
    * AGX_SW_INDEX_SIZE_DYNAMIC to read it from the vertex parameters.
    */
   uint8_t sw_index_size_B;

   /* For a triangle strip with adjacency, whether its first vertex provokes */
   bool flatshade_first;

   /* Adjacency primitive to emulate */
   enum mesa_prim adjacency;

   /* Robustness settings for the vertex fetch */
   struct agx_robustness robustness;

   /* If nonzero, the strides are read at this offset of the root table, 32 bits
    * for each attribute slot, instead of from attribs.
    */
   uint16_t dynamic_strides_B;

   /* The stack offset of the slots past AGX_ABI_VIN_REG_SLOTS
    * (agx_nir_lower_vs_input_to_prolog's), 0 with none
    */
   uint16_t vin_stack_B;
};

/* Fragment test of conservative rasterization, against what the widened
 * triangle's vertex shader wrote.
 */
enum agx_conservative_test {
   AGX_CONSERVATIVE_NONE,
   AGX_CONSERVATIVE_BOX,
   AGX_CONSERVATIVE_BOX_EDGES,
};

struct agx_fs_prolog_key {
   /* glSampleMask() mask */
   uint8_t api_sample_mask;

   /* Number of cull planes requiring lowering */
   uint8_t cull_distance_size;

   /* enum agx_conservative_test */
   uint8_t conservative;

   /* Need to count FRAGMENT_SHADER_INVOCATIONS */
   bool statistics;

   /* Need to lower desktop OpenGL polygon stipple */
   bool polygon_stipple;

   /* If we discard, whether we need to run Z/S tests */
   bool run_zs_tests;

   /* Depth bounds test (G15): the samples of the pixel whose stored depth, in
    * the tilebuffer at depth_offset_B (agx_tilebuffer_layout::depth_slot), is
    * tested against the two floats at bounds_root_B of the root table. No
    * samples: no test.
    */
   uint8_t bounds_samples;
   uint8_t depth_offset_B;
   uint16_t bounds_root_B;

   /* If we emulate cull distance or conservative rasterization, the base
    * offset for our allocated coefficient registers so we don't interfere with
    * the main shader.
    */
   unsigned cf_base;
};

struct agx_blend_rt_key {
   unsigned colormask      : 4;
   unsigned advanced_blend : 1;
   unsigned pad            : 1;
   unsigned mode           : 26;
};
static_assert(sizeof(struct agx_blend_rt_key) == 4, "packed");

struct agx_blend_standard {
   enum pipe_blend_func rgb_func          : 3;
   enum pipe_blendfactor rgb_src_factor   : 5;
   enum pipe_blendfactor rgb_dst_factor   : 5;
   enum pipe_blend_func alpha_func        : 3;
   enum pipe_blendfactor alpha_src_factor : 5;
   enum pipe_blendfactor alpha_dst_factor : 5;
   unsigned pad                           : 6;
};
static_assert(sizeof(struct agx_blend_standard) == 4, "packed");

static inline unsigned
agx_pack_blend_standard(enum pipe_blend_func rgb_func,
                        enum pipe_blendfactor rgb_src_factor,
                        enum pipe_blendfactor rgb_dst_factor,
                        enum pipe_blend_func alpha_func,
                        enum pipe_blendfactor alpha_src_factor,
                        enum pipe_blendfactor alpha_dst_factor)
{
   struct agx_blend_standard blend = {
      .rgb_func = rgb_func,
      .rgb_src_factor = rgb_src_factor,
      .rgb_dst_factor = rgb_dst_factor,
      .alpha_func = alpha_func,
      .alpha_src_factor = alpha_src_factor,
      .alpha_dst_factor = alpha_dst_factor,
   };
   unsigned val;
   typed_memcpy(&val, &blend, 1);
   return val;
}

static inline struct agx_blend_standard
agx_unpack_blend_standard(unsigned mode)
{
   struct agx_blend_standard blend;
   typed_memcpy(&blend, &mode, 1);
   return blend;
}

struct agx_blend_advanced {
   enum pipe_advanced_blend_mode op     : 8;
   enum pipe_blend_overlap_mode overlap : 2;
   unsigned src_premultiplied           : 1;
   unsigned dst_premultiplied           : 1;
   unsigned clamp_results               : 1;
   unsigned pad                         : 19;
};
static_assert(sizeof(struct agx_blend_advanced) == 4, "packed");

static inline unsigned
agx_pack_blend_advanced(enum pipe_advanced_blend_mode op,
                        enum pipe_blend_overlap_mode overlap,
                        bool src_premultiplied, bool dst_premultiplied,
                        bool clamp_results)
{
   struct agx_blend_advanced blend = {
      .op = op,
      .overlap = overlap,
      .src_premultiplied = src_premultiplied,
      .dst_premultiplied = dst_premultiplied,
      .clamp_results = clamp_results,
   };
   unsigned val;
   typed_memcpy(&val, &blend, 1);
   return val;
}

static inline struct agx_blend_advanced
agx_unpack_blend_advanced(unsigned mode)
{
   struct agx_blend_advanced blend;
   typed_memcpy(&blend, &mode, 1);
   return blend;
}

struct agx_blend_key {
   struct agx_blend_rt_key rt[8];
   uint8_t logicop_func;
   bool alpha_to_coverage, alpha_to_one;
   bool logicop_enable;
};
static_assert(sizeof(struct agx_blend_key) == 36, "packed");

struct agx_fs_epilog_link_info {
   /* Base index of spilled render targets in the binding table */
   uint8_t rt_spill_base;

   /* Bit mask of the bit size written to each render target. Bit i set if RT i
    * uses 32-bit registers, else 16-bit registers.
    */
   uint8_t size_32;

   /* Mask of locations written by the main shader */
   uint8_t loc_written;

   /* If set, the API fragment shader uses sample shading. This means the epilog
    * will be invoked per-sample as well.
    */
   unsigned sample_shading : 1;

   /* If set, broadcast location #0 value to all render targets. This
    * implements gl_FragColor semantics. This tells the driver to set remap
    * appropriately.
    */
   unsigned broadcast_rt0 : 1;

   /* If set, force location 0's W channel to 1.0. This optimizes blending
    * calculations in some applications.
    */
   unsigned loc0_w_1 : 1;

   /* If set, the API fragment shader wants to write depth/stencil respectively.
    * This happens in the epilog for correctness when the epilog discards.
    */
   unsigned write_z : 1;
   unsigned write_s : 1;

   /* Whether the fragment prolog or main fragment shader already ran tests due
    * to early_fragment_tests. In this case, the epilog must not run tests.
    */
   unsigned already_ran_zs : 1;

   /* Whether the main fragment shader ran tests before discards due to
    * early_fragment_tests. In this case, the epilog must mask the stores in
    * software instead.
    */
   bool sample_mask_after_force_early : 1;

   /* With write_z: the depth is the interpolated one, each sample's own
    * (shader_info::fs.writes_interpolated_depth).
    */
   bool interpolated_z : 1;

   /* The main shader writes location 0's alpha, on one path at least */
   unsigned loc0_alpha : 1;
   unsigned padding : 31;

   /* Bit 4 * location + component set if that channel holds the value of an
    * earlier channel, alias_of[channel]: the main shader exports the value
    * once and the epilog reads one copy, so the blends' clamps and products of
    * it are computed once (a G-buffer's shared alpha, a grey written to three
    * channels, a uniform written to two targets).
    */
   uint32_t alias_channels;

   /* Bit 4 * location + component set if that channel is written as zero, or
    * left out of a location that is written: the main shader does not export it
    * and the epilog folds it.
    */
   uint32_t zero_channels;

   /* For each aliased channel, the channel (4 * location + component) whose
    * value it holds. That channel is exported and is no alias itself.
    */
   uint8_t alias_of[32];

   /* Where the main shader leaves each channel (agx_shader_info::colour_src):
    * a general register, a uniform register or (0) its export register.
    */
   uint16_t colour_src[32];
};
static_assert(sizeof(struct agx_fs_epilog_link_info) == 112, "packed");

/* G15: whether programs mark the colour components they write, and those that
 * leave some out may be opaque (AGX_G15_FS=marks)
 */
bool agx_fs_marks(bool g15);

struct agx_fs_epilog_key {
   struct agx_fs_epilog_link_info link;

   /* Blend state. Blending happens in the epilog. */
   struct agx_blend_key blend;

   /* Colour attachment remapping for Vulkan. Negative values indicate that an
    * attachment is discarded. Positive values indicate the output location we
    * want to store at the indexed colour attachment.
    */
   int8_t remap[8];

   /* Tilebuffer configuration */
   enum pipe_format rt_formats[8];
   uint8_t nr_samples;
   bool force_small_tile;

   /* G15: texture handles count 32 B entries, spilled render targets are
    * read by a fetch (agx_tilebuffer_layout::g15) */
   bool g15;

   /* The depth test is NEVER and the shader has side effects, its tests late.
    * The hardware would drop the draw, so it tests ALWAYS and the epilog writes
    * NaN, which fails.
    */
   bool depth_never;

   /* If the epilog interpolates the depth (agx_fs_epilog_reads_z or
    * store_depth), the coefficient register for it, past the main shader's and
    * the prolog's.
    */
   uint8_t cf_base;

   /* The tilebuffer holds the stored depth (agx_tilebuffer_layout::depth_slot),
    * and this draw writes it there, to 16 bits' precision for a D16 buffer.
    */
   bool depth_slot, store_depth, depth_unorm16;

   /* The depth bounds test runs here, not in the prolog: the shader has side
    * effects, and its tests are late.
    */
   bool bounds_test;

   /* G15: agx_fs_marks. No code of the epilog's depends on it. */
   bool marks;

   /* In the root table: the two bounds, and the two floats the written depth is
    * clamped to
    */
   uint16_t bounds_root_B, clamp_root_B;
};

/* Whether an epilog with alpha to coverage takes it from a colour, and so runs
 * the tests: the alpha is that of the output at location 0, whichever attachment
 * receives it. One the shader does not write is undefined, and is taken as 1 as
 * nir_lower_alpha_to_coverage does: there is nothing to do.
 */
static inline bool
agx_fs_epilog_covers_alpha(const struct agx_fs_epilog_link_info *link)
{
   return link->loc0_alpha;
}

/* A shader that runs once per pixel exports one depth. Where that stands for
 * the interpolated depth of several samples, the epilog interpolates theirs.
 */
static inline bool
agx_fs_epilog_reads_z(const struct agx_fs_epilog_key *key)
{
   return key->link.write_z && key->link.interpolated_z && !key->depth_never &&
          !key->link.sample_shading && key->nr_samples > 1;
}

void agx_nir_vs_prolog(struct nir_builder *b, const void *key_);
void agx_nir_fs_epilog(struct nir_builder *b, const void *key_);
bool agx_fs_epilog_reads_target(const struct agx_fs_epilog_key *key,
                                unsigned rt);
bool agx_nir_lower_fs_colours_in_main(nir_shader *s,
                                      const struct agx_fs_epilog_key *state);
bool agx_fs_link_marks(struct agx_linked_shader *linked,
                       const struct agx_fs_epilog_key *key);
void agx_nir_fs_prolog(struct nir_builder *b, const void *key_);

bool agx_nir_gather_vs_inputs(nir_shader *s,
                              BITSET_WORD *attrib_components_read);

bool agx_nir_lower_vs_input_to_prolog(nir_shader *s, unsigned *vin_stack_B);

bool agx_nir_lower_fs_output_to_epilog(nir_shader *s,
                                       struct agx_fs_epilog_link_info *out);

bool agx_nir_lower_fs_active_samples_to_register(nir_shader *s);

bool agx_nir_lower_non_monolithic_uniforms(nir_shader *nir, unsigned nr);
