/*
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include "gallium/include/pipe/p_defines.h"
#include "poly/cl/libpoly.h"
#include "poly/nir/poly_nir.h"
#include "util/format/u_formats.h"
#include "util/u_debug.h"
#include "agx_abi.h"
#include "agx_linker.h"
#include "agx_nir.h"
#include "agx_nir_lower_vbo.h"
#include "agx_pack.h"
#include "agx_tilebuffer.h"
#include "libagx.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_lower_blend.h"
#include "shader_enums.h"

/*
 * Insert code into a fragment shader to lower polygon stipple. The stipple is
 * passed in a sideband, rather than requiring a texture binding. This is
 * simpler for drivers to integrate and might be more efficient.
 */
static bool
agx_nir_lower_poly_stipple(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   /* Insert at the beginning for performance. */
   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   /* The stipple coordinate is defined at the window coordinate mod 32. It's
    * reversed along the X-axis to simplify the driver, hence the NOT.
    */
   nir_def *raw = nir_u2u32(b, nir_load_pixel_coord(b));
   nir_def *coord = nir_umod_imm(
      b,
      nir_vec2(b, nir_inot(b, nir_channel(b, raw, 0)), nir_channel(b, raw, 1)),
      32);

   /* Extract the column from the packed bitfield */
   nir_def *pattern = nir_load_polygon_stipple_agx(b, nir_channel(b, coord, 1));
   nir_def *bit = nir_ubitfield_extract(b, pattern, nir_channel(b, coord, 0),
                                        nir_imm_int(b, 1));

   /* Discard fragments where the pattern is 0 */
   nir_demote_if(b, nir_ieq_imm(b, bit, 0));
   s->info.fs.uses_discard = true;

   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

static int
map_vs_part_uniform(nir_intrinsic_instr *intr, unsigned nr_attribs)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vbo_base_agx:
      return AGX_ABI_VUNI_VBO_BASE(nir_src_as_uint(intr->src[0]));

   case nir_intrinsic_load_attrib_clamp_agx:
      return AGX_ABI_VUNI_VBO_CLAMP(nr_attribs, nir_src_as_uint(intr->src[0]));

   case nir_intrinsic_load_first_vertex:
      return AGX_ABI_VUNI_FIRST_VERTEX(nr_attribs);

   case nir_intrinsic_load_base_instance:
      return AGX_ABI_VUNI_BASE_INSTANCE(nr_attribs);

   case nir_intrinsic_load_vertex_param_buffer_poly:
      return AGX_ABI_VUNI_VERTEX_PARAMS(nr_attribs);

   default:
      return -1;
   }
}

static int
map_fs_part_uniform(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_blend_const_color_r_float:
      return AGX_ABI_FUNI_BLEND_R;

   case nir_intrinsic_load_blend_const_color_g_float:
      return AGX_ABI_FUNI_BLEND_G;

   case nir_intrinsic_load_blend_const_color_b_float:
      return AGX_ABI_FUNI_BLEND_B;

   case nir_intrinsic_load_blend_const_color_a_float:
      return AGX_ABI_FUNI_BLEND_A;

   default:
      return -1;
   }
}

static bool
lower_non_monolithic_uniforms(nir_builder *b, nir_intrinsic_instr *intr,
                              void *data)
{
   int unif;
   if (b->shader->info.stage == MESA_SHADER_VERTEX) {
      unsigned *nr_attribs = data;
      unif = map_vs_part_uniform(intr, *nr_attribs);
   } else {
      unif = map_fs_part_uniform(intr);
   }

   if (unif >= 0) {
      b->cursor = nir_instr_remove(&intr->instr);
      nir_def *load = nir_load_preamble(b, 1, intr->def.bit_size, .base = unif);
      nir_def_rewrite_uses(&intr->def, load);
      return true;
   } else if (intr->intrinsic == nir_intrinsic_load_texture_handle_agx) {
      /* G15 counts 32 B entries, not bytes */
      bool g15 =
         b->shader->info.stage == MESA_SHADER_FRAGMENT && data && *(bool *)data;

      b->cursor = nir_instr_remove(&intr->instr);
      nir_def *offs = nir_u2u32(b, intr->src[0].ssa);
      if (!g15)
         offs = nir_imul_imm(b, offs, AGX_TEXTURE_LENGTH);
      nir_def_rewrite_uses(&intr->def,
                           nir_bindless_image_agx(b, offs, .desc_set = 0));
      return true;
   } else {
      return false;
   }
}

bool
agx_nir_lower_non_monolithic_uniforms(nir_shader *nir, unsigned nr)
{
   return nir_shader_intrinsics_pass(nir, lower_non_monolithic_uniforms,
                                     nir_metadata_control_flow, &nr);
}

static bool
lower_dynamic_stride(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_vs_prolog_key *key = data;

   if (intr->intrinsic != nir_intrinsic_load_vbo_stride_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned nr = DIV_ROUND_UP(BITSET_LAST_BIT(key->component_mask), 4);
   nir_def *root =
      nir_load_preamble(b, 1, 64, .base = AGX_ABI_VUNI_COUNT_VK(nr));
   nir_def *offset_B = nir_iadd_imm(b, nir_imul_imm(b, intr->src[0].ssa, 4),
                                    key->dynamic_strides_B);

   nir_def_replace(
      &intr->def,
      nir_load_global_constant(b, 1, 32, nir_iadd(b, root, nir_u2u64(b, offset_B))));
   return true;
}

static bool
lower_adjacency(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_vs_prolog_key *key = data;
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;

   nir_def *id = nir_load_vertex_id(b);

   if (key->adjacency == MESA_PRIM_LINES_ADJACENCY) {
      id = poly_map_to_line_adj(b, id);
   } else if (key->adjacency == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) {
      id = poly_map_to_tri_strip_adj(b, id,
                                     nir_imm_bool(b, key->flatshade_first));
   } else if (key->adjacency == MESA_PRIM_LINE_STRIP_ADJACENCY) {
      id = poly_map_to_line_strip_adj(b, id);
   } else if (key->adjacency == MESA_PRIM_TRIANGLES_ADJACENCY) {
      /* Sequence (0, 2, 4), (6, 8, 10), ... */
      id = nir_imul_imm(b, id, 2);
   } else {
      UNREACHABLE("unknown");
   }

   id = poly_nir_load_vertex_id(b, id);

   nir_def_replace(&intr->def, id);
   return true;
}

/*
 * An index size read at run time puts control flow around the vertex ID's
 * load, and exports belong in the last block. Their sources, written at the top
 * level, dominate it.
 */
static void
sink_exports(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *last = nir_impl_last_block(impl);

   nir_foreach_block(block, impl) {
      if (block == last)
         continue;

      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_export_agx) {

            nir_instr_move(nir_after_block(last), instr);
         }
      }
   }

   nir_progress(true, impl, nir_metadata_control_flow);
}

void
agx_nir_vs_prolog(nir_builder *b, const void *key_)
{
   const struct agx_vs_prolog_key *key = key_;
   b->shader->info.stage = MESA_SHADER_VERTEX;
   b->shader->info.name = "VS prolog";

   /* First, construct a passthrough shader reading each attribute and exporting
    * the value. We also need to export vertex/instance ID in their usual regs.
    */
   if (!key->static_vi) {
      unsigned i = 0;
      nir_def *vec = NULL;
      unsigned vec_idx = ~0;
      BITSET_FOREACH_SET(i, key->component_mask, AGX_MAX_ATTRIBS * 4) {
         unsigned a = i / 4;
         unsigned c = i % 4;

         if (vec_idx != a) {
            vec = nir_load_input(b, 4, 32, nir_imm_int(b, 0), .base = a);
            vec_idx = a;
         }

         nir_export_agx(b, nir_channel(b, vec, c),
                        .base = AGX_ABI_VIN_ATTRIB(i));
      }
   }

   if (!key->hw) {
      nir_export_agx(b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0),
                     .base = AGX_ABI_VIN_VERTEX_ID_ZERO_BASE);
   }

   nir_export_agx(b, nir_load_vertex_id(b), .base = AGX_ABI_VIN_VERTEX_ID);
   nir_export_agx(b, nir_load_instance_id(b), .base = AGX_ABI_VIN_INSTANCE_ID);

   /* Now lower the resulting program using the key */
   if (!key->static_vi) {
      agx_nir_lower_vbo(b->shader, key->attribs, key->robustness,
                        key->dynamic_strides_B != 0);

      if (key->dynamic_strides_B) {
         nir_shader_intrinsics_pass(b->shader, lower_dynamic_stride,
                                    nir_metadata_control_flow, (void *)key);
      }

      /* Clean up redundant vertex ID loads */
      if (!key->hw || key->adjacency) {
         NIR_PASS(_, b->shader, nir_opt_cse);
         NIR_PASS(_, b->shader, nir_opt_dce);
      }
   }

   if (!key->hw) {
      b->cursor = nir_before_impl(nir_shader_get_entrypoint(b->shader));
      poly_nir_lower_sw_vs(b->shader);
   } else if (key->adjacency) {
      nir_shader_intrinsics_pass(b->shader, lower_adjacency,
                                 nir_metadata_control_flow, (void *)key);
   }
   if (key->sw_index_size_B == AGX_SW_INDEX_SIZE_DYNAMIC) {
      poly_nir_lower_sysvals(b->shader);
      sink_exports(b->shader);
   } else {
      nir_inline_sysval(b->shader, nir_intrinsic_load_index_size_poly,
                        key->sw_index_size_B);
   }

   /* Finally, lower uniforms according to our ABI */
   unsigned nr = DIV_ROUND_UP(BITSET_LAST_BIT(key->component_mask), 4);
   agx_nir_lower_non_monolithic_uniforms(b->shader, nr);
   b->shader->info.io_lowered = true;
}

static bool
gather_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   unsigned idx = nir_src_as_uint(intr->src[0]) + nir_intrinsic_base(intr);
   unsigned comp = nir_intrinsic_component(intr);

   assert(intr->def.bit_size == 32 && "todo: push conversions up?");
   unsigned base = 4 * idx + comp;

   b->cursor = nir_before_instr(&intr->instr);
   BITSET_WORD *comps_read = data;
   nir_component_mask_t mask = nir_def_components_read(&intr->def);

   u_foreach_bit(c, mask) {
      BITSET_SET(comps_read, base + c);
   }

   return false;
}

bool
agx_nir_gather_vs_inputs(nir_shader *s, BITSET_WORD *attrib_components_read)
{
   return nir_shader_intrinsics_pass(
      s, gather_inputs, nir_metadata_control_flow, attrib_components_read);
}

static bool
lower_input_to_prolog(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   unsigned idx = nir_src_as_uint(intr->src[0]) + nir_intrinsic_base(intr);
   unsigned comp = nir_intrinsic_component(intr);

   assert(intr->def.bit_size == 32 && "todo: push conversions up?");
   unsigned base = 4 * idx + comp;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val =
      nir_load_exported_agx(b, intr->def.num_components, intr->def.bit_size,
                            .base = AGX_ABI_VIN_ATTRIB(base));

   nir_def_replace(&intr->def, val);
   return true;
}

bool
agx_nir_lower_vs_input_to_prolog(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, lower_input_to_prolog,
                                     nir_metadata_control_flow, NULL);
}

static bool
lower_active_samples_to_register(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_active_samples_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id =
      nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FIN_SAMPLE_MASK);

   nir_def_replace(&intr->def, id);
   return true;
}

static bool
lower_tests_zs_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool *value = data;
   if (intr->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
      return false;

   b->cursor = nir_instr_remove(&intr->instr);
   nir_def_rewrite_uses(&intr->def, nir_imm_intN_t(b, *value ? 0xFF : 0, 16));
   return true;
}

static bool
lower_tests_zs(nir_shader *s, bool value)
{
   if (!s->info.fs.uses_discard)
      return false;

   return nir_shader_intrinsics_pass(s, lower_tests_zs_intr,
                                     nir_metadata_control_flow, &value);
}

static inline bool
blend_uses_2src(struct agx_blend_rt_key rt)
{
   assert(rt.advanced_blend == false);
   const struct agx_blend_standard blend = agx_unpack_blend_standard(rt.mode);

   enum pipe_blendfactor factors[] = {
      blend.rgb_src_factor,
      blend.rgb_dst_factor,
      blend.alpha_src_factor,
      blend.alpha_dst_factor,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(factors); ++i) {
      switch (factors[i]) {
      case PIPE_BLENDFACTOR_SRC1_COLOR:
      case PIPE_BLENDFACTOR_SRC1_ALPHA:
      case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
      case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
         return true;
      default:
         break;
      }
   }

   return false;
}

static void
copy_colour(nir_builder *b, const struct agx_fs_epilog_key *key,
            unsigned out_rt, unsigned in_loc, bool dual_src,
            nir_def **shared_alpha)
{
   unsigned size = (key->link.size_32 & BITFIELD_BIT(in_loc)) ? 32 : 16;

   nir_def *value =
      nir_load_exported_agx(b, 4, size, .base = AGX_ABI_FOUT_COLOUR(in_loc));

   u_foreach_bit(c, (key->link.zero_channels >> (4 * in_loc)) & 0xf) {
      value = nir_vector_insert_imm(b, value, nir_imm_zero(b, 1, size), c);
   }

   if (key->link.loc0_w_1 && in_loc == 0) {
      value =
         nir_vector_insert_imm(b, value, nir_imm_floatN_t(b, 1.0, size), 3);
   } else if (key->link.alpha_shared & BITFIELD_BIT(in_loc)) {
      /* One load, so that the blends' clamp and 1 - alpha are computed once */
      if (!*shared_alpha) {
         unsigned src = key->link.alpha_src;
         *shared_alpha = nir_load_exported_agx(
            b, 1, size, .base = AGX_ABI_FOUT_COLOUR(src) + 3 * (size / 16));
      }

      value = nir_vector_insert_imm(b, value, *shared_alpha, 3);
   }

   nir_store_output(b, value, nir_imm_int(b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0 + out_rt,
                    .io_semantics.dual_source_blend_index = dual_src,
                    .src_type = nir_type_float | size);
}

/*
 * G15, Vulkan: whether this epilog takes Apple's pass rule. Its written mask
 * is only known to match the hardware for one sample and for B8G8R8A8 and
 * R8G8B8A8 targets (the formats Apple's capture used), none spilled.
 */
static bool
agx_fs_epilog_apple_pass(const struct agx_fs_epilog_key *key,
                         const struct agx_tilebuffer_layout *tib)
{
   if (!key->written_mask || !key->g15 || key->nr_samples > 1)
      return false;

   bool any = false;
   for (unsigned rt = 0; rt < ARRAY_SIZE(key->rt_formats); ++rt) {
      enum pipe_format format = key->rt_formats[rt];
      if (format == PIPE_FORMAT_NONE)
         continue;

      if ((format != PIPE_FORMAT_B8G8R8A8_UNORM &&
           format != PIPE_FORMAT_R8G8B8A8_UNORM) ||
          tib->spilled[rt])
         return false;

      any = true;
   }

   return any;
}

/*
 * G15: Apple's written mask (agxsGetShaderPassInfo, AGXMetalG15X_M1_272
 * 0x24bfaeff8). One bit a colour component of the bound targets, in target
 * order, R first. Past 17 components the components merge into units: at
 * level 1 a 4-component target's G and B, at level 2 a 3-component one's too,
 * at level 3 R, G and B of every target of 2 or more components. A unit is
 * marked when the draw writes any of it, and a draw that writes part of a
 * unit is translucent (*partial). The top bit is repeated up to bit 16.
 * Level 4 is not reached by 8 targets of 4 components or fewer.
 */
static uint32_t
agx_fs_epilog_written_units(const struct agx_fs_epilog_key *key, bool *partial)
{
   const unsigned room = 17;
   unsigned comps[8], written[8], n = 0;
   unsigned total = 0, count[5] = {0};

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->rt_formats); ++rt) {
      enum pipe_format format = key->rt_formats[rt];
      if (format == PIPE_FORMAT_NONE)
         continue;

      unsigned c = util_format_get_nr_components(format);
      int loc = key->remap[rt];
      bool stored = loc >= 0 && (key->link.loc_written & BITFIELD_BIT(loc));

      comps[n] = c;
      written[n] = stored ? (key->blend.rt[rt].colormask & BITFIELD_MASK(c)) : 0;
      total += c;
      count[c]++;
      n++;
   }

   unsigned level = 0, left = total;
   if (left > room) {
      level = 1;
      left -= count[4];
   }
   if (left > room) {
      level = 2;
      left -= count[3];
   }
   if (left > room) {
      level = 3;
      left -= count[2] + count[3] + count[4];
   }
   assert(left <= room && "level 4 is not reached");

   uint32_t out = 0;
   unsigned pos = 0;
   bool split = false;

   for (unsigned i = 0; i < n; ++i) {
      unsigned c = comps[i], w = written[i];

      if ((level == 1 && c == 4) || (level == 2 && c >= 3)) {
         /* {R}, {G, B}, {A} */
         split |= ((w >> 1) ^ (w >> 2)) & 1;
         w = ((w >> 1) & 6) | (w & 3);
         c--;
      } else if (level == 3 && c >= 2) {
         /* {R, G, B}, {A}: a 2-component target's G counts twice */
         unsigned rgb = (w & 7) | (c == 2 ? (w << 1) & 4 : 0);
         split |= rgb != 0 && rgb != 7;
         w = (((w >> 3) & 1) << 1) | (rgb != 0);
         c = c == 4 ? 2 : 1;
      }

      out |= w << pos;
      pos += c;
   }

   if (pos && pos < room && (out & BITFIELD_BIT(pos - 1)))
      out |= BITFIELD_MASK(room) & ~BITFIELD_MASK(pos);

   if (partial)
      *partial = split;

   return out;
}

void
agx_nir_fs_epilog(nir_builder *b, const void *key_)
{
   const struct agx_fs_epilog_key *key = key_;
   b->shader->info.stage = MESA_SHADER_FRAGMENT;
   b->shader->info.name = "FS epilog";

   /* First, construct a passthrough shader reading each colour and outputting
    * the value.
    */
   nir_def *shared_alpha = NULL;

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->remap); ++rt) {
      int location = key->remap[rt];

      /* Negative remaps indicate the attachment isn't written. */
      if (location >= 0 && key->link.loc_written & BITFIELD_BIT(location)) {
         copy_colour(b, key, rt, location, false, &shared_alpha);

         /* If this render target uses dual source blending, also copy the dual
          * source colour. While the copy_colour above is needed even for
          * missing attachments to handle alpha-to-coverage, this copy is only
          * for blending so should be suppressed for missing attachments to keep
          * the assert from blowing up on OpenGL.
          */
         if (!key->blend.rt[rt].advanced_blend &&
             blend_uses_2src(key->blend.rt[rt]) &&
             key->rt_formats[rt] != PIPE_FORMAT_NONE) {

            assert(location == 0);
            copy_colour(b, key, rt, 1, true, &shared_alpha);
         }
      }
   }

   /* Grab registers early, this has to happen in the first block. */
   nir_def *sample_id = NULL, *write_samples = NULL;
   if (key->link.sample_shading) {
      sample_id =
         nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FOUT_SAMPLE_MASK);
   }

   if (key->link.sample_mask_after_force_early) {
      write_samples =
         nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FOUT_WRITE_SAMPLES);
   }

   /* Now lower the resulting program using the key */
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(key->rt_formats, ARRAY_SIZE(key->rt_formats),
                                  key->nr_samples, true, key->g15);

   if (key->force_small_tile)
      tib.tile_size = 16 * 16;

   bool force_translucent = false;
   nir_lower_blend_options opts = {
      .scalar_blend_const = true,
      .logicop_enable = key->blend.logicop_enable,
      .logicop_func = key->blend.logicop_func,
   };

   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");

   for (unsigned i = 0; i < 8; ++i) {
      if (key->blend.rt[i].advanced_blend) {
         const struct agx_blend_advanced blend =
            agx_unpack_blend_advanced(key->blend.rt[i].mode);

         opts.rt[i] = (nir_lower_blend_rt){
            .format = key->rt_formats[i],
            .advanced_blend = true,
            .colormask = key->blend.rt[i].colormask,
            .blend_mode = blend.op,
            .src_premultiplied = blend.src_premultiplied,
            .dst_premultiplied = blend.dst_premultiplied,
            .overlap = blend.overlap,
         };
      } else {
         const struct agx_blend_standard blend =
            agx_unpack_blend_standard(key->blend.rt[i].mode);

         opts.rt[i] = (nir_lower_blend_rt){
            .format = key->rt_formats[i],

            .rgb.src_factor = blend.rgb_src_factor,
            .rgb.dst_factor = blend.rgb_dst_factor,
            .rgb.func = blend.rgb_func,

            .alpha.src_factor = blend.alpha_src_factor,
            .alpha.dst_factor = blend.alpha_dst_factor,
            .alpha.func = blend.alpha_func,

            .colormask = key->blend.rt[i].colormask,
         };
      }
   }

   /* It's more efficient to use masked stores (with
    * agx_nir_lower_tilebuffer) than to emulate colour masking with
    * nir_lower_blend.
    */
   uint8_t colormasks[8] = {0};

   for (unsigned i = 0; i < 8; ++i) {
      if (key->rt_formats[i] == PIPE_FORMAT_NONE)
         continue;

      if (agx_tilebuffer_supports_mask(&tib, i)) {
         colormasks[i] = key->blend.rt[i].colormask;
         opts.rt[i].colormask = (uint8_t)BITFIELD_MASK(4);
      } else {
         colormasks[i] = (uint8_t)BITFIELD_MASK(4);
      }

      /* If not all bound RTs are fully written to, we need to force
       * translucent pass type. agx_nir_lower_tilebuffer will take
       * care of this for its own colormasks input.
       */
      unsigned comps = util_format_get_nr_components(key->rt_formats[i]);
      if ((opts.rt[i].colormask & BITFIELD_MASK(comps)) !=
          BITFIELD_MASK(comps)) {
         force_translucent = true;
      }
   }

   /* G15, Vulkan: Apple's pass rule. A masked store or an unwritten target
    * leaves the draw opaque (or punch-through), its written mask leaving out
    * what it does not write, unless the write splits a unit of the mask.
    */
   bool apple_pass = agx_fs_epilog_apple_pass(key, &tib);
   if (apple_pass) {
      bool partial;
      agx_fs_epilog_written_units(key, &partial);
      force_translucent |= partial;
   }

   /* Alpha-to-coverage must be lowered before alpha-to-one */
   if (key->blend.alpha_to_coverage)
      NIR_PASS(_, b->shader, nir_lower_alpha_to_coverage, false,
               NULL);

   /* Depth/stencil writes must be deferred until after all discards,
    * particularly alpha-to-coverage.
    */
   if (key->link.write_z || key->link.write_s) {
      nir_store_zs_agx(
         b, nir_imm_intN_t(b, 0xFF, 16),
         nir_load_exported_agx(b, 1, 32, .base = AGX_ABI_FOUT_Z),
         nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FOUT_S),
         .base = (key->link.write_z ? 1 : 0) | (key->link.write_s ? 2 : 0));

      if (key->link.write_z)
         b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);

      if (key->link.write_s)
         b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_STENCIL);
   }

   /* Alpha-to-one must be lowered before blending */
   if (key->blend.alpha_to_one)
      NIR_PASS(_, b->shader, nir_lower_alpha_to_one);

   NIR_PASS(_, b->shader, nir_lower_blend, &opts);

   unsigned rt_spill = key->link.rt_spill_base;
   NIR_PASS(_, b->shader, agx_nir_lower_tilebuffer, &tib, colormasks, &rt_spill,
            write_samples, &force_translucent, apple_pass);
   NIR_PASS(_, b->shader, agx_nir_lower_texture_gen, key->g15);
   NIR_PASS(_, b->shader, agx_nir_lower_multisampled_image_store, key->g15);

   /* If the API shader runs once per sample, then the epilog runs once per
    * sample as well, so we need to lower our code to run for a single sample.
    *
    * If the API shader runs once per pixel, then the epilog runs once per
    * pixel. So we run through the monolithic MSAA lowering, which wraps the
    * epilog in the sample loop if needed. This localizes sample shading
    * to the epilog, when sample shading is not used but blending is.
    */
   if (key->link.sample_shading) {
      /* Lower the resulting discards. Done in agx_nir_lower_monolithic_msaa for
       * the pixel shaded path. Must be done before agx_nir_lower_to_per_sample
       * to avoid duplicating tests.
       */
      if (key->blend.alpha_to_coverage) {
         NIR_PASS(_, b->shader, agx_nir_lower_sample_mask);
      }

      NIR_PASS(_, b->shader, agx_nir_lower_to_per_sample);
      NIR_PASS(_, b->shader, agx_nir_lower_fs_active_samples_to_register);

      /* Ensure the sample ID is preserved in register. We do this late since it
       * has to go in the last block, and the above passes might add control
       * flow when lowering.
       */
      b->cursor = nir_after_impl(b->impl);
      nir_export_agx(b, sample_id, .base = AGX_ABI_FIN_SAMPLE_MASK);
   } else {
      NIR_PASS(_, b->shader, agx_nir_lower_monolithic_msaa, key->nr_samples);
   }

   /* Finally, lower uniforms according to our ABI */
   bool g15 = key->g15;
   nir_shader_intrinsics_pass(b->shader, lower_non_monolithic_uniforms,
                              nir_metadata_control_flow, &g15);

   /* There is no shader part after the epilog, so we're always responsible for
    * running our own tests, unless the fragment shader forced early tests.
    */
   NIR_PASS(_, b->shader, lower_tests_zs, !key->link.already_ran_zs);

   /* [tr] AGX_TR_EPI_TRANSL=1: every draw's pass translucent, whatever it
    * stores: with HK_TR_EPI=full, the whole store's code at today's pass types
    */
   static int tr_transl = -1;
   if (tr_transl < 0) {
      tr_transl = debug_get_bool_option("AGX_TR_EPI_TRANSL", false);
      if (tr_transl)
         fprintf(stderr, "[tr] AGX_TR_EPI_TRANSL on\n");
   }
   force_translucent |= tr_transl;

   b->shader->info.io_lowered = true;
   b->shader->info.fs.uses_fbfetch_output |= force_translucent;
   b->shader->info.fs.uses_sample_shading = key->link.sample_shading;
}

/*
 * G15: the written mask (occlusion query 2's word) of a fragment program
 * linked with this epilog. Under Apple's pass rule it is Apple's, emitted for
 * every pass type: under an opaque or punch-through draw the hardware drops
 * earlier work, the background's load among it, only for the units the draw
 * marks, and an earlier draw must mark what it wrote for a later partial draw
 * to keep it (inferred, opqprobe).
 *
 * Otherwise only an opaque draw marks anything: bit w for tile buffer word w
 * it overwrites in full, the top word's bit repeated up to bit 16, which such
 * a draw (every bound target written) turns into all 17 bits. A word is
 * written when each render target byte in it belongs to a target the epilog
 * stores in full: its location written, every component in the colour mask,
 * blending off, not spilled. A program that reads the tile buffer, discards,
 * writes memory or runs a logic op or alpha-to-coverage marks none. At 2 or 4
 * samples nothing is marked: there a marked word fails dEQP-VK's sample
 * location, raster sample and sampled image cases (78 of a tenth), as if a
 * draw covering part of a pixel dropped the samples it leaves (not traced).
 */
uint32_t
agx_fs_epilog_tib_written(const struct agx_fs_epilog_key *key,
                          const struct agx_linked_shader *linked)
{
   if (linked->no_op || key->nr_samples > 1)
      return 0;

   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(key->rt_formats, ARRAY_SIZE(key->rt_formats),
                                  key->nr_samples, true, key->g15);

   if (agx_fs_epilog_apple_pass(key, &tib))
      return agx_fs_epilog_written_units(key, NULL);

   if (linked->writes_memory || key->blend.logicop_enable ||
       key->blend.alpha_to_coverage)
      return 0;

   agx_unpack(NULL, &linked->fragment_control, FRAGMENT_CONTROL, fc);
   if (fc.pass_type != AGX_PASS_TYPE_OPAQUE)
      return 0;

   unsigned words = DIV_ROUND_UP(tib.sample_size_B, 4);
   if (words > 17)
      return 0;

   const unsigned replace = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   uint64_t held = 0, written = 0;

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->rt_formats); ++rt) {
      enum pipe_format format = key->rt_formats[rt];
      if (format == PIPE_FORMAT_NONE || tib.spilled[rt])
         continue;

      unsigned offset = agx_tilebuffer_offset_B(&tib, rt);
      unsigned size =
         util_format_get_blocksize(agx_tilebuffer_physical_format(&tib, rt));
      uint64_t bytes = BITFIELD64_RANGE(offset, size);
      held |= bytes;

      struct agx_blend_rt_key blend = key->blend.rt[rt];
      unsigned need = BITFIELD_MASK(util_format_get_nr_components(format));
      int loc = key->remap[rt];

      if (loc >= 0 && (key->link.loc_written & BITFIELD_BIT(loc)) &&
          !blend.advanced_blend && blend.mode == replace &&
          (blend.colormask & need) == need)
         written |= bytes;
   }

   /* No target held: nothing to drop */
   if (!held)
      return 0;

   uint32_t out = 0;
   for (unsigned w = 0; w < words; ++w) {
      uint64_t word = BITFIELD64_RANGE(4 * w, 4) & held;
      if ((written & word) == word)
         out |= BITFIELD_BIT(w);
   }

   if (out & BITFIELD_BIT(words - 1))
      out |= BITFIELD_MASK(17) & ~BITFIELD_MASK(words);

   return out;
}

struct lower_epilog_ctx {
   struct agx_fs_epilog_link_info *info;
   nir_variable *masked_samples;
};

static bool
lower_output_to_epilog(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_epilog_ctx *ctx = data;
   struct agx_fs_epilog_link_info *info = ctx->info;

   if (intr->intrinsic == nir_intrinsic_store_zs_agx) {
      assert(nir_src_as_uint(intr->src[0]) == 0xff && "msaa not yet lowered");
      b->cursor = nir_instr_remove(&intr->instr);

      unsigned base = nir_intrinsic_base(intr);
      info->write_z = !!(base & 1);
      info->write_s = !!(base & 2);

      if (info->write_z)
         nir_export_agx(b, intr->src[1].ssa, .base = AGX_ABI_FOUT_Z);

      if (info->write_s)
         nir_export_agx(b, intr->src[2].ssa, .base = AGX_ABI_FOUT_S);

      return true;
   }

   if (intr->intrinsic == nir_intrinsic_demote_samples &&
       b->shader->info.fs.early_fragment_tests) {

      if (!ctx->masked_samples) {
         b->cursor = nir_before_impl(nir_shader_get_entrypoint(b->shader));

         ctx->masked_samples =
            nir_local_variable_create(b->impl, glsl_uint16_t_type(), NULL);

         nir_store_var(b, ctx->masked_samples, nir_imm_intN_t(b, 0xFF, 16),
                       nir_component_mask(1));
      }

      b->cursor = nir_before_instr(&intr->instr);

      nir_def *mask = nir_load_var(b, ctx->masked_samples);
      nir_def *mask_2 =
         nir_ixor(b, intr->src[0].ssa, nir_imm_intN_t(b, 0xff, 16));

      mask = nir_iand(b, mask, mask_2);
      nir_store_var(b, ctx->masked_samples, mask, nir_component_mask(1));

      nir_instr_remove(&intr->instr);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   /* Fix up gl_FragColor */
   if (sem.location == FRAG_RESULT_COLOR) {
      sem.location = FRAG_RESULT_DATA0;
      info->broadcast_rt0 = true;
   }

   /* We don't use the epilog for sample mask writes */
   if (sem.location < FRAG_RESULT_DATA0)
      return false;

   /* Determine the ABI location. Dual source blending aliases a second
    * render target, so get that out of the way now.
    */
   unsigned loc = sem.location - FRAG_RESULT_DATA0;
   loc += nir_src_as_uint(intr->src[1]);

   if (sem.dual_source_blend_index) {
      assert(loc == 0);
      loc = 1;
   }

   b->cursor = nir_instr_remove(&intr->instr);
   nir_def *vec = intr->src[0].ssa;

   info->loc_written |= BITFIELD_BIT(loc);

   if (vec->bit_size == 32)
      info->size_32 |= BITFIELD_BIT(loc);
   else
      assert(vec->bit_size == 16);

   uint32_t one_f = (vec->bit_size == 32 ? fui(1.0) : _mesa_float_to_half(1.0));
   unsigned comp = nir_intrinsic_component(intr);

   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      nir_scalar s = nir_scalar_resolved(vec, c);
      if (loc == 0 && c == 3 && nir_scalar_is_const(s) &&
          nir_scalar_as_uint(s) == one_f) {

         info->loc0_w_1 = true;
      } else if ((info->zero_channels & BITFIELD_BIT(4 * loc + comp + c)) ||
                 (comp + c == 3 && (info->alpha_shared & BITFIELD_BIT(loc)) &&
                  loc != info->alpha_src)) {
         /* The epilog knows this channel's value */
      } else {
         unsigned stride = vec->bit_size / 16;

         nir_export_agx(b, nir_channel(b, vec, c),
                        .base = AGX_ABI_FOUT_COLOUR(loc) + (comp + c) * stride);
      }
   }

   return true;
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   if (a.def->bit_size != b.def->bit_size)
      return false;

   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   return nir_scalar_equal(a, b);
}

/*
 * What the epilog can know of the colours from the main shader alone: channels
 * written as zero, and an alpha several locations share (a G-buffer's usual
 * form). Only outputs written once, in the last block, count: their value is
 * the value at the end of the shader whatever path was taken.
 */
static void
gather_known_outputs(nir_shader *s, struct agx_fs_epilog_link_info *info)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_block *last = nir_impl_last_block(impl);
   uint32_t written = 0, bad = 0, zero = 0;
   nir_scalar alpha[8];

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (sem.location == FRAG_RESULT_COLOR || sem.dual_source_blend_index)
            return;

         if (sem.location < FRAG_RESULT_DATA0)
            continue;

         unsigned loc = sem.location - FRAG_RESULT_DATA0;
         loc += nir_src_as_uint(intr->src[1]);
         unsigned comp = nir_intrinsic_component(intr);

         u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
            uint32_t bit = BITFIELD_BIT(4 * loc + comp + c);
            nir_scalar v = nir_scalar_resolved(intr->src[0].ssa, c);

            if ((written & bit) || block != last)
               bad |= bit;

            written |= bit;

            if (nir_scalar_is_const(v) && nir_scalar_as_uint(v) == 0)
               zero |= bit;

            if (comp + c == 3)
               alpha[loc] = v;
         }
      }
   }

   info->zero_channels = zero & ~bad;

   int src = -1;
   for (unsigned loc = 0; loc < ARRAY_SIZE(alpha); ++loc) {
      uint32_t bit = BITFIELD_BIT(4 * loc + 3);
      if (!(written & bit) || (bad & bit) || (info->zero_channels & bit))
         continue;

      /* Location 0's constant 1 is not exported (loc0_w_1) */
      if (loc == 0 && nir_scalar_is_const(alpha[0]))
         continue;

      if (src < 0) {
         src = loc;
      } else if (same_scalar(alpha[src], alpha[loc])) {
         info->alpha_shared |= BITFIELD_BIT(src) | BITFIELD_BIT(loc);
      }
   }

   info->alpha_src = info->alpha_shared ? src : 0;
}

bool
agx_nir_lower_fs_output_to_epilog(nir_shader *s,
                                  struct agx_fs_epilog_link_info *out)
{
   struct lower_epilog_ctx ctx = {.info = out};

   /* [tr] AGX_TR_P1=1: the epilog learns the known outputs */
   const char *tr_p1 = getenv("AGX_TR_P1");
   if (tr_p1 && tr_p1[0] == '1')
      gather_known_outputs(s, out);

   nir_shader_intrinsics_pass(s, lower_output_to_epilog,
                              nir_metadata_control_flow, &ctx);

   if (ctx.masked_samples) {
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));

      nir_export_agx(&b, nir_load_var(&b, ctx.masked_samples),
                     .base = AGX_ABI_FOUT_WRITE_SAMPLES);
      out->sample_mask_after_force_early = true;

      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, s, nir_lower_vars_to_ssa);
         NIR_PASS(progress, s, nir_opt_dce);
      } while (progress);
   }

   out->sample_shading = s->info.fs.uses_sample_shading;
   return true;
}

bool
agx_nir_lower_fs_active_samples_to_register(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, lower_active_samples_to_register,
                                     nir_metadata_control_flow, NULL);
}

static bool
agx_nir_lower_stats_fs(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);
   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_push_if(b, nir_inot(b, nir_load_helper_invocation(b, 1)));
   nir_def *samples = nir_bit_count(b, nir_load_sample_mask_in(b));
   unsigned query = PIPE_STAT_QUERY_PS_INVOCATIONS;

   nir_def *addr = nir_load_stat_query_address_poly(b, .base = query);
   nir_global_atomic(b, 32, addr, samples, .atomic_op = nir_atomic_op_iadd);

   nir_pop_if(b, NULL);
   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

/*
 * Conservative rasterization: the triangle was widened, so keep only the
 * pixels whose square touches it. The vertex shader wrote its bounding box and
 * its edge functions (>= -0.5 at the centre iff the square touches the edge's
 * half-plane) as linear varyings, which are tested at the pixel centre.
 */
static bool
agx_nir_lower_conservative_fs(nir_shader *s, enum agx_conservative_test test)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);
   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_def *bary = nir_load_barycentric_pixel(
      b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
   nir_def *centre =
      nir_fadd_imm(b, nir_u2f32(b, nir_load_pixel_coord(b)), 0.5);

   nir_def *box = nir_load_interpolated_input(
      b, 4, 32, bary, nir_imm_int(b, 0), .dest_type = nir_type_float32,
      .io_semantics.location = POLY_VARYING_SLOT_CONSERVATIVE_BOX,
      .io_semantics.num_slots = 1);

   nir_def *touches =
      nir_iand(b,
               nir_ball(b, nir_fge(b, nir_fadd_imm(b, centre, 0.5),
                                   nir_trim_vector(b, box, 2))),
               nir_ball(b, nir_fge(b, nir_channels(b, box, 0xc),
                                   nir_fadd_imm(b, centre, -0.5))));

   if (test == AGX_CONSERVATIVE_BOX_EDGES) {
      nir_def *edges = nir_load_interpolated_input(
         b, 3, 32, bary, nir_imm_int(b, 0), .dest_type = nir_type_float32,
         .io_semantics.location = POLY_VARYING_SLOT_CONSERVATIVE_EDGES,
         .io_semantics.num_slots = 1);

      touches = nir_iand(b, touches, nir_ball(b, nir_fge_imm(b, edges, -0.5)));
      s->info.inputs_read |=
         BITFIELD64_BIT(POLY_VARYING_SLOT_CONSERVATIVE_EDGES);
   }

   nir_demote_if(b, nir_inot(b, touches));

   s->info.inputs_read |= BITFIELD64_BIT(POLY_VARYING_SLOT_CONSERVATIVE_BOX);
   s->info.fs.uses_discard = true;
   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

void
agx_nir_fs_prolog(nir_builder *b, const void *key_)
{
   const struct agx_fs_prolog_key *key = key_;
   b->shader->info.stage = MESA_SHADER_FRAGMENT;
   b->shader->info.name = "FS prolog";

   /* First, insert code for any emulated features */
   if (key->api_sample_mask != 0xff) {
      /* Kill samples that are NOT covered by the mask */
      nir_demote_samples(b, nir_imm_intN_t(b, key->api_sample_mask ^ 0xff, 16));
      b->shader->info.fs.uses_discard = true;
   }

   if (key->statistics) {
      NIR_PASS(_, b->shader, agx_nir_lower_stats_fs);
   }

   if (key->cull_distance_size) {
      NIR_PASS(_, b->shader, agx_nir_lower_cull_distance_fs,
               key->cull_distance_size);
   }

   if (key->polygon_stipple) {
      NIR_PASS(_, b->shader, agx_nir_lower_poly_stipple);
   }

   /* Last, so it runs first: it stands in for rasterization */
   if (key->conservative) {
      NIR_PASS(_, b->shader, agx_nir_lower_conservative_fs, key->conservative);
   }

   /* Then, lower the prolog */
   NIR_PASS(_, b->shader, agx_nir_lower_discard_zs_emit);
   NIR_PASS(_, b->shader, agx_nir_lower_sample_mask);
   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass,
            lower_non_monolithic_uniforms, nir_metadata_control_flow, NULL);
   NIR_PASS(_, b->shader, lower_tests_zs, key->run_zs_tests);

   b->shader->info.io_lowered = true;
}
