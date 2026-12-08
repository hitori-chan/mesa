/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2021 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_instr_set.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "asahi/lib/agx_abi.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_nir_texture.h"
#include "nir.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "nir_opcodes.h"

static nir_preamble_class
preamble_class(nir_def *def)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);
   if (!intr || (nir_intrinsic_has_desc_set(intr) &&
                 nir_intrinsic_desc_set(intr) >= 32 /* encoding restriction */))
      return nir_preamble_class_general;

   if (intr->intrinsic == nir_intrinsic_bindless_image_agx)
      return nir_preamble_class_image;
   else if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx)
      return nir_preamble_class_sampler;
   else
      return nir_preamble_class_general;
}

static void
def_size(nir_def *def, unsigned *size, unsigned *align,
         nir_preamble_class *class)
{
   unsigned bit_size = MAX2(def->bit_size, 16);

   *size = (bit_size * def->num_components) / 16;
   *align = bit_size / 16;
   *class = preamble_class(def);
}

static bool
all_uses_float(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *use_alu = nir_instr_as_alu(use_instr);
      unsigned src_index = ~0;
      for (unsigned i = 0; i < nir_op_infos[use_alu->op].num_inputs; i++) {
         if (&use_alu->src[i].src == use) {
            src_index = i;
            break;
         }
      }

      assert(src_index != ~0);
      nir_alu_type src_type = nir_alu_type_get_base_type(
         nir_op_infos[use_alu->op].input_types[src_index]);

      if (src_type != nir_type_float)
         return false;

      /* No float modifiers on G13 */
      if (use_alu->op == nir_op_fmax || use_alu->op == nir_op_fmin)
         return false;
   }

   return true;
}

static float
alu_cost(nir_alu_instr *alu)
{
   /* TODO: Model 64-bit better */
   if (alu->def.bit_size == 64)
      return 10.0f;

   switch (alu->op) {
   case nir_op_fsat:
   case nir_op_f2fmp:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_iadd:
   case nir_op_inot:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_feq:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_fneu:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_isub:
   case nir_op_ineg:
   case nir_op_bcsel:
   case nir_op_b2b1:
   case nir_op_b2b32:
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_i2i32:
   case nir_op_i2i16:
   case nir_op_u2u32:
   case nir_op_u2u16:
   case nir_op_u2u8:
   case nir_op_i2i8:
   case nir_op_iadd_sat:
   case nir_op_isub_sat:
   case nir_op_uadd_sat:
   case nir_op_usub_sat:
   case nir_op_iabs:
      /* SCIB */
      return 1.0;

   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_bit_count:
   case nir_op_bitfield_reverse:
   case nir_op_ufind_msb:
   case nir_op_imul:
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_flog2:
   case nir_op_fexp2:
   case nir_op_extr_agx:
   case nir_op_ubitfield_extract:
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_i2fmp:
   case nir_op_i2f16:
   case nir_op_i2f32:
   case nir_op_u2fmp:
   case nir_op_u2f16:
   case nir_op_u2f32:
   case nir_op_interleave:
      /* IC */
      return 4.0;

   case nir_op_frcp:
      /* IC */
      return 6.0;

   case nir_op_frsq:
      /* IC */
      return 8.0;

   case nir_op_fsqrt:
      /* IC + F32 */
      return 8.5;

   case nir_op_imul_high:
   case nir_op_umul_high:
   case nir_op_imul_2x32_64:
   case nir_op_umul_2x32_64:
      /* IC */
      return 8.0;

   case nir_op_fsin_agx:
      /* 2 IC + 1 F32 in parallel */
      return 8.5;

   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_f2f32:
      /* Float source modifiers will be propagated */
      return all_uses_float(&alu->def) ? 0.0 : 1.0;

   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_pack_32_2x16_split:
   case nir_op_pack_64_2x32_split:
   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
   case nir_op_extract_i8:
   case nir_op_extract_u8:
   case nir_op_extract_i16:
   case nir_op_extract_u16:
      /* We optimistically assume that moves get coalesced */
      return 0.0;

   default:
      /* Shrug */
      return 2.0;
   }
}

static float
instr_cost(nir_instr *instr, const void *data)
{
   switch (instr->type) {
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
         /* The shader waits for it: before ten ALU instructions in the uniforms */
         return 40.0;
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse:
         return 1.0;
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         /* It's worth promoting even with a constant source, but it doesn't
          * turn into instructions so should be less than any other normal
          * instruction... But just enough to get over the image rewrite_cost.
          */
         return 2.5;
      default:
         /* Assume it's a sysval or something */
         return 0.0;
      }

   case nir_instr_type_tex:
      /* Texturing involes lots of memory bandwidth */
      return 20.0;

   case nir_instr_type_alu:
      return alu_cost(nir_instr_as_alu(instr));

   default:
      return 1.0;
   }
}

static float
rewrite_cost(nir_def *def, const void *data)
{
   bool mov_needed = false, vectorizable = true;
   nir_foreach_use(use, def) {
      nir_instr *parent_instr = nir_src_use_instr(use);
      if (parent_instr->type == nir_instr_type_tex) {
         /* TODO: Maybe check the source index, but biases can be uniform */
         break;
      } else if (parent_instr->type == nir_instr_type_phi) {
         /* Assume we'd eat a move anyway */
      } else if (parent_instr->type != nir_instr_type_alu) {
         mov_needed = true;
         vectorizable = false;
         break;
      } else {
         nir_alu_instr *alu = nir_instr_as_alu(parent_instr);
         if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
             alu->op == nir_op_vec4) {
            mov_needed = true;
            break;
         } else if (alu->op == nir_op_mov) {
            mov_needed = true;
            vectorizable = false;
         } else {
            /* Assume for non-moves that the const is folded into the src */
         }
      }
   }

   return mov_needed ? ((float)(def->num_components * def->bit_size) /
                        (vectorizable ? 32.0 : 16.0))
                     : 0;
}

static bool
avoid_instr(const nir_instr *instr, const void *data)
{
   return false;
}

/* G15 has no texture or sampler state registers: its texture instructions
 * name the tables' uniform pairs and index them, so the handles stay in the
 * shader for the backend */
static bool
avoid_instr_g15(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_bindless_image_agx ||
          intr->intrinsic == nir_intrinsic_bindless_image_base_agx ||
          intr->intrinsic == nir_intrinsic_bindless_sampler_agx;
}

/* G15 inlines the preamble into the entry program. A gather there handed the
 * main program wrong values (0 in the first one or two of the four uniforms it
 * stored, the rest right; the same gather in the main program was right:
 * dEQP-VK's border_swizzle gathers at constant coordinates), so G15 keeps
 * texture instructions in the shader. Why is not known.
 */
static bool
can_move_instr_g15(const nir_instr *instr, const void *data)
{
   return instr->type != nir_instr_type_tex;
}

static const nir_opt_preamble_options preamble_options = {
   .drawid_uniform = true,
   .subgroup_size_uniform = true,
   /* not supported in hardware */
   .load_workgroup_size_allowed = false,
   .def_size = def_size,
   .instr_cost_cb = instr_cost,
   .rewrite_cost_cb = rewrite_cost,
   .avoid_instr_cb = avoid_instr,

   /* hardware size is 512, but it's polite to leave some wiggle room to push
    * hot constants so we don't end up rematerializing all over the place.
    * 480 seems to be a sweetspot, based on a few minutes of shader-db.
    */
   .preamble_storage_size[nir_preamble_class_general] = 480,

   /* We have at least 32 texture state registers. TODO: check for more? */
   .preamble_storage_size[nir_preamble_class_image] = 32,

   /* We have at least 16 sampler state registers. TODO: check for more? */
   .preamble_storage_size[nir_preamble_class_sampler] = 16,
};

/*
 * Bindless image handles can't be stored to uniforms, so we move them back to
 * the main shader. Effectively un-optimizing the preamble.
 */
static bool
lower_store_preamble(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   int16_t *heaps = data;
   if (intr->intrinsic != nir_intrinsic_store_preamble ||
       nir_intrinsic_preamble_class(intr) == nir_preamble_class_image)
      return false;

   /* Two halves packed for the store alone are stored one by one */
   nir_alu_instr *pack = nir_def_as_alu_or_null(intr->src[0].ssa);
   if ((agx_g15_latency() & AGX_G15_LAT_PADDR) && pack &&
       pack->op == nir_op_pack_32_2x16_split &&
       pack->def.num_components == 1 && list_is_singular(&pack->def.uses) &&
       nir_intrinsic_preamble_class(intr) == nir_preamble_class_general) {
      b->cursor = nir_before_instr(&intr->instr);
      unsigned base = nir_intrinsic_base(intr);
      for (unsigned i = 0; i < 2; ++i) {
         nir_store_preamble(b, nir_mov_scalar(b, nir_scalar_resolved(pack->src[i].src.ssa, pack->src[i].swizzle[0])),
                            .base = base + i,
                            .preamble_class = nir_preamble_class_general);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   if (!handle || handle->intrinsic != nir_intrinsic_bindless_image_agx)
      return false;

   heaps[nir_intrinsic_base(intr)] = nir_intrinsic_desc_set(handle);
   nir_src_rewrite(&intr->src[0], handle->src[0].ssa);
   return true;
}

struct lower_preamble_state {
   int16_t *heaps;
   bool g15;
};

static bool
lower_preamble(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_preamble_state *state = data;

   if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx && !state->g15) {
      /* Rematerialize bindless_sampler_agx before store_preamble with only the
       * byte offset (first source), not the sampler index.
       */
      nir_foreach_use_safe(use, &intr->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *pintr = nir_instr_as_intrinsic(parent);
         if (pintr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(pintr) != nir_preamble_class_sampler)
            continue;

         b->cursor = nir_before_src(use);
         nir_def *repl =
            nir_bindless_sampler_agx(b, intr->src[0].ssa, nir_undef(b, 1, 16),
                                     .desc_set = nir_intrinsic_desc_set(intr));
         nir_src_rewrite(use, repl);
      }

      /* Replace other uses with just the sampler index. */
      nir_def_replace(&intr->def, intr->src[1].ssa);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_preamble)
      return false;

   int16_t *heaps = state->heaps;
   b->cursor = nir_after_instr(&intr->instr);

   unsigned base = nir_intrinsic_base(intr);
   nir_def *new_ = NULL;
   bool ts = nir_intrinsic_preamble_class(intr) == nir_preamble_class_image;
   bool ss = nir_intrinsic_preamble_class(intr) == nir_preamble_class_sampler;
   if (!ts && heaps[base] >= 0) {
      new_ = nir_bindless_image_agx(b, &intr->def, .desc_set = heaps[base]);
   }

   nir_foreach_use_safe(use, &intr->def) {
      nir_instr *parent = nir_src_use_instr(use);

      if (parent->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *pintr = nir_instr_as_intrinsic(parent);

         if (ts) {
            nir_rewrite_image_intrinsic(pintr, nir_imm_intN_t(b, base / 2, 16),
                                        nir_image_intrinsic_type_default);
         } else if (new_ != NULL &&
                    pintr->intrinsic != nir_intrinsic_bindless_image_agx) {
            nir_src_rewrite(use, new_);
         }
      } else if (parent->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(parent);
         nir_tex_src *src = (nir_tex_src *)use;

         if (src->src_type == nir_tex_src_sampler_handle && ss) {
            nir_steal_tex_src(tex, nir_tex_src_sampler_handle);
            tex->sampler_index = base;
         } else if (src->src_type == nir_tex_src_texture_handle && ts) {
            nir_steal_tex_src(tex, nir_tex_src_texture_handle);
            tex->texture_index = base / 2;
         } else if (src->src_type == nir_tex_src_texture_handle) {
            assert(new_ != NULL);
            nir_src_rewrite(use, new_);
         }
      }
   }

   return true;
}

/* G15: the store of the preamble's value at base, or NULL */
static nir_intrinsic_instr *
find_store_preamble(nir_function_impl *preamble, unsigned base)
{
   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_preamble &&
             nir_intrinsic_preamble_class(intr) == nir_preamble_class_general &&
             nir_intrinsic_base(intr) == base)
            return intr;
      }
   }
   return NULL;
}

/* A level beside an immediate layer is F42's (AGX_TEXTURE_FLAG_LAYER_IMM) */
static bool
g15_level_in_f42(nir_tex_instr *tex)
{
   return tex->op == nir_texop_txl &&
          (tex->backend_flags & AGX_TEXTURE_FLAG_LAYER_IMM);
}

/* G15: whether the packer takes tex's bias in F28 (agx_pack3.c's
 * a3_tex_code, its LOD form A3_LOD_BIAS_F28): a 2D, 2D array, 3D, cube or
 * cube array sample with no minimum LOD and no offset in the LOD word */
static bool
g15_bias_in_f28(nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txb ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_lod_bias_min_agx) >= 0)
      return false;

   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_CUBE:
      break;
   case GLSL_SAMPLER_DIM_3D:
      if (tex->is_array)
         return false;
      break;
   default:
      return false;
   }

   /* An offset goes in F42 only as a constant without a compare (the packed
    * offset, backend2, once agx_nir_lower_texture has run) */
   int oi = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   if (oi < 0)
      oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   return oi < 0 || (nir_src_is_const(tex->src[oi].src) &&
                     nir_tex_instr_src_index(tex, nir_tex_src_comparator) < 0);
}

/* The level or the bias of tex that F28 or F42 takes from a uniform in q5.6, or
 * NULL */
static nir_src *
g15_q56_src(nir_tex_instr *tex)
{
   bool level = g15_level_in_f42(tex);
   int i = nir_tex_instr_src_index(tex,
                                   level ? nir_tex_src_lod : nir_tex_src_bias);

   return i >= 0 && (level || g15_bias_in_f28(tex)) ? &tex->src[i].src : NULL;
}

/* Whether the preamble's value at base is read as such a level or bias alone,
 * and not yet converted */
static bool
g15_only_q56_uses(nir_shader *nir, unsigned base)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(intr) !=
                   nir_preamble_class_general)
               continue;

            unsigned b = nir_intrinsic_base(intr);
            unsigned n = intr->def.num_components *
                         DIV_ROUND_UP(MAX2(intr->def.bit_size, 16), 16);
            if (base < b || base >= b + n)
               continue;

            if (n != 1)
               return false;

            nir_foreach_use_including_if(src, &intr->def) {
               if (nir_src_is_if(src) ||
                   nir_src_use_instr(src)->type != nir_instr_type_tex)
                  return false;

               nir_tex_instr *tex = nir_instr_as_tex(nir_src_use_instr(src));
               if (g15_q56_src(tex) != src ||
                   (tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56))
                  return false;
            }
         }
      }
   }

   return true;
}

/* G15: a bias the preamble computes reaches the sample as F28's uniform,
 * q5.6 in the uniform's low half, as Apple's compiler gives it: its preamble
 * converts the bias once (pack_smpir mode 0xa, the q5.6 moved to the low
 * half, the high half cleared; the QuartzCore corpus's 0x1A3 fragment
 * programs, smp.md), where Mesa packed it into cr3 at every sample. The
 * preamble stores the converted bias beside the f16 one, stored or pushed
 * (rounded to the nearest 1/64, clamped to the 12-bit field), and the
 * sample's bias source becomes its load, flagged AGX_TEXTURE_FLAG_BIAS_Q56.
 * Before the main shader's other preamble loads are lowered. */
static bool
agx_nir_g15_bias_q56(nir_shader *nir, unsigned *size)
{
   nir_function_impl *preamble = nir_shader_get_preamble(nir);
   if (!preamble || (agx_compiler_debug & AGX_DBG_BIASCR))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   int16_t q56[512];
   memset(q56, ~0, sizeof(q56));
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         nir_src *src = g15_q56_src(tex);
         if (!src || (tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56))
            continue;

         nir_intrinsic_instr *load = nir_src_as_intrinsic(*src);
         if (!load || load->intrinsic != nir_intrinsic_load_preamble ||
             load->def.bit_size != 16 || load->def.num_components != 1 ||
             nir_intrinsic_preamble_class(load) != nir_preamble_class_general)
            continue;

         unsigned base = nir_intrinsic_base(load);
         if (base >= ARRAY_SIZE(q56))
            continue;

         if (q56[base] < 0) {
            /* The bias the preamble stores, or a pushed one (the GL driver's
             * sampler bias), which a G15 preamble reads from its register
             * (agx_emit_load_preamble) */
            nir_intrinsic_instr *store = find_store_preamble(preamble, base);
            nir_builder b;
            nir_def *v;

            /* Converted where it is, when nothing else reads it (layer0) */
            bool in_place = store && base < 256 &&
                            (agx_g15_texops() & AGX_G15_TEXOPS_LAYER0) &&
                            g15_only_q56_uses(nir, base);

            /* the F28 uniform is 9 bits in 16-bit units, but a texture takes
             * uniforms below 256 (agx_instr_accepts_uniform) */
            if (!in_place && *size >= 256)
               continue;

            if (store) {
               b = nir_builder_at(in_place ? nir_before_instr(&store->instr)
                                           : nir_after_instr(&store->instr));
               v = store->src[0].ssa;
            } else if (base + 2 <= 2 * AGX_G15_PUSH_WORDS) {
               b = nir_builder_at(nir_before_impl(preamble));
               v = nir_load_preamble(
                  &b, 1, 16, .base = base,
                  .preamble_class = nir_preamble_class_general);
            } else {
               continue;
            }

            nir_def *f = nir_fmul_imm(&b, nir_f2f32(&b, v), 64.0);
            nir_def *q = nir_f2i32(&b, nir_fround_even(&b, f));
            q = nir_imin(&b, nir_imax(&b, q, nir_imm_int(&b, -2048)),
                         nir_imm_int(&b, 2047));

            if (in_place) {
               nir_src_rewrite(&store->src[0], nir_i2i16(&b, q));
               q56[base] = base;
            } else {
               nir_store_preamble(&b, nir_i2i16(&b, q), .base = *size,
                                  .preamble_class = nir_preamble_class_general);
               q56[base] = (*size)++;
            }
         }

         nir_builder b = nir_builder_at(nir_before_instr(&tex->instr));
         nir_def *q =
            nir_load_preamble(&b, 1, 16, .base = q56[base],
                              .preamble_class = nir_preamble_class_general);
         nir_src_rewrite(src, q);
         tex->backend_flags |= AGX_TEXTURE_FLAG_BIAS_Q56;
         progress = true;
      }
   }

   nir_progress(progress, impl, nir_metadata_control_flow);
   nir_progress(progress, preamble, nir_metadata_control_flow);
   return progress;
}

/*
 * G15, AGX_G15_TEXOPS=lowpairs: a texture or sampler whose index is a preamble
 * value (vkd3d-proton's heap indices from root constants) took its index moved
 * to a register and, for a heap past 65,535 entries, its table base plus the
 * index's high bits in registers moved to the reserved pairs before each
 * texture (lower_wide_texture_index_g15): Cyberpunk 2077's hot shaders spend
 * 8-12 instructions a texture on its operands (cp77-isa). The preamble now
 * computes each such descriptor's address, the table base plus the index's 32
 * B entries (the index's low 16 bits on the table base its high bits moved,
 * as the instruction reads them), into a uniform pair below u32, which the
 * instruction names with index 0, as Apple's name the driver's pairs with
 * immediate indices (texture.md). The pairs go first after the pushed
 * uniforms, the most used first (a texture in a loop counting more); the
 * preamble's other stores that the main program still reads follow,
 * compacted, the ones only the replaced indices and bases needed dropped.
 * None where the pushed uniforms reach u30, the layout would grow past the
 * old one and 448 halves, or a q5.6 bias (F28's uniform, below 256) would
 * leave its reach.
 *
 * txfss: a fetch's sampler that is the entry after its texture
 * (hk's sampler_after_texture_g15: the txf sampler of a storage image or texel
 * buffer, or a sampled image's) is the texture's pair with index 1, as Apple's
 * kernels fetch with ss 1, the driver's sampler at +0x20 (texture.md).
 *
 * uidx: a key that gets no pair, on a pushed table below u32 (a descriptor
 * set's, or the one a wide base adds the index's high bits to), keeps that
 * table and names its index in a 64-bit preamble slot below u64 (the index
 * whole, zero-extended) through the instruction's 32-bit uniform form (ts/ss
 * bit 0 with bit 8, and the size bit of the 20-byte form: the 14-byte form
 * reads the slot's low half, which a wide index past 65,535 overflows), as
 * Apple's D3DMetal shaders name their heaps' indices: the slots follow the
 * pairs, a key the pairs need (on no pushed table, or a txfss sampler riding
 * it) taking a pair first.
 *
 * The texture unit reads these pairs as the preamble left them, though the
 * memory unit's address read of such a uniform is stale
 * (agx_lower_uniform_sources): Apple's D3DMetal code for this game reads its
 * textures' indices from uniforms its constant program wrote (macprof), and
 * dEQP-VK's texture, image, descriptor and robustness groups pass with the
 * pairs (a stale pair would read another descriptor).
 *
 * AGX_G15_MINLOD=pair: a fetch of level 0 under a view's minimum LOD selects
 * its x past the edge where the view's integer minimum is not 0
 * (agx_nir_lower_texture's AGX_TEXTURE_FLAG_MINLOD_TXF), each on a coordinate
 * of its own. Where that choice is a preamble value and the fetch's sampler
 * rides its texture's pair (txfss), the texture takes a pair of its own (a
 * key apart from the same texture's samples and other fetches) that the
 * preamble points at the descriptor where the fetch keeps its coordinate and
 * at a null texture (agx_abi.h) otherwise: the one whose swizzle makes the
 * same channels 1 as the descriptor's, unsigned integer for an integer fetch,
 * the txf sampler after it. A fetch from it reads, at any coordinate, the
 * value one past the edge of the texture reads (0 where the swizzle reads a
 * channel or 0, 1 where it reads 1: robustImageAccess2's, the hardware's
 * border through the swizzle), and the fetch keeps x, so fetches at one
 * coordinate share it.
 */
struct g15_pair_key {
   bool wide;
   /* the table: a pushed descriptor set's uniform, or the wide base's
    * preamble uniform; the index's preamble uniform */
   unsigned table, index;
   float weight;
   int slot;
   /* uidx: the pushed table the slot's index reads, or ~0; a txfss sampler
    * rides the key (a pair's index 1) */
   unsigned utable;
   bool next;
   bool uidx;
   /* MINLOD=pair: the preamble uniform the fetches' selects read, or -1;
    * whether it is the minimum, compared with 0 (else a boolean); the value
    * (or the comparison's result) where the descriptor is kept; whether the
    * fetches read integers */
   int ml_base;
   unsigned ml_bits, ml_dim;
   bool ml_cmp, ml_keep, ml_int;
};

struct g15_pair_use {
   nir_tex_instr *tex;
   unsigned src;
   int key;
   /* the index the instruction names: 0, or 1 for a txfss sampler */
   unsigned imm;
   /* MINLOD=pair: a texture source whose fetch keeps x where its key has a
    * pair */
   bool ml;
   nir_scalar x;
   /* MINLOD=pair: the key this use had before its texture's keys were
    * merged (g15_ml_merge), or -1 */
   int ml_key;
};

/* MINLOD=pair: the null textures' dimension for tex's instruction
 * (agx_abi.h): 1D, 1D array, 2D, 2D array, 3D */
static unsigned
g15_null_dim(const nir_tex_instr *tex)
{
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      return tex->is_array ? 1 : 0;
   case GLSL_SAMPLER_DIM_3D:
      return 4;
   default:
      return tex->is_array ? 3 : 2;
   }
}

/* MINLOD=pair: a fetch's select past the edge (AGX_TEXTURE_FLAG_MINLOD_TXF)
 * as backend1's component 0, bcsel(c, x, 0xfff0) or bcsel(c, 0xfff0, x), c a
 * preamble boolean or a preamble value compared with 0 (through inot), as
 * the optimizer left it */
struct g15_minlod {
   nir_scalar x;
   unsigned base, bits;
   bool cmp, keep;
};

static bool
g15_minlod_select(nir_tex_instr *tex, struct g15_minlod *m)
{
   if (!(tex->backend_flags & AGX_TEXTURE_FLAG_MINLOD_TXF))
      return false;

   int ci = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   if (ci < 0)
      return false;

   nir_scalar s = nir_scalar_resolved(tex->src[ci].src.ssa, 0);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bcsel)
      return false;

   nir_scalar c = nir_scalar_chase_alu_src(s, 0);
   nir_scalar t = nir_scalar_chase_alu_src(s, 1);
   nir_scalar f = nir_scalar_chase_alu_src(s, 2);

   /* where c is keep, x is kept */
   bool keep;
   if (nir_scalar_is_const(f) && nir_scalar_as_uint(f) == 0xfff0) {
      m->x = t;
      keep = true;
   } else if (nir_scalar_is_const(t) && nir_scalar_as_uint(t) == 0xfff0) {
      m->x = f;
      keep = false;
   } else {
      return false;
   }

   while (nir_scalar_is_alu(c) && nir_scalar_alu_op(c) == nir_op_inot) {
      c = nir_scalar_chase_alu_src(c, 0);
      keep = !keep;
   }

   /* a value compared with 0: x is kept where (v == 0) is keep */
   m->cmp = false;
   if (nir_scalar_is_alu(c) && (nir_scalar_alu_op(c) == nir_op_ieq ||
                                nir_scalar_alu_op(c) == nir_op_ine)) {
      nir_scalar l = nir_scalar_chase_alu_src(c, 0);
      nir_scalar r = nir_scalar_chase_alu_src(c, 1);
      if (nir_scalar_alu_op(c) == nir_op_ine)
         keep = !keep;

      if (nir_scalar_is_const(r) && nir_scalar_as_uint(r) == 0)
         c = l;
      else if (nir_scalar_is_const(l) && nir_scalar_as_uint(l) == 0)
         c = r;
      else
         return false;

      m->cmp = true;
   }

   if (!nir_scalar_is_intrinsic(c) ||
       nir_scalar_intrinsic_op(c) != nir_intrinsic_load_preamble)
      return false;

   nir_intrinsic_instr *l = nir_def_as_intrinsic(c.def);
   if (l->def.num_components != 1 ||
       nir_intrinsic_preamble_class(l) != nir_preamble_class_general ||
       (!m->cmp && l->def.bit_size != 1))
      return false;

   m->base = nir_intrinsic_base(l);
   m->bits = l->def.bit_size;
   m->keep = keep;
   return true;
}

/* MINLOD=pair: whether def goes once the chosen keys' fetches keep their x:
 * its every use the backend1 of such a fetch, or ALU whose result goes */
static bool
g15_select_dies(nir_def *def, struct util_dynarray *uses, const bool *chosen,
                const struct g15_pair_key *K, unsigned depth)
{
   if (depth > 4)
      return false;

   nir_foreach_use_including_if(u, def) {
      if (nir_src_is_if(u))
         return false;

      nir_instr *p = nir_src_use_instr(u);
      if (p->type == nir_instr_type_alu) {
         if (!g15_select_dies(&nir_instr_as_alu(p)->def, uses, chosen, K,
                              depth + 1))
            return false;

         continue;
      }

      if (p->type != nir_instr_type_tex)
         return false;

      nir_tex_instr *tex = nir_instr_as_tex(p);
      nir_tex_src *ts = container_of(u, nir_tex_src, src);
      if (ts->src_type != nir_tex_src_backend1)
         return false;

      bool gone = false;
      util_dynarray_foreach(uses, struct g15_pair_use, x) {
         gone |= x->tex == tex && x->ml && chosen[x->key] &&
                 K[x->key].ml_base >= 0;
      }

      if (!gone)
         return false;
   }

   return true;
}

static unsigned
g15_loop_depth(nir_instr *instr)
{
   unsigned depth = 0;
   for (nir_cf_node *n = &instr->block->cf_node; n; n = n->parent)
      depth += n->type == nir_cf_node_loop;
   return depth;
}

/* A handle's table and index as preamble uniforms, or false */
static bool
g15_pair_handle(nir_def *h, unsigned reserved, struct g15_pair_key *k)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(h);
   if (!intr)
      return false;

   nir_src *idx;
   if (intr->intrinsic == nir_intrinsic_bindless_image_agx) {
      idx = &intr->src[0];
      k->wide = false;
      k->table = nir_intrinsic_desc_set(intr);
   } else if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      idx = &intr->src[1];
      k->wide = false;
      k->table = nir_intrinsic_desc_set(intr);
   } else if (intr->intrinsic == nir_intrinsic_bindless_image_base_agx) {
      nir_intrinsic_instr *base = nir_src_as_intrinsic(intr->src[1]);
      if (!base || base->intrinsic != nir_intrinsic_load_preamble ||
          base->def.bit_size != 64 || base->def.num_components != 1 ||
          nir_intrinsic_preamble_class(base) != nir_preamble_class_general)
         return false;

      idx = &intr->src[0];
      k->wide = true;
      k->table = nir_intrinsic_base(base);
   } else {
      return false;
   }

   /* a pushed table (its pair read in place already, or moved) */
   if (!k->wide && (k->table & 3 || k->table + 4 > reserved ||
                    k->table + 4 > 2 * AGX_G15_PUSH_WORDS))
      return false;

   nir_intrinsic_instr *load = nir_src_as_intrinsic(*idx);
   if (!load || load->intrinsic != nir_intrinsic_load_preamble ||
       load->def.num_components != 1 || load->def.bit_size > 32 ||
       nir_intrinsic_preamble_class(load) != nir_preamble_class_general)
      return false;

   k->index = nir_intrinsic_base(load);
   return true;
}

/* A preamble value at base: its store's source, or a pushed one loaded at the
 * preamble's start */
static nir_def *
g15_pair_value(nir_function_impl *preamble, unsigned base, unsigned bits,
               unsigned reserved)
{
   nir_intrinsic_instr *store = find_store_preamble(preamble, base);
   if (store)
      return store->src[0].ssa;

   unsigned halfs = bits / 16;
   if (base >= reserved || base + MAX2(halfs, 2) > 2 * AGX_G15_PUSH_WORDS)
      return NULL;

   nir_builder b = nir_builder_at(nir_before_impl(preamble));
   return nir_load_preamble(&b, 1, bits, .base = base,
                            .preamble_class = nir_preamble_class_general);
}

/* s less the constants added to it */
static nir_scalar
g15_peel_iadd(nir_scalar s, int64_t *off)
{
   *off = 0;
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd) {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);

      if (nir_scalar_is_const(y)) {
         *off += nir_scalar_as_int(y);
         s = x;
      } else if (nir_scalar_is_const(x)) {
         *off += nir_scalar_as_int(x);
         s = y;
      } else {
         break;
      }
   }

   return s;
}

/* A wide base's table: the pushed uniform lower_wide_handle_g15 added the
 * index's high bits to, or ~0 */
static unsigned
g15_wide_table(nir_def *base)
{
   nir_alu_instr *add = nir_def_as_alu_or_null(base);
   if (!add || add->op != nir_op_iadd)
      return ~0;

   for (unsigned i = 0; i < 2; ++i) {
      nir_intrinsic_instr *l = nir_src_as_intrinsic(add->src[i].src);
      if (l && l->intrinsic == nir_intrinsic_load_preamble &&
          l->def.bit_size == 64)
         return nir_intrinsic_base(l);
   }

   return ~0;
}

/* Whether the sampler key s is the entry after the texture key t */
static bool
g15_pair_next(nir_function_impl *preamble, const struct g15_pair_key *t,
              const struct g15_pair_key *s)
{
   if (t->wide != s->wide)
      return false;

   if (t->wide) {
      nir_intrinsic_instr *bt = find_store_preamble(preamble, t->table);
      nir_intrinsic_instr *bs = find_store_preamble(preamble, s->table);
      if (!bt || !bs || g15_wide_table(bt->src[0].ssa) == ~0u ||
          g15_wide_table(bt->src[0].ssa) != g15_wide_table(bs->src[0].ssa))
         return false;
   } else if (t->table != s->table) {
      return false;
   }

   nir_intrinsic_instr *it = find_store_preamble(preamble, t->index);
   nir_intrinsic_instr *is = find_store_preamble(preamble, s->index);
   if (!it || !is)
      return false;

   int64_t ot, os;
   nir_scalar xt = g15_peel_iadd(nir_get_scalar(it->src[0].ssa, 0), &ot);
   nir_scalar xs = g15_peel_iadd(nir_get_scalar(is->src[0].ssa, 0), &os);
   return nir_scalar_equal(xt, xs) && os == ot + 1;
}

/* A preamble store's uniform range, moved as a whole by the re-layout */
struct g15_urange {
   nir_intrinsic_instr *store;
   unsigned base, size, align;
   bool live;
   unsigned to;
};

/* Whether h is a handle whose every use is a texture source to be rewritten */
static bool
g15_handle_dies(nir_intrinsic_instr *h, struct util_dynarray *uses,
                const bool *chosen)
{
   if (h->intrinsic != nir_intrinsic_bindless_image_agx &&
       h->intrinsic != nir_intrinsic_bindless_sampler_agx &&
       h->intrinsic != nir_intrinsic_bindless_image_base_agx)
      return false;

   nir_foreach_use_including_if(hu, &h->def) {
      if (nir_src_is_if(hu))
         return false;

      bool rewritten = false;
      util_dynarray_foreach(uses, struct g15_pair_use, x)
         rewritten |= &x->tex->src[x->src].src == hu && chosen[x->key];
      if (!rewritten)
         return false;
   }

   return true;
}

/* Whether a main load of the preamble's dies once the chosen keys' textures
 * name their pairs: each of its uses a source of such a handle */
static bool
g15_load_dies(nir_intrinsic_instr *l, struct util_dynarray *uses,
              const bool *chosen, const struct g15_pair_key *K)
{
   if (g15_select_dies(&l->def, uses, chosen, K, 0))
      return true;

   nir_foreach_use_including_if(u, &l->def) {
      if (nir_src_is_if(u))
         return false;

      nir_instr *p = nir_src_use_instr(u);
      if (p->type != nir_instr_type_intrinsic ||
          !g15_handle_dies(nir_instr_as_intrinsic(p), uses, chosen))
         return false;
   }

   return true;
}

static unsigned
g15_halfs(nir_def *d, unsigned *align)
{
   unsigned bits = MAX2(d->bit_size, 16);
   *align = bits / 16;
   return (bits / 16) * d->num_components;
}

/* The layout with the chosen keys' pairs first from first, then the stores
 * a live main load reads, in their order: their new bases in r->to, the new
 * size, or 0 where a live load is in no store's range or a q5.6 bias would
 * leave F28's reach (below 256) */
static unsigned
g15_layout(nir_function_impl *impl, struct g15_urange *R, unsigned nr,
           unsigned first, unsigned npairs, unsigned reserved,
           struct util_dynarray *uses, const bool *chosen,
           const struct g15_pair_key *K)
{
   for (unsigned i = 0; i < nr; ++i)
      R[i].live = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *l = nir_instr_as_intrinsic(instr);
         if (l->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_preamble_class(l) != nir_preamble_class_general ||
             nir_intrinsic_base(l) < reserved ||
             g15_load_dies(l, uses, chosen, K))
            continue;

         unsigned a, b = nir_intrinsic_base(l), n = g15_halfs(&l->def, &a);
         bool in = false;
         for (unsigned i = 0; i < nr; ++i) {
            if (b >= R[i].base && b + n <= R[i].base + R[i].size) {
               R[i].live = in = true;
               break;
            }
         }

         if (!in)
            return 0;
      }
   }

   unsigned pos = first + 4 * npairs;
   for (unsigned i = 0; i < nr; ++i) {
      if (!R[i].live)
         continue;

      pos = ALIGN_POT(pos, R[i].align);
      R[i].to = pos;
      pos += R[i].size;
   }

   /* a q5.6 bias's uniform, F28's (agx_nir_g15_bias_q56) */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         int bi = nir_tex_instr_src_index(
            tex, g15_level_in_f42(tex) ? nir_tex_src_lod : nir_tex_src_bias);
         nir_intrinsic_instr *l =
            bi >= 0 ? nir_src_as_intrinsic(tex->src[bi].src) : NULL;
         if (!(tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56) || !l ||
             l->intrinsic != nir_intrinsic_load_preamble ||
             nir_intrinsic_base(l) < reserved)
            continue;

         for (unsigned i = 0; i < nr; ++i) {
            unsigned b = nir_intrinsic_base(l);
            if (b >= R[i].base && b < R[i].base + R[i].size &&
                R[i].to + (b - R[i].base) + 1 > 256)
               return 0;
         }
      }
   }

   return MAX2(pos, first + 4 * npairs);
}

/* x << 5, in x's own multiply and add where they have constants */
static nir_def *
g15_entry_offset(nir_builder *b, nir_scalar x)
{
   uint32_t add = 0;
   nir_scalar y = x;

   if (nir_scalar_is_alu(y) && nir_scalar_alu_op(y) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(y, i);
         if (nir_scalar_is_const(c)) {
            add = nir_scalar_as_uint(c);
            y = nir_scalar_chase_alu_src(y, 1 - i);
            break;
         }
      }
   }

   if (nir_scalar_is_alu(y) && (nir_scalar_alu_op(y) == nir_op_imul ||
                                nir_scalar_alu_op(y) == nir_op_amul)) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(y, i);
         if (nir_scalar_is_const(c)) {
            nir_def *z = nir_mov_scalar(b, nir_scalar_chase_alu_src(y, 1 - i));
            uint32_t mul = (uint32_t)nir_scalar_as_uint(c) << 5;
            return nir_iadd_imm(b, nir_imul_imm(b, z, mul), add << 5);
         }
      }
   }

   return nir_ishl_imm(b, nir_mov_scalar(b, x), 5);
}

/* A descriptor's address: the table plus the index's low 16 bits in 32 B
 * entries. A wide index's table is another plus the high bits in the same
 * entries (lower_wide_handle_g15): then it is that table plus the index << 5,
 * whose top bits both halves drop alike. */
static nir_def *
g15_pair_address(nir_builder *b, nir_def *table, nir_def *index)
{
   if (agx_g15_latency() & AGX_G15_LAT_PADDR) {
      nir_scalar x = nir_scalar_resolved(index, 0);
      nir_alu_instr *add = nir_def_as_alu_or_null(table);

      for (unsigned i = 0; add && add->op == nir_op_iadd && i < 2; ++i) {
         nir_scalar hi = nir_scalar_resolved(add->src[i].src.ssa,
                                             add->src[i].swizzle[0]);
         if (!nir_scalar_is_alu(hi))
            continue;

         if (nir_scalar_alu_op(hi) == nir_op_pack_64_2x32_split) {
            nir_scalar top = nir_scalar_chase_alu_src(hi, 1);
            if (!nir_scalar_is_const(top) || nir_scalar_as_uint(top) != 0)
               continue;
         } else if (nir_scalar_alu_op(hi) != nir_op_u2u64) {
            continue;
         }

         nir_scalar shl = nir_scalar_chase_alu_src(hi, 0);
         if (shl.def->bit_size != 32 || !nir_scalar_is_alu(shl) ||
             nir_scalar_alu_op(shl) != nir_op_ishl)
            continue;

         nir_scalar by = nir_scalar_chase_alu_src(shl, 1);
         nir_scalar masked = nir_scalar_chase_alu_src(shl, 0);
         if (!nir_scalar_is_const(by) || nir_scalar_as_uint(by) != 5 ||
             !nir_scalar_is_alu(masked) ||
             nir_scalar_alu_op(masked) != nir_op_iand)
            continue;

         nir_scalar m = nir_scalar_chase_alu_src(masked, 1);
         nir_scalar y = nir_scalar_chase_alu_src(masked, 0);
         if (!nir_scalar_is_const(m) || nir_scalar_as_uint(m) != 0xffff0000 ||
             y.def->bit_size != 32 || !nir_scalar_equal(y, x))
            continue;

         nir_def *t = nir_channel(b, add->src[1 - i].src.ssa,
                                  add->src[1 - i].swizzle[0]);
         return nir_iadd(b, t, nir_u2u64(b, g15_entry_offset(b, x)));
      }

      /* a narrow index that is 16 bits already */
      nir_scalar n = x;
      if (nir_scalar_is_alu(n) && nir_scalar_alu_op(n) == nir_op_iand) {
         nir_scalar m = nir_scalar_chase_alu_src(n, 1);
         if (nir_scalar_is_const(m) && nir_scalar_as_uint(m) == 0xffff)
            n = nir_scalar_chase_alu_src(n, 0);
      }

      if (n.def->bit_size == 32 && nir_scalar_is_alu(n) &&
          nir_scalar_alu_op(n) == nir_op_u2u32 &&
          nir_scalar_chase_alu_src(n, 0).def->bit_size == 16)
         n = nir_scalar_chase_alu_src(n, 0);

      bool narrow = n.def->bit_size == 16;
      if (n.def->bit_size == 32 && nir_scalar_is_alu(n)) {
         nir_op op = nir_scalar_alu_op(n);
         narrow |= op == nir_op_extract_u16 || op == nir_op_extract_u8;
      }

      if (narrow) {
         nir_def *y = nir_u2u32(b, nir_mov_scalar(b, n));
         return nir_iadd(b, table, nir_u2u64(b, nir_ishl_imm(b, y, 5)));
      }
   }

   nir_def *x = nir_iand_imm(b, nir_u2u32(b, index), 0xffff);
   return nir_iadd(b, table, nir_u2u64(b, nir_ishl_imm(b, x, 5)));
}

/* MINLOD=pair: a key's pair, the descriptor at a where the fetches keep x,
 * else the null texture (agx_abi.h) whose channels read 1 where the
 * descriptor's swizzle (bits 16-27, 3 bits a channel) reads 1, as a fetch past
 * its edge reads them: AGX_CHANNEL_1 is 4, the only value with bit 2 set and
 * bit 0 clear (5 is AGX_CHANNEL_0, 0-3 a channel), which bits 6 + 3c of
 * (word >> 12) & ~(word >> 10) give, the null textures' offsets */
static nir_def *
g15_minlod_pair(nir_builder *b, const struct g15_pair_key *k, nir_def *v,
                nir_def *a)
{
   nir_def *word = nir_load_constant_agx(
      b, 1, 32, a, nir_imm_int(b, 0), .access = ACCESS_CAN_SPECULATE,
      .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);

   nir_def *off = nir_iand(b, nir_ushr_imm(b, word, 12),
                           nir_inot(b, nir_ushr_imm(b, word, 10)));
   uint32_t ones = 0;
   for (unsigned c = 0; c < 4; ++c)
      ones |= AGX_NULL_TEXTURES_G15_ONE(c);

   uint64_t null = AGX_NULL_TEXTURES_G15_ADDRESS +
                   AGX_NULL_TEXTURES_G15_DIM(k->ml_dim) +
                   (k->ml_int ? AGX_NULL_TEXTURES_G15_UINT : 0);
   nir_def *n = nir_pack_64_2x32_split(
      b, nir_iadd_imm(b, nir_iand_imm(b, off, ones), (uint32_t)null),
      nir_imm_int(b, null >> 32));

   /* where the select kept x */
   nir_def *keep = k->ml_cmp ? nir_ieq_imm(b, v, 0) : v;
   bool flip = !k->ml_keep;
   return flip ? nir_bcsel(b, keep, n, a) : nir_bcsel(b, keep, a, n);
}

/* Each key's weight (its uses' but those of a sampler riding it) and whether
 * a sampler rides it, from the uses */
static void
g15_key_sums(struct g15_pair_key *K, unsigned nkeys, struct util_dynarray *uses)
{
   for (unsigned k = 0; k < nkeys; ++k) {
      K[k].weight = 0;
      K[k].next = false;
   }

   util_dynarray_foreach(uses, struct g15_pair_use, u) {
      if (u->imm == 1)
         K[u->key].next = true;
      else
         K[u->key].weight += 1.0f + 8.0f * g15_loop_depth(&u->tex->instr);
   }
}

/* MINLOD=pair: the key of k's texture without a minimum, or -1 (a key
 * merged into another for good has ml_base -2 and no uses) */
static int
g15_ml_sibling(const struct g15_pair_key *K, unsigned nkeys, int k)
{
   for (unsigned o = 0; o < nkeys; ++o) {
      if ((int)o != k && K[o].ml_base == -1 && K[o].wide == K[k].wide &&
          K[o].table == K[k].table && K[o].index == K[k].index)
         return o;
   }

   return -1;
}

/* MINLOD=pair: key k's uses ride its texture's key without a minimum (made
 * of k where there is none), its fetches keeping their selects. For good:
 * k is left empty (ml_base -2); else the uses remember k (ml_key) for a
 * split. */
static int
g15_ml_merge(struct g15_pair_key *K, unsigned nkeys, struct util_dynarray *uses,
             int k, bool for_good)
{
   int p = g15_ml_sibling(K, nkeys, k);
   if (p < 0) {
      K[k].ml_base = -1;
      return k;
   }

   util_dynarray_foreach(uses, struct g15_pair_use, u) {
      if (u->key == k) {
         u->key = p;
         u->ml_key = for_good ? -1 : k;
      }
   }

   if (for_good)
      K[k].ml_base = -2;

   return p;
}

static bool
agx_nir_g15_tex_pairs(nir_shader *nir, unsigned *size, unsigned reserved)
{
   nir_function_impl *preamble = nir_shader_get_preamble(nir);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned first = ALIGN_POT(reserved, 4);
   bool lowpairs = agx_g15_texops() & AGX_G15_TEXOPS_LOWPAIRS;
   bool uidx = agx_g15_texops() & AGX_G15_TEXOPS_UIDX;
   if (!preamble || first + 4 > (uidx ? 128 : 64))
      return false;

   struct util_dynarray keys, uses, ranges;
   util_dynarray_init(&keys, NULL);
   util_dynarray_init(&uses, NULL);
   util_dynarray_init(&ranges, NULL);
   bool txfss = lowpairs && (agx_g15_texops() & AGX_G15_TEXOPS_TXFSS);
   bool minlod = txfss && (agx_g15_minlod() & AGX_G15_MINLOD_TXF) &&
                 (agx_g15_minlod() & AGX_G15_MINLOD_PAIR);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         float w = 1.0f + 8.0f * g15_loop_depth(instr);
         struct g15_minlod ml = {0};
         bool has_ml = minlod && g15_minlod_select(tex, &ml);

         for (unsigned i = 0; i < tex->num_srcs; ++i) {
            if (tex->src[i].src_type != nir_tex_src_texture_handle &&
                tex->src[i].src_type != nir_tex_src_sampler_handle)
               continue;

            struct g15_pair_key k = {.slot = -1, .ml_base = -1};
            if (!g15_pair_handle(tex->src[i].src.ssa, reserved, &k))
               continue;

            bool is_ml =
               has_ml && tex->src[i].src_type == nir_tex_src_texture_handle;
            if (is_ml) {
               k.ml_base = ml.base;
               k.ml_bits = ml.bits;
               k.ml_cmp = ml.cmp;
               k.ml_keep = ml.keep;
               k.ml_int = nir_alu_type_get_base_type(tex->dest_type) !=
                          nir_type_float;
               k.ml_dim = g15_null_dim(tex);
            }

            int key = -1;
            util_dynarray_foreach(&keys, struct g15_pair_key, o) {
               if (o->wide == k.wide && o->table == k.table &&
                   o->index == k.index && o->ml_base == k.ml_base &&
                   (k.ml_base < 0 ||
                    (o->ml_cmp == k.ml_cmp && o->ml_keep == k.ml_keep &&
                     o->ml_int == k.ml_int && o->ml_dim == k.ml_dim)))
                  key = o - (struct g15_pair_key *)keys.data;
            }

            if (key < 0) {
               key = util_dynarray_num_elements(&keys, struct g15_pair_key);
               util_dynarray_append(&keys, k);
            }

            util_dynarray_element(&keys, struct g15_pair_key, key)->weight += w;
            struct g15_pair_use u = {tex, i, key, 0, is_ml, ml.x, -1};
            util_dynarray_append(&uses, u);
         }
      }
   }

   unsigned nkeys = util_dynarray_num_elements(&keys, struct g15_pair_key);
   struct g15_pair_key *K = keys.data;

   /* txfss: a sampler that is its texture's next entry rides its pair */
   if (txfss) {
      util_dynarray_foreach(&uses, struct g15_pair_use, u) {
         if (u->tex->src[u->src].src_type != nir_tex_src_sampler_handle)
            continue;

         int ti = nir_tex_instr_src_index(u->tex, nir_tex_src_texture_handle);
         util_dynarray_foreach(&uses, struct g15_pair_use, t) {
            if (t->tex == u->tex && (int)t->src == ti &&
                g15_pair_next(preamble, &K[t->key], &K[u->key])) {
               K[u->key].weight -= 1.0f + 8.0f * g15_loop_depth(&u->tex->instr);
               u->key = t->key;
               u->imm = 1;
               K[t->key].next = true;
               break;
            }
         }
      }
   }

   /* MINLOD=pair: a texture key a fetch's sampler does not ride (the null
    * texture's txf sampler is its pair's index 1) is the texture's plain key */
   util_dynarray_foreach(&uses, struct g15_pair_use, t) {
      if (!t->ml || K[t->key].ml_base < 0)
         continue;

      bool rides = false;
      int si = nir_tex_instr_src_index(t->tex, nir_tex_src_sampler_handle);
      util_dynarray_foreach(&uses, struct g15_pair_use, u) {
         rides |= u->tex == t->tex && (int)u->src == si && u->key == t->key &&
                  u->imm == 1;
      }

      if (!rides)
         g15_ml_merge(K, nkeys, &uses, t->key, true);
   }

   /* each key's table and index in the preamble, where they reach its end */
   nir_metadata_require(preamble, nir_metadata_dominance);
   nir_block *end = nir_impl_last_block(preamble);
   nir_def **table = calloc(MAX2(nkeys, 1), sizeof(nir_def *));
   nir_def **index = calloc(MAX2(nkeys, 1), sizeof(nir_def *));
   nir_def **mlv = calloc(MAX2(nkeys, 1), sizeof(nir_def *));
   int *split = malloc(MAX2(nkeys, 1) * sizeof(int));
   bool *chosen = calloc(MAX2(nkeys, 1), sizeof(bool));
   unsigned *order = calloc(MAX2(nkeys, 1), sizeof(unsigned));
   unsigned ncand = 0;

   /* MINLOD=pair: a key whose selects read no value the preamble's end holds
    * is its texture's plain key */
   for (unsigned k = 0; k < nkeys; ++k) {
      split[k] = -1;
      if (K[k].ml_base < 0)
         continue;

      mlv[k] = g15_pair_value(preamble, K[k].ml_base, MAX2(K[k].ml_bits, 16),
                              reserved);
      if (!(mlv[k] && mlv[k]->num_components == 1 &&
            mlv[k]->bit_size == K[k].ml_bits &&
            nir_block_dominates(nir_def_block(mlv[k]), end)))
         g15_ml_merge(K, nkeys, &uses, k, true);
   }

   /* MINLOD=pair: a texture also read otherwise is one key, chosen as it is
    * without the switch; its fetches take a pair of their own only where one
    * more fits (below), never in place of another texture's (Cyberpunk's RT
    * kernel 455 lost a tier when they did: the textures whose pairs they took
    * read their descriptors through registers). Where every key of a texture
    * has a minimum, the first is the plain one. */
   for (unsigned k = 0; k < nkeys; ++k) {
      if (K[k].ml_base < 0)
         continue;

      bool alone = true;
      for (unsigned o = 0; o < nkeys; ++o) {
         alone &= o == k || K[o].ml_base == -2 || K[o].wide != K[k].wide ||
                  K[o].table != K[k].table || K[o].index != K[k].index;
      }

      if (alone)
         continue;

      int p = g15_ml_merge(K, nkeys, &uses, k, false);
      if (p != (int)k)
         split[k] = p;
   }

   g15_key_sums(K, nkeys, &uses);

   for (unsigned k = 0; k < nkeys; ++k) {
      table[k] = g15_pair_value(preamble, K[k].table, 64, reserved);
      index[k] = g15_pair_value(preamble, K[k].index, 32, reserved);

      if (K[k].weight > 0.5f && table[k] && index[k] &&
          table[k]->bit_size == 64 && table[k]->num_components == 1 &&
          index[k]->num_components == 1 &&
          nir_block_dominates(nir_def_block(table[k]), end) &&
          nir_block_dominates(nir_def_block(index[k]), end))
         order[ncand++] = k;

      /* uidx: the pushed table below u32 the index reads whole; not a
       * MINLOD=pair key, whose pair is an address the preamble picks */
      K[k].utable = ~0;
      if (uidx && !K[k].next && K[k].ml_base < 0) {
         unsigned t = K[k].table;
         if (K[k].wide) {
            nir_intrinsic_instr *st = find_store_preamble(preamble, t);
            t = st ? g15_wide_table(st->src[0].ssa) : ~0;
         }

         if (t != ~0u && !(t & 3) && t + 4 <= MIN2(reserved, 64))
            K[k].utable = t;
      }
   }

   /* the most used first; with uidx, the keys only a pair serves first
    * (while pairs fit), those a slot serves after them */
   for (unsigned i = 0; i < ncand; ++i) {
      for (unsigned j = i + 1; j < ncand; ++j) {
         if (K[order[j]].weight > K[order[i]].weight)
            SWAP(order[i], order[j]);
      }
   }

   if (uidx) {
      unsigned *sel = calloc(MAX2(ncand, 1), sizeof(unsigned));
      unsigned nsel = 0, room = lowpairs ? (64 - MIN2(first, 64)) / 4 : 0;

      for (unsigned i = 0; i < ncand && nsel < room; ++i) {
         if (K[order[i]].utable == ~0u)
            sel[nsel++] = order[i];
      }

      unsigned npair = nsel;
      for (unsigned i = 0; i < ncand; ++i) {
         if (K[order[i]].utable != ~0u && first + 4 * (nsel + 1) <= 128)
            sel[nsel++] = order[i];
      }

      for (unsigned i = 0; i < nsel; ++i) {
         K[sel[i]].uidx = i >= npair;
         order[i] = sel[i];
      }

      ncand = nsel;
      free(sel);
   }

   /* the preamble's stores past the pushed uniforms */
   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         if (st->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(st) != nir_preamble_class_general ||
             nir_intrinsic_base(st) < reserved)
            continue;

         struct g15_urange r = {.store = st, .base = nir_intrinsic_base(st)};
         r.size = g15_halfs(st->src[0].ssa, &r.align);
         util_dynarray_append(&ranges, r);
      }
   }

   unsigned nr = util_dynarray_num_elements(&ranges, struct g15_urange);
   struct g15_urange *R = ranges.data;

   /* in base order; overlapping stores are not moved */
   for (unsigned i = 0; i < nr; ++i) {
      for (unsigned j = i + 1; j < nr; ++j) {
         if (R[j].base < R[i].base)
            SWAP(R[i], R[j]);
      }
   }

   bool overlap = false;
   for (unsigned i = 0; i + 1 < nr; ++i)
      overlap |= R[i].base + R[i].size > R[i + 1].base;

   /* As many pairs as fit below u32 and keep the uniforms within the
    * preamble's own budget: the uniforms past them hold the promoted
    * constants (agx_opt_promote_constants), whose room the pairs would take
    * (Cyberpunk's 183-half fragment shader moved 90 more constants with
    * mov_imm when they did). A wide texture's pair replaces its base's and
    * index's uniforms (6 halves), a narrow one its index's (2). */
   unsigned npairs =
      overlap ? 0 : uidx ? ncand : MIN2(ncand, (64 - first) / 4);
   unsigned new_size = 0;

   for (; npairs > 0; --npairs) {
      memset(chosen, 0, nkeys * sizeof(bool));
      for (unsigned i = 0; i < npairs; ++i)
         chosen[order[i]] = true;

      new_size =
         g15_layout(impl, R, nr, first, npairs, reserved, &uses, chosen,
                    K);
      if (new_size && new_size <= AGX_NUM_UNIFORMS &&
          (new_size <= *size || new_size <= 448))
         break;
   }

   /* MINLOD=pair: a texture's fetches split from its pair into one of their
    * own while one more fits below u32 and in the uniforms' budget, the most
    * used texture first */
   if (!uidx && npairs > 0) {
      unsigned room = (64 - first) / 4, n0 = npairs;
      bool full = false;

      for (unsigned i = 0; i < n0 && !full; ++i) {
         for (unsigned k = 0; k < nkeys && !full; ++k) {
            if (split[k] != (int)order[i])
               continue;

            if (npairs >= room) {
               full = true;
               break;
            }

            util_dynarray_foreach(&uses, struct g15_pair_use, u) {
               if (u->ml_key == (int)k)
                  u->key = k;
            }

            g15_key_sums(K, nkeys, &uses);
            order[npairs] = k;
            memset(chosen, 0, nkeys * sizeof(bool));
            for (unsigned j = 0; j <= npairs; ++j)
               chosen[order[j]] = true;

            unsigned s = g15_layout(impl, R, nr, first, npairs + 1, reserved,
                                    &uses, chosen, K);
            if (s && s <= AGX_NUM_UNIFORMS && (s <= *size || s <= 448)) {
               npairs++;
               new_size = s;
               continue;
            }

            util_dynarray_foreach(&uses, struct g15_pair_use, u) {
               if (u->ml_key == (int)k)
                  u->key = order[i];
            }

            g15_key_sums(K, nkeys, &uses);
            full = true;
         }
      }

      /* the layout of the pairs taken */
      if (npairs > n0 || full) {
         memset(chosen, 0, nkeys * sizeof(bool));
         for (unsigned j = 0; j < npairs; ++j)
            chosen[order[j]] = true;

         new_size =
            g15_layout(impl, R, nr, first, npairs, reserved, &uses, chosen, K);
      }
   }

   if (npairs > 0) {
      for (unsigned i = 0; i < npairs; ++i)
         K[order[i]].slot = i;

      /* the main's loads of the moved stores, then the stores */
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *l = nir_instr_as_intrinsic(instr);
            if (l->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(l) !=
                   nir_preamble_class_general ||
                nir_intrinsic_base(l) < reserved)
               continue;

            unsigned b = nir_intrinsic_base(l);
            for (unsigned i = 0; i < nr; ++i) {
               if (R[i].live && b >= R[i].base && b < R[i].base + R[i].size)
                  nir_intrinsic_set_base(l, R[i].to + (b - R[i].base));
            }
         }
      }

      for (unsigned i = 0; i < nr; ++i) {
         if (R[i].live)
            nir_intrinsic_set_base(R[i].store, R[i].to);
         else
            nir_instr_remove(&R[i].store->instr);
      }

      /* each pair's address at the preamble's end: the table plus the index's
       * low 16 bits in 32 B entries, as the instruction reads a register
       * index on the table base (a wide one with the high bits in it) */
      for (unsigned i = 0; i < npairs; ++i) {
         unsigned k = order[i];
         nir_builder b = nir_builder_at(nir_after_impl(preamble));
         nir_def *a = K[k].uidx ? nir_u2u64(&b, index[k])
                                : g15_pair_address(&b, table[k], index[k]);

         if (K[k].ml_base >= 0)
            a = g15_minlod_pair(&b, &K[k], mlv[k], a);

         nir_store_preamble(&b, a, .base = first + 4 * i,
                            .preamble_class = nir_preamble_class_general);
      }

      util_dynarray_foreach(&uses, struct g15_pair_use, u) {
         if (K[u->key].slot < 0)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(&u->tex->instr));
         nir_def *a =
            nir_load_preamble(&b, 1, 64, .base = first + 4 * K[u->key].slot,
                              .preamble_class = nir_preamble_class_general);

         /* uidx: the slot's index on the pushed table
          * (agx_translate_bindless_index) */
         if (K[u->key].uidx) {
            nir_def *t =
               nir_load_preamble(&b, 1, 64, .base = K[u->key].utable,
                                 .preamble_class = nir_preamble_class_general);
            nir_src_rewrite(&u->tex->src[u->src].src,
                            nir_bindless_image_base_agx(&b, a, t));
            continue;
         }

         nir_src_rewrite(&u->tex->src[u->src].src,
                         nir_bindless_image_base_agx(
                            &b, nir_imm_int(&b, u->imm), a));

         /* MINLOD=pair: the fetch keeps x */
         if (u->ml && K[u->key].ml_base >= 0) {
            int ci = nir_tex_instr_src_index(u->tex, nir_tex_src_backend1);
            nir_def *coord = u->tex->src[ci].src.ssa;
            nir_scalar c[NIR_MAX_VEC_COMPONENTS];

            for (unsigned j = 0; j < coord->num_components; ++j)
               c[j] = j == 0 ? u->x : nir_scalar_resolved(coord, j);

            nir_src_rewrite(&u->tex->src[ci].src,
                            nir_vec_scalars(&b, c, coord->num_components));
         }
      }

      *size = new_size;
      progress = true;
   }

   free(table);
   free(index);
   free(mlv);
   free(split);
   free(chosen);
   free(order);
   util_dynarray_fini(&keys);
   util_dynarray_fini(&uses);
   util_dynarray_fini(&ranges);

   nir_progress(progress, impl, nir_metadata_control_flow);
   nir_progress(progress, preamble, nir_metadata_control_flow);

   /* the handles, loads and preamble values the pairs replaced */
   if (progress)
      nir_opt_dce(nir);

   return progress;
}

/* A load that gives one value for the whole invocation, whichever branch it is
 * in: a constant load that may be speculated, at an address from constants and
 * system values alone */
static bool
uniform_load(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_constant_agx:
      return nir_intrinsic_can_reorder(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE);
   default:
      return false;
   }
}

/* Fewer copies than this are left alone, and no more 16-bit halves than this
 * are kept for the shader's whole length: what the preamble does not take
 * lives in registers */
#define MERGE_MIN_COPIES 3
#define MERGE_MAX_HALVES 16

struct merged_load {
   nir_def *def;
   unsigned copies;
};

static int
cmp_merged_load(const void *a_, const void *b_)
{
   const struct merged_load *a = a_, *b = b_;

   if (a->copies != b->copies)
      return a->copies < b->copies ? 1 : -1;

   return a->def->index < b->def->index ? -1 : 1;
}

/*
 * CSE keeps a copy of a uniform load in each branch that has one, and the
 * preamble weighs each copy alone: Cyberpunk 2077's ray-tracing kernels load a
 * descriptor heap's offsets before each sample, 42 times. Do such a load once,
 * at the start. Its address is cloned there, value-numbered; the clones nothing
 * takes are dead.
 */
bool
agx_nir_merge_uniform_loads(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_instr *first = nir_block_first_instr(nir_start_block(impl));
   if (!first)
      return nir_no_progress(impl);

   nir_index_ssa_defs(impl);
   const unsigned nr = impl->ssa_alloc;

   /* Each original value's clone at the start, if it has one, and each clone's
    * loads */
   nir_def **canon = calloc(nr, sizeof(*canon));
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *copies = _mesa_pointer_hash_table_create(NULL);
   struct set set;
   nir_instr_set_init(&set, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         nir_def *def = nir_instr_def(instr);
         bool load = false, ok = false;

         /* The clones are before first, and not visited */
         if (!def || def->index >= nr)
            continue;

         switch (instr->type) {
         case nir_instr_type_load_const:
         case nir_instr_type_alu:
            ok = true;
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            load = uniform_load(intr);
            ok = load || intr->intrinsic == nir_intrinsic_load_preamble ||
                 intr->intrinsic == nir_intrinsic_load_root_agx ||
                 intr->intrinsic == nir_intrinsic_load_descriptor_set_agx;
            break;
         }
         default:
            break;
         }

         if (!ok)
            continue;

         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
               ok &= canon[alu->src[s].src.ssa->index] != NULL;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            for (unsigned s = 0; s < nir_intrinsic_infos[intr->intrinsic].num_srcs;
                 ++s)
               ok &= canon[intr->src[s].ssa->index] != NULL;
         }

         if (!ok)
            continue;

         nir_instr *clone = nir_instr_clone_deep(nir, instr, remap);
         nir_instr_insert_before(first, clone);

         nir_instr *match =
            nir_instr_set_add_or_rewrite(&set, clone, NULL, NULL, NULL);
         if (match) {
            nir_instr_remove(clone);
            clone = match;
         }

         canon[def->index] = nir_instr_def(clone);
         _mesa_hash_table_insert(remap, def, nir_instr_def(clone));

         if (load) {
            struct hash_entry *e =
               _mesa_hash_table_search(copies, nir_instr_def(clone));
            uintptr_t n = e ? (uintptr_t)e->data : 0;
            _mesa_hash_table_insert(copies, nir_instr_def(clone),
                                    (void *)(n + 1));
         }
      }
   }

   /* The loads most often repeated, as far as the registers go */
   struct util_dynarray loads = UTIL_DYNARRAY_INIT;
   hash_table_foreach(copies, e) {
      if ((uintptr_t)e->data >= MERGE_MIN_COPIES) {
         struct merged_load l = {(nir_def *)e->key, (uintptr_t)e->data};
         util_dynarray_append(&loads, l);
      }
   }

   nir_index_ssa_defs(impl);
   qsort(loads.data, util_dynarray_num_elements(&loads, struct merged_load),
         sizeof(struct merged_load), cmp_merged_load);

   struct set *take = _mesa_pointer_set_create(NULL);
   unsigned halves = 0;
   util_dynarray_foreach(&loads, struct merged_load, l) {
      unsigned size = l->def->num_components * l->def->bit_size / 16;

      if (halves + size <= MERGE_MAX_HALVES) {
         halves += size;
         _mesa_set_add(take, l->def);
      }
   }

   bool progress = false;
   if (take->entries) {
      /* In program order: the uses' order is the preamble's to see */
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *from = nir_instr_def(instr);
            struct hash_entry *e =
               from ? _mesa_hash_table_search(remap, from) : NULL;

            if (e && _mesa_set_search(take, e->data)) {
               nir_def_rewrite_uses(from, e->data);
               progress = true;
            }
         }
      }
   }

   free(canon);
   util_dynarray_fini(&loads);
   _mesa_set_destroy(take, NULL);
   _mesa_hash_table_destroy(copies, NULL);
   _mesa_hash_table_destroy(remap, NULL);
   nir_instr_set_fini(&set);

   /* The clones nothing took, the loads replaced */
   nir_progress(true, impl, nir_metadata_control_flow);
   nir_opt_dce(nir);

   return progress;
}

bool
agx_nir_opt_preamble(nir_shader *nir, unsigned *sizes, bool g15)
{
   bool progress = false;
   nir_opt_preamble_options options = preamble_options;
   if (g15) {
      options.avoid_instr_cb = avoid_instr_g15;
      options.can_move_instr_cb = can_move_instr_g15;
      options.components_read = agx_g15_latency() & AGX_G15_LAT_PCOMP;
   }

   unsigned reserved = sizes[0];
   NIR_PASS(progress, nir, nir_opt_preamble, &options, sizes);

   if (g15 && progress)
      NIR_PASS(_, nir, agx_nir_g15_bias_q56, &sizes[0]);

   if (g15 && progress &&
       (agx_g15_texops() &
        (AGX_G15_TEXOPS_LOWPAIRS | AGX_G15_TEXOPS_UIDX)))
      NIR_PASS(_, nir, agx_nir_g15_tex_pairs, &sizes[0], reserved);

   int16_t heap[512];
   memset(heap, ~0, sizeof(heap));

   if (progress) {
      nir_function_intrinsics_pass(nir_shader_get_preamble(nir),
                                   lower_store_preamble,
                                   nir_metadata_control_flow, heap);
   }

   struct lower_preamble_state state = {heap, g15};
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_preamble,
            nir_metadata_control_flow, &state);

   return progress;
}
