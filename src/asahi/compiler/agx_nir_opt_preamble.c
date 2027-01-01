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
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_nir.h"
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

/* G15, hidx: a value used as a texture's or sampler's index, and otherwise
 * only by ALU instructions that fold it (rewrite_cost), costs nothing to
 * rewrite: the pairs pass replaces the handle by its uniform pair
 * (agx_nir_g15_tex_pairs). Left in the main program, the index and its table
 * hold registers at every read: the denoiser 1a5994f5's fetches through the
 * descriptor after their sampled view (vkd3d's minimum LOD), at 3 x a root
 * constant + 11 and that + 1, came to 1.76 against a move's 2, so its 25
 * fetches took r4:r5, r6:r7 and three indices (x86 shim: 941 instructions,
 * 16:15 spills:fills). A constant is the instruction's immediate. */
static float
rewrite_cost_g15(nir_def *def, const void *data)
{
   bool handle = false;
   bool other = nir_def_instr_type(def) == nir_instr_type_load_const;
   nir_foreach_use_including_if(use, def) {
      nir_instr *u = nir_src_is_if(use) ? NULL : nir_src_use_instr(use);
      if (u && u->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(u);
         /* a sampler handle's index is its second source */
         bool h = (use == &intr->src[0] &&
                   (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                    intr->intrinsic == nir_intrinsic_bindless_image_base_agx)) ||
                  (use == &intr->src[1] &&
                   intr->intrinsic == nir_intrinsic_bindless_sampler_agx);
         handle |= h;
         other |= !h;
      } else if (u && u->type == nir_instr_type_alu) {
         nir_op op = nir_instr_as_alu(u)->op;
         other |= op == nir_op_mov || op == nir_op_vec2 || op == nir_op_vec3 ||
                  op == nir_op_vec4;
      } else {
         other = true;
      }
   }

   return handle && !other ? 0.0f : rewrite_cost(def, data);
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

/* The end of the uniforms tex's q5.6 level or bias can name: F42's beside an
 * immediate layer, else F28's (agx_g15_q56_reach) */
static unsigned
g15_q56_reach(const nir_tex_instr *tex)
{
   return agx_g15_q56_reach(tex->backend_flags & AGX_TEXTURE_FLAG_LAYER_IMM);
}

/* Whether the preamble's value at base is read as such a level or bias alone,
 * not yet converted, by reads that can all name it where it is */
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
                   (tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56) ||
                   base >= g15_q56_reach(tex))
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
            bool in_place = store &&
                            (agx_g15_texops() & AGX_G15_TEXOPS_LAYER0) &&
                            g15_only_q56_uses(nir, base);

            /* F28's and F42's uniforms are 9 bits in 16-bit units, but a
             * texture took uniforms below 256 (agx_instr_accepts_uniform):
             * F42's reaches past it with f42hi */
            if (!in_place && *size >= g15_q56_reach(tex))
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

         /* converted past this read's reach for another's (F42's) */
         if (q56[base] >= (int)g15_q56_reach(tex))
            continue;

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
 * old one and 448 halves, or a q5.6 bias would leave its reach (F28's
 * uniform below 256, F42's below 512 with f42hi).
 *
 * txfss: a fetch's sampler that is the entry after its texture
 * (hk's sampler_after_texture_g15: the txf sampler of a storage image or texel
 * buffer, or a sampled image's) is the texture's pair with index 1, as Apple's
 * kernels fetch with ss 1, the driver's sampler at +0x20 (texture.md). A
 * fetch's texture that is the entry after its sampler (Honeykrisp's fetch
 * entry) is the sampler's pair with index 1, or where the entry before the
 * sampler has a pair (the same descriptor's texture, sampled), that pair's
 * with index 2, the sampler 1.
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
 * tabpair: a handle on a base the main program shares between a table's
 * textures, with a constant index (lower_table_handle_g15), has the base alone
 * for its key: the pair is the base, the index stays the immediate.
 *
 * The texture unit reads these pairs as the preamble left them, though the
 * memory unit's address read of such a uniform is stale
 * (agx_lower_uniform_sources): Apple's D3DMetal code for this game reads its
 * textures' indices from uniforms its constant program wrote (macprof), and
 * dEQP-VK's texture, image, descriptor and robustness groups pass with the
 * pairs (a stale pair would read another descriptor).
 */
struct g15_pair_key {
   bool wide;
   /* the table: a pushed descriptor set's uniform, or the wide base's
    * preamble uniform; the index's preamble uniform */
   unsigned table, index;
   /* tabpair: the wide base is the pair, its handles' indices immediates */
   bool tab;
   float weight;
   int slot;
   /* uidx: the pushed table the slot's index reads, or ~0; a txfss sampler
    * rides the key (a pair's index 1) */
   unsigned utable;
   bool next;
   bool uidx;
};

struct g15_pair_use {
   nir_tex_instr *tex;
   unsigned src;
   int key;
   /* the index the instruction names: 0, or 1 for a txfss sampler, or a tab
    * key's handle's own */
   unsigned imm;
};

static unsigned
g15_loop_depth(nir_instr *instr)
{
   unsigned depth = 0;
   for (nir_cf_node *n = &instr->block->cf_node; n; n = n->parent)
      depth += n->type == nir_cf_node_loop;
   return depth;
}

/* AGX_G15_PRE=loopw: an ALU instruction in a loop runs once an iteration, so
 * moving it to the preamble saves that many: Cyberpunk 2077's lighting shader
 * computed a buffer's bound from one uniform for each light (8 instructions),
 * where Apple's reads it from its constant program's uniforms */
static float
instr_cost_g15(nir_instr *instr, const void *data)
{
   float cost = instr_cost(instr, data);

   /* As if a loop ran four times: more weighs no more in the lighting shader */
   if (instr->type == nir_instr_type_alu)
      cost *= 1.0f + 3.0f * g15_loop_depth(instr);

   return cost;
}

/* In a program with a loop that hardly ever runs, what is made there and what
 * it costs to take it from a uniform weigh next to nothing: by the same rule as
 * elsewhere, but behind all others where the room does not do for all */
#define COLD_WEIGHT (1.0f / 65536.0f)

static float
instr_cost_cold(nir_instr *instr, const void *data)
{
   const nir_opt_preamble_options *options = data;
   float cost = options->instr_cost_cb(instr, options->cb_data);

   return agx_nir_is_cold(&instr->block->cf_node) ? cost * COLD_WEIGHT : cost;
}

static float
rewrite_cost_cold(nir_def *def, const void *data)
{
   const nir_opt_preamble_options *options = data;
   float cost = options->rewrite_cost_cb(def, options->cb_data);

   return agx_nir_is_cold(&nir_def_block(def)->cf_node) ? cost * COLD_WEIGHT
                                                        : cost;
}

/* A handle's table and index as preamble uniforms, or false; *imm is the index
 * a tab key's handle names */
static bool
g15_pair_handle(nir_def *h, unsigned reserved, struct g15_pair_key *k,
                unsigned *imm)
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

      if ((agx_g15_texops() & AGX_G15_TEXOPS_TABPAIR) &&
          nir_src_is_const(*idx) && nir_src_as_uint(*idx) < 256) {
         k->tab = true;
         k->index = ~0;
         *imm = nir_src_as_uint(*idx);
         return true;
      }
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
   if (t->wide != s->wide || t->tab || s->tab)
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
         rewritten |= &x->tex->src[x->src].src == hu && x->key >= 0 &&
                      chosen[x->key];
      if (!rewritten)
         return false;
   }

   return true;
}

/* Whether a main load of the preamble's dies once the chosen keys' textures
 * name their pairs: each of its uses a source of such a handle */
static bool
g15_load_dies(nir_intrinsic_instr *l, struct util_dynarray *uses,
              const bool *chosen)
{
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
           struct util_dynarray *uses, const bool *chosen)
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
             nir_intrinsic_base(l) < reserved || g15_load_dies(l, uses, chosen))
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
                R[i].to + (b - R[i].base) + 1 > g15_q56_reach(tex))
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

/* G15_SLOT_HOLE: a position of the slots no key takes */
#define G15_SLOT_HOLE (~0u)

/*
 * uidx in a compute program: a sample whose level or bias is the preamble's
 * q5.6 uniform (F42's or F28's) and whose texture and sampler indices both
 * read slots must not name five 128-bit rows (u4n:u4n+3 a row) with its two
 * tables' (g15_keep_four_rows, which takes the sampler's slot from one that
 * would). A compute program's first two tables lie in two rows (u2:u3 and
 * u4:u5), so there two slots in two more rows make five: here each such
 * sample's two slots are given one row between them instead, the samples in a
 * loop first, and both stay. This is how the rule was first met: Cyberpunk
 * 2077's compute program a2ceb020 hung with eight such samples (slots u30 and
 * u32, ...), ran with one, and with the eight laid out a row each; the game
 * ran under this layout and hung without it. A sample whose two tables share
 * a row (one table's texture and sampler, say) names four rows wherever its
 * slots lie and asks for none. One whose two slots other samples have put in
 * two rows takes its sampler's index from a register.
 * Rows go after the pairs, each from a slot that starts a row, a slot no row
 * takes filling the gap before one (a hole where none is left); order becomes
 * the candidates' list, holes included, of at most max positions. Returns
 * their count.
 */
static unsigned
g15_slot_rows(struct util_dynarray *uses, struct g15_pair_key *K,
              unsigned nkeys, unsigned *order, unsigned npair, unsigned ncand,
              unsigned first, unsigned max)
{
   unsigned nuses = util_dynarray_num_elements(uses, struct g15_pair_use);
   struct g15_pair_use *U = uses->data;
   int *row = malloc(MAX2(nkeys, 1) * sizeof(int));
   unsigned(*mate)[2] = malloc(MAX2(nkeys, 1) * sizeof(*mate));
   unsigned nrows = 0;

   for (unsigned k = 0; k < nkeys; ++k)
      row[k] = -1;

   /* a loop's samples first */
   for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < nuses; ++i) {
         nir_tex_instr *tex = U[i].tex;
         if (U[i].key < 0 || !K[U[i].key].uidx ||
             tex->src[U[i].src].src_type != nir_tex_src_sampler_handle ||
             !(tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56) ||
             (g15_loop_depth(&tex->instr) > 0) != (pass == 0))
            continue;

         int t = -1;
         for (unsigned j = 0; j < nuses; ++j) {
            if (U[j].tex == tex && U[j].key >= 0 && K[U[j].key].uidx &&
                tex->src[U[j].src].src_type == nir_tex_src_texture_handle)
               t = U[j].key;
         }

         unsigned s = U[i].key;
         if (t < 0 || (unsigned)t == s)
            continue;

         /* the tables in one row: four rows wherever the slots are */
         if (K[t].utable / 8 == K[s].utable / 8)
            continue;

         if (row[t] < 0 && row[s] < 0) {
            mate[nrows][0] = t;
            mate[nrows][1] = s;
            row[t] = row[s] = nrows++;
         } else if (row[t] >= 0 && row[s] < 0 &&
                    mate[row[t]][1] == G15_SLOT_HOLE) {
            mate[row[t]][1] = s;
            row[s] = row[t];
         } else if (row[t] != row[s]) {
            /* the sampler's index from a register: its handle stays */
            K[s].weight -= 1.0f + 8.0f * g15_loop_depth(&tex->instr);
            U[i].key = -1;

            /* a texture slot no row took starts a row of its own */
            if (row[t] < 0) {
               mate[nrows][0] = t;
               mate[nrows][1] = G15_SLOT_HOLE;
               row[t] = nrows++;
            }
         }
      }
   }

   /* the slots no row took, in their order */
   unsigned *single = malloc(MAX2(ncand, 1) * sizeof(unsigned));
   unsigned nsingle = 0, next = 0;
   for (unsigned i = npair; i < ncand; ++i) {
      if (row[order[i]] < 0 && K[order[i]].weight > 0.5f)
         single[nsingle++] = order[i];
   }

   unsigned *out = malloc((2 * nkeys + 2) * sizeof(unsigned));
   unsigned n = npair;
   memcpy(out, order, npair * sizeof(unsigned));

   for (unsigned r = 0; r < nrows; ++r) {
      unsigned a = mate[r][0], b = mate[r][1];
      if (K[a].weight <= 0.5f || b == G15_SLOT_HOLE || K[b].weight <= 0.5f)
         continue;

      /* the row's first slot at a 128-bit boundary: u(first / 2 + 2 n) */
      if ((first / 2 + 2 * n) % 4) {
         if (n + 1 > max)
            break;
         out[n++] = next < nsingle ? single[next++] : G15_SLOT_HOLE;
      }

      if (n + 2 > max)
         break;
      out[n++] = a;
      out[n++] = b;
   }

   /* a row left with one slot (its mates' samplers in registers) is a single
    * slot */
   for (unsigned r = 0; r < nrows; ++r) {
      unsigned a = mate[r][0], b = mate[r][1];
      bool ka = K[a].weight > 0.5f;
      bool kb = b != G15_SLOT_HOLE && K[b].weight > 0.5f;
      if (ka != kb && n < max)
         out[n++] = ka ? a : b;
   }

   while (next < nsingle && n < max)
      out[n++] = single[next++];

   memcpy(order, out, n * sizeof(unsigned));
   free(out);
   free(single);
   free(mate);
   free(row);
   return n;
}

/*
 * uidx: a sample whose level or bias is the preamble's q5.6 uniform and whose
 * texture and sampler indices both read slots names five uniforms: that one,
 * the two slots and the two pushed tables. In five 128-bit rows (u4n:u4n+3 a
 * row) such samples hang the GPU with no fault: Cyberpunk 2077's vertex shader
 * db6279fea852f78e with five of them (level u103h, tables u26:u27 and
 * u28:u29, slots u34 and u36) hung the game's benchmark, where the
 * tables one word higher, u28:u29 and u30:u31 in one row, ran. It is the rule
 * behind g15_slot_rows: a compute program's two tables lie in two rows (u2:u3
 * and u4:u5), so its two slots in two more made five. No texture instruction
 * of Apple's names five rows (the 16,324 read in the main functions of 3,292
 * programs of D3DMetal's, Wine's and MTLReplayer's caches, 3,170 of them
 * samples with all five uniforms: 916 in three rows, 2,254 in four), and none
 * of ours did in 25,318 programs before that shader's tables moved. So where
 * the slots and the tables make four rows by themselves, the level's taken
 * for a fifth, the sampler's index comes from a register, as Apple's; a key
 * left with no use takes no slot, its position a hole. The slots' positions
 * are final here: order[i] is at half first + 4 i.
 */
static void
g15_keep_four_rows(struct util_dynarray *uses, struct g15_pair_key *K,
                   unsigned nkeys, unsigned *order, unsigned npair,
                   unsigned ncand, unsigned first)
{
   unsigned nuses = util_dynarray_num_elements(uses, struct g15_pair_use);
   struct g15_pair_use *U = uses->data;
   int *pos = malloc(MAX2(nkeys, 1) * sizeof(int));

   for (unsigned k = 0; k < nkeys; ++k)
      pos[k] = -1;

   for (unsigned i = npair; i < ncand; ++i) {
      if (order[i] != G15_SLOT_HOLE)
         pos[order[i]] = i;
   }

   for (unsigned i = 0; i < nuses; ++i) {
      nir_tex_instr *tex = U[i].tex;
      if (U[i].key < 0 || pos[U[i].key] < 0 ||
          tex->src[U[i].src].src_type != nir_tex_src_sampler_handle ||
          !(tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56))
         continue;

      int t = -1;
      for (unsigned j = 0; j < nuses; ++j) {
         if (U[j].tex == tex && U[j].key >= 0 && pos[U[j].key] >= 0 &&
             tex->src[U[j].src].src_type == nir_tex_src_texture_handle)
            t = U[j].key;
      }

      if (t < 0)
         continue;

      unsigned s = U[i].key;
      unsigned rows[4] = {
         (first + 4 * pos[t]) / 8,
         (first + 4 * pos[s]) / 8,
         K[t].utable / 8,
         K[s].utable / 8,
      };
      unsigned distinct = 0;
      for (unsigned a = 0; a < 4; ++a) {
         bool seen = false;
         for (unsigned b = 0; b < a; ++b)
            seen |= rows[b] == rows[a];

         distinct += !seen;
      }

      if (distinct < 4)
         continue;

      /* the sampler's index from a register: its handle stays */
      K[s].weight -= 1.0f + 8.0f * g15_loop_depth(&tex->instr);
      U[i].key = -1;
   }

   for (unsigned i = npair; i < ncand; ++i) {
      if (order[i] != G15_SLOT_HOLE && K[order[i]].weight <= 0.5f)
         order[i] = G15_SLOT_HOLE;
   }

   free(pos);
}

bool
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
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         float w = 1.0f + 8.0f * g15_loop_depth(instr);

         for (unsigned i = 0; i < tex->num_srcs; ++i) {
            if (tex->src[i].src_type != nir_tex_src_texture_handle &&
                tex->src[i].src_type != nir_tex_src_sampler_handle)
               continue;

            struct g15_pair_key k = {.slot = -1};
            unsigned imm = 0;
            if (!g15_pair_handle(tex->src[i].src.ssa, reserved, &k, &imm))
               continue;

            int key = -1;
            util_dynarray_foreach(&keys, struct g15_pair_key, o) {
               if (o->wide == k.wide && o->tab == k.tab &&
                   o->table == k.table && o->index == k.index)
                  key = o - (struct g15_pair_key *)keys.data;
            }

            if (key < 0) {
               key = util_dynarray_num_elements(&keys, struct g15_pair_key);
               util_dynarray_append(&keys, k);
            }

            util_dynarray_element(&keys, struct g15_pair_key, key)->weight += w;
            struct g15_pair_use u = {tex, i, key, imm};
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

      /* and a fetch's texture that is its sampler's next entry (Honeykrisp's
       * fetch entry after the txf sampler: hk_descriptor_set.h) rides the
       * sampler's pair with index 1 */
      util_dynarray_foreach(&uses, struct g15_pair_use, t) {
         if (t->tex->src[t->src].src_type != nir_tex_src_texture_handle ||
             t->imm != 0)
            continue;

         int si = nir_tex_instr_src_index(t->tex, nir_tex_src_sampler_handle);
         util_dynarray_foreach(&uses, struct g15_pair_use, u) {
            if (u->tex == t->tex && (int)u->src == si && u->imm == 0 &&
                u->key != t->key &&
                g15_pair_next(preamble, &K[u->key], &K[t->key])) {
               K[t->key].weight -= 1.0f + 8.0f * g15_loop_depth(&t->tex->instr);
               t->key = u->key;
               t->imm = 1;
               K[u->key].next = true;
               break;
            }
         }
      }

      /* such a fetch rides instead the pair of its descriptor's first entry,
       * where other reads name that one (a texture both sampled and fetched),
       * the sampler with index 1 and the texture 2: one pair a descriptor */
      util_dynarray_foreach(&uses, struct g15_pair_use, u) {
         if (u->tex->src[u->src].src_type != nir_tex_src_sampler_handle ||
             u->imm != 0)
            continue;

         int ti = nir_tex_instr_src_index(u->tex, nir_tex_src_texture_handle);
         struct g15_pair_use *t = NULL;
         util_dynarray_foreach(&uses, struct g15_pair_use, x) {
            if (x->tex == u->tex && (int)x->src == ti && x->key == u->key &&
                x->imm == 1)
               t = x;
         }

         for (unsigned k = 0; t && k < nkeys; ++k) {
            if ((int)k != u->key && K[k].weight > 0.5f &&
                g15_pair_next(preamble, &K[k], &K[u->key])) {
               K[u->key].weight -= 1.0f + 8.0f * g15_loop_depth(&u->tex->instr);
               u->key = t->key = k;
               u->imm = 1;
               t->imm = 2;
               K[k].next = true;
               break;
            }
         }
      }
   }

   /* each key's table and index in the preamble, where they reach its end */
   nir_metadata_require(preamble, nir_metadata_dominance);
   nir_block *end = nir_impl_last_block(preamble);
   nir_def **table = calloc(MAX2(nkeys, 1), sizeof(nir_def *));
   nir_def **index = calloc(MAX2(nkeys, 1), sizeof(nir_def *));
   bool *chosen = calloc(MAX2(nkeys, 1), sizeof(bool));
   unsigned *order = calloc(2 * nkeys + 2, sizeof(unsigned));
   unsigned ncand = 0, npair = 0;

   for (unsigned k = 0; k < nkeys; ++k) {
      table[k] = g15_pair_value(preamble, K[k].table, 64, reserved);
      index[k] = K[k].tab ? table[k]
                          : g15_pair_value(preamble, K[k].index, 32, reserved);

      if (K[k].weight > 0.5f && table[k] && index[k] &&
          table[k]->bit_size == 64 && table[k]->num_components == 1 &&
          index[k]->num_components == 1 &&
          nir_block_dominates(nir_def_block(table[k]), end) &&
          nir_block_dominates(nir_def_block(index[k]), end))
         order[ncand++] = k;

      /* uidx: the pushed table below u32 the index reads whole */
      K[k].utable = ~0;
      if (uidx && !K[k].next && !K[k].tab) {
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

      npair = nsel;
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

   /* uidx: a compute program's q5.6 samples, each one's two slots in one
    * row (g15_slot_rows) */
   if (uidx && nir->info.stage != MESA_SHADER_VERTEX &&
       nir->info.stage != MESA_SHADER_FRAGMENT)
      ncand = g15_slot_rows(&uses, K, nkeys, order, npair, ncand, first,
                            (128 - first) / 4);

   /* uidx: no sample names five rows, in any stage (g15_keep_four_rows) */
   if (uidx)
      g15_keep_four_rows(&uses, K, nkeys, order, npair, ncand, first);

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
      for (unsigned i = 0; i < npairs; ++i) {
         if (order[i] != G15_SLOT_HOLE)
            chosen[order[i]] = true;
      }

      new_size =
         g15_layout(impl, R, nr, first, npairs, reserved, &uses, chosen);
      if (new_size && new_size <= AGX_NUM_UNIFORMS &&
          (new_size <= *size || new_size <= 448))
         break;
   }

   if (npairs > 0) {
      for (unsigned i = 0; i < npairs; ++i) {
         if (order[i] != G15_SLOT_HOLE)
            K[order[i]].slot = i;
      }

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
         if (k == G15_SLOT_HOLE)
            continue;

         nir_builder b = nir_builder_at(nir_after_impl(preamble));
         nir_def *a = K[k].uidx  ? nir_u2u64(&b, index[k])
                      : K[k].tab ? table[k]
                                 : g15_pair_address(&b, table[k], index[k]);
         nir_store_preamble(&b, a, .base = first + 4 * i,
                            .preamble_class = nir_preamble_class_general);
      }

      util_dynarray_foreach(&uses, struct g15_pair_use, u) {
         if (u->key < 0 || K[u->key].slot < 0)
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
      }

      *size = new_size;
      progress = true;
   }

   free(table);
   free(index);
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
      if (agx_g15_pre() & AGX_G15_PRE_LOOPW)
         options.instr_cost_cb = instr_cost_g15;
      options.components_read = agx_g15_latency() & AGX_G15_LAT_PCOMP;
      if ((agx_g15_texops() & (AGX_G15_TEXOPS_HIDX | AGX_G15_TEXOPS_LOWPAIRS)) ==
          (AGX_G15_TEXOPS_HIDX | AGX_G15_TEXOPS_LOWPAIRS))
         options.rewrite_cost_cb = rewrite_cost_g15;
   }

   const nir_opt_preamble_options plain = options;
   if (agx_nir_count_cold(nir)) {
      options.instr_cost_cb = instr_cost_cold;
      options.rewrite_cost_cb = rewrite_cost_cold;
      options.cb_data = &plain;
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
