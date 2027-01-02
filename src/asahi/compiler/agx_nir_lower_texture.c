/*
 * Copyright 2023 Valve Corporation
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * Copyright 2016 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_debug.h"
#include "util/os_misc.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "glsl_types.h"
#include "libagx.h"
#include "nir_builder_opcodes.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"

/* Residency flags are inverted from NIR */
#define AGX_RESIDENT (0)

/* Whether a texture or image read can run after INTR. Inside a loop, the
 * loop's earlier reads run again; otherwise, with structured control flow,
 * only what follows INTR in source order. A texture instruction is a read,
 * and so is an intrinsic named for images or textures that loads or compares
 * texels; not a size or a descriptor, a store, nor another atomic unless
 * ATOMICS_READ (after an atomic they meet in memory, not in the texture
 * cache; after a store they read what the PBE wrote).
 */
static bool
image_read_may_follow(nir_intrinsic_instr *intr, bool atomics_read)
{
   for (nir_cf_node *n = intr->instr.block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }

   nir_instr *i = nir_instr_next(&intr->instr);
   for (nir_block *block = intr->instr.block; block;
        block = nir_block_cf_tree_next(block)) {
      if (block != intr->instr.block)
         i = nir_block_first_instr(block);

      for (; i; i = nir_instr_next(i)) {
         if (i->type == nir_instr_type_tex)
            return true;
         if (i->type == nir_instr_type_intrinsic) {
            const char *name =
               nir_intrinsic_infos[nir_instr_as_intrinsic(i)->intrinsic].name;
            if ((strstr(name, "image") || strstr(name, "tex")) &&
                (strstr(name, "load") || strstr(name, "identical") ||
                 (atomics_read && strstr(name, "atomic"))) &&
                !strstr(name, "texture_handle"))
               return true;
         }
      }
   }

   return false;
}

/* No fence after an image atomic or store that no texture or image read can
 * follow, as Apple's compiler puts none after the atomics at the end of
 * Cyberpunk 2077's full-size compute shader. AGX_IMG_FENCE=all fences after
 * every one, as before; it is in the drivers' cache keys
 * (agx_g15_latency_key).
 */
bool
agx_img_fence_tail(void)
{
   static int v = -1;
   if (v < 0) {
      const char *e = os_get_option("AGX_IMG_FENCE");
      v = !(e && !strcmp(e, "all"));
      if (!v)
         fprintf(stderr, "agx: an image fence after every atomic and store\n");
   }
   return v;
}

static bool
fence_image(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_after_instr(&intr->instr);

   /* If the image is write-only, there is no fencing needed */
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) & ACCESS_NON_READABLE)) {
      return false;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
      /* a later atomic reads memory the PBE may not have written yet */
      if (agx_img_fence_tail() && !image_read_may_follow(intr, true))
         return false;
      nir_fence_pbe_to_tex_agx(b);
      return true;

   case nir_intrinsic_image_atomic:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic_swap:
      if (agx_img_fence_tail() && !image_read_may_follow(intr, false))
         return false;
      nir_fence_mem_to_tex_agx(b);
      return true;

   default:
      return false;
   }
}

/* Whether a scalar is by its form a multiple of a table entry's bytes */
static bool
is_entry_multiple(nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s) % AGX_G15_TABLE_ENTRY_B == 0;

   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_imul && op != nir_op_amul &&
       op != nir_op_ishl)
      return false;

   nir_scalar x = nir_scalar_chase_alu_src(s, 0);
   nir_scalar y = nir_scalar_chase_alu_src(s, 1);

   if (op == nir_op_iadd)
      return is_entry_multiple(x) && is_entry_multiple(y);

   if (op == nir_op_ishl)
      return nir_scalar_is_const(y) && nir_scalar_as_uint(y) >= 5 &&
             nir_scalar_as_uint(y) < 32;

   return (nir_scalar_is_const(x) && is_entry_multiple(x)) ||
          (nir_scalar_is_const(y) && is_entry_multiple(y));
}

/* A 32-bit multiple of an entry's bytes by an entry's bytes, right in its low
 * 27 bits, and in all where no term wraps (*wraps left alone). A constant's
 * division is signed: -128 becomes -4, an immediate. */
static nir_def *
divide_by_entry(nir_builder *b, nir_scalar s, bool *wraps)
{
   if (nir_scalar_is_const(s))
      return nir_imm_int(b, nir_scalar_as_int(s) / AGX_G15_TABLE_ENTRY_B);

   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      bool nuw = nir_def_as_alu(s.def)->no_unsigned_wrap;

      if (op == nir_op_iadd) {
         nir_scalar x = nir_scalar_chase_alu_src(s, 0);
         nir_scalar y = nir_scalar_chase_alu_src(s, 1);

         if (is_entry_multiple(x) || is_entry_multiple(y)) {
            *wraps |= !nuw;
            return nir_iadd(b, divide_by_entry(b, x, wraps),
                            divide_by_entry(b, y, wraps));
         }
      } else if (is_entry_multiple(s)) {
         nir_scalar x = nir_scalar_chase_alu_src(s, 0);
         nir_scalar y = nir_scalar_chase_alu_src(s, 1);
         *wraps |= !nuw;

         if (op == nir_op_ishl) {
            return nir_ishl_imm(b, nir_mov_scalar(b, x),
                                nir_scalar_as_uint(y) - 5);
         }

         /* Both may be constants yet, one a multiple */
         if (!nir_scalar_is_const(y) || !is_entry_multiple(y))
            SWAP(x, y);

         return nir_imul_imm(b, nir_mov_scalar(b, x),
                             nir_scalar_as_int(y) / AGX_G15_TABLE_ENTRY_B);
      }
   }

   return nir_ushr_imm(b, nir_mov_scalar(b, s), 5);
}

/*
 * The entry of a texture or sampler table at a 32-bit byte offset (a multiple
 * of an entry's bytes), plus add entries. The offsets are sums of indices times
 * strides, so the division goes into the terms whose form shows them multiples
 * of an entry: a stride of 128 becomes a factor of 4, not a shift up and one
 * down.
 *
 * The offset itself is in the table, but its terms may wrap 32 bits:
 * textures[i - 1] comes as i * 128 + 0xffffff80, and textures[i & 0xfffffff] as
 * i * 128, the mask gone in the product's wrap (nir_opt_algebraic). A term's
 * division is then right modulo 2^27 only, and so is the sum: the mask makes it
 * the entry. The texture instructions' widening takes the mask off again
 * (lower_wide_handle_g15); image writes and descriptor loads need it.
 */
nir_def *
agx_nir_table_entry_g15(nir_builder *b, nir_def *offset_B, unsigned add)
{
   nir_scalar s = nir_get_scalar(offset_B, 0);

   /* The passes to come look for a constant entry */
   if (nir_scalar_is_const(s))
      return nir_imm_int(b,
                         nir_scalar_as_uint(s) / AGX_G15_TABLE_ENTRY_B + add);

   bool wraps = false;
   nir_def *entry = nir_iadd_imm(b, divide_by_entry(b, s, &wraps), add);

   return wraps ? nir_iand_imm(b, entry, AGX_G15_TABLE_ENTRY_MASK) : entry;
}

static nir_def *
texture_descriptor_ptr(nir_builder *b, nir_tex_instr *tex)
{
   int handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   assert(handle_idx >= 0 && "must be bindless");
   return nir_load_from_texture_handle_agx(b, tex->src[handle_idx].src.ssa);
}

static bool
has_nonzero_lod(nir_tex_instr *tex)
{
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (idx < 0)
      return false;

   nir_src src = tex->src[idx].src;
   return !(nir_src_is_const(src) && nir_src_as_uint(src) == 0);
}

/* A fetch's LOD or sample as the application gave it, for the check of its
 * range: the hardware's 16 bits make level 0 of 65536 */
static nir_def *
whole_index(nir_builder *b, nir_def *def)
{
   nir_scalar index = nir_get_scalar(def, 0);

   if (nir_scalar_is_alu(index) && (nir_scalar_alu_op(index) == nir_op_u2u16 ||
                                    nir_scalar_alu_op(index) == nir_op_i2i16)) {
      nir_scalar whole = nir_scalar_chase_alu_src(index, 0);

      if (whole.def->bit_size == 32)
         return nir_mov_scalar(b, whole);
   }

   return nir_u2u32(b, nir_mov_scalar(b, index));
}

static nir_def *
whole_lod(nir_builder *b, nir_tex_instr *tex)
{
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);

   return idx < 0 ? nir_undef(b, 1, 32) : whole_index(b, tex->src[idx].src.ssa);
}

/*
 * G15 reads two bits of a multisampled fetch's sample index. A sample that is
 * not there is out of bounds, as a texel is: it gets an x that no image has,
 * also with an offset of up to 15. samples is the descriptor's count, 0 of a
 * null one; every other image has 2 samples at least.
 */
static nir_def *
check_sample_g15(nir_builder *b, nir_def *coord, nir_def *sample,
                 nir_def *descriptor)
{
   nir_scalar s = nir_get_scalar(sample, 0);

   if (nir_scalar_is_const(s)) {
      uint32_t index = nir_scalar_as_uint(s);
      if (index < 2)
         return coord;

      /* 2 and 3 are there together */
      sample = nir_imm_int(b, index & ~1);
   }

   nir_def *samples = libagx_texture_samples(b, descriptor, nir_imm_true(b));
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *safe = nir_bcsel(b, nir_ult(b, sample, samples), x,
                             nir_imm_intN_t(b, 0xFFF0, x->bit_size));

   return nir_vector_insert_imm(b, coord, safe, 0);
}

static bool
lower_tex_crawl(nir_builder *b, nir_tex_instr *tex, void *data)
{
   bool g15 = *(bool *)data;
   b->cursor = nir_before_instr(&tex->instr);
   if (tex->op != nir_texop_txs && tex->op != nir_texop_query_levels)
      return false;

   nir_def *ptr = texture_descriptor_ptr(b, tex);
   unsigned nr_comps = tex->def.num_components;
   assert(nr_comps <= 3);

   nir_def *lod = nir_steal_tex_src(tex, nir_tex_src_lod);
   lod = lod ? nir_u2u16(b, lod) : nir_imm_intN_t(b, 0, 16);

   nir_def *res = libagx_txs(
      b, ptr, lod, nir_imm_int(b, nr_comps), nir_imm_int(b, tex->sampler_dim),
      nir_imm_bool(b, tex->is_array), nir_imm_bool(b, g15));

   if (tex->op == nir_texop_query_levels) {
      res = nir_channel(b, res, 3);
   }

   nir_def_replace(&tex->def, nir_trim_vector(b, res, nr_comps));
   return true;
}

/*
 * Given a 1D buffer texture coordinate, calculate the 2D coordinate vector that
 * will be used to access the linear 2D texture bound to the buffer.
 */
static nir_def *
coords_for_buffer_texture(nir_builder *b, nir_def *coord)
{
   return nir_vec2(b, nir_umod_imm(b, coord, AGX_TEXTURE_BUFFER_WIDTH),
                   nir_udiv_imm(b, coord, AGX_TEXTURE_BUFFER_WIDTH));
}

/*
 * Buffer textures are lowered to 2D (1024xN) textures in the driver to access
 * more storage. When lowering, we need to fix up the coordinate accordingly.
 *
 * Furthermore, RGB32 formats are emulated by lowering to global memory access,
 * so to read a buffer texture we generate code that looks like:
 *
 *    if (descriptor->format == RGB32)
 *       return ((uint32_t *) descriptor->address)[x];
 *    else
 *       return txf(texture_as_2d, vec2(x % 1024, x / 1024));
 */
static bool
lower_buffer_texture(nir_builder *b, nir_tex_instr *tex)
{
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *size = nir_get_texture_size(b, tex);
   nir_def *oob = nir_uge(b, coord, size);

   /* Apply the buffer offset after calculating oob but before remapping */
   nir_def *desc = texture_descriptor_ptr(b, tex);
   coord = libagx_buffer_texture_offset(b, desc, coord);

   /* Map out-of-bounds indices to out-of-bounds coordinates for robustness2
    * semantics from the hardware.
    */
   coord = nir_bcsel(b, oob, nir_imm_int(b, -1), coord);

   bool is_float = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;

   /* Lower RGB32 reads if the format requires. If we are out-of-bounds, we use
    * the hardware path so we get a zero texel.
    */
   nir_if *nif = nir_push_if(
      b, nir_iand(b, libagx_texture_is_rgb32(b, desc), nir_inot(b, oob)));

   nir_def *rgb32 = nir_trim_vector(
      b, libagx_texture_load_rgb32(b, desc, coord, nir_imm_bool(b, is_float)),
      nir_tex_instr_result_size(tex));

   /* Raw loads do not return residency information, but residency queries are
    * supported on buffer textures. Fortunately, we do not need to support
    * sparse RGB32 buffers, so we simply claim all RGB32 loads were resident.
    * Nothing should hit this in practice, but if we don't do *something* here
    * we'll get vector size mismatches which blow up in vkd3d-proton.
    */
   if (tex->is_sparse) {
      rgb32 = nir_pad_vector_imm_int(b, rgb32, AGX_RESIDENT,
                                     rgb32->num_components + 1);
   }

   nir_push_else(b, nif);

   /* Otherwise, lower the texture instruction to read from 2D */
   assert(coord->num_components == 1 && "buffer textures are 1D");
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;

   nir_def *coord2d = coords_for_buffer_texture(b, coord);
   nir_instr_remove(&tex->instr);
   nir_builder_instr_insert(b, &tex->instr);
   nir_tex_instr_add_src(tex, nir_tex_src_backend1, coord2d);
   nir_steal_tex_src(tex, nir_tex_src_sampler_handle);
   nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   nir_block *else_block = nir_cursor_current_block(b->cursor);
   nir_pop_if(b, nif);

   /* Put it together with a phi */
   nir_def *phi = nir_if_phi(b, rgb32, &tex->def);
   nir_def_rewrite_uses(&tex->def, phi);
   nir_phi_instr *phi_instr = nir_def_as_phi(phi);
   nir_phi_src *else_src = nir_phi_get_src_from_block(phi_instr, else_block);
   nir_src_rewrite(&else_src->src, &tex->def);
   return true;
}

/*
 * NIR indexes into array textures with unclamped floats (integer for txf). AGX
 * requires the index to be a clamped integer. Lower tex_src_coord into
 * tex_src_backend1 for array textures by type-converting and clamping.
 */
/*
 * G15's out-of-bounds fetch: the fetch itself goes to LOD and layer 0 and its
 * result is replaced. A channel the descriptor's swizzle makes 1 (the alpha of
 * a format without one) reads 1 and every other 0, which the hardware's border
 * does not give: its opaque black puts an integer 1 in an R8's only channel.
 */
static nir_def *
txf_out_of_bounds_g15(nir_builder *b, nir_def *ptr, nir_def *def,
                      nir_alu_type type)
{
   nir_def *ones = libagx_txf_out_of_bounds_ones_g15(b, ptr);
   bool is_float = nir_alu_type_get_base_type(type) == nir_type_float;
   nir_def *one = is_float ? nir_imm_floatN_t(b, 1.0, def->bit_size)
                           : nir_imm_intN_t(b, 1, def->bit_size);
   nir_def *zero = nir_imm_intN_t(b, 0, def->bit_size);
   nir_def *channels[NIR_MAX_VEC_COMPONENTS];

   for (unsigned i = 0; i < def->num_components; ++i) {
      channels[i] = nir_bcsel(
         b, nir_i2b(b, nir_iand_imm(b, ones, BITFIELD_BIT(i))), one, zero);
   }

   return nir_vec(b, channels, def->num_components);
}

static bool
lower_regular_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   bool g15 = *(bool *)data;

   b->cursor = nir_before_instr(&tex->instr);

   if (tex->op == nir_texop_texture_samples) {
      nir_def *ptr = texture_descriptor_ptr(b, tex);
      nir_def_replace(&tex->def,
                      libagx_texture_samples(b, ptr, nir_imm_bool(b, g15)));
      return true;
   } else if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod) {
      return false;
   }

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return lower_buffer_texture(b, tex);

   /* Don't lower twice */
   if (nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0)
      return false;

   /* Get the coordinates */
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *ms_idx = nir_steal_tex_src(tex, nir_tex_src_ms_index);

   /* Apply txf workaround, see libagx_lower_txf_robustness */
   bool is_txf = ((tex->op == nir_texop_txf) || (tex->op == nir_texop_txf_ms));
   bool layer_zero = tex->backend_flags & AGX_TEXTURE_FLAG_LAYER_ZERO;
   bool check_layer = tex->is_array && !layer_zero;

   /* G15: the layer as the read's immediate (agx_pack3.c's
    * a3_tex_code_layer0): no offset beside a level, which takes F42, and none
    * that would share the LOD word with the layer. A gather too with
    * AGX_G15_TEXOPS=gather0, at the automatic LOD, without a compare, an
    * offset a constant (F42's immediate): Apple's codes 13 and 795, bit 84
    * clear (a compare's 45 there is not in Apple's code) */
   int gather_off = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   bool gather_imm =
      tex->op == nir_texop_tg4 &&
      (agx_g15_texops() & AGX_G15_TEXOPS_GATHER0) && !tex->is_shadow &&
      !tex->is_gather_implicit_lod &&
      nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0 &&
      nir_tex_instr_src_index(tex, nir_tex_src_bias) < 0 &&
      (gather_off < 0 || nir_src_is_const(tex->src[gather_off].src));
   bool layer_imm =
      g15 && layer_zero && (agx_g15_texops() & AGX_G15_TEXOPS_LAYER0) &&
      tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
      (gather_imm ||
       ((tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
         tex->op == nir_texop_txl || tex->op == nir_texop_txd ||
         tex->op == nir_texop_txf) &&
        nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0));
   nir_def *txf_valid = NULL;

   if (g15 && tex->op == nir_texop_txf_ms &&
       !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {
      coord = check_sample_g15(b, coord, whole_index(b, ms_idx),
                               texture_descriptor_ptr(b, tex));
   }

   if (is_txf &&
       (has_nonzero_lod(tex) || check_layer ||
        nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) &&
       !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {

      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod =
         lod_idx >= 0 ? tex->src[lod_idx].src.ssa : nir_undef(b, 1, 16);

      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);

      unsigned lidx = coord->num_components - 1;
      nir_def *layer = nir_channel(b, coord, lidx);

      if (!g15) {
         nir_def *replaced = libagx_lower_txf_robustness(
            b, texture_descriptor_ptr(b, tex),
            nir_imm_bool(b, has_nonzero_lod(tex)), whole_lod(b, tex),
            nir_imm_bool(b, min_lod != NULL), min_lod ?: nir_undef(b, 1, 16),
            nir_imm_bool(b, check_layer), layer, nir_channel(b, coord, 0));

         coord = nir_vector_insert_imm(b, coord, replaced, 0);
      } else if (!tex->is_sparse && !check_layer && !has_nonzero_lod(tex) &&
                 (agx_g15_minlod() & AGX_G15_MINLOD_TXF)) {
         /* Level 0 of a view with a minimum: what a coordinate past the edge
          * reads, which needs no check of its own. One select of a coordinate,
          * not one of each channel and two values a channel kept for it. 0xFFF0
          * is past the largest image and stays so with any offset. A
          * multisampled view has one level, so no minimum above it.
          */
         if (tex->op != nir_texop_txf_ms) {
            nir_def *x = nir_channel(b, coord, 0);
            nir_def *safe = nir_bcsel(b, nir_ieq_imm(b, min_lod, 0), x,
                                      nir_imm_intN_t(b, 0xFFF0, x->bit_size));
            coord = nir_vector_insert_imm(b, coord, safe, 0);
         }
      } else if (!tex->is_sparse) {
         nir_def *valid = libagx_txf_in_bounds_g15(
            b, texture_descriptor_ptr(b, tex),
            nir_imm_bool(b, has_nonzero_lod(tex)), whole_lod(b, tex),
            nir_imm_bool(b, min_lod != NULL), min_lod ?: nir_undef(b, 1, 16),
            nir_imm_bool(b, check_layer), layer);

         if (check_layer) {
            nir_def *safe = nir_bcsel(b, valid, layer,
                                      nir_imm_intN_t(b, 0, layer->bit_size));
            coord = nir_vector_insert_imm(b, coord, safe, lidx);
         }

         lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         if (lod_idx >= 0) {
            nir_def *safe =
               nir_bcsel(b, valid, lod, nir_imm_intN_t(b, 0, lod->bit_size));
            nir_src_rewrite(&tex->src[lod_idx].src, safe);
         }

         txf_valid = valid;
      }
   }

   /* The layer is always the last component of the NIR coordinate, split it off
    * because we'll need to swizzle.
    */
   nir_def *layer = NULL;

   if (layer_imm) {
      coord = nir_trim_vector(b, coord, coord->num_components - 1);
      tex->backend_flags |= AGX_TEXTURE_FLAG_LAYER_IMM;
   } else if (tex->is_array && tex->op != nir_texop_lod) {
      unsigned lidx = coord->num_components - 1;
      nir_def *unclamped_layer = nir_channel(b, coord, lidx);
      coord = nir_trim_vector(b, coord, lidx);

      /* Round layer to nearest even */
      if (!is_txf) {
         unclamped_layer = nir_fround_even(b, unclamped_layer);

         /* Explicitly round negative to avoid undefined behaviour when constant
          * folding. This is load bearing on x86 builds.
          */
         unclamped_layer =
            nir_f2u32(b, nir_fmax(b, unclamped_layer, nir_imm_float(b, 0.0f)));
      }

      /* For a cube array, the layer is zero-indexed component 3 of the
       * coordinate but the number of layers is component 2 of the txs result.
       */
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
         assert(lidx == 3 && "4 components");
         lidx = 2;
      }

      /* Clamp to max layer = (# of layers - 1) for out-of-bounds handling.
       * Layer must be 16-bits for the hardware, drop top bits after clamping.
       *
       * For txf, we drop out-of-bounds components rather than clamp, see the
       * above txf robustness workaround.
       */
      if (!(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP) && !is_txf &&
          !layer_zero) {
         nir_def *txs = nir_get_texture_size(b, tex);
         nir_def *nr_layers = nir_channel(b, txs, lidx);
         nir_def *max_layer = nir_iadd_imm(b, nr_layers, -1);
         layer = nir_umin(b, unclamped_layer, max_layer);
      } else {
         layer = unclamped_layer;
      }

      layer = nir_u2u16(b, layer);
   }

   /* Combine layer and multisample index into 32-bit so we don't need a vec5 or
    * vec6 16-bit coordinate tuple, which would be inconvenient in NIR for
    * little benefit (a minor optimization, I guess).
    */
   nir_def *sample_array = (ms_idx && layer)
                              ? nir_pack_32_2x16_split(b, ms_idx, layer)
                           : ms_idx ? nir_u2u32(b, ms_idx)
                           : layer  ? nir_u2u32(b, layer)
                                    : NULL;

   /* G15 takes a multisampled fetch's sample index at bit 12 of the layer
    * word, an array's layer in its low bits (smp.md, Dimensions and arrays):
    * Apple's read sequence for the multisampled dimensions (libLLVM_32023
    * sub_25092FC54) packs the index with code 9 at position 12 and the layer
    * with code 4 (umin(x, 0x7ff)) at position 0. agx_pack3.c puts the word in
    * cr2.
    */
   if (g15 && tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
      assert(ms_idx != NULL);
      sample_array =
         nir_ishl_imm(b, nir_iand_imm(b, nir_u2u32(b, ms_idx), 0xf), 12);

      if (layer) {
         sample_array = nir_ior(b, sample_array,
                                nir_umin_imm(b, nir_u2u32(b, layer), 0x7ff));
      }
   }

   /* Combine into the final 32-bit tuple */
   if (sample_array != NULL) {
      unsigned end = coord->num_components;
      coord = nir_pad_vector(b, coord, end + 1);
      coord = nir_vector_insert_imm(b, coord, sample_array, end);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_backend1, coord);

   /* Furthermore, if there is an offset vector, it must be packed */
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);

   /* G15 takes a texel offset that is not F42's immediate in the LOD word
    * (cr3), with x at bits 12:15, y at 28:31 and z at 0:3 (libLLVM_32023's
    * pack sequence for an offset in that word, sub_25092F24C: pack_smpir code
    * 5 at positions 12 and 28, and at 0 for 3D), around the layer (bits 0:10),
    * the face or sample index and the LOD (16:27). agx_optimizer turns a
    * constant into F42's immediate, G13's layout.
    */
   if (offset != NULL) {
      static const unsigned g15_shift[3] = {12, 28, 0};
      nir_def *packed = NULL;

      for (unsigned c = 0; c < offset->num_components; ++c) {
         nir_def *nibble = nir_iand_imm(b, nir_channel(b, offset, c), 0xF);
         nir_def *shifted = nir_ishl_imm(b, nibble, g15 ? g15_shift[c] : 4 * c);

         /* We pack with iadd instead of ior to let us fuse in the shift with an
          * iadd-lsl instruction.
          */
         if (packed != NULL)
            packed = nir_iadd(b, packed, shifted);
         else
            packed = shifted;
      }

      /* G15: an array's layer shares the word (umin(layer, 0x7ff) as
       * pack_smpir's mode 4 makes it). When the offset goes in the word (a
       * register, or with a compare), OR the layer in here too: the packer
       * then needs one pack_smpir for a LOD or bias, the offset and the layer
       * (C is a single register), and ORing the layer a second time where it
       * packs it itself changes nothing.
       */
      if (g15 && layer && tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
          (tex->is_shadow || !nir_def_is_const(offset))) {
         packed =
            nir_ior(b, packed, nir_umin_imm(b, nir_u2u32(b, layer), 0x7ff));
      }

      nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
   }

   /* A constant bias of 0 (a descriptor heap's embedded sampler) is folded away
    * and leaves a minimum LOD alone, which the instructions take packed only */
   if ((tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) {

      nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
      if (bias == NULL) {
         bias = nir_imm_floatN_t(b, 0.0, min_lod->bit_size);
         tex->op = nir_texop_txb;
      }

      nir_def *packed = nir_pack_32_2x16_split(b, bias, min_lod);
      nir_tex_instr_add_src(tex, nir_tex_src_lod_bias_min_agx, packed);
   }

   /* We reserve bound sampler #0, so we offset bound samplers by 1 and
    * otherwise map bound samplers as-is.
    */
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   if (!sampler)
      sampler = nir_imm_intN_t(b, tex->sampler_index, 16);

   if (!is_txf &&
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0) {

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
                            nir_iadd_imm(b, nir_u2u16(b, sampler), 1));
   }

   if (txf_valid) {
      nir_def *ptr = texture_descriptor_ptr(b, tex);
      b->cursor = nir_after_instr(&tex->instr);
      tex->backend_flags |= AGX_TEXTURE_FLAG_CHECKED;
      nir_def_rewrite_uses_after(
         &tex->def,
         nir_bcsel(b, txf_valid, &tex->def,
                   txf_out_of_bounds_g15(b, ptr, &tex->def, tex->dest_type)));
   }

   return true;
}

static bool
legalize_image_lod(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   nir_src *src;

#define CASE(op, idx)                                                          \
   case nir_intrinsic_##op:                                                    \
   case nir_intrinsic_bindless_##op:                                           \
      src = &intr->src[idx];                                                   \
      break;

   switch (intr->intrinsic) {
      CASE(image_load, 3)
      CASE(image_sparse_load, 3)
      CASE(image_store, 4)
      CASE(image_size, 1)
   default:
      return false;
   }

#undef CASE

   if (src->ssa->bit_size == 16)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(src, nir_i2i16(b, src->ssa));
   return true;
}

static nir_def *
txs_for_image(nir_builder *b, nir_intrinsic_instr *intr)
{
   bool query_samples = intr->intrinsic == nir_intrinsic_bindless_image_samples;
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   nir_def *lod = query_samples ? NULL : intr->src[1].ssa;
   nir_texop op = query_samples ? nir_texop_texture_samples : nir_texop_txs;

   nir_def *res =
      nir_build_tex(b, op, .texture_handle = intr->src[0].ssa, .lod = lod,
                    .dim = dim, .is_array = nir_intrinsic_image_array(intr),
                    .can_speculate = nir_instr_can_speculate(&intr->instr));

   /* Cube images are implemented as 2D arrays, so we need to divide here. */
   if (dim == GLSL_SAMPLER_DIM_CUBE && res->num_components > 2 &&
       !query_samples) {
      nir_def *divided = nir_udiv_imm(b, nir_channel(b, res, 2), 6);
      res = nir_vector_insert_imm(b, res, divided, 2);
   }

   return res;
}

static nir_def *
image_texel_address(nir_builder *b, nir_intrinsic_instr *intr,
                    bool return_index, bool g15)
{
   /* First, calculate the address of the PBE descriptor */
   nir_def *desc_address =
      nir_load_from_texture_handle_agx(b, intr->src[0].ssa);

   /* For atomics, we always infer the format. We only go down this path with
    * formatless intrinsics when lowering G13's multisampled image stores.
    */
   enum pipe_format format = nir_intrinsic_format(intr);
   assert(return_index || format != PIPE_FORMAT_NONE);

   nir_def *blocksize_B = nir_imm_int(b, util_format_get_blocksize(format));

   return libagx_texel_address(b, desc_address, intr->src[1].ssa,
                               nir_u2u32(b, intr->src[2].ssa), blocksize_B,
                               nir_imm_int(b, nir_intrinsic_image_dim(intr)),
                               nir_imm_bool(b, nir_intrinsic_image_array(intr)),
                               nir_imm_bool(b, return_index),
                               nir_imm_bool(b, g15));
}

static void
lower_buffer_image(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *coord_vector = intr->src[1].ssa;
   nir_def *coord = nir_channel(b, coord_vector, 0);

   /* If we're not bindless, assume we don't need an offset (GL driver) */
   if (intr->intrinsic == nir_intrinsic_bindless_image_load ||
       intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {

      nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      coord = libagx_buffer_texture_offset(b, desc, coord);
   } else if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      coord = libagx_buffer_image_offset(b, desc, coord);
   }

   /* Lower the buffer load/store to a 2D image load/store, matching the 2D
    * texture/PBE descriptor the driver supplies for buffer images.
    */
   nir_def *coord2d = coords_for_buffer_texture(b, coord);
   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord2d, 4));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
}

static void
lower_1d_image(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *coord = intr->src[1].ssa;
   bool is_array = nir_intrinsic_image_array(intr);
   nir_def *zero = nir_imm_intN_t(b, 0, coord->bit_size);

   if (is_array) {
      assert(coord->num_components >= 2);
      coord =
         nir_vec3(b, nir_channel(b, coord, 0), zero, nir_channel(b, coord, 1));
   } else {
      assert(coord->num_components >= 1);
      coord = nir_vec2(b, coord, zero);
   }

   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord, 4));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
}

/*
 * Just like for txf, we need special handling around layers (and LODs, but we
 * don't support mipmapped images yet) for robust image_loads. See
 * libagx_lower_txf_robustness for more info.
 */
static bool
lower_image_load_robustness(nir_builder *b, nir_intrinsic_instr *intr, bool g15)
{
   if (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS)
      return false;

   /* We only need to worry about array-like loads */
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (!nir_intrinsic_image_array(intr) && dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   /* Determine the coordinate component of the layer. Cubes and cube arrays
    * keep their array in their last non-array coordinate component, other
    * arrays are immediately after.
    */
   unsigned lidx = glsl_get_sampler_dim_coordinate_components(dim);
   if (dim == GLSL_SAMPLER_DIM_CUBE)
      lidx--;

   nir_def *coord = intr->src[1].ssa;
   nir_def *layer = nir_channel(b, coord, lidx);

   /* image_load is effectively the same as txf, reuse the txf lower */
   if (g15) {
      if (intr->intrinsic == nir_intrinsic_bindless_image_sparse_load)
         return false;

      nir_def *valid = libagx_txf_in_bounds_g15(
         b, nir_load_from_texture_handle_agx(b, intr->src[0].ssa),
         nir_imm_bool(b, false /* lower LOD */), nir_undef(b, 1, 32),
         nir_imm_bool(b, false /* lower min LOD */), nir_undef(b, 1, 16),
         nir_imm_bool(b, true /* lower layer */), layer);

      nir_def *safe =
         nir_bcsel(b, valid, layer, nir_imm_intN_t(b, 0, layer->bit_size));
      nir_src_rewrite(&intr->src[1],
                      nir_vector_insert_imm(b, coord, safe, lidx));

      nir_def *ptr = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      b->cursor = nir_after_instr(&intr->instr);
      nir_def_rewrite_uses_after(
         &intr->def,
         nir_bcsel(b, valid, &intr->def,
                   txf_out_of_bounds_g15(b, ptr, &intr->def,
                                         nir_intrinsic_dest_type(intr))));
      b->cursor = nir_before_instr(&intr->instr);
      return true;
   }

   nir_def *replaced = libagx_lower_txf_robustness(
      b, nir_load_from_texture_handle_agx(b, intr->src[0].ssa),
      nir_imm_bool(b, false /* lower LOD */), nir_undef(b, 1, 32),
      nir_imm_bool(b, false /* lower min LOD */), nir_undef(b, 1, 16),
      nir_imm_bool(b, true /* lower layer */), layer, nir_channel(b, coord, 0));

   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, replaced, 0));
   return true;
}

/*
 * G15 drops a store past the last layer of an image in tiles, but reads 15 bits
 * of the layer at most. A linear image's descriptor has its stride where
 * another has its layers, and the hardware takes any layer and stores into
 * other memory. So a store to a layer that is not there gets an x that no image
 * has. A multisampled store goes by the sample's address, which its own
 * lowering makes of these coordinates.
 */
static void
lower_image_store_robustness_g15(nir_builder *b, nir_intrinsic_instr *intr)
{
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool cube = dim == GLSL_SAMPLER_DIM_CUBE;

   if ((nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS) ||
       !(nir_intrinsic_image_array(intr) || cube) || dim == GLSL_SAMPLER_DIM_MS)
      return;

   /* A cube's faces are in its last coordinate, with an array's layers */
   nir_def *coord = intr->src[1].ssa;
   unsigned lidx = glsl_get_sampler_dim_coordinate_components(dim) - cube;
   nir_scalar layer = nir_scalar_resolved(coord, lidx);

   /* Every image has a layer 0 */
   if (nir_scalar_is_const(layer) && nir_scalar_as_uint(layer) == 0)
      return;

   /* A cube is never linear. A store's handle names the PBE, not the texture. */
   nir_def *valid =
      cube ? nir_ult_imm(b, nir_channel(b, coord, lidx), 2048)
           : libagx_store_to_layer_g15(
                b, nir_load_from_texture_handle_agx(b, intr->src[0].ssa),
                nir_channel(b, coord, lidx));

   nir_def *x = nir_bcsel(b, valid, nir_channel(b, coord, 0),
                          nir_imm_intN_t(b, -1, coord->bit_size));
   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, x, 0));
}

static bool
lower_images(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool *g15 = data;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store: {
      if (*g15 && intr->intrinsic == nir_intrinsic_bindless_image_load &&
          nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS &&
          !(nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS)) {
         nir_src_rewrite(
            &intr->src[1],
            check_sample_g15(
               b, intr->src[1].ssa, whole_index(b, intr->src[2].ssa),
               nir_load_from_texture_handle_agx(b, intr->src[0].ssa)));
      }

      /* Legalize MSAA index */
      nir_src_rewrite(&intr->src[2], nir_u2u16(b, intr->src[2].ssa));

      if (intr->intrinsic == nir_intrinsic_image_load ||
          intr->intrinsic == nir_intrinsic_bindless_image_load ||
          intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {
         lower_image_load_robustness(b, intr, *g15);
      } else if (*g15 &&
                 intr->intrinsic == nir_intrinsic_bindless_image_store) {
         lower_image_store_robustness_g15(b, intr);
      }

      if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_1D) {
         lower_1d_image(b, intr);
      } else if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF) {
         lower_buffer_image(b, intr);
      }

      return true;
   }

   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
      nir_def_replace(&intr->def, txs_for_image(b, intr));
      return true;

   case nir_intrinsic_bindless_image_texel_address:
      nir_def_replace(&intr->def, image_texel_address(b, intr, false, *g15));
      return true;

   case nir_intrinsic_is_sparse_texels_resident:
      /* Residency information is in bit 0, so we need to mask. Unclear what's
       * in the upper bits. For now, let's match the blob.
       */
      nir_def_replace(
         &intr->def,
         nir_ieq_imm(b, nir_iand_imm(b, intr->src[0].ssa, 1), AGX_RESIDENT));
      return true;

   case nir_intrinsic_sparse_residency_code_and:
      /* ior because residency codes are inverted from NIR */
      nir_def_replace(&intr->def,
                      nir_ior(b, intr->src[0].ssa, intr->src[1].ssa));
      return true;

   case nir_intrinsic_image_size:
   case nir_intrinsic_image_texel_address:
      UNREACHABLE("should've been lowered");

   default:
      return false;
   }
}

/*
 * Map out-of-bounds storage texel buffer accesses and multisampled image stores
 * to -1 indices, which will become an out-of-bounds hardware access. This gives
 * cheap robustness2.
 */
static bool
lower_robustness(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   /* An image is a deref, or an offset in a descriptor heap */
   bool heap;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
      heap = false;
      break;
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_store:
      heap = true;
      break;
   default:
      return false;
   }

   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);
   unsigned size_components = nir_image_intrinsic_coord_components(intr);

   nir_def *deref = intr->src[0].ssa;
   nir_def *coord = intr->src[1].ssa;

   if (dim != GLSL_SAMPLER_DIM_BUF &&
       !(dim == GLSL_SAMPLER_DIM_MS &&
         (intr->intrinsic == nir_intrinsic_image_deref_store ||
          intr->intrinsic == nir_intrinsic_image_heap_store)))
      return false;

   /* Bounds check the coordinate */
   nir_def *size =
      nir_image_deref_size(b, size_components, 32, deref, nir_imm_int(b, 0),
                           .image_dim = dim, .image_array = array);
   if (heap)
      nir_def_as_intrinsic(size)->intrinsic = nir_intrinsic_image_heap_size;

   nir_def *oob = nir_bany(b, nir_uge(b, coord, size));

   /* Bounds check the sample */
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_image_deref_samples(b, 32, deref, .image_dim = dim,
                                                 .image_array = array);
      if (heap) {
         nir_def_as_intrinsic(samples)->intrinsic =
            nir_intrinsic_image_heap_samples;
      }

      oob = nir_ior(b, oob, nir_uge(b, intr->src[2].ssa, samples));
   }

   /* Replace the last coordinate component with a large coordinate for
    * out-of-bounds. We pick 0xFFF0 as it fits in 16-bit, and it is not signed
    * as 32-bit so we won't get in-bounds coordinates for arrays due to two's
    * complement wraparound. Additionally it still meets this requirement after
    * adding 0xF, the maximum tail offset.
    *
    * This ensures the resulting hardware coordinate is definitely
    * out-of-bounds, giving hardware-level robustness2 behaviour.
    */
   unsigned c = size_components - 1;

   /* A buffer's texel index becomes a row of a 2D image, and an index of 0xFFF0
    * a row within a tall view's rows or close to a short one's (G15 reads
    * memory there, not zero): use the row the sampled path's index of -1 gets.
    */
   unsigned oob_coord = dim == GLSL_SAMPLER_DIM_BUF ? 0xFFFFFF00 : 0xFFF0;
   nir_def *r =
      nir_bcsel(b, oob, nir_imm_int(b, oob_coord), nir_channel(b, coord, c));

   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, r, c));
   return true;
}

/* An implicit-LOD read with its gradients given: a bias scales them */
static void
tex_with_gradients(nir_builder *b, nir_tex_instr *tex, nir_def *dx, nir_def *dy)
{
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
   if (bias) {
      nir_def *scale = nir_fexp2(b, nir_f2fN(b, bias, dx->bit_size));
      dx = nir_fmul(b, dx, scale);
      dy = nir_fmul(b, dy, scale);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
   tex->op = nir_texop_txd;
}

static bool
cf_holds_block(const nir_cf_node *cf, const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n == cf)
         return true;
   }

   return false;
}

/* Whether def's value is there before cf, for every lane that gets to cf: not
 * computed inside, but for what Direct3D takes as from outside anyway (an
 * input, a constant) and a vector of such. lift: and move that before cf. */
static bool
def_outside_cf(nir_def *def, nir_cf_node *cf, bool lift)
{
   nir_instr *instr = nir_def_instr(def);

   if (!cf_holds_block(cf, instr->block))
      return true;

   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      break;

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      if (alu->op != nir_op_mov && !nir_op_is_vec(alu->op))
         return false;

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!def_outside_cf(alu->src[i].src.ssa, cf, lift))
            return false;
      }
      break;
   }

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);

      if (!nir_deref_mode_is(deref, nir_var_shader_in))
         return false;

      if (deref->deref_type != nir_deref_type_var &&
          !def_outside_cf(deref->parent.ssa, cf, lift))
         return false;

      if (deref->deref_type == nir_deref_type_array &&
          !def_outside_cf(deref->arr.index.ssa, cf, lift))
         return false;
      break;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (intr->intrinsic == nir_intrinsic_load_frag_coord)
         break;

      if (intr->intrinsic != nir_intrinsic_load_deref ||
          !def_outside_cf(intr->src[0].ssa, cf, lift))
         return false;
      break;
   }

   default:
      return false;
   }

   if (lift)
      nir_instr_move(nir_before_cf_node(cf), instr);

   return true;
}

/*
 * G15 takes an implicit LOD from the coordinate registers of the quad's four
 * lanes, whatever lanes run, and a lane a branch disabled has not written its
 * own there: each sample in a branch that divides the quad read the last level.
 * Direct3D defines that LOD for a coordinate from outside the branch
 * (D3D11.3 16.8.2), so such a sample gets its gradients from above the branch.
 * A coordinate computed in the branch is as undefined as on any GPU and keeps
 * its implicit LOD. Before nir_opt_sink, which takes coordinates into branches.
 * A cube's becomes an explicit LOD later (lower_txd_cube_map): the right level,
 * without anisotropy.
 * A LOD query is made of derivatives (lower_tex_lod_g15), which
 * agx_nir_hoist_lane_reads moves.
 */
static bool
branch_lod_to_txd(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
      return false;

   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   nir_def *proj = nir_get_tex_src(tex, nir_tex_src_projector);
   if (!coord)
      return false;

   nir_cf_node *top = NULL;

   /* The outermost the coordinate is outside of */
   for (nir_cf_node *n = tex->instr.block->cf_node.parent;
        n->type != nir_cf_node_function; n = n->parent) {
      bool divides =
         n->type == nir_cf_node_loop
            ? nir_loop_is_divergent(nir_cf_node_as_loop(n))
            : nir_src_is_divergent(&nir_cf_node_as_if(n)->condition);

      if (!def_outside_cf(coord, n, false) ||
          (proj && !def_outside_cf(proj, n, false)))
         break;

      if (divides)
         top = n;
   }

   if (!top)
      return false;

   def_outside_cf(coord, top, true);

   b->cursor = nir_before_cf_node(top);
   nir_def *p =
      nir_trim_vector(b, coord, tex->coord_components - tex->is_array);

   /* The gradients are the projected coordinate's; lower_txp, which comes
    * later, divides the coordinate */
   if (proj) {
      def_outside_cf(proj, top, true);
      p = nir_fmul(b, p, nir_frcp(b, proj));
   }

   nir_def *dx = nir_ddx(b, p), *dy = nir_ddy(b, p);

   tex_with_gradients(b, tex, dx, dy);
   return true;
}

bool
agx_nir_lower_branch_lod_g15(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_divergence_analysis(s);
   return nir_shader_tex_pass(s, branch_lod_to_txd, nir_metadata_control_flow,
                              NULL);
}

/*
 * A compute shader with derivative groups samples with an implicit LOD from
 * its quads' gradients, which lower_derivatives_g15 takes across the lanes:
 * whether the texture unit derives a LOD outside fragment shaders is not
 * known. A bias scales the gradients, as cube_min_lod_to_txd's.
 */
static bool
compute_implicit_lod_to_txd(nir_builder *b, nir_tex_instr *tex,
                            UNUSED void *data)
{
   if (!mesa_shader_stage_is_compute(b->shader->info.stage) ||
       b->shader->info.derivative_group == DERIVATIVE_GROUP_NONE ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *p = nir_trim_vector(b, nir_get_tex_src(tex, nir_tex_src_coord),
                                tex->coord_components - tex->is_array);
   nir_def *dx = nir_ddx(b, p), *dy = nir_ddy(b, p);

   tex_with_gradients(b, tex, dx, dy);
   return true;
}

/*
 * Early texture lowering passes, called by the driver before lowering
 * descriptor bindings. That means these passes operate on texture derefs. The
 * purpose is to make descriptor crawls explicit in the NIR, so that the driver
 * can accurately lower descriptors after this pass but before calling
 * the full agx_nir_lower_texture.
 */
bool
agx_nir_lower_texture_early(nir_shader *s, bool support_lod_bias)
{
   bool progress = false;

   NIR_PASS(progress, s, nir_shader_intrinsics_pass, lower_robustness,
            nir_metadata_control_flow, NULL);

   /* The gradients are the projected coordinates' */
   if (mesa_shader_stage_is_compute(s->info.stage) &&
       s->info.derivative_group != DERIVATIVE_GROUP_NONE)
      NIR_PASS(progress, s, nir_lower_tex,
               &(nir_lower_tex_options){.lower_txp = ~0});

   NIR_PASS(progress, s, nir_shader_tex_pass, compute_implicit_lod_to_txd,
            nir_metadata_control_flow, NULL);

   nir_lower_tex_options lower_tex_options = {
      .lower_txp = ~0,
      .lower_invalid_implicit_lod = true,
      .lower_tg4_offsets = true,
      .lower_index_to_offset = true,
      .lower_sampler_lod_bias = support_lod_bias,

      /* Unclear if/how mipmapped 1D textures work in the hardware. */
      .lower_1d = true,

      /* XXX: Metal seems to handle just like 3D txd, so why doesn't it work?
       * TODO: Stop using this lowering
       */
      .lower_txd_cube_map = true,
   };

   NIR_PASS(progress, s, nir_lower_tex, &lower_tex_options);
   return progress;
}

/*
 * Select the face of a cube direction and project the direction onto it, per
 * the GL rules (GL 4.6 table 8.19): returns the face-local (s, t) in [0, 1] and
 * the face index in *face. On a tie the major axis is z, then y, then x.
 */
static nir_def *
cube_face_coord(nir_builder *b, nir_def *dir, nir_def **face)
{
   nir_def *x = nir_channel(b, dir, 0);
   nir_def *y = nir_channel(b, dir, 1);
   nir_def *z = nir_channel(b, dir, 2);
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);

   nir_def *is_z = nir_fge(b, az, nir_fmax(b, ax, ay));
   nir_def *is_y = nir_iand(b, nir_inot(b, is_z), nir_fge(b, ay, ax));

   nir_def *ma = nir_bcsel(b, is_z, z, nir_bcsel(b, is_y, y, x));
   nir_def *neg = nir_flt(b, ma, nir_imm_float(b, 0.0));

   /* +x (-z, -y), -x (z, -y), +y (x, z), -y (x, -z), +z (x, -y), -z (-x, -y) */
   nir_def *sc = nir_bcsel(b, nir_ior(b, is_z, is_y), x, nir_fneg(b, z));
   sc = nir_bcsel(b, nir_iand(b, neg, nir_inot(b, is_y)), nir_fneg(b, sc), sc);

   nir_def *tc_y = nir_bcsel(b, neg, nir_fneg(b, z), z);
   nir_def *tc = nir_bcsel(b, is_y, tc_y, nir_fneg(b, y));

   nir_def *half_rcp = nir_fmul_imm(b, nir_frcp(b, nir_fabs(b, ma)), 0.5);
   nir_def *s = nir_ffma(b, sc, half_rcp, nir_imm_float(b, 0.5));
   nir_def *t = nir_ffma(b, tc, half_rcp, nir_imm_float(b, 0.5));

   nir_def *axis =
      nir_bcsel(b, is_z, nir_imm_int(b, 4),
                nir_bcsel(b, is_y, nir_imm_int(b, 2), nir_imm_int(b, 0)));
   *face = nir_iadd(b, axis, nir_b2i32(b, neg));
   return nir_vec2(b, s, t);
}

static bool
lower_cube_g15(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   /* txd is a txl here (lower_txd_cube_map); LOD and size queries keep the
    * cube */
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txl && tex->op != nir_texop_tg4)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = nir_f2fN(b, nir_steal_tex_src(tex, nir_tex_src_coord), 32);
   nir_def *face;
   nir_def *st = cube_face_coord(b, coord, &face);

   nir_def *cube = nir_imm_int(b, 0);
   if (tex->is_array) {
      cube = nir_fround_even(b, nir_channel(b, coord, 3));
      cube = nir_f2u32(b, nir_fmax_imm(b, cube, 0.0));
   }

   /* The LOD word: the cube at bits 0:10, the face at 12 */
   nir_def *word =
      nir_ior(b, nir_umin_imm(b, cube, 0x7ff), nir_ishl_imm(b, face, 12));

   tex->is_array = true;
   tex->coord_components = 4;
   tex->backend_flags |= AGX_TEXTURE_FLAG_NO_CLAMP;
   nir_tex_instr_add_src(
      tex, nir_tex_src_coord,
      nir_vec4(b, nir_channel(b, st, 0), nir_channel(b, st, 1),
               nir_imm_float(b, 0), nir_u2f32(b, word)));
   return true;
}

/*
 * G15 samples every cube in the hardware's cube array mode, whose descriptor
 * agx_pack_texture_g15 packs (the depth counts cubes): the face-local (s, t)
 * in cr0 and cr1 and the LOD word in cr3 with the cube at bits 0:10 and the
 * face at 12, as libLLVM 32023's cube array read sequence packs them
 * (sub_25092FC54: code 4 at 0, code 10 at 12); a cube is cube 0. The
 * direction is projected onto its face here with compares and selects.
 * Apple's compiler has an instruction for it (cem_calc, 12 B: one word for
 * each of three results, the face beside the first; 513 words in D3DMetal's
 * Cyberpunk 2077 programs), which is not emitted: what each result means is
 * unproved on the hardware. The hardware filters across the faces (seamless).
 */
/*
 * G15 has no known minimum-LOD form for a cube read: a fragment shader's
 * implicit-LOD cube sample with a minimum LOD (the shader's, or the view's
 * from Honeykrisp's lower_min_lod, at 16 bits) becomes a sample with its
 * direction's derivatives, scaled by 2^bias, which lower_txd_cube_map turns
 * into an explicit LOD clamped to the minimum (dEQP-VK textureclamp cubes and
 * image_view_min_lod cubes). That clamp is an fmax of its 32-bit LOD and the
 * minimum, so the minimum goes to 32 bits here.
 */
static bool
cube_min_lod_to_txd(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   int mi = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb) || mi < 0 ||
       !nir_shader_supports_implicit_lod(b->shader))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_src_rewrite(&tex->src[mi].src, nir_f2f32(b, tex->src[mi].src.ssa));

   nir_def *dir =
      nir_trim_vector(b, nir_get_tex_src(tex, nir_tex_src_coord), 3);
   nir_def *dx = nir_ddx(b, dir), *dy = nir_ddy(b, dir);

   tex_with_gradients(b, tex, dx, dy);
   return true;
}

/*
 * G15 has no image load (libLLVM 32023 knows none): a bindless image load
 * becomes a fetch of its texture descriptor with the txf sampler, the
 * coordinates as agx_nir_lower_texture leaves them (a 1D or buffer image as
 * 2D, a cube as a 2D array).
 */
static void
image_load_to_txf_g15(nir_builder *b, nir_intrinsic_instr *intr,
                      nir_def *sampler)
{
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);

   if (dim == GLSL_SAMPLER_DIM_CUBE) {
      dim = GLSL_SAMPLER_DIM_2D;
      array = true;
   } else if (dim == GLSL_SAMPLER_DIM_RECT) {
      dim = GLSL_SAMPLER_DIM_2D;
   }

   assert(dim == GLSL_SAMPLER_DIM_2D || dim == GLSL_SAMPLER_DIM_3D);
   unsigned n = glsl_get_sampler_dim_coordinate_components(dim) + array;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
   tex->op = nir_texop_txf;
   tex->sampler_dim = dim;
   tex->is_array = array;
   tex->coord_components = n;
   tex->dest_type = nir_intrinsic_dest_type(intr);
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                     nir_trim_vector(b, intr->src[1].ssa, n));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, intr->src[3].ssa);
   tex->src[2] =
      nir_tex_src_for_ssa(nir_tex_src_texture_handle, intr->src[0].ssa);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler);

   nir_def_init(&tex->instr, &tex->def, 4, intr->def.bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   nir_def_replace(&intr->def,
                   nir_trim_vector(b, &tex->def, intr->def.num_components));
}

/*
 * G15 reads an image with the txf sampler: in the LOD's place for a
 * multisampled image, in the sample index's for a load that must stay in order
 * with the image's writes (sparse, or one that may not be reordered), where
 * agx_emit_image_load reads it; another load becomes a txf.
 */
void
agx_nir_lower_image_load_g15(nir_builder *b, nir_intrinsic_instr *intr,
                             nir_def *sampler)
{
   if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS)
      nir_src_rewrite(&intr->src[3], sampler);
   else if (intr->intrinsic == nir_intrinsic_bindless_image_sparse_load ||
            !(nir_intrinsic_access(intr) & ACCESS_CAN_REORDER))
      nir_src_rewrite(&intr->src[2], sampler);
   else
      image_load_to_txf_g15(b, intr, sampler);
}

bool
agx_nir_lower_cube_g15(nir_shader *s)
{
   bool progress = false;

   if (nir_shader_tex_pass(s, cube_min_lod_to_txd, nir_metadata_control_flow,
                           NULL)) {
      nir_lower_tex_options options = {.lower_txd_cube_map = true};
      NIR_PASS(_, s, nir_lower_tex, &options);
      progress = true;
   }

   progress |=
      nir_shader_tex_pass(s, lower_cube_g15, nir_metadata_control_flow, NULL);
   return progress;
}

/* g15: image atomics crawl G15's PBE (libagx_texel_address), and size, level
 * and sample queries read G15's texture descriptor
 */
static bool
lower_texture(nir_shader *s, bool g15)
{
   bool progress = false;

   nir_tex_src_type_constraints tex_constraints = {
      [nir_tex_src_lod] = {true, 16},
      [nir_tex_src_bias] = {true, 16},
      [nir_tex_src_ms_index] = {true, 16},
      [nir_tex_src_min_lod] = {true, 16},
      [nir_tex_src_texture_offset] = {true, 16},
      [nir_tex_src_sampler_offset] = {true, 16},
   };

   /* Insert fences before lowering image atomics, since image atomics need
    * different fencing than other image operations.
    */
   NIR_PASS(progress, s, nir_shader_intrinsics_pass, fence_image,
            nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_lower_image_atomics_to_global, NULL, NULL);

   NIR_PASS(progress, s, nir_shader_intrinsics_pass, legalize_image_lod,
            nir_metadata_control_flow, NULL);
   NIR_PASS(progress, s, nir_shader_intrinsics_pass, lower_images,
            nir_metadata_control_flow, &g15);
   NIR_PASS(progress, s, nir_legalize_16bit_sampler_srcs, tex_constraints);

   /* Fold constants after nir_legalize_16bit_sampler_srcs so we can detect 0 in
    * lower_regular_texture. This is required for correctness.
    */
   NIR_PASS(progress, s, nir_opt_constant_folding);

   /* Lower texture sources after legalizing types (as the lowering depends on
    * 16-bit multisample indices) but before lowering queries (as the lowering
    * generates txs for array textures).
    */
   NIR_PASS(progress, s, nir_shader_tex_pass, lower_regular_texture,
            nir_metadata_none, &g15);
   NIR_PASS(progress, s, nir_shader_tex_pass, lower_tex_crawl,
            nir_metadata_control_flow, &g15);

   return progress;
}

bool
agx_nir_lower_texture_gen(nir_shader *s, bool g15)
{
   return lower_texture(s, g15);
}

bool
agx_nir_lower_texture(nir_shader *s)
{
   return lower_texture(s, false);
}

static bool
lower_multisampled_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool *g15 = data;
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_bindless_image_store)
      return false;

   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_MS)
      return false;

   nir_def *coord;
   if (*g15) {
      coord = libagx_ms_store_coord_g15(
         b, nir_load_from_texture_handle_agx(b, intr->src[0].ssa),
         intr->src[1].ssa, nir_u2u32(b, intr->src[2].ssa),
         nir_imm_bool(b, nir_intrinsic_image_array(intr)));
   } else {
      nir_def *index_px =
         nir_u2u32(b, image_texel_address(b, intr, true, false));
      coord = nir_pad_vector(b, coords_for_buffer_texture(b, index_px), 4);
   }

   nir_src_rewrite(&intr->src[1], coord);
   nir_src_rewrite(&intr->src[2], nir_imm_int(b, 0));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);

   /* G15: an array in tiles, which drops a store past its layers itself */
   nir_intrinsic_set_image_array(intr, *g15);
   nir_intrinsic_set_access(
      intr, nir_intrinsic_access(intr) | (*g15 ? ACCESS_IN_BOUNDS : 0));
   return true;
}

bool
agx_nir_lower_multisampled_image_store(nir_shader *s, bool g15)
{
   return nir_shader_intrinsics_pass(s, lower_multisampled_store,
                                     nir_metadata_control_flow, &g15);
}

/*
 * Given a non-bindless instruction, return whether agx_nir_lower_texture will
 * lower it to something involving a descriptor crawl. This requires the driver
 * to lower the instruction to bindless before calling agx_nir_lower_texture.
 * The implementation just enumerates the cases handled in this file.
 */
bool
agx_nir_needs_texture_crawl(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      /* Queries, atomics always become a crawl */
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_samples:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_atomic:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_atomic_swap:
      case nir_intrinsic_image_deref_atomic_swap:
         return true;

      /* Multisampled stores need a crawl, others do not */
      case nir_intrinsic_image_store:
      case nir_intrinsic_image_deref_store:
         return nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS;

      /* Array loads need a crawl, other load do not */
      case nir_intrinsic_image_load:
         return nir_intrinsic_image_array(intr) ||
                nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE;

      default:
         return false;
      }
   } else if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);

      /* Array textures get clamped to their size via txs */
      if (tex->is_array && !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP))
         return true;

      switch (tex->op) {
      /* Queries always become a crawl */
      case nir_texop_txs:
      case nir_texop_texture_samples:
      case nir_texop_query_levels:
         return true;

      /* Buffer textures need their format read and txf needs its LOD/layer
       * clamped.  Buffer textures are only read through txf.
       */
      case nir_texop_txf:
      case nir_texop_txf_ms:
         return has_nonzero_lod(tex) || tex->is_array ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;

      default:
         return false;
      }
   }

   return false;
}
