/*
 * SPDX-License-Identifier: MIT
 */

/*
 * VK_EXT_descriptor_heap's accesses on G15 (hk_descriptor_heap.h). The shared
 * pass (vk_nir_lower_descriptor_heaps) leaves byte offsets into the heaps and
 * numbered embedded samplers; this one turns them into the table entries G15's
 * texture instructions take and into loads of the heaps' memory. It runs where
 * hk_nir_lower_descriptors lowers sets, which then has the system values and
 * the push data left to do.
 */

#include "asahi/compiler/agx_debug.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/compiler/agx_nir_texture.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_heap.h"
#include "hk_shader.h"
#include "nir_builder.h"

struct heap_ctx {
   const struct vk_sampler_state *samplers;
   uint32_t sampler_count;
   bool d3d_nearest_mip;
};

static nir_def *
texture_handle(nir_builder *b, nir_def *offset_B, unsigned entry)
{
   return nir_bindless_image_agx(b, agx_nir_table_entry_g15(b, offset_B, entry),
                                 .desc_set = HK_HEAP_RESOURCE);
}

static nir_def *
sampler_handle(nir_builder *b, unsigned set, nir_def *entry)
{
   return nir_bindless_sampler_agx(b, nir_imul_imm(b, entry, HK_HEAP_ENTRY_B),
                                   entry, .desc_set = set);
}

nir_def *
hk_heap_txf_sampler(nir_builder *b)
{
   const unsigned entry =
      hk_root_descriptor_offset(txf_sampler) / HK_HEAP_ENTRY_B;

   return sampler_handle(b, HK_HEAP_ROOT, nir_imm_int(b, entry));
}

static nir_def *
load_heap(nir_builder *b, unsigned set, unsigned num_components,
          unsigned bit_size, nir_def *offset_B, unsigned add_B,
          unsigned align_mul, unsigned align_offset)
{
   nir_def *addr = nir_iadd(b, nir_load_descriptor_set_agx(b, set),
                            nir_u2u64(b, nir_iadd_imm(b, offset_B, add_B)));

   return nir_load_global_constant(
      b, num_components, bit_size, addr, .align_mul = align_mul,
      .align_offset = align_offset, .access = ACCESS_CAN_SPECULATE);
}

/* The LOD words of a sampler: 0 the bias, 1 Direct3D's level step */
static nir_def *
sampler_lod_word(nir_builder *b, const struct vk_sampler_state *embedded,
                 nir_def *sampler_B, unsigned word)
{
   if (embedded) {
      bool nearest = embedded->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST;

      return nir_imm_float16(b, word == 0 ? embedded->mip_lod_bias
                                : nearest ? 1.0f / 64.0f
                                          : 0.0f);
   }

   static_assert(
      offsetof(struct hk_heap_sampler_descriptor, level_step_fp16) ==
         offsetof(struct hk_heap_sampler_descriptor, lod_bias_fp16) + 2,
      "one load");

   return nir_channel(
      b,
      load_heap(b, HK_HEAP_SAMPLER, 2, 16, sampler_B,
                offsetof(struct hk_heap_sampler_descriptor, lod_bias_fp16), 4,
                0),
      word);
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, const struct heap_ctx *ctx)
{
   nir_def *texture_B = nir_steal_tex_src(tex, nir_tex_src_texture_heap_offset);
   if (!texture_B)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *sampler_B = nir_steal_tex_src(tex, nir_tex_src_sampler_heap_offset);
   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const unsigned plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;

   /* The attachment's offset is in the heap offset already */
   if (tex->input_attachment_index)
      nir_steal_tex_src(tex, nir_tex_src_texture_offset);

   if (plane) {
      texture_B = nir_iadd_imm(b, texture_B,
                               plane * sizeof(struct hk_heap_image_descriptor));
   }

   const struct vk_sampler_state *embedded = NULL;
   if (tex->embedded_sampler) {
      assert(tex->sampler_index < ctx->sampler_count);
      embedded = &ctx->samplers[tex->sampler_index];
   }

   if (tex->op == nir_texop_lod_bias) {
      nir_def_replace(&tex->def, sampler_lod_word(b, embedded, sampler_B, 0));
      return true;
   }

   if (tex->op == nir_texop_image_min_lod_agx) {
      static_assert(
         offsetof(struct hk_heap_image_descriptor, min_lod_uint16) ==
            offsetof(struct hk_heap_image_descriptor, min_lod_fp16) + 2,
         "one load");

      nir_def *words = load_heap(
         b, HK_HEAP_RESOURCE, 2, 16, texture_B,
         offsetof(struct hk_heap_image_descriptor, min_lod_fp16), 4, 0);

      nir_def_replace(
         &tex->def,
         nir_channel(b, words, tex->dest_type == nir_type_float16 ? 0 : 1));
      return true;
   }

   /* Direct3D's level at an explicit LOD of x.5 (hk_nir_lower_descriptors) */
   if (ctx->d3d_nearest_mip && tex->op == nir_texop_txl &&
       (sampler_B || embedded)) {
      int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod = tex->src[li].src.ssa;
      nir_def *step = sampler_lod_word(b, embedded, sampler_B, 1);

      nir_src_rewrite(&tex->src[li].src,
                      nir_fadd(b, lod, nir_f2fN(b, step, lod->bit_size)));
   }

   /* A fetch of level 0 under the view's minimum LOD, or a gather, reads the
    * fetch entry (hk_nir_lower_descriptors) */
   bool fetch_entry = false;
   if ((agx_g15_minlod() & AGX_G15_MINLOD_ENTRY) &&
       (tex->op == nir_texop_txf || tex->op == nir_texop_tg4) &&
       !tex->is_sparse && plane == 0 &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) {
      int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);

      fetch_entry = tex->op == nir_texop_tg4 || li < 0 ||
                    (nir_src_is_const(tex->src[li].src) &&
                     nir_src_as_uint(tex->src[li].src) == 0);
      if (fetch_entry)
         nir_steal_tex_src(tex, nir_tex_src_min_lod);
   }

   if (tex->op == nir_texop_tg4 && !fetch_entry) {
      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);

      if (min_lod) {
         hk_nir_gather_min_lod(b, tex, min_lod);
         b->cursor = nir_before_instr(&tex->instr);
      }
   }

   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle,
                         texture_handle(b, texture_B, fetch_entry ? 1 : 0));

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return true;

   nir_def *sampler;
   if (embedded) {
      nir_def *entry = nir_imm_int(b, 2 * tex->sampler_index);

      if (embedded->has_ycbcr_conversion) {
         entry = nir_iadd_imm(b, entry, plane > 0);
      } else if (tex->op != nir_texop_lod &&
                 hk_embedded_sampler_has_srgb(embedded)) {
         /* The texture's sRGB, bit 108 */
         nir_def *word =
            load_heap(b, HK_HEAP_RESOURCE, 1, 32, texture_B, 12, 4, 0);
         entry = nir_iadd(b, entry, nir_ubitfield_extract_imm(b, word, 12, 1));
      }

      /* No heap's: the backend must not see it as one */
      tex->embedded_sampler = false;
      tex->sampler_index = 0;
      sampler =
         sampler_handle(b, HK_HEAP_EMBEDDED, nir_iand_imm(b, entry, 0xffff));
   } else if (sampler_B) {
      /* Below 65536, which the mask tells the backend */
      static_assert(HK_MAX_SAMPLER_HEAP_SIZE / HK_HEAP_ENTRY_B <= 0x10000,
                    "16 bits");
      nir_def *entry = agx_nir_table_entry_g15(b, sampler_B, 0);
      sampler =
         sampler_handle(b, HK_HEAP_SAMPLER, nir_iand_imm(b, entry, 0xffff));
   } else {
      sampler = hk_heap_txf_sampler(b);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, sampler);
   return true;
}

static bool
lower_intrin(nir_builder *b, nir_intrinsic_instr *intr)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_samples:
      nir_rewrite_image_intrinsic(intr, texture_handle(b, intr->src[0].ssa, 0),
                                  nir_image_intrinsic_type_bindless);
      return true;

   /* The PBE, the second entry */
   case nir_intrinsic_image_heap_store:
   case nir_intrinsic_image_heap_atomic:
   case nir_intrinsic_image_heap_atomic_swap:
      nir_rewrite_image_intrinsic(intr, texture_handle(b, intr->src[0].ssa, 1),
                                  nir_image_intrinsic_type_bindless);
      return true;

   case nir_intrinsic_load_heap_descriptor: {
      nir_def *desc;

      if (nir_intrinsic_resource_type(intr) ==
          nir_resource_type_acceleration_structure) {
         desc = load_heap(b, HK_HEAP_RESOURCE, intr->def.num_components,
                          intr->def.bit_size, intr->src[0].ssa, 0, 8, 0);
      } else {
         assert(intr->def.num_components == 4 && intr->def.bit_size == 32);
         desc = load_heap(b, HK_HEAP_RESOURCE, 4, 32, intr->src[0].ssa, 0,
                          sizeof(struct hk_buffer_address), 0);

         /* The offset's word is zero (try_lower_load_vulkan_descriptor) */
         desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
      }

      nir_def_replace(&intr->def, desc);
      return true;
   }

   case nir_intrinsic_load_resource_heap_data:
      nir_def_replace(&intr->def,
                      load_heap(b, HK_HEAP_RESOURCE, intr->def.num_components,
                                intr->def.bit_size, intr->src[0].ssa, 0,
                                nir_intrinsic_align_mul(intr),
                                nir_intrinsic_align_offset(intr)));
      return true;

   default:
      return false;
   }
}

static bool
lower_heap_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type == nir_instr_type_tex)
      return lower_tex(b, nir_instr_as_tex(instr), data);

   if (instr->type == nir_instr_type_intrinsic)
      return lower_intrin(b, nir_instr_as_intrinsic(instr));

   return false;
}

bool
hk_nir_lower_descriptor_heap(nir_shader *nir,
                             const struct vk_shader_compile_info *info,
                             bool d3d_nearest_mip)
{
   struct heap_ctx ctx = {
      .samplers = info->embedded_samplers,
      .sampler_count = info->embedded_sampler_count,
      .d3d_nearest_mip = d3d_nearest_mip,
   };

   return nir_shader_instructions_pass(nir, lower_heap_instr,
                                       nir_metadata_control_flow, &ctx);
}
