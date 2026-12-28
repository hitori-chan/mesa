/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_bg_eot.h"
#include "util/format/u_format.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "agx_compile.h"
#include "agx_device.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_tilebuffer.h"
#include "agx_usc.h"
#include "libagx_shaders.h"
#include "nir.h"
#include "nir_builder.h"
#include "pool.h"

/* G15 indexes its texture table by descriptor (32 B) and takes the sampler
 * table's base from a uniform pair as well */
static bool
lower_tex_handle_to_u0(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool g15 = *(bool *)data;

   if (intr->intrinsic != nir_intrinsic_load_texture_handle_agx)
      return false;

   b->cursor = nir_instr_remove(&intr->instr);
   nir_def *offs = g15 ? nir_u2u32(b, intr->src[0].ssa)
                       : nir_imul_imm(b, intr->src[0].ssa, 24);
   nir_def_rewrite_uses(&intr->def,
                        nir_bindless_image_agx(b, offs, .desc_set = 0));

   return true;
}

static bool
add_handles_g15(nir_builder *b, nir_instr *instr, void *data)
{
   unsigned sampler_uniform = *(unsigned *)data;

   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   bool progress = false;

   b->cursor = nir_before_instr(instr);

   /* The background load's texture is a table entry, not a state register */
   if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0) {
      nir_def *handle = nir_bindless_image_agx(
         b, nir_imm_int(b, tex->texture_index), .desc_set = 0);
      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
      tex->texture_index = 0;
      progress = true;
   }

   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0) {
      nir_def *sampler = nir_bindless_sampler_agx(b, nir_imm_int(b, 0),
                                                  nir_imm_intN_t(b, 0, 16),
                                                  .desc_set = sampler_uniform);
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, sampler);
      progress = true;
   }

   return progress;
}

static struct agx_bg_eot_shader *
agx_compile_bg_eot_shader(struct agx_bg_eot_cache *cache, nir_shader *shader,
                          struct agx_shader_key *key,
                          struct agx_tilebuffer_layout *tib,
                          unsigned g15_sampler_uniform,
                          const struct agx_bg_eot_key *bg_eot_key)
{
   bool g15 = cache->dev->params.gpu_generation >= 15;
   agx_nir_lower_texture_gen(shader, g15);
   agx_preprocess_nir(shader);
   if (tib) {
      unsigned bindless_base = 0;
      NIR_PASS(_, shader, agx_nir_lower_tilebuffer, tib, NULL, &bindless_base,
               NULL, NULL);
      NIR_PASS(_, shader, agx_nir_lower_monolithic_msaa, tib->nr_samples);
      NIR_PASS(_, shader, agx_nir_lower_multisampled_image_store, g15);
      NIR_PASS(_, shader, agx_nir_lower_texture_gen, g15);
      NIR_PASS(_, shader, nir_shader_intrinsics_pass, lower_tex_handle_to_u0,
               nir_metadata_control_flow, &g15);
      if (g15)
         NIR_PASS(_, shader, nir_shader_instructions_pass, add_handles_g15,
                  nir_metadata_control_flow, &g15_sampler_uniform);
   }

   struct agx_shader_part bin;

   /* G15 packs its own instruction set */
   key->dev.gpu_generation = cache->dev->params.gpu_generation;
   agx_compile_shader_nir(shader, key, &bin);

   /* Compiled outside the lock, so another thread may have inserted the
    * same program meanwhile: the first one in is kept. */
   simple_mtx_lock(&cache->lock);
   struct hash_entry *ent = _mesa_hash_table_search(cache->ht, bg_eot_key);
   struct agx_bg_eot_shader *res = ent ? ent->data : NULL;

   if (!res) {
      res = rzalloc(cache->ht, struct agx_bg_eot_shader);
      res->key = *bg_eot_key;
      res->info = bin.info;
      res->ptr = agx_pool_upload_aligned_with_bo(
         &cache->pool, bin.binary, bin.info.binary_size, 128, &res->bo);
      res->binary = ralloc_memdup(res, bin.binary, bin.info.binary_size);
      _mesa_hash_table_insert(cache->ht, &res->key, res);
   }

   simple_mtx_unlock(&cache->lock);
   free(bin.binary);
   ralloc_free(shader);

   return res;
}

static nir_def *
build_background_op(nir_builder *b, enum agx_bg_eot_op op,
                    unsigned clear_uniform, unsigned entry, unsigned nr,
                    bool msaa, bool layered, bool g15, bool f16)
{
   if (op == AGX_BG_LOAD) {
      nir_def *coord = nir_load_pixel_coord(b);

      /* MSAA/array lowerings assume 32-bit coordinates, could be lifted but
       * that's going to need more work. G15 puts its coordinates in 32-bit
       * registers.
       */
      if (layered || msaa || g15)
         coord = nir_u2u32(b, coord);

      if (layered) {
         coord = nir_vec3(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1),
                          nir_load_layer_id(b));
      }

      b->shader->info.fs.uses_sample_shading |= msaa;

      nir_def *tex = nir_txf(
         b, coord, .ms_index = msaa ? nir_load_sample_id(b) : NULL,
         .texture_index = entry,
         .dim = msaa ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D,
         .is_array = layered,

         /* The type doesn't matter as long as it matches the store, but an
          * F16 target's is a half fetch straight into the tile store
          */
         .dest_type = f16 ? nir_type_float16 : nir_type_uint32,

         /* Layer is necessarily already in-bounds so we do not want the
          * compiler to clamp it, which would require reading the descriptor
          */
         .backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP);

      return nir_trim_vector(b, tex, nr);
   } else {
      assert(op == AGX_BG_CLEAR);

      return nir_load_preamble(b, nr, 32, clear_uniform);
   }
}

static struct agx_bg_eot_shader *
agx_build_background_shader(struct agx_bg_eot_cache *cache,
                            struct agx_bg_eot_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx_background");
   b.shader->info.fs.untyped_color_outputs = true;

   struct agx_shader_key compiler_key = {
      .fs.ignore_tib_dependencies = true,
      .fs.nr_samples = key->tib.nr_samples,
      .reserved_preamble = key->reserved_preamble,
   };

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->op); ++rt) {
      if (key->op[rt] == AGX_BG_EOT_NONE)
         continue;

      unsigned nr = util_format_get_nr_components(key->tib.logical_format[rt]);
      bool msaa = key->tib.nr_samples > 1;
      bool layered = key->tib.layered;
      assert(nr > 0);

      /* G15: an F16 target loads at 16 bits, as Apple's background program
       * (AGCLLVMBackgroundObjectFragmentShader::buildStateless,
       * AGXCompilerCore_272 0x2293c4944), where a 32-bit fetch took four
       * fadd to narrow it again (Grim Dawn's rgba16f lights)
       */
      enum pipe_format lf = key->tib.logical_format[rt];
      bool g15 = cache->dev->params.gpu_generation >= 15;
      bool f16 = g15 && key->op[rt] == AGX_BG_LOAD && !msaa &&
                 !key->tib.spilled[rt] &&
                 util_format_is_float(lf) &&
                 util_format_get_component_bits(
                    lf, UTIL_FORMAT_COLORSPACE_RGB, 0) == 16;

      nir_store_output(
         &b,
         build_background_op(&b, key->op[rt], agx_bg_eot_clear_uniform(key, rt),
                             rt * 2, nr, msaa, layered, g15, f16),
         nir_imm_int(&b, 0), .write_mask = BITFIELD_MASK(nr),
         .src_type = f16 ? nir_type_float16 : nir_type_uint32,
         .io_semantics.location = FRAG_RESULT_DATA0 + rt,
         .io_semantics.num_slots = 1);

      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }

   if (key->depth_op != AGX_BG_EOT_NONE) {
      assert(key->tib.depth_slot && key->tib.g15);

      nir_def *z =
         key->depth_op == AGX_BG_CLEAR
            ? nir_imm_int(&b, key->depth_clear)
            : build_background_op(&b, AGX_BG_LOAD, 0, AGX_BG_DEPTH_ENTRY_G15, 1,
                                  key->tib.nr_samples > 1, key->tib.layered,
                                  true, false);

      nir_store_local_pixel_agx(
         &b, z, nir_imm_intN_t(&b, 0xFF, 16), nir_undef(&b, 2, 16),
         .base = key->tib.depth_offset_B, .write_mask = 1,
         .format = PIPE_FORMAT_R32_UINT);
   }

   return agx_compile_bg_eot_shader(cache, b.shader, &compiler_key, &key->tib,
                                    key->g15_sampler_uniform, key);
}

static struct agx_bg_eot_shader *
agx_build_end_of_tile_shader(struct agx_bg_eot_cache *cache,
                             struct agx_bg_eot_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "agx_eot");

   enum glsl_sampler_dim dim =
      (key->tib.nr_samples > 1) ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->op); ++rt) {
      bool resolve = key->resolve & BITFIELD_BIT(rt);

      if (key->op[rt] == AGX_BG_EOT_NONE && !resolve)
         continue;

      /* The end-of-tile shader is unsuitable to handle spilled render targets.
       * Skip them. If blits are needed with spilled render targets, other parts
       * of the driver need to implement them.
       */
      if (key->tib.spilled[rt])
         continue;

      assert(key->op[rt] == AGX_EOT_STORE || key->op[rt] == AGX_BG_EOT_NONE);
      unsigned offset_B = agx_tilebuffer_offset_B(&key->tib, rt);
      enum pipe_format format = agx_tilebuffer_physical_format(&key->tib, rt);

      nir_def *layer = nir_undef(&b, 1, 16);
      if (key->tib.layered)
         layer = nir_u2u16(&b, nir_load_layer_id(&b));

      if (key->op[rt] == AGX_EOT_STORE) {
         nir_image_store_block_agx(&b, nir_imm_intN_t(&b, rt, 16),
                                   nir_imm_int(&b, offset_B), layer,
                                   .format = format, .image_dim = dim,
                                   .image_array = key->tib.layered);
      }

      /* The resolve's block write takes the 1-sample image's type, as
       * Metal's: with the tile's multisampled type the samples are not
       * averaged */
      if (resolve) {
         nir_image_store_block_agx(
            &b, nir_imm_intN_t(&b, 8 + rt, 16), nir_imm_int(&b, offset_B),
            layer, .format = format, .image_dim = GLSL_SAMPLER_DIM_2D,
            .image_array = key->tib.layered);
      }
   }

   struct agx_shader_key compiler_key = {
      .reserved_preamble = key->reserved_preamble,
   };

   return agx_compile_bg_eot_shader(cache, b.shader, &compiler_key, NULL, 0,
                                    key);
}

struct agx_bg_eot_shader *
agx_get_bg_eot_shader(struct agx_bg_eot_cache *cache,
                      struct agx_bg_eot_key *key)
{
   /* The cache is the device's, and Vulkan records render passes on any
    * thread: the table's search and insert and the pool's upload take the
    * lock the precompiled programs already upload under, the compile does
    * not (agx_compile_bg_eot_shader). Shaders are immutable once inserted,
    * so the pointer outlives the lock.
    */
   simple_mtx_lock(&cache->lock);
   struct hash_entry *ent = _mesa_hash_table_search(cache->ht, key);
   simple_mtx_unlock(&cache->lock);

   if (ent)
      return ent->data;

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->op); ++rt) {
      if (key->op[rt] == AGX_EOT_STORE || key->resolve)
         return agx_build_end_of_tile_shader(cache, key);
   }

   return agx_build_background_shader(cache, key);
}

DERIVE_HASH_TABLE(agx_bg_eot_key);

void
agx_bg_eot_init(struct agx_bg_eot_cache *cache, struct agx_device *dev)
{
   agx_pool_init(&cache->pool, dev, "Internal programs",
                 AGX_BO_EXEC | AGX_BO_LOW_VA, true);
   simple_mtx_init(&cache->lock, mtx_plain);
   cache->ht = agx_bg_eot_key_table_create(NULL);
   cache->dev = dev;
}

void
agx_bg_eot_cleanup(struct agx_bg_eot_cache *cache)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->precomp); ++i) {
      if (cache->precomp[i])
         agx_esl_cache_fini(&cache->precomp[i]->esl);
   }

   hash_table_foreach(cache->ht, ent) {
      struct agx_bg_eot_shader *shader = ent->data;
      agx_esl_cache_fini(&shader->esl);
   }

   agx_pool_cleanup(&cache->pool);
   _mesa_hash_table_destroy(cache->ht, NULL);
   simple_mtx_destroy(&cache->lock);
   cache->ht = NULL;
   cache->dev = NULL;
}

static struct agx_precompiled_shader *
agx_get_precompiled_locked(struct agx_bg_eot_cache *cache, unsigned program)
{
   simple_mtx_assert_locked(&cache->lock);

   /* It is possible that, while waiting for the lock, another thread uploaded
    * the shader. Check for that so we don't double-upload.
    */
   if (cache->precomp[program])
      return cache->precomp[program];

   const uint32_t *bin = cache->dev->libagx_programs[program];

   /* A kernel the target has no build of (asahi_clc's skip_for_target) */
   if (!bin)
      return NULL;

   /* Otherwise, we need to upload. */
   struct agx_precompiled_shader *p =
      rzalloc(cache->ht, struct agx_precompiled_shader);

   const struct agx_precompiled_kernel_info *info = (void *)bin;
   const void *binary = (const uint8_t *)bin + sizeof(*info);

   assert(info->main_offset == 0 || program != LIBAGX_HELPER);

   p->b.workgroup =
      agx_workgroup(info->workgroup_size[0], info->workgroup_size[1],
                    info->workgroup_size[2]);

   p->ptr = agx_pool_upload_aligned_with_bo(&cache->pool, binary,
                                            info->binary_size, 128, &p->bo);

   /* Bake launch */
   agx_pack(&p->b.launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = 8 /* same encoding as 0 */;
      cfg.sampler_state_register_count = 1;
      cfg.uniform_register_count = info->push_count;
      cfg.preshader_register_count = info->nr_preamble_gprs;
   }

   /* Bake USC */
   struct agx_usc_builder b =
      agx_usc_builder(p->b.usc.data, sizeof(p->b.usc.data));

   agx_usc_immediates(&b, &info->rodata, p->ptr);

   /* G15 has no sampler state registers */
   if (info->uses_txf && cache->dev->params.gpu_generation < 15)
      agx_usc_push_packed(&b, SAMPLER, cache->dev->txf_sampler);

   agx_usc_shared(&b, info->local_size, info->imageblock_stride, 0);

   agx_usc_pack(&b, SHADER, cfg) {
      cfg.code = agx_usc_addr(cache->dev, p->ptr + info->main_offset);
      cfg.unk_2 = 3;
   }

   agx_usc_pack(&b, REGISTERS, cfg) {
      cfg.register_count = info->nr_gprs;
      cfg.spill_size = 0;
   }

   if (info->nr_preamble_gprs) {
      agx_usc_pack(&b, PRESHADER, cfg) {
         cfg.code = agx_usc_addr(cache->dev, p->ptr + info->preamble_offset);
      }
   } else {
      agx_usc_pack(&b, NO_PRESHADER, cfg)
         ;
   }

   p->b.usc.size = b.head - p->b.usc.data;

   /* We must only write to the cache once we are done compiling, since other
    * threads may be reading the cache concurrently. Do this last.
    */
   p_atomic_set(&cache->precomp[program], p);
   return p;
}

struct agx_precompiled_shader *
agx_get_precompiled(struct agx_bg_eot_cache *cache, unsigned program)
{
   /* Shaders are immutable once written, so if we atomically read a non-NULL
    * shader, then we have a valid cached shader and are done.
    */
   struct agx_precompiled_shader *ret = p_atomic_read(cache->precomp + program);

   if (ret != NULL)
      return ret;

   /* Otherwise, take the lock and upload. */
   simple_mtx_lock(&cache->lock);
   ret = agx_get_precompiled_locked(cache, program);
   simple_mtx_unlock(&cache->lock);

   return ret;
}

uint64_t
agx_helper_program(struct agx_bg_eot_cache *cache)
{
   struct agx_precompiled_shader *pc =
      agx_get_precompiled(cache, LIBAGX_HELPER);

   return pc ? (pc->ptr | 1) : 0;
}
