/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <set>
#include <vector>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir_texture.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* G15: a texture instruction that names five 128-bit uniform rows (u4n:u4n+3,
 * eight halves) hangs the GPU (agx_nir_opt_preamble.c, g15_keep_four_rows).
 * A sample whose level is the preamble's q5.6 uniform names that one, its two
 * tables and, where both indices read slots, the two slots: the tables and the
 * slots may make three rows at most, whatever the stage and wherever the
 * pushed uniforms end. */
class TexRows : public testing::Test {
 protected:
   TexRows()
   {
      glsl_type_singleton_init_or_ref();
   }

   ~TexRows()
   {
      glsl_type_singleton_decref();
   }

   nir_def *general(nir_builder *b, unsigned bits, int base)
   {
      return nir_load_preamble(b, 1, bits, .base = base,
                               .preamble_class = nir_preamble_class_general);
   }

   /* A sample of the texture at the index in the preamble's uniform ti of
    * the pushed table at half tt, with the sampler at si of the table at st */
   void sample(nir_builder *b, unsigned tt, unsigned ti, unsigned st,
               unsigned si, bool q56)
   {
      nir_def *th = nir_bindless_image_agx(b, general(b, 32, ti),
                                           .desc_set = tt);
      nir_def *sh = nir_bindless_sampler_agx(b, nir_imm_int(b, 0),
                                             general(b, 32, si),
                                             .desc_set = st);

      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->backend_flags = q56 ? AGX_TEXTURE_FLAG_BIAS_Q56 : 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(b, 0.25f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, th);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sh);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
      nir_store_global(b, &tex->def, nir_imm_int64(b, 64 * ++stored));
   }

   /* The rows that the handle at the source of kind type names: its table's
    * and, in a slot, its index's; slot says whether it reads one */
   void rows_of(nir_tex_instr *tex, nir_tex_src_type type,
                std::set<unsigned> &rows, bool &slot)
   {
      int i = nir_tex_instr_src_index(tex, type);
      ASSERT_GE(i, 0);

      nir_intrinsic_instr *h = nir_src_as_intrinsic(tex->src[i].src);
      ASSERT_NE(h, nullptr);
      slot = false;

      if (h->intrinsic != nir_intrinsic_bindless_image_base_agx) {
         rows.insert(nir_intrinsic_desc_set(h) / 8);
         return;
      }

      nir_intrinsic_instr *index = nir_src_as_intrinsic(h->src[0]);
      nir_intrinsic_instr *table = nir_src_as_intrinsic(h->src[1]);
      ASSERT_NE(table, nullptr);
      ASSERT_EQ(table->intrinsic, nir_intrinsic_load_preamble);
      rows.insert(nir_intrinsic_base(table) / 8);

      /* a slot: the index's 64-bit uniform, not a pair's immediate */
      if (index && index->intrinsic == nir_intrinsic_load_preamble) {
         rows.insert(nir_intrinsic_base(index) / 8);
         slot = true;
      }
   }

   unsigned stored = 0;
};

TEST_F(TexRows, ALevelsSampleNamesFourRowsAtMost)
{
   static const nir_shader_compiler_options compiler = {};
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_FRAGMENT,
      MESA_SHADER_COMPUTE,
   };
   /* The two tables' halves: a compute program's, a fragment's, a vertex
    * shader's with five buffers as it was (u28:u29 and u30:u31, one row) and
    * with its parameters on a word (u26:u27 and u28:u29, two) */
   static const unsigned tables[][2] = {{4, 8}, {16, 20}, {56, 60}, {52, 56}};
   unsigned both = 0, moved = 0, five = 0;

   for (unsigned s = 0; s < ARRAY_SIZE(stages); ++s) {
      for (unsigned t = 0; t < ARRAY_SIZE(tables); ++t) {
         /* other textures ahead of the sample's, more used: they take the
          * first slots, so the sample's two fall in every place */
         for (unsigned others = 0; others < 7; ++others) {
            nir_builder _b =
               nir_builder_init_simple_shader(stages[s], &compiler, "rows");
            nir_builder *b = &_b;
            unsigned tt = tables[t][0], st = tables[t][1];
            unsigned reserved = st + 4;
            unsigned nindex = others + 2;

            /* the preamble's indices, a word each behind the pushed ones */
            nir_function_impl *pre = nir_shader_get_preamble(b->shader);
            nir_builder p = nir_builder_at(nir_after_impl(pre));
            for (unsigned i = 0; i < nindex; ++i) {
               nir_def *pushed = general(&p, 32, 2 * i);
               nir_store_preamble(&p, nir_iadd_imm(&p, pushed, 1),
                                  .base = (int)(reserved + 2 * i),
                                  .preamble_class = nir_preamble_class_general);
            }

            stored = 0;
            for (unsigned i = 0; i < others; ++i) {
               for (unsigned n = 0; n < 2 + others - i; ++n)
                  sample(b, tt, reserved + 2 * i, st, reserved + 2 * i, false);
            }

            unsigned ti = reserved + 2 * others, si = ti + 2;
            sample(b, tt, ti, st, si, true);
            sample(b, tt, ti, st, si, true);

            unsigned size = reserved + 2 * nindex;
            agx_nir_g15_tex_pairs(b->shader, &size, reserved);
            nir_validate_shader(b->shader, "after agx_nir_g15_tex_pairs");

            nir_foreach_block(block, nir_shader_get_entrypoint(b->shader)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_tex)
                     continue;

                  nir_tex_instr *tex = nir_instr_as_tex(instr);
                  if (!(tex->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56))
                     continue;

                  std::set<unsigned> rows;
                  bool tslot = false, sslot = false;
                  rows_of(tex, nir_tex_src_texture_handle, rows, tslot);
                  rows_of(tex, nir_tex_src_sampler_handle, rows, sslot);

                  /* and the level's, in a row of its own */
                  EXPECT_LE(rows.size(), 3u)
                     << "stage " << stages[s] << ", tables " << tt << " and "
                     << st << ", " << others << " other textures";
                  five += rows.size() > 3;
                  both += tslot && sslot;
                  moved += tslot && !sslot;
               }
            }

            ralloc_free(b->shader);
         }
      }
   }

   /* the rule left slots where they fit and took some away */
   EXPECT_EQ(five, 0u);
   EXPECT_GT(both, 0u);
   EXPECT_GT(moved, 0u);
}

/* A compute program's samples of one texture with two samplers: where the two
 * tables lie in two rows the second sampler's index comes from a register (the
 * first has the texture's row), where they share one both keep their slots,
 * four rows with the level's */
TEST_F(TexRows, TablesInOneRowKeepBothSlots)
{
   static const nir_shader_compiler_options compiler = {};
   static const struct {
      unsigned tt, st, both, moved;
   } cases[] = {
      {52, 56, 1, 1},
      {56, 60, 2, 0},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      &compiler, "one row");
      nir_builder *b = &_b;
      unsigned reserved = cases[c].st + 4;

      /* the texture's index and the two samplers' */
      nir_function_impl *pre = nir_shader_get_preamble(b->shader);
      nir_builder p = nir_builder_at(nir_after_impl(pre));
      for (unsigned i = 0; i < 3; ++i) {
         nir_store_preamble(&p, nir_iadd_imm(&p, general(&p, 32, 2 * i), 1),
                            .base = (int)(reserved + 2 * i),
                            .preamble_class = nir_preamble_class_general);
      }

      stored = 0;
      sample(b, cases[c].tt, reserved, cases[c].st, reserved + 2, true);
      sample(b, cases[c].tt, reserved, cases[c].st, reserved + 4, true);

      unsigned size = reserved + 6;
      agx_nir_g15_tex_pairs(b->shader, &size, reserved);
      nir_validate_shader(b->shader, "after agx_nir_g15_tex_pairs");

      unsigned both = 0, moved = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b->shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;

            std::set<unsigned> rows;
            bool tslot = false, sslot = false;
            rows_of(nir_instr_as_tex(instr), nir_tex_src_texture_handle, rows,
                    tslot);
            rows_of(nir_instr_as_tex(instr), nir_tex_src_sampler_handle, rows,
                    sslot);

            EXPECT_LE(rows.size(), 3u) << "tables " << cases[c].tt;
            both += tslot && sslot;
            moved += tslot && !sslot;
         }
      }

      EXPECT_EQ(both, cases[c].both) << "tables " << cases[c].tt;
      EXPECT_EQ(moved, cases[c].moved) << "tables " << cases[c].tt;
      ralloc_free(b->shader);
   }
}

/* The count the packer checks (agx_g15_tex_uniform_rows), on Cyberpunk 2077's
 * vertex shader db6279fea852f78e: its five samples as they ran, as they hung
 * the GPU and as the rule leaves them */
TEST_F(TexRows, TheCountOfAnInstruction)
{
   void *mem_ctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_index coords = agx_register(40, AGX_SIZE_32);
   agx_index dest = agx_register(100, AGX_SIZE_32);

   auto rows = [&](agx_index level, agx_index tex, agx_index ts, agx_index ss,
                   agx_index smp, bool q56 = true) {
      agx_instr *I = agx_texture_sample_to(
         b, dest, coords, level, tex, ts, ss, agx_null(), smp,
         AGX_DIM_2D_ARRAY, AGX_LOD_MODE_LOD_MIN, 0x1, false, false, false,
         AGX_GATHER_NONE, false);
      I->g15_bias_q56 = q56;
      return agx_g15_tex_uniform_rows(I);
   };

   /* tables u28:u29 and u30:u31, slots u34 and u36, level u106h */
   EXPECT_EQ(rows(agx_uniform(213, AGX_SIZE_16), agx_uniform(56, AGX_SIZE_64),
                  agx_uniform(68, AGX_SIZE_64), agx_uniform(72, AGX_SIZE_64),
                  agx_uniform(60, AGX_SIZE_64)),
             4u);

   /* tables u26:u27 and u28:u29, the level u103h */
   EXPECT_EQ(rows(agx_uniform(207, AGX_SIZE_16), agx_uniform(52, AGX_SIZE_64),
                  agx_uniform(68, AGX_SIZE_64), agx_uniform(72, AGX_SIZE_64),
                  agx_uniform(56, AGX_SIZE_64)),
             5u);

   /* the sampler's index in a register */
   EXPECT_EQ(rows(agx_uniform(207, AGX_SIZE_16), agx_uniform(52, AGX_SIZE_64),
                  agx_uniform(68, AGX_SIZE_64), agx_register(46, AGX_SIZE_16),
                  agx_uniform(56, AGX_SIZE_64)),
             4u);

   /* a level that is not q5.6, a cube's, goes to the instruction ahead: the
    * sample names the other four */
   EXPECT_EQ(rows(agx_uniform(207, AGX_SIZE_16), agx_uniform(52, AGX_SIZE_64),
                  agx_uniform(68, AGX_SIZE_64), agx_uniform(72, AGX_SIZE_64),
                  agx_uniform(56, AGX_SIZE_64), false),
             4u);

   /* a table in its reserved pair, an immediate index, no level's uniform */
   EXPECT_EQ(rows(agx_zero(), agx_register(8, AGX_SIZE_64), agx_immediate(3),
                  agx_uniform(72, AGX_SIZE_64), agx_uniform(56, AGX_SIZE_64)),
             2u);

   ralloc_free(mem_ctx);
}
