/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "asahi/compiler/agx_compile.h"
#include "agx_abi.h"
#include "agx_linker.h"
}

#include <gtest/gtest.h>
#include <math.h>
#include <vector>

/* What the epilog is told to take as zero: the channels a fragment shader
 * writes as zero, and those of a location it writes that it leaves out */
class LeftOut : public testing::Test {
 protected:
   LeftOut()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                          &agx_nir_options, "left out");
      b = &_b;
   }

   ~LeftOut()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void store(unsigned location, unsigned comp, unsigned count, float value,
              bool second = false)
   {
      nir_def *v[4];
      for (unsigned i = 0; i < count; ++i)
         v[i] = nir_imm_float(b, value + (value ? i : 0));

      struct nir_io_semantics sem = {};
      sem.location = location;
      sem.num_slots = 1;
      sem.dual_source_blend_index = second;

      nir_intrinsic_instr *intr =
         nir_store_output(b, nir_vec(b, v, count), nir_imm_int(b, 0));
      nir_intrinsic_set_component(intr, comp);
      nir_intrinsic_set_write_mask(intr, nir_component_mask(count));
      nir_intrinsic_set_io_semantics(intr, sem);
      nir_intrinsic_set_src_type(intr, nir_type_float32);
   }

   uint32_t zero()
   {
      agx_nir_lower_fs_output_to_epilog(b->shader, &link);
      return link.zero_channels;
   }

   bool covers()
   {
      agx_nir_lower_fs_output_to_epilog(b->shader, &link);
      return agx_fs_epilog_covers_alpha(&link);
   }

   nir_builder _b, *b;
   struct agx_fs_epilog_link_info link = {};
};

TEST_F(LeftOut, OfALocationWritten)
{
   store(FRAG_RESULT_DATA0, 0, 3, 2.0);
   store(FRAG_RESULT_DATA0 + 2, 1, 1, 2.0);
   store(FRAG_RESULT_DATA0 + 7, 0, 4, 2.0);
   EXPECT_EQ(zero(), 0x00000D08);
}

TEST_F(LeftOut, WithTheZerosWritten)
{
   store(FRAG_RESULT_DATA0 + 1, 0, 2, 0.0);
   store(FRAG_RESULT_DATA0 + 1, 2, 1, 2.0);
   EXPECT_EQ(zero(), 0x000000B0);
}

TEST_F(LeftOut, NotWhatABranchWrites)
{
   store(FRAG_RESULT_DATA0, 0, 3, 2.0);
   nir_push_if(b, nir_load_front_face(b, 1));
   store(FRAG_RESULT_DATA0, 3, 1, 0.0);
   nir_pop_if(b, NULL);
   EXPECT_EQ(zero(), 0);
}

TEST_F(LeftOut, OfEachColourOfTwo)
{
   /* The second colour is location 1 to the epilog */
   store(FRAG_RESULT_DATA0, 0, 4, 2.0);
   store(FRAG_RESULT_DATA0, 0, 3, 2.0, true);
   EXPECT_EQ(zero(), 0x00000080);
}

TEST_F(LeftOut, OfTheColourOfEveryTarget)
{
   store(FRAG_RESULT_COLOR, 0, 3, 2.0);
   EXPECT_EQ(zero(), 0x00000008);
}

TEST_F(LeftOut, AnAlphaCoversNothing)
{
   store(FRAG_RESULT_DATA0, 0, 3, 2.0);
   store(FRAG_RESULT_DATA0 + 1, 0, 4, 2.0);
   EXPECT_FALSE(covers());
}

TEST_F(LeftOut, AnAlphaOfZeroOrOfABranchCovers)
{
   store(FRAG_RESULT_DATA0, 0, 4, 0.0);
   EXPECT_TRUE(covers());

   b->cursor = nir_after_impl(b->impl);
   store(FRAG_RESULT_DATA0, 0, 3, 2.0);
   nir_push_if(b, nir_load_front_face(b, 1));
   store(FRAG_RESULT_DATA0, 3, 1, 2.0);
   nir_pop_if(b, NULL);
   link = {};
   EXPECT_TRUE(covers());
}

/* What the epilog stores to one target of one sample, its inputs known: the
 * colours in their export registers, and the target's in the tile. */
class Epilog : public testing::Test {
 protected:
   Epilog()
   {
      glsl_type_singleton_init_or_ref();

      key.nr_samples = 1;
      key.g15 = true;
      for (unsigned i = 0; i < 8; ++i)
         key.remap[i] = i;

      key.blend.rt[0].colormask = 0xf;
      blend(PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   }

   ~Epilog()
   {
      glsl_type_singleton_decref();
   }

   void blend(enum pipe_blendfactor source, enum pipe_blendfactor target)
   {
      key.blend.rt[0].mode =
         agx_pack_blend_standard(PIPE_BLEND_ADD, source, target,
                                 PIPE_BLEND_ADD, source, target);
   }

   static bool known(nir_builder *b, nir_intrinsic_instr *intr, void *data)
   {
      const Epilog *t = (const Epilog *)data;
      nir_def *v[4];

      if (intr->intrinsic != nir_intrinsic_load_exported_agx &&
          intr->intrinsic != nir_intrinsic_load_local_pixel_agx)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         float x = t->tile[c];

         if (intr->intrinsic == nir_intrinsic_load_exported_agx) {
            unsigned ch =
               (nir_intrinsic_base(intr) - AGX_ABI_FOUT_COLOUR(0)) / 2 + c;
            EXPECT_LT(ch, 8);
            x = t->colour[ch / 4][ch % 4];
         }

         v[c] = nir_imm_floatN_t(b, x, intr->def.bit_size);
      }

      nir_def_replace(&intr->def, nir_vec(b, v, intr->def.num_components));
      return true;
   }

   /* No algebraic rule here: they may take a constant NaN for any number */
   static void fold(nir_shader *s)
   {
      bool progress;

      do {
         progress = false;
         NIR_PASS(progress, s, nir_opt_copy_prop);
         NIR_PASS(progress, s, nir_opt_constant_folding);
         NIR_PASS(progress, s, nir_opt_dce);
      } while (progress);
   }

   /* The channels stored; one the epilog does not store stays as it is */
   std::vector<float> stored(enum pipe_format format)
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog");
      std::vector<float> out(tile, tile + 4);
      unsigned stores = 0;

      /* Vulkan's colours are stored in 32 bits */
      key.link.size_32 = key.link.loc_written;
      key.rt_formats[0] = format;
      agx_nir_fs_epilog(&b, &key);

      /* The optimizer first: it does not see the values */
      agx_preprocess_nir(b.shader);
      NIR_PASS(_, b.shader, nir_opt_algebraic_late);
      nir_shader_intrinsics_pass(b.shader, known, nir_metadata_control_flow,
                                 this);
      fold(b.shader);

      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_local_pixel_agx)
               continue;

            ++stores;
            u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
               nir_scalar v = nir_scalar_resolved(intr->src[0].ssa, c);
               EXPECT_TRUE(nir_scalar_is_const(v)) << "channel " << c;
               if (nir_scalar_is_const(v))
                  out[c] = nir_scalar_as_float(v);
            }
         }
      }

      EXPECT_EQ(stores, 1);
      ralloc_free(b.shader);
      return out;
   }

   void expect(enum pipe_format format, const std::vector<float> &want)
   {
      std::vector<float> got = stored(format);

      for (unsigned c = 0; c < 4; ++c)
         EXPECT_NEAR(got[c], want[c], 0.001) << "channel " << c;
   }

   struct agx_fs_epilog_key key = {};
   float colour[2][4] = {{0.5, 0.25, 0.125, 0.75}, {1, 1, 1, 1}};
   float tile[4] = {0.25, 0.5, 0.75, 0.5};
};

TEST_F(Epilog, StoresZeroForAChannelLeftOut)
{
   key.link.loc_written = 1;
   key.link.zero_channels = 0xA;
   colour[0][1] = NAN;
   colour[0][3] = INFINITY;
   expect(PIPE_FORMAT_R16G16B16A16_FLOAT, {0.5, 0, 0.125, 0});
}

TEST_F(Epilog, TakesASecondColourLeftOutAsZero)
{
   key.link.loc_written = 1;
   blend(PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_SRC1_COLOR);
   expect(PIPE_FORMAT_R16G16B16A16_FLOAT, {0.5, 0.25, 0.125, 0.75});

   key.link.loc_written = 3;
   expect(PIPE_FORMAT_R16G16B16A16_FLOAT, {0.75, 0.75, 0.875, 1.25});
}

TEST_F(Epilog, BlendsByOneMinusANaNAsByOne)
{
   key.link.loc_written = 1;
   colour[0][3] = NAN;

   /* The clamped alpha has no other use than the factor */
   blend(PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   expect(PIPE_FORMAT_R8G8B8A8_UNORM, {tile[0], tile[1], tile[2], tile[3]});

   blend(PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   expect(PIPE_FORMAT_R8G8B8A8_UNORM, {0.75, 0.75, 0.875, 0.5});
}

TEST_F(Epilog, BlendsByOneMinusANaNOfTheTileAsByOne)
{
   key.link.loc_written = 1;
   tile[0] = tile[3] = NAN;

   /* Half floats in the tile, clamped at the load */
   blend(PIPE_BLENDFACTOR_INV_DST_COLOR, PIPE_BLENDFACTOR_ZERO);
   expect(PIPE_FORMAT_B4G4R4A4_UNORM, {0.5, 0.125, 0.03125, 0.75});

   blend(PIPE_BLENDFACTOR_INV_DST_ALPHA, PIPE_BLENDFACTOR_ZERO);
   expect(PIPE_FORMAT_B5G5R5A1_UNORM, {0.5, 0.25, 0.125, 0.75});
}
