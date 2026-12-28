/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <array>
#include <functional>
#include <random>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "asahi/genxml/agx_pack.h"

extern "C" {
#include "agx_nir.h"
#include "agx_nir_texture.h"
}

#include <gtest/gtest.h>

/* agx_nir_read_texels: the texel a sample's position names, by the pass's
 * arithmetic against the order's definition; the descriptors it takes and
 * those it leaves to the texture unit; the samples it leaves alone. */
class ReadTexels : public testing::Test {
 protected:
   ReadTexels()
   {
      glsl_type_singleton_init_or_ref();
      /* As Honeykrisp's: the hardware's unpack stays one */
      options = agx_nir_options;
      options.lower_unpack_unorm_2x16 = false;
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                          "texels");
      b = &_b;
      b->shader->info.internal = false;
   }

   ~ReadTexels()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   /* The sampled position and level and what keeps the loop, u, v, lod and
    * more than a half, by number
    */
   nir_def *own(int n)
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = n);
   }

   nir_tex_instr *sample(nir_def *entry, nir_texop op = nir_texop_txl,
                         unsigned read = 1)
   {
      nir_def *next = nir_iadd_imm(b, entry, 1);

      return sample_by(nir_bindless_image_agx(b, entry, .desc_set = 8),
                       nir_bindless_sampler_agx(b, nir_imul_imm(b, next, 32),
                                                next, .desc_set = 8),
                       op, read);
   }

   nir_tex_instr *sample_by(nir_def *texture, nir_def *sampler,
                            nir_texop op = nir_texop_txl, unsigned read = 1)
   {

      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
      tex->op = op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      tex->backend_flags =
         AGX_TEXTURE_FLAG_LAYER_ZERO | AGX_TEXTURE_FLAG_LAYER_IMM;
      tex->coord_components = 3;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                        nir_vec2(b, own(0), own(1)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, own(2));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
      nir_unit_test_output(b, nir_channels(b, &tex->def, BITFIELD_MASK(read)));
      return tex;
   }

   template <typename F> void loop(F body)
   {
      nir_push_loop(b);
      nir_break_if(b, nir_flt_imm(b, own(3), 0.5));
      body();
      nir_pop_loop(b, NULL);
   }

   nir_def *entry()
   {
      return nir_unit_test_uniform_input(b, 1, 32, .base = 0);
   }

   bool pass()
   {
      nir_validate_shader(b->shader, "before");
      bool progress = agx_nir_read_texels(b->shader, true);
      nir_validate_shader(b->shader, "after");
      return progress;
   }

   struct texture {
      unsigned w = 640, h = 400, beyond = 0;
      uint64_t address = 0x2f26550000;
      struct agx_texture_g15_packed tex;
      struct agx_sampler_packed smp;

      /* Texels from one row to the next: a multiple of 16 bytes, and what the
       * driver leaves beyond the width
       */
      unsigned row() const
      {
         return align(w, 8) + beyond;
      }

      texture(unsigned w_ = 640, unsigned h_ = 400, unsigned beyond_ = 0)
          : w(w_), h(h_), beyond(beyond_)
      {
         plain(
            [](struct AGX_TEXTURE_G15 &) {}, [](struct AGX_SAMPLER &) {});
      }

      template <typename T, typename S> texture &plain(T t, S s)
      {
         struct AGX_TEXTURE_G15 c = {AGX_TEXTURE_G15_header};
         c.dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY;
         c.layout = AGX_LAYOUT_LINEAR;
         c.channels = AGX_CHANNELS_R16;
         c.type = AGX_TEXTURE_TYPE_UNORM;
         c.swizzle_r = AGX_CHANNEL_R;
         c.swizzle_g = AGX_CHANNEL_0;
         c.swizzle_b = AGX_CHANNEL_0;
         c.swizzle_a = AGX_CHANNEL_1;
         c.width = w;
         c.height = h;
         c.stride = row() * 2 - 16;
         c.address = address;
         t(c);
         AGX_TEXTURE_G15_pack(tex.opaque, &c);

         struct AGX_SAMPLER d = {AGX_SAMPLER_header};
         d.maximum_lod = 14.0f;
         d.maximum_anisotropy = 1;
         d.mip_filter = AGX_MIP_FILTER_NEAREST;
         s(d);
         AGX_SAMPLER_pack(smp.opaque, &d);
         return *this;
      }
   };

   struct known {
      const texture *t;
      float at[2];
   };

   static bool put(nir_builder *b, nir_intrinsic_instr *intr, void *data)
   {
      const known *k = (const known *)data;
      b->cursor = nir_before_instr(&intr->instr);

      if (intr->intrinsic == nir_intrinsic_unit_test_divergent_input) {
         int n = nir_intrinsic_base(intr);
         nir_def_replace(&intr->def, nir_imm_float(b, n < 2 ? k->at[n] : n));
         return true;
      }

      if (intr->intrinsic != nir_intrinsic_load_global_constant)
         return false;

      const uint32_t *w = intr->def.num_components == 4
                             ? (const uint32_t *)&k->t->tex
                             : (const uint32_t *)&k->t->smp;
      nir_def *v[4];
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         v[i] = nir_imm_int(b, w[i]);
      nir_def_replace(&intr->def, nir_vec(b, v, intr->def.num_components));
      return true;
   }

   static void fold(nir_shader *run)
   {
      bool progress;

      /* What nothing may read */
      nir_shader_instructions_pass(
         run,
         [](nir_builder *b, nir_instr *instr, void *) {
            if (instr->type != nir_instr_type_undef)
               return false;
            nir_def *def = &nir_instr_as_undef(instr)->def;
            b->cursor = nir_before_instr(instr);
            nir_def_replace(def, nir_imm_intN_t(b, 0xDEAD, def->bit_size));
            return true;
         },
         nir_metadata_none, NULL);

      do {
         progress = nir_opt_constant_folding(run);
         progress |= nir_opt_copy_prop(run);
         progress |= nir_opt_algebraic(run);
         progress |= nir_opt_dce(run);
         progress |= nir_opt_dead_cf(run);
      } while (progress);
   }

   /* The texel the shader loads with the descriptors and the position known,
    * or -1 where it asks the texture unit
    */
   int64_t texel(const texture &t, float u, float v)
   {
      known k = {&t, {u, v}};
      nir_shader *run = nir_shader_clone(NULL, b->shader);

      nir_shader_intrinsics_pass(run, put, nir_metadata_none, &k);
      fold(run);

      int64_t at = -2;
      nir_foreach_block(block, nir_shader_get_entrypoint(run)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               EXPECT_EQ(at, -2);
               at = -1;
            } else if (instr->type == nir_instr_type_intrinsic &&
                       nir_instr_as_intrinsic(instr)->intrinsic ==
                          nir_intrinsic_load_agx) {
               nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
               EXPECT_EQ(at, -2);
               EXPECT_TRUE(nir_src_is_const(load->src[0]));
               EXPECT_TRUE(nir_src_is_const(load->src[1]));
               EXPECT_EQ(nir_intrinsic_base(load), AGX_MEM_BYTE_SHIFT | 1);
               at = nir_src_as_uint(load->src[0]) +
                    nir_src_as_uint(load->src[1]) * 2 - t.address;
               EXPECT_EQ(at & 1, 0);
               at /= 2;
            }
         }
      }

      ralloc_free(run);
      return at;
   }

   static int64_t order(const texture &t, unsigned x, unsigned y)
   {
      return (int64_t)y * t.row() + x;
   }

   nir_shader_compiler_options options;
   nir_builder _b, *b;
};

TEST_F(ReadTexels, EveryBitOfThePlace)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   std::minstd_rand rng(1);
   for (auto [w, h, beyond] : {std::array<unsigned, 3>{640, 400, 0},
                               {1, 1, 0},
                               {1, 1, 56},
                               {7, 3, 24},
                               {9, 5, 0},
                               {128, 64, 0},
                               {756, 473, 8},
                               {1000, 300, 24},
                               {129, 65, 1000},
                               {2048, 2048, 0},
                               {16384, 256, 0},
                               {8, 256, 16376},
                               {256, 16384, 0},
                               {2560, 1600, 0}}) {
      texture t(w, h, beyond);

      for (unsigned i = 0; i < 24; ++i) {
         unsigned x = i < 14 ? MIN2((1u << i), w - 1) : rng() % w;
         unsigned y = i < 14 ? MIN2((1u << (13 - i)), h - 1) : rng() % h;
         EXPECT_EQ(texel(t, (x + 0.5f) / w, (y + 0.5f) / h), order(t, x, y))
            << x << ", " << y << " of " << w << " x " << h;
      }
   }
}

/* Whether it is a texel along an axis of so many for a position from 0 to 1:
 * the floor of the product, or right under a texel's edge that texel, by up to
 * one and a half steps of a float past the size's power of two
 */
static bool
is_column(int64_t x, float at, unsigned size)
{
   double product = (double)at * size;
   unsigned floor = product, last = size - 1;
   double step = 0x1p-23 * util_next_power_of_two(size);

   return x == MIN2(floor, last) ||
          (x == floor + 1 && x <= last && x - product <= 1.5 * step);
}

/* At the texels' edges and the floats beside them */
TEST_F(ReadTexels, FloorAtTheEdges)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   for (unsigned w : {128u, 640u, 756u, 1023u, 4096u}) {
      texture t(w, 64);

      for (unsigned x = 1; x < w; x += 1 + w / 24) {
         for (int away = -3; away <= 3; ++away) {
            float at = uif(fui((float)x / w) + away);
            EXPECT_PRED3(is_column, texel(t, at, 0), at, w)
               << x << " of " << w << ", " << away << " floats away";
         }
      }
   }
}

/* Every value, as unorm to float has it */
TEST_F(ReadTexels, ValueOfATexel)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   /* The 512 that a multiply by 1 / 65535 as a float rounds down, and some */
   std::vector<unsigned> values = {0,     1,     2,     255,   256,  21845,
                                   32767, 32768, 43690, 65534, 65535};
   for (unsigned n = 0; n < 65536; ++n) {
      if ((float)(n * (double)(1.0f / 65535.0f)) != (float)(n / 65535.0))
         values.push_back(n);
   }
   ASSERT_EQ(values.size(), 11u + 512u);

   texture t;
   for (unsigned n : values) {
      known k = {&t, {0.5f, 0.5f}};
      nir_shader *run = nir_shader_clone(NULL, b->shader);

      nir_shader_intrinsics_pass(run, put, nir_metadata_none, &k);
      fold(run);
      nir_shader_intrinsics_pass(
         run,
         [](nir_builder *b, nir_intrinsic_instr *intr, void *data) {
            if (intr->intrinsic != nir_intrinsic_load_agx)
               return false;
            b->cursor = nir_before_instr(&intr->instr);
            nir_def_replace(&intr->def,
                            nir_imm_intN_t(b, *(unsigned *)data, 16));
            return true;
         },
         nir_metadata_none, &n);
      fold(run);

      unsigned outputs = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(run)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_unit_test_output)
               continue;
            nir_src src = nir_instr_as_intrinsic(instr)->src[0];
            ASSERT_TRUE(nir_src_is_const(src));
            EXPECT_EQ(nir_src_as_float(src), (float)(n / 65535.0)) << n;
            ++outputs;
         }
      }
      EXPECT_EQ(outputs, 1u);
      ralloc_free(run);
   }
}

/* 2^22 texels are the most, and an address under 4 GB is not taken */
TEST_F(ReadTexels, PastWhatTheNumbersHold)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   EXPECT_GE(texel(texture(4096, 1024), 0.5f, 0.5f), 0);
   EXPECT_EQ(texel(texture(4096, 1025), 0.5f, 0.5f), -1);
   EXPECT_EQ(texel(texture(16384, 16384), 0.5f, 0.5f), -1);

   texture low;
   low.address = 0xFFFFFF80;
   low.plain([](struct AGX_TEXTURE_G15 &) {}, [](struct AGX_SAMPLER &) {});
   EXPECT_EQ(texel(low, 0.5f, 0.5f), -1);
}

TEST_F(ReadTexels, ClampsToTheEdge)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   texture t;
   EXPECT_EQ(texel(t, 1.0f, 0.5f), order(t, 639, 200));
   EXPECT_EQ(texel(t, 7.5f, 1.0f), order(t, 639, 399));
   EXPECT_EQ(texel(t, 0.0f, -0.0f), order(t, 0, 0));
   EXPECT_EQ(texel(t, -1e-9f, -3.0f), order(t, 0, 0));
   EXPECT_EQ(texel(t, INFINITY, -INFINITY), order(t, 639, 0));
   EXPECT_EQ(texel(t, NAN, 0.0f), order(t, 639, 0));
}

TEST_F(ReadTexels, Repeats)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   auto wrap = [](struct AGX_SAMPLER &d) {
      d.wrap_s = d.wrap_t = AGX_WRAP_REPEAT;
   };

   for (unsigned w : {128u, 640u, 756u, 1023u, 4096u}) {
      texture t(w, 100);
      t.plain([](struct AGX_TEXTURE_G15 &) {}, wrap);

      for (unsigned x = 0; x < w; x += 1 + w / 12) {
         /* About the texels' edges too */
         for (int away = -3; away <= 3; ++away) {
            for (unsigned turn : {0u, 1u, 5u}) {
               float at = (float)turn + (float)x / w;
               if (at > 0)
                  at = uif(fui(at) + away);
               EXPECT_PRED3(is_column, texel(t, at, 0), at - floorf(at), w)
                  << at << " of " << w;
            }
         }

         float below = (x + 0.5f) / w - 3.0f;
         EXPECT_EQ(texel(t, below, 0), order(t, x, 0)) << below;
      }
   }

   texture t(640, 400);
   t.plain([](struct AGX_TEXTURE_G15 &) {}, wrap);
   EXPECT_EQ(texel(t, 1.0f, -1.0f), order(t, 0, 0));
   EXPECT_EQ(texel(t, 0.1f, 2.5f), order(t, 64, 200));
   EXPECT_EQ(texel(t, 0.1f, -0.25f), order(t, 64, 300));
   EXPECT_EQ(texel(t, 1e20f, 0.0f), order(t, 0, 0));

   /* A fraction that rounds to 1, and what has none, stay in the image */
   EXPECT_EQ(texel(t, -1e-9f, 0.99999994f), order(t, 639, 399));
   EXPECT_EQ(texel(t, INFINITY, -INFINITY), order(t, 639, 399));
   EXPECT_EQ(texel(t, NAN, -NAN), order(t, 639, 399));
}

TEST_F(ReadTexels, OtherDescriptorsGoToTheTextureUnit)
{
   nir_def *e = entry();
   loop([&] { sample(e); });
   ASSERT_TRUE(pass());

   auto tex = [&](std::function<void(struct AGX_TEXTURE_G15 &)> f) {
      return texel(texture().plain(f, [](struct AGX_SAMPLER &) {}), 0.5f, 0.5f);
   };
   auto smp = [&](std::function<void(struct AGX_SAMPLER &)> f) {
      return texel(texture().plain([](struct AGX_TEXTURE_G15 &) {}, f), 0.5f,
                   0.5f);
   };
   typedef struct AGX_TEXTURE_G15 T;
   typedef struct AGX_SAMPLER S;

   EXPECT_GE(tex([](T &) {}), 0);
   EXPECT_GE(tex([](T &c) { c.dimension = AGX_TEXTURE_DIMENSION_2D; }), 0);
   EXPECT_GE(tex([](T &c) { c.swizzle_g = AGX_CHANNEL_1; }), 0);
   EXPECT_EQ(tex([](T &c) { c.dimension = AGX_TEXTURE_DIMENSION_CUBE; }), -1);
   EXPECT_EQ(tex([](T &c) { c.layout = AGX_LAYOUT_TWIDDLED; }), -1);
   EXPECT_EQ(tex([](T &c) { c.layout = AGX_LAYOUT_GPU; }), -1);
   EXPECT_EQ(tex([](T &c) { c.layout = AGX_LAYOUT_INTERCHANGE; }), -1);
   EXPECT_EQ(tex([](T &c) { c.channels = AGX_CHANNELS_R32; }), -1);
   EXPECT_EQ(tex([](T &c) { c.type = AGX_TEXTURE_TYPE_FLOAT; }), -1);
   EXPECT_EQ(tex([](T &c) { c.swizzle_r = AGX_CHANNEL_1; }), -1);
   EXPECT_EQ(tex([](T &c) { c.mipmapped = true; }), -1);
   EXPECT_EQ(tex([](T &c) { c.extended = true; }), -1);
   EXPECT_EQ(tex([](T &c) { c.compressed = true; }), -1);
   EXPECT_EQ(tex([](T &c) { c.mode = AGX_IMAGE_MODE_SPARSE; }), -1);
   EXPECT_EQ(tex([](T &c) { c.samples = 1; }), -1);
   EXPECT_GE(tex([](T &c) {
                c.stride = 32768 - 16;
                c.height = 256;
             }),
             0);
   EXPECT_EQ(tex([](T &c) {
                c.stride = 32768 - 16;
                c.height = 257;
             }),
             -1);
   EXPECT_EQ(tex([](T &c) {
                c.stride = 32768;
                c.height = 1;
             }),
             -1);
   for (unsigned stride : {0x40000, 0x80000, 0xFFFF0}) {
      for (unsigned height : {1, 8192}) {
         EXPECT_EQ(tex([=](T &c) {
                      c.stride = stride;
                      c.height = height;
                   }),
                   -1)
            << stride << ", " << height;
      }
   }

   EXPECT_GE(smp([](S &c) { c.mip_filter = AGX_MIP_FILTER_LINEAR; }), 0);
   EXPECT_EQ(smp([](S &c) { c.magnify = AGX_FILTER_LINEAR; }), -1);
   EXPECT_EQ(smp([](S &c) { c.minify = AGX_FILTER_LINEAR; }), -1);
   EXPECT_EQ(smp([](S &c) { c.wrap_s = AGX_WRAP_REPEAT; }), -1);
   EXPECT_EQ(smp([](S &c) { c.wrap_t = AGX_WRAP_CLAMP_TO_BORDER; }), -1);
   EXPECT_EQ(smp([](S &c) { c.pixel_coordinates = true; }), -1);
   EXPECT_EQ(smp([](S &c) { c.maximum_anisotropy = 4; }), -1);
}

/* The handles made in the loop, from what it does not change */
TEST_F(ReadTexels, OneCheckForTheLoop)
{
   loop([&] {
      nir_def *e = nir_iadd_imm(b, nir_load_preamble(b, 1, 32, .base = 4), 6);
      nir_def *texture = nir_bindless_image_agx(b, e, .desc_set = 8);
      nir_tex_instr *first = sample(e), *second = sample(e);
      nir_src_rewrite(&first->src[2].src, texture);
      nir_src_rewrite(&second->src[2].src, texture);
      nir_src_rewrite(&second->src[3].src, first->src[3].src.ssa);
   });
   ASSERT_TRUE(pass());

   unsigned loads = 0, texels = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         texels += op == nir_intrinsic_load_agx;
         if (op == nir_intrinsic_load_global_constant) {
            loads++;
            EXPECT_EQ(block->cf_node.parent->type, nir_cf_node_function);
         }
      }
   }
   EXPECT_EQ(loads, 2u);
   EXPECT_EQ(texels, 2u);
}

/* Direct3D's heaps: an entry past the first ones, by its own table's base */
TEST_F(ReadTexels, HeapHandles)
{
   loop([&] {
      nir_def *base = nir_load_preamble(b, 1, 64, .base = 4);
      nir_def *next = nir_load_preamble(b, 1, 64, .base = 24);
      sample_by(nir_bindless_image_base_agx(b, nir_imm_int(b, 10), base),
                nir_bindless_image_base_agx(b, next, base));
   });
   ASSERT_TRUE(pass());

   texture t;
   EXPECT_EQ(texel(t, 0.5f, 0.5f), order(t, 320, 200));
}

/* A handle at the end of N additions in the loop */
static nir_def *
far_entry(nir_builder *b, unsigned n)
{
   nir_def *e = nir_load_preamble(b, 1, 32, .base = 4);
   for (unsigned i = 0; i < n; ++i)
      e = nir_iadd(b, e, nir_load_preamble(b, 1, 32, .base = (int)(6 + 2 * i)));
   return e;
}

TEST_F(ReadTexels, LongChainOfAHandle)
{
   loop([&] { sample(far_entry(b, 12)); });
   EXPECT_TRUE(pass());
}

TEST_F(ReadTexels, TooLongAChain)
{
   loop([&] { sample(far_entry(b, 60)); });
   EXPECT_FALSE(pass());
}

TEST_F(ReadTexels, NoLoop)
{
   sample(entry());
   EXPECT_FALSE(pass());
}

TEST_F(ReadTexels, MoreThanOneChannel)
{
   nir_def *e = entry();
   loop([&] { sample(e, nir_texop_txl, 2); });
   EXPECT_FALSE(pass());
}

TEST_F(ReadTexels, AnotherLayer)
{
   nir_def *e = entry();
   loop([&] { sample(e)->backend_flags = 0; });
   EXPECT_FALSE(pass());
}

TEST_F(ReadTexels, AnotherRead)
{
   nir_def *e = entry();
   loop([&] { sample(e, nir_texop_tg4); });
   EXPECT_FALSE(pass());
}

/* Each lane an image of its own */
TEST_F(ReadTexels, DivergentImage)
{
   nir_def *e = own(4);
   loop([&] { sample(e); });
   EXPECT_FALSE(pass());
}

/* One read among much else is no march, two among the same are */
class LongLoops : public ReadTexels {
 protected:
   void read()
   {
      sample_by(image, sampler);
   }

   void much()
   {
      nir_def *x = e;
      for (unsigned i = 0; i < 300; ++i)
         x = nir_iadd(b, x, e);
   }

   unsigned loads()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_load_agx;
      }
      return n;
   }

   nir_def *e = entry(), *next = nir_iadd_imm(b, e, 1);
   nir_def *image = nir_bindless_image_agx(b, e, .desc_set = 8);
   nir_def *sampler = nir_bindless_sampler_agx(b, nir_imul_imm(b, next, 32),
                                               next, .desc_set = 8);
};

TEST_F(LongLoops, OneRead)
{
   loop([&] {
      read();
      much();
   });
   EXPECT_FALSE(pass());
}

TEST_F(LongLoops, TwoReads)
{
   loop([&] {
      read();
      much();
      read();
   });
   EXPECT_TRUE(pass());
   EXPECT_EQ(loads(), 2u);
}

TEST_F(LongLoops, TheInnerLoopCounts)
{
   loop([&] {
      read();
      loop([&] { much(); });
   });
   EXPECT_FALSE(pass());
}

/* Its own read is the inner loop's alone */
TEST_F(LongLoops, TheInnerLoopMarches)
{
   loop([&] {
      read();
      loop([&] { read(); });
      much();
   });
   EXPECT_TRUE(pass());
   EXPECT_EQ(loads(), 1u);
}

/* agx_nir_pair_unpacks: two texels, one conversion */
class PairUnpacks : public ReadTexels {
 protected:
   nir_def *half(int n)
   {
      return nir_u2u16(b, own(n));
   }

   nir_def *texel_of(nir_def *half)
   {
      return nir_channel(
         b,
         nir_unpack_unorm_2x16(
            b, nir_pack_32_2x16_split(b, half, nir_undef(b, 1, 16))),
         0);
   }

   /* The unpacks left */
   unsigned run()
   {
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "before");
      agx_nir_pair_unpacks(b->shader);
      nir_validate_shader(b->shader, "after");
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);

      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == nir_op_unpack_unorm_2x16;
         }
      }
      return n;
   }
};

TEST_F(PairUnpacks, TwoOfFive)
{
   nir_def *h[5], *t[5];
   for (int i = 0; i < 5; ++i)
      h[i] = half(i);
   for (int i = 0; i < 5; ++i)
      t[i] = texel_of(h[i]);
   std::vector<nir_alu_instr *> read;
   for (int i = 0; i < 5; ++i) {
      nir_def *twice = nir_fadd_imm(b, t[i], 1.0 + i);
      read.push_back(nir_def_as_alu(twice));
      nir_unit_test_output(b, twice);
   }
   EXPECT_EQ(run(), 3u);

   /* Each reader still has its own half's */
   for (int i = 0; i < 5; ++i) {
      nir_alu_instr *unpack = nir_src_as_alu(read[i]->src[0].src);
      ASSERT_TRUE(unpack && unpack->op == nir_op_unpack_unorm_2x16);
      nir_alu_instr *pack = nir_src_as_alu(unpack->src[0].src);
      ASSERT_TRUE(pack && pack->op == nir_op_pack_32_2x16_split);
      EXPECT_EQ(pack->src[read[i]->src[0].swizzle[0]].src.ssa, h[i]) << i;
   }
}

/* The second's place comes from the first */
TEST_F(PairUnpacks, OneAfterTheOther)
{
   nir_def *t = texel_of(half(0));
   nir_def *u = texel_of(nir_u2u16(b, nir_f2u32(b, t)));
   nir_unit_test_output(b, u);
   EXPECT_EQ(run(), 2u);
}

TEST_F(PairUnpacks, BothHalvesRead)
{
   nir_def *h = half(2);
   nir_def *w = nir_pack_32_2x16_split(b, half(0), half(1));
   nir_def *two = nir_unpack_unorm_2x16(b, w);
   nir_def *one = texel_of(h);
   nir_unit_test_output(b, two);
   nir_unit_test_output(b, one);
   EXPECT_EQ(run(), 2u);
}
