/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <cmath>
#include <random>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/half_float.h"

extern "C" {
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "agx_linker.h"
#include "agx_tilebuffer.h"
}

#include <gtest/gtest.h>
#include "../../compiler/test/nir-run.h"

/* agx_nir_lower_fs_colours_in_main: a fragment shader is run with its epilog
 * after it, and with the epilog's blending in it, over one sample of a tile:
 * both must leave the same bytes in the tile, whatever the targets' formats,
 * blending, masks and the locations they come from, and whether the shader
 * discards. Then each of the two as the backend's optimizer leaves it: the same
 * but for the rounding, of colours computed from NaN and infinities too. And
 * each compiled: the hardware must be told the same of both, and what it is told
 * must be what the program does to the tile. */
class MainColours : public testing::Test {
 protected:
   /* The colours' inputs, the first of them any number (OPTIMIZE) */
   enum { INPUTS = 64, SPECIAL = 8 };

   MainColours()
   {
      glsl_type_singleton_init_or_ref();
      begin();
   }

   ~MainColours()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void begin()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                          &agx_nir_options, "colours");
      b = &_b;
   }

   unsigned pick(unsigned n)
   {
      return rng() % n;
   }

   /* The hardware a colour program touches: the registers between the parts,
    * the uniforms and a sample of the tile, which a discard ends */
   struct machine {
      uint16_t reg[256];
      float uniform[256];
      uint8_t tile[128];
      unsigned loads = 0, stores = 0;
      bool dead = false;
   };

   /* What a round has */
   enum {
      DISCARD = 1 << 0,
      LOGIC = 1 << 1,
      ADVANCED = 1 << 2,
      /* Through the optimizer, with NaN and infinities among the inputs */
      OPTIMIZE = 1 << 3,
      /* What the linked programs tell the hardware (check_marks) */
      MARKS = 1 << 4,
   };

   static nir_const_value number(double x, unsigned bits)
   {
      return nir_const_value_for_float(x, bits);
   }

   static bool intrinsic(machine &m, nir_intrinsic_instr *intr,
                         const std::vector<NirRun::value> &src,
                         NirRun::value &dst)
   {
      unsigned bits = nir_intrinsic_infos[intr->intrinsic].has_dest
                         ? intr->def.bit_size
                         : nir_src_bit_size(intr->src[0]);
      unsigned base = nir_intrinsic_has_base(intr) ? nir_intrinsic_base(intr) : 0;

      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
         EXPECT_EQ(intr->def.num_components, 1);
         dst.push_back(number(m.uniform[base], bits));
         return true;

      case nir_intrinsic_sample_mask_agx:
         EXPECT_EQ(m.stores, 0) << "a discard after a store";
         if ((src[0][0].u16 & 1) && !(src[1][0].u16 & 1))
            m.dead = true;
         return true;

      case nir_intrinsic_export_agx:
         for (unsigned c = 0; c < nir_src_num_components(intr->src[0]); ++c)
            memcpy(&m.reg[base + c * bits / 16], &src[0][c], bits / 8);
         return true;

      case nir_intrinsic_load_exported_agx:
         for (unsigned c = 0; c < intr->def.num_components; ++c) {
            nir_const_value v = {};
            memcpy(&v, &m.reg[base + c * bits / 16], bits / 8);
            dst.push_back(v);
         }
         return true;

      case nir_intrinsic_load_local_pixel_agx: {
         ++m.loads;
         enum pipe_format f = nir_intrinsic_format(intr);
         const struct util_format_description *desc = util_format_description(f);

         if (desc->nr_channels > 1) {
            float rgba[4];
            util_format_unpack_rgba(f, rgba, &m.tile[base], 1);
            for (unsigned c = 0; c < intr->def.num_components; ++c)
               dst.push_back(number(rgba[c], bits));
            return true;
         }

         for (unsigned c = 0; c < intr->def.num_components; ++c) {
            const uint8_t *at = &m.tile[base + c * desc->block.bits / 8];

            if (util_format_is_pure_integer(f)) {
               nir_const_value v = {};
               memcpy(&v, at, desc->block.bits / 8);
               dst.push_back(v);
            } else {
               float r[4];
               util_format_unpack_rgba(f, r, at, 1);
               dst.push_back(number(r[0], bits));
            }
         }
         return true;
      }

      case nir_intrinsic_store_local_pixel_agx: {
         ++m.stores;
         enum pipe_format f = nir_intrinsic_format(intr);
         const struct util_format_description *desc = util_format_description(f);
         unsigned comps = nir_src_num_components(intr->src[0]);
         unsigned mask = nir_intrinsic_write_mask(intr);

         EXPECT_TRUE(src[1][0].u16 & 1);
         if (m.dead)
            return true;

         float rgba[4] = {0, 0, 0, 1};
         for (unsigned c = 0; c < comps; ++c)
            rgba[c] = nir_const_value_as_float(src[0][c], bits);

         if (desc->nr_channels > 1) {
            uint8_t whole[16];
            util_format_pack_rgba(f, whole, rgba, 1);

            if ((mask & BITFIELD_MASK(comps)) == BITFIELD_MASK(comps)) {
               memcpy(&m.tile[base], whole, desc->block.bits / 8);
            } else {
               for (unsigned c = 0; c < 4; ++c) {
                  if (mask & BITFIELD_BIT(c)) {
                     EXPECT_EQ(desc->channel[c].size, 8);
                     unsigned at = desc->channel[c].shift / 8;
                     m.tile[base + at] = whole[at];
                  }
               }
            }
            return true;
         }

         for (unsigned c = 0; c < comps; ++c) {
            uint8_t *at = &m.tile[base + c * desc->block.bits / 8];
            if (!(mask & BITFIELD_BIT(c)))
               continue;

            if (util_format_is_pure_integer(f))
               memcpy(at, &src[0][c], desc->block.bits / 8);
            else
               util_format_pack_rgba(f, at, (float[4]){rgba[c], 0, 0, 1}, 1);
         }
         return true;
      }

      default:
         return false;
      }
   }

   static void run(nir_shader *s, machine &m)
   {
      nir_validate_shader(s, "to run");
      NirRun::run(nir_shader_get_entrypoint(s), 0, 0, ~0, 0, false,
                  [&](nir_intrinsic_instr *intr,
                      const std::vector<NirRun::value> &src,
                      NirRun::value &dst) {
                     return intrinsic(m, intr, src, dst);
                  });
   }

   unsigned ordinary()
   {
      return SPECIAL + pick(INPUTS - SPECIAL);
   }

   /* A colour the shader computes, past the blend constants' uniforms */
   nir_def *input(unsigned i, unsigned size)
   {
      nir_def *x = nir_load_preamble(b, 1, 32, .base = (int)(100 + 2 * i));
      return size == 16 ? nir_f2f16(b, x) : x;
   }

   /* One that may be NaN or an infinity (SPECIAL), clamped as a game's shader
    * does, or left to the target's clamp */
   nir_def *special(unsigned size, bool clamp)
   {
      nir_def *x = input(pick(SPECIAL), size);
      nir_def *y = input(pick(INPUTS), size);

      switch (pick(5)) {
      case 0:
         x = nir_fmul(b, x, y);
         break;
      case 1:
         x = nir_fsub(b, x, y);
         break;
      case 2:
         x = nir_fadd(b, nir_fmul(b, x, y), input(pick(INPUTS), size));
         break;
      case 3:
         x = nir_fneg(b, x);
         break;
      default:
         break;
      }

      return clamp ? nir_fsat(b, x) : x;
   }

   void store(unsigned loc, nir_def *value, unsigned comp, bool second = false)
   {
      unsigned n = value->num_components;
      struct nir_io_semantics sem = {};
      sem.location = FRAG_RESULT_DATA0 + loc;
      sem.num_slots = 1;
      sem.dual_source_blend_index = second;

      nir_intrinsic_instr *intr =
         nir_store_output(b, value, nir_imm_int(b, 0), .component = comp);
      nir_intrinsic_set_write_mask(intr, nir_component_mask(n));
      nir_intrinsic_set_io_semantics(intr, sem);
      nir_intrinsic_set_src_type(
         intr, (nir_alu_type)(nir_type_float | value->bit_size));
   }

   /* A colour with what the epilog knows of one: a channel another holds too,
    * zeros, an alpha of one; in one store or two, or some channels of it */
   void colour(unsigned loc, unsigned size, bool second = false,
               unsigned what = 0, bool clamped = false)
   {
      nir_def *c[4];
      for (unsigned i = 0; i < 4; ++i) {
         if ((what & OPTIMIZE) && pick(2)) {
            c[i] = special(size, !clamped || pick(2));
            continue;
         }

         switch (pick(8)) {
         case 0:
            c[i] = nir_imm_floatN_t(b, 0.0, size);
            break;
         case 1:
            c[i] = i ? c[pick(i)] : input(ordinary(), size);
            break;
         case 2:
            c[i] = i == 3 ? nir_imm_floatN_t(b, 1.0, size)
                          : input(SPECIAL, size);
            break;
         default:
            c[i] = nir_fmul(b, input(ordinary(), size),
                            input(ordinary(), size));
            break;
         }
      }

      if (pick(4) == 0) {
         u_foreach_bit(i, 1 + pick(14))
            store(loc, c[i], i, second);
      } else if (pick(4)) {
         store(loc, nir_vec(b, c, 4), 0, second);
      } else {
         store(loc, nir_vec(b, &c[2], 2), 2, second);
         store(loc, nir_vec(b, c, 2), 0, second);
      }
   }

   enum pipe_blendfactor factor(bool dual)
   {
      static const enum pipe_blendfactor f[] = {
         PIPE_BLENDFACTOR_ONE,           PIPE_BLENDFACTOR_ZERO,
         PIPE_BLENDFACTOR_SRC_ALPHA,     PIPE_BLENDFACTOR_INV_SRC_ALPHA,
         PIPE_BLENDFACTOR_SRC_COLOR,     PIPE_BLENDFACTOR_INV_SRC_COLOR,
         PIPE_BLENDFACTOR_DST_COLOR,     PIPE_BLENDFACTOR_INV_DST_COLOR,
         PIPE_BLENDFACTOR_DST_ALPHA,     PIPE_BLENDFACTOR_INV_DST_ALPHA,
         PIPE_BLENDFACTOR_CONST_COLOR,   PIPE_BLENDFACTOR_INV_CONST_ALPHA,
         PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
         PIPE_BLENDFACTOR_SRC1_COLOR,    PIPE_BLENDFACTOR_INV_SRC1_ALPHA,
         PIPE_BLENDFACTOR_INV_SRC1_COLOR,
      };
      return f[pick(dual ? ARRAY_SIZE(f) : ARRAY_SIZE(f) - 3)];
   }

   enum pipe_blend_func func()
   {
      static const enum pipe_blend_func f[] = {
         PIPE_BLEND_ADD, PIPE_BLEND_ADD, PIPE_BLEND_ADD, PIPE_BLEND_SUBTRACT,
         PIPE_BLEND_REVERSE_SUBTRACT, PIPE_BLEND_MIN, PIPE_BLEND_MAX,
      };
      return f[pick(ARRAY_SIZE(f))];
   }

   struct agx_blend_rt_key blend(bool dual, unsigned what = 0)
   {
      struct agx_blend_rt_key k = {};
      k.colormask = pick(3) ? 0xF : pick(16);

      if (what & ADVANCED) {
         unsigned op = PIPE_ADVANCED_BLEND_MULTIPLY +
                       pick(PIPE_ADVANCED_BLEND_HSL_LUMINOSITY -
                            PIPE_ADVANCED_BLEND_MULTIPLY + 1);

         k.advanced_blend = true;
         k.mode = agx_pack_blend_advanced(
            (enum pipe_advanced_blend_mode)op,
            (enum pipe_blend_overlap_mode)pick(3), pick(2), pick(2), false);
      } else if (pick(4) == 0 || (what & LOGIC)) {
         k.mode = agx_pack_blend_standard(
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
      } else {
         k.mode = agx_pack_blend_standard(func(), factor(dual), factor(dual),
                                          func(), factor(dual), factor(dual));
      }
      return k;
   }

   /* The main shader runs the depth tests, as the driver has it (hk) */
   static bool tests_in_main(nir_builder *b, nir_intrinsic_instr *intr, void *)
   {
      if (intr->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0xFF, intr->def.bit_size));
      return true;
   }

   static void lower_discards(nir_shader *s)
   {
      agx_nir_lower_sample_mask(s);
      nir_shader_intrinsics_pass(s, tests_in_main, nir_metadata_control_flow,
                                 NULL);
   }

   /* What the driver and the backend do to a part before its code, one-sample
    * targets' */
   static void optimize(nir_shader *s)
   {
      bool ahead = false, progress;
      unsigned records = 0, tested = 0;

      NIR_PASS(_, s, agx_nir_lower_tile_raw, 1);
      do {
         progress = false;
         NIR_PASS(progress, s, nir_opt_algebraic);
         NIR_PASS(progress, s, nir_opt_constant_folding);
         NIR_PASS(progress, s, nir_opt_dce);
      } while (progress);

      NIR_PASS(_, s, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(_, s, nir_lower_load_const_to_scalar);
      agx_optimize_nir(s, true, NULL, NULL, NULL, true, false, false, &ahead,
                       &records, NULL, &tested);
   }

   static bool near(float x, float y, float step)
   {
      if (std::isnan(x) || std::isnan(y) || std::isinf(x) || std::isinf(y))
         return (std::isnan(x) && std::isnan(y)) || x == y;

      return fabsf(x - y) <= step * MAX2(1.0f, fabsf(x));
   }

   /* A target's sample, but for the rounding: a step or so of its format */
   static void same(enum pipe_format f, const uint8_t *x, const uint8_t *y)
   {
      const struct util_format_description *desc = util_format_description(f);

      if (util_format_is_pure_integer(f)) {
         EXPECT_TRUE(!memcmp(x, y, desc->block.bits / 8));
         return;
      }

      float p[4], q[4];
      util_format_unpack_rgba(f, p, x, 1);
      util_format_unpack_rgba(f, q, y, 1);

      for (unsigned c = 0; c < desc->nr_channels; ++c) {
         unsigned bits = desc->channel[c].size;
         float step = 0.004f;

         if (desc->channel[c].type == UTIL_FORMAT_TYPE_FLOAT)
            step = bits < 16 ? 0.04f : 0.004f;
         else if (util_format_is_srgb(f) && c < 3)
            step = 0.0095f;
         else if (bits <= 8)
            step = 1.01f / BITFIELD_MASK(bits);

         EXPECT_TRUE(near(p[c], q[c], step))
            << desc->short_name << " channel " << c << ": " << p[c]
            << " with the epilog, " << q[c] << " in the main";
      }
   }

   /* The tile after the shader and its epilog, and after the shader with the
    * epilog's work in it */
   void check(struct agx_fs_epilog_key key, unsigned what = 0)
   {
      machine a;
      for (unsigned i = 0; i < ARRAY_SIZE(a.reg); ++i)
         a.reg[i] = 0x3000 + i;
      for (unsigned i = 0; i < ARRAY_SIZE(a.uniform); ++i)
         a.uniform[i] = (int)pick(4096) / 2048.0f - 0.5f;

      if (what & OPTIMIZE) {
         static const float any[SPECIAL] = {
            NAN, INFINITY, -INFINITY, -0.0f, 0.0f, 1.0f, -NAN, 65504.0f,
         };
         for (unsigned i = 0; i < SPECIAL; ++i)
            a.uniform[100 + 2 * i] = any[i];
      }

      struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout(
         key.rt_formats, ARRAY_SIZE(key.rt_formats), 1, true, true);

      memset(a.tile, 0xAA, sizeof(a.tile));
      for (unsigned rt = 0; rt < 8; ++rt) {
         if (key.rt_formats[rt] == PIPE_FORMAT_NONE)
            continue;

         float rgba[4];
         for (unsigned c = 0; c < 4; ++c)
            rgba[c] = pick(1024) / 1023.0f;

         /* As the format's own bytes, those of a target whose channels the
          * tile holds in another order aside */
         unsigned at = agx_tilebuffer_offset_B(&tib, rt);
         util_format_pack_rgba(key.rt_formats[rt], &a.tile[at], rgba, 1);
      }

      machine m = a, before = a;

      /* The epilog, linked with what it knows of the shader */
      nir_shader *with = nir_shader_clone(NULL, b->shader);
      struct agx_fs_epilog_link_info link = {};
      agx_nir_lower_discard_zs_emit(with);
      agx_nir_lower_fs_output_to_epilog(with, &link);
      lower_discards(with);
      key.link = link;

      nir_builder e =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                        "epilog");
      agx_nir_fs_epilog(&e, &key);
      if (what & OPTIMIZE) {
         optimize(with);
         optimize(e.shader);
      }
      run(with, a);
      run(e.shader, a);

      /* In the main shader */
      key.link = {};
      nir_shader *in = nir_shader_clone(NULL, b->shader);
      ASSERT_TRUE(agx_nir_lower_fs_colours_in_main(in, &key));
      agx_nir_lower_discard_zs_emit(in);
      lower_discards(in);
      if (what & OPTIMIZE)
         optimize(in);
      run(in, m);

      EXPECT_EQ(in->info.fs.uses_fbfetch_output,
                e.shader->info.fs.uses_fbfetch_output);
      EXPECT_FALSE(in->info.fs.uses_sample_shading);
      EXPECT_EQ(m.dead, a.dead);
      EXPECT_EQ(m.stores, a.stores);

      if (m.dead) {
         EXPECT_TRUE(!memcmp(m.tile, before.tile, sizeof(m.tile)));
         ++dead;
      }

      if (what & OPTIMIZE) {
         for (unsigned rt = 0; rt < 8; ++rt) {
            if (key.rt_formats[rt] != PIPE_FORMAT_NONE) {
               unsigned at = agx_tilebuffer_offset_B(&tib, rt);
               same(key.rt_formats[rt], &a.tile[at], &m.tile[at]);
            }
         }
      } else {
         EXPECT_EQ(m.loads, a.loads);
         EXPECT_TRUE(!memcmp(m.tile, a.tile, sizeof(a.tile)));
      }

      if (HasFailure()) {
         nir_print_shader(in, stderr);
         nir_print_shader(e.shader, stderr);
      }

      loads += m.loads;
      stores += m.stores;
      ralloc_free(with);
      ralloc_free(in);
      ralloc_free(e.shader);
   }

   /* As hk_compile_nir and hk_get_prolog_epilog compile a part */
   static struct agx_shader_info compile(nir_shader *s, bool epilog,
                                         bool ends = true)
   {
      struct agx_shader_key key = {};
      struct agx_shader_part part = {};

      key.dev.gpu_generation = 15;
      key.dev.soft_fault = true;
      key.fs.nr_samples = 1;
      key.no_stop = !ends;

      if (epilog) {
         key.secondary = true;
      } else {
         key.reserved_preamble = 256;
         key.has_scratch = true;
         key.promote_constants = true;
         key.fs.float_colour_exports = true;
      }

      s->info.io_lowered = true;
      agx_compile_shader_nir(s, &key, &part);
      free(part.binary);
      return part.info;
   }

   /* What agx_fast_link makes of the parts' facts, and the marks */
   struct told {
      struct agx_linked_shader linked = {};
      enum agx_pass_type type;
      bool left_out;
   };

   static told link(std::initializer_list<struct agx_shader_info> parts,
                    const struct agx_fs_epilog_key &key)
   {
      bool reads_tib = false, writes_sample_mask = false;
      told t;

      t.linked.no_op = true;
      for (const struct agx_shader_info &info : parts) {
         reads_tib |= info.reads_tib;
         writes_sample_mask |= info.writes_sample_mask;
         t.linked.writes_memory |= info.writes_memory;
         t.linked.no_op &= info.tag_write_disable;
      }

      /* agx_pack and agx_unpack are C's */
      struct AGX_FRAGMENT_CONTROL fc = {};
      fc.tag_write_disable = t.linked.no_op;
      fc.pass_type =
         agx_link_pass_type(reads_tib && !t.linked.no_op,
                            writes_sample_mask && !t.linked.no_op);
      AGX_FRAGMENT_CONTROL_pack((uint32_t *)&t.linked.fragment_control, &fc);

      t.left_out = agx_fs_link_marks(&t.linked, &key);

      AGX_FRAGMENT_CONTROL_unpack(
         NULL, (const uint8_t *)&t.linked.fragment_control, &fc);
      t.type = fc.pass_type;
      return t;
   }

   static void fill(uint8_t *tile, const struct agx_fs_epilog_key &key,
                    const struct agx_tilebuffer_layout &tib, float first)
   {
      memset(tile, 0xAA, 128);
      for (unsigned rt = 0; rt < 8; ++rt) {
         if (key.rt_formats[rt] == PIPE_FORMAT_NONE)
            continue;

         float rgba[4];
         for (unsigned c = 0; c < 4; ++c)
            rgba[c] = first + 0.0625f * c;

         util_format_pack_rgba(
            key.rt_formats[rt],
            &tile[agx_tilebuffer_offset_B((struct agx_tilebuffer_layout *)&tib,
                                          rt)],
            rgba, 1);
      }
   }

   /* The epilog's program and the main's alone: the pass type and the marks are
    * the same. And they are the truth of what the main's does to the tile. Under
    * an opaque or a punch-through draw the hardware drops the earlier work of
    * every component marked: none may show in the result. And it drops a draw's
    * own work once later ones cover all that it marked: it must have marked
    * every component it changes. */
   void check_marks(struct agx_fs_epilog_key key, bool memory)
   {
      nir_shader *with = nir_shader_clone(NULL, b->shader);
      nir_shader *in = nir_shader_clone(NULL, b->shader);

      /* What a draw's prolog adds */
      struct agx_shader_info prolog = {};
      prolog.writes_sample_mask = pick(8) == 0;
      prolog.writes_memory = pick(8) == 0;
      prolog.tag_write_disable =
         !prolog.writes_sample_mask && !prolog.writes_memory;

      with->info.writes_memory = in->info.writes_memory = memory;

      agx_nir_lower_discard_zs_emit(with);
      agx_nir_lower_fs_output_to_epilog(with, &key.link);
      lower_discards(with);
      struct agx_shader_info main = compile(with, false, false);
      typed_memcpy(key.link.colour_src, main.colour_src,
                   ARRAY_SIZE(main.colour_src));

      nir_builder e = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, NULL);
      agx_nir_fs_epilog(&e, &key);
      agx_preprocess_nir(e.shader);
      struct agx_shader_info epilog = compile(e.shader, true);
      told a = link({prolog, main, epilog}, key);

      /* The colour state alone, as at the compile (hk_colours_epilog) */
      struct agx_fs_epilog_key state = key;
      state.link = {};
      ASSERT_TRUE(agx_nir_lower_fs_colours_in_main(in, &state));
      agx_nir_lower_discard_zs_emit(in);
      lower_discards(in);

      struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout(
         key.rt_formats, ARRAY_SIZE(key.rt_formats), 1, true, true);
      machine m[2];
      uint8_t before[2][128];

      for (unsigned i = 0; i < ARRAY_SIZE(m[0].uniform); ++i)
         m[0].uniform[i] = m[1].uniform[i] = (int)pick(4096) / 2048.0f - 0.5f;

      for (unsigned i = 0; i < 2; ++i) {
         fill(m[i].tile, key, tib, i ? 0.625f : 0.125f);
         memcpy(before[i], m[i].tile, sizeof(before[i]));
         run(in, m[i]);
      }

      told t = link({prolog, compile(in, false)}, key);

      EXPECT_EQ(t.type, a.type);
      EXPECT_EQ(t.linked.tib_written, a.linked.tib_written);
      EXPECT_EQ(t.linked.no_op, a.linked.no_op);
      EXPECT_EQ(t.linked.writes_memory, a.linked.writes_memory);
      EXPECT_EQ(t.left_out, a.left_out);

      if (t.linked.no_op) {
         EXPECT_EQ(m[0].stores, 0);
      }

      bool hides = !t.linked.no_op && !(t.type & AGX_PASS_TYPE_TRANSLUCENT);

      for (unsigned rt = 0; rt < 8 && key.marks && !m[0].dead; ++rt) {
         enum pipe_format f = key.rt_formats[rt];
         if (f == PIPE_FORMAT_NONE)
            continue;

         unsigned at = agx_tilebuffer_offset_B(&tib, rt);
         float was[2][4], is[2][4];

         for (unsigned i = 0; i < 2; ++i) {
            util_format_unpack_rgba(f, was[i], &before[i][at], 1);
            util_format_unpack_rgba(f, is[i], &m[i].tile[at], 1);
         }

         for (unsigned c = 0; c < util_format_get_nr_components(f); ++c) {
            bool split;
            uint32_t unit = agx_tilebuffer_mark_units(
               &tib, BITFIELD_BIT(4 * rt + c), &split);
            bool marked = (t.linked.tib_written & unit) == unit;
            bool changed = memcmp(&was[0][c], &is[0][c], 4) ||
                           memcmp(&was[1][c], &is[1][c], 4);
            bool shows = memcmp(&is[0][c], &is[1][c], 4);

            EXPECT_TRUE(marked || !changed) << "target " << rt << "." << c;
            EXPECT_FALSE(hides && marked && shows) << "target " << rt << "." << c;
         }
      }

      if (HasFailure()) {
         nir_print_shader(b->shader, stderr);
         nir_print_shader(in, stderr);
         nir_print_shader(e.shader, stderr);
      }

      ++types[t.linked.no_op ? 4 : t.type];
      left_out += t.left_out;
      ralloc_free(with);
      ralloc_free(in);
      ralloc_free(e.shader);
   }

   static struct agx_fs_epilog_key over(enum pipe_format format)
   {
      struct agx_fs_epilog_key key = {};
      key.nr_samples = 1;
      key.g15 = true;
      for (unsigned i = 0; i < 8; ++i)
         key.remap[i] = i;

      key.rt_formats[0] = format;
      key.blend.rt[0].colormask = 0xF;
      key.blend.rt[0].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
      return key;
   }

   nir_builder _b, *b;
   std::mt19937 rng{1};
   unsigned loads = 0, stores = 0, dead = 0;

   /* check_marks: programs of each pass type, those with no work last, and the
    * opaque ones that leave colours out */
   unsigned types[5] = {}, left_out = 0;

   void rounds(unsigned count, unsigned what);
};

/* COUNT shaders over targets of random formats and states */
void
MainColours::rounds(unsigned count, unsigned what)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,     PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R11G11B10_FLOAT,    PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R16G16_FLOAT,       PIPE_FORMAT_R16_UNORM,
      PIPE_FORMAT_R32_FLOAT,          PIPE_FORMAT_R16G16_SNORM,
      PIPE_FORMAT_R8G8B8A8_UINT,      PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_R16G16_SINT,
   };

   for (unsigned round = 0; round < count && !HasFailure(); ++round) {
      ralloc_free(b->shader);
      begin();

      struct agx_fs_epilog_key key = {};
      key.nr_samples = 1;
      key.g15 = true;
      for (unsigned i = 0; i < 8; ++i)
         key.remap[i] = i;

      unsigned targets = 1 + pick(4);
      bool dual =
         targets == 1 && pick(3) == 0 && !(what & (LOGIC | ADVANCED));
      bool clamped = true;

      if (what & LOGIC) {
         key.blend.logicop_enable = true;
         key.blend.logicop_func = pick(16);
      }

      for (unsigned rt = 0; rt < targets; ++rt) {
         key.rt_formats[rt] =
            pick(6) ? formats[pick(ARRAY_SIZE(formats))] : PIPE_FORMAT_NONE;

         /* NIR's logic operation asserts on a signed one of under four channels,
          * the epilog's too */
         if ((what & LOGIC) && util_format_is_snorm(key.rt_formats[rt]))
            key.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_SNORM;

         key.blend.rt[rt] = blend(dual, what);
         clamped &= util_format_is_unorm(key.rt_formats[rt]) ||
                    util_format_is_srgb(key.rt_formats[rt]);

         /* An integer target is not blended (the API's rule) */
         if (util_format_is_pure_integer(key.rt_formats[rt])) {
            key.blend.rt[rt].advanced_blend = false;
            key.blend.rt[rt].mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
         }

         if (targets > 1 && pick(6) == 0)
            key.remap[rt] = (int)pick(targets + 1) - 1;
      }

      /* In a branch, or not */
      if ((what & DISCARD) && pick(4)) {
         bool branch = pick(2);

         if (branch)
            nir_push_if(b, nir_flt_imm(b, input(ordinary(), 32), 0.4));
         nir_demote_if(b, nir_flt_imm(b, input(ordinary(), 32), 0.4));
         if (branch)
            nir_pop_if(b, NULL);
         b->shader->info.fs.uses_discard = true;
      }

      /* A NaN counts in the shader as Direct3D's layers have it: a clamp's is
       * 0, whatever the blending makes of it after */
      if (what & OPTIMIZE)
         b->fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

      for (unsigned loc = 0; loc < targets; ++loc) {
         if (pick(8) || loc == targets - 1)
            colour(loc, pick(2) ? 32 : 16, false, what, clamped);
      }

      if (dual)
         colour(0, 32, true, what, clamped);

      SCOPED_TRACE(round);

      if (what & MARKS) {
         key.marks = pick(8);
         check_marks(key, pick(8) == 0);
      } else {
         key.marks = pick(2);
         check(key, what);
      }
   }

   if (what & MARKS)
      return;

   /* The rounds did blend */
   EXPECT_GT(loads, count / 3);
   EXPECT_GT(stores, count / 2);
   if (what & DISCARD) {
      EXPECT_GT(dead, count / 10);
   }
}

TEST_F(MainColours, Random)
{
   rounds(3000, 0);
}

TEST_F(MainColours, Discards)
{
   rounds(1000, DISCARD);
   rounds(1000, DISCARD | OPTIMIZE);
}

TEST_F(MainColours, LogicOperations)
{
   rounds(1000, LOGIC);
   rounds(1000, LOGIC | OPTIMIZE);
}

TEST_F(MainColours, AdvancedBlends)
{
   rounds(1000, ADVANCED);
}

/* A NaN clamped by the shader or by a normalized target is 0 in both */
TEST_F(MainColours, AnyNumberOptimized)
{
   rounds(3000, OPTIMIZE);
}

/* Blended or not, masked, a target left out, with a discard, with stores to
 * memory: what the hardware is told of the program with its colours in it is
 * what it is told of the one with an epilog, and it is true */
TEST_F(MainColours, TheMarksAreTheEpilogs)
{
   rounds(1500, MARKS);
   rounds(1500, MARKS | DISCARD);
   rounds(200, MARKS | LOGIC);
   rounds(200, MARKS | ADVANCED);

   EXPECT_GT(types[AGX_PASS_TYPE_OPAQUE], 100);
   EXPECT_GT(types[AGX_PASS_TYPE_TRANSLUCENT], 100);
   EXPECT_GT(types[AGX_PASS_TYPE_PUNCH_THROUGH], 30);
   EXPECT_GT(types[AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH], 100);
   EXPECT_GT(types[4], 10);
   EXPECT_GT(left_out, 30);
}

/* Opaque, and the hardware told so, with a target left out: Elden Ring's
 * G-buffer draws, and a sum that takes nothing of the tile */
TEST_F(MainColours, StaysOpaqueWithATargetLeftOut)
{
   struct agx_fs_epilog_key key = over(PIPE_FORMAT_R16G16B16A16_FLOAT);
   key.marks = true;
   key.rt_formats[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   key.blend.rt[1] = key.blend.rt[0];
   key.blend.rt[0].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

   colour(0, 32);
   nir_shader *in = nir_shader_clone(NULL, b->shader);
   ASSERT_TRUE(agx_nir_lower_fs_colours_in_main(in, &key));
   EXPECT_FALSE(in->info.fs.uses_fbfetch_output);
   ralloc_free(in);

   /* Not without the marks */
   key.marks = false;
   in = nir_shader_clone(NULL, b->shader);
   ASSERT_TRUE(agx_nir_lower_fs_colours_in_main(in, &key));
   EXPECT_TRUE(in->info.fs.uses_fbfetch_output);
   ralloc_free(in);

   key.marks = true;
   check_marks(key, false);
   EXPECT_EQ(left_out, 1);
}

/* The epilog stores a second colour to a target at location 1 too, and says so
 * in the marks: a shader with both is its own */
TEST_F(MainColours, LeavesASecondColourWithATargetAtItsLocation)
{
   struct agx_fs_epilog_key key = over(PIPE_FORMAT_R16G16B16A16_FLOAT);
   key.marks = true;
   key.rt_formats[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   key.blend.rt[1].colormask = 0xF;
   key.blend.rt[1].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   key.blend.rt[0].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC1_COLOR, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

   colour(0, 32);
   colour(0, 32, true);
   nir_shader *in = nir_shader_clone(NULL, b->shader);
   EXPECT_FALSE(agx_nir_lower_fs_colours_in_main(in, &key));
   ralloc_free(in);

   /* Masked, as DXVK masks what a shader leaves out, it is taken */
   key.blend.rt[1].colormask = 0;
   check_marks(key, false);
   EXPECT_EQ(left_out, 1);
}

TEST_F(MainColours, GamesPass)
{
   /* Cyberpunk 2077's: rgba16f, nothing, r8, each over */
   struct agx_fs_epilog_key key = over(PIPE_FORMAT_R16G16B16A16_FLOAT);
   key.rt_formats[2] = PIPE_FORMAT_R8_UNORM;
   key.blend.rt[2] = key.blend.rt[0];

   colour(0, 32);
   colour(2, 32);
   check(key);
   EXPECT_EQ(loads, 2);
   EXPECT_EQ(stores, 2);
}

TEST_F(MainColours, TheLoadsAreTheShaders)
{
   /* A target only stored is not loaded, one masked by its store neither */
   struct agx_fs_epilog_key key = over(PIPE_FORMAT_R16G16B16A16_FLOAT);
   EXPECT_TRUE(agx_fs_epilog_reads_target(&key, 0));
   EXPECT_FALSE(agx_fs_epilog_reads_target(&key, 1));

   key.blend.rt[0].colormask = 0;
   EXPECT_FALSE(agx_fs_epilog_reads_target(&key, 0));

   key.blend.rt[0].colormask = 0x7;
   key.remap[0] = -1;
   EXPECT_FALSE(agx_fs_epilog_reads_target(&key, 0));

   key.remap[0] = 0;
   key.blend.rt[0].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   EXPECT_FALSE(agx_fs_epilog_reads_target(&key, 0));

   colour(0, 32);
   check(key);
   EXPECT_EQ(loads, 0);
   EXPECT_EQ(stores, 1);

   /* No target takes the colour: nothing is left of it */
   key.rt_formats[0] = PIPE_FORMAT_NONE;
   check(key);
   EXPECT_EQ(loads, 0);
   EXPECT_EQ(stores, 1);

   nir_shader *in = nir_shader_clone(NULL, b->shader);
   EXPECT_TRUE(agx_nir_lower_fs_colours_in_main(in, &key));
   nir_foreach_instr(instr, nir_impl_last_block(nir_shader_get_entrypoint(in))) {
      EXPECT_FALSE(instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_store_output);
   }
   ralloc_free(in);
}

TEST_F(MainColours, LeavesOthers)
{
   struct agx_fs_epilog_key key = over(PIPE_FORMAT_R16G16B16A16_FLOAT);

   /* No colour */
   EXPECT_FALSE(agx_nir_lower_fs_colours_in_main(b->shader, &key));

   /* A colour written on one side of a branch */
   nir_push_if(b, nir_flt_imm(b, input(0, 32), 0.25));
   colour(0, 32);
   nir_pop_if(b, NULL);
   EXPECT_FALSE(agx_nir_lower_fs_colours_in_main(b->shader, &key));

   /* A channel written twice */
   ralloc_free(b->shader);
   begin();
   store(0, nir_vec4(b, input(0, 32), input(1, 32), input(2, 32), input(3, 32)),
         0);
   store(0, input(4, 32), 1);
   EXPECT_FALSE(agx_nir_lower_fs_colours_in_main(b->shader, &key));
   unsigned left = 0;
   nir_foreach_instr(instr, nir_impl_last_block(b->impl)) {
      left += instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_store_output;
   }
   EXPECT_EQ(left, 2);

   /* A location's channels of two sizes, in either order; of two locations,
    * each of its own, it is taken */
   for (unsigned wide = 0; wide < 2; ++wide) {
      ralloc_free(b->shader);
      begin();
      store(0, nir_vec2(b, input(0, wide ? 32 : 16), input(1, wide ? 32 : 16)),
            0);
      store(0, nir_vec2(b, input(2, wide ? 16 : 32), input(3, wide ? 16 : 32)),
            2);
      EXPECT_FALSE(agx_nir_lower_fs_colours_in_main(b->shader, &key));
   }

   ralloc_free(b->shader);
   begin();
   key.rt_formats[1] = key.rt_formats[0];
   key.blend.rt[1] = key.blend.rt[0];
   colour(0, 16);
   colour(1, 32);
   check(key);
}

TEST_F(MainColours, MissingChannelsAreZero)
{
   /* Any channels but all of a target that is not blended, optimized */
   for (unsigned written = 1; written < 0xF; ++written) {
      struct agx_fs_epilog_key key = over(PIPE_FORMAT_R16G16B16A16_FLOAT);
      key.blend.rt[0].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

      ralloc_free(b->shader);
      begin();
      u_foreach_bit(c, written)
         store(0, input(SPECIAL + c, 16), c);

      machine m;
      for (unsigned i = 0; i < ARRAY_SIZE(m.uniform); ++i)
         m.uniform[i] = 1.0f;
      memset(m.tile, 0xAA, sizeof(m.tile));

      ASSERT_TRUE(agx_nir_lower_fs_colours_in_main(b->shader, &key));
      lower_discards(b->shader);
      optimize(b->shader);
      run(b->shader, m);

      uint16_t half[4];
      memcpy(half, m.tile, sizeof(half));
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_EQ(half[c], (written & BITFIELD_BIT(c)) ? 0x3C00 : 0) << written;
   }
}

TEST_F(MainColours, FullTile)
{
   /* Eight 16 B targets, 128 B a sample: none is spilled */
   struct agx_fs_epilog_key key = over(PIPE_FORMAT_R32G32B32A32_FLOAT);

   for (unsigned rt = 0; rt < 8; ++rt) {
      key.rt_formats[rt] = key.rt_formats[0];
      key.blend.rt[rt] = key.blend.rt[0];
      colour(rt, 32);
   }

   check(key);
   EXPECT_EQ(loads, 8);
}

/* A main shader without control flow may leave a colour in r0. An epilog that
 * has some holds r0's lower half throughout, for the nesting counter.
 */
TEST_F(MainColours, AColourInR0WithABranchInTheEpilog)
{
   for (unsigned size = 16; size <= 32; size += 16) {
      for (int half = 0; half < 32 / (int)size; ++half) {
         nir_builder e = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, NULL);

         nir_def *colour = nir_load_exported_agx(&e, 1, size, .base = half);
         nir_def *other = nir_load_exported_agx(&e, 1, 32, .base = 8);
         nir_def *address = nir_pack_64_2x32_split(
            &e, nir_load_exported_agx(&e, 1, 32, .base = 10),
            nir_load_exported_agx(&e, 1, 32, .base = 12));

         nir_push_if(&e, nir_ine_imm(&e, other, 0));
         {
            nir_store_agx(&e, nir_u2u32(&e, colour), address, nir_imm_int(&e, 0),
                          .format = PIPE_FORMAT_R32_UINT);
         }
         nir_pop_if(&e, NULL);

         agx_preprocess_nir(e.shader);
         compile(e.shader, true);
      }
   }
}
