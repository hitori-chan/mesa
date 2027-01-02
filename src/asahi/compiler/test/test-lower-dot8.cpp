/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <random>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "nir-run.h"

/* agx_nir_lower_dot8: a shader's sums are worked out by NIR's own definition of
 * the dot products and again from what the pass leaves, and must be the same
 * bits. */
class LowerDot8 : public testing::Test {
 protected:
   LowerDot8()
   {
      glsl_type_singleton_init_or_ref();
      init();
   }

   ~LowerDot8()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "dot8");
      b = &_b;
   }

   void again()
   {
      ralloc_free(b->shader);
      init();
   }

   /* A word nothing folds: it is read from the invocation, as x ^ own */
   nir_def *word(uint32_t x)
   {
      nir_def *own = nir_unit_test_divergent_input(b, 1, 32, .base = 0);
      return nir_ixor(b, own, nir_imm_int(b, x ^ OWN));
   }

   std::vector<uint32_t> outputs()
   {
      return NirRun::run(b->impl, 0, OWN).outputs;
   }

   void check()
   {
      nir_validate_shader(b->shader, "before");
      std::vector<uint32_t> before = outputs();

      ASSERT_TRUE(agx_nir_lower_dot8(b->shader));
      nir_validate_shader(b->shader, "after");
      nir_opt_dce(b->shader);

      EXPECT_EQ(outputs(), before);
      EXPECT_EQ(count(nir_op_sdot_4x8_iadd) + count(nir_op_udot_4x8_uadd) +
                   count(nir_op_sudot_4x8_iadd),
                0u);

      /* What another pass may fold or flush must not change it either */
      nir_opt_algebraic(b->shader);
      nir_opt_constant_folding(b->shader);
      nir_opt_cse(b->shader);
      nir_opt_algebraic_late(b->shader);
      nir_opt_dce(b->shader);
      EXPECT_EQ(outputs(), before);
   }

   unsigned count(nir_op op)
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
         }
      }
      return n;
   }

   static constexpr uint32_t OWN = 0x5a3c96e1;
   static constexpr nir_op OPS[] = {
      nir_op_sdot_4x8_iadd,
      nir_op_udot_4x8_uadd,
      nir_op_sudot_4x8_iadd,
   };

   nir_builder _b;
   nir_builder *b;
};

/* Each pair of bytes, in each place, by each op */
TEST_F(LowerDot8, EveryPair)
{
   for (nir_op op : OPS) {
      for (unsigned x = 0; x < 256; ++x) {
         again();
         for (unsigned y = 0; y < 256; ++y) {
            unsigned at = 8 * ((x + y) % 4);
            nir_unit_test_output(
               b, nir_build_alu3(b, op, word(x << at), word(y << at),
                                 nir_imm_int(b, 0)));
         }
         check();
         if (HasFailure())
            return;
      }
   }
}

TEST_F(LowerDot8, Extremes)
{
   const uint32_t words[] = {0, ~0u, 0x80808080, 0x7f7f7f7f, 0x01010101,
                             0x80ff7f00};
   const uint32_t sums[] = {0, 1, ~0u, 0x7fffffff, 0x80000000, 0xcc000000,
                            0x33400000};

   for (nir_op op : OPS) {
      again();
      for (uint32_t x : words) {
         for (uint32_t y : words) {
            for (uint32_t z : sums) {
               nir_unit_test_output(
                  b, nir_build_alu3(b, op, word(x), word(y), word(z)));
            }
         }
      }
      check();
   }
}

/* Runs longer than a float's sum may be, of the largest products either way */
TEST_F(LowerDot8, LongRuns)
{
   const uint32_t words[][2] = {{0x80808080, 0x80808080},
                                {0x80808080, 0x7f7f7f7f},
                                {0x80808080, ~0u},
                                {~0u, ~0u}};

   for (nir_op op : OPS) {
      for (auto &w : words) {
         again();
         nir_def *sum = word(0x12345678);
         for (unsigned i = 0; i < 150; ++i) {
            sum = nir_build_alu3(b, op, word(w[0]), word(w[1]), sum);
            nir_unit_test_output(b, sum);
         }
         check();
      }
   }
}

/* The sums that saturate reach the pass as sums from zero */
TEST_F(LowerDot8, Saturating)
{
   const uint32_t words[][2] = {{0x80808080, 0x80808080},
                                {0x80808080, 0x7f7f7f7f},
                                {0x80808080, ~0u},
                                {~0u, ~0u}};
   const uint32_t sums[] = {0, 1, ~0u, 0x7fffffff, 0x80000000, 0x7fff8000,
                            0x80008000, 0xffff8000};

   for (nir_op op : {nir_op_sdot_4x8_iadd_sat, nir_op_udot_4x8_uadd_sat,
                     nir_op_sudot_4x8_iadd_sat}) {
      again();
      for (auto &w : words) {
         for (uint32_t z : sums) {
            nir_unit_test_output(
               b, nir_build_alu3(b, op, word(w[0]), word(w[1]), word(z)));
         }
      }

      std::vector<uint32_t> before = outputs();
      nir_opt_algebraic(b->shader);
      nir_opt_dce(b->shader);
      EXPECT_EQ(count(op), 0u);
      EXPECT_EQ(outputs(), before);
      check();
   }
}

/* A word known, on either side, and the sum */
TEST_F(LowerDot8, Constants)
{
   for (nir_op op : OPS) {
      again();
      for (uint32_t k : {0x80ff7f01u, 0x80808080u, ~0u}) {
         nir_def *c = nir_imm_int(b, k), *w = word(0x7f80ff02);
         nir_unit_test_output(b, nir_build_alu3(b, op, c, w, word(7)));
         nir_unit_test_output(b, nir_build_alu3(b, op, w, c, c));
         nir_unit_test_output(b, nir_build_alu3(b, op, c, c, w));
      }
      check();
   }
}

/* Vectors, each source in an order of its own, in a run */
TEST_F(LowerDot8, Vectors)
{
   for (nir_op op : OPS) {
      again();
      nir_def *x = nir_vec4(b, word(0x80ff7f01), word(0x01020304), word(~0u),
                            word(0x80808080));
      nir_def *y = nir_vec4(b, word(0x7f80ff02), word(0xfffefdfc),
                            word(0x10), word(0x81828384));
      nir_def *sum = nir_vec4(b, word(1), word(~0u), word(0x80000000),
                              word(77));

      for (unsigned i = 0; i < 5; ++i) {
         sum = nir_build_alu3(b, op, x, y, sum);
         nir_alu_instr *alu = nir_def_as_alu(sum);
         for (unsigned c = 0; c < 4; ++c) {
            alu->src[0].swizzle[c] = (c + i) % 4;
            alu->src[1].swizzle[c] = 3 - c;
            alu->src[2].swizzle[c] = i == 3 ? (c ^ 1) : c;
         }
         for (unsigned c = 0; c < 4; ++c)
            nir_unit_test_output(b, nir_channel(b, sum, c));
      }
      check();
   }
}

/* A run ends in one integer: no multiply of integers, one addition besides the
 * start's */
TEST_F(LowerDot8, OneInteger)
{
   nir_def *sum = word(3);
   for (unsigned i = 0; i < 10; ++i)
      sum = nir_sdot_4x8_iadd(b, word(i * 77), word(~i), sum);
   nir_unit_test_output(b, sum);
   check();

   EXPECT_EQ(count(nir_op_ffma), 40u);
   EXPECT_EQ(count(nir_op_imul), 0u);
   EXPECT_EQ(count(nir_op_iadd), 2u);
}

/* A sum that another reads too is right for both */
TEST_F(LowerDot8, SharedSum)
{
   nir_def *one = nir_sdot_4x8_iadd(b, word(0x80017fff), word(0x10203040),
                                    word(5));
   nir_unit_test_output(b, nir_sdot_4x8_iadd(b, word(1), word(2), one));
   nir_unit_test_output(b, nir_udot_4x8_uadd(b, word(~0u), word(~0u), one));
   nir_unit_test_output(b, nir_ixor(b, one, nir_imm_int(b, 7)));
   check();
}

/* A sum from before a loop, and one around it */
TEST_F(LowerDot8, Loop)
{
   nir_variable *sum = nir_local_variable_create(b->impl, glsl_uint_type(), "");
   nir_variable *n = nir_local_variable_create(b->impl, glsl_uint_type(), "");
   nir_def *first = nir_sdot_4x8_iadd(b, word(0x80808080), word(0x81818181),
                                      word(9));
   nir_store_var(b, sum, first, 1);
   nir_store_var(b, n, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, n);
      nir_break_if(b, nir_uge_imm(b, i, 100));
      nir_def *w = nir_ixor(b, word(0x80808080), i);
      nir_store_var(b, sum,
                    nir_sdot_4x8_iadd(b, w, w, nir_load_var(b, sum)), 1);
      nir_unit_test_output(b, nir_sdot_4x8_iadd(b, w, w, first));
      nir_store_var(b, n, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, NULL);
   nir_unit_test_output(b, nir_load_var(b, sum));
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_dce(b->shader);
   check();
}

TEST_F(LowerDot8, Random)
{
   std::mt19937 rng(1);

   for (unsigned n = 0; n < 300; ++n) {
      again();
      std::vector<nir_def *> sums = {word(rng())};
      for (unsigned i = 0; i < 40; ++i) {
         nir_def *sum = nir_build_alu3(b, OPS[rng() % 3], word(rng()),
                                       word(rng()), sums[rng() % sums.size()]);
         sums.push_back(sum);
         nir_unit_test_output(b, sum);
      }
      check();
   }
}
