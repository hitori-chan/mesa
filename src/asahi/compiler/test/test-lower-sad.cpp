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

/* agx_nir_lower_sad: a shader's sums are worked out as it was written and again
 * from what the pass leaves, and must be the same bits. */
/* What the invocation reads */
static constexpr uint32_t OWN = 0x5a3c96e1;

class LowerSad : public testing::Test {
 protected:
   LowerSad()
   {
      glsl_type_singleton_init_or_ref();
      init();
   }

   ~LowerSad()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "sad");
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

   /* The word `bytes` bytes into a pair, as D3D's msad4 makes it */
   nir_def *funnel(nir_def *lo, nir_def *hi, unsigned bytes)
   {
      if (bytes == 0)
         return lo;

      return nir_ior(b, nir_ushr_imm(b, lo, 8 * bytes),
                     nir_ishl_imm(b, hi, 32 - 8 * bytes));
   }

   /* Byte i of a word, in each way a shader writes it */
   nir_def *byte(nir_def *x, unsigned i, unsigned way = 0)
   {
      if (way % 3 == 0)
         return nir_ubitfield_extract_imm(b, x, 8 * i, 8);
      else if (way % 3 == 1 && i < 3)
         return nir_iand_imm(b, nir_ushr_imm(b, x, 8 * i), 0xff);
      else if (way % 3 == 1)
         return nir_ushr_imm(b, x, 24);
      else
         return nir_iand_imm(b,
                             nir_extract_u16(b, nir_ushr_imm(b, x, 8 * (i & 1)),
                                             nir_imm_int(b, i / 2)),
                             0xff);
   }

   nir_def *difference(nir_def *x, nir_def *y, unsigned way = 0)
   {
      switch (way % 4) {
      case 0:
         return nir_iabs(b, nir_iadd(b, x, nir_ineg(b, y)));
      case 1:
         return nir_iabs(b, nir_isub(b, x, y));
      case 2:
         return nir_iabs(b, nir_iadd(b, nir_ineg(b, x), y));
      default: {
         nir_def *d = nir_isub(b, x, y);
         return nir_imax(b, nir_ineg(b, d), d);
      }
      }
   }

   /* The sum of four differences, in each order, those of 0 in x left out as
    * D3D's msad4 leaves them if masked */
   nir_def *sad(nir_def *x, nir_def *y, nir_def *sum, bool masked = false,
                unsigned way = 0)
   {
      nir_def *own = NULL;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *r = byte(x, i, way), *s = byte(y, i, way);
         nir_def *d = difference(r, s, way);
         if (masked)
            d = nir_bcsel(b, nir_ieq_imm(b, r, 0), nir_imm_int(b, 0), d);

         if (way & 1)
            sum = nir_iadd(b, sum, d);
         else
            own = own ? nir_iadd(b, d, own) : d;
      }

      return own ? nir_iadd(b, sum, own) : sum;
   }

   std::vector<uint32_t> outputs()
   {
      return NirRun::run(b->impl, 0, OWN).outputs;
   }

   void cleanup()
   {
      bool progress;
      do {
         progress = nir_opt_algebraic(b->shader);
         progress |= nir_opt_constant_folding(b->shader);
         progress |= nir_opt_cse(b->shader);
         progress |= nir_opt_dce(b->shader);
      } while (progress);
   }

   void check(bool lowers = true)
   {
      nir_validate_shader(b->shader, "before");
      std::vector<uint32_t> before = outputs();

      ASSERT_EQ(agx_nir_lower_sad(b->shader), lowers);
      nir_validate_shader(b->shader, "after");
      nir_opt_dce(b->shader);

      EXPECT_EQ(outputs(), before);
      if (lowers) {
         EXPECT_EQ(count(nir_op_iabs) + count(nir_op_imax), 0u);
      }

      /* What another pass may fold or flush must not change it either */
      cleanup();
      EXPECT_EQ(outputs(), before);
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

   nir_builder _b;
   nir_builder *b;
};

/* Each pair of bytes, in one place or another */
TEST_F(LowerSad, EveryPair)
{
   for (unsigned x = 0; x < 256; ++x) {
      for (bool masked : {false, true}) {
         again();
         for (unsigned y = 0; y < 256; y += 4) {
            unsigned turn = 8 * ((x + y / 4) % 4);
            uint32_t bytes = (y + 0x03020100) + y * 0x01010100;

            nir_unit_test_output(
               b, sad(word(x * 0x01010101),
                      word(turn ? bytes << turn | bytes >> (32 - turn) : bytes),
                      nir_imm_int(b, 0), masked, y / 4));
         }
         check();
         if (HasFailure())
            return;
      }
   }
}

TEST_F(LowerSad, Extremes)
{
   const uint32_t words[] = {0,          ~0u,        0x80808080, 0x01010101,
                             0x00ff00ff, 0xff00ff00, 0x80ff7f00, 0x000000ff};
   const uint32_t sums[] = {0,          1,          ~0u,       0x7fffffff,
                            0x80000000, 0xc1000000, 0x3f000000};

   for (uint32_t x : words) {
      for (uint32_t y : words) {
         for (uint32_t z : sums)
            nir_unit_test_output(b, sad(word(x), word(y), word(z), x & 1, z));
      }
   }
   check();
}

/* A run longer than a float's sum may be, of the largest differences: read
 * every 64 of them, so that it is many trees */
TEST_F(LowerSad, LongRun)
{
   nir_def *sum = word(0x12345678), *x = word(~0u), *y = word(0);
   for (unsigned i = 0; i < 8300; ++i) {
      sum = sad(x, y, sum, false, 1);
      if (i % 64 == 0)
         nir_unit_test_output(b, sum);
   }
   nir_unit_test_output(b, sum);

   check();
   EXPECT_EQ(outputs().back(), 0x12345678u + 8300 * 1020);
}

/* The last sum that a float's bits count, and the next */
TEST_F(LowerSad, TheBound)
{
   const unsigned most = 0x7fffff / 1020;

   for (unsigned n : {most, most + 1}) {
      again();
      nir_def *sum = nir_imm_int(b, 0), *x = word(~0u), *y = word(0);
      for (unsigned i = 0; i < n; ++i) {
         sum = sad(x, y, sum, false, 1);
         if (i == n / 2)
            nir_unit_test_output(b, sum);
      }
      nir_unit_test_output(b, sum);
      check();
      EXPECT_EQ(outputs()[1], n * 1020);
      EXPECT_EQ(count(nir_op_iadd), n > most ? 3u : 2u);
   }
}

/* msad4: one word against the four that start in a pair's first. Each word is
 * split once, by one shift, and the shifts that lined them up are gone. */
TEST_F(LowerSad, Msad4)
{
   nir_def *sum[4];
   for (unsigned i = 0; i < 4; ++i)
      sum[i] = nir_imm_int(b, 0);

   for (unsigned row = 0; row < 8; ++row) {
      nir_def *ref = word(0x00ff3781 * (row + 1));
      nir_def *s[3] = {word(0xfe7f01d3 * (row + 3)), word(0x0a80ff00 ^ row),
                       word(0x13579bdf * (row + 5))};

      for (unsigned half = 0; half < 2; ++half) {
         for (unsigned i = 0; i < 4; ++i) {
            sum[i] = sad(ref, funnel(s[half], s[half + 1], i), sum[i], true);
         }
      }
   }

   for (unsigned i = 0; i < 4; ++i)
      nir_unit_test_output(b, sum[i]);

   check();
   EXPECT_EQ(count(nir_op_ushr), 8u * 4);
   EXPECT_EQ(count(nir_op_ishl), 0u);
   EXPECT_EQ(count(nir_op_ubitfield_extract), 0u);
   EXPECT_EQ(count(nir_op_ffma), 8u * 2 * 4 * 4);
   EXPECT_EQ(count(nir_op_b2f32), 8u * 4);
   EXPECT_EQ(count(nir_op_iadd), 4u);

   /* None that agx_nir_lower_ffma32_exact_g15 takes */
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ffma) {
            EXPECT_NE(nir_instr_as_alu(instr)->fp_math_ctrl & nir_fp_exact,
                      nir_fp_exact);
         }
      }
   }
}

/* Words put together every way the pass looks through, and some it does not */
TEST_F(LowerSad, MovedBytes)
{
   std::mt19937 rng(2);

   for (unsigned n = 0; n < 400; ++n) {
      again();
      std::vector<nir_def *> w = {word(rng()), word(rng()),
                                  word(rng() & 0x00ff00ff), word(0),
                                  nir_imm_int(b, rng() & 0xff00ffff)};
      auto any = [&] { return w[rng() % w.size()]; };

      for (unsigned i = 0; i < 24; ++i) {
         const uint32_t masks[] = {0xff,       0xff00,     0xffff0000,
                                   0xff00ff00, 0x0ff0ffff, 0};
         unsigned k = rng() % 8 ? 8 * (rng() % 5) : rng() % 64;

         switch (rng() % 7) {
         case 0:
            w.push_back(nir_ushr(b, any(), nir_imm_int(b, k)));
            break;
         case 1:
            w.push_back(nir_ishl(b, any(), nir_imm_int(b, k)));
            break;
         case 2:
            w.push_back(nir_ior(b, any(), any()));
            break;
         case 3:
            w.push_back(nir_iand(b, nir_imm_int(b, masks[rng() % 6]), any()));
            break;
         case 4:
            w.push_back(nir_extract_u16(b, any(), nir_imm_int(b, rng() % 2)));
            break;
         case 5:
            w.push_back(funnel(any(), any(), rng() % 4));
            break;
         case 6:
            k = 8 * (rng() % 4);
            w.push_back(nir_ubitfield_extract_imm(b, any(), k,
                                                  8 * (rng() % (5 - k / 8))));
            break;
         }
      }

      nir_def *sum = word(rng());
      for (unsigned i = 0; i < 24; ++i) {
         sum = sad(any(), any(), sum, rng() & 1, rng());
         if (rng() & 1)
            nir_unit_test_output(b, sum);
      }
      nir_unit_test_output(b, sum);
      check();
      if (HasFailure())
         return;
   }
}

TEST_F(LowerSad, Constants)
{
   for (uint32_t k : {0x80ff7f01u, 0x00800080u, ~0u, 0u}) {
      nir_def *c = nir_imm_int(b, k), *w = word(0x7f80ff02);
      nir_unit_test_output(b, sad(c, w, word(7), true));
      nir_unit_test_output(b, sad(w, c, c, false));
      nir_unit_test_output(b, sad(c, c, w, true));
   }
   check();
}

/* A sum that others read too, and sums of sums */
TEST_F(LowerSad, SharedSum)
{
   nir_def *one = sad(word(0x80017fff), word(0x10203040), word(5));
   nir_def *two = sad(word(1), word(2), one);
   nir_unit_test_output(b, two);
   nir_unit_test_output(b, sad(word(~0u), word(0), one));
   nir_unit_test_output(b, sad(word(~0u), word(0), nir_iadd(b, one, two)));
   nir_unit_test_output(b, nir_ixor(b, one, nir_imm_int(b, 7)));
   check();
}

/* A sum whose start comes after the first of what is added to it */
TEST_F(LowerSad, LateStart)
{
   nir_def *x = word(0x80017fff), *y = word(0x10ff3040);
   nir_def *early = nir_iadd(b, difference(byte(x, 0), byte(y, 0)),
                             difference(byte(x, 1), byte(y, 1)));
   nir_def *start = sad(y, word(0x01800733), word(5));
   nir_unit_test_output(b, start);
   nir_def *late = difference(byte(x, 2), byte(y, 2));
   nir_unit_test_output(b, nir_iadd(b, nir_iadd(b, early, late), start));
   check();
}

/* What is no byte stays an integer */
TEST_F(LowerSad, NoBytes)
{
   nir_def *x = word(0x80017fff), *y = word(0x10ff3040), *sum = word(3);
   for (unsigned i = 0; i < 3; ++i) {
      sum = nir_iadd(
         b, sum,
         difference(nir_ubitfield_extract_imm(b, x, 8 * i, 9), byte(y, i)));
      sum = nir_iadd(b, sum,
                     difference(nir_ubitfield_extract_imm(b, x, i + 1, 8),
                                nir_iand_imm(b, y, 0x1ff)));
   }
   nir_unit_test_output(b, sum);
   check(false);
}

/* A sum from before a loop, one around it, and one that an if may add to */
TEST_F(LowerSad, ControlFlow)
{
   nir_variable *sum = nir_local_variable_create(b->impl, glsl_uint_type(), "");
   nir_variable *n = nir_local_variable_create(b->impl, glsl_uint_type(), "");
   nir_def *pair[2] = {word(0x80808080), word(0x00ff17c3)};
   nir_def *first = sad(word(0x80008080), pair[0], word(9));
   nir_store_var(b, sum, first, 1);
   nir_store_var(b, n, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, n);
      nir_break_if(b, nir_uge_imm(b, i, 100));
      nir_def *w = nir_ixor(b, word(0x80808080), i);

      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, i, 1), 0));
      {
         nir_store_var(
            b, sum,
            sad(w, funnel(pair[0], pair[1], 1), nir_load_var(b, sum), true), 1);
      }
      nir_pop_if(b, NULL);

      nir_store_var(
         b, sum, sad(w, funnel(pair[0], pair[1], 3), nir_load_var(b, sum)), 1);
      nir_unit_test_output(b, sad(w, i, first));
      nir_store_var(b, n, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, NULL);
   nir_unit_test_output(b, nir_load_var(b, sum));
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_dce(b->shader);
   check();
}

/* A search's loop over the rows of a block: the sums go round as floats where
 * the loop's passes cannot take them past what a float's bits count, and start
 * from any integer */
TEST_F(LowerSad, Carried)
{
   const unsigned fits = 0x7fffff / (2 * 1020);

   for (unsigned passes : {8u, fits, fits + 1}) {
      for (bool test_first : {false, true}) {
         again();
         nir_variable *sum[2], *n;
         n = nir_local_variable_create(b->impl, glsl_uint_type(), "");
         nir_store_var(b, n, nir_imm_int(b, 0), 1);
         for (unsigned i = 0; i < 2; ++i) {
            sum[i] = nir_local_variable_create(b->impl, glsl_uint_type(), "");
            nir_store_var(b, sum[i], i ? word(0xfffffff0) : nir_imm_int(b, 0),
                          1);
         }

         nir_def *x = word(~0u), *y = word(0x00000100);
         nir_push_loop(b);
         {
            nir_def *i = nir_load_var(b, n);
            if (test_first)
               nir_break_if(b, nir_uge_imm(b, i, passes));

            for (unsigned k = 0; k < 2; ++k) {
               nir_def *s = nir_load_var(b, sum[k]);
               s = sad(x, y, s, k, 1);
               s = sad(x, nir_iand_imm(b, i, 0xff), s, false, 1);
               nir_store_var(b, sum[k], s, 1);
            }

            i = nir_iadd_imm(b, i, 1);
            nir_store_var(b, n, i, 1);
            if (!test_first)
               nir_break_if(b, nir_uge_imm(b, i, passes));
         }
         nir_pop_loop(b, NULL);

         for (unsigned k = 0; k < 2; ++k)
            nir_unit_test_output(b, nir_load_var(b, sum[k]));

         nir_lower_vars_to_ssa(b->shader);
         nir_opt_copy_prop(b->shader);
         nir_opt_dce(b->shader);
         check();

         /* The counter's, and one for each sum behind the loop */
         if (!test_first && passes == 8) {
            EXPECT_EQ(count(nir_op_iadd), 1u + 2 + 1);
         }
         if (HasFailure())
            return;
      }
   }
}

/* What a loop adds to a sum besides: an index, a constant, a field of a word, a
 * word, another sum. And a sum that goes round two loops, one in the other. */
TEST_F(LowerSad, OtherAddends)
{
   for (unsigned what = 0; what < 6; ++what) {
      for (bool nested : {false, true}) {
         again();
         nir_variable *sum[2], *n[2];
         for (unsigned i = 0; i < 2; ++i) {
            sum[i] = nir_local_variable_create(b->impl, glsl_uint_type(), "");
            n[i] = nir_local_variable_create(b->impl, glsl_uint_type(), "");
            nir_store_var(b, sum[i], word(100 * i), 1);
            nir_store_var(b, n[i], nir_imm_int(b, 0), 1);
         }

         nir_def *x = word(0x10c3ff00), *y = word(0x80017fff);
         if (nested) {
            nir_push_loop(b);
            nir_store_var(b, n[0], nir_imm_int(b, 0), 1);
         }
         nir_push_loop(b);
         {
            nir_def *i = nir_load_var(b, n[0]);
            nir_def *more[] = {NULL,
                               i,
                               nir_imm_int(b, 3),
                               nir_ubitfield_extract_imm(b, y, 0, 9),
                               x,
                               nir_load_var(b, sum[1])};
            nir_def *s = nir_load_var(b, sum[0]);
            if (more[what])
               s = nir_iadd(b, s, more[what]);

            s = sad(x, nir_ixor(b, y, i), s, false, 1);
            nir_store_var(b, sum[0], s, 1);

            /* One that reads the other */
            nir_store_var(b, sum[1],
                          sad(y, i, nir_iadd(b, nir_load_var(b, sum[1]), s)),
                          1);

            i = nir_iadd_imm(b, i, 1);
            nir_store_var(b, n[0], i, 1);
            nir_break_if(b, nir_uge_imm(b, i, 8));
         }
         nir_pop_loop(b, NULL);
         if (nested) {
            nir_def *i = nir_iadd_imm(b, nir_load_var(b, n[1]), 1);
            nir_store_var(b, n[1], i, 1);
            nir_break_if(b, nir_uge_imm(b, i, 5));
            nir_pop_loop(b, NULL);
         }

         for (unsigned i = 0; i < 2; ++i)
            nir_unit_test_output(b, nir_load_var(b, sum[i]));

         nir_lower_vars_to_ssa(b->shader);
         nir_opt_copy_prop(b->shader);
         nir_opt_dce(b->shader);
         SCOPED_TRACE(what);
         check();
      }
   }
}

TEST_F(LowerSad, Random)
{
   std::mt19937 rng(1);

   for (unsigned n = 0; n < 300; ++n) {
      again();
      std::vector<nir_def *> sums = {word(rng())};
      for (unsigned i = 0; i < 40; ++i) {
         nir_def *sum = sad(word(rng()), word(rng()), sums[rng() % sums.size()],
                            rng() & 1, rng());
         sums.push_back(sum);
         if (rng() & 1)
            nir_unit_test_output(b, sum);
      }
      nir_unit_test_output(b, sums.back());
      check();
      if (HasFailure())
         return;
   }
}

/* Random programs of sums: trees of any shape of differences, of what is none
 * and of other sums, in loops and ifs, read there and behind them */
class RandomSad : public LowerSad {
 protected:
   /* What a place in the program can read */
   struct scope {
      std::vector<nir_def *> words, differences, values;
      unsigned loops = 0;
   };

   bool one_in(unsigned n)
   {
      return rng() % n == 0;
   }

   template <typename T> T any(const std::vector<T> &v)
   {
      return v[rng() % v.size()];
   }

   virtual nir_def *source(const scope &in)
   {
      return any(in.words);
   }

   nir_def *random_difference(scope &in)
   {
      if (!in.differences.empty() && one_in(4))
         return any(in.differences);

      unsigned i = rng() % 4, way = rng();
      nir_def *x = byte(source(in), i, way), *y = byte(source(in), rng() % 4);
      nir_def *d = difference(x, y, way / 16);
      if (one_in(3))
         d = nir_bcsel(b, nir_ieq_imm(b, x, 0), nir_imm_int(b, 0), d);

      in.differences.push_back(d);
      return d;
   }

   nir_def *random_addend(scope &in)
   {
      switch (rng() % 4) {
      case 0:
         return nir_imm_int(b, rng() % 2 ? rng() : rng() % 5);
      case 1:
         return nir_ubitfield_extract_imm(b, any(in.words), 0, 9);
      case 2:
         return any(in.words);
      default:
         return in.values.empty() ? any(in.words) : any(in.values);
      }
   }

   void random_sum(scope &in)
   {
      nir_variable *sum = any(sums);
      std::vector<nir_def *> leaves;

      if (!one_in(8))
         leaves.push_back(nir_load_var(b, sum));
      for (unsigned i = rng() % 6; i > 0; --i)
         leaves.push_back(random_difference(in));
      for (unsigned i = one_in(2) ? rng() % 3 : 0; i > 0; --i)
         leaves.push_back(random_addend(in));
      if (one_in(4) || leaves.empty())
         leaves.push_back(nir_load_var(b, any(sums)));

      while (leaves.size() > 1) {
         unsigned i = rng() % (leaves.size() - 1);
         std::swap(leaves[i], leaves[leaves.size() - 2]);
         nir_def *x = leaves.back();
         leaves.pop_back();
         leaves.back() = one_in(2) ? nir_iadd(b, x, leaves.back())
                                   : nir_iadd(b, leaves.back(), x);
         if (one_in(6))
            in.values.push_back(leaves.back());
      }

      nir_store_var(b, one_in(6) ? any(sums) : sum, leaves[0], 1);
   }

   void random_loop(scope in)
   {
      nir_variable *n =
         nir_local_variable_create(b->impl, glsl_uint_type(), "n");
      const unsigned counts[] = {1, 2, 3, 5, 8};
      nir_def *count = nir_imm_int(b, counts[rng() % 5]);
      bool first = one_in(2);

      if (one_in(6))
         count = nir_iadd_imm(b, nir_iand_imm(b, any(in.words), 3), 1);

      nir_store_var(b, n, nir_imm_int(b, 0), 1);
      nir_push_loop(b);
      {
         nir_def *i = nir_load_var(b, n);
         if (first)
            nir_break_if(b, nir_uge(b, i, count));

         in.words.push_back(i);
         in.words.push_back(nir_ixor(
            b, any(in.words), nir_imul_imm(b, i, 0x01030507 * (rng() | 1))));
         ++in.loops;
         random_statements(in, 1 + rng() % 4);

         if (one_in(6)) {
            nir_break_if(
               b, nir_ieq_imm(b, nir_iand_imm(b, any(in.words), 0x700), 0));
         }
         if (one_in(3))
            random_sum(in);

         i = nir_iadd_imm(b, i, 1);
         nir_store_var(b, n, i, 1);
         if (!first)
            nir_break_if(b, nir_uge(b, i, count));
      }
      nir_pop_loop(b, NULL);
   }

   void random_statements(scope &in, unsigned n)
   {
      for (; n > 0; --n) {
         unsigned what = rng() % 12;

         if (what < 2 && in.loops < 3) {
            random_loop(in);
         } else if (what == 2) {
            nir_def *bit = nir_iand_imm(b, any(in.words), 1 << rng() % 32);
            scope then = in, other = in;

            nir_push_if(b, nir_ieq_imm(b, bit, 0));
            random_statements(then, 1 + rng() % 2);
            if (one_in(2)) {
               nir_push_else(b, NULL);
               random_statements(other, 1 + rng() % 2);
            }
            nir_pop_if(b, NULL);
         } else if (what == 3) {
            nir_unit_test_output(b, in.values.empty() || one_in(2)
                                       ? nir_load_var(b, any(sums))
                                       : any(in.values));
         } else {
            random_sum(in);
         }
      }
   }

   void random_program()
   {
      scope in;
      sums.clear();
      for (unsigned i = 0; i < 3; ++i) {
         sums.push_back(
            nir_local_variable_create(b->impl, glsl_uint_type(), "sum"));
         nir_store_var(b, sums[i], one_in(2) ? nir_imm_int(b, 0) : word(rng()),
                       1);
         in.words.push_back(word(rng()));
      }

      random_statements(in, 2 + rng() % 4);
      random_loop(in);
      random_statements(in, 1 + rng() % 2);
      for (nir_variable *sum : sums)
         nir_unit_test_output(b, nir_load_var(b, sum));

      nir_lower_vars_to_ssa(b->shader);
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
   }

   /* The phis that carry a sum as a float */
   unsigned count_carried()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(src, phi) {
               n += nir_src_is_const(src->src) &&
                    nir_src_as_uint(src->src) == 0x3f000000;
            }
         }
      }
      return n;
   }

   std::vector<nir_variable *> sums;
   std::mt19937 rng;
};

TEST_F(RandomSad, Programs)
{
   unsigned lowered = 0, carried = 0;

   for (unsigned n = 0; n < 3000; ++n) {
      again();
      rng.seed(n);
      random_program();
      nir_validate_shader(b->shader, "before");
      std::vector<uint32_t> before = outputs();

      bool progress = agx_nir_lower_sad(b->shader);
      nir_validate_shader(b->shader, "after");
      lowered += progress;
      carried += count_carried() > 0;
      ASSERT_EQ(outputs(), before) << "program " << n;

      cleanup();
      nir_opt_algebraic_late(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "cleaned up");
      ASSERT_EQ(outputs(), before) << "program " << n << ", cleaned up";
   }

   /* Most have a sum to make a float of, and enough carry one round a loop */
   EXPECT_GT(lowered, 2000u);
   EXPECT_GT(carried, 200u);
}

static void
size_align(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   *size = 4 * glsl_get_vector_elements(type);
   *align = 4;
}

/* What a shader gives, its threadgroup memory laid out as the driver does */
static std::vector<uint32_t>
run_shared(nir_shader *shader)
{
   nir_shader *s = nir_shader_clone(NULL, shader);
   std::vector<uint32_t> memory(1024, 0xcccccccc);

   nir_lower_vars_to_explicit_types(s, nir_var_mem_shared, size_align);
   nir_lower_explicit_io(s, nir_var_mem_shared,
                         nir_address_format_32bit_offset);

   std::vector<uint32_t> out =
      NirRun::run(
         nir_shader_get_entrypoint(s), 0, OWN, ~0, 0, false,
         [&](nir_intrinsic_instr *intr, const std::vector<NirRun::value> &src,
             NirRun::value &dst) {
            bool load = intr->intrinsic == nir_intrinsic_load_shared;
            if (!load && intr->intrinsic != nir_intrinsic_store_shared)
               return false;

            unsigned first =
               (src[load ? 0 : 1][0].u32 + nir_intrinsic_base(intr)) / 4;
            for (unsigned i = 0; i < intr->num_components; ++i) {
               uint32_t *m = &memory.at(first + i);
               if (load)
                  dst.push_back(nir_const_value_for_uint(*m, 32));
               else
                  *m = src[0][i].u32;
            }
            return true;
         })
         .outputs;

   ralloc_free(s);
   return out;
}

/* A search of threadgroup memory: agx_nir_split_shared_bytes */
class SplitShared : public LowerSad {
 protected:
   nir_variable *words(unsigned n, unsigned m = 0)
   {
      const struct glsl_type *type = glsl_array_type(glsl_uint_type(), n, 0);
      if (m)
         type = glsl_array_type(type, m, 0);

      return nir_variable_create(b->shader, nir_var_mem_shared, type, NULL);
   }

   nir_deref_instr *at(nir_variable *var, nir_def *i, nir_def *j = NULL)
   {
      nir_deref_instr *deref =
         nir_build_deref_array(b, nir_build_deref_var(b, var), i);

      return j ? nir_build_deref_array(b, deref, j) : deref;
   }

   void fill(nir_variable *var, unsigned n)
   {
      for (unsigned i = 0; i < n; ++i)
         nir_store_deref(b, at(var, nir_imm_int(b, i)), word(rng()), 1);
   }

   std::vector<uint32_t> outputs()
   {
      return run_shared(b->shader);
   }

   /* Whether the pass splits, and that it changes no result */
   bool splits(unsigned max_size = 32768)
   {
      nir_validate_shader(b->shader, "before");
      std::vector<uint32_t> before = outputs();

      EXPECT_TRUE(agx_nir_lower_sad(b->shader));
      nir_opt_dce(b->shader);
      bool split = agx_nir_split_shared_bytes(b->shader, max_size);
      nir_validate_shader(b->shader, "after");
      EXPECT_EQ(outputs(), before);

      nir_opt_dce(b->shader);
      cleanup();
      nir_validate_shader(b->shader, "cleaned up");
      EXPECT_EQ(outputs(), before);
      EXPECT_FALSE(before.empty());
      return split;
   }

   /* Eight times eight rows of one word against the four places of two */
   void search(nir_variable *window, nir_variable *block, nir_def *more = NULL)
   {
      nir_variable *i =
         nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_variable *sum[4];
      for (unsigned k = 0; k < 4; ++k) {
         sum[k] = nir_local_variable_create(b->impl, glsl_uint_type(), "sum");
         nir_store_var(b, sum[k], nir_imm_int(b, 0), 1);
      }

      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_push_loop(b);
      {
         nir_def *pass = nir_load_var(b, i);
         nir_def *row = nir_iand_imm(b, pass, 7);
         nir_break_if(b, nir_uge_imm(b, pass, 64));

         nir_def *w = nir_load_deref(b, at(block, row));
         nir_def *lo = nir_load_deref(b, at(window, nir_imul_imm(b, row, 2)));
         nir_def *hi = nir_load_deref(
            b, at(window, nir_iadd_imm(b, nir_imul_imm(b, row, 2), 1)));

         for (unsigned k = 0; k < 4; ++k) {
            nir_store_var(
               b, sum[k],
               sad(w, funnel(lo, hi, k), nir_load_var(b, sum[k]), false, k), 1);
         }

         nir_store_var(b, i, nir_iadd_imm(b, pass, 1), 1);
      }
      nir_pop_loop(b, NULL);

      for (unsigned k = 0; k < 4; ++k)
         nir_unit_test_output(b, nir_load_var(b, sum[k]));

      if (more)
         nir_unit_test_output(b, more);

      nir_lower_vars_to_ssa(b->shader);
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
   }

   bool is_split(nir_variable *var)
   {
      return glsl_get_vector_elements(glsl_without_array(var->type)) == 2;
   }

   std::mt19937 rng{1};
};

/* Both arrays, and no split is left in the loop */
TEST_F(SplitShared, Search)
{
   nir_variable *window = words(16), *block = words(8);
   fill(window, 16);
   fill(block, 8);
   search(window, block);

   EXPECT_TRUE(splits());
   EXPECT_TRUE(is_split(window) && is_split(block));

   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (block->cf_node.parent->type == nir_cf_node_loop &&
             instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);

            EXPECT_NE(alu->op, nir_op_ushr);
            EXPECT_TRUE(alu->op != nir_op_iand ||
                        nir_alu_src_as_uint(alu->src[1]) == 7);
         }
      }
   }
}

/* An array that something else reads stays, the other does not */
TEST_F(SplitShared, ReadWhole)
{
   nir_variable *window = words(16), *block = words(8);
   fill(window, 16);
   fill(block, 8);
   search(window, block, nir_load_deref(b, at(window, nir_imm_int(b, 3))));

   EXPECT_TRUE(splits());
   EXPECT_TRUE(!is_split(window) && is_split(block));
}

/* So does one an atomic writes */
TEST_F(SplitShared, Atomic)
{
   nir_variable *window = words(16), *block = words(8);
   fill(window, 16);
   fill(block, 8);
   nir_deref_atomic(b, 32, &at(window, nir_imm_int(b, 0))->def,
                    nir_imm_int(b, 1), .atomic_op = nir_atomic_op_iadd);
   search(window, block);

   EXPECT_TRUE(agx_nir_lower_sad(b->shader));
   nir_opt_dce(b->shader);
   EXPECT_TRUE(agx_nir_split_shared_bytes(b->shader, 32768));
   nir_validate_shader(b->shader, "after");
   EXPECT_TRUE(!is_split(window) && is_split(block));
}

/* One written as often as it is read */
TEST_F(SplitShared, ReadOnce)
{
   nir_variable *var = words(4);
   fill(var, 4);
   nir_def *x[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = nir_load_deref(b, at(var, nir_imm_int(b, i)));

   nir_unit_test_output(b, sad(x[0], x[1], nir_imm_int(b, 0)));
   nir_unit_test_output(b, sad(x[2], x[3], nir_imm_int(b, 0)));
   EXPECT_FALSE(splits());
   EXPECT_FALSE(is_split(var));
}

/* And one there is no room for */
TEST_F(SplitShared, Room)
{
   for (unsigned room : {95, 96, 127, 128, 159, 160, 191, 192}) {
      again();
      nir_variable *window = words(16), *block = words(8);
      fill(window, 16);
      fill(block, 8);
      search(window, block);

      /* 96 bytes as they are, 64 more for the one and 32 for the other */
      EXPECT_EQ(splits(room), room >= 128);
      EXPECT_LE((is_split(window) ? 128u : 64) + (is_split(block) ? 64 : 32),
                MAX2(room, 96u));
      EXPECT_EQ(is_split(window) && is_split(block), room >= 192);
   }
}

/* Arrays of arrays, constants, whole words of one byte */
TEST_F(SplitShared, Nested)
{
   nir_variable *var = words(4, 4);
   for (unsigned i = 0; i < 16; ++i) {
      nir_def *x = i == 5 ? nir_imm_int(b, 0xff01fe02) : word(rng());
      nir_store_deref(b, at(var, nir_imm_int(b, i / 4), nir_imm_int(b, i % 4)),
                      x, 1);
   }

   nir_def *sum = nir_imm_int(b, 7);
   for (unsigned n = 0; n < 64; ++n) {
      nir_def *x[2];
      for (unsigned k = 0; k < 2; ++k) {
         unsigned i = rng() % 16;
         x[k] = nir_load_deref(
            b, at(var, nir_imm_int(b, i / 4), nir_imm_int(b, i % 4)));
      }
      sum = sad(x[0], x[1], sum, n & 1, n);
   }
   nir_unit_test_output(b, sum);
   EXPECT_TRUE(splits());
   EXPECT_TRUE(is_split(var));
}

/* The random programs, most of their words from threadgroup memory, which
 * they write here and there too */
class RandomShared : public RandomSad {
 protected:
   nir_def *source(const scope &in) override
   {
      nir_variable *var = any(arrays);
      unsigned n = glsl_get_length(var->type);
      nir_def *i = nir_iadd_imm(b, any(in.words), rng() % n);
      nir_def *at =
         one_in(4) ? nir_imm_int(b, rng() % n) : nir_iand_imm(b, i, n - 1);
      nir_deref_instr *deref =
         nir_build_deref_array(b, nir_build_deref_var(b, var), at);

      if (one_in(40))
         nir_store_deref(b, deref, any(in.words), 1);
      if (one_in(400))
         nir_unit_test_output(b, nir_load_deref(b, deref));

      return one_in(8) ? any(in.words) : nir_load_deref(b, deref);
   }

   std::vector<nir_variable *> arrays;
};

TEST_F(RandomShared, Programs)
{
   unsigned split = 0, some = 0;

   for (unsigned n = 0; n < 2000; ++n) {
      again();
      rng.seed(n);
      arrays.clear();
      for (unsigned i = 0; i < 3; ++i) {
         const struct glsl_type *type =
            glsl_array_type(glsl_uint_type(), 4 << i, 0);
         arrays.push_back(
            nir_variable_create(b->shader, nir_var_mem_shared, type, NULL));

         for (unsigned k = 0; k < 4u << i; ++k) {
            nir_deref_instr *deref = nir_build_deref_array_imm(
               b, nir_build_deref_var(b, arrays[i]), k);
            nir_store_deref(b, deref, word(rng()), 1);
         }
      }

      random_program();
      nir_validate_shader(b->shader, "before");
      std::vector<uint32_t> before = run_shared(b->shader);

      if (!agx_nir_lower_sad(b->shader))
         continue;

      nir_opt_dce(b->shader);
      bool progress =
         agx_nir_split_shared_bytes(b->shader, one_in(4) ? 160 : 32768);
      nir_validate_shader(b->shader, "after");
      ASSERT_EQ(run_shared(b->shader), before) << "program " << n;

      nir_opt_dce(b->shader);
      cleanup();
      nir_validate_shader(b->shader, "cleaned up");
      ASSERT_EQ(run_shared(b->shader), before)
         << "program " << n << ", cleaned up";

      unsigned pairs = 0;
      for (nir_variable *var : arrays)
         pairs += glsl_get_vector_elements(glsl_without_array(var->type)) == 2;

      EXPECT_EQ(progress, pairs > 0);
      split += pairs == arrays.size();
      some += pairs > 0 && pairs < arrays.size();
   }

   /* All three arrays, and some of them */
   EXPECT_GT(split, 50u);
   EXPECT_GT(some, 500u);
}
