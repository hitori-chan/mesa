/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "nir-random.h"
#include "nir-run.h"

/* What the index of a load of four words is compared with */
typedef std::vector<nir_def *> Limits;

static Limits
limits_of(nir_builder *b, nir_def *words)
{
   Limits l = {words};
   for (unsigned c = 1; c < 4; ++c)
      l.push_back(nir_bcsel(b, nir_uge_imm(b, words, c),
                            nir_iadd_imm(b, words, -(int64_t)c),
                            nir_imm_int(b, 0)));
   return l;
}

/* hk's lower_load_global_bounded_g15 of n words at a word's index */
static nir_def *
robust_load(nir_builder *b, nir_def *x, unsigned n, const Limits &limits,
            unsigned buffer, uint32_t hole)
{
   nir_def *valid[4];
   for (unsigned c = 0; c < n; ++c)
      valid[c] = nir_ult(b, x, limits[c]);

   nir_def *lo =
      nir_bcsel(b, valid[0], nir_imm_int(b, 0x10000), nir_imm_int(b, 0));
   nir_def *hi = nir_bcsel(b, valid[0], nir_imm_int(b, 0x20 + buffer),
                           nir_imm_int(b, hole));
   nir_def *v = nir_load_global(b, n, 32,
                                nir_iadd(b, nir_pack_64_2x32_split(b, lo, hi),
                                         nir_u2u64(b, nir_amul_imm(b, x, 4))));

   nir_def *comps[4];
   for (unsigned c = 0; c < n; ++c) {
      comps[c] = nir_channel(b, v, c);
      if (c)
         comps[c] = nir_bcsel(b, valid[c], comps[c], nir_imm_int(b, 0));
   }

   return nir_vec(b, comps, n);
}

/* hk_rob_branchless_if of a store or an atomic of a word at a word's index */
static void
robust_write(nir_builder *b, nir_def *x, nir_def *value, nir_def *words,
             bool atomic)
{
   nir_def *valid = nir_ult(b, x, words);
   nir_def *lo = nir_bcsel(b, valid, nir_imm_int(b, 0x10000), nir_imm_int(b, 0));
   nir_def *hi = nir_bcsel(b, valid, nir_imm_int(b, 0x20), nir_imm_int(b, 0x70));
   nir_def *at = nir_bcsel(b, valid, x, nir_imm_int(b, 0));
   nir_def *address = nir_iadd(b, nir_pack_64_2x32_split(b, lo, hi),
                               nir_u2u64(b, nir_amul_imm(b, at, 4)));

   if (atomic) {
      nir_def *was = nir_global_atomic(b, 32, address, value,
                                       .atomic_op = nir_atomic_op_iadd);
      nir_unit_test_output(b, was, .base = 0);
   } else {
      nir_store_global(b, value, address);
   }
}

/* agx_nir_opt_records: loops over robust loads as hk makes them, run before and
 * after the pass for buffers of every length about the records read. A buffer's
 * words are never zero and the words behind it are other ones, so a load that
 * lands elsewhere, or a word given or kept wrongly, shows. */
class Records : public testing::Test {
 protected:
   Records()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "records");
      b = &_b;
      length = nir_unit_test_uniform_input(b, 1, 32, .base = 0);
      whole = limits(length);
      for (uint32_t words = 0; words < 90; ++words)
         lengths.push_back(words);
   }

   ~Records()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_def *own()
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = 0);
   }

   void out(nir_def *def)
   {
      for (unsigned c = 0; c < def->num_components; ++c)
         nir_unit_test_output(b, nir_channel(b, def, c), .base = 0);
   }

   Limits limits(nir_def *words)
   {
      return limits_of(b, words);
   }

   nir_def *load(nir_def *x, unsigned n = 1)
   {
      return load(x, n, whole);
   }

   nir_def *load(nir_def *x, unsigned n, const Limits &limits,
                 unsigned buffer = 0, uint32_t hole = 0x40)
   {
      return robust_load(b, x, n, limits, buffer, hole);
   }

   /* for (i = 0; i < passes; ++i) body(i) */
   void loop(std::function<void(nir_def *)> body, unsigned passes = 5)
   {
      nir_variable *v = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_store_var(b, v, nir_imm_int(b, 0), 1);

      nir_push_loop(b);
      nir_def *i = nir_load_var(b, v);
      nir_break_if(b, nir_uge_imm(b, i, passes));
      body(i);
      nir_store_var(b, v, nir_iadd_imm(b, i, 1), 1);
      nir_pop_loop(b, NULL);
   }

   /* An index from anywhere */
   nir_def *index(nir_def *i)
   {
      return nir_iadd(b, own(), nir_imul_imm(b, i, 7));
   }

   /* A record's words, read in twos */
   void record(nir_def *s, unsigned words = 8)
   {
      for (unsigned c = 0; c < words; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2));
   }

   /* A record of some words, beside two instructions for each of a number */
   void long_loop(unsigned more, unsigned log2_words = 3)
   {
      loop([&](nir_def *i) {
         record(nir_ishl_imm(b, index(i), log2_words), 1u << log2_words);

         nir_def *x = own();
         for (unsigned n = 0; n < more; ++n)
            x = nir_ixor(b, nir_imul_imm(b, x, 0x10001), i);
         out(x);
      });
   }

   unsigned nr_loops(bool cold = false)
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_cf_node *p = block->cf_node.parent;
         if (p->type == nir_cf_node_loop &&
             block == nir_loop_first_block(nir_cf_node_as_loop(p)))
            n += !cold || nir_cf_node_as_loop(p)->cold;
      }
      return n;
   }

   /* The selects that a pass of the loops runs, of the second ones or not */
   unsigned nr_selects(bool cold = false)
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         bool in = false, in_cold = false;
         for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
            in |= p->type == nir_cf_node_loop;
            in_cold |= p->type == nir_cf_node_loop && nir_cf_node_as_loop(p)->cold;
         }

         nir_foreach_instr(instr, block)
            n += in && in_cold == cold && instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == nir_op_bcsel;
      }
      return n;
   }

   std::vector<uint32_t> results(unsigned words, uint32_t own)
   {
      return NirRun::run(b->impl, words, own).outputs;
   }

   /* Runs the pass; whether it did anything. The results are the same. */
   bool run()
   {
      NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
      nir_opt_copy_prop(b->shader);
      nir_opt_constant_folding(b->shader);
      nir_opt_cse(b->shader);
      nir_opt_dce(b->shader);

      static const uint32_t owns[] = {
         0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 31, 63, 64, 255,
         0x1fffffff, 0x20000000, 0x3fffffff, 0x40000001, 0x7fffffff, 0x80000000,
         0xfffffff8, 0xffffffff,
      };

      std::vector<std::vector<uint32_t>> want;
      for (uint32_t words : lengths) {
         for (uint32_t own : owns)
            want.push_back(results(words, own));
      }

      if (!agx_nir_opt_records(b->shader, &gain))
         return false;

      nir_validate_shader(b->shader, "after agx_nir_opt_records");
      unsigned more;
      EXPECT_FALSE(agx_nir_opt_records(b->shader, &more));
      EXPECT_EQ(more, 0u);

      for (unsigned pass = 0; pass < 2; ++pass) {
         unsigned at = 0;
         for (uint32_t words : lengths) {
            for (uint32_t own : owns) {
               EXPECT_EQ(results(words, own), want[at++])
                  << words << " words, " << own;
            }
         }

         nir_opt_constant_folding(b->shader);
         nir_opt_algebraic(b->shader);
         nir_opt_copy_prop(b->shader);
         nir_opt_cse(b->shader);
         nir_opt_dce(b->shader);
      }

      return true;
   }

   nir_builder *b, _b;

   /* The buffer's words, the same for the draw, and those it is run with */
   nir_def *length;
   std::vector<uint32_t> lengths;
   Limits whole;
   unsigned gain = 0;
};

TEST_F(Records, Record)
{
   loop([&](nir_def *i) { record(nir_ishl_imm(b, index(i), 3)); });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 2u);
   EXPECT_EQ(nr_selects(true), 12u);
   EXPECT_EQ(agx_nir_count_cold(b->shader), 1u);
   EXPECT_EQ(gain, 10u);

   /* The second loop, and what is beside it behind the test */
   unsigned cold = 0, other = 0, beside = 0;
   nir_foreach_block(block, b->impl) {
      bool in = false;
      for (nir_cf_node *n = &block->cf_node; n; n = n->parent)
         in |= n->type == nir_cf_node_loop && nir_cf_node_as_loop(n)->cold;

      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      bool before = next && next->type == nir_cf_node_loop &&
                    nir_cf_node_as_loop(next)->cold;
      bool is = agx_nir_is_cold(&block->cf_node);
      cold += in && is;
      beside += before && is;
      other += in ? !is : is;
   }
   EXPECT_GE(cold, 3u);
   EXPECT_EQ(beside, 1u);
   EXPECT_EQ(other, 2u); /* before and after it */
   EXPECT_EQ(nr_loops(), 2u);
   EXPECT_EQ(nr_loops(true), 1u);
}

/* 24 words are three times eight */
TEST_F(Records, RecordOfRows)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_imul_imm(b, index(i), 24);
      for (unsigned row = 0; row < 24; row += 4)
         out(load(nir_iadd_imm(b, s, row), 4));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 6u);
   EXPECT_EQ(nr_selects(true), 30u);
}

/* The product wraps, the low bits stay */
TEST_F(Records, RecordOfAProduct)
{
   loop([&](nir_def *i) { record(nir_imul_imm(b, index(i), 40)); });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 2u);
}

/* The most records of eight there are, whose end wraps to 0: seven of the
 * words are as many times in the buffer */
TEST_F(Records, AnEndThatWraps)
{
   lengths = {0xffffffff, 0xfffffffe, 0xfffffff8, 0xfffffff0, 0x80000000};
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, s, c)));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(gain, 10u);
   EXPECT_GT(NirRun::run(b->impl, 0xffffffff, 0).cold, 0u);
   EXPECT_EQ(NirRun::run(b->impl, 0xfffffff0, 0).cold, 0u);
}

/* A store's base, where it is out of bounds, goes; its own offset stays */
TEST_F(Records, ARecordWritten)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      for (unsigned c = 0; c < 6; ++c)
         robust_write(b, nir_iadd_imm(b, s, c), nir_iadd_imm(b, i, c), length,
                      false);
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(gain, 10u);
}

/* Six of twelve selects */
TEST_F(Records, NotFourWordsWritten)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      for (unsigned c = 0; c < 4; ++c)
         robust_write(b, nir_iadd_imm(b, s, c), nir_iadd_imm(b, i, c), length,
                      false);
   });
   EXPECT_FALSE(run());
}

TEST_F(Records, ARecordOfAtomics)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      record(s, 4);
      robust_write(b, nir_iadd_imm(b, s, 5), i, length, true);
      robust_write(b, nir_iadd_imm(b, s, 6), i, length, true);
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(gain, 8u);
}

/* Its checks leave the loop as they are */
TEST_F(Records, NotByAnIndexFromBefore)
{
   nir_def *s = nir_ishl_imm(b, own(), 3);
   loop([&](nir_def *i) {
      record(s);
      out(i);
   });
   EXPECT_FALSE(run());
}

/* An index of the outer loop: a pass of that one asks once, whatever the inner
 * loop does with it */
TEST_F(Records, AnIndexThatAnInnerLoopKeeps)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      loop([&](nir_def *j) {
         record(s);
         out(j);
      }, 3);
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(gain, 10u);
}

/* The turns over a buffer's number that the lanes do not share: the inner loop
 * would pay for its test in each */
TEST_F(Records, NotALengthOfATurn)
{
   loop([&](nir_def *i) {
      nir_def *turn = nir_read_first_invocation(b, nir_iadd(b, own(), i));
      Limits l = limits(nir_iadd(b, length, nir_iand_imm(b, turn, 3)));
      loop([&](nir_def *j) {
         nir_def *s = nir_ishl_imm(b, index(j), 3);
         for (unsigned c = 0; c < 8; c += 2)
            out(load(nir_iadd_imm(b, s, c), 2, l));
      }, 3);
   });
   EXPECT_FALSE(run());
}

/* An offset past the record is another record's: nothing to share here */
TEST_F(Records, NotAcrossRecords)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 1);
      for (unsigned c = 2; c < 18; c += 2)
         out(load(nir_iadd_imm(b, s, c)));
   });
   EXPECT_FALSE(run());
}

TEST_F(Records, NotAnIndexOfAnyWord)
{
   loop([&](nir_def *i) { record(index(i)); });
   EXPECT_FALSE(run());
}

/* Two buffers of two lengths at one index are two records */
TEST_F(Records, TwoBuffers)
{
   Limits half = limits(nir_ishl_imm(b, nir_ushr_imm(b, length, 4), 3));
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      record(s);
      for (unsigned c = 0; c < 8; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2, half, 1));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 4u);
}

TEST_F(Records, Bounded)
{
   loop([&](nir_def *i) {
      nir_def *x = nir_iand_imm(b, index(i), 7);
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, nir_imul_imm(b, x, 6), c + 3)));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 0u);
   EXPECT_EQ(nr_selects(true), 12u);
}

/* The number of a mask's lowest bit, in a loop over its bits */
void
bits(nir_builder *b, bool guard, std::function<void(nir_def *)> body)
{
   nir_variable *v =
      nir_local_variable_create(b->impl, glsl_uint_type(), "mask");
   nir_store_var(
      b, v, nir_iand_imm(b, nir_unit_test_divergent_input(b, 1, 32), 0xff), 1);
   nir_variable *n = nir_local_variable_create(b->impl, glsl_uint_type(), "n");
   nir_store_var(b, n, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   nir_def *m = nir_load_var(b, v), *i = nir_load_var(b, n);
   nir_break_if(b, nir_uge_imm(b, i, 10));
   nir_store_var(b, n, nir_iadd_imm(b, i, 1), 1);
   if (guard)
      nir_break_if(b, nir_ieq_imm(b, m, 0));
   body(nir_ufind_msb(b, nir_iand(b, m, nir_ineg(b, m))));
   nir_store_var(b, v, nir_iand(b, m, nir_iadd_imm(b, m, -1)), 1);
   nir_pop_loop(b, NULL);
}

TEST_F(Records, ABitsNumber)
{
   bits(b, true, [&](nir_def *bit) {
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, bit, c * 8)));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 0u);
}

/* The first lane's index is made as this one's */
TEST_F(Records, TheFirstLanesIndex)
{
   loop([&](nir_def *i) {
      nir_def *x = nir_read_first_invocation(b, nir_iand_imm(b, index(i), 7));
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, x, c)));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 0u);
}

/* One test for both */
TEST_F(Records, BothInALoop)
{
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, nir_iand_imm(b, index(i), 7), c), 1, whole, 2));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_loops(), 2u);
   EXPECT_EQ(nr_selects(), 2u);
}

/* The length from a descriptor that the loop itself loads, if that may be read
 * without it */
TEST_F(Records, ALengthLoadedInTheLoop)
{
   loop([&](nir_def *i) {
      nir_def *more = nir_load_global_constant(b, 1, 32, nir_imm_int64(b, 0x1000),
                                               .access = ACCESS_CAN_SPECULATE);
      Limits l = limits(nir_iadd(b, length, nir_iand_imm(b, more, 3)));
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      for (unsigned c = 0; c < 8; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2, l));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_loops(true), 1u);
}

TEST_F(Records, NotALengthThatOnlyTheLoopMayLoad)
{
   loop([&](nir_def *i) {
      nir_def *more = nir_load_global_constant(b, 1, 32, nir_imm_int64(b, 0x1000));
      Limits l = limits(nir_iadd(b, length, nir_iand_imm(b, more, 3)));
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      for (unsigned c = 0; c < 8; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2, l));
   });
   EXPECT_FALSE(run());
}

/* What only the second loop reads is made in it, and nothing else */
TEST_F(Records, TheColdLoopMakesItsOwn)
{
   nir_def *both = nir_imul_imm(b, own(), 77);
   nir_def *before_it = nir_imul_imm(b, own(), 13);
   out(before_it);
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));
      out(nir_ixor(b, both, i));
   });
   EXPECT_TRUE(run());

   nir_loop *cold = NULL;
   nir_foreach_block(block, b->impl) {
      nir_cf_node *p = block->cf_node.parent;
      if (p->type == nir_cf_node_loop && nir_cf_node_as_loop(p)->cold)
         cold = nir_cf_node_as_loop(p);
   }
   ASSERT_NE(cold, nullptr);

   /* y of x of what the loop reads; z, that is read past it too; and v of
    * what it would hold in v's place */
   nir_block *before = nir_loop_predecessor_block(cold);
   nir_instr *first = NULL;
   nir_foreach_block_in_cf_node(block, &cold->cf_node) {
      nir_foreach_instr(instr, block) {
         if (!first && instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ixor)
            first = instr;
      }
   }
   ASSERT_NE(first, nullptr);

   b->cursor = nir_after_block_before_jump(before);
   nir_def *x = nir_iadd_imm(b, length, 5);
   nir_def *y = nir_ishl(b, x, nir_iadd_imm(b, x, 1));
   nir_def *z = nir_iadd_imm(b, length, 9);
   nir_def *w = nir_imul_imm(b, z, 3);
   nir_def *v = nir_iadd_imm(b, before_it, 1);

   /* One instruction, and two, of what the lane alone knows and the loop reads */
   nir_def *u = nir_iadd_imm(b, both, 3);
   nir_def *t = nir_iadd_imm(b, nir_imul_imm(b, both, 5), 9);
   b->cursor = nir_before_instr(first);
   nir_src_rewrite(&nir_instr_as_alu(first)->src[1].src,
                   nir_ixor(b, nir_instr_as_alu(first)->src[1].src.ssa,
                            nir_ixor(b, nir_ixor(b, y, z), nir_ixor(b, v, length))));
   out(nir_ixor(b, u, t));
   b->cursor = nir_after_cf_node(&cold->cf_node);
   out(w);
   out(z);

   /* Records whole and cut */
   auto whole_records = results(80, 3), cut = results(41, 3);

   auto read_in_it = [&](nir_def *def) {
      bool any = false;
      nir_foreach_use(use, def) {
         for (nir_cf_node *n = &nir_src_get_block(use)->cf_node; n; n = n->parent)
            any |= n == &cold->cf_node;
      }
      return any;
   };

   EXPECT_TRUE(agx_nir_remake_cold(b->shader));
   nir_validate_shader(b->shader, "after agx_nir_remake_cold");
   EXPECT_FALSE(read_in_it(y));
   EXPECT_TRUE(read_in_it(z));
   EXPECT_TRUE(read_in_it(v));
   EXPECT_FALSE(read_in_it(u));
   EXPECT_TRUE(read_in_it(t));
   nir_opt_dce(b->shader);
   EXPECT_FALSE(agx_nir_remake_cold(b->shader));
   EXPECT_EQ(results(80, 3), whole_records);
   EXPECT_EQ(results(41, 3), cut);
}

/* Two loads a pass, not three */
TEST_F(Records, TheColdLoopLoadsLittle)
{
   auto load_of = [&](unsigned at) {
      return nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0),
                                   nir_iadd_imm(b, length, at),
                                   .access = ACCESS_CAN_REORDER);
   };

   nir_def *three[] = {load_of(0), load_of(1), load_of(2)};
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));
      for (nir_def *def : three)
         out(nir_ixor(b, def, i));
   });
   EXPECT_TRUE(run());

   auto want = results(41, 3);
   EXPECT_TRUE(agx_nir_remake_cold(b->shader));
   nir_validate_shader(b->shader, "after agx_nir_remake_cold");
   EXPECT_EQ(results(41, 3), want);

   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_load_constant_agx &&
              agx_nir_is_cold(&block->cf_node);
      }
   }
   EXPECT_EQ(n, 2u);
}

/* What a loop reads of the draw's constants lies in uniforms for the second one
 * too while they last, and where the first one's does; else the first one's go
 * before what only the second one reads */
TEST_F(Records, TheConstantsOfTheColdLoop)
{
   auto constant = [&](unsigned at) {
      return nir_load_global_constant(b, 1, 32, nir_imm_int64(b, at),
                                      .access = ACCESS_CAN_SPECULATE);
   };

   auto left_in = [&](bool cold) {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_load_global_constant &&
                 agx_nir_is_cold(&block->cf_node) == cold;
         }
      }
      return n;
   };

   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));
      out(nir_ixor(b, i, constant(0x1000)));
   });
   EXPECT_TRUE(run());

   /* The second one's alone, dearer than the other */
   nir_foreach_block(block, b->impl) {
      nir_cf_node *p = block->cf_node.parent;
      if (p->type == nir_cf_node_loop && nir_cf_node_as_loop(p)->cold &&
          block == nir_loop_first_block(nir_cf_node_as_loop(p)))
         b->cursor = nir_after_block_before_jump(block);
   }
   nir_def *dear = nir_imul(b, constant(0x2000), constant(0x3000));
   out(nir_ixor(b, own(), nir_ixor(b, dear, constant(0x4000))));
   EXPECT_EQ(left_in(false), 1u);
   EXPECT_EQ(left_in(true), 4u);

   for (unsigned room : {64, 2, 0}) {
      nir_shader *s = nir_shader_clone(NULL, b->shader);
      nir_function_impl *impl = b->impl;
      unsigned sizes[3] = {480 - room, 0, 0};

      agx_nir_opt_preamble(s, sizes, true);
      b->impl = nir_shader_get_entrypoint(s);
      EXPECT_EQ(left_in(false), room ? 0u : 1u) << room;
      EXPECT_EQ(left_in(true), room == 64 ? 0u : room ? 3u : 4u) << room;
      b->impl = impl;
      ralloc_free(s);
   }
}

/* Lights of eight, and a table behind them by a field of a wider bound: the
 * test asks for the lights alone, and the table keeps its checks */
TEST_F(Records, TheShortestLengthWorthIt)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, nir_iand_imm(b, index(i), 3), 3);
      record(s);
      nir_def *t = nir_iadd_imm(
         b, nir_imul_imm(b, nir_iand_imm(b, index(i), 15), 6), 33);
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, t, c)));
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 12u);
   EXPECT_EQ(nr_selects(true), 24u);
   EXPECT_EQ(gain, 12u);

   uint32_t longest = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ult && nir_src_is_const(alu->src[0].src))
            longest = MAX2(longest, nir_src_as_uint(alu->src[0].src));
      }
   }
   EXPECT_EQ(longest, 30u);
}

/* Of zero it is -1 */
TEST_F(Records, NotTheBitOfWhatMayBeZero)
{
   bits(b, false, [&](nir_def *bit) {
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, bit, c * 8)));
   });
   EXPECT_FALSE(run());
}

/* 0xffffffff + 1 is 0 */
TEST_F(Records, NotASumThatMayWrap)
{
   loop([&](nir_def *i) {
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, index(i), c + 1)));
   });
   EXPECT_FALSE(run());
}

TEST_F(Records, NotAProductThatMayWrap)
{
   loop([&](nir_def *i) {
      nir_def *x = nir_iand_imm(b, index(i), 0xffffff);
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, nir_imul_imm(b, x, 0x101), c)));
   });
   EXPECT_FALSE(run());
}

/* A test that a buffer hardly passes is not made */
TEST_F(Records, NotAnIndexToMillions)
{
   loop([&](nir_def *i) {
      nir_def *x = nir_iand_imm(b, index(i), 0xffff);
      for (unsigned c = 0; c < 6; ++c)
         out(load(nir_iadd_imm(b, x, c)));
   });
   EXPECT_FALSE(run());
}

/* What is no access's check stays: a test that is mostly false would send
 * every draw round the second loop */
TEST_F(Records, NotAnotherCompare)
{
   loop([&](nir_def *i) {
      nir_def *x = nir_iand_imm(b, index(i), 7);
      for (unsigned c = 0; c < 12; ++c)
         out(nir_bcsel(b, nir_ult(b, nir_iadd_imm(b, x, c), length), i,
                       own()));
   });
   EXPECT_FALSE(run());
}

/* Another hole than the driver's gives who knows what */
TEST_F(Records, NotAnotherHole)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      for (unsigned c = 0; c < 8; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2, whole, 0, 0x30));
   });
   EXPECT_FALSE(run());
}

TEST_F(Records, NotALanesOwnLength)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      Limits mine = limits(nir_iadd(b, length, nir_iand_imm(b, own(), 3)));
      for (unsigned c = 0; c < 8; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2, mine));
   });
   EXPECT_FALSE(run());
}

/* A length that a pass changes is not known before the loop */
TEST_F(Records, NotALengthOfThePass)
{
   loop([&](nir_def *i) {
      nir_def *s = nir_ishl_imm(b, index(i), 3);
      Limits mine = limits(nir_iadd(b, length, nir_iand_imm(b, i, 3)));
      for (unsigned c = 0; c < 8; c += 2)
         out(load(nir_iadd_imm(b, s, c), 2, mine));
   });
   EXPECT_FALSE(run());
}

TEST_F(Records, NotForAFewWords)
{
   loop([&](nir_def *i) { record(nir_ishl_imm(b, index(i), 3), 4); });
   EXPECT_FALSE(run());
}

/* Nor where a pass wins less than one in 16 of its instructions */
TEST_F(Records, NotInALongLoop)
{
   long_loop(80);
   EXPECT_FALSE(run());
}

TEST_F(Records, InALoopOfSomeLength)
{
   long_loop(30);
   EXPECT_TRUE(run());
   EXPECT_EQ(gain, 10u);
}

/* A compute program's loop past the greatest length of others, with a whole
 * light's checks to take off */
TEST_F(Records, InALongLoopOfLights)
{
   lengths = {0, 7, 32, 50, 96, 5040};
   long_loop(460, 5);
   EXPECT_TRUE(run());
   EXPECT_EQ(gain, 46u);
   EXPECT_EQ(nr_loops(true), 1u);

   nir_foreach_block(block, b->impl) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (next && next->type == nir_cf_node_loop) {
         unsigned n = 0;
         nir_foreach_block_in_cf_node(in, next)
            n += exec_list_length(&in->instr_list);
         EXPECT_GT(n, (unsigned)AGX_MAX_VERSIONED_INSTRS);
      }
   }
}

/* A game has thousands of fragment programs */
TEST_F(Records, NotInAFragmentProgramsLongLoop)
{
   lengths = {5040};
   long_loop(460, 5);
   b->shader->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_FALSE(run());
}

/* Nor past the greatest length of all */
TEST_F(Records, NotInTheLongestLoop)
{
   lengths = {5040};
   long_loop(800, 5);
   EXPECT_FALSE(run());
}

/* agx_nir_remake_cold in the loop that runs: a record's checked base again in
 * each block further down that reads by it */
class RecordBases : public Records {
 protected:
   /* A loop that reads a record at its top and, twice, on a branch */
   void build(nir_def *limit, nir_def *other_limit, bool versioned = true)
   {
      nir_variable *v =
         nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_store_var(b, v, nir_imm_int(b, 0), 1);

      nir_loop *loop = nir_push_loop(b);
      loop->versioned = versioned;
      nir_def *i = nir_load_var(b, v);
      nir_break_if(b, nir_uge_imm(b, i, 5));

      nir_def *at = nir_ishl_imm(b, index(i), 3);
      nir_def *lo = nir_bcsel(b, nir_ult(b, at, limit), nir_imm_int(b, 0x10000),
                              nir_imm_int(b, 0));
      nir_def *hi = nir_bcsel(b, nir_ult(b, at, other_limit),
                              nir_imm_int(b, 0x20), nir_imm_int(b, 0x40));
      base = nir_pack_64_2x32_split(b, lo, hi);

      read(at, 0);
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, i, 1), 0));
      branch[0] = read(at, 16);
      branch[1] = read(at, 28);
      nir_pop_if(b, NULL);

      nir_store_var(b, v, nir_iadd_imm(b, i, 1), 1);
      nir_pop_loop(b, loop);
      NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b->shader, nir_opt_dce);
   }

   nir_intrinsic_instr *read(nir_def *at, unsigned bytes)
   {
      nir_def *v =
         nir_load_agx(b, 1, 32, base, at, .base = (int)AGX_MEM_OFFSET(bytes),
                      .format = PIPE_FORMAT_R32_UINT);
      out(v);
      return nir_def_as_intrinsic(v);
   }

   std::vector<std::vector<uint32_t>> all()
   {
      std::vector<std::vector<uint32_t>> list;
      for (uint32_t words : {0, 7, 8, 41, 96, 5040}) {
         for (uint32_t own : {0u, 1u, 5u, 12u, 0x1fffffffu, 0xffffffffu}) {
            auto load = [](nir_intrinsic_instr *intr,
                           const std::vector<NirRun::value> &src,
                           NirRun::value &dst) {
               if (intr->intrinsic != nir_intrinsic_load_agx)
                  return false;

               uint64_t at = src[0][0].u64 + 4ull * src[1][0].u32 +
                             AGX_MEM_OFFSET_OF(nir_intrinsic_base(intr));
               bool hole = at >> 32 >= 0x40;
               dst = NirRun::value(
                  1, nir_const_value_for_uint(
                        hole ? 0 : (at * 0x9e3779b97f4a7c15ull) >> 32 | 1, 32));
               return true;
            };
            list.push_back(
               NirRun::run(b->impl, words, own, ~0, 0, false, load).outputs);
         }
      }
      return list;
   }

   /* Whether the branch's reads have a base of their own, one for both */
   bool remade()
   {
      auto want = all();
      bool progress = agx_nir_remake_cold(b->shader);
      nir_validate_shader(b->shader, "after agx_nir_remake_cold");
      EXPECT_EQ(all(), want);
      EXPECT_EQ(branch[0]->src[0].ssa, branch[1]->src[0].ssa);
      EXPECT_EQ(branch[0]->src[0].ssa != base, progress);
      EXPECT_EQ(nir_def_block(branch[0]->src[0].ssa) == branch[0]->instr.block,
                progress);
      EXPECT_FALSE(agx_nir_remake_cold(b->shader));
      return progress;
   }

   nir_def *base;
   nir_intrinsic_instr *branch[2];
};

TEST_F(RecordBases, OnABranch)
{
   nir_def *limit = nir_load_preamble(b, 1, 32, .base = 0);
   build(limit, limit);
   EXPECT_TRUE(remade());
}

/* Nor by a limit that would itself be held in a register */
TEST_F(RecordBases, NotByALimitInARegister)
{
   build(length, length);
   EXPECT_FALSE(remade());
}

/* One compare serves both words: it has to be that of both */
TEST_F(RecordBases, NotByTwoLimits)
{
   build(nir_load_preamble(b, 1, 32, .base = 0),
         nir_load_preamble(b, 1, 32, .base = 1));
   EXPECT_FALSE(remade());
}

TEST_F(RecordBases, NotInALoopThatIsOne)
{
   nir_def *limit = nir_load_preamble(b, 1, 32, .base = 0);
   build(limit, limit, false);
   EXPECT_FALSE(remade());
}

TEST_F(Records, NotRoundABarrier)
{
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   });
   EXPECT_FALSE(run());
}

/* A nest is two nests, not four loops for each */
TEST_F(Records, ANestOnce)
{
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));
      loop([&](nir_def *j) {
         record(nir_ishl_imm(b, nir_iadd(b, index(j), i), 3));
      });
   });
   EXPECT_TRUE(run());
   EXPECT_EQ(nr_selects(), 4u);
   EXPECT_EQ(nr_loops(), 4u);
   EXPECT_EQ(nr_loops(true), 1u);
}

/* agx_nir_unswitch_loops leaves the two alone */
TEST_F(Records, TheFlagsPassLeavesTheTwo)
{
   nir_def *flag = nir_ine_imm(
      b, nir_iand_imm(b, length, 1), 0);
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));

      nir_def *x = own();
      for (unsigned n = 0; n < 3; ++n)
         x = nir_ixor(b, nir_imul_imm(b, x, 0x10001), i);
      out(nir_bcsel(b, flag, x, i));
   });
   EXPECT_TRUE(run());
   EXPECT_FALSE(agx_nir_unswitch_loops(b->shader));
   EXPECT_EQ(nr_loops(), 2u);
}

/* And comes first where it takes more */
TEST_F(Records, TheFlagTakesMore)
{
   nir_def *flag = nir_ine_imm(
      b, nir_iand_imm(b, length, 1), 0);
   loop([&](nir_def *i) {
      record(nir_ishl_imm(b, index(i), 3));

      nir_def *x = own();
      for (unsigned n = 0; n < 30; ++n)
         x = nir_ixor(b, nir_imul_imm(b, x, 0x10001), i);
      out(nir_bcsel(b, flag, x, i));
   });
   EXPECT_FALSE(run());
   EXPECT_TRUE(agx_nir_unswitch_loops(b->shader));
}

/* Loops that read records, tables and single words of two buffers by what the
 * loop carries */
class RandomRecords : public RandomLoop {
 public:
   RandomRecords(unsigned seed): RandomLoop(seed, &agx_nir_options)
   {
      length = nir_unit_test_uniform_input(b, 1, 32, .base = 0);
      limits[0] = limits_of(b, length);
      limits[1] = limits_of(b, nir_ushr_imm(b, length, 1));
      shared[0] = nir_imul_imm(b, nir_iadd_imm(b, length, 5), 3);
      shared[1] = nir_ishl(b, shared[0], length);
      last = length;
   }

 protected:
   void middle() override
   {
      if (chance(30))
         statements(1, true, 1);

      unsigned records = 1 + pick(3);
      while (records--) {
         bool sometimes = chance(20);
         if (sometimes)
            nir_push_if(b, condition(true));

         read();

         if (sometimes)
            nir_pop_if(b, NULL);

         /* Not a value of that if */
         last = length;
      }

      unsigned n = 1 + pick(3);
      statements(n, true, 1);
   }

   nir_def *own_value() override
   {
      return chance(50) ? last : shared[pick(2)];
   }

 private:
   /* A record's or a table's first word: its size, by a shift or a product, or
    * a field of some bits */
   nir_def *start()
   {
      nir_def *x = any();

      if (chance(20))
         x = nir_ufind_msb(b, nir_iand(b, x, nir_ineg(b, x)));
      if (chance(50))
         x = nir_iand_imm(b, x, BITFIELD_MASK(1 + pick(5)));

      switch (pick(4)) {
      case 0:
         return x;
      case 1:
         return nir_imul_imm(b, x, 6 * (1 + pick(4)));
      default:
         return nir_ishl_imm(b, x, 2 + pick(3));
      }
   }

   void read()
   {
      nir_def *s = start();
      unsigned buffer = chance(20), loads = 3 + pick(4);
      unsigned from = chance(20) ? pick(40) : 0, step = 1 + pick(3);

      while (loads--) {
         unsigned words = 1 + pick(4);
         nir_def *v = robust_load(b, nir_iadd_imm(b, s, from), words,
                                  limits[buffer], buffer, 0x40);
         from += step;

         for (unsigned c = 0; c < words; ++c) {
            last = nir_channel(b, v, c);
            unsigned to = 1 + pick(NR - 1);
            nir_def *was = nir_imul_imm(b, get(to), 0x10001);
            set(to, nir_ixor(b, was, last));
         }
      }
   }

   nir_def *length, *shared[2], *last;
   Limits limits[2];
};

/* Whatever loop the pass makes two gives what it gave, for buffers that end
 * anywhere, and so it does once the second makes its own values */
TEST(RecordsRandom, TheSameResults)
{
   static const uint32_t owns[] = {0, 5, 0xf00f0001};
   static const uint32_t lengths[] = {0, 7, 41, 96, 5040};
   const unsigned loops = 400, most_passes = 20;
   unsigned taken = 0, fast = 0, slow = 0, remade = 0;

   glsl_type_singleton_init_or_ref();

   for (unsigned seed = 0; seed < loops && !HasFailure(); ++seed) {
      RandomRecords shader(seed);
      shader.build();
      nir_builder *b = shader.b;
      nir_shader *before = nir_shader_clone(NULL, b->shader);
      unsigned gain;

      if (agx_nir_opt_records(b->shader, &gain)) {
         nir_validate_shader(b->shader, "after");
         nir_shader *after = nir_shader_clone(NULL, b->shader);
         ++taken;

         shader.clean();
         remade += agx_nir_remake_cold(b->shader);
         nir_validate_shader(b->shader, "remade");

         for (uint32_t words : lengths) {
            for (uint32_t own : owns) {
               auto run = [&](nir_shader *s) {
                  return NirRun::run(nir_shader_get_entrypoint(s), words, own,
                                     ~0, most_passes);
               };
               NirRun::result want = run(before), r = run(after);

               EXPECT_EQ(r.endless, want.endless);
               slow += r.cold > 0;
               fast += r.cold < r.passes;

               /* An endless loop may be taken for dead */
               if (!want.endless) {
                  EXPECT_EQ(r.outputs, want.outputs)
                     << "loop " << seed << " of " << own << ", " << words
                     << " words";
                  EXPECT_EQ(run(b->shader).outputs, want.outputs)
                     << "loop " << seed << " of " << own << ", " << words
                     << " words, remade";
               }
            }
         }

         ralloc_free(after);
      }

      ralloc_free(before);
   }

   RecordProperty("taken", taken);
   RecordProperty("fast", fast);
   RecordProperty("slow", slow);
   RecordProperty("remade", remade);
   EXPECT_GT(taken, loops / 10);
   EXPECT_GT(fast, loops / 10);
   EXPECT_GT(slow, loops / 10);
   EXPECT_GT(remade, 0u);
   glsl_type_singleton_decref();
}
