/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <map>
#include <random>
#include <utility>
#include <vector>
#include "agx_test.h"

#include <gtest/gtest.h>

/* agx_lower_g15_tex_base: a texture must find its own table bases in the
 * reserved pairs on every way to it, however few moves put them there. The
 * programs are run by what the registers hold: a register's value is the name
 * of what was last written to it. */
class TexBase : public testing::Test {
 protected:
   /* A uniform's or an untouched register's own name, or the step that wrote
    * a constant */
   typedef std::pair<unsigned, unsigned> value;

   TexBase()
   {
      init();
   }

   ~TexBase()
   {
      ralloc_free(mem_ctx);
   }

   void init()
   {
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = 15;

      b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_COMPUTE;
      cur = agx_start_block(ctx);
      wanted.clear();
      breaks.clear();
   }

   /* A sample from the texture table at tex with the sampler table at smp */
   void sample(agx_index tex, agx_index smp)
   {
      b->cursor = agx_after_block(cur);
      agx_instr *I = agx_texture_sample_to(
         b, agx_register(100, AGX_SIZE_32), agx_register(40, AGX_SIZE_32),
         agx_zero(), tex, agx_immediate(0), agx_immediate(0), agx_null(), smp,
         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
         AGX_GATHER_NONE, false);
      wanted[I] = {tex, smp};
   }

   void fetch(agx_index tex)
   {
      sample(tex, near);
   }

   void write(agx_index reg)
   {
      b->cursor = agx_after_block(cur);
      agx_mov_imm_to(b, reg, 7);
   }

   void if_(std::function<void()> then)
   {
      agx_block *first = cur;
      cur = agx_test_block(ctx);
      agx_block_add_successor(first, cur);
      then();
      agx_block *last = cur;
      cur = agx_test_block(ctx);
      agx_block_add_successor(first, cur);
      agx_block_add_successor(last, cur);
   }

   /* The block ahead leads to the header alone, as a loop's does */
   void loop(std::function<void()> body)
   {
      agx_block *before = cur, *header = agx_test_block(ctx);
      agx_block_add_successor(before, header);
      cur = header;
      breaks.emplace_back();
      body();
      agx_block_add_successor(cur, header);
      agx_block *after = agx_test_block(ctx);
      agx_block_add_successor(cur, after);
      for (agx_block *out : breaks.back())
         agx_block_add_successor(out, after);
      breaks.pop_back();
      cur = after;
   }

   /* In a loop: a way out of it, which does not come round again */
   void break_(std::function<void()> then)
   {
      agx_block *first = cur;
      cur = agx_test_block(ctx);
      agx_block_add_successor(first, cur);
      then();
      breaks.back().push_back(cur);
      cur = agx_test_block(ctx);
      agx_block_add_successor(first, cur);
   }

   static unsigned moves(agx_block *block)
   {
      unsigned n = 0;
      agx_foreach_instr_in_block(block, I)
         n += I->op == AGX_OPCODE_MOV;
      return n;
   }

   unsigned moves()
   {
      unsigned n = 0;
      agx_foreach_block(ctx, block)
         n += moves(block);
      return n;
   }

   unsigned pass()
   {
      agx_lower_g15_tex_base(ctx);
      return moves();
   }

   /* One way through the program, each branch at random: every texture reads
    * the bases it was given */
   void walk(std::mt19937 &rng)
   {
      std::map<unsigned, value> regs;
      agx_block *block = agx_start_block(ctx);

      auto read = [&](agx_index x) {
         if (x.type == AGX_INDEX_REGISTER && regs.count(x.value))
            return regs[x.value];
         return value(+x.type, +x.value);
      };

      for (unsigned step = 1; block && step < 200; ++step) {
         agx_foreach_instr_in_block(block, I) {
            if (wanted.count(I)) {
               EXPECT_EQ(read(I->src[2]), read(wanted[I].first))
                  << "texture table, block " << block->index;
               EXPECT_EQ(read(I->src[6]), read(wanted[I].second))
                  << "sampler table, block " << block->index;
            } else if (I->op == AGX_OPCODE_MOV) {
               regs[I->dest[0].value] = read(I->src[0]);
            } else {
               ASSERT_EQ(I->op, AGX_OPCODE_MOV_IMM);
               regs[I->dest[0].value] = value(~0u, step);
            }
         }

         unsigned n = agx_num_successors(block);
         block = n ? block->successors[rng() % n] : NULL;
      }
   }

   agx_index any(std::mt19937 &rng)
   {
      switch (rng() % 8) {
      case 0:
      case 1:
      case 2:
         return far;
      case 3:
         return other;
      case 4:
         return near;
      case 5:
         return reg;
      default:
         return odd;
      }
   }

   void random(std::mt19937 &rng, unsigned depth)
   {
      for (unsigned n = 1 + rng() % 3; n; --n) {
         unsigned what = rng() % 12;

         if (what < 6 || depth == 4) {
            agx_index tex = any(rng);
            sample(tex, rng() % 4 ? near : any(rng));
         } else if (what < 8) {
            write(reg);
         } else if (what < 10) {
            if_([&]() { random(rng, depth + 1); });
         } else if (what == 10 && !breaks.empty()) {
            break_([&]() { random(rng, depth + 1); });
         } else {
            loop([&]() { random(rng, depth + 1); });
         }
      }
   }

   void *mem_ctx;
   struct agx_shader_key key = {};
   agx_builder *b;
   agx_context *ctx;
   agx_block *cur;
   std::map<agx_instr *, std::pair<agx_index, agx_index>> wanted;

   /* The blocks that leave each loop being built, the innermost last */
   std::vector<std::vector<agx_block *>> breaks;

   /* Two pairs past those an instruction names, one not on a pair's boundary,
    * one it names, and a base in registers */
   agx_index far = agx_uniform(80, AGX_SIZE_64);
   agx_index other = agx_uniform(84, AGX_SIZE_64);
   agx_index odd = agx_uniform(10, AGX_SIZE_64);
   agx_index near = agx_uniform(8, AGX_SIZE_64);
   agx_index reg = agx_register(60, AGX_SIZE_64);
};

TEST_F(TexBase, OnceBeforeTheLoop)
{
   agx_block *before = cur;
   loop([&]() {
      fetch(far);
      if_([&]() { fetch(near); });
      fetch(far);
   });
   fetch(far);

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 1u);

   std::mt19937 rng(1);
   for (unsigned path = 0; path < 8; ++path)
      walk(rng);
}

/* The block ahead has it from a texture of its own */
TEST_F(TexBase, HeldAheadOfTheLoop)
{
   fetch(far);
   loop([&]() { fetch(far); });

   EXPECT_EQ(pass(), 1u);
}

/* Both tables' bases */
TEST_F(TexBase, SamplerBase)
{
   agx_block *before = cur;
   loop([&]() {
      sample(far, other);
      sample(far, other);
   });

   EXPECT_EQ(pass(), 2u);
   EXPECT_EQ(moves(before), 2u);
}

/* Two bases take turns in one pair: each is moved where it is read. The
 * sampler's pair has one all the same. */
TEST_F(TexBase, TwoBasesInTheLoop)
{
   agx_block *before = cur;
   loop([&]() {
      sample(far, odd);
      sample(other, odd);
   });

   EXPECT_EQ(pass(), 3u);
   EXPECT_EQ(moves(before), 1u);
}

/* A texture that a pass may come round without keeps its move: the loop may
 * go on and never come to it */
TEST_F(TexBase, NotInEveryPass)
{
   agx_block *before = cur;
   loop([&]() { if_([&]() { fetch(far); }); });

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 0u);
}

/* A pass may leave ahead of the texture, as a counted loop's last does: every
 * pass that comes round runs it, so the base is moved ahead, and the way out
 * and what follows the loop find the pair held */
TEST_F(TexBase, LeavesAheadOfTheTexture)
{
   agx_block *before = cur;
   loop([&]() {
      break_([&]() { fetch(far); });
      fetch(far);
   });
   fetch(far);

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 1u);

   std::mt19937 rng(1);
   for (unsigned path = 0; path < 8; ++path)
      walk(rng);
}

/* A texture on the way out alone is none of the loop's */
TEST_F(TexBase, OnTheWayOutAlone)
{
   agx_block *before = cur;
   loop([&]() {
      break_([&]() { fetch(far); });
      write(reg);
   });

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 0u);
}

/* The inner loop's one base is moved ahead of it, in the outer one, which has
 * two */
TEST_F(TexBase, InnerLoop)
{
   agx_block *before = cur, *outer = NULL;
   loop([&]() {
      fetch(other);
      outer = cur;
      loop([&]() { fetch(far); });
   });

   EXPECT_EQ(pass(), 2u);
   EXPECT_EQ(moves(before), 0u);
   EXPECT_EQ(moves(outer), 2u);
}

/* The outer loop's base holds through the inner one */
TEST_F(TexBase, OuterLoop)
{
   agx_block *before = cur;
   loop([&]() {
      fetch(far);
      loop([&]() { fetch(far); });
   });

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 1u);
}

/* A block that also leads past the loop does not pay for it */
TEST_F(TexBase, AheadLeadsElsewhere)
{
   agx_block *before = cur, *header = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(before, header);
   agx_block_add_successor(before, after);
   agx_block_add_successor(header, header);
   agx_block_add_successor(header, after);
   cur = header;
   fetch(far);

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 0u);
}

/* A loop inside other control flow: the move stands ahead of its push_exec,
 * which stays the block's last instruction */
TEST_F(TexBase, AheadPushesLanes)
{
   agx_block *before = cur;
   b->cursor = agx_after_block(before);
   agx_instr *push = agx_push_exec(b, 1);
   loop([&]() { fetch(far); });

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 1u);
   EXPECT_EQ(agx_last_instr(before), push);
}

/* Nor one that ends by bringing lanes back: the move would not run for them */
TEST_F(TexBase, AheadPopsLanes)
{
   agx_block *before = cur;
   b->cursor = agx_after_block(before);
   agx_pop_exec(b, 1);
   loop([&]() { fetch(far); });

   EXPECT_EQ(pass(), 1u);
   EXPECT_EQ(moves(before), 0u);
}

/* A base in registers is not carried round */
TEST_F(TexBase, Register)
{
   agx_block *before = cur;
   fetch(reg);
   loop([&]() {
      fetch(reg);
      write(reg);
   });

   EXPECT_EQ(pass(), 2u);
   EXPECT_EQ(moves(before), 1u);
}

TEST_F(TexBase, Random)
{
   for (unsigned seed = 0; seed < 3000 && !HasFailure(); ++seed) {
      if (seed) {
         ralloc_free(mem_ctx);
         init();
      }

      std::mt19937 rng(seed);
      random(rng, 0);
      pass();

      for (unsigned path = 0; path < 20; ++path)
         walk(rng);

      if (HasFailure())
         ADD_FAILURE() << "seed " << seed;
   }
}
