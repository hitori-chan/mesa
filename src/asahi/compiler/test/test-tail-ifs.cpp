/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <map>
#include <random>
#include <vector>
#include "agx_debug.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* agx_opt_tail_ifs (AGX_G15_CF=tailif): programs of nested ifs and loops, as
 * instruction selection and the passes before leave them, run for a group of
 * lanes by the nesting counter's rules. Each instruction must run for the same
 * lanes, in the same order, before and after the pass. */
class TailIfs : public testing::Test {
 protected:
   static const unsigned LANES = 6;

   TailIfs()
   {
      init();
   }

   ~TailIfs()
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
      ids = nesting = total = 0;
      brk = NULL;
   }

   agx_block *add()
   {
      cur = agx_test_block(ctx);
      return cur;
   }

   void at_end()
   {
      b->cursor = agx_after_block(cur);
   }

   void work()
   {
      at_end();
      agx_unit_test(b, agx_immediate(ids++));
   }

   /* emit_if */
   void if_(std::function<void()> then, std::function<void()> other = nullptr)
   {
      agx_block *first = cur;
      at_end();
      agx_instr *I = agx_if_icmp(b, agx_immediate(ids++), agx_zero(), 1,
                                 AGX_ICOND_UEQ, true, NULL);
      ++nesting;
      ++total;

      agx_block *then_block = add();
      then();
      agx_block *end_then = cur;

      agx_block *else_block = add();
      if (other)
         other();
      agx_block *end_else = cur;

      I->target = else_block;
      b->cursor = agx_before_block(else_block);
      agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                    end_else);
      --nesting;
      --total;

      agx_block *after = add();
      agx_block_add_successor(first, then_block);
      agx_block_add_successor(first, else_block);
      if (!end_then->successors[0])
         agx_block_add_successor(end_then, after);
      agx_block_add_successor(end_else, after);

      b->cursor = agx_after_block(end_else);
      agx_pop_exec(b, 1);
   }

   /* emit_loop: what breaks names the block after the loop, made here first */
   void loop(std::function<void()> body)
   {
      unsigned pushed = nesting;
      agx_block *outer = brk;
      nesting = 0;
      ++total;

      agx_block *after = rzalloc(ctx, agx_block);
      util_dynarray_init(&after->predecessors, after);
      list_inithead(&after->instructions);
      brk = after;

      at_end();
      if (total > 1)
         agx_push_exec(b, 1);

      agx_block *before = cur, *header = add();
      header->loop_header = true;
      agx_block_add_successor(before, header);
      body();
      /* A pass always may leave */
      break_if();

      at_end();
      agx_jmp_exec_any(b, header);
      agx_pop_exec(b, 1);
      agx_block_add_successor(cur, header);

      list_addtail(&after->link, &ctx->blocks);
      after->index = ctx->num_blocks++;
      cur = after;
      brk = outer;
      nesting = pushed;
      --total;
   }

   void break_if()
   {
      if_([&]() {
         at_end();
         agx_block_add_successor(cur, brk);
         agx_break(b, nesting + 1, brk);
      });
   }

   /* Whether a lane passes a condition the nth time it asks */
   static bool passes(unsigned id, unsigned lane, unsigned n)
   {
      std::mt19937 rng(id * 977 + lane * 31 + n);
      return n > 3 || rng() % 2;
   }

   typedef std::vector<std::pair<unsigned, unsigned>> trace;

   trace run()
   {
      trace out;
      std::vector<agx_instr *> code;
      std::map<const agx_block *, unsigned> start, last;

      agx_foreach_block(ctx, block) {
         start[block] = code.size();
         agx_foreach_instr_in_block(block, I) {
            last[block] = code.size();
            code.push_back(I);
         }
      }

      unsigned off[LANES] = {0};
      std::map<std::pair<unsigned, unsigned>, unsigned> asked;
      std::mt19937 stale(1);

      for (unsigned pc = 0, steps = 0; pc < code.size(); ++pc) {
         agx_instr *I = code[pc];
         unsigned mask = 0;
         bool cond[LANES];

         EXPECT_LT(++steps, 200000u) << "it does not end";
         if (steps >= 200000)
            break;

         for (unsigned l = 0; l < LANES; ++l)
            mask |= (off[l] == 0) << l;

         /* A lane that does not run holds an old compare's result */
         for (unsigned l = 0; l < LANES; ++l) {
            cond[l] = stale() & 1;

            if (off[l] == 0 && I->nr_srcs == 2) {
               bool all = agx_is_equiv(I->src[0], agx_zero());
               unsigned id = I->src[0].value;
               cond[l] =
                  all || passes(id, l, asked[{id, l}]++) != !I->invert_cond;
            }
         }

         switch (I->op) {
         case AGX_OPCODE_UNIT_TEST:
            if (mask)
               out.push_back({I->src[0].value, mask});
            break;
         case AGX_OPCODE_IF_ICMP:
         case AGX_OPCODE_IF_FCMP:
            for (unsigned l = 0; l < LANES; ++l)
               off[l] = off[l] ? off[l] + 1 : !cond[l];
            break;
         /* The others that wait at n or less would come back: not used */
         case AGX_OPCODE_WHILE_ICMP:
            EXPECT_EQ(I->nest, 1u);
            for (unsigned l = 0; l < LANES; ++l)
               off[l] = off[l] ? off[l] : !cond[l];
            break;
         case AGX_OPCODE_ELSE_FCMP:
            for (unsigned l = 0; l < LANES; ++l)
               off[l] = off[l] < 2 ? !off[l] : off[l];
            break;
         case AGX_OPCODE_BREAK:
         case AGX_OPCODE_BREAK_IF_ICMP:
            for (unsigned l = 0; l < LANES; ++l) {
               if (off[l] == 0 && (I->op == AGX_OPCODE_BREAK || cond[l]))
                  off[l] = I->nest;
            }
            break;
         case AGX_OPCODE_POP_EXEC:
            for (unsigned l = 0; l < LANES; ++l)
               off[l] -= MIN2(off[l], I->nest);
            break;
         case AGX_OPCODE_JMP_EXEC_ANY:
            if (mask)
               pc = start[I->target] - 1;
            break;
         case AGX_OPCODE_JMP_EXEC_NONE:
            if (!mask)
               pc = start[I->target] - 1;
            break;
         case AGX_OPCODE_JMP_EXEC_NONE_AFTER:
            EXPECT_FALSE(list_is_empty(&I->target->instructions));
            if (!mask)
               pc = last[I->target] - 1;
            break;
         case AGX_OPCODE_GET_SR:
         case AGX_OPCODE_QUAD_SHUFFLE:
            break;
         default:
            ADD_FAILURE() << "instruction";
         }
      }

      for (unsigned l = 0; l < LANES; ++l)
         EXPECT_EQ(off[l], 0u) << "lane " << l << " does not run at the end";

      return out;
   }

   unsigned pops()
   {
      unsigned n = 0;
      agx_foreach_instr_global(ctx, I)
         n += I->op == AGX_OPCODE_POP_EXEC;
      return n;
   }

   /* The pops gone */
   unsigned pass()
   {
      agx_opt_empty_else(ctx);
      agx_opt_break_if(ctx);
      agx_opt_jmp_none(ctx);

      trace was = run();
      unsigned had = pops();
      bool progress = agx_opt_tail_ifs(ctx);

      EXPECT_EQ(run(), was);
      EXPECT_EQ(progress, pops() != had);
      return had - pops();
   }

   void random(std::mt19937 &rng, unsigned depth)
   {
      for (unsigned n = 1 + rng() % 3; n; --n) {
         unsigned what = rng() % 10;

         if (what < 3 || depth == 5) {
            for (unsigned k = 1 + rng() % 7; k; --k)
               work();
         } else if (what < 6) {
            if_([&]() { random(rng, depth + 1); });
         } else if (what < 8) {
            if_([&]() { random(rng, depth + 1); },
                [&]() { random(rng, depth + 1); });
         } else if (what < 9 && brk) {
            break_if();
         } else {
            loop([&]() { random(rng, depth + 1); });
         }
      }
   }

   void *mem_ctx;
   struct agx_shader_key key = {};
   agx_builder *b;
   agx_context *ctx;
   agx_block *cur, *brk;
   unsigned ids, nesting, total;
};

TEST_F(TailIfs, IfEndsIf)
{
   if_([&]() {
      work();
      if_([&]() { if_([&]() { work(); }); });
   });
   work();

   EXPECT_EQ(pass(), 2u);
}

TEST_F(TailIfs, IfEndsElse)
{
   if_([&]() { work(); },
       [&]() {
          work();
          if_([&]() { work(); });
       });
   work();

   EXPECT_EQ(pass(), 1u);
}

TEST_F(TailIfs, LoopEndsIf)
{
   if_([&]() {
      work();
      loop([&]() { work(); });
   });
   work();

   EXPECT_EQ(pass(), 1u);
}

/* What follows the inner if, an else of its own or the outer one's */
TEST_F(TailIfs, Kept)
{
   if_([&]() {
      if_([&]() { work(); });
      work();
   });
   if_([&]() { if_([&]() { work(); }, [&]() { work(); }); });
   if_([&]() { if_([&]() { work(); }); }, [&]() { work(); });
   work();

   EXPECT_EQ(pass(), 0u);
}

/* A break out of the inner if leaves the outer one and the loop */
TEST_F(TailIfs, BreakInside)
{
   loop([&]() {
      if_([&]() {
         work();
         if_([&]() {
            work();
            break_if();
            work();
         });
      });
      work();
   });
   work();

   EXPECT_EQ(pass(), 1u);
}

/* What the passes after this one put at a block's logical end comes before its
 * while, for the lanes that leave there too: the wait for a get_sr no
 * reader waited for, and the zero the shuffles' inactive lanes must read */
TEST_F(TailIfs, LogicalEnd)
{
   if_([&]() {
      at_end();
      agx_get_sr_to(b, agx_register(8, AGX_SIZE_32),
                    AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_quad_shuffle_to(b, agx_register(12, AGX_SIZE_32),
                          agx_register(16, AGX_SIZE_32),
                          agx_register(20, AGX_SIZE_16));
      if_([&]() { work(); });
   });
   work();
   ctx->any_quad_divergent_shuffle = true;

   EXPECT_EQ(pass(), 1u);
   agx_lower_divergent_shuffle(ctx);
   agx3_wait_srs(ctx);

   unsigned waits = 0, zeroes = 0, whiles = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_WHILE_ICMP) {
         EXPECT_EQ(waits, 1u);
         EXPECT_EQ(zeroes, 2u);
         whiles++;
      }

      waits += I->op == AGX_OPCODE_WAIT;
      zeroes += I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 1;
   }

   EXPECT_EQ(whiles, 1u);
   EXPECT_EQ(waits, 1u);
   EXPECT_EQ(zeroes, 2u);
}

TEST_F(TailIfs, Random)
{
   unsigned gone = 0;

   for (unsigned seed = 0; seed < 2000 && !HasFailure(); ++seed) {
      if (seed) {
         ralloc_free(mem_ctx);
         init();
      }

      std::mt19937 rng(seed);
      random(rng, 0);
      work();
      gone += pass();
      if (HasFailure())
         ADD_FAILURE() << "seed " << seed;
   }

   EXPECT_GT(gone, 1000u);
}
