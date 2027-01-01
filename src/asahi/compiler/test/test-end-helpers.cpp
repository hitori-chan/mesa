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

/* agx3_end_helpers: fragment programs of nested ifs and loops with samples,
 * derivatives and the other instructions that read a quad's lanes. Whatever
 * the pass marks as the helper lanes' end, no instruction that reads another
 * lane may run after it: its derivative would be wrong, so the picture. The
 * programs run for a group of lanes by the nesting counter's rules, as
 * test-tail-ifs.cpp's. */
struct lane_reader {
   enum agx_opcode op;
   unsigned srcs;
   enum agx_sr sr;
};

/* Every instruction that reads another lane of its quad or its group and
 * cannot have the end, by this test's own list: the pass's is not asked */
static const lane_reader READERS[] = {
   {AGX_OPCODE_QUAD_SHUFFLE, 2},
   {AGX_OPCODE_QUAD_SHUFFLE_XOR, 2},
   {AGX_OPCODE_QUAD_SHUFFLE_UP, 2},
   {AGX_OPCODE_QUAD_SHUFFLE_DOWN, 2},
   {AGX_OPCODE_SHUFFLE, 2},
   {AGX_OPCODE_SHUFFLE_XOR, 2},
   {AGX_OPCODE_SHUFFLE_UP, 2},
   {AGX_OPCODE_SHUFFLE_DOWN, 2},
   {AGX_OPCODE_QUAD_REDUCE, 1},
   {AGX_OPCODE_SIMD_REDUCE, 1},
   {AGX_OPCODE_QUAD_PREFIX, 1},
   {AGX_OPCODE_SIMD_PREFIX, 1},
   {AGX_OPCODE_BALLOT, 1},
   {AGX_OPCODE_QUAD_BALLOT, 1},
   {AGX_OPCODE_ICMP_BALLOT, 2},
   {AGX_OPCODE_FCMP_BALLOT, 2},
   {AGX_OPCODE_ICMP_QUAD_BALLOT, 2},
   {AGX_OPCODE_FCMP_QUAD_BALLOT, 2},
   {AGX_OPCODE_GET_SR, 0, AGX_SR_ACTIVE_THREAD_INDEX_IN_QUAD},
   {AGX_OPCODE_GET_SR, 0, AGX_SR_TOTAL_ACTIVE_THREADS_IN_QUAD},
   {AGX_OPCODE_GET_SR, 0, AGX_SR_ACTIVE_THREAD_INDEX_IN_SUBGROUP},
   {AGX_OPCODE_GET_SR, 0, AGX_SR_TOTAL_ACTIVE_THREADS_IN_SUBGROUP},
   {AGX_OPCODE_GET_SR_COVERAGE, 0, AGX_SR_COVERAGE_MASK},
   {AGX_OPCODE_GET_SR_BARRIER, 0, AGX_SR_COVERAGE_MASK},
};

class EndHelpers : public testing::Test {
 protected:
   static const unsigned LANES = 6;

   EndHelpers()
   {
      init();
   }

   ~EndHelpers()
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
      ctx->stage = MESA_SHADER_FRAGMENT;
      cur = agx_start_block(ctx);
      ids = nesting = total = 0;
      brk = NULL;
   }

   /* agx_create_block */
   agx_block *add()
   {
      cur = agx_test_block(ctx);
      cur->divergent = total > 0;
      return cur;
   }

   void at_end()
   {
      b->cursor = agx_after_block(cur);
   }

   agx_instr *work()
   {
      at_end();
      return agx_unit_test(b, agx_immediate(ids++));
   }

   /* A sample with an automatic LOD, or at a LOD of its own */
   agx_instr *sample(enum agx_lod_mode lod = AGX_LOD_MODE_AUTO_LOD)
   {
      agx_index xy = agx_register(0, AGX_SIZE_32);
      agx_index rgba = agx_register(2 * 4, AGX_SIZE_32);
      xy.channels_m1 = 1;
      rgba.channels_m1 = 3;

      at_end();
      return agx_texture_sample_to(b, rgba, xy, agx_zero(), agx_zero(),
                                   agx_immediate(0), agx_immediate(0),
                                   agx_null(), agx_null(), AGX_DIM_2D, lod,
                                   0xf, false, false, false, AGX_GATHER_NONE,
                                   false);
   }

   /* With gradients and a minimum LOD, a 2D texture read as layer 0 of an
    * array: code 399, the only sample of Apple's programs after an end */
   agx_instr *grad()
   {
      agx_instr *I = sample(AGX_LOD_MODE_LOD_GRAD_MIN);
      I->g15_layer0 = true;
      return I;
   }

   static bool own_gradients(const agx_instr *I)
   {
      return I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
             I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN && I->g15_layer0 &&
             !I->shadow && I->gather == AGX_GATHER_NONE;
   }

   agx_instr *dfdx()
   {
      at_end();
      return agx_dfdx_to(b, agx_register(16, AGX_SIZE_32),
                         agx_register(18, AGX_SIZE_32));
   }

   agx_instr *sr(enum agx_sr which)
   {
      at_end();
      return agx_get_sr_coverage_to(b, agx_register(20, AGX_SIZE_32), which);
   }

   /* One of the readers that cannot have the end: each in its turn */
   agx_instr *lane_op(unsigned which)
   {
      const lane_reader &r = READERS[which % ARRAY_SIZE(READERS)];

      at_end();
      agx_instr *I = agx_alloc_instr(b, r.op, 1, r.srcs);
      I->dest[0] = agx_register(12, AGX_SIZE_32);
      for (unsigned s = 0; s < r.srcs; ++s)
         I->src[s] = agx_register(16 + 4 * s, AGX_SIZE_32);
      if (!r.srcs)
         I->sr = r.sr;

      agx_builder_insert(&b->cursor, I);
      return I;
   }

   agx_instr *lane_op()
   {
      return lane_op(turn++);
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
      after->divergent = total > 0;
   }

   void break_if()
   {
      if_([&]() {
         at_end();
         agx_block_add_successor(cur, brk);
         agx_break(b, nesting + 1, brk);
      });
   }

   /* What reads another lane, by this test's own list: a sample but the one
    * form with gradients, a derivative and READERS */
   static bool reads_lanes(const agx_instr *I)
   {
      switch (I->op) {
      case AGX_OPCODE_TEXTURE_SAMPLE:
         return !own_gradients(I);
      case AGX_OPCODE_DFDX:
      case AGX_OPCODE_DFDY:
         return true;
      case AGX_OPCODE_GET_SR:
      case AGX_OPCODE_GET_SR_BARRIER:
      case AGX_OPCODE_GET_SR_COVERAGE:
         for (unsigned i = 0; i < ARRAY_SIZE(READERS); ++i) {
            if (!READERS[i].srcs && READERS[i].sr == I->sr)
               return true;
         }

         return false;
      default:
         for (unsigned i = 0; i < ARRAY_SIZE(READERS); ++i) {
            if (READERS[i].srcs && READERS[i].op == I->op)
               return true;
         }

         return false;
      }
   }

   /* Whether a lane passes a condition the nth time it asks */
   static bool passes(unsigned id, unsigned lane, unsigned n)
   {
      std::mt19937 rng(id * 977 + lane * 31 + n);
      return n > 3 || rng() % 2;
   }

   /* Runs the program for a group of lanes: the instructions that read lanes
    * with a lane running, after the group came by an end. The group comes by
    * every instruction it does not jump over, with a lane running or not, and
    * the lanes may end at the first mark it meets. */
   unsigned late_readers()
   {
      unsigned late = 0;
      bool ended = false;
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

         for (unsigned l = 0; l < LANES; ++l) {
            cond[l] = stale() & 1;

            if (off[l] == 0 && I->nr_srcs == 2 && !reads_lanes(I)) {
               bool all = agx_is_equiv(I->src[0], agx_zero());
               unsigned id = I->src[0].value;
               cond[l] =
                  all || passes(id, l, asked[{id, l}]++) != !I->invert_cond;
            }
         }

         if (ended && mask && reads_lanes(I))
            ++late;
         ended |= I->g15_end_helpers;

         switch (I->op) {
         case AGX_OPCODE_UNIT_TEST:
         case AGX_OPCODE_TEXTURE_SAMPLE:
         case AGX_OPCODE_DFDX:
         case AGX_OPCODE_DFDY:
         case AGX_OPCODE_GET_SR:
         case AGX_OPCODE_GET_SR_BARRIER:
         case AGX_OPCODE_GET_SR_COVERAGE:
            break;
         case AGX_OPCODE_IF_ICMP:
         case AGX_OPCODE_IF_FCMP:
            for (unsigned l = 0; l < LANES; ++l)
               off[l] = off[l] ? off[l] + 1 : !cond[l];
            break;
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
            for (unsigned l = 0; l < LANES; ++l) {
               off[l] -= MIN2(off[l], I->nest);
               /* The one with the end is the program's top level again */
               if (I->g15_end_helpers) {
                  EXPECT_EQ(off[l], 0u) << "a lane waits past the end";
               }
            }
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
         default:
            /* The rest of READERS change no lane's mask */
            EXPECT_TRUE(reads_lanes(I)) << "instruction " << I->op;
         }
      }

      for (unsigned l = 0; l < LANES; ++l)
         EXPECT_EQ(off[l], 0u) << "lane " << l << " does not run at the end";

      return late;
   }

   /* The instructions with an end, in program order; and that none that reads
    * lanes comes after the first in the code, nor a branch back after a
    * pop_exec's, nor another end after it */
   std::vector<agx_instr *> ends()
   {
      std::vector<agx_instr *> out;
      bool pop = false;

      agx_foreach_block(ctx, block) {
         agx_foreach_instr_in_block(block, I) {
            if (!out.empty()) {
               EXPECT_FALSE(reads_lanes(I)) << "a lane reader after the end";
            }
            if (pop) {
               EXPECT_NE(I->op, AGX_OPCODE_JMP_EXEC_ANY) << "a loop after it";
               EXPECT_FALSE(I->g15_end_helpers) << "an end after the pop's";
            }

            if (I->g15_end_helpers) {
               EXPECT_TRUE(I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                           I->op == AGX_OPCODE_DFDX ||
                           I->op == AGX_OPCODE_DFDY ||
                           I->op == AGX_OPCODE_POP_EXEC)
                  << "a carrier that Apple's programs may have, not ours";
               pop |= I->op == AGX_OPCODE_POP_EXEC;
               out.push_back(I);
            }
         }
      }

      return out;
   }

   std::vector<agx_instr *> pops()
   {
      std::vector<agx_instr *> out;

      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_POP_EXEC)
            out.push_back(I);
      }

      return out;
   }

   std::string bytes(agx_instr *I)
   {
      struct util_dynarray emission, fixups;
      std::string s;
      char buf[3];

      util_dynarray_init(&emission, mem_ctx);
      util_dynarray_init(&fixups, mem_ctx);
      I->g15_nosync = true;
      agx3_pack_instr(&emission, &fixups, I, 0, NULL);

      for (unsigned i = 0; i < emission.size; i++) {
         snprintf(buf, sizeof(buf), "%02x", ((const uint8_t *)emission.data)[i]);
         s += buf;
      }

      return s;
   }

   /* The pass on the program as built, and as the passes before it leave its
    * control flow */
   std::vector<agx_instr *> pass(bool cf_passes = false)
   {
      if (cf_passes) {
         agx_opt_empty_else(ctx);
         agx_opt_break_if(ctx);
         agx_opt_jmp_none(ctx);
         agx_opt_tail_ifs(ctx);
      }

      agx3_end_helpers(ctx);
      EXPECT_EQ(late_readers(), 0u);
      return ends();
   }

   typedef std::vector<agx_instr *> marks;

   void random(std::mt19937 &rng, unsigned depth)
   {
      for (unsigned n = 1 + rng() % 3; n; --n) {
         unsigned what = rng() % 10;

         if (what < 3 || depth == 5) {
            for (unsigned k = 1 + rng() % 4; k; --k)
               reader(rng);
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

   virtual void reader(std::mt19937 &rng)
   {
      switch (rng() % 12) {
      case 0:
      case 1:
         sample();
         break;
      case 2:
         sample(AGX_LOD_MODE_LOD_MIN);
         break;
      case 3:
         dfdx();
         break;
      case 4:
         sr(AGX_SR_IS_ACTIVE_THREAD);
         break;
      case 5:
         sr(rng() % 2 ? AGX_SR_COVERAGE_MASK
                      : AGX_SR_ACTIVE_THREAD_INDEX_IN_QUAD);
         break;
      case 6:
         lane_op();
         break;
      case 7:
      case 8:
         if (rng() % 8 == 0)
            grad()->gather = AGX_GATHER_R;
         else
            grad();
         break;
      case 9:
         sample(rng() % 2 ? AGX_LOD_MODE_LOD_GRAD : AGX_LOD_MODE_LOD_GRAD_MIN);
         break;
      default:
         work();
      }
   }

   void *mem_ctx;
   struct agx_shader_key key = {};
   agx_builder *b;
   agx_context *ctx;
   agx_block *cur, *brk;
   unsigned ids, nesting, total;
   unsigned turn = 0;
};

TEST_F(EndHelpers, LastSample)
{
   sample();
   work();
   agx_instr *last = sample();
   work();

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, LastDerivative)
{
   sample();
   agx_instr *last = dfdx();
   work();

   EXPECT_EQ(pass(), marks{last});
}

/* A quad operation cannot carry the end, and needs the lanes */
TEST_F(EndHelpers, ShuffleAfterTheSample)
{
   sample();
   lane_op();
   work();

   EXPECT_EQ(pass(), marks{});
}

/* A loop at the top level: its own pop_exec, "jmp_exec_any, pop_exec" with
 * the end as in 6 of Apple's mains */
TEST_F(EndHelpers, LoopRunsItAgain)
{
   loop([&]() { sample(); });
   work();

   marks pop = pops();
   ASSERT_EQ(pop.size(), 2u);
   EXPECT_EQ(pass(), marks{pop[1]});
}

/* A loop after the last sample does not run it again */
TEST_F(EndHelpers, LoopAfterIt)
{
   agx_instr *last = sample();
   loop([&]() { work(); });

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, NotInAComputeShader)
{
   ctx->stage = MESA_SHADER_COMPUTE;
   sample();

   EXPECT_EQ(pass(), marks{});
}

/* sr4 after the end: the coverage word of a discard or a depth write, read
 * by the lanes that still run */
TEST_F(EndHelpers, ActiveThreadAfterTheSample)
{
   agx_instr *last = sample();
   sr(AGX_SR_IS_ACTIVE_THREAD);
   work();

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, ActiveThreadInABranchAfterIt)
{
   agx_instr *last = dfdx();
   if_([&]() { sr(AGX_SR_IS_ACTIVE_THREAD); });

   EXPECT_EQ(pass(), marks{last});
}

/* The coverage and the quad's lane registers are the helpers' too */
TEST_F(EndHelpers, CoverageAfterTheSample)
{
   for (enum agx_sr which :
        {AGX_SR_COVERAGE_MASK, AGX_SR_ACTIVE_THREAD_INDEX_IN_QUAD,
         AGX_SR_TOTAL_ACTIVE_THREADS_IN_QUAD,
         AGX_SR_ACTIVE_THREAD_INDEX_IN_SUBGROUP,
         AGX_SR_TOTAL_ACTIVE_THREADS_IN_SUBGROUP}) {
      ralloc_free(mem_ctx);
      init();
      sample();
      sr(which);
      work();

      EXPECT_EQ(pass(), marks{}) << which;
   }
}

/* A sample with gradients needs no other lane */
TEST_F(EndHelpers, GradientsAfterTheSample)
{
   agx_instr *last = sample();
   grad();
   if_([&]() { grad(); });
   work();

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, GradientsAfterTheDerivative)
{
   dfdx();
   agx_instr *last = dfdx();
   grad();
   sr(AGX_SR_IS_ACTIVE_THREAD);

   EXPECT_EQ(pass(), marks{last});
}

/* With no other place, the last one has the end, as it had */
TEST_F(EndHelpers, GradientsOnly)
{
   grad();
   agx_instr *last = grad();
   work();

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, GradientsAfterAShuffle)
{
   sample();
   lane_op();
   grad();
   agx_instr *last = grad();

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, GradientsAfterALoopsSample)
{
   agx_instr *last = NULL;

   if_([&]() {
      loop([&]() { sample(); });
      grad();
      last = grad();
   });

   /* and the if's pop_exec, for the groups that went around it */
   EXPECT_EQ(pass(), (marks{last, pops().back()}));
}

TEST_F(EndHelpers, GradientsInTheLoop)
{
   loop([&]() {
      sample();
      grad();
   });

   EXPECT_EQ(pass(), marks{pops().back()});
}

/* Only the form Apple's programs have after an end: gradients without a
 * minimum, with a layer of its own, with a compare or gathered read as any
 * sample */
TEST_F(EndHelpers, OtherGradients)
{
   for (unsigned form = 0; form < 4; ++form) {
      ralloc_free(mem_ctx);
      init();
      sample();

      agx_instr *last = sample(form == 0 ? AGX_LOD_MODE_LOD_GRAD
                                         : AGX_LOD_MODE_LOD_GRAD_MIN);
      last->g15_layer0 = form != 1;
      last->shadow = form == 2;
      last->gather = form == 3 ? AGX_GATHER_R : AGX_GATHER_NONE;
      work();

      EXPECT_EQ(pass(), marks{last}) << form;
   }
}

/* A loop in an if: the if's pop_exec, which every group comes by, not the
 * loop's own ("jmp_exec_any, pop_exec 2, pop_exec 1" with the end on the
 * last, as in 19 of Apple's mains) */
TEST_F(EndHelpers, LoopInAnIf)
{
   if_([&]() {
      loop([&]() { sample(); });
      work();
   });
   work();

   EXPECT_EQ(pass(), marks{pops().back()});
}

TEST_F(EndHelpers, LoopInAnElse)
{
   if_([&]() { work(); },
       [&]() {
          loop([&]() {
             dfdx();
             if_([&]() { sample(); });
          });
       });
   work();

   EXPECT_EQ(pass(), marks{pops().back()});
}

/* No branch back after an end */
TEST_F(EndHelpers, LoopAfterTheLoop)
{
   loop([&]() { sample(); });
   loop([&]() { work(); });
   if_([&]() { work(); });

   marks pop = pops();
   ASSERT_EQ(pop.size(), 5u);
   EXPECT_EQ(pass(), marks{pop[3]});
}

TEST_F(EndHelpers, ShuffleInALoop)
{
   sample();
   loop([&]() { lane_op(); });
   work();

   EXPECT_EQ(pass(), marks{pops().back()});
}

/* After the pop_exec nothing else has one */
TEST_F(EndHelpers, GradientsAfterTheLoop)
{
   loop([&]() { sample(); });
   grad();
   if_([&]() { grad(); });

   EXPECT_EQ(pass(), marks{pops()[1]});
}

/* A reader in a branch keeps the end itself, and no pop_exec has one */
TEST_F(EndHelpers, NoPopWithoutALoop)
{
   agx_instr *last = NULL;

   if_([&]() { last = sample(); });
   work();

   EXPECT_EQ(pass(), marks{last});
}

TEST_F(EndHelpers, ReaderAfterTheLoop)
{
   loop([&]() { sample(); });
   if_([&]() { lane_op(); });

   EXPECT_EQ(pass(), marks{});
}

/* Apple's have 1 or 2 levels */
TEST_F(EndHelpers, ThreeLevels)
{
   loop([&]() { sample(); });
   work();
   pops().back()->nest = 3;

   agx3_end_helpers(ctx);
   agx_foreach_instr_global(ctx, I)
      EXPECT_FALSE(I->g15_end_helpers);
}

/* Apple's bytes: 0f0e04010000 in 643 mains' ends, 0f0e04020000 in 132 */
TEST_F(EndHelpers, PopExecBytes)
{
   agx_instr *I = agx_pop_exec(b, 1);

   EXPECT_EQ(bytes(I), "0f0604010000");
   I->g15_end_helpers = true;
   EXPECT_EQ(bytes(I), "0f0e04010000");
   I->nest = 2;
   EXPECT_EQ(bytes(I), "0f0e04020000");
}

TEST_F(EndHelpers, Random)
{
   unsigned with = 0;

   for (unsigned seed = 0; seed < 4000; ++seed) {
      std::mt19937 rng(seed);

      ralloc_free(mem_ctx);
      init();
      random(rng, 0);
      work();

      SCOPED_TRACE(seed);
      with += !pass(seed & 1).empty();
   }

   /* and it does end them in a fair share */
   EXPECT_GT(with, 400u);
}

TEST_F(EndHelpers, EveryReader)
{
   for (unsigned i = 0; i < ARRAY_SIZE(READERS); ++i) {
      ralloc_free(mem_ctx);
      init();

      agx_instr *first = sample();
      work();
      agx_instr *I = lane_op(i);
      work();

      ASSERT_TRUE(reads_lanes(I)) << i;
      EXPECT_EQ(pass(), marks{}) << i;
      EXPECT_FALSE(first->g15_end_helpers) << i;
   }
}

TEST_F(EndHelpers, TellsOfTheActiveThread)
{
   struct agx_shader_info info = {};
   ctx->out = &info;

   sample();
   work();
   pass();
   EXPECT_FALSE(info.helpers_end_active);

   sr(AGX_SR_IS_ACTIVE_THREAD);
   pass();
   EXPECT_TRUE(info.helpers_end_active);
}

TEST_F(EndHelpers, TellsOfTheGradients)
{
   struct agx_shader_info info = {};
   ctx->out = &info;

   sample();
   work();
   pass();
   EXPECT_FALSE(info.helpers_end_grad);

   grad();
   pass();
   EXPECT_TRUE(info.helpers_end_grad);
}

/* The sample between the loops is the earlier place, and every group comes
 * by it */
TEST_F(EndHelpers, GradientsBetweenTheLoops)
{
   loop([&]() { sample(); });
   agx_instr *last = grad();
   loop([&]() { work(); });
   work();

   EXPECT_EQ(pass(), marks{last});
}

/* Not every group comes by one in a branch: the pop_exec is for the rest */
TEST_F(EndHelpers, GradientsInAnIfBetweenTheLoops)
{
   agx_instr *last = NULL;

   loop([&]() { sample(); });
   if_([&]() { last = grad(); });
   loop([&]() { work(); });
   work();

   EXPECT_EQ(pass(), (marks{last, pops().back()}));
}

/* A loop runs the one between them again: the pop_exec alone */
TEST_F(EndHelpers, GradientsInALoopBetweenTheLoops)
{
   loop([&]() { sample(); });
   loop([&]() { grad(); });
   loop([&]() { work(); });
   work();

   EXPECT_EQ(pass(), marks{pops().back()});
}

TEST_F(EndHelpers, TellsOfThePop)
{
   struct agx_shader_info info = {};
   ctx->out = &info;

   loop([&]() { sample(); });
   work();
   pass();
   EXPECT_TRUE(info.helpers_end_pop);
}
