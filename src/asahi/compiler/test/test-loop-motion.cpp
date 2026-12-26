/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <map>
#include <random>
#include <vector>
#include "agx_debug.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* agx_opt_loop_motion (AGX_G15_LAT=licm): what a loop does the same in every
 * pass goes before it, as far as the registers go. Each program is run before
 * and after the pass along the same paths and must read the same values. */
class LoopMotion : public testing::Test {
 protected:
   LoopMotion()
   {
      init();
   }

   void init()
   {
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = 15;

      b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->loop_count = 1;

      /* before; header, one side, the rest of the pass; after */
      before = agx_start_block(ctx);
      header = agx_test_block(ctx);
      side = agx_test_block(ctx);
      latch = agx_test_block(ctx);
      after = agx_test_block(ctx);
      header->loop_header = true;

      agx_block_add_successor(before, header);
      agx_block_add_successor(header, side);
      agx_block_add_successor(header, latch);
      agx_block_add_successor(side, latch);
      agx_block_add_successor(latch, after);
      agx_block_add_successor(latch, header);

      /* What each pass has of its own */
      at(header);
      pass = agx_temp(ctx, AGX_SIZE_32);
      count = agx_phi_to(b, pass, 2);
      count->src[0] = agx_immediate(0);
      count->src[1] = next = agx_temp(ctx, AGX_SIZE_32);
   }

   ~LoopMotion()
   {
      ralloc_free(mem_ctx);
   }

   /* The end of the pass, before what else the test puts there */
   void step()
   {
      at(latch);
      agx_iadd_to(b, next, pass, agx_immediate(1), 0);
   }

   void at(agx_block *block)
   {
      b->cursor = agx_after_block(block);
   }

   static agx_index uniform(unsigned i)
   {
      return agx_uniform(2 * i, AGX_SIZE_32);
   }

   agx_index add(agx_index x, agx_index y)
   {
      agx_index d = agx_temp(ctx, AGX_SIZE_32);
      agx_iadd_to(b, d, x, y, 0);
      return d;
   }

   agx_index lxor(agx_index x, agx_index y)
   {
      agx_index d = agx_temp(ctx, AGX_SIZE_32);
      agx_bitop_to(b, d, x, y, 0x6);
      return d;
   }

   agx_index select(agx_index x, agx_index y, enum agx_icond cond)
   {
      agx_index d = agx_temp(ctx, AGX_SIZE_32);
      agx_icmpsel_to(b, d, x, y, x, y, cond);
      return d;
   }

   agx_index constant(uint32_t v)
   {
      agx_index d = agx_temp(ctx, AGX_SIZE_32);
      agx_mov_imm_to(b, d, v);
      return d;
   }

   /* The block that makes a value */
   agx_block *where(agx_index x)
   {
      agx_foreach_block(ctx, block) {
         agx_foreach_instr_in_block(block, I) {
            agx_foreach_ssa_dest(I, d) {
               if (I->dest[d].value == x.value)
                  return block;
            }
         }
      }

      return NULL;
   }

   unsigned value(std::map<unsigned, uint32_t> &ssa, agx_index x)
   {
      switch (x.type) {
      case AGX_INDEX_NORMAL:
         EXPECT_TRUE(ssa.count(x.value)) << "read before it is made";
         return ssa[x.value];
      case AGX_INDEX_UNIFORM:
         return 0x9e3779b9u * (1 + x.value);
      case AGX_INDEX_IMMEDIATE:
         return x.value;
      default:
         ADD_FAILURE() << "operand";
         return 0;
      }
   }

   /* The values the unit_tests read along a path */
   std::vector<uint32_t> run(const std::vector<agx_block *> &path)
   {
      std::map<unsigned, uint32_t> ssa;
      std::vector<uint32_t> read;
      agx_block *from = NULL;

      for (agx_block *block : path) {
         std::map<unsigned, uint32_t> phis;
         agx_foreach_phi_in_block(block, phi)
            phis[phi->dest[0].value] =
               value(ssa, phi->src[agx_predecessor_index(block, from)]);

         for (auto &p : phis)
            ssa[p.first] = p.second;

         agx_foreach_instr_in_block(block, I) {
            uint32_t s[4] = {0};
            if (I->op == AGX_OPCODE_PHI)
               continue;

            agx_foreach_src(I, i)
               s[i] = value(ssa, I->src[i]);

            switch (I->op) {
            case AGX_OPCODE_MOV_IMM:
               ssa[I->dest[0].value] = I->imm;
               break;
            case AGX_OPCODE_MOV:
               ssa[I->dest[0].value] = s[0];
               break;
            case AGX_OPCODE_IADD:
               ssa[I->dest[0].value] = s[0] + (s[1] << I->shift);
               break;
            case AGX_OPCODE_IMAD:
               ssa[I->dest[0].value] = s[0] * s[1] + (s[2] << I->shift);
               break;
            case AGX_OPCODE_BITOP:
               EXPECT_EQ(I->truth_table, 0x6);
               ssa[I->dest[0].value] = s[0] ^ s[1];
               break;
            case AGX_OPCODE_ICMPSEL:
               EXPECT_TRUE(I->icond == AGX_ICOND_ULT ||
                           I->icond == AGX_ICOND_UGT);
               ssa[I->dest[0].value] =
                  (I->icond == AGX_ICOND_ULT ? s[0] < s[1] : s[0] > s[1])
                     ? s[2]
                     : s[3];
               break;
            case AGX_OPCODE_QUAD_REDUCE:
               ssa[I->dest[0].value] = s[0] * 4 + 1;
               break;
            case AGX_OPCODE_UNIT_TEST:
               read.push_back(s[0]);
               break;
            default:
               ADD_FAILURE() << "instruction";
            }
         }

         from = block;
      }

      return read;
   }

   std::vector<std::vector<agx_block *>> paths()
   {
      return {
         {before, header, latch, after},
         {before, header, side, latch, after},
         {before, header, latch, header, side, latch, after},
         {before, header, side, latch, header, latch, header, side, latch,
          after},
      };
   }

   /* The most halves live in some blocks, by agx_compute_liveness */
   unsigned halves(const std::vector<agx_block *> &blocks)
   {
      std::map<unsigned, unsigned> size;
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d)
            size[I->dest[d].value] = agx_index_size_16(I->dest[d]);
      }

      agx_compute_liveness(ctx);
      unsigned most = 0;

      for (agx_block *block : blocks) {
         unsigned live = 0;
         U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
            live += size[v];

         most = MAX2(most, live);
         agx_foreach_instr_in_block_rev(block, I) {
            if (I->op == AGX_OPCODE_PHI)
               break;

            agx_foreach_ssa_src(I, s)
               live += I->src[s].kill ? size[I->src[s].value] : 0;

            most = MAX2(most, live);
            agx_foreach_ssa_dest(I, d)
               live -= size[I->dest[d].value];
         }
      }

      return most;
   }

   bool motion()
   {
      std::vector<std::vector<uint32_t>> was;
      for (auto &p : paths())
         was.push_back(run(p));

      bool progress = agx_opt_loop_motion(ctx);
      agx_validate(ctx, "agx_opt_loop_motion");

      unsigned i = 0;
      for (auto &p : paths())
         EXPECT_EQ(run(p), was[i++]);

      return progress;
   }

   void *mem_ctx;
   struct agx_shader_key key = {};
   agx_builder *b;
   agx_context *ctx;
   agx_block *before, *header, *side, *latch, *after;
   agx_index pass, next;
   agx_instr *count;
};

TEST_F(LoopMotion, WhatEveryPassDoes)
{
   at(header);
   agx_index one = add(uniform(0), uniform(1));
   agx_index two = lxor(one, uniform(2));
   agx_index own = add(two, pass);
   agx_index across = agx_temp(ctx, AGX_SIZE_32);
   agx_quad_reduce_to(b, across, two, AGX_SIMD_OP_IADD);
   agx_unit_test(b, own);
   agx_unit_test(b, across);

   at(side);
   agx_index skipped = add(uniform(3), uniform(4));
   agx_unit_test(b, skipped);

   step();
   agx_index last = lxor(two, uniform(5));
   agx_unit_test(b, last);

   EXPECT_TRUE(motion());

   EXPECT_EQ(where(one), before);
   EXPECT_EQ(where(two), before);
   EXPECT_EQ(where(last), before);

   /* Of this pass, read across lanes, and what a pass may skip */
   EXPECT_EQ(where(own), header);
   EXPECT_EQ(where(across), header);
   EXPECT_EQ(where(skipped), side);
}

TEST_F(LoopMotion, NothingToMove)
{
   at(header);
   agx_unit_test(b, add(pass, uniform(0)));
   step();

   EXPECT_FALSE(motion());
}

/* One constant made in two blocks takes one register before the loop */
TEST_F(LoopMotion, EqualValuesOnce)
{
   at(header);
   agx_index x = constant(0x12345678);
   agx_unit_test(b, add(x, pass));
   step();
   agx_index y = constant(0x12345678);
   agx_unit_test(b, lxor(y, pass));

   EXPECT_TRUE(motion());

   unsigned made = 0;
   agx_foreach_instr_global(ctx, I)
      made += I->op == AGX_OPCODE_MOV_IMM;

   EXPECT_EQ(made, 1u);
   EXPECT_EQ(where(x), before);
   EXPECT_EQ(where(y), nullptr);
}

/* The two differ by the condition alone */
TEST_F(LoopMotion, MinAndMax)
{
   at(before);
   agx_index x = add(uniform(0), uniform(1)), y = add(uniform(2), uniform(3));

   at(header);
   agx_index least = select(x, y, AGX_ICOND_ULT);
   agx_index most = select(x, y, AGX_ICOND_UGT);
   agx_unit_test(b, add(least, pass));
   agx_unit_test(b, add(most, pass));
   step();

   EXPECT_TRUE(motion());
   EXPECT_EQ(where(least), before);
   EXPECT_EQ(where(most), before);
}

/* A value only a phi reads would be copied on the phi's edge instead */
TEST_F(LoopMotion, PhisAlone)
{
   at(latch);
   agx_mov_imm_to(b, next, 5);
   at(header);
   agx_unit_test(b, pass);

   EXPECT_FALSE(motion());
   EXPECT_EQ(where(next), latch);
}

/* No room: values live through the loop take the registers up to the tier's
 * margin, and only what frees as much as it takes moves */
TEST_F(LoopMotion, WithinTheRegisters)
{
   at(before);
   std::vector<agx_index> through;
   for (unsigned i = 0; i < 84; ++i)
      through.push_back(add(uniform(i), uniform(i + 1)));
   agx_index sum_a = add(uniform(90), uniform(91));
   agx_index sum_b = add(uniform(92), uniform(93));

   at(header);
   std::vector<agx_index> moved;
   for (unsigned i = 0; i < 30; ++i) {
      moved.push_back(add(uniform(i), uniform(i + 2)));
      agx_unit_test(b, add(moved[i], pass));
   }

   /* Its two sources are read nowhere else */
   agx_index narrower = lxor(sum_a, sum_b);
   agx_unit_test(b, add(narrower, pass));
   step();

   at(after);
   for (agx_index x : through)
      agx_unit_test(b, x);

   unsigned was = halves({header, side, latch});
   EXPECT_TRUE(motion());
   EXPECT_EQ(where(narrower), before);

   unsigned out = 0;
   for (agx_index x : moved)
      out += where(x) == before;

   EXPECT_LT(out, 30u);
   EXPECT_LE(halves({header, side, latch}),
             MAX2(was, AGX_G15_MAX_HALFREGS - 16u));
}

/* A program over the registers keeps its loops as they are */
TEST_F(LoopMotion, OverTheRegisters)
{
   at(before);
   std::vector<agx_index> through;
   for (unsigned i = 0; i < 100; ++i)
      through.push_back(add(uniform(i), uniform(i + 1)));

   at(header);
   agx_index x = add(uniform(3), uniform(5));
   agx_unit_test(b, add(x, pass));
   step();

   at(after);
   for (agx_index v : through)
      agx_unit_test(b, v);

   EXPECT_FALSE(motion());
   EXPECT_EQ(where(x), header);
}

/* Any program reads the same values after, and the loop's registers stay
 * within the tier's margin or what the program had */
TEST_F(LoopMotion, Random)
{
   unsigned moved = 0;

   for (unsigned seed = 0; seed < 300; ++seed) {
      if (seed) {
         ralloc_free(mem_ctx);
         init();
      }

      std::mt19937 rng(seed);
      std::vector<agx_index> pool = {uniform(200)}, all;
      unsigned through = rng() % 90;

      auto pick = [&]() { return pool[rng() % pool.size()]; };
      auto make = [&](agx_block *block, unsigned n) {
         at(block);
         for (unsigned i = 0; i < n; ++i) {
            agx_index d = agx_temp(ctx, AGX_SIZE_32);
            switch (rng() % 7) {
            case 0:
               agx_mov_imm_to(b, d, 0x10000 + rng() % 5);
               break;
            case 1:
               agx_mov_to(b, d, uniform(rng() % 5));
               break;
            case 2:
               agx_imad_to(b, d, pick(), pick(), pick(), rng() % 3);
               break;
            case 3:
               agx_iadd_to(b, d, pick(), pick(), rng() % 3);
               break;
            case 4:
               agx_quad_reduce_to(b, d, pick(), AGX_SIMD_OP_IADD);
               break;
            case 5: {
               agx_index x = pick(), y = pick();
               agx_icmpsel_to(b, d, x, y, x, y,
                              rng() % 2 ? AGX_ICOND_ULT : AGX_ICOND_UGT);
               break;
            }
            default:
               agx_bitop_to(b, d, pick(), pick(), 0x6);
               break;
            }

            pool.push_back(d);
            if (rng() % 3 == 0)
               agx_unit_test(b, pick());
         }
      };

      make(before, 4 + through);
      std::vector<agx_index> outer = pool;

      pool.push_back(pass);
      make(header, 1 + rng() % 25);
      std::vector<agx_index> kept = pool;
      make(side, rng() % 6);
      pool = kept;
      step();
      make(latch, rng() % 25);
      agx_unit_test(b, pick());
      make(after, 3);

      at(after);
      for (unsigned i = 0; i < outer.size(); ++i) {
         if (i % 4)
            agx_unit_test(b, outer[i]);
      }

      unsigned was = halves({before, header, side, latch, after});
      moved += motion();
      EXPECT_LE(halves({header, side, latch}),
                MAX2(was, AGX_G15_MAX_HALFREGS - 16u));
      if (HasFailure()) {
         ADD_FAILURE() << "seed " << seed;
         break;
      }
   }

   EXPECT_GT(moved, 150u);
}
