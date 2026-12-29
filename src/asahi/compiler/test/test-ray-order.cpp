/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <algorithm>
#include <functional>
#include <map>
#include <random>
#include <vector>
#include "agx_debug.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* AGX_G15_LAT=raylat and scswait; meson runs these without spaces too */
class RayOrder : public testing::Test {
 protected:
   RayOrder()
   {
      start();
   }

   ~RayOrder()
   {
      ralloc_free(mem_ctx);
   }

   void start()
   {
      ralloc_free(mem_ctx);
      mem_ctx = ralloc_context(NULL);
      key.dev.gpu_generation = 15;
      key.ray_program = key.secondary = true;

      b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      info = {};
   }

   bool on(uint64_t arm)
   {
      return agx_g15_latency() & arm;
   }

   agx_index temp()
   {
      return agx_temp(ctx, AGX_SIZE_32);
   }

   agx_index scs(agx_index base, unsigned offset)
   {
      agx_index d = temp();
      agx_scs_load_to(b, d, base, agx_zero(), AGX_FORMAT_I32, 1, 0, offset);
      return d;
   }

   std::vector<agx_instr *> instrs()
   {
      std::vector<agx_instr *> v;
      agx_foreach_instr_global(ctx, I)
         v.push_back(I);
      return v;
   }

   static bool scs_store(const agx_instr *I)
   {
      return I->op == AGX_OPCODE_SCS_STORE;
   }

   static bool scs_any(const agx_instr *I)
   {
      return scs_store(I) || I->op == AGX_OPCODE_SCS_LOAD;
   }

   static bool dev_store(const agx_instr *I)
   {
      return I->op == AGX_OPCODE_DEVICE_STORE;
   }

   static bool dev_any(const agx_instr *I)
   {
      return dev_store(I) || I->op == AGX_OPCODE_DEVICE_LOAD;
   }

   /* What hands the ray to the unit or takes it back, and a release */
   static bool hands(const agx_instr *I)
   {
      return I->op == AGX_OPCODE_RAY_BARRIER ||
             I->op == AGX_OPCODE_UPDATE_BVH ||
             I->op == AGX_OPCODE_SCS_RELEASE;
   }

   /* The most halves live at once, a value from its write to its last read */
   unsigned peak()
   {
      std::vector<agx_instr *> last(ctx->alloc);
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_src(I, s) {
            last[I->src[s].value] = I;
         }
      }

      unsigned live = 0, most = 0;
      agx_foreach_instr_global(ctx, I) {
         std::vector<unsigned> done;
         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            if (last[v] == I && std::find(done.begin(), done.end(), v) == done.end()) {
               done.push_back(v);
               live -= agx_index_size_16(I->src[s]);
            }
         }

         agx_foreach_ssa_dest(I, d) {
            live += agx_index_size_16(I->dest[d]);
         }
         most = MAX2(most, live);
      }
      return most;
   }

   /* n loads, each read by the next of a chain of sums: side by side they
    * take 2n halves, one after the other 4 */
   void sums(unsigned n)
   {
      agx_index x = temp(), sum = x;
      agx_mov_to(b, x, agx_uniform(0, AGX_SIZE_32));
      for (unsigned i = 0; i < n; ++i) {
         agx_index d = temp();
         agx_fadd_to(b, d, sum, scs(x, 4 * i));
         sum = d;
      }
      agx_unit_test(b, sum);
   }

   void *mem_ctx = NULL;
   struct agx_shader_info info = {};
   struct agx_shader_key key = {};
   agx_builder *b;
   agx_context *ctx;
};

/* Random blocks: the same instructions, each value defined before it is read,
 * a store on its side of every access of its own memory, and a barrier, a walk
 * handed on and a release on theirs of every access of any */
TEST_F(RayOrder, KeepsMemoryAndValues)
{
   if (!on(AGX_G15_LAT_RAYLAT))
      GTEST_SKIP();

   std::mt19937 rng(6503);
   unsigned moved = 0;

   for (unsigned run = 0; run < 300; ++run) {
      start();
      auto pick = [&](unsigned n) { return (unsigned)(rng() % n); };
      std::vector<agx_index> v;

      for (unsigned i = 0; i < 3; ++i) {
         v.push_back(temp());
         agx_mov_to(b, v[i], agx_uniform(2 * i, AGX_SIZE_32));
      }

      unsigned n = 5 + pick(80);
      for (unsigned i = 0; i < n; ++i) {
         auto any = [&]() { return v[v.size() - 1 - pick(MIN2(v.size(), 12))]; };
         agx_index base = agx_uniform(8, AGX_SIZE_64);
         agx_index d = temp();

         if (!pick(16)) {
            switch (pick(3)) {
            case 0:
               agx_ray_barrier(b, 2376);
               break;
            case 1:
               agx_update_bvh(b, base, any());
               break;
            default:
               agx_scs_release(b, any(), agx_zero(), 1 + pick(15), 0, 0);
               break;
            }
         }

         switch (pick(9)) {
         case 0:
            v.push_back(scs(any(), 4 * pick(8)));
            break;
         case 1:
            agx_scs_store(b, any(), any(), agx_zero(), AGX_FORMAT_I32, 1, 0,
                          4 * pick(8));
            break;
         case 2:
            agx_device_load_to(b, d, base, any(), AGX_FORMAT_I32, 1, 0, false);
            v.push_back(d);
            break;
         case 3:
            agx_device_store(b, any(), base, any(), AGX_FORMAT_I32, 1, 0, false);
            break;
         case 4:
            agx_rcp_to(b, d, any());
            v.push_back(d);
            break;
         case 5:
            agx_iadd_to(b, d, any(), any(), 0);
            v.push_back(d);
            break;
         default:
            agx_ffma_to(b, d, any(), any(), any());
            v.push_back(d);
            break;
         }
      }

      for (unsigned i = 0; i < 3; ++i)
         agx_unit_test(b, v[v.size() - 1 - i]);

      auto was = instrs();
      agx_validate(ctx, "test");
      agx_pressure_schedule(ctx);
      agx_validate(ctx, "scheduled");
      auto now = instrs();
      ASSERT_EQ(was.size(), now.size());
      moved += was != now;

      std::map<agx_instr *, unsigned> place;
      for (unsigned i = 0; i < now.size(); ++i)
         place[now[i]] = i;

      ASSERT_EQ(place.size(), was.size());
      std::vector<bool> defined(ctx->alloc);
      for (agx_instr *I : now) {
         agx_foreach_ssa_src(I, s) {
            ASSERT_TRUE(defined[I->src[s].value]) << "run " << run;
         }

         agx_foreach_ssa_dest(I, d) {
            defined[I->dest[d].value] = true;
         }
      }

      for (unsigned i = 0; i < was.size(); ++i) {
         for (unsigned j = i + 1; j < was.size(); ++j) {
            agx_instr *A = was[i], *B = was[j];
            bool ordered = (scs_any(A) && scs_any(B) &&
                            (scs_store(A) || scs_store(B))) ||
                           (dev_any(A) && dev_any(B) &&
                            (dev_store(A) || dev_store(B))) ||
                           (hands(A) && (hands(B) || scs_any(B) || dev_any(B))) ||
                           (hands(B) && (scs_any(A) || dev_any(A)));
            if (ordered) {
               ASSERT_LT(place[A], place[B]) << "run " << run;
            }
         }
      }
   }

   EXPECT_GT(moved, 200u);
}

/* Four chains one after the other run side by side */
TEST_F(RayOrder, InterleavesChains)
{
   if (!on(AGX_G15_LAT_RAYLAT))
      GTEST_SKIP();

   agx_index x = temp(), end[4];
   agx_mov_to(b, x, agx_uniform(0, AGX_SIZE_32));
   std::vector<agx_instr *> first;

   for (unsigned c = 0; c < 4; ++c) {
      end[c] = x;
      for (unsigned i = 0; i < 6; ++i) {
         agx_index d = temp();
         agx_instr *I = agx_ffma_to(b, d, end[c], x, x);
         if (!i)
            first.push_back(I);
         end[c] = d;
      }
   }

   for (unsigned c = 0; c < 4; ++c)
      agx_unit_test(b, end[c]);

   agx_pressure_schedule(ctx);
   auto now = instrs();

   for (agx_instr *I : first) {
      auto at = std::find(now.begin(), now.end(), I) - now.begin();
      EXPECT_LE(at, 6) << "every chain starts among the first instructions";
   }
}

/* What the unit reads when the walk goes on is written, and what it wrote is
 * read after it */
TEST_F(RayOrder, KeepsAStoreBeforeTheWalk)
{
   if (!on(AGX_G15_LAT_RAYLAT))
      GTEST_SKIP();

   agx_index x = temp(), y = temp();
   agx_mov_to(b, x, agx_uniform(0, AGX_SIZE_32));
   agx_rcp_to(b, y, x);
   agx_scs_store(b, y, x, agx_zero(), AGX_FORMAT_I32, 1, 0, 0);
   agx_scs_store(b, x, x, agx_zero(), AGX_FORMAT_I32, 1, 0, 4);
   agx_update_bvh(b, agx_uniform(8, AGX_SIZE_64), x);
   agx_unit_test(b, scs(x, 8));

   agx_pressure_schedule(ctx);

   std::vector<enum agx_opcode> memory;
   for (agx_instr *I : instrs()) {
      if (scs_any(I) || hands(I))
         memory.push_back(I->op);
   }

   std::vector<enum agx_opcode> want = {
      AGX_OPCODE_SCS_STORE, AGX_OPCODE_SCS_STORE, AGX_OPCODE_UPDATE_BVH,
      AGX_OPCODE_SCS_LOAD};
   EXPECT_EQ(memory, want);
}

/* Loads that would take more than the program has go out as far as the limit
 * lets them, 16 halves less of it beside the table base pairs */
TEST_F(RayOrder, StaysWithinTheRegisters)
{
   if (!on(AGX_G15_LAT_RAYLAT))
      GTEST_SKIP();

   sums(100);
   agx_pressure_schedule(ctx);
   EXPECT_EQ(info.latency_blocks, 1);
   EXPECT_GT(peak(), 88);
   EXPECT_LE(peak(), 104);

   start();
   sums(100);
   ctx->g15_tex_base = true;
   agx_pressure_schedule(ctx);
   EXPECT_EQ(info.latency_blocks, 1);
   EXPECT_GT(peak(), 60);
   EXPECT_LE(peak(), 88);
}

/* A program that spills is compiled again within its own tier, the order kept,
 * then without the order, then no more */
TEST_F(RayOrder, LeavesTheOrderOutOfTheLastTry)
{
   if (!on(AGX_G15_LAT_RAYLAT) || !on(AGX_G15_LAT_FITSPILL))
      GTEST_SKIP();

   sums(100);
   agx_pressure_schedule(ctx);
   EXPECT_TRUE(ctx->early_past_own);
   EXPECT_TRUE(ctx->ray_ordered);
   EXPECT_EQ(agx_without_to_fit(ctx), AGX_WITHOUT_LOWER_TIER);

   start();
   sums(100);
   ctx->early_own_tier = true;
   agx_pressure_schedule(ctx);
   EXPECT_FALSE(ctx->early_past_own);
   EXPECT_TRUE(ctx->ray_ordered);
   EXPECT_EQ(info.latency_blocks, 1);
   EXPECT_EQ(agx_without_to_fit(ctx), AGX_WITHOUT_RAY_ORDER);

   start();
   sums(100);
   ctx->early_own_tier = ctx->ray_unordered = true;
   agx_pressure_schedule(ctx);
   EXPECT_FALSE(ctx->ray_ordered);
   EXPECT_EQ(info.latency_blocks, 0);
   EXPECT_EQ(agx_without_to_fit(ctx), 0);
}

/* The loads go out together, waited for once, before the first reader; a
 * store waits for the loads before it */
TEST_F(RayOrder, WaitsAtTheFirstReader)
{
   if (!on(AGX_G15_LAT_SCSWAIT))
      GTEST_SKIP();

   auto reg = [](unsigned r) { return agx_register(2 * r, AGX_SIZE_32); };
   auto load = [&](unsigned r) {
      agx_scs_load_to(b, reg(r), reg(0), agx_zero(), AGX_FORMAT_I32, 1, 0, 4 * r);
   };
   auto ops = [&]() {
      std::vector<enum agx_opcode> v;
      agx_foreach_instr_global(ctx, I)
         v.push_back(I->op);
      return v;
   };

   load(1);
   load(2);
   agx_fadd_to(b, reg(5), reg(3), reg(4));
   agx_fadd_to(b, reg(6), reg(1), reg(5));
   agx_fadd_to(b, reg(7), reg(2), reg(5));
   load(1);
   agx_scs_store(b, reg(6), reg(0), agx_zero(), AGX_FORMAT_I32, 1, 0, 4);
   load(2);

   agx3_wait_tile_loads(ctx);

   std::vector<enum agx_opcode> want = {
      AGX_OPCODE_SCS_LOAD, AGX_OPCODE_SCS_LOAD,  AGX_OPCODE_FADD,
      AGX_OPCODE_WAIT,     AGX_OPCODE_FADD,      AGX_OPCODE_FADD,
      AGX_OPCODE_SCS_LOAD, AGX_OPCODE_WAIT,      AGX_OPCODE_SCS_STORE,
      AGX_OPCODE_SCS_LOAD, AGX_OPCODE_WAIT,
   };
   EXPECT_EQ(ops(), want);
}

/* A register that a load is still to write is not written before it, nor read,
 * whichever word of a vector it is; the words beside the vector are free */
TEST_F(RayOrder, WaitsForAWriteAndForAPartOfAVector)
{
   if (!on(AGX_G15_LAT_SCSWAIT))
      GTEST_SKIP();

   auto reg = [](unsigned r) { return agx_register(2 * r, AGX_SIZE_32); };
   auto vec = [&]() {
      agx_index d = agx_register(2 * 4, AGX_SIZE_32);
      d.channels_m1 = 3;
      agx_scs_load_to(b, d, reg(0), agx_zero(), AGX_FORMAT_I32, 0xf, 0, 0);
   };

   struct {
      std::function<void()> then;
      bool waits;
   } cases[] = {
      {[&]() { agx_mov_imm_to(b, reg(3), 1); }, false},
      {[&]() { agx_mov_imm_to(b, reg(4), 1); }, true},
      {[&]() { agx_mov_imm_to(b, reg(7), 1); }, true},
      {[&]() { agx_mov_imm_to(b, reg(8), 1); }, false},
      {[&]() { agx_fadd_to(b, reg(9), reg(6), reg(0)); }, true},
      {[&]() { agx_fadd_to(b, reg(9), reg(0), reg(7)); }, true},
      {[&]() { agx_fadd_to(b, reg(9), reg(3), reg(8)); }, false},
      {[&]() {
          agx_mov_imm_to(b, agx_register(2 * 5 + 1, AGX_SIZE_16), 1);
       },
       true},
   };

   for (auto &c : cases) {
      start();
      vec();
      c.then();
      agx3_wait_tile_loads(ctx);

      auto now = instrs();
      ASSERT_EQ(now.size(), 3u);
      EXPECT_EQ(now[1]->op == AGX_OPCODE_WAIT, c.waits)
         << "case " << &c - cases;
      EXPECT_EQ(now[2]->op == AGX_OPCODE_WAIT, !c.waits);
   }
}
