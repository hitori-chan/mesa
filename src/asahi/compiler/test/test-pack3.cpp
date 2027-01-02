/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * The G15 packer against Apple's bytes: each case builds one instruction and
 * compares what agx3_pack_instr emits with the encoding of Metal's ray-query
 * kernel (macOS 27.0.1), changed only where the IR differs on purpose (ldscs's
 * load group, a wait Metal folded in, stscs's last-use flag on its data).
 */

#include "agx_debug.h"
#include "agx_test.h"

extern "C" {
#include "agx_nir.h"
}

#include <functional>
#include <gtest/gtest.h>

static std::string
hex(const struct util_dynarray *d)
{
   std::string s;
   char buf[3];

   for (unsigned i = 0; i < d->size; i++) {
      snprintf(buf, sizeof(buf), "%02x", ((const uint8_t *)d->data)[i]);
      s += buf;
   }

   return s;
}

class Pack3 : public testing::Test {
 protected:
   Pack3()
   {
      mem_ctx = ralloc_context(NULL);
      b = agx_test_builder(mem_ctx);
   }

   ~Pack3()
   {
      ralloc_free(mem_ctx);
   }

   std::string pack(agx_instr *I)
   {
      struct util_dynarray emission, fixups;
      util_dynarray_init(&emission, mem_ctx);
      util_dynarray_init(&fixups, mem_ctx);
      I->g15_nosync = true;
      agx3_pack_instr(&emission, &fixups, I, 0, NULL);
      return hex(&emission);
   }

   void *mem_ctx;
   agx_builder *b;
};

/* 32-bit registers and uniforms by their 32-bit number */
static agx_index
r32(unsigned n)
{
   return agx_register(2 * n, AGX_SIZE_32);
}

/* A 16-bit half by its number, r7h 15 */
static agx_index
r16(unsigned half)
{
   return agx_register(half, AGX_SIZE_16);
}

static agx_index
u32(unsigned n)
{
   return agx_uniform(2 * n, AGX_SIZE_32);
}

TEST_F(Pack3, LoadScs)
{
   /* ldscs 2, i32, x, r17, r0, r11, lsl 3, 0 (Metal's group 5) */
   EXPECT_EQ(pack(agx_scs_load_to(b, r32(17), r32(0), r32(11), AGX_FORMAT_I32,
                                  1, 3, 0)),
             "5f025422002c2000400500006800");

   /* ldscs 2, i8, x, r2l, r0, r11, lsl 3, 263 (Metal's waits for group 5) */
   EXPECT_EQ(pack(agx_scs_load_to(b, agx_register(4, AGX_SIZE_16), r32(0),
                                  r32(11), AGX_FORMAT_I8, 1, 3, 263)),
             "5f025404002c2000808583006800");

   /* ldscs 2, i32, x, r0, 0, 0, 0x600c: an absolute address */
   EXPECT_EQ(pack(agx_scs_load_to(b, r32(0), agx_zero(), agx_zero(),
                                  AGX_FORMAT_I32, 1, 0, 0x600c)),
             "5f02540000000000400406300200");
}

TEST_F(Pack3, StoreScs)
{
   agx_index v4 = agx_register(10, AGX_SIZE_32);

   /* stscs i32, xyzw, r5_r6_r7_r8, u60, r1, 0 */
   EXPECT_EQ(
      pack(agx_scs_store(b, v4, u32(60), r32(1), AGX_FORMAT_I32, 0xf, 0, 0)),
      "df02540a780420005c0500400800");

   /* stscs i32, xyzw, r5_r6_r7_r8, u59, r38, lsl 2, 256 */
   EXPECT_EQ(
      pack(agx_scs_store(b, v4, u32(59), r32(38), AGX_FORMAT_I32, 0xf, 2, 256)),
      "df02540a769820005c0520c00800");

   /* stscs i32, xy, r7_r8, r0, r11, lsl 3, 0 */
   EXPECT_EQ(pack(agx_scs_store(b, r32(7), r32(0), r32(11), AGX_FORMAT_I32, 0x3,
                                3, 0)),
             "df02540e002c2000640100000d00");

   /* stscs i32, xyzw, r0_r1_r2_r3, 0, 0, 0x6000 (Metal's waits for group 5
    * and marks r0 a last use) */
   EXPECT_EQ(pack(agx_scs_store(b, r32(0), agx_zero(), agx_zero(),
                                AGX_FORMAT_I32, 0xf, 0, 0x6000)),
             "df025400000000005c00004c0000");
}

TEST_F(Pack3, ReleaseScs)
{
   /* scs_release 15, i32, r0, r4l, lsl 4, 0 */
   EXPECT_EQ(
      pack(agx_scs_release(b, r32(0), agx_register(8, AGX_SIZE_16), 0xf, 4, 0)),
      "5f02540f00100000402d00006100");
}

TEST_F(Pack3, IntersectRay)
{
   /* mov cr4096, r37, group 0; mov cr4097, r8, group 0;
    * barrier 2376; intersect_ray du16, u46, u54, u62, 0, wait 0; wait 5 (the
    * walk's end, as Metal's next ldscs waits on group 5) */
   EXPECT_EQ(pack(agx_intersect_ray(b, agx_uniform(32, AGX_SIZE_64), u32(46),
                                    u32(54), u32(62), r32(37), r32(8), 0)),
             "0b4b2700420000001000"
             "1b112700420000001000"
             "070454480900"
             "5f10540000c125c0864f4c00"
             "0680");
}

TEST_F(Pack3, UpdateBvh)
{
   /* The replay's push (2026-11-23, #706): update_bvh r30_r31, r10, and the
    * index an immediate */
   agx_index heap = agx_register(60, AGX_SIZE_64);
   EXPECT_EQ(pack(agx_update_bvh(b, heap, r32(10))), "06fc5f04541e0a100c00");
   EXPECT_EQ(pack(agx_update_bvh(b, heap, agx_immediate(1))),
             "06fc5f04549e00000400");
}

TEST_F(Pack3, RayBarrier)
{
   /* Metal's trace-inst2ff kernel: before intersect_ray and continue_ray */
   EXPECT_EQ(pack(agx_ray_barrier(b, 2376)), "070454480900");
   EXPECT_EQ(pack(agx_ray_barrier(b, 2312)), "070454080900");
}

TEST_F(Pack3, ContinueRay)
{
   std::string s = pack(agx_continue_ray(b, r32(3), 4));

   /* continue_ray 4, wait 0, after the slot's mov to cr2 and barrier 2312;
    * wait 5 */
   ASSERT_GE(s.size(), 28u);
   EXPECT_EQ(s.substr(s.size() - 28), "070454080900"
                                      "5f1154040000"
                                      "0680");
}

static agx_index
lu(agx_index x)
{
   x.discard = true;
   return x;
}

TEST_F(Pack3, PackFloat)
{
   /* Apple's pack rgb10a2_unorm, r0, ^r4, ^r2, ^r1, ^r0 */
   EXPECT_EQ(pack(agx_pack_float_to(b, r32(0), lu(r32(4)), lu(r32(2)),
                                    lu(r32(1)), lu(r32(0)),
                                    AGX_PACK_FLOAT_MODE_RGB10A2_UNORM)),
             "a70654000210101000a0ea8b2411");

   /* Apple's pack rg11b10f, r0, ^r0, ^r1, ^r2, 0.015625 */
   EXPECT_EQ(pack(agx_pack_float_to(b, r32(0), lu(r32(0)), lu(r32(1)),
                                    lu(r32(2)), agx_immediate_f(0.015625),
                                    AGX_PACK_FLOAT_MODE_RG11B10F)),
             "a70654000200082010a0ca892408");

   /* A register in the fourth source of rg11b10f */
   EXPECT_NE(pack(agx_pack_float_to(b, r32(0), lu(r32(0)), lu(r32(1)),
                                    lu(r32(2)), lu(r32(3)),
                                    AGX_PACK_FLOAT_MODE_RG11B10F)),
             "");
}

TEST_F(Pack3, UnpackFloat)
{
   /* Apple's unpack rgb10a2_unorm_to_float r12_r13_r14_r15, ^r13 */
   agx_index d = r32(12);
   d.channels_m1 = 3;
   EXPECT_EQ(pack(agx_unpack_float_to(
                b, d, lu(r32(13)),
                AGX_UNPACK_FLOAT_MODE_RGB10A2_UNORM_TO_FLOAT)),
             "2706540c011a5a08");
}

/* AGX_G15_TEXOPS=fillgap: the instruction after a texture goes between it
 * and the float op that ends its last coordinate, which writes the cr itself */
class FillGap : public Pack3 {
 protected:
   FillGap()
   {
      key.dev.gpu_generation = 15;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   /* A sample at (r10 * r11, r12 * r13), then what follows; whether that is
    * now before the sample, with both products in crs */
   bool moved(std::function<agx_instr *()> next)
   {
      agx_index xy = agx_register(0, AGX_SIZE_32);
      agx_index rgba = agx_register(2 * 4, AGX_SIZE_32);
      xy.channels_m1 = 1;
      rgba.channels_m1 = 3;

      agx_instr *x = agx_fmul_to(b, r32(0), r32(10), r32(11));
      agx_instr *y = agx_fmul_to(b, r32(1), r32(12), r32(13));
      agx_instr *T = agx_texture_sample_to(
         b, rgba, xy, agx_zero(), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), agx_null(), AGX_DIM_2D,
         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      agx_instr *K = next();

      agx_block *block = agx_start_block(b->shader);
      BITSET_SET_COUNT(block->reg_live_out, 0, 0);
      agx_foreach_dest(K, d) {
         if (K->dest[d].type == AGX_INDEX_REGISTER)
            BITSET_SET_COUNT(block->reg_live_out, K->dest[d].value,
                             agx_index_size_16(K->dest[d]));
      }

      agx3_assign_crs(b->shader);

      EXPECT_NE(x->g15_cr_dst, 0);
      bool before = list_entry(T->link.prev, agx_instr, link) == K;
      EXPECT_EQ(y->g15_cr_dst != 0, before);
      return before;
   }

   struct agx_shader_key key = {};
};

TEST_F(FillGap, Independent)
{
   if (!(agx_g15_texops() & AGX_G15_TEXOPS_FILLGAP))
      GTEST_SKIP() << "AGX_G15_TEXOPS without fillgap";

   EXPECT_TRUE(moved([&] { return agx_fadd_to(b, r32(20), r32(10), r32(21)); }));
}

TEST_F(FillGap, IndependentHalf)
{
   if (!(agx_g15_texops() & AGX_G15_TEXOPS_FILLGAP))
      GTEST_SKIP() << "AGX_G15_TEXOPS without fillgap";

   EXPECT_TRUE(moved([&] { return agx_fadd_to(b, r16(41), r16(43), r16(44)); }));
}

TEST_F(FillGap, ReadsHalfOfTheResult)
{
   /* r7h, the sample's last half */
   EXPECT_FALSE(moved([&] { return agx_fadd_to(b, r16(41), r16(15), r16(44)); }));
}

TEST_F(FillGap, WritesHalfOfTheResult)
{
   EXPECT_FALSE(moved([&] { return agx_fadd_to(b, r16(15), r16(43), r16(44)); }));
}

TEST_F(FillGap, WritesHalfOfTheCoordinate)
{
   /* r1h */
   EXPECT_FALSE(moved([&] { return agx_fadd_to(b, r16(3), r16(43), r16(44)); }));
}

TEST_F(FillGap, Waits)
{
   EXPECT_FALSE(moved([&] {
      agx_instr *K = agx_fadd_to(b, r32(20), r32(10), r32(21));
      K->g15_wait = 1;
      return K;
   }));
}

TEST_F(FillGap, AfterAWait)
{
   EXPECT_FALSE(moved([&] {
      agx_fadd_to(b, r32(22), r32(23), r32(24))->g15_wait = 1;
      return agx_fadd_to(b, r32(20), r32(10), r32(21));
   }));
}

TEST_F(FillGap, PixelFenceBetween)
{
   EXPECT_FALSE(moved([&] {
      agx_wait_pix(b, 8);
      return agx_fadd_to(b, r32(20), r32(10), r32(21));
   }));
}

TEST_F(FillGap, ReadsTheResult)
{
   EXPECT_FALSE(moved([&] { return agx_fadd_to(b, r32(20), r32(4), r32(21)); }));
}

TEST_F(FillGap, WritesTheResult)
{
   EXPECT_FALSE(moved([&] { return agx_fadd_to(b, r32(5), r32(20), r32(21)); }));
}

TEST_F(FillGap, WritesTheCoordinate)
{
   EXPECT_FALSE(moved([&] { return agx_fadd_to(b, r32(1), r32(20), r32(21)); }));
}

TEST_F(FillGap, NotAnAluInstruction)
{
   EXPECT_FALSE(moved([&] { return agx_wait(b, 0); }));
}

/* rcp names a uniform by bit 60, where the other special functions have the
 * bit that is a register's last use (53, rcp's 52): without it, the operand is
 * an 8-bit immediate */
TEST_F(Pack3, SpecialFunctionUniforms)
{
   EXPECT_EQ(pack(agx_rcp_to(b, r32(0), u32(16))), "af005400024000580000");
   EXPECT_EQ(pack(agx_rcp_to(b, r32(0), u32(200))), "af005400022003580000");
   EXPECT_EQ(pack(agx_rcp_to(b, r32(0), r32(4))), "af005400021000482000");
   EXPECT_EQ(pack(agx_rsqrt_to(b, r32(0), u32(16))), "af0154000240b0000000");
   EXPECT_EQ(pack(agx_log2_to(b, r32(0), u32(16))), "2f0254000240b0000000");
   EXPECT_EQ(pack(agx_exp2_to(b, r32(0), u32(16))), "af0254000240b0000000");

   /* The modifiers, and a 16-bit operand */
   agx_index u = u32(16), h = agx_uniform(33, AGX_SIZE_16);
   EXPECT_EQ(pack(agx_rcp_to(b, r32(0), agx_neg(u))), "af005400024000588000");
   EXPECT_EQ(pack(agx_rcp_to(b, r32(0), agx_neg(agx_abs(u)))), "af00540002400058c000");
   EXPECT_EQ(pack(agx_rcp_to(b, r16(0), h)), "af005400024200561000");
   EXPECT_EQ(pack(agx_rcp_to(b, r16(0), agx_abs(h))), "af005400024200565000");
   EXPECT_EQ(pack(agx_rsqrt_to(b, r32(0), agx_abs(u))), "af0154000240b0800000");
   EXPECT_EQ(pack(agx_log2_to(b, r16(0), agx_abs(h))), "2f0254000242aca00000");
   EXPECT_EQ(pack(agx_exp2_to(b, r32(0), agx_neg(u))), "af0254000240b0000100");
}

/* The bit interleave of Apple's image atomics, by three of D3DMetal's Cyberpunk
 * 2077 programs' words with the register-cache hints (bits 32, 49, 58, 60 and
 * 61) left out, which agx_opt_register_cache sets */
TEST_F(Pack3, BitInterleave)
{
   EXPECT_EQ(pack(agx_intl_to(b, r32(3), r16(6), r16(7))), "27045406020c1c881800");
   EXPECT_EQ(pack(agx_intl_to(b, r32(2), r16(40), r16(38))), "27045404025098881800");
   EXPECT_EQ(pack(agx_intl_to(b, r32(0), agx_uniform(79, AGX_SIZE_16),
                                         agx_uniform(79, AGX_SIZE_16))),
             "27045400029e3cb90000");
}

#ifndef NDEBUG
/* A uniform base's field counts 64-bit words: a pair that starts in the middle
 * of one has no encoding, and is not cut to its neighbour's */
TEST_F(Pack3, BaseOnA64BitWord)
{
   auto load = [&](agx_index base) {
      return agx_device_load_to(b, r32(0), base, agx_zero(), AGX_FORMAT_I32, 1,
                                0, 0);
   };

   EXPECT_NE(pack(load(agx_uniform(64, AGX_SIZE_64))),
             pack(load(agx_uniform(68, AGX_SIZE_64))));
   EXPECT_DEATH(pack(load(agx_uniform(66, AGX_SIZE_64))), "64-bit word");
}
#endif

/* A load's, a store's and an atomic's base up to the file's last pair, half
 * 508: what the field holds. The compiler names less (agx_g15_base_reach). */
TEST_F(Pack3, BasesToTheLastPair)
{
   auto bytes = [&](unsigned u) {
      agx_index base = agx_uniform(u, AGX_SIZE_64);
      return pack(agx_device_load_to(b, r32(0), base, agx_zero(),
                                     AGX_FORMAT_I32, 1, 0, 0)) +
             " " +
             pack(agx_device_store(b, r32(0), base, agx_zero(), AGX_FORMAT_I32,
                                   1, 0, 0)) +
             " " +
             pack(agx_atomic_to(b, agx_null(), r32(0), base, agx_zero(),
                                AGX_ATOMIC_OPC_ADD));
   };

   EXPECT_EQ(bytes(252), "670044003f000000110000400600 "
                         "e70054003f000000110000900100 "
                         "67015400003f0000000000006000");
   EXPECT_EQ(bytes(256), "6700440040000000110000400600 "
                         "e700540040000000110000900100 "
                         "6701540000400000000000006000");
   EXPECT_EQ(bytes(508), "670044007f000000110000400600 "
                         "e70054007f000000110000900100 "
                         "67015400007f0000000000006000");
}

/* A load's and a store's constant offset in bytes, above the index's shift:
 * three of Apple's own (D3DMetal's shader cache, macOS 27.2.1), but for what
 * ours leaves: bit 20 of a load, which agx3_mark_run sets, and of a store the
 * marks of its index's last use (bit 48) and of its data's (bit 70). */
TEST_F(Pack3, MemoryOffsets)
{
   auto at = [&](agx_instr *I, unsigned offset, unsigned group = 0) {
      I->imm = offset;
      I->scoreboard = group;
      return pack(I);
   };
   auto words = [&](unsigned reg, unsigned n) {
      agx_index i = r32(reg);
      i.channels_m1 = n - 1;
      return i;
   };

   EXPECT_EQ(at(agx_device_load_to(b, words(0, 4), agx_uniform(20, AGX_SIZE_64),
                                   agx_abs(r32(11)), AGX_FORMAT_I32, 0xf,
                                   AGX_MEM_BYTE_SHIFT | 0, false),
                80, 5),
             "67004400050b200057010a404200");
   EXPECT_EQ(at(agx_device_load_to(
                   b, r32(12), agx_register(2 * 15, AGX_SIZE_64), r32(41),
                   AGX_FORMAT_I32, 0x1, AGX_MEM_BYTE_SHIFT | 0, false),
                48, 5),
             "670044180f292000510906406200");
   EXPECT_EQ(at(agx_device_store(b, words(12, 2), agx_uniform(8, AGX_SIZE_64),
                                 agx_abs(r32(5)), AGX_FORMAT_I32, 0x3,
                                 AGX_MEM_BYTE_SHIFT | 0, false),
                24),
             "e70054180205200019c000901000");

   /* Every bit of it, and nothing else */
   auto load = [&](unsigned offset) {
      return at(agx_device_load_to(b, r32(0), agx_uniform(8, AGX_SIZE_64),
                                   r32(4), AGX_FORMAT_I32, 1, 0, false),
                offset);
   };
   auto store = [&](unsigned offset) {
      return at(agx_device_store(b, r32(0), agx_uniform(8, AGX_SIZE_64), r32(4),
                                 AGX_FORMAT_I32, 1, 0, false),
                offset);
   };
   auto bits = [](const std::string &x, const std::string &y) {
      std::vector<unsigned> set;
      for (unsigned i = 0; i < x.size() / 2; ++i) {
         unsigned d = std::stoul(x.substr(2 * i, 2), NULL, 16) ^
                      std::stoul(y.substr(2 * i, 2), NULL, 16);
         u_foreach_bit(c, d)
            set.push_back(8 * i + c);
      }
      return set;
   };

   for (unsigned i = 0; i < 15; ++i) {
      EXPECT_EQ(bits(load(0), load(1u << i)), std::vector<unsigned>{77 + i});
      EXPECT_EQ(bits(store(0), store(1u << i)), std::vector<unsigned>{75 + i});
   }
}

/* agx3_mov_imm_bits, which the entry programs' templates write a draw's
 * addresses with, against the packer */
TEST_F(Pack3, MovImmBits)
{
   auto word = [&](uint32_t imm) {
      struct util_dynarray emission, fixups;
      util_dynarray_init(&emission, mem_ctx);
      util_dynarray_init(&fixups, mem_ctx);
      agx3_pack_instr(&emission, &fixups, agx_mov_imm_to(b, r32(9), imm), 0,
                      NULL);

      uint64_t w;
      memcpy(&w, emission.data, sizeof(w));
      return w;
   };

   uint64_t zero = word(0);

   for (unsigned i = 0; i < 32; i++) {
      uint32_t imm = BITFIELD_BIT(i);
      EXPECT_EQ(word(imm), zero | agx3_mov_imm_bits(imm)) << "bit " << i;
      EXPECT_EQ(zero & agx3_mov_imm_bits(imm), 0u) << "bit " << i;
   }
}

/* AGX_G15_LAT=batch: the last load and the last texture read packed say whether
 * another of their kind follows, within 3 instructions and within 9 */
class ReadRuns : public Pack3 {
 protected:
   ReadRuns()
   {
      util_dynarray_init(&emission, mem_ctx);
      util_dynarray_init(&fixups, mem_ctx);
   }

   void SetUp() override
   {
      if (!(agx_g15_latency() & AGX_G15_LAT_BATCH))
         GTEST_SKIP() << "AGX_G15_LAT without batch";
   }

   void put(agx_instr *I)
   {
      I->g15_nosync = true;
      agx3_pack_instr(&emission, &fixups, I, 0, &runs);
   }

   void gap(unsigned n)
   {
      while (n--)
         put(agx_mov_imm_to(b, r32(30), n));
   }

   /* The offset of the read itself */
   unsigned load()
   {
      put(agx_device_load_to(b, r32(1), agx_register(2 * 20, AGX_SIZE_64),
                             agx_zero(), AGX_FORMAT_I32, 1, 0, false));
      return runs.run[AGX3_RUN_LOAD].last;
   }

   agx_instr *sample()
   {
      agx_index xy = r32(0), rgba = r32(4);
      xy.channels_m1 = 1;
      rgba.channels_m1 = 3;

      /* The two tables' addresses in u4_u5 and u6_u7 */
      return agx_texture_sample_to(
         b, rgba, xy, agx_zero(), agx_uniform(8, AGX_SIZE_64),
         agx_immediate(0), agx_immediate(0), agx_null(),
         agx_uniform(12, AGX_SIZE_64), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf,
         false, false, false, AGX_GATHER_NONE, false);
   }

   unsigned texture()
   {
      put(sample());
      return runs.run[AGX3_RUN_TEX].last;
   }

   bool bit(unsigned at, unsigned n)
   {
      return ((const uint8_t *)emission.data)[at + n / 8] >> (n % 8) & 1;
   }

   bool load_more(unsigned at)
   {
      return bit(at, 20);
   }

   bool texture_more(unsigned at)
   {
      return !bit(at, 31);
   }

   struct util_dynarray emission, fixups;
   struct agx3_runs runs = {};
};

TEST_F(ReadRuns, Loads)
{
   for (unsigned n = 0; n < 6; ++n) {
      runs = {};
      unsigned first = load();
      EXPECT_FALSE(load_more(first));

      gap(n);
      unsigned second = load();
      EXPECT_EQ(load_more(first), n <= 3) << n << " between";
      EXPECT_FALSE(load_more(second));
   }
}

/* The moves of the second's own coordinates count */
TEST_F(ReadRuns, Textures)
{
   unsigned own = agx3_packed_count(sample()) - 1;
   EXPECT_EQ(own, 2u);

   for (unsigned n = 0; n < 12; ++n) {
      runs = {};
      unsigned first = texture();
      EXPECT_FALSE(texture_more(first));

      gap(n);
      unsigned second = texture();
      EXPECT_EQ(texture_more(first), n + own <= 9) << n << " between";
      EXPECT_FALSE(texture_more(second));
   }
}

/* Each kind has a run of its own, and the other's instructions count in it */
TEST_F(ReadRuns, Both)
{
   for (unsigned n = 0; n < 2; ++n) {
      runs = {};
      unsigned l = load(), t = texture();
      EXPECT_FALSE(load_more(l));

      gap(n);
      load();
      EXPECT_EQ(load_more(l), n == 0);
      EXPECT_FALSE(texture_more(t));

      texture();
      EXPECT_TRUE(texture_more(t));
   }
}
