/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "agx_compile.h"
#include "agx_compiler.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "nir-run.h"

/* agx_nir_lower_address's constant offsets: every address is what it was,
 * whatever the index, and a constant is in the instruction only where the
 * index without it extends to the same 64 bits. */
class LowerAddress : public testing::Test {
 protected:
   LowerAddress()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "address");
      b = &_b;
      base = nir_pack_64_2x32_split(b, nir_imm_int(b, 0x10000),
                                    nir_unit_test_uniform_input(b, 1, 32));
      x = nir_unit_test_divergent_input(b, 1, 32);
   }

   ~LowerAddress()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_def *at(nir_def *index, unsigned shift = 2, bool sign = false)
   {
      nir_def *wide = sign ? nir_i2i64(b, index) : nir_u2u64(b, index);
      return nir_iadd(b, base, nir_ishl_imm(b, wide, shift));
   }

   nir_def *load(nir_def *address, unsigned words = 1, unsigned bits = 32)
   {
      nir_def *v = nir_load_global(b, words, bits, address);
      nir_unit_test_output(b, nir_channel(b, v, 0));
      return v;
   }

   /* The address of each access in turn, of the NIR's or of the hardware's */
   std::vector<uint64_t> addresses(uint32_t own)
   {
      std::vector<uint64_t> list;

      NirRun::run(
         b->impl, 0x1234, own, ~0, 0, false,
         [&](nir_intrinsic_instr *intr, const std::vector<NirRun::value> &src,
             NirRun::value &dst) {
            unsigned s = 0;
            bool lowered = true;

            switch (intr->intrinsic) {
            case nir_intrinsic_store_global:
               s = 1;
               FALLTHROUGH;
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_global_atomic:
               lowered = false;
               break;
            case nir_intrinsic_store_agx:
               s = 1;
               break;
            case nir_intrinsic_load_agx:
            case nir_intrinsic_load_constant_agx:
            case nir_intrinsic_global_atomic_agx:
               break;
            default:
               return false;
            }

            uint64_t to = src[s][0].u64;
            if (lowered)
               to += moved(intr, src[s + 1][0].u32);

            list.push_back(to);
            dst = NirRun::value(NIR_MAX_VEC_COMPONENTS,
                                nir_const_value_for_uint(7, 64));
            return true;
         });

      return list;
   }

   /* What the instruction adds to its base */
   static uint64_t moved(nir_intrinsic_instr *intr, uint32_t index)
   {
      uint64_t wide = nir_intrinsic_sign_extend(intr)
                         ? (uint64_t)(int64_t)(int32_t)index
                         : index;

      /* An atomic's index counts its words */
      if (intr->intrinsic == nir_intrinsic_global_atomic_agx)
         return wide << util_logbase2(intr->def.bit_size / 8);

      unsigned shift = AGX_MEM_SHIFT_OF(nir_intrinsic_base(intr));
      if (shift & AGX_MEM_BYTE_SHIFT)
         shift &= ~AGX_MEM_BYTE_SHIFT;
      else
         shift += util_logbase2(
            util_format_get_blocksize(nir_intrinsic_format(intr)));

      return (wide << shift) + AGX_MEM_OFFSET_OF(nir_intrinsic_base(intr));
   }

   /* The offsets in bytes of the accesses in turn, the addresses the same */
   std::vector<unsigned> run(bool offsets = true)
   {
      static const uint32_t owns[] = {
         0,          1,          2,          5,          255,
         1795,       0xffff,     0x0ffffff0, 0x0fffffff, 0x1fffffff,
         0x3ffffffc, 0x3fffffff, 0x7ffffff0, 0x7fffffff, 0x80000000,
         0xfffffff0, 0xfffffff8, 0xfffffffb, 0xfffffffe, 0xffffffff,
      };

      nir_validate_shader(b->shader, "before");
      std::vector<std::vector<uint64_t>> want;
      for (uint32_t own : owns)
         want.push_back(addresses(own));

      unsigned nr = 0;
      EXPECT_TRUE(agx_nir_lower_address(b->shader, true, offsets, &nr));
      nir_validate_shader(b->shader, "after agx_nir_lower_address");

      for (unsigned i = 0; i < ARRAY_SIZE(owns); ++i)
         EXPECT_EQ(addresses(owns[i]), want[i]) << owns[i];

      std::vector<unsigned> list;
      unsigned some = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_agx ||
                intr->intrinsic == nir_intrinsic_load_constant_agx ||
                intr->intrinsic == nir_intrinsic_store_agx) {
               list.push_back(AGX_MEM_OFFSET_OF(nir_intrinsic_base(intr)));
               some += list.back() != 0;
            }
         }
      }

      EXPECT_EQ(nr, some);
      return list;
   }

   unsigned nr_adds()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == nir_op_iadd;
      }
      return n;
   }

   typedef std::vector<unsigned> Offsets;

   nir_builder *b, _b;
   nir_def *base, *x;
};

/* A record's words by one index */
TEST_F(LowerAddress, WordsOfARecord)
{
   nir_def *record = nir_ishl_imm(b, x, 5);
   for (unsigned word = 0; word < 32; word += 4)
      load(at(nir_iadd_imm(b, record, word)), 4);

   EXPECT_EQ(run(), (Offsets{0, 16, 32, 48, 64, 80, 96, 112}));
   EXPECT_EQ(nr_adds(), 0u);
}

TEST_F(LowerAddress, Off)
{
   nir_def *record = nir_ishl_imm(b, x, 5);
   load(at(nir_iadd_imm(b, record, 4)));
   load(at(nir_iadd_imm(b, record, 8)));

   EXPECT_EQ(run(false), (Offsets{0, 0}));
   EXPECT_EQ(nr_adds(), 2u);
}

/* A sum that stays in range, by what the index may be */
TEST_F(LowerAddress, ASumInRange)
{
   load(at(nir_iadd_imm(b, nir_iand_imm(b, x, 0xffff), 5)));
   load(at(nir_iadd_imm(b, nir_ushr_imm(b, x, 1), 5)));
   EXPECT_EQ(run(), (Offsets{20, 20}));
}

/* Direct3D's indices wrap, on purpose too: the sum of 32 bits is not that of
 * the address */
TEST_F(LowerAddress, NotASumThatMayWrap)
{
   load(at(nir_iadd_imm(b, x, 5)));
   load(at(nir_iadd_imm(b, nir_iand_imm(b, x, 0xfffffffe), 2)));
   load(at(nir_iadd_imm(b, x, -4)));
   EXPECT_EQ(run(), (Offsets{0, 0, 0}));
}

/* Nor one past the greatest signed index */
TEST_F(LowerAddress, ASignedIndex)
{
   load(at(nir_iadd_imm(b, nir_ushr_imm(b, x, 1), 5), 2, true));
   load(at(nir_iadd_imm(b, nir_ushr_imm(b, x, 2), 5), 2, true));
   load(at(nir_iadd_imm(b, nir_ishl_imm(b, x, 3), 5), 2, true));
   EXPECT_EQ(run(), (Offsets{0, 20, 20}));
}

/* An or of bits that the index has clear, and one of others */
TEST_F(LowerAddress, AnOr)
{
   nir_def *record = nir_ishl_imm(b, x, 3);
   load(at(nir_ior_imm(b, record, 7)));
   load(at(nir_ior_imm(b, record, 8)));
   load(at(nir_ior_imm(b, nir_iand_imm(b, x, 0xff), 1)));
   EXPECT_EQ(run(), (Offsets{28, 0, 0}));
}

/* A product may wrap: only the bits it has clear count */
TEST_F(LowerAddress, AProduct)
{
   nir_def *record = nir_amul_imm(b, x, 24);
   load(at(nir_iadd_imm(b, record, 7)));
   load(at(nir_iadd_imm(b, record, 8)));
   EXPECT_EQ(run(), (Offsets{28, 0}));
}

/* As far as Apple's own */
TEST_F(LowerAddress, TheGreatestOffsets)
{
   nir_def *record = nir_iand_imm(b, x, 0xffff);
   load(at(nir_iadd_imm(b, record, 1796)));
   load(at(nir_iadd_imm(b, record, 1797)));
   nir_store_global(b, x, at(nir_iadd_imm(b, record, 68)));
   nir_store_global(b, x, at(nir_iadd_imm(b, record, 69)));
   EXPECT_EQ(run(), (Offsets{7184, 0, 272, 0}));
}

/* A constant added to the 64-bit address too */
TEST_F(LowerAddress, AConstantOfTheBase)
{
   nir_def *record = nir_ishl_imm(b, x, 3);
   nir_def *index = nir_ishl_imm(b, nir_u2u64(b, record), 2);

   load(nir_iadd(b, nir_iadd_imm(b, base, 64), index));
   load(nir_iadd(b, nir_iadd_imm(b, base, 62), index));
   load(nir_iadd(b, nir_iadd_imm(b, base, 64),
                 nir_ishl_imm(b, nir_u2u64(b, nir_iadd_imm(b, record, 3)), 2)));
   load(nir_iadd(b, nir_iadd_imm(b, base, 7184),
                 nir_ishl_imm(b, nir_u2u64(b, nir_iadd_imm(b, record, 3)), 2)));

   Offsets is = run();
   ASSERT_EQ(is.size(), 4u);
   EXPECT_EQ(is[0], 64u);
   EXPECT_EQ(is[1], 0u); /* no multiple of a word */
   EXPECT_EQ(is[2], 76u);
   EXPECT_EQ(is[3], 12u); /* past the greatest together */
}

/* A sum that is made anyway is the index */
TEST_F(LowerAddress, NotASumReadElsewhere)
{
   nir_def *record = nir_ishl_imm(b, x, 5);
   nir_def *word = nir_iadd_imm(b, record, 4);
   load(at(word));
   nir_unit_test_output(b, word);
   EXPECT_EQ(run(), (Offsets{0}));
}

/* Halves, by the word's offset and by less */
TEST_F(LowerAddress, Halves)
{
   nir_def *record = nir_ishl_imm(b, x, 3);
   nir_def *v = nir_load_global(b, 1, 16, at(nir_iadd_imm(b, record, 3), 1));
   nir_unit_test_output(b, nir_u2u32(b, v));
   EXPECT_EQ(run(), (Offsets{6}));
}

/* An atomic has no offset of Apple's to go by */
TEST_F(LowerAddress, NotAnAtomic)
{
   nir_def *record = nir_ishl_imm(b, x, 5);
   nir_def *was = nir_global_atomic(b, 32, at(nir_iadd_imm(b, record, 4)), x,
                                    .atomic_op = nir_atomic_op_iadd);
   nir_unit_test_output(b, was);
   EXPECT_EQ(run(), (Offsets{}));
   EXPECT_EQ(nr_adds(), 1u);
}
