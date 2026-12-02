/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * The addresses agx_nir_lower_address gives G15's loads: the index's shift, the
 * byte offset and what it must leave alone (a 32-bit sum, which wraps where the
 * hardware's address does not; a constant out of the field's range; a store).
 */

#include "agx_compile.h"
#include "agx_debug.h"
extern "C" {
#include "agx_nir.h"
}
#include "nir.h"
#include "nir_builder.h"

#include <gtest/gtest.h>

class LowerAddress : public testing::Test {
 protected:
   LowerAddress()
   {
      glsl_type_singleton_init_or_ref();
      bld = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                           "lower-address");
      b = &bld;
      base = nir_load_preamble(b, 1, 64, .base = 0);
      index = nir_load_local_invocation_index(b);
   }

   ~LowerAddress()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   /* base + (index << shift) */
   nir_def *address(unsigned shift)
   {
      b->cursor = nir_after_impl(b->impl);
      return nir_iadd(b, base,
                      nir_u2u64(b, shift ? nir_amul_imm(b, index, 1 << shift)
                                         : index));
   }

   /* The last one */
   nir_intrinsic_instr *find(nir_intrinsic_op op)
   {
      nir_intrinsic_instr *last = NULL;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               last = nir_instr_as_intrinsic(instr);
         }
      }

      return last;
   }

   /* A load of comps bits-wide values at addr, lowered */
   nir_intrinsic_instr *load(nir_def *addr, unsigned comps = 4,
                             unsigned bits = 32,
                             uint32_t loads = AGX_G15_LOADS_DEFAULT)
   {
      nir_def *v = nir_load_global_constant(b, comps, bits, addr,
                                            .align_mul = bits / 8);
      nir_store_global(b, nir_u2u32(b, nir_channel(b, v, 0)), base,
                       .align_mul = 4);
      agx_nir_lower_address(b->shader, loads);
      nir_validate_shader(b->shader, "after agx_nir_lower_address");
      return find(nir_intrinsic_load_constant_agx);
   }

   bool is_index(nir_intrinsic_instr *l)
   {
      return nir_scalar_equal(nir_scalar_resolved(l->src[1].ssa, 0),
                              nir_get_scalar(index, 0));
   }

   bool is_base(nir_intrinsic_instr *l)
   {
      return nir_scalar_equal(nir_scalar_resolved(l->src[0].ssa, 0),
                              nir_get_scalar(base, 0));
   }

   /* The sum stays in 32 or 64-bit ALU: nothing in the load */
   void expect_alu(nir_intrinsic_instr *l)
   {
      ASSERT_TRUE(l != NULL);
      EXPECT_EQ(nir_intrinsic_byte_offset_agx(l), 0u);
      EXPECT_FALSE(is_base(l) && is_index(l));
   }

   nir_builder bld, *b;
   nir_def *base, *index;
};

TEST_F(LowerAddress, ShiftRange)
{
   /* 32-bit loads: shift 0 to 4 is -2 to 2 past the format's */
   for (unsigned shift = 0; shift <= 4; ++shift) {
      nir_intrinsic_instr *l = load(address(shift));
      ASSERT_TRUE(l != NULL);
      EXPECT_TRUE(is_base(l) && is_index(l)) << shift;
      EXPECT_EQ(nir_intrinsic_base(l), (int)shift - 2) << shift;
      EXPECT_EQ(nir_intrinsic_byte_offset_agx(l), 0u) << shift;
   }
}

TEST_F(LowerAddress, ShiftRange16)
{
   for (unsigned shift = 0; shift <= 4; ++shift) {
      nir_intrinsic_instr *l = load(address(shift), 2, 16);
      ASSERT_TRUE(l != NULL);
      EXPECT_TRUE(is_base(l) && is_index(l)) << shift;
      EXPECT_EQ(nir_intrinsic_base(l), (int)shift - 1) << shift;
   }
}

TEST_F(LowerAddress, Offset)
{
   nir_intrinsic_instr *l = load(nir_iadd_imm(b, address(4), 48));
   ASSERT_TRUE(l != NULL);
   EXPECT_TRUE(is_base(l) && is_index(l));
   EXPECT_EQ(nir_intrinsic_base(l), 2);
   EXPECT_EQ(nir_intrinsic_byte_offset_agx(l), 48u);
}

TEST_F(LowerAddress, OffsetLargest)
{
   nir_intrinsic_instr *l =
      load(nir_iadd_imm(b, address(0), AGX_G15_MAX_LOAD_OFFSET));
   ASSERT_TRUE(l != NULL);
   EXPECT_TRUE(is_base(l) && is_index(l));
   EXPECT_EQ(nir_intrinsic_base(l), -2);
   EXPECT_EQ(nir_intrinsic_byte_offset_agx(l), AGX_G15_MAX_LOAD_OFFSET);
}

/* 32 KiB does not fit the signed field */
TEST_F(LowerAddress, OffsetTooLarge)
{
   expect_alu(load(nir_iadd_imm(b, address(4), 0x8000)));
}

TEST_F(LowerAddress, OffsetNegative)
{
   expect_alu(load(nir_iadd_imm(b, address(4), -16)));
}

/* 4 GiB less 16 is not -16: the address is 64 bits wide */
TEST_F(LowerAddress, OffsetHigh)
{
   expect_alu(load(nir_iadd_imm(b, address(4), 0xfffffff0ull)));
}

/* base + u2u64(index + 16): the sum wraps at 4 GiB, the hardware's would not */
TEST_F(LowerAddress, Sum32Wraps)
{
   nir_def *sum = nir_iadd_imm(b, index, 16);
   expect_alu(load(nir_iadd(b, base, nir_u2u64(b, sum))));
}

TEST_F(LowerAddress, ArmsOff)
{
   nir_intrinsic_instr *l = load(address(0), 4, 32, 0);
   ASSERT_TRUE(l != NULL);
   EXPECT_FALSE(is_index(l));
   EXPECT_EQ(nir_intrinsic_base(l), 0);
   EXPECT_EQ(nir_intrinsic_byte_offset_agx(l), 0u);
}

/* A store keeps the format's shift and takes no offset: its address is what it
 * was */
TEST_F(LowerAddress, Store)
{
   nir_store_global(b, nir_imm_int(b, 1), nir_iadd_imm(b, address(0), 16),
                    .align_mul = 4);
   agx_nir_lower_address(b->shader, AGX_G15_LOADS_DEFAULT);
   nir_validate_shader(b->shader, "after agx_nir_lower_address");

   nir_intrinsic_instr *s = find(nir_intrinsic_store_agx);
   ASSERT_TRUE(s != NULL);
   EXPECT_EQ(nir_intrinsic_base(s), 0);
   EXPECT_TRUE(nir_src_is_const(s->src[2]));
}
