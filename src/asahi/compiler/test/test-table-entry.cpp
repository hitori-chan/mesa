/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_table_entry_g15: a descriptor heap's byte offset as a table entry,
 * right where the offset's terms wrap 32 bits though their sum does not */
class TableEntry : public testing::Test {
 protected:
   TableEntry()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                          &agx_nir_options, "entry");
      b = &_b;
   }

   ~TableEntry()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   /* A value the division sees no constant in, folded afterwards */
   nir_def *input(uint32_t v)
   {
      return nir_ixor(b, nir_imm_int(b, v ^ 0x5a5a5a5a),
                      nir_imm_int(b, 0x5a5a5a5a));
   }

   uint32_t entry(nir_def *offset_B, unsigned add = 0)
   {
      nir_intrinsic_instr *store = nir_store_global(
         b, agx_nir_table_entry_g15(b, offset_B, add), nir_imm_int64(b, 0));

      nir_opt_constant_folding(b->shader);
      nir_validate_shader(b->shader, "folded");
      EXPECT_TRUE(nir_src_is_const(store->src[0]));
      return nir_src_as_uint(store->src[0]);
   }

   nir_def *mul(nir_def *x, uint32_t y)
   {
      return nir_imul(b, x, nir_imm_int(b, y));
   }

   nir_def *add(nir_def *x, uint32_t y)
   {
      return nir_iadd(b, x, nir_imm_int(b, y));
   }

   nir_builder _b, *b;
};

TEST_F(TableEntry, Plain)
{
   EXPECT_EQ(entry(nir_imm_int(b, 4096)), 128u);
   EXPECT_EQ(entry(input(4096)), 128u);
   EXPECT_EQ(entry(input(4096), 1), 129u);
   EXPECT_EQ(entry(mul(input(5), 128), 1), 21u);
   EXPECT_EQ(entry(add(mul(input(5), 128), 64)), 22u);

   /* A product of constants not folded yet, in either order */
   EXPECT_EQ(entry(mul(nir_imm_int(b, 2), 64)), 4u);
   EXPECT_EQ(entry(mul(nir_imm_int(b, 64), 2)), 4u);
   EXPECT_EQ(entry(add(mul(nir_imm_int(b, 3), 128), 64), 1), 15u);

   /* The last entry of a 1 GiB heap */
   EXPECT_EQ(entry(input((1u << 30) - 32)), (1u << 25) - 1);
}

/* A constant is one at once, and terms that do not wrap need no mask */
TEST_F(TableEntry, NoMask)
{
   nir_def *c = agx_nir_table_entry_g15(b, nir_imm_int(b, 4096), 1);
   EXPECT_TRUE(nir_def_is_const(c));

   nir_def *whole = agx_nir_table_entry_g15(b, input(4096), 0);
   EXPECT_EQ(nir_def_as_alu(whole)->op, nir_op_ushr);

   nir_def *x = nir_imul_nuw(b, input(5), nir_imm_int(b, 128));
   nir_def *nuw = agx_nir_table_entry_g15(b, x, 0);
   EXPECT_NE(nir_def_as_alu(nuw)->op, nir_op_iand);
   EXPECT_EQ(entry(x), 20u);

   nir_def *y = agx_nir_table_entry_g15(b, mul(input(5), 128), 0);
   EXPECT_EQ(nir_def_as_alu(y)->op, nir_op_iand);
}

/* textures[i - 1] */
TEST_F(TableEntry, NegativeConstant)
{
   EXPECT_EQ(entry(add(mul(input(1), 128), -128)), 0u);
   EXPECT_EQ(entry(add(mul(input(5), 128), -128)), 16u);
   EXPECT_EQ(entry(add(mul(input(5), 128), -128), 1), 17u);
   EXPECT_EQ(entry(add(input(4096), -64)), 126u);
}

/* textures[8 - i], textures[j - i] */
TEST_F(TableEntry, NegativeTerm)
{
   EXPECT_EQ(entry(add(mul(input(3), -128), 1024)), 20u);
   EXPECT_EQ(entry(nir_iadd(b, mul(input(3), -128), mul(input(8), 128))), 20u);

   /* A negative term of no known form */
   EXPECT_EQ(entry(add(input(-128), 1024)), 28u);
   EXPECT_EQ(entry(nir_iadd(b, input(-128), mul(input(8), 128))), 28u);
}

/* textures[id & 0xfffffff], the mask gone in the shift: the bits above it wrap
 * out of the offset, and must out of the entry */
TEST_F(TableEntry, HighBits)
{
   EXPECT_EQ(entry(nir_ishl_imm(b, input(0x10000005), 7)), 20u);
   EXPECT_EQ(entry(mul(input(0xf0000005), 128)), 20u);
   EXPECT_EQ(entry(add(mul(input(0x06000005), 128), -128)), 16u);
}
