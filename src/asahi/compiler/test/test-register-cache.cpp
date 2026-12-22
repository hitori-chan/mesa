/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "agx_test.h"

#include <gtest/gtest.h>

/* The last-use hints agx_opt_register_cache gives the sources, on code after
 * register allocation */
class RegisterCache : public testing::Test {
 protected:
   RegisterCache()
   {
      mem_ctx = ralloc_context(NULL);
      memset(&key, 0, sizeof(key));

      b = agx_test_builder(mem_ctx);
      b->shader->key = &key;

      r0 = agx_register(0, AGX_SIZE_32);
      r0l = agx_register(0, AGX_SIZE_16);
      r0h = agx_register(1, AGX_SIZE_16);
      r1 = agx_register(2, AGX_SIZE_32);
      r2 = agx_register(4, AGX_SIZE_32);
   }

   ~RegisterCache()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
   agx_shader_key key;
   agx_builder *b;
   agx_index r0, r0l, r0h, r1, r2;
};

/* r0l = f(r0), then r0h is read: r0's upper half is not dead at f */
TEST_F(RegisterCache, LowHalfOverwrittenUpperHalfLive)
{
   agx_instr *I = agx_bitop_to(b, r0l, r0, r1, 0xA);
   agx_instr *J = agx_mov_to(b, r2, r0h);
   agx_opt_register_cache(b->shader);

   EXPECT_FALSE(I->src[0].discard);
   EXPECT_TRUE(I->src[1].discard);
   EXPECT_TRUE(J->src[0].discard);
}

/* The same with the halves the other way round */
TEST_F(RegisterCache, UpperHalfOverwrittenLowHalfLive)
{
   agx_instr *I = agx_bitop_to(b, r0h, r0, r1, 0xA);
   agx_mov_to(b, r2, r0l);
   agx_opt_register_cache(b->shader);

   EXPECT_FALSE(I->src[0].discard);
}

/* One half overwritten and the other dead, or both overwritten: a last use,
 * though the register is live after */
TEST_F(RegisterCache, OverwrittenOrDead)
{
   agx_instr *I = agx_bitop_to(b, r0l, r0, r1, 0xA);
   agx_mov_to(b, r2, r0l);
   agx_instr *J = agx_bitop_to(b, r2, r2, r1, 0xA);
   agx_mov_to(b, r1, r2);
   agx_opt_register_cache(b->shader);

   EXPECT_TRUE(I->src[0].discard);
   EXPECT_FALSE(I->src[1].discard);
   EXPECT_TRUE(J->src[0].discard);
   EXPECT_TRUE(J->src[1].discard);
}
