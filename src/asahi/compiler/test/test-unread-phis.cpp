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

/* agx_nir_opt_unread_phis: a phi's source goes only on an edge that no read of
 * the phi can follow. The shaders set and read a variable in ifs of a loop;
 * SSA construction makes the phis. */
class UnreadPhis : public testing::Test {
 protected:
   UnreadPhis()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                          &agx_nir_options, "unread");
      b = &_b;
      x = nir_local_variable_create(b->impl, glsl_uint_type(), "x");
      nir_store_var(b, x, input(100), 1);
   }

   ~UnreadPhis()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_def *input(int base)
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = base);
   }

   nir_def *cond(int base)
   {
      return nir_ine_imm(b, input(base), 0);
   }

   void set(int base)
   {
      nir_store_var(b, x, input(base), 1);
   }

   void read()
   {
      nir_use(b, nir_load_var(b, x));
   }

   /* The phi sources the pass makes undefined */
   unsigned run()
   {
      nir_lower_vars_to_ssa(b->shader);
      nir_opt_dce(b->shader);
      EXPECT_EQ(undefined(), 0u);

      bool progress = agx_nir_opt_unread_phis(b->shader);
      nir_validate_shader(b->shader, "unread phis");

      unsigned n = undefined();
      EXPECT_EQ(progress, n != 0);
      return n;
   }

   unsigned undefined()
   {
      unsigned n = 0;

      nir_foreach_block(block, b->impl) {
         nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(src, phi)
               n += nir_src_is_undef(src->src);
         }
      }

      return n;
   }

   nir_builder _b, *b;
   nir_variable *x;
};

/* Set and read under c: neither the value from before the loop nor the last
 * iteration's is read */
TEST_F(UnreadPhis, SetAndReadUnderOneCondition)
{
   nir_push_loop(b);
   {
      nir_break_if(b, cond(0));
      nir_def *c = cond(1);

      nir_push_if(b, c);
      set(2);
      nir_pop_if(b, NULL);

      nir_push_if(b, c);
      read();
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   /* The join's from the side without c, the header's two */
   EXPECT_EQ(run(), 3u);
}

/* Read under c and d: c holds there */
TEST_F(UnreadPhis, ReadUnderAnAnd)
{
   nir_push_loop(b);
   {
      nir_break_if(b, cond(0));
      nir_def *c = cond(1);

      nir_push_if(b, c);
      set(2);
      nir_pop_if(b, NULL);

      nir_push_if(b, nir_iand(b, c, cond(3)));
      read();
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   EXPECT_EQ(run(), 3u);
}

/* Read under c or d: c may not hold */
TEST_F(UnreadPhis, ReadUnderAnOr)
{
   nir_push_loop(b);
   {
      nir_break_if(b, cond(0));
      nir_def *c = cond(1);

      nir_push_if(b, c);
      set(2);
      nir_pop_if(b, NULL);

      nir_push_if(b, nir_ior(b, c, cond(3)));
      read();
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   EXPECT_EQ(run(), 0u);
}

/* Read under c, and also past the loop */
TEST_F(UnreadPhis, ReadPastTheLoop)
{
   nir_push_loop(b);
   {
      nir_break_if(b, cond(0));
      nir_def *c = cond(1);

      nir_push_if(b, c);
      set(2);
      nir_pop_if(b, NULL);

      nir_push_if(b, c);
      read();
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   read();

   EXPECT_EQ(run(), 0u);
}

/* c is computed again between the edges round the loop and the read: the same
 * definition, another iteration's value */
TEST_F(UnreadPhis, ConditionOfTheNextIteration)
{
   nir_push_loop(b);
   {
      nir_break_if(b, cond(0));

      nir_push_if(b, cond(1));
      read();
      set(2);
      nir_push_else(b, NULL);
      set(3);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   EXPECT_EQ(run(), 0u);
}

/* The mark for the backend is on the pass's own undefined values alone, not
 * on one the shader reads */
TEST_F(UnreadPhis, MarksItsOwn)
{
   nir_variable *y =
      nir_local_variable_create(b->impl, glsl_uint_type(), "y");
   nir_def *c = cond(1);

   nir_push_if(b, c);
   set(2);
   nir_store_var(b, y, input(3), 1);
   nir_pop_if(b, NULL);

   /* y without c: never set */
   nir_use(b, nir_load_var(b, y));

   nir_push_if(b, c);
   read();
   nir_pop_if(b, NULL);

   nir_lower_vars_to_ssa(b->shader);
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block)
         instr->pass_flags = AGX_NIR_UNREAD;
   }

   agx_nir_mark_unread_phis(b->shader);

   unsigned marked = 0, plain = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_phi(phi, block) {
         nir_foreach_phi_src(src, phi) {
            if (!nir_src_is_undef(src->src))
               continue;

            bool m = nir_def_instr(src->src.ssa)->pass_flags == AGX_NIR_UNREAD;
            marked += m;
            plain += !m;
         }
      }
   }

   EXPECT_EQ(marked, 1u);
   EXPECT_EQ(plain, 1u);
}
