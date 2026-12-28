/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_share_differences: t - (z + d) beside a t - z is that less d */
class ShareDifferences : public testing::Test {
 protected:
   ShareDifferences()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "differences");
      b = &_b;
      t = own(0);
      z = own(1);
      d = own(2);
   }

   ~ShareDifferences()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_def *own(int n)
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = n);
   }

   nir_def *less(nir_def *x, nir_def *y)
   {
      return nir_fadd(b, x, nir_fneg(b, y));
   }

   void out(nir_def *x)
   {
      nir_unit_test_output(b, x);
   }

   bool run()
   {
      nir_validate_shader(b->shader, "before");
      bool progress = agx_nir_share_differences(b->shader);
      nir_validate_shader(b->shader, "after");
      nir_opt_copy_prop(b->shader);
      nir_opt_cse(b->shader);
      nir_opt_dce(b->shader);
      return progress;
   }

   unsigned sums()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == nir_op_fadd;
         }
      }
      return n;
   }

   nir_builder _b, *b;
   nir_def *t, *z, *d;
};

/* Four samples of a pass: a sum each */
TEST_F(ShareDifferences, StepsOfAMarch)
{
   nir_def *place[] = {z, nir_fadd(b, z, d),
                       nir_fadd(b, z, nir_fmul_imm(b, d, 2.0)),
                       nir_fadd(b, nir_fmul_imm(b, d, 3.0), z)};
   for (nir_def *p : place)
      out(less(t, p));

   EXPECT_EQ(sums(), 7u);
   ASSERT_TRUE(run());
   EXPECT_EQ(sums(), 4u);
}

/* The one they share need not be first */
TEST_F(ShareDifferences, FirstDifferenceBehind)
{
   out(less(t, nir_fadd(b, z, d)));
   out(less(t, z));
   ASSERT_TRUE(run());
   EXPECT_EQ(sums(), 2u);
}

TEST_F(ShareDifferences, NothingToShare)
{
   out(less(t, nir_fadd(b, z, d)));
   out(less(z, t));
   out(less(own(3), z));
   out(nir_fadd(b, t, z));
   EXPECT_FALSE(run());
}

/* The place is made anyway */
TEST_F(ShareDifferences, PlaceThatSomethingElseReads)
{
   nir_def *place = nir_fadd(b, z, d);
   out(place);
   out(less(t, place));
   out(less(t, z));
   EXPECT_FALSE(run());
}

/* The place, its difference or the first one exact */
TEST_F(ShareDifferences, ExactStays)
{
   for (unsigned exact = 0; exact < 3; ++exact) {
      auto as = [&](unsigned n) {
         b->fp_math_ctrl = n == exact ? nir_fp_exact : nir_fp_fast_math;
      };
      nir_def *ray = own(3 + 3 * exact), *at = own(4 + 3 * exact);

      as(0);
      nir_def *place = nir_fadd(b, at, own(5 + 3 * exact));
      as(1);
      out(less(ray, place));
      as(2);
      out(less(ray, at));
   }
   EXPECT_FALSE(run());
}

/* A difference of another block may not have been made */
TEST_F(ShareDifferences, OtherBlock)
{
   nir_push_if(b, nir_flt_imm(b, d, 0.0));
   out(less(t, z));
   nir_pop_if(b, NULL);
   out(less(t, nir_fadd(b, z, d)));
   EXPECT_FALSE(run());
}
