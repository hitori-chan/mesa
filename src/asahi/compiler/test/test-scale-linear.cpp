/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <cmath>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "agx_compile.h"
#include "nir-run.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_scale_linear: the shaders multiply a linear function of their own
 * value by the draw's. What the preamble cannot take is counted, and the
 * results stay within a few last bits. */
class ScaleLinear : public testing::Test {
 protected:
   ScaleLinear()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "scale");
      b = &_b;
   }

   ~ScaleLinear()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   /* The shader's own, 0 to 1 by 1/256, and the draw's, 1 to 16 */
   nir_def *own(unsigned shift = 0)
   {
      nir_def *x = nir_unit_test_divergent_input(b, 1, 32, .base = 0);
      return nir_fmul_imm(
         b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, x, shift), 0xff)),
         1.0 / 256.0);
   }

   /* One that is no product, as a depth read from a texture */
   nir_def *depth(unsigned shift)
   {
      return nir_fmax_imm(b, own(shift), 1.0 / 16.0);
   }

   nir_def *draws(int base)
   {
      nir_def *x = nir_load_preamble(b, 1, 32, .base = base);
      return nir_fadd_imm(b, nir_u2f32(b, nir_iand_imm(b, x, 15)), 1.0);
   }

   /* (x * v + c) * u, not yet multiplied by a depth */
   nir_def *linear(nir_def *x, nir_def *v, float c)
   {
      return nir_fadd_imm(b, nir_fmul(b, x, v), c);
   }

   void out(nir_def *x)
   {
      nir_unit_test_output(b, x);
   }

   /* Instructions the shader itself runs, a multiply an add reads one with it
    */
   unsigned cost()
   {
      unsigned n = 0;

      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.divergent && alu->op != nir_op_fneg &&
                alu->op != nir_op_mov && !fused(alu))
               ++n;
         }
      }

      return n;
   }

   static bool fused(nir_alu_instr *mul)
   {
      if (mul->op != nir_op_fmul || !list_is_singular(&mul->def.uses))
         return false;

      nir_src *use = list_first_entry(&mul->def.uses, nir_src, use_link);
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(user);
      return alu->op == nir_op_fadd ||
             (alu->op == nir_op_fneg && list_is_singular(&alu->def.uses) &&
              fused_into(alu));
   }

   static bool fused_into(nir_alu_instr *neg)
   {
      nir_src *use = list_first_entry(&neg->def.uses, nir_src, use_link);
      nir_instr *user = nir_src_use_instr(use);
      return user->type == nir_instr_type_alu &&
             nir_instr_as_alu(user)->op == nir_op_fadd;
   }

   /* Runs the pass; the instructions it takes off, -1 if it did nothing */
   int run()
   {
      nir_opt_dce(b->shader);
      nir_divergence_analysis(b->shader);
      unsigned before = cost();

      static const uint32_t shared[] = {0, 0x12345678, 0xffffffff, 0x9e3779b9};
      static const uint32_t values[] = {0,          0x01020304, 0x80ff7f00,
                                        0xffffffff, 0x6b8b4567, 0x327b23c6};
      std::vector<std::vector<uint32_t>> want;
      for (uint32_t s : shared) {
         for (uint32_t v : values)
            want.push_back(NirRun::run(b->impl, s, v).outputs);
      }

      bool progress = agx_nir_scale_linear(b->shader);
      nir_opt_constant_folding(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "scale linear");

      unsigned i = 0;
      for (uint32_t s : shared) {
         for (uint32_t v : values) {
            std::vector<uint32_t> got = NirRun::run(b->impl, s, v).outputs;
            EXPECT_EQ(got.size(), want[i].size());

            for (unsigned o = 0; o < got.size() && o < want[i].size(); ++o) {
               float g = uif(got[o]), w = uif(want[i][o]);
               /* the largest term is 16 * 16 * 16 */
               EXPECT_NEAR(g, w, 4096 * 4 * ldexpf(1, -24));
            }
            ++i;
         }
      }

      nir_divergence_analysis(b->shader);
      return progress ? (int)before - (int)cost() : -1;
   }

   nir_builder _b, *b;
};

/* A position from a pixel's place and a depth, as compilers write it */
TEST_F(ScaleLinear, TimesADepth)
{
   nir_def *l = linear(own(), draws(0), -1.0);
   out(nir_fmul(b, l, nir_fmul(b, draws(4), depth(8))));
   EXPECT_EQ(run(), 1);
}

/* A depth scaled by a power of two: that multiply goes with the draw's */
TEST_F(ScaleLinear, TimesAScaledDepth)
{
   nir_def *l = linear(own(), draws(0), -1.0);
   out(nir_fmul(b, l, nir_fmul(b, draws(4), own(8))));
   EXPECT_EQ(run(), 2);
}

TEST_F(ScaleLinear, FactorsInAnyOrder)
{
   nir_def *l = linear(own(), draws(0), 0.5);
   out(nir_fmul(b, nir_fmul(b, depth(8), l), draws(4)));
   EXPECT_EQ(run(), 1);
}

TEST_F(ScaleLinear, NoDepth)
{
   out(nir_fmul(b, linear(own(), draws(0), -1.0), draws(4)));
   EXPECT_EQ(run(), 1);
}

/* x + c alone: the add takes the multiply */
TEST_F(ScaleLinear, NotScaledYet)
{
   out(nir_fmul(b, nir_fadd_imm(b, own(), 0.5), draws(4)));
   EXPECT_EQ(run(), 1);
}

TEST_F(ScaleLinear, TwoOfTheDraws)
{
   nir_def *l = linear(own(), draws(0), -1.0);
   out(nir_fmul(b, nir_fmul(b, l, draws(4)), nir_fmul(b, draws(8), depth(8))));
   EXPECT_EQ(run(), 2);
}

/* 1 - x * v, and the product negated */
TEST_F(ScaleLinear, Negated)
{
   nir_def *l = nir_fadd_imm(b, nir_fneg(b, nir_fmul(b, own(), draws(0))), 1.0);
   out(nir_fmul(b, nir_fneg(b, l), nir_fmul(b, draws(4), depth(8))));
   EXPECT_EQ(run(), 1);
}

/* 2 is exact: v is the draw's */
TEST_F(ScaleLinear, TimesAPowerOfTwo)
{
   out(nir_fmul_imm(b, linear(own(), draws(0), -1.0), 2.0));
   EXPECT_EQ(run(), 1);
}

TEST_F(ScaleLinear, ConstantsAlone)
{
   out(nir_fmul_imm(b, nir_fadd_imm(b, own(), -1.0), 2.0));
   EXPECT_EQ(run(), -1);
}

/* u * 0.9 rounds */
TEST_F(ScaleLinear, NotAPowerOfTwo)
{
   out(nir_fmul(b, linear(own(), draws(0), -0.9f), draws(4)));
   EXPECT_EQ(run(), -1);
}

/* The multiply is in the add's ffma: two instructions either way */
TEST_F(ScaleLinear, FusedAlready)
{
   nir_def *m = nir_fmul(b, linear(own(), draws(0), -1.0), draws(4));
   out(nir_fadd(b, m, own(8)));
   EXPECT_EQ(run(), -1);
}

/* With a depth the add keeps a multiply */
TEST_F(ScaleLinear, FusedWithADepth)
{
   nir_def *l = linear(own(), draws(0), -1.0);
   nir_def *m = nir_fmul(b, l, nir_fmul(b, draws(4), depth(8)));
   out(nir_fadd(b, m, own(16)));
   EXPECT_EQ(run(), 1);
}

/* The sum has another reader, which needs it as it is */
TEST_F(ScaleLinear, SumReadTwice)
{
   nir_def *l = linear(own(), draws(0), -1.0);
   out(nir_fmul(b, l, draws(4)));
   out(l);
   EXPECT_EQ(run(), -1);
}

/* The depth's product has another reader and stays */
TEST_F(ScaleLinear, ProductReadTwice)
{
   nir_def *z = nir_fmul(b, draws(4), own(8));
   out(nir_fmul(b, linear(own(), draws(0), -1.0), z));
   out(z);
   EXPECT_EQ(run(), -1);
}

/* Two values of the shader's own in the sum: its ffma has them */
TEST_F(ScaleLinear, ProductOfItsOwn)
{
   out(nir_fmul(b, linear(own(), own(8), -1.0), draws(4)));
   EXPECT_EQ(run(), -1);
}

TEST_F(ScaleLinear, Exact)
{
   b->fp_math_ctrl = nir_fp_exact;
   out(nir_fmul(b, linear(own(), draws(0), -1.0), draws(4)));
   EXPECT_EQ(run(), -1);
}

/* A value that a loop carries is not the draw's, though it does not diverge */
TEST_F(ScaleLinear, NotThePreambles)
{
   nir_variable *u = nir_local_variable_create(b->impl, glsl_float_type(), "u");
   nir_store_var(b, u, draws(4), 1);
   nir_push_loop(b);
   nir_def *old = nir_load_var(b, u);
   out(nir_fmul(b, linear(own(), draws(0), -1.0), old));
   nir_def *next = nir_fadd_imm(b, old, 1.0);
   nir_store_var(b, u, next, 1);
   nir_break_if(b, nir_fge_imm(b, next, 20.0));
   nir_pop_loop(b, NULL);
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_copy_prop(b->shader);
   EXPECT_EQ(run(), -1);
}

/* The sum made before a loop is made once: it stays there */
TEST_F(ScaleLinear, SumBeforeALoop)
{
   nir_def *l = linear(own(), draws(0), -1.0);
   nir_push_loop(b);
   out(nir_fmul(b, l, draws(4)));
   nir_break_if(b, nir_ine_imm(b, nir_load_preamble(b, 1, 32), 1));
   nir_pop_loop(b, NULL);
   EXPECT_EQ(run(), -1);
}
