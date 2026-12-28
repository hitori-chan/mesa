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

/* agx_nir_scale_in_loops: which (x + k) * s become x * s + k * s, of which
 * operands, and which stay. */
class ScaleInLoops : public testing::Test {
 protected:
   ScaleInLoops()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "scale");
      b = &_b;
      before = own(0);
      scale = nir_unit_test_uniform_input(b, 1, 32, .base = 0);
   }

   ~ScaleInLoops()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   /* A value of the invocation's own, by its number */
   nir_def *own(int n)
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = n);
   }

   void sample(nir_def *x, nir_texop op = nir_texop_txl,
               nir_tex_src_type type = nir_tex_src_backend1)
   {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
      tex->op = op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(type, nir_vec2(b, x, nir_imm_float(b, 0)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
      nir_unit_test_output(b, &tex->def);
   }

   /* A texel's place along one axis as agx_nir_read_texels makes it, of a
    * sampler that repeats or clamps */
   struct place {
      nir_def *floor, *fract, *texels;
   };

   struct place place(nir_def *p, bool repeats, bool bounded = true,
                      unsigned exact = nir_fp_exact)
   {
      struct place at = {};
      unsigned fp_math_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = exact;
      if (repeats) {
         at.floor = nir_ffloor(b, p);
         p = at.fract = nir_fadd(b, p, nir_fneg(b, at.floor));
      }
      nir_def *size = nir_unit_test_uniform_input(b, 1, 32, .base = 9);
      at.texels = nir_ffma(b, p, size, nir_imm_float(b, 1024));
      nir_def *texel = at.texels;
      if (bounded && !repeats)
         texel = nir_imax_imm(b, texel, 0x44800000);
      if (bounded)
         texel = nir_umin(b, texel, own(9));
      nir_unit_test_output(b, texel);
      b->fp_math_ctrl = fp_math_ctrl;
      return at;
   }

   /* body gets what steps by 1 in each pass, x */
   template <typename F> void loop(F body)
   {
      nir_variable *x =
         nir_local_variable_create(b->impl, glsl_float_type(), "x");
      nir_store_var(b, x, own(1), 1);
      nir_push_loop(b);
      {
         nir_def *now = nir_load_var(b, x);
         nir_break_if(b, nir_flt_imm(b, now, 0.0));
         body(now);
         nir_store_var(b, x, nir_fadd_imm(b, now, 1.0), 1);
      }
      nir_pop_loop(b, NULL);
   }

   bool run()
   {
      nir_lower_vars_to_ssa(b->shader);
      nir_validate_shader(b->shader, "before");
      bool progress = agx_nir_scale_in_loops(b->shader);
      nir_validate_shader(b->shader, "after");
      nir_opt_dce(b->shader);
      return progress;
   }

   std::vector<nir_alu_instr *> ops(nir_op op)
   {
      std::vector<nir_alu_instr *> all;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               all.push_back(nir_instr_as_alu(instr));
         }
      }
      return all;
   }

   /* One ffma x * scale + k * scale, and no sum left but the step's */
   void check(nir_def *k)
   {
      std::vector<nir_alu_instr *> fma = ops(nir_op_ffma);
      ASSERT_EQ(fma.size(), 1u);
      EXPECT_EQ(nir_def_instr(fma[0]->src[0].src.ssa)->type,
                nir_instr_type_phi);
      EXPECT_EQ(fma[0]->src[1].src.ssa, scale);

      nir_alu_instr *ks = nir_def_as_alu(fma[0]->src[2].src.ssa);
      EXPECT_EQ(ks->op, nir_op_fmul);
      EXPECT_EQ(ks->src[0].src.ssa, k);
      EXPECT_EQ(ks->src[1].src.ssa, scale);
      EXPECT_EQ(ops(nir_op_fadd).size(), 1u);
   }

   nir_builder _b, *b;
   nir_def *before, *scale;
};

TEST_F(ScaleInLoops, OffsetMadeBeforeTheLoop)
{
   loop(
      [&](nir_def *x) { sample(nir_fmul(b, nir_fadd(b, x, before), scale)); });
   ASSERT_TRUE(run());
   check(before);
}

TEST_F(ScaleInLoops, OperandsTheOtherWayRound)
{
   loop(
      [&](nir_def *x) { sample(nir_fmul(b, scale, nir_fadd(b, before, x))); });
   ASSERT_TRUE(run());
   check(before);
}

TEST_F(ScaleInLoops, OffsetMadeInTheLoop)
{
   nir_def *k = NULL;

   loop([&](nir_def *x) {
      k = nir_fsqrt(b, before);
      sample(nir_fmul(b, nir_fadd(b, x, k), scale));
   });
   ASSERT_TRUE(run());
   check(k);
}

TEST_F(ScaleInLoops, OffsetOfAnOuterLoop)
{
   loop([&](nir_def *k) {
      loop([&](nir_def *x) { sample(nir_fmul(b, nir_fadd(b, x, k), scale)); });
   });
   ASSERT_TRUE(run());
   EXPECT_EQ(ops(nir_op_ffma).size(), 1u);
}

/* What the draw shares of k and the scale are one product, the preamble's */
TEST_F(ScaleInLoops, SharedFactorGoesToTheScale)
{
   nir_def *c = nir_unit_test_uniform_input(b, 1, 32, .base = 1);

   loop([&](nir_def *x) {
      sample(nir_fmul(b, nir_fadd(b, x, nir_fmul(b, before, c)), scale));
   });
   ASSERT_TRUE(run());

   std::vector<nir_alu_instr *> fma = ops(nir_op_ffma);
   ASSERT_EQ(fma.size(), 1u);
   nir_alu_instr *ks = nir_def_as_alu(fma[0]->src[2].src.ssa);
   EXPECT_EQ(ks->src[0].src.ssa, before);
   nir_alu_instr *cs = nir_def_as_alu(ks->src[1].src.ssa);
   EXPECT_EQ(cs->src[0].src.ssa, c);
   EXPECT_EQ(cs->src[1].src.ssa, scale);
}

TEST_F(ScaleInLoops, NoLoop)
{
   sample(nir_fmul(b, nir_fadd(b, own(1), before), scale));
   EXPECT_FALSE(run());
}

TEST_F(ScaleInLoops, OffsetThatChanges)
{
   loop([&](nir_def *x) {
      sample(nir_fmul(b, nir_fadd(b, x, nir_fsqrt(b, x)), scale));
   });
   EXPECT_FALSE(run());
}

TEST_F(ScaleInLoops, ScaleThatChanges)
{
   loop([&](nir_def *x) {
      sample(nir_fmul(b, nir_fadd(b, x, before), nir_fsqrt(b, x)));
   });
   EXPECT_FALSE(run());
}

/* All of it is made once: nothing to gain */
TEST_F(ScaleInLoops, NothingThatSteps)
{
   nir_def *y = own(2);

   loop(
      [&](nir_def *x) { sample(nir_fmul(b, nir_fadd(b, y, before), scale)); });
   EXPECT_FALSE(run());
}

TEST_F(ScaleInLoops, GatherStays)
{
   loop([&](nir_def *x) {
      sample(nir_fmul(b, nir_fadd(b, x, before), scale), nir_texop_tg4);
   });
   EXPECT_FALSE(run());
}

/* A LOD is no position, nor what a compare reads beside the sample */
TEST_F(ScaleInLoops, OnlyPositions)
{
   loop([&](nir_def *x) {
      nir_def *p = nir_fmul(b, nir_fadd(b, x, before), scale);
      sample(p);
      nir_unit_test_output(b, p);
   });
   EXPECT_FALSE(run());
}

TEST_F(ScaleInLoops, ExactStays)
{
   loop([&](nir_def *x) {
      b->fp_math_ctrl = nir_fp_exact;
      nir_def *p = nir_fmul(b, nir_fadd(b, x, before), scale);
      b->fp_math_ctrl = nir_fp_fast_math;
      sample(p);
   });
   EXPECT_FALSE(run());
}

/* The loads of texels by address that took a sample's place */
TEST_F(ScaleInLoops, TexelByAddress)
{
   for (bool repeats : {false, true}) {
      nir_def *p = NULL;

      loop([&](nir_def *x) {
         p = nir_fmul(b, nir_fadd(b, x, before), scale);
         place(p, repeats);
      });
   }
   ASSERT_TRUE(run());

   /* The two positions and what makes the places of them as it was */
   EXPECT_EQ(ops(nir_op_ffma).size(), 4u);
   EXPECT_EQ(ops(nir_op_ffloor).size(), 1u);
}

/* Another exact ffma, one that adds the position, or a position that something
 * else reads too
 */
TEST_F(ScaleInLoops, OtherExactSums)
{
   loop([&](nir_def *x) {
      place(nir_fmul(b, nir_fadd(b, x, before), scale), false, false);
   });
   loop([&](nir_def *x) {
      nir_def *p = nir_fmul(b, nir_fadd(b, x, before), scale);
      b->fp_math_ctrl = nir_fp_exact;
      nir_unit_test_output(b,
                           nir_umin(b, nir_ffma(b, own(8), own(7), p), own(9)));
      b->fp_math_ctrl = nir_fp_fast_math;
   });
   loop([&](nir_def *x) {
      nir_def *p = nir_fmul(b, nir_fadd(b, x, before), scale);
      place(p, true);
      nir_unit_test_output(b, p);
   });
   loop([&](nir_def *x) {
      place(nir_fmul(b, nir_fadd(b, x, before), scale), true, true,
            nir_fp_fast_math);
   });
   EXPECT_FALSE(run());
}

/* The program's own floor or fraction of the position, one op with the place's
 * once common values are, or the position in texels
 */
TEST_F(ScaleInLoops, PartsThatSomethingElseReads)
{
   for (unsigned part = 0; part < 3; ++part) {
      loop([&](nir_def *x) {
         struct place at =
            place(nir_fmul(b, nir_fadd(b, x, before), scale), true);

         nir_unit_test_output(b, part == 0   ? at.floor
                                 : part == 1 ? at.fract
                                             : at.texels);
      });
   }
   EXPECT_FALSE(run());
}

/* What steps off the same x takes its product once: a march's four samples a
 * pass, the first at x itself
 */
TEST_F(ScaleInLoops, StepsShareTheProduct)
{
   nir_def *c[] = {nir_unit_test_uniform_input(b, 1, 32, .base = 1),
                   nir_unit_test_uniform_input(b, 1, 32, .base = 2)};

   loop([&](nir_def *x) {
      sample(nir_fmul(b, x, scale));
      sample(nir_fmul(b, nir_fadd(b, x, before), scale));
      for (nir_def *k : c)
         sample(nir_fmul(b, nir_fadd(b, x, nir_fmul(b, before, k)), scale));
   });
   ASSERT_TRUE(run());
   nir_opt_copy_prop(b->shader);
   nir_opt_cse(b->shader);
   nir_opt_dce(b->shader);

   std::vector<nir_alu_instr *> fma = ops(nir_op_ffma);
   ASSERT_EQ(fma.size(), 3u);
   nir_def *product = fma[0]->src[2].src.ssa;
   for (nir_alu_instr *step : fma) {
      EXPECT_EQ(step->src[0].src.ssa, before);
      EXPECT_EQ(step->src[2].src.ssa, product);
   }
   EXPECT_EQ(nir_def_as_alu(product)->op, nir_op_fmul);

   /* x * scale, and each c * scale */
   EXPECT_EQ(ops(nir_op_fmul).size(), 3u);
}

/* Without a sample at x itself, the product is made for the two */
TEST_F(ScaleInLoops, TwoStepsShareAProduct)
{
   nir_def *c = nir_unit_test_uniform_input(b, 1, 32, .base = 1);

   loop([&](nir_def *x) {
      sample(nir_fmul(b, nir_fadd(b, x, before), scale));
      sample(nir_fmul(b, nir_fadd(b, x, nir_fmul(b, before, c)), scale));
   });
   ASSERT_TRUE(run());
   nir_opt_copy_prop(b->shader);
   nir_opt_cse(b->shader);
   nir_opt_dce(b->shader);

   std::vector<nir_alu_instr *> fma = ops(nir_op_ffma);
   ASSERT_EQ(fma.size(), 2u);
   EXPECT_EQ(fma[0]->src[2].src.ssa, fma[1]->src[2].src.ssa);
}

/* Offsets the whole draw knows are its preamble's, and need no product */
TEST_F(ScaleInLoops, UniformOffsetsShareNothing)
{
   nir_def *k[] = {nir_unit_test_uniform_input(b, 1, 32, .base = 1),
                   nir_unit_test_uniform_input(b, 1, 32, .base = 2)};

   loop([&](nir_def *x) {
      for (nir_def *offset : k)
         sample(nir_fmul(b, nir_fadd(b, x, offset), scale));
   });
   ASSERT_TRUE(run());

   for (nir_alu_instr *sum : ops(nir_op_ffma))
      EXPECT_EQ(nir_def_instr(sum->src[0].src.ssa)->type, nir_instr_type_phi);
}
