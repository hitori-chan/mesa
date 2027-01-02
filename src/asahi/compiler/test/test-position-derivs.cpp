/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_opt_position_derivs: the derivative of what is linear in the pixel's
 * position is its factor, and any other is left alone. */
class PositionDerivs : public testing::Test {
 protected:
   PositionDerivs()
   {
      glsl_type_singleton_init_or_ref();
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                         "position derivatives");
      pos = nir_fadd_imm(&b, nir_u2f32(&b, nir_load_pixel_coord(&b)), 0.5);
      x = nir_channel(&b, pos, 0);
      y = nir_channel(&b, pos, 1);
      uniform = nir_u2f32(&b, nir_load_draw_id(&b));
      varying = nir_load_frag_coord_z(&b);
   }

   ~PositionDerivs()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   void use(nir_def *v)
   {
      nir_store_global(&b, v, nir_imm_int64(&b, 0x1000));
      stores.push_back(nir_instr_as_intrinsic(nir_block_last_instr(
         nir_cursor_current_block(b.cursor))));
   }

   void run()
   {
      /* A pass before may have left some */
      nir_progress(true, b.impl, nir_metadata_none);

      nir_validate_shader(b.shader, "before");
      agx_nir_opt_position_derivs(b.shader);
      nir_opt_constant_folding(b.shader);
      nir_validate_shader(b.shader, "after");
   }

   void expect(unsigned store, std::vector<float> v)
   {
      nir_src src = stores[store]->src[0];

      ASSERT_EQ(nir_src_num_components(src), v.size());
      for (unsigned i = 0; i < v.size(); ++i) {
         nir_scalar s =
            nir_scalar_chase_movs(nir_get_scalar(src.ssa, i));
         ASSERT_TRUE(nir_scalar_is_const(s)) << store << "." << i;
         EXPECT_EQ(nir_scalar_as_float(s), v[i]) << store << "." << i;
      }
   }

   bool is_derivative(unsigned store)
   {
      nir_instr *I = nir_def_instr(stores[store]->src[0].ssa);

      return I->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(I)->intrinsic !=
                nir_intrinsic_load_frag_coord_z;
   }

   nir_builder b;
   nir_def *pos, *x, *y, *uniform, *varying;
   std::vector<nir_intrinsic_instr *> stores;
};

TEST_F(PositionDerivs, Position)
{
   use(nir_ddx(&b, pos));
   use(nir_ddy(&b, pos));
   use(nir_ddx_fine(&b, x));
   use(nir_ddy_fine(&b, x));
   use(nir_ddx_coarse(&b, y));
   use(nir_ddy_coarse(&b, y));
   run();

   expect(0, {1, 0});
   expect(1, {0, 1});
   expect(2, {1});
   expect(3, {0});
   expect(4, {0});
   expect(5, {1});
}

/* x / 8 - 3 y, and a vector of other order */
TEST_F(PositionDerivs, Linear)
{
   nir_def *v = nir_ffma_weak(&b, x, nir_imm_float(&b, 0.125),
                              nir_fneg(&b, nir_fmul_imm(&b, y, 3.0)));
   nir_def *yx = nir_fmul_imm(&b, nir_vec2(&b, y, x), 2.0);

   use(nir_ddx(&b, v));
   use(nir_ddy(&b, v));
   use(nir_ddx(&b, yx));
   use(nir_ddy(&b, yx));
   run();

   expect(0, {0.125});
   expect(1, {-3});
   expect(2, {0, 2});
   expect(3, {2, 0});
}

/* The pixel's half floats and its 32-bit integer */
TEST_F(PositionDerivs, Sizes)
{
   nir_def *p = nir_load_pixel_coord(&b);

   use(nir_ddx(&b, nir_u2f16(&b, p)));
   use(nir_ddy(&b, nir_u2f32(&b, nir_u2u32(&b, p))));
   run();

   expect(0, {1, 0});
   expect(1, {0, 1});
   EXPECT_EQ(nir_src_bit_size(stores[0]->src[0]), 16);
}

/* A factor of the draw's: d(x u + u)/dx = u */
TEST_F(PositionDerivs, UniformFactor)
{
   use(nir_ddx(&b, nir_fadd(&b, nir_fmul(&b, uniform, x), uniform)));
   use(nir_ddy(&b, nir_fadd(&b, nir_fmul(&b, uniform, x), uniform)));
   run();

   nir_alu_instr *mul = nir_def_as_alu(stores[0]->src[0].ssa);
   while (mul->op == nir_op_mov || nir_op_is_vec(mul->op))
      mul = nir_def_as_alu(mul->src[0].src.ssa);

   EXPECT_EQ(mul->op, nir_op_fmul);
   EXPECT_EQ(nir_scalar_chase_movs(nir_get_scalar(&mul->def, 0)).def,
             &mul->def);
   EXPECT_TRUE(nir_scalar_chase_alu_src(nir_get_scalar(&mul->def, 0), 1).def ==
               uniform);
   expect(1, {0});
}

/* Z, a product of two positions, a factor that varies, a function that is not
 * linear */
TEST_F(PositionDerivs, NotLinear)
{
   use(nir_ddx(&b, varying));
   use(nir_ddx(&b, nir_fmul(&b, x, x)));
   use(nir_ddx(&b, nir_fmul(&b, x, varying)));
   use(nir_ddx(&b, nir_fadd(&b, x, varying)));
   use(nir_ddx(&b, nir_ffract(&b, x)));
   run();

   for (unsigned i = 0; i < stores.size(); ++i)
      EXPECT_TRUE(is_derivative(i)) << i;
}

/* A factor of Inf or NaN makes the lanes' difference NaN */
TEST_F(PositionDerivs, KeepsInfNan)
{
   b.fp_math_ctrl = nir_fp_preserve_inf;
   use(nir_ddx(&b, nir_fmul(&b, x, uniform)));
   b.fp_math_ctrl = nir_fp_preserve_nan;
   use(nir_ddy(&b, nir_fadd(&b, x, uniform)));
   b.fp_math_ctrl = nir_fp_preserve_signed_zero;
   use(nir_ddx(&b, nir_fadd(&b, x, uniform)));
   run();

   EXPECT_TRUE(is_derivative(0));
   EXPECT_TRUE(is_derivative(1));
   expect(2, {1.0});
}

/* In the loop, a turn's factor is the lanes' own; after it each lane has the
 * factor of the turn it left at */
TEST_F(PositionDerivs, Loop)
{
   nir_def *zero = nir_imm_float(&b, 0.0);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i = nir_phi_instr_create(b.shader);
   nir_def_init(&i->instr, &i->def, 1, 32);
   nir_phi_instr_add_src(i, nir_def_block(zero), zero);
   nir_def *next = nir_fadd_imm(&b, &i->def, 1.0);
   nir_def *v = nir_fmul(&b, x, next);
   use(nir_ddy(&b, v));
   nir_break_if(&b, nir_flt(&b, varying, next));
   nir_phi_instr_add_src(i, nir_cursor_current_block(b.cursor), next);
   nir_pop_loop(&b, loop);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &i->instr);
   use(nir_ddx(&b, v));
   run();

   expect(0, {0});
   EXPECT_TRUE(is_derivative(1));
}
