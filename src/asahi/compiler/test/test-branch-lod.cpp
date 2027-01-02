/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_lower_branch_lod_g15: a sample in a branch that divides the quad has
 * gradients from above the branch where its coordinate is from there, and is
 * left alone otherwise. */
class BranchLod : public testing::Test {
 protected:
   BranchLod()
   {
      glsl_type_singleton_init_or_ref();
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                         "branch lod");
      varying = nir_load_front_face(&b, 1);
      uniform = nir_ieq_imm(&b, nir_load_draw_id(&b), 3);
      pos = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
   }

   ~BranchLod()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   nir_tex_instr *sample(nir_def *coord, nir_def *bias = NULL,
                         bool array = false,
                         enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D)
   {
      nir_def *r = nir_tex(&b, coord, .dim = dim, .dest_type = nir_type_float32,
                           .is_array = array);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000));

      nir_tex_instr *tex = nir_instr_as_tex(nir_def_instr(r));
      if (bias) {
         tex->op = nir_texop_txb;
         nir_tex_instr_add_src(tex, nir_tex_src_bias, bias);
      }
      return tex;
   }

   void run()
   {
      /* A pass before may have left some */
      nir_progress(true, b.impl, nir_metadata_none);

      nir_validate_shader(b.shader, "before");
      agx_nir_lower_branch_lod_g15(b.shader);
      nir_validate_shader(b.shader, "after");
   }

   /* The derivative behind a gradient, through a vector and a bias's scale */
   nir_intrinsic_instr *gradient(nir_tex_instr *tex, nir_tex_src_type type)
   {
      nir_def *d = nir_get_tex_src(tex, type);
      if (!d)
         return NULL;

      while (nir_def_instr(d)->type == nir_instr_type_alu)
         d = nir_def_as_alu(d)->src[0].src.ssa;

      return nir_def_as_intrinsic(d);
   }

   void expect_gradients(nir_tex_instr *tex, nir_block *from, unsigned n = 2)
   {
      ASSERT_EQ(tex->op, nir_texop_txd);
      nir_intrinsic_instr *x = gradient(tex, nir_tex_src_ddx);
      nir_intrinsic_instr *y = gradient(tex, nir_tex_src_ddy);
      ASSERT_TRUE(x && y);
      EXPECT_EQ(x->intrinsic, nir_intrinsic_ddx);
      EXPECT_EQ(y->intrinsic, nir_intrinsic_ddy);
      EXPECT_EQ(x->instr.block, from);
      EXPECT_EQ(y->instr.block, from);
      EXPECT_EQ(nir_get_tex_src(tex, nir_tex_src_ddx)->num_components, n);
      EXPECT_EQ(nir_get_tex_src(tex, nir_tex_src_ddy)->num_components, n);
   }

   nir_builder b;
   nir_def *varying, *uniform, *pos;
};

TEST_F(BranchLod, Outside)
{
   nir_if *nif = nir_push_if(&b, varying);
   nir_tex_instr *then = sample(pos);
   nir_push_else(&b, nif);
   nir_tex_instr *other = sample(pos);
   nir_pop_if(&b, nif);
   nir_tex_instr *after = sample(pos);

   run();
   expect_gradients(then, nir_start_block(b.impl));
   expect_gradients(other, nir_start_block(b.impl));
   EXPECT_EQ(after->op, nir_texop_tex);
}

/* A new vector of values from outside, and the layer has no gradient */
TEST_F(BranchLod, Array)
{
   nir_push_if(&b, varying);
   nir_def *layer = nir_imm_float(&b, 2);
   nir_tex_instr *tex = sample(
      nir_vec3(&b, nir_channel(&b, pos, 0), nir_channel(&b, pos, 1), layer),
      NULL, true);
   nir_pop_if(&b, NULL);

   run();
   expect_gradients(tex, nir_start_block(b.impl), 2);
}

TEST_F(BranchLod, Bias)
{
   nir_push_if(&b, varying);
   nir_tex_instr *tex = sample(pos, nir_imm_float(&b, 1));
   nir_pop_if(&b, NULL);

   run();
   expect_gradients(tex, nir_start_block(b.impl));
   EXPECT_EQ(nir_get_tex_src(tex, nir_tex_src_bias), nullptr);
   EXPECT_EQ(nir_def_as_alu(nir_get_tex_src(tex, nir_tex_src_ddx))->op,
             nir_op_fmul);
}

TEST_F(BranchLod, UniformBranch)
{
   nir_push_if(&b, uniform);
   nir_tex_instr *tex = sample(pos);
   nir_pop_if(&b, NULL);

   run();
   EXPECT_EQ(tex->op, nir_texop_tex);
}

/* Undefined by Direct3D's rule too */
TEST_F(BranchLod, ComputedInside)
{
   nir_push_if(&b, varying);
   nir_tex_instr *tex = sample(nir_fmul_imm(&b, pos, 2));
   nir_pop_if(&b, NULL);

   run();
   EXPECT_EQ(tex->op, nir_texop_tex);
}

/* An interpolated input read inside is as good as one read outside */
TEST_F(BranchLod, InputInside)
{
   nir_variable *uv =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec2_type(), "uv");
   nir_push_if(&b, varying);
   nir_tex_instr *tex = sample(nir_load_var(&b, uv));
   nir_pop_if(&b, NULL);

   run();
   expect_gradients(tex, nir_start_block(b.impl));
}

/* Gradients from right above the outermost branch that divides the quad and
 * that the coordinate is outside of: within a uniform one, if it is in one */
TEST_F(BranchLod, Nested)
{
   nir_def *other = nir_flt_imm(&b, nir_channel(&b, pos, 0), 8);
   nir_if *outer = nir_push_if(&b, varying);
   nir_def *scaled = nir_fmul_imm(&b, pos, 2);
   nir_if *even = nir_push_if(&b, uniform);
   nir_push_if(&b, other);
   nir_tex_instr *whole = sample(pos), *inner = sample(scaled);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, outer);

   run();
   expect_gradients(whole, nir_start_block(b.impl));
   expect_gradients(inner, nir_if_first_then_block(even));
}

/* A loop that lanes leave at different times divides the quad as well */
TEST_F(BranchLod, Loop)
{
   nir_loop *loop = nir_push_loop(&b);
   nir_tex_instr *tex = sample(pos);
   nir_break_if(&b, varying);
   nir_pop_loop(&b, loop);

   nir_loop *even = nir_push_loop(&b);
   nir_tex_instr *all = sample(pos);
   nir_break_if(&b, uniform);
   nir_pop_loop(&b, even);

   run();
   expect_gradients(tex, nir_start_block(b.impl));
   EXPECT_EQ(all->op, nir_texop_tex);
}

/* The direction's three derivatives, which the early lowering makes an explicit
 * LOD: no gradients reach the cube's own lowering. With a minimum LOD too. */
TEST_F(BranchLod, Cube)
{
   for (unsigned i = 0; i < 4; ++i) {
      SCOPED_TRACE(i);
      bool array = i & 1, clamped = i & 2;
      nir_block *above = nir_cursor_current_block(b.cursor);
      nir_def *dir = nir_trim_vector(&b, nir_load_frag_coord(&b), 3);
      nir_def *min = nir_imm_float(&b, 1);

      nir_push_if(&b, varying);
      nir_tex_instr *tex =
         sample(array ? nir_pad_vector_imm_int(&b, dir, 0, 4) : dir, NULL,
                array, GLSL_SAMPLER_DIM_CUBE);
      if (clamped)
         nir_tex_instr_add_src(tex, nir_tex_src_min_lod, min);
      nir_pop_if(&b, NULL);

      run();
      expect_gradients(tex, above, 3);

      agx_nir_lower_texture_early(b.shader, false);
      agx_nir_lower_cube_g15(b.shader);
      nir_validate_shader(b.shader, "after the cube's lowering");

      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                !nir_tex_instr_is_query(nir_instr_as_tex(instr))) {
               EXPECT_EQ(nir_instr_as_tex(instr)->op, nir_texop_txl);
            }
         }
      }
   }
}

/* The gradients of the quotient, which the lowering of the projector leaves
 * alone */
TEST_F(BranchLod, Projector)
{
   nir_def *w = nir_channel(&b, nir_load_frag_coord(&b), 3);
   nir_push_if(&b, varying);
   nir_tex_instr *tex = sample(pos);
   nir_tex_instr_add_src(tex, nir_tex_src_projector, w);
   nir_def *computed = nir_fadd_imm(&b, w, 1);
   nir_tex_instr *inner = sample(pos);
   nir_tex_instr_add_src(inner, nir_tex_src_projector, computed);
   nir_pop_if(&b, NULL);

   run();
   EXPECT_EQ(inner->op, nir_texop_tex);
   expect_gradients(tex, nir_start_block(b.impl));

   nir_def *quotient = gradient(tex, nir_tex_src_ddx)->src[0].ssa;
   while (nir_def_as_alu(quotient)->op == nir_op_mov)
      quotient = nir_def_as_alu(quotient)->src[0].src.ssa;
   EXPECT_EQ(nir_def_as_alu(quotient)->op, nir_op_fmul);
   EXPECT_TRUE(nir_get_tex_src(tex, nir_tex_src_projector));
}
