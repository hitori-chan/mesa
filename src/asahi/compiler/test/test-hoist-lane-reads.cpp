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

/* A lane that a branch disabled leaves the registers the branch writes
 * unwritten, and Direct3D defines a derivative there for a value computed
 * outside of it (D3D11.3 16.8.2). So whatever reads the quad's other lanes has
 * its source above the branch again after nir_opt_sink. */
class HoistLaneReads : public testing::Test {
 protected:
   HoistLaneReads()
   {
      glsl_type_singleton_init_or_ref();
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                         "lane reads");
   }

   ~HoistLaneReads()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   nir_def *input()
   {
      return nir_channel(&b, nir_load_frag_coord(&b), 0);
   }

   /* A read of other lanes, in a branch: whether it and its source end up above
    * the branch */
   void check(std::function<nir_def *(nir_def *)> read, bool varying,
              std::function<nir_def *()> source, bool up)
   {
      nir_def *cond = varying ? nir_load_front_face(&b, 1)
                              : nir_ieq_imm(&b, nir_load_draw_id(&b), 3);

      nir_if *nif = nir_push_if(&b, cond);
      nir_def *src = source();
      nir_def *r = read(src);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000));
      nir_pop_if(&b, NULL);

      /* The last check's pass left some */
      nir_progress(true, b.impl, nir_metadata_none);

      nir_validate_shader(b.shader, "before");
      agx_nir_hoist_lane_reads(b.shader);
      nir_validate_shader(b.shader, "after");

      nir_block *then = nir_if_first_then_block(nif);
      EXPECT_EQ(nir_def_instr(src)->block != then, up);
      EXPECT_EQ(nir_def_instr(r)->block != then, up);
   }

   nir_def *derivative(nir_intrinsic_op op, nir_def *x)
   {
      nir_intrinsic_instr *I = nir_intrinsic_instr_create(b.shader, op);
      I->src[0] = nir_src_for_ssa(x);
      I->num_components = 1;
      nir_def_init(&I->instr, &I->def, 1, 32);
      nir_builder_instr_insert(&b, &I->instr);
      return &I->def;
   }

   void each(std::function<void(nir_intrinsic_op)> f)
   {
      static const nir_intrinsic_op ops[] = {
         nir_intrinsic_ddx,
         nir_intrinsic_ddx_fine,
         nir_intrinsic_ddx_coarse,
         nir_intrinsic_ddy,
         nir_intrinsic_ddy_fine,
         nir_intrinsic_ddy_coarse,
         nir_intrinsic_quad_swap_horizontal,
         nir_intrinsic_quad_swap_vertical,
      };

      for (nir_intrinsic_op op : ops) {
         SCOPED_TRACE(nir_intrinsic_infos[op].name);
         f(op);
      }
   }

   nir_builder b;
};

TEST_F(HoistLaneReads, Derivatives)
{
   each([&](nir_intrinsic_op op) {
      check([&](nir_def *x) { return derivative(op, x); }, true,
            [&] { return input(); }, true);
   });
}

/* All lanes of the quad are there */
TEST_F(HoistLaneReads, UniformBranch)
{
   each([&](nir_intrinsic_op op) {
      check([&](nir_def *x) { return derivative(op, x); }, false,
            [&] { return input(); }, false);
   });
}

/* A load that may fault for the lanes that do not enter stays with them */
TEST_F(HoistLaneReads, LoadInTheBranch)
{
   each([&](nir_intrinsic_op op) {
      check([&](nir_def *x) { return derivative(op, x); }, true,
            [&] {
               return nir_load_global(&b, 1, 32,
                                      nir_u2u64(&b, nir_f2u32(&b, input())));
            },
            false);
   });
}

/* A value of the loop's pass cannot leave the loop: above the branch in it */
TEST_F(HoistLaneReads, BranchInALoop)
{
   each([&](nir_intrinsic_op op) {
      nir_push_loop(&b);
      nir_def *pass = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x2000));

      nir_if *nif = nir_push_if(&b, nir_load_front_face(&b, 1));
      nir_def *src = nir_fadd_imm(&b, pass, 1.0);
      nir_def *r = derivative(op, src);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x1000));
      nir_pop_if(&b, NULL);

      nir_break_if(&b, nir_ieq_imm(&b, nir_load_draw_id(&b), 3));
      nir_pop_loop(&b, NULL);

      nir_progress(true, b.impl, nir_metadata_none);
      nir_validate_shader(b.shader, "before");
      agx_nir_hoist_lane_reads(b.shader);
      nir_validate_shader(b.shader, "after");

      nir_block *above = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
      EXPECT_EQ(nir_def_instr(src)->block, above);
      EXPECT_EQ(nir_def_instr(r)->block, above);
   });
}
