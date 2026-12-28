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

/* agx_nir_opt_phi_mods: which phis of |a| or -a become |phi| or -phi */
class PhiMods : public testing::Test {
 protected:
   PhiMods()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "phi mods");
      b = &_b;
   }

   ~PhiMods()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_def *own(int n)
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = n);
   }

   template <typename T, typename E> nir_def *either(T then, E other)
   {
      nir_if *nif = nir_push_if(b, nir_flt_imm(b, own(9), 0.0));
      nir_def *x = then();
      nir_push_else(b, nif);
      nir_def *y = other();
      nir_pop_if(b, nif);
      return nir_if_phi(b, x, y);
   }

   bool run()
   {
      nir_validate_shader(b->shader, "before");
      bool progress = agx_nir_opt_phi_mods(b->shader);
      nir_validate_shader(b->shader, "after");
      nir_opt_copy_prop(b->shader);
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

   /* One op, of the phi, whose sources are x and y */
   void check(nir_op op, nir_def *phi, nir_def *x, nir_def *y)
   {
      std::vector<nir_alu_instr *> all = ops(op);
      ASSERT_EQ(all.size(), 1u);
      EXPECT_EQ(all[0]->src[0].src.ssa, phi);

      std::vector<nir_def *> got;
      nir_foreach_phi_src(src, nir_def_as_phi(phi))
         got.push_back(src->src.ssa);
      ASSERT_EQ(got.size(), 2u);
      EXPECT_TRUE((got[0] == x && got[1] == y) || (got[0] == y && got[1] == x));
   }

   nir_builder _b, *b;
};

TEST_F(PhiMods, Absolute)
{
   nir_def *x = own(0), *y = own(1);
   nir_def *phi =
      either([&] { return nir_fabs(b, x); }, [&] { return nir_fabs(b, y); });
   nir_unit_test_output(b, phi);
   ASSERT_TRUE(run());
   check(nir_op_fabs, phi, x, y);
}

TEST_F(PhiMods, Negated)
{
   nir_def *x = own(0), *y = own(1);
   nir_def *phi =
      either([&] { return nir_fneg(b, x); }, [&] { return nir_fneg(b, y); });
   nir_unit_test_output(b, phi);
   ASSERT_TRUE(run());
   check(nir_op_fneg, phi, x, y);
}

/* A component of a vector is the source, not its first */
TEST_F(PhiMods, Swizzled)
{
   nir_def *v = nir_unit_test_divergent_input(b, 2, 32, .base = 0);
   nir_def *phi = either([&] { return nir_fabs(b, nir_channel(b, v, 1)); },
                         [&] { return nir_fabs(b, nir_channel(b, v, 0)); });
   nir_unit_test_output(b, phi);
   nir_opt_copy_prop(b->shader);
   ASSERT_TRUE(run());
   EXPECT_EQ(ops(nir_op_fabs).size(), 1u);
   nir_foreach_phi_src(src, nir_def_as_phi(phi))
      EXPECT_EQ(src->src.ssa->num_components, 1);
}

/* As a march's: the loop's last value, in the pass it ends after */
TEST_F(PhiMods, OutOfALoop)
{
   nir_variable *out =
      nir_local_variable_create(b->impl, glsl_float_type(), "o");
   nir_push_loop(b);
   nir_def *x = own(0), *y = own(1);
   nir_def *ax = nir_fabs(b, x);
   nir_push_if(b, nir_flt_imm(b, ax, 0.5));
   nir_store_var(b, out, ax, 1);
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_flt_imm(b, y, 0.5));
   nir_store_var(b, out, nir_fabs(b, y), 1);
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
   nir_unit_test_output(b, nir_load_var(b, out));
   nir_lower_vars_to_ssa(b->shader);
   ASSERT_TRUE(run());

   /* |x| for the compare in the loop, and one behind it */
   std::vector<nir_alu_instr *> all = ops(nir_op_fabs);
   ASSERT_EQ(all.size(), 2u);
   EXPECT_EQ(nir_def_block(&all[1]->def)->cf_node.parent->type,
             nir_cf_node_function);
}

/* A march keeps the last step's value: prev = cur; cur = |b|. The phi of prev
 * reads that of cur on the way back, wherever it stands in the header.
 */
class PhiModsOrder : public PhiMods,
                     public testing::WithParamInterface<bool> {};

TEST_P(PhiModsOrder, TheLastPasssValue)
{
   nir_variable *cur =
      nir_local_variable_create(b->impl, glsl_float_type(), "cur");
   nir_variable *prev =
      nir_local_variable_create(b->impl, glsl_float_type(), "prev");
   nir_def *first = own(1);
   nir_store_var(b, cur, nir_fabs(b, own(0)), 1);
   nir_store_var(b, prev, first, 1);
   nir_loop *loop = nir_push_loop(b);
   nir_break_if(b, nir_flt_imm(b, nir_load_var(b, cur), 0.5));
   nir_unit_test_output(b, nir_load_var(b, prev));
   nir_store_var(b, prev, nir_load_var(b, cur), 1);
   nir_store_var(b, cur, nir_fabs(b, own(2)), 1);
   nir_pop_loop(b, NULL);
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_copy_prop(b->shader);
   nir_opt_dce(b->shader);

   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *of_cur = NULL, *of_prev = NULL;
   nir_foreach_phi(phi, header) {
      bool has_first = false;
      nir_foreach_phi_src(src, phi)
         has_first |= src->src.ssa == first;
      *(has_first ? &of_prev : &of_cur) = phi;
   }
   ASSERT_TRUE(of_cur && of_prev);
   nir_instr_move(nir_before_block(header),
                  GetParam() ? &of_cur->instr : &of_prev->instr);

   ASSERT_TRUE(run());
   nir_foreach_phi_src(src, of_prev) {
      if (src->src.ssa == first)
         continue;
      nir_alu_instr *alu = nir_def_as_alu_or_null(src->src.ssa);
      ASSERT_TRUE(alu && alu->op == nir_op_fabs);
      EXPECT_EQ(alu->src[0].src.ssa, &of_cur->def);
   }
}

INSTANTIATE_TEST_SUITE_P(Header, PhiModsOrder, testing::Bool());

/* s = -s: the phi is its own negation's source */
TEST_F(PhiMods, ASignThatTurns)
{
   nir_variable *s = nir_local_variable_create(b->impl, glsl_float_type(), "s");
   nir_store_var(b, s, nir_imm_float(b, 1.0), 1);
   nir_push_loop(b);
   nir_break_if(b, nir_flt_imm(b, own(0), 0.5));
   nir_def *now = nir_load_var(b, s);
   nir_unit_test_output(b, nir_fadd(b, now, own(1)));
   nir_store_var(b, s, nir_fneg(b, now), 1);
   nir_pop_loop(b, NULL);
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_copy_prop(b->shader);
   EXPECT_FALSE(run());
}

TEST_F(PhiMods, ConstantBesideNegated)
{
   nir_def *x = own(0);
   nir_def *phi = either([&] { return nir_fneg(b, x); },
                         [&] { return nir_imm_float(b, 2.0); });
   nir_unit_test_output(b, nir_fadd(b, phi, own(2)));
   ASSERT_TRUE(run());
   nir_foreach_phi_src(src, nir_def_as_phi(phi)) {
      if (nir_src_is_const(src->src)) {
         EXPECT_EQ(nir_src_as_float(src->src), -2.0);
      }
   }
}

TEST_F(PhiMods, NegativeConstantBesideAbsolute)
{
   nir_def *x = own(0);
   nir_def *phi = either([&] { return nir_fabs(b, x); },
                         [&] { return nir_imm_float(b, -2.0); });
   nir_unit_test_output(b, nir_fadd(b, phi, own(2)));
   EXPECT_FALSE(run());
}

/* Nothing saved: one before the phi for one behind it */
TEST_F(PhiMods, ConstantAndNoFloatReader)
{
   nir_def *x = own(0);
   nir_def *phi = either([&] { return nir_fabs(b, x); },
                         [&] { return nir_imm_float(b, 2.0); });
   nir_unit_test_output(b, phi);
   EXPECT_FALSE(run());
}

TEST_F(PhiMods, OneOfEach)
{
   nir_def *x = own(0), *y = own(1);
   nir_def *phi =
      either([&] { return nir_fabs(b, x); }, [&] { return nir_fneg(b, y); });
   nir_unit_test_output(b, phi);
   EXPECT_FALSE(run());
}

TEST_F(PhiMods, OnePlain)
{
   nir_def *x = own(0), *y = own(1);
   nir_def *phi = either([&] { return nir_fabs(b, x); }, [&] { return y; });
   nir_unit_test_output(b, phi);
   EXPECT_FALSE(run());
}

/* Its instruction stays for the other reader */
TEST_F(PhiMods, AnIntegerReader)
{
   nir_def *x = own(0), *y = own(1);
   nir_def *ax = nir_fabs(b, x);
   nir_def *phi = either([&] { return ax; }, [&] { return nir_fabs(b, y); });
   nir_unit_test_output(b, phi);
   nir_unit_test_output(b, nir_iadd_imm(b, ax, 1));
   EXPECT_FALSE(run());
}
