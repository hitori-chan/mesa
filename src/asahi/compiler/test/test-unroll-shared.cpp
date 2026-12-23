/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <map>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_unroll_shared_loops: each shader is run before and after the pass, on
 * a threadgroup memory whose words differ, and must read the same words in the
 * same order and give the same results. */
class UnrollShared : public testing::Test {
 protected:
   struct result {
      std::vector<uint32_t> reads;
      std::vector<uint32_t> outputs;
      unsigned passes = 0;

      bool operator==(const result &o) const
      {
         return reads == o.reads && outputs == o.outputs;
      }
   };

   UnrollShared()
   {
      glsl_type_singleton_init_or_ref();
      init(MESA_SHADER_COMPUTE);
   }

   ~UnrollShared()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init(mesa_shader_stage stage)
   {
      _b = nir_builder_init_simple_shader(stage, &agx_nir_options, "unroll");
      b = &_b;
      i = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      x = nir_local_variable_create(b->impl, glsl_uint_type(), "x");
      y = nir_local_variable_create(b->impl, glsl_uint_type(), "y");
      nir_store_var(b, x, nir_imm_int(b, 17), 1);
      nir_store_var(b, y, nir_imm_int(b, 23), 1);
   }

   nir_def *load(nir_def *index)
   {
      return nir_load_shared(b, 1, 32, nir_ishl_imm(b, index, 2),
                             .align_mul = 4);
   }

   /* x = x * 3 + shared[i], whose result depends on the order; y the x of the
    * pass before */
   void accumulate()
   {
      nir_def *old = nir_load_var(b, x);
      nir_def *word = load(nir_load_var(b, i));

      nir_store_var(b, x, nir_iadd(b, nir_imul_imm(b, old, 3), word), 1);
      nir_store_var(b, y, old, 1);
   }

   /* for (i = from; ; ) { body; i += step; if (i == to) break; } */
   void loop(uint32_t from, uint32_t to, uint32_t step,
             std::function<void()> body)
   {
      nir_store_var(b, i, nir_imm_int(b, from), 1);
      nir_push_loop(b);
      {
         body();
         nir_def *next = nir_iadd_imm(b, nir_load_var(b, i), step);
         nir_store_var(b, i, next, 1);
         nir_break_if(b, nir_ieq_imm(b, next, to));
      }
      nir_pop_loop(b, NULL);
      outputs();
   }

   void outputs()
   {
      nir_unit_test_output(b, nir_load_var(b, i));
      nir_unit_test_output(b, nir_load_var(b, x));
      nir_unit_test_output(b, nir_load_var(b, y));
   }

   /* As agx_optimize_loop_nir leaves a shader: no copies to hide a counter */
   void clean()
   {
      nir_lower_vars_to_ssa(b->shader);
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "before");
   }

   /* The passes of the loop after the pass, 0 if it did nothing */
   unsigned run()
   {
      clean();
      result before = execute();

      bool progress = agx_nir_unroll_shared_loops(b->shader);
      nir_validate_shader(b->shader, "unrolled");
      result after = execute();

      EXPECT_TRUE(before == after);
      EXPECT_EQ(progress, before.passes != after.passes);

      /* Once only: the loop is marked */
      if (progress) {
         EXPECT_FALSE(agx_nir_unroll_shared_loops(b->shader));
      }

      /* And through the passes that clean up after it */
      bool more;
      do {
         more = nir_opt_copy_prop(b->shader);
         more |= nir_opt_algebraic(b->shader);
         more |= nir_opt_constant_folding(b->shader);
         more |= nir_opt_dce(b->shader);
         more |= nir_opt_dead_cf(b->shader);
         more |= nir_opt_loop_unroll(b->shader);
      } while (more);

      result cleaned = execute();
      EXPECT_TRUE(before == cleaned);

      /* Which leave the loop a loop */
      if (progress) {
         EXPECT_EQ(cleaned.passes, after.passes);
      }

      return progress ? after.passes : 0;
   }

   /* A run of one thread */
   typedef std::vector<nir_const_value> value;

   result execute()
   {
      result r;
      std::map<nir_def *, value> v;
      nir_block *prev = NULL;

      run_list(&b->impl->body, v, prev, r);
      return r;
   }

   bool run_list(struct exec_list *list, std::map<nir_def *, value> &v,
                 nir_block *&prev, result &r)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_block) {
            if (!run_block(nir_cf_node_as_block(node), v, prev, r))
               return false;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool c = v.at(nif->condition.ssa)[0].b;

            if (!run_list(c ? &nif->then_list : &nif->else_list, v, prev, r))
               return false;
         } else {
            nir_loop *l = nir_cf_node_as_loop(node);

            do {
               ++r.passes;
               if (r.passes > 10000) {
                  ADD_FAILURE() << "the loop does not end";
                  return true;
               }
            } while (run_list(&l->body, v, prev, r));
         }
      }

      return true;
   }

   bool run_block(nir_block *block, std::map<nir_def *, value> &v,
                  nir_block *&prev, result &r)
   {
      std::map<nir_def *, value> phis;
      nir_foreach_phi(phi, block)
         phis[&phi->def] = v.at(nir_phi_get_src_from_block(phi, prev)->src.ssa);
      for (auto &p : phis)
         v[p.first] = p.second;

      prev = block;

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
            break;

         case nir_instr_type_jump:
            EXPECT_EQ(nir_instr_as_jump(instr)->type, nir_jump_break);
            return false;

         case nir_instr_type_load_const: {
            nir_load_const_instr *c = nir_instr_as_load_const(instr);
            v[&c->def] = value(c->value, c->value + c->def.num_components);
            break;
         }

         case nir_instr_type_alu:
            run_alu(nir_instr_as_alu(instr), v);
            break;

         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (intr->intrinsic == nir_intrinsic_load_shared) {
               uint32_t at =
                  v.at(intr->src[0].ssa)[0].u32 + nir_intrinsic_base(intr);
               r.reads.push_back(at);
               v[&intr->def] = value(1, nir_const_value_for_uint(word(at), 32));
            } else if (intr->intrinsic == nir_intrinsic_unit_test_output) {
               r.outputs.push_back(v.at(intr->src[0].ssa)[0].u32);
            } else if (intr->intrinsic ==
                       nir_intrinsic_unit_test_uniform_input) {
               v[&intr->def] = value(1, nir_const_value_for_uint(40, 32));
            }
            break;
         }

         default:
            ADD_FAILURE() << "an instruction the test does not run";
         }
      }

      return true;
   }

   void run_alu(nir_alu_instr *alu, std::map<nir_def *, value> &v)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      unsigned bits =
         nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;

      for (unsigned s = 0; s < info->num_inputs; ++s) {
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, s); ++c)
            src[s][c] = v.at(alu->src[s].src.ssa)[alu->src[s].swizzle[c]];

         srcs[s] = src[s];
         if (!nir_alu_type_get_type_size(info->input_types[s]))
            bits = nir_src_bit_size(alu->src[s].src);
      }

      value dst(NIR_MAX_VEC_COMPONENTS);
      nir_eval_const_opcode(alu->op, dst.data(), NULL, alu->def.num_components,
                            bits, srcs, 0);
      v[&alu->def] = dst;
   }

   static uint32_t word(uint32_t at)
   {
      return (at + 1) * 2654435761u;
   }

   nir_builder _b, *b;
   nir_variable *i, *x, *y;
};

/* A group's 64 words: 16 a pass, not unrolled whole */
TEST_F(UnrollShared, FourPasses)
{
   loop(0, 64, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 4u);
}

/* Up to 16 passes there is no loop to leave */
TEST_F(UnrollShared, Short)
{
   loop(0, 4, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 0u);
}

/* A histogram's 512 bins: 16 a pass */
TEST_F(UnrollShared, SixteenAPass)
{
   loop(0, 512, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 32u);
}

/* Not from 0, not by 1: 3, 10, ... 3 + 7 * 96 */
TEST_F(UnrollShared, FromAndStep)
{
   loop(3, 3 + 7 * 96, 7, [&] { accumulate(); });
   EXPECT_EQ(run(), 6u);
}

/* Down to 0 */
TEST_F(UnrollShared, Down)
{
   loop(160, 0, -1, [&] { accumulate(); });
   EXPECT_EQ(run(), 10u);
}

/* 100 is a multiple of 4 alone, 72 of 8 */
TEST_F(UnrollShared, FourAPass)
{
   loop(0, 100, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 25u);
}

TEST_F(UnrollShared, EightAPass)
{
   loop(0, 72, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 9u);
}

/* No copies divide 127, 129 or 130 */
TEST_F(UnrollShared, NoDivisor)
{
   loop(0, 127, 1, [&] { accumulate(); });
   loop(0, 129, 1, [&] { accumulate(); });
   loop(0, 130, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 0u);
}

/* Two variables that trade places each pass: the phis step together */
TEST_F(UnrollShared, Swap)
{
   loop(0, 512, 1, [&] {
      nir_def *a = nir_load_var(b, x), *c = nir_load_var(b, y);
      nir_store_var(b, y, a, 1);
      nir_store_var(b, x, c, 1);
      nir_unit_test_output(b, a);
   });

   /* An output in the body has an effect */
   EXPECT_EQ(run(), 0u);
}

TEST_F(UnrollShared, SwapNoEffect)
{
   loop(0, 100, 1, [&] {
      nir_def *a = nir_load_var(b, x), *c = nir_load_var(b, y);
      nir_store_var(b, y, nir_ixor(b, a, load(nir_load_var(b, i))), 1);
      nir_store_var(b, x, c, 1);
   });
   EXPECT_EQ(run(), 25u);
}

/* Three variables that only change places: after four passes each is another's
 * phi, whose own uses must not be taken for its */
TEST_F(UnrollShared, Rotate)
{
   nir_variable *v[3] = {
      x, y, nir_local_variable_create(b->impl, glsl_uint_type(), "z")};
   nir_variable *sum =
      nir_local_variable_create(b->impl, glsl_uint_type(), "sum");
   nir_store_var(b, v[2], nir_imm_int(b, 31), 1);
   nir_store_var(b, sum, nir_imm_int(b, 0), 1);

   loop(0, 100, 1, [&] {
      nir_def *a[3];
      for (unsigned n = 0; n < 3; ++n)
         a[n] = nir_load_var(b, v[n]);
      for (unsigned n = 0; n < 3; ++n)
         nir_store_var(b, v[n], a[(n + 1) % 3], 1);

      nir_def *word = load(nir_load_var(b, i));
      nir_store_var(b, sum,
                    nir_iadd(b, nir_imul_imm(b, nir_load_var(b, sum), 3),
                             nir_iadd(b, word, a[0])),
                    1);
   });
   nir_unit_test_output(b, nir_load_var(b, v[2]));
   nir_unit_test_output(b, nir_load_var(b, sum));
   EXPECT_EQ(run(), 25u);
}

/* A word goes down a line of variables longer than the copies */
TEST_F(UnrollShared, DelayLine)
{
   nir_variable *v[7];
   for (unsigned n = 0; n < 7; ++n) {
      v[n] = nir_local_variable_create(b->impl, glsl_uint_type(), "v");
      nir_store_var(b, v[n], nir_imm_int(b, 50 + n), 1);
   }

   loop(0, 100, 1, [&] {
      for (unsigned n = 0; n < 6; ++n)
         nir_store_var(b, v[n], nir_load_var(b, v[n + 1]), 1);
      nir_store_var(b, v[6], load(nir_load_var(b, i)), 1);
   });
   for (unsigned n = 0; n < 7; ++n)
      nir_unit_test_output(b, nir_load_var(b, v[n]));
   EXPECT_EQ(run(), 25u);
}

/* Compared as unsigned, and the loop goes on in the then side's place */
TEST_F(UnrollShared, BreakInElse)
{
   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      accumulate();
      nir_def *next = nir_iadd_imm(b, nir_load_var(b, i), 1);
      nir_store_var(b, i, next, 1);
      nir_push_if(b, nir_ult_imm(b, next, 256));
      nir_push_else(b, NULL);
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   outputs();
   EXPECT_EQ(run(), 16u);
}

/* The count as it is tested before the step: i == 255 leaves after 256 */
TEST_F(UnrollShared, TestBeforeTheStep)
{
   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      accumulate();
      nir_def *old = nir_load_var(b, i);
      nir_store_var(b, i, nir_iadd_imm(b, old, 1), 1);
      nir_break_if(b, nir_ieq_imm(b, old, 255));
   }
   nir_pop_loop(b, NULL);
   outputs();
   EXPECT_EQ(run(), 16u);
}

/* A count that is not a constant */
TEST_F(UnrollShared, UnknownCount)
{
   nir_def *to = nir_unit_test_uniform_input(b, 1, 32);
   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      accumulate();
      nir_def *next = nir_iadd_imm(b, nir_load_var(b, i), 1);
      nir_store_var(b, i, next, 1);
      nir_break_if(b, nir_uge(b, next, to));
   }
   nir_pop_loop(b, NULL);
   outputs();
   EXPECT_EQ(run(), 0u);
}

/* The most a count can be is not the count */
TEST_F(UnrollShared, BoundedCount)
{
   nir_def *to = nir_umin_imm(b, nir_unit_test_uniform_input(b, 1, 32), 64);
   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      accumulate();
      nir_def *next = nir_iadd_imm(b, nir_load_var(b, i), 1);
      nir_store_var(b, i, next, 1);
      nir_break_if(b, nir_uge(b, next, to));
   }
   nir_pop_loop(b, NULL);
   outputs();
   EXPECT_EQ(run(), 0u);
}

/* A second way out */
TEST_F(UnrollShared, TwoExits)
{
   loop(0, 64, 1, [&] {
      nir_break_if(b, nir_ieq_imm(b, load(nir_load_var(b, i)), 5));
      accumulate();
   });
   EXPECT_EQ(run(), 0u);
}

/* What has an order or an effect stays as it is */
TEST_F(UnrollShared, Store)
{
   loop(0, 64, 1, [&] {
      accumulate();
      nir_store_shared(b, nir_load_var(b, x), nir_imm_int(b, 0),
                       .align_mul = 4);
   });
   clean();
   EXPECT_FALSE(agx_nir_unroll_shared_loops(b->shader));
}

TEST_F(UnrollShared, Atomic)
{
   loop(0, 64, 1, [&] {
      accumulate();
      nir_shared_atomic(b, 32, nir_imm_int(b, 0), nir_load_var(b, x),
                        .atomic_op = nir_atomic_op_iadd);
   });
   clean();
   EXPECT_FALSE(agx_nir_unroll_shared_loops(b->shader));
}

TEST_F(UnrollShared, Barrier)
{
   loop(0, 64, 1, [&] {
      accumulate();
      nir_barrier(b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
   });
   clean();
   EXPECT_FALSE(agx_nir_unroll_shared_loops(b->shader));
}

/* No threadgroup memory: nir_opt_loop_unroll's business */
TEST_F(UnrollShared, NoLoad)
{
   loop(0, 512, 1, [&] {
      nir_store_var(b, x, nir_iadd(b, nir_load_var(b, x), nir_load_var(b, i)),
                    1);
   });
   EXPECT_EQ(run(), 0u);
}

/* A body past the cost of four copies */
TEST_F(UnrollShared, Dear)
{
   loop(0, 512, 1, [&] {
      accumulate();
      for (unsigned n = 0; n < 70; ++n) {
         nir_def *v = nir_load_var(b, x);
         nir_store_var(b, x, nir_ixor(b, nir_imul_imm(b, v, 5 + n), v), 1);
      }
   });
   EXPECT_EQ(run(), 0u);
}

/* Compute alone */
TEST_F(UnrollShared, OtherStage)
{
   ralloc_free(b->shader);
   init(MESA_SHADER_TASK);
   loop(0, 64, 1, [&] { accumulate(); });
   EXPECT_EQ(run(), 0u);
}
