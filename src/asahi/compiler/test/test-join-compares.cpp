/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "nir-run.h"

/* agx_nir_join_compares: each condition is run before and after the pass over
 * the values that compares treat apart, and must say the same. */
class JoinCompares : public testing::Test {
 protected:
   JoinCompares()
   {
      glsl_type_singleton_init_or_ref();
      init();
   }

   ~JoinCompares()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "join compares");
      b = &_b;
      x = pick(nir_unit_test_divergent_input(b, 1, 32, .base = 0));
      y = pick(nir_unit_test_uniform_input(b, 1, 32, .base = 0));
   }

   /* One of the values, by the input's low bits; 0 to 7 */
   nir_def *pick(nir_def *i)
   {
      static const uint32_t values[] = {0,          0x80000000, 0x3f000000,
                                        0xbf000000, 0x7fc00000, 0x7f800000,
                                        0xff800000, 1};
      nir_def *v = nir_imm_int(b, values[0]);
      for (unsigned k = 1; k < 8; ++k)
         v = nir_bcsel(b, nir_ieq_imm(b, i, k), nir_imm_int(b, values[k]), v);
      return v;
   }

   nir_def *both(nir_def *p, nir_def *q)
   {
      return nir_bcsel(b, p, q, nir_imm_false(b));
   }

   nir_def *either(nir_def *p, nir_def *q)
   {
      return nir_bcsel(b, p, nir_imm_true(b), q);
   }

   void branch(nir_def *condition)
   {
      nir_push_if(b, condition);
      nir_unit_test_output(b, nir_imm_int(b, 1));
      nir_push_else(b, NULL);
      nir_unit_test_output(b, nir_imm_int(b, 2));
      nir_pop_if(b, NULL);
   }

   unsigned bools()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               n += alu->op == nir_op_bcsel && alu->def.bit_size == 1;
            }
         }
      }
      return n;
   }

   /* The selects of a bool that are left */
   unsigned run()
   {
      std::vector<std::vector<uint32_t>> before;
      nir_validate_shader(b->shader, "before");
      for (unsigned i = 0; i < 64; ++i)
         before.push_back(NirRun::run(b->impl, i & 7, i >> 3).outputs);

      agx_nir_join_compares(b->shader);
      nir_validate_shader(b->shader, "joined");
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);

      for (unsigned i = 0; i < 64; ++i)
         EXPECT_EQ(before[i], NirRun::run(b->impl, i & 7, i >> 3).outputs)
            << (i & 7) << " " << (i >> 3);

      return bools();
   }

   nir_builder _b, *b;
   nir_def *x, *y;
};

/* A march's step in the image: |x - 0.5| < 0.5 and so on */
TEST_F(JoinCompares, Bounds)
{
   nir_def *half = nir_imm_float(b, 0.5);
   nir_def *c = nir_flt(b, nir_fabs(b, x), half);
   c = both(nir_ult(b, y, nir_imm_int(b, 5)), c);
   c = both(nir_flt(b, nir_fabs(b, y), half), c);
   branch(c);
   EXPECT_EQ(run(), 0u);
}

/* x >= y is false for a NaN, whatever it is compared with: y is not known */
TEST_F(JoinCompares, Unordered)
{
   branch(either(nir_fge(b, x, y), nir_fge(b, y, x)));
   EXPECT_EQ(run(), 1u);
}

/* A bool that something stores is one already */
TEST_F(JoinCompares, Stored)
{
   nir_def *c = both(nir_ult(b, x, y), nir_ult(b, y, nir_imm_int(b, 5)));
   nir_unit_test_output(b, nir_b2i32(b, c));
   EXPECT_EQ(run(), 1u);
}

/* Every two compares, each way to join them and to end */
TEST_F(JoinCompares, Pairs)
{
   static const nir_op ops[] = {
      nir_op_flt, nir_op_fge, nir_op_feq, nir_op_fneu, nir_op_ilt, nir_op_ige,
      nir_op_ult, nir_op_uge, nir_op_ieq, nir_op_ine,
   };
   unsigned joined = 0;

   for (unsigned k = 0; k < 10 * 10 * 4 * 2 && !HasFailure(); ++k) {
      /* A sixth of the forms each: all of them take half a minute */
      for (unsigned form = k % 6; form < 36; form += 6) {
         ralloc_free(b->shader);
         init();
         SCOPED_TRACE(testing::Message() << k << " " << form);

         nir_op p = ops[k % 10], q = ops[k / 10 % 10];
         unsigned way = k / 100 % 4;

         /* x, then y or a constant, with modifiers of floats */
         auto compare = [&](nir_op op, unsigned f, nir_def *l, nir_def *r) {
            bool is_float = nir_op_infos[op].input_types[0] & nir_type_float;
            if (f == 1)
               r = nir_imm_float(b, 0.5);
            if (f == 2)
               r = nir_imm_float(b, -0.5);
            if (is_float && f >= 3)
               l = nir_fabs(b, l);
            if (is_float && f == 4)
               l = nir_fneg(b, l);
            if (f == 5)
               r = nir_imm_float(b, 0.0);
            return k / 400 ? nir_build_alu2(b, op, r, l)
                           : nir_build_alu2(b, op, l, r);
         };

         nir_def *c = compare(p, form % 6, x, y), *v = compare(q, form / 6, y, x);
         nir_def *t = nir_imm_true(b), *f = nir_imm_false(b);
         nir_def *r = way == 0   ? nir_bcsel(b, c, v, f)
                      : way == 1 ? nir_bcsel(b, c, t, v)
                      : way == 2 ? nir_bcsel(b, c, f, v)
                                 : nir_bcsel(b, c, v, t);
         if (form & 1)
            nir_unit_test_output(b, nir_bcsel(b, nir_inot(b, r), x, y));
         else
            branch(r);
         joined += run() == 0;
         if (HasFailure())
            break;
      }
   }

   EXPECT_GE(joined, 2300u);
}

/* Trees of them */
TEST_F(JoinCompares, Random)
{
   for (unsigned seed = 0; seed < 600 && !HasFailure(); ++seed) {
      ralloc_free(b->shader);
      init();
      SCOPED_TRACE(seed);

      std::mt19937 rng(seed);
      auto below = [&](unsigned n) { return (unsigned)(rng() % n); };

      std::function<nir_def *(unsigned)> condition = [&](unsigned depth) {
         if (!depth || !below(4)) {
            nir_def *v[] = {x, y, nir_imm_float(b, 0.5), nir_imm_int(b, 1)};
            static const nir_op ops[] = {nir_op_flt,  nir_op_fge, nir_op_feq,
                                         nir_op_fneu, nir_op_ilt, nir_op_ige,
                                         nir_op_ult,  nir_op_uge, nir_op_ieq,
                                         nir_op_ine};
            return nir_build_alu2(b, ops[below(10)], v[below(4)], v[below(4)]);
         }

         nir_def *p = condition(depth - 1), *q = condition(depth - 1);
         switch (below(5)) {
         case 0: return both(p, q);
         case 1: return either(p, q);
         case 2: return nir_bcsel(b, p, nir_imm_false(b), q);
         case 3: return nir_bcsel(b, p, q, nir_imm_true(b));
         default: return nir_inot(b, p);
         }
      };

      branch(condition(4));
      run();
   }
}
