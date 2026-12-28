/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include <random>
#include <utility>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

/* A shader with a random loop, the same for a seed with every compiler: four
 * variables that it carries, ways out in front, behind and in an if around what
 * the loop is about (middle), perhaps a guard and a loop around it. What
 * the variables hold at its end is the shader's result. Such a loop may be
 * endless: NirRun takes a limit. */
class RandomLoop {
 public:
   RandomLoop(unsigned seed, const nir_shader_compiler_options *options)
       : random(seed)
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                          "random %u", seed);
      b = &_b;
   }

   virtual ~RandomLoop()
   {
      ralloc_free(b->shader);
   }

   void build()
   {
      nir_def *in = nir_unit_test_divergent_input(b, 1, 32, .base = 0);
      nir_def *start[NR] = {in, nir_iand_imm(b, in, 7), nir_imm_int(b, 0),
                            nir_imm_int(b, 17)};

      for (unsigned i = 0; i < NR; ++i) {
         v[i] = nir_local_variable_create(b->impl, glsl_uint_type(), "v");
         set(i, start[i]);
      }

      bool twice = chance(15), guard = chance(75);
      if (twice) {
         nir_variable *n =
            nir_local_variable_create(b->impl, glsl_uint_type(), "n");
         nir_store_var(b, n, nir_imm_int(b, 0), 1);
         nir_push_loop(b);
         nir_break_if(b, nir_uge_imm(b, nir_load_var(b, n), 2));
         nir_store_var(b, n, nir_iadd_imm(b, nir_load_var(b, n), 1), 1);
      }
      if (guard) {
         guarded = chance(60) ? pick(NR) : NR;
         nir_push_if(b, guarded < NR ? nir_ine_imm(b, get(guarded), 0)
                                     : condition(false));
      }

      nir_push_loop(b);
      {
         for (unsigned i = 0; i < NR; ++i)
            old[i] = get(i);
         in_loop = true;

         if (chance(5))
            statements(1, false, 1);
         if (chance(35))
            way_out();

         if (chance(25)) {
            nir_push_if(b, condition(false));
            middle();
            if (chance(25))
               way_out();
            nir_push_else(b, NULL);
            nir_jump(b, nir_jump_break);
            nir_pop_if(b, NULL);
         } else {
            middle();
         }

         if (chance(70))
            way_out();
         if (chance(10))
            way_out();
      }
      nir_pop_loop(b, NULL);
      in_loop = false;

      if (guard)
         nir_pop_if(b, NULL);
      if (twice)
         nir_pop_loop(b, NULL);

      for (unsigned i = 0; i < NR; ++i)
         nir_unit_test_output(b, get(i));

      nir_lower_vars_to_ssa(b->shader);
      clean();
   }

   void clean()
   {
      bool more;
      nir_opt_algebraic(b->shader);
      do {
         more = nir_opt_copy_prop(b->shader);
         more |= nir_opt_remove_phis(b->shader);
         more |= nir_opt_cse(b->shader);
         more |= nir_opt_constant_folding(b->shader);
         more |= nir_opt_dce(b->shader);
         more |= nir_opt_dead_cf(b->shader);
      } while (more);
   }

   nir_builder _b, *b;

 protected:
   static const unsigned NR = 4;

   /* What the loop is about, in it once */
   virtual void middle() = 0;

   /* A value only the middle has, or NULL */
   virtual nir_def *own_value()
   {
      return NULL;
   }

   unsigned pick(unsigned n)
   {
      return random() % n;
   }

   bool chance(unsigned percent)
   {
      return pick(100) < percent;
   }

   nir_def *get(unsigned i)
   {
      return nir_load_var(b, v[i]);
   }

   void set(unsigned i, nir_def *def)
   {
      nir_store_var(b, v[i], def, 1);
   }

   nir_def *any()
   {
      return get(pick(NR));
   }

   nir_def *value(bool inside)
   {
      unsigned k = pick(inside ? 10 : 8);

      if (k >= 8) {
         nir_def *mine = own_value();
         return mine ? mine : any();
      }

      if (k == 5 && in_loop)
         return old[pick(NR)];

      return k < 6 ? any() : nir_imm_int(b, pick(3));
   }

   nir_def *expression(bool inside)
   {
      nir_def *x = value(inside), *y = value(inside);

      switch (pick(6)) {
      case 0:
         return nir_iadd(b, x, y);
      case 1:
         return nir_iand(b, x, nir_iadd_imm(b, x, -1));
      case 2:
         x = nir_imul_imm(b, x, 0x10001);
         return nir_ixor(b, x, nir_iadd_imm(b, y, 3));
      case 3:
         return nir_iadd_imm(b, x, 1);
      case 4:
         return x;
      default:
         return nir_ushr_imm(b, x, 1);
      }
   }

   nir_def *condition(bool inside)
   {
      static const nir_op ops[] = {nir_op_ieq, nir_op_ieq, nir_op_ine,
                                   nir_op_ine, nir_op_ult, nir_op_ult,
                                   nir_op_uge, nir_op_ilt};
      nir_def *x = value(inside), *y;

      if (chance(45))
         y = nir_imm_int(b, 0);
      else if (chance(27))
         y = nir_imm_int(b, pick(4));
      else
         y = value(inside);

      if (chance(30))
         std::swap(x, y);

      nir_def *c = nir_build_alu2(b, ops[pick(ARRAY_SIZE(ops))], x, y);
      return chance(15) ? nir_inot(b, c) : c;
   }

   void statements(unsigned n, bool inside, unsigned depth)
   {
      while (n--) {
         if (!depth || !chance(25)) {
            unsigned to = pick(NR);
            set(to, expression(inside));
            continue;
         }

         nir_push_if(b, condition(inside));
         unsigned more = 1 + pick(2);
         statements(more, inside, depth - 1);
         if (chance(15)) {
            nir_jump(b, nir_jump_break);
         } else if (chance(30)) {
            nir_push_else(b, NULL);
            statements(1, inside, depth - 1);
         }
         nir_pop_if(b, NULL);
      }
   }

   /* Often what a guard asked, of the variable, of what it held or of another */
   void way_out()
   {
      nir_def *c;

      if (guarded < NR && chance(60)) {
         c = chance(60)   ? get(guarded)
             : chance(50) ? old[guarded]
                          : value(false);
         c = nir_ieq_imm(b, c, 0);
      } else {
         c = condition(false);
      }

      nir_push_if(b, c);
      if (chance(10))
         statements(1, false, 0);
      if (chance(15))
         nir_push_else(b, NULL);
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
   }

 private:
   std::mt19937 random;
   nir_variable *v[NR];

   /* What the variables held as the loop's pass began */
   nir_def *old[NR];
   bool in_loop = false;

   /* The variable that a guard asked not to be zero */
   unsigned guarded = NR;
};
