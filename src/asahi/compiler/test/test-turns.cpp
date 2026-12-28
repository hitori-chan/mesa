/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "nir-random.h"
#include "nir-run.h"

/* agx_nir_opt_turns: an invocation gives the same results in the same order
 * whichever passes of the loop are its turn, before the pass, and with no turns
 * after it. */
class Turns : public testing::Test {
 protected:
   Turns()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "turns");
      b = &_b;
      state = variable("state", nir_imm_int(b, 17));
   }

   ~Turns()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_variable *variable(const char *name, nir_def *init)
   {
      nir_variable *v =
         nir_local_variable_create(b->impl, glsl_uint_type(), name);
      nir_store_var(b, v, init, 1);
      return v;
   }

   nir_def *get(nir_variable *v)
   {
      return nir_load_var(b, v);
   }

   void set(nir_variable *v, nir_def *def)
   {
      nir_store_var(b, v, def, 1);
   }

   nir_def *own()
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = 0);
   }

   /* An item's work: the state the loop carries tells which items came, and in
    * which order */
   void work(nir_def *item)
   {
      set(state, nir_ixor(b, nir_imul_imm(b, get(state), 0x10001),
                          nir_iadd_imm(b, item, 3)));
   }

   nir_def *mine(nir_def *item)
   {
      return nir_ieq(b, item, nir_read_first_invocation(b, item));
   }

   /* The bits of a mask, lowest first, in turns by their number */
   void bits(std::function<void(nir_def *item, nir_def *first)> body,
             std::function<void()> outside = [] {}, bool guard = true)
   {
      nir_variable *mask = variable("mask", own());
      nir_if *nif = guard ? nir_push_if(b, nir_ine_imm(b, get(mask), 0)) : NULL;

      nir_push_loop(b);
      {
         nir_def *m = get(mask);
         nir_def *item = nir_ufind_msb(b, nir_iand(b, m, nir_ineg(b, m)));
         nir_def *first = nir_read_first_invocation(b, item);

         nir_push_if(b, nir_ieq(b, first, item));
         {
            body(item, first);
            set(mask, nir_iand(b, m, nir_iadd_imm(b, m, -1)));
         }
         nir_pop_if(b, NULL);
         outside();
         nir_break_if(b, nir_ieq_imm(b, get(mask), 0));
      }
      nir_pop_loop(b, NULL);

      if (guard)
         nir_pop_if(b, nif);
   }

   /* The same, highest first, with the loop's own test around the turn:
    * beside is in that if too, behind the turn */
   void whileBits(std::function<void(nir_def *item, nir_def *first)> beside =
                     [](nir_def *, nir_def *) {},
                  nir_variable **out = NULL)
   {
      nir_variable *mask = variable("mask", own());
      if (out)
         *out = mask;

      nir_push_loop(b);
      {
         nir_def *m = get(mask);
         nir_push_if(b, nir_ine_imm(b, m, 0));
         {
            nir_def *item = nir_ufind_msb(b, m);
            nir_def *first = nir_read_first_invocation(b, item);
            nir_push_if(b, nir_ieq(b, item, first));
            {
               work(item);
               set(mask, nir_ixor(b, m, nir_ishl(b, nir_imm_int(b, 1), item)));
            }
            nir_pop_if(b, NULL);
            beside(item, first);
         }
         nir_push_else(b, NULL);
         {
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }

   unsigned reads()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               n += op == nir_intrinsic_read_first_invocation ||
                    op == nir_intrinsic_read_invocation;
            }
         }
      }
      return n;
   }

   void clean()
   {
      bool more;
      do {
         more = nir_opt_copy_prop(b->shader);
         more |= nir_opt_remove_phis(b->shader);
         more |= nir_opt_cse(b->shader);
         more |= nir_opt_constant_folding(b->shader);
         more |= nir_opt_dce(b->shader);
         more |= nir_opt_dead_cf(b->shader);
      } while (more);
   }

   /* A shader the interpreter does not run */
   void refuse()
   {
      nir_unit_test_output(b, get(state));
      nir_lower_vars_to_ssa(b->shader);
      clean();
      nir_validate_shader(b->shader, "before");

      unsigned before = reads();
      EXPECT_FALSE(agx_nir_opt_turns(b->shader));
      nir_validate_shader(b->shader, "after");
      EXPECT_EQ(reads(), before);
   }

   /* same: whether the results are the same with every turn, as they are for a
    * shader that keeps its turns alone if it is not one the pass takes */
   void run(bool taken, bool same = true)
   {
      static const uint32_t masks[] = {0, 1, 0x80000000, 0x15, 0xf00f0001};
      static const uint32_t turns[] = {~0u, 0xaaaaaaaa, 0x55555555, 0x80000000,
                                       0x00010000, 0x0ff0f731};

      nir_unit_test_output(b, get(state));
      nir_lower_vars_to_ssa(b->shader);
      clean();
      nir_validate_shader(b->shader, "before");

      std::vector<NirRun::result> before;
      for (uint32_t m : masks) {
         before.push_back(NirRun::run(b->impl, 3, m));
         for (uint32_t t : turns) {
            if (same) {
               EXPECT_EQ(NirRun::run(b->impl, 3, m, t).outputs,
                         before.back().outputs)
                  << "the test's own shader depends on the turns";
            }
         }
      }

      unsigned reads_before = reads();
      EXPECT_EQ(agx_nir_opt_turns(b->shader), taken);
      nir_validate_shader(b->shader, "after");
      EXPECT_EQ(reads(), taken ? reads_before - 1 : reads_before);
      clean();
      nir_validate_shader(b->shader, "cleaned");

      if (!taken)
         return;

      for (unsigned i = 0; i < ARRAY_SIZE(masks); ++i) {
         for (uint32_t t : turns) {
            NirRun::result r = NirRun::run(b->impl, 3, masks[i], t);
            EXPECT_EQ(r.outputs, before[i].outputs) << "mask " << masks[i];
            EXPECT_EQ(r.passes, before[i].passes) << "a pass waited out";
         }
      }
   }

   nir_builder _b, *b;
   nir_variable *state;
};

TEST_F(Turns, Bits)
{
   bits([&](nir_def *item, nir_def *) { work(item); });
   run(true);
}

TEST_F(Turns, TheFirstOnesValueInTheBody)
{
   bits([&](nir_def *, nir_def *first) { work(first); });
   run(true);
}

/* The way out in front: nothing to know of the first pass */
TEST_F(Turns, TestInFront)
{
   nir_variable *i = variable("i", nir_imm_int(b, 0));
   nir_def *base = own();

   nir_push_loop(b);
   {
      nir_break_if(b, nir_uge_imm(b, get(i), 7));
      nir_def *item = nir_iadd(b, base, nir_imul_imm(b, get(i), 5));
      nir_push_if(b, mine(item));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   run(true);
}

/* A counter against a count that is not zero, tested behind the body */
TEST_F(Turns, Counter)
{
   nir_def *n = nir_iand_imm(b, own(), 7);
   nir_variable *i = variable("i", nir_imm_int(b, 0));

   nir_push_if(b, nir_ine_imm(b, n, 0));
   nir_push_loop(b);
   {
      nir_def *item = nir_iadd(b, n, nir_imul_imm(b, get(i), 5));
      nir_push_if(b, mine(item));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_pop_if(b, NULL);
      nir_break_if(b, nir_uge(b, get(i), n));
   }
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
   run(true);
}

/* A descriptor's loop: the body once, and out. Its handles are the lane's. */
TEST_F(Turns, OutOfTheBody)
{
   nir_def *item = nir_iadd_imm(b, own(), 9);
   nir_intrinsic_instr *read = NULL;

   nir_push_loop(b);
   {
      nir_def *first = nir_read_first_invocation(b, item);
      nir_push_if(b, nir_ieq(b, item, first));
      {
         nir_def *texel = nir_bindless_image_load(
            b, 1, 32, nir_iand_imm(b, first, 7), nir_imm_ivec4(b, 1, 2, 0, 0),
            nir_imm_int(b, 0), nir_imm_int(b, 0));
         read = nir_def_as_intrinsic(texel);
         work(texel);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   run(true);
   EXPECT_TRUE(nir_intrinsic_access(read) & ACCESS_NON_UNIFORM);
}

TEST_F(Turns, BodyInTheElse)
{
   nir_variable *mask = variable("mask", own());

   nir_push_if(b, nir_ine_imm(b, get(mask), 0));
   nir_push_loop(b);
   {
      nir_def *m = get(mask);
      nir_def *item = nir_ufind_msb(b, m);
      nir_push_if(b, nir_ine(b, item, nir_read_first_invocation(b, item)));
      nir_push_else(b, NULL);
      {
         work(item);
         set(mask, nir_iand(b, m, nir_inot(b, nir_ishl(b, nir_imm_int(b, 1), item))));
      }
      nir_pop_if(b, NULL);
      nir_break_if(b, nir_ieq_imm(b, get(mask), 0));
   }
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
   run(true);
}

/* By the first invocation's number, as the subgroup operations are lowered */
TEST_F(Turns, ByNumber)
{
   nir_variable *i = variable("i", nir_imm_int(b, 0));
   nir_def *base = own();

   nir_push_loop(b);
   {
      nir_break_if(b, nir_uge_imm(b, get(i), 5));
      nir_def *item = nir_iadd(b, base, get(i));
      nir_def *who = nir_iadd_imm(b, nir_first_invocation(b), 0);
      nir_push_if(b, nir_ieq(b, item, nir_read_invocation(b, item, who)));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   run(true);
}

/* One that enters with nothing to do leaves in its first pass or runs a body,
 * by its turn: which, the pass does not decide */
TEST_F(Turns, NotWithoutAGuard)
{
   bits([&](nir_def *item, nir_def *) { work(item); }, [] {}, false);
   run(false, false);
}

TEST_F(Turns, NotWithAGuardOfAnother)
{
   nir_push_if(b, nir_ine_imm(b, nir_iadd_imm(b, own(), 1), 0));
   bits([&](nir_def *item, nir_def *) { work(item); }, [] {}, false);
   nir_pop_if(b, NULL);
   run(false, false);
}

/* The way out asks what the pass began with, not what the next one does: a lane
 * that is done waits, or runs a body more */
TEST_F(Turns, NotWithAnExitThatAsksTheOldValue)
{
   nir_variable *mask = variable("mask", own());

   nir_push_if(b, nir_ine_imm(b, get(mask), 0));
   nir_push_loop(b);
   {
      nir_def *m = get(mask);
      nir_def *item = nir_ufind_msb(b, m);
      nir_push_if(b, mine(item));
      {
         work(item);
         set(mask, nir_iand(b, m, nir_iadd_imm(b, m, -1)));
      }
      nir_pop_if(b, NULL);
      nir_break_if(b, nir_ieq_imm(b, m, 0));
   }
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
   run(false, false);
}

TEST_F(Turns, NotWithAnExitThatAsksAnotherValue)
{
   nir_variable *mask = variable("mask", own());

   nir_push_if(b, nir_ine_imm(b, get(mask), 0));
   nir_push_loop(b);
   {
      nir_def *m = get(mask);
      nir_variable *asked = variable("asked", m);
      nir_def *item = nir_ufind_msb(b, m);
      nir_push_if(b, mine(item));
      {
         work(item);
         set(asked, nir_ishl_imm(b, m, 1));
         set(mask, nir_iand(b, m, nir_iadd_imm(b, m, -1)));
      }
      nir_pop_if(b, NULL);
      nir_break_if(b, nir_ieq_imm(b, get(asked), 0));
   }
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
   run(false, false);
}

/* What a pass without the body changes */
TEST_F(Turns, NotWhenPassesCount)
{
   nir_variable *n = variable("n", nir_imm_int(b, 0));
   bits([&](nir_def *item, nir_def *) { work(item); },
        [&] { set(n, nir_iadd_imm(b, get(n), 1)); });
   nir_unit_test_output(b, get(n));
   run(false, false);
}

TEST_F(Turns, NotWhenPassesAreSeen)
{
   bits([&](nir_def *item, nir_def *) { work(item); },
        [&] { nir_unit_test_output(b, nir_imm_int(b, 5)); });
   run(false, false);
}

/* A load that another's store may change between two passes */
TEST_F(Turns, NotWithALoadThatMayChange)
{
   nir_variable *i = variable("i", nir_imm_int(b, 0));

   nir_push_loop(b);
   {
      nir_break_if(b, nir_uge_imm(b, get(i), 5));
      nir_def *item = nir_bindless_image_load(
         b, 1, 32, nir_imm_int(b, 0), nir_imm_ivec4(b, 1, 2, 0, 0),
         nir_imm_int(b, 0), nir_imm_int(b, 0));
      nir_push_if(b, mine(item));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   run(false);
}

TEST_F(Turns, NotWithAnElse)
{
   nir_variable *i = variable("i", nir_imm_int(b, 0));
   nir_def *base = own();

   nir_push_loop(b);
   {
      nir_break_if(b, nir_uge_imm(b, get(i), 5));
      nir_def *item = nir_iadd(b, base, get(i));
      nir_push_if(b, mine(item));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_push_else(b, NULL);
      set(state, nir_iadd_imm(b, get(state), 1));
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   run(false, false);
}

/* What the body shares with the subgroup, or the loop with the code behind it */
TEST_F(Turns, NotAcrossLanes)
{
   bits([&](nir_def *item, nir_def *) {
      work(nir_iadd(b, item, nir_read_first_invocation(b, get(state))));
   });
   run(false, false);
}

/* A while's own test around the turn, as GLSL's compiler leaves it */
TEST_F(Turns, UnderTheWayOut)
{
   whileBits();
   run(true);
}

/* One that waits leaves by the exit behind, in that if */
TEST_F(Turns, NotWithAnExitBehindInThatIf)
{
   nir_variable *mask = NULL;
   whileBits([&](nir_def *, nir_def *) {
      nir_break_if(b, nir_ieq_imm(b, nir_iand_imm(b, get(mask), 4), 0));
   }, &mask);
   run(false, false);
}

/* What that if holds beside the turn is done in the passes waited out too */
TEST_F(Turns, NotWhenThatIfCounts)
{
   nir_variable *n = variable("n", nir_imm_int(b, 0));
   whileBits([&](nir_def *, nir_def *) { set(n, nir_iadd_imm(b, get(n), 1)); });
   nir_unit_test_output(b, get(n));
   run(false, false);
}

TEST_F(Turns, NotWhenThatIfStores)
{
   whileBits([&](nir_def *item, nir_def *) {
      nir_store_agx(b, item, nir_imm_int64(b, 0), nir_imm_int(b, 2));
   });
   run(false);
}

/* The last pass's first invocation is another one without the turns */
TEST_F(Turns, NotWhenTheFirstOnesValueLeavesThatIf)
{
   nir_variable *seen = variable("seen", nir_imm_int(b, 0));
   whileBits([&](nir_def *, nir_def *first) { set(seen, first); });
   nir_unit_test_output(b, get(seen));
   run(false, false);
}

/* By the body it is the invocation's own */
TEST_F(Turns, TheFirstOnesValueLeavesByTheBody)
{
   nir_variable *seen = variable("seen", nir_imm_int(b, 0));
   bits([&](nir_def *item, nir_def *first) {
      work(item);
      set(seen, first);
   });
   nir_unit_test_output(b, get(seen));
   run(true);
}

/* What the others see of the body: the order of the turns, or its end */
TEST_F(Turns, NotWithAStore)
{
   bits([&](nir_def *item, nir_def *) {
      nir_store_agx(b, item, nir_imm_int64(b, 0), nir_imm_int(b, 2));
      work(item);
   });
   run(false);
}

TEST_F(Turns, NotWithAnAtomic)
{
   bits([&](nir_def *item, nir_def *) {
      work(nir_global_atomic(b, 32, nir_imm_int64(b, 0), item,
                             .atomic_op = nir_atomic_op_iadd));
   });
   refuse();
}

TEST_F(Turns, NotWithADemotion)
{
   bits([&](nir_def *item, nir_def *) {
      nir_demote_if(b, nir_ieq_imm(b, item, 4));
      work(item);
   });
   refuse();
}

TEST_F(Turns, NotWithADerivative)
{
   bits([&](nir_def *item, nir_def *) { work(nir_ddx_coarse(b, item)); });
   refuse();
}

TEST_F(Turns, NotWithAQuadsValue)
{
   bits([&](nir_def *item, nir_def *) {
      work(nir_quad_swap_horizontal(b, item));
   });
   refuse();
}

TEST_F(Turns, NotWithAnImplicitLod)
{
   bits([&](nir_def *item, nir_def *) {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_1D;
      tex->coord_components = 1;
      tex->dest_type = nir_type_uint32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, item);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
      work(nir_channel(b, &tex->def, 0));
   });
   b->shader->info.stage = MESA_SHADER_FRAGMENT;
   refuse();
}

/* A subgroup's sum, outside the body too */
TEST_F(Turns, NotWithASubgroupsSum)
{
   bits([&](nir_def *item, nir_def *) {
      work(nir_reduce(b, item, .reduction_op = nir_op_iadd));
   });
   refuse();
}

TEST_F(Turns, NotWithASumOutside)
{
   nir_variable *sum = variable("sum", nir_imm_int(b, 0));
   bits([&](nir_def *item, nir_def *) { work(item); },
        [&] { set(sum, nir_reduce(b, get(state), .reduction_op = nir_op_iadd)); });
   nir_unit_test_output(b, get(sum));
   refuse();
}

TEST_F(Turns, NotWithABarrier)
{
   bits([&](nir_def *item, nir_def *) {
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);
      work(item);
   });
   run(false);
}

/* An exit behind the body, a break in an if of its own or one deeper: a lane
 * that waits for its turn may take it, with the values it has then */
TEST_F(Turns, NotWithADeeperExitBehind)
{
   nir_def *in = own();
   nir_variable *i = variable("i", nir_imm_int(b, 0));

   nir_push_loop(b);
   {
      nir_break_if(b, nir_uge_imm(b, get(i), 5));
      nir_def *item = nir_iadd(b, in, get(i));

      nir_push_if(b, mine(item));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_pop_if(b, NULL);

      nir_push_if(b, nir_ult_imm(b, get(i), 4));
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, in, 1), 0));
      nir_break_if(b, nir_ieq_imm(b, get(i), 2));
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   refuse();
}

/* What an exit behind the body asks, no pass changes: the guard has it, if it
 * is one value and not either of two */
TEST_F(Turns, ExitByWhatTheGuardAsks)
{
   nir_def *x = nir_iand_imm(b, own(), 6);

   nir_push_if(b, nir_ine_imm(b, x, 0));
   bits([&](nir_def *item, nir_def *) { work(item); },
        [&] { nir_break_if(b, nir_ieq_imm(b, x, 0)); });
   nir_pop_if(b, NULL);
   run(true);
}

TEST_F(Turns, NotWithAnExitByOneOfTwo)
{
   nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, own(), 1), 0);
   nir_def *x = nir_iand_imm(b, own(), 6), *y = nir_iand_imm(b, own(), 8);

   nir_push_if(b, nir_ine_imm(b, x, 0));
   bits([&](nir_def *item, nir_def *) { work(item); },
        [&] {
           nir_variable *asked = variable("asked", x);
           nir_push_if(b, odd);
           set(asked, y);
           nir_pop_if(b, NULL);
           nir_break_if(b, nir_ieq_imm(b, get(asked), 0));
        });
   nir_pop_if(b, NULL);
   refuse();
}

TEST_F(Turns, NotWhenTheFirstOnesValueLeaves)
{
   nir_variable *seen = variable("seen", nir_imm_int(b, 0));
   nir_variable *i = variable("i", nir_imm_int(b, 0));
   nir_def *base = own();

   nir_push_loop(b);
   {
      nir_break_if(b, nir_uge_imm(b, get(i), 5));
      nir_def *item = nir_iadd(b, base, get(i));
      nir_def *first = nir_read_first_invocation(b, item);
      set(seen, first);
      nir_push_if(b, nir_ieq(b, item, first));
      {
         work(item);
         set(i, nir_iadd_imm(b, get(i), 1));
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);
   nir_unit_test_output(b, get(seen));
   run(false, false);
}

class RandomTurns : public RandomLoop {
 public:
   RandomTurns(unsigned seed) : RandomLoop(seed, &agx_nir_options)
   {
   }

 protected:
   void middle() override
   {
      nir_def *x = any(), *y = any();
      item = nir_iadd(b, x, nir_imul_imm(b, y, 5));
      first = nir_read_first_invocation(b, item);

      if (chance(20)) {
         nir_push_if(b, nir_ine(b, item, first));
         nir_push_else(b, NULL);
      } else {
         nir_push_if(b, nir_ieq(b, item, first));
      }

      unsigned n = 2 + pick(4);
      statements(n, true, 1);
      if (chance(6))
         nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      if (chance(6))
         statements(1, false, 1);
   }

   nir_def *own_value() override
   {
      return chance(50) ? item : first;
   }

 private:
   nir_def *item, *first;
};

/* Whatever the pass takes gives what it gave for each order of the turns in
 * which it ended */
TEST(TurnsRandom, TheSameResults)
{
   static const uint32_t owns[] = {0, 1, 5, 0xf00f0001};
   static const uint32_t turns[] = {~0u, 0x55555555, 0xfffffffe, 0x0ff0f731};
   const unsigned loops = 4000, most_passes = 100;
   unsigned taken = 0;

   glsl_type_singleton_init_or_ref();

   for (unsigned seed = 0; seed < loops && !HasFailure(); ++seed) {
      RandomTurns shader(seed);
      shader.build();
      nir_builder *b = shader.b;
      nir_shader *before = nir_shader_clone(NULL, b->shader);

      if (agx_nir_opt_turns(b->shader)) {
         nir_validate_shader(b->shader, "after");
         ++taken;

         for (uint32_t own : owns) {
            NirRun::result r = NirRun::run(b->impl, 3, own, ~0, most_passes);

            for (uint32_t t : turns) {
               NirRun::result want = NirRun::run(
                  nir_shader_get_entrypoint(before), 3, own, t, most_passes);

               if (!want.endless) {
                  EXPECT_FALSE(r.endless) << "loop " << seed << " of " << own;
                  EXPECT_EQ(r.outputs, want.outputs)
                     << "loop " << seed << " of " << own;
               }
            }
         }
      }

      ralloc_free(before);
   }

   RecordProperty("taken", taken);
   EXPECT_GT(taken, loops / 20);
   glsl_type_singleton_decref();
}
