/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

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

/* agx_nir_unswitch_loops: each shader is run before the pass, after it and
 * after the passes that clean up, for several values of what the draw shares
 * and of what an invocation has alone, and must store the same words in the
 * same order and give the same results. */
class UnswitchLoops : public testing::Test {
 protected:
   typedef NirRun::result result;

   UnswitchLoops()
   {
      glsl_type_singleton_init_or_ref();
      init();
   }

   ~UnswitchLoops()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "unswitch");
      b = &_b;
      for (unsigned v = 0; v < 4; ++v) {
         var[v] = nir_local_variable_create(b->impl, glsl_uint_type(), "v");
         nir_store_var(b, var[v], nir_imm_int(b, 17 + 6 * v), 1);
      }
   }

   /* What every invocation has the same, and what each has of its own */
   nir_def *uniform(unsigned base = 0)
   {
      return nir_unit_test_uniform_input(b, 1, 32, .base = (int)base);
   }

   nir_def *varying()
   {
      return nir_unit_test_divergent_input(b, 1, 32, .base = 0);
   }

   nir_def *get(unsigned v)
   {
      return nir_load_var(b, var[v]);
   }

   void set(unsigned v, nir_def *def)
   {
      nir_store_var(b, var[v], def, 1);
   }

   /* n operations on x that no pass makes fewer */
   nir_def *work(nir_def *x, unsigned n)
   {
      for (unsigned k = 0; k < n; ++k)
         x = nir_ixor(b, nir_imul_imm(b, x, 0x10001 + 2 * k),
                      nir_ushr_imm(b, x, 3 + k % 7));
      return x;
   }

   /* The handle of entry i of a table at a 64-bit base */
   nir_def *handle(nir_def *i)
   {
      nir_def *base = nir_iadd_imm(b, nir_ishl_imm(b, nir_u2u64(b, i), 21),
                                   0x1000000000ull);
      return nir_bindless_image_base_agx(b, i, base);
   }

   /* A texel of the texture a handle names */
   nir_def *read(nir_def *x, nir_def *handle)
   {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);

      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_vec2(b, x, nir_imm_int(b, 1)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
      return nir_channel(b, &tex->def, 0);
   }

   /* The translation reads what a handle is made of: each read must find the
    * handle itself, not a phi or a select of two */
   void expect_handles(const char *when)
   {
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;

            int i = nir_tex_instr_src_index(nir_instr_as_tex(instr),
                                            nir_tex_src_texture_handle);
            if (i >= 0) {
               EXPECT_NE(nir_src_as_intrinsic(
                            nir_instr_as_tex(instr)->src[i].src),
                         nullptr)
                  << when;
            }
         }
      }
   }

   /* A loop left at its end, so that what it makes may be read behind it */
   void loop_once_and(unsigned more, std::function<void()> body)
   {
      nir_variable *i =
         nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_push_loop(b);
      {
         body();
         nir_def *n = nir_load_var(b, i);
         nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);
         nir_break_if(b, nir_uge_imm(b, n, more));
      }
      nir_pop_loop(b, NULL);
   }

   void loop(unsigned passes, std::function<void()> body)
   {
      nir_variable *i =
         nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_push_loop(b);
      {
         nir_break_if(b, nir_uge_imm(b, nir_load_var(b, i), passes));
         body();
         nir_store_var(b, i, nir_iadd_imm(b, nir_load_var(b, i), 1), 1);
      }
      nir_pop_loop(b, NULL);
   }

   void outputs()
   {
      for (unsigned v = 0; v < 4; ++v)
         nir_unit_test_output(b, get(v));
   }

   unsigned loops()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_loop *l = nir_block_get_following_loop(block);
         n += l != NULL;
      }
      return n;
   }

   /* Whether the pass did something */
   bool run()
   {
      static const uint32_t shared[] = {0, 1, 2, 40};
      static const uint32_t own[] = {0, 3, 0x80000001};

      nir_lower_vars_to_ssa(b->shader);
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "before");

      std::vector<result> before;
      for (uint32_t u : shared)
         for (uint32_t d : own)
            before.push_back(NirRun::run(b->impl, u, d));

      unsigned loops_before = loops();
      bool progress = agx_nir_unswitch_loops(b->shader);
      nir_validate_shader(b->shader, "unswitched");
      expect_handles("unswitched");
      EXPECT_EQ(progress, loops() > loops_before);
      compare(before, shared, own, true, false);

      bool more;
      do {
         more = nir_opt_copy_prop(b->shader);
         more |= nir_opt_remove_phis(b->shader);
         more |= nir_opt_algebraic(b->shader);
         more |= nir_opt_constant_folding(b->shader);
         more |= nir_opt_dce(b->shader);
         more |= nir_opt_dead_cf(b->shader);
         more |= nir_opt_cse(b->shader);
      } while (more);

      nir_validate_shader(b->shader, "cleaned");
      expect_handles("cleaned");
      compare(before, shared, own, false, progress && !random);
      return progress;
   }

   template <size_t N, size_t M>
   void compare(const std::vector<result> &before, const uint32_t (&shared)[N],
                const uint32_t (&own)[M], bool passes, bool fewer)
   {
      unsigned n = 0, alu0 = 0, alu1 = 0;

      for (uint32_t u : shared) {
         for (uint32_t d : own) {
            result r = NirRun::run(b->impl, u, d);

            EXPECT_EQ(before[n].outputs, r.outputs) << u << " " << d;
            /* The clean-up drops a loop that leaves nothing */
            if (passes) {
               EXPECT_EQ(before[n].passes, r.passes) << u << " " << d;
            }
            alu0 += before[n].alu;
            alu1 += r.alu;
            ++n;
         }
      }

      if (fewer) {
         EXPECT_LT(alu1, alu0);
      }
   }

   nir_builder _b, *b;
   nir_variable *var[4];

   /* A random program may never run the loop made two */
   bool random = false;
};

/* The march: a select a step on a flag read before the loop */
TEST_F(UnswitchLoops, Select)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(9, [&] {
      nir_def *x = work(get(0), 4);
      set(0, nir_bcsel(b, flag, work(x, 3), x));
   });
   outputs();
   EXPECT_TRUE(run());
}

/* The flag's comparison sits in the loop, with its constant */
TEST_F(UnswitchLoops, ComparedInside)
{
   nir_def *u = uniform();
   loop(9, [&] {
      nir_def *x = get(0);
      set(0, nir_bcsel(b, nir_ieq_imm(b, u, 2), work(x, 3), work(x, 1)));
   });
   outputs();
   EXPECT_TRUE(run());
}

/* An if, and values its sides leave */
TEST_F(UnswitchLoops, If)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(5, [&] {
      nir_push_if(b, flag);
      set(0, work(get(0), 3));
      set(1, get(0));
      nir_push_else(b, NULL);
      set(2, work(get(1), 2));
      nir_pop_if(b, NULL);
      set(3, nir_iadd(b, get(3), get(1)));
   });
   outputs();
   EXPECT_TRUE(run());
}

/* The flag and its inverses, by inot and by the other comparison */
TEST_F(UnswitchLoops, Inverse)
{
   nir_def *u = uniform();
   nir_def *is = nir_ieq_imm(b, u, 0), *isnt = nir_ine_imm(b, u, 0);
   loop(5, [&] {
      set(0, nir_bcsel(b, is, work(get(0), 1), get(1)));
      set(1, nir_bcsel(b, isnt, work(get(1), 1), get(2)));
      set(2, nir_bcsel(b, nir_inot(b, is), work(get(2), 1), get(3)));
      set(3, nir_bcsel(b, nir_inot(b, isnt), work(get(3), 1), get(0)));
   });
   outputs();
   EXPECT_TRUE(run());
}

/* The flag is a word too: its value goes in there as well */
TEST_F(UnswitchLoops, FlagAsData)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(5, [&] {
      nir_def *x = nir_iadd(b, get(0), nir_b2i32(b, flag));
      nir_def *both = nir_iand(b, flag, nir_ilt_imm(b, get(1), 0));
      set(0, nir_bcsel(b, flag, work(x, 3), x));
      set(1, nir_bcsel(b, both, work(get(1), 1), nir_iadd_imm(b, get(1), 9)));
   });
   nir_unit_test_output(b, nir_b2i32(b, flag));
   outputs();
   EXPECT_TRUE(run());
}

/* The outer loop is made two, the inner with it */
TEST_F(UnswitchLoops, Nested)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(3, [&] {
      set(1, work(get(1), 2));
      loop(4, [&] {
         set(0, nir_bcsel(b, flag, work(get(0), 2), nir_iadd(b, get(0), get(1))));
      });
      set(2, nir_ixor(b, get(2), get(0)));
   });
   outputs();
   EXPECT_TRUE(run());
   EXPECT_EQ(loops(), 4u);
}

/* The outer loop asks a barrier of all: the inner alone */
TEST_F(UnswitchLoops, Barrier)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(3, [&] {
      nir_barrier(b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      loop(4, [&] {
         set(0, nir_bcsel(b, flag, work(get(0), 2), nir_iadd(b, get(0), get(1))));
      });
      set(1, nir_ixor(b, get(1), get(0)));
   });
   outputs();
   EXPECT_TRUE(run());
   EXPECT_EQ(loops(), 3u);
}

/* Left from several places, with a value of each */
TEST_F(UnswitchLoops, Breaks)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   nir_def *own = varying();
   loop(30, [&] {
      set(0, nir_bcsel(b, flag, work(get(0), 3), nir_iadd(b, get(0), own)));
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, get(0), 7), 3));
      set(1, work(get(0), 1));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      set(2, nir_iadd(b, get(2), get(0)));
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, get(2), 15), 5));
      set(3, get(1));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
   });
   outputs();
   EXPECT_TRUE(run());
}

/* Values that trade places round the loop */
TEST_F(UnswitchLoops, Swap)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(7, [&] {
      nir_def *x = get(0), *y = get(1);
      set(0, y);
      set(1, nir_bcsel(b, flag, work(x, 3), x));
   });
   outputs();
   EXPECT_TRUE(run());
}

/* Each invocation has its own: both loops would run */
TEST_F(UnswitchLoops, Divergent)
{
   nir_def *flag = nir_ine_imm(b, varying(), 0);
   loop(9, [&] { set(0, nir_bcsel(b, flag, work(get(0), 4), get(0))); });
   outputs();
   EXPECT_FALSE(run());
}

/* The same in every invocation, but left by them after different passes */
TEST_F(UnswitchLoops, LeftDivergently)
{
   nir_def *own = varying();
   nir_def *flag = NULL;
   nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "j");
   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *n = nir_load_var(b, i);
      flag = nir_ieq_imm(b, nir_iand_imm(b, n, 1), 1);
      nir_break_if(b, nir_uge(b, n, nir_iand_imm(b, own, 3)));
      nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);
   }
   nir_pop_loop(b, NULL);
   loop(9, [&] { set(0, nir_bcsel(b, flag, work(get(0), 4), get(0))); });
   outputs();
   EXPECT_FALSE(run());
}

/* A texture's handle made in the loop, which a read behind it shares
 * (nir_opt_cse) */
TEST_F(UnswitchLoops, Handle)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   nir_def *h = NULL;
   loop_once_and(6, [&] {
      h = handle(nir_iand_imm(b, get(1), 0xfffff));
      nir_def *x = nir_iadd(b, get(0), read(get(0), h));
      set(0, nir_bcsel(b, flag, work(x, 3), x));
      set(1, nir_iadd_imm(b, get(1), 5));
   });
   set(2, read(get(0), h));
   outputs();
   EXPECT_TRUE(run());
}

/* The same of a loop unrolled, left in two places */
TEST_F(UnswitchLoops, HandleUnrolled)
{
   nir_def *own = varying();
   nir_def *h = NULL;
   loop_once_and(2, [&] {
      h = handle(nir_iand_imm(b, get(1), 0xfffff));
      set(0, nir_iadd(b, get(0), read(get(0), h)));
      nir_break_if(b, nir_ieq(b, nir_iand_imm(b, get(0), 3), own));
      set(1, nir_iadd_imm(b, get(1), 5));
   });
   set(2, read(get(0), h));
   outputs();

   nir_lower_vars_to_ssa(b->shader);
   nir_opt_copy_prop(b->shader);
   nir_opt_dce(b->shader);

   std::vector<result> before;
   for (uint32_t d = 0; d < 4; ++d)
      before.push_back(NirRun::run(b->impl, 0, d));

   EXPECT_TRUE(nir_opt_loop_unroll(b->shader));
   nir_validate_shader(b->shader, "unrolled");
   EXPECT_EQ(loops(), 0u);
   expect_handles("unrolled");

   nir_opt_copy_prop(b->shader);
   nir_opt_remove_phis(b->shader);
   nir_opt_cse(b->shader);
   expect_handles("cleaned");

   for (uint32_t d = 0; d < 4; ++d)
      EXPECT_EQ(before[d].outputs, NirRun::run(b->impl, 0, d).outputs) << d;
}

/* Too little of the loop */
TEST_F(UnswitchLoops, Small)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(9, [&] {
      nir_def *x = work(get(0), 60);
      set(0, nir_bcsel(b, flag, work(x, 1), x));
   });
   outputs();
   EXPECT_FALSE(run());
}

/* Too large to have twice */
TEST_F(UnswitchLoops, Large)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(2, [&] {
      set(0, work(get(0), 300));
      set(0, nir_bcsel(b, flag, work(get(0), 100), get(0)));
   });
   outputs();
   EXPECT_FALSE(run());
}

/* What both sides need stays */
TEST_F(UnswitchLoops, SharedCone)
{
   nir_def *flag = nir_ine_imm(b, uniform(), 0);
   loop(9, [&] {
      nir_def *x = work(get(0), 5);
      set(0, nir_bcsel(b, flag, x, get(1)));
      set(1, x);
   });
   outputs();
   EXPECT_FALSE(run());
}

/* Programs of nested loops, ifs, breaks and selects on flags and data */
TEST_F(UnswitchLoops, Random)
{
   unsigned taken = 0;
   random = true;

   for (unsigned seed = 0; seed < 400 && !HasFailure(); ++seed) {
      if (seed) {
         ralloc_free(b->shader);
         init();
      }
      SCOPED_TRACE(seed);

      std::mt19937 rng(seed);
      auto below = [&](unsigned n) { return (unsigned)(rng() % n); };
      std::vector<nir_def *> flags;
      nir_def *u = uniform(), *u1 = uniform(1), *own = varying();
      flags.push_back(nir_ine_imm(b, u, 0));
      flags.push_back(nir_ieq_imm(b, u, 0));
      flags.push_back(nir_ilt_imm(b, u1, 1));
      flags.push_back(nir_inot(b, flags[2]));

      auto cond = [&]() -> nir_def * {
         switch (below(8)) {
         case 0:
            return nir_ilt_imm(b, get(below(4)), 0);
         case 1:
            return nir_ieq_imm(b, u, 1 + below(2));
         case 2:
            return nir_iand(b, flags[below(4)], nir_ilt_imm(b, own, 2));
         default:
            return flags[below(4)];
         }
      };

      std::function<void(unsigned, bool)> body = [&](unsigned depth,
                                                     bool in_loop) {
         unsigned n = 1 + below(4);
         for (unsigned k = 0; k < n; ++k) {
            unsigned v = below(4);
            switch (below(depth ? 7 : 4)) {
            case 0:
               set(v, nir_iadd(b, work(get(below(4)), 1 + below(2)), own));
               break;
            case 1:
            case 2:
            case 3: {
               nir_def *x = get(below(4)), *y = get(below(4));
               set(v, nir_bcsel(b, cond(), work(x, below(3)), work(y, below(3))));
               break;
            }
            case 4:
               nir_push_if(b, cond());
               body(depth - 1, in_loop);
               if (in_loop && !below(4)) {
                  nir_jump(b, nir_jump_break);
               } else if (below(2)) {
                  nir_push_else(b, NULL);
                  body(depth - 1, in_loop);
               }
               nir_pop_if(b, NULL);
               break;
            default:
               loop(1 + below(4), [&] { body(depth - 1, true); });
               break;
            }
         }
      };

      loop(1 + below(5), [&] { body(3, true); });
      body(2, false);
      outputs();
      taken += run();
   }

   /* The pass has work in most of them */
   EXPECT_GE(taken, 200u);
}
