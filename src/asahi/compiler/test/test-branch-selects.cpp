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
#include "agx_nir_texture.h"
}

#include <gtest/gtest.h>
#include "nir-run.h"

/* agx_nir_branch_selects: each shader is run before and after the pass, for
 * several values of what the draw shares and of what an invocation has alone,
 * and must give the same results in the same order. */
class BranchSelects : public testing::Test {
 protected:
   BranchSelects()
   {
      glsl_type_singleton_init_or_ref();
      init();
   }

   ~BranchSelects()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "branch selects");
      b = &_b;
      own = nir_unit_test_divergent_input(b, 1, 32, .base = 0);
      flag = nir_ine_imm(b, uniform(0), 0);
   }

   nir_def *uniform(unsigned base)
   {
      return nir_unit_test_uniform_input(b, 1, 32, .base = (int)base);
   }

   /* n operations on x */
   nir_def *work(nir_def *x, unsigned n)
   {
      for (unsigned k = 0; k < n; ++k)
         x = k & 1 ? nir_ixor(b, x, nir_imm_int(b, 0x5bd1e995 + k))
                   : nir_iadd_imm(b, x, 0x10001 + 2 * k);
      return x;
   }

   nir_def *load(nir_def *x)
   {
      return nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0x1000), x,
                                   .format = PIPE_FORMAT_R32_UINT);
   }

   void store(nir_def *value, nir_def *x)
   {
      nir_store_agx(b, value, nir_imm_int64(b, 0x1000), x,
                    .format = PIPE_FORMAT_R32_UINT);
   }

   nir_def *texture(nir_def *x, nir_def *y)
   {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);

      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(b, x, y));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
      return &tex->def;
   }

   void output(nir_def *x)
   {
      nir_unit_test_output(b, x);
   }

   unsigned ifs()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl)
         n += nir_block_get_following_if(block) != NULL;
      return n;
   }

   /* The ifs made. took: the instructions run with the flag 0, 1 */
   unsigned run()
   {
      static const uint32_t shared[] = {0, 1, 2, 5};
      static const uint32_t alone[] = {0, 3, 0x80000001};

      nir_validate_shader(b->shader, "before");

      std::vector<NirRun::result> before;
      for (uint32_t u : shared)
         for (uint32_t o : alone)
            before.push_back(NirRun::run(b->impl, u, o));

      unsigned had = ifs();
      bool progress = agx_nir_branch_selects(b->shader);
      nir_validate_shader(b->shader, "branched");
      EXPECT_EQ(progress, ifs() > had);

      unsigned n = 0;
      for (unsigned u = 0; u < ARRAY_SIZE(shared); ++u) {
         for (uint32_t o : alone) {
            NirRun::result r = NirRun::run(b->impl, shared[u], o);

            EXPECT_EQ(before[n].outputs, r.outputs) << shared[u] << " " << o;
            EXPECT_EQ(before[n].passes, r.passes);
            EXPECT_LE(r.alu, before[n].alu);
            EXPECT_LE(r.reads, before[n].reads);
            if (u < 2) {
               saved[u] = before[n].alu - r.alu;
               unread[u] = before[n].reads - r.reads;
            }
            ++n;
         }
      }

      return ifs() - had;
   }

   nir_builder _b, *b;
   nir_def *own, *flag;
   unsigned saved[2], unread[2];
};

TEST_F(BranchSelects, One)
{
   nir_def *x = nir_iadd_imm(b, own, 5);
   output(nir_bcsel(b, flag, work(x, 12), x));
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(saved[0], 13u);
   EXPECT_EQ(saved[1], 1u);
}

TEST_F(BranchSelects, Short)
{
   output(nir_bcsel(b, flag, work(own, 11), own));
   EXPECT_EQ(run(), 0u);
}

/* Three coordinates of two eyes: one if, though none is long alone */
TEST_F(BranchSelects, Together)
{
   nir_def *v[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *x = nir_iadd_imm(b, own, 5 * i);
      v[i] = nir_bcsel(b, flag, x, work(x, 4));
   }
   for (unsigned i = 0; i < 3; ++i)
      output(v[i]);
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(saved[1], 15u);
}

/* An export before the if leaves with the others, from the last block, where
 * alone the register allocator places them */
TEST_F(BranchSelects, Exports)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   nir_export_agx(b, nir_iadd_imm(b, own, 9), .base = 8);
   nir_export_agx(b, nir_iadd_imm(b, own, 11), .base = 12);
   nir_export_agx(b, p, .base = 10);

   ASSERT_TRUE(agx_nir_branch_selects(b->shader));
   nir_validate_shader(b->shader, "branched");
   ASSERT_EQ(ifs(), 1u);

   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_export_agx) {
            EXPECT_EQ(block, nir_impl_last_block(b->impl));
            ++n;
         }
      }
   }
   EXPECT_EQ(n, 3u);
}

/* What two selects share goes with them, what another reads stays */
TEST_F(BranchSelects, Shared)
{
   nir_def *x = work(own, 12), *y = work(own, 5);
   nir_def *p = nir_bcsel(b, flag, work(x, 2), own);
   nir_def *q = nir_bcsel(b, flag, nir_iadd(b, x, y), own);
   output(p);
   output(q);
   output(y);
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(saved[0], 12u + 2 + 1 + 2);
}

/* The second's operands come after the first's reader: its own if, there */
TEST_F(BranchSelects, After)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   output(nir_iadd_imm(b, p, 1));
   nir_def *x = nir_iadd_imm(b, own, 77);
   output(nir_bcsel(b, flag, work(x, 12), x));
   EXPECT_EQ(run(), 2u);
   EXPECT_EQ(saved[0], 26u);
}

/* Two short sides are one long one, not where the second's select is far from
 * the first's reader
 */
TEST_F(BranchSelects, Near)
{
   nir_def *x = work(own, 8), *y = work(own, 8);
   output(nir_bcsel(b, flag, x, own));
   output(nir_bcsel(b, flag, y, own));
   EXPECT_EQ(run(), 1u);
}

TEST_F(BranchSelects, Far)
{
   nir_def *x = work(own, 8), *y = work(own, 8);
   output(nir_bcsel(b, flag, x, own));
   output(work(own, 40));
   output(nir_bcsel(b, flag, y, own));
   EXPECT_EQ(run(), 0u);
}

/* They need the first's result */
TEST_F(BranchSelects, Chained)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   nir_def *x = nir_iadd_imm(b, p, 77);
   nir_def *q = nir_bcsel(b, flag, work(x, 12), x);
   output(q);
   EXPECT_EQ(run(), 2u);
}

/* One select is the other's operand, on its own side and on the wrong one */
TEST_F(BranchSelects, Nested)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   nir_def *q = nir_bcsel(b, flag, work(p, 3), nir_iadd_imm(b, p, 1));
   nir_def *r = nir_bcsel(b, flag, q, p);
   output(r);
   EXPECT_EQ(run(), 1u);
}

/* A component of a vector */
TEST_F(BranchSelects, Vector)
{
   nir_def *v = nir_vec3(b, own, nir_iadd_imm(b, own, 1), nir_iadd_imm(b, own, 2));
   nir_def *p = nir_bcsel(b, flag, work(nir_channel(b, v, 1), 12),
                          nir_channel(b, v, 2));
   nir_def *q = nir_bcsel(b, flag, nir_channel(b, v, 0), p);
   nir_opt_copy_prop(b->shader);
   output(p);
   output(q);
   EXPECT_EQ(run(), 1u);
}

/* Each invocation has its own flag */
TEST_F(BranchSelects, Divergent)
{
   nir_def *mine = nir_ine_imm(b, own, 0);
   output(nir_bcsel(b, mine, work(own, 20), own));
   EXPECT_EQ(run(), 0u);
}

/* A texture is a long side alone, and its coordinates go with it */
TEST_F(BranchSelects, Texture)
{
   nir_def *t = texture(nir_iadd_imm(b, own, 1), nir_iadd_imm(b, own, 2));
   nir_def *l = load(nir_iadd_imm(b, own, 3));
   output(nir_bcsel(b, flag, nir_iadd(b, nir_channel(b, t, 2), l), own));
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(unread[0], 2u);
   EXPECT_EQ(unread[1], 0u);
   EXPECT_EQ(saved[0], 7u);
}

/* Its coordinate is another select of the flag's */
TEST_F(BranchSelects, TextureOfASelect)
{
   nir_def *p = nir_bcsel(b, flag, nir_iadd_imm(b, own, 1), own);
   nir_def *t = texture(p, p), *u = texture(p, own);
   output(nir_bcsel(b, flag, work(nir_channel(b, t, 1), 4),
                    nir_channel(b, u, 3)));
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(unread[0], 1u);
   EXPECT_EQ(unread[1], 1u);
}

/* A texture stays behind an output */
TEST_F(BranchSelects, TexturePastAnOutput)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   output(p);
   nir_def *t = texture(nir_iadd_imm(b, own, 3), own);
   output(nir_channel(b, t, 0));
   EXPECT_EQ(run(), 1u);
   EXPECT_NE(nir_def_block(t), nir_start_block(b->impl));
}

/* One after the if issues before it, unless it needs it */
TEST_F(BranchSelects, TexturesAbove)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   nir_def *x = nir_iadd_imm(b, p, 1);
   nir_def *t = texture(nir_iadd_imm(b, own, 3), own);
   nir_def *u = texture(x, own);
   output(nir_iadd(b, nir_channel(b, t, 0), nir_channel(b, u, 0)));
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(nir_def_block(t), nir_start_block(b->impl));
   EXPECT_NE(nir_def_block(u), nir_start_block(b->impl));
}

/* A bounds check's: the side that reads is the one that runs */
TEST_F(BranchSelects, CheckedReads)
{
   nir_def *t = texture(own, own);
   nir_instr_as_tex(nir_def_instr(t))->backend_flags = AGX_TEXTURE_FLAG_CHECKED;
   nir_def *zero = nir_imm_int(b, 0);

   output(nir_bcsel(b, flag, nir_channel(b, t, 0), own));
   output(nir_bcsel(b, nir_ine_imm(b, uniform(1), 0), load(work(own, 12)), zero));
   nir_opt_copy_prop(b->shader);
   EXPECT_EQ(run(), 0u);
}

/* The same read under a flag of the shader's own */
TEST_F(BranchSelects, CheckedReadInASide)
{
   nir_def *valid = nir_ine_imm(b, uniform(1), 0);
   nir_def *t = texture(own, own);
   nir_instr_as_tex(nir_def_instr(t))->backend_flags = AGX_TEXTURE_FLAG_CHECKED;
   nir_def *x = nir_bcsel(b, valid, nir_channel(b, t, 0), nir_imm_int(b, 0));

   output(nir_bcsel(b, flag, work(x, 4), own));
   nir_opt_copy_prop(b->shader);
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(unread[0], 1u);
}

/* Not past a store: the if stands at the first reader, before it or after */
TEST_F(BranchSelects, ReadBeforeAStore)
{
   nir_def *t = load(own);
   nir_def *p = nir_bcsel(b, flag, work(t, 12), own);
   store(own, own);
   output(p);
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(unread[0], 0u);
   EXPECT_EQ(saved[0], 13u);
}

TEST_F(BranchSelects, ReadAfterAStore)
{
   store(own, own);
   nir_def *t = load(own);
   nir_def *p = nir_bcsel(b, flag, work(t, 12), own);
   output(p);
   store(nir_imm_int(b, 7), own);
   EXPECT_EQ(run(), 1u);
   EXPECT_EQ(unread[0], 1u);
}

/* One after a store that the first's reader stands before */
TEST_F(BranchSelects, ReadPastAStore)
{
   nir_def *p = nir_bcsel(b, flag, work(own, 12), own);
   store(p, own);
   nir_def *t = load(own);
   output(nir_bcsel(b, flag, nir_iadd(b, t, work(own, 12)), own));
   EXPECT_EQ(run(), 2u);
   EXPECT_EQ(unread[0], 1u);
}

/* Programs of selects on flags and data, in loops and ifs too */
TEST_F(BranchSelects, Random)
{
   unsigned made = 0;

   for (unsigned seed = 0; seed < 600 && !HasFailure(); ++seed) {
      if (seed) {
         ralloc_free(b->shader);
         init();
      }
      SCOPED_TRACE(seed);

      std::mt19937 rng(seed);
      auto below = [&](unsigned n) { return (unsigned)(rng() % n); };
      nir_def *flags[] = {flag, nir_ieq_imm(b, uniform(0), 0),
                          nir_ilt_imm(b, uniform(1), 1),
                          nir_ilt_imm(b, own, 2)};
      nir_variable *var[3];
      for (nir_variable *&v : var) {
         v = nir_local_variable_create(b->impl, glsl_uint_type(), "v");
         nir_store_var(b, v, own, 1);
      }

      std::function<void(unsigned)> body = [&](unsigned depth) {
         std::vector<nir_def *> v;
         for (nir_variable *x : var)
            v.push_back(nir_load_var(b, x));

         unsigned n = 4 + below(16);
         for (unsigned k = 0; k < n; ++k) {
            nir_def *x = v[below(v.size())], *y = v[below(v.size())];
            switch (below(11)) {
            case 0:
               output(x);
               break;
            case 1:
            case 2:
               v.push_back(work(x, 1 + below(12)));
               break;
            case 3:
               v.push_back(nir_iadd(b, x, y));
               break;
            case 4:
               v.push_back(nir_channel(b, nir_vec2(b, x, y), below(2)));
               break;
            case 5:
               v.push_back(load(x));
               break;
            case 6:
               v.push_back(nir_channel(b, texture(x, y), below(4)));
               break;
            case 7:
               if (below(2))
                  store(x, y);
               break;
            default:
               v.push_back(nir_bcsel(b, flags[below(4)], work(x, below(18)),
                                     below(2) ? y : work(y, below(18))));
               break;
            }
         }

         for (nir_variable *x : var)
            nir_store_var(b, x, v[v.size() - 1 - below(MIN2(v.size(), 6))], 1);

         if (!depth)
            return;

         if (below(2)) {
            nir_push_if(b, flags[below(4)]);
            body(depth - 1);
            nir_pop_if(b, NULL);
         } else {
            nir_variable *i =
               nir_local_variable_create(b->impl, glsl_uint_type(), "i");
            nir_store_var(b, i, nir_imm_int(b, 0), 1);
            nir_push_loop(b);
            nir_break_if(b, nir_uge_imm(b, nir_load_var(b, i), 1 + below(4)));
            body(depth - 1);
            nir_store_var(b, i, nir_iadd_imm(b, nir_load_var(b, i), 1), 1);
            nir_pop_loop(b, NULL);
         }

         body(depth - 1);
      };

      body(2);
      nir_lower_vars_to_ssa(b->shader);
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
      made += run() > 0;
   }

   EXPECT_GE(made, 300u);
}
