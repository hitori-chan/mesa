/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <algorithm>
#include <set>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/sparse_bitset.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "nir-emit.h"
#include "nir-random.h"
#include "nir-run.h"

/* agx_nir_remake_past_rays: each shader is run before and after the pass, for
 * several inputs, and must give the same results, with the roundings that the
 * backend leaves out too; and what lives over its rays is counted apart from
 * the pass. */

static bool
is_op(nir_instr *instr, nir_intrinsic_op op)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == op;
}

static bool
is_ray(nir_instr *instr)
{
   return is_op(instr, nir_intrinsic_intersect_ray_agx) ||
          is_op(instr, nir_intrinsic_continue_ray_agx);
}

static bool
is_free(nir_instr *instr)
{
   return instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          is_op(instr, nir_intrinsic_load_preamble);
}

/* The values live over each ray, constants and uniforms aside */
static std::vector<std::vector<nir_def *>>
held(nir_shader *s)
{
   std::vector<std::vector<nir_def *>> r;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   nir_index_ssa_defs(impl);
   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_live_defs);

   std::vector<nir_def *> defs(impl->ssa_alloc);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   nir_foreach_block(block, impl) {
      std::vector<std::vector<nir_def *>> here;
      std::set<nir_def *> live;
      auto read = [&](nir_src *src) {
         live.insert(src->ssa);
         return true;
      };

      for (nir_def *def : defs) {
         if (def && u_sparse_bitset_test(&block->live_out, def->index))
            live.insert(def);
      }

      if (nir_block_get_following_if(block))
         read(&nir_block_get_following_if(block)->condition);

      nir_foreach_instr_reverse(instr, block) {
         if (is_ray(instr)) {
            here.push_back({});
            for (nir_def *def : live) {
               if (!is_free(nir_def_instr(def)))
                  here.back().push_back(def);
            }
         }

         if (instr->type == nir_instr_type_phi)
            break;

         live.erase(nir_instr_def(instr));
         nir_foreach_src(
            instr,
            [](nir_src *src, void *f) {
               return (*(decltype(read) *)f)(src);
            },
            &read);
      }

      r.insert(r.end(), here.rbegin(), here.rend());
   }
   return r;
}

static unsigned
halves(const std::vector<nir_def *> &live)
{
   unsigned n = 0;
   for (nir_def *def : live)
      n += def->num_components * DIV_ROUND_UP(def->bit_size, 16);
   return n;
}

static void
expect_same(nir_shader *before, nir_shader *after)
{
   static const uint32_t in[] = {0, 1, 2, 5, 7, 8, 1000, 0x7fffffff, 0xfffffffd};

   for (uint32_t own : in) {
      for (uint32_t shared : {0u, 0x40490fdbu}) {
         for (bool folds : {false, true}) {
            auto a = NirRun::run(nir_shader_get_entrypoint(before), shared, own,
                                 ~0, 500, folds);
            auto b = NirRun::run(nir_shader_get_entrypoint(after), shared, own,
                                 ~0, 500, folds);

            ASSERT_EQ(a.endless, b.endless) << own;
            EXPECT_EQ(a.outputs, b.outputs) << own << " " << folds;
         }
      }
   }
}

class RemakePastRays : public testing::Test {
 protected:
   RemakePastRays()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "remake past rays");
      b = &_b;
      own = nir_unit_test_divergent_input(b, 1, 32, .base = 0);
   }

   ~RemakePastRays()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   nir_def *place()
   {
      return nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   }

   nir_def *uniform(int n)
   {
      return nir_load_preamble(b, 1, 32, .base = n);
   }

   /* n operations on x */
   nir_def *work(nir_def *x, int n)
   {
      for (int k = 0; k < n; ++k)
         x = k & 1 ? nir_ixor(b, x, uniform(k))
                   : nir_iadd_imm(b, x, 0x10001 + 2 * k);
      return x;
   }

   void ray()
   {
      nir_def *z = nir_imm_int(b, 0);
      nir_intersect_ray_agx(b, nir_imm_int64(b, 0), z, z, z, z, z);
   }

   void out(nir_def *x)
   {
      nir_unit_test_output(b, x);
   }

   /* The pass, and what each ray holds after it */
   std::vector<unsigned> run(bool expect = true, unsigned least = 0)
   {
      nir_validate_shader(b->shader, "before");
      nir_shader *before = nir_shader_clone(NULL, b->shader);
      std::vector<unsigned> was, is;
      for (auto &r : held(b->shader))
         was.push_back(halves(r));

      EXPECT_EQ(agx_nir_remake_past_rays(b->shader, least, &most, &left),
                expect);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "after");
      for (auto &r : held(b->shader))
         is.push_back(halves(r));

      /* The ray that gains most is told of */
      EXPECT_EQ(was.size(), is.size());
      unsigned gain = 0;
      for (unsigned i = 0; i < is.size(); ++i)
         gain = MAX2(gain, was[i] - is[i]);
      EXPECT_EQ(most - left, gain);
      EXPECT_EQ(gain > 0, expect);
      EXPECT_EQ(most > 0, expect);
      expect_same(before, b->shader);

      /* A copy is emitted as what it is one of */
      NirEmit::ops one = NirEmit::count(before);
      ops = NirEmit::count(b->shader, most);
      for (auto &op : ops)
         EXPECT_TRUE(one.count(op.first)) << op.first;
      ralloc_free(before);
      return is;
   }

   unsigned alu(uint32_t in = 5)
   {
      return NirRun::run(nir_shader_get_entrypoint(b->shader), 0, in).alu;
   }

   nir_builder _b, *b;
   nir_def *own;

   /* Of the last run: what the pass tells, and what the backend emits */
   unsigned most = 0, left = 0;
   NirEmit::ops ops;
};

typedef std::vector<unsigned> halves_at;

TEST_F(RemakePastRays, MakesAValueAgainBehindTheRay)
{
   nir_def *a = work(place(), 6);
   out(a);
   ray();
   out(a);

   EXPECT_EQ(run(), halves_at({0}));
}

TEST_F(RemakePastRays, HoldsWhatMemoryGave)
{
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *a = work(place(), 3);
   ray();
   out(nir_iadd(b, read, a));

   EXPECT_EQ(run(), halves_at({2}));
}

/* From what is held anyway, and only from that: two values of one read are left
 * as one where the read is needed too, and stay where they alone need it */
TEST_F(RemakePastRays, HoldsNothingForACopy)
{
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *x = work(read, 1), *y = work(nir_ineg(b, read), 1);
   ray();
   out(x);
   out(y);
   EXPECT_EQ(run(false), halves_at({4}));

   out(read);
   EXPECT_EQ(run(), halves_at({2}));
}

/* The value of the read crosses the second ray alone, where the read is held;
 * the other crosses both, and its own source the first alone */
TEST_F(RemakePastRays, AsksForEachRayTheValueCrosses)
{
   nir_def *x = work(own, 1);
   ray();
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *y = work(read, 1);
   ray();
   out(x);
   out(y);
   out(read);

   EXPECT_EQ(run(), halves_at({4, 4}));
}

TEST_F(RemakePastRays, HoldsAValueWhoseSourceEndsBeforeTheLastRay)
{
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *x = work(read, 2);
   ray();
   out(read);
   ray();
   out(x);

   EXPECT_EQ(run(false), halves_at({4, 2}));
}

/* A copy past the if would keep the read where nothing else does */
TEST_F(RemakePastRays, HoldsAValueWhoseSourceWouldLiveLonger)
{
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), place());
   nir_def *x = nir_iadd_imm(b, read, 5);
   ray();
   out(read);
   nir_push_if(b, nir_ieq_imm(b, uniform(0), 0));
   out(nir_imm_int(b, 1));
   nir_pop_if(b, NULL);
   out(x);

   EXPECT_EQ(run(false), halves_at({4}));
}

TEST_F(RemakePastRays, ARayInALoop)
{
   nir_def *a = work(place(), 5), *c = work(place(), 3);
   nir_variable *n = nir_local_variable_create(b->impl, glsl_uint_type(), "n");
   nir_store_var(b, n, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   nir_def *i = nir_load_var(b, n);

   /* Read before the ray, but from the second pass on behind it */
   out(nir_iadd(b, a, i));
   nir_break_if(b, nir_uge_imm(b, i, 3));
   ray();
   out(c);
   nir_store_var(b, n, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, NULL);
   out(a);
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_dce(b->shader);

   EXPECT_EQ(run(), halves_at({2}));
}

/* The lanes that trace and those that do not read one value behind the if, by a
 * phi and by the next if's condition */
TEST_F(RemakePastRays, ARayUnderAnIf)
{
   nir_def *a = work(place(), 5), *c = work(place(), 3);
   nir_def *cond = nir_ine_imm(b, nir_iand_imm(b, place(), 1), 0);
   nir_def *more = nir_ult_imm(b, a, 0x20000);

   nir_push_if(b, cond);
   ray();
   nir_push_else(b, NULL);
   nir_def *other = nir_ineg(b, a);
   nir_pop_if(b, NULL);
   out(nir_if_phi(b, c, other));

   nir_push_if(b, more);
   out(a);
   nir_pop_if(b, NULL);

   EXPECT_EQ(run(), halves_at({0}));
}

/* Rounded once or twice: a copy of both would be another value */
TEST_F(RemakePastRays, KeepsAValueNarrowedFromACopy)
{
   nir_def *sum = nir_fadd(b, uniform(1), nir_u2f32(b, place()));
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *half = nir_f2f16(b, sum), *other = nir_f2f16(b, read);
   out(sum);
   ray();
   out(nir_u2u32(b, half));
   out(nir_u2u32(b, other));
   out(read);

   EXPECT_EQ(run(), halves_at({3}));
}

/* The same where the chain has the source already */
TEST_F(RemakePastRays, KeepsAValueWithBothRoundings)
{
   nir_def *sum = nir_fadd(b, uniform(1), nir_u2f32(b, place()));
   nir_def *x = nir_fadd(b, sum, nir_f2f32(b, nir_f2f16(b, sum)));
   ray();
   out(x);

   EXPECT_EQ(run(false), halves_at({2}));
}

/* What is made again behind the second ray reads a copy by then */
TEST_F(RemakePastRays, MakesAReaderOfACopyAgain)
{
   nir_def *v = work(place(), 2);
   out(v);
   ray();
   nir_def *h = work(v, 3);
   out(h);
   ray();
   out(h);

   EXPECT_EQ(run(), halves_at({0, 0}));
}

/* The backend folds a conversion into a source that nothing else reads: of a
 * value with other readers, a copy for the conversion alone would be rounded
 * once, not twice */
TEST_F(RemakePastRays, HoldsAValueNarrowedBehindTheRay)
{
   nir_def *sum = nir_fadd(b, uniform(1), nir_u2f32(b, place()));
   out(sum);
   ray();
   out(nir_u2u32(b, nir_f2f16(b, sum)));

   EXPECT_EQ(run(false), halves_at({2}));
}

/* And so would the value itself, with its other reader made again elsewhere */
TEST_F(RemakePastRays, HoldsWhatIsMadeOfANarrowedValue)
{
   nir_def *sum = nir_fadd(b, uniform(1), nir_u2f32(b, place()));
   nir_def *x = nir_fmul_imm(b, sum, 3.0);
   out(nir_u2u32(b, nir_f2f16(b, sum)));
   ray();
   out(x);

   EXPECT_EQ(run(false), halves_at({2}));
}

/* With no other reader both are folded, the value and its copy */
TEST_F(RemakePastRays, MakesAValueAgainForAConversionAlone)
{
   nir_def *sum = nir_fadd(b, uniform(1), nir_u2f32(b, place()));
   ray();
   out(nir_u2u32(b, nir_f2f16(b, sum)));

   EXPECT_EQ(run(), halves_at({0}));
}

/* As the conversion folds through a saturate that has other readers itself */
TEST_F(RemakePastRays, HoldsAValueNarrowedThroughASaturate)
{
   nir_def *v = nir_ffma(b, uniform(1), nir_u2f32(b, place()), uniform(2));
   nir_def *h = nir_u2u32(b, nir_f2f16(b, nir_fsat(b, v)));
   out(v);
   out(h);
   ray();
   out(h);

   EXPECT_EQ(run(false), halves_at({2}));
}

/* sqrt(x) + c has one rounding where the root has no other reader, else two
 * (agx_try_sqrt_add) */
TEST_F(RemakePastRays, HoldsASumOfARootReadTwice)
{
   nir_def *root = nir_fsqrt(b, nir_u2f32(b, place()));
   nir_def *sum = nir_fadd(b, root, uniform(1));
   out(root);
   out(sum);
   ray();
   out(sum);

   EXPECT_EQ(run(false), halves_at({2}));
}

TEST_F(RemakePastRays, HoldsASumOfANegatedRootReadTwice)
{
   nir_def *root = nir_fsqrt(b, nir_u2f32(b, place()));
   nir_def *neg = nir_fneg(b, root);
   nir_def *sum = nir_fadd(b, neg, uniform(1));
   nir_def *other = nir_fsqrt(b, nir_u2f32(b, nir_iadd_imm(b, place(), 1)));
   nir_def *other_sum = nir_fadd(b, nir_fneg(b, other), uniform(1));
   out(neg);
   out(sum);
   out(other);
   out(other_sum);
   ray();
   out(sum);
   out(other_sum);

   EXPECT_EQ(run(false), halves_at({4}));
}

/* Of a root that the sum alone reads, one rounding both times */
TEST_F(RemakePastRays, MakesASumOfItsOwnRootAgain)
{
   nir_def *root = nir_fsqrt(b, nir_u2f32(b, place()));
   nir_def *sum = nir_fadd(b, root, uniform(1));
   out(sum);
   ray();
   out(sum);

   EXPECT_EQ(run(), halves_at({0}));
   EXPECT_EQ(ops["ffma.32"], 2u);
   EXPECT_EQ(ops.count("fadd.32"), 0u);
}

/* A root that is held anyway would have two readers then, the sum and its
 * copy: the sum is held as well */
TEST_F(RemakePastRays, GivesARootNoSecondSum)
{
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *root = nir_fsqrt(b, read);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *sum = nir_fadd(b, root, uniform(1));
      out(sum);
      ray();
      out(sum);
      nir_break_if(b, nir_ine_imm(b, own, 0));
   }
   nir_pop_loop(b, loop);

   run(false);
}

/* As a derivative takes the conversion of its one reader, and is held */
TEST_F(RemakePastRays, GivesADerivativeNoSecondConversion)
{
   nir_def *d = nir_ddx_coarse(b, nir_u2f32(b, place()));

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *h = nir_u2u32(b, nir_f2f16(b, d));
      out(h);
      ray();
      out(h);
      nir_break_if(b, nir_ine_imm(b, own, 0));
   }
   nir_pop_loop(b, loop);

   run(false);
}

/* The original and the copy in the ray's own block: the backend merges equal
 * instructions of a block, but not over the ray */
TEST_F(RemakePastRays, TheBackendKeepsTheCopy)
{
   nir_def *a = nir_fmul(b, nir_u2f32(b, place()), uniform(1));
   out(a);
   ray();
   out(a);

   EXPECT_EQ(run(), halves_at({0}));
   EXPECT_EQ(ops["fmul.32"], 2u);
   EXPECT_EQ(NirEmit::count(b->shader)["fmul.32"], 1u);
}

/* Constants and uniforms are read in place anyway */
TEST_F(RemakePastRays, AConstantIsNoGain)
{
   nir_def *read = nir_load_constant_agx(b, 1, 32, nir_imm_int64(b, 0), own);
   nir_def *k = nir_imm_int(b, 12345);
   out(nir_iadd(b, read, k));
   ray();
   out(nir_iadd(b, read, nir_iadd(b, uniform(1), k)));

   EXPECT_EQ(run(false), halves_at({2}));
}

TEST_F(RemakePastRays, LeavesAShaderThatHoldsLittle)
{
   nir_def *a = work(place(), 6);
   ray();
   out(a);

   EXPECT_EQ(run(false, 3), halves_at({2}));
   EXPECT_EQ(run(true, 2), halves_at({0}));
}

/* A copy for a loop that has no ray stands before it, once */
TEST_F(RemakePastRays, OneCopyForALoop)
{
   nir_def *a = work(place(), 6);
   ray();
   nir_variable *n = nir_local_variable_create(b->impl, glsl_uint_type(), "n");
   nir_store_var(b, n, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   nir_def *at = nir_load_var(b, n);
   nir_break_if(b, nir_uge_imm(b, at, 50));
   out(nir_iadd(b, a, at));
   nir_store_var(b, n, nir_iadd_imm(b, at, 1), 1);
   nir_pop_loop(b, NULL);
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_dce(b->shader);

   unsigned was = alu();
   EXPECT_EQ(run(), halves_at({0}));
   EXPECT_LE(alu(), was + 7);
}

/* The copy before the loop is not one for the loop's own reader, which would
 * hold it over the loop's ray */
TEST_F(RemakePastRays, ACopyBeforeALoopStaysThere)
{
   nir_def *a = work(place(), 6);
   ray();
   out(a);
   nir_variable *n = nir_local_variable_create(b->impl, glsl_uint_type(), "n");
   nir_store_var(b, n, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   nir_def *i = nir_load_var(b, n);
   out(nir_iadd(b, a, i));
   nir_break_if(b, nir_uge_imm(b, i, 3));
   ray();
   nir_store_var(b, n, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, NULL);
   nir_lower_vars_to_ssa(b->shader);
   nir_opt_dce(b->shader);

   EXPECT_EQ(run(), halves_at({0, 2}));
}

/* One copy for the blocks that it dominates, until the next ray */
TEST_F(RemakePastRays, SharesACopyUntilTheNextRay)
{
   nir_def *a = work(place(), 6);
   ray();
   out(a);
   nir_push_if(b, nir_ine_imm(b, own, 0));
   out(nir_ineg(b, a));
   nir_pop_if(b, NULL);
   out(nir_inot(b, a));

   unsigned was = alu();
   ray();
   out(a);

   /* The channel and the six; the first holds what the if asks */
   EXPECT_EQ(run(), halves_at({2, 0}));
   EXPECT_EQ(alu(), was + 7);
}

/* A chain of more than twelve instructions costs too much */
TEST_F(RemakePastRays, HoldsALongChain)
{
   nir_def *a = work(own, 0), *c = work(place(), 10), *d = work(place(), 20);
   ray();
   out(a);
   out(c);
   out(d);

   EXPECT_EQ(run(), halves_at({4}));
}

/* Random loops with rays in and round them, and values of the invocation's
 * place read all over */
class RandomRays : public RandomLoop {
 public:
   RandomRays(unsigned seed) : RandomLoop(seed, &agx_nir_options)
   {
   }

 protected:
   void ray()
   {
      nir_def *z = nir_imm_int(b, 0);
      if (chance(70))
         nir_intersect_ray_agx(b, nir_imm_int64(b, 0), z, z, z, z, z);
      else
         nir_continue_ray_agx(b, z);
   }

   /* Floats that read each other, some more than once, and as bits what one is
    * at fewer bits, or itself */
   nir_def *float_value(nir_def *x)
   {
      std::vector<nir_def *> f = {nir_u2f32(b, x),
                                  nir_load_preamble(b, 1, 32, .base = 1)};
      auto one = [&]() {
         return f[chance(60) ? f.size() - 1 : pick(f.size())];
      };

      for (unsigned n = 2 + pick(5); n; --n) {
         nir_def *y = one();

         switch (pick(6)) {
         case 0:
            f.push_back(nir_fmul(b, y, one()));
            break;
         case 1:
            f.push_back(nir_fsqrt(b, y));
            break;
         case 2:
            f.push_back(nir_fneg(b, y));
            break;
         case 3:
            f.push_back(nir_fsat(b, y));
            break;
         default:
            f.push_back(nir_fadd(b, y, one()));
         }
      }

      /* Another value of these is read elsewhere */
      if (chance(50))
         set(pick(NR), one());

      return chance(50) ? nir_u2u32(b, nir_f2f16(b, one())) : one();
   }

   nir_def *own_value() override
   {
      nir_def *x = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
      if (chance(40))
         return float_value(x);

      unsigned n = 1 + pick(3);

      for (unsigned k = 0; k < n; ++k) {
         nir_def *y = chance(40) ? nir_load_preamble(b, 1, 32, .base = int(pick(4)))
                      : chance(50) ? any()
                                   : nir_imm_int(b, pick(9));
         x = chance(50) ? nir_iadd(b, x, y) : nir_ixor(b, nir_ishl_imm(b, x, 1), y);
      }
      return x;
   }

   void middle() override
   {
      for (unsigned n = 1 + pick(3); n; --n) {
         statements(1 + pick(3), true, 1);

         bool under = chance(40);
         if (under)
            nir_push_if(b, condition(true));
         ray();
         if (chance(50))
            statements(1, true, 0);
         if (under)
            nir_pop_if(b, NULL);

         statements(1 + pick(3), true, 1);
      }
   }
};

TEST(RemakePastRaysRandom, KeepsEveryResultAndHoldsNoMore)
{
   glsl_type_singleton_init_or_ref();
   unsigned made = 0, was_held = 0, is_held = 0;

   for (unsigned seed = 0; seed < 600 && !testing::Test::HasFailure();
        ++seed) {
      RandomRays r(seed);
      r.build();

      nir_shader *before = nir_shader_clone(NULL, r.b->shader);
      auto was = held(r.b->shader);
      std::vector<unsigned> was_halves;
      for (auto &x : was)
         was_halves.push_back(halves(x));

      unsigned most = 0, left = 0;
      made += agx_nir_remake_past_rays(r.b->shader, 0, &most, &left);
      nir_opt_dce(r.b->shader);
      nir_validate_shader(r.b->shader, "after");

      auto is = held(r.b->shader);
      ASSERT_EQ(was.size(), is.size()) << seed;
      for (unsigned i = 0; i < is.size(); ++i) {
         EXPECT_LE(halves(is[i]), was_halves[i]) << seed;
         was_held += was_halves[i];
         is_held += halves(is[i]);
      }

      if (testing::Test::HasFailure()) {
         nir_print_shader(before, stdout);
         nir_print_shader(r.b->shader, stdout);
      }

      SCOPED_TRACE(seed);
      expect_same(before, r.b->shader);
      ralloc_free(before);
   }

   printf("%u of 600 changed, %u halves held before and %u after\n", made,
          was_held, is_held);
   EXPECT_GT(made, 200);
   EXPECT_LT(is_held, was_held);
   glsl_type_singleton_decref();
}
