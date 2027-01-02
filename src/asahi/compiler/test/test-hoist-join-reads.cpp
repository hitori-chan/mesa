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

/* agx_nir_hoist_join_reads: each shader is run before and after the pass, for
 * several inputs, and must give the same results from the same number of reads
 * on every path. */
class HoistJoinReads : public testing::Test {
 protected:
   HoistJoinReads()
   {
      glsl_type_singleton_init_or_ref();
      init();
   }

   ~HoistJoinReads()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void init()
   {
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "hoist join reads");
      b = &_b;
      own = nir_unit_test_divergent_input(b, 1, 32, .base = 0);
      sum = nir_imm_int(b, 0);
   }

   /* n operations on x */
   nir_def *work(nir_def *x, unsigned n)
   {
      for (unsigned k = 0; k < n; ++k)
         x = k & 1 ? nir_ixor(b, x, nir_imm_int(b, 0x5bd1e995 + k))
                   : nir_iadd_imm(b, x, 0x10001 + 2 * k);
      return x;
   }

   /* A texel of n channels, all of them read, of the texture bound or of one by
    * its handle
    */
   nir_def *read(nir_def *x, unsigned y, unsigned n = 1, nir_def *handle = NULL)
   {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, handle ? 3 : 2);

      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_vec2(b, x, nir_imm_int(b, y)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
      if (handle)
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);

      nir_def *v = nir_channel(b, &tex->def, 0);
      for (unsigned c = 1; c < n; ++c)
         v = nir_iadd(b, v, nir_channel(b, &tex->def, c));
      return v;
   }

   static constexpr enum gl_access_qualifier PLAIN =
      (enum gl_access_qualifier)0;

   /* A texel of a storage image */
   nir_def *load(nir_def *x, unsigned y, enum gl_access_qualifier access)
   {
      nir_def *zero = nir_imm_int(b, 0);
      return nir_bindless_image_load(
         b, 1, 32, nir_imm_int(b, 0x40),
         nir_vec4(b, x, nir_imm_int(b, y), zero, zero), zero, zero,
         .image_dim = GLSL_SAMPLER_DIM_2D, .access = access,
         .dest_type = nir_type_uint32);
   }

   /* The handle of entry i of a table at a 64-bit base (hk past 64K entries) */
   nir_def *handle(nir_def *i)
   {
      nir_def *base = nir_pack_64_2x32_split(b, own, nir_imm_int(b, 0x15));
      return nir_bindless_image_base_agx(b, i, base);
   }

   void store(nir_def *value, nir_def *x)
   {
      nir_store_agx(b, value, nir_imm_int64(b, 0x1000), x,
                    .format = PIPE_FORMAT_R32_UINT);
   }

   /* if (bit of x) sum += body() */
   void when(nir_def *x, unsigned bit, std::function<nir_def *()> body)
   {
      nir_def *before = sum;
      nir_push_if(b, nir_test_mask(b, x, 1u << bit));
      nir_def *then = nir_iadd(b, sum, body());
      nir_pop_if(b, NULL);
      sum = nir_if_phi(b, then, before);
   }

   /* A filter's tap: what weighs it, then its colour behind an if */
   void tap(unsigned i)
   {
      nir_def *x = nir_iadd_imm(b, own, i);
      nir_def *n = read(x, 10 * i), *z = read(x, 10 * i + 1);
      when(nir_iadd(b, n, z), i % 3, [&] { return read(x, 10 * i + 2, 3); });
   }

   /* The reads of each block, in order; empty blocks left out */
   std::vector<unsigned> layout()
   {
      std::vector<unsigned> v;
      nir_foreach_block(block, b->impl) {
         unsigned n = 0;
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_tex ||
                 (instr->type == nir_instr_type_intrinsic &&
                  nir_instr_as_intrinsic(instr)->intrinsic ==
                     nir_intrinsic_bindless_image_load);
         if (n)
            v.push_back(n);
      }
      return v;
   }

   std::vector<NirRun::result> results()
   {
      std::vector<NirRun::result> v;
      for (uint32_t o = 0; o < 24; ++o)
         v.push_back(NirRun::run(b->impl, o * 7, o * 0x01000193));
      return v;
   }

   bool run()
   {
      nir_unit_test_output(b, sum);
      /* As the driver: a channel of a read is read, not copied */
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "before");

      std::vector<NirRun::result> before = results();
      std::vector<unsigned> was = layout();
      /* As NIR_PASS: a pass that changed something tells every function */
      nir_metadata_set_validation_flag(b->shader);
      bool progress = agx_nir_hoist_join_reads(b->shader);
      if (progress)
         nir_metadata_check_validation_flag(b->shader);
      nir_validate_shader(b->shader, "hoisted");
      std::vector<NirRun::result> after = results();

      for (unsigned i = 0; i < before.size(); ++i) {
         EXPECT_EQ(before[i].outputs, after[i].outputs) << i;
         EXPECT_EQ(before[i].reads, after[i].reads) << i;
         EXPECT_EQ(before[i].alu, after[i].alu) << i;
      }

      if (!progress) {
         EXPECT_EQ(was, layout());
      }

      return progress;
   }

   typedef std::vector<unsigned> V;

   nir_builder _b, *b;
   nir_def *own, *sum;
};

/* Each tap's two reads go over one if, no further */
TEST_F(HoistJoinReads, Taps)
{
   for (unsigned i = 0; i < 4; ++i)
      tap(i);

   EXPECT_EQ(layout(), (V{2, 1, 2, 1, 2, 1, 2, 1}));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{4, 1, 2, 1, 2, 1, 1}));
}

/* The if makes the coordinate */
TEST_F(HoistJoinReads, FromPhi)
{
   when(own, 0, [&] { return read(own, 1); });
   sum = nir_iadd(b, sum, read(nir_iadd_imm(b, sum, 1), 2));
   EXPECT_FALSE(run());
}

/* A read that needs a moved one stays, and those behind it */
TEST_F(HoistJoinReads, FromRead)
{
   when(own, 0, [&] { return read(own, 1); });
   nir_def *n = read(own, 2);
   nir_def *m = read(n, 3);
   sum = nir_iadd(b, sum, nir_iadd(b, m, read(own, 4)));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{1, 1, 2}));
}

/* A read in the if's way: what it stores, the read behind may see */
TEST_F(HoistJoinReads, StoreInside)
{
   when(own, 0, [&] {
      nir_def *v = read(own, 1);
      store(v, own);
      return v;
   });
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_FALSE(run());
}

TEST_F(HoistJoinReads, StoreInsideNested)
{
   when(own, 0, [&] {
      nir_def *v = read(own, 1);
      nir_push_if(b, nir_test_mask(b, v, 1));
      store(v, own);
      nir_pop_if(b, NULL);
      return v;
   });
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_FALSE(run());
}

TEST_F(HoistJoinReads, StoreBehind)
{
   when(own, 0, [&] { return read(own, 1); });
   nir_def *v = read(own, 2);
   store(v, own);
   sum = nir_iadd(b, sum, read(own, 3));
   sum = nir_iadd(b, sum, v);
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{1, 1, 1}));
}

TEST_F(HoistJoinReads, BarrierBehind)
{
   when(own, 0, [&] { return read(own, 1); });
   nir_barrier(
      b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
      .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_image);
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_FALSE(run());
}

/* A storage image's texel, coherent or not: no barrier, no order */
TEST_F(HoistJoinReads, ImageLoad)
{
   when(own, 0, [&] { return load(own, 1, PLAIN); });
   sum = nir_iadd(b, sum, load(own, 1, PLAIN));
   sum = nir_iadd(b, sum, load(own, 2, ACCESS_COHERENT));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{2, 1}));
}

/* Of two atomic loads of a texel the second may not see what is older than the
 * first saw: it stays behind it, in the if or in the join
 */
TEST_F(HoistJoinReads, AtomicLoad)
{
   const enum gl_access_qualifier access =
      (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT);
   when(own, 0, [&] { return load(own, 1, access); });
   sum = nir_iadd(b, sum, load(own, 1, access));
   EXPECT_FALSE(run());
}

TEST_F(HoistJoinReads, AtomicLoadsBehind)
{
   const enum gl_access_qualifier access =
      (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT);
   when(own, 0, [&] { return read(own, 1); });
   nir_def *first = load(nir_iadd(b, own, sum), 2, access);
   nir_def *second = load(own, 2, access), *other = read(own, 3);
   sum = nir_iadd(b, nir_iadd(b, first, second), other);
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{1, 1, 2}));
}

TEST_F(HoistJoinReads, VolatileLoad)
{
   when(own, 0, [&] { return read(own, 1); });
   sum = nir_iadd(b, sum, load(own, 2, ACCESS_VOLATILE));
   EXPECT_FALSE(run());
}

/* Nobody waits in the if: the read has nothing to run beside */
TEST_F(HoistJoinReads, NoWait)
{
   when(own, 0, [&] { return work(own, 20); });
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_FALSE(run());
}

/* The if waits for a read made before it */
TEST_F(HoistJoinReads, WaitInside)
{
   nir_def *n = read(own, 1);
   when(own, 0, [&] { return work(n, 3); });
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{2}));
}

/* A loop in the if may leave the shader's path or run long */
TEST_F(HoistJoinReads, LoopInside)
{
   when(own, 0, [&] {
      nir_def *v = read(own, 1);
      nir_push_loop(b);
      nir_jump(b, nir_jump_break);
      nir_pop_loop(b, NULL);
      return v;
   });
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_FALSE(run());
}

/* The constant program beside it is left alone */
TEST_F(HoistJoinReads, Preamble)
{
   nir_function *f = nir_function_create(b->shader, "preamble");
   f->is_preamble = true;
   nir_function_impl *pre = nir_function_impl_create(f);

   when(own, 0, [&] { return read(own, 1); });
   sum = nir_iadd(b, sum, read(own, 2));
   EXPECT_TRUE(run());
   EXPECT_TRUE(exec_list_is_singular(&pre->body));
}

/* An if in a loop, and one that leaves it */
TEST_F(HoistJoinReads, InLoop)
{
   nir_push_loop(b);
   when(own, 0, [&] { return read(own, 1); });
   nir_unit_test_output(b, nir_iadd(b, sum, read(own, 2)));
   nir_break_if(b, nir_test_mask(b, read(own, 3), 1));
   nir_unit_test_output(b, read(own, 4));
   nir_jump(b, nir_jump_break);
   nir_pop_loop(b, NULL);

   sum = nir_imm_int(b, 0);
   EXPECT_TRUE(run());
   /* The second read to the loop's first block; the third stays with what the
    * break asks, the fourth behind it */
   EXPECT_EQ(layout(), (V{1, 1, 1, 1}));
}

/* 16 halves: two whole texels of 32 bits, or a channel of each of eight */
TEST_F(HoistJoinReads, Registers)
{
   when(own, 0, [&] { return read(own, 1); });
   for (unsigned i = 0; i < 4; ++i)
      sum = nir_iadd(b, sum, read(own, 2 + i, 4));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{2, 1, 2}));
}

TEST_F(HoistJoinReads, RegistersNarrow)
{
   when(own, 0, [&] { return read(own, 1); });
   for (unsigned i = 0; i < 10; ++i)
      sum = nir_iadd(b, sum, read(own, 2 + i));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{8, 1, 2}));
}

/* A coordinate long in the making is no tap's */
TEST_F(HoistJoinReads, Chain)
{
   when(own, 0, [&] { return read(own, 1); });
   nir_def *x = work(own, 40);
   sum = nir_iadd(b, sum, read(own, 2));
   sum = nir_iadd(b, sum, read(x, 3));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{1, 1, 1}));
}

/* A texture's handle, made beside its read, moves with it */
TEST_F(HoistJoinReads, Handle)
{
   when(own, 0, [&] { return read(own, 1); });
   nir_def *h = handle(nir_iadd_imm(b, own, 7));
   sum = nir_iadd(b, sum, read(own, 2, 1, h));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{1, 1}));
}

/* A handle that the if chooses stays, and its read */
TEST_F(HoistJoinReads, HandleOfTheIf)
{
   when(own, 0, [&] { return read(own, 1); });
   sum = nir_iadd(b, sum, read(own, 2, 1, handle(sum)));
   EXPECT_FALSE(run());
}

/* A derivative moves with the coordinate it makes */
TEST_F(HoistJoinReads, Derivative)
{
   nir_def *x = nir_iadd_imm(b, own, 3);
   when(own, 0, [&] { return read(own, 1); });
   nir_def *at = nir_iadd(b, x, nir_ddx_coarse(b, x));
   sum = nir_iadd(b, sum, read(nir_ixor(b, at, nir_ddy_coarse(b, x)), 2));
   EXPECT_TRUE(run());
   EXPECT_EQ(layout(), (V{1, 1}));
}

/* A derivative of what the if gives, and one of a read's result, stay */
TEST_F(HoistJoinReads, DerivativeOfTheIf)
{
   when(own, 0, [&] { return read(own, 1); });
   sum = nir_iadd(b, sum, read(nir_ddx_coarse(b, sum), 2));
   EXPECT_FALSE(run());
}

/* A lane that ends in the if is one its quad's derivatives and its reads no
 * longer have behind it: nothing moves over it
 */
TEST_F(HoistJoinReads, Ends)
{
   for (unsigned demote = 0; demote < 2; ++demote) {
      ralloc_free(b->shader);
      init();
      b->shader->info.stage = MESA_SHADER_FRAGMENT;

      when(own, 0, [&] {
         nir_def *v = read(own, 1);
         if (demote)
            nir_demote_if(b, nir_test_mask(b, v, 1));
         else
            nir_terminate_if(b, nir_test_mask(b, v, 1));
         return v;
      });
      sum = nir_iadd(b, sum, read(nir_ddx_coarse(b, own), 2));
      nir_unit_test_output(b, sum);
      nir_opt_copy_prop(b->shader);

      EXPECT_FALSE(agx_nir_hoist_join_reads(b->shader));
      EXPECT_EQ(layout(), (V{1, 1}));
   }
}

/* Random filters: taps, stores, reads fed by phis and by reads, by handles and
 * derivatives, nested ifs
 */
TEST_F(HoistJoinReads, Random)
{
   unsigned moved = 0;

   for (unsigned seed = 0; seed < 400; ++seed) {
      std::minstd_rand rng(seed + 1);
      auto pick = [&](unsigned n) { return (unsigned)(rng() >> 4) % n; };

      ralloc_free(b->shader);
      init();
      nir_def *last = own;

      std::function<void(unsigned)> some = [&](unsigned depth) {
         for (unsigned k = 0, n = 2 + pick(5); k < n; ++k) {
            nir_def *at = pick(3)   ? nir_iadd_imm(b, own, pick(8))
                          : pick(2) ? sum
                                    : last;

            switch (pick(depth < 3 ? 6 : 4)) {
            case 0:
               store(sum, at);
               break;
            case 1:
            case 2:
               if (!pick(4))
                  at = nir_iadd(b, at, nir_ddx_coarse(b, at));
               last = read(at, pick(50), 1 + pick(4),
                           pick(3) ? NULL : handle(pick(2) ? at : last));
               sum = nir_iadd(b, sum, last);
               break;
            case 3:
               sum = nir_ixor(b, sum, work(at, pick(6)));
               break;
            default: {
               nir_def *keep = last;
               when(at, pick(3), [&] {
                  nir_def *s = sum;
                  some(depth + 1);
                  nir_def *r = nir_ixor(b, sum, read(at, pick(50)));
                  sum = s;
                  return r;
               });
               last = keep;
               break;
            }
            }
         }
      };

      some(0);
      moved += run();
      if (HasFailure())
         FAIL() << "seed " << seed;
   }

   EXPECT_GT(moved, 50u);
}

/* agx_nir_hoist_tested_reads: the same results, and no read but the moved ones
 * that the program did not make */
class HoistTestedReads : public HoistJoinReads {
 protected:
   HoistTestedReads()
   {
      start();
   }

   void start()
   {
      init();
      size = nir_unit_test_uniform_input(b, 1, 32, .base = 0);
      other = NULL;
   }

   /* A texel that may be read where nothing asks for it */
   nir_def *texel(nir_def *x, nir_def *y, unsigned n = 1,
                  nir_def *handle = NULL)
   {
      nir_def *v = read(x, 0, n, handle);

      nir_foreach_instr_reverse(instr, nir_cursor_current_block(b->cursor)) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            tex->can_speculate = true;
            b->cursor = nir_before_instr(instr);
            nir_src_rewrite(&tex->src[0].src, nir_vec2(b, x, y));
            b->cursor = nir_after_block(instr->block);
            break;
         }
      }

      return v;
   }

   nir_def *within(nir_def *x)
   {
      return nir_iand(b, nir_ige_imm(b, x, 2), nir_ilt(b, x, size));
   }

   /* if (c) sum += body() */
   void where(nir_def *c, std::function<nir_def *()> body)
   {
      nir_def *before = sum;
      nir_push_if(b, c);
      nir_def *then = nir_iadd(b, sum, body());
      nir_pop_if(b, NULL);
      sum = nir_if_phi(b, then, before);
   }

   unsigned in_ifs()
   {
      unsigned n = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            bool is = instr->type == nir_instr_type_tex ||
                      (instr->type == nir_instr_type_intrinsic &&
                       nir_instr_as_intrinsic(instr)->intrinsic ==
                          nir_intrinsic_bindless_image_load);
            n += is && instr != other &&
                 block->cf_node.parent->type == nir_cf_node_if;
         }
      }
      return n;
   }

   /* How many reads moved, beside a tap of no other interest unless alone */
   unsigned tested(bool alone = false)
   {
      if (!alone) {
         where(within(own), [&] {
            nir_def *v = texel(own, nir_imm_int(b, 77));
            other = nir_block_last_instr(nir_cursor_current_block(b->cursor));
            while (other->type != nir_instr_type_tex)
               other = nir_instr_prev(other);
            return v;
         });
      }

      nir_unit_test_output(b, sum);
      nir_opt_copy_prop(b->shader);
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "before");

      std::vector<NirRun::result> before = all();
      unsigned was = in_ifs(), moved = 0;

      nir_metadata_set_validation_flag(b->shader);
      bool progress = agx_nir_hoist_tested_reads(b->shader, &moved);
      if (progress)
         nir_metadata_check_validation_flag(b->shader);
      nir_validate_shader(b->shader, "hoisted");
      std::vector<NirRun::result> after = all();

      for (unsigned i = 0; i < before.size(); ++i) {
         EXPECT_EQ(before[i].outputs, after[i].outputs) << i;
         EXPECT_GE(after[i].reads, before[i].reads) << i;
         EXPECT_LE(after[i].reads, before[i].reads + moved) << i;
      }

      EXPECT_EQ(progress, moved > 0);
      EXPECT_LE(in_ifs(), was);
      return moved -
             (other && other->block->cf_node.parent->type != nir_cf_node_if);
   }

   std::vector<NirRun::result> all()
   {
      std::vector<NirRun::result> v;
      for (uint32_t o = 0; o < 12; ++o) {
         v.push_back(NirRun::run(b->impl, 6, o));
         v.push_back(NirRun::run(b->impl, 9, o));
      }
      return v;
   }

   nir_def *size;
   nir_instr *other;
};

/* One tap has nothing to run beside */
TEST_F(HoistTestedReads, Alone)
{
   where(within(own), [&] { return texel(own, nir_imm_int(b, 1)); });
   EXPECT_EQ(tested(true), 0);
   EXPECT_EQ(in_ifs(), 1);
}

/* A bilinear filter's four texels, each in the picture or not */
TEST_F(HoistTestedReads, Taps)
{
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *x = nir_iadd_imm(b, own, i & 1);
      nir_def *y = nir_iadd_imm(b, nir_ishr_imm(b, own, 1), i >> 1);

      where(nir_iand(b, within(x), within(y)),
            [&] { return nir_imul_imm(b, texel(x, y, 3), 3 + i); });
   }

   EXPECT_EQ(in_ifs(), 4);
   EXPECT_EQ(tested(), 4);
   EXPECT_EQ(in_ifs(), 0);
}

/* The test is on the float, the read at the integer; a select for the and */
TEST_F(HoistTestedReads, Converted)
{
   nir_def *f = nir_ffloor(b, nir_fmul_imm(b, nir_u2f32(b, own), 0.75));
   nir_def *c = nir_bcsel(b, nir_fge_imm(b, f, 2.0),
                          nir_flt(b, f, nir_u2f32(b, size)), nir_imm_false(b));

   where(c, [&] { return texel(nir_f2i32(b, f), nir_imm_int(b, 1)); });
   EXPECT_EQ(tested(), 1);
   EXPECT_EQ(in_ifs(), 0);
}

/* !(x < 2 || x >= size) */
TEST_F(HoistTestedReads, Contrary)
{
   nir_def *out =
      nir_ior(b, nir_ilt_imm(b, own, 2), nir_ige(b, own, size));
   where(nir_inot(b, out), [&] { return texel(own, nir_imm_int(b, 1)); });
   EXPECT_EQ(tested(), 1);
}

/* Inside or: a read for the few */
TEST_F(HoistTestedReads, Either)
{
   nir_def *c = nir_ior(b, nir_ilt_imm(b, own, 2), nir_ige(b, own, size));
   where(c, [&] { return texel(own, nir_imm_int(b, 1)); });
   EXPECT_EQ(tested(), 0);
}

/* The if asks something else too, or only that */
TEST_F(HoistTestedReads, OtherTest)
{
   nir_def *weight = nir_iand_imm(b, own, 5);
   where(nir_iand(b, within(own), nir_ige_imm(b, weight, 2)),
         [&] { return texel(own, nir_imm_int(b, 1)); });
   where(nir_ige_imm(b, weight, 2),
         [&] { return texel(own, nir_imm_int(b, 2)); });
   EXPECT_EQ(tested(), 0);
   EXPECT_EQ(in_ifs(), 2);
}

/* A bound of the lane's own, a list's end, is no picture's edge */
TEST_F(HoistTestedReads, OwnBound)
{
   nir_def *x = nir_imul_imm(b, own, 3);
   where(nir_ilt(b, x, nir_iadd_imm(b, own, 4)),
         [&] { return texel(x, nir_imm_int(b, 1)); });
   EXPECT_EQ(tested(), 0);
}

/* What may not run where it is not asked for */
TEST_F(HoistTestedReads, NotUnasked)
{
   nir_def *one = nir_imm_int(b, 1);

   where(within(own), [&] { return read(own, 1); });
   where(within(own), [&] { return load(own, 1, PLAIN); });
   where(within(own), [&] {
      return load(own, 1,
                  (enum gl_access_qualifier)(ACCESS_VOLATILE |
                                             ACCESS_CAN_SPECULATE));
   });
   /* A derivative in the if is of the lanes in the if */
   where(within(own),
         [&] { return texel(own, nir_ddx_coarse(b, nir_iadd(b, own, one))); });
   EXPECT_EQ(tested(), 0);
   EXPECT_EQ(in_ifs(), 4);
}

TEST_F(HoistTestedReads, ImageLoad)
{
   where(within(own), [&] { return load(own, 1, ACCESS_CAN_SPECULATE); });
   EXPECT_EQ(tested(), 1);
   EXPECT_EQ(in_ifs(), 0);
}

/* An if around more than what weighs the read is for the lanes left out */
TEST_F(HoistTestedReads, MoreInside)
{
   for (unsigned k = 0; k < 4; ++k) {
      ralloc_free(b->shader);
      start();

      where(within(own), [&] {
         if (k == 0)
            store(own, own);
         nir_def *v = texel(own, nir_imm_int(b, 1));
         if (k == 1)
            store(v, own);
         if (k == 2) {
            nir_push_if(b, nir_test_mask(b, v, 1));
            nir_unit_test_output(b, work(v, 3));
            nir_pop_if(b, NULL);
         }
         return v;
      });
      EXPECT_EQ(tested(), k == 3) << k;
   }
}

/* The handle and the coordinate's ALU go too; a read of what was read stays */
TEST_F(HoistTestedReads, Chain)
{
   where(within(own), [&] {
      nir_def *h = nir_bindless_image_base_agx(b, nir_iadd_imm(b, size, 7),
                                               nir_imm_int64(b, 64));
      nir_def *v = texel(own, nir_ixor(b, own, nir_imm_int(b, 3)), 1, h);
      return nir_iadd(b, v, texel(own, v));
   });
   EXPECT_EQ(tested(), 1);
   EXPECT_EQ(in_ifs(), 1);
}

/* A texture of the lane's own choice may be none past the edge */
TEST_F(HoistTestedReads, OwnHandle)
{
   where(within(own), [&] {
      return texel(own, nir_imm_int(b, 1), 1,
                   nir_bindless_image_base_agx(b, own, nir_imm_int64(b, 64)));
   });
   EXPECT_EQ(tested(), 0);
}

/* Two taps in an if for y: over their own ifs */
TEST_F(HoistTestedReads, Nested)
{
   nir_def *y = nir_ishr_imm(b, own, 1);
   where(within(y), [&] {
      nir_def *s = sum;
      for (unsigned i = 0; i < 2; ++i)
         where(within(own), [&] { return texel(own, nir_iadd_imm(b, y, i)); });
      nir_def *r = sum;
      sum = s;
      return r;
   });
   EXPECT_EQ(tested(), 2);
   EXPECT_EQ(in_ifs(), 2);
}

/* 16 halves an if */
TEST_F(HoistTestedReads, Registers)
{
   where(within(own), [&] {
      nir_def *v = nir_imm_int(b, 0);
      for (unsigned i = 0; i < 4; ++i)
         v = nir_iadd(b, v, texel(own, nir_imm_int(b, i), 3));
      return v;
   });
   EXPECT_EQ(tested(), 2);
   EXPECT_EQ(in_ifs(), 2);
}

TEST_F(HoistTestedReads, Random)
{
   unsigned moved = 0;

   for (unsigned seed = 0; seed < 400; ++seed) {
      std::minstd_rand rng(seed + 1);
      auto pick = [&](unsigned n) { return (unsigned)(rng() >> 4) % n; };

      ralloc_free(b->shader);
      start();
      nir_def *last = own;

      std::function<void(unsigned)> some = [&](unsigned depth) {
         for (unsigned k = 0, n = 2 + pick(4); k < n; ++k) {
            nir_def *at = pick(4) ? nir_iadd_imm(b, own, pick(5)) : last;

            switch (pick(depth < 3 ? 6 : 3)) {
            case 0:
               store(sum, at);
               break;
            case 1:
               last = pick(4) ? texel(at, nir_imm_int(b, pick(9)), 1 + pick(4))
                              : load(at, pick(9),
                                     pick(2) ? ACCESS_CAN_SPECULATE : PLAIN);
               sum = nir_iadd(b, sum, last);
               break;
            case 2:
               sum = nir_ixor(b, sum, work(at, pick(6)));
               break;
            default: {
               nir_def *keep = last, *c = within(at);
               if (!pick(3))
                  c = nir_iand(b, c, within(pick(2) ? last : own));
               if (!pick(5))
                  c = nir_inot(b, c);
               where(c, [&] {
                  nir_def *s = sum;
                  if (pick(3))
                     sum = nir_ixor(b, sum, texel(at, own, 1 + pick(3)));
                  some(depth + 1);
                  nir_def *r = sum;
                  sum = s;
                  return r;
               });
               last = keep;
               break;
            }
            }
         }
      };

      some(0);
      moved += tested();
      if (HasFailure())
         FAIL() << "seed " << seed;
   }

   EXPECT_GT(moved, 50u);
}
