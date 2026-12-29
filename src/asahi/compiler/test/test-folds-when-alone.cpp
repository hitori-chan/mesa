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
#include "nir-emit.h"

/* agx_folds_when_alone: every float operation that reads every other, perhaps
 * through a saturate or a negate, is emitted with each of the values between
 * them read once and read twice. Where the backend makes other instructions of
 * the two, the rounding may differ, and the function must know the value. */
class FoldsWhenAlone : public testing::Test {
 protected:
   FoldsWhenAlone()
   {
      glsl_type_singleton_init_or_ref();
   }

   ~FoldsWhenAlone()
   {
      glsl_type_singleton_decref();
   }

   /* As an operation, a value's */
   static const nir_op DERIVATIVE = nir_num_opcodes;

   static const char *name(nir_op op)
   {
      return op == DERIVATIVE ? "derivative" : nir_op_infos[op].name;
   }

   struct made {
      NirEmit::ops ops;
      bool value, between;
   };

   nir_def *in(unsigned bits)
   {
      nir_def *x = nir_load_preamble(b, 1, 32, .base = int(2 * nr_in++));
      return bits == 16 ? nir_u2u16(b, x) : x;
   }

   nir_def *op(nir_op op, nir_def *x, unsigned at, unsigned bits)
   {
      if (op == DERIVATIVE)
         return nir_ddx_coarse(b, in(bits));

      /* The backend's at 32 bits */
      if (bits == 32 && op == nir_op_fmin)
         op = nir_op_fmin_agx;
      if (bits == 32 && op == nir_op_fmax)
         op = nir_op_fmax_agx;

      nir_def *src[4] = {};
      for (unsigned i = 0; i < nir_op_infos[op].num_inputs; ++i) {
         src[i] = x && i == at               ? x
                  : op == nir_op_bcsel && !i ? nir_ieq_imm(b, in(32), 0)
                                             : in(bits);
      }
      return nir_build_alu(b, op, src[0], src[1], src[2], src[3]);
   }

   void out(nir_def *x)
   {
      if (x->bit_size == 1)
         x = nir_bcsel(b, x, nir_imm_int(b, 1), nir_imm_int(b, 2));
      nir_unit_test_output(b, x);
   }

   /* reader(between(value)), the first two read once more or not */
   made make(nir_op value, nir_op between, nir_op reader, unsigned at,
             unsigned bits, bool twice, bool between_twice)
   {
      nir_builder _b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "folds");
      b = &_b;
      nr_in = 0;

      nir_def *v = op(value, NULL, 0,
                      value == nir_op_f2f16   ? 32
                      : value == nir_op_f2f32 ? 16
                                              : bits);
      nir_def *m = between == nir_op_mov ? v : op(between, v, 0, bits);
      out(op(reader, m, at, bits));
      if (twice)
         out(v);
      if (between_twice)
         out(m);

      made r;
      nir_validate_shader(b->shader, "made");
      r.value = agx_folds_when_alone(v);
      r.between = agx_folds_when_alone(m);
      r.ops = NirEmit::count(b->shader, 0, true);
      ralloc_free(b->shader);
      return r;
   }

   void compare(nir_op value, nir_op between, nir_op reader, unsigned bits)
   {
      bool narrows = reader == nir_op_f2f16 || reader == nir_op_f2f16_rtne;
      unsigned nr_srcs = nir_op_infos[reader].num_inputs;

      if (bits == 16 && (narrows || value == nir_op_f2f32 ||
                         value == nir_op_u2f32 || value == nir_op_i2f32))
         return;
      if (bits == 32 && (reader == nir_op_f2f32 || value == nir_op_f2f16))
         return;

      for (unsigned at = reader == nir_op_bcsel; at < nr_srcs; ++at) {
         SCOPED_TRACE(testing::Message()
                      << name(value) << " " << nir_op_infos[between].name << " "
                      << nir_op_infos[reader].name << " " << at << " " << bits);

         /* By how often what is between is read, and the value */
         made k[2][2];
         for (unsigned i = 0; i < 4; ++i, ++shaders)
            k[i >> 1][i & 1] =
               make(value, between, reader, at, bits, i & 1, i >> 1);

         for (unsigned i = 0; i < 2; ++i) {
            bool folds = k[i][0].ops != k[i][1].ops;

            EXPECT_LE(folds, k[i][0].value);
            EXPECT_LE(k[0][i].ops != k[1][i].ops, k[0][i].between);
            narrowed += folds && narrows;
            roots += folds && reader == nir_op_fadd && value == nir_op_fsqrt;
         }
      }
   }

   nir_builder *b;
   unsigned nr_in, shaders = 0, narrowed = 0, roots = 0;
};

TEST_F(FoldsWhenAlone, EveryFoldIsKnown)
{
   /* The float instructions that a scalar is made by or read in, the selects
    * too; not the packs and unpacks, which are none to the optimizer */
   static const nir_op values[] = {
      nir_op_fadd,   nir_op_fmul,     nir_op_ffma,   nir_op_fsqrt,
      nir_op_frsq,   nir_op_frcp,     nir_op_flog2,  nir_op_fexp2,
      nir_op_ffloor, nir_op_fceil,    nir_op_ftrunc, nir_op_fround_even,
      nir_op_fmin,   nir_op_fmax,     nir_op_fsat,   nir_op_fneg,
      nir_op_fabs,   nir_op_f2f16,    nir_op_f2f32,  nir_op_u2f32,
      nir_op_i2f32,  nir_op_fsin_agx, nir_op_bcsel,  DERIVATIVE,
   };
   static const nir_op between[] = {nir_op_mov, nir_op_fsat, nir_op_fneg,
                                    nir_op_fabs};
   static const nir_op readers[] = {
      nir_op_fadd,     nir_op_fmul,  nir_op_ffma,       nir_op_fsqrt,
      nir_op_frsq,     nir_op_frcp,  nir_op_flog2,      nir_op_fexp2,
      nir_op_ffloor,   nir_op_fceil, nir_op_ftrunc,     nir_op_fround_even,
      nir_op_fmin,     nir_op_fmax,  nir_op_fsat,       nir_op_fneg,
      nir_op_fabs,     nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f32,
      nir_op_fsin_agx, nir_op_flt,   nir_op_fge,        nir_op_feq,
      nir_op_fneu,     nir_op_f2i32, nir_op_f2u32,      nir_op_bcsel,
   };
   for (nir_op v : values) {
      for (nir_op m : between) {
         for (nir_op r : readers) {
            for (unsigned bits : {16u, 32u})
               compare(v, m, r, bits);
         }
      }
   }

   /* The test sees those there are */
   printf("%u shaders, %u values narrowed and %u roots taken alone\n", shaders,
          narrowed, roots);
   EXPECT_GT(narrowed, 20u);
   EXPECT_GE(roots, 4u);
}
