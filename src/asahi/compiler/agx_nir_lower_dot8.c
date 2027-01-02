/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A packed dot product of bytes, in floats. G15 issues a multiply-add of
 * integers, a shift or a conversion once a cycle a core, and a float's nearly
 * four times, which also reads 16-bit sources as they are.
 *
 * A byte alone in a 16-bit register is a float already: the subnormal half
 * byte * 2^-24, which the 16-bit ALU and a 32-bit operation's half source keep.
 * So a word is its four floats after one shift and two masks, a signed one with
 * its sign bits flipped, and 128 * 2^-24 taken from each.
 *
 * The product of two is a multiple of 2^-48, which is a 32-bit float's last
 * place from 2^-25 to 2^-24. Added up from 1.5 * 2^-25, the products of up to
 * 2^22 in all are exact, and the float's own bits count them:
 *
 *    bits(1.5 * 2^-25 + n * 2^-48) = bits(1.5 * 2^-25) + n
 *
 * A dot product added to another goes on with its float, so a run of them
 * becomes an integer once.
 *
 * Runs after agx_nir_lower_ffma32_exact_g15: these are exact as they are.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "agx_nir.h"

/* 1.5 * 2^-25, and how far from it a sum keeps its last place */
#define START_BITS 0x33400000
#define MAX_SUM    0x3fffff

/* A sum as a float, what to add to its bits, and how large it may be */
struct sum {
   nir_def *value;
   nir_def *rest;
   unsigned bound;
};

static bool
is_dot(const nir_alu_instr *alu, bool *a_signed, bool *b_signed)
{
   *a_signed = alu->op != nir_op_udot_4x8_uadd;
   *b_signed = alu->op == nir_op_sdot_4x8_iadd;

   return alu->op == nir_op_sdot_4x8_iadd || alu->op == nir_op_udot_4x8_uadd ||
          alu->op == nir_op_sudot_4x8_iadd;
}

static void
split_bytes(nir_builder *b, nir_def *word, bool is_signed, nir_def **bytes)
{
   if (is_signed)
      word = nir_ixor(b, word, nir_imm_int(b, 0x80808080));

   nir_def *even = nir_iand_imm(b, word, 0x00ff00ff);
   nir_def *odd = nir_iand_imm(b, nir_ushr_imm(b, word, 8), 0x00ff00ff);

   bytes[0] = nir_unpack_32_2x16_split_x(b, even);
   bytes[1] = nir_unpack_32_2x16_split_x(b, odd);
   bytes[2] = nir_unpack_32_2x16_split_y(b, even);
   bytes[3] = nir_unpack_32_2x16_split_y(b, odd);

   for (unsigned i = 0; i < 4; ++i) {
      if (is_signed)
         bytes[i] = nir_fadd_imm(b, bytes[i], -0x1p-17);

      bytes[i] = nir_f2f32(b, bytes[i]);
   }
}

static bool
lower(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct hash_table *sums = data;
   bool a_signed, b_signed;
   if (!is_dot(alu, &a_signed, &b_signed))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_exact;

   nir_def *x[4], *y[4];
   split_bytes(b, nir_ssa_for_alu_src(b, alu, 0), a_signed, x);
   split_bytes(b, nir_ssa_for_alu_src(b, alu, 1), b_signed, y);
   nir_def *rest = nir_ssa_for_alu_src(b, alu, 2);

   /* -128 is the largest of a signed byte */
   struct sum sum = {
      .bound = 4 * (a_signed ? 128 : 255) * (b_signed ? 128 : 255),
   };

   struct hash_entry *entry = _mesa_hash_table_search(sums, rest);
   struct sum *before = entry ? entry->data : NULL;
   if (before && before->bound + sum.bound <= MAX_SUM) {
      sum.value = before->value;
      sum.rest = before->rest;
      sum.bound += before->bound;
   } else {
      sum.value = nir_replicate(b, nir_imm_int(b, START_BITS),
                                alu->def.num_components);
      sum.rest = nir_iadd_imm(b, rest, -START_BITS);
   }

   for (unsigned i = 0; i < 4; ++i)
      sum.value = nir_ffma(b, x[i], y[i], sum.value);

   nir_def *result = nir_iadd(b, sum.value, sum.rest);
   _mesa_hash_table_insert(sums, result,
                           ralloc_memdup(sums, &sum, sizeof(sum)));
   nir_def_replace(&alu->def, result);
   return true;
}

bool
agx_nir_lower_dot8(nir_shader *s)
{
   struct hash_table *sums = _mesa_pointer_hash_table_create(NULL);
   bool progress =
      nir_shader_alu_pass(s, lower, nir_metadata_control_flow, sums);
   ralloc_free(sums);
   return progress;
}
