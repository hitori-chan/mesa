/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A condition of n compares is n + 1 instructions once each is a select: the
 * first gives a bool, each other picks it or false, and the user compares the
 * bool with zero.
 *
 *    if (a < x && b < y)      t = a < x ? 1 : 0; t = b < y ? t : 0; if (t != 0)
 *
 * A select may pick what the last compare reads instead of a bool, and where
 * the other compares fail a value that this one fails on, its other operand:
 *
 *    t = b < y ? a : x; if (t < x)
 *
 * n instructions for the same condition. That operand serves where a compare
 * of a value with itself is known: x < x is false for a NaN too, x >= x is true
 * for a constant.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/* What the compare says of two equal values: 0, 1, or -1 for not a compare
 * that serves. number: the values must not be NaN for that.
 */
static int
equal_result(nir_op op, bool *number)
{
   *number = op == nir_op_fneu || op == nir_op_feq || op == nir_op_fge;

   switch (op) {
   case nir_op_flt:
   case nir_op_ilt:
   case nir_op_ult:
   case nir_op_ine:
   case nir_op_fneu:
      return 0;
   case nir_op_ige:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_feq:
   case nir_op_fge:
      return 1;
   default:
      return -1;
   }
}

/* The compare that is true where this one is false, NaNs included */
static nir_op
opposite(nir_op op)
{
   switch (op) {
   case nir_op_ilt: return nir_op_ige;
   case nir_op_ige: return nir_op_ilt;
   case nir_op_ult: return nir_op_uge;
   case nir_op_uge: return nir_op_ult;
   case nir_op_ieq: return nir_op_ine;
   case nir_op_ine: return nir_op_ieq;
   case nir_op_feq: return nir_op_fneu;
   case nir_op_fneu: return nir_op_feq;
   default: return nir_num_opcodes;
   }
}

static nir_alu_instr *
single_use_compare(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   bool number;

   if (!alu || def->num_components != 1 || def->bit_size != 1 ||
       !list_is_singular(&def->uses) || equal_result(alu->op, &number) < 0)
      return NULL;

   unsigned bits = nir_src_bit_size(alu->src[0].src);
   return bits == 16 || bits == 32 ? alu : NULL;
}

/* Whether a branch or a select takes the condition as it is: what stores it
 * needs a bool, and gains nothing
 */
static bool
ends_in_condition(nir_def *def)
{
   if (!list_is_singular(&def->uses))
      return false;

   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return true;

   nir_instr *user = nir_src_use_instr(use);
   if (user->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(user);
   if (alu->op == nir_op_bcsel && use == &alu->src[0].src)
      return true;

   return (alu->op == nir_op_inot ||
           (alu->op == nir_op_bcsel && alu->def.bit_size == 1)) &&
          ends_in_condition(&alu->def);
}

/* An operand that a select can pick in its register, not converted, and the
 * modifiers a compare may put on it after
 */
static nir_scalar
strip_modifiers(nir_scalar s, bool is_float, bool *abs, bool *neg)
{
   *abs = *neg = false;

   while (is_float && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);

      if (op == nir_op_fneg)
         *neg ^= !*abs;
      else if (op == nir_op_fabs)
         *abs = true;
      else
         break;

      s = nir_scalar_chase_alu_src(s, 0);
   }

   return s;
}

static bool
is_conversion(nir_scalar s)
{
   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_f2f32:
   case nir_op_u2u32:
   case nir_op_i2i32:
      return true;
   default:
      return false;
   }
}

/* The compare, reading operand i through a select: that where the others leave
 * it to decide, else what makes it say `other`. NULL where no such value is
 * known.
 */
static nir_def *
join(nir_builder *b, nir_alu_instr *cmp, nir_op op, nir_def *decides,
     bool inverted)
{
   bool is_float = nir_op_infos[op].input_types[0] & nir_type_float;
   unsigned bits = nir_src_bit_size(cmp->src[0].src);
   bool number;

   equal_result(op, &number);

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar x = nir_scalar_chase_alu_src(nir_get_scalar(&cmp->def, 0), i);
      nir_scalar y = nir_scalar_chase_alu_src(nir_get_scalar(&cmp->def, 0), !i);
      bool abs, neg, y_abs, y_neg;

      if (nir_scalar_is_const(x))
         continue;

      nir_scalar in = strip_modifiers(x, is_float, &abs, &neg);
      strip_modifiers(y, is_float, &y_abs, &y_neg);

      if (nir_scalar_is_const(in) || is_conversion(in) || is_conversion(y) ||
          y_abs || y_neg)
         continue;

      nir_def *fail;

      if (nir_scalar_is_const(y)) {
         fail = nir_channel(b, y.def, y.comp);

         if (is_float) {
            double v = nir_scalar_as_float(y);

            /* What the modifiers make y of */
            if (isnan(v) || (abs && (neg ? v > 0.0 : v < 0.0)))
               continue;
            if (neg)
               fail = nir_imm_floatN_t(b, -v, bits);
         }
      } else if (number || abs || neg) {
         /* |y| < y is false */
         if (!(op == nir_op_flt && abs && !neg && i == 0))
            continue;
         fail = nir_channel(b, y.def, y.comp);
      } else {
         fail = nir_channel(b, y.def, y.comp);
      }

      nir_def *value = nir_channel(b, in.def, in.comp);
      nir_def *t = inverted ? nir_bcsel(b, decides, fail, value)
                            : nir_bcsel(b, decides, value, fail);
      if (abs)
         t = nir_fabs(b, t);
      if (neg)
         t = nir_fneg(b, t);

      nir_def *other = nir_channel(b, y.def, y.comp);
      return i ? nir_build_alu2(b, op, other, t) : nir_build_alu2(b, op, t, other);
   }

   return NULL;
}

static bool
join_compares(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 1 ||
       alu->def.num_components != 1)
      return false;

   nir_scalar s = nir_get_scalar(&alu->def, 0);
   nir_scalar yes = nir_scalar_chase_alu_src(s, 1);
   nir_scalar no = nir_scalar_chase_alu_src(s, 2);

   /* and: c && v, or: c || v, with c inverted where the constant is the side
    * that the other would have
    */
   bool is_or, inverted;
   nir_scalar v;

   if (nir_scalar_is_const(no) && !nir_scalar_is_const(yes)) {
      is_or = nir_scalar_as_bool(no);
      inverted = is_or;
      v = yes;
   } else if (nir_scalar_is_const(yes) && !nir_scalar_is_const(no)) {
      is_or = nir_scalar_as_bool(yes);
      inverted = !is_or;
      v = no;
   } else {
      return false;
   }

   nir_alu_instr *first = single_use_compare(alu->src[0].src.ssa);
   nir_alu_instr *second = single_use_compare(v.def);

   if (!first || !second || !ends_in_condition(&alu->def))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_no_fast_math;

   bool number;
   nir_def *joined = NULL;

   /* v decides where c (or not c) leaves it to: an and where that is true, an
    * or where it is false
    */
   if (equal_result(second->op, &number) == is_or)
      joined = join(b, second, second->op, &first->def, inverted ^ is_or);

   if (!joined) {
      nir_op op = inverted ? opposite(first->op) : first->op;

      if (op != nir_num_opcodes && equal_result(op, &number) == is_or)
         joined = join(b, first, op, &second->def, is_or);
   }

   if (!joined)
      return false;

   nir_def_replace(&alu->def, joined);
   return true;
}

bool
agx_nir_join_compares(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, join_compares, nir_metadata_control_flow,
                              NULL);
}
