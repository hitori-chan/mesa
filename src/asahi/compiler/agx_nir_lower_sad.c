/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A sum of absolute differences of bytes, in floats: what a motion search is
 * made of, D3D's msad4 or a shader's own |a - b| of each byte of two words. G15
 * issues a shift or a field's extract once a cycle a core, a float's addition
 * nearly four times, and an integer's absolute value is two instructions.
 *
 * A byte alone in a 16-bit register is the subnormal half byte * 2^-24, and the
 * 16-bit ALU takes the difference of two exactly. Its absolute value is a
 * modifier of the addition that sums it. 2^-24 is a 32-bit float's last place
 * from 0.5 to 1, so from 0.5 the sum's own bits count it:
 *
 *    bits(0.5 + n * 2^-24) = bits(0.5) + n
 *
 * for n < 2^23: a tree of integer additions is one integer addition at its end,
 * and a sum that a loop of a known number of passes carries is carried as the
 * float, if the loop adds nothing else to it.
 *
 * The bytes are found behind the shifts, masks and ors that only move whole
 * bytes, so each comes from the word it was loaded in, split once by one shift
 * and two masks however many words were lined up from it.
 *
 * msad4 counts nothing where its first word's byte is 0: the sum is then a
 * multiply-add, its factor 0 for that byte and else 1.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* 0.5, and how far from it a sum keeps its last place */
#define START_BITS 0x3f000000
#define MAX_SUM    0x7fffff

/* How many moves of bytes to look through */
#define MAX_DEPTH 8

/* Byte `at` of a 32-bit word, or a byte of 0 */
struct byte {
   nir_scalar word;
   unsigned at;
   bool zero;
};

/* |x - y|, 0 where x is and masked is set. At is the addition that sums it. */
struct difference {
   struct byte x, y;
   bool masked;
   nir_instr *at;
};

/* A sum as a float, what to add to its bits, how large it may be, and the
 * instruction it replaced */
struct sum {
   nir_def *value;
   nir_def *rest;
   unsigned bound;
   nir_instr *at;
};

/* The leaves of a tree of additions */
struct tree {
   struct util_dynarray differences;
   struct util_dynarray others;
};

static struct byte
find_byte(nir_scalar word, unsigned at, unsigned depth)
{
   const struct byte zero = {.zero = true};
   const struct byte self = {.word = word, .at = at};

   if (nir_scalar_is_const(word))
      return ((nir_scalar_as_uint(word) >> (8 * at)) & 0xff) ? self : zero;

   if (depth == 0 || !nir_scalar_is_alu(word))
      return self;

   nir_op op = nir_scalar_alu_op(word);
   switch (op) {
   case nir_op_ior: {
      struct byte x =
         find_byte(nir_scalar_chase_alu_src(word, 0), at, depth - 1);
      struct byte y =
         find_byte(nir_scalar_chase_alu_src(word, 1), at, depth - 1);

      return x.zero ? y : y.zero ? x : self;
   }

   case nir_op_iand: {
      nir_scalar x = nir_scalar_chase_alu_src(word, 0);
      nir_scalar mask = nir_scalar_chase_alu_src(word, 1);

      if (!nir_scalar_is_const(mask))
         SWAP(x, mask);

      if (!nir_scalar_is_const(mask))
         return self;

      unsigned kept = (nir_scalar_as_uint(mask) >> (8 * at)) & 0xff;
      return kept == 0xff ? find_byte(x, at, depth - 1) : kept ? self : zero;
   }

   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_extract_u16:
   case nir_op_ubitfield_extract: {
      nir_scalar x = nir_scalar_chase_alu_src(word, 0);
      nir_scalar by = nir_scalar_chase_alu_src(word, 1);
      unsigned size = 32;

      if (!nir_scalar_is_const(by))
         return self;

      /* NIR reads the low five bits of a shift */
      unsigned shift = nir_scalar_as_uint(by);
      if (op == nir_op_extract_u16) {
         shift *= 16;
         size = 16;
      } else {
         shift &= 31;
      }

      if (op == nir_op_ubitfield_extract) {
         nir_scalar bits = nir_scalar_chase_alu_src(word, 2);
         if (!nir_scalar_is_const(bits))
            return self;

         size = nir_scalar_as_uint(bits);
         if (shift + size > 32)
            return self;
      }

      if (shift % 8 || size % 8)
         return self;

      if (op == nir_op_ishl)
         return at >= shift / 8 ? find_byte(x, at - shift / 8, depth - 1)
                                : zero;

      if (at >= size / 8 || at + shift / 8 >= 4)
         return zero;

      return find_byte(x, at + shift / 8, depth - 1);
   }

   default:
      return self;
   }
}

/* Whether a 32-bit value is a word's byte and nothing above it */
static bool
is_byte(nir_scalar value, struct byte *byte)
{
   if (value.def->bit_size != 32)
      return false;

   for (unsigned i = 1; i < 4; ++i) {
      if (!find_byte(value, i, MAX_DEPTH).zero)
         return false;
   }

   *byte = find_byte(value, 0, MAX_DEPTH);
   return true;
}

static bool
same_byte(struct byte x, struct byte y)
{
   return (x.zero && y.zero) || (!x.zero && !y.zero && x.at == y.at &&
                                 nir_scalar_equal(x.word, y.word));
}

static bool
is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

/* x - y, of two bytes */
static bool
is_byte_subtraction(nir_scalar s, struct difference *d)
{
   if (is_op(s, nir_op_isub)) {
      return is_byte(nir_scalar_chase_alu_src(s, 0), &d->x) &&
             is_byte(nir_scalar_chase_alu_src(s, 1), &d->y);
   }

   if (!is_op(s, nir_op_iadd))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar y = nir_scalar_chase_alu_src(s, i);

      if (is_op(y, nir_op_ineg)) {
         return is_byte(nir_scalar_chase_alu_src(s, 1 - i), &d->x) &&
                is_byte(nir_scalar_chase_alu_src(y, 0), &d->y);
      }
   }

   return false;
}

static bool
is_difference(nir_scalar s, struct difference *d)
{
   d->masked = false;

   if (is_op(s, nir_op_iabs))
      return is_byte_subtraction(nir_scalar_chase_alu_src(s, 0), d);

   /* iabs, lowered */
   if (is_op(s, nir_op_imax)) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar x = nir_scalar_chase_alu_src(s, i);
         nir_scalar y = nir_scalar_chase_alu_src(s, 1 - i);

         if (is_op(y, nir_op_ineg) &&
             nir_scalar_equal(nir_scalar_chase_alu_src(y, 0), x))
            return is_byte_subtraction(x, d);
      }

      return false;
   }

   /* x == 0 ? 0 : |x - y| */
   if (is_op(s, nir_op_bcsel)) {
      nir_scalar test = nir_scalar_chase_alu_src(s, 0);
      nir_scalar then = nir_scalar_chase_alu_src(s, 1);
      struct byte byte;

      if (!is_op(test, nir_op_ieq) || !nir_scalar_is_const(then) ||
          nir_scalar_as_uint(then) != 0 ||
          !is_difference(nir_scalar_chase_alu_src(s, 2), d) || d->masked)
         return false;

      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar zero = nir_scalar_chase_alu_src(test, 1 - i);

         if (nir_scalar_is_const(zero) && nir_scalar_as_uint(zero) == 0 &&
             is_byte(nir_scalar_chase_alu_src(test, i), &byte)) {
            if (same_byte(byte, d->y))
               SWAP(d->x, d->y);

            d->masked = true;
            return same_byte(byte, d->x);
         }
      }
   }

   return false;
}

static bool
is_addition(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->op == nir_op_iadd && alu->def.bit_size == 32 &&
          alu->def.num_components == 1;
}

/* Whether only another addition of the same block reads an addition */
static bool
is_inner(nir_instr *add)
{
   nir_def *def = nir_instr_def(add);
   if (!list_is_singular(&def->uses))
      return false;

   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;

   nir_instr *user = nir_src_use_instr(use);
   return user->block == add->block && is_addition(user);
}

static void
gather(struct tree *tree, nir_instr *add)
{
   nir_def *def = nir_instr_def(add);

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s = nir_scalar_chase_alu_src(nir_get_scalar(def, 0), i);
      nir_instr *instr = nir_def_instr(s.def);
      struct difference d = {.at = add};

      if (is_addition(instr) && instr->block == add->block && is_inner(instr))
         gather(tree, instr);
      else if (is_difference(s, &d))
         util_dynarray_append(&tree->differences, d);
      else
         util_dynarray_append(&tree->others, s);
   }
}

static int
in_order(const void *x, const void *y)
{
   const struct difference *a = x, *b = y;

   return a->at->index < b->at->index ? -1 : a->at->index > b->at->index;
}

/* The byte as a half float. A word's split is made again at each use, for
 * nir_opt_cse to merge. */
static nir_def *
half_of(nir_builder *b, struct byte byte)
{
   if (byte.zero)
      return nir_imm_intN_t(b, 0, 16);

   nir_def *word = nir_channel(b, byte.word.def, byte.word.comp);
   if (byte.at & 1)
      word = nir_ushr_imm(b, word, 8);

   word = nir_iand_imm(b, word, 0x00ff00ff);
   return byte.at < 2 ? nir_unpack_32_2x16_split_x(b, word)
                      : nir_unpack_32_2x16_split_y(b, word);
}

static nir_def *
add_difference(nir_builder *b, nir_def *sum, const struct difference *d)
{
   nir_def *x = half_of(b, d->x), *y = half_of(b, d->y);
   nir_def *diff = nir_f2f32(b, nir_fabs(b, nir_fadd(b, x, nir_fneg(b, y))));

   if (!d->masked)
      return nir_fadd(b, diff, sum);

   nir_def *counts = nir_bcsel(b, nir_ieq_imm(b, x, 0), nir_imm_float16(b, 0.0),
                               nir_imm_float16(b, 1.0));

   /* A product with 0 or 1 is exact, so this may be split: what may not,
    * agx_nir_lower_ffma32_exact_g15 rounds again in a branch of its own. */
   b->fp_math_ctrl = nir_fp_exact & ~nir_fp_no_contract;
   sum = nir_ffma(b, diff, nir_f2f32(b, counts), sum);
   b->fp_math_ctrl = nir_fp_exact;

   return sum;
}

/* If a loop of a known number of passes only carries a sum round in this phi,
 * adding at most bound a pass, the float that carries it instead. The caller
 * adds its value from the loop's end and puts it next to the phi. */
static nir_phi_instr *
carry_as_float(nir_builder *b, nir_scalar s, nir_def *root, struct sum *sum,
               nir_block **latch)
{
   nir_phi_instr *phi = nir_def_as_phi_or_null(s.def);
   if (!phi || s.def->num_components != 1 || !list_is_singular(&s.def->uses))
      return NULL;

   nir_block *header = phi->instr.block;
   if (header->cf_node.parent->type != nir_cf_node_loop)
      return NULL;

   nir_loop *loop = nir_cf_node_as_loop(header->cf_node.parent);
   if (header != nir_loop_first_block(loop) || !loop->info ||
       !loop->info->exact_trip_count_known || exec_list_length(&phi->srcs) != 2)
      return NULL;

   /* The analysis counts the passes that do not leave */
   uint64_t passes = (uint64_t)loop->info->max_trip_count + 1;
   if (passes * sum->bound > MAX_SUM)
      return NULL;

   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_src *first = nir_phi_get_src_from_block(phi, before);
   nir_foreach_phi_src(src, phi) {
      if (src != first) {
         if (src->src.ssa != root)
            return NULL;

         *latch = src->pred;
      }
   }

   b->cursor = nir_after_block_before_jump(before);
   nir_def *start = nir_imm_int(b, START_BITS);
   sum->rest = nir_iadd_imm(b, first->src.ssa, -START_BITS);
   sum->bound *= passes;

   nir_phi_instr *carried = nir_phi_instr_create(b->shader);
   nir_def_init(&carried->instr, &carried->def, 1, 32);
   nir_phi_instr_add_src(carried, before, start);
   sum->value = &carried->def;
   sum->at = &phi->instr;

   return carried;
}

/* The tree that ends in an addition, if it is worth a float's sum: one
 * difference alone costs what it did */
static bool
gather_tree(struct tree *tree, nir_instr *root)
{
   util_dynarray_clear(&tree->differences);
   util_dynarray_clear(&tree->others);
   gather(tree, root);

   unsigned nr =
      util_dynarray_num_elements(&tree->differences, struct difference);

   return nr >= 2 && nr <= MAX_SUM / 255;
}

static void
lower(nir_builder *b, nir_instr *root, struct tree *tree,
      struct hash_table *sums)
{
   if (!gather_tree(tree, root))
      UNREACHABLE("the roots were chosen by this");

   unsigned nr =
      util_dynarray_num_elements(&tree->differences, struct difference);
   unsigned nr_others = util_dynarray_num_elements(&tree->others, nir_scalar);
   nir_def *def = nir_instr_def(root);
   struct sum sum = {.bound = nr * 255};
   nir_phi_instr *carried = NULL;
   nir_block *latch = NULL;
   nir_scalar *from = NULL;

   util_dynarray_foreach(&tree->others, nir_scalar, s) {
      struct hash_entry *entry = _mesa_hash_table_search(sums, s->def);
      struct sum *before = entry ? entry->data : NULL;

      if (before && before->bound + sum.bound <= MAX_SUM) {
         sum.value = before->value;
         sum.rest = before->rest;
         sum.bound += before->bound;
         sum.at = before->at;
         from = s;
         break;
      }

      /* The float goes round with the differences alone */
      if (nr_others == 1)
         carried = carry_as_float(b, *s, def, &sum, &latch);

      if (carried) {
         from = s;
         break;
      }
   }

   b->cursor = nir_before_block_after_phis(root->block);
   if (!from) {
      sum.value = nir_imm_int(b, START_BITS);
      sum.rest = nir_imm_int(b, -START_BITS);
   }

   /* Each where it was summed, unless the sum they go on from comes later */
   qsort(tree->differences.data, nr, sizeof(struct difference), in_order);
   const struct difference *first = util_dynarray_begin(&tree->differences);
   bool late = sum.at && sum.at->block == root->block &&
               sum.at->index > first->at->index;

   util_dynarray_foreach(&tree->differences, struct difference, d) {
      b->cursor = nir_before_instr(late ? root : d->at);
      sum.value = add_difference(b, sum.value, d);
   }

   b->cursor = nir_before_instr(root);
   util_dynarray_foreach(&tree->others, nir_scalar, s) {
      if (s != from)
         sum.rest = nir_iadd(b, sum.rest, nir_channel(b, s->def, s->comp));
   }

   if (carried) {
      nir_phi_instr_add_src(carried, latch, sum.value);
      nir_instr_insert_before(nir_def_instr(from->def), &carried->instr);
   }

   nir_def *result = nir_iadd(b, sum.value, sum.rest);
   sum.at = root;
   _mesa_hash_table_insert(sums, result,
                           ralloc_memdup(sums, &sum, sizeof(sum)));
   nir_def_rewrite_uses(def, result);
}

bool
agx_nir_lower_sad(nir_shader *s)
{
   struct hash_table *sums = _mesa_pointer_hash_table_create(NULL);
   struct tree tree;
   struct util_dynarray roots;
   bool any = false;

   util_dynarray_init(&tree.differences, sums);
   util_dynarray_init(&tree.others, sums);
   util_dynarray_init(&roots, sums);

   nir_foreach_function_impl(impl, s) {
      util_dynarray_clear(&roots);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (is_addition(instr) && !is_inner(instr) &&
                gather_tree(&tree, instr))
               util_dynarray_append(&roots, instr);
         }
      }

      bool progress = util_dynarray_num_elements(&roots, nir_instr *) > 0;
      if (progress) {
         nir_builder b = nir_builder_create(impl);
         b.fp_math_ctrl = nir_fp_exact;

         nir_metadata_require(
            impl, nir_metadata_instr_index | nir_metadata_loop_analysis,
            (nir_variable_mode)0, (int)false);

         util_dynarray_foreach(&roots, nir_instr *, root)
            lower(&b, *root, &tree, sums);
      }

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   ralloc_free(sums);
   return any;
}
