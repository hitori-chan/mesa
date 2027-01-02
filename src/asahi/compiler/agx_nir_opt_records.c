/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A robust load asks for each word it reads whether that lies in the buffer
 * (hk's lower_load_global_bounded_g15). A loop over lights or instances asks
 * that 10 to 40 times a pass,
 *
 *    s = x << 5
 *    base = s + 4 < n ? buffer : hole;  v = load(base + s + 4)
 *    y = s + 4 < n - 1 ? v.y : 0;  z = s + 4 < n - 2 ? v.z : 0; ...
 *
 * of which the draw can answer most before the loop:
 *
 * - An index that the code keeps at or under some number, a table's by an
 *   8-bit field, is in bounds in every pass if that number is.
 * - All of a record is in the buffer or none of it, if the buffer ends between
 *   two records, as every structured one does.
 *
 * So the loop is made two behind one test,
 *
 *    if (greatest index < n && every word of a record is in for the same x)
 *       loop { in = s < records << 5;  base = in ? buffer : hole; ... }
 *    else
 *       loop { as it was }
 *
 * and the first asks once a record, or not at all. The words that the hole
 * gives are zero, so what is read needs no select. The second loop, marked
 * cold, is right for every buffer: a record that the end cuts gives the words
 * before it. No loop is made two that agx_nir_unswitch_loops would take more
 * off, nor one in or around another that was.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* The least instructions to take off a pass: the test and the way round the
 * second loop are some four instructions and a jump, which costs about ten, a
 * loop that is entered */
#define MIN_GAIN 8

/* The most instructions a loop may have for each that a pass has less, which is
 * what the copy adds. It is chosen for the compile time, since a program with
 * such a loop is longer and compiled twice for its registers
 * (agx_keep_records): Cyberpunk 2077's programs take 0.3 % more instructions to
 * compile, at 16 3.1 %, and at 32 the corpora would take 19 %. Taken are 16 of
 * its programs, the froxels among them, one in 13 and 3.9 % faster in the game.
 * Left out are its G-buffer's, one in 15, no faster by more than the noise, its
 * programs of one in 25 to 28, no faster, and Elden Ring's lit programs, one in
 * 17 to 31, not timed.
 */
#define MAX_COPY 14

/* A compute program's loop with this many to take off may be longer: a light's
 * whole record asked for each pass, whose branches are then mostly left out, so
 * that the checks are a greater part of what runs than of the code. Of Cyberpunk
 * 2077's 685 compute programs 40 have one, 32 to 36 of some 1,090 instructions,
 * the three that light a raster frame among them. They are 1.6 times as long
 * with it, and the game's whole set takes 2.9 % more instructions to compile.
 */
#define LIGHTS_GAIN 32
#define LIGHTS_COPY 32
#define LIGHTS_SIZE 1536

/* The greatest index worth a test: past a constant buffer's 64 KiB in words, a
 * buffer hardly holds what a field could name */
#define MAX_INDEX 0x3fff

/* A size that every usual record divides, to see whether limits can agree */
#define SOME_SIZE (4 * 65536 * 3 * 5 * 7)

/* The high words of the addresses that a robust access out of bounds takes, a
 * load's and a store's (hk_shader.c's HK_G15_OOB_HI, HK_G15_SINK_HI) */
#define HOLE_HI 0x40
#define SINK_HI 0x70

/* ult(s + at + c, limit) */
struct part {
   nir_alu_instr *cmp;
   nir_def *limit;
   uint32_t c;

   /* The index's upper bound */
   uint32_t most;
};

/* The compares of one buffer's words in one record, which begins at s + at */
struct record {
   nir_scalar buffer, s;
   uint32_t at;

   /* The low bits of s and at that are zero, every c in them */
   unsigned shift;

   /* Every index has a bound, the greatest of them, and what a pass wins */
   bool bounded;
   uint32_t most;
   unsigned gain;

   struct util_dynarray parts;
};

struct state {
   nir_loop *loop;
   unsigned first, last;
};

static bool
in_loop(const struct state *st, const nir_block *block)
{
   return block->index >= st->first && block->index <= st->last;
}

/* A buffer's descriptor in memory that nothing writes, which may be read when
 * the loop does not */
static bool
is_descriptor(nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_global_constant &&
          nir_instr_can_speculate(instr);
}

/* Whether the loop computes a value from what is known before it */
static bool
can_precede(const struct state *st, nir_def *def, unsigned depth)
{
   nir_instr *instr = nir_def_instr(def);

   if (!in_loop(st, instr->block) || instr->type == nir_instr_type_load_const)
      return true;

   if (!depth)
      return false;

   if (is_descriptor(instr)) {
      return can_precede(st, nir_instr_as_intrinsic(instr)->src[0].ssa,
                         depth - 1);
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (!can_precede(st, alu->src[i].src.ssa, depth - 1))
         return false;
   }

   return true;
}

/* A load of memory that nothing writes, wherever it is read */
static bool
is_constant_load(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_load_global_constant ||
          ((intr->intrinsic == nir_intrinsic_load_constant_agx ||
            intr->intrinsic == nir_intrinsic_load_agx) &&
           nir_intrinsic_can_reorder(intr));
}

/* Whether a value is the same for the whole draw, so that the constant program
 * makes it if it has room. The test of a limit that is not would cost some ten
 * instructions a compare, in a loop in another each time that it is entered. */
static bool
known_to_draw(nir_def *def, unsigned *left)
{
   nir_instr *instr = nir_def_instr(def);

   if (*left == 0)
      return false;

   --*left;
   if (instr->type == nir_instr_type_load_const)
      return true;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (intr->intrinsic == nir_intrinsic_load_preamble ||
          intr->intrinsic == nir_intrinsic_unit_test_uniform_input)
         return true;

      if (!is_constant_load(intr))
         return false;

      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i) {
         if (!known_to_draw(intr->src[i].ssa, left))
            return false;
      }

      return true;
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (!known_to_draw(alu->src[i].src.ssa, left))
         return false;
   }

   return true;
}

/* Said of a value that some 60 others make at most */
static bool
is_known_to_draw(nir_def *def)
{
   unsigned left = 64;
   return known_to_draw(def, &left);
}

/* That value before the loop */
static nir_def *
before_loop(nir_builder *b, const struct state *st, nir_def *def,
            struct hash_table *made)
{
   nir_instr *instr = nir_def_instr(def);
   if (!in_loop(st, instr->block))
      return def;

   struct hash_entry *entry = _mesa_hash_table_search(made, def);
   if (entry)
      return entry->data;

   nir_instr *copy = nir_instr_clone(b->shader, instr);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_alu_instr *to = nir_instr_as_alu(copy);

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         to->src[i].src =
            nir_src_for_ssa(before_loop(b, st, alu->src[i].src.ssa, made));
   } else if (is_descriptor(instr)) {
      nir_instr_as_intrinsic(copy)->src[0] = nir_src_for_ssa(before_loop(
         b, st, nir_instr_as_intrinsic(instr)->src[0].ssa, made));
   }

   nir_builder_instr_insert(b, copy);
   _mesa_hash_table_insert(made, def, nir_instr_def(copy));
   return nir_instr_def(copy);
}

static bool
says_nonzero(nir_def *cond, bool taken, nir_def *def)
{
   nir_alu_instr *cmp = nir_def_as_alu_or_null(cond);
   if (!cmp || cmp->op != (taken ? nir_op_ine : nir_op_ieq) ||
       def->num_components != 1)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      if (cmp->src[i].src.ssa == def && nir_src_is_const(cmp->src[1 - i].src) &&
          nir_src_comp_as_uint(cmp->src[1 - i].src,
                               cmp->src[1 - i].swizzle[0]) == 0)
         return true;
   }

   return false;
}

static bool
leaves(struct exec_list *list)
{
   nir_cf_node *last =
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   return nir_block_ends_in_jump(nir_cf_node_as_block(last));
}

/* Whether a block runs only where the value is not zero: by the ifs around it
 * and those before it that leave where it is zero. Of a loop's variable, each
 * value it takes. */
static bool
is_nonzero_in(nir_def *def, nir_block *block, bool phis)
{
   for (nir_cf_node *n = &block->cf_node; n->type != nir_cf_node_function;
        n = n->parent) {
      for (nir_cf_node *p = nir_cf_node_prev(n); p; p = nir_cf_node_prev(p)) {
         if (p->type != nir_cf_node_if)
            continue;

         nir_if *nif = nir_cf_node_as_if(p);
         if ((leaves(&nif->then_list) &&
              says_nonzero(nif->condition.ssa, false, def)) ||
             (leaves(&nif->else_list) &&
              says_nonzero(nif->condition.ssa, true, def)))
            return true;
      }

      if (n->parent->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(n->parent);
         bool then = false;

         foreach_list_typed(nir_cf_node, m, node, &nif->then_list)
            then |= m == n;

         if (says_nonzero(nif->condition.ssa, then, def))
            return true;
      }
   }

   nir_instr *instr = nir_def_instr(def);
   if (!phis || instr->type != nir_instr_type_phi)
      return false;

   nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
      if (!is_nonzero_in(src->src.ssa, src->pred, false))
         return false;
   }

   return true;
}

/* The greatest value of a 32-bit integer by what makes it, ~0 for any: a
 * constant, iand, ior, ixor, umin, umax, bcsel, a shift by a constant, ubfe,
 * extract_u8 and _u16, u2u32, iadd and imul, the number of a bit of what is not
 * zero (else it is -1), and the first lane's of these. None that could wrap. */
static uint32_t
greatest(nir_scalar s, unsigned depth)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (s.def->bit_size > 32)
      return ~0;

   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);

   uint32_t any = BITFIELD_MASK(s.def->bit_size);

   /* What another lane has, it has made in the same way */
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(s.def);
   if (depth && intr && intr->def.num_components == 1 &&
       (intr->intrinsic == nir_intrinsic_read_first_invocation ||
        (intr->intrinsic == nir_intrinsic_read_invocation &&
         nir_def_is_intrinsic(intr->src[1].ssa) &&
         nir_def_as_intrinsic(intr->src[1].ssa)->intrinsic ==
            nir_intrinsic_first_invocation)))
      return greatest(nir_get_scalar(intr->src[0].ssa, 0), depth - 1);

   if (!depth || !nir_scalar_is_alu(s))
      return any;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (nir_op_infos[alu->op].output_size)
      return any;

   nir_scalar src[NIR_ALU_MAX_INPUTS];
   uint64_t v[NIR_ALU_MAX_INPUTS];
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (nir_op_infos[alu->op].input_sizes[i])
         return any;

      src[i] = nir_scalar_chase_alu_src(s, i);
      v[i] = greatest(src[i], depth - 1);
   }

   uint64_t r = any;
   switch (alu->op) {
   case nir_op_iand:
   case nir_op_umin:
      r = MIN2(v[0], v[1]);
      break;
   case nir_op_ior:
   case nir_op_ixor:
      r = BITFIELD64_MASK(util_last_bit64(v[0] | v[1]));
      break;
   case nir_op_umax:
      r = MAX2(v[0], v[1]);
      break;
   case nir_op_bcsel:
      r = MAX2(v[1], v[2]);
      break;
   case nir_op_iadd:
      r = v[0] + v[1];
      break;
   case nir_op_imul:
      r = v[0] * v[1];
      break;
   case nir_op_ishl:
   case nir_op_ushr:
      if (nir_scalar_is_const(src[1])) {
         unsigned by = nir_scalar_as_uint(src[1]) & (s.def->bit_size - 1);
         r = alu->op == nir_op_ishl ? v[0] << by : v[0] >> by;
      }
      break;
   case nir_op_ubfe:
      if (nir_scalar_is_const(src[2]))
         r = BITFIELD64_MASK(nir_scalar_as_uint(src[2]) & 31);
      break;
   case nir_op_extract_u8:
      r = MIN2(v[0], 0xff);
      break;
   case nir_op_extract_u16:
      r = MIN2(v[0], 0xffff);
      break;
   case nir_op_u2u32:
      r = src[0].def->bit_size <= 32 ? v[0] : any;
      break;
   case nir_op_ufind_msb:
   case nir_op_find_lsb: {
      nir_def *of = src[0].def;
      nir_alu_instr *low = nir_def_as_alu_or_null(of);

      /* x & -x is zero only where x is */
      if (low && low->op == nir_op_iand && low->def.num_components == 1) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_alu_instr *neg =
               nir_def_as_alu_or_null(low->src[i].src.ssa);

            if (neg && neg->op == nir_op_ineg &&
                neg->src[0].src.ssa == low->src[1 - i].src.ssa)
               of = neg->src[0].src.ssa;
         }
      }

      if (of->bit_size == 32 && is_nonzero_in(of, alu->instr.block, true))
         r = 31;
      break;
   }
   default:
      break;
   }

   return r <= any ? r : any;
}

/* A limit's value where every size it is made of is SOME_SIZE */
static uint32_t
some_value(nir_scalar s, unsigned depth)
{
   s = nir_scalar_resolved(s.def, s.comp);

   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);

   if (!depth || !nir_scalar_is_alu(s) || s.def->bit_size > 32)
      return SOME_SIZE;

   nir_op op = nir_scalar_alu_op(s);
   const nir_op_info *info = &nir_op_infos[op];
   nir_const_value value[NIR_ALU_MAX_INPUTS], *src[NIR_ALU_MAX_INPUTS], out;
   unsigned bits =
      nir_alu_type_get_type_size(info->output_type) ? 0 : s.def->bit_size;

   if (info->output_size)
      return SOME_SIZE;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (info->input_sizes[i])
         return SOME_SIZE;

      nir_scalar from = nir_scalar_chase_alu_src(s, i);
      if (from.def->bit_size > 32)
         return SOME_SIZE;

      value[i] = nir_const_value_for_raw_uint(some_value(from, depth - 1),
                                              from.def->bit_size);
      src[i] = &value[i];

      if (!nir_alu_type_get_type_size(info->input_types[i]))
         bits = from.def->bit_size;
   }

   nir_eval_const_opcode(op, &out, NULL, 1, bits, src, 0);
   return nir_const_value_as_uint(out, s.def->bit_size);
}

/* Whether some buffer holds each of the record's words as often as the others:
 * not where one index is checked against the lengths of two words */
static bool
may_agree(const struct record *r)
{
   uint32_t n = 0;
   bool first = true;

   util_dynarray_foreach(&r->parts, struct part, p) {
      uint32_t limit = some_value(nir_get_scalar(p->limit, 0), 8);
      uint32_t d = limit > p->c ? limit - p->c : 0;
      uint32_t m = DIV_ROUND_UP((uint64_t)d, 1ull << r->shift);

      if (!first && m != n)
         return false;

      n = m;
      first = false;
   }

   return true;
}

/* How many records of 2^shift words have their word c below the limit */
static nir_def *
build_records(nir_builder *b, nir_def *limit, uint32_t c, unsigned shift)
{
   nir_def *d = limit;

   if (c) {
      d = nir_bcsel(b, nir_ult(b, nir_imm_int(b, c), limit),
                    nir_iadd_imm(b, limit, -(int64_t)c), nir_imm_int(b, 0));
   }

   if (!shift)
      return d;

   nir_def *rest = nir_iand_imm(b, d, BITFIELD_MASK(shift));
   return nir_iadd(b, nir_ushr_imm(b, d, shift),
                   nir_b2i32(b, nir_ine_imm(b, rest, 0)));
}

/* The low bits of a value that its last shift or product leaves zero, also
 * where that wraps */
static unsigned
zero_bits(nir_scalar s)
{
   if (!nir_scalar_is_alu(s))
      return 0;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_ishl && op != nir_op_imul && op != nir_op_amul)
      return 0;

   for (unsigned i = op == nir_op_ishl ? 1 : 0; i < 2; ++i) {
      nir_scalar by = nir_scalar_chase_alu_src(s, i);
      if (!nir_scalar_is_const(by))
         continue;

      uint32_t k = nir_scalar_as_uint(by);
      return op == nir_op_ishl ? k & 31 : k ? ffs(k) - 1 : 0;
   }

   return 0;
}

static bool
is_const(nir_alu_instr *alu, unsigned src, uint32_t value)
{
   return nir_src_is_const(alu->src[src].src) &&
          nir_src_comp_as_uint(alu->src[src].src, alu->src[src].swizzle[0]) ==
             value;
}

static nir_alu_instr *
scalar_select(nir_def *def)
{
   nir_alu_instr *sel = nir_def_as_alu_or_null(def);
   return sel && sel->op == nir_op_bcsel && sel->def.num_components == 1 ? sel
                                                                         : NULL;
}

/* The compare that chooses an address's high word, the buffer's or the hole's,
 * and the buffer's */
static nir_alu_instr *
base_compare(nir_alu_instr *sel, nir_scalar *buffer)
{
   if (!is_const(sel, 2, HOLE_HI) && !is_const(sel, 2, SINK_HI))
      return NULL;

   *buffer = nir_scalar_resolved(sel->src[1].src.ssa, sel->src[1].swizzle[0]);
   return nir_def_as_alu_or_null(sel->src[0].src.ssa);
}

/* The compare on which a load reads the hole, and zero, not the buffer */
static nir_alu_instr *
load_compare(nir_def *value, nir_scalar *buffer)
{
   nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(value);
   if (!load || (load->intrinsic != nir_intrinsic_load_global &&
                 load->intrinsic != nir_intrinsic_load_global_constant))
      return NULL;

   nir_scalar at = nir_scalar_resolved(load->src[0].ssa, 0);
   if (!nir_scalar_is_alu(at) || nir_scalar_alu_op(at) != nir_op_iadd)
      return NULL;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar base = nir_scalar_chase_alu_src(at, i);

      if (!nir_scalar_is_alu(base) ||
          nir_scalar_alu_op(base) != nir_op_pack_64_2x32_split)
         continue;

      nir_scalar words[2];
      nir_alu_instr *sel[2];
      for (unsigned w = 0; w < 2; ++w) {
         words[w] = nir_scalar_chase_alu_src(base, w);
         words[w] = nir_scalar_resolved(words[w].def, words[w].comp);
         sel[w] = scalar_select(words[w].def);
      }

      if (!sel[0] || !sel[1] || !is_const(sel[0], 2, 0) ||
          !is_const(sel[1], 2, HOLE_HI) ||
          sel[0]->src[0].src.ssa != sel[1]->src[0].src.ssa)
         return NULL;

      /* The other addend is an offset, not a part of the hole's address */
      nir_scalar offset = nir_scalar_chase_alu_src(at, 1 - i);
      if (!nir_scalar_is_alu(offset) ||
          nir_scalar_alu_op(offset) != nir_op_u2u64 ||
          nir_scalar_chase_alu_src(offset, 0).def->bit_size != 32)
         return NULL;

      return base_compare(sel[1], buffer);
   }

   return NULL;
}

/* A select that gives zero for a word out of bounds: the compare on which its
 * load reads the hole */
static nir_alu_instr *
word_compare(nir_alu_instr *sel, nir_scalar *buffer)
{
   if (!is_const(sel, 2, 0))
      return NULL;

   nir_scalar word =
      nir_scalar_resolved(sel->src[1].src.ssa, sel->src[1].swizzle[0]);
   return load_compare(word.def, buffer);
}

/* The select whose condition a use is */
static nir_alu_instr *
selects(nir_src *use)
{
   if (nir_src_is_if(use) ||
       nir_src_use_instr(use)->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *sel = scalar_select(nir_instr_def(nir_src_use_instr(use)));
   return sel && use == &sel->src[0].src ? sel : NULL;
}

/* Whether a compare checks an access, and which buffer's */
static bool
is_check(nir_alu_instr *cmp, nir_scalar *buffer)
{
   nir_foreach_use_including_if(use, &cmp->def) {
      nir_alu_instr *sel = selects(use);

      if (sel && (base_compare(sel, buffer) || word_compare(sel, buffer)))
         return true;
   }

   return false;
}

static bool
match_part(const struct state *st, nir_alu_instr *cmp, struct part *part,
           struct record *r)
{
   if (cmp->op != nir_op_ult || cmp->def.num_components != 1 ||
       nir_src_bit_size(cmp->src[0].src) != 32)
      return false;

   nir_scalar index =
      nir_scalar_resolved(cmp->src[0].src.ssa, cmp->src[0].swizzle[0]);
   nir_def *limit = cmp->src[1].src.ssa;

   if (limit->num_components != 1 || nir_src_is_divergent(&cmp->src[1].src) ||
       !can_precede(st, limit, 8) || !is_known_to_draw(limit) ||
       !is_check(cmp, &r->buffer))
      return false;

   *part = (struct part){
      .cmp = cmp,
      .limit = limit,
      .most = greatest(index, 8),
   };
   r->s = index;
   r->shift = zero_bits(index);

   if (r->shift || !nir_scalar_is_alu(index))
      return true;

   nir_op op = nir_scalar_alu_op(index);
   if (op != nir_op_iadd && op != nir_op_ior)
      return true;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar by = nir_scalar_chase_alu_src(index, i);
      nir_scalar from = nir_scalar_chase_alu_src(index, 1 - i);
      from = nir_scalar_resolved(from.def, from.comp);

      if (!nir_scalar_is_const(by))
         continue;

      uint32_t c = nir_scalar_as_uint(by);
      unsigned shift = zero_bits(from);
      uint32_t low = c & BITFIELD_MASK(shift);

      if (op == nir_op_iadd || low == c) {
         r->s = from;
         r->at = c - low;
         r->shift = shift;
         part->c = low;
         break;
      }
   }

   return true;
}

static bool
has_part(const struct record *r, const nir_alu_instr *cmp)
{
   util_dynarray_foreach(&r->parts, struct part, p) {
      if (p->cmp == cmp)
         return true;
   }

   return false;
}

/* A word's select that the hole's zero makes needless */
static bool
is_needless(const struct record *r, nir_src *use)
{
   nir_scalar buffer;
   nir_alu_instr *sel = selects(use);
   nir_alu_instr *cmp = sel ? word_compare(sel, &buffer) : NULL;

   return cmp && has_part(r, cmp);
}

static unsigned
passes_of(const struct state *st, const nir_block *block)
{
   unsigned passes = 1;

   for (const nir_cf_node *n = block->cf_node.parent;
        n && n != &st->loop->cf_node; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         passes *= 4;
   }

   return passes;
}

/* The selects a pass of the loop has less. A check by an index that the loop,
 * or one in it, does not change leaves that loop anyway (nir_opt_preamble,
 * agx_opt_loop_motion). */
static unsigned
gain_of(const struct state *st, const struct record *r)
{
   if (can_precede(st, r->s.def, 8))
      return 0;

   unsigned most = passes_of(st, nir_def_block(r->s.def));
   unsigned gain = 0, kept = 0, own = 0;
   struct set *offsets = _mesa_pointer_set_create(NULL);

   util_dynarray_foreach(&r->parts, struct part, p) {
      nir_foreach_use_including_if(use, &p->cmp->def) {
         nir_alu_instr *sel = selects(use);
         if (!sel || !in_loop(st, sel->instr.block))
            continue;

         unsigned passes = MIN2(passes_of(st, sel->instr.block), most);
         gain += passes;

         if (r->bounded || is_needless(r, use))
            continue;

         /* The base's two stay once, a store's own offset for each */
         nir_def *offset = sel->src[1].src.ssa;
         bool found = true;
         if (!can_precede(st, offset, 8))
            _mesa_set_search_or_add(offsets, offset, &found);

         own += found ? 0 : passes;
         kept = MAX2(kept, 2 * passes);
      }
   }

   _mesa_set_destroy(offsets, NULL);
   kept += own;
   return gain > kept ? gain - kept : 0;
}

/* Whether the draw's buffers let the first loop do without the checks */
static nir_def *
build_test(nir_builder *b, const struct state *st,
           struct util_dynarray *records, struct util_dynarray *ends)
{
   struct hash_table *made = _mesa_pointer_hash_table_create(NULL);
   nir_def *test = NULL;

   util_dynarray_foreach(records, struct record, r) {
      nir_def *n = NULL;

      util_dynarray_foreach(&r->parts, struct part, p) {
         nir_def *limit = before_loop(b, st, p->limit, made);
         nir_def *t = NULL;

         if (r->bounded) {
            t = nir_ult(b, nir_imm_int(b, p->most), limit);
         } else {
            nir_def *m = build_records(b, limit, p->c, r->shift);

            if (n)
               t = nir_ieq(b, n, m);
            else
               n = m;
         }

         if (t)
            test = test ? nir_iand(b, test, t) : t;
      }

      if (n && r->shift) {
         nir_def *t = nir_ult_imm(b, n, BITFIELD_BIT(32 - r->shift));

         test = test ? nir_iand(b, test, t) : t;
         n = nir_ishl_imm(b, n, r->shift);
      }

      util_dynarray_append(ends, n);
   }

   _mesa_hash_table_destroy(made, NULL);
   return test ? test : nir_imm_true(b);
}

static void
version(nir_function_impl *impl, const struct state *st,
        struct util_dynarray *records)
{
   nir_loop *loop = st->loop;
   nir_builder bld = nir_builder_at(nir_before_cf_node(&loop->cf_node));
   nir_builder *b = &bld;

   struct util_dynarray ends;
   util_dynarray_init(&ends, NULL);
   nir_def *test = build_test(b, st, records, &ends);

   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   nir_loop *cold = agx_nir_version_loop(impl, loop, test, map);
   _mesa_hash_table_destroy(map, NULL);
   loop->versioned = cold->versioned = cold->cold = true;

   unsigned i = 0;
   util_dynarray_foreach(records, struct record, r) {
      nir_def *end = *util_dynarray_element(&ends, nir_def *, i++), *in;

      if (r->bounded) {
         b->cursor = nir_before_cf_node(&loop->cf_node);
         in = nir_imm_true(b);
      } else {
         nir_instr *instr = nir_def_instr(r->s.def);

         if (!in_loop(st, instr->block))
            b->cursor = nir_before_cf_node(&loop->cf_node);
         else if (instr->type == nir_instr_type_phi)
            b->cursor = nir_after_phis(instr->block);
         else
            b->cursor = nir_after_instr(instr);

         in = nir_ult(b, nir_iadd_imm(b, nir_mov_scalar(b, r->s), r->at), end);
      }

      /* The words first: the base's selects tell them */
      for (unsigned pass = 0; pass < 2; ++pass) {
         util_dynarray_foreach(&r->parts, struct part, p) {
            nir_foreach_use_including_if_safe(use, &p->cmp->def) {
               if (pass)
                  nir_src_rewrite(use, in);
               else if (!r->bounded && is_needless(r, use))
                  nir_src_rewrite(use, nir_imm_true(b));
            }
         }
      }
   }

   util_dynarray_fini(&ends);
   nir_progress(true, impl, nir_metadata_none);
}

static void
add_part(struct util_dynarray *records, const struct record *like,
         const struct part *part)
{
   util_dynarray_foreach(records, struct record, r) {
      if (nir_scalar_equal(r->s, like->s) && r->at == like->at &&
          nir_scalar_equal(r->buffer, like->buffer)) {
         util_dynarray_append(&r->parts, *part);
         return;
      }
   }

   struct record r = *like;
   util_dynarray_init(&r.parts, NULL);
   util_dynarray_append(&r.parts, *part);
   util_dynarray_append(records, r);
}

/* Whether the test asks if a buffer is as long as a record's index may be: only
 * up to the shortest length worth it, or one within twice that. The greater a
 * bound, the less it says of the buffer: a field of 8 bits into a table behind
 * Cyberpunk 2077's lights could reach 2,304 vectors, where the buffer has 464
 * and the lights take 256.
 */
static bool
is_asked(struct util_dynarray *records, const struct record *r)
{
   unsigned below = 0;

   util_dynarray_foreach(records, struct record, o) {
      if (o->bounded && 2 * o->most < r->most &&
          nir_scalar_equal(o->buffer, r->buffer))
         below += o->gain;
   }

   return below < MIN_GAIN;
}

/* Whether what a pass has less is worth the loop's copy */
static bool
is_worth(unsigned gain, unsigned size, bool compute)
{
   if (gain >= MIN_GAIN && gain * MAX_COPY >= size)
      return true;

   return compute && gain >= LIGHTS_GAIN && gain * LIGHTS_COPY >= size;
}

static bool
try_loop(nir_function_impl *impl, nir_loop *loop, unsigned *total)
{
   unsigned size, pass;
   bool compute = impl->function->shader->info.stage == MESA_SHADER_COMPUTE;

   if (!agx_nir_can_version_loop(
          loop, compute ? LIGHTS_SIZE : AGX_MAX_VERSIONED_INSTRS, &size, &pass))
      return false;

   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_divergence);

   struct state st = {
      .loop = loop,
      .first = nir_loop_first_block(loop)->index,
      .last = nir_loop_last_block(loop)->index,
   };

   struct util_dynarray records, good;
   util_dynarray_init(&records, NULL);
   util_dynarray_init(&good, NULL);

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         struct part part;
         struct record r = {0};

         if (instr->type == nir_instr_type_alu &&
             match_part(&st, nir_instr_as_alu(instr), &part, &r))
            add_part(&records, &r, &part);
      }
   }

   /* Only the records with something to win */
   unsigned gain = 0;
   util_dynarray_foreach(&records, struct record, r) {
      r->bounded = true;
      r->most = 0;
      util_dynarray_foreach(&r->parts, struct part, p) {
         r->bounded &= p->most <= MAX_INDEX;
         r->most = MAX2(r->most, p->most);
      }

      r->gain = gain_of(&st, r);
   }

   util_dynarray_foreach(&records, struct record, r) {
      if (r->gain &&
          (r->bounded ? is_asked(&records, r) : may_agree(r))) {
         gain += r->gain;
         util_dynarray_append(&good, *r);
      }
   }

   bool progress =
      is_worth(gain, size, compute) && gain > agx_nir_unswitch_gain(impl, loop);
   if (progress) {
      nir_metadata_require(impl, nir_metadata_block_index);
      version(impl, &st, &good);
      *total += gain;
   }

   util_dynarray_foreach(&records, struct record, r)
      util_dynarray_fini(&r->parts);
   util_dynarray_fini(&records);
   util_dynarray_fini(&good);

   return progress;
}

/* The outermost loop that is worth it; the list is not the same after */
static bool
visit_list(nir_function_impl *impl, struct exec_list *list, unsigned *total)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         if (visit_list(impl, &nif->then_list, total) ||
             visit_list(impl, &nif->else_list, total))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);

         if (!loop->versioned &&
             (try_loop(impl, loop, total) ||
              visit_list(impl, &loop->body, total)))
            return true;
      }
   }

   return false;
}

/* gain: the selects that a pass of each such loop has less, all together */
bool
agx_nir_opt_records(nir_shader *shader, unsigned *gain)
{
   bool any = false;
   *gain = 0;

   nir_foreach_function_impl(impl, shader) {
      bool progress = false;

      while (visit_list(impl, &impl->body, gain))
         progress = true;

      any |= nir_progress(progress, impl, nir_metadata_none);
   }

   return any;
}

static bool
is_within(const nir_block *block, const nir_loop *loop)
{
   for (const nir_cf_node *n = &block->cf_node; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }

   return false;
}

static bool
is_read_in(nir_def *def, const nir_loop *loop)
{
   nir_foreach_use_including_if(use, def) {
      if (is_within(nir_src_get_block(use), loop))
         return true;
   }

   return false;
}

/* No register for it as it is */
static bool
is_free(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   return instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          (instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(instr)->intrinsic ==
              nir_intrinsic_load_preamble);
}

/* How many instructions make a value from before a loop again in it, from what
 * is free and from what the loop reads anyway; MAX_REMADE + 1: too many, or it
 * can't. loads: more by the loads among them. */
#define MAX_REMADE 8

/* The loads that a pass may have more, for all values together */
#define MAX_LOADS 2

static unsigned
nr_remade(nir_def *def, const nir_loop *loop, unsigned depth, unsigned *loads)
{
   nir_instr *instr = nir_def_instr(def);
   const unsigned never = MAX_REMADE + 1;
   nir_src *srcs[8];
   unsigned nr = 0, n = 1, in = 0;

   if (depth == MAX_REMADE)
      return never;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_infos[alu->op].num_inputs > ARRAY_SIZE(srcs))
         return never;

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         srcs[nr++] = &alu->src[i].src;
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (!is_constant_load(intr))
         return never;

      ++in;
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i)
         srcs[nr++] = &intr->src[i];
   } else {
      return never;
   }

   for (unsigned i = 0; i < nr && n < never; ++i) {
      if (is_free(srcs[i]->ssa))
         continue;

      unsigned its = 0;
      unsigned more = nr_remade(srcs[i]->ssa, loop, depth + 1, &its);
      if (more < never) {
         n += more;
         in += its;
      } else if (!is_read_in(srcs[i]->ssa, loop)) {
         return never;
      }
   }

   *loads += in;
   return MIN2(n, never);
}

static nir_def *
remake(nir_builder *b, nir_def *def, const nir_loop *loop,
       struct hash_table *map)
{
   struct hash_entry *had = _mesa_hash_table_search(map, def);
   if (had)
      return had->data;

   nir_instr *clone = nir_instr_clone(b->shader, nir_def_instr(def));
   nir_def *made = nir_instr_def(clone);
   nir_src *srcs[8];
   unsigned nr = 0;

   if (clone->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(clone);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         srcs[nr++] = &alu->src[i].src;
   } else {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(clone);
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i)
         srcs[nr++] = &intr->src[i];
   }

   nir_def *from[8];
   for (unsigned i = 0; i < nr; ++i) {
      unsigned loads = 0;
      from[i] = srcs[i]->ssa;
      if (!is_free(from[i]) &&
          nr_remade(from[i], loop, 1, &loads) <= MAX_REMADE)
         from[i] = remake(b, from[i], loop, map);
   }

   nir_builder_instr_insert(b, clone);
   for (unsigned i = 0; i < nr; ++i)
      nir_src_rewrite(srcs[i], from[i]);

   _mesa_hash_table_insert(map, def, made);
   return made;
}

struct wanted {
   nir_def *def;
   nir_block *in;
};

static bool
collect(nir_src *src, void *data)
{
   struct set *defs = data;
   _mesa_set_add(defs, src->ssa);
   return true;
}

static bool
remake_in(nir_function_impl *impl, nir_loop *loop)
{
   unsigned first = nir_loop_first_block(loop)->index;
   unsigned last = nir_loop_last_block(loop)->index;
   unsigned loads = 0;
   struct set *defs = _mesa_pointer_set_create(NULL);
   struct util_dynarray wanted;
   util_dynarray_init(&wanted, NULL);

   /* In the program's order, that the code is the same each time */
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block)
         nir_foreach_src(instr, collect, defs);

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         collect(&nif->condition, defs);
   }

   nir_foreach_block(block, impl) {
      if (block->index >= first)
         break;

      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !_mesa_set_search(defs, def) || is_free(def))
            continue;

         unsigned its = 0, n = nr_remade(def, loop, 0, &its);
         if (n > MAX_REMADE || loads + its > MAX_LOADS ||
             (n > 1 && !is_known_to_draw(def)))
            continue;

         /* Held past the loop all the same? */
         struct wanted w = {def};
         bool after = false;
         nir_foreach_use_including_if(use, def) {
            nir_block *at = nir_src_get_block(use);
            after |= at->index > last;
            if (is_within(at, loop))
               w.in = nir_dominance_lca(w.in, at);
         }

         if (!after && w.in) {
            util_dynarray_append(&wanted, w);
            loads += its;
         }
      }
   }

   util_dynarray_foreach(&wanted, struct wanted, w) {
      /* Ahead of the first that reads it there; a phi does so elsewhere */
      nir_builder b = nir_builder_at(nir_after_block_before_jump(w->in));
      nir_foreach_instr(at, w->in) {
         bool reads = false;
         nir_foreach_use(use, w->def)
            reads |= at->type != nir_instr_type_phi &&
                     nir_src_use_instr(use) == at;

         if (reads) {
            b.cursor = nir_before_instr(at);
            break;
         }
      }

      struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
      nir_def *made = remake(&b, w->def, loop, map);

      nir_foreach_use_including_if_safe(use, w->def) {
         bool in_map = false;
         if (!nir_src_is_if(use)) {
            hash_table_foreach(map, entry)
               in_map |= nir_def_instr((nir_def *)entry->data) ==
                         nir_src_use_instr(use);
         }

         if (!in_map && is_within(nir_src_get_block(use), loop))
            nir_src_rewrite(use, made);
      }
      _mesa_hash_table_destroy(map, NULL);
   }

   bool progress = util_dynarray_num_elements(&wanted, struct wanted);
   util_dynarray_fini(&wanted);
   _mesa_set_destroy(defs, NULL);
   return progress;
}

/* pack(in ? buffer.x : hole.x, in ? buffer.y : hole.y), in = index < limit,
 * with all but the index in no register */
static bool
is_checked_base(nir_def *base, nir_def *index)
{
   nir_alu_instr *pack = nir_def_as_alu_or_null(base), *first = NULL;
   if (!pack || pack->op != nir_op_pack_64_2x32_split)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_alu_instr *sel = nir_src_as_alu(pack->src[i].src);
      nir_alu_instr *cmp = sel && sel->op == nir_op_bcsel
                              ? nir_src_as_alu(sel->src[0].src)
                              : NULL;

      if (!cmp || cmp->op != nir_op_ult || cmp->src[0].src.ssa != index ||
          !is_free(cmp->src[1].src.ssa) || !is_free(sel->src[1].src.ssa) ||
          !is_free(sel->src[2].src.ssa))
         return false;

      /* One compare for both words, or two of the same */
      if (first && !nir_alu_srcs_equal(first, cmp, 1, 1))
         return false;

      first = cmp;
   }

   return true;
}

/* A record's base is now one for all its words, so a read on a branch further
 * down would hold its two registers over the loop's body, for which the loop as
 * it was held nothing: the branch selects it again, by the index that it needs
 * anyway. */
static bool
remake_bases(nir_function_impl *impl, nir_loop *loop)
{
   bool progress = false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      struct hash_table *map = _mesa_pointer_hash_table_create(NULL);

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_agx &&
             intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;

         nir_def *base = intr->src[0].ssa;
         if (nir_def_block(base) == block ||
             !is_checked_base(base, intr->src[1].ssa))
            continue;

         struct hash_entry *had = _mesa_hash_table_search(map, base);
         nir_def *made = had ? had->data : NULL;
         if (!made) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_alu_instr *pack = nir_def_as_alu(base);
            nir_def *in = NULL, *words[2];

            for (unsigned i = 0; i < 2; ++i) {
               nir_alu_instr *sel = nir_src_as_alu(pack->src[i].src);
               if (!in) {
                  nir_alu_instr *cmp = nir_src_as_alu(sel->src[0].src);
                  in = nir_ult(&b, nir_ssa_for_alu_src(&b, cmp, 0),
                               nir_ssa_for_alu_src(&b, cmp, 1));
               }

               words[i] = nir_bcsel(&b, in, nir_ssa_for_alu_src(&b, sel, 1),
                                    nir_ssa_for_alu_src(&b, sel, 2));
            }

            made = nir_pack_64_2x32_split(&b, words[0], words[1]);
            _mesa_hash_table_insert(map, base, made);
         }

         nir_src_rewrite(&intr->src[0], made);
         progress = true;
      }

      _mesa_hash_table_destroy(map, NULL);
   }

   return progress;
}

/*
 * What the constant program has no room for lies in registers from where it is
 * made to the last loop that reads it: the loop that hardly ever runs makes
 * its own again each pass, and the program has the threads it can: Cyberpunk
 * 2077's froxels 704, not 640, for 5 % more instructions there and no more
 * loads than the loop had. What a lane alone knows stays, but where one
 * instruction makes it of what the loop reads. The originals that nothing reads
 * any more are left for nir_opt_dce.
 */
bool
agx_nir_remake_cold(nir_shader *shader)
{
   bool any = false;

   nir_foreach_function_impl(impl, shader) {
      bool progress = false;
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_dominance_lca);

      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);

         if (!next || next->type != nir_cf_node_loop)
            continue;

         nir_loop *loop = nir_cf_node_as_loop(next);
         if (loop->cold)
            progress |= remake_in(impl, loop);
         else if (loop->versioned)
            progress |= remake_bases(impl, loop);
      }

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}

/* The loops that run behind a test, one of two each, up to 255 */
unsigned
agx_nir_count_cold(nir_shader *shader)
{
   unsigned n = 0;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);

         n += next && next->type == nir_cf_node_loop &&
              nir_cf_node_as_loop(next)->cold;
      }
   }

   return MIN2(n, UINT8_MAX);
}

/* Whether a node runs only where a test failed: in a loop that hardly ever
 * runs, or on the side of the test with one */
bool
agx_nir_is_cold(const nir_cf_node *node)
{
   for (; node; node = node->parent) {
      if (node->type == nir_cf_node_loop &&
          nir_cf_node_as_loop((nir_cf_node *)node)->cold)
         return true;

      if (!node->parent || node->parent->type != nir_cf_node_if)
         continue;

      for (int dir = 0; dir < 2; ++dir) {
         for (const nir_cf_node *n = node; n;
              n = dir ? nir_cf_node_next((nir_cf_node *)n)
                      : nir_cf_node_prev((nir_cf_node *)n)) {
            if (n->type == nir_cf_node_loop &&
                nir_cf_node_as_loop((nir_cf_node *)n)->cold)
               return true;
         }
      }
   }

   return false;
}
