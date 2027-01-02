/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_intrinsics.h"
#include "nir_opcodes.h"
#include "nir_range_analysis.h"

struct match {
   nir_scalar base, offset;
   bool sign_extend;
   uint8_t shift;
};

/* The greatest byte offset put into an instruction: as far as Apple's own G15
 * programs name one beside an index in a register (D3DMetal's shader cache of
 * Cyberpunk 2077, macOS 27.2.1: 11,149 such loads up to 7,184 B, 1,145 such
 * stores up to 272 B) */
#define MAX_LOAD_OFFSET  7184
#define MAX_STORE_OFFSET 272

struct lower_state {
   bool byte_index, offsets;
   unsigned *nr_offsets;

   nir_shader *shader;
   struct hash_table *bound_ht, *zeros_ht;
};

/* Whether every use of an index is an address's, so that the addition that
 * makes it goes when they name its source */
static bool
only_indexes(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
         bool load = intr->intrinsic == nir_intrinsic_load_agx ||
                     intr->intrinsic == nir_intrinsic_load_constant_agx;

         if (!(load && use == &intr->src[1]) &&
             !(intr->intrinsic == nir_intrinsic_store_agx &&
               use == &intr->src[2]))
            return false;
      } else if (user->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(user);
         if ((alu->op != nir_op_ulea_agx && alu->op != nir_op_ilea_agx) ||
             use != &alu->src[1].src)
            return false;
      } else {
         return false;
      }
   }

   return true;
}

/* The low bits a value has clear. An amul is an address's product, which
 * nothing else may assume not to wrap: its clear bits stay clear if it does. */
static unsigned
low_zeros(struct lower_state *st, nir_scalar x)
{
   if (!nir_scalar_is_alu(x) || nir_scalar_alu_op(x) != nir_op_amul)
      return nir_def_num_lsb_zero(st->zeros_ht, x);

   return nir_def_num_lsb_zero(st->zeros_ht, nir_scalar_chase_alu_src(x, 0)) +
          nir_def_num_lsb_zero(st->zeros_ht, nir_scalar_chase_alu_src(x, 1));
}

/* index = x + k, where x extended to 64 bits and then added to k is the sum
 * extended: k lies in bits that x has clear, or the sum stays in range. An
 * index that may wrap stays whole: Direct3D's shaders wrap theirs on purpose,
 * and a robust access's check was made on the sum of 32 bits. */
static bool
split_index(struct lower_state *st, nir_scalar index, bool sign_extend,
            nir_scalar *x, uint32_t *k)
{
   if (!nir_scalar_is_alu(index) || index.def->bit_size != 32)
      return false;

   nir_op op = nir_scalar_alu_op(index);
   if (op != nir_op_iadd && op != nir_op_ior)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(index, i);
      if (!nir_scalar_is_const(c))
         continue;

      *k = nir_scalar_as_uint(c);
      *x = nir_scalar_chase_alu_src(index, 1 - i);

      if (nir_scalar_is_const(*x) || *k > MAX_LOAD_OFFSET)
         return false;

      if (low_zeros(st, *x) >= util_last_bit(*k))
         return true;

      if (op == nir_op_ior)
         return false;

      uint32_t most = sign_extend ? INT32_MAX : UINT32_MAX;
      return nir_unsigned_upper_bound(st->shader, st->bound_ht, *x) <=
             most - *k;
   }

   return false;
}

/* The constants of an address into the instruction (AGX_G15_LAT=memoff): G15
 * adds a byte offset to the base and the shifted index, as Apple's programs
 * have it. shift is the index's, in bytes. */
static unsigned
fold_offset(struct lower_state *st, struct match *match, unsigned shift,
            unsigned align, unsigned max)
{
   unsigned offset = 0;
   nir_scalar x;
   uint32_t k;

   if (!match->offset.def || nir_scalar_is_const(match->offset))
      return 0;

   if (split_index(st, match->offset, match->sign_extend, &x, &k) &&
       only_indexes(match->offset.def) && ((uint64_t)k << shift) <= max &&
       ((k << shift) % align) == 0) {
      match->offset = x;
      offset = k << shift;
   }

   if (nir_scalar_is_alu(match->base) &&
       nir_scalar_alu_op(match->base) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(match->base, i);
         if (!nir_scalar_is_const(c))
            continue;

         uint64_t k64 = nir_scalar_as_uint(c);
         if (k64 <= max - offset && (k64 % align) == 0) {
            match->base = nir_scalar_chase_alu_src(match->base, 1 - i);
            offset += k64;
         }
         break;
      }
   }

   return offset;
}

static bool
pass(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *st = data;

   if (intr->intrinsic != nir_intrinsic_load_global &&
       intr->intrinsic != nir_intrinsic_load_global_constant &&
       intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap &&
       intr->intrinsic != nir_intrinsic_store_global)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned bitsize = intr->intrinsic == nir_intrinsic_store_global
                         ? nir_src_bit_size(intr->src[0])
                         : intr->def.bit_size;
   enum pipe_format format =
      bitsize == 64 /* G15's 64-bit max and min */
         ? PIPE_FORMAT_R32G32_UINT
         : util_format_get_array(UTIL_FORMAT_TYPE_UNSIGNED, bitsize, 1, false,
                                 true);
   unsigned format_shift = util_logbase2(util_format_get_blocksize(format));

   nir_src *orig_offset = nir_get_io_offset_src(intr);
   nir_scalar base = nir_scalar_resolved(orig_offset->ssa, 0);
   struct match match = {.base = base};
   bool shift_must_match =
      (intr->intrinsic == nir_intrinsic_global_atomic) ||
      (intr->intrinsic == nir_intrinsic_global_atomic_swap);
   unsigned max_shift = format_shift + (shift_must_match ? 0 : 2);

   /* G15 shifts a load's and a store's index by bytes, whatever the format */
   bool byte_index = st->byte_index && !shift_must_match && format_shift > 0;

   if (nir_scalar_is_alu(base)) {
      nir_op op = nir_scalar_alu_op(base);
      if (op == nir_op_ulea_agx || op == nir_op_ilea_agx) {
         unsigned shift = nir_scalar_as_uint(nir_scalar_chase_alu_src(base, 2));
         if (shift >= format_shift && shift <= max_shift) {
            match = (struct match){
               .base = nir_scalar_chase_alu_src(base, 0),
               .offset = nir_scalar_chase_alu_src(base, 1),
               .shift = shift - format_shift,
               .sign_extend = (op == nir_op_ilea_agx),
            };
         } else if (byte_index && shift <= 4) {
            match = (struct match){
               .base = nir_scalar_chase_alu_src(base, 0),
               .offset = nir_scalar_chase_alu_src(base, 1),
               .shift = AGX_MEM_BYTE_SHIFT | shift,
               .sign_extend = (op == nir_op_ilea_agx),
            };
         }
      } else if (op == nir_op_iadd) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar const_scalar = nir_scalar_chase_alu_src(base, i);
            if (!nir_scalar_is_const(const_scalar))
               continue;

            /* Put scalar into form (k*2^n), clamping n at the maximum hardware
             * shift.
             */
            int64_t raw_scalar = nir_scalar_as_uint(const_scalar);
            assert(raw_scalar != 0 && "must have been optimized out");

            uint32_t shift = MIN2(__builtin_ctz(raw_scalar), max_shift);
            int64_t k = raw_scalar >> shift;

            /* See if the reduced scalar is from a sign extension. We must have
             * at least the format shift to avoid underflowing.
             */
            if (k > INT32_MAX || k < INT32_MIN || shift < format_shift)
               break;

            /* Match the constant */
            match = (struct match){
               .base = nir_scalar_chase_alu_src(base, 1 - i),
               .offset = nir_get_scalar(nir_imm_int(b, k), 0),
               .shift = shift - format_shift,
               .sign_extend = true,
            };

            break;
         }
      }
   }

   unsigned imm = 0;
   if (st->offsets && !shift_must_match) {
      bool store = intr->intrinsic == nir_intrinsic_store_global;
      unsigned shift = (match.shift & AGX_MEM_BYTE_SHIFT)
                          ? match.shift & ~AGX_MEM_BYTE_SHIFT
                          : match.shift + format_shift;

      imm = fold_offset(st, &match, shift, 1u << format_shift,
                        store ? MAX_STORE_OFFSET : MAX_LOAD_OFFSET);
      if (imm && st->nr_offsets)
         ++*st->nr_offsets;
   }

   unsigned shift = match.shift | AGX_MEM_OFFSET(imm);

   nir_def *offset = match.offset.def != NULL
                        ? nir_channel(b, match.offset.def, match.offset.comp)
                        : nir_imm_int(b, 0);

   nir_def *new_base = nir_channel(b, match.base.def, match.base.comp);

   nir_def *repl = NULL;
   bool has_dest = (intr->intrinsic != nir_intrinsic_store_global);
   unsigned num_components = has_dest ? intr->def.num_components : 0;
   unsigned bit_size = has_dest ? intr->def.bit_size : 0;

   if (intr->intrinsic == nir_intrinsic_load_global) {
      repl = nir_load_agx(b, num_components, bit_size, new_base, offset,
                          .access = nir_intrinsic_access(intr), .base = shift,
                          .format = format, .sign_extend = match.sign_extend);

   } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
      repl = nir_load_constant_agx(b, num_components, bit_size, new_base,
                                   offset, .access = nir_intrinsic_access(intr),
                                   .base = shift, .format = format,
                                   .sign_extend = match.sign_extend);
   } else if (intr->intrinsic == nir_intrinsic_global_atomic) {
      repl =
         nir_global_atomic_agx(b, bit_size, new_base, offset, intr->src[1].ssa,
                               .access = nir_intrinsic_access(intr),
                               .atomic_op = nir_intrinsic_atomic_op(intr),
                               .sign_extend = match.sign_extend);
   } else if (intr->intrinsic == nir_intrinsic_global_atomic_swap) {
      repl = nir_global_atomic_swap_agx(
         b, bit_size, new_base, offset, intr->src[1].ssa, intr->src[2].ssa,
         .access = nir_intrinsic_access(intr),
         .atomic_op = nir_intrinsic_atomic_op(intr),
         .sign_extend = match.sign_extend);
   } else {
      nir_store_agx(b, intr->src[0].ssa, new_base, offset,
                    .access = nir_intrinsic_access(intr), .base = shift,
                    .format = format, .sign_extend = match.sign_extend);
   }

   if (repl)
      nir_def_rewrite_uses(&intr->def, repl);

   nir_instr_remove(&intr->instr);
   return true;
}

bool
agx_nir_lower_address(nir_shader *nir, bool byte_index, bool offsets,
                      unsigned *nr_offsets)
{
   bool progress = false;
   struct lower_state st = {
      .byte_index = byte_index,
      .offsets = offsets,
      .nr_offsets = nr_offsets,
      .shader = nir,
   };

   /* First, clean up as much as possible. This will make fusing more effective.
    */
   struct set *skip = _mesa_pointer_set_create(NULL);
   do {
      progress = false;
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, agx_nir_cleanup_amul);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
   } while (progress);
   _mesa_set_destroy(skip, NULL);

   /* Then, fuse as many lea as possible */
   NIR_PASS(progress, nir, agx_nir_fuse_lea);

   /* What the lea's replaced still reads their indices (only_indexes) */
   if (offsets)
      NIR_PASS(progress, nir, nir_opt_dce);

   /* Next, lower load/store using the lea's */
   st.bound_ht = _mesa_pointer_hash_table_create(NULL);
   st.zeros_ht = _mesa_pointer_hash_table_create(NULL);
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, pass,
            nir_metadata_control_flow, &st);
   _mesa_hash_table_destroy(st.bound_ht, NULL);
   _mesa_hash_table_destroy(st.zeros_ht, NULL);

   /* Finally, lower any leftover lea instructions back to ALU to let
    * nir_opt_algebraic simplify them from here.
    */
   NIR_PASS(progress, nir, agx_nir_lower_lea);
   NIR_PASS(progress, nir, nir_opt_dce);

   return progress;
}
