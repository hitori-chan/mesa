/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2021 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"

UNUSED static void
print_copy(const struct agx_copy *cp)
{
   printf("%sr%u = ", cp->dest_mem ? "m" : "", cp->dest);
   agx_print_index(cp->src, false, stdout);
   printf("\n");
}

UNUSED static void
print_copies(const struct agx_copy *copies, unsigned nr)
{
   printf("[\n");

   for (unsigned i = 0; i < nr; ++i) {
      printf("  ");
      print_copy(&copies[i]);
   }

   printf("]\n");
}

/*
 * Emits code for
 *
 *    for (int i = 0; i < n; ++i)
 *       registers[dests[i]] = registers[srcs[i]];
 *
 * ...with all copies happening in parallel.
 *
 * That is, emit machine instructions equivalent to a parallel copy. This is
 * used to lower not only parallel copies but also collects and splits, which
 * also have parallel copy semantics.
 *
 * We only handles register-register copies, not general agx_index sources. This
 * suffices for its internal use for register allocation.
 */

/* The spiller's registers for memory copies, where it holds them back: r1 for
 * a copy, r2 and r3 for a swap */
static const unsigned reserved_mem_temps[3] = {2, 4, 6};

static void
do_copy(agx_builder *b, const struct agx_copy *copy, const unsigned *mem_temp)
{
   agx_index dst = copy->dest_mem
                      ? agx_memory_register(copy->dest, copy->src.size)
                      : agx_register(copy->dest, copy->src.size);

   if (copy->dest_mem && copy->src.memory) {
      /* Memory-memory copies need to be lowered to memory-register and
       * register-memory, using a reserved scratch register.
       */
      agx_index scratch_reg = agx_register(mem_temp[0], copy->src.size);
      agx_mov_to(b, scratch_reg, copy->src);
      agx_mov_to(b, dst, scratch_reg);
   } else if (copy->dest_mem && copy->src.type != AGX_INDEX_REGISTER) {
      /* A constant or a uniform to memory (AGX_G15_SPILL=immphi) goes through
       * the same register: the memory copies are lowered after the registers'
       */
      agx_index scratch_reg = agx_register(mem_temp[0], copy->src.size);

      if (copy->src.type == AGX_INDEX_IMMEDIATE)
         agx_mov_imm_to(b, scratch_reg, copy->src.value);
      else
         agx_mov_to(b, scratch_reg, copy->src);

      agx_mov_to(b, dst, scratch_reg);
   } else if (copy->src.type == AGX_INDEX_IMMEDIATE) {
      agx_mov_imm_to(b, dst, copy->src.value);
   } else {
      agx_mov_to(b, dst, copy->src);
   }
}

static void
do_swap(agx_builder *b, const struct agx_copy *copy, const unsigned *mem_temp)
{
   assert(copy->src.type == AGX_INDEX_REGISTER && "only GPRs are swapped");

   if (copy->dest == copy->src.value)
      return;

   agx_index x = copy->dest_mem
                    ? agx_memory_register(copy->dest, copy->src.size)
                    : agx_register(copy->dest, copy->src.size);
   agx_index y = copy->src;
   assert(x.memory == y.memory);

   /* Memory-memory swaps lowered here, GPR swaps lowered later */
   if (x.memory) {
      agx_index temp1 = agx_register(mem_temp[1], copy->src.size);
      agx_index temp2 = agx_register(mem_temp[2], copy->src.size);

      agx_mov_to(b, temp1, x);
      agx_mov_to(b, temp2, y);
      agx_mov_to(b, y, temp1);
      agx_mov_to(b, x, temp2);
   } else {
      agx_swap(b, x, y);
   }
}

struct copy_ctx {
   /* Number of copies being processed */
   unsigned entry_count;

   /* For each physreg, the number of pending copy entries that use it as a
    * source. Once this drops to zero, then the physreg is unblocked and can
    * be moved to.
    */
   unsigned *physreg_use_count;

   /* For each physreg, the pending copy_entry that uses it as a dest. */
   struct agx_copy **physreg_dest;

   struct agx_copy *entries;
};

static bool
entry_blocked(struct agx_copy *entry, struct copy_ctx *ctx)
{
   for (unsigned i = 0; i < agx_size_align_16(entry->src.size); i++) {
      if (ctx->physreg_use_count[entry->dest + i] != 0)
         return true;
   }

   return false;
}

static bool
is_real(struct agx_copy *entry)
{
   return entry->src.type == AGX_INDEX_REGISTER &&
          entry->dest_mem == entry->src.memory;
}

/* TODO: Generalize to other bit sizes */
static void
split_32bit_copy(struct copy_ctx *ctx, struct agx_copy *entry)
{
   assert(!entry->done);
   assert(is_real(entry));
   assert(agx_size_align_16(entry->src.size) == 2);
   struct agx_copy *new_entry = &ctx->entries[ctx->entry_count++];

   new_entry->dest = entry->dest + 1;
   new_entry->dest_mem = entry->dest_mem;
   new_entry->src = entry->src;
   new_entry->src.value += 1;
   new_entry->done = false;
   entry->src.size = AGX_SIZE_16;
   new_entry->src.size = AGX_SIZE_16;
   ctx->physreg_dest[entry->dest + 1] = new_entry;
}

/* The length of the register cycle entry is in, all of one size and each
 * reading the whole of the one before's destination, or 0 when it is not
 * such a cycle */
static unsigned
cycle_length(struct copy_ctx *ctx, struct agx_copy *entry)
{
   unsigned size = agx_size_align_16(entry->src.size);
   struct agx_copy *cur = entry;

   for (unsigned n = 1; n <= ctx->entry_count; ++n) {
      struct agx_copy *next = ctx->physreg_dest[cur->src.value];

      if (!next || next->done || !is_real(next) ||
          agx_size_align_16(next->src.size) != size ||
          next->dest != cur->src.value)
         return 0;

      if (next == entry)
         return n;

      cur = next;
   }

   return 0;
}

/* AGX_G15_SPILL=swap: a cycle of n copies resolved through a free register in
 * n + 1 moves, not by n - 1 swaps (each three xors). The register takes one
 * destination's old value, whose readers read the register instead; the
 * cycle is then a path. Only for cycles of three or more: a pair is one swap,
 * three instructions either way (one for a register's two halves). */
static bool
break_cycle_with_temp(agx_builder *b, struct copy_ctx *ctx, unsigned temp)
{
   for (unsigned i = 0; i < ctx->entry_count; i++) {
      struct agx_copy *entry = &ctx->entries[i];

      if (entry->done || !is_real(entry) || entry->dest == entry->src.value ||
          cycle_length(ctx, entry) < 3)
         continue;

      unsigned size = agx_size_align_16(entry->src.size);
      bool within = true;

      /* Every reader of the destination reads within it (not a 32-bit copy
       * across a 16-bit destination) */
      for (unsigned j = 0; j < ctx->entry_count; j++) {
         struct agx_copy *reader = &ctx->entries[j];
         unsigned rsize = agx_size_align_16(reader->src.size);

         if (!reader->done && is_real(reader) &&
             reader->src.value + rsize > entry->dest &&
             reader->src.value < entry->dest + size)
            within &= reader->src.value >= entry->dest &&
                      reader->src.value + rsize <= entry->dest + size;
      }

      if (!within)
         continue;

      agx_mov_to(b, agx_register(temp, entry->src.size),
                 agx_register(entry->dest, entry->src.size));

      for (unsigned j = 0; j < ctx->entry_count; j++) {
         struct agx_copy *reader = &ctx->entries[j];
         unsigned rsize = agx_size_align_16(reader->src.size);

         if (reader->done || !is_real(reader) ||
             reader->src.value + rsize <= entry->dest ||
             reader->src.value >= entry->dest + size)
            continue;

         unsigned to = temp + (reader->src.value - entry->dest);

         for (unsigned k = 0; k < rsize; k++) {
            ctx->physreg_use_count[reader->src.value + k]--;
            ctx->physreg_use_count[to + k]++;
         }

         reader->src.value = to;
      }

      return true;
   }

   return false;
}

/* AGX_G15_SPILL=immonce: the slots' constants and uniforms after the copies
 * between slots, each moved to the temporary once for every slot it goes to
 * (a join's running sums, all zero on the edge around the code that adds to
 * them). What reads their slots is done by then, but for the cycles, which
 * hold none of them. */
static void
copy_constants_once(agx_builder *b, struct copy_ctx *ctx,
                    const unsigned *mem_temp)
{
   for (unsigned i = 0; i < ctx->entry_count; i++) {
      struct agx_copy *entry = &ctx->entries[i];

      if (entry->done || is_real(entry))
         continue;

      assert(!entry_blocked(entry, ctx));
      do_copy(b, entry, mem_temp);
      entry->done = true;

      /* Straight from a register, which holds it still */
      if (entry->src.type == AGX_INDEX_REGISTER)
         continue;

      for (unsigned j = i + 1; j < ctx->entry_count; j++) {
         struct agx_copy *same = &ctx->entries[j];

         if (same->done || is_real(same) ||
             same->src.type != entry->src.type ||
             same->src.value != entry->src.value ||
             same->src.size != entry->src.size)
            continue;

         assert(!entry_blocked(same, ctx));
         agx_mov_to(b, agx_memory_register(same->dest, same->src.size),
                    agx_register(mem_temp[0], same->src.size));
         same->done = true;
      }
   }
}

static void
agx_emit_parallel_copies_for_class(agx_builder *b, struct agx_copy *copies,
                                   unsigned num_copies, unsigned num_regs,
                                   bool cls, unsigned temp,
                                   const unsigned *mem_temp)
{
   /* First, lower away 64-bit copies to smaller chunks, since we don't have
    * 64-bit ALU so we always want to split.
    */
   struct agx_copy *copies2 = calloc(sizeof(copies[0]), num_copies * 2);
   unsigned num_copies2 = 0;
   bool g15 = b->shader->key && b->shader->key->dev.gpu_generation >= 15;
   bool once = cls && g15 && (agx_g15_spill() & AGX_G15_SPILL_IMMONCE);

   for (unsigned i = 0; i < num_copies; ++i) {
      struct agx_copy copy = copies[i];

      /* Filter by class */
      if (copy.dest_mem != cls)
         continue;

      assert(copy.dest < num_regs);

      /* G15: a spill slot is a whole 32-bit word (agx_ra), so a 16-bit
       * memory-memory copy moves the word: split into halves, it moved 16-bit
       * data at 2 B stack offsets, which are not known to work */
      if (cls && copy.src.memory && copy.src.size == AGX_SIZE_16 && g15) {
         assert(!(copy.dest & 1) && !(copy.src.value & 1) && "word slots");
         copy.src.size = AGX_SIZE_32;
      }

      if (copy.src.size == AGX_SIZE_64) {
         copy.src.size = AGX_SIZE_32;
         copies2[num_copies2++] = copy;

         if (copy.src.type == AGX_INDEX_IMMEDIATE) {
            static_assert(sizeof(copy.src.value) * 8 == 32, "known size");
            copy.src.value = 0;
         } else {
            assert(copy.src.type == AGX_INDEX_REGISTER ||
                   copy.src.type == AGX_INDEX_UNIFORM);

            copy.src.value += 2;
         }

         copy.dest += 2;
         copies2[num_copies2++] = copy;
      } else {
         copies2[num_copies2++] = copy;
      }
   }

   copies = copies2;
   num_copies = num_copies2;

   /* Set up the bookkeeping */
   struct copy_ctx _ctx = {.entry_count = num_copies};
   struct copy_ctx *ctx = &_ctx;

   ctx->physreg_dest = calloc(num_regs, sizeof(*ctx->physreg_dest));
   ctx->physreg_use_count = calloc(num_regs, sizeof(*ctx->physreg_use_count));
   ctx->entries = calloc(num_regs, sizeof(*ctx->entries));

   for (unsigned i = 0; i < ctx->entry_count; i++) {
      struct agx_copy *entry = &copies[i];

      ctx->entries[i] = *entry;

      for (unsigned j = 0; j < agx_size_align_16(entry->src.size); j++) {
         if (is_real(entry))
            ctx->physreg_use_count[entry->src.value + j]++;

         /* Copies should not have overlapping destinations. */
         assert(!ctx->physreg_dest[entry->dest + j]);
         ctx->physreg_dest[entry->dest + j] = &ctx->entries[i];
      }
   }

   /* Try to vectorize aligned 16-bit copies to use 32-bit operations instead */
   for (unsigned i = 0; i < ctx->entry_count; i++) {
      struct agx_copy *entry = &ctx->entries[i];
      if (entry->src.size != AGX_SIZE_16)
         continue;

      if ((entry->dest & 1) || (entry->src.value & 1))
         continue;

      if (entry->src.type != AGX_INDEX_UNIFORM &&
          entry->src.type != AGX_INDEX_REGISTER)
         continue;

      unsigned next_dest = entry->dest + 1;
      assert(next_dest < num_regs && "aligned reg");

      struct agx_copy *next_copy = ctx->physreg_dest[next_dest];
      if (!next_copy)
         continue;

      assert(next_copy->dest == next_dest && "data structure invariant");
      assert(next_copy->src.size == AGX_SIZE_16 && "unaligned copy");

      if (next_copy->src.type != entry->src.type)
         continue;

      if (next_copy->src.value != (entry->src.value + 1))
         continue;

      /* Vectorize the copies */
      ctx->physreg_dest[next_dest] = entry;
      entry->src.size = AGX_SIZE_32;
      next_copy->done = true;
   }

   bool progress = true;
   while (progress) {
      progress = false;

      /* Step 1: resolve paths in the transfer graph. This means finding
       * copies whose destination aren't blocked by something else and then
       * emitting them, continuing this process until every copy is blocked
       * and there are only cycles left.
       *
       * TODO: We should note that src is also available in dest to unblock
       * cycles that src is involved in.
       */

      for (unsigned i = 0; i < ctx->entry_count; i++) {
         struct agx_copy *entry = &ctx->entries[i];
         if (once && !is_real(entry))
            continue;

         if (!entry->done && !entry_blocked(entry, ctx)) {
            entry->done = true;
            progress = true;
            do_copy(b, entry, mem_temp);
            for (unsigned j = 0; j < agx_size_align_16(entry->src.size); j++) {
               if (is_real(entry))
                  ctx->physreg_use_count[entry->src.value + j]--;
               ctx->physreg_dest[entry->dest + j] = NULL;
            }
         }
      }

      if (progress)
         continue;

      /* Step 2: Find partially blocked copies and split them. In the
       * mergedregs case, we can 32-bit copies which are only blocked on one
       * 16-bit half, and splitting them helps get things moving.
       *
       * We can skip splitting copies if the source isn't a register,
       * however, because it does not unblock anything and therefore doesn't
       * contribute to making forward progress with step 1. These copies
       * should still be resolved eventually in step 1 because they can't be
       * part of a cycle.
       */
      for (unsigned i = 0; i < ctx->entry_count; i++) {
         struct agx_copy *entry = &ctx->entries[i];
         if (entry->done || (agx_size_align_16(entry->src.size) != 2))
            continue;

         if (((ctx->physreg_use_count[entry->dest] == 0 ||
               ctx->physreg_use_count[entry->dest + 1] == 0)) &&
             is_real(entry)) {
            split_32bit_copy(ctx, entry);
            progress = true;
         }
      }

      if (progress)
         continue;

      /* Then cycles through the free register, back to step 1 */
      if (!cls && temp != ~0)
         progress = break_cycle_with_temp(b, ctx, temp);
   }

   if (once)
      copy_constants_once(b, ctx, mem_temp);

   /* Step 3: resolve cycles through swapping.
    *
    * At this point, the transfer graph should consist of only cycles.
    * The reason is that, given any physreg n_1 that's the source of a
    * remaining entry, it has a destination n_2, which (because every
    * copy is blocked) is the source of some other copy whose destination
    * is n_3, and so we can follow the chain until we get a cycle. If we
    * reached some other node than n_1:
    *
    *  n_1 -> n_2 -> ... -> n_i
    *          ^             |
    *          |-------------|
    *
    *  then n_2 would be the destination of 2 copies, which is illegal
    *  (checked above in an assert). So n_1 must be part of a cycle:
    *
    *  n_1 -> n_2 -> ... -> n_i
    *  ^                     |
    *  |---------------------|
    *
    *  and this must be only cycle n_1 is involved in, because any other
    *  path starting from n_1 would also have to end in n_1, resulting in
    *  a node somewhere along the way being the destination of 2 copies
    *  when the 2 paths merge.
    *
    *  The way we resolve the cycle is through picking a copy (n_1, n_2)
    *  and swapping n_1 and n_2. This moves n_1 to n_2, so n_2 is taken
    *  out of the cycle:
    *
    *  n_1 -> ... -> n_i
    *  ^              |
    *  |--------------|
    *
    *  and we can keep repeating this until the cycle is empty.
    */

   for (unsigned i = 0; i < ctx->entry_count; i++) {
      struct agx_copy *entry = &ctx->entries[i];
      if (entry->done)
         continue;

      assert(is_real(entry));

      /* catch trivial copies */
      if (entry->dest == entry->src.value) {
         entry->done = true;
         continue;
      }

      do_swap(b, entry, mem_temp);

      /* Split any blocking copies whose sources are only partially
       * contained within our destination.
       */
      if (agx_size_align_16(entry->src.size) == 1) {
         for (unsigned j = 0; j < ctx->entry_count; j++) {
            struct agx_copy *blocking = &ctx->entries[j];

            if (blocking->done)
               continue;

            if (blocking->src.value <= entry->dest &&
                blocking->src.value + 1 >= entry->dest &&
                agx_size_align_16(blocking->src.size) == 2) {
               split_32bit_copy(ctx, blocking);
            }
         }
      }

      /* Update sources of blocking copies.
       *
       * Note: at this point, every blocking copy's source should be
       * contained within our destination.
       */
      for (unsigned j = 0; j < ctx->entry_count; j++) {
         struct agx_copy *blocking = &ctx->entries[j];
         if (blocking->src.value >= entry->dest &&
             blocking->src.value <
                entry->dest + agx_size_align_16(entry->src.size)) {
            blocking->src.value =
               entry->src.value + (blocking->src.value - entry->dest);
         }
      }

      entry->done = true;
   }

   free(copies2);
   free(ctx->physreg_dest);
   free(ctx->physreg_use_count);
   free(ctx->entries);
}

void
agx_emit_parallel_copies_temp(agx_builder *b, struct agx_copy *copies,
                              unsigned num_copies, unsigned num_regs,
                              unsigned temp)
{
   /* Emit copies fo reach register class separately because we don't have
    * register class awareness in the parallel copy lowering data structure.
    * The free register serves the registers only: the memory copies use the
    * spiller's temporaries, after.
    */
   agx_emit_parallel_copies_for_class(b, copies, num_copies, num_regs, false,
                                      temp, reserved_mem_temps);
   agx_emit_parallel_copies_for_class(b, copies, num_copies, num_regs, true,
                                      ~0, reserved_mem_temps);
}

void
agx_emit_memory_copies(agx_builder *b, struct agx_copy *copies,
                       unsigned num_copies, unsigned num_regs,
                       const unsigned temp[3])
{
   agx_emit_parallel_copies_for_class(b, copies, num_copies, num_regs, true,
                                      ~0, temp);
}

void
agx_emit_parallel_copies(agx_builder *b, struct agx_copy *copies,
                         unsigned num_copies, unsigned num_regs)
{
   agx_emit_parallel_copies_temp(b, copies, num_copies, num_regs, ~0);
}
