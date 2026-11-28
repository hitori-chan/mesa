/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"

#define AGX_MAX_PENDING (8)

/*
 * Returns whether an instruction is asynchronous and needs a scoreboard slot
 */
static bool
instr_is_async(agx_instr *I)
{
   return agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;
}

struct slot {
   /* Set of registers this slot is currently writing */
   BITSET_DECLARE(writes, AGX_NUM_REGS);

   /* Number of pending messages on this slot. Must not exceed
    * AGX_MAX_PENDING for correct results.
    */
   uint8_t nr_pending;
};

/*
 * Insert waits within a block to stall after every async instruction. Useful
 * for debugging.
 */
static void
agx_insert_waits_trivial(agx_context *ctx, agx_block *block)
{
   agx_foreach_instr_in_block_safe(block, I) {
      if (instr_is_async(I)) {
         agx_builder b = agx_init_builder(ctx, agx_after_instr(I));
         agx_wait(&b, I->scoreboard);
      }
   }
}

/*
 * Insert waits within a block, assuming scoreboard slots have already been
 * assigned. This waits for everything at the end of the block, rather than
 * doing something more intelligent/global. This should be optimized.
 *
 * XXX: Do any instructions read their sources asynchronously?
 */
static void
agx_insert_waits_block(agx_context *ctx, agx_block *block, struct slot *slots,
                       bool wait_at_end, bool reuse_waited)
{
   agx_foreach_instr_in_block_safe(block, I) {
      uint8_t wait_mask = 0;

      /* Check for read-after-write */
      agx_foreach_src(I, s) {
         if (I->src[s].type != AGX_INDEX_REGISTER)
            continue;

         unsigned nr_read = agx_index_size_16(I->src[s]);
         for (unsigned slot = 0; slot < 2; ++slot) {
            if (BITSET_TEST_COUNT(slots[slot].writes, I->src[s].value, nr_read))
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Check for write-after-write */
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_REGISTER)
            continue;

         unsigned nr_writes = agx_index_size_16(I->dest[d]);
         for (unsigned slot = 0; slot < 2; ++slot) {
            if (BITSET_TEST_COUNT(slots[slot].writes, I->dest[d].value,
                                  nr_writes))
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Check for barriers */
      if (I->op == AGX_OPCODE_THREADGROUP_BARRIER ||
          I->op == AGX_OPCODE_MEMORY_BARRIER) {

         for (unsigned slot = 0; slot < 2; ++slot) {
            if (slots[slot].nr_pending)
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Try to assign a free slot. Across blocks, the one its own wait frees
       * first: a sample redone in a branch into the register of the one it
       * replaces (a phi coalesced) arrives in that one's slot, so that after
       * the branch the register is pending in one slot, not both, and the
       * next sample has the other */
      if (instr_is_async(I) && reuse_waited && wait_mask) {
         I->scoreboard = ffs(wait_mask) - 1;
      } else if (instr_is_async(I)) {
         for (unsigned slot = 0; slot < 2; ++slot) {
            if (slots[slot].nr_pending == 0) {
               I->scoreboard = slot;
               break;
            }
         }
      }

      /* Check for slot overflow */
      if (instr_is_async(I) &&
          slots[I->scoreboard].nr_pending >= AGX_MAX_PENDING)
         wait_mask |= BITSET_BIT(I->scoreboard);

      /* Insert the appropriate waits, clearing the slots */
      u_foreach_bit(slot, wait_mask) {
         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
         agx_wait(&b, slot);

         BITSET_ZERO(slots[slot].writes);
         slots[slot].nr_pending = 0;
      }

      /* Record access */
      if (instr_is_async(I)) {
         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]))
               continue;

            assert(I->dest[d].type == AGX_INDEX_REGISTER);
            BITSET_SET_COUNT(slots[I->scoreboard].writes, I->dest[d].value,
                             agx_index_size_16(I->dest[d]));
         }

         slots[I->scoreboard].nr_pending++;
      }
   }

   /* If there are outstanding messages, wait for them. We don't do this for the
    * exit block, though, since nothing else will execute in the shader so
    * waiting is pointless.
    */
   if (wait_at_end && block != agx_exit_block(ctx)) {
      agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

      for (unsigned slot = 0; slot < 2; ++slot) {
         if (slots[slot].nr_pending)
            agx_wait(&b, slot);

         BITSET_ZERO(slots[slot].writes);
         slots[slot].nr_pending = 0;
      }
   }
}

static void
agx_insert_waits_local(agx_context *ctx, agx_block *block)
{
   struct slot slots[2] = {0};
   agx_insert_waits_block(ctx, block, slots, true, false);
}

/*
 * G15: a block leaves its messages pending for the blocks after it, waited for
 * where they are read, so that a sample issued before a branch stays in flight
 * across it (agx_nir_speculate_tex.c's check, as Apple's code samples before
 * an if and waits inside it: Grim Dawn's 10b36f20, 27.2.1). A block starts
 * with what any block before it in the layout may leave pending: its forward
 * predecessors' and the one it follows (the then-block an else runs after). A
 * block that loops back waits for everything at its end, as before, so a loop
 * header needs nothing from its back edge. AGX_MESA_DEBUG=blockwaits waits at
 * every block's end.
 */
static void
agx_insert_waits_cfg(agx_context *ctx)
{
   struct slot (*out)[2] = calloc(ctx->num_blocks, sizeof(*out));
   unsigned *order = calloc(ctx->num_blocks, sizeof(unsigned));
   agx_block *prev = NULL;
   unsigned n = 0;

   agx_foreach_block(ctx, block)
      order[block->index] = n++;

   agx_foreach_block(ctx, block) {
      struct slot slots[2] = {0};

      for (unsigned s = 0; s < 2; ++s) {
         if (prev) {
            BITSET_COPY(slots[s].writes, out[prev->index][s].writes);
            slots[s].nr_pending = out[prev->index][s].nr_pending;
         }

         agx_foreach_predecessor(block, pred) {
            if (order[(*pred)->index] >= order[block->index])
               continue;

            struct slot *p = &out[(*pred)->index][s];
            BITSET_OR(slots[s].writes, slots[s].writes, p->writes);
            slots[s].nr_pending = MAX2(slots[s].nr_pending, p->nr_pending);
         }
      }

      bool back = false;
      {
         agx_foreach_successor(block, succ)
            back |= order[succ->index] <= order[block->index];
      }

      agx_insert_waits_block(ctx, block, slots, back, true);
      memcpy(out[block->index], slots, sizeof(slots));
      prev = block;
   }

   free(order);
   free(out);
}

/*
 * Assign scoreboard slots to asynchronous instructions and insert waits for the
 * appropriate hazard tracking.
 */
void
agx_insert_waits(agx_context *ctx)
{
   /* Only where a sample is issued before a check's branch to stay in flight
    * across it: elsewhere the waits stay at each block's end */
   if (ctx->key->dev.gpu_generation >= 15 && ctx->out->spec_tex_chains &&
       !(agx_compiler_debug & (AGX_DBG_WAIT | AGX_DBG_BLOCKWAITS))) {
      agx_insert_waits_cfg(ctx);
      return;
   }

   agx_foreach_block(ctx, block) {
      if (agx_compiler_debug & AGX_DBG_WAIT)
         agx_insert_waits_trivial(ctx, block);
      else
         agx_insert_waits_local(ctx, block);
   }
}
