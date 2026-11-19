/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "util/u_debug.h"
#include "asahi/lib/agx_abi.h"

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
/* [tr] AGX_TR_EPIWAIT=1, G15: a fragment main part leaves its loads into
 * the exported registers pending, and the FS epilog waits for them at their
 * first reader or writer instead, after its own tile read has issued (Apple's
 * order: the tile_load between the sample and the sample's first reader) */
bool
agx_tr_epiwait(agx_context *ctx, bool epilog)
{
   static int on = -1;
   if (on < 0) {
      on = debug_get_bool_option("AGX_TR_EPIWAIT", false);
      if (on)
         fprintf(stderr, "[tr] AGX_TR_EPIWAIT=1\n");
   }
   if (!on || ctx->key->dev.gpu_generation < 15 ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble)
      return false;
   bool is_epilog = ctx->key->secondary && ctx->nir->info.name &&
                    !strcmp(ctx->nir->info.name, "FS epilog");
   return epilog ? is_epilog : !ctx->key->secondary;
}

static void
agx_insert_waits_local(agx_context *ctx, agx_block *block)
{
   struct slot slots[2] = {0};
   bool defer_exports = agx_tr_epiwait(ctx, false);
   bool seeded = block == agx_start_block(ctx) && agx_tr_epiwait(ctx, true);

   if (seeded) {
      for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
         BITSET_SET_RANGE(slots[slot].writes, AGX_ABI_FOUT_SAMPLE_MASK,
                          AGX_ABI_FOUT_COLOUR(8) - 1);
         slots[slot].nr_pending = 1;
      }
   }

   agx_foreach_instr_in_block_safe(block, I) {
      uint8_t wait_mask = 0;

      /* A preload only names its register */
      if (seeded && I->op == AGX_OPCODE_PRELOAD)
         continue;

      /* Check for read-after-write */
      agx_foreach_src(I, s) {
         if (defer_exports && I->op == AGX_OPCODE_EXPORT)
            continue;

         if (I->src[s].type != AGX_INDEX_REGISTER)
            continue;

         unsigned nr_read = agx_index_size_16(I->src[s]);
         for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
            if (BITSET_TEST_COUNT(slots[slot].writes, I->src[s].value, nr_read))
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Check for write-after-write */
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_REGISTER)
            continue;

         unsigned nr_writes = agx_index_size_16(I->dest[d]);
         for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
            if (BITSET_TEST_COUNT(slots[slot].writes, I->dest[d].value,
                                  nr_writes))
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Check for barriers */
      if (I->op == AGX_OPCODE_THREADGROUP_BARRIER ||
          I->op == AGX_OPCODE_MEMORY_BARRIER) {

         for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
            if (slots[slot].nr_pending)
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Try to assign a free slot */
      if (instr_is_async(I)) {
         for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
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

   /* [tr] AGX_TR_EPIWAIT: the main part's exit block leaves pending only the
    * loads that write exported registers alone, whose readers in the epilog
    * wait for them (the epilog presumes every export register pending)
    */
   if (defer_exports && block == agx_exit_block(ctx)) {
      BITSET_DECLARE(exported, AGX_NUM_REGS) = {0};
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_EXPORT)
            BITSET_SET_COUNT(exported, I->imm, agx_index_size_16(I->src[0]));
      }

      agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));
      for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
         bool outside = false;
         for (unsigned r = 0; r < AGX_NUM_REGS; ++r)
            outside |= BITSET_TEST(slots[slot].writes, r) &&
                       !BITSET_TEST(exported, r);
         if (slots[slot].nr_pending && outside)
            agx_wait(&b, slot);
      }
   }

   /* If there are outstanding messages, wait for them. We don't do this for the
    * exit block, though, since nothing else will execute in the shader so
    * waiting is pointless.
    */
   if (block != agx_exit_block(ctx)) {
      agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

      for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
         if (slots[slot].nr_pending)
            agx_wait(&b, slot);
      }
   }
}

/*
 * Assign scoreboard slots to asynchronous instructions and insert waits for the
 * appropriate hazard tracking.
 */
void
agx_insert_waits(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      if (agx_compiler_debug & AGX_DBG_WAIT)
         agx_insert_waits_trivial(ctx, block);
      else
         agx_insert_waits_local(ctx, block);
   }
}
