/*
 * Copyright 2025 Valve Corporation
 * Copyright 2019-2022 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "shader_enums.h"

static void
postra_liveness_ins(BITSET_WORD *live, agx_instr *I)
{
   agx_foreach_reg_dest(I, d) {
      unsigned reg = I->dest[d].value;
      BITSET_CLEAR_COUNT(live, reg, agx_index_size_16(I->dest[d]));
   }

   agx_foreach_reg_src(I, s) {
      unsigned reg = I->src[s].value;
      BITSET_SET_COUNT(live, reg, agx_index_size_16(I->src[s]));
   }
}

/*
 * Globally, liveness analysis uses a fixed-point algorithm based on a
 * worklist. We initialize a work list with the exit block. We iterate the work
 * list to compute live_in from live_out for each block on the work list,
 * adding the predecessors of the block to the work list if we made progress.
 */
void
agx_compute_postra_liveness(agx_context *ctx)
{
   u_worklist worklist;
   agx_worklist_init(ctx, &worklist);

   agx_foreach_block(ctx, block) {
      BITSET_ZERO(block->reg_live_in);
      BITSET_ZERO(block->reg_live_out);

      agx_worklist_push_tail(&worklist, block);
   }

   while (!u_worklist_is_empty(&worklist)) {
      /* Pop off in reverse order since liveness is backwards */
      agx_block *blk = agx_worklist_pop_tail(&worklist);

      /* Calculate liveness locally */
      agx_foreach_successor(blk, succ) {
         BITSET_OR(blk->reg_live_out, blk->reg_live_out, succ->reg_live_in);
      }

      BITSET_DECLARE(live, AGX_NUM_REGS);
      memcpy(live, blk->reg_live_out, sizeof(live));

      agx_foreach_instr_in_block_rev(blk, ins) {
         postra_liveness_ins(live, ins);
      }

      if (BITSET_EQUAL(blk->reg_live_in, live))
         continue;

      /* We made progress, so we need to reprocess the predecessors */
      memcpy(blk->reg_live_in, live, sizeof(live));
      agx_foreach_predecessor(blk, pred) {
         agx_worklist_push_head(&worklist, *pred);
      }
   }

   u_worklist_fini(&worklist);
}

static bool
writes_reg(const agx_instr *I, unsigned reg)
{
   agx_foreach_reg_dest(I, d) {
      unsigned count = agx_index_size_16(I->dest[d]);

      if (reg >= I->dest[d].value && (reg - I->dest[d].value) < count)
         return true;
   }

   return false;
}

/*
 * The registers that lanes inactive in each block may still need, for the
 * last-use marks in divergent blocks. An inactive lane left the layout's
 * straight line along some edge and waits at its target, so block B keeps the
 * registers live into:
 *
 *  - the target of every edge that jumps over B in layout order (the lanes of
 *    the other side of an if, those that left a loop);
 *  - inside a loop, the header (lanes that continued) and the target of every
 *    edge leaving the loop (lanes that left in an earlier iteration).
 *
 * A loop's blocks are contiguous in the layout. Indexed by layout position:
 * pos[block->index].
 */
static BITSET_WORD *
inactive_live(agx_context *ctx, unsigned words, unsigned *pos)
{
   unsigned n = 0;
   agx_block **at = calloc(ctx->num_blocks, sizeof(*at));

   agx_foreach_block(ctx, block) {
      pos[block->index] = n;
      at[n++] = block;
   }

   BITSET_WORD *keep = calloc(n * words, sizeof(BITSET_WORD));

   for (unsigned a = 0; a < n; ++a) {
      agx_foreach_successor(at[a], succ) {
         unsigned t = pos[succ->index];
         const BITSET_WORD *live = succ->reg_live_in;

         /* a forward edge jumps over the blocks between */
         for (unsigned b = a + 1; b < t; ++b) {
            for (unsigned w = 0; w < words; ++w)
               keep[b * words + w] |= live[w];
         }

         /* a back edge: a loop of blocks t to a */
         if (t <= a) {
            for (unsigned b = t; b <= a; ++b) {
               for (unsigned w = 0; w < words; ++w)
                  keep[b * words + w] |= live[w];

               for (unsigned c = t; c <= a; ++c) {
                  agx_foreach_successor(at[c], out) {
                     if (pos[out->index] <= a)
                        continue;
                     for (unsigned w = 0; w < words; ++w)
                        keep[b * words + w] |= out->reg_live_in[w];
                  }
               }
            }
         }
      }
   }

   free(at);
   return keep;
}

/*
 * Mark last-use sources to allow the hardware to discard from the register
 * cache. Last use information follows immediately from (post-RA) liveness
 * analysis: a register is dead immediately after its last use.
 *
 * Mark cache hints on sources/destinations to encourage the hardware to make
 * better use of the register cache. This is a simple local analysis.
 */
void
agx_opt_register_cache(agx_context *ctx)
{
   /* Analyze the shader globally */
   agx_compute_postra_liveness(ctx);

   /* G15: last uses in divergent blocks too, as Apple's compiler marks them */
   unsigned words = BITSET_WORDS(AGX_NUM_REGS);
   BITSET_WORD *inactive = NULL;
   unsigned *pos = calloc(ctx->num_blocks, sizeof(*pos));
   if (ctx->key->dev.gpu_generation >= 15 && !ctx->key->is_helper &&
       (agx_g15_latency() & AGX_G15_LAT_LASTUSE))
      inactive = inactive_live(ctx, words, pos);

   agx_foreach_block(ctx, block) {
      /* Live-set at each point in the program */
      BITSET_DECLARE(live, AGX_NUM_REGS);
      memcpy(live, block->reg_live_out, sizeof(live));

      /* Set of registers read "soon" by an ALU instruction. These are
       * candidates for the .cache bit.
       */
      BITSET_DECLARE(alu_reads, AGX_NUM_REGS) = {0};

      agx_foreach_instr_in_block_rev(block, I) {
         agx_foreach_reg_dest(I, d) {
            uint64_t reg = I->dest[d].value;
            unsigned nr = agx_index_size_16(I->dest[d]);

            I->dest[d].cache = BITSET_TEST(alu_reads, I->dest[d].value);
            BITSET_CLEAR_COUNT(alu_reads, reg, nr);
         }

         agx_foreach_reg_src(I, s) {
            I->src[s].cache = BITSET_TEST(alu_reads, I->src[s].value);
         }

         agx_foreach_reg_src(I, s) {
            uint64_t reg = I->src[s].value;
            unsigned nr = agx_index_size_16(I->src[s]);

            /* If the register dead after this instruction, it's the last use.
             * That includes if the register is overwritten this cycle, but that
             * won't show up in the liveness analysis.
             */
            bool lu = !BITSET_TEST_COUNT(live, reg, nr) || writes_reg(I, reg);

            /* Handling divergent blocks would require physical CFG awareness.
             * Just bail for now, skipping this pass won't affect correctness.
             */
            I->src[s].discard =
               lu && (!block->divergent ||
                      (inactive && reg >= 2 &&
                       !BITSET_TEST_COUNT(inactive + pos[block->index] * words, reg,
                                          nr)));

            /* Mark any source read by an ALU instruction in the same block as
             * wanting a .cache hint. This is better than just marking
             * everything, although it overly hints for very long blocks and
             * underhints for registers used across block boundaries. It's
             * probably good enough, though, and it's not clear how to do much
             * better given our limited understanding of the hardware.
             */
            if (agx_is_alu(I))
               BITSET_SET_COUNT(alu_reads, reg, nr);

            assert(!(I->src[s].discard && I->src[s].cache));
         }

         postra_liveness_ins(live, I);
      }
   }

   free(inactive);
   free(pos);
}
