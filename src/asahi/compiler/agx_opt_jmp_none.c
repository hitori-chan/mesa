/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_opcodes.h"

/*
 * AGX control flow instructions predicate out threads. No forward branches are
 * inserted during instruction selection, only backwards branches at the end of
 * loops exist before this pass. This means, prior to this pass, we would always
 * execute both sides of an if.
 *
 * To improve performance, this pass inserts conservative forward branches after
 * if_*cmp, else_*cmp, and break_if_*cmp instructions, jumping the
 * subgroup to their logical destination if all threads in the subgroup are
 * inactive. This has the effect of skipping over the unexecuted half of an if.
 * That means this pass is critical for control flow performance.
 */

/* Estimated cost of inserting a jmp_exec_none. This value is tuned to Dolphin
 * ubershaders. It needs to be retuned in lockstep with changes to the cost
 * estimation heuristic.
 */
#define COST_JMP (19)

static uint32_t
cost_instr(agx_instr *I)
{
   /* TODO: Better heuristic */
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
      return 10;
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
      return 50;
   default:
      return 1;
   }
}

/*
 * Estimate the cost between the instruction and the branch target. This is an
 * input for our heuristic. The branch target is guaranteed to be a forward
 * branch.
 */
static uint32_t
cost_between(agx_context *ctx, agx_block *from, agx_instr *from_I,
             agx_block *target, bool skip_to_end_of_target)
{
   uint32_t cost = 0;

   /* Consider the cost in the rest of this block */
   if (from_I != agx_last_instr(from)) {
      agx_foreach_instr_in_block_from(from, J, from_I) {
         /* If we reach the end, we're done */
         if (from == target && skip_to_end_of_target &&
             J == agx_last_instr(target))
            break;

         cost += cost_instr(J);
      }
   }

   if (from == target)
      return cost;

   /* Consider the cost in the subsequent blocks */
   agx_foreach_block_from(ctx, from, block) {
      if (block == from)
         continue;

      if (block == target && !skip_to_end_of_target)
         break;

      agx_foreach_instr_in_block(block, I) {
         if (block == target && I == agx_last_instr(target))
            break;

         cost += cost_instr(I);
      }

      if (block == target) {
         assert(skip_to_end_of_target);
         break;
      }
   }

   return cost;
}

/*
 * G15 with AGX_G15_CF=jmp: Apple's compiler skips every side of an if or else
 * of 5 instructions or more, the jump not counted, and none shorter: over
 * D3DMetal's Cyberpunk 2077 compute binaries (macOS 27.2.1, 1,897 programs)
 * 25,024 of 25,106 such sides against 0 of 3,318. Mesa's estimate (COST_JMP
 * at odds of one in two) leaves sides of up to 37 ALU instructions, and a
 * group with no thread active still issues each of them: in that game's
 * full-size compute kernel (bd9701fe, Apple's 9643e8b8) 319 of our
 * instructions sit in such sides, 46 of them in its light loop, against
 * Apple's 14. A side holding a barrier or a pixel fence keeps Mesa's rule.
 * Returns whether the rule applies, its answer in *jump.
 */
#define G15_JMP_MIN (5)

static bool
g15_side_jumps(agx_context *ctx, agx_block *from, agx_instr *from_I,
               agx_block *target, bool skip_to_end_of_target, bool *jump)
{
   unsigned n = 0;
   bool sync = false;

   /* cost_between's walk, counting instructions alone */
   if (from_I != agx_last_instr(from)) {
      agx_foreach_instr_in_block_from(from, J, from_I) {
         if (from == target && skip_to_end_of_target &&
             J == agx_last_instr(target))
            break;

         n += J != from_I;
         sync |= agx_opcodes_info[J->op].schedule_class ==
                 AGX_SCHEDULE_CLASS_BARRIER;
      }
   }

   if (from != target) {
      agx_foreach_block_from(ctx, from, block) {
         if (block == from)
            continue;

         if (block == target && !skip_to_end_of_target)
            break;

         agx_foreach_instr_in_block(block, I) {
            if (block == target && I == agx_last_instr(target))
               break;

            n++;
            sync |= agx_opcodes_info[I->op].schedule_class ==
                    AGX_SCHEDULE_CLASS_BARRIER;
         }

         if (block == target)
            break;
      }
   }

   *jump = n >= G15_JMP_MIN;
   return !sync;
}

static void
try_insert_jmp(agx_context *ctx, agx_block *from, agx_instr *from_I,
               agx_block *target, bool skip_to_end_of_target,
               unsigned inverse_probability)
{
   agx_builder b = agx_init_builder(ctx, agx_after_instr(from_I));

   /* If the control flow instruction was only inserted for its side effects,
    * there is nowhere to jump. Bail.
    */
   if (!target)
      return;

   /* An if's or else's side; a break keeps Mesa's odds */
   bool side = from_I->op == AGX_OPCODE_IF_ICMP ||
               from_I->op == AGX_OPCODE_IF_FCMP ||
               from_I->op == AGX_OPCODE_ELSE_ICMP ||
               from_I->op == AGX_OPCODE_ELSE_FCMP;
   bool jump;
   if (side && ctx->key->dev.gpu_generation >= 15 &&
       (agx_g15_cf() & AGX_G15_CF_JMP) &&
       g15_side_jumps(ctx, from, from_I, target, skip_to_end_of_target,
                      &jump)) {
      if (!jump)
         return;
      else if (skip_to_end_of_target)
         agx_jmp_exec_none_after(&b, target);
      else
         agx_jmp_exec_none(&b, target);
      return;
   }

   /* If we do not insert a jump, we execute the predicated instructions
    * unconditionally, with an expected cost C.
    *
    * If we do insert a jump, then we pay the cost J of the jump, AND if we do
    * not take the jump, also the cost of the instructions C. The expected cost
    * if we insert a jump is therefore J + P(not all threads inactive) C.
    *
    * Therefore, we should insert a jump if:
    *
    *    J + P(not all threads inactive) C < C
    *
    * To model the implicit (i-cache, etc) costs of inserting a jump
    * instruction, we tie break conservatively, comparing with < instead of <=.
    *
    * Rearranging terms, we should NOT insert a jump if:
    *
    *    C < J / P(all threads inactive).
    */
   uint32_t cost_instructions =
      cost_between(ctx, from, from_I, target, skip_to_end_of_target);

   if (cost_instructions < COST_JMP * inverse_probability)
      return;

   /* It looks like inserting a jump will be a win. Do so. */
   if (skip_to_end_of_target)
      agx_jmp_exec_none_after(&b, target);
   else
      agx_jmp_exec_none(&b, target);
}

void
agx_opt_jmp_none(agx_context *ctx)
{
   agx_foreach_block(ctx, blk) {
      /* Handle the beginning of blocks */
      agx_instr *first_ = agx_first_instr(blk);
      if (first_ && (first_->op == AGX_OPCODE_ELSE_ICMP ||
                     first_->op == AGX_OPCODE_ELSE_FCMP)) {

         /* The target of the else is the last block of the else, so we skip
          * to the end of the block (to start execution with the pop_exec).
          */
         try_insert_jmp(ctx, blk, first_, first_->target, true, 2);
      } else if (first_ &&
                 (first_->op == AGX_OPCODE_BREAK_IF_ICMP ||
                  first_->op == AGX_OPCODE_BREAK_IF_FCMP) &&
                 first_->nest == 1) {
         /* The target of the break is the block immediately after the end of
          * the loop, so jump to the end of the previous block to get the
          * appropriate pop_exec.
          *
          * Also, note we only do this for nest=1 to ensure we don't insert
          * jumps inside if-statements inside breaks. We can't insert a
          * jmp_exec_none inside the if because it would break out of the loop
          * for threads that are still running the loop but merely predicated
          * out due to the if-condition. This is similarly why we don't bother
          * handling unconditional break.
          *
          * TODO: This is not optimal, but fixing this would require
          * considerably more CFG gymnastics.
          */
         agx_block *target = agx_prev_block(first_->target);
         try_insert_jmp(ctx, blk, first_, target, true, 10);
      }

      /* Handle end of block instructions */
      agx_foreach_instr_in_block_rev(blk, I) {
         if (!instr_after_logical_end(I))
            break;

         if (I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP) {
            try_insert_jmp(ctx, blk, I, I->target, false, 2);
            break;
         }
      }
   }
}
