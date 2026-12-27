/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include "util/list.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * Detect blocks with the sole contents:
 *
 *    else n=1
 *    pop_exec n=1
 *
 * The else instruction is a no-op. To see that, consider the pseudocode for the
 * sequence of operations "else n=1; pop_exec n=1":
 *
 *   # else n=1
 *   if r0l == 0:
 *     r0l = 1
 *   elif r0l == 1:
 *     if [...]:
 *       r0l = 0
 *     else:
 *       r0l = 1
 *   exec_mask[thread] = (r0l == 0)
 *
 *   # pop_exec n=1
 *   if r0l > 0:
 *     r0l -= 1
 *   exec_mask[thread] = (r0l == 0)
 *
 * That logic code simplifies to:
 *
 *   if r0l > 0:
 *     r0l = r0l - 1
 *   exec_mask[thread] = (r0l == 0)
 *
 * which is just "pop_exec n=1".
 *
 * Therefore, this pass detects these blocks and deletes the else instruction.
 * This has the effect of removing empty else blocks. Logically, that creates
 * critical edges, so this pass can only run late (post-RA).
 *
 * The pass itself uses a simple state machine for pattern matching.
 */

enum block_state {
   STATE_ELSE = 0,
   STATE_POP_EXEC,
   STATE_DONE,

   /* Must be last */
   STATE_NONE,
};

static enum block_state
state_for_instr(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
      return (I->nest == 1) ? STATE_ELSE : STATE_NONE;

   case AGX_OPCODE_POP_EXEC:
      return (I->nest == 1) ? STATE_POP_EXEC : STATE_NONE;

   default:
      return STATE_NONE;
   }
}

static bool
match_block(agx_block *blk)
{
   enum block_state state = STATE_ELSE;

   agx_foreach_instr_in_block(blk, I) {
      if (state_for_instr(I) == state)
         state++;
      else
         return false;
   }

   return (state == STATE_DONE);
}

void
agx_opt_empty_else(agx_context *ctx)
{
   agx_foreach_block(ctx, blk) {
      if (match_block(blk)) {
         agx_instr *else_instr = agx_first_instr(blk);
         assert(state_for_instr(else_instr) == STATE_ELSE && "block matched");

         agx_remove_instruction(else_instr);
      }
   }
}

/*
 * G15: an else side that only copies constants, uniforms or registers into
 * registers dead across the then side has the copies made before its if.
 * The then side's writes are its own lanes', so the else lanes keep the
 * values, and agx_opt_empty_else then drops the empty else. After RA, into
 * registers nothing holds across the then side, so no register is added.
 * Apple's G15 code writes such values ahead of the if and has no else there:
 * Cyberpunk 2077's full-size compute main has 7 else in D3DMetal's program
 * (9643e8b8) against Mesa's 31, 24 of them an else side of copies alone
 * (bd9701fe).
 */
static bool
overlaps(agx_index a, unsigned reg, unsigned n)
{
   return a.value < reg + n && reg < a.value + agx_index_size_16(a);
}

/*
 * A register copy's source written in the if's block by a synchronous
 * instruction: one a load writes may be in flight, and the copy's wait would
 * hold the then side too.
 */
static bool
source_ready(agx_block *F, agx_instr *if_, agx_index src)
{
   unsigned r = src.value, n = agx_index_size_16(src);

   if (if_ == agx_first_instr(F))
      return false;

   agx_foreach_instr_in_block_from_rev(F, J, agx_prev_op(if_)) {
      agx_foreach_reg_dest(J, d) {
         if (overlaps(J->dest[d], r, n)) {
            return !(agx_opcodes_info[J->op].immediates &
                     AGX_IMMEDIATE_SCOREBOARD) &&
                   J->op != AGX_OPCODE_GET_SR;
         }
      }
   }

   return false;
}

static bool
hoistable(agx_block *F, agx_block *P, agx_block *T, agx_instr *if_,
          agx_instr *I)
{
   if (I->op != AGX_OPCODE_MOV_IMM && I->op != AGX_OPCODE_MOV)
      return false;

   agx_index d = I->dest[0];

   if (d.type != AGX_INDEX_REGISTER || d.memory)
      return false;

   if (I->op == AGX_OPCODE_MOV &&
       ((I->src[0].type != AGX_INDEX_REGISTER &&
         I->src[0].type != AGX_INDEX_UNIFORM) ||
        I->src[0].memory))
      return false;

   if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_REGISTER &&
       !source_ready(F, if_, I->src[0]))
      return false;

   unsigned r = d.value, n = agx_index_size_16(d);

   /* The other side reads nothing of it, the if does not */
   for (unsigned i = 0; i < n; ++i) {
      if (BITSET_TEST(T->reg_live_in, r + i))
         return false;
   }

   agx_foreach_reg_src(if_, s) {
      if (overlaps(if_->src[s], r, n))
         return false;
   }

   /* No copy of the else side reads it, none writes what it reads */
   agx_foreach_instr_in_block(P, J) {
      agx_foreach_reg_src(J, s) {
         if (overlaps(J->src[s], r, n))
            return false;
      }

      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_REGISTER) {
         agx_foreach_reg_dest(J, e) {
            if (overlaps(J->dest[e], I->src[0].value,
                         agx_index_size_16(I->src[0])))
               return false;
         }
      }
   }

   return true;
}

void
agx_opt_else_copies(agx_context *ctx)
{
   agx_compute_postra_liveness(ctx);

   agx_foreach_block(ctx, P) {
      agx_instr *first = agx_first_instr(P), *last = agx_last_instr(P);

      if (!first || first->op != AGX_OPCODE_ELSE_FCMP || !last ||
          last->op != AGX_OPCODE_POP_EXEC || first == last ||
          agx_num_predecessors(P) != 1)
         continue;

      agx_block *F = *util_dynarray_element(&P->predecessors, agx_block *, 0);
      agx_instr *if_ = agx_last_instr(F);

      if (!if_ ||
          (if_->op != AGX_OPCODE_IF_ICMP && if_->op != AGX_OPCODE_IF_FCMP) ||
          if_->target != P || agx_num_successors(F) != 2)
         continue;

      agx_block *T = F->successors[0] == P ? F->successors[1]
                                           : F->successors[0];

      /* All of the copies or none: one left keeps the else */
      bool all = true;

      agx_foreach_instr_in_block(P, I) {
         if (I != first && I != last && !hoistable(F, P, T, if_, I)) {
            all = false;
            break;
         }
      }

      if (!all)
         continue;

      agx_foreach_instr_in_block_safe(P, I) {
         if (I == first || I == last)
            continue;

         list_del(&I->link);
         list_addtail(&I->link, &if_->link);
      }
   }
}

/*
 * G15: a conditional break whose side holds copies too, a loop's results by the
 * exit taken, has them made before its if, so that agx_opt_break_if makes the
 * if, the break and the pop_exec one instruction, as Apple's code has there.
 * Only copies into registers that the lanes that stay in the loop never read;
 * a lane that has left does not run them. At most as many as no jmp_exec_none
 * passes over (agx_opt_jmp_none), so every trip ran them already.
 */
void
agx_opt_break_copies(agx_context *ctx)
{
   bool live = false;

   agx_foreach_block(ctx, T) {
      agx_instr *first = agx_first_instr(T), *brk = agx_last_instr(T);

      if (!brk || brk->op != AGX_OPCODE_BREAK || first == brk ||
          agx_num_predecessors(T) != 1)
         continue;

      agx_block *F = *util_dynarray_element(&T->predecessors, agx_block *, 0);
      agx_block *E = F->successors[1];
      agx_instr *if_ = agx_last_instr(F);

      if (!if_ ||
          (if_->op != AGX_OPCODE_IF_ICMP && if_->op != AGX_OPCODE_IF_FCMP) ||
          if_->nest != 1 || F->successors[0] != T || !E)
         continue;

      /* Nothing on the other side, else agx_opt_break_if leaves the if */
      agx_instr *other = agx_first_instr(E), *pop = agx_last_instr(E);

      if (!pop || pop->op != AGX_OPCODE_POP_EXEC || pop->nest != 1 ||
          (other != pop && (other->op != AGX_OPCODE_ELSE_FCMP ||
                            agx_next_op(other) != pop)))
         continue;

      if (!live) {
         agx_compute_postra_liveness(ctx);
         live = true;
      }

      unsigned n = 0;
      bool all = true;

      agx_foreach_instr_in_block(T, I) {
         if (I != brk && (++n > 3 || !hoistable(F, T, E, if_, I))) {
            all = false;
            break;
         }
      }

      if (!all)
         continue;

      agx_foreach_instr_in_block_safe(T, I) {
         if (I == brk)
            continue;

         list_del(&I->link);
         list_addtail(&I->link, &if_->link);
      }
   }
}

/*
 * G15 (AGX_G15_LAT=fillearly): a fill, a stack load the spiller put just before
 * its reader, issued as early in its block as its registers allow, so its
 * latency passes under the instructions it moves above, as Apple's code
 * issues its fills: in Cyberpunk 2077's lighting shader each fill was read
 * 5-7 instructions after it issued, against about 100 in D3DMetal's
 * (44cbed4c). It moves up past instructions that neither read nor write any
 * of its registers and stops at any other, at a stack store (a spill to its
 * slot), at anything that changes the execution mask, ends the block or
 * orders memory (every scheduling class but none and load), and at the
 * block's start. Its registers are free all the way up, so the register file
 * the allocator gave is kept; the waits come after (agx_insert_waits).
 */
static bool
fill_stops_at(const agx_instr *J, unsigned reg, unsigned n)
{
   enum agx_schedule_class c = agx_opcodes_info[J->op].schedule_class;

   if ((c != AGX_SCHEDULE_CLASS_NONE && c != AGX_SCHEDULE_CLASS_LOAD) ||
       J->op == AGX_OPCODE_STACK_STORE)
      return true;

   agx_foreach_reg_dest(J, d) {
      if (overlaps(J->dest[d], reg, n))
         return true;
   }

   agx_foreach_reg_src(J, s) {
      if (overlaps(J->src[s], reg, n))
         return true;
   }

   return false;
}

void
agx_opt_hoist_fills(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block_safe(block, I) {
         if (I->op != AGX_OPCODE_STACK_LOAD || I->dest[0].type != AGX_INDEX_REGISTER ||
             I->src[0].type != AGX_INDEX_IMMEDIATE)
            continue;

         unsigned reg = I->dest[0].value, n = agx_index_size_16(I->dest[0]);
         agx_instr *after = NULL;
         bool moved = false;

         if (I != agx_first_instr(block)) {
            agx_foreach_instr_in_block_from_rev(block, J, agx_prev_op(I)) {
               if (fill_stops_at(J, reg, n)) {
                  after = J;
                  break;
               }

               moved = true;
            }
         }

         if (!moved)
            continue;

         list_del(&I->link);
         if (after)
            list_add(&I->link, &after->link);
         else
            list_add(&I->link, &block->instructions);
      }
   }
}
