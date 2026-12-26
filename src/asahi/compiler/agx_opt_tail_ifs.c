/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "agx_builder.h"
#include "agx_compiler.h"

/*
 * AGX_G15_CF=tailif: an if without an else that ends another if,
 *
 *    if a, n=1                       if a, n=1
 *       ...                             ...
 *       if b, n=1                       while b, n=1
 *          ...                          ...
 *       pop_exec n=1
 *    pop_exec n=1                    pop_exec n=1
 *
 * needs no level of its own: the lanes that fail b wait for the outer
 * pop_exec, as they would at the inner one, with nothing to run between them.
 * In the nesting counter's terms (agx_opt_empty_else), a while with n=1 writes
 * what the if writes for a lane that runs, 0 or 1, and it leaves a lane that
 * does not run alone, where the if and its pop_exec add one and take it off
 * again. So with the inner pair gone every lane has the count at each
 * instruction in between that it had, less one where it did not run, which
 * stays above zero. A break to beyond the inner if, of a loop around it, counts
 * one level less.
 *
 * Apple's G15 compiler has the same form, no loop around it, for the later cases
 * of a switch, each an if in the else of the one before: "if cc3, 1; ...; else
 * cc_always, 1; cmp ..., cc3, r4h, 2; while cc3, 1; jmp_exec_none ...;
 * pop_exec 1" (D3DMetal's Cyberpunk 2077 kernels, 27.2.1).
 *
 * A loop that ends an if is the same with the push_exec before it: its breaks
 * leave the lanes to the outer pop_exec.
 *
 * An inner else would tell the lanes that failed b from those that failed a by
 * their counts, so such an if keeps its level.
 *
 * Run after agx_opt_jmp_none, whose jumps to the inner pop_exec then reach the
 * outer one, the next instruction.
 */

/* The first instruction past a block's end in the program's order */
static agx_instr *
next_instr(agx_context *ctx, agx_block *block)
{
   agx_foreach_block_from(ctx, block, next) {
      if (next != block && !list_is_empty(&next->instructions))
         return agx_first_instr(next);
   }

   return NULL;
}

static bool
is_pop(const agx_instr *I)
{
   return I && I->op == AGX_OPCODE_POP_EXEC && I->nest == 1;
}

/* The if whose failing lanes go to a block without an else */
static agx_instr *
if_to(agx_block *join, agx_block **from)
{
   agx_instr *first = agx_first_instr(join);

   if (first->op == AGX_OPCODE_ELSE_ICMP || first->op == AGX_OPCODE_ELSE_FCMP)
      return NULL;

   agx_foreach_predecessor(join, pred) {
      agx_foreach_instr_in_block_rev(*pred, I) {
         if (!instr_after_logical_end(I))
            break;

         if ((I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP) &&
             I->target == join && I->nest == 1) {
            *from = *pred;
            return I;
         }
      }
   }

   return NULL;
}

static bool
end_if(agx_context *ctx, agx_block *join, agx_instr *pop)
{
   agx_block *from;
   agx_instr *if_ = if_to(join, &from);

   if (!if_)
      return false;

   agx_builder b = agx_init_builder(ctx, agx_before_instr(if_));

   if (if_->op == AGX_OPCODE_IF_FCMP) {
      agx_while_fcmp(&b, if_->src[0], if_->src[1], 1, if_->fcond,
                     if_->invert_cond, join);
   } else {
      agx_while_icmp(&b, if_->src[0], if_->src[1], 1, if_->icond,
                     if_->invert_cond, join);
   }

   agx_remove_instruction(if_);
   agx_remove_instruction(pop);

   /* The breaks between them to beyond the join */
   agx_foreach_block_from(ctx, from, block) {
      if (block == from)
         continue;

      if (block == join)
         break;

      agx_foreach_instr_in_block(block, I) {
         if ((I->op == AGX_OPCODE_BREAK || I->op == AGX_OPCODE_BREAK_IF_ICMP ||
              I->op == AGX_OPCODE_BREAK_IF_FCMP) &&
             I->target->index > join->index) {
            assert(I->nest > 1 && "it leaves the if too");
            I->nest--;
         }
      }
   }

   return true;
}

static bool
end_loop(agx_block *latch, agx_instr *pop)
{
   agx_instr *back = agx_prev_op(pop);

   if (pop == agx_first_instr(latch) || back->op != AGX_OPCODE_JMP_EXEC_ANY)
      return false;

   /* agx_push_exec: an if of every lane, with nowhere to go, before the loop */
   agx_block *before = agx_prev_block(back->target);
   agx_instr *push = before ? agx_last_instr(before) : NULL;

   if (!push || push->op != AGX_OPCODE_IF_FCMP || push->target ||
       push->nest != 1)
      return false;

   agx_remove_instruction(push);
   agx_remove_instruction(pop);
   return true;
}

bool
agx_opt_tail_ifs(agx_context *ctx)
{
   bool progress = false;

   agx_foreach_block(ctx, block) {
      agx_instr *pop = agx_last_instr(block);

      if (is_pop(pop) && is_pop(next_instr(ctx, block)))
         progress |= end_if(ctx, block, pop) || end_loop(block, pop);
   }

   return progress;
}
