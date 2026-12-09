/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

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
 * AGX_G15_CF=elsec, before RA: an if whose else side is one block holding only
 * its else and pop_exec, the join's phis reading constants or uniforms from it
 * (NIR's empty else list; the optimizer put the immediates and uniforms in the
 * phis), gets those values written before the if, new values the phis read
 * from the else side. They are live on the else side alone, so the then side
 * may take their registers (its writes are its own lanes'), and the phi web
 * leads the allocator to give them the phi's register, as the then side's
 * value: the else side then copies nothing, and agx_opt_empty_else drops its
 * else. Apple's G15 code writes such values ahead of the if and has no else
 * there: Cyberpunk 2077's full-size compute main has 7 else in D3DMetal's
 * program (9643e8b8) against Mesa's 31, 24 of them an else side of copies
 * alone (bd9701fe). After DCE: the optimizer leaves the constants it put in
 * the phis dead in the else block.
 */
void
agx_opt_else_consts(agx_context *ctx)
{
   agx_foreach_block(ctx, P) {
      agx_instr *first = agx_first_instr(P), *last = agx_last_instr(P);

      if (!first || first->op != AGX_OPCODE_ELSE_FCMP || !last ||
          last->op != AGX_OPCODE_POP_EXEC ||
          list_first_entry(&first->link, agx_instr, link) != last ||
          agx_num_predecessors(P) != 1 || agx_num_successors(P) != 1)
         continue;

      agx_block *F = *util_dynarray_element(&P->predecessors, agx_block *, 0);
      agx_block *J = P->successors[0];
      agx_instr *if_ = agx_last_instr(F);

      if (!if_ ||
          (if_->op != AGX_OPCODE_IF_ICMP && if_->op != AGX_OPCODE_IF_FCMP) ||
          if_->target != P)
         continue;

      unsigned s = agx_predecessor_index(J, P);
      agx_builder b = agx_init_builder(ctx, agx_before_instr(if_));

      agx_foreach_phi_in_block(J, phi) {
         agx_index src = phi->src[s];

         if ((src.type != AGX_INDEX_IMMEDIATE &&
              src.type != AGX_INDEX_UNIFORM) ||
             phi->dest[0].size > AGX_SIZE_32 || phi->dest[0].memory)
            continue;

         agx_index x = agx_temp(ctx, phi->dest[0].size);

         if (src.type == AGX_INDEX_IMMEDIATE)
            agx_mov_imm_to(&b, x, src.value);
         else
            agx_mov_to(&b, x, src);

         phi->src[s] = x;
      }
   }
}
