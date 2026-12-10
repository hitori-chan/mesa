/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A loop that never takes its back edge runs once: every path through its body
 * ends in a break (or a halt), and it has no continue, so its header's only
 * predecessor is the block before it. DXIL's breakable blocks are such loops
 * (vkd3d-proton's dxil-spirv emits loop { ... break } for a structured
 * selection that breaks out early), and nir_opt_loop_unroll's wrapper_unroll
 * takes them only with at most three breaks, each at the end of an if at the
 * body's top level. This takes the rest, as plain control flow:
 *
 * - each break is removed; one that is not at the body's top level first sets
 *   a flag (go = false);
 * - after an if one side of which always leaves the loop, the rest of the
 *   enclosing list moves into the other side;
 * - after an if one side of which leaves the loop on some paths only, the rest
 *   of the enclosing list runs under if (go);
 * - the body then replaces the loop.
 *
 * The phis of the body's blocks and of the block after the loop are lowered to
 * registers first and rebuilt after, and SSA dominance is repaired, as
 * nir_lower_returns does for returns. Where moved code begins, no break has
 * been taken: the flag is set and the loop's results are undefined there, so
 * a result written at one break is not kept through the code to the next (the
 * hardware's break keeps it in the lane that left; build 1's registers kept it
 * in every lane, 471 -> 1,087 instructions in a vkonce program).
 *
 * A loop around one was not unrolled (nir_opt_loop_unroll leaves a loop with
 * a nested one); without unroll_outer it stays so (dont_unroll), and the pass
 * changes the one-trip loops alone. Without flagged, a loop that needs the flag
 * stays a loop: only the breaks that end an if's side that always leaves,
 * or the body, go.
 *
 * In a loop, a lane that broke has the body's variables undefined: at its
 * break, and with left_undef on the side of each if (go) that it takes.
 * Without the latter, a variable written in the code under if (go) is, where
 * that if joins, the value it had before; on the paths that never wrote it
 * that is the value from the last iteration of the loop around, so each such
 * variable lives through all of that loop (Cyberpunk 2077's bd9701fe, four
 * 32-bit ones: 167 registers against 159 as a loop, 576 threads against 640).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

struct one_trip {
   nir_builder b;
   nir_loop *loop;
   struct exec_list *cf_list;

   /* 1-bit register: no break taken yet */
   nir_def *go;

   /* The registers of the phis after the loop, written where each break was */
   struct util_dynarray exits;

   /* The registers of the body's phis */
   struct util_dynarray vars;

   /* A loop around this one */
   bool nested;

   /* The body's variables undefined on if (go)'s other side */
   bool left_undef;
};

static bool lower_list(struct exec_list *list, struct one_trip *s);

/* Whether control reaches the end of a list that the loop has not left */
static bool
falls_through(struct exec_list *list)
{
   nir_block *last = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node));

   return nir_block_num_preds(last) > 0 && !nir_block_ends_in_jump(last);
}

/* The breaks to this loop each end their list, and no code follows a block
 * that nothing reaches. dead_cf leaves both so; anything else is left alone.
 */
static bool
can_lower_list(struct exec_list *list, nir_block *header)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         bool last = nir_cf_node_is_last(node);

         if (nir_block_ends_in_jump(block) && !last)
            return false;

         if (block != header && nir_block_num_preds(block) == 0 &&
             (!last || !exec_list_is_empty(&block->instr_list)))
            return false;

         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump &&
                nir_instr_as_jump(instr)->type != nir_jump_break &&
                nir_instr_as_jump(instr)->type != nir_jump_halt)
               return false;
         }
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!can_lower_list(&nif->then_list, header) ||
             !can_lower_list(&nif->else_list, header))
            return false;
         break;
      }

      case nir_cf_node_loop:
         /* Its breaks are its own */
         break;

      default:
         UNREACHABLE("Invalid CF node type");
      }
   }

   return true;
}

/* Whether a break to this loop sits in the list, at any depth */
static bool
list_breaks(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         if (nir_block_ends_in_break(nir_cf_node_as_block(node)))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (list_breaks(&nif->then_list) || list_breaks(&nif->else_list))
            return true;
      }
   }

   return false;
}

static bool
is_one_trip(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);

   /* A loop no break leaves halts on every path, so nothing after it runs;
    * where its body's last block ends in that halt, nir_cf_reinsert could not
    * join it to the code after the loop */
   return !nir_loop_has_continue_construct(loop) &&
          nir_block_num_preds(header) == 1 && !falls_through(&loop->body) &&
          list_breaks(&loop->body) && can_lower_list(&loop->body, header);
}

/* Whether lowering the list puts code under if (go): lower_if's last case.
 * At the body's top level, a last block holding only the break is nothing
 * when the loop has no result to write there.
 */
static bool
needs_flag(struct exec_list *list, bool top, bool results)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      if (needs_flag(&nif->then_list, false, results) ||
          needs_flag(&nif->else_list, false, results))
         return true;

      const bool then_breaks = list_breaks(&nif->then_list);
      const bool else_breaks = list_breaks(&nif->else_list);
      if (!then_breaks && !else_breaks)
         continue;

      nir_block *next = nir_cf_node_as_block(nir_cf_node_next(node));
      const bool nothing =
         nir_cf_node_is_last(&next->cf_node) &&
         (exec_list_is_empty(&next->instr_list) ||
          (top && !results && nir_block_ends_in_break(next) &&
           exec_list_length(&next->instr_list) == 1));
      if (nothing)
         continue;

      const bool then_exits = !falls_through(&nif->then_list);
      const bool else_exits = !falls_through(&nif->else_list);
      if ((then_exits && else_exits) || (then_exits && !else_breaks) ||
          (else_exits && !then_breaks))
         continue;

      return true;
   }

   return false;
}

static bool
loop_needs_flag(nir_loop *loop)
{
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   nir_instr *first = nir_block_first_instr(after);
   const bool results = first != NULL && first->type == nir_instr_type_phi;

   return needs_flag(&loop->body, true, results);
}

/* nir_lower_phis_to_regs_block, keeping the registers in REGS */
static void
phis_to_regs_block(nir_block *block, nir_builder *b, struct util_dynarray *regs)
{
   nir_foreach_phi_safe(phi, block) {
      nir_def *reg =
         nir_decl_reg(b, phi->def.num_components, phi->def.bit_size, 0);
      util_dynarray_append(regs, reg);

      b->cursor = nir_after_instr(&phi->instr);
      nir_def_rewrite_uses(&phi->def, nir_load_reg(b, reg));

      nir_foreach_phi_src(src, phi) {
         b->cursor = nir_after_block_before_jump(src->pred);
         nir_store_reg(b, src->src.ssa, reg);
      }

      nir_instr_remove(&phi->instr);
   }
}

/* Every phi at this loop's level (not in nested loops) to registers, so that
 * the blocks can change predecessors */
static void
phis_to_regs(struct exec_list *list, struct one_trip *s)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         phis_to_regs_block(nir_cf_node_as_block(node), &s->b, &s->vars);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         phis_to_regs(&nif->then_list, s);
         phis_to_regs(&nif->else_list, s);
      }
   }
}

static void
store_undef(nir_builder *b, struct util_dynarray *regs)
{
   util_dynarray_foreach(regs, nir_def *, reg) {
      nir_intrinsic_instr *decl = nir_reg_get_decl(*reg);
      nir_store_reg(b,
                    nir_undef(b, nir_intrinsic_num_components(decl),
                              nir_intrinsic_bit_size(decl)),
                    *reg);
   }
}

static bool
lower_block(nir_block *block, struct one_trip *s)
{
   if (!nir_block_ends_in_break(block))
      return false;

   nir_instr_remove(nir_block_last_instr(block));

   /* The body's top-level break ends the body: nothing follows it */
   if (s->cf_list == &s->loop->body)
      return true;

   /* A lane that left runs none of the body's code again, so its variables
    * are undefined from here: none comes round a loop around this one. Not
    * said where no loop is around: the joins' selects it leaves cost more in
    * the fragment shaders than the value they keep (Cyberpunk 2077's: 1,735
    * main instructions fewer with it, 3,153 without). */
   nir_builder *b = &s->b;
   b->cursor = nir_after_block(block);
   nir_store_reg(b, nir_imm_false(b), s->go);
   if (s->nested)
      store_undef(b, &s->vars);
   return true;
}

/* Code moved behind a break runs only where no break was taken: there the
 * flag is true and the loop's results are not yet written (each path to the
 * body's end writes them at its break). Saying so keeps a result written at
 * one break from living through the code to the next, beside the values that
 * code computes, and a flag from depending on the breaks before.
 */
static void
start_untaken(nir_cursor cursor, struct one_trip *s)
{
   nir_builder *b = &s->b;
   b->cursor = cursor;
   nir_store_reg(b, nir_imm_true(b), s->go);
   store_undef(b, &s->exits);
}

static void
reinsert_rest(nir_cf_list *rest, nir_cursor cursor, struct one_trip *s)
{
   start_untaken(cursor, s);
   nir_cf_reinsert(rest, s->b.cursor);
}

static bool
lower_if(nir_if *nif, struct one_trip *s)
{
   const bool then_exits = !falls_through(&nif->then_list);
   const bool else_exits = !falls_through(&nif->else_list);

   const bool then_breaks = lower_list(&nif->then_list, s);
   const bool else_breaks = lower_list(&nif->else_list, s);

   if (!then_breaks && !else_breaks)
      return false;

   nir_builder *b = &s->b;
   b->cursor = nir_after_cf_node(&nif->cf_node);

   /* Nothing follows the if in its list */
   if (nir_cursors_equal(b->cursor, nir_after_cf_list(s->cf_list)))
      return true;

   nir_cf_list rest;
   nir_cf_extract(&rest, nir_after_cf_node(&nif->cf_node),
                  nir_after_cf_list(s->cf_list));

   if (then_exits && else_exits) {
      /* Unreachable */
      nir_cf_delete(&rest);
   } else if (then_exits && !else_breaks) {
      reinsert_rest(&rest, nir_after_cf_list(&nif->else_list), s);
   } else if (else_exits && !then_breaks) {
      reinsert_rest(&rest, nir_after_cf_list(&nif->then_list), s);
   } else {
      /* A side leaves on some paths only: what follows runs where none did */
      b->cursor = nir_after_cf_node(&nif->cf_node);
      nir_if *rest_if = nir_push_if(b, nir_load_reg(b, s->go));
      if (s->nested && s->left_undef) {
         /* Each lane here broke: as at its break (lower_block) */
         nir_push_else(b, rest_if);
         store_undef(b, &s->vars);
      }
      nir_pop_if(b, rest_if);
      reinsert_rest(&rest, nir_before_cf_list(&rest_if->then_list), s);
   }

   return true;
}

static bool
lower_list(struct exec_list *list, struct one_trip *s)
{
   bool progress = false;
   struct exec_list *parent = s->cf_list;
   s->cf_list = list;

   /* Backwards: the rest of a list is lowered before an if moves it */
   foreach_list_typed_reverse_safe(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         progress |= lower_block(nir_cf_node_as_block(node), s);
         break;

      case nir_cf_node_if:
         progress |= lower_if(nir_cf_node_as_if(node), s);
         break;

      case nir_cf_node_loop:
         break;

      default:
         UNREACHABLE("Invalid CF node type");
      }
   }

   s->cf_list = parent;
   return progress;
}


static void
lower_loop(nir_function_impl *impl, nir_loop *loop, bool left_undef)
{
   struct one_trip s = {
      .b = nir_builder_create(impl),
      .loop = loop,
      .left_undef = left_undef,
   };
   util_dynarray_init(&s.exits, NULL);
   util_dynarray_init(&s.vars, NULL);

   for (nir_cf_node *n = loop->cf_node.parent; n != NULL; n = n->parent)
      s.nested |= n->type == nir_cf_node_loop;

   phis_to_regs(&loop->body, &s);
   phis_to_regs_block(nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node)),
                      &s.b, &s.exits);

   /* Also where the loop was: in a loop around it, the results would
    * otherwise come round from the last iteration, live through all of it */
   s.go = nir_decl_reg(&s.b, 1, 1, 0);
   start_untaken(nir_before_cf_node(&loop->cf_node), &s);

   lower_list(&loop->body, &s);
   util_dynarray_fini(&s.exits);
   util_dynarray_fini(&s.vars);

   nir_cf_list body;
   nir_cf_extract(&body, nir_before_cf_list(&loop->body),
                  nir_after_cf_list(&loop->body));
   nir_cf_reinsert(&body, nir_after_cf_node(&loop->cf_node));
   nir_cf_node_remove(&loop->cf_node);
}

/* The nearest loop around this one that is not itself one-trip */
static void
keep_outer_rolled(nir_loop *loop, struct set *one_trip)
{
   for (nir_cf_node *n = loop->cf_node.parent; n; n = n->parent) {
      if (n->type != nir_cf_node_loop)
         continue;

      nir_loop *outer = nir_cf_node_as_loop(n);
      if (_mesa_set_search(one_trip, outer))
         continue;

      if (outer->control == nir_loop_control_none)
         outer->control = nir_loop_control_dont_unroll;
      return;
   }
}

/* Whether phi a can be phi b: where their sources differ, a's is undefined */
static bool
phi_covers(nir_phi_instr *a, nir_phi_instr *b)
{
   if (a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size)
      return false;

   nir_foreach_phi_src(src, a) {
      if (nir_src_is_undef(src->src))
         continue;

      nir_phi_src *other = nir_phi_get_src_from_block(b, src->pred);
      if (other == NULL || other->src.ssa != src->src.ssa)
         return false;
   }

   return true;
}

/* The one value a phi takes where it is defined, if that dominates the phi */
static nir_def *
phi_only_value(nir_phi_instr *phi)
{
   nir_block *block = phi->instr.block;
   nir_def *def = NULL;

   nir_foreach_phi_src(src, phi) {
      if (nir_src_is_undef(src->src))
         continue;
      if (def != NULL && def != src->src.ssa)
         return NULL;
      def = src->src.ssa;
   }

   if (def == NULL || def == &phi->def || block->imm_dom == NULL ||
       !nir_block_dominates(nir_def_block(def), block->imm_dom))
      return NULL;

   return def;
}

/* A loop's result is undefined where no break was taken, and where one was,
 * it is mostly the value of a variable the code goes on computing: at the
 * join after a break it is that value, and at a later join its phi agrees
 * with the variable's wherever the result is defined. One is enough. Blocks in
 * order, so that a join's phis are settled before the next join compares
 * them (nir_opt_remove_phis and CSE run only after the pass).
 */
static void
merge_undef_phis(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_dominance);

   nir_foreach_block(block, impl) {
      nir_foreach_phi_safe(phi, block) {
         nir_def *only = phi_only_value(phi);
         if (only != NULL) {
            nir_def_replace(&phi->def, only);
            continue;
         }

         nir_foreach_phi(other, block) {
            if (other != phi && phi_covers(phi, other)) {
               nir_def_replace(&phi->def, &other->def);
               break;
            }
         }
      }
   }
}

bool
agx_nir_opt_one_trip_loops(nir_shader *shader, bool unroll_outer,
                           bool flagged, bool left_undef)
{
   bool any = false;

   nir_foreach_function_impl(impl, shader) {
      struct util_dynarray loops;
      util_dynarray_init(&loops, NULL);

      nir_foreach_loop(loop, impl) {
         if (is_one_trip(loop) && (flagged || !loop_needs_flag(loop)))
            util_dynarray_append(&loops, loop);
      }

      if (!util_dynarray_num_elements(&loops, nir_loop *)) {
         util_dynarray_fini(&loops);
         nir_no_progress(impl);
         continue;
      }

      nir_rematerialize_derefs_in_use_blocks_impl(impl);

      if (!unroll_outer) {
         struct set *set = _mesa_pointer_set_create(NULL);
         util_dynarray_foreach(&loops, nir_loop *, loop)
            _mesa_set_add(set, *loop);
         util_dynarray_foreach(&loops, nir_loop *, loop)
            keep_outer_rolled(*loop, set);
         _mesa_set_destroy(set, NULL);
      }

      /* Inner loops first: an outer one's lowering moves them whole */
      util_dynarray_foreach_reverse(&loops, nir_loop *, loop)
         lower_loop(impl, *loop, left_undef);

      util_dynarray_fini(&loops);

      nir_progress(true, impl, nir_metadata_none);
      nir_lower_reg_intrinsics_to_ssa_impl(impl);
      nir_repair_ssa_impl(impl);
      merge_undef_phis(impl);
      any = true;
   }

   return any;
}
