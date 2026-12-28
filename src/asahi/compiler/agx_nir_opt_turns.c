/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A loop over each invocation's own list whose subgroup takes turns, so that
 * all that run the body at once have one item:
 *
 *    loop {
 *       x = next(state);
 *       if (x == readFirstInvocation(x)) { state = body(state, x); }
 *       if (done(state)) break;
 *    }
 *
 * On hardware whose loads and descriptors ask for one index a subgroup that
 * pays. Here an index is a value of the lane, and the turns are passes that
 * lanes wait out, with a shuffle, a compare and a branch each: Cyberpunk
 * 2077's froxels and lights take their turns by light.
 *
 * An invocation whose turn it is not changes nothing, so it does the same
 * bodies in the same order when it never waits: the test is true and what the
 * first invocation read is its own. That holds where
 *
 * - all else in the loop only computes values, and the values the loop carries
 *   are the same after a pass without the body;
 * - the body has no operation across the invocations and writes nothing, so
 *   that no other lane sees whose turn came first, and nothing else reads what
 *   the first invocation had;
 * - an exit behind the body is not taken by one that waits. In the first pass
 *   the condition around the loop says so, in a later one the pass before: what
 *   the exit asked then and did not leave by is what the loop carries on, and
 *   so what it asks again. One before the body, or in it, asks what it asked in
 *   the pass before.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

struct turns {
   nir_loop *loop;
   nir_if *nif;

   /* The side with the body */
   bool body_then;

   nir_def *cmp;
   nir_intrinsic_instr *read;
   nir_scalar item;
};

static bool
reads_other(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_read_first_invocation ||
          intr->intrinsic == nir_intrinsic_read_invocation;
}

static nir_block *
jump_block(struct exec_list *list)
{
   nir_block *last =
      nir_cf_node_as_block(exec_node_data(nir_cf_node, exec_list_get_tail(list),
                                          node));
   return nir_block_ends_in_jump(last) ? last : NULL;
}

/* The if asks whether a value is what another invocation has of it */
static bool
match_turn(struct turns *t, nir_if *nif)
{
   nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
   if (!nir_scalar_is_alu(cond) || !list_is_singular(&cond.def->uses))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op != nir_op_ieq && op != nir_op_ine)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar a = nir_scalar_chase_alu_src(cond, i);
      nir_scalar b = nir_scalar_chase_alu_src(cond, 1 - i);

      if (!nir_scalar_is_intrinsic(a) || a.def->num_components != 1)
         continue;

      nir_intrinsic_instr *read = nir_def_as_intrinsic(a.def);
      if (!reads_other(read) ||
          !nir_scalar_equal(nir_scalar_resolved(read->src[0].ssa, 0),
                            nir_scalar_resolved(b.def, b.comp)))
         continue;

      t->nif = nif;
      t->cmp = cond.def;
      t->read = read;
      t->item = nir_scalar_resolved(read->src[0].ssa, 0);
      t->body_then = op == nir_op_ieq;
      return true;
   }

   return false;
}

/* Whether a block is in a side of an if */
static bool
in_side(nir_if *nif, bool then, nir_block *block)
{
   for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
      if (n->parent != &nif->cf_node)
         continue;

      foreach_list_typed(nir_cf_node, node, node,
                         then ? &nif->then_list : &nif->else_list) {
         if (node == n)
            return true;
      }

      return false;
   }

   return false;
}

static bool
in_body(const struct turns *t, nir_block *block)
{
   return in_side(t->nif, t->body_then, block);
}

/* What a subgroup or a quad does together, by the forms agx_nir_lower_subgroups
 * leaves too, which carry no semantic */
static bool
crosses_lanes(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return nir_tex_instr_has_implicit_derivative(
         nir_instr_as_tex((nir_instr *)instr));

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr =
      nir_instr_as_intrinsic((nir_instr *)instr);

   if (nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP) ||
       nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_QUADGROUP))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_load_active_subgroup_invocation_agx:
   case nir_intrinsic_load_active_subgroup_count_agx:
   case nir_intrinsic_quad_ballot_agx:
   case nir_intrinsic_simd_shuffle_up_agx:
   case nir_intrinsic_simd_shuffle_down_agx:
      return true;
   default:
      return false;
   }
}

/* Whether the instruction serves only to choose the invocation that is read */
static bool
only_for_read(const struct turns *t, nir_def *def, unsigned depth)
{
   if (def == &t->read->def)
      return true;

   if (!def || !depth)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user == &t->read->instr) {
         if (use != &t->read->src[1])
            return false;
      } else if (user->type == nir_instr_type_phi ||
                 !only_for_read(t, nir_instr_def(user), depth - 1)) {
         return false;
      }
   }

   return true;
}

/* A pass more or fewer of it is seen by nobody */
static bool
only_computes(const struct turns *t, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
   case nir_instr_type_phi:
      return true;

   case nir_instr_type_tex:
      return !crosses_lanes(instr);

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (crosses_lanes(instr))
         return nir_intrinsic_infos[intr->intrinsic].has_dest &&
                only_for_read(t, &intr->def, 6);

      return nir_intrinsic_can_reorder(intr);
   }

   default:
      return false;
   }
}

/* What the body may hold: nothing another lane sees, by a write, an atomic, a
 * demotion or an operation they do together */
static bool
is_own(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
   case nir_instr_type_phi:
      return true;

   case nir_instr_type_tex:
      return !crosses_lanes(instr);

   case nir_instr_type_intrinsic: {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;

      return !crosses_lanes(instr) &&
             (nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE);
   }

   default:
      return false;
   }
}

/* Whether a value the loop carries is the phi's own after a pass without the
 * body */
static bool
is_kept(const struct turns *t, nir_def *def, const nir_phi_instr *phi,
        unsigned depth)
{
   if (def == &phi->def)
      return true;

   nir_instr *instr = nir_def_instr(def);
   if (!depth || instr->type != nir_instr_type_phi ||
       instr->block == nir_loop_first_block(t->loop))
      return false;

   nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
      if (in_body(t, src->pred))
         continue;

      if (!is_kept(t, src->src.ssa, phi, depth - 1))
         return false;
   }

   return true;
}

/* What an exit's operand is in the first pass, where that has no turn, if it
 * tells of every pass without one: a later pass finds what the loop carried to
 * it, which must be what the exit asked in the pass before and did not leave
 * by. NULL if not.
 */
static nir_scalar
value_without_turn(const struct turns *t, nir_scalar asked)
{
   const nir_scalar none = {NULL, 0};
   nir_block *header = nir_loop_first_block(t->loop);
   nir_block *before =
      nir_cf_node_as_block(nir_cf_node_prev(&t->loop->cf_node));
   nir_scalar s = asked;

   for (unsigned depth = 0; depth < 5; ++depth) {
      nir_instr *instr = nir_def_instr(s.def);

      if (nir_scalar_is_const(s) ||
          (nir_block_dominates(instr->block, header) && instr->block != header))
         return s;

      if (instr->type != nir_instr_type_phi)
         return none;

      nir_scalar next = none;
      nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
         nir_scalar v = nir_scalar_resolved(src->src.ssa, s.comp);

         if (instr->block == header && src->pred != before) {
            if (!nir_scalar_equal(v, asked))
               return none;
         } else if (!in_body(t, src->pred)) {
            if (next.def)
               return none;

            next = v;
         }
      }

      if (!next.def)
         return none;

      s = next;
   }

   return none;
}

struct compare {
   nir_op op;
   nir_scalar a, b;
};

static nir_op
inverse(nir_op op)
{
   switch (op) {
   case nir_op_ieq: return nir_op_ine;
   case nir_op_ine: return nir_op_ieq;
   case nir_op_ult: return nir_op_uge;
   case nir_op_uge: return nir_op_ult;
   case nir_op_ilt: return nir_op_ige;
   case nir_op_ige: return nir_op_ilt;
   default:         return nir_num_opcodes;
   }
}

/* An if's condition as one compare that holds in a side */
static bool
compare_of(const nir_if *nif, bool then, struct compare *c)
{
   nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);

   while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      cond = nir_scalar_chase_alu_src(cond, 0);
      then = !then;
   }

   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (inverse(op) == nir_num_opcodes)
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar b = nir_scalar_chase_alu_src(cond, 1);
   *c = (struct compare){
      then ? op : inverse(op),
      nir_scalar_resolved(a.def, a.comp),
      nir_scalar_resolved(b.def, b.comp),
   };
   return true;
}

/* With zero as ieq or ine of it, the constant second */
static struct compare
with_zero(struct compare c)
{
   bool first = nir_scalar_is_const(c.a) && !nir_scalar_as_uint(c.a);

   if (first && (c.op == nir_op_uge || c.op == nir_op_ult))
      return (struct compare){c.op == nir_op_uge ? nir_op_ieq : nir_op_ine,
                              c.b, c.a};

   if (first && (c.op == nir_op_ieq || c.op == nir_op_ine))
      return (struct compare){c.op, c.b, c.a};

   return c;
}

static bool
same_value(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return a.def->bit_size == b.def->bit_size &&
             nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   return nir_scalar_equal(a, b);
}

/* An if behind the body that leaves the loop: whether one without a turn stays,
 * in the first pass by what the ifs around the loop have asked */
static bool
stays_without_turn(const struct turns *t, const nir_if *nif, bool then)
{
   struct compare leave, around;
   if (!compare_of(nif, then, &leave))
      return false;

   leave.a = value_without_turn(t, leave.a);
   leave.b = value_without_turn(t, leave.b);
   if (!leave.a.def || !leave.b.def)
      return false;

   leave = with_zero(leave);

   for (nir_cf_node *n = &t->loop->cf_node; n->parent; n = n->parent) {
      if (n->parent->type != nir_cf_node_if)
         continue;

      nir_if *outer = nir_cf_node_as_if(n->parent);
      nir_block *header = nir_loop_first_block(t->loop);

      if (!compare_of(outer, in_side(outer, true, header), &around))
         continue;

      around = with_zero(around);
      if (around.op == inverse(leave.op) && same_value(around.a, leave.a) &&
          same_value(around.b, leave.b))
         return true;
   }

   return false;
}

static bool
holds(const nir_cf_node *node, const nir_cf_node *in)
{
   for (; in; in = in->parent) {
      if (in == node)
         return true;
   }

   return false;
}

/* The ways out of the loop on the way to the test, and behind it */
static bool
exits_allow(const struct turns *t, struct exec_list *list, bool *behind)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node == &t->nif->cf_node) {
         *behind = true;
         continue;
      }

      if (node->type == nir_cf_node_loop)
         return false;

      if (node->type != nir_cf_node_if) {
         if (nir_block_ends_in_jump(nir_cf_node_as_block(node)))
            return false;
         continue;
      }

      nir_if *nif = nir_cf_node_as_if(node);
      nir_block *leave[2] = {jump_block(&nif->else_list),
                             jump_block(&nif->then_list)};

      for (unsigned then = 0; then < 2; ++then) {
         if (leave[then] && *behind && !stays_without_turn(t, nif, then))
            return false;
      }

      bool around = holds(node, &t->nif->cf_node);
      bool then = around && in_side(nif, true, nir_if_first_then_block(t->nif));

      /* A jump deeper in it is not looked into */
      nir_foreach_block_in_cf_node(block, node) {
         if (nir_block_ends_in_jump(block) && block != leave[0] &&
             block != leave[1] && !(around && in_side(nif, then, block)))
            return false;
      }

      /* The test in an if: one whose other side leaves */
      if (around && (leave[then] || !leave[!then] ||
                     !exits_allow(t, then ? &nif->then_list : &nif->else_list,
                                  behind)))
         return false;
   }

   return true;
}

static bool
can_do_without(const struct turns *t)
{
   nir_block *header = nir_loop_first_block(t->loop);
   nir_block *before =
      nir_cf_node_as_block(nir_cf_node_prev(&t->loop->cf_node));

   if (nir_loop_has_continue_construct(t->loop) ||
       nir_block_num_preds(header) != 2)
      return false;

   /* What the first invocation had is read by the test and in the body alone */
   nir_foreach_use_including_if(use, &t->read->def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user == nir_def_instr(t->cmp) || in_body(t, user->block))
         continue;

      if (user->type != nir_instr_type_phi ||
          !in_body(t, list_entry(use, nir_phi_src, src)->pred))
         return false;
   }

   bool behind = false;
   if (!exits_allow(t, &t->loop->body, &behind))
      return false;

   nir_foreach_block_in_cf_node(block, &t->loop->cf_node) {
      bool body = in_body(t, block);

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            /* The side without the body has none, those of other ifs are
             * judged above */
            if (nir_instr_as_jump(instr)->type != nir_jump_break ||
                in_side(t->nif, !t->body_then, block))
               return false;
         } else if (instr != &t->read->instr &&
                    !(body ? is_own(instr) : only_computes(t, instr))) {
            return false;
         }
      }
   }

   nir_foreach_phi(phi, header) {
      nir_foreach_phi_src(src, phi) {
         if (src->pred != before && !is_kept(t, src->src.ssa, phi, 6))
            return false;
      }
   }

   return true;
}

static void
take_none(nir_builder *b, const struct turns *t)
{
   b->cursor = nir_before_cf_node(&t->nif->cf_node);
   nir_src_rewrite(&t->nif->condition, nir_imm_bool(b, t->body_then));

   b->cursor = nir_after_instr(&t->read->instr);
   nir_def_rewrite_uses(&t->read->def, nir_mov_scalar(b, t->item));
   nir_instr_remove(&t->read->instr);

   /* A handle made of the item is the lane's own now */
   nir_foreach_block_in_cf_node(block, &t->nif->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_instr_as_tex(instr)->texture_non_uniform = true;
            nir_instr_as_tex(instr)->sampler_non_uniform = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (nir_intrinsic_has_access(intr) &&
                nir_intrinsic_infos[intr->intrinsic].has_dest)
               nir_intrinsic_set_access(
                  intr, nir_intrinsic_access(intr) | ACCESS_NON_UNIFORM);
         }
      }
   }
}

/* The tests in a loop's own list, or in an if there whose other side leaves */
static bool
visit_loop(nir_builder *b, nir_loop *loop, struct exec_list *list)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, child, node, list) {
      if (child->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(child);
      struct turns t = {.loop = loop};

      if (match_turn(&t, nif)) {
         if (can_do_without(&t)) {
            take_none(b, &t);
            progress = true;
         }
      } else if (jump_block(&nif->else_list)) {
         progress |= visit_loop(b, loop, &nif->then_list);
      } else if (jump_block(&nif->then_list)) {
         progress |= visit_loop(b, loop, &nif->else_list);
      }
   }

   return progress;
}

static bool
visit_list(nir_builder *b, struct exec_list *list)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= visit_list(b, &nif->then_list);
         progress |= visit_list(b, &nif->else_list);
         continue;
      }

      if (node->type != nir_cf_node_loop)
         continue;

      nir_loop *loop = nir_cf_node_as_loop(node);
      progress |= visit_list(b, &loop->body);

      progress |= visit_loop(b, loop, &loop->body);
   }

   return progress;
}

bool
agx_nir_opt_turns(nir_shader *s)
{
   bool any = false;

   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);

      nir_metadata_require(impl, nir_metadata_dominance);
      any |= nir_progress(visit_list(&b, &impl->body), impl,
                          nir_metadata_control_flow);
   }

   return any;
}
