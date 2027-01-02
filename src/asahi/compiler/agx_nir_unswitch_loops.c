/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A loop that asks in every pass what the whole draw knows, as DXC leaves a
 * constant buffer's flag read inside one: once the ifs are selects, each pass
 * computes both sides and drops one.
 *
 *    loop { x = flag ? f(y) : y; ... }
 *
 * is two loops behind one test,
 *
 *    if (flag) loop { x = f(y); ... } else loop { x = y; ... }
 *
 * each with the flag's value put in, so that the clean-up passes drop the side
 * not taken. Cyberpunk 2077's reflection march asks four times a step whether
 * the image holds two eyes side by side, 12 of its 57 operations.
 *
 * One flag a loop nest and run, the one that takes most, in the outermost loop
 * that is small enough. A value that differs between a subgroup's invocations
 * would run both loops, so only one the divergence analysis knows is the same
 * serves; the result does not depend on it.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* A pass of an inner loop counts as this many of the loop around it */
#define PASSES 4

/* What the flag must take off: at least this many instructions, and one in this
 * many of the loop's
 */
#define MIN_GAIN 4
#define MIN_SHARE 40

/* A value that is the flag, or its inverse */
struct alias {
   nir_def *def;
   bool inverted;
};

struct flag {
   nir_def *def;
   struct util_dynarray aliases;
};

struct state {
   nir_loop *loop;
   unsigned first, last;

   /* How many uses of a value the flag's value drops, by its nir_def */
   struct hash_table *dropped;
   unsigned gain;
};

static bool
in_loop(const struct state *s, const nir_block *block)
{
   return block->index >= s->first && block->index <= s->last;
}

static unsigned
instr_cost(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);

      /* Source modifiers and what only names registers */
      if (alu->op == nir_op_fneg || alu->op == nir_op_fabs ||
          alu->op == nir_op_mov || nir_op_is_vec(alu->op))
         return 0;

      return alu->def.num_components;
   }

   case nir_instr_type_tex:
   case nir_instr_type_intrinsic:
      return 1;

   default:
      return 0;
   }
}

/* How often a block of the loop runs, for one pass of the loop */
static unsigned
passes_in(const nir_loop *loop, const nir_block *block)
{
   unsigned passes = 1;

   for (const nir_cf_node *n = block->cf_node.parent; n != &loop->cf_node;
        n = n->parent) {
      if (n->type == nir_cf_node_loop)
         passes *= PASSES;
   }

   return passes;
}

static unsigned
block_passes(const struct state *s, const nir_block *block)
{
   return passes_in(s->loop, block);
}

static bool drop_src(nir_src *src, void *data);

/* One use of the value is gone: so is the value, with its last */
static void
drop_use(struct state *s, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (!in_loop(s, instr->block))
      return;

   if (instr->type == nir_instr_type_intrinsic &&
       !(nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic].flags &
         NIR_INTRINSIC_CAN_ELIMINATE))
      return;

   if (instr->type != nir_instr_type_intrinsic &&
       instr->type != nir_instr_type_alu && instr->type != nir_instr_type_tex)
      return;

   struct hash_entry *entry = _mesa_hash_table_search(s->dropped, def);
   uintptr_t n = 1 + (entry ? (uintptr_t)entry->data : 0);
   _mesa_hash_table_insert(s->dropped, def, (void *)n);

   if (n == list_length(&def->uses)) {
      s->gain += instr_cost(instr) * block_passes(s, instr->block);
      nir_foreach_src(instr, drop_src, s);
   }
}

static bool
drop_src(nir_src *src, void *data)
{
   drop_use(data, src->ssa);
   return true;
}

static void
drop_side(struct state *s, nir_if *nif, bool taken)
{
   nir_block *begin = taken ? nir_if_first_else_block(nif)
                            : nir_if_first_then_block(nif);
   nir_block *end = taken ? nir_if_last_else_block(nif)
                          : nir_if_last_then_block(nif);

   for (nir_block *block = begin;; block = nir_block_cf_tree_next(block)) {
      nir_foreach_instr(instr, block)
         s->gain += instr_cost(instr) * block_passes(s, block);

      if (block == end)
         break;
   }

   nir_block *after =
      nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_foreach_phi(phi, after) {
      /* None where the side leaves the loop */
      nir_foreach_phi_src(src, phi) {
         unsigned at = nir_def_block(src->src.ssa)->index;

         if (src->pred == end && (at < begin->index || at > end->index))
            drop_use(s, src->src.ssa);
      }
   }
}

/* Two comparisons one of which is the other's inverse, for every value */
static bool
inverse_ops(nir_op a, nir_op b)
{
   static const nir_op pairs[][2] = {
      {nir_op_ieq, nir_op_ine},
      {nir_op_feq, nir_op_fneu},
      {nir_op_ilt, nir_op_ige},
      {nir_op_ult, nir_op_uge},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(pairs); ++i) {
      if ((a == pairs[i][0] && b == pairs[i][1]) ||
          (a == pairs[i][1] && b == pairs[i][0]))
         return true;
   }

   return false;
}

static bool
same_flag(nir_def *a, nir_def *b, bool *inverted)
{
   if (a == b)
      return true;

   nir_alu_instr *x = nir_def_as_alu_or_null(a);
   nir_alu_instr *y = nir_def_as_alu_or_null(b);

   if (!x || !y || nir_op_infos[x->op].num_inputs != 2 ||
       nir_op_infos[y->op].num_inputs != 2 ||
       !nir_alu_srcs_equal(x, y, 0, 0) || !nir_alu_srcs_equal(x, y, 1, 1) ||
       x->fp_math_ctrl != y->fp_math_ctrl)
      return false;

   if (x->op != y->op && !inverse_ops(x->op, y->op))
      return false;

   *inverted ^= x->op != y->op;
   return true;
}

/* The loop computes it from what it does not change itself: before the loop, it
 * is the same
 */
static bool
can_precede(const struct state *s, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (!in_loop(s, instr->block))
      return true;

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_def *src = alu->src[i].src.ssa;

      if (!nir_def_is_const(src) && in_loop(s, nir_def_block(src)))
         return false;
   }

   return true;
}

static void
add_condition(const struct state *s, struct util_dynarray *flags, nir_src *cond)
{
   nir_def *def = cond->ssa;
   bool inverted = false;

   if (def->num_components != 1 || nir_src_is_const(*cond) ||
       nir_src_is_divergent(cond))
      return;

   for (;;) {
      nir_alu_instr *alu = nir_def_as_alu_or_null(def);
      if (!alu || alu->op != nir_op_inot ||
          alu->src[0].src.ssa->num_components != 1)
         break;

      def = alu->src[0].src.ssa;
      inverted = !inverted;
   }

   if (def->bit_size != 1 || !can_precede(s, def))
      return;

   struct flag *flag = NULL;
   util_dynarray_foreach(flags, struct flag, it) {
      bool other = inverted;

      if (same_flag(it->def, def, &other)) {
         inverted = other;
         flag = it;
         break;
      }
   }

   if (!flag) {
      struct flag empty = {.def = def};
      util_dynarray_init(&empty.aliases, NULL);
      util_dynarray_append(flags, empty);
      flag = util_dynarray_top_ptr(flags, struct flag);
   }

   util_dynarray_foreach(&flag->aliases, struct alias, a) {
      if (a->def == cond->ssa)
         return;
   }

   util_dynarray_append(&flag->aliases,
                        ((struct alias){cond->ssa, inverted}));
}

/* What the loop's passes no longer run once the flag's value is known */
static unsigned
gain_of(struct state *s, const struct flag *flag, bool value)
{
   s->gain = 0;
   _mesa_hash_table_clear(s->dropped, NULL);

   util_dynarray_foreach(&flag->aliases, struct alias, a) {
      bool taken = value ^ a->inverted;

      nir_foreach_use_including_if(use, a->def) {
         if (nir_src_is_if(use)) {
            nir_if *nif = nir_src_use_if(use);
            nir_block *before =
               nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));

            if (in_loop(s, before)) {
               s->gain += block_passes(s, before);
               drop_side(s, nif, taken);
            }
            continue;
         }

         nir_instr *user = nir_src_use_instr(use);
         if (user->type != nir_instr_type_alu || !in_loop(s, user->block))
            continue;

         nir_alu_instr *sel = nir_instr_as_alu(user);
         if (sel->op == nir_op_bcsel && use == &sel->src[0].src) {
            s->gain += instr_cost(user) * block_passes(s, user->block);
            drop_use(s, sel->src[taken ? 2 : 1].src.ssa);
         }
      }
   }

   return s->gain;
}

/* A barrier waits for the whole workgroup, a subgroup's flag is not its */
static bool
keeps_whole(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr =
      nir_instr_as_intrinsic((nir_instr *)instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      return nir_intrinsic_execution_scope(intr) != SCOPE_NONE;
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
      return true;
   default:
      return false;
   }
}

/* Whether a loop of most instructions at most may be made two, neither it nor
 * one in it or around it having been; what the copy adds and what one pass
 * runs */
bool
agx_nir_can_version_loop(nir_loop *loop, unsigned most, unsigned *size,
                         unsigned *pass)
{
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   *size = *pass = 0;

   if (nir_loop_has_continue_construct(loop) ||
       nir_block_num_preds(after) == 0)
      return false;

   for (nir_cf_node *n = &loop->cf_node; n; n = n->parent) {
      if (n->type == nir_cf_node_loop && nir_cf_node_as_loop(n)->versioned)
         return false;
   }

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      for (nir_cf_node *n = block->cf_node.parent; n != &loop->cf_node;
           n = n->parent) {
         if (n->type == nir_cf_node_loop && nir_cf_node_as_loop(n)->versioned)
            return false;
      }

      nir_foreach_instr(instr, block) {
         if (keeps_whole(instr))
            return false;

         *size += instr_cost(instr);
         *pass += instr_cost(instr) * passes_in(loop, block);
      }
   }

   return *size <= most;
}

static void
set_flag(nir_builder *b, nir_loop *loop, struct hash_table *map,
         const struct flag *flag, bool value)
{
   nir_metadata_require(b->impl, nir_metadata_block_index);
   struct state s = {
      .loop = loop,
      .first = nir_loop_first_block(loop)->index,
      .last = nir_loop_last_block(loop)->index,
   };

   b->cursor = nir_before_cf_node(&loop->cf_node);

   util_dynarray_foreach(&flag->aliases, struct alias, a) {
      struct hash_entry *entry =
         map ? _mesa_hash_table_search(map, a->def) : NULL;
      nir_def *def = entry ? entry->data : a->def;
      nir_def *known = nir_imm_bool(b, value ^ a->inverted);

      nir_foreach_use_including_if_safe(use, def) {
         nir_block *block =
            nir_src_is_if(use)
               ? nir_cf_node_as_block(
                    nir_cf_node_prev(&nir_src_use_if(use)->cf_node))
               : nir_src_use_instr(use)->block;

         if (in_loop(&s, block))
            nir_src_rewrite(use, known);
      }
   }
}

/* The loop behind a test of a value known before it, and its copy, returned,
 * where that is false. The map leads from the loop's values to the copy's. */
nir_loop *
agx_nir_version_loop(nir_function_impl *impl, nir_loop *loop, nir_def *flag,
                     struct hash_table *map)
{
   nir_builder b = nir_builder_create(impl);

   /* What the loop leaves is read through phis in the block after it, which go
    * with it
    */
   nir_convert_loop_to_lcssa(loop);
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));

   struct util_dynarray results;
   util_dynarray_init(&results, NULL);
   nir_foreach_phi(phi, after)
      util_dynarray_append(&results, &phi->def);

   nir_cf_list list, copy;
   b.cursor = nir_cf_extract(&list, nir_before_cf_node(&loop->cf_node),
                             nir_after_phis(after));

   nir_if *nif = nir_push_if(&b, flag);
   nir_pop_if(&b, nif);

   nir_cf_list_clone(&copy, &list, &nif->cf_node, map);
   nir_cf_reinsert(&list, nir_before_cf_list(&nif->then_list));
   nir_cf_reinsert(&copy, nir_before_cf_list(&nif->else_list));

   b.cursor = nir_after_cf_node_and_phis(&nif->cf_node);
   util_dynarray_foreach(&results, nir_def *, it) {
      nir_def *def = *it;
      nir_def *other = _mesa_hash_table_search(map, def)->data;
      nir_def *phi = nir_if_phi(&b, def, other);

      nir_foreach_use_including_if_safe(use, def) {
         if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(phi))
            nir_src_rewrite(use, phi);
      }
   }

   nir_loop *second = NULL;
   foreach_list_typed(nir_cf_node, node, node, &nif->else_list) {
      if (node->type == nir_cf_node_loop)
         second = nir_cf_node_as_loop(node);
   }

   nir_progress(true, impl, nir_metadata_none);
   util_dynarray_fini(&results);
   return second;
}

static nir_loop *
unswitch(nir_function_impl *impl, const struct state *s,
         const struct flag *flag)
{
   nir_loop *loop = s->loop;
   nir_builder b = nir_builder_create(impl);

   /* The flag itself before the loop, with the constants it is made of */
   if (in_loop(s, nir_def_block(flag->def))) {
      nir_alu_instr *alu = nir_def_as_alu(flag->def);
      nir_block *before =
         nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         nir_instr *src = nir_def_instr(alu->src[i].src.ssa);
         if (in_loop(s, src->block))
            nir_instr_move(nir_after_block(before), src);
      }

      nir_instr_move(nir_after_block(before), &alu->instr);
   }

   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   nir_loop *second = agx_nir_version_loop(impl, loop, flag->def, map);

   set_flag(&b, loop, NULL, flag, true);
   nir_progress(true, impl, nir_metadata_none);
   set_flag(&b, second, map, flag, false);
   nir_progress(true, impl, nir_metadata_none);

   _mesa_hash_table_destroy(map, NULL);
   return second;
}

/* The flag that takes most off a pass of the loop, if that is worth a copy: it
 * and what it takes. The state's and the flags' memory is the caller's. */
static struct flag *
find_flag(nir_function_impl *impl, nir_loop *loop, struct state *s,
          struct util_dynarray *flags, unsigned *gain)
{
   unsigned size, pass;

   util_dynarray_init(flags, NULL);
   *gain = 0;
   if (!agx_nir_can_version_loop(loop, AGX_MAX_VERSIONED_INSTRS, &size, &pass))
      return NULL;

   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_divergence);

   *s = (struct state){
      .loop = loop,
      .first = nir_loop_first_block(loop)->index,
      .last = nir_loop_last_block(loop)->index,
   };

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel)
               add_condition(s, flags, &alu->src[0].src);
         }
      }

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         add_condition(s, flags, &nif->condition);
   }

   struct flag *best = NULL;
   s->dropped = _mesa_pointer_hash_table_create(NULL);

   util_dynarray_foreach(flags, struct flag, flag) {
      unsigned g = MAX2(gain_of(s, flag, false), gain_of(s, flag, true));

      if (g > *gain) {
         best = flag;
         *gain = g;
      }
   }

   _mesa_hash_table_destroy(s->dropped, NULL);

   if (*gain >= MIN_GAIN && *gain * MIN_SHARE >= pass)
      return best;

   *gain = 0;
   return NULL;
}

static void
free_flags(struct util_dynarray *flags)
{
   util_dynarray_foreach(flags, struct flag, flag)
      util_dynarray_fini(&flag->aliases);
   util_dynarray_fini(flags);
}

static bool
try_loop(nir_function_impl *impl, nir_loop *loop, struct set *done)
{
   struct state s;
   struct util_dynarray flags;
   unsigned gain;
   struct flag *best = find_flag(impl, loop, &s, &flags, &gain);

   if (best) {
      _mesa_set_add(done, loop);
      _mesa_set_add(done, unswitch(impl, &s, best));
   }

   free_flags(&flags);
   return best != NULL;
}

static unsigned
list_gain(nir_function_impl *impl, struct exec_list *list)
{
   unsigned most = 0;

   foreach_list_typed(nir_cf_node, node, node, list) {
      unsigned gain = 0;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         gain = MAX2(list_gain(impl, &nif->then_list),
                     list_gain(impl, &nif->else_list));
      } else if (node->type == nir_cf_node_loop) {
         gain = PASSES *
                agx_nir_unswitch_gain(impl, nir_cf_node_as_loop(node));
      }

      most = MAX2(most, gain);
   }

   return most;
}

/* What agx_nir_unswitch_loops would take off a pass of the loop, by one flag of
 * it or of a loop in it */
unsigned
agx_nir_unswitch_gain(nir_function_impl *impl, nir_loop *loop)
{
   struct state s;
   struct util_dynarray flags;
   unsigned gain;

   find_flag(impl, loop, &s, &flags, &gain);
   free_flags(&flags);
   return MAX2(gain, list_gain(impl, &loop->body));
}

/* One loop made two, the outermost first; the list is not the same after */
static bool
visit_list(nir_function_impl *impl, struct exec_list *list, struct set *done)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         if (visit_list(impl, &nif->then_list, done) ||
             visit_list(impl, &nif->else_list, done))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);

         if (_mesa_set_search(done, loop))
            continue;

         if (try_loop(impl, loop, done) || visit_list(impl, &loop->body, done))
            return true;
      }
   }

   return false;
}

bool
agx_nir_unswitch_loops(nir_shader *shader)
{
   bool any = false;

   nir_foreach_function_impl(impl, shader) {
      struct set *done = _mesa_pointer_set_create(NULL);
      bool progress = false;

      while (visit_list(impl, &impl->body, done))
         progress = true;

      _mesa_set_destroy(done, NULL);
      any |= nir_progress(progress, impl, nir_metadata_none);
   }

   return any;
}
