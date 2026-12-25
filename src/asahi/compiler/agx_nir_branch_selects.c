/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * Selects on what the whole draw knows compute both sides in every invocation
 * and drop one:
 *
 *    x = flag ? f(p) : p; y = flag ? g(p) : q;
 *
 * Where one side is long, it goes behind a branch that a subgroup takes whole:
 *
 *    if (flag) { x = f(p); y = g(p); } else { x = p; y = q; }
 *
 * An if of the shader's own whose sides are this long stays one
 * (nir_opt_peephole_select's limit); DXC flattens such ifs, and writes a
 * select for each value. Cyberpunk 2077's shaders ask so for two eyes side by
 * side.
 *
 * All the selects on one flag in a block go in one if at their first reader,
 * with every value that only one of its sides reads, textures and constant loads
 * too; a select whose operands come after that reader, or that stands far from
 * it, is left for the next.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"

/* A side of less than this runs as a select's, in ALU instructions. The if's own
 * are five, which the longer side pays for nothing.
 */
#define MIN_SIDE 12

/* The most components of textures a program's ifs may have in flight above them
 * that they do not need
 */
#define MAX_LIFTED 16

/* How many instructions after the first reader a select may stand to go in the
 * same if: one from further away holds its registers in between
 */
#define MAX_SPAN 32

/* What a texture and a load count as */
#define TEX_COST  8
#define LOAD_COST 4

struct group {
   nir_block *block;
   nir_def *flag;

   /* The selects, the values each side alone reads, and the textures that move
    * above with what they read
    */
   struct set *selects, *side[2], *above;

   /* The values that only a bounds check's side reads */
   struct set *checked;

   /* The first reader of a select but the group itself */
   nir_instr *reader;

   /* The instructions that a read of a side must stand between */
   unsigned after, before;

   /* The instructions the texture at hand takes above, and the components of
    * those moved so far
    */
   struct util_dynarray lifted;
   unsigned components;
};

/* A texture, or a load of memory that nothing writes meanwhile. An if whose
 * condition a subgroup shares keeps its quads whole, so a texture may also take
 * its derivatives inside one.
 */
static bool
is_read(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return true;

   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic ==
             nir_intrinsic_load_constant_agx;
}

/* Whether a select drops this read only where it is out of bounds: the side
 * that has the read is the one that runs, and an if would take nothing off
 */
static bool
is_checked_read(const struct group *g, nir_instr *instr)
{
   if (!is_read(instr))
      return false;

   bool tex = instr->type == nir_instr_type_tex;
   if (tex &&
       !(nir_instr_as_tex(instr)->backend_flags & AGX_TEXTURE_FLAG_CHECKED))
      return false;

   nir_foreach_use(use, nir_instr_def(instr)) {
      nir_instr *user = nir_src_use_instr(use);
      if (!_mesa_set_search(g->selects, user))
         return false;

      /* The other value a load's check picks is a constant */
      nir_alu_instr *sel = nir_instr_as_alu(user);
      if (!tex && !nir_src_is_const(sel->src[1].src) &&
          !nir_src_is_const(sel->src[2].src))
         return false;
   }

   return true;
}

static unsigned
instr_cost(const nir_instr *instr)
{
   if (is_read(instr))
      return instr->type == nir_instr_type_tex ? TEX_COST : LOAD_COST;

   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);

   /* Source modifiers and what only names registers */
   if (alu->op == nir_op_fneg || alu->op == nir_op_fabs ||
       alu->op == nir_op_mov || nir_op_is_vec(alu->op))
      return 0;

   return alu->def.num_components;
}

static bool
is_select(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu((nir_instr *)instr);
   nir_def *flag = alu->src[0].src.ssa;

   return alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
          flag->num_components == 1 && !nir_def_is_const(flag);
}

/* The side of the group's if that alone reads through this use, or -1 */
static int
side_of_use(const struct group *g, const nir_src *use)
{
   if (nir_src_is_if(use))
      return -1;

   nir_instr *user = nir_src_use_instr((nir_src *)use);

   for (unsigned s = 0; s < 2; ++s) {
      if (_mesa_set_search(g->side[s], user))
         return s;
   }

   if (_mesa_set_search(g->selects, user)) {
      nir_alu_instr *sel = nir_instr_as_alu(user);

      for (unsigned s = 0; s < 2; ++s) {
         if (use == &sel->src[1 + s].src)
            return s;
      }
   }

   return -1;
}

static int
side_of_def(const struct group *g, nir_def *def)
{
   int side = -1;

   nir_foreach_use_including_if(use, def) {
      int s = side_of_use(g, use);

      if (s < 0 || (side >= 0 && s != side))
         return -1;
      side = s;
   }

   return side;
}

static bool
only_checked_reads(const struct group *g, nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use) ||
          !_mesa_set_search(g->checked, nir_src_use_instr(use)))
         return false;
   }

   return true;
}

/* Instructions run last to first, so a value's readers are placed before it */
static void
find_sides(struct group *g)
{
   _mesa_set_clear(g->checked, NULL);
   _mesa_set_clear(g->side[0], NULL);
   _mesa_set_clear(g->side[1], NULL);

   nir_foreach_instr_reverse(instr, g->block) {
      if (_mesa_set_search(g->selects, instr) ||
          !(instr->type == nir_instr_type_alu ||
            (is_read(instr) && instr->index > g->after &&
             instr->index < g->before)))
         continue;

      int s = side_of_def(g, nir_instr_def(instr));
      if (s < 0)
         continue;

      _mesa_set_add(g->side[s], instr);
      if (is_checked_read(g, instr) ||
          only_checked_reads(g, nir_instr_def(instr)))
         _mesa_set_add(g->checked, instr);
   }
}

static bool
in_group(const struct group *g, nir_instr *instr)
{
   return _mesa_set_search(g->selects, instr) ||
          _mesa_set_search(g->side[0], instr) ||
          _mesa_set_search(g->side[1], instr);
}

static void
find_reader(struct group *g)
{
   g->reader = NULL;

   set_foreach(g->selects, entry) {
      nir_def *def = nir_instr_def((nir_instr *)entry->key);

      nir_foreach_use(use, def) {
         nir_instr *user = nir_src_use_instr(use);

         if (user->block == g->block && user->type != nir_instr_type_phi &&
             !in_group(g, user) &&
             (!g->reader || user->index < g->reader->index))
            g->reader = user;
      }
   }
}

/* A store, a barrier, an output */
static bool
has_effect(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return instr->type == nir_instr_type_jump;

   nir_intrinsic_op op =
      nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic;

   return !(nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE);
}

/* A read moves to the if: down from before it, up from after its reader. Not
 * one with a store or a barrier in between.
 */
static void
find_group_sides(struct group *g)
{
   g->after = 0;
   g->before = UINT_MAX;

   while (true) {
      unsigned after = g->after, before = g->before;

      find_sides(g);
      find_reader(g);

      nir_foreach_instr(instr, g->block) {
         if (!has_effect(instr))
            continue;

         if (g->reader && instr->index >= g->reader->index) {
            before = MIN2(before, instr->index);
            break;
         }

         after = MAX2(after, instr->index);
      }

      if (after == g->after && before == g->before)
         break;

      g->after = after;
      g->before = before;
   }
}

/* Whether the instruction stands before the group's if */
static bool
is_before(const struct group *g, const nir_instr *instr)
{
   return instr->block != g->block || !g->reader ||
          instr->index < g->reader->index;
}

static bool
is_ready(nir_src *src, void *data)
{
   struct group *g = data;
   nir_instr *instr = nir_def_instr(src->ssa);

   return in_group(g, instr) || is_before(g, instr);
}

/* Whether the if may stand before the selects' first reader */
static bool
fits(struct group *g)
{
   if (!is_before(g, nir_def_instr(g->flag)))
      return false;

   nir_foreach_instr(instr, g->block) {
      if (in_group(g, instr) && !nir_foreach_src(instr, is_ready, g))
         return false;
   }

   return true;
}

static bool lift(struct group *g, nir_instr *instr);

static bool
lift_src(nir_src *src, void *data)
{
   return lift(data, nir_def_instr(src->ssa));
}

/* Whether the instruction is before the if, or can be with what it reads */
static bool
lift(struct group *g, nir_instr *instr)
{
   /* The if gives it */
   if (in_group(g, instr))
      return false;

   if (is_before(g, instr) || _mesa_set_search(g->above, instr))
      return true;

   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_tex:
      break;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (!nir_intrinsic_can_reorder(intr) || has_effect(instr))
         return false;
      break;
   }

   default:
      return false;
   }

   if (!nir_foreach_src(instr, lift_src, g))
      return false;

   _mesa_set_add(g->above, instr);
   util_dynarray_append(&g->lifted, instr);
   return true;
}

/* A texture after the if that does not need it issues with those before, so
 * that the if's own run while it is in flight: the scheduler orders a block's
 * instructions, not those of two.
 */
static void
lift_textures(struct group *g)
{
   _mesa_set_clear(g->above, NULL);

   if (!g->reader)
      return;

   for (nir_instr *instr = g->reader; instr; instr = nir_instr_next(instr)) {
      if (has_effect(instr))
         break;

      if (instr->type != nir_instr_type_tex || in_group(g, instr))
         continue;

      unsigned n = nir_instr_as_tex(instr)->def.num_components;
      if (g->components + n > MAX_LIFTED)
         break;

      util_dynarray_init(&g->lifted, NULL);

      if (lift(g, instr)) {
         g->components += n;
      } else {
         util_dynarray_foreach(&g->lifted, nir_instr *, it)
            _mesa_set_remove_key(g->above, *it);
      }

      util_dynarray_fini(&g->lifted);
   }
}

static unsigned
side_cost(const struct group *g, unsigned side)
{
   unsigned cost = 0;

   set_foreach(g->side[side], entry) {
      if (!_mesa_set_search(g->checked, entry->key))
         cost += instr_cost(entry->key);
   }

   return cost;
}

/* The group of the flag's selects from this one on: a select whose operands
 * hang on the readers of those before it is left for the next
 */
static bool
find_group(struct group *g, nir_instr *first)
{
   g->block = first->block;
   g->flag = nir_instr_as_alu(first)->src[0].src.ssa;
   _mesa_set_clear(g->selects, NULL);

   nir_foreach_instr(instr, first->block) {
      if (instr->index >= first->index && is_select(instr) &&
          nir_instr_as_alu(instr)->src[0].src.ssa == g->flag)
         _mesa_set_add(g->selects, instr);
   }

   while (g->selects->entries) {
      find_group_sides(g);

      if (MAX2(side_cost(g, 0), side_cost(g, 1)) < MIN_SIDE)
         return false;

      nir_instr *last = NULL;
      set_foreach(g->selects, entry) {
         nir_instr *instr = (nir_instr *)entry->key;
         if (!last || instr->index > last->index)
            last = instr;
      }

      if (fits(g) &&
          (!g->reader || last->index < g->reader->index + MAX_SPAN))
         return true;

      /* Without its last select */
      _mesa_set_remove_key(g->selects, last);
   }

   return false;
}

/* The value a side has where the select stood */
static nir_def *
resolve(const struct group *g, nir_def *def, unsigned side, unsigned *comp)
{
   while (_mesa_set_search(g->selects, nir_def_instr(def))) {
      nir_alu_src *src = &nir_def_as_alu(def)->src[1 + side];

      def = src->src.ssa;
      *comp = src->swizzle[0];
   }

   return def;
}

struct side_state {
   nir_builder *b;
   struct group *g;
   unsigned side;
};

static bool
rewrite_read_src(nir_src *src, void *data)
{
   struct side_state *s = data;
   unsigned comp = 0;
   nir_def *known = resolve(s->g, src->ssa, s->side, &comp);

   if (known != src->ssa)
      nir_src_rewrite(src, nir_channel(s->b, known, comp));

   return true;
}

static void
fill_side(nir_builder *b, struct group *g, unsigned side,
          struct util_dynarray *order, struct util_dynarray *values)
{
   util_dynarray_foreach(order, nir_instr *, it) {
      nir_instr *instr = *it;
      if (!_mesa_set_search(g->side[side], instr))
         continue;

      if (instr->type != nir_instr_type_alu) {
         struct side_state state = {b, g, side};
         nir_foreach_src(instr, rewrite_read_src, &state);
         nir_instr_move(b->cursor, instr);
         b->cursor = nir_after_instr(instr);
         continue;
      }

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         unsigned comp = 0;
         nir_def *def = alu->src[i].src.ssa;
         nir_def *known = resolve(g, def, side, &comp);

         if (known != def) {
            nir_src_rewrite(&alu->src[i].src, known);
            memset(alu->src[i].swizzle, comp, sizeof(alu->src[i].swizzle));
         }
      }

      nir_instr_move(b->cursor, instr);
      b->cursor = nir_after_instr(instr);
   }

   util_dynarray_foreach(order, nir_instr *, it) {
      if (!_mesa_set_search(g->selects, *it))
         continue;

      unsigned comp = 0;
      nir_def *def = resolve(g, nir_instr_def(*it), side, &comp);
      util_dynarray_append(values, nir_channel(b, def, comp));
   }
}

static void
branch(nir_function_impl *impl, struct group *g)
{
   nir_builder b = nir_builder_create(impl);
   struct util_dynarray order, values[2];

   util_dynarray_init(&order, NULL);
   util_dynarray_init(&values[0], NULL);
   util_dynarray_init(&values[1], NULL);

   nir_foreach_instr(instr, g->block)
      util_dynarray_append(&order, instr);

   b.cursor = nir_after_block_before_jump(g->block);

   if (g->reader) {
      util_dynarray_foreach(&order, nir_instr *, it) {
         if (_mesa_set_search(g->above, *it))
            nir_instr_move(nir_before_instr(g->reader), *it);
      }

      b.cursor = nir_before_instr(g->reader);
   }

   nir_if *nif = nir_push_if(&b, g->flag);
   fill_side(&b, g, 0, &order, &values[0]);
   nir_push_else(&b, nif);
   fill_side(&b, g, 1, &order, &values[1]);
   nir_pop_if(&b, nif);

   unsigned n = 0;
   util_dynarray_foreach(&order, nir_instr *, it) {
      if (!_mesa_set_search(g->selects, *it))
         continue;

      nir_def *phi = nir_if_phi(
         &b, *util_dynarray_element(&values[0], nir_def *, n),
         *util_dynarray_element(&values[1], nir_def *, n));

      nir_def_rewrite_uses(nir_instr_def(*it), phi);
      ++n;
   }

   /* The last first: one may read another */
   util_dynarray_foreach_reverse(&order, nir_instr *, it) {
      if (_mesa_set_search(g->selects, *it))
         nir_instr_remove(*it);
   }

   /* What the shader hands to its epilog leaves from its last block, which the
    * if has just cut in two
    */
   nir_block *above = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *below = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   nir_foreach_instr_reverse_safe(instr, above) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_export_agx)
         nir_instr_move(nir_after_phis(below), instr);
   }

   util_dynarray_fini(&order);
   util_dynarray_fini(&values[0]);
   util_dynarray_fini(&values[1]);
}

static bool
visit_impl(nir_function_impl *impl, struct group *g)
{
   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_divergence);
   nir_index_instrs(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (!is_select(instr) ||
             nir_src_is_divergent(&nir_instr_as_alu(instr)->src[0].src))
            continue;

         if (find_group(g, instr)) {
            lift_textures(g);
            branch(impl, g);
            return true;
         }
      }
   }

   return false;
}

bool
agx_nir_branch_selects(nir_shader *shader)
{
   bool any = false;

   struct group g = {
      .selects = _mesa_pointer_set_create(NULL),
      .side = {_mesa_pointer_set_create(NULL), _mesa_pointer_set_create(NULL)},
      .above = _mesa_pointer_set_create(NULL),
      .checked = _mesa_pointer_set_create(NULL),
   };

   nir_foreach_function_impl(impl, shader) {
      bool progress = false;

      /* The constant program runs once */
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      g.components = 0;

      while (visit_impl(impl, &g)) {
         progress = true;
         nir_progress(true, impl, nir_metadata_none);
      }

      any |= nir_progress(progress, impl, nir_metadata_none);
   }

   _mesa_set_destroy(g.selects, NULL);
   _mesa_set_destroy(g.side[0], NULL);
   _mesa_set_destroy(g.side[1], NULL);
   _mesa_set_destroy(g.above, NULL);
   _mesa_set_destroy(g.checked, NULL);
   return any;
}
