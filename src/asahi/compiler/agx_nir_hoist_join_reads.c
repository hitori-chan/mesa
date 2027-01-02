/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A filter's taps, unrolled, wait for one read after another: each reads what
 * weighs it, waits, and reads its colour behind an if on the weight.
 *
 *    n = normal(1); z = depth(1); if (w(n, z) > 0) { c += colour(1); }
 *    n = normal(2); z = depth(2); if (w(n, z) > 0) { c += colour(2); }
 *
 * The second tap's normal and depth are read whether the first if is taken or
 * not, at coordinates that it does not make, so they may be read before it:
 *
 *    n = normal(1); z = depth(1); n' = normal(2); z' = depth(2);
 *    if (w(n, z) > 0) { c += colour(1); }
 *    ...
 *
 * They are then on their way while the shader waits for the first tap's colour.
 * No path reads more than it did. Only the reads right behind an if move, and
 * over that if alone: one tap ahead. (All of them at the top of the shader hold
 * every tap's registers: a kernel of nine taps went from 832 threads to 512,
 * and gained a third of what one tap ahead gave.)
 *
 * The driver drops the result where the program spills more for it
 * (agx_compile_shader_nir).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/* What may move over one if: the reads' results in 16-bit registers (a normal
 * and a depth are 6 to 12), and the instructions that make their coordinates
 */
#define MAX_HALVES 16
#define MAX_CHAIN  12

/* nir_instr::pass_flags of the join's instructions */
enum {
   /* Reads something the if or a read of the join made, or may not move */
   BOUND = 0,
   /* Could stand before the if */
   LOOSE,
   /* Moves: a coordinate's instruction, or the read itself, whose readers stay */
   MOVES,
   MOVES_READ,
};

/* A texture read, or an image load but for two kinds that keep their place: a
 * volatile one, and an atomic one, which may not see a texel older than an
 * atomic load before it saw (Vulkan's scoped modification order coherence). One
 * that is only coherent may move: a store that no barrier orders with it is a
 * data race, and no read crosses a barrier.
 */
static bool
is_read(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return true;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic((nir_instr *)instr);

   return (intr->intrinsic == nir_intrinsic_image_load ||
           intr->intrinsic == nir_intrinsic_bindless_image_load) &&
          !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_ATOMIC));
}

/* An instruction that a read may cross: it writes nothing, orders nothing and
 * ends no invocation
 */
static bool
may_cross(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
   case nir_instr_type_tex:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_op op =
         nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic;
      return nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE;
   }
   default:
      return false;
   }
}

/* A quad's lanes are the same before the if and behind it, as nothing that ends
 * an invocation is crossed
 */
static bool
is_derivative(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      return true;
   default:
      return false;
   }
}

/* What may stand in a read's coordinates and move with it: no load, whose wait
 * would then stand before the if
 */
static bool
is_chain(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_texture_handle_agx:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_image_base_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         return is_derivative(instr);
      }
   default:
      return false;
   }
}

static bool
waits_for_read(nir_src *src, void *data)
{
   return !is_read(nir_def_instr(src->ssa));
}

/* Whether reads may cross these nodes, and whether they wait for a read: one of
 * their own, or one made before them that they use first
 */
static bool
crosses(struct exec_list *list, bool *waits)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         if (!crosses(&nif->then_list, waits) ||
             !crosses(&nif->else_list, waits))
            return false;
      } else if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (!may_cross(instr))
               return false;

            *waits |= is_read(instr) ||
                      (instr->type != nir_instr_type_phi &&
                       !nir_foreach_src(instr, waits_for_read, NULL));
         }
      } else {
         return false;
      }
   }

   return true;
}

static bool
src_is_loose(nir_src *src, void *join)
{
   nir_instr *instr = nir_def_instr(src->ssa);

   /* What another block made was there before the if: the join is dominated by
    * it, and no side of the if dominates the join
    */
   return instr->block != join || instr->pass_flags == LOOSE ||
          instr->pass_flags == MOVES;
}

static bool
count_chain(nir_src *src, void *data)
{
   unsigned *n = data;
   nir_instr *instr = nir_def_instr(src->ssa);

   /* A value in another block, or one that moves already (marked below) */
   if (instr->pass_flags != LOOSE)
      return true;

   /* Constants and handles are no instructions */
   *n += instr->type == nir_instr_type_alu || is_derivative(instr);
   if (*n > MAX_CHAIN)
      return false;

   return nir_foreach_src(instr, count_chain, data);
}

static bool
mark_chain(nir_src *src, void *data)
{
   nir_instr *instr = nir_def_instr(src->ssa);

   if (instr->pass_flags == LOOSE) {
      instr->pass_flags = MOVES;
      nir_foreach_src(instr, mark_chain, data);
   }

   return true;
}

static unsigned
halves(const nir_def *def)
{
   return util_bitcount(nir_def_components_read(def)) *
          DIV_ROUND_UP(def->bit_size, 16);
}

static bool
hoist_over(nir_if *nif)
{
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *join = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   bool waits = false;
   if (!crosses(&nif->then_list, &waits) || !crosses(&nif->else_list, &waits) ||
       !waits)
      return false;

   unsigned size = 0, chain = 0;
   nir_foreach_instr(instr, join)
      instr->pass_flags = BOUND;

   nir_foreach_instr(instr, join) {
      if (!may_cross(instr))
         break;

      bool loose = instr->type != nir_instr_type_phi &&
                   nir_foreach_src(instr, src_is_loose, join);

      if (is_read(instr)) {
         /* What follows a read that waits for a moved one is a step further */
         if (!loose && size)
            break;

         unsigned add = halves(nir_instr_def(instr)), n = chain;
         if (!loose || !add || size + add > MAX_HALVES ||
             !nir_foreach_src(instr, count_chain, &n))
            continue;

         nir_foreach_src(instr, mark_chain, NULL);
         instr->pass_flags = MOVES_READ;
         size += add;
         chain = n;
      } else if (loose && is_chain(instr)) {
         instr->pass_flags = LOOSE;
      }
   }

   if (size) {
      nir_foreach_instr_safe(instr, join) {
         if (instr->pass_flags >= MOVES)
            nir_instr_move(nir_after_block(before), instr);
      }
   }

   /* The flags say something of this join alone */
   nir_foreach_instr(instr, before)
      instr->pass_flags = BOUND;
   nir_foreach_instr(instr, join)
      instr->pass_flags = BOUND;

   return size;
}

/* In the program's order, so that a read crosses one if */
static bool
hoist_list(struct exec_list *list)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         progress |= hoist_over(nif);
         progress |= hoist_list(&nif->then_list);
         progress |= hoist_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         progress |= hoist_list(&nir_cf_node_as_loop(node)->body);
      }
   }

   return progress;
}

bool
agx_nir_hoist_join_reads(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            instr->pass_flags = BOUND;
      }

      progress |=
         nir_progress(hoist_list(&impl->body), impl, nir_metadata_control_flow);
   }

   return progress;
}

/*
 * agx_nir_hoist_tested_reads (AGX_G15_CF=tested), for taps that ask whether
 * they are in the picture and do no more:
 *
 *    if (x >= left && x < right) { c += w * colour(x); n += w; }
 *
 * The if is there for the picture's edge. Nearly every lane takes it and waits
 * in it for its colour, and the next tap's read issues behind that wait. Where
 * every condition of an if compares a coordinate of a read in it with what the
 * subgroup agrees on, and another such if stands beside it, the read goes before
 * the if, with what makes its coordinates:
 *
 *    t = colour(x); if (x >= left && x < right) { c += w * t; n += w; }
 *
 * What is left is mostly short enough to be selects (nir_opt_peephole_select,
 * which comes next), so that the taps stand in one block and their reads are
 * under way together. A longer one keeps its if, which the next tap's read may
 * then cross (above). The lanes past the edge read a texel that they drop, so
 * the read must be one that may run where it is not asked for (can_speculate,
 * ACCESS_CAN_SPECULATE), and take no derivative: the quad is whole before the
 * if and may not be in it.
 */

#define MAX_COORDS 8

struct place {
   nir_scalar at[MAX_COORDS];
   unsigned nr;
};

/* What a number was before it became an integer or another size */
static nir_scalar
unconverted(nir_scalar s)
{
   while (true) {
      s = nir_scalar_chase_movs(s);
      if (!nir_scalar_is_alu(s))
         return s;

      switch (nir_scalar_alu_op(s)) {
      case nir_op_f2i16:
      case nir_op_f2i32:
      case nir_op_f2u16:
      case nir_op_f2u32:
      case nir_op_i2i16:
      case nir_op_i2i32:
      case nir_op_u2u16:
      case nir_op_u2u32:
      case nir_op_unpack_32_2x16_split_x:
         s = nir_scalar_chase_alu_src(s, 0);
         break;
      default:
         return s;
      }
   }
}

static void
find_place(nir_instr *instr, struct place *place)
{
   nir_def *coord = NULL;

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);

      /* Packed with the layer once agx_nir_lower_texture has run */
      coord = nir_get_tex_src(tex, nir_tex_src_backend1);
      if (!coord)
         coord = nir_get_tex_src(tex, nir_tex_src_coord);
   } else {
      coord = nir_instr_as_intrinsic(instr)->src[1].ssa;
   }

   place->nr = 0;
   for (unsigned c = 0; coord && c < MIN2(coord->num_components, MAX_COORDS);
        ++c) {
      nir_scalar s = unconverted(nir_get_scalar(coord, c));

      if (!nir_scalar_is_const(s))
         place->at[place->nr++] = s;
   }
}

/* Whether s, or its contrary, holds only where a range does that the subgroup
 * agrees on, for each of the conditions in it
 */
static bool
tests_place(nir_scalar s, const struct place *place, bool contrary)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_inot:
      return tests_place(nir_scalar_chase_alu_src(s, 0), place, !contrary);

   case nir_op_iand:
   case nir_op_ior:
      return (op == nir_op_ior) == contrary &&
             tests_place(nir_scalar_chase_alu_src(s, 0), place, contrary) &&
             tests_place(nir_scalar_chase_alu_src(s, 1), place, contrary);

   case nir_op_bcsel: {
      /* a && b as agx_optimize_loop_nir leaves it */
      nir_scalar other = nir_scalar_chase_alu_src(s, 2);

      return !contrary && nir_scalar_is_const(other) &&
             !nir_scalar_as_bool(other) &&
             tests_place(nir_scalar_chase_alu_src(s, 0), place, false) &&
             tests_place(nir_scalar_chase_alu_src(s, 1), place, false);
   }

   case nir_op_flt:
   case nir_op_fge:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar x = unconverted(nir_scalar_chase_alu_src(s, i));

         if (nir_scalar_chase_alu_src(s, !i).def->divergent)
            continue;

         for (unsigned c = 0; c < place->nr; ++c) {
            if (nir_scalar_equal(x, place->at[c]))
               return true;
         }
      }
      return false;

   default:
      return false;
   }
}

/* What may stand in such a read's sources and run in every lane: no derivative,
 * and of the loads those that the subgroup shares, which are the preamble's (a
 * texture's levels, its size)
 */
static bool
is_common_chain(nir_instr *instr)
{
   if (is_derivative(instr))
      return false;
   if (is_chain(instr))
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];

   return info->has_dest && nir_intrinsic_has_access(intr) &&
          (info->flags & NIR_INTRINSIC_CAN_ELIMINATE) &&
          nir_instr_can_speculate(instr) && !intr->def.divergent;
}

/* Of a texture that every lane names alike: a lane past the edge then reads
 * what the others read, at a place that is not there, which the API lets any
 * fetch do and the lowering has made safe beside the read (its level, its
 * layer). A name of the lane's own may be as far out as its coordinate.
 */
static bool
may_run_unasked(nir_instr *instr)
{
   if (instr->type != nir_instr_type_tex) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      return (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) &&
             !nir_src_is_divergent(&intr->src[0]);
   }

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   static const nir_tex_src_type names[] = {
      nir_tex_src_texture_handle,
      nir_tex_src_texture_offset,
      nir_tex_src_sampler_handle,
      nir_tex_src_sampler_offset,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      nir_def *name = nir_get_tex_src(tex, names[i]);

      if (name && name->divergent)
         return false;
   }

   return nir_instr_can_speculate(instr) &&
          !nir_tex_instr_has_implicit_derivative(tex);
}

/* Whether a side of an if is one block that does no more than weigh what it
 * read. An if around a store, or around the rest of the program, is there for
 * the lanes that do not take it: a dispatch rounded up to whole groups.
 */
static bool
only_weighs(nir_block *first, nir_block *last)
{
   if (first != last)
      return false;

   nir_foreach_instr(instr, first) {
      if (!may_cross(instr))
         return false;
   }

   return true;
}

/* The reads of an if that go before it; move: now, else they are counted */
static unsigned
hoist_tested(nir_if *nif, bool move)
{
   if (!only_weighs(nir_if_first_then_block(nif), nir_if_last_then_block(nif)) ||
       !only_weighs(nir_if_first_else_block(nif), nir_if_last_else_block(nif)))
      return 0;

   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *then = nir_if_first_then_block(nif);
   nir_scalar condition = nir_get_scalar(nif->condition.ssa, 0);
   unsigned size = 0, reads = 0;

   nir_foreach_instr(instr, then) {
      if (!nir_foreach_src(instr, src_is_loose, then))
         continue;

      if (is_read(instr)) {
         unsigned add = halves(nir_instr_def(instr));
         struct place place;

         if (!add || size + add > MAX_HALVES || !may_run_unasked(instr))
            continue;

         find_place(instr, &place);
         if (!tests_place(condition, &place, false))
            continue;

         nir_foreach_src(instr, mark_chain, NULL);
         instr->pass_flags = MOVES_READ;
         size += add;
         ++reads;
      } else if (is_common_chain(instr)) {
         instr->pass_flags = LOOSE;
      }
   }

   nir_foreach_instr_safe(instr, then) {
      bool moves = move && instr->pass_flags >= MOVES;

      instr->pass_flags = BOUND;
      if (moves)
         nir_instr_move(nir_after_block(before), instr);
   }

   return reads;
}

/* One such if alone has no other tap to run beside: its read would only hold
 * registers for longer
 */
static unsigned
hoist_tested_list(struct exec_list *list)
{
   unsigned reads = 0, taps = 0;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         reads += hoist_tested_list(&nif->then_list);
         reads += hoist_tested_list(&nif->else_list);
         taps += hoist_tested(nif, false) > 0;
      } else if (node->type == nir_cf_node_loop) {
         reads += hoist_tested_list(&nir_cf_node_as_loop(node)->body);
      }
   }

   if (taps < 2)
      return reads;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if)
         reads += hoist_tested(nir_cf_node_as_if(node), true);
   }

   return reads;
}

/* reads: NULL, or how many moved is added there */
bool
agx_nir_hoist_tested_reads(nir_shader *s, unsigned *reads)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_divergence);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            instr->pass_flags = BOUND;
      }

      unsigned n = hoist_tested_list(&impl->body);
      if (reads)
         *reads += n;

      progress |= nir_progress(n, impl, nir_metadata_control_flow);
   }

   return progress;
}
