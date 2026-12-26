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
