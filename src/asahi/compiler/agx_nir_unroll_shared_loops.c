/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A loop over threadgroup memory of a constant number of passes past
 * nir_opt_loop_unroll's limit loads one element a pass and waits for it: one
 * thread that sums a group's results, or walks a histogram's bins, waits once
 * an element. Apple's compiler makes 16 passes one: its loads are then vectors
 * and wait together. So does this, for the plainest such loop:
 *
 *    loop {
 *       body, which only computes and reads
 *       if (done) break;
 *    }
 *
 * The body is repeated in place, in order, up to the exit's test, each copy on
 * the values the one before it left. Only the last copy's test is kept. That is
 * the same run of instructions when the loop's count is a multiple of the
 * copies: the test is false in every pass but the last, which is then the last
 * copy of its round.
 *
 * The loop that is left stays one, however short: unrolled whole, Cyberpunk
 * 2077's 64 words were all loaded before the first was used (143 registers
 * against 23, 704 threads against 1,024).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* The most passes made one, four vector loads of words */
#define MAX_COPIES 16

/* The most the copies cost together, in nir_loop_info::instr_cost */
#define MAX_COST 512

static bool
is_empty_block(struct exec_list *list)
{
   nir_block *block = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));

   return exec_list_is_singular(list) && exec_list_is_empty(&block->instr_list);
}

static bool
is_break_block(struct exec_list *list)
{
   nir_block *block = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));

   return exec_list_is_singular(list) &&
          exec_list_is_singular(&block->instr_list) &&
          nir_block_ends_in_break(block);
}

/* The if at the end of a loop of one block, which breaks and does nothing
 * else, or NULL
 */
static nir_if *
bottom_test(nir_loop *loop)
{
   nir_cf_node *next = nir_cf_node_next(&nir_loop_first_block(loop)->cf_node);
   if (!next || next->type != nir_cf_node_if)
      return NULL;

   nir_if *nif = nir_cf_node_as_if(next);
   nir_cf_node *tail = nir_cf_node_next(next);

   if (!nir_cf_node_is_last(tail) ||
       !exec_list_is_empty(&nir_cf_node_as_block(tail)->instr_list))
      return NULL;

   if ((is_break_block(&nif->then_list) && is_empty_block(&nif->else_list)) ||
       (is_break_block(&nif->else_list) && is_empty_block(&nif->then_list)))
      return nif;

   return NULL;
}

/* Whether the body reads threadgroup memory and has nothing with an effect or
 * an order to keep: no store, atomic, barrier, texture or call
 */
static bool
only_reads_shared(nir_block *body)
{
   bool reads = false;

   nir_foreach_instr(instr, body) {
      switch (instr->type) {
      case nir_instr_type_phi:
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;

      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

         if (intr->intrinsic == nir_intrinsic_load_shared)
            reads = true;
         else if (!nir_intrinsic_can_reorder(intr))
            return false;
         break;
      }

      default:
         return false;
      }
   }

   return reads;
}

/* How many passes to make one, 1 for none */
static unsigned
choose_copies(const nir_loop_info *info)
{
   /* The analysis counts the passes that do not leave */
   unsigned passes = info->max_trip_count + 1;

   for (unsigned copies = MAX_COPIES; copies >= 4; copies /= 2) {
      if (passes > copies && passes % copies == 0 &&
          copies * info->instr_cost <= MAX_COST)
         return copies;
   }

   return 1;
}

static nir_def *
remap(struct hash_table *map, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(map, def);
   return entry ? entry->data : def;
}

/* Whether next, the phi's value in the next pass, is the phi plus a constant */
static bool
is_counter(nir_phi_instr *phi, nir_def *next, uint64_t *step)
{
   nir_alu_instr *add = nir_def_as_alu_or_null(next);
   if (!add || add->op != nir_op_iadd || next->num_components != 1)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (add->src[s].src.ssa == &phi->def &&
          nir_src_is_const(add->src[1 - s].src)) {
         *step = nir_src_comp_as_uint(add->src[1 - s].src,
                                      add->src[1 - s].swizzle[0]);
         return phi->def.num_components == 1;
      }
   }

   return false;
}

static void
repeat_body(nir_function_impl *impl, nir_loop *loop, unsigned copies)
{
   nir_block *body = nir_loop_first_block(loop);
   nir_block *back = nir_loop_last_block(loop);
   nir_instr *last = nir_block_last_instr(body);
   nir_builder b = nir_builder_at(nir_after_block(body));

   /* What each of the body's values is in the newest copy */
   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   struct util_dynarray next;
   util_dynarray_init(&next, NULL);

   for (unsigned i = 1; i < copies; ++i) {
      /* The phis step together: each reads the copy before. A counter is added
       * to directly, so that the addresses made of it are one base and
       * constants for the vectorizer.
       */
      util_dynarray_clear(&next);
      nir_foreach_phi(phi, body) {
         nir_def *def = nir_phi_get_src_from_block(phi, back)->src.ssa;
         uint64_t step;

         if (is_counter(phi, def, &step))
            def = nir_iadd_imm(&b, &phi->def, step * i);
         else
            def = remap(map, def);

         util_dynarray_append(&next, def);
      }

      unsigned n = 0;
      nir_foreach_phi(phi, body) {
         _mesa_hash_table_insert(map, &phi->def,
                                 *util_dynarray_element(&next, nir_def *, n++));
      }

      nir_foreach_instr(instr, body) {
         if (instr->type != nir_instr_type_phi) {
            nir_builder_instr_insert(
               &b, nir_instr_clone_deep(impl->function->shader, instr, map));
         }

         if (instr == last)
            break;
      }
   }

   /* The exit's test, the phis' next values and the loop's results are the last
    * copy's; the reads left alone are the first copy's own. All are found
    * before any is rewritten: a phi's newest value may be another of the loop's
    * phis, whose own uses are not to be mixed with the first's.
    */
   struct util_dynarray uses;
   util_dynarray_init(&uses, NULL);

   nir_foreach_instr(instr, body) {
      nir_def *def = nir_instr_def(instr);

      if (def) {
         nir_foreach_use_including_if(src, def) {
            nir_instr *user =
               nir_src_is_if(src) ? NULL : nir_src_use_instr(src);

            if (!user || user->block != body ||
                user->type == nir_instr_type_phi)
               util_dynarray_append(&uses, src);
         }
      }

      if (instr == last)
         break;
   }

   util_dynarray_foreach(&uses, nir_src *, src)
      nir_src_rewrite(*src, remap(map, (*src)->ssa));

   util_dynarray_fini(&uses);
   util_dynarray_fini(&next);
   _mesa_hash_table_destroy(map, NULL);
}

bool
agx_nir_unroll_shared_loops(nir_shader *shader)
{
   bool any = false;

   if (shader->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_foreach_function_impl(impl, shader) {
      bool progress = false;

      nir_metadata_require(impl, nir_metadata_loop_analysis,
                           (nir_variable_mode)0, (int)false);

      nir_foreach_loop(loop, impl) {
         const nir_loop_info *info = loop->info;
         nir_if *nif = bottom_test(loop);

         if (!nif || loop->control == nir_loop_control_dont_unroll ||
             info->complex_loop || !info->exact_trip_count_known ||
             !info->limiting_terminator ||
             info->limiting_terminator->nif != nif ||
             !list_is_singular(&info->loop_terminator_list) ||
             !only_reads_shared(nir_loop_first_block(loop)))
            continue;

         unsigned copies = choose_copies(info);
         if (copies == 1)
            continue;

         repeat_body(impl, loop, copies);
         loop->control = nir_loop_control_dont_unroll;
         progress = true;
      }

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}
