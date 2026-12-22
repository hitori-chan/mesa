/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A variable set on one side of an if and read only under the same condition
 * later is, after SSA construction, a phi that also takes the variable's old
 * value from the other side; in a loop that old value comes round it, so the
 * variable lives through all of the loop, in every lane, for a read that never
 * happens:
 *
 *    loop {
 *       x = phi(undef, y)
 *       if (c) a = ...
 *       y = phi(a, x)
 *       ...
 *       if (c) use(y)
 *    }
 *
 * What nothing reads is not kept: the phi's source on an edge that no read of
 * the phi can follow becomes undefined, and the phis left without a reader go.
 *
 * A read knows the conditions of the ifs it is in, and an edge those of the
 * ifs its block is in. A read under c does not follow an edge under !c, if c
 * is the same computation of the condition: its definition strictly dominates
 * the phi's block, so it does not run again between the edge and the read (a
 * path from it to the read around the phi would reach the read without the
 * phi, which dominates it). A phi read by another phi is read at the end of the
 * other's predecessor, with the conditions of that block, and those of the
 * other's own reads whose definitions strictly dominate the other's block.
 * The analysis is optimistic: only what a read that is not a phi's reaches is
 * marked, so a web of phis that feed each other alone is dead.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* A condition's value, known in the blocks its if's side dominates */
struct fact {
   nir_def *cond;
   bool value;
};

/* Past this many facts a set keeps its first (a subset of what is known is
 * known), and past this many sets a phi is read under any condition */
#define MAX_FACTS 24
#define MAX_READS 16

struct facts {
   unsigned nr;
   struct fact f[MAX_FACTS];
};

struct phi_state {
   /* The condition sets the phi was read under so far */
   struct facts *reads[MAX_READS];
   unsigned nr_reads;
   bool any;

   /* A bit a source, in the order of the list: read by something */
   BITSET_WORD *followed;
};

struct read {
   nir_phi_instr *phi;
   struct facts *facts;
};

struct unread_ctx {
   void *mem;
   struct facts **block; /* by block index */
   struct phi_state **phi; /* by definition index */
   struct util_dynarray work;
};

static void
add_fact(struct facts *facts, nir_def *cond, bool value)
{
   if (cond->num_components != 1)
      return;

   for (unsigned i = 0; i < facts->nr; ++i) {
      if (facts->f[i].cond == cond && facts->f[i].value == value)
         return;
   }

   if (facts->nr == MAX_FACTS)
      return;

   facts->f[facts->nr++] = (struct fact){cond, value};

   if (!nir_def_is_alu(cond))
      return;

   nir_alu_instr *alu = nir_def_as_alu(cond);

   if (alu->op == nir_op_inot) {
      if (alu->src[0].src.ssa->num_components == 1)
         add_fact(facts, alu->src[0].src.ssa, !value);
   } else if ((alu->op == nir_op_iand && value) ||
              (alu->op == nir_op_ior && !value)) {
      for (unsigned i = 0; i < 2; ++i) {
         if (alu->src[i].src.ssa->num_components == 1)
            add_fact(facts, alu->src[i].src.ssa, value);
      }
   }
}

/* What holds in a block: what does in its immediate dominator and, where it
 * begins a side of the if that ends that, the if's condition */
static struct facts *
block_facts(struct unread_ctx *ctx, nir_block *block)
{
   nir_block *dom = block->imm_dom;
   struct facts *up = dom ? ctx->block[dom->index] : NULL;
   nir_if *nif = dom ? nir_block_get_following_if(dom) : NULL;
   bool then = nif && nir_if_first_then_block(nif) == block;
   bool other = nif && nir_if_first_else_block(nif) == block;

   if (up && !then && !other)
      return up;

   struct facts *facts = rzalloc(ctx->mem, struct facts);
   if (up)
      *facts = *up;
   if (then || other)
      add_fact(facts, nif->condition.ssa, then);

   return facts;
}

/* The condition is one computation at the phi and at what the phi reaches */
static bool
settled_before(const struct fact *fact, nir_block *block)
{
   nir_block *def = nir_def_block(fact->cond);
   return def != block && nir_block_dominates(def, block);
}

static bool
contradicts(const struct facts *read, const struct facts *edge,
            nir_block *block)
{
   for (unsigned i = 0; i < read->nr; ++i) {
      if (!settled_before(&read->f[i], block))
         continue;

      for (unsigned j = 0; j < edge->nr; ++j) {
         if (edge->f[j].cond == read->f[i].cond &&
             edge->f[j].value != read->f[i].value)
            return true;
      }
   }

   return false;
}

static bool
subset(const struct facts *a, const struct facts *b)
{
   for (unsigned i = 0; i < a->nr; ++i) {
      bool found = false;

      for (unsigned j = 0; j < b->nr && !found; ++j) {
         found = a->f[i].cond == b->f[j].cond &&
                 a->f[i].value == b->f[j].value;
      }

      if (!found)
         return false;
   }

   return true;
}

/* The phi is read where these facts hold */
static void
read_phi(struct unread_ctx *ctx, nir_phi_instr *phi, struct facts *facts)
{
   struct phi_state *s = ctx->phi[phi->def.index];

   if (s->any)
      return;

   /* Read before where less was known: that followed every edge this does */
   for (unsigned i = 0; i < s->nr_reads; ++i) {
      if (subset(s->reads[i], facts))
         return;
   }

   if (s->nr_reads == MAX_READS) {
      facts = rzalloc(ctx->mem, struct facts);
      s->any = true;
   } else {
      s->reads[s->nr_reads++] = facts;
   }

   struct read read = {phi, facts};
   util_dynarray_append(&ctx->work, read);
}

static void
follow_edges(struct unread_ctx *ctx, const struct read *read)
{
   nir_block *block = read->phi->instr.block;
   struct phi_state *s = ctx->phi[read->phi->def.index];
   unsigned i = 0;

   nir_foreach_phi_src(src, read->phi) {
      struct facts *edge = ctx->block[src->pred->index];
      unsigned bit = i++;

      if (contradicts(read->facts, edge, block))
         continue;

      BITSET_SET(s->followed, bit);

      if (!nir_def_is_phi(src->src.ssa))
         continue;

      /* The source is read at the end of the predecessor */
      struct facts *known = edge;

      for (unsigned j = 0; j < read->facts->nr; ++j) {
         const struct fact *fact = &read->facts->f[j];

         if (!settled_before(fact, block))
            continue;

         if (known == edge) {
            known = ralloc(ctx->mem, struct facts);
            *known = *edge;
         }

         add_fact(known, fact->cond, fact->value);
      }

      read_phi(ctx, nir_def_as_phi(src->src.ssa), known);
   }
}

static bool
unread_phis_impl(nir_function_impl *impl, bool mark)
{
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance);
   nir_index_ssa_defs(impl);

   struct unread_ctx ctx = {.mem = ralloc_context(NULL)};
   ctx.block = rzalloc_array(ctx.mem, struct facts *, impl->num_blocks);
   ctx.phi = rzalloc_array(ctx.mem, struct phi_state *, impl->ssa_alloc);
   util_dynarray_init(&ctx.work, ctx.mem);

   nir_foreach_block(block, impl) {
      ctx.block[block->index] = block_facts(&ctx, block);

      nir_foreach_phi(phi, block) {
         struct phi_state *s = rzalloc(ctx.mem, struct phi_state);
         s->followed = rzalloc_array(ctx.mem, BITSET_WORD,
                                     BITSET_WORDS(exec_list_length(&phi->srcs)));
         ctx.phi[phi->def.index] = s;
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         nir_foreach_use_including_if(use, &phi->def) {
            nir_block *at;

            if (nir_src_is_if(use)) {
               at = nir_cf_node_as_block(
                  nir_cf_node_prev(&nir_src_use_if(use)->cf_node));
            } else {
               nir_instr *instr = nir_src_use_instr(use);
               if (instr->type == nir_instr_type_phi)
                  continue;
               at = instr->block;
            }

            read_phi(&ctx, phi, ctx.block[at->index]);
         }
      }
   }

   while (util_dynarray_num_elements(&ctx.work, struct read)) {
      struct read read = util_dynarray_pop(&ctx.work, struct read);
      follow_edges(&ctx, &read);
   }

   bool progress = false;
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         struct phi_state *s = ctx.phi[phi->def.index];
         unsigned i = 0;

         nir_foreach_phi_src(src, phi) {
            unsigned bit = i++;

            if (BITSET_TEST(s->followed, bit) ||
                (!mark && nir_src_is_undef(src->src)))
               continue;

            nir_undef_instr *undef = nir_undef_instr_create(
               b.shader, phi->def.num_components, phi->def.bit_size);
            undef->instr.pass_flags = mark ? AGX_NIR_UNREAD : 0;
            nir_builder_instr_insert_at_top(&b, &undef->instr);

            nir_src_rewrite(&src->src, &undef->def);
            progress = true;
         }
      }
   }

   ralloc_free(ctx.mem);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_unread_phis(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir)
      progress |= unread_phis_impl(impl, false);

   return progress;
}

/* For the backend, last: the undefined sources of phis that nothing reads
 * past their edge carry AGX_NIR_UNREAD, and the backend writes no register for
 * them. Any other undefined value is zero, as before: a shader that reads a
 * variable it never set gets the same value each time. */
void
agx_nir_mark_unread_phis(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            instr->pass_flags = 0;
      }

      unread_phis_impl(impl, true);
   }
}
