/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * AGX_G15_LAT=raylive: a SIMD group that waits for its rays keeps the registers
 * of every value it reads afterwards, and a core has fewer groups and rays at
 * once for it (a client's rays took 20 to 40 % longer with 112 halves held than
 * with 16, of the same rays and the same cap).
 *
 *    a = f(place, uniform);  use(a);
 *    intersect_ray();
 *    use(a);
 *
 * What a value is made of may cost no register at all: constants, uniforms, the
 * invocation's place. Such a value is made again where it is read past the ray:
 *
 *    a = f(place, uniform);  use(a);
 *    intersect_ray();
 *    a' = f(place, uniform);  use(a');
 *
 * A value is remade from others that are held over every ray it crosses itself
 * and live as long behind them, so none is held for it. The bits are the same:
 * only arithmetic, whose inputs are the same, and what never changes in an
 * invocation, and none that the backend would then round otherwise
 * (remake.alone). No memory, no record of the ray, nothing that asks which
 * lanes run. The copy stands where its reader runs, or before a loop that has
 * no ray, and the value it copies dominates that place, as does all that it
 * reads: every lane that runs there has them.
 *
 * It must run after the last pass that merges equal values (nir_opt_cse).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "util/sparse_bitset.h"
#include "agx_nir.h"

/* The instructions that remake one value, constants and uniforms aside: beside a
 * ray's thousands of cycles nothing, in code something */
#define MAX_REMADE 12

struct ray {
   nir_instr *instr;

   /* The values read after it, by index */
   BITSET_WORD *live;
   unsigned held;
};

/* A copy, or none yet, by the value and the block it stands in */
struct copy {
   nir_def *def;

   /* The rays before it in program order */
   unsigned epoch;
};

struct remake {
   nir_function_impl *impl;
   nir_builder b;
   void *memctx;
   struct util_dynarray rays;
   unsigned words;

   /* The rays before each block, in program order */
   unsigned *epoch;

   /* The values remade, and for each the rays it crosses (a bit a ray) */
   BITSET_WORD *cut;
   BITSET_WORD **crosses;
   nir_def **defs;

   /* Values that round otherwise read by one reader than by more
    * (agx_folds_when_alone): those that have one, whose copies each need one,
    * so that who makes the reader again makes them again; and those that have
    * more, which are not made again, so that they and no copy have them */
   BITSET_WORD *alone, *together;

   /* For each value that crosses a ray, the blocks it enters from one */
   BITSET_WORD **past;
   struct util_dynarray work;

   /* struct copy, by block and value */
   struct hash_table_u64 *copies;

   /* The values there were, and for each copy, in the order of their indices
    * behind those, what it is one of */
   unsigned nr_defs;
   struct util_dynarray origins;
};

static bool
is_ray(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_op op = nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic;
   return op == nir_intrinsic_intersect_ray_agx ||
          op == nir_intrinsic_continue_ray_agx;
}

/* Costs neither a register nor an instruction, or one move at most */
static bool
is_free(const nir_instr *instr)
{
   return instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          (instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic ==
              nir_intrinsic_load_preamble);
}

static bool
can_remake(const nir_instr *instr)
{
   if (is_free(instr))
      return true;

   if (instr->type == nir_instr_type_alu)
      return true;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   /* The invocation's place */
   switch (nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_subgroup_invocation:
      return true;
   default:
      return false;
   }
}

static unsigned
halves(const nir_def *def)
{
   return def->num_components * DIV_ROUND_UP(def->bit_size, 16);
}

/* Whether def is held over every ray of the set */
static bool
held_over(struct remake *r, const nir_def *def, const BITSET_WORD *rays)
{
   unsigned i;
   BITSET_FOREACH_SET(i, rays, util_dynarray_num_elements(&r->rays, struct ray)) {
      if (!BITSET_TEST(util_dynarray_element(&r->rays, struct ray, i)->live,
                       def->index))
         return false;
   }

   return true;
}

/* The blocks that a value enters from a ray that it crosses */
static BITSET_WORD *
find_past(struct remake *r, unsigned v)
{
   unsigned nr = util_dynarray_num_elements(&r->rays, struct ray), i;
   BITSET_WORD *past =
      rzalloc_array(r->memctx, BITSET_WORD, BITSET_WORDS(r->impl->num_blocks));

   BITSET_FOREACH_SET(i, r->crosses[v], nr) {
      nir_block *from =
         util_dynarray_element(&r->rays, struct ray, i)->instr->block;
      util_dynarray_append(&r->work, from);
   }

   while (util_dynarray_num_elements(&r->work, nir_block *)) {
      nir_block *block = util_dynarray_pop(&r->work, nir_block *);

      for (unsigned s = 0; s < ARRAY_SIZE(block->successors); ++s) {
         nir_block *succ = block->successors[s];

         if (!succ || !u_sparse_bitset_test(&succ->live_in, v) ||
             BITSET_TEST(past, succ->index))
            continue;

         BITSET_SET(past, succ->index);
         util_dynarray_append(&r->work, succ);
      }
   }

   return past;
}

/* Whether def lives as long as another value past the rays that this one
 * crosses */
static bool
lives_past(struct remake *r, const nir_def *def, unsigned of)
{
   nir_foreach_block(block, r->impl) {
      if (BITSET_TEST(r->past[of], block->index) &&
          !u_sparse_bitset_test(&block->live_in, def->index))
         return false;
   }

   return true;
}

/* A source that the copies of a value read as it is: one held over the same
 * rays, and that lives past them as long without the copies, which would else
 * hold it beside each other */
static bool
is_leaf(struct remake *r, const nir_def *def, unsigned of)
{
   return !is_free(nir_def_instr((nir_def *)def)) &&
          !BITSET_TEST(r->cut, def->index) &&
          !BITSET_TEST(r->alone, def->index) &&
          held_over(r, def, r->crosses[of]) && lives_past(r, def, of);
}

struct chain {
   struct remake *r;
   unsigned of;
   nir_def *made[MAX_REMADE];
   unsigned nr;
};

static bool add_to_chain(struct chain *c, nir_def *def);

static bool
add_src_to_chain(nir_src *src, void *data)
{
   struct chain *c = data;

   return is_leaf(c->r, src->ssa, c->of) || add_to_chain(c, src->ssa);
}

static bool
add_to_chain(struct chain *c, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (!can_remake(instr))
      return false;

   if (is_free(instr))
      return true;

   for (unsigned i = 0; i < c->nr; ++i) {
      if (c->made[i] == def)
         return true;
   }

   if (c->nr == ARRAY_SIZE(c->made) || BITSET_TEST(c->r->together, def->index))
      return false;

   c->made[c->nr++] = def;
   return nir_foreach_src(instr, add_src_to_chain, c);
}

static uint64_t
copy_key(const nir_block *block, const nir_def *def)
{
   return ((uint64_t)block->index << 32) | def->index;
}

static nir_loop *
loop_of(nir_block *block)
{
   nir_cf_node *node = block->cf_node.parent;
   while (node && node->type != nir_cf_node_loop)
      node = node->parent;

   return node ? nir_cf_node_as_loop(node) : NULL;
}

static unsigned
rays_in(struct remake *r, nir_loop *loop)
{
   return r->epoch[nir_loop_last_block(loop)->index + 1] -
          r->epoch[nir_loop_first_block(loop)->index];
}

/* def made again before the cursor in this block, epoch rays in: a copy from
 * before in the block, or in one that dominates it with no ray between, serves
 */
static nir_def *
remake(struct remake *r, nir_block *block, nir_cursor at, unsigned epoch,
       nir_def *def, unsigned of)
{
   nir_loop *loop = loop_of(block);

   /* The sets are of the values there were */
   assert(def->index < r->nr_defs);

   for (nir_block *d = block; d && r->epoch[d->index + 1] >= epoch;
        d = d->imm_dom) {
      struct copy *c = _mesa_hash_table_u64_search(r->copies, copy_key(d, def));

      if (c && c->epoch == epoch && loop_of(d) == loop)
         return c->def;
   }

   nir_instr *instr = nir_def_instr(def);
   nir_def *srcs[NIR_ALU_MAX_INPUTS];
   unsigned nr = 0;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nr = nir_op_infos[alu->op].num_inputs;

      for (unsigned s = 0; s < nr; ++s) {
         nir_def *src = alu->src[s].src.ssa;

         /* The instruction may have read a copy itself by now, one from before
          * a ray that this one stands behind */
         if (src->index >= r->nr_defs) {
            src = *util_dynarray_element(&r->origins, nir_def *,
                                         src->index - r->nr_defs);
         }

         srcs[s] = is_leaf(r, src, of)
                      ? src
                      : remake(r, block, at, epoch, src, of);
      }
   }

   nir_instr *clone = nir_instr_clone(r->b.shader, instr);
   for (unsigned s = 0; s < nr; ++s)
      nir_instr_as_alu(clone)->src[s].src = nir_src_for_ssa(srcs[s]);

   r->b.cursor = at;
   nir_builder_instr_insert(&r->b, clone);

   struct copy *c = ralloc(r->memctx, struct copy);
   c->def = nir_instr_def(clone);
   assert(c->def->index ==
          r->nr_defs + util_dynarray_num_elements(&r->origins, nir_def *));
   util_dynarray_append(&r->origins, def);
   c->epoch = epoch;
   _mesa_hash_table_u64_insert(r->copies, copy_key(block, def), c);
   return c->def;
}

/* The reader's place: the end of the block before the outermost loop round it
 * that has no ray and does not make the value, else before the reader. */
static nir_def *
remake_for(struct remake *r, nir_block *block, nir_cursor at, unsigned epoch,
           nir_def *def)
{
   nir_loop *loop;

   while ((loop = loop_of(block)) && !rays_in(r, loop)) {
      block = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
      at = nir_after_block_before_jump(block);
      epoch = r->epoch[block->index + 1];
   }

   return remake(r, block, at, epoch, def, def->index);
}

struct reader {
   struct remake *r;

   /* The rays before the reader in its block */
   BITSET_WORD *crossed;
   unsigned nr_rays;

   nir_block *block;
   nir_cursor at;
   unsigned epoch;
};

static bool
rewrite_src(nir_src *src, void *data)
{
   struct reader *rd = data;
   struct remake *r = rd->r;
   nir_def *def = src->ssa;

   if (!BITSET_TEST(r->cut, def->index))
      return true;

   bool past = BITSET_TEST(r->past[def->index], rd->block->index);
   for (unsigned w = 0; w < BITSET_WORDS(rd->nr_rays); ++w)
      past |= (rd->crossed[w] & r->crosses[def->index][w]) != 0;

   if (past)
      nir_src_rewrite(src, remake_for(r, rd->block, rd->at, rd->epoch, def));

   return true;
}

static void
rewrite(struct remake *r)
{
   struct util_dynarray instrs;
   util_dynarray_init(&instrs, r->memctx);

   struct reader rd = {
      .r = r,
      .nr_rays = util_dynarray_num_elements(&r->rays, struct ray),
   };
   rd.crossed = ralloc_array(r->memctx, BITSET_WORD, BITSET_WORDS(rd.nr_rays));

   nir_foreach_block(block, r->impl) {
      rd.block = block;
      rd.epoch = r->epoch[block->index];
      memset(rd.crossed, 0, BITSET_BYTES(rd.nr_rays));

      /* The copies go in between, and read what they should. A phi's source is
       * read at the end of the block it comes from. */
      util_dynarray_clear(&instrs);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            util_dynarray_append(&instrs, instr);
      }

      util_dynarray_foreach(&instrs, nir_instr *, instr) {
         rd.at = nir_before_instr(*instr);
         nir_foreach_src(*instr, rewrite_src, &rd);

         if (is_ray(*instr)) {
            BITSET_SET(rd.crossed, rd.epoch);
            ++rd.epoch;
         }
      }

      rd.at = nir_after_block_before_jump(block);

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         rewrite_src(&nif->condition, &rd);

      for (unsigned s = 0; s < ARRAY_SIZE(block->successors); ++s) {
         if (!block->successors[s])
            continue;

         nir_foreach_phi(phi, block->successors[s])
            rewrite_src(&nir_phi_get_src_from_block(phi, block)->src, &rd);
      }
   }
}

static bool
set_src_live(nir_src *src, void *live)
{
   if (!nir_src_is_undef(*src))
      BITSET_SET((BITSET_WORD *)live, src->ssa->index);
   return true;
}

static bool
set_def_dead(nir_def *def, void *live)
{
   BITSET_CLEAR((BITSET_WORD *)live, def->index);
   return true;
}

/* The values read after a ray, from the block's end back to it */
static void
find_live(struct remake *r, struct ray *ray)
{
   nir_block *block = ray->instr->block;

   ray->live = rzalloc_array(r->memctx, BITSET_WORD, r->words);
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i)
      BITSET_SET(ray->live, i);

   nir_if *nif = nir_block_get_following_if(block);
   if (nif)
      set_src_live(&nif->condition, ray->live);

   nir_foreach_instr_reverse(instr, block) {
      if (instr == ray->instr)
         break;

      nir_foreach_def(instr, set_def_dead, ray->live);
      nir_foreach_src(instr, set_src_live, ray->live);
   }
}

static bool
note_def(nir_def *def, void *data)
{
   struct remake *r = data;

   r->defs[def->index] = def;
   if (agx_folds_when_alone(def)) {
      BITSET_SET(list_is_singular(&def->uses) ? r->alone : r->together,
                 def->index);
   }
   return true;
}

/* What a ray's wait holds. A constant or uniform is read in place, as a rule. */
static unsigned
count(struct remake *r, const struct ray *ray, bool left)
{
   unsigned sum = 0, v;

   BITSET_FOREACH_SET(v, ray->live, r->impl->ssa_alloc) {
      if (!is_free(nir_def_instr(r->defs[v])) &&
          !(left && BITSET_TEST(r->cut, v)))
         sum += halves(r->defs[v]);
   }

   return sum;
}

static bool
remake_impl(nir_function_impl *impl, unsigned least, unsigned *held,
            unsigned *left)
{
   struct remake r = {.impl = impl, .b = nir_builder_create(impl)};
   unsigned nr = 0;

   r.memctx = ralloc_context(NULL);
   util_dynarray_init(&r.rays, r.memctx);
   nir_metadata_require(impl, nir_metadata_block_index);
   r.epoch = rzalloc_array(r.memctx, unsigned, impl->num_blocks + 2);

   nir_foreach_block(block, impl) {
      r.epoch[block->index] = nr;
      nir_foreach_instr(instr, block) {
         if (is_ray(instr)) {
            struct ray ray = {.instr = instr};
            util_dynarray_append(&r.rays, ray);
            ++nr;
         }
      }
      r.epoch[block->index + 1] = nr;
   }

   if (!nr) {
      ralloc_free(r.memctx);
      return nir_no_progress(impl);
   }

   /* The indices in program order, so that what a value is made of is decided
    * before it is */
   nir_index_ssa_defs(impl);
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_live_defs);
   r.words = BITSET_WORDS(impl->ssa_alloc);
   r.defs = rzalloc_array(r.memctx, nir_def *, impl->ssa_alloc);
   r.cut = rzalloc_array(r.memctx, BITSET_WORD, r.words);
   r.alone = rzalloc_array(r.memctx, BITSET_WORD, r.words);
   r.together = rzalloc_array(r.memctx, BITSET_WORD, r.words);
   r.crosses = rzalloc_array(r.memctx, BITSET_WORD *, impl->ssa_alloc);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         nir_foreach_def(instr, note_def, &r);
   }

   unsigned most = 0;
   BITSET_WORD *any = rzalloc_array(r.memctx, BITSET_WORD, r.words);
   util_dynarray_foreach(&r.rays, struct ray, ray) {
      unsigned i = ray - (struct ray *)util_dynarray_begin(&r.rays), v;

      find_live(&r, ray);
      most = MAX2(most, count(&r, ray, false));

      BITSET_FOREACH_SET(v, ray->live, impl->ssa_alloc) {
         if (!BITSET_TEST(any, v)) {
            BITSET_SET(any, v);
            r.crosses[v] =
               rzalloc_array(r.memctx, BITSET_WORD, BITSET_WORDS(nr));
         }
         BITSET_SET(r.crosses[v], i);
      }
   }

   unsigned v;
   bool progress = false;
   if (most >= least) {
      r.past = rzalloc_array(r.memctx, BITSET_WORD *, impl->ssa_alloc);
      util_dynarray_init(&r.work, r.memctx);

      BITSET_FOREACH_SET(v, any, impl->ssa_alloc) {
         r.past[v] = find_past(&r, v);
         struct chain c = {.r = &r, .of = v};

         if (add_to_chain(&c, r.defs[v])) {
            /* A constant alone frees nothing */
            BITSET_SET(r.cut, v);
            progress |= !is_free(nir_def_instr(r.defs[v]));
         }
      }
   }

   if (progress) {
      util_dynarray_foreach(&r.rays, struct ray, ray) {
         unsigned was = count(&r, ray, false), is = count(&r, ray, true);

         if (was - is > *held - *left) {
            *held = was;
            *left = is;
         }
      }

      r.copies = _mesa_hash_table_u64_create(r.memctx);
      r.nr_defs = impl->ssa_alloc;
      util_dynarray_init(&r.origins, r.memctx);
      rewrite(&r);
   }

   ralloc_free(r.memctx);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* A shader that holds fewer than least half registers over each of its rays is
 * left alone. held and left: what the wait for the ray that gains most held,
 * beside constants and uniforms, and what is left of it, for the driver to
 * tell; as they were where nothing changes. */
bool
agx_nir_remake_past_rays(nir_shader *s, unsigned least, unsigned *held,
                         unsigned *left)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s)
      progress |= remake_impl(impl, least, held, left);

   return progress;
}
