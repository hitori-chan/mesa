/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"

/*
 * G15: a chain of dependent samples, each one's coordinates selected from the
 * last one's result, issues each sample before the last one's result is in.
 *
 * A parallax-occlusion search (Grim Dawn's G-buffer, DXVK 10b36f20 and three
 * like it: 32 steps unrolled) samples a height at uv, tests it against the
 * step's layer, and moves on to uv + d unless the test hit, where it takes a
 * point between the last two steps and stops. Each step's coordinates come
 * from a select on the last step's sample, so both Mesa's and Apple's code
 * wait for every sample before issuing the next: one sample in flight a lane,
 * the texture unit at 0.28 of its bound in those draws (macOS's counters).
 *
 * For a sample T2 whose sources depend on the previous sample T1's result R1
 * only through select conditions, T2 is cloned at T1's place with each such
 * select replaced by its arm that does not depend on R1 (the step that did
 * not hit), issued there, and checked at T2's place: if any lane's sources
 * differ from T2's own bit for bit, the whole subgroup samples again with
 * them, in a branch on a ballot. A quad's lanes then sample the same
 * coordinates as before in either case, so an implicit derivative, and every
 * result, is the program's own. The check costs a ballot and a branch a
 * sample; a miss costs the sample's latency again, at most once a lane on
 * such a search (the step after its hit).
 *
 * Only where the clone runs on exactly the lanes that run T2: in one control
 * flow list, no jump, termination or demotion between them. A texture,
 * sampler or 64-bit source that would need speculating is not taken.
 * AGX_MESA_DEBUG=nospecchain turns it off.
 */

#define SPEC_BUDGET 96
#define SCAN_BUDGET 4096

struct spec {
   nir_shader *shader;
   nir_def *r1;
   unsigned r1_index;
   nir_block *cursor_block;
   /* Instructions of cursor_block indexed below this are before the cursor */
   unsigned cursor_index;
   nir_builder b;
   struct hash_table *dep;
   struct hash_table *spec;
   struct hash_table *avail;
   struct util_dynarray added;
   unsigned budget;
};

static bool is_dep(struct spec *s, nir_def *def);

struct dep_walk {
   bool d;
   struct spec *s;
};

static bool
dep_src_cb(nir_src *src, void *data)
{
   struct dep_walk *w = data;
   w->d = is_dep(w->s, src->ssa);
   return !w->d;
}

/* Whether def depends on R1 (this step's result, not an earlier one's) */
static bool
is_dep(struct spec *s, nir_def *def)
{
   if (def == s->r1)
      return true;

   nir_instr *instr = nir_def_instr(def);
   if (instr->index <= s->r1_index)
      return false;

   struct hash_entry *e = _mesa_hash_table_search(s->dep, def);
   if (e)
      return (uintptr_t)e->data == 2;

   /* A cycle (a loop's phi) reads as independent until resolved */
   _mesa_hash_table_insert(s->dep, def, (void *)(uintptr_t)1);

   struct dep_walk w = {false, s};
   nir_foreach_src(instr, dep_src_cb, &w);

   _mesa_hash_table_insert(s->dep, def, (void *)(uintptr_t)(w.d ? 2 : 1));
   return w.d;
}

static bool
before_cursor(struct spec *s, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->block == s->cursor_block)
      return instr->index < s->cursor_index;

   return nir_block_dominates(instr->block, s->cursor_block);
}

static void
insert(struct spec *s, nir_instr *instr)
{
   nir_builder_instr_insert(&s->b, instr);
   util_dynarray_append(&s->added, instr);
}

static nir_def *make_avail(struct spec *s, nir_def *def);

static bool
avail_src_cb(nir_src *src, void *data)
{
   return make_avail(data, src->ssa) != NULL;
}

/* A clone's source, before the clone is inserted */
static bool
rewrite_avail_cb(nir_src *src, void *data)
{
   *src = nir_src_for_ssa(make_avail(data, src->ssa));
   return true;
}

static bool
clonable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr));
   default:
      return false;
   }
}

/* def, or a copy of its computation at the cursor: an independent value
 * defined between the cursor and T2 */
static nir_def *
make_avail(struct spec *s, nir_def *def)
{
   if (before_cursor(s, def))
      return def;

   struct hash_entry *e = _mesa_hash_table_search(s->avail, def);
   if (e)
      return e->data;

   nir_instr *instr = nir_def_instr(def);
   if (s->budget == 0 || !clonable(instr))
      return NULL;

   s->budget--;

   if (!nir_foreach_src(instr, avail_src_cb, s))
      return NULL;

   nir_instr *clone = nir_instr_clone(s->shader, instr);
   nir_foreach_src(clone, rewrite_avail_cb, s);
   insert(s, clone);

   nir_def *res = nir_instr_def(clone);
   _mesa_hash_table_insert(s->avail, def, res);
   return res;
}

/* def's value had the step not hit: each select on R1 takes its arm that does
 * not depend on R1 */
static nir_def *
make_spec(struct spec *s, nir_def *def)
{
   if (!is_dep(s, def))
      return make_avail(s, def);

   if (def == s->r1)
      return NULL;

   struct hash_entry *e = _mesa_hash_table_search(s->spec, def);
   if (e)
      return e->data;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu || s->budget == 0)
      return NULL;

   s->budget--;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *res;

   if (alu->op == nir_op_bcsel && is_dep(s, alu->src[0].src.ssa)) {
      bool d1 = is_dep(s, alu->src[1].src.ssa);
      bool d2 = is_dep(s, alu->src[2].src.ssa);

      /* Both arms or neither on R1: no step to assume */
      if (d1 == d2)
         return NULL;

      nir_alu_src arm = alu->src[d1 ? 2 : 1];
      nir_def *a = make_avail(s, arm.src.ssa);
      if (!a)
         return NULL;

      arm.src = nir_src_for_ssa(a);
      res = nir_mov_alu(&s->b, arm, alu->def.num_components);

      /* The arm itself when it needs no swizzle */
      if (res != a)
         util_dynarray_append(&s->added, nir_def_instr(res));
   } else {
      nir_def *srcs[NIR_MAX_VEC_COMPONENTS];
      unsigned n = nir_op_infos[alu->op].num_inputs;
      assert(n <= ARRAY_SIZE(srcs));

      for (unsigned i = 0; i < n; ++i) {
         srcs[i] = make_spec(s, alu->src[i].src.ssa);
         if (!srcs[i])
            return NULL;
      }

      nir_alu_instr *clone =
         nir_instr_as_alu(nir_instr_clone(s->shader, &alu->instr));
      for (unsigned i = 0; i < n; ++i)
         clone->src[i].src = nir_src_for_ssa(srcs[i]);

      insert(s, &clone->instr);
      res = &clone->def;
   }

   _mesa_hash_table_insert(s->spec, def, res);
   return res;
}

static bool
is_sample(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
      return true;
   default:
      return false;
   }
}

static bool
is_descriptor(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
   case nir_tex_src_texture_offset:
   case nir_tex_src_sampler_offset:
   case nir_tex_src_texture_handle:
   case nir_tex_src_sampler_handle:
   case nir_tex_src_texture_heap_offset:
   case nir_tex_src_sampler_heap_offset:
   case nir_tex_src_sampler_deref_intrinsic:
   case nir_tex_src_texture_deref_intrinsic:
      return true;
   default:
      return false;
   }
}

static bool
push_src_cb(nir_src *src, void *data)
{
   util_dynarray_append((struct util_dynarray *)data, src->ssa);
   return true;
}

/* The latest earlier sample's result T2's sources read, through anything but
 * another sample */
static nir_def *
find_r1(nir_tex_instr *t2, struct set *results)
{
   struct set *seen = _mesa_pointer_set_create(NULL);
   struct util_dynarray stack;
   util_dynarray_init(&stack, NULL);
   nir_def *best = NULL;
   unsigned budget = SCAN_BUDGET;

   for (unsigned i = 0; i < t2->num_srcs; ++i)
      util_dynarray_append(&stack, t2->src[i].src.ssa);

   while (util_dynarray_num_elements(&stack, nir_def *)) {
      /* Too far to tell which result is the latest */
      if (budget-- == 0) {
         best = NULL;
         break;
      }

      nir_def *def = util_dynarray_pop(&stack, nir_def *);
      bool found;

      _mesa_set_search_and_add(seen, def, &found);
      if (found)
         continue;

      nir_instr *instr = nir_def_instr(def);

      if (_mesa_set_search(results, def)) {
         if (!best || instr->index > nir_def_instr(best)->index)
            best = def;
         continue;
      }

      if (instr->type == nir_instr_type_tex)
         continue;

      nir_foreach_src(instr, push_src_cb, &stack);
   }

   util_dynarray_fini(&stack);
   _mesa_set_destroy(seen, NULL);
   return best;
}

/* Whether an instruction between the clone and T2 may change which lanes run
 * T2 or reach it at all */
static bool
changes_lanes(nir_instr *instr)
{
   if (instr->type == nir_instr_type_jump || instr->type == nir_instr_type_call)
      return true;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_sample_mask_agx:
      return true;
   default:
      return false;
   }
}

/* The cursor and T2 in one control flow list, and nothing between them
 * changes the lanes */
static bool
clean_region(nir_cf_node *start, nir_block *from, unsigned from_index,
             nir_tex_instr *t2)
{
   nir_cf_node *end = &t2->instr.block->cf_node;
   nir_cf_node *n = start;

   while (n && n != end)
      n = nir_cf_node_next(n);

   if (!n)
      return false;

   for (nir_block *block = from;; block = nir_block_cf_tree_next(block)) {
      nir_foreach_instr(instr, block) {
         if (instr == &t2->instr)
            return true;

         if ((block != from || instr->index >= from_index) &&
             changes_lanes(instr))
            return false;
      }

      if (block == t2->instr.block)
         return false;
   }
}

static void
undo(struct spec *s)
{
   while (util_dynarray_num_elements(&s->added, nir_instr *))
      nir_instr_remove(util_dynarray_pop(&s->added, nir_instr *));
}

static bool
speculate(nir_shader *shader, nir_tex_instr *t2, struct set *results,
          struct hash_table *redo_ifs)
{
   nir_def *r1 = find_r1(t2, results);
   if (!r1)
      return false;

   /* Before T1, or before the branch that samples it again */
   struct hash_entry *he = _mesa_hash_table_search(redo_ifs, r1);
   nir_cursor cursor;
   nir_cf_node *start;
   nir_block *block;
   unsigned index;

   if (he) {
      nir_if *nif = he->data;
      start = &nif->cf_node;
      block = nir_cf_node_as_block(nir_cf_node_prev(start));
      cursor = nir_after_block(block);
      index = UINT_MAX;
   } else {
      nir_instr *t1 = nir_def_instr(r1);
      start = &t1->block->cf_node;
      block = t1->block;
      cursor = nir_before_instr(t1);
      index = t1->index;
   }

   if (!clean_region(start, block, he ? UINT_MAX : index, t2))
      return false;

   struct spec s = {
      .shader = shader,
      .r1 = r1,
      .r1_index = nir_def_instr(r1)->index,
      .cursor_block = block,
      .cursor_index = index,
      .b = nir_builder_at(cursor),
      .dep = _mesa_pointer_hash_table_create(NULL),
      .spec = _mesa_pointer_hash_table_create(NULL),
      .avail = _mesa_pointer_hash_table_create(NULL),
      .budget = SPEC_BUDGET,
   };
   util_dynarray_init(&s.added, NULL);

   nir_def *srcs[16];
   bool dep[16] = {false}, any_dep = false, ok = t2->num_srcs <= 16;

   for (unsigned i = 0; ok && i < t2->num_srcs; ++i) {
      nir_def *def = t2->src[i].src.ssa;
      dep[i] = is_dep(&s, def);
      any_dep |= dep[i];

      if (dep[i] && (is_descriptor(t2->src[i].src_type) || def->bit_size > 32))
         ok = false;
      else
         ok = (srcs[i] = dep[i] ? make_spec(&s, def) : make_avail(&s, def)) !=
              NULL;
   }

   if (!ok || !any_dep) {
      undo(&s);
   } else {
      /* The clone, issued at T1's place */
      nir_tex_instr *t2s =
         nir_instr_as_tex(nir_instr_clone(shader, &t2->instr));
      for (unsigned i = 0; i < t2->num_srcs; ++i)
         t2s->src[i].src = nir_src_for_ssa(srcs[i]);

      nir_builder_instr_insert(&s.b, &t2s->instr);

      /* T2's check: its own sources against the clone's, bit for bit */
      nir_builder b = nir_builder_at(nir_before_instr(&t2->instr));
      nir_def *miss = nir_imm_false(&b);

      for (unsigned i = 0; i < t2->num_srcs; ++i) {
         if (!dep[i])
            continue;

         nir_def *def = t2->src[i].src.ssa;
         for (unsigned c = 0; c < def->num_components; ++c) {
            nir_def *x = nir_channel(&b, def, c);
            nir_def *y = nir_channel(&b, srcs[i], c);

            if (x->bit_size == 1) {
               x = nir_b2i32(&b, x);
               y = nir_b2i32(&b, y);
            }

            miss = nir_ior(&b, miss, nir_ine(&b, x, y));
         }
      }

      /* Every lane of the subgroup samples again, so that each quad's
       * derivatives are the program's own */
      nir_def *again = nir_ine_imm(&b, nir_ballot(&b, 1, 32, miss), 0);
      nir_if *nif = nir_push_if(&b, again);
      nif->control = nir_selection_control_dont_flatten;
      {
         nir_instr_remove(&t2->instr);
         nir_builder_instr_insert(&b, &t2->instr);
      }
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, &t2->def, &t2s->def);

      nir_foreach_use_including_if_safe(use, &t2->def) {
         if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(phi))
            nir_src_rewrite(use, phi);
      }

      _mesa_set_add(results, phi);
      _mesa_hash_table_insert(redo_ifs, phi, nif);
   }

   util_dynarray_fini(&s.added);
   _mesa_hash_table_destroy(s.dep, NULL);
   _mesa_hash_table_destroy(s.spec, NULL);
   _mesa_hash_table_destroy(s.avail, NULL);
   return ok && any_dep;
}

bool
agx_nir_speculate_tex_chains(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      struct set *results = _mesa_pointer_set_create(NULL);
      struct hash_table *redo_ifs = _mesa_pointer_hash_table_create(NULL);
      struct util_dynarray texs;
      util_dynarray_init(&texs, NULL);
      bool any = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex ||
                !is_sample(nir_instr_as_tex(instr)))
               continue;

            util_dynarray_append(&texs, nir_instr_as_tex(instr));
            _mesa_set_add(results, &nir_instr_as_tex(instr)->def);
         }
      }

      util_dynarray_foreach(&texs, nir_tex_instr *, t) {
         nir_metadata_require(
            impl, nir_metadata_dominance | nir_metadata_instr_index);

         if (speculate(shader, *t, results, redo_ifs)) {
            nir_progress(true, impl, nir_metadata_none);
            any = true;
         }
      }

      if (!any)
         nir_no_progress(impl);

      progress |= any;
      util_dynarray_fini(&texs);
      _mesa_hash_table_destroy(redo_ifs, NULL);
      _mesa_set_destroy(results, NULL);
   }

   return progress;
}
