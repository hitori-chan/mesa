/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/* Bottom-up local scheduler to reduce register pressure */

#include "util/bitset.h"
#include "util/dag.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "util/u_debug.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_opcodes.h"

struct sched_ctx {
   /* Dependency graph */
   struct dag *dag;

   /* Live set, dense: calculate_pressure_delta tests it for every source of
    * every candidate at every step */
   BITSET_WORD *live;
   unsigned alloc;

   /* AGX_G15_LAT=ldfree in this schedule */
   bool ldfree;

   /* AGX_G15_LAT=spaces (mem_space) */
   bool spaces;

   /* G15: issue the textures early (agx_pressure_schedule), while the live
    * registers (pressure, in 16-bit halves) stay within budget; the device
    * loads too with AGX_G15_LAT=load */
   bool early_tex, early_load;
   signed pressure, budget;

   /* AGX_G15_LAT=tg: threadgroup memory loads issued early as textures,
    * waited for at their first reader (agx3_wait_tile_loads), and free among
    * the loads with ldfree; early only within the shader's own occupancy
    * tier (tg_budget), as their latency is a texture's fraction: with the
    * textures' two tiers, a reduction's kernel went from 1,024 threads to
    * 640 (Cyberpunk 2077's 80ebb44f, 67 to 151 registers). The tier's
    * allocator margin is doubled: the loads' vectors take aligned registers
    * the model does not count (80ebb44f: a modelled peak of 65 halves took
    * 79, the early loads' 90 took 111, past the tier's 104) */
   bool early_tg;
   signed tg_budget;

   /* The pressure choose_instr keeps under: the budget, or with
    * AGX_G15_LAT=fit lower on a retry (agx_pressure_schedule) */
   signed target;

   /* The block's readers of each value, so that a value becoming live marks
    * the deltas that change: first_reader[value] indexes readers, -1 none */
   int32_t *first_reader;
   struct util_dynarray readers;

   /* schedule_preamble_block: the block's nodes in its order, or NULL */
   struct util_dynarray *nodes;

   /* AGX_G15_LAT=loopthru: the values the current block's innermost loop
    * carries through unread (loop_through), left out of its pressure, or
    * NULL */
   const BITSET_WORD *thru;

   /* AGX_G15_LAT=chains: of the reads that may issue early, the one behind the
    * most others in turn is chosen first (bottom-up: it issues last) */
   bool chains;
};

struct sched_node {
   struct dag_node dag;

   /* Instruction this node represents */
   agx_instr *instr;

   /* calculate_pressure_delta of the instruction, unless dirty: only a source
    * becoming live changes it once the node is a candidate, since its readers
    * are scheduled by then */
   int32_t delta;
   bool dirty;

   /* The longest chain of reads (is_texture) it waits for in the block */
   unsigned above;

   /* schedule_preamble_block: the node's place in the block, the nodes it
    * waits for and the longest path of reads from it to the block's end */
   unsigned index, deps, path, loads;
   uint32_t ready;
   bool done;
};

struct sched_reader {
   struct sched_node *node;
   int32_t next;
};

static bool is_texture(const struct sched_ctx *s, const agx_instr *I);

static void
add_dep(struct sched_node *a, struct sched_node *b)
{
   assert(a != b && "no self-dependencies");

   if (a && b)
      dag_add_edge(&a->dag, &b->dag, 0);
}

static void
serialize(struct sched_node *a, struct sched_node **b)
{
   add_dep(a, *b);
   *b = a;
}

/*
 * AGX_G15_LAT=spaces: the memory a plain read or write orders in, 0 for device
 * memory, images and textures and 1 for threadgroup memory, which none of them
 * can alias; NUM_SPACES for an access that orders in both: an atomic, a
 * barrier, a coherent access and the rest (block_image_store reads threadgroup
 * memory into an image, ld_tile and st_tile the tile memory that threadgroup
 * memory shares in a fragment shader). The other memory's stores no longer
 * hold a read back: Cyberpunk 2077's denoisers (1374 and 1629 of its RT
 * Ultra frame) fill a tile of threadgroup memory from two or three texture
 * loads a branch, and each load waited for the one before it, its result's
 * store between them. An acquire or release is a barrier or an atomic, so
 * message passing between the two keeps its order.
 */
#define NUM_SPACES 2

static unsigned
mem_space(const struct sched_ctx *s, const agx_instr *I)
{
   if (!s->spaces)
      return 0;

   switch (I->op) {
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
      return 1;
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_IMAGE_WRITE:
      return I->coherent ? NUM_SPACES : 0;
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
      return 0;
   default:
      return NUM_SPACES;
   }
}

/* last_write is all NULL on entry and on return */
static struct dag *
create_dag(agx_context *ctx, agx_block *block, void *memctx,
           struct sched_node **last_write, struct sched_ctx *s)
{
   struct dag *dag = dag_create(ctx);

   struct sched_node *coverage = NULL;
   struct sched_node *preload = NULL;

   /* Last memory load, to serialize stores against */
   struct sched_node *memory_load = NULL;

   /* Last memory store, to serialize loads and stores against, in each
    * memory (mem_space) */
   struct sched_node *memory_store[NUM_SPACES] = {NULL};

   /* AGX_G15_LAT=ldfree: the loads since that store, which the next one follows
    * while they keep no order among themselves */
   bool ldfree = s->ldfree;
   struct util_dynarray loads[NUM_SPACES];
   for (unsigned i = 0; i < NUM_SPACES; ++i)
      util_dynarray_init(&loads[i], memctx);

   agx_foreach_instr_in_block(block, I) {
      /* Don't touch control flow */
      if (instr_after_logical_end(I))
         break;

      struct sched_node *node = rzalloc(memctx, struct sched_node);
      node->instr = I;
      node->dirty = true;
      dag_init_node(dag, &node->dag);

      if (s->nodes) {
         node->index = util_dynarray_num_elements(s->nodes, struct sched_node *);
         util_dynarray_append(s->nodes, node);
      }

      /* Reads depend on writes, no other hazards in SSA */
      agx_foreach_ssa_src(I, src) {
         unsigned v = I->src[src].value;
         add_dep(node, last_write[v]);

         struct sched_reader r = {node, s->first_reader[v]};
         s->first_reader[v] = util_dynarray_num_elements(&s->readers,
                                                         struct sched_reader);
         util_dynarray_append(&s->readers, r);
      }

      agx_foreach_ssa_dest(I, d) {
         assert(I->dest[d].value < ctx->alloc);
         last_write[I->dest[d].value] = node;
      }

      /* Classify the instruction and add dependencies according to the class */
      enum agx_schedule_class dep = agx_opcodes_info[I->op].schedule_class;
      assert(dep != AGX_SCHEDULE_CLASS_INVALID && "invalid instruction seen");

      /* G15 samples after the pixel fence its fragment shaders wait on
       * (agx_compile.c): keep texture accesses below the barriers */
      if (ctx->key->dev.gpu_generation >= 15 &&
          (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD))
         dep = AGX_SCHEDULE_CLASS_LOAD;

      bool barrier = dep == AGX_SCHEDULE_CLASS_BARRIER;
      bool discards =
         I->op == AGX_OPCODE_SAMPLE_MASK || I->op == AGX_OPCODE_ZS_EMIT;

      if (dep == AGX_SCHEDULE_CLASS_STORE)
         add_dep(node, memory_load);
      else if (dep == AGX_SCHEDULE_CLASS_ATOMIC || barrier)
         serialize(node, &memory_load);

      /* The memories it orders in: its own, or both */
      unsigned space = mem_space(s, I);
      unsigned first = space < NUM_SPACES ? space : 0;
      unsigned end = space < NUM_SPACES ? space + 1 : NUM_SPACES;

      if (ldfree && dep == AGX_SCHEDULE_CLASS_LOAD && !I->coherent &&
          (I->op != AGX_OPCODE_LOCAL_LOAD || s->early_tg)) {
         for (unsigned i = first; i < end; ++i) {
            add_dep(node, memory_store[i]);
            util_dynarray_append(&loads[i], node);
         }
      } else if (dep == AGX_SCHEDULE_CLASS_LOAD ||
                 dep == AGX_SCHEDULE_CLASS_STORE ||
                 dep == AGX_SCHEDULE_CLASS_ATOMIC || barrier) {
         for (unsigned i = first; i < end; ++i) {
            util_dynarray_foreach(&loads[i], struct sched_node *, l)
               add_dep(node, *l);
            util_dynarray_clear(&loads[i]);
            serialize(node, &memory_store[i]);
         }
      }

      if (dep == AGX_SCHEDULE_CLASS_COVERAGE || barrier)
         serialize(node, &coverage);

      /* Make sure side effects happen before a discard */
      if (discards) {
         for (unsigned i = 0; i < NUM_SPACES; ++i) {
            add_dep(node, memory_store[i]);
            util_dynarray_foreach(&loads[i], struct sched_node *, l)
               add_dep(node, *l);
         }
      }

      if (dep == AGX_SCHEDULE_CLASS_PRELOAD)
         serialize(node, &preload);
      else
         add_dep(node, preload);

      util_dynarray_foreach(&node->dag.edges, struct dag_edge, e) {
         struct sched_node *c = container_of(e->child, struct sched_node, dag);
         node->above = MAX2(node->above, c->above + is_texture(s, c->instr));
      }
   }

   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;

      agx_foreach_ssa_dest(I, d)
         last_write[I->dest[d].value] = NULL;
   }

   return dag;
}

/*
 * Calculate the change in register pressure from scheduling a given
 * instruction. Equivalently, calculate the difference in the number of live
 * registers before and after the instruction, given the live set after the
 * instruction. This calculation follows immediately from the dataflow
 * definition of liveness:
 *
 *      live_in = (live_out - KILL) + GEN
 */
static signed
calculate_pressure_delta(agx_instr *I, const BITSET_WORD *live)
{
   signed delta = 0;

   /* Destinations must be unique */
   agx_foreach_ssa_dest(I, d) {
      if (BITSET_TEST(live, I->dest[d].value))
         delta -= agx_index_size_16(I->dest[d]);
   }

   agx_foreach_ssa_src(I, src) {
      /* Filter duplicates */
      bool dupe = false;

      for (unsigned i = 0; i < src; ++i) {
         if (agx_is_equiv(I->src[i], I->src[src])) {
            dupe = true;
            break;
         }
      }

      if (!dupe && !BITSET_TEST(live, I->src[src].value))
         delta += agx_index_size_16(I->src[src]);
   }

   return delta;
}

/* An instruction G15 issues early, its result waited for at its first reader:
 * a texture, or a tile load (agx3_wait_tile_loads). Only G15 asks. With
 * AGX_G15_LAT=load a device load too: it delivers in its scoreboard slot's
 * group as a texture does (a3_mem); with AGX_G15_LAT=tg a local load, waited
 * for as a tile load. The IR's other asynchronous instructions with a result
 * do not gain: G15's local loads (without tg) and device atomics wait for
 * theirs at once (a3_local_mem, a3_atomic), and the stack loads (fills) come
 * after scheduling. */
static bool
is_texture(const struct sched_ctx *s, const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD ||
          I->op == AGX_OPCODE_LD_TILE ||
          (s->early_load && I->op == AGX_OPCODE_DEVICE_LOAD) ||
          (s->early_tg && I->op == AGX_OPCODE_LOCAL_LOAD);
}

/*
 * Choose the next instruction, bottom-up. For now we use a simple greedy
 * heuristic: choose the instruction that has the best effect on liveness, while
 * hoisting sample_mask.
 */
static struct sched_node *
choose_instr(struct sched_ctx *s)
{
   int32_t min_delta = INT32_MAX, tex_delta = INT32_MAX;
   struct sched_node *best = NULL, *tex = NULL, *last = NULL;
   unsigned tex_above = 0;

   list_for_each_entry(struct sched_node, n, &s->dag->heads, dag.link) {
      /* Heuristic: hoist sample_mask/zs_emit. This allows depth/stencil tests
       * to run earlier, and potentially to discard the entire quad invocation
       * earlier, reducing how much redundant fragment shader we run.
       *
       * Since we schedule backwards, we make that happen by only choosing
       * sample_mask when all other instructions have been exhausted.
       *
       * G15's release of fence 1 after a test likewise, so that it follows
       * the test as Apple's does (movmsk, signal_pix 1) and a later fragment
       * on the pixel tests without waiting through this one's shading.
       */
      if (n->instr->op == AGX_OPCODE_SAMPLE_MASK ||
          n->instr->op == AGX_OPCODE_ZS_EMIT ||
          (n->instr->op == AGX_OPCODE_SIGNAL_PIX &&
           n->instr->writeout == 0x1)) {

         if (!last)
            last = n;

         continue;
      }

      /* Heuristic: sink wait_pix to increase parallelism. Since wait_pix does
       * not read or write registers, this has no effect on pressure.
       */
      if (n->instr->op == AGX_OPCODE_WAIT_PIX)
         return n;

      if (n->dirty) {
         n->delta = calculate_pressure_delta(n->instr, s->live);
         n->dirty = false;
      }

      int32_t delta = n->delta;

      /* G15 heuristic: hide a texture's latency by choosing it after the
       * instructions that do not need it, so that it issues before them, the
       * textures of a block together, and their readers wait late, as
       * Apple's B1 code samples back to back. Its result stays live meanwhile,
       * so only while the pressure allows.
       */
      bool early = s->early_tex && is_texture(s, n->instr) &&
                   s->pressure <= s->target;
      if (early && n->instr->op == AGX_OPCODE_LOCAL_LOAD)
         early = s->pressure <= MIN2(s->target, s->tg_budget);

      if (early) {
         unsigned above = s->chains ? n->above : 0;

         if (!tex || above > tex_above ||
             (above == tex_above && delta < tex_delta)) {
            tex = n;
            tex_delta = delta;
            tex_above = above;
         }

         continue;
      }

      if (delta < min_delta) {
         best = n;
         min_delta = delta;
      }
   }

   /* ...and not past the budget: a schedule over it is not kept */
   if (best && tex && s->pressure + min_delta > s->target)
      return tex;

   return best ? best : tex ? tex : last;
}

/* The live set at a block's end */
static void
live_init(BITSET_WORD *live, unsigned alloc, struct u_sparse_bitset *live_out)
{
   memset(live, 0, BITSET_BYTES(alloc));

   U_SPARSE_BITSET_FOREACH_SET(live_out, v)
      BITSET_SET(live, v);
}

/* The live set at a block's end without the values its loop carries through
 * unread (AGX_G15_LAT=loopthru): none is read or written in the block, so they
 * stay out of the live set and the pressure as the schedule walks it */
static void
live_init_block(const struct sched_ctx *s, BITSET_WORD *live, agx_block *block)
{
   live_init(live, s->alloc, &block->live_out);

   if (s->thru)
      __bitset_andnot(live, live, s->thru, BITSET_WORDS(s->alloc));
}

/* The live set before I from the one after it, as agx_liveness_ins_update */
static void
live_update(BITSET_WORD *live, agx_instr *I)
{
   agx_foreach_ssa_dest(I, d)
      BITSET_CLEAR(live, I->dest[d].value);

   agx_foreach_ssa_src(I, s)
      BITSET_SET(live, I->src[s].value);
}

/* The 16-bit halves live */
static signed
live_size(const BITSET_WORD *live, unsigned alloc, const uint8_t *size)
{
   signed n = 0;
   unsigned v;

   BITSET_FOREACH_SET(v, live, alloc)
      n += size[v];

   return n;
}

/* AGX_G15_LAT=plevel: the preamble's order, top down, as if each read took
 * PREAMBLE_LATENCY instructions. The main program cannot start before the
 * preamble ends, and whether other programs fill its waits is not known, so its
 * reads go out as soon as their addresses are there, what they need before the
 * rest, and the rest runs while they are under way; Apple's constant programs
 * read so (Cyberpunk 2077's: 7 waits a fragment program for 41 loads). The
 * registers are the only limit. */
#define PREAMBLE_LATENCY 300

/* The allocator does not spill here, and its vectors leave holes */
#define PREAMBLE_HALFREGS 152

static signed
preamble_delta(const struct sched_node *n, const uint32_t *readers,
               const BITSET_WORD *live_out, const uint8_t *size)
{
   const agx_instr *I = n->instr;
   signed delta = 0;

   agx_foreach_ssa_dest(I, d) {
      if (readers[I->dest[d].value] ||
          BITSET_TEST(live_out, I->dest[d].value))
         delta += size[I->dest[d].value];
   }

   agx_foreach_ssa_src(I, src) {
      unsigned v = I->src[src].value, uses = 0;
      bool dupe = false;

      agx_foreach_ssa_src(I, o) {
         if (I->src[o].value == v) {
            dupe |= o < src;
            ++uses;
         }
      }

      if (!dupe && readers[v] == uses && !BITSET_TEST(live_out, v))
         delta -= size[v];
   }

   return delta;
}

/* Returns the order's time, or UINT32_MAX where its peak pressure passes max
 * halves; else the order is applied if apply is set. An instruction is taken no
 * further than window from the first one left, so that a small window keeps the
 * block's own order's pressure. */
static uint32_t
schedule_preamble_block(agx_context *ctx, agx_block *block,
                        struct sched_ctx *s, const uint8_t *size, signed max,
                        unsigned window, bool apply)
{
   unsigned n = util_dynarray_num_elements(s->nodes, struct sched_node *);
   struct sched_node **nodes = s->nodes->data;
   if (n < 2)
      return 0;

   uint32_t *readers = calloc(s->alloc, sizeof(uint32_t));
   BITSET_WORD *live_out = calloc(BITSET_WORDS(s->alloc), sizeof(BITSET_WORD));
   live_init(live_out, s->alloc, &block->live_out);

   /* The pressure starts with what is live into the block */
   memcpy(s->live, live_out, BITSET_WORDS(s->alloc) * sizeof(BITSET_WORD));
   agx_foreach_instr_in_block_rev(block, I)
      live_update(s->live, I);

   if (s->thru)
      __bitset_andnot(s->live, s->live, s->thru, BITSET_WORDS(s->alloc));

   signed pressure = live_size(s->live, s->alloc, size);

   for (unsigned i = 0; i < n; ++i) {
      agx_foreach_ssa_src(nodes[i]->instr, src)
         readers[nodes[i]->instr->src[src].value]++;
   }

   /* Edges to what a node waits for; nodes is a topological order */
   for (signed i = n - 1; i >= 0; --i) {
      struct sched_node *node = nodes[i];
      bool load = is_texture(s, node->instr);
      unsigned path = node->path + (load ? PREAMBLE_LATENCY : 1);
      unsigned loads = node->loads + load;
      node->deps = util_dynarray_num_elements(&node->dag.edges, struct dag_edge);

      util_dynarray_foreach(&node->dag.edges, struct dag_edge, e) {
         struct sched_node *child = container_of(e->child, struct sched_node, dag);
         child->path = MAX2(child->path, path);
         child->loads = MAX2(child->loads, loads);
      }
   }

   struct sched_node **order = calloc(n, sizeof(*order));
   uint32_t t = 0;
   unsigned first = 0;
   signed peak = pressure;

   for (unsigned k = 0; k < n; ++k) {
      struct sched_node *best = NULL;
      signed best_delta = 0;

      while (nodes[first]->done)
         ++first;

      for (unsigned i = first; i < n && i - first < window; ++i) {
         struct sched_node *c = nodes[i];
         if (c->done || c->deps)
            continue;

         signed delta = preamble_delta(c, readers, live_out, size);
         bool better;

         if (!best) {
            better = true;
         } else if (pressure + MIN2(delta, best_delta) > s->target) {
            /* Out of registers: what takes the least */
            better = delta < best_delta;
         } else if ((pressure + delta > s->target) !=
                    (pressure + best_delta > s->target)) {
            better = pressure + delta <= s->target;
         } else if ((c->ready > t) != (best->ready > t)) {
            better = c->ready <= t;
         } else if (c->ready > t && c->ready != best->ready) {
            better = c->ready < best->ready;
         } else {
            /* Reads and what they need, the longest chain first */
            unsigned a = c->loads + is_texture(s, c->instr);
            unsigned b = best->loads + is_texture(s, best->instr);
            bool ca = a != 0, cb = b != 0;

            if (ca != cb)
               better = ca;
            else if (ca && c->path != best->path)
               better = c->path > best->path;
            else if (ca)
               better = false;
            else
               better = delta < best_delta;
         }

         if (better) {
            best = c;
            best_delta = delta;
         }
      }

      assert(best && "a DAG has a head");
      t = MAX2(t, best->ready) + 1;
      best->done = true;
      order[k] = best;
      pressure += best_delta;
      peak = MAX2(peak, pressure);

      agx_foreach_ssa_src(best->instr, src)
         readers[best->instr->src[src].value]--;

      /* What waited for it alone */
      uint32_t ready =
         t + (is_texture(s, best->instr) ? PREAMBLE_LATENCY : 0);
      for (unsigned i = 0; i < n; ++i) {
         if (nodes[i]->done || !nodes[i]->deps)
            continue;

         util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, e) {
            if (e->child == &best->dag) {
               nodes[i]->deps--;
               nodes[i]->ready = MAX2(nodes[i]->ready, ready);
            }
         }
      }
   }

   /* Apply it, above what create_dag left at the block's end */
   if (apply && peak <= max) {
      for (signed i = n - 1; i >= 0; --i) {
         agx_remove_instruction(order[i]->instr);
         list_add(&order[i]->instr->link, &block->instructions);
      }
   }

   free(order);
   free(readers);
   free(live_out);
   return peak <= max ? t : UINT32_MAX;
}

/* The block's time in its own order by the same model, and its peak pressure */
static uint32_t
block_time(agx_block *block, struct sched_ctx *s, const uint8_t *size,
           uint32_t *ready, signed *peak)
{
   uint32_t t = 0;

   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;

      agx_foreach_ssa_src(I, src)
         t = MAX2(t, ready[I->src[src].value]);
      ++t;
      agx_foreach_ssa_dest(I, d)
         ready[I->dest[d].value] = t + (is_texture(s, I) ? PREAMBLE_LATENCY : 0);
   }

   agx_foreach_instr_in_block(block, I) {
      agx_foreach_ssa_dest(I, d)
         ready[I->dest[d].value] = 0;
   }

   live_init_block(s, s->live, block);
   signed pressure = live_size(s->live, s->alloc, size);
   *peak = pressure;
   agx_foreach_instr_in_block_rev(block, I) {
      pressure += calculate_pressure_delta(I, s->live);
      *peak = MAX2(*peak, pressure);
      live_update(s->live, I);
   }

   return t;
}

/* Returns how far an early schedule went past the budget when it was not
 * kept for that, else 0 */
static signed
pressure_schedule_block(agx_context *ctx, agx_block *block, struct sched_ctx *s,
                        const uint8_t *size)
{
   /* off by a constant, that's ok */
   signed pressure = 0;
   signed orig_max_pressure = 0;
   unsigned nr_ins = 0;
   bool textures = false;

   live_init_block(s, s->live, block);

   agx_foreach_instr_in_block_rev(block, I) {
      pressure += calculate_pressure_delta(I, s->live);
      orig_max_pressure = MAX2(pressure, orig_max_pressure);
      live_update(s->live, I);
      textures |= is_texture(s, I);
      nr_ins++;
   }

   live_init_block(s, s->live, block);
   signed base = s->early_tex ? live_size(s->live, s->alloc, size) : 0;
   s->pressure = base;

   /* off by a constant, that's ok */
   signed max_pressure = 0;
   pressure = 0;

   struct sched_node **schedule = calloc(nr_ins, sizeof(struct sched_node *));
   nr_ins = 0;

   while (!list_is_empty(&s->dag->heads)) {
      struct sched_node *node = choose_instr(s);
      signed delta = calculate_pressure_delta(node->instr, s->live);
      pressure += delta;
      s->pressure += delta;
      max_pressure = MAX2(pressure, max_pressure);
      dag_prune_head(s->dag, &node->dag);

      schedule[nr_ins++] = node;

      /* A source becoming live changes the deltas of its other readers */
      agx_foreach_ssa_src(node->instr, src) {
         unsigned v = node->instr->src[src].value;
         if (!BITSET_TEST(s->live, v)) {
            for (int32_t r = s->first_reader[v]; r >= 0;) {
               struct sched_reader *e = util_dynarray_element(
                  &s->readers, struct sched_reader, r);
               e->node->dirty = true;
               r = e->next;
            }
         }
      }

      live_update(s->live, node->instr);
   }

   /* Bail if it looks like it's worse, unless it issues textures early within
    * the budget */
   bool early =
      s->early_tex && textures &&
      base + max_pressure <= MAX2(s->budget, base + orig_max_pressure);

   if (max_pressure >= orig_max_pressure && !early) {
      free(schedule);
      return s->early_tex && textures
                ? base + max_pressure -
                     MAX2(s->budget, base + orig_max_pressure)
                : 0;
   }

   /* Apply the schedule */
   for (unsigned i = 0; i < nr_ins; ++i) {
      agx_remove_instruction(schedule[i]->instr);
      list_add(&schedule[i]->instr->link, &block->instructions);
   }

   free(schedule);
   return 0;
}

/*
 * G15: the budget for issuing textures early, in 16-bit halves, or -1 to not
 * issue early: the occupancy the shader's pressure already has (agx_ra rounds
 * its registers up to it), or with AGX_G15_TEX_BUDGET a lower one, less a
 * margin for the allocator, and at most the pressure and AGX_G15_TEX_SLACK
 * more (default: no bound but the occupancy's).
 * Apple's programs sample back to back where the samples do not depend on
 * each other (Grim Dawn's shadowed light 0x5f, 27.2.1's capture: seven of its
 * nine samples in a row, 29 registers); a slack of 16 halves held Mesa's
 * (DXVK fea63194) at 39 halves, each sample waited for before the next.
 */
DEBUG_GET_ONCE_NUM_OPTION(agx_g15_tex_slack, "AGX_G15_TEX_SLACK",
                          AGX_G15_MAX_HALFREGS)

/* In the drivers' cache keys (agx_g15_latency_key) */
int
agx_g15_tex_slack(void)
{
   return debug_get_option_agx_g15_tex_slack();
}

static signed
early_tex_budget(agx_context *ctx, const uint8_t *size, void *memctx,
                 signed *own, bool *over, signed *peak)
{
   BITSET_WORD *live = ralloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
   signed max = 0;

   agx_foreach_block(ctx, block) {
      live_init(live, ctx->alloc, &block->live_out);
      signed pressure = live_size(live, ctx->alloc, size);
      max = MAX2(max, pressure);

      agx_foreach_instr_in_block_rev(block, I) {
         pressure += calculate_pressure_delta(I, live);
         max = MAX2(max, pressure);
         live_update(live, I);
      }
   }

   *peak = max;

   if (ctx->key->is_helper)
      return -1;

   /* A shader that will spill has no tier of its own: its blocks under the
    * register file still have room, and a block over it keeps its own peak
    * (pressure_schedule_block), so the early issue adds no demand there */
   if (max > AGX_G15_MAX_HALFREGS) {
      if (!(agx_g15_latency() & AGX_G15_LAT_SPILLED))
         return -1;

      *over = true;

      /* AGX_G15_SPILL_BUDGET=N sets the target, past the registers too: the
       * spiller then pays for it. 0 keeps it within them. */
      signed n = agx_g15_spill_budget();
      *own = (n > 0 ? n : AGX_G15_MAX_HALFREGS) - 16;
      return *own;
   }

   signed regs =
      agx_occupancy_for_register_count(ALIGN_POT(MAX2(max, 1), 8)).max_registers;
   signed slack = agx_g15_tex_slack();

   /* The shader's own tier, which the threads it runs with do not change
    * (AGX_G15_LAT=tg's local loads, mgain's level order) */
   *own = MIN3(regs, AGX_G15_MAX_HALFREGS, max + slack + 16) - 16;

   /* AGX_G15_TEX_BUDGET=N (default -2) trades occupancy for samples and
    * loads in flight: N > 0 lets the early issue take the shader's registers
    * up to N halves, N < 0 up to -N occupancy tiers past its own (agx_ra then
    * allocates in the lower tier), not past the last tier within G15's
    * registers (past 184, Cyberpunk's indirect pair spilled), and 0 keeps it
    * in the shader's own tier; never under that tier, the margin kept.
    * AGX_G15_CS_TEX_BUDGET (default -8) is a compute program's: Cyberpunk
    * 2077's ray-traced denoisers (671 to 1623) issue their samples back to
    * back at -8, as Apple's programs for them do, where -8 for every stage
    * took its vertex shaders' spills from 21 to 85 (r338) */
   signed n = mesa_shader_stage_is_compute(ctx->stage)
                 ? agx_g15_cs_tex_budget()
                 : agx_g15_tex_budget();
   if (n > 0) {
      regs = MAX2(regs, MIN2(n, AGX_G15_MAX_HALFREGS));
   } else {
      for (; n < 0; ++n) {
         signed next =
            agx_occupancy_for_register_count(regs + 1).max_registers;
         if (next > AGX_G15_MAX_HALFREGS)
            break;

         regs = next;
      }
   }

   return MIN3(regs, AGX_G15_MAX_HALFREGS, max + slack + 16) - 16;
}

/*
 * AGX_G15_LAT=loopthru: for each block, the values its innermost loop has live
 * into its header and reads nowhere in it, or NULL outside loops. In a shader
 * over the registers the spiller stores such values once on the way into the
 * loop where the loop's own values need their registers, and fills them after
 * it (compute_w_entry_loop_header), so in the loop they take no register. Left
 * in the pressure they kept the loop's reads one at a time: Cyberpunk 2077's
 * lighting shader (0a7811a5, 183 halves, 141 spills) carries 31 values through
 * its light loop, and each of its 20 loads a light was waited for before the
 * next issued, where Apple's program for it (44cbed4c) issues each block's 5
 * to 10 loads together. The loop is its header and the blocks up to the last
 * one branching back to it, as the spiller takes it.
 */
static BITSET_WORD **
loop_through(agx_context *ctx, void *memctx)
{
   BITSET_WORD **thru = rzalloc_array(memctx, BITSET_WORD *, ctx->num_blocks);

   agx_foreach_block(ctx, header) {
      if (!header->loop_header)
         continue;

      unsigned latch = header->index;
      agx_foreach_predecessor(header, pred) {
         latch = MAX2(latch, (*pred)->index);
      }

      BITSET_WORD *set =
         rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
      U_SPARSE_BITSET_FOREACH_SET(&header->live_in, v)
         BITSET_SET(set, v);

      list_for_each_entry_from(agx_block, b, header, &ctx->blocks, link) {
         if (b->index > latch)
            break;

         agx_foreach_instr_in_block(b, I) {
            agx_foreach_ssa_src(I, src)
               BITSET_CLEAR(set, I->src[src].value);
         }
      }

      /* Headers come in order, an inner loop's after its outer one's. An outer
       * loop's set is within its inner loops', so an empty one is theirs too */
      if (__bitset_is_empty(set, BITSET_WORDS(ctx->alloc)))
         continue;

      list_for_each_entry_from(agx_block, b, header, &ctx->blocks, link) {
         if (b->index > latch)
            break;

         thru[b->index] = set;
      }
   }

   return thru;
}

/*
 * AGX_G15_LAT=loopthru: keeps a loop's set only where the loop, as scheduled
 * with what it carries counted, is still over the registers, so the spiller
 * stores some of it on the way in anyway. A loop the schedule brought within
 * them keeps those values in registers: freeing them there spilled a program
 * that fitted (vkthru's seed 10: 183 halves and no spill, then 185 halves and
 * 17 spills, 576 threads to 512).
 */
static bool
loop_through_over(agx_context *ctx, BITSET_WORD **thru, const uint8_t *size,
                  BITSET_WORD *live)
{
   bool any = false;

   agx_foreach_block(ctx, header) {
      BITSET_WORD *set = thru[header->index];
      if (!header->loop_header || !set)
         continue;

      unsigned latch = header->index;
      agx_foreach_predecessor(header, pred) {
         latch = MAX2(latch, (*pred)->index);
      }

      signed max = 0;
      list_for_each_entry_from(agx_block, b, header, &ctx->blocks, link) {
         if (b->index > latch)
            break;

         live_init(live, ctx->alloc, &b->live_out);
         signed pressure = live_size(live, ctx->alloc, size);
         max = MAX2(max, pressure);

         agx_foreach_instr_in_block_rev(b, I) {
            pressure += calculate_pressure_delta(I, live);
            max = MAX2(max, pressure);
            live_update(live, I);
         }
      }

      bool over = max > AGX_G15_MAX_HALFREGS;
      any |= over;

      if (over)
         continue;

      list_for_each_entry_from(agx_block, b, header, &ctx->blocks, link) {
         if (b->index > latch)
            break;

         if (thru[b->index] == set)
            thru[b->index] = NULL;
      }
   }

   return any;
}

/* The blocks in a loop, each loop its header up to the last block branching back
 * to it */
static BITSET_WORD *
blocks_in_loops(agx_context *ctx, void *memctx)
{
   BITSET_WORD *in_loop =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->num_blocks));

   agx_foreach_block(ctx, header) {
      if (!header->loop_header)
         continue;

      unsigned latch = header->index;
      agx_foreach_predecessor(header, pred) {
         latch = MAX2(latch, (*pred)->index);
      }

      BITSET_SET_RANGE(in_loop, header->index, latch);
   }

   return in_loop;
}

/*
 * AGX_G15_LAT=xthru: loopthru's sets for the blocks outside loops, the values a
 * block has live in and out and reads nowhere in it. The spiller stores those
 * first where the block is over the registers (they are the values used
 * furthest away), so counted in the block's pressure they only kept its reads
 * waited for one at a time: Cyberpunk 2077's denoiser 2094 (its RT Ultra frame,
 * 183 halves) carries 32 to 68 values through its filter blocks, and their
 * samples waited at once, where Apple's program for it (0157ea0e) issues 5 to
 * 12 together and stores the values it carries in stack registers.
 */
static void
block_through(agx_context *ctx, void *memctx, BITSET_WORD **thru)
{
   BITSET_WORD *in_loop = blocks_in_loops(ctx, memctx);

   agx_foreach_block(ctx, b) {
      if (BITSET_TEST(in_loop, b->index))
         continue;

      BITSET_WORD *set =
         rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
      bool any = false;
      U_SPARSE_BITSET_FOREACH_SET(&b->live_in, v) {
         if (u_sparse_bitset_test(&b->live_out, v)) {
            BITSET_SET(set, v);
            any = true;
         }
      }

      if (!any)
         continue;

      agx_foreach_instr_in_block(b, I) {
         agx_foreach_ssa_src(I, src)
            BITSET_CLEAR(set, I->src[src].value);
      }

      if (!__bitset_is_empty(set, BITSET_WORDS(ctx->alloc)))
         thru[b->index] = set;
   }
}

/* The block by schedule_preamble_block where that takes less than time: the
 * first try where it fits max halves, else the fastest of those that do */
static bool
schedule_by_level(agx_context *ctx, agx_block *block, struct sched_ctx *s,
                  const uint8_t *size, void *memctx,
                  struct sched_node **last_write, signed max, uint32_t time)
{
   static const struct {
      uint8_t less;
      unsigned window;
   } tries[] = {{0, ~0}, {16, ~0}, {32, ~0}, {0, 256},
                {16, 256}, {16, 128}, {16, 64}, {16, 32}};
   uint32_t best_time = time;
   unsigned best = ~0;

   for (unsigned i = 0; i <= ARRAY_SIZE(tries); ++i) {
      bool last = i == ARRAY_SIZE(tries);
      unsigned k = last ? best : i;
      if (k == ~0u)
         break;

      s->target = max - tries[k].less;
      util_dynarray_clear(s->nodes);
      s->dag = create_dag(ctx, block, memctx, last_write, s);
      uint32_t t = schedule_preamble_block(ctx, block, s, size, max,
                                           tries[k].window, last);
      util_dynarray_foreach(&s->readers, struct sched_reader, r) {
         agx_foreach_ssa_src(r->node->instr, src)
            s->first_reader[r->node->instr->src[src].value] = -1;
      }
      util_dynarray_clear(&s->readers);

      if (!last && t < best_time) {
         best_time = t;
         best = k;
         if (i == 0)
            i = ARRAY_SIZE(tries) - 1;
      }
   }

   return best != ~0u;
}

/* Returns how far the first early schedule went past the budget, else 0 */
static signed
schedule_by_pressure(agx_context *ctx, agx_block *block, struct sched_ctx *s,
                     const uint8_t *size, void *memctx,
                     struct sched_node **last_write, bool fit)
{
   signed first = 0;

   for (unsigned attempt = 0;; ++attempt) {
      s->dag = create_dag(ctx, block, memctx, last_write, s);
      signed over = pressure_schedule_block(ctx, block, s, size);
      if (attempt == 0)
         first = over;

      /* Back to no readers for the next block */
      util_dynarray_foreach(&s->readers, struct sched_reader, r) {
         agx_foreach_ssa_src(r->node->instr, src)
            s->first_reader[r->node->instr->src[src].value] = -1;
      }
      util_dynarray_clear(&s->readers);

      if (!fit || over <= 0 || attempt == 4)
         break;

      s->target -= over;
   }

   return first;
}

void
agx_pressure_schedule(agx_context *ctx)
{
   agx_compute_liveness(ctx);
   void *memctx = ralloc_context(ctx);

   /* G15 issues its textures early (choose_instr) */
   bool early_tex = ctx->key->dev.gpu_generation >= 15 &&
                    !(agx_compiler_debug & AGX_DBG_NOLATENCY);
   uint8_t *size = NULL;
   signed budget = -1, own = -1, peak = 0;
   bool over = false;

   if (early_tex) {
      /* AGX_G15_LAT=tg: a local load's vector counted at the registers the
       * allocator gives it, a power of two (a vec3 takes a vec4's): the
       * early local loads stay within their tier where vec3s left holes
       * (Cyberpunk 2077's 80ebb44f: eleven xyz loads, 1,024 threads to 896) */
      bool tg = agx_g15_latency() & AGX_G15_LAT_TG;

      size = rzalloc_array(memctx, uint8_t, ctx->alloc);
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d) {
            unsigned n = agx_index_size_16(I->dest[d]);
            if (tg && I->op == AGX_OPCODE_LOCAL_LOAD)
               n = util_next_power_of_two(n);

            size[I->dest[d].value] = n;
         }
      }

      budget = early_tex_budget(ctx, size, memctx, &own, &over, &peak);
      early_tex = budget >= 0;

      /* AGX_G15_LAT=fitspill: a budget past the program's own tier made it
       * spill (agx_compile_function_nir), so it is scheduled within that tier
       */
      if (early_tex && !over && budget > own) {
         if (ctx->early_off & AGX_EARLY_PAST_OWN)
            budget = own;
         else
            ctx->early_used |= AGX_EARLY_PAST_OWN;
      }
   }

   bool thru_arm = early_tex && over && !ctx->is_preamble;
   bool loopthru = thru_arm && (agx_g15_latency() & AGX_G15_LAT_LOOPTHRU);

   /* xthru: also where the peak is within the registers but the allocator's
    * reserve below the table base pairs (16 halves, agx_spill_reserved) takes
    * it past them, so that it spills all the same: 2094's peak is 185 halves,
    * and the allocator spills 10 values at 187 and the 16 */
   bool xthru = early_tex && !ctx->is_preamble &&
                (agx_g15_latency() & AGX_G15_LAT_XTHRU) &&
                (over || peak + (ctx->g15_tex_base ? AGX_G15_TEX_BASE_REG + 8
                                                   : 0) >
                            AGX_G15_MAX_HALFREGS);
   BITSET_WORD **thru =
      loopthru ? loop_through(ctx, memctx)
      : xthru  ? rzalloc_array(memctx, BITSET_WORD *, ctx->num_blocks)
               : NULL;

   /* AGX_G15_LAT=xthru: the blocks' own sets, and the blocks whose reads the
    * budget held back in the first pass */
   BITSET_WORD **xset = NULL;
   uint8_t *held = NULL;
   if (xthru) {
      xset = rzalloc_array(memctx, BITSET_WORD *, ctx->num_blocks);
      held = rzalloc_array(memctx, uint8_t, ctx->num_blocks);
      block_through(ctx, memctx, xset);
   }

   BITSET_WORD *live = ralloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
   struct sched_node **last_write =
      rzalloc_array(memctx, struct sched_node *, ctx->alloc);
   int32_t *first_reader = ralloc_array(memctx, int32_t, ctx->alloc);
   memset(first_reader, 0xff, ctx->alloc * sizeof(int32_t));

   struct sched_ctx sctx = {
      .live = live,
      .alloc = ctx->alloc,
      .early_tex = early_tex,
      .early_load = early_tex && (agx_g15_latency() & AGX_G15_LAT_LOAD),
      .early_tg = early_tex && (agx_g15_latency() & AGX_G15_LAT_TG),
      .spaces = early_tex && (agx_g15_latency() & AGX_G15_LAT_SPACES),
      .budget = budget,
      .tg_budget = own - 16,
      .first_reader = first_reader,
   };
   util_dynarray_init(&sctx.readers, memctx);

   /* AGX_G15_LAT=fit: a block whose early schedule went past the budget is
    * scheduled again with choose_instr's target lowered by the excess (up to
    * four times), rather than left in its order with every texture waited
    * for alone. choose_instr's guard looks one instruction ahead, so a long
    * block overshoots: Cyberpunk's half-size CS's loop (539 instructions, ten
    * gathers) reached 110 halves against 88, and 170 against 168. */
   bool fit = early_tex && (agx_g15_latency() & AGX_G15_LAT_FIT);

   /* The preamble has the registers of the whole file */
   struct util_dynarray nodes;
   util_dynarray_init(&nodes, memctx);
   bool plevel = early_tex && ctx->is_preamble &&
                 (agx_g15_latency() & AGX_G15_LAT_PLEVEL);
   bool mlevel = early_tex && !ctx->is_preamble &&
                 (agx_g15_latency() & AGX_G15_LAT_MLEVEL);
   bool mgain = mlevel && (agx_g15_latency() & AGX_G15_LAT_MGAIN);
   uint32_t *ready = early_tex && !ctx->is_preamble
                        ? rzalloc_array(memctx, uint32_t, ctx->alloc)
                        : NULL;

   bool ldfree = early_tex && (agx_g15_latency() & AGX_G15_LAT_LDFREE);
   bool chains = early_tex && !ctx->is_preamble &&
                 !(ctx->early_off & AGX_EARLY_CHAINS) &&
                 (agx_g15_latency() & AGX_G15_LAT_CHAINS);

   /* AGX_G15_LAT=chainloop: what a loop carries through may leave its reads no
    * room in the program's own tier: Cyberpunk 2077's transparent surfaces hold
    * 138 halves of 128 in their light loops and waited for each of a light's
    * loads alone */
   BITSET_WORD *in_loop = chains && !over &&
                                !(ctx->early_off & AGX_EARLY_CHAIN_LOOP) &&
                                (agx_g15_latency() & AGX_G15_LAT_CHAINLOOP)
                             ? blocks_in_loops(ctx, memctx)
                             : NULL;

   /* With AGX_G15_LAT=loopthru, a second pass over the loops still over the
    * registers with what they carry, without it (loop_through_over) */
   for (unsigned pass = 0; pass < (thru ? 2 : 1); ++pass) {
      if (pass) {
         bool any = loop_through_over(ctx, thru, size, live);

         /* xthru: a block outside loops again where the budget held its
          * reads back, the values live through it left out */
         if (xset) {
            agx_foreach_block(ctx, b) {
               if (xset[b->index] && held[b->index]) {
                  thru[b->index] = xset[b->index];
                  any = true;
               }
            }
         }

         if (!any)
            break;
      }

      agx_foreach_block(ctx, block) {
         if (pass && !thru[block->index])
            continue;

         /* xthru: the block's first order and its time by block_time, kept
          * unless the second pass takes an eighth less: the values it leaves
          * out are stored and loaded again, and a block whose reads the first
          * pass already sent early gains little for them */
         struct util_dynarray before;
         uint32_t before_time = 0;
         bool xb = pass && xset && thru[block->index] == xset[block->index];
         if (xb) {
            signed peak;
            util_dynarray_init(&before, memctx);
            agx_foreach_instr_in_block(block, I)
               util_dynarray_append(&before, I);

            sctx.thru = thru[block->index];
            before_time = block_time(block, &sctx, size, ready, &peak);
         }

         sctx.target = budget;
         sctx.nodes = plevel ? &nodes : NULL;
         sctx.thru = pass ? thru[block->index] : NULL;
         sctx.ldfree = ldfree && ctx->is_preamble;

         if (plevel) {
            signed halfregs = ctx->preamble_halfregs ? ctx->preamble_halfregs
                                                     : PREAMBLE_HALFREGS;
            if (schedule_by_level(ctx, block, &sctx, size, memctx, last_write,
                                  halfregs, UINT32_MAX))
               continue;

            sctx.target = budget;
            sctx.nodes = NULL;
         }

         signed held_over = schedule_by_pressure(ctx, block, &sctx, size, memctx,
                                                 last_write, fit);
         if (held && !pass && held_over > 0)
            held[block->index] = 1;

         /* Then again with the loads in any order, kept where the block waits less
          * for it, or as long with no more registers: the choice of a load by the
          * registers alone may also pull it next to its reader (the RT kernels'
          * any-hits, a tier lower and no faster) */
         if (ldfree && !ctx->is_preamble) {
            struct util_dynarray first;
            util_dynarray_init(&first, memctx);
            agx_foreach_instr_in_block(block, I)
               util_dynarray_append(&first, I);

            signed peak, free_peak;
            uint32_t time = block_time(block, &sctx, size, ready, &peak);

            sctx.ldfree = true;
            sctx.target = budget;
            held_over = schedule_by_pressure(ctx, block, &sctx, size, memctx,
                                             last_write, fit);
            if (held && !pass && held_over > 0)
               held[block->index] = 1;
            uint32_t free_time = block_time(block, &sctx, size, ready, &free_peak);

            /* Near the budget it may spill: the registers come first there */
            bool better = peak > budget - budget / 8 && free_peak != peak
                             ? free_peak < peak
                             : free_time < time - time / 16 ||
                                  (free_time <= time && free_peak <= peak);

            if (!better) {
               agx_foreach_instr_in_block_safe(block, I)
                  list_del(&I->link);
               util_dynarray_foreach(&first, agx_instr *, I)
                  list_addtail(&(*I)->link, &block->instructions);
            }
         }

         /* The reads by how many others each waits for in turn, within the same
          * pressure: the choice by the registers alone puts a load that finds a
          * texture's descriptor just above that texture, and each pair then waits
          * for the one before it. The target only steers the choice, so a few are
          * tried: kept is the one that waits least of those that fit, or one as
          * fast to a sixteenth that holds fewer registers. A loop's block that
          * waits as long after them is tried again up to the registers, and has
          * to wait for half as long (chainloop). */
         if (chains) {
            signed lim = budget > own ? budget - budget / 8 : budget;
            signed past = AGX_G15_MAX_HALFREGS - 32;
            bool loop = in_loop && BITSET_TEST(in_loop, block->index) &&
                        past > lim;
            unsigned used = 0;

            struct util_dynarray keep;
            util_dynarray_init(&keep, memctx);
            agx_foreach_instr_in_block(block, I)
               util_dynarray_append(&keep, I);

            signed peak;
            uint32_t time = block_time(block, &sctx, size, ready, &peak);
            uint32_t best = time - time / 16;
            signed best_peak = 0;

            sctx.ldfree = true;
            sctx.chains = true;
            for (unsigned k = 0; k < (loop ? 12 : 6) && time > 2 * PREAMBLE_LATENCY;
                 ++k) {
               signed chain_peak;
               bool try_loop = k >= 6;

               if (try_loop && best < time - time / 2)
                  break;

               if (k == 6) {
                  lim = past;
                  best = time - time / 2;
                  best_peak = 0;
               }

               sctx.target = lim - 8 * (k % 6);
               schedule_by_pressure(ctx, block, &sctx, size, memctx, last_write,
                                    false);
               uint32_t chain_time =
                  block_time(block, &sctx, size, ready, &chain_peak);

               if (chain_peak <= MAX2(lim, peak) &&
                   (chain_time < best - best / 16 ||
                    (best_peak ? chain_time <= best + best / 16 &&
                                    chain_peak < best_peak
                               : chain_time < best))) {
                  best = chain_time;
                  best_peak = chain_peak;
                  used = AGX_EARLY_CHAINS |
                         (try_loop ? AGX_EARLY_CHAIN_LOOP : 0);
                  util_dynarray_clear(&keep);
                  agx_foreach_instr_in_block(block, I)
                     util_dynarray_append(&keep, I);
               }
            }
            sctx.chains = false;

            /* A program over the registers spills either way */
            if (!over)
               ctx->early_used |= used;

            agx_foreach_instr_in_block_safe(block, I)
               list_del(&I->link);
            util_dynarray_foreach(&keep, agx_instr *, I)
               list_addtail(&(*I)->link, &block->instructions);
         }

         if (mlevel) {
            signed peak;
            uint32_t time = block_time(block, &sctx, size, ready, &peak);

            /* Vectors leave holes. A fragment or a compute shader that takes the
             * last eighth of the budget spills more than its waits save
             * (Cyberpunk's); a vertex shader does not come near spilling. */
            signed max = ctx->stage == MESA_SHADER_VERTEX ? budget
                                                          : budget - budget / 8;
            if (peak <= max) {
               sctx.nodes = &nodes;

               /* A level order that takes a quarter less time may take the
                * budget's lower tiers. With AGX_G15_LAT=mgain one that takes less
                * at all is kept within the shader's own tier, where it costs no
                * threads: Grim Dawn's shadowed light (DXVK fea63194) then issues
                * its G-buffer samples beside the depth that its shadow map's
                * coordinates wait for, and reads its four shadow taps 43-52
                * instructions after they issue, as Apple's program for the same
                * draw (0x5f, 27.2.1's capture) does, not 7-13 */
               if (!schedule_by_level(ctx, block, &sctx, size, memctx, last_write,
                                      max, time - time / 4) &&
                   mgain && peak <= MIN2(max, own)) {
                  schedule_by_level(ctx, block, &sctx, size, memctx, last_write,
                                    MIN2(max, own), time);
               }

               sctx.nodes = NULL;
            }
         }

         if (xb) {
            signed peak;
            uint32_t time = block_time(block, &sctx, size, ready, &peak);
            bool keep = time < before_time - before_time / 8;

            if (!keep) {
               agx_foreach_instr_in_block_safe(block, I)
                  list_del(&I->link);
               util_dynarray_foreach(&before, agx_instr *, I)
                  list_addtail(&(*I)->link, &block->instructions);
            }
         }
      }
   }

   /* Clean up after liveness analysis */
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   ralloc_free(memctx);
}
