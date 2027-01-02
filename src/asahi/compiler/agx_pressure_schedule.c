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

/* The candidates by what choose_instr may do with them: put off to the block's
 * start, taken at once, issued early (a local load by a budget of its own) */
enum heap {
   HEAP_LAST,
   HEAP_WAIT_PIX,
   HEAP_READ,
   HEAP_LOCAL,
   HEAP_OTHER,
   NUM_HEAPS,
};

struct sched_ctx {
   /* Dependency graph */
   struct dag *dag;

   /* The candidates of schedule_by_pressure, and the nodes in the order in
    * which they became one */
   struct util_dynarray heaps[NUM_HEAPS];
   struct util_dynarray arrived;

   /* Live set, dense: calculate_pressure_delta tests it for every source of
    * every candidate at every step */
   BITSET_WORD *live;
   unsigned alloc;

   /* AGX_G15_LAT=ldfree in this schedule */
   bool ldfree;

   /* AGX_G15_LAT=spaces (mem_space) */
   bool spaces;

   /* AGX_G15_LAT=raylat in this schedule: every result has its latency, not
    * the reads' alone (edge_wait) */
   bool latencies;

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

   /* schedule_by_level: the block's nodes in its order, or NULL */
   struct util_dynarray *nodes;
   struct level *level;

   /* AGX_G15_LAT=loopthru: the values the current block's innermost loop
    * carries through unread (loop_through), left out of its pressure, or
    * NULL */
   const BITSET_WORD *thru;
};

struct sched_node {
   struct dag_node dag;

   /* Instruction this node represents */
   agx_instr *instr;

   /* calculate_pressure_delta of the instruction, once it is a candidate: only
    * a source becoming live changes it then, since its readers are scheduled,
    * and makes it less */
   int32_t delta;
   bool candidate, done;
   enum heap heap;

   /* The node's place in the block, and in sched_ctx.arrived */
   unsigned index, arrival;
};

/* A value's reader, once a node, the block's last one first */
struct sched_reader {
   struct sched_node *node;
   uint32_t value;
   int32_t next;
};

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
 * can alias; NUM_SPACES for an access that orders in all: an atomic, a
 * barrier, a coherent access and the rest (block_image_store reads threadgroup
 * memory into an image, ld_tile and st_tile the tile memory that threadgroup
 * memory shares in a fragment shader). The other memory's stores no longer
 * hold a read back: Cyberpunk 2077's denoisers (1374 and 1629 of its RT
 * Ultra frame) fill a tile of threadgroup memory from two or three texture
 * loads a branch, and each load waited for the one before it, its result's
 * store between them. An acquire or release is a barrier or an atomic, so
 * message passing between the two keeps its order.
 *
 * AGX_G15_LAT=raylat, with spaces or without: the ray unit's SCS memory is a
 * third, 2. It has no address (ray-tracing-job.md), so no other access can
 * alias it. A barrier, which hands the ray to the unit or takes it back, and
 * the release of a part of it order in all.
 */
#define NUM_SPACES 3

static unsigned
mem_space(const struct sched_ctx *s, const agx_instr *I)
{
   if (s->latencies) {
      if (I->op == AGX_OPCODE_SCS_LOAD || I->op == AGX_OPCODE_SCS_STORE)
         return 2;

      if (I->op == AGX_OPCODE_SCS_RELEASE ||
          agx_opcodes_info[I->op].schedule_class == AGX_SCHEDULE_CLASS_BARRIER)
         return NUM_SPACES;
   }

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
   unsigned index = 0;

   /* Last kill, and the reads of other lanes since: they keep no order among
    * themselves */
   struct sched_node *kill = NULL;
   struct util_dynarray lanes;
   util_dynarray_init(&lanes, memctx);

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
      dag_init_node(dag, &node->dag);

      node->index = index++;

      if (s->nodes)
         util_dynarray_append(s->nodes, node);

      /* Reads depend on writes, no other hazards in SSA */
      agx_foreach_ssa_src(I, src) {
         unsigned v = I->src[src].value;
         int32_t next = s->first_reader[v];
         if (next >= 0 && util_dynarray_element(&s->readers, struct sched_reader,
                                                next)->node == node)
            continue;

         add_dep(node, last_write[v]);

         struct sched_reader r = {node, v, next};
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
      bool discards = agx_may_kill(I);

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

      if (agx_reads_other_lanes(I)) {
         add_dep(node, kill);
         util_dynarray_append(&lanes, node);
      } else if (discards) {
         util_dynarray_foreach(&lanes, struct sched_node *, l)
            add_dep(node, *l);
         util_dynarray_clear(&lanes);
         kill = node;
      }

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

static enum heap
heap_of(const struct sched_ctx *s, const agx_instr *I)
{
   switch (I->op) {
   /* Heuristic: hoist sample_mask/zs_emit. This allows depth/stencil tests to
    * run earlier, and potentially to discard the entire quad invocation earlier,
    * reducing how much redundant fragment shader we run.
    *
    * Since we schedule backwards, we make that happen by only choosing
    * sample_mask when all other instructions have been exhausted.
    *
    * G15's release of fence 1 after a test likewise, so that it follows the test
    * as Apple's does (movmsk, signal_pix 1) and a later fragment on the pixel
    * tests without waiting through this one's shading.
    */
   case AGX_OPCODE_SAMPLE_MASK:
   case AGX_OPCODE_ZS_EMIT:
      return HEAP_LAST;
   case AGX_OPCODE_SIGNAL_PIX:
      return I->writeout == 0x1 ? HEAP_LAST : HEAP_OTHER;

   /* Heuristic: sink wait_pix to increase parallelism. Since wait_pix does not
    * read or write registers, this has no effect on pressure.
    */
   case AGX_OPCODE_WAIT_PIX:
      return HEAP_WAIT_PIX;

   default:
      return !s->early_tex || !is_texture(s, I)  ? HEAP_OTHER
             : I->op == AGX_OPCODE_LOCAL_LOAD ? HEAP_LOCAL
                                              : HEAP_READ;
   }
}

/* A heap's entries, the least first: by the delta, then by the arrival. A node
 * whose delta fell has one for each it had, of which the last comes first. */
static uint64_t
heap_key(const struct sched_node *n)
{
   return ((uint64_t)((uint32_t)n->delta ^ 0x80000000u) << 32) | n->arrival;
}

static void
heap_push(struct util_dynarray *heap, uint64_t key)
{
   unsigned i = util_dynarray_num_elements(heap, uint64_t);

   util_dynarray_append(heap, key);
   uint64_t *k = heap->data;

   for (; i && key < k[(i - 1) / 2]; i = (i - 1) / 2)
      k[i] = k[(i - 1) / 2];

   k[i] = key;
}

static void
heap_pop(struct util_dynarray *heap)
{
   uint64_t key = util_dynarray_pop(heap, uint64_t), *k = heap->data;
   unsigned n = util_dynarray_num_elements(heap, uint64_t), i = 0;

   if (!n)
      return;

   for (unsigned c; (c = 2 * i + 1) < n; i = c) {
      c += c + 1 < n && k[c + 1] < k[c];
      if (key <= k[c])
         break;

      k[i] = k[c];
   }

   k[i] = key;
}

static struct sched_node *
heap_first(struct sched_ctx *s, enum heap which)
{
   struct util_dynarray *heap = &s->heaps[which];

   while (util_dynarray_num_elements(heap, uint64_t)) {
      uint32_t arrival = *(uint64_t *)heap->data;
      struct sched_node *n =
         *util_dynarray_element(&s->arrived, struct sched_node *, arrival);

      if (!n->done) {
         assert(heap_key(n) == *(uint64_t *)heap->data);
         assert(which < HEAP_READ ||
                n->delta == calculate_pressure_delta(n->instr, s->live));
         return n;
      }

      heap_pop(heap);
   }

   return NULL;
}

static struct sched_node *
first_of(struct sched_node *a, struct sched_node *b)
{
   return !a ? b : !b ? a : heap_key(b) < heap_key(a) ? b : a;
}

static void
add_candidate(struct sched_ctx *s, struct sched_node *n)
{
   n->heap = heap_of(s, n->instr);
   n->arrival = util_dynarray_num_elements(&s->arrived, struct sched_node *);
   n->candidate = true;

   /* Those two in the order they came */
   n->delta = n->heap == HEAP_LAST || n->heap == HEAP_WAIT_PIX
                 ? 0
                 : calculate_pressure_delta(n->instr, s->live);

   util_dynarray_append(&s->arrived, n);
   heap_push(&s->heaps[n->heap], heap_key(n));
}

/* V becomes live: the candidates that read it change the pressure by less */
static void
add_live(struct sched_ctx *s, unsigned v)
{
   BITSET_SET(s->live, v);

   for (int32_t r = s->first_reader[v]; r >= 0;) {
      const struct sched_reader *e =
         util_dynarray_element(&s->readers, struct sched_reader, r);
      struct sched_node *n = e->node;

      if (n->candidate && !n->done && n->heap >= HEAP_READ) {
         signed delta = calculate_pressure_delta(n->instr, s->live);

         assert(delta <= n->delta);
         if (delta != n->delta) {
            n->delta = delta;
            heap_push(&s->heaps[n->heap], heap_key(n));
         }
      }

      r = e->next;
   }
}

/* Takes n off the candidates, updates the live set as live_update and adds what
 * waited for n alone */
static void
take_candidate(struct sched_ctx *s, struct sched_node *n)
{
   n->done = true;

   agx_foreach_ssa_dest(n->instr, d)
      BITSET_CLEAR(s->live, n->instr->dest[d].value);

   agx_foreach_ssa_src(n->instr, src) {
      if (!BITSET_TEST(s->live, n->instr->src[src].value))
         add_live(s, n->instr->src[src].value);
   }

   util_dynarray_foreach(&n->dag.edges, struct dag_edge, e) {
      if (--e->child->parent_count == 0)
         add_candidate(s, container_of(e->child, struct sched_node, dag));
   }
}

/*
 * Choose the next instruction, bottom-up. For now we use a simple greedy
 * heuristic: choose the instruction that has the best effect on liveness, the
 * first that became a candidate of those.
 */
static struct sched_node *
choose_instr(struct sched_ctx *s)
{
   struct sched_node *wait = heap_first(s, HEAP_WAIT_PIX);
   if (wait)
      return wait;

   /* G15 heuristic: hide a texture's latency by choosing it after the
    * instructions that do not need it, so that it issues before them, the
    * textures of a block together, and their readers wait late, as Apple's B1
    * code samples back to back. Its result stays live meanwhile, so only while
    * the pressure allows.
    */
   bool early = s->pressure <= s->target;
   bool early_local = early && s->pressure <= s->tg_budget;

   struct sched_node *read = heap_first(s, HEAP_READ);
   struct sched_node *local = heap_first(s, HEAP_LOCAL);
   struct sched_node *best = heap_first(s, HEAP_OTHER), *tex = NULL;

   if (early)
      tex = first_of(tex, read);
   else
      best = first_of(best, read);

   if (early_local)
      tex = first_of(tex, local);
   else
      best = first_of(best, local);

   /* ...and not past the budget: a schedule over it is not kept */
   if (best && tex && s->pressure + best->delta > s->target)
      return tex;

   return best ? best : tex ? tex : heap_first(s, HEAP_LAST);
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

/* The halves live at a block's end but for those of thru, if any. By the block's
 * own set, not by live_size over every value of the program for each block. */
static signed
live_out_size(agx_block *block, const BITSET_WORD *thru, const uint8_t *size)
{
   signed n = 0;

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      if (!thru || !BITSET_TEST(thru, v))
         n += size[v];
   }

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

/* AGX_G15_LAT=raylat: the programs that the ray unit starts, by the latencies
 * of Apple's scheduling model (spec agx-g15c sched-model.md), less the cycle
 * an instruction issues in and a plain source's read advance of 1:
 *
 *    WriteF32, WriteF16, WriteINT, WriteSEL     3 -> 1 more cycle
 *    WriteADD (a move), WriteIMM                2 -> 0
 *    WriteF32Math, WriteConvert, WriteRINT,
 *    WriteBIT, WriteMADINT (the IC pipe)        6 -> 4
 *    ReadTECAGEN, the operand of a memory
 *    access or a sample                         8 more, and no advance of 1
 *
 * A core holds two or three of their SIMD groups beside the kernel's (its
 * groups resident, Cyberpunk 2077's RT Ultra), so that other groups may not
 * fill these waits as they do from eight on (r166). A read's latency is not
 * measured for SCS memory: an estimate. */
#define RAY_READ_WAIT 60
#define RAY_ADDRESS_WAIT 9

/* The registers such an order may take, in halves, the table base pairs'
 * among them: the unit's programs have 128, and vectors leave holes. One that
 * the allocator spills all the same is compiled again without the order
 * (ray_ordered): it has no stack, and the driver would refuse it. */
#define RAY_HALFREGS 104

static bool
is_memory(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_IMAGE_WRITE:
   case AGX_OPCODE_SCS_LOAD:
   case AGX_OPCODE_SCS_STORE:
      return true;
   default:
      return false;
   }
}

/* The cycles after its own until a plain source can read I's result */
static unsigned
result_wait(const agx_instr *I)
{
   if (is_memory(I))
      return RAY_READ_WAIT;

   switch (I->op) {
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_SPLIT:
      return 0;
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_1:
   case AGX_OPCODE_SIN_PT_2:
   case AGX_OPCODE_CONVERT:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_INTL:
      return 4;
   default:
      return 1;
   }
}

/* The cycles after from's own that to waits for it */
static unsigned
edge_wait(const struct sched_ctx *s, const agx_instr *from, const agx_instr *to)
{
   if (!s->latencies)
      return is_texture(s, from) ? PREAMBLE_LATENCY : 0;

   agx_foreach_ssa_dest(from, d) {
      agx_foreach_ssa_src(to, src) {
         if (to->src[src].value != from->dest[d].value)
            continue;

         return !is_memory(to)     ? result_wait(from)
                : is_memory(from) ? RAY_READ_WAIT
                                  : result_wait(from) + RAY_ADDRESS_WAIT;
      }
   }

   /* An order between two accesses: the hardware's to keep */
   return 0;
}

/* A node of the block that schedule_by_level orders, by its place in it */
struct level_node {
   /* The longest path of reads from it to the block's end, and the nodes it
    * still waits for */
   uint32_t path, deps;

   /* The least time from it to the last node that waits for it, through others
    * too */
   uint32_t tail;

   /* When the last of those had its result */
   uint32_t ready;

   /* What the pressure changes by with it next: its results, less the sources
    * that no other node left reads */
   signed delta;

   /* It is a read, and it or what waits for it is one */
   bool read, leads;
   bool done;
};

/* What schedule_by_level holds of a block. Its arrays serve every block: they
 * are as long as the longest one, or as the program has values. */
struct level {
   unsigned n;

   /* The nodes at the start of a try, and as it goes on */
   struct level_node *start, *node;

   /* Who waits for node i: waiters[first_waiter[i]] to first_waiter[i + 1] */
   uint32_t *first_waiter;
   struct util_dynarray waiters;

   /* The nodes left that wait for nothing */
   BITSET_WORD *heads;

   /* By value: the nodes left that read it, and if it lives past the block */
   uint32_t *readers;
   BITSET_WORD *live_out;

   /* The pressure at the block's start */
   signed pressure;

   /* This try's order and the best one's */
   uint32_t *order, *best;
};

static struct level *
level_create(agx_context *ctx, void *memctx)
{
   struct level *l = rzalloc(memctx, struct level);
   unsigned longest = 0;

   agx_foreach_block(ctx, block)
      longest = MAX2(longest, list_length(&block->instructions));

   l->start = ralloc_array(l, struct level_node, longest);
   l->node = ralloc_array(l, struct level_node, longest);
   l->first_waiter = ralloc_array(l, uint32_t, longest + 1);
   util_dynarray_init(&l->waiters, l);
   l->heads = ralloc_array(l, BITSET_WORD, BITSET_WORDS(longest));
   l->readers = rzalloc_array(l, uint32_t, ctx->alloc);
   l->live_out = ralloc_array(l, BITSET_WORD, BITSET_WORDS(ctx->alloc));
   l->order = ralloc_array(l, uint32_t, longest);
   l->best = ralloc_array(l, uint32_t, longest);
   return l;
}

static void
level_count_readers(const struct sched_ctx *s, struct level *l)
{
   util_dynarray_foreach(&s->readers, struct sched_reader, r)
      l->readers[r->value] = 0;

   util_dynarray_foreach(&s->readers, struct sched_reader, r)
      l->readers[r->value]++;
}

/* Fills l from the block's DAG. Returns the least time that any order takes. */
static uint32_t
level_init(struct sched_ctx *s, struct level *l, agx_block *block,
           const uint8_t *size)
{
   struct sched_node **nodes = s->nodes->data;
   unsigned n = util_dynarray_num_elements(s->nodes, struct sched_node *);

   l->n = n;
   live_init(l->live_out, s->alloc, &block->live_out);

   /* The pressure starts with what is live into the block */
   memcpy(s->live, l->live_out, BITSET_BYTES(s->alloc));
   agx_foreach_instr_in_block_rev(block, I)
      live_update(s->live, I);

   if (s->thru)
      __bitset_andnot(s->live, s->live, s->thru, BITSET_WORDS(s->alloc));

   l->pressure = live_size(s->live, s->alloc, size);

   level_count_readers(s, l);

   unsigned edges = 0;
   for (unsigned i = 0; i < n; ++i) {
      agx_instr *I = nodes[i]->instr;
      signed delta = 0;

      l->first_waiter[i] = edges;
      edges += nodes[i]->dag.parent_count;

      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         if (l->readers[v] || BITSET_TEST(l->live_out, v))
            delta += size[v];
      }

      l->start[i] = (struct level_node){
         .deps = util_dynarray_num_elements(&nodes[i]->dag.edges,
                                            struct dag_edge),
         .delta = delta,
         .read = is_texture(s, I),
      };
   }
   l->first_waiter[n] = edges;

   util_dynarray_foreach(&s->readers, struct sched_reader, r) {
      if (l->readers[r->value] == 1 && !BITSET_TEST(l->live_out, r->value))
         l->start[r->node->index].delta -= size[r->value];
   }

   /* Edges to what a node waits for; nodes is a topological order. The waiters
    * of a node fill its part from the end, which first_waiter then marks. */
   util_dynarray_clear(&l->waiters);
   UNUSED void *grown =
      util_dynarray_grow(&l->waiters, uint32_t, edges);
   uint32_t *waiters = l->waiters.data, least = n;
   for (unsigned i = 0; i < n; ++i)
      l->order[i] = l->first_waiter[i];

   for (signed i = n - 1; i >= 0; --i) {
      struct level_node *node = &l->start[i];
      uint32_t path = node->path + (node->read ? PREAMBLE_LATENCY : 1);

      node->leads |= node->read || s->latencies;
      if (node->tail && node->read && !s->latencies)
         node->tail += PREAMBLE_LATENCY;
      least = MAX2(least, node->tail + 1);

      util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, e) {
         unsigned c = container_of(e->child, struct sched_node, dag)->index;

         if (s->latencies) {
            /* Every node leads: the longest path first */
            uint32_t from_c = node->tail + 1 +
                              edge_wait(s, nodes[c]->instr, nodes[i]->instr);

            l->start[c].path = l->start[c].tail =
               MAX2(l->start[c].tail, from_c);
         } else {
            l->start[c].path = MAX2(l->start[c].path, path);
            l->start[c].tail = MAX2(l->start[c].tail, node->tail + 1);
         }
         l->start[c].leads |= node->leads;
         waiters[l->order[c]++] = i;
      }
   }

   return least;
}

/* Orders the block's nodes into l->order, top down, each taken no further than
 * window from the first one left, so that a small window keeps the block's own
 * order's pressure. Returns the order's time, or UINT32_MAX as soon as it is
 * known to pass max halves or not to be under limit. *most is the highest
 * pressure that a choice looked at: any target from there on gives this order.
 */
static uint32_t
level_try(struct sched_ctx *s, struct level *l, const uint8_t *size, signed max,
          unsigned window, uint32_t limit, signed *most)
{
   struct sched_node **nodes = s->nodes->data;
   struct level_node *node = l->node;
   const uint32_t *waiters = l->waiters.data;
   unsigned n = l->n, word = 0;
   signed pressure = l->pressure;
   uint32_t t = 0;

   *most = INT32_MIN;
   if (pressure > max)
      return UINT32_MAX;

   memcpy(node, l->start, n * sizeof(*node));
   memset(l->heads, 0, BITSET_BYTES(n));
   for (unsigned i = 0; i < n; ++i) {
      if (!node[i].deps)
         BITSET_SET(l->heads, i);
   }

   level_count_readers(s, l);

   for (unsigned k = 0; k < n; ++k) {
      struct level_node *best = NULL;

      /* The first node left waits for none, as nodes is a topological order */
      while (!l->heads[word])
         ++word;

      unsigned first = word * BITSET_WORDBITS + ffs(l->heads[word]) - 1;
      unsigned end = window < n - first ? first + window : n;

      for (unsigned w = word; w < BITSET_WORDS(end); ++w) {
         u_foreach_bit(b, l->heads[w]) {
            struct level_node *c = &node[w * BITSET_WORDBITS + b];
            if (c >= node + end)
               break;

            signed delta = c->delta;
            bool better;

            *most = MAX2(*most, pressure + delta);

            if (!best) {
               better = true;
            } else if (pressure + MIN2(delta, best->delta) > s->target) {
               /* Out of registers: what takes the least */
               better = delta < best->delta;
            } else if ((pressure + delta > s->target) !=
                       (pressure + best->delta > s->target)) {
               better = pressure + delta <= s->target;
            } else if ((c->ready > t) != (best->ready > t)) {
               better = c->ready <= t;
            } else if (c->ready > t && c->ready != best->ready) {
               better = c->ready < best->ready;
            } else if (c->leads != best->leads) {
               /* Reads and what they need, the longest chain first */
               better = c->leads;
            } else if (c->leads) {
               better = c->path > best->path;
            } else {
               better = delta < best->delta;
            }

            if (better)
               best = c;
         }
      }

      assert(best && "a DAG has a head");
      unsigned index = best - node;
      t = MAX2(t, best->ready) + 1;
      pressure += best->delta;

      if (pressure > max || t + (n - 1 - k) >= limit)
         return UINT32_MAX;

      best->done = true;
      BITSET_CLEAR(l->heads, index);
      l->order[k] = index;

      /* The last node left that reads a source takes its registers */
      const agx_instr *I = nodes[index]->instr;
      agx_foreach_ssa_src(I, src) {
         unsigned v = I->src[src].value;
         bool dupe = false;

         agx_foreach_ssa_src(I, o)
            dupe |= o < src && I->src[o].value == v;

         if (dupe || --l->readers[v] != 1 || BITSET_TEST(l->live_out, v))
            continue;

         for (int32_t r = s->first_reader[v]; r >= 0;) {
            const struct sched_reader *e =
               util_dynarray_element(&s->readers, struct sched_reader, r);

            if (!node[e->node->index].done) {
               node[e->node->index].delta -= size[v];
               break;
            }

            r = e->next;
         }
      }

      /* What waited for it alone */
      for (unsigned i = l->first_waiter[index]; i < l->first_waiter[index + 1];
           ++i) {
         struct level_node *waiter = &node[waiters[i]];

         waiter->ready =
            MAX2(waiter->ready, t + edge_wait(s, I, nodes[waiters[i]]->instr));
         if (--waiter->deps == 0)
            BITSET_SET(l->heads, waiters[i]);
      }
   }

   return t;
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

      /* With latencies, a second time by value: for a memory access */
      unsigned at = s->latencies && is_memory(I) ? s->alloc : 0;
      agx_foreach_ssa_src(I, src)
         t = MAX2(t, ready[at + I->src[src].value]);
      ++t;
      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;

         if (s->latencies) {
            ready[v] = t + result_wait(I);
            ready[s->alloc + v] = ready[v] + (is_memory(I) ? 0 : RAY_ADDRESS_WAIT);
         } else {
            ready[v] = t + (is_texture(s, I) ? PREAMBLE_LATENCY : 0);
         }
      }
   }

   agx_foreach_instr_in_block(block, I) {
      agx_foreach_ssa_dest(I, d) {
         ready[I->dest[d].value] = 0;
         if (s->latencies)
            ready[s->alloc + I->dest[d].value] = 0;
      }
   }

   live_init_block(s, s->live, block);
   signed pressure = live_out_size(block, s->thru, size);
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
   signed base = s->early_tex ? live_out_size(block, s->thru, size) : 0;
   s->pressure = base;

   /* off by a constant, that's ok */
   signed max_pressure = 0;
   pressure = 0;

   struct sched_node **schedule = calloc(nr_ins, sizeof(struct sched_node *));
   nr_ins = 0;

   util_dynarray_clear(&s->arrived);
   for (unsigned i = 0; i < NUM_HEAPS; ++i)
      util_dynarray_clear(&s->heaps[i]);

   list_for_each_entry(struct sched_node, n, &s->dag->heads, dag.link)
      add_candidate(s, n);

   for (struct sched_node *node; (node = choose_instr(s));) {
      signed delta = node->heap >= HEAP_READ
                        ? node->delta
                        : calculate_pressure_delta(node->instr, s->live);
      pressure += delta;
      s->pressure += delta;
      max_pressure = MAX2(pressure, max_pressure);

      schedule[nr_ins++] = node;
      take_candidate(s, node);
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
      signed pressure = live_out_size(block, NULL, size);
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
    * (AGX_G15_LAT=tg's local loads) */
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
         signed pressure = live_out_size(b, NULL, size);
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

/* One of level_try's orders within max halves that takes less than time, into
 * l->best: the first try's, else the fastest. least is level_init's. */
static bool
level_best(struct sched_ctx *s, struct level *l, const uint8_t *size,
           signed max, uint32_t least, uint32_t time)
{
   static const struct {
      uint8_t less;
      unsigned window;
   } tries[] = {{0, ~0}, {16, ~0}, {32, ~0}, {0, 256},
                {16, 256}, {16, 128}, {16, 64}, {16, 32}};
   signed most[ARRAY_SIZE(tries)];
   bool found = false;

   if (least >= time)
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(tries); ++i) {
      unsigned window = MIN2(tries[i].window, l->n);
      bool same = false;

      s->target = max - tries[i].less;

      /* One before chose as this one would */
      for (unsigned j = 0; j < i; ++j) {
         same |= MIN2(tries[j].window, l->n) == window &&
                 tries[j].less <= tries[i].less && most[j] <= s->target;
      }

      most[i] = INT32_MAX;
      if (same)
         continue;

      uint32_t t = level_try(s, l, size, max, window, time, &most[i]);
      if (t < time) {
         found = true;
         time = t;
         SWAP(l->order, l->best);

         if (i == 0)
            break;
      }
   }

   return found;
}

/* The block in the order of level_best where that takes less than time within
 * max halves */
static bool
schedule_by_level(agx_context *ctx, agx_block *block, struct sched_ctx *s,
                  const uint8_t *size, void *memctx,
                  struct sched_node **last_write, signed max, uint32_t time)
{
   struct level *l = s->level;
   unsigned n = 0;

   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      ++n;
   }

   if (n < 2)
      return true;

   /* An instruction takes a cycle at least */
   if (n >= time)
      return false;

   util_dynarray_clear(s->nodes);
   s->dag = create_dag(ctx, block, memctx, last_write, s);

   uint32_t least = level_init(s, l, block, size);
   bool found = level_best(s, l, size, max, least, time);

   /* Apply it, above what create_dag left at the block's end */
   if (found) {
      struct sched_node **nodes = s->nodes->data;

      for (signed i = n - 1; i >= 0; --i) {
         agx_instr *I = nodes[l->best[i]]->instr;
         agx_remove_instruction(I);
         list_add(&I->link, &block->instructions);
      }
   }

   util_dynarray_foreach(&s->readers, struct sched_reader, r) {
      s->first_reader[r->value] = -1;
      l->readers[r->value] = 0;
   }
   util_dynarray_clear(&s->readers);

   return found;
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
      util_dynarray_foreach(&s->readers, struct sched_reader, r)
         s->first_reader[r->value] = -1;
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
         if (ctx->early_own_tier)
            budget = own;
         else
            ctx->early_past_own = true;
      }

      /* AGX_G15_LAT=raylive: what the early issue filled past the allocator's
       * registers gave a kernel that waits for rays a stack */
      ctx->own_fits = early_tex && !over;
      if (ctx->own_fits)
         budget -= ctx->early_less;
   }

   bool thru_arm = early_tex && over && !ctx->is_preamble;
   bool loopthru = thru_arm && (agx_g15_latency() & AGX_G15_LAT_LOOPTHRU);

   /* xthru: also where the peak is within the registers but the allocator's
    * reserve below the table base pairs (16 halves, agx_spill_reserved) takes
    * it past them, so that it spills all the same: 2094's peak is 185 halves,
    * and the allocator spills 10 values at 187 and the 16 */
   bool xthru = early_tex && !ctx->is_preamble && !ctx->early_less &&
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
   util_dynarray_init(&sctx.arrived, memctx);
   for (unsigned i = 0; i < NUM_HEAPS; ++i)
      util_dynarray_init(&sctx.heaps[i], memctx);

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
   bool raylat = early_tex && ctx->key->ray_program && !ctx->ray_unordered &&
                 (agx_g15_latency() & AGX_G15_LAT_RAYLAT);
   signed ray_halfregs =
      RAY_HALFREGS - (ctx->g15_tex_base ? AGX_G15_TEX_BASE_REG + 8 : 0);
   if (plevel || mlevel || raylat)
      sctx.level = level_create(ctx, memctx);

   uint32_t *ready = early_tex && !ctx->is_preamble
                        ? rzalloc_array(memctx, uint32_t,
                                        (raylat ? 2 : 1) * ctx->alloc)
                        : NULL;

   bool ldfree = early_tex && (agx_g15_latency() & AGX_G15_LAT_LDFREE);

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
                * budget's lower tiers. One that takes less at all, within the
                * shader's own tier, was tried (mgain): more frames, and more
                * joules for each */
               schedule_by_level(ctx, block, &sctx, size, memctx, last_write,
                                 max, time - time / 4);

               sctx.nodes = NULL;
            }
         }

         /* AGX_G15_LAT=raylat: last, the order that waits least by the
          * latencies, if it takes less time than this one */
         if (raylat && !xb) {
            signed peak;
            sctx.latencies = true;
            sctx.nodes = &nodes;
            sctx.ldfree = true;
            uint32_t time = block_time(block, &sctx, size, ready, &peak);
            if (time > 1 &&
                schedule_by_level(ctx, block, &sctx, size, memctx, last_write,
                                  ray_halfregs, time)) {
               ctx->ray_ordered = true;
               if (ctx->out)
                  ctx->out->latency_blocks++;
            }
            sctx.nodes = NULL;
            sctx.latencies = false;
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
