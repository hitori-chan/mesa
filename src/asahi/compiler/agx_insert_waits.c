/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"

#define AGX_MAX_PENDING (8)

/*
 * Returns whether an instruction is asynchronous and needs a scoreboard slot
 */
static bool
instr_is_async(agx_instr *I)
{
   return agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;
}

struct slot {
   /* Set of registers this slot is currently writing */
   BITSET_DECLARE(writes, AGX_NUM_REGS);

   /* Number of pending messages on this slot. Must not exceed
    * AGX_MAX_PENDING for correct results.
    */
   uint8_t nr_pending;
};

/*
 * Insert waits within a block to stall after every async instruction. Useful
 * for debugging.
 */
static void
agx_insert_waits_trivial(agx_context *ctx, agx_block *block)
{
   agx_foreach_instr_in_block_safe(block, I) {
      if (instr_is_async(I)) {
         agx_builder b = agx_init_builder(ctx, agx_after_instr(I));
         agx_wait(&b, I->scoreboard);
      }
   }
}

unsigned
agx_num_slots(const agx_context *ctx)
{
   if (ctx->key->dev.gpu_generation < 15 ||
       !(agx_g15_latency() & AGX_G15_LAT_GROUPS))
      return 2;

   /* Spills through the stack registers keep group 5 (A3_SPILL_G) to
    * themselves: a slot fewer, not a fill waiting for a load in flight */
   return ((ctx->stage == MESA_SHADER_FRAGMENT ||
            ctx->stage == MESA_SHADER_COMPUTE ||
            ctx->stage == MESA_SHADER_KERNEL)
              ? 4
              : 3) -
          ctx->g15_st_spills;
}

/*
 * Insert waits within a block, assuming scoreboard slots have already been
 * assigned. This waits for everything at the end of the block, rather than
 * doing something more intelligent/global. This should be optimized.
 *
 * XXX: Do any instructions read their sources asynchronously?
 */
static bool
local_touches(const struct slot *slot, const agx_instr *I)
{
   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(slot->writes, I->src[s].value,
                            agx_index_size_16(I->src[s])))
         return true;
   }

   agx_foreach_dest(I, d) {
      if (I->dest[d].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(slot->writes, I->dest[d].value,
                            agx_index_size_16(I->dest[d])))
         return true;
   }

   return false;
}

/* AGX_G15_LAT=groups, every slot busy: G15 waits for a whole group, so I joins
 * the slot whose first pending reader in the block comes latest (a barrier
 * reads them all, the block's end drains them) */
static unsigned
local_choose(const struct slot *slots, unsigned n, agx_block *block,
             agx_instr *I)
{
   unsigned open = BITFIELD_MASK(n), best = 0, d = 0;
   uint32_t need[AGX_MAX_SLOTS];

   for (unsigned i = 0; i < n; ++i)
      need[i] = UINT32_MAX;

   for (agx_instr *J = list_entry(I->link.next, agx_instr, link);
        open && &J->link != &block->instructions && d < 512;
        J = list_entry(J->link.next, agx_instr, link), ++d) {
      bool all = J->op == AGX_OPCODE_THREADGROUP_BARRIER ||
                 J->op == AGX_OPCODE_MEMORY_BARRIER;

      u_foreach_bit(i, open) {
         if (all || local_touches(&slots[i], J)) {
            need[i] = d;
            open &= ~BITFIELD_BIT(i);
         }
      }
   }

   for (unsigned i = 1; i < n; ++i) {
      if (need[i] > need[best])
         best = i;
   }

   return best;
}

static void
agx_insert_waits_local(agx_context *ctx, agx_block *block)
{
   struct slot slots[AGX_MAX_SLOTS] = {0};
   unsigned n = agx_num_slots(ctx);
   bool choose = ctx->key->dev.gpu_generation >= 15 &&
                 (agx_g15_latency() & AGX_G15_LAT_GROUPS);

   agx_foreach_instr_in_block_safe(block, I) {
      uint8_t wait_mask = 0;

      /* Check for read-after-write */
      agx_foreach_src(I, s) {
         if (I->src[s].type != AGX_INDEX_REGISTER)
            continue;

         unsigned nr_read = agx_index_size_16(I->src[s]);
         for (unsigned slot = 0; slot < n; ++slot) {
            if (BITSET_TEST_COUNT(slots[slot].writes, I->src[s].value, nr_read))
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Check for write-after-write */
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_REGISTER)
            continue;

         unsigned nr_writes = agx_index_size_16(I->dest[d]);
         for (unsigned slot = 0; slot < n; ++slot) {
            if (BITSET_TEST_COUNT(slots[slot].writes, I->dest[d].value,
                                  nr_writes))
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Check for barriers */
      if (I->op == AGX_OPCODE_THREADGROUP_BARRIER ||
          I->op == AGX_OPCODE_MEMORY_BARRIER) {

         for (unsigned slot = 0; slot < n; ++slot) {
            if (slots[slot].nr_pending)
               wait_mask |= BITSET_BIT(slot);
         }
      }

      /* Try to assign a free slot */
      if (instr_is_async(I)) {
         bool found = false;

         for (unsigned slot = 0; slot < n; ++slot) {
            if (slots[slot].nr_pending == 0) {
               I->scoreboard = slot;
               found = true;
               break;
            }
         }

         if (!found && choose)
            I->scoreboard = local_choose(slots, n, block, I);
      }

      /* Check for slot overflow */
      if (instr_is_async(I) &&
          slots[I->scoreboard].nr_pending >= AGX_MAX_PENDING)
         wait_mask |= BITSET_BIT(I->scoreboard);

      /* Insert the appropriate waits, clearing the slots */
      u_foreach_bit(slot, wait_mask) {
         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
         agx_wait(&b, slot);

         BITSET_ZERO(slots[slot].writes);
         slots[slot].nr_pending = 0;
      }

      /* Record access */
      if (instr_is_async(I)) {
         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]))
               continue;

            assert(I->dest[d].type == AGX_INDEX_REGISTER);
            BITSET_SET_COUNT(slots[I->scoreboard].writes, I->dest[d].value,
                             agx_index_size_16(I->dest[d]));
         }

         slots[I->scoreboard].nr_pending++;
      }
   }

   /* If there are outstanding messages, wait for them. We don't do this for the
    * exit block, though, since nothing else will execute in the shader so
    * waiting is pointless.
    */
   if (block != agx_exit_block(ctx)) {
      agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

      for (unsigned slot = 0; slot < n; ++slot) {
         if (slots[slot].nr_pending)
            agx_wait(&b, slot);
      }
   }
}

/*
 * G15 with AGX_G15_LAT=xblock: waits placed across blocks. The block-end drain
 * above waits for every load and texture of a block before its successors run,
 * so a result read in the next block (a loop's loads, a branch's samples) is
 * waited for where the block ends, often an instruction after the load. Here a
 * forward dataflow carries the pending registers of each slot and the number
 * of instructions in flight on it from block to block, and a wait goes only
 *
 * - before the first instruction that reads or writes a pending register,
 * - before a barrier: every instruction of the barrier class (the memory and
 *   image barriers, the pixel fences, get_sr_barrier), a superset of
 *   agx_insert_waits_local's two, since the drain left nothing of an earlier
 *   block in flight at any of them,
 * - before an asynchronous instruction whose slot is full (AGX_MAX_PENDING),
 * - before a stop outside the exit block, for every slot (the drain did);
 *   and at the exit block's logical end, for the slots holding an instruction
 *   issued in another block, so that what can be in flight at a program's end
 *   (a part's end, before the next part's code: agx_fast_link's prolog, main
 *   and epilog, or the sample loop's next pass) is what the drain left: the
 *   exit block's own, every one of them read there (their results are not
 *   dead, agx_dce).
 *
 * A block's in-state is the union of its predecessors' out-states and the
 * layout-previous block's (a SIMD group runs both sides of a branch, one
 * after the other, so the then side's loads are in flight in the else side;
 * agx3_assign_crs's rule), the slots' counts the maximum; the back edges'
 * out-states are iterated to a fixed point. The in-states only grow from one
 * iteration to the next, so the iteration ends (a bounded lattice) whatever the
 * slot choices do; at the fixed point each block's in-state covers what any
 * predecessor can bring, and the last iteration's choices, repeated with the
 * waits inserted, are consistent with it.
 *
 * The jumps agx_opt_jmp_none inserts later (a group with no thread active
 * skips a branch's side) are edges the CFG does not have only for an else: its
 * jump lands at the else's last block's end (its pop_exec), so the state after
 * the else instruction joins that block's out-state. An if's jump lands at its
 * else block, its CFG successor; a break_if's (agx_opt_break_if, from an if
 * whose then block is a lone break and else block a lone pop_exec, neither of
 * which gets a wait here) carries the if block's out-state to the loop's
 * exit, which the break's CFG edge carries already.
 *
 * What else relied on the drain:
 * - a value read in a successor: its first reader there waits (in-state);
 * - phis: agx_ra lowered them to moves at the predecessors' logical ends
 *   before this pass, so the moves are readers here; agx_lower_pseudo's swaps
 *   (xor triples) and moves after this pass read and write the registers the
 *   swap and move did, at the same place;
 * - control flow reading a register (if_icmp's condition) is a reader;
 * - the preamble is a program of its own, with its own exit block;
 * - prolog and epilog parts: as above, nothing issued outside the exit block is
 *   in flight at a program's end, and a program starts with nothing pending,
 *   as with the drain;
 * - agx_pack3's own waits: agx3_assign_crs tracks the coordinate registers per
 *   group with its own dataflow from the waits it finds, agx3_wait_tile_loads
 *   uses group 2 with its own per-block drain, the synchronous loads (ldcf,
 *   local_load, atomics' results) wait for group 2 at once, and
 *   agx3_fold_waits folds a wait into the instruction after it wherever it
 *   stands;
 * - stack and scratch: fills (stack_load) are tracked as loads; spills
 *   (stack_store), device stores and atomics deliver in group 0 or 2 on G15
 *   (a3_mem, a3_stack_mem, a3_atomic), not in the slots' groups 3 and 4, so the
 *   drain's wait for their slot never waited for them: they take no slot here;
 * - no calls: the IR has none.
 *
 * Slot choice: G15 waits for a whole group, so an instruction joins the slot
 * whose first pending reader comes latest (an empty slot first), the one
 * issued into last on a tie; when every slot is full, the one needed first is
 * waited for. The slots are agx_num_slots' (AGX_G15_LAT=groups: 3 or 4).
 */
#define XB_SLOTS     AGX_MAX_SLOTS
#define XB_LOOKAHEAD 512

struct xb_state {
   BITSET_WORD writes[XB_SLOTS][BITSET_WORDS(AGX_NUM_REGS)];
   uint8_t nr[XB_SLOTS];

   /* Slots holding an instruction issued in another block */
   uint8_t outside;
};

/* What G15 delivers in the slot's group: the texture reads, the device loads
 * and the fills */
static bool
xb_async(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_STACK_LOAD:
      return true;
   default:
      return false;
   }
}

/* A tg_fence orders threadgroup memory alone (agx3_wait_tile_loads) */
static bool
xb_barrier(const agx_instr *I)
{
   return agx_opcodes_info[I->op].schedule_class ==
             AGX_SCHEDULE_CLASS_BARRIER &&
          I->op != AGX_OPCODE_TG_FENCE;
}

/* AGX_G15_LAT=xfence: a pixel fence orders pixels, not this thread's reads, so
 * it waits for other blocks' reads alone, as agx_insert_waits_local (its
 * drain ends those; a block's own reads stay in flight across the fence)
 */
static bool
xb_fence(const agx_instr *I)
{
   return (I->op == AGX_OPCODE_WAIT_PIX || I->op == AGX_OPCODE_SIGNAL_PIX) &&
          (agx_g15_latency() & AGX_G15_LAT_XFENCE);
}

static bool
xb_equal(const struct xb_state *a, const struct xb_state *b)
{
   for (unsigned i = 0; i < XB_SLOTS; ++i) {
      if (a->nr[i] != b->nr[i] ||
          !BITSET_EQUAL(a->writes[i], b->writes[i]))
         return false;
   }

   return a->outside == b->outside;
}

static void
xb_union(struct xb_state *d, const struct xb_state *s)
{
   for (unsigned i = 0; i < XB_SLOTS; ++i) {
      BITSET_OR(d->writes[i], d->writes[i], s->writes[i]);
      d->nr[i] = MAX2(d->nr[i], s->nr[i]);
   }

   d->outside |= s->outside;
}

/* Whether I reads or writes a register pending on the slot */
static bool
xb_touches(const struct xb_state *st, unsigned slot, const agx_instr *I)
{
   if (!st->nr[slot])
      return false;

   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(st->writes[slot], I->src[s].value,
                            agx_index_size_16(I->src[s])))
         return true;
   }

   agx_foreach_dest(I, d) {
      if (I->dest[d].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(st->writes[slot], I->dest[d].value,
                            agx_index_size_16(I->dest[d])))
         return true;
   }

   return false;
}

static void
xb_wait(agx_context *ctx, struct xb_state *st, agx_cursor cursor,
        unsigned slot, bool emit)
{
   if (emit) {
      agx_builder b = agx_init_builder(ctx, cursor);
      agx_wait(&b, slot);
   }

   BITSET_ZERO(st->writes[slot]);
   st->nr[slot] = 0;
   st->outside &= ~BITFIELD_BIT(slot);
}

/* The distance to the first instruction after I that needs each slot waited
 * for, UINT32_MAX for none within the block (or the lookahead) */
static void
xb_need(const struct xb_state *st, agx_block *block, agx_instr *I,
        uint32_t need[XB_SLOTS])
{
   unsigned open = 0, d = 0;

   for (unsigned i = 0; i < XB_SLOTS; ++i) {
      need[i] = UINT32_MAX;
      if (st->nr[i])
         open |= BITFIELD_BIT(i);
   }

   for (agx_instr *J = list_entry(I->link.next, agx_instr, link);
        open && &J->link != &block->instructions && d < XB_LOOKAHEAD;
        J = list_entry(J->link.next, agx_instr, link), ++d) {
      bool all = (xb_barrier(J) && !xb_fence(J)) || J->op == AGX_OPCODE_STOP;

      u_foreach_bit(i, open) {
         if (all || (xb_fence(J) && (st->outside & BITFIELD_BIT(i))) ||
             xb_touches(st, i, J)) {
            need[i] = d;
            open &= ~BITFIELD_BIT(i);
         }
      }
   }
}

/* The distance to the first instruction after I that reads or writes I's
 * destination or waits for every slot, as xb_need's, UINT32_MAX for none */
static uint32_t
xb_first_use(agx_block *block, agx_instr *I)
{
   struct xb_state own = {.nr = {1}};
   unsigned d = 0;

   agx_foreach_dest(I, i) {
      if (I->dest[i].type == AGX_INDEX_REGISTER)
         BITSET_SET_COUNT(own.writes[0], I->dest[i].value,
                          agx_index_size_16(I->dest[i]));
   }

   for (agx_instr *J = list_entry(I->link.next, agx_instr, link);
        &J->link != &block->instructions && d < XB_LOOKAHEAD;
        J = list_entry(J->link.next, agx_instr, link), ++d) {
      if ((xb_barrier(J) && !xb_fence(J)) || J->op == AGX_OPCODE_STOP ||
          xb_touches(&own, 0, J))
         return d;
   }

   return UINT32_MAX;
}

static unsigned
xb_choose(agx_context *ctx, struct xb_state *st, agx_block *block,
          agx_instr *I, const unsigned last[XB_SLOTS], bool emit)
{
   uint32_t need[XB_SLOTS];
   xb_need(st, block, I, need);

   uint64_t key[XB_SLOTS];
   unsigned n = agx_num_slots(ctx);
   int best = -1;

   /* AGX_G15_LAT=onegroup: a read whose first reader is the first reader of
    * a slot's pending reads joins that slot (the youngest such), before an
    * empty one: that reader waits for both whichever their groups, and with
    * one group it waits in its own wait field (agx3_fold_waits), not in a
    * wait instruction for two; the empty slot stays for a later read. Apple's
    * code groups reads so: Cyberpunk 2077's compute main 9643e8b8 issues the
    * device load and the threadgroup loads its first fmul reads into group 5
    * (0xbe0), the two texture loads its first fmax reads into group 0
    * (0x1024), and has no wait instruction; Mesa's (bd9701fe) had 7 such
    * waits for two groups. Never later for any read: the slot was waited for
    * at that reader already. */
   if (agx_g15_latency() & AGX_G15_LAT_ONEGROUP) {
      uint32_t own = xb_first_use(block, I);

      for (unsigned i = 0; i < n && own != UINT32_MAX; ++i) {
         if (st->nr[i] && st->nr[i] < AGX_MAX_PENDING && need[i] == own &&
             (best < 0 || last[i] > last[best]))
            best = i;
      }

      if (best >= 0)
         return best;
   }

   /* An empty slot first, then the latest reader, then the youngest */

   for (unsigned i = 0; i < n; ++i) {
      key[i] = st->nr[i] ? need[i] : (uint64_t)UINT32_MAX + 1;

      if (st->nr[i] < AGX_MAX_PENDING &&
          (best < 0 || key[i] > key[best] ||
           (key[i] == key[best] && last[i] > last[best])))
         best = i;
   }

   if (best >= 0)
      return best;

   /* All full: wait for the one needed first */
   unsigned slot = 0;
   for (unsigned i = 1; i < n; ++i) {
      if (need[i] < need[slot])
         slot = i;
   }
   xb_wait(ctx, st, agx_before_instr(I), slot, emit);
   return slot;
}

/* The block's transfer: st is its in-state on entry and its out-state on
 * return. With emit, waits are inserted and slots assigned. An else's state
 * joins skip[] at its target. */
static void
xb_block(agx_context *ctx, agx_block *block, struct xb_state *st,
         struct xb_state *skip, bool emit)
{
   bool exit = block == agx_exit_block(ctx);
   bool ended = false;
   unsigned last[XB_SLOTS] = {0}, seq = 0;

   agx_foreach_instr_in_block_safe(block, I) {
      /* The logical end: the exit block's rule */
      if (!ended && instr_after_logical_end(I)) {
         ended = true;

         if (exit) {
            u_foreach_bit(i, st->outside)
               xb_wait(ctx, st, agx_before_instr(I), i, emit);
         }
      }

      if (I->op == AGX_OPCODE_WAIT) {
         xb_wait(ctx, st, agx_before_instr(I), I->scoreboard, false);
         continue;
      }

      uint8_t wait_mask = 0;
      bool all = (xb_barrier(I) && !xb_fence(I)) ||
                 (I->op == AGX_OPCODE_STOP && !exit);

      for (unsigned i = 0; i < XB_SLOTS; ++i) {
         bool outside = xb_fence(I) && (st->outside & BITFIELD_BIT(i));

         if (st->nr[i] && (all || outside || xb_touches(st, i, I)))
            wait_mask |= BITFIELD_BIT(i);
      }

      u_foreach_bit(i, wait_mask)
         xb_wait(ctx, st, agx_before_instr(I), i, emit);

      if (xb_async(I)) {
         unsigned slot = xb_choose(ctx, st, block, I, last, emit);
         I->scoreboard = slot;
         last[slot] = ++seq;

         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]))
               continue;

            assert(I->dest[d].type == AGX_INDEX_REGISTER);
            BITSET_SET_COUNT(st->writes[slot], I->dest[d].value,
                             agx_index_size_16(I->dest[d]));
         }

         st->nr[slot]++;
      } else if (agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD) {
         /* A store or an atomic: G15 delivers it in group 0 or 2 */
         I->scoreboard = 0;
      }

      /* A group none of whose threads is active skips from the else to its
       * last block's end (agx_opt_jmp_none) */
      if ((I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP) &&
          I == agx_first_instr(block) && I->target)
         xb_union(&skip[I->target->index], st);
   }

   if (!ended && exit) {
      u_foreach_bit(i, st->outside)
         xb_wait(ctx, st, agx_after_block(block), i, emit);
   }
}

static bool
agx_insert_waits_xblock(agx_context *ctx)
{
   unsigned n = ctx->num_blocks;
   struct xb_state *in = calloc(n, sizeof(*in));
   struct xb_state *out = calloc(n, sizeof(*out));
   struct xb_state *skip = calloc(n, sizeof(*skip));
   bool changed = true;
   unsigned iter = 0;

   for (; changed && iter < 64; ++iter) {
      changed = false;
      memset(skip, 0, n * sizeof(*skip));
      agx_block *prev = NULL;

      agx_foreach_block(ctx, block) {
         struct xb_state st = in[block->index];

         if (prev)
            xb_union(&st, &out[prev->index]);

         agx_foreach_predecessor(block, pred)
            xb_union(&st, &out[(*pred)->index]);

         st.outside = 0;
         for (unsigned i = 0; i < XB_SLOTS; ++i) {
            if (st.nr[i])
               st.outside |= BITFIELD_BIT(i);
         }

         if (!xb_equal(&st, &in[block->index])) {
            in[block->index] = st;
            changed = true;
         }

         xb_block(ctx, block, &st, skip, false);
         xb_union(&st, &skip[block->index]);
         out[block->index] = st;
         prev = block;
      }
   }

   if (!changed) {
      memset(skip, 0, n * sizeof(*skip));

      agx_foreach_block(ctx, block) {
         struct xb_state st = in[block->index];
         xb_block(ctx, block, &st, skip, true);
      }
   }

   free(in);
   free(out);
   free(skip);
   return !changed;
}

#ifndef NDEBUG
/*
 * AGX_G15_LAT=check (debug builds): the G15 waits checked, whichever pass
 * placed them, with no slot heuristics: each asynchronous instruction
 * (xb_async) is pending, on its own, from its issue until a wait for its slot,
 * over every path (the same edges as agx_insert_waits_xblock's: the
 * predecessors, the layout-previous block and an else's jump; the union, to a
 * fixed point). An instruction that reads or writes a pending instruction's
 * destination, a barrier or a stop outside the exit block with one pending,
 * one issued in another block still pending at the exit block's logical end,
 * or a slot past AGX_MAX_PENDING (its count the maximum over the paths) fails
 * the compile, as agx_validate does.
 */
struct wc_op {
   agx_instr *I;
   agx_block *block;
   BITSET_DECLARE(regs, AGX_NUM_REGS);
};

struct wc {
   agx_context *ctx;
   struct wc_op *ops;
   unsigned *first, words;
   bool xblock, fail;
};

static void
wc_report(struct wc *c, agx_instr *I, const char *what, unsigned op)
{
   fprintf(stderr, "agx_check_waits: %s (pending: ", what);
   agx_print_instr(c->ops[op].I, stderr);
   fprintf(stderr, ") at ");
   agx_print_instr(I, stderr);
   c->fail = true;
}

static bool
wc_touches(const agx_instr *I, const BITSET_WORD *regs)
{
   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(regs, I->src[s].value,
                            agx_index_size_16(I->src[s])))
         return true;
   }

   agx_foreach_dest(I, d) {
      if (I->dest[d].type == AGX_INDEX_REGISTER &&
          BITSET_TEST_COUNT(regs, I->dest[d].value,
                            agx_index_size_16(I->dest[d])))
         return true;
   }

   return false;
}

/* cur: the pending instructions, then cnt[XB_SLOTS] (the words after them) */
static void
wc_block(struct wc *c, agx_block *block, BITSET_WORD *cur, BITSET_WORD *skip,
         bool report)
{
   BITSET_WORD *cnt = cur + c->words;
   unsigned id = c->first[block->index], nr_ops = c->words * BITSET_WORDBITS;
   bool exit = block == agx_exit_block(c->ctx), ended = false;

   agx_foreach_instr_in_block(block, I) {
      if (!ended && instr_after_logical_end(I)) {
         ended = true;

         unsigned p;
         BITSET_FOREACH_SET(p, cur, nr_ops) {
            if (exit && c->ops[p].block != block && report)
               wc_report(c, I, "in flight at the program's end", p);
         }
      }

      if (I->op == AGX_OPCODE_WAIT) {
         unsigned p;
         BITSET_FOREACH_SET(p, cur, nr_ops) {
            if (c->ops[p].I->scoreboard == I->scoreboard)
               BITSET_CLEAR(cur, p);
         }

         cnt[I->scoreboard] = 0;
         continue;
      }

      /* agx_insert_waits_local waits at two barriers, xblock at all */
      bool all = (I->op == AGX_OPCODE_STOP && !exit) ||
                 (c->xblock ? (xb_barrier(I) && !xb_fence(I))
                            : (I->op == AGX_OPCODE_THREADGROUP_BARRIER ||
                               I->op == AGX_OPCODE_MEMORY_BARRIER));
      unsigned p;
      BITSET_FOREACH_SET(p, cur, nr_ops) {
         if (!report)
            break;
         else if (all || (c->xblock && xb_fence(I) &&
                          c->ops[p].block != block))
            wc_report(c, I, "in flight at a barrier or stop", p);
         else if (wc_touches(I, c->ops[p].regs))
            wc_report(c, I, "a register read or written before its wait", p);
      }

      if (xb_async(I)) {
         assert(c->ops[id].I == I);
         if (++cnt[I->scoreboard] > AGX_MAX_PENDING && report)
            wc_report(c, I, "slot past AGX_MAX_PENDING", id);

         BITSET_SET(cur, id);
         id++;
      }

      if ((I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP) &&
          I == agx_first_instr(block) && I->target) {
         BITSET_WORD *t = skip + I->target->index * (c->words + XB_SLOTS);
         for (unsigned w = 0; w < c->words; ++w)
            t[w] |= cur[w];
         for (unsigned i = 0; i < XB_SLOTS; ++i)
            t[c->words + i] = MAX2(t[c->words + i], cnt[i]);
      }
   }

   if (!ended && exit && report) {
      unsigned p;
      BITSET_FOREACH_SET(p, cur, nr_ops) {
         agx_instr *last = agx_last_instr(block);
         if (c->ops[p].block != block)
            wc_report(c, last ? last : c->ops[p].I,
                      "in flight at the program's end", p);
      }
   }
}

static void
wc_union(BITSET_WORD *d, const BITSET_WORD *s, unsigned words)
{
   for (unsigned w = 0; w < words; ++w)
      d[w] |= s[w];
   for (unsigned i = 0; i < XB_SLOTS; ++i)
      d[words + i] = MAX2(d[words + i], s[words + i]);
}

static void
agx_check_waits(agx_context *ctx, bool xblock)
{
   unsigned nr = 0, n = ctx->num_blocks;
   agx_foreach_instr_global(ctx, I)
      nr += xb_async(I);

   if (!nr)
      return;

   struct wc c = {
      .ctx = ctx,
      .ops = calloc(nr, sizeof(struct wc_op)),
      .first = calloc(n, sizeof(unsigned)),
      .words = BITSET_WORDS(nr),
      .xblock = xblock,
   };

   unsigned id = 0;
   agx_foreach_block(ctx, block) {
      c.first[block->index] = id;

      agx_foreach_instr_in_block(block, I) {
         if (!xb_async(I))
            continue;

         c.ops[id].I = I;
         c.ops[id].block = block;
         agx_foreach_dest(I, d) {
            if (I->dest[d].type == AGX_INDEX_REGISTER)
               BITSET_SET_COUNT(c.ops[id].regs, I->dest[d].value,
                                agx_index_size_16(I->dest[d]));
         }
         id++;
      }
   }

   unsigned stride = c.words + XB_SLOTS;
   BITSET_WORD *in = calloc(n * stride, sizeof(BITSET_WORD));
   BITSET_WORD *out = calloc(n * stride, sizeof(BITSET_WORD));
   BITSET_WORD *skip = calloc(n * stride, sizeof(BITSET_WORD));
   BITSET_WORD *cur = calloc(stride, sizeof(BITSET_WORD));
   bool changed = true;

   while (changed) {
      changed = false;
      memset(skip, 0, n * stride * sizeof(BITSET_WORD));
      agx_block *prev = NULL;

      agx_foreach_block(ctx, block) {
         BITSET_WORD *bin = in + block->index * stride;
         memcpy(cur, bin, stride * sizeof(BITSET_WORD));

         if (prev)
            wc_union(cur, out + prev->index * stride, c.words);

         agx_foreach_predecessor(block, pred)
            wc_union(cur, out + (*pred)->index * stride, c.words);

         if (memcmp(cur, bin, stride * sizeof(BITSET_WORD))) {
            memcpy(bin, cur, stride * sizeof(BITSET_WORD));
            changed = true;
         }

         wc_block(&c, block, cur, skip, false);
         wc_union(cur, skip + block->index * stride, c.words);
         memcpy(out + block->index * stride, cur, stride * sizeof(BITSET_WORD));
         prev = block;
      }
   }

   agx_foreach_block(ctx, block) {
      memcpy(cur, in + block->index * stride, stride * sizeof(BITSET_WORD));
      wc_block(&c, block, cur, skip, true);
   }

   free(in);
   free(out);
   free(skip);
   free(cur);
   free(c.ops);
   free(c.first);

   if (c.fail) {
      agx_print_shader(ctx, stderr);
      exit(1);
   }
}
#endif

/*
 * Assign scoreboard slots to asynchronous instructions and insert waits for the
 * appropriate hazard tracking.
 */
void
agx_insert_waits(agx_context *ctx)
{
   bool xblock = !(agx_compiler_debug & AGX_DBG_WAIT) &&
                 ctx->key->dev.gpu_generation >= 15 &&
                 (agx_g15_latency() & AGX_G15_LAT_XBLOCK) &&
                 agx_insert_waits_xblock(ctx);

   if (!xblock) {
      agx_foreach_block(ctx, block) {
         if (agx_compiler_debug & AGX_DBG_WAIT)
            agx_insert_waits_trivial(ctx, block);
         else
            agx_insert_waits_local(ctx, block);
      }
   }

#ifndef NDEBUG
   if (ctx->key->dev.gpu_generation >= 15 &&
       (agx_g15_latency() & AGX_G15_LAT_CHECK))
      agx_check_waits(ctx, xblock);
#endif
}
