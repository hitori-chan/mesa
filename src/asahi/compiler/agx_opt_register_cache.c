/*
 * Copyright 2025 Valve Corporation
 * Copyright 2019-2022 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "shader_enums.h"

static void
postra_liveness_ins(BITSET_WORD *live, agx_instr *I)
{
   agx_foreach_reg_dest(I, d) {
      unsigned reg = I->dest[d].value;
      BITSET_CLEAR_COUNT(live, reg, agx_index_size_16(I->dest[d]));
   }

   agx_foreach_reg_src(I, s) {
      unsigned reg = I->src[s].value;
      BITSET_SET_COUNT(live, reg, agx_index_size_16(I->src[s]));
   }
}

/*
 * Globally, liveness analysis uses a fixed-point algorithm based on a
 * worklist. We initialize a work list with the exit block. We iterate the work
 * list to compute live_in from live_out for each block on the work list,
 * adding the predecessors of the block to the work list if we made progress.
 */
void
agx_compute_postra_liveness(agx_context *ctx)
{
   u_worklist worklist;
   agx_worklist_init(ctx, &worklist);

   agx_foreach_block(ctx, block) {
      BITSET_ZERO(block->reg_live_in);
      BITSET_ZERO(block->reg_live_out);

      agx_worklist_push_tail(&worklist, block);
   }

   while (!u_worklist_is_empty(&worklist)) {
      /* Pop off in reverse order since liveness is backwards */
      agx_block *blk = agx_worklist_pop_tail(&worklist);

      /* Calculate liveness locally */
      agx_foreach_successor(blk, succ) {
         BITSET_OR(blk->reg_live_out, blk->reg_live_out, succ->reg_live_in);
      }

      BITSET_DECLARE(live, AGX_NUM_REGS);
      memcpy(live, blk->reg_live_out, sizeof(live));

      agx_foreach_instr_in_block_rev(blk, ins) {
         postra_liveness_ins(live, ins);
      }

      if (BITSET_EQUAL(blk->reg_live_in, live))
         continue;

      /* We made progress, so we need to reprocess the predecessors */
      memcpy(blk->reg_live_in, live, sizeof(live));
      agx_foreach_predecessor(blk, pred) {
         agx_worklist_push_head(&worklist, *pred);
      }
   }

   u_worklist_fini(&worklist);
}

static bool
writes_reg(const agx_instr *I, unsigned reg)
{
   agx_foreach_reg_dest(I, d) {
      unsigned count = agx_index_size_16(I->dest[d]);

      if (reg >= I->dest[d].value && (reg - I->dest[d].value) < count)
         return true;
   }

   return false;
}

/*
 * G15's operand caches as Apple's compiler models them (libLLVM 32023's
 * agx3-roc-wb-control, sub_22223A92C; G15C runs its write-back cache and
 * operand cache alone): a write-back cache (WB) of 2 sets x 6 ways and an
 * operand cache (ROC) of 6 sets x 3 ways, each entry a 16-bit register half,
 * its set the half's index modulo the sets.
 *
 * The code is walked in layout order across blocks. A read that finds a half
 * sets .cache on the accesses its entry holds (the def or the reads that put
 * it there) and takes the entry. Then a read is put in the WB where every half
 * hit there, else in the ROC, and a def in the WB, unless a half is a last use
 * or overwritten by the instruction; the victims are the entries read
 * farthest ahead (the next read of each half, if by a cache user: else none
 * is put), and a victim's accesses lose their .cache. A wait for a slot
 * issued since the last flush empties both caches. On Apple's code this sets
 * 99.0-99.8 % of its operands' .cache as Apple's does.
 */
#define ROC_NONE UINT32_MAX
#define ROC_OPS  6
#define ROC_MAX  16

struct roc_entry {
   uint32_t nu;
   uint16_t unit;
   uint8_t nr_ops;
   agx_index *ops[ROC_OPS];
};

struct roc_cache {
   unsigned ways, sets;
   bool wb;
   unsigned n[6];
   struct roc_entry e[6][6];
};

struct roc_read {
   uint32_t pos;
   bool user;
};

struct roc_state {
   struct util_dynarray reads[AGX_NUM_REGS];
   unsigned cursor[AGX_NUM_REGS];
};

/* The position of the next read of the half after pos, if by a cache user */
static uint32_t
roc_next(struct roc_state *st, unsigned unit, uint32_t pos)
{
   const struct roc_read *r = util_dynarray_begin(&st->reads[unit]);
   unsigned n = util_dynarray_num_elements(&st->reads[unit], struct roc_read);
   unsigned c = st->cursor[unit];

   while (c < n && r[c].pos <= pos)
      c++;

   st->cursor[unit] = c;
   return (c < n && r[c].user) ? r[c].pos : ROC_NONE;
}

static void
roc_take(struct roc_cache *c, unsigned s, unsigned k)
{
   memmove(&c->e[s][k], &c->e[s][k + 1],
           (c->n[s] - k - 1) * sizeof(struct roc_entry));
   c->n[s]--;
}

static int
roc_find(struct roc_cache *c, unsigned unit)
{
   unsigned s = unit % c->sets;

   for (unsigned k = 0; k < c->n[s]; ++k) {
      if (c->e[s][k].unit == unit)
         return k;
   }

   return -1;
}

/* sub_22223E424: the record's halves [lo, hi) looked up, then put */
static bool
roc_access(struct roc_cache *c, struct roc_state *st, unsigned lo, unsigned hi,
           agx_index **ops, unsigned nr_ops, bool use, bool kept_out,
           uint32_t pos)
{
   bool hit = false, all = true;

   for (unsigned u = lo; u < hi; ++u) {
      int k = roc_find(c, u);

      if (k >= 0) {
         struct roc_entry *e = &c->e[u % c->sets][k];

         for (unsigned o = 0; o < e->nr_ops; ++o) {
            if (!e->ops[o]->discard)
               e->ops[o]->cache = true;
         }

         roc_take(c, u % c->sets, k);
         hit = true;
      } else {
         all = false;
      }
   }

   if (use && (kept_out || !(all || !c->wb)))
      return hit;

   if (hi - lo > ROC_MAX)
      return hit;

   unsigned need[6] = {0};
   uint32_t first[6], nu[ROC_MAX];
   for (unsigned s = 0; s < c->sets; ++s)
      first[s] = ROC_NONE;

   for (unsigned u = lo; u < hi; ++u) {
      unsigned s = u % c->sets;
      nu[u - lo] = roc_next(st, u, pos);
      need[s]++;
      first[s] = MIN2(first[s], nu[u - lo]);
   }

   /* Every set must take the record: a read ahead, room, and a sooner read
    * than the first victim's */
   for (unsigned s = 0; s < c->sets; ++s) {
      if (!need[s])
         continue;

      if (first[s] == ROC_NONE || need[s] > c->ways)
         return hit;

      unsigned keep = c->ways - need[s];
      if (c->n[s] > keep && first[s] >= c->e[s][keep].nu)
         return hit;
   }

   /* The victims' accesses go, every half of them */
   BITSET_DECLARE(gone, AGX_NUM_REGS) = {0};
   for (unsigned s = 0; s < c->sets; ++s) {
      if (!need[s])
         continue;

      for (unsigned k = c->ways - need[s]; k < c->n[s]; ++k) {
         struct roc_entry *e = &c->e[s][k];

         for (unsigned o = 0; o < e->nr_ops; ++o) {
            BITSET_SET_COUNT(gone, e->ops[o]->value,
                             agx_index_size_16(*e->ops[o]));
         }
      }
   }

   unsigned u;
   BITSET_FOREACH_SET(u, gone, AGX_NUM_REGS) {
      int k = roc_find(c, u);
      if (k < 0)
         continue;

      struct roc_entry *e = &c->e[u % c->sets][k];
      for (unsigned o = 0; o < e->nr_ops; ++o)
         e->ops[o]->cache = false;

      roc_take(c, u % c->sets, k);
   }

   for (unsigned u = lo; u < hi; ++u) {
      unsigned s = u % c->sets;
      unsigned j = c->n[s];

      assert(j < c->ways);
      while (j > 0 && c->e[s][j - 1].nu > nu[u - lo])
         j--;

      memmove(&c->e[s][j + 1], &c->e[s][j],
              (c->n[s] - j) * sizeof(struct roc_entry));
      c->n[s]++;

      struct roc_entry *e = &c->e[s][j];
      e->nu = nu[u - lo];
      e->unit = u;
      e->nr_ops = nr_ops;
      memcpy(e->ops, ops, nr_ops * sizeof(ops[0]));
   }

   return hit;
}

/* What G15 delivers in a slot's group (agx_insert_waits's xb_async) */
static bool
roc_async(const agx_instr *I)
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

static int
roc_cmp_src(const void *a, const void *b)
{
   const agx_index *x = *(const agx_index **)a, *y = *(const agx_index **)b;
   return (int)x->value - (int)y->value;
}

static void
agx3_opt_operand_cache(agx_context *ctx)
{
   struct roc_state *st = rzalloc(NULL, struct roc_state);
   for (unsigned u = 0; u < AGX_NUM_REGS; ++u)
      util_dynarray_init(&st->reads[u], st);

   /* Each half's reads, by position */
   uint32_t pos = 0;
   agx_foreach_instr_global(ctx, I) {
      bool user = agx3_takes_cache_hint(I);
      pos++;

      agx_foreach_reg_src(I, s) {
         for (unsigned h = 0; h < agx_index_size_16(I->src[s]); ++h) {
            struct util_dynarray *l = &st->reads[I->src[s].value + h];

            if (!util_dynarray_num_elements(l, struct roc_read) ||
                util_dynarray_top_ptr(l, struct roc_read)->pos != pos)
               util_dynarray_append(l, ((struct roc_read){pos, user}));
         }
      }

      agx_foreach_reg_src(I, s)
         I->src[s].cache = false;
      agx_foreach_reg_dest(I, d)
         I->dest[d].cache = false;
   }

   struct roc_cache wb = {.ways = 6, .sets = 2, .wb = true};
   struct roc_cache roc = {.ways = 3, .sets = 6};
   unsigned pending = 0;
   pos = 0;

   agx_foreach_instr_global(ctx, I) {
      pos++;

      if (I->op == AGX_OPCODE_WAIT && (pending & BITFIELD_BIT(I->scoreboard))) {
         memset(wb.n, 0, sizeof(wb.n));
         memset(roc.n, 0, sizeof(roc.n));
         pending = 0;
      }

      if (roc_async(I))
         pending |= BITFIELD_BIT(I->scoreboard);

      if (!agx3_takes_cache_hint(I))
         continue;

      /* The sources, overlapping ones one record */
      agx_index *srcs[16];
      unsigned nr = 0;
      agx_foreach_reg_src(I, s) {
         if (nr < ARRAY_SIZE(srcs))
            srcs[nr++] = &I->src[s];
      }

      qsort(srcs, nr, sizeof(srcs[0]), roc_cmp_src);

      agx_index *dest = NULL;
      agx_foreach_reg_dest(I, d) {
         dest = &I->dest[d];
         break;
      }

      for (unsigned i = 0; i < nr;) {
         unsigned lo = srcs[i]->value;
         unsigned hi = lo + agx_index_size_16(*srcs[i]);
         unsigned j = i + 1;

         while (j < nr && srcs[j]->value < hi) {
            hi = MAX2(hi, srcs[j]->value + agx_index_size_16(*srcs[j]));
            j++;
         }

         /* A last use or a read of what the instruction overwrites stays out */
         bool out = false;
         for (unsigned k = i; k < j; ++k) {
            out |= srcs[k]->discard;
            out |= dest && dest->value == srcs[k]->value &&
                   dest->size == srcs[k]->size;
         }

         unsigned n = MIN2(j - i, ROC_OPS);
         if (!roc_access(&wb, st, lo, hi, &srcs[i], n, true, out, pos))
            roc_access(&roc, st, lo, hi, &srcs[i], n, true, out, pos);

         i = j;
      }

      if (dest) {
         roc_access(&wb, st, dest->value,
                    dest->value + agx_index_size_16(*dest), &dest, 1, false,
                    false, pos);
      }
   }

   ralloc_free(st);
}

/*
 * Mark last-use sources to allow the hardware to discard from the register
 * cache. Last use information follows immediately from (post-RA) liveness
 * analysis: a register is dead immediately after its last use.
 *
 * Mark cache hints on sources/destinations to encourage the hardware to make
 * better use of the register cache. This is a simple local analysis.
 */
void
agx_opt_register_cache(agx_context *ctx)
{
   /* Analyze the shader globally */
   agx_compute_postra_liveness(ctx);

   /* G15: a last use drops the register of the lanes that run it alone, so a
    * divergent block has them by the same liveness. Apple's code marks one in
    * one side of an if on a register the other side reads (Cyberpunk 2077's
    * lighting shader: r7 and r8 at 0x442, read again at 0x46a). Not r0, which
    * shuffles need from the other lanes too (agx_lower_divergent_shuffle).
    */
   const bool divergent_ok = ctx->key->dev.gpu_generation >= 15 &&
                             !ctx->key->is_helper &&
                             (agx_g15_latency() & AGX_G15_LAT_LASTUSE);

   /* AGX_G15_ROCX: an ALU read in a successor block counts as a later read,
    * so a value read again past its block's end keeps its .cache hint: each
    * block's ALU reads of the registers it has not written before them.
    * The hint never changes a result.
    */
   const unsigned words = BITSET_WORDS(AGX_NUM_REGS);
   BITSET_WORD *upexp = NULL;

   if (agx_g15_roc_across()) {
      upexp = rzalloc_array(NULL, BITSET_WORD, ctx->num_blocks * words);

      agx_foreach_block(ctx, block) {
         BITSET_WORD *in = upexp + block->index * words;
         BITSET_DECLARE(written, AGX_NUM_REGS) = {0};

         agx_foreach_instr_in_block(block, I) {
            if (agx_is_alu(I)) {
               agx_foreach_reg_src(I, s) {
                  unsigned reg = I->src[s].value;

                  for (unsigned h = 0; h < agx_index_size_16(I->src[s]); ++h) {
                     if (!BITSET_TEST(written, reg + h))
                        BITSET_SET(in, reg + h);
                  }
               }
            }

            agx_foreach_reg_dest(I, d) {
               BITSET_SET_COUNT(written, I->dest[d].value,
                                agx_index_size_16(I->dest[d]));
            }
         }
      }
   }

   agx_foreach_block(ctx, block) {
      /* Live-set at each point in the program */
      BITSET_DECLARE(live, AGX_NUM_REGS);
      memcpy(live, block->reg_live_out, sizeof(live));

      /* Set of registers read "soon" by an ALU instruction. These are
       * candidates for the .cache bit.
       */
      BITSET_DECLARE(alu_reads, AGX_NUM_REGS) = {0};

      /* AGX_G15_ROCDIST=N: a hint only for a read at most N instructions
       * ahead, the position counted from the block's end */
      const unsigned dist = agx_g15_roc_dist();
      unsigned at[AGX_NUM_REGS], pos = 0;

      if (upexp) {
         agx_foreach_successor(block, succ) {
            __bitset_or(alu_reads, alu_reads, upexp + succ->index * words,
                        words);
         }

         /* read at the block's end, as far as AGX_G15_ROCDIST counts */
         memset(at, 0, sizeof(at));
      }

      agx_foreach_instr_in_block_rev(block, I) {
         pos++;

         /* agx_opt_break_if moves a break into the block after its if, which is
          * not a predecessor of the loop's end: what the end reads is live here.
          */
         if (I->op == AGX_OPCODE_BREAK_IF_ICMP ||
             I->op == AGX_OPCODE_BREAK_IF_FCMP)
            BITSET_OR(live, live, I->target->reg_live_in);

         agx_foreach_reg_dest(I, d) {
            uint64_t reg = I->dest[d].value;
            unsigned nr = agx_index_size_16(I->dest[d]);

            I->dest[d].cache = BITSET_TEST(alu_reads, I->dest[d].value) &&
                               (!dist || pos - at[reg] <= dist);
            BITSET_CLEAR_COUNT(alu_reads, reg, nr);
         }

         agx_foreach_reg_src(I, s) {
            I->src[s].cache = BITSET_TEST(alu_reads, I->src[s].value) &&
                              (!dist || pos - at[I->src[s].value] <= dist);
         }

         agx_foreach_reg_src(I, s) {
            uint64_t reg = I->src[s].value;
            unsigned nr = agx_index_size_16(I->src[s]);

            /* If the register dead after this instruction, it's the last use.
             * That includes if the register is overwritten this cycle, but that
             * won't show up in the liveness analysis.
             */
            bool lu = !BITSET_TEST_COUNT(live, reg, nr) || writes_reg(I, reg);

            /* Handling divergent blocks would require physical CFG awareness.
             * Just bail for now, skipping this pass won't affect correctness.
             */
            I->src[s].discard =
               lu && (!block->divergent || (divergent_ok && reg >= 2));

            /* Mark any source read by an ALU instruction in the same block as
             * wanting a .cache hint. This is better than just marking
             * everything, although it overly hints for very long blocks and
             * underhints for registers used across block boundaries. It's
             * probably good enough, though, and it's not clear how to do much
             * better given our limited understanding of the hardware.
             */
            if (agx_is_alu(I)) {
               BITSET_SET_COUNT(alu_reads, reg, nr);

               for (unsigned h = 0; h < nr; ++h)
                  at[reg + h] = pos;
            }

            assert(!(I->src[s].discard && I->src[s].cache));
         }

         postra_liveness_ins(live, I);
      }
   }

   ralloc_free(upexp);

   /* AGX_G15_ROCM: the .cache hints by Apple's model of the caches */
   if (ctx->key->dev.gpu_generation >= 15 && agx_g15_roc_model())
      agx3_opt_operand_cache(ctx);
}

/* The opcodes Apple's constant programs write uniforms with (the 8,027 of
 * Cyberpunk 2077's D3DMetal shader cache, macOS 27.2.1, G15C: besides the
 * movs, fmul, fadd, rcp, bfeil, ffma, convert, the bitops, iadd, fmin and
 * fmax, cmpsel, imadd, floor, bfi, exp2, hfma, rsqrt, rint, log2) */
static bool
uniform_dest_op(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_CONVERT:
      return true;
   default:
      return false;
   }
}

static bool
overlaps(agx_index x, enum agx_index_type type, unsigned base, unsigned n)
{
   return x.type == type && x.value < base + n &&
          base < x.value + agx_index_size_16(x);
}

/* Whether I reads or writes the uniform halves [base, base + n) */
static bool
touches_uniform(const agx_instr *I, unsigned base, unsigned n)
{
   if (I->op == AGX_OPCODE_UNIFORM_STORE) {
      unsigned at = I->src[1].value;
      unsigned len = agx_index_size_16(I->src[0]) * util_last_bit(I->mask);

      if (at < base + n && base < at + len)
         return true;
   }

   agx_foreach_src(I, s) {
      if (overlaps(I->src[s], AGX_INDEX_UNIFORM, base, n))
         return true;
   }

   agx_foreach_dest(I, d) {
      if (overlaps(I->dest[d], AGX_INDEX_UNIFORM, base, n))
         return true;
   }

   return false;
}

/* The instruction of S's block that sets the register r S stores, if nothing
 * between reads r or reads or writes the uniform */
static agx_instr *
stored_def(agx_block *block, agx_instr *S, agx_index r)
{
   unsigned n = agx_index_size_16(r);

   if (S->link.prev == &block->instructions)
      return NULL;

   agx_foreach_instr_in_block_from_rev(block, J, agx_prev_op(S)) {
      bool writes = false, reads = false;

      agx_foreach_dest(J, d)
         writes |= overlaps(J->dest[d], AGX_INDEX_REGISTER, r.value, n);

      agx_foreach_src(J, s)
         reads |= overlaps(J->src[s], AGX_INDEX_REGISTER, r.value, n);

      if (writes)
         return J;

      if (reads || touches_uniform(J, S->src[1].value, n))
         return NULL;
   }

   return NULL;
}

/*
 * G15's preamble: an ALU result that only a uniform store reads is written to
 * the uniform by its own instruction, and the store (a mov) is gone, as in
 * Apple's constant programs (fmul u109, fadd u115, rcp u142, cmpsel u255l in
 * Cyberpunk 2077's D3DMetal shader cache, macOS 27.2.1). A store of one 16 or
 * 32-bit value whose register is dead after it, set by an instruction of the
 * same block that nothing between reads, with no read or write of the uniform
 * between; the instruction must pack as it did, one instruction. After RA and
 * the pseudo-ops' lowering, before the register cache's hints.
 */
void
agx_opt_uniform_dest_g15(agx_context *ctx)
{
   agx_compute_postra_liveness(ctx);

   agx_foreach_block(ctx, block) {
      BITSET_DECLARE(live, AGX_NUM_REGS);
      memcpy(live, block->reg_live_out, sizeof(live));

      agx_foreach_instr_in_block_safe_rev(block, S) {
         if (S->op != AGX_OPCODE_UNIFORM_STORE) {
            postra_liveness_ins(live, S);
            continue;
         }

         agx_index r = S->src[0];
         agx_instr *D = NULL;

         if (S->mask == 1 && r.type == AGX_INDEX_REGISTER &&
             (r.size == AGX_SIZE_16 || r.size == AGX_SIZE_32) &&
             S->src[1].type == AGX_INDEX_IMMEDIATE &&
             !BITSET_TEST_COUNT(live, r.value, agx_index_size_16(r)))
            D = stored_def(block, S, r);

         if (D && D->nr_dests == 1 && uniform_dest_op(D->op) &&
             agx_is_equiv(D->dest[0], r) && D->dest[0].size == r.size &&
             !D->g15_cr_dst) {
            agx_index old = D->dest[0];
            unsigned before = agx3_packed_count(D);

            D->dest[0] = agx_uniform(S->src[1].value, r.size);

            if (before >= 1 && agx3_packed_count(D) == before) {
               agx_remove_instruction(S);
               continue;
            }

            D->dest[0] = old;
         }

         postra_liveness_ins(live, S);
      }
   }
}
