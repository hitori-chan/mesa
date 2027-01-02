/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "util/bitset.h"
#include "util/u_dynarray.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"

/*
 * AGX_G15_LAT=licm: arithmetic a loop does the same in every pass, from values
 * made before it, is done once before it, as far as the registers go.
 *
 * NIR's nir_opt_licm knows no registers: over Cyberpunk 2077's shaders it took
 * 2,800 more spills. Here a loop's values are moved only while the loop's
 * demand, with each moved value held through all of it, stays within what the
 * program has anyway: its own peak or its occupancy tier less the allocator's
 * margin. Where they do not all fit, those that save least for a register stay.
 *
 * What moves is arithmetic on registers, uniforms and constants alone: a lane
 * gets the same bits from it before the loop as in it, whichever lanes run it,
 * and it has no other effect, so neither a discard or a break in the loop nor
 * the helper lanes matter. No derivative, shuffle, ballot, reduction or other
 * read across lanes, no special register, no memory, texture or coverage. Only
 * from the blocks every full pass runs: what an if in the loop may skip stays.
 */

/* What an instruction costs a pass, in issue slots (agx_estimate_cycles), or 0
 * for one that may not move */
static unsigned
move_gain(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_CONVERT:
      return 1;

   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_INTL:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_ROUNDEVEN:
      return 2;

   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_1:
   case AGX_OPCODE_SIN_PT_2:
      return 4;

   default:
      return 0;
   }
}

struct candidate {
   agx_instr *I;
   unsigned gain;

   /* Moves before the loop */
   bool in;
};

struct motion {
   agx_context *ctx;

   /* Each value's registers in halves as agx_ra counts them, its definition's
    * block, and how many sources in the program read it */
   uint8_t *width;
   uint32_t *block;
   uint32_t *reads;

   /* The current loop's: a value's candidate and one, its reads by the loop, by
    * the loop's phis and by the candidates that move */
   uint32_t *candidate;
   uint32_t *loop_reads;
   uint32_t *phi_reads;
   uint32_t *moved_reads;

   /* 1 when it is not live after the loop, 2 when it is, 0 not known yet */
   uint8_t *after;

   /* A value and one that takes a moved value's place, being the same */
   uint32_t *same;

   /* Each block's demand */
   unsigned *demand;

   agx_block **idom;
   struct util_dynarray candidates;
};

static bool
in_loop(const agx_block *header, unsigned last, unsigned index)
{
   return index >= header->index && index <= last;
}

/* Whether a value is live after the loop */
static bool
live_after(agx_context *ctx, const agx_block *header, unsigned last,
           unsigned value)
{
   agx_foreach_block_from(ctx, (agx_block *)header, block) {
      if (block->index > last)
         break;

      agx_foreach_successor(block, succ) {
         if (in_loop(header, last, succ->index))
            continue;

         if (u_sparse_bitset_test(&succ->live_in, value))
            return true;

         /* Read by a phi on the way out */
         agx_foreach_phi_in_block(succ, phi) {
            agx_index src = phi->src[agx_predecessor_index(succ, block)];

            if (src.type == AGX_INDEX_NORMAL && src.value == value)
               return true;
         }
      }
   }

   return false;
}

/* Whether the loop stops holding a value made before it once the candidates
 * that move read it outside: nothing else in the loop reads it, nor anything
 * after */
static bool
released(struct motion *m, const agx_block *header, unsigned last,
         unsigned value)
{
   if (m->loop_reads[value] != m->moved_reads[value])
      return false;

   if (!m->after[value])
      m->after[value] = live_after(m->ctx, header, last, value) ? 2 : 1;

   return m->after[value] == 1;
}

/* Whether the loop holds a candidate's value once it moves: something that does
 * not move reads it */
static bool
held(const struct motion *m, unsigned value)
{
   return m->reads[value] > m->moved_reads[value];
}

/* The first of an instruction's sources that reads its value */
static bool
first_source(const agx_instr *I, unsigned s)
{
   for (unsigned t = 0; t < s; ++t) {
      if (agx_is_equiv(I->src[t], I->src[s]))
         return false;
   }

   return true;
}

static void
set_moves(struct motion *m, struct candidate *c, bool in)
{
   assert(c->in != in);
   c->in = in;

   agx_foreach_ssa_src(c->I, s) {
      m->moved_reads[c->I->src[s].value] += in ? 1 : -1;
   }
}

/* The halves the loop no longer holds when a candidate that nothing which moves
 * reads stays: its value, less the sources it then needs in the loop */
static int
saved_by_staying(struct motion *m, const agx_block *header, unsigned last,
                 struct candidate *c)
{
   unsigned v = c->I->dest[0].value;
   int saved = held(m, v) ? m->width[v] : 0;
   uint8_t before = 0;

   agx_foreach_ssa_src(c->I, s) {
      unsigned u = c->I->src[s].value;
      if (first_source(c->I, s) &&
          (m->candidate[u] ? held(m, u) : !released(m, header, last, u)))
         before |= BITFIELD_BIT(s);
   }

   set_moves(m, c, false);

   agx_foreach_ssa_src(c->I, s) {
      unsigned u = c->I->src[s].value;
      if (first_source(c->I, s) && !(before & BITFIELD_BIT(s)))
         saved -= m->width[u];
   }

   set_moves(m, c, true);
   return saved;
}

static bool
invariant(struct motion *m, const agx_block *header, unsigned last,
          const agx_instr *I)
{
   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_REGISTER || I->src[s].memory)
         return false;
   }

   agx_foreach_ssa_src(I, s) {
      unsigned v = I->src[s].value;

      if (in_loop(header, last, m->block[v]) && !m->candidate[v])
         return false;
   }

   return true;
}

static bool
move_loop(struct motion *m, agx_block *header)
{
   agx_context *ctx = m->ctx;
   agx_block *before = NULL;
   unsigned last = header->index;

   agx_foreach_predecessor(header, pred) {
      if ((*pred)->index >= header->index) {
         last = MAX2(last, (*pred)->index);
      } else if (before) {
         return false;
      } else {
         before = *pred;
      }
   }

   if (!before || (last == header->index && agx_num_predecessors(header) < 2))
      return false;

   /* What agx_nir_remake_past_rays makes again in the loop, a move would hold
    * over the loop's rays */
   if (ctx->out && ctx->out->ray_held) {
      agx_foreach_block_from(ctx, header, block) {
         if (block->index > last)
            break;

         agx_foreach_instr_in_block(block, I) {
            if (I->op == AGX_OPCODE_INTERSECT_RAY ||
                I->op == AGX_OPCODE_CONTINUE_RAY)
               return false;
         }
      }
   }

   /* The blocks of every full pass: those that dominate each back edge */
   unsigned nr = last - header->index + 1;
   uint8_t *full = calloc(nr, 1);
   unsigned back = 0;

   agx_foreach_predecessor(header, pred) {
      if (*pred == before)
         continue;

      ++back;
      for (agx_block *b = *pred;; b = m->idom[b->index]) {
         assert(b && in_loop(header, last, b->index) && "a natural loop");
         full[b->index - header->index]++;
         if (b == header)
            break;
      }
   }

   util_dynarray_clear(&m->candidates);

   agx_foreach_block_from(ctx, header, block) {
      if (block->index > last)
         break;

      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_src(I, s) {
            m->loop_reads[I->src[s].value]++;
            m->phi_reads[I->src[s].value] += I->op == AGX_OPCODE_PHI;
         }

         if (full[block->index - header->index] != back || I->nr_dests != 1 ||
             I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].memory)
            continue;

         unsigned gain = move_gain(I);
         if (!gain || !invariant(m, header, last, I))
            continue;

         struct candidate c = {.I = I, .gain = gain};
         util_dynarray_append(&m->candidates, c);
         m->candidate[I->dest[0].value] =
            util_dynarray_num_elements(&m->candidates, struct candidate);
      }
   }

   free(full);

   /* With all of them out, the loop holds what of them is still read, and not
    * the values they alone read */
   unsigned left = 0;
   int added = 0;

   util_dynarray_foreach(&m->candidates, struct candidate, c) {
      set_moves(m, c, true);
      added += saved_by_staying(m, header, last, c);
      ++left;
   }

   /* A value that only phis read stays, last to first: moved, a copy takes its
    * place on their edge */
   util_dynarray_foreach_reverse(&m->candidates, struct candidate, c) {
      unsigned v = c->I->dest[0].value;

      if (!m->moved_reads[v] && m->loop_reads[v] == m->phi_reads[v]) {
         added -= saved_by_staying(m, header, last, c);
         set_moves(m, c, false);
         --left;
      }
   }

   /* The room in the loop's fullest block: up to the program's own peak, or its
    * occupancy tier less the allocator's margin (early_tex_budget) */
   unsigned most = 0, program = 0;
   for (unsigned i = 0; i < ctx->num_blocks; ++i) {
      program = MAX2(program, m->demand[i]);
      if (in_loop(header, last, i))
         most = MAX2(most, m->demand[i]);
   }

   unsigned tier =
      agx_occupancy_for_register_count(MIN2(ALIGN_POT(program, 8),
                                            AGX_G15_MAX_HALFREGS))
         .max_registers;
   unsigned limit = MAX2(program, MIN2(tier, AGX_G15_MAX_HALFREGS) - 16);

   int room = (int)limit - (int)most;

   while (left && added > 0 && added > room) {
      struct candidate *stay = NULL;
      float most_saved = 0;
      int saved = 0;

      /* The one whose staying saves the most registers for each slot it then
       * costs, though it saves none: another may then */
      util_dynarray_foreach(&m->candidates, struct candidate, c) {
         if (!c->in || m->moved_reads[c->I->dest[0].value])
            continue;

         int s = saved_by_staying(m, header, last, c);

         if (!stay || (float)s / c->gain > most_saved) {
            stay = c;
            most_saved = (float)s / c->gain;
            saved = s;
         }
      }

      assert(stay && "no candidate reads the last one");
      set_moves(m, stay, false);
      added -= saved;
      --left;
   }

   /* Back to no loop, before the instructions move */
   util_dynarray_foreach(&m->candidates, struct candidate, c)
      m->candidate[c->I->dest[0].value] = 0;

   agx_foreach_block_from(ctx, header, block) {
      if (block->index > last)
         break;

      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;

            m->loop_reads[v] = m->phi_reads[v] = m->moved_reads[v] = 0;
            m->after[v] = 0;
         }
      }
   }

   if (left) {
      agx_cursor cursor = agx_after_block_logical(before);
      unsigned widest = 0;
      bool any_same = false;

      util_dynarray_foreach(&m->candidates, struct candidate, c) {
         if (!c->in)
            continue;

         unsigned v = c->I->dest[0].value;
         agx_remove_instruction(c->I);

         agx_foreach_ssa_src(c->I, s) {
            if (m->same[c->I->src[s].value])
               c->I->src[s].value = m->same[c->I->src[s].value] - 1;

            /* It dies elsewhere now, and equal instructions compare equal */
            c->I->src[s].kill = false;
         }

         /* Several blocks may each have made the same constant */
         util_dynarray_foreach(&m->candidates, struct candidate, d) {
            if (d == c)
               break;

            if (d->in && !m->same[d->I->dest[0].value] &&
                agx_instrs_equal(d->I, c->I)) {
               m->same[v] = d->I->dest[0].value + 1;
               m->reads[d->I->dest[0].value] += m->reads[v];
               any_same = true;
               break;
            }
         }

         if (m->same[v]) {
            agx_foreach_ssa_src(c->I, s)
               m->reads[c->I->src[s].value]--;

            continue;
         }

         agx_builder_insert(&cursor, c->I);
         m->block[v] = before->index;
         widest = MAX2(widest, m->width[v]);
      }

      if (any_same) {
         agx_foreach_block_from(ctx, header, block) {
            agx_foreach_instr_in_block(block, I) {
               agx_foreach_ssa_src(I, s) {
                  if (m->same[I->src[s].value])
                     I->src[s].value = m->same[I->src[s].value] - 1;
               }
            }
         }
      }

      for (unsigned i = header->index; i <= last; ++i)
         m->demand[i] = MAX2((int)m->demand[i] + added, 0);

      unsigned out = widest;
      U_SPARSE_BITSET_FOREACH_SET(&before->live_out, v)
         out += m->width[v];

      m->demand[before->index] =
         MAX2(m->demand[before->index], out + MAX2(added, 0));
   }

   return left > 0;
}

/* A block's demand by its live values, as agx_calc_register_demand */
static unsigned
block_demand(struct motion *m, agx_block *block)
{
   int demand = 0;

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      demand += m->width[v];

   int most = demand;

   agx_foreach_instr_in_block_rev(block, I) {
      if (I->op == AGX_OPCODE_PHI)
         break;

      /* A source that dies here is held with the destinations */
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].kill)
            demand += m->width[I->src[s].value];
      }

      most = MAX2(most, demand);

      agx_foreach_ssa_dest(I, d) {
         /* A result nothing reads is live here alone */
         if (m->reads[I->dest[d].value])
            demand -= m->width[I->dest[d].value];
      }
   }

   return most;
}

bool
agx_opt_loop_motion(agx_context *ctx)
{
   if (!ctx->loop_count)
      return false;

   agx_compute_liveness(ctx);

   void *mem = ralloc_context(NULL);
   struct motion m = {
      .ctx = ctx,
      .width = rzalloc_array(mem, uint8_t, ctx->alloc),
      .block = rzalloc_array(mem, uint32_t, ctx->alloc),
      .reads = rzalloc_array(mem, uint32_t, ctx->alloc),
      .candidate = rzalloc_array(mem, uint32_t, ctx->alloc),
      .loop_reads = rzalloc_array(mem, uint32_t, ctx->alloc),
      .phi_reads = rzalloc_array(mem, uint32_t, ctx->alloc),
      .moved_reads = rzalloc_array(mem, uint32_t, ctx->alloc),
      .after = rzalloc_array(mem, uint8_t, ctx->alloc),
      .same = rzalloc_array(mem, uint32_t, ctx->alloc),
      .demand = rzalloc_array(mem, unsigned, ctx->num_blocks),
      .idom = agx_idoms(ctx),
   };
   util_dynarray_init(&m.candidates, mem);

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            unsigned v = I->dest[d].value;
            m.width[v] = util_next_power_of_two(agx_index_size_16(I->dest[d]));
            m.block[v] = block->index;
         }

         agx_foreach_ssa_src(I, s)
            m.reads[I->src[s].value]++;
      }
   }

   /* What agx_ra holds back (reserved_size) */
   unsigned reserved = ctx->g15_tex_base ? AGX_G15_TEX_BASE_REG + 8
                       : ctx->any_quad_divergent_shuffle ? 2
                                                         : 1;
   agx_foreach_block(ctx, block)
      m.demand[block->index] = reserved + block_demand(&m, block);

   /* Not in a program over the registers: what the spiller then stores and
    * loads for one value more in a loop is not counted here. Ray tracing's
    * kernels took 270 instructions more, a loop's work in some up 1 %. */
   unsigned program = 0;
   for (unsigned i = 0; i < ctx->num_blocks; ++i)
      program = MAX2(program, m.demand[i]);

   /* Inner loops first: what leaves one may leave the next */
   bool progress = false;
   if (program <= AGX_G15_MAX_HALFREGS) {
      agx_foreach_block_rev(ctx, header) {
         if (header->loop_header && m.idom[header->index])
            progress |= move_loop(&m, header);
      }
   }

   if (progress) {
      ctx->motion_threads =
         agx_occupancy_for_register_count(program - reserved).max_threads;
   }

   free(m.idom);
   ralloc_free(mem);
   return progress;
}
