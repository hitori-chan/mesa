/*
 * Copyright 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "asahi/lib/agx_abi.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/sparse_bitset.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_qsort.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_opcodes.h"
#include "shader_enums.h"

/* SSA-based register allocator */
struct phi_web_node {
   /* Parent index, or circular for root */
   uint32_t parent;

   /* If root, assigned register, or ~0 if no register assigned. */
   uint16_t reg;
   bool assigned;

   /* Rank, at most log2(n) so need ~5-bits */
   uint8_t rank;
};
static_assert(sizeof(struct phi_web_node) == 8, "packed");

static unsigned
phi_web_find(struct phi_web_node *web, unsigned x)
{
   if (web[x].parent == x) {
      /* Root */
      return x;
   } else {
      /* Search up the tree */
      unsigned root = x;
      while (web[root].parent != root)
         root = web[root].parent;

      /* Compress path. Second pass ensures O(1) memory usage. */
      while (web[x].parent != x) {
         unsigned temp = web[x].parent;
         web[x].parent = root;
         x = temp;
      }

      return root;
   }
}

static void
phi_web_union(struct phi_web_node *web, unsigned x, unsigned y)
{
   x = phi_web_find(web, x);
   y = phi_web_find(web, y);

   if (x == y)
      return;

   /* Union-by-rank: ensure x.rank >= y.rank */
   if (web[x].rank < web[y].rank) {
      SWAP(x, y);
   }

   web[y].parent = x;

   /* Increment rank if necessary */
   if (web[x].rank == web[y].rank) {
      web[x].rank++;
   }
}

struct ra_ctx {
   agx_context *shader;
   agx_block *block;
   agx_instr *instr;
   uint16_t *ssa_to_reg;
   uint8_t *ncomps;
   uint8_t *ncomps_unrounded;
   enum agx_size *sizes;
   enum ra_class *classes;
   BITSET_WORD *visited;
   BITSET_WORD *used_regs[RA_CLASSES];

   /* Were any sources killed early this instruction? We assert this is not true
    * when shuffling.
    */
   bool early_killed;

   /* Maintained while assigning registers. Count of registers required, i.e.
    * the maximum register assigned + 1.
    */
   unsigned *count[RA_CLASSES];

   /* For affinities */
   agx_instr **src_to_collect_phi;
   /* The register each variable was last in, in any block: a hint */
   uint16_t *last_reg;

   /* AGX_G15_SPILL=want, or NULL: the register a variable not yet defined goes
    * to a join in, plus one; how many variables want each register; and the phi
    * defining each variable */
   uint16_t *want;
   uint16_t *wanted;
   agx_instr **phi_def;

   /* AGX_G15_SPILL=pack */
   bool pack;

   /* AGX_G15_LAT=fillearly, or NULL: the last instruction of the block, by its
    * index plus one, that read or wrote each register */
   uint32_t *touched;
   uint32_t tick;
   bool fillearly;

   /* AGX_G15_SPILL=join, or NULL: each block's immediate dominator, by index */
   agx_block **idom;

   struct phi_web_node *phi_web;

   /* If bit i of used_regs is set, and register i is the first consecutive
    * register holding an SSA value, then reg_to_ssa[i] is the SSA index of the
    * value currently in register  i.
    *
    * Only for GPRs. We can add reg classes later if we have a use case.
    */
   uint32_t reg_to_ssa[AGX_NUM_REGS];

   /* Maximum number of registers that RA is allowed to use */
   unsigned bound[RA_CLASSES];

   /* G15: the SSA values read as a texture or sampler index or by a
    * coefficient-register form, which must sit below AGX_G15_TEX_INDEX_REGS,
    * or NULL if the bound is that low anyway
    */
   BITSET_WORD *low_only;

   /* AGX_G15_SPILL=swap: whether a parallel copy may break a cycle through a
    * free register, and the spiller's temporary when there is one
    * (pcopy_reserved_temp), else ~0 */
   bool pcopy_temp;
   unsigned reserved_temp;
};

/* G15 reads a texture or sampler index from a 16-bit register of the low 64
 * (a3_tex_index in agx_pack3.c), so below 128 halves of the 188 it has
 */
#define AGX_G15_TEX_INDEX_REGS (128)

static bool
ra_low_only(struct ra_ctx *rctx, agx_index idx)
{
   return rctx->low_only && idx.type == AGX_INDEX_NORMAL && !idx.memory &&
          BITSET_TEST(rctx->low_only, idx.value);
}

/* The registers SSA value ssa of class cls may take */
static unsigned
ra_bound(struct ra_ctx *rctx, enum ra_class cls, unsigned ssa)
{
   if (cls == RA_GPR && rctx->low_only && BITSET_TEST(rctx->low_only, ssa))
      return MIN2(rctx->bound[cls], AGX_G15_TEX_INDEX_REGS);
   else
      return rctx->bound[cls];
}

/*
 * RA treats the nesting counter, the divergent shuffle temporary, and the
 * spiller temporaries as alive throughout if used anywhere. This could be
 * optimized. Using a single power-of-two reserved region at the start ensures
 * these registers are never shuffled.
 */
static unsigned
reserved_size(agx_context *ctx)
{
   if (ctx->edge_temps)
      return agx_spill_reserved(ctx, false);
   else if (ctx->g15_tex_base)
      return AGX_G15_TEX_BASE_REG + 8;
   else if (ctx->has_spill_pcopy_reserved)
      return 8;
   else if (ctx->any_quad_divergent_shuffle)
      return 2;
   else if (ctx->any_cf)
      return 1;
   else
      return 0;
}

/* The halves of r0 held throughout: the nesting counter's, and the zero of
 * divergent shuffles */
static unsigned
low_held(agx_context *ctx)
{
   return ctx->any_quad_divergent_shuffle ? 2 : ctx->any_cf ? 1 : 0;
}

/* Whether a region of the file holds a register no value may take, so that it
 * is never evicted. Those of AGX_G15_SPILL=edge are r0's halves and the table
 * base pairs (a region of 8), with registers between that values take; else
 * they are one region at the start. */
static bool
region_held(agx_context *ctx, unsigned base, unsigned size)
{
   if (!ctx->edge_temps)
      return base < reserved_size(ctx);

   return base < low_held(ctx) ||
          (ctx->g15_tex_base && base < AGX_G15_TEX_BASE_REG + 8 &&
           base + size > AGX_G15_TEX_BASE_REG);
}

/* AGX_G15_SPILL=swap: a parallel copy breaks a cycle of three or more through
 * a free register (agx_emit_parallel_copies_temp), where one is known: the
 * spiller's temporaries in a shader that spills (r1-r3, reserved by agx_spill
 * for the memory copies, which the parallel copies lower after the
 * registers'), else a pair below the registers counted that holds nothing
 * live and that no copy reads or writes. */
static bool
pcopy_temp_arm(agx_context *ctx)
{
   return ctx->key->dev.gpu_generation >= 15 &&
          (agx_g15_spill() & AGX_G15_SPILL_SWAP);
}

/* r2, the spiller's memory swap temporary, unless a preload puts a value
 * there (a tessellation evaluation shader's coordinates) */
static unsigned
pcopy_reserved_temp(agx_context *ctx)
{
   if (!pcopy_temp_arm(ctx) || !ctx->has_spill_pcopy_reserved ||
       ctx->edge_temps)
      return ~0;

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_PRELOAD &&
          I->src[0].value < 6 &&
          I->src[0].value + agx_size_align_16(I->src[0].size) > 4)
         return ~0;
   }

   return 4;
}

/* The first pair below end that busy and the copies leave free */
static unsigned
pcopy_free_pair(BITSET_WORD *busy, const struct agx_copy *copies,
                unsigned nr, unsigned end)
{
   for (unsigned i = 0; i < nr; ++i) {
      unsigned n = agx_size_align_16(copies[i].src.size);

      if (!copies[i].dest_mem)
         BITSET_SET_COUNT(busy, copies[i].dest, n);

      if (copies[i].src.type == AGX_INDEX_REGISTER && !copies[i].src.memory)
         BITSET_SET_COUNT(busy, copies[i].src.value, n);
   }

   for (unsigned r = 0; r + 2 <= end; r += 2) {
      if (!BITSET_TEST_COUNT(busy, r, 2))
         return r;
   }

   return ~0;
}

UNUSED static void
print_reg_file(struct ra_ctx *rctx, FILE *fp)
{
   unsigned reserved = reserved_size(rctx->shader);

   /* Dump the contents */
   for (unsigned i = reserved; i < rctx->bound[RA_GPR]; ++i) {
      if (BITSET_TEST(rctx->used_regs[RA_GPR], i)) {
         uint32_t ssa = rctx->reg_to_ssa[i];
         unsigned n = rctx->ncomps[ssa];
         fprintf(fp, "h%u...%u: %u\n", i, i + n - 1, ssa);
         i += (n - 1);
      }
   }
   fprintf(fp, "\n");

   /* Dump a visualization of the sizes to understand what live range
    * splitting is up against.
    */
   for (unsigned i = 0; i < rctx->bound[RA_GPR]; ++i) {
      /* Space out 16-bit vec4s */
      if (i && (i % 4) == 0) {
         fprintf(fp, " ");
      }

      if (i < reserved) {
         fprintf(fp, "-");
      } else if (BITSET_TEST(rctx->used_regs[RA_GPR], i)) {
         uint32_t ssa = rctx->reg_to_ssa[i];
         unsigned n = rctx->ncomps[ssa];
         for (unsigned j = 0; j < n; ++j) {
            assert(n < 10);
            fprintf(fp, "%u", n);
         }

         i += (n - 1);
      } else {
         fprintf(fp, ".");
      }
   }
   fprintf(fp, "\n\n");
}

enum agx_size
agx_split_width(const agx_instr *I)
{
   enum agx_size width = ~0;

   agx_foreach_dest(I, d) {
      if (I->dest[d].type == AGX_INDEX_NULL)
         continue;
      else if (width != ~0)
         assert(width == I->dest[d].size);
      else
         width = I->dest[d].size;
   }

   assert(width != ~0 && "should have been DCE'd");
   return width;
}

/*
 * Calculate register demand in 16-bit registers, while gathering widths and
 * classes. Becuase we allocate in SSA, this calculation is exact in
 * linear-time. Depends on liveness information. With least, only the demand of
 * the values at least that wide.
 */
static unsigned
agx_calc_register_demand(agx_context *ctx, bool remat, unsigned least)
{
   /* Print detailed demand calculation, helpful to debug spilling */
   bool debug = false;

   if (debug) {
      agx_print_shader(ctx, stdout);
   }

   uint8_t *widths = calloc(ctx->alloc, sizeof(uint8_t));
   enum ra_class *classes = calloc(ctx->alloc, sizeof(enum ra_class));

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && remat)
         continue;

      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         assert(widths[v] == 0 && "broken SSA");
         /* Round up vectors for easier live range splitting */
         widths[v] = util_next_power_of_two(agx_index_size_16(I->dest[d]));
         classes[v] = ra_class_for_index(I->dest[d]);

         if (widths[v] < least)
            widths[v] = 0;
      }
   }

   /* Calculate demand at the start of each block based on live-in, then update
    * for each instruction processed. Calculate rolling maximum.
    */
   unsigned max_demand = 0;

   agx_foreach_block(ctx, block) {
      unsigned demand = least ? 0 : reserved_size(ctx);

      /* Everything live-in */
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
         if (classes[i] == RA_GPR)
            demand += widths[i];
      }

      max_demand = MAX2(demand, max_demand);

      /* To handle late-kill sources, this counter tracks the number of
       * registers to be freed after 1 extra instruction.
       */
      unsigned late_kill_count = 0;

      if (debug) {
         printf("\n");
      }

      agx_foreach_instr_in_block(block, I) {
         /* Phis happen in parallel and are already accounted for in the live-in
          * set, just skip them so we don't double count.
          */
         if (I->op == AGX_OPCODE_PHI)
            continue;

         if (I->op == AGX_OPCODE_MOV_IMM && remat)
            continue;

         if (debug) {
            printf("%u: ", demand);
            agx_print_instr(I, stdout);
         }

         if (least) {
            /* Not where the fixed registers are */
         } else if (I->op == AGX_OPCODE_PRELOAD) {
            unsigned size = agx_size_align_16(I->src[0].size);
            max_demand = MAX2(max_demand, I->src[0].value + size);
         } else if (I->op == AGX_OPCODE_EXPORT) {
            unsigned size = agx_size_align_16(I->src[0].size);
            max_demand = MAX2(max_demand, I->imm + size);
         }

         /* Handle late-kill registers from last instruction */
         demand -= late_kill_count;
         late_kill_count = 0;

         /* Late-kill sources the first time we see them. This simplifies RA. We
          * could optimize to early-kill in some situations if we wanted.
          */
         agx_foreach_src(I, s) {
            if (!I->src[s].kill)
               continue;
            assert(I->src[s].type == AGX_INDEX_NORMAL);
            if (ra_class_for_index(I->src[s]) != RA_GPR)
               continue;

            bool skip = false;

            for (unsigned backwards = 0; backwards < s; ++backwards) {
               if (agx_is_equiv(I->src[backwards], I->src[s])) {
                  skip = true;
                  break;
               }
            }

            if (!skip)
               late_kill_count += widths[I->src[s].value];
         }

         /* Make destinations live */
         agx_foreach_ssa_dest(I, d) {
            if (ra_class_for_index(I->dest[d]) != RA_GPR)
               continue;

            /* Live range splits allocate at power-of-two granularity. Round up
             * destination sizes (temporarily) to powers-of-two.
             */
            unsigned real_width = widths[I->dest[d].value];
            unsigned pot_width = util_next_power_of_two(real_width);

            demand += pot_width;
            late_kill_count += (pot_width - real_width);
         }

         max_demand = MAX2(demand, max_demand);
      }

      demand -= late_kill_count;
   }

   free(widths);
   free(classes);
   return max_demand;
}

/* The registers of a group of 8 halves that are used, and of the next */
static unsigned
used_group(const BITSET_WORD *used, unsigned group)
{
   unsigned w = group / BITSET_WORDBITS, shift = group % BITSET_WORDBITS;
   unsigned bits = used[w] >> shift;

   if (shift > BITSET_WORDBITS - 16 && w + 1 < BITSET_WORDS(AGX_NUM_REGS))
      bits |= used[w + 1] << (BITSET_WORDBITS - shift);

   return bits & BITFIELD_MASK(16);
}

/* AGX_G15_SPILL=pack: the free registers in the fullest group of 8 halves, of
 * those the ones nothing else wants */
static bool
find_regs_packed(struct ra_ctx *rctx, unsigned count, unsigned align,
                 unsigned bound, unsigned *out)
{
   unsigned best = ~0;

   if (count >= 8)
      return false;

   assert(util_is_power_of_two_nonzero(align));

   for (unsigned group = 0; group + count <= bound; group += 8) {
      unsigned used = used_group(rctx->used_regs[RA_GPR], group);
      unsigned free =
         util_bitcount(~used & BITFIELD_MASK(MIN2(8, bound - group)));

      if (free * 2 >= best)
         continue;

      /* Where count free registers start */
      unsigned taken = used;
      for (unsigned i = 1; i < count; ++i)
         taken |= used >> i;

      unsigned starts =
         ~taken & BITFIELD_MASK(MIN2(8, bound - count - group + 1));

      u_foreach_bit(i, starts) {
         unsigned reg = group + i;
         if (reg & (align - 1))
            continue;

         bool wanted = false;
         for (unsigned c = 0; rctx->wanted && c < count; ++c)
            wanted |= rctx->wanted[reg + c] != 0;

         unsigned score = free * 2 + wanted;

         if (score < best) {
            best = score;
            *out = reg;
         }

         if (!wanted)
            break;
      }
   }

   return best != ~0;
}

static bool
find_regs_simple(struct ra_ctx *rctx, enum ra_class cls, unsigned count,
                 unsigned align, unsigned bound, unsigned *out)
{
   if (rctx->pack && cls == RA_GPR) {
      unsigned used = MAX2(*(rctx->count[cls]), 1);
      unsigned end =
         MIN2(bound, agx_occupancy_for_register_count(used).max_registers);

      if (find_regs_packed(rctx, count, align, MIN2(end, MAX2(used, count)),
                           out))
         return true;
   }

   /* Not a register another value wants, if there is one */
   if (rctx->want && cls == RA_GPR) {
      /* ...nor one that takes threads: the demand is an upper bound */
      unsigned used = MAX2(*(rctx->count[cls]), 1);
      unsigned end =
         MIN2(bound, agx_occupancy_for_register_count(used).max_registers);

      for (unsigned reg = 0; reg + count <= end; reg += align) {
         bool wanted = false;

         for (unsigned i = 0; i < count; ++i)
            wanted |= rctx->wanted[reg + i] != 0;

         if (!wanted && !BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count)) {
            *out = reg;
            return true;
         }
      }
   }

   for (unsigned reg = 0; reg + count <= bound; reg += align) {
      if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count)) {
         *out = reg;
         return true;
      }
   }

   return false;
}

/*
 * Search the register file for the best contiguous aligned region of the given
 * size to evict when shuffling registers. The region must not contain any
 * register marked in the passed bitset.
 *
 * As a hint, this also takes in the set of registers from killed sources passed
 * to this instruction. These should be deprioritized, since they are more
 * expensive to use (extra moves to shuffle the contents away).
 *
 * Precondition: such a region exists.
 *
 * Postcondition: at least one register in the returned region is already free,
 * or (only for a value bound below the register file) the region holds whole
 * values which may move anywhere. *region_size is the region's size, larger
 * than size only when those values are.
 */
static unsigned
find_best_region_to_evict(struct ra_ctx *rctx, unsigned size, unsigned bound,
                          BITSET_WORD *already_evicted, unsigned *region_size)
{
   assert(util_is_power_of_two_or_zero(size) && "precondition");
   /* ...or, AGX_G15_SPILL=top, a region of 8 under a file that ends at a
    * multiple of 4 (agx_g15_file_align) */
   assert(((bound % size) == 0 || (size == 8 && (bound % 4) == 0)) &&
          "register file size must be aligned to the maximum vector size");

   /* Useful for testing RA */
   bool invert = false;

   unsigned best_base = ~0;
   unsigned best_moves = invert ? 0 : ~0;

   *region_size = size;

   for (unsigned base = 0; base + size <= bound; base += size) {
      /* The first k registers are preallocated and unevictable, so must be
       * skipped. By itself, this does not pose a problem. We are allocating n
       * registers, but this region has at most n-k free.  Since there are at
       * least n free registers total, there is at least k free registers
       * outside this region. Choose any such free register. The region
       * containing it has at most n-1 occupied registers. In the worst case,
       * n-k of those registers are are moved to the beginning region and the
       * remaining (n-1)-(n-k) = k-1 registers are moved to the k-1 free
       * registers in other regions, given there are k free registers total.
       * These recursive shuffles work out because everything is power-of-two
       * sized and naturally aligned, so the sizes shuffled are strictly
       * descending. So, we do not need extra registers to handle "single
       * region" unevictability.
       */
      if (region_held(rctx->shader, base, size))
         continue;

      /* Do not evict the same register multiple times. It's not necessary since
       * we're just shuffling, there are enough free registers elsewhere.
       */
      if (BITSET_TEST_COUNT(already_evicted, base, size))
         continue;

      /* Estimate the number of moves required if we pick this region */
      unsigned moves = 0;
      bool any_free = false;

      for (unsigned reg = base; reg < base + size; ++reg) {
         /* We need a move for each blocked register (TODO: we only need a
          * single move for 32-bit pairs, could optimize to use that instead.)
          */
         if (BITSET_TEST(rctx->used_regs[RA_GPR], reg))
            moves++;
         else
            any_free = true;
      }

      /* Pick the region requiring fewest moves as a heuristic. Regions with no
       * free registers are skipped, since the recursive splitting algorithm
       * requires at least one free register.
       */
      if (any_free && ((moves < best_moves) ^ invert)) {
         best_moves = moves;
         best_base = base;
      }
   }

   /* G15: a value bound below the register file may find every register
    * there taken. Take a full region of whole values that may move anywhere:
    * there are enough free registers above for them, as for any region. The
    * values there may be larger than this one: it takes the start of the region
    * and the rest is free for what moves.
    *
    * Or a value of 8 halves finds free ones only in r0's region and past the
    * file's last region of 8 (AGX_G15_SPILL=edge under top): those hold what
    * moves out of a region of smaller values.
    */
   bool top = (bound % size) != 0;

   if (best_base >= bound && (bound < rctx->bound[RA_GPR] || top)) {
      for (unsigned region = size;
           region <= (top ? size : 16) && region <= bound; region *= 2) {
         unsigned base = ~0;

         for (unsigned reg = 0; reg < bound;) {
            /* Free only in a region skipped above */
            if (region_held(rctx->shader, reg, 1) ||
                !BITSET_TEST(rctx->used_regs[RA_GPR], reg)) {
               base = ~0;
               reg++;
               continue;
            }

            unsigned ssa = rctx->reg_to_ssa[reg];
            unsigned end = reg + rctx->ncomps[ssa];

            if ((reg % region) == 0)
               base = reg;

            bool movable = !BITSET_TEST(already_evicted, reg) &&
                           ra_bound(rctx, RA_GPR, ssa) == rctx->bound[RA_GPR] &&
                           !(top && rctx->ncomps[ssa] >= size);

            if (base == ~0 || !movable || end > base + region) {
               base = ~0;
            } else if (end == base + region) {
               *region_size = region;
               return base;
            }

            reg = end;
         }
      }
   }

   assert(best_base < bound &&
          "not enough registers (should have spilled already)");
   return best_base;
}

static void
set_ssa_to_reg(struct ra_ctx *rctx, unsigned ssa, unsigned reg)
{
   enum ra_class cls = rctx->classes[ssa];
   *(rctx->count[cls]) = MAX2(*(rctx->count[cls]), reg + rctx->ncomps[ssa]);

   rctx->ssa_to_reg[ssa] = reg;
   rctx->last_reg[ssa] = reg;

   if (cls == RA_GPR) {
      rctx->reg_to_ssa[reg] = ssa;
   }
}

/*
 * Insert parallel copies to move an SSA variable `var` to a new register
 * `new_reg`. This may require scalarizing.
 */
static void
insert_copy(struct ra_ctx *rctx, struct util_dynarray *copies, unsigned new_reg,
            unsigned var)
{
   enum agx_size size = rctx->sizes[var];
   unsigned align = agx_size_align_16(size);

   for (unsigned i = 0; i < rctx->ncomps[var]; i += align) {
      struct agx_copy copy = {
         .dest = new_reg + i,
         .src = agx_register(rctx->ssa_to_reg[var] + i, size),
      };

      assert((copy.dest % align) == 0 && "new dest must be aligned");
      assert((copy.src.value % align) == 0 && "src must be aligned");
      util_dynarray_append(copies, copy);
   }
}

static unsigned
assign_regs_by_copying(struct ra_ctx *rctx, agx_index dest, const agx_instr *I,
                       struct util_dynarray *copies)
{
   BITSET_DECLARE(clobbered, AGX_NUM_REGS) = {0};
   assert(dest.type == AGX_INDEX_NORMAL);

   /* Initialize the worklist with the variable we're assigning */
   unsigned blocked_vars[16] = {dest.value};
   size_t nr_blocked = 1;

   while (nr_blocked > 0) {
      /* Grab the largest var. TODO: Consider not writing O(N^2) code. */
      uint32_t ssa = ~0, nr = 0, chosen_idx = ~0;
      for (unsigned i = 0; i < nr_blocked; ++i) {
         uint32_t this_ssa = blocked_vars[i];
         uint32_t this_nr = rctx->ncomps[this_ssa];

         if (this_nr > nr) {
            nr = this_nr;
            ssa = this_ssa;
            chosen_idx = i;
         }
      }

      assert(ssa != ~0 && nr > 0 && "must have found something");
      assert(chosen_idx < nr_blocked && "must have found something");

      /* Pop it from the work list by swapping in the last element */
      blocked_vars[chosen_idx] = blocked_vars[--nr_blocked];

      /* We need to shuffle some variables to make room. Look for a range of
       * the register file that is partially blocked.
       */
      unsigned region_size;
      unsigned new_reg = find_best_region_to_evict(
         rctx, nr, ra_bound(rctx, RA_GPR, ssa), clobbered, &region_size);

      /* Blocked registers need to get reassigned. Add them to the worklist. */
      for (unsigned i = 0; i < region_size; ++i) {
         if (BITSET_TEST(rctx->used_regs[RA_GPR], new_reg + i)) {
            unsigned blocked_reg = new_reg + i;
            uint32_t blocked_ssa = rctx->reg_to_ssa[blocked_reg];
            uint32_t blocked_nr = rctx->ncomps[blocked_ssa];

            assert(blocked_nr >= 1 && "must be assigned");

            blocked_vars[nr_blocked++] = blocked_ssa;
            assert(
               rctx->ssa_to_reg[blocked_ssa] == blocked_reg &&
               "variable must start within the range, since vectors are limited");

            for (unsigned j = 0; j < blocked_nr; ++j) {
               assert(
                  BITSET_TEST(rctx->used_regs[RA_GPR], new_reg + i + j) &&
                  "variable is allocated contiguous and vectors are limited, "
                  "so evicted in full");
            }

            /* Skip to the next variable */
            i += blocked_nr - 1;
         }
      }

      /* We are going to allocate to this range, so it is now fully used. Mark
       * it as such so we don't reassign here later. What the variable does not
       * take of a larger region is free.
       */
      BITSET_SET_COUNT(rctx->used_regs[RA_GPR], new_reg, nr);
      if (region_size > nr) {
         BITSET_CLEAR_COUNT(rctx->used_regs[RA_GPR], new_reg + nr,
                            region_size - nr);
      }

      /* The first iteration is special: it is the original allocation of a
       * variable. All subsequent iterations pick a new register for a blocked
       * variable. For those, copy the blocked variable to its new register.
       */
      if (ssa != dest.value) {
         insert_copy(rctx, copies, new_reg, ssa);
      }

      /* Mark down the set of clobbered registers, so that killed sources may be
       * handled correctly later.
       */
      BITSET_SET_COUNT(clobbered, new_reg, nr);

      /* Update bookkeeping for this variable */
      set_ssa_to_reg(rctx, ssa, new_reg);
   }

   return rctx->ssa_to_reg[dest.value];
}

static int
sort_by_size(const void *a_, const void *b_, void *sizes_)
{
   const enum agx_size *sizes = sizes_;
   const unsigned *a = a_, *b = b_;

   return sizes[*b] - sizes[*a];
}

/*
 * When shuffling registers to assign a phi destination, we can't simply insert
 * the required moves before the phi, since phis happen in parallel along the
 * edge. Instead, there are two cases:
 *
 * 1. The source of the copy is the destination of a phi. Since we are
 *    emitting shuffle code, there will be no more reads of that destination
 *    with the old register. Since the phis all happen in parallel and writes
 *    precede reads, there was no previous read of that destination either. So
 *    the old destination is dead. Just replace the phi's destination with the
 *    moves's destination instead.
 *
 * 2. Otherwise, the source of the copy is a live-in value, since it's
 *    live when assigning phis at the start of a block but it is not a phi.
 *    If we move in parallel with the phi, the phi will still read the correct
 *    old register regardless and the destinations can't alias. So, insert a phi
 *    to do the copy in parallel along the incoming edges.
 */
static void
agx_emit_move_before_phi(agx_context *ctx, agx_block *block,
                         struct agx_copy *copy)
{
   assert(!copy->dest_mem && !copy->src.memory && "no memory shuffles");

   /* Look for the phi writing the destination */
   agx_foreach_phi_in_block(block, phi) {
      agx_index dest = phi->dest[0];

      /* A live-in value moved before, by a phi of registers alone: move that */
      if (dest.type == AGX_INDEX_REGISTER) {
         if (!dest.memory && dest.value == copy->src.value) {
            phi->dest[0].value = copy->dest;
            return;
         }

         continue;
      }

      if (!dest.has_reg || dest.memory)
         continue;

      if (agx_is_equiv(agx_as_register(dest), copy->src)) {
         phi->dest[0].reg = copy->dest;
         return;
      }

      /* A vector is copied by its components, the last first: the first moves
       * the phi, and with it the others */
      if (copy->src.value > dest.reg &&
          copy->src.value < dest.reg + agx_index_size_16(dest))
         return;
   }

   /* There wasn't such a phi, so it's live-in. Insert a phi instead. */
   agx_builder b = agx_init_builder(ctx, agx_before_block(block));

   agx_instr *phi = agx_phi_to(&b, agx_register_like(copy->dest, copy->src),
                               agx_num_predecessors(block));
   assert(!copy->src.kill);

   agx_foreach_src(phi, s) {
      phi->src[s] = copy->src;
   }
}

static unsigned
find_regs(struct ra_ctx *rctx, agx_instr *I, unsigned dest_idx, unsigned count,
          unsigned align)
{
   unsigned reg;
   assert(count == align);

   enum ra_class cls = ra_class_for_index(I->dest[dest_idx]);

   if (find_regs_simple(rctx, cls, count, align,
                        ra_bound(rctx, cls, I->dest[dest_idx].value), &reg)) {
      return reg;
   } else {
      assert(!rctx->early_killed && "no live range splits with early kill");
      assert(cls == RA_GPR && "no memory live range splits");

      struct util_dynarray copies = UTIL_DYNARRAY_INIT;

      reg = assign_regs_by_copying(rctx, I->dest[dest_idx], I, &copies);

      /* Insert the necessary copies. Phis need special handling since we can't
       * insert instructions before the phi.
       */
      if (I->op == AGX_OPCODE_PHI) {
         /* Move evicted values before the values taking their registers.
          * Otherwise, a later copy can match a phi we already moved into its
          * source register and move that phi again instead of the evicted one.
          */
         util_dynarray_foreach_reverse(&copies, struct agx_copy, copy) {
            agx_emit_move_before_phi(rctx->shader, rctx->block, copy);
         }
      } else {
         agx_builder b = agx_init_builder(rctx->shader, agx_before_instr(I));
         unsigned nr = util_dynarray_num_elements(&copies, struct agx_copy);
         unsigned temp = rctx->reserved_temp;

         /* What is not marked holds nothing: the late-killed sources are
          * still marked, and no source is killed early here */
         if (rctx->pcopy_temp && temp == ~0) {
            BITSET_DECLARE(busy, AGX_NUM_REGS);
            memcpy(busy, rctx->used_regs[RA_GPR], sizeof(busy));
            temp = pcopy_free_pair(busy, copies.data, nr,
                                   *(rctx->count[RA_GPR]));
         }

         agx_emit_parallel_copies_temp(
            &b, copies.data, nr, rctx->shader->max_used_register_slots, temp);
      }

      util_dynarray_fini(&copies);

      /* assign_regs asserts this is cleared, so clear to be reassigned */
      BITSET_CLEAR_COUNT(rctx->used_regs[cls], reg, count);
      return reg;
   }
}

static uint32_t
search_ssa_to_reg_out(struct ra_ctx *ctx, struct agx_block *blk,
                      enum ra_class cls, unsigned ssa)
{
   for (unsigned reg = 0; reg < ctx->bound[cls]; ++reg) {
      if (blk->reg_to_ssa_out[cls][reg] == ssa)
         return reg;
   }

   UNREACHABLE("variable not defined in block");
}

/*
 * AGX_G15_SPILL=join: the predecessor a join's live-in values take their
 * registers from. Any one predecessor's assignment is valid; the first's (the
 * then side's end) took a value moved inside an if, so every enclosing if's
 * other side and the loop's back edge moved it again. The predecessor that
 * kept the most of them where the join's dominator had them moves each back
 * once, at its own side's end. Cyberpunk 2077's lighting shader moved two
 * values out of a light loop's vector loads' way and back on four sides and
 * the back edge, each light.
 */
static unsigned
join_source(struct ra_ctx *rctx)
{
   agx_block *block = rctx->block;
   unsigned nr_preds = agx_num_predecessors(block);

   if (!rctx->idom || nr_preds < 2 || block->loop_header)
      return 0;

   agx_block *dom = rctx->idom[block->index];
   if (!dom || !dom->reg_to_ssa_out[RA_GPR])
      return 0;

   unsigned from = 0, best = 0;

   agx_foreach_predecessor(block, pred) {
      unsigned kept = 0;

      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
         if (!BITSET_TEST(rctx->visited, i))
            continue;

         enum ra_class cls = rctx->classes[i];
         unsigned reg = search_ssa_to_reg_out(rctx, *pred, cls, i);
         kept += dom->reg_to_ssa_out[cls][reg] == i;
      }

      if (kept > best) {
         best = kept;
         from = agx_predecessor_index(block, *pred);
      }
   }

   return from;
}

/* Each block's immediate dominator (Cooper, Harvey and Kennedy): the blocks are
 * in source order, where a dominator precedes what it dominates */
agx_block **
agx_idoms(agx_context *ctx)
{
   agx_block **idom = calloc(ctx->num_blocks, sizeof(*idom));
   agx_block *start = agx_start_block(ctx);
   idom[start->index] = start;

   for (bool changed = true; changed;) {
      changed = false;

      agx_foreach_block(ctx, block) {
         if (block == start)
            continue;

         agx_block *dom = NULL;

         agx_foreach_predecessor(block, pred) {
            agx_block *p = *pred;
            if (!idom[p->index])
               continue;

            if (!dom) {
               dom = p;
               continue;
            }

            while (dom != p) {
               while (dom->index > p->index)
                  dom = idom[dom->index];
               while (p->index > dom->index)
                  p = idom[p->index];
            }
         }

         if (idom[block->index] != dom) {
            idom[block->index] = dom;
            changed = true;
         }
      }
   }

   return idom;
}

/*
 * Loop over live-in values at the start of the block and mark their registers
 * as in-use. We process blocks in dominance order, so this handles everything
 * but loop headers.
 *
 * For loop headers, this handles the forward edges but not the back edge.
 * However, that's okay: we don't want to reserve the registers that are
 * defined within the loop, because then we'd get a contradiction. Instead we
 * leave them available and then they become fixed points of a sort.
 */
static void
reserve_live_in(struct ra_ctx *rctx)
{
   /* If there are no predecessors, there is nothing live-in */
   unsigned nr_preds = agx_num_predecessors(rctx->block);
   if (nr_preds == 0)
      return;

   agx_builder b =
      agx_init_builder(rctx->shader, agx_before_block(rctx->block));

   unsigned from = join_source(rctx);

   U_SPARSE_BITSET_FOREACH_SET(&rctx->block->live_in, i) {
      /* Skip values defined in loops when processing the loop header */
      if (!BITSET_TEST(rctx->visited, i))
         continue;

      unsigned base;
      enum ra_class cls = rctx->classes[i];
      enum agx_size size = rctx->sizes[i];

      /* We need to use the unrounded channel count, since the extra padding
       * will be uninitialized and would fail RA validation.
       */
      unsigned channels = rctx->ncomps_unrounded[i] / agx_size_align_16(size);

      /* If we split live ranges, the variable might be defined differently at
       * the end of each predecessor. Join them together with a phi inserted at
       * the start of the block.
       */
      if (nr_preds > 1) {
         /* We'll fill in the destination after, to coalesce one of the moves */
         agx_instr *phi = agx_phi_to(&b, agx_null(), nr_preds);

         agx_foreach_predecessor(rctx->block, pred) {
            unsigned pred_idx = agx_predecessor_index(rctx->block, *pred);

            phi->src[pred_idx] = agx_get_vec_index(i, size, channels);
            phi->src[pred_idx].memory = cls == RA_MEM;

            if ((*pred)->reg_to_ssa_out[cls] == NULL) {
               /* If this is a loop header, we don't know where the register
                * will end up. So, we create a phi conservatively but don't fill
                * it in until the end of the loop. Stash in the information
                * we'll need to fill in the real register later.
                */
               assert(rctx->block->loop_header);
            } else {
               /* Otherwise, we can build the phi now */
               phi->src[pred_idx].reg =
                  search_ssa_to_reg_out(rctx, *pred, cls, i);
               phi->src[pred_idx].has_reg = true;
            }
         }

         /* Pick the phi destination to coalesce a move. Predecessor ordering is
          * stable, so this means all live-in values get their registers from a
          * particular predecessor. That means that such a register allocation
          * is valid here, because it was valid in the predecessor.
          */
         assert(phi->src[from].has_reg && "not loop source");
         phi->dest[0] = phi->src[from];
         base = phi->dest[0].reg;
      } else {
         /* If we don't emit a phi, there is already a unique register */
         assert(nr_preds == 1);

         agx_block **pred = util_dynarray_begin(&rctx->block->predecessors);
         /* TODO: Flip logic to eliminate the search */
         base = search_ssa_to_reg_out(rctx, *pred, cls, i);
      }

      set_ssa_to_reg(rctx, i, base);

      for (unsigned j = 0; j < rctx->ncomps[i]; ++j) {
         BITSET_SET(rctx->used_regs[cls], base + j);
      }
   }
}

/* A variable not yet defined ends in a join whose other sources are in reg: keep
 * reg for it, and for what it is merged from before */
static void
want_reg(struct ra_ctx *rctx, agx_index v, unsigned reg, bool moved,
         unsigned depth)
{
   if (!rctx->want || v.type != AGX_INDEX_NORMAL || v.memory ||
       BITSET_TEST(rctx->visited, v.value))
      return;

   unsigned count = rctx->ncomps[v.value];
   if (reg % count || reg + count > rctx->bound[RA_GPR])
      return;

   if (rctx->want[v.value]) {
      if (!moved || rctx->want[v.value] == reg + 1)
         return;

      for (unsigned i = 0; i < count; ++i)
         rctx->wanted[rctx->want[v.value] - 1 + i]--;
   }

   rctx->want[v.value] = reg + 1;

   for (unsigned i = 0; i < count; ++i)
      rctx->wanted[reg + i]++;

   agx_instr *phi = rctx->phi_def[v.value];
   if (phi && depth) {
      agx_foreach_ssa_src(phi, s)
         want_reg(rctx, phi->src[s], reg, moved, depth - 1);
   }
}

static void
assign_regs(struct ra_ctx *rctx, agx_index v, unsigned reg)
{
   enum ra_class cls = ra_class_for_index(v);
   assert(reg < rctx->bound[cls] && "must not overflow register file");
   assert(v.type == AGX_INDEX_NORMAL && "only SSA gets registers allocated");
   set_ssa_to_reg(rctx, v.value, reg);

   assert(!BITSET_TEST(rctx->visited, v.value) && "SSA violated");
   BITSET_SET(rctx->visited, v.value);

   unsigned nr = rctx->ncomps[v.value];
   assert(nr >= 1);
   assert(!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, nr) &&
          "no interference");

   BITSET_SET_COUNT(rctx->used_regs[cls], reg, nr);

   if (rctx->want && rctx->want[v.value]) {
      for (unsigned i = 0; i < nr; ++i)
         rctx->wanted[rctx->want[v.value] - 1 + i]--;

      rctx->want[v.value] = 0;
   }

   /* Where the other sources of the join it goes to should be */
   if (rctx->want && cls == RA_GPR) {
      agx_instr *phi = rctx->src_to_collect_phi[v.value];

      if (phi && phi->op == AGX_OPCODE_PHI && !phi->dest[0].memory) {
         agx_foreach_ssa_src(phi, s)
            want_reg(rctx, phi->src[s], reg, false, 8);
      }
   }

   /* Phi webs need to remember which register they're assigned to */
   struct phi_web_node *node =
      &rctx->phi_web[phi_web_find(rctx->phi_web, v.value)];

   if (!node->assigned) {
      node->reg = reg;
      node->assigned = true;
   }
}

static void
agx_set_sources(struct ra_ctx *rctx, agx_instr *I)
{
   assert(I->op != AGX_OPCODE_PHI);

   agx_foreach_ssa_src(I, s) {
      assert(BITSET_TEST(rctx->visited, I->src[s].value) && "no phis");

      I->src[s].reg = rctx->ssa_to_reg[I->src[s].value];
      I->src[s].has_reg = true;
   }
}

static void
agx_set_dests(struct ra_ctx *rctx, agx_instr *I)
{
   agx_foreach_ssa_dest(I, s) {
      I->dest[s].reg = rctx->ssa_to_reg[I->dest[s].value];
      I->dest[s].has_reg = true;
   }
}

static unsigned
affinity_base_of_collect(struct ra_ctx *rctx, agx_instr *collect, unsigned src)
{
   unsigned src_reg = rctx->ssa_to_reg[collect->src[src].value];
   unsigned src_offset = src * agx_size_align_16(collect->src[src].size);

   if (src_reg >= src_offset)
      return src_reg - src_offset;
   else
      return ~0;
}

static bool
try_coalesce_with(struct ra_ctx *rctx, agx_index ssa, unsigned count,
                  unsigned bound, bool may_be_unvisited, unsigned *out)
{
   assert(ssa.type == AGX_INDEX_NORMAL);
   if (!BITSET_TEST(rctx->visited, ssa.value)) {
      assert(may_be_unvisited);
      return false;
   }

   unsigned base = rctx->ssa_to_reg[ssa.value];
   enum ra_class cls = ra_class_for_index(ssa);

   /* the bound first: past it the used set has no bits */
   if (base + count > bound ||
       BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
      return false;

   assert(base + count <= rctx->bound[cls] && "invariant");
   *out = base;
   return true;
}

/* AGX_G15_SPILL=split */
static bool
ra_split_arm(const agx_context *ctx)
{
   return ctx->key->dev.gpu_generation >= 15 &&
          (agx_g15_spill() & AGX_G15_SPILL_SPLIT);
}

/* AGX_G15_SPILL=phi */
static bool
ra_phi_arm(const agx_context *ctx)
{
   return ctx->key->dev.gpu_generation >= 15 &&
          (agx_g15_spill() & AGX_G15_SPILL_PHI);
}

/* The register most of a phi's sources are in at the ends of their blocks, if it
 * is free: the copies on those edges go away. ssa_to_reg is the block's own and
 * holds no phi source, so this reads what the predecessors left in the phi. */
static bool
pick_phi_reg(struct ra_ctx *rctx, agx_instr *phi, unsigned *out)
{
   agx_index dest = phi->dest[0];
   enum ra_class cls = ra_class_for_index(dest);
   unsigned count = rctx->ncomps[dest.value];
   unsigned bound = ra_bound(rctx, cls, dest.value);
   unsigned best = 0;

   /* Where the phi that takes this one has its other sources, or is: a lesser
    * vote, for a value merged again and again */
   const agx_instr *outer = rctx->src_to_collect_phi[dest.value];
   if (outer && outer->op != AGX_OPCODE_PHI)
      outer = NULL;

   agx_foreach_ssa_src(phi, s) {
      unsigned reg = phi->src[s].reg, votes = 0;

      if (!phi->src[s].has_reg || phi->src[s].memory != dest.memory ||
          reg % count || reg + count > bound ||
          BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count))
         continue;

      agx_foreach_ssa_src(phi, t) {
         votes += 4 * (phi->src[t].has_reg && phi->src[t].reg == reg &&
                       phi->src[t].memory == dest.memory);
      }

      if (outer) {
         agx_foreach_ssa_src(outer, t) {
            unsigned v = outer->src[t].value;
            votes += v != dest.value && BITSET_TEST(rctx->visited, v) &&
                     outer->src[t].memory == dest.memory &&
                     rctx->last_reg[v] == reg;
         }

         votes += outer->dest[0].type == AGX_INDEX_NORMAL &&
                  outer->dest[0].has_reg && outer->dest[0].reg == reg;
      }

      if (votes > best) {
         best = votes;
         *out = reg;
      }
   }

   return best > 0;
}

static unsigned
pick_regs(struct ra_ctx *rctx, agx_instr *I, unsigned d)
{
   agx_index idx = I->dest[d];
   enum ra_class cls = ra_class_for_index(idx);
   assert(idx.type == AGX_INDEX_NORMAL);

   unsigned count = rctx->ncomps[idx.value];
   assert(count >= 1);

   unsigned align = count;
   unsigned bound = ra_bound(rctx, cls, idx.value);

   if (rctx->want && rctx->want[idx.value]) {
      unsigned reg = rctx->want[idx.value] - 1;

      if (reg + count <= bound &&
          !BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count))
         return reg;
   }

   /* Try to allocate entire phi webs compatibly */
   unsigned phi_idx = phi_web_find(rctx->phi_web, idx.value);
   if (rctx->phi_web[phi_idx].assigned) {
      unsigned reg = rctx->phi_web[phi_idx].reg;
      if ((reg % align) == 0 && reg + align < bound &&
          !BITSET_TEST_COUNT(rctx->used_regs[cls], reg, align))
         return reg;
   }

   /* Try to allocate moves compatibly with their sources */
   if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_NORMAL &&
       I->src[0].memory == I->dest[0].memory &&
       I->src[0].size == I->dest[0].size) {

      unsigned out;
      if (try_coalesce_with(rctx, I->src[0], count, bound, false, &out))
         return out;
   }

   /* Try to allocate phis compatibly with their sources */
   if (I->op == AGX_OPCODE_PHI) {
      agx_foreach_ssa_src(I, s) {
         /* Loop headers have phis with a source preceding the definition */
         bool may_be_unvisited = rctx->block->loop_header;

         unsigned out;
         if (try_coalesce_with(rctx, I->src[s], count, bound, may_be_unvisited,
                               &out))
            return out;
      }
   }

   /* Try to allocate collects compatibly with their sources */
   if (I->op == AGX_OPCODE_COLLECT) {
      agx_foreach_ssa_src(I, s) {
         assert(BITSET_TEST(rctx->visited, I->src[s].value) &&
                "registers assigned in an order compatible with dominance "
                "and this is not a phi node, so we have assigned a register");

         unsigned base = affinity_base_of_collect(rctx, I, s);
         if (base >= bound || (base + count) > bound)
            continue;

         /* Unaligned destinations can happen when dest size > src size */
         if (base % align)
            continue;

         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
            return base;
      }
   }

   /* Try to coalesce scalar exports */
   agx_instr *collect_phi = rctx->src_to_collect_phi[idx.value];
   if (collect_phi && collect_phi->op == AGX_OPCODE_EXPORT) {
      unsigned reg = collect_phi->imm;

      if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, align) &&
          (reg % align) == 0 && reg + align <= bound)
         return reg;
   }

   /* Try to coalesce vector exports */
   if (collect_phi && collect_phi->op == AGX_OPCODE_SPLIT) {
      if (collect_phi->dest[0].type == AGX_INDEX_NORMAL) {
         agx_instr *exp = rctx->src_to_collect_phi[collect_phi->dest[0].value];
         if (exp && exp->op == AGX_OPCODE_EXPORT) {
            unsigned reg = exp->imm;

            if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, align) &&
                (reg % align) == 0 && reg + align <= bound)
               return reg;
         }
      }
   }

   /* G15: a vector split into a join's sources goes where the join's other
    * sources are, each component at its own offset from the vector's base */
   if (collect_phi && collect_phi->op == AGX_OPCODE_SPLIT &&
       ra_split_arm(rctx->shader)) {
      unsigned width = agx_size_align_16(agx_split_width(collect_phi));

      agx_foreach_ssa_dest(collect_phi, s) {
         unsigned v = collect_phi->dest[s].value;
         unsigned web = phi_web_find(rctx->phi_web, v);
         unsigned reg;

         if (rctx->want && rctx->want[v])
            reg = rctx->want[v] - 1;
         else if (rctx->phi_web[web].assigned)
            reg = rctx->phi_web[web].reg;
         else
            continue;

         if (reg < s * width)
            continue;

         unsigned base = reg - s * width;
         if ((base % align) == 0 && base + count <= bound &&
             !BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
            return base;
      }
   }

   /* Try to allocate sources of collects contiguously */
   if (collect_phi && collect_phi->op == AGX_OPCODE_COLLECT) {
      agx_instr *collect = collect_phi;

      assert(count == align && "collect sources are scalar");

      /* Find our offset in the collect. If our source is repeated in the
       * collect, this may not be unique. We arbitrarily choose the first.
       */
      unsigned our_source = ~0;
      agx_foreach_ssa_src(collect, s) {
         if (agx_is_equiv(collect->src[s], idx)) {
            our_source = s;
            break;
         }
      }

      assert(our_source < collect->nr_srcs && "source must be in the collect");

      /* See if we can allocate compatibly with any source of the collect */
      agx_foreach_ssa_src(collect, s) {
         if (!BITSET_TEST(rctx->visited, collect->src[s].value))
            continue;

         /* Determine where the collect should start relative to the source */
         unsigned base = affinity_base_of_collect(rctx, collect, s);
         if (base >= bound)
            continue;

         unsigned our_reg = base + (our_source * align);

         /* Don't allocate past the end of the register file */
         if ((our_reg + align) > bound)
            continue;

         /* If those registers are free, then choose them */
         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], our_reg, align))
            return our_reg;
      }

      unsigned collect_align = rctx->ncomps[collect->dest[0].value];
      unsigned offset = our_source * align;

      /* Prefer ranges of the register file that leave room for all sources of
       * the collect contiguously.
       */
      for (unsigned base = 0; base + (collect->nr_srcs * align) <= bound;
           base += collect_align) {
         if (!BITSET_TEST_COUNT(rctx->used_regs[cls], base,
                                collect->nr_srcs * align))
            return base + offset;
      }

      /* Try to respect the alignment requirement of the collect destination,
       * which may be greater than the sources (e.g. pack_64_2x32_split). Look
       * for a register for the source such that the collect base is aligned.
       */
      if (collect_align > align) {
         for (unsigned reg = offset; reg + collect_align <= bound;
              reg += collect_align) {
            if (!BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count))
               return reg;
         }
      }
   }

   /* Try to allocate phi sources compatibly with their phis */
   if (collect_phi && collect_phi->op == AGX_OPCODE_PHI) {
      agx_instr *phi = collect_phi;
      unsigned out;

      agx_foreach_ssa_src(phi, s) {
         if (try_coalesce_with(rctx, phi->src[s], count, bound, true, &out))
            return out;
      }

      /* A source of another block, where it last was */
      if (ra_phi_arm(rctx->shader)) {
         agx_foreach_ssa_src(phi, s) {
            unsigned v = phi->src[s].value, base = rctx->last_reg[v];

            if (BITSET_TEST(rctx->visited, v) && v != idx.value &&
                phi->src[s].memory == idx.memory && base % align == 0 &&
                base + count <= bound &&
                !BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
               return base;
         }
      }

      /* If we're in a loop, we may have already allocated the phi. Try that. */
      if (phi->dest[0].has_reg) {
         unsigned base = phi->dest[0].reg;

         if (base + count <= bound &&
             !BITSET_TEST_COUNT(rctx->used_regs[cls], base, count))
            return base;
      }
   }

   /* AGX_G15_LAT=fillearly: a fill takes the free register its block left
    * untouched the longest, so agx_opt_hoist_fills can issue it that far ahead
    * of its reader; within the registers the shader already holds a thread's
    * share of, as find_regs_simple, so no thread is lost */
   if (rctx->touched && cls == RA_GPR && I->op == AGX_OPCODE_MOV &&
       I->src[0].memory && !I->dest[0].memory) {
      unsigned used = MAX2(*(rctx->count[cls]), 1);
      unsigned end =
         MIN2(bound, agx_occupancy_for_register_count(used).max_registers);
      unsigned best = ~0u;
      uint32_t best_t = UINT32_MAX;

      for (unsigned reg = 0; reg + count <= end; reg += align) {
         if (BITSET_TEST_COUNT(rctx->used_regs[cls], reg, count))
            continue;

         bool wanted = false;
         uint32_t t = 0;

         for (unsigned i = 0; i < count; ++i) {
            wanted |= rctx->wanted && rctx->wanted[reg + i];
            t = MAX2(t, rctx->touched[reg + i]);
         }

         if (!wanted && t < best_t) {
            best_t = t;
            best = reg;
         }
      }

      if (best != ~0u)
         return best;
   }

   /* Default to any contiguous sequence of registers */
   return find_regs(rctx, I, d, count, align);
}

/* AGX_G15_LAT=fillearly: the registers of I's assigned values are touched now */
static void
touch_value(struct ra_ctx *rctx, agx_index v)
{
   if (ra_class_for_index(v) != RA_GPR || !BITSET_TEST(rctx->visited, v.value))
      return;

   unsigned r = rctx->ssa_to_reg[v.value], n = rctx->ncomps[v.value];

   for (unsigned i = 0; i < n && r + i < AGX_NUM_REGS; ++i)
      rctx->touched[r + i] = rctx->tick;
}

static void
touch_regs(struct ra_ctx *rctx, const agx_instr *I)
{
   if (!rctx->touched)
      return;

   agx_foreach_ssa_src(I, s)
      touch_value(rctx, I->src[s]);

   agx_foreach_ssa_dest(I, d)
      touch_value(rctx, I->dest[d]);
}

static void
kill_source(struct ra_ctx *rctx, const agx_instr *I, unsigned s)
{
   enum ra_class cls = ra_class_for_index(I->src[s]);
   unsigned reg = rctx->ssa_to_reg[I->src[s].value];
   unsigned count = rctx->ncomps[I->src[s].value];

   assert(I->op != AGX_OPCODE_PHI && "phis don't use .kill");
   assert(count >= 1);

   BITSET_CLEAR_COUNT(rctx->used_regs[cls], reg, count);
}

static void
try_kill_early_sources(struct ra_ctx *rctx, const agx_instr *I,
                       unsigned first_source, unsigned last_source,
                       unsigned region_end, unsigned region_base)
{
   unsigned dest_size = util_next_power_of_two(rctx->ncomps[I->dest[0].value]);
   unsigned dest_end = region_base + dest_size;

   /* We can only early-kill a region if we can trivially allocate the
    * destination to it. That way we never shuffle killed sources.
    *
    * To ensure that, the region must be aligned and cover the destination,
    * within the destination's bound: past a file that ends at a multiple of 4
    * (agx_g15_file_align), the registers read as free.
    */
   if (region_base == region_end ||
       dest_end > ra_bound(rctx, RA_GPR, I->dest[0].value) ||
       (rctx->ssa_to_reg[I->src[first_source].value] & (dest_size - 1)) ||
       ((region_end < dest_end) && dest_end <= AGX_NUM_REGS &&
        BITSET_TEST_RANGE(rctx->used_regs[RA_GPR], region_end, dest_end - 1)))
      return;

   for (unsigned s = first_source; s <= last_source; ++s) {
      if (I->src[s].kill && !I->src[s].memory) {
         kill_source(rctx, I, s);
         rctx->early_killed = true;
         I->src[s].kill = false;
      }
   }
}

/* Whether a split's destinations may take its killed source's registers */
static bool
split_in_place_fits(struct ra_ctx *rctx, const agx_instr *I)
{
   unsigned reg = rctx->ssa_to_reg[I->src[0].value];
   unsigned width = agx_size_align_16(agx_split_width(I));

   agx_foreach_ssa_dest(I, d) {
      if (reg + (d + 1) * width > ra_bound(rctx, RA_GPR, I->dest[d].value))
         return false;
   }

   return true;
}

/** Assign registers to SSA values in a block. */

static void
agx_ra_assign_local(struct ra_ctx *rctx)
{
   BITSET_DECLARE(used_regs_gpr, AGX_NUM_REGS) = {0};
   uint32_t *used_regs_mem = BITSET_CALLOC(rctx->bound[RA_MEM]);
   uint16_t *ssa_to_reg = calloc(rctx->shader->alloc, sizeof(uint16_t));

   agx_block *block = rctx->block;
   rctx->used_regs[RA_GPR] = used_regs_gpr;
   rctx->used_regs[RA_MEM] = used_regs_mem;
   rctx->ssa_to_reg = ssa_to_reg;

   reserve_live_in(rctx);

   /* Force the nesting counter r0l live throughout shaders using control flow.
    * This could be optimized (sync with agx_calc_register_demand).
    */
   if (rctx->shader->any_cf)
      BITSET_SET(used_regs_gpr, 0);

   /* Force the zero r0h live throughout shaders using divergent shuffles. */
   if (rctx->shader->any_quad_divergent_shuffle) {
      assert(rctx->shader->any_cf);
      BITSET_SET(used_regs_gpr, 1);
   }

   /* Reserve bottom registers as temporaries for parallel copy lowering */
   if (rctx->shader->has_spill_pcopy_reserved && !rctx->shader->edge_temps) {
      BITSET_SET_COUNT(used_regs_gpr, 0, 8);
   }

   /* G15: reserve the texture and sampler table base pairs, past those */
   if (rctx->shader->g15_tex_base) {
      BITSET_SET_COUNT(used_regs_gpr, AGX_G15_TEX_BASE_REG, 8);
   }

   /* The phis that take a source's register first, so that another phi does not
    * take it as any free one */
   if (ra_phi_arm(rctx->shader)) {
      agx_foreach_phi_in_block(block, phi) {
         unsigned reg;

         if (phi->dest[0].type == AGX_INDEX_NORMAL && !phi->dest[0].has_reg &&
             pick_phi_reg(rctx, phi, &reg)) {
            assign_regs(rctx, phi->dest[0], reg);
            agx_set_dests(rctx, phi);
         }
      }
   }

   /* AGX_G15_LAT=fillearly */
   uint32_t touched[AGX_NUM_REGS] = {0};
   agx_instr *prev = NULL;
   rctx->touched = rctx->fillearly ? touched : NULL;
   rctx->tick = 1;

   agx_foreach_instr_in_block(block, I) {
      rctx->instr = I;

      /* The instruction before, whose values all have registers now */
      if (prev)
         touch_regs(rctx, prev);
      prev = I;
      rctx->tick++;

      /* Optimization: if a split contains the last use of a vector, the split
       * can be removed by assigning the destinations overlapping the source.
       */
      if (I->op == AGX_OPCODE_SPLIT && I->src[0].kill &&
          split_in_place_fits(rctx, I)) {
         assert(ra_class_for_index(I->src[0]) == RA_GPR);
         unsigned reg = ssa_to_reg[I->src[0].value];
         unsigned width = agx_size_align_16(agx_split_width(I));

         agx_foreach_dest(I, d) {
            assert(ra_class_for_index(I->dest[0]) == RA_GPR);

            /* Free up the source */
            unsigned offset_reg = reg + (d * width);
            BITSET_CLEAR_COUNT(used_regs_gpr, offset_reg, width);

            /* Assign the destination where the source was */
            if (!agx_is_null(I->dest[d]))
               assign_regs(rctx, I->dest[d], offset_reg);
         }

         unsigned trail = rctx->ncomps[I->src[0].value] - (I->nr_dests * width);
         BITSET_CLEAR_COUNT(used_regs_gpr, reg + (I->nr_dests * width), trail);

         agx_set_sources(rctx, I);
         agx_set_dests(rctx, I);
         continue;
      } else if (I->op == AGX_OPCODE_PRELOAD) {
         /* We must coalesce all preload moves */
         assert(I->dest[0].size == I->src[0].size);
         assert(I->src[0].type == AGX_INDEX_REGISTER);

         /* r1l specifically is a preloaded register. It is reserved during
          * demand calculations to ensure we don't need live range shuffling of
          * spilling temporaries. But we can still preload to it. So if it's
          * reserved, just free it. It'll be fine.
          */
         if (I->src[0].value == 2) {
            BITSET_CLEAR(rctx->used_regs[RA_GPR], 2);
         }

         assign_regs(rctx, I->dest[0], I->src[0].value);
         agx_set_dests(rctx, I);
         continue;
      }

      /* Search for regions of contiguous killed sources to early-kill. G15
       * packs an iter at coordinates as one iter per channel, each reading the
       * coordinates, so its destination must not take their register.
       */
      rctx->early_killed = false;

      bool iter_per_channel = I->op == AGX_OPCODE_ITER &&
                              I->interpolation == AGX_INTERPOLATION_COORDS &&
                              I->channels > 1;

      if (I->nr_dests == 1 && !ra_low_only(rctx, I->dest[0]) &&
          !iter_per_channel) {
         unsigned first_src = 0;
         unsigned end = 0;
         unsigned start = 0;

         agx_foreach_ssa_src(I, s) {
            if (I->src[s].kill && !I->src[s].memory) {
               unsigned reg = rctx->ssa_to_reg[I->src[s].value];

               if (start == end || end != reg) {
                  try_kill_early_sources(rctx, I, first_src, s, end, start);
                  first_src = s;
                  start = reg;
               }

               end = reg + rctx->ncomps[I->src[s].value];
            }
         }

         try_kill_early_sources(rctx, I, first_src, I->nr_srcs - 1, end, start);
      }

      /* Next, assign destinations one at a time. This is always legal
       * because of the SSA form.
       */
      agx_foreach_ssa_dest(I, d) {
         if (I->op == AGX_OPCODE_PHI && I->dest[d].has_reg)
            continue;

         assign_regs(rctx, I->dest[d], pick_regs(rctx, I, d));
      }

      /* A loop's phi: what comes round the loop goes where it is */
      if (rctx->want && I->op == AGX_OPCODE_PHI && !I->dest[0].memory &&
          I->dest[0].type == AGX_INDEX_NORMAL) {
         agx_foreach_ssa_src(I, s)
            want_reg(rctx, I->src[s], rctx->ssa_to_reg[I->dest[0].value], true,
                     8);
      }

      /* Free late-killed sources */
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].kill) {
            kill_source(rctx, I, s);
         }
      }

      /* Phi sources are special. Set in the corresponding predecessors */
      if (I->op != AGX_OPCODE_PHI)
         agx_set_sources(rctx, I);

      agx_set_dests(rctx, I);
   }

   for (unsigned i = 0; i < RA_CLASSES; ++i) {
      block->reg_to_ssa_out[i] =
         malloc(rctx->bound[i] * sizeof(*block->reg_to_ssa_out[i]));

      /* Initialize with sentinel so we don't have unused regs mapping to r0 */
      memset(block->reg_to_ssa_out[i], 0xFF,
             rctx->bound[i] * sizeof(*block->reg_to_ssa_out[i]));
   }

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
      block->reg_to_ssa_out[rctx->classes[i]][rctx->ssa_to_reg[i]] = i;
   }

   /* Also set the sources for the phis in our successors, since that logically
    * happens now (given the possibility of live range splits, etc)
    */
   agx_foreach_successor(block, succ) {
      unsigned pred_idx = agx_predecessor_index(succ, block);

      agx_foreach_phi_in_block(succ, phi) {
         if (phi->src[pred_idx].type == AGX_INDEX_NORMAL &&
             !phi->src[pred_idx].has_reg) {
            /* This source needs a fixup */
            unsigned value = phi->src[pred_idx].value;
            phi->src[pred_idx].reg = rctx->ssa_to_reg[value];
            phi->src[pred_idx].has_reg = true;

            if (rctx->want && !phi->src[pred_idx].memory &&
                !phi->dest[0].memory && phi->dest[0].type == AGX_INDEX_NORMAL &&
                !phi->dest[0].has_reg) {
               agx_foreach_ssa_src(phi, s)
                  want_reg(rctx, phi->src[s], phi->src[pred_idx].reg, true, 8);
            }
         }
      }
   }

   free(rctx->ssa_to_reg);
   free(rctx->used_regs[RA_MEM]);
   rctx->touched = NULL;
}

/* The registers no value may take, in a set */
static void
mark_held(agx_context *ctx, BITSET_WORD *busy)
{
   unsigned low = ctx->edge_temps ? low_held(ctx) : reserved_size(ctx);

   if (low)
      BITSET_SET_COUNT(busy, 0, low);
   if (ctx->g15_tex_base)
      BITSET_SET_COUNT(busy, AGX_G15_TEX_BASE_REG, 8);
}

/* The registers the copies between slots go through: none, one for a copy from
 * a slot or of a constant, two where the slots' copies have a cycle */
static unsigned
memory_copy_temps(const struct agx_copy *copies, unsigned nr, unsigned nr_slots)
{
   unsigned need = 0;
   uint32_t *from = malloc(nr_slots * sizeof(*from));
   uint32_t *seen = calloc(nr_slots, sizeof(*seen));
   memset(from, 0xff, nr_slots * sizeof(*from));

   for (unsigned i = 0; i < nr; ++i) {
      agx_index src = copies[i].src;

      if (!src.memory) {
         if (src.type != AGX_INDEX_REGISTER)
            need = 1;
         continue;
      }

      if (src.value == copies[i].dest)
         continue;

      need = 1;
      /* a 16-bit value's copy moves its word (agx_emit_memory_copies) */
      for (unsigned h = 0; h < MAX2(agx_size_align_16(src.size), 2); ++h)
         from[copies[i].dest + h] = src.value + h;
   }

   for (unsigned s = 0; s < nr_slots && need == 1; ++s) {
      uint32_t at = s;

      while (at != ~0u && from[at] != ~0u && !seen[at]) {
         seen[at] = s + 1;
         at = from[at];
      }

      /* back on this walk's own path */
      if (at != ~0u && from[at] != ~0u && seen[at] == s + 1)
         need = 2;
   }

   free(from);
   free(seen);
   return need;
}

/*
 * AGX_G15_SPILL=edge: an edge's copies, the registers' then the slots'. A copy
 * from slot to slot goes through a register, which agx_spill used to hold back
 * all over the program (r1, and r2 and r3 for a swap), though only the edges
 * into a join that spilled phis meet at need one. After the registers' copies
 * what lives is what the join takes: its phis, one for each value live into
 * it, and values live there that have none. A pair of halves they leave free
 * serves, first one the program uses anyway. With none, a pair is
 * saved to a slot of its own around the copies.
 */
static void
emit_edge_copies(agx_context *ctx, agx_builder *b, agx_block *block,
                 agx_block *succ, struct agx_copy *copies, unsigned nr,
                 const uint8_t *ncomps, unsigned bound, unsigned cycle_temp)
{
   struct agx_copy *mem = calloc(nr, sizeof(*mem));
   unsigned nr_regs = 0, nr_mem = 0;

   BITSET_DECLARE(busy, AGX_NUM_REGS) = {0};
   mark_held(ctx, busy);

   for (unsigned i = 0; i < nr; ++i) {
      if (copies[i].dest_mem) {
         /* A slot's source is no register, which the first copies may write */
         assert(copies[i].src.memory ||
                copies[i].src.type != AGX_INDEX_REGISTER);
         mem[nr_mem++] = copies[i];
      } else {
         BITSET_SET_COUNT(busy, copies[i].dest,
                          agx_size_align_16(copies[i].src.size));
         copies[nr_regs++] = copies[i];
      }
   }

   agx_emit_parallel_copies_temp(b, copies, nr_regs,
                                 ctx->max_used_register_slots, cycle_temp);

   /* AGX_G15_SPILL=immonce: a constant that a register takes on this edge goes
    * to the slots from there */
   agx_index *constant = calloc(nr, sizeof(*constant));

   for (unsigned i = 0;
        i < nr_mem && (agx_g15_spill() & AGX_G15_SPILL_IMMONCE); ++i) {
      agx_index src = constant[i] = mem[i].src;

      for (unsigned j = 0; j < nr_regs && !src.memory; ++j) {
         if (copies[j].src.type == src.type &&
             copies[j].src.value == src.value &&
             copies[j].src.size == src.size) {
            mem[i].src = agx_register(copies[j].dest, src.size);
            break;
         }
      }
   }

   for (unsigned r = 0; r < bound; ++r) {
      uint32_t v = block->reg_to_ssa_out[RA_GPR][r];
      if (v != ~0u && u_sparse_bitset_test(&succ->live_in, v))
         BITSET_SET_COUNT(busy, r, MIN2(ncomps[v], AGX_NUM_REGS - r));
   }

   /* What the block's branch reads after the copies */
   agx_foreach_instr_in_block_rev(block, I) {
      if (!instr_after_logical_end(I))
         break;

      agx_foreach_src(I, s) {
         if (I->src[s].type == AGX_INDEX_REGISTER && !I->src[s].memory)
            BITSET_SET_COUNT(busy, I->src[s].value,
                             agx_index_size_16(I->src[s]));
      }
   }

   unsigned need =
      memory_copy_temps(mem, nr_mem, ctx->max_used_register_slots);
   unsigned temp[2] = {~0, ~0}, slot[2] = {~0, ~0};
   unsigned used = MIN2(ctx->max_reg + 1, bound);

   for (unsigned i = 0; i < need; ++i) {
      temp[i] = pcopy_free_pair(busy, NULL, 0, used);
      if (temp[i] == ~0)
         temp[i] = pcopy_free_pair(busy, NULL, 0, bound);

      if (temp[i] == ~0) {
         /* Any pair but those held and the other one */
         BITSET_DECLARE(held, AGX_NUM_REGS) = {0};
         mark_held(ctx, held);
         if (i)
            BITSET_SET_COUNT(held, temp[0], 2);

         temp[i] = pcopy_free_pair(held, NULL, 0, bound);
         assert(temp[i] != ~0 && "the file is wider than what is held");

         slot[i] = ctx->edge_save_slot + 2 * i;
         ctx->scratch_size_B =
            MAX2(ctx->scratch_size_B, ctx->spill_base_B + (slot[i] + 2) * 2);
         agx_mov_to(b, agx_memory_register(slot[i], AGX_SIZE_32),
                    agx_register(temp[i], AGX_SIZE_32));

         /* The copies write the pair before the constants' turn: what was to
          * be read there comes from the constant itself */
         for (unsigned j = 0; j < nr_mem; ++j) {
            if (mem[j].src.type == AGX_INDEX_REGISTER && !mem[j].src.memory &&
                mem[j].src.value < temp[i] + 2 &&
                mem[j].src.value + agx_size_align_16(mem[j].src.size) >
                   temp[i])
               mem[j].src = constant[j];
         }
      }

      BITSET_SET_COUNT(busy, temp[i], 2);
      ctx->max_reg = MAX2(ctx->max_reg, temp[i] + 1);
   }

   agx_emit_memory_copies(b, mem, nr_mem, ctx->max_used_register_slots,
                          (unsigned[3]){temp[0], temp[0], temp[1]});

   for (unsigned i = 0; i < need; ++i) {
      if (slot[i] != ~0) {
         agx_mov_to(b, agx_register(temp[i], AGX_SIZE_32),
                    agx_memory_register(slot[i], AGX_SIZE_32));
      }
   }

   free(constant);
   free(mem);
}

/*
 * Lower phis to parallel copies at the logical end of a given block. If a block
 * needs parallel copies inserted, a successor of the block has a phi node. To
 * have a (nontrivial) phi node, a block must have multiple predecessors. So the
 * edge from the block to the successor (with phi) is not the only edge entering
 * the successor. Because the control flow graph has no critical edges, this
 * edge must therefore be the only edge leaving the block, so the block must
 * have only a single successor.
 */
static void
agx_insert_parallel_copies(agx_context *ctx, agx_block *block,
                           const uint8_t *ncomps, unsigned bound,
                           unsigned reserved_temp)
{
   bool any_succ = false;
   unsigned nr_phi = 0;

   /* Phi nodes logically happen on the control flow edge, so parallel copies
    * are added at the end of the predecessor */
   agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

   agx_foreach_successor(block, succ) {
      assert(nr_phi == 0 && "control flow graph has a critical edge");

      agx_foreach_phi_in_block(succ, phi) {
         assert(!any_succ && "control flow graph has a critical edge");
         nr_phi += agx_channels(phi->dest[0]);
      }

      any_succ = true;

      /* Nothing to do if there are no phi nodes */
      if (nr_phi == 0)
         continue;

      unsigned pred_index = agx_predecessor_index(succ, block);

      /* Create a parallel copy lowering all the phi nodes */
      struct agx_copy *copies = calloc(sizeof(*copies), nr_phi);

      unsigned i = 0;

      agx_foreach_phi_in_block(succ, phi) {
         agx_index dest = phi->dest[0];
         agx_index src = phi->src[pred_index];

         /* Not read past this edge */
         if (src.type == AGX_INDEX_UNDEF)
            continue;

         if (src.type == AGX_INDEX_IMMEDIATE)
            src.size = dest.size;

         assert(dest.type == AGX_INDEX_REGISTER);
         assert(dest.size == src.size);

         /* Scalarize the phi, since the parallel copy lowering doesn't handle
          * vector phis. While we scalarize phis in NIR, we can generate vector
          * phis from spilling so must take care.
          */
         for (unsigned c = 0; c < agx_channels(phi->dest[0]); ++c) {
            agx_index src_ = src;
            unsigned offs = c * agx_size_align_16(src.size);

            if (src.type != AGX_INDEX_IMMEDIATE) {
               assert(src.type == AGX_INDEX_UNIFORM ||
                      src.type == AGX_INDEX_REGISTER);
               src_.value += offs;
               src_.channels_m1 = 1 - 1;
            }

            assert(i < nr_phi);
            copies[i++] = (struct agx_copy){
               .dest = dest.value + offs,
               .dest_mem = dest.memory,
               .src = src_,
            };
         }
      }

      /* The block's last values are its live-out ones (reg_to_ssa_out) */
      unsigned temp = reserved_temp;

      if (pcopy_temp_arm(ctx) && temp == ~0) {
         BITSET_DECLARE(busy, AGX_NUM_REGS) = {0};
         mark_held(ctx, busy);

         unsigned end = MIN2(ctx->max_reg + 1, bound);

         for (unsigned r = 0; r < end; ++r) {
            uint32_t v = block->reg_to_ssa_out[RA_GPR][r];
            if (v != ~0u)
               BITSET_SET_COUNT(busy, r, MIN2(ncomps[v], AGX_NUM_REGS - r));
         }

         temp = pcopy_free_pair(busy, copies, i, end);
      }

      if (ctx->edge_temps) {
         emit_edge_copies(ctx, &b, block, succ, copies, i, ncomps, bound,
                          temp);
      } else {
         agx_emit_parallel_copies_temp(&b, copies, i,
                                       ctx->max_used_register_slots, temp);
      }

      free(copies);
   }
}

/*
 * A main fragment shader's colours, under float_colour_exports, stay where the
 * allocator left them and the epilog reads them there (colour_src): a general
 * or a uniform register. An immediate is copied to its export register, or
 * past every channel left in place when that one is taken. Only when every
 * export is a colour's: r0-r3 hold the others' (and a sample loop's counter,
 * which hk_shader.c leaves out).
 */
static bool
float_colour_exports(agx_context *ctx, BITSET_WORD *held)
{
   if (ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       !ctx->key->fs.float_colour_exports)
      return false;

   agx_foreach_instr_in_block(agx_exit_block(ctx), I) {
      if (I->op == AGX_OPCODE_EXPORT && I->imm < AGX_ABI_FOUT_COLOUR(0))
         return false;
   }

   agx_foreach_instr_in_block(agx_exit_block(ctx), I) {
      if (I->op != AGX_OPCODE_EXPORT)
         continue;

      unsigned size = agx_size_align_16(I->src[0].size);
      unsigned stride = size;
      unsigned rel = I->imm - AGX_ABI_FOUT_COLOUR(0);
      unsigned ch = 4 * (rel / 8) + (rel % 8) / stride;
      assert(ch < ARRAY_SIZE(ctx->out->colour_src));

      if (I->src[0].type == AGX_INDEX_REGISTER) {
         ctx->out->colour_src[ch] = AGX_COLOUR_SRC_REG | I->src[0].value;
         BITSET_SET_COUNT(held, I->src[0].value, size);
      } else if (I->src[0].type == AGX_INDEX_UNIFORM) {
         ctx->out->colour_src[ch] = AGX_COLOUR_SRC_UNIFORM | I->src[0].value;
      }
   }

   return true;
}

static void
lower_exports(agx_context *ctx)
{
   struct agx_copy copies[AGX_NUM_REGS];
   unsigned nr = 0;
   agx_block *block = agx_exit_block(ctx);
   BITSET_DECLARE(held, AGX_NUM_REGS) = {0};
   bool floating = float_colour_exports(ctx, held);

   agx_foreach_instr_in_block_safe(block, I) {
      if (I->op != AGX_OPCODE_EXPORT)
         continue;

      assert(agx_channels(I->src[0]) == 1 && "scalarized in frontend");
      assert(nr < ARRAY_SIZE(copies));

      unsigned size = agx_size_align_16(I->src[0].size);

      if (floating) {
         unsigned rel = I->imm - AGX_ABI_FOUT_COLOUR(0);
         unsigned ch = 4 * (rel / 8) + (rel % 8) / size;

         /* Left in place: nothing to copy. The export stays, the value's last
          * use, so that no instruction before it ends the value. */
         if (ctx->out->colour_src[ch] != AGX_COLOUR_SRC_ABI)
            continue;

         /* Copied: to its export register unless a channel left in place
          * holds it, else to the first free register past r3 */
         unsigned dest = I->imm;
         if (BITSET_TEST_RANGE(held, dest, dest + size - 1)) {
            for (dest = 8; dest + size <= AGX_NUM_REGS; dest += size) {
               if (!BITSET_TEST_RANGE(held, dest, dest + size - 1))
                  break;
            }

            assert(dest + size <= AGX_NUM_REGS);
            ctx->out->colour_src[ch] = AGX_COLOUR_SRC_REG | dest;
         }

         BITSET_SET_COUNT(held, dest, size);
         I->imm = dest;
      }

      copies[nr++] = (struct agx_copy){
         .dest = I->imm,
         .src = I->src[0],
      };

      /* The export itself is now trivial, reflect that for correct last-use
       * tracking later.
       */
      I->src[0] = agx_register_like(I->imm, I->src[0]);

      /* We cannot use fewer registers than we export */
      ctx->max_reg =
         MAX2(ctx->max_reg, I->imm + agx_size_align_16(I->src[0].size));
   }

   agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));
   agx_emit_parallel_copies(&b, copies, nr, ctx->max_used_register_slots);
}

/* G15: the register file ends at AGX_G15_MAX_HALFREGS (or at AGX_G15_MAX_REG),
 * past any preloaded or exported register, rounded down to a multiple of the
 * widest vector and of 8 halves, as the register file must be
 * (reg_file_alignment in agx_ra) */
DEBUG_GET_ONCE_NUM_OPTION(agx_g15_max_reg, "AGX_G15_MAX_REG", 0)

/* G15's register file holds 1024 threads at 96 registers (0x60000 B, by its
 * driver's OMU cost): Apple's compiler bounds a program at 96 registers
 * whatever its threadgroup size, and where G13's driver derives a kernel's
 * thread limit from its registers (the occupancy table), G15's takes 1024.
 * AGX_G15_WG_CAP=0 drops G13's bound by the workgroup size likewise (not
 * verified on the hardware). */
DEBUG_GET_ONCE_BOOL_OPTION(agx_g15_wg_cap, "AGX_G15_WG_CAP", true)

/* AGX_G15_MAX_REG, 0 for none: in the drivers' cache keys
 * (agx_g15_latency_key) */
unsigned
agx_g15_max_reg(void)
{
   return debug_get_option_agx_g15_max_reg();
}

bool
agx_g15_wg_cap(void)
{
   return debug_get_option_agx_g15_wg_cap();
}

/* Whether a value must sit below AGX_G15_TEX_INDEX_REGS: rcp_cf's and
 * fmul_cf's operands, and a texture's or sampler's index in a register
 * (low_only in agx_ra) */
static bool
agx_g15_any_low_only(agx_context *ctx)
{
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_RCP_CF || I->op == AGX_OPCODE_FMUL_CF)
         return true;

      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
          I->op != AGX_OPCODE_TEXTURE_LOAD && I->op != AGX_OPCODE_IMAGE_LOAD)
         continue;

      for (unsigned s = 3; s <= 4; ++s) {
         if (I->src[s].type == AGX_INDEX_NORMAL)
            return true;
      }
   }

   return false;
}

/* G15, AGX_G15_SPILL=top: the alignment the register file's end needs. Live
 * range splitting (find_best_region_to_evict) takes a region of the value's
 * size with a register free and moves what is there elsewhere. Where the
 * widest value is 8 halves, a region of 8 with a register free holds values
 * of 4 halves or fewer, and a file that ends at a multiple of 4 is whole
 * regions of 4 for them: the last 4 halves, never a region of 8, still take
 * what moves. So such a file may end at a multiple of 4.
 *
 * Unless a value is bound below the file: its region may hold a larger value
 * (the fallback in find_best_region_to_evict), which then needs a region of
 * its own size after smaller ones have taken parts of the last ones free.
 * Elden Ring: a texture index of 2 halves took r64-r65 and moved a 4-half
 * source, whose only regions with a register free, r64-r67 and the last 4
 * halves, each had 2 halves just taken. */
static unsigned
agx_g15_file_align(agx_context *ctx, unsigned max_ncomps)
{
   bool top = ctx->key->dev.gpu_generation >= 15 &&
              (agx_g15_spill() & AGX_G15_SPILL_TOP);
   if (!top || max_ncomps != 8 || agx_g15_any_low_only(ctx))
      return max_ncomps;

   return 4;
}

static unsigned
agx_g15_max_regs(agx_context *ctx)
{
   unsigned halfregs = AGX_G15_MAX_HALFREGS;
   unsigned max_ncomps = 8;

   unsigned max_reg = agx_g15_max_reg();
   if (max_reg)
      halfregs = MIN2(2 * (max_reg + 1), AGX_NUM_REGS);

   unsigned fixed = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_PRELOAD) {
         unsigned size = agx_size_align_16(I->src[0].size);
         fixed = MAX2(fixed, I->src[0].value + size);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         unsigned size = agx_size_align_16(I->src[0].size);
         fixed = MAX2(fixed, I->imm + size);
      }

      agx_foreach_ssa_dest(I, d) {
         unsigned n = util_next_power_of_two(agx_index_size_16(I->dest[d]));
         max_ncomps = MAX2(max_ncomps, n);
      }
   }

   return MAX2(ROUND_DOWN_TO(halfregs, agx_g15_file_align(ctx, max_ncomps)),
               ALIGN_POT(fixed, max_ncomps));
}

/* Whether an export before I in its run of exports reads v */
static bool
agx_exported_before(agx_block *block, agx_instr *I, agx_index v)
{
   agx_instr *first = agx_first_instr(block);

   while (I != first) {
      I = agx_prev_op(I);

      if (I->op != AGX_OPCODE_EXPORT)
         return false;
      else if (agx_is_equiv(I->src[0], v))
         return true;
   }

   return false;
}

/*
 * The most registers one instruction's operands hold at once, as
 * agx_calc_register_demand counts them: its sources, each once, live until
 * after it, beside its destinations, each rounded up to a power of two. The
 * spiller keeps them all in registers (limit() makes room for the sources,
 * then for the destinations), so it can bring the demand no lower than this
 * past the registers it holds back. A run of exports counts as one
 * instruction: they happen in parallel, and the spiller reloads all their
 * sources before the first (agx_before_instr_logical).
 */
static unsigned
agx_max_operand_demand(agx_context *ctx)
{
   uint8_t *widths = calloc(ctx->alloc, sizeof(uint8_t));
   unsigned max = 0;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         widths[I->dest[d].value] =
            util_next_power_of_two(agx_index_size_16(I->dest[d]));
      }
   }

   agx_foreach_block(ctx, block) {
      unsigned exported = 0;

      agx_foreach_instr_in_block(block, I) {
         /* A phi's sources are read on the edges, its destination live-in */
         if (I->op == AGX_OPCODE_PHI)
            continue;

         if (I->op == AGX_OPCODE_EXPORT) {
            if (I->src[0].type == AGX_INDEX_NORMAL &&
                !agx_exported_before(block, I, I->src[0]))
               exported += widths[I->src[0].value];

            max = MAX2(max, exported);
            continue;
         }

         unsigned n = 0;
         exported = 0;

         agx_foreach_ssa_src(I, s) {
            bool dupe = false;

            for (unsigned t = 0; t < s; ++t)
               dupe |= agx_is_equiv(I->src[t], I->src[s]);

            if (!dupe)
               n += widths[I->src[s].value];
         }

         agx_foreach_ssa_dest(I, d)
            n += widths[I->dest[d].value];

         max = MAX2(max, n);
      }
   }

   free(widths);
   return max;
}

void
agx_ra(agx_context *ctx)
{
   bool g15 = ctx->key->dev.gpu_generation >= 15;

   /* G15 spills to the thread-private stack, which the entry program sizes
    * from the program's stack (agx3_stack_size, esl_spectpr): it needs no
    * scratch buffer, so internal programs spill too. A preamble does not:
    * it ran inside the entry program before the specTPR, and since the entry
    * program runs it after (agx_esl.c) its spilling is not tried. Nor does a
    * prolog or epilog, whose stack the entry program does not see. A ray
    * program over its registers compiles with its spills: its stub has no
    * stack, so the driver refuses it by its stack size (hk_ray_user_compile). */
   bool can_spill =
      g15 ? !ctx->is_preamble && (!ctx->key->secondary || ctx->key->ray_program)
          : ctx->key->has_scratch;

   bool force_spilling = (agx_compiler_debug & AGX_DBG_SPILL) && can_spill &&
                         !ctx->key->ray_program;

   /* Determine maximum possible registers. We won't exceed this! */
   unsigned max_possible_regs = AGX_NUM_REGS;

   /* Compute shaders need to have their entire workgroup together, so our
    * register usage is bounded by the workgroup size.
    */
   if (mesa_shader_stage_is_compute(ctx->stage) && (!g15 || agx_g15_wg_cap())) {
      unsigned threads_per_workgroup;

      /* If we don't know the workgroup size, worst case it. TODO: Optimize
       * this, since it'll decimate opencl perf.
       */
      if (ctx->nir->info.workgroup_size_variable) {
         threads_per_workgroup = 1024;
      } else {
         threads_per_workgroup = ctx->nir->info.workgroup_size[0] *
                                 ctx->nir->info.workgroup_size[1] *
                                 ctx->nir->info.workgroup_size[2];
      }

      max_possible_regs =
         agx_max_registers_for_occupancy(threads_per_workgroup);
   }

   if (force_spilling) {
      /* Even when testing spilling, we need enough room for preloaded/exported
       * regs.
       */
      unsigned d = 24;
      unsigned max_ncomps = 8;

      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_PRELOAD) {
            unsigned size = agx_size_align_16(I->src[0].size);
            d = MAX2(d, I->src[0].value + size);
         } else if (I->op == AGX_OPCODE_EXPORT) {
            unsigned size = agx_size_align_16(I->src[0].size);
            d = MAX2(d, I->imm + size);
         } else if (I->op == AGX_OPCODE_IMAGE_WRITE) {
            /* vec4 source + vec4 coordinates + bindless handle + reserved */
            d = MAX2(d, 26);
         } else if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                    (I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
                     I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN)) {
            /* as above but with big gradient */
            d = MAX2(d, 36);
         }

         agx_foreach_ssa_dest(I, v) {
            max_ncomps = MAX2(max_ncomps, agx_index_size_16(I->dest[v]));
         }
      }

      /* ...and for every instruction's operands past what the spiller holds
       * back: with fewer, no spilling brings the demand under the file. On
       * G15 the table base pairs hold back 16 halves, past which a texture
       * load with its sampler's base in registers takes 20 (12 of sources, a
       * vec4 result); a sparse vec8's split takes 26. The exports' end
       * above bounds their registers, not the reserve beside their values:
       * two 32-bit colours and the sample mask, 17 halves ending at r11,
       * leave the spiller 16.
       */
      d = MAX2(d, agx_spill_reserved(ctx, false) + agx_max_operand_demand(ctx));

      max_possible_regs = ALIGN_POT(d, util_next_power_of_two(max_ncomps));
   } else if (ctx->key->is_helper) {
      /* The helper program is unspillable and has a limited register file */
      max_possible_regs = 32;
   }

   if (g15)
      max_possible_regs = MIN2(max_possible_regs, agx_g15_max_regs(ctx));

   /* A ray-unit program has no stack to spill to in its stub. G15
    * declares no register count anywhere (spec compute-program.md, The GPR
    * count): r63 keeps it within what Apple's compute and main programs use
    * (r39, r70). The replays' programs ran r0-r31; above is not verified.
    */
   if (ctx->key->ray_program)
      max_possible_regs = MIN2(max_possible_regs, 128);

   /* Calculate the demand. We'll use it to determine if we need to spill and to
    * bound register assignment.
    */
   agx_compute_liveness(ctx);
   unsigned effective_demand = agx_calc_register_demand(ctx, false, 0);
   bool spilling = (effective_demand > max_possible_regs);
   bool remat = false;
   unsigned file_regs = max_possible_regs;

   /* AGX_G15_SPILL=edge: no register held back for the spiller. The program may
    * then fit. */
   if (g15 && spilling && can_spill &&
       (agx_g15_spill() & AGX_G15_SPILL_EDGE)) {
      ctx->edge_temps = true;
      ctx->low_held = low_held(ctx);

      /* A file that ends at a multiple of 4 halves (AGX_G15_SPILL=top) has 4
       * at its end no value of 8 takes, and r0's region up to 7 more. A value
       * of 8 that finds no free half in another region takes one of smaller
       * values, which those 11 hold (find_best_region_to_evict), unless values
       * of 8 fill every region: then 5 of r0's count as held, so that a half
       * is free elsewhere. With none held r0's region is as any. */
      unsigned regions = max_possible_regs / 8 - 1 - ctx->g15_tex_base;

      if (ctx->low_held && (max_possible_regs % 8) &&
          agx_calc_register_demand(ctx, false, 8) > regions * 8)
         ctx->low_held = MAX2(ctx->low_held, 5);

      effective_demand = agx_calc_register_demand(ctx, false, 0);
      spilling = (effective_demand > max_possible_regs);
   }

   ctx->over_file = spilling ? effective_demand - max_possible_regs : 0;

   /* AGX_G15_PRE=regs: a G15 preamble takes the whole register file. No
    * launch field declares a G15 program's registers (compute-program.md, The
    * GPR count) and Apple's fragment constant programs reach r93, where a
    * bound at the demand's occupancy step only splits the preamble's live
    * ranges (copies its 64-bit addresses and vector loads move through) and
    * rematerializing its constants saves no wave.
    */
   bool pre_regs = g15 && ctx->is_preamble && !ctx->key->is_helper &&
                   (agx_g15_pre() & AGX_G15_PRE_REGS);

   /* If we need multiple waves, see if we can rematerialize constants to save
    * waves. If we only have a single wave regardless, this is pointless.
    */
   if (effective_demand > agx_round_registers(1) && !spilling && !pre_regs) {
      unsigned effective_demand_remat = agx_calc_register_demand(ctx, true, 0);

      /* Worst-case assume we need 6 16-bit registers for constants, for a
       * four-source cmpsel where 3 sources are 32-bit constants. Rounded to
       * ensure live-range splitting works.
       */
      if ((effective_demand_remat + 6) < effective_demand) {
         unsigned l = agx_round_registers(
            align(agx_round_registers(effective_demand_remat + 6), 16));

         /* Only rematerialize if it actually lets us save a wave */
         if (l < agx_round_registers(effective_demand)) {
            remat = true;
            max_possible_regs = l;
         }
      }
   }

   /* G15: a preamble that needs more registers than G15 has is dropped: the
    * shader is compiled again without one (agx_compile_shader_nir)
    */
   if (g15 && spilling && !can_spill && ctx->is_preamble) {
      /* Unless its constants, rematerialized at their uses, bring it under:
       * Cyberpunk 2077's preambles hold their loads' offsets (CSE'd
       * mov_imms) across hundreds of loads, and lost their preamble, so their
       * main programs spilled, for a few halves over
       */
      unsigned remat_demand = agx_calc_register_demand(ctx, true, 0);

      if (remat_demand + 6 > max_possible_regs) {
         ctx->ra_failed = true;
         return;
      }

      spilling = false;
      remat = true;
   }

   /* The memory file's size, the spill slots RA may assign. What the spiller
    * holds in memory was live before it, so the demand bounds it, in halves;
    * G15 gives each memory value a whole word (ncomps below), so twice that.
    * With everything spilled (AGX_MESA_DEBUG=spill) the public fossils' 1,796
    * spilling shaders took up to 1.64 times their demand, 411 of them more
    * than it, and CubeCL's attention shader (mesa#16529) 1.22 times with only
    * its own spills. Never below the 2048 slots every shader had before: what
    * fitted then fits now. A rematerialization's spiller may spill as well.
    */
   unsigned num_spill_slots = 0;
   if (spilling || remat) {
      num_spill_slots =
         MAX2(AGX_MIN_SPILL_SLOTS, (g15 ? 2 : 1) * effective_demand);
   }

   ctx->max_used_register_slots = MAX2(AGX_NUM_REGS, num_spill_slots);

   if (spilling || remat) {
      assert((remat || can_spill) && "this shader cannot spill");

      ctx->spill_phi_temp_slots = 0;
      agx_spill(ctx, max_possible_regs, remat);

      /* The spiller's constant-source temporaries and the memory copies of
       * rematerialized phi sources, written at the program's start, were not
       * live there before it, so the demand does not bound them: the file
       * takes their slots too */
      num_spill_slots += ctx->spill_phi_temp_slots;
      ctx->max_used_register_slots = MAX2(AGX_NUM_REGS, num_spill_slots);

      /* After spilling, recalculate liveness and demand */
      agx_compute_liveness(ctx);
      effective_demand = agx_calc_register_demand(ctx, false, 0);

      /* G15: the estimate above leaves 6 halves for a use's constants, and a
       * 64-bit use's take up to 12 (KHR-GL46.gpu_shader_fp64's preambles
       * under AGX_G15_IF_LIMIT=8). A preamble still over is dropped too.
       */
      if (g15 && !can_spill && ctx->is_preamble &&
          effective_demand > max_possible_regs) {
         ctx->ra_failed = true;
         return;
      }

      /* Constants rematerialized to save a wave are 6 halves by the estimate
       * above, and take more where one instruction, or the phis of one edge,
       * read several. No wave is saved then, and the file has the registers
       * (Elden Ring's a766b905, whose loads' indices are selected).
       */
      if (remat && !spilling && effective_demand > max_possible_regs)
         max_possible_regs = file_regs;

      /* The resulting program can now be assigned registers */
      assert(effective_demand <= max_possible_regs && "spiller post-condition");
   }

   if (num_spill_slots >= AGX_NUM_MODELED_REGS) {
      fprintf(stderr, "needed %u spill slots (max demand), but can only represent %u slots",
              num_spill_slots, AGX_NUM_MODELED_REGS);
      UNREACHABLE("too many spill slots");
   }

   /* Record all phi webs. First initialize the union-find data structure with
    * all SSA defs in their own singletons, then union together anything related
    * by a phi. The resulting union-find structure will be the webs.
    */
   struct phi_web_node *phi_web = calloc(ctx->alloc, sizeof(*phi_web));
   uint16_t *last_reg = calloc(ctx->alloc, sizeof(*last_reg));
   bool want_arm = g15 && !ctx->is_preamble &&
                   (agx_g15_spill() & AGX_G15_SPILL_WANT);
   uint16_t *want = want_arm ? calloc(ctx->alloc, sizeof(*want)) : NULL;
   uint16_t *wanted = want_arm ? calloc(AGX_NUM_REGS, sizeof(*wanted)) : NULL;
   agx_instr **phi_def =
      want_arm ? calloc(ctx->alloc, sizeof(*phi_def)) : NULL;
   for (unsigned i = 0; i < ctx->alloc; ++i) {
      phi_web[i].parent = i;
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_phi_in_block(block, phi) {
         agx_foreach_ssa_src(phi, s) {
            phi_web_union(phi_web, phi->dest[0].value, phi->src[s].value);
         }

         if (phi_def)
            phi_def[phi->dest[0].value] = phi;
      }
   }

   uint8_t *ncomps = calloc(ctx->alloc, sizeof(uint8_t));
   uint8_t *ncomps_unrounded = calloc(ctx->alloc, sizeof(uint8_t));
   enum ra_class *classes = calloc(ctx->alloc, sizeof(enum ra_class));
   agx_instr **src_to_collect_phi = calloc(ctx->alloc, sizeof(agx_instr *));
   enum agx_size *sizes = calloc(ctx->alloc, sizeof(enum agx_size));
   BITSET_WORD *visited = BITSET_CALLOC(ctx->alloc);
   unsigned max_ncomps = 1;

   agx_foreach_instr_global(ctx, I) {
      /* Record collects/phis so we can coalesce when assigning */
      if (I->op == AGX_OPCODE_COLLECT || I->op == AGX_OPCODE_PHI ||
          I->op == AGX_OPCODE_EXPORT || I->op == AGX_OPCODE_SPLIT) {
         agx_foreach_ssa_src(I, s) {
            src_to_collect_phi[I->src[s].value] = I;
         }
      }

      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         assert(ncomps[v] == 0 && "broken SSA");
         /* Round up vectors for easier live range splitting */
         ncomps_unrounded[v] = agx_index_size_16(I->dest[d]);
         ncomps[v] = util_next_power_of_two(ncomps_unrounded[v]);
         sizes[v] = I->dest[d].size;
         classes[v] = ra_class_for_index(I->dest[d]);

         /* G15: a spill slot is a whole 32-bit word, 4 B aligned: Apple's
          * stack accesses all move 32-bit words (as two halves), and a 16-bit
          * one at a 2 B offset is not known to work */
         if (g15 && classes[v] == RA_MEM)
            ncomps[v] = MAX2(ncomps[v], 2);

         max_ncomps = MAX2(max_ncomps, ncomps[v]);
      }
   }

   /* For live range splitting to work properly, ensure the register file is
    * aligned to the larger vector size. Most of the time, this is a no-op since
    * the largest vector size is usually 128-bit and the register file is
    * naturally 128-bit aligned. However, this is required for correctness with
    * 3D textureGrad, which can have a source vector of length 6x32-bit,
    * rounding up to 256-bit and requiring special accounting here.
    */
   unsigned reg_file_alignment = MAX2(max_ncomps, 8);
   assert(util_is_power_of_two_nonzero(reg_file_alignment));
   assert(reg_file_alignment <= 16 && "max size");

   unsigned file_align = g15 ? agx_g15_file_align(ctx, reg_file_alignment)
                             : reg_file_alignment;
   unsigned demand = ALIGN_POT(effective_demand, file_align);
   assert(demand <= max_possible_regs && "Invariant");

   /* Round up the demand to the maximum number of registers we can use without
    * affecting occupancy. This reduces live range splitting.
    */
   unsigned max_regs = agx_occupancy_for_register_count(demand).max_registers;
   if (ctx->key->is_helper || force_spilling || pre_regs)
      max_regs = max_possible_regs;

   /* ...within the register file */
   max_regs = MIN2(max_regs, max_possible_regs);

   max_regs = ROUND_DOWN_TO(max_regs, file_align);

   /* Or, we can bound tightly for debugging */
   if (agx_compiler_debug & AGX_DBG_DEMAND)
      max_regs = ALIGN_POT(MAX2(demand, 12), reg_file_alignment);

   /* ...but not too tightly */
   assert((max_regs % file_align) == 0 && "occupancy limits aligned");
   assert(max_regs >= (6 * 2) && "space for vertex shader preloading");
   assert(max_regs <= max_possible_regs);

   BITSET_WORD *low_only = NULL;
   if (g15 && max_regs > AGX_G15_TEX_INDEX_REGS) {
      low_only = BITSET_CALLOC(ctx->alloc);

      agx_foreach_instr_global(ctx, I) {
         /* rcp_cf and fmul_cf reach r0-r63 (a3_rcp_cf in agx_pack3.c) */
         if (I->op == AGX_OPCODE_RCP_CF || I->op == AGX_OPCODE_FMUL_CF) {
            agx_foreach_ssa_src(I, s)
               BITSET_SET(low_only, I->src[s].value);
            agx_foreach_ssa_dest(I, d)
               BITSET_SET(low_only, I->dest[d].value);
            continue;
         }

         if (I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
             I->op != AGX_OPCODE_TEXTURE_LOAD && I->op != AGX_OPCODE_IMAGE_LOAD)
            continue;

         for (unsigned s = 3; s <= 4; ++s) {
            if (I->src[s].type == AGX_INDEX_NORMAL)
               BITSET_SET(low_only, I->src[s].value);
         }
      }
   }

   unsigned reg_count = 0, mem_slot_count = 0;
   unsigned reserved_temp = pcopy_reserved_temp(ctx);
   agx_block **idom = g15 && (agx_g15_spill() & AGX_G15_SPILL_JOIN)
                         ? agx_idoms(ctx)
                         : NULL;

   /* Assign registers in dominance-order. This coincides with source-order due
    * to a NIR invariant, so we do not need special handling for this.
    */
   agx_foreach_block(ctx, block) {
      agx_ra_assign_local(&(struct ra_ctx){
         .shader = ctx,
         .block = block,
         .src_to_collect_phi = src_to_collect_phi,
         .phi_web = phi_web,
         .last_reg = last_reg,
         .want = want,
         .wanted = wanted,
         .phi_def = phi_def,
         .pack = g15 && !ctx->is_preamble &&
                 (agx_g15_spill() & AGX_G15_SPILL_PACK),
         .fillearly = g15 && (agx_g15_latency() & AGX_G15_LAT_FILLEARLY),
         .idom = idom,
         .ncomps = ncomps,
         .ncomps_unrounded = ncomps_unrounded,
         .sizes = sizes,
         .classes = classes,
         .visited = visited,
         .bound[RA_GPR] = max_regs,
         .bound[RA_MEM] = num_spill_slots,
         .low_only = low_only,
         .pcopy_temp = pcopy_temp_arm(ctx),
         .reserved_temp = reserved_temp,
         .count[RA_GPR] = &reg_count,
         .count[RA_MEM] = &mem_slot_count,
      });
   }

   ctx->max_reg = reg_count ? (reg_count - 1) : 0;
   ctx->spill_base_B = ctx->scratch_size_B;

   /* G15's stack registers are words (AGX_G15_SPILL=st, a3_stack_reg) */
   if (g15 && (agx_g15_spill() & AGX_G15_SPILL_ST))
      ctx->spill_base_B = ALIGN_POT(ctx->spill_base_B, 4);

   ctx->scratch_size_B = ctx->spill_base_B + mem_slot_count * 2;
   ctx->edge_save_slot = ALIGN_POT(mem_slot_count, 2);

   /* Vertex shaders preload the vertex/instance IDs (r5, r6) even if the shader
    * don't use them. Account for that so the preload doesn't clobber GPRs.
    * Hardware tessellation eval shaders preload patch/instance IDs there.
    */
   if (ctx->nir->info.stage == MESA_SHADER_VERTEX ||
       ctx->nir->info.stage == MESA_SHADER_TESS_EVAL)
      ctx->max_reg = MAX2(ctx->max_reg, 6 * 2);

   if (ctx->g15_tex_base)
      ctx->max_reg = MAX2(ctx->max_reg, AGX_G15_TEX_BASE_REG + 7);

   assert(ctx->max_reg <= max_regs);

   /* Validate RA after assigning registers just before lowering SSA */
   agx_validate_ra(ctx);

   agx_foreach_instr_global_safe(ctx, ins) {
      /* Lower away SSA */
      agx_foreach_ssa_dest(ins, d) {
         ins->dest[d] =
            agx_replace_index(ins->dest[d], agx_as_register(ins->dest[d]));
      }

      agx_foreach_ssa_src(ins, s) {
         agx_replace_src(ins, s, agx_as_register(ins->src[s]));
      }

      /* Lower away RA pseudo-instructions */
      agx_builder b = agx_init_builder(ctx, agx_after_instr(ins));

      if (ins->op == AGX_OPCODE_COLLECT) {
         assert(ins->dest[0].type == AGX_INDEX_REGISTER);
         assert(!ins->dest[0].memory);

         unsigned base = ins->dest[0].value;
         unsigned width = agx_size_align_16(ins->src[0].size);

         struct agx_copy *copies = alloca(sizeof(copies[0]) * ins->nr_srcs);
         unsigned n = 0;

         /* Move the sources */
         agx_foreach_src(ins, i) {
            if (agx_is_null(ins->src[i]) || ins->src[i].type == AGX_INDEX_UNDEF)
               continue;
            assert(ins->src[i].size == ins->src[0].size);

            assert(n < ins->nr_srcs);
            copies[n++] = (struct agx_copy){
               .dest = base + (i * width),
               .src = ins->src[i],
            };
         }

         agx_emit_parallel_copies_temp(
            &b, copies, n, ctx->max_used_register_slots, reserved_temp);
         agx_remove_instruction(ins);
         continue;
      } else if (ins->op == AGX_OPCODE_SPLIT) {
         assert(ins->src[0].type == AGX_INDEX_REGISTER ||
                ins->src[0].type == AGX_INDEX_UNIFORM);

         struct agx_copy copies[8];
         assert(ins->nr_dests <= ARRAY_SIZE(copies));

         unsigned n = 0;
         unsigned width = agx_size_align_16(agx_split_width(ins));

         /* Move the sources */
         agx_foreach_dest(ins, i) {
            if (ins->dest[i].type != AGX_INDEX_REGISTER)
               continue;

            assert(!ins->dest[i].memory);

            agx_index src = ins->src[0];
            src.size = ins->dest[i].size;
            src.channels_m1 = 0;
            src.value += (i * width);

            assert(n < ARRAY_SIZE(copies));
            copies[n++] = (struct agx_copy){
               .dest = ins->dest[i].value,
               .src = src,
            };
         }

         /* Lower away */
         agx_builder b = agx_init_builder(ctx, agx_after_instr(ins));
         agx_emit_parallel_copies_temp(
            &b, copies, n, ctx->max_used_register_slots, reserved_temp);
         agx_remove_instruction(ins);
         continue;
      }
   }

   /* Insert parallel copies lowering phi nodes and exports */
   agx_foreach_block(ctx, block) {
      agx_insert_parallel_copies(ctx, block, ncomps, max_regs, reserved_temp);
   }

   lower_exports(ctx);

   agx_foreach_instr_global_safe(ctx, I) {
      switch (I->op) {
      /* Pseudoinstructions for RA must be removed now */
      case AGX_OPCODE_PHI:
      case AGX_OPCODE_PRELOAD:
         agx_remove_instruction(I);
         break;

      /* Coalesced moves can be removed */
      case AGX_OPCODE_MOV:
         if (I->src[0].type == AGX_INDEX_REGISTER &&
             I->dest[0].size == I->src[0].size &&
             I->src[0].value == I->dest[0].value &&
             I->src[0].memory == I->dest[0].memory) {

            assert(I->dest[0].type == AGX_INDEX_REGISTER);
            agx_remove_instruction(I);
         }
         break;

      default:
         break;
      }
   }

   if (spilling)
      agx_lower_spill(ctx);

   agx_foreach_block(ctx, block) {
      for (unsigned i = 0; i < ARRAY_SIZE(block->reg_to_ssa_out); ++i) {
         free(block->reg_to_ssa_out[i]);
         block->reg_to_ssa_out[i] = NULL;
      }
   }

   free(idom);
   free(phi_web);
   free(last_reg);
   free(want);
   free(wanted);
   free(phi_def);
   free(src_to_collect_phi);
   free(ncomps);
   free(ncomps_unrounded);
   free(sizes);
   free(classes);
   free(visited);
   free(low_only);
}
