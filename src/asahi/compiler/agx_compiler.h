/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "asahi/isa/agx_minifloat.h"
#include "compiler/nir/nir.h"
#include "util/bitset.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_worklist.h"
#include "agx_compile.h"
#include "agx_opcodes.h"

#ifdef __cplusplus
extern "C" {
#endif

/* r0-r127 inclusive, as pairs of 16-bits, gives 256 registers */
#define AGX_NUM_REGS (256)

/* u0-u255 inclusive, as pairs of 16-bits */
#define AGX_NUM_UNIFORMS (512)

/* G15: the reserved pairs r4:r5 and r6:r7 that a texture and a sampler table
 * base in registers, or in uniforms past u32, move to before their
 * instruction, which names pairs below r32 or u32 (halfregs) */
#define AGX_G15_TEX_BASE_REG (8)

/* G15: a texture's operand slots agx3_assign_crs may source from elsewhere
 * (agx_instr's g15_cr_src) */
#define AGX_G15_CR_SLOTS (11)
#define AGX_G15_CR_MIN   (10)

/* Semi-arbitrary limit for spill slot allocation */
#define AGX_NUM_MODELED_REGS_LOG2 (16)
#define AGX_NUM_MODELED_REGS      (1 << AGX_NUM_MODELED_REGS_LOG2)

/* Spill slots RA models at the least: what every shader had before the memory
 * file followed the spiller's demand
 */
#define AGX_MIN_SPILL_SLOTS (2048)

/* Limit on number of sources for non-phi instructions */
#define AGX_MAX_NORMAL_SOURCES (16)

enum agx_index_type {
   AGX_INDEX_NULL = 0,
   AGX_INDEX_NORMAL = 1,
   AGX_INDEX_IMMEDIATE = 2,
   AGX_INDEX_UNIFORM = 3,
   AGX_INDEX_REGISTER = 4,
   AGX_INDEX_UNDEF = 5,
};

enum agx_size { AGX_SIZE_16 = 0, AGX_SIZE_32 = 1, AGX_SIZE_64 = 2 };

static inline unsigned
agx_size_align_16(enum agx_size size)
{
   switch (size) {
   case AGX_SIZE_16:
      return 1;
   case AGX_SIZE_32:
      return 2;
   case AGX_SIZE_64:
      return 4;
   }

   UNREACHABLE("Invalid size");
}

/* Keep synced with hash_index */
typedef struct {
   /* Sufficient for as many SSA values, immediates, and uniforms as we need. */
   uint32_t value;

   /* Indicates that this source kills the referenced value (because it is the
    * last use in a block and the source is not live after the block). Set by
    * liveness analysis.
    */
   bool kill : 1;

   /* Cache hints */
   bool cache   : 1;
   bool discard : 1;

   /* src - float modifiers */
   bool abs : 1;
   bool neg : 1;

   /* Register class */
   bool memory : 1;

   unsigned channels_m1     : 3;
   enum agx_size size       : 2;
   enum agx_index_type type : 3;

   /* If has_reg is set (during register allocation), the register assigned to
    * this SSA value This is used with NORMAL. Contrast REGISTER which uses
    * value instead.
    *
    * TODO: Unify.
    */
   unsigned reg : AGX_NUM_MODELED_REGS_LOG2;
   bool has_reg     : 1;
   unsigned padding : 1;
} agx_index;
static_assert(sizeof(agx_index) == 8, "packed");

static inline unsigned
agx_channels(agx_index idx)
{
   return idx.channels_m1 + 1;
}

static inline unsigned
agx_index_size_16(agx_index idx)
{
   return agx_size_align_16(idx.size) * agx_channels(idx);
}

static inline agx_index
agx_get_vec_index(unsigned value, enum agx_size size, unsigned channels)
{
   return (agx_index){
      .value = value,
      .channels_m1 = channels - 1,
      .size = size,
      .type = AGX_INDEX_NORMAL,
   };
}

static inline agx_index
agx_get_index(unsigned value, enum agx_size size)
{
   return agx_get_vec_index(value, size, 1);
}

static inline agx_index
agx_immediate(uint32_t imm)
{
   assert(imm < (1 << 16) && "overflowed immediate");

   return (agx_index){
      .value = imm,
      .size = AGX_SIZE_16,
      .type = AGX_INDEX_IMMEDIATE,
   };
}

static inline agx_index
agx_immediate_f(float f)
{
   assert(agx_minifloat_exact(f));
   return agx_immediate(agx_minifloat_encode(f));
}

/* in half-words, specify r0h as 1, r1 as 2... */
static inline agx_index
agx_register(uint32_t imm, enum agx_size size)
{
   assert(imm < AGX_NUM_REGS);

   return (agx_index){
      .value = imm,
      .size = size,
      .type = AGX_INDEX_REGISTER,
   };
}

static inline agx_index
agx_memory_register(uint32_t imm, enum agx_size size)
{
   return (agx_index){
      .value = imm,
      .memory = true,
      .size = size,
      .type = AGX_INDEX_REGISTER,
   };
}

static inline agx_index
agx_register_like(uint32_t imm, agx_index like)
{
   return (agx_index){
      .value = imm,
      .memory = like.memory,
      .channels_m1 = like.channels_m1,
      .size = like.size,
      .type = AGX_INDEX_REGISTER,
   };
}

static inline agx_index
agx_as_register(agx_index x)
{
   assert(x.has_reg);
   return agx_register_like(x.reg, x);
}

static inline agx_index
agx_undef(enum agx_size size)
{
   return (agx_index){
      .size = size,
      .type = AGX_INDEX_UNDEF,
   };
}

/* Also in half-words */
static inline agx_index
agx_uniform(uint32_t imm, enum agx_size size)
{
   assert(imm < AGX_NUM_UNIFORMS);

   return (agx_index){
      .value = imm,
      .size = size,
      .type = AGX_INDEX_UNIFORM,
   };
}

static inline agx_index
agx_null()
{
   return (agx_index){.type = AGX_INDEX_NULL};
}

static inline agx_index
agx_zero()
{
   return agx_immediate(0);
}

/* IEEE 754 additive identity -0.0, stored as an 8-bit AGX minifloat: mantissa
 * = exponent = 0, sign bit set */

static inline agx_index
agx_negzero()
{
   return agx_immediate(0x80);
}

static inline agx_index
agx_abs(agx_index idx)
{
   idx.abs = true;
   idx.neg = false;
   return idx;
}

static inline agx_index
agx_neg(agx_index idx)
{
   idx.neg ^= true;
   return idx;
}

/* Replaces an index, preserving any modifiers */

static inline agx_index
agx_replace_index(agx_index old, agx_index replacement)
{
   replacement.abs = old.abs;
   replacement.neg = old.neg;
   return replacement;
}

static inline bool
agx_is_null(agx_index idx)
{
   return idx.type == AGX_INDEX_NULL;
}

/* Compares equivalence as references */

static inline bool
agx_is_equiv(agx_index left, agx_index right)
{
   return (left.type == right.type) && (left.value == right.value);
}

enum ra_class {
   /* General purpose register */
   RA_GPR,

   /* Memory, used to assign stack slots */
   RA_MEM,

   /* Keep last */
   RA_CLASSES,
};

static inline enum ra_class
ra_class_for_index(agx_index idx)
{
   return idx.memory ? RA_MEM : RA_GPR;
}

enum agx_icond {
   AGX_ICOND_UEQ = 0,
   AGX_ICOND_ULT = 1,
   AGX_ICOND_UGT = 2,
   /* unknown */
   AGX_ICOND_SEQ = 4,
   AGX_ICOND_SLT = 5,
   AGX_ICOND_SGT = 6,
   /* unknown */
};

enum agx_fcond {
   AGX_FCOND_EQ = 0,
   AGX_FCOND_LT = 1,
   AGX_FCOND_GT = 2,
   AGX_FCOND_LTN = 3,
   /* unknown */
   AGX_FCOND_GE = 5,
   AGX_FCOND_LE = 6,
   AGX_FCOND_GTN = 7,
};

enum agx_round {
   AGX_ROUND_RTZ = 0,
   AGX_ROUND_RTE = 1,
};

enum agx_convert {
   AGX_CONVERT_U8_TO_F = 0,
   AGX_CONVERT_S8_TO_F = 1,
   AGX_CONVERT_F_TO_U16 = 4,
   AGX_CONVERT_F_TO_S16 = 5,
   AGX_CONVERT_U16_TO_F = 6,
   AGX_CONVERT_S16_TO_F = 7,
   AGX_CONVERT_F_TO_U32 = 8,
   AGX_CONVERT_F_TO_S32 = 9,
   AGX_CONVERT_U32_TO_F = 10,
   AGX_CONVERT_S32_TO_F = 11
};

enum agx_lod_mode {
   AGX_LOD_MODE_AUTO_LOD = 0,
   AGX_LOD_MODE_AUTO_LOD_BIAS_UNIFORM = 1,
   AGX_LOD_MODE_LOD_MIN_UNIFORM = 2,
   AGX_LOD_MODE_AUTO_LOD_BIAS = 5,
   AGX_LOD_MODE_LOD_GRAD = 4,
   AGX_LOD_MODE_LOD_MIN = 6,
   AGX_LOD_MODE_AUTO_LOD_BIAS_MIN_UNIFORM = 9,
   AGX_LOD_MODE_LOD_GRAD_MIN = 12,
   AGX_LOD_MODE_AUTO_LOD_BIAS_MIN = 13,
};

/* Forward declare for branch target */
struct agx_block;

/* Keep synced with hash_instr */
typedef struct agx_instr_s {
   /* Must be first */
   struct list_head link;

   /* The sources list. */
   agx_index *src;

   /* Data flow */
   agx_index *dest;

   enum agx_opcode op;

   uint8_t nr_dests;
   uint8_t nr_srcs;

   /* TODO: More efficient */
   union {
      enum agx_icond icond;
      enum agx_fcond fcond;
   };

   union {
      uint64_t imm;
      uint32_t writeout;
      uint32_t truth_table;
      uint32_t component;
      uint32_t channels;
      uint32_t bfi_mask;
      uint16_t pixel_offset;
      uint16_t zs;

      /* G15: the coordinate register an st_vary stores from, or the first of
       * an image_write's tuple */
      uint8_t vary_cr;
      int16_t stack_size;
      enum agx_sr sr;
      enum agx_round round;
      enum agx_atomic_opc atomic_opc;
      enum agx_lod_mode lod_mode;
      enum agx_simd_op simd_op;
      enum agx_pack_mode pack_mode;
      enum agx_unpack_float_mode unpack_float_mode;
      enum agx_pack_float_mode pack_float_mode;
      struct agx_block *target;

      /* As a special case to workaround ordering issues when translating phis,
       * if nr_srcs == 0 and the opcode is PHI, points to the NIR phi.
       */
      nir_phi_instr *phi;
   };

   /* For local access */
   enum agx_format format;

   /* Number of nested control flow layers to jump by. TODO: Optimize */
   uint32_t nest;

   /* Invert icond/fcond */
   bool invert_cond : 1;

   /* TODO: Handle tex ops more efficient */
   enum agx_dim dim       : 4;
   bool offset            : 1;
   bool shadow            : 1;
   bool query_lod         : 1;
   bool sparse            : 1;
   enum agx_gather gather : 3;

   /* TODO: Handle tilebuffer ops more efficient */
   bool explicit_coords : 1;

   /* TODO: Handle iter ops more efficient */
   enum agx_interpolation interpolation : 3;

   /* G15's flag on the iteration of W's coefficients */
   bool perspective : 1;

   /* TODO: Handle loads more efficiently */
   bool coherent : 1;

   /* Final st_vary op */
   bool last : 1;

   /* Shift for a bitwise or memory op (conflicts with format for memory ops) */
   unsigned shift : 4;

   /* Scoreboard index, 0 or 1. Leave as 0 for instructions that do not require
    * scoreboarding (everything but memory load/store and texturing). On G15,
    * from agx3_assign_groups on, the group (0-5). */
   unsigned scoreboard : 3;

   /* Output modifiers */
   bool saturate : 1;
   unsigned mask : 4;

   /* G15: the groups the instruction waits for before it issues, a wait
    * folded into it (agx3_fold_waits). g15_nosync: a synchronous instruction
    * waited for later, by the instruction after it in its place or, a tile
    * load, at its first reader (agx3_wait_tile_loads). */
   unsigned g15_wait : 6;
   bool g15_nosync   : 1;

   /* G15: a texture's first coordinate register (agx3_assign_crs) */
   unsigned g15_cr : 6;

   /* G15: the texture whose coordinates this one reads too (agx3_share_crs),
    * and whether a later one reads this one's */
   struct agx_instr_s *g15_cr_from;
   bool g15_cr_keep : 1;

   /* G15: a later read in the next block reads this one's crs
    * (AGX_G15_LAT=crxblock), so they stay reserved to the block's end */
   bool g15_cr_xkeep : 1;

   /* G15: an fmul_cf (or with AGX_G15_TEXOPS=direct or nocollect another ALU
    * op) that writes a texture's coordinate register itself, that cr plus
    * one, and the texture's slots so written, whose movs are dropped
    * (agx3_direct_crs) */
   unsigned g15_cr_dst    : 7;
   unsigned g15_cr_direct : AGX_G15_CR_SLOTS;

   /* G15: a texture's coordinate slots whose movs to their crs read another
    * register or a uniform, the one their copy into the coordinate vector
    * read (AGX_G15_TEXOPS=nocollect, agx3_assign_crs); null for the vector's
    * own. Slots 0-3 the coordinates, 4-9 the gradients, AGX_G15_CR_MIN a
    * gradient read's minimum LOD, which pack_smpir reads (AGX_G15_TEXOPS=grads) */
   agx_index g15_cr_src[AGX_G15_CR_SLOTS];

   /* G15: a fragment shader's last sample, which ends the quad's helper lanes
    * (agx3_end_helpers) */
   bool g15_end_helpers : 1;

   /* G15: a bias in q5.6 in a uniform, for F28 (AGX_TEXTURE_FLAG_BIAS_Q56) */
   bool g15_bias_q56 : 1;

   /* G15: an array read with a bias and a minimum LOD whose layer is 0 by
    * construction, the layer F28's immediate (AGX_G15_MINLOD's imm) */
   bool g15_layer_imm : 1;

   /* G15: an array read whose layer is the immediate 0, not a coordinate
    * (AGX_TEXTURE_FLAG_LAYER_IMM) */
   bool g15_layer0 : 1;

   /* G15: a spill or fill (stack_store, stack_load) through the stack
    * registers, not the thread-private stack (agx_lower_spill under
    * AGX_G15_SPILL=st, a3_stack_reg) */
   bool g15_st : 1;

   /* G15: such a fill waits for the spills still in flight (agx3_wait_spills) */
   bool g15_st_wait : 1;
} agx_instr;

static inline void
agx_replace_src(agx_instr *I, unsigned src_index, agx_index replacement)
{
   I->src[src_index] = agx_replace_index(I->src[src_index], replacement);
}

struct agx_block;

typedef struct agx_block {
   /* Link to next block. Must be first */
   struct list_head link;

   /* List of instructions emitted for the current block */
   struct list_head instructions;

   /* Index of the block in source order */
   unsigned index;

   /* Control flow graph */
   struct agx_block *successors[2];
   struct util_dynarray predecessors;
   bool unconditional_jumps;

   /* Could there be masked execution? */
   bool divergent;

   /* Liveness analysis results */
   struct u_sparse_bitset live_in;
   struct u_sparse_bitset live_out;

   BITSET_DECLARE(reg_live_in, AGX_NUM_REGS);
   BITSET_DECLARE(reg_live_out, AGX_NUM_REGS);

   /* For visited blocks during register assignment and live-out registers, the
    * mapping of registers to SSA names at the end of the block. This is dense,
    * unlike its inverse.
    */
   uint32_t *reg_to_ssa_out[2];

   /* Is this block a loop header? If not, all of its predecessors precede it in
    * source order.
    */
   bool loop_header;

   /* Runs only where a test failed that hardly ever does (agx_nir_is_cold) */
   bool cold;

   /* Offset of the block in the emitted binary */
   off_t offset, last_offset;

   /** Available for passes to use for metadata */
   uint8_t pass_flags;
} agx_block;

typedef struct {
   nir_shader *nir;
   mesa_shader_stage stage;
   bool is_preamble;
   unsigned scratch_size_B;

   /* G15: register allocation stopped because the preamble needs more
    * registers than G15 has and cannot spill (agx_ra)
    */
   bool ra_failed;

   /* G15, AGX_G15_LAT=fitspill: early_own_tier keeps the early issue within
    * the program's own occupancy tier (agx_pressure_schedule), which sets
    * early_past_own when its budget went past that tier in a program whose
    * pressure fits the registers. ray_ordered says that AGX_G15_LAT=raylat
    * ordered a block of a ray-unit program, and ray_unordered leaves that order
    * out. agx_without_to_fit takes both from a program that spills.
    */
   bool early_own_tier;
   bool early_past_own;
   bool ray_ordered;
   bool ray_unordered;

   /* G15, AGX_G15_LAT=raylive: the halves that the allocator needed over the
    * registers (agx_ra), whether the program's own pressure was within them,
    * and by how many less the early issue fills them when it is compiled again
    * (agx_pressure_schedule)
    */
   unsigned over_file;
   bool own_fits;
   unsigned early_less;

   /* G15, AGX_G15_LAT=licm: the most threads the program's own demand might
    * have allowed before values moved out of its loops, 0 when none did
    * (agx_opt_loop_motion)
    */
   unsigned motion_threads;

   /* G15, AGX_G15_LAT=pretry: the halves a preamble's level schedule may
    * take, 0 for the default (agx_pressure_schedule)
    */
   unsigned preamble_halfregs;

   struct list_head blocks; /* list of agx_block */
   struct agx_shader_info *out;
   struct agx_shader_key *key;

   /* Maximum block index */
   unsigned num_blocks;

   /* For creating temporaries */
   unsigned alloc;

   /* Does the shader statically use scratch memory? */
   bool any_scratch;

   /* Mask of pixel fences we've definitely already waited for. */
   uint16_t already_pixel_waited;

   /* Has r0l been zeroed yet due to control flow? */
   bool any_cf;

   /* Do we need r0h zero throughout the program to handle quad-divergent
    * shuffle?
    */
   bool any_quad_divergent_shuffle;

   /* Number of nested control flow structures within the innermost loop. Since
    * NIR is just loop and if-else, this is the number of nested if-else
    * statements in the loop */
   unsigned loop_nesting;

   /* Total nesting across all loops, to determine if we need push_exec */
   unsigned total_nesting;

   /* Whether the blocks being made are cold */
   bool in_cold;

   /* During instruction selection, for inserting control flow */
   agx_block *current_block;
   agx_block *break_block;
   agx_block *after_block;
   agx_block **indexed_nir_blocks;

   /* During instruction selection, map from vector agx_index to its scalar
    * components, populated by a split. */
   struct hash_table_u64 *allocated_vec;

   /* During instruction selection, preloaded values or NULL if it hasn't been
    * preloaded.
    */
   agx_index preloaded[AGX_NUM_REGS];

   /* G15: the vertex and instance IDs read from their special registers, or
    * NULL
    */
   agx_index vertex_id_sr, instance_id_sr;

   /* G15: a hardware-tessellated vertex shader's patch ID and domain
    * coordinates read from their special registers, or NULL
    */
   agx_index patch_id_sr, tess_u_sr, tess_v_sr;

   /* Beginning of our stack allocation used for spilling, below that is
    * NIR-level scratch.
    */
   unsigned spill_base_B;

   /* G15: a texture or sampler table base in registers, which goes through
    * the reserved pairs at AGX_G15_TEX_BASE_REG */
   bool g15_tex_base;

   /* G15: a spill or fill through the stack registers (g15_st), whose writes
    * take group 5 (A3_SPILL_G): no load slot does then (agx_num_slots) */
   bool g15_st_spills;

   /* Beginning of stack allocation used for parallel copy lowering */
   bool has_spill_pcopy_reserved;
   unsigned spill_pcopy_base;

   /* AGX_G15_SPILL=edge, in a program over the file with the spiller's
    * registers held back: the copies between spill slots find theirs on their
    * edge (emit_edge_copies), so agx_ra holds only what is used throughout,
    * r0's halves (low_held is what it counts for them) and the table base
    * pairs */
   bool edge_temps;
   unsigned low_held;

   /* ...and the first of the two slots past the allocator's that save a
    * register around such copies */
   unsigned edge_save_slot;

   /* Stats for shader-db */
   unsigned loop_count;
   unsigned max_reg;

   /* Max used registers, either physical registers or spill slots */
   unsigned max_used_register_slots;

   /* The memory slots of the values the spiller adds that copy nothing live
    * before it: a spilled phi's constant or uniform source, and the memory
    * copy of a rematerialized one, both written at the program's start
    * (agx_spill) */
   unsigned spill_phi_temp_slots;

   /* Promoted constants. These will be appended to the binary at the end. */
   uint16_t rodata[512];
} agx_context;

static inline void
agx_remove_instruction(agx_instr *ins)
{
   list_del(&ins->link);
}

static inline agx_index
agx_vec_temp(agx_context *ctx, enum agx_size size, unsigned channels)
{
   return agx_get_vec_index(ctx->alloc++, size, channels);
}

static inline agx_index
agx_temp(agx_context *ctx, enum agx_size size)
{
   return agx_get_index(ctx->alloc++, size);
}

static inline agx_index
agx_temp_like(agx_context *ctx, agx_index idx)
{
   idx.value = ctx->alloc++;
   return idx;
}

static enum agx_size
agx_size_for_bits(unsigned bits)
{
   switch (bits) {
   case 1:
   case 8:
   case 16:
      return AGX_SIZE_16;
   case 32:
      return AGX_SIZE_32;
   case 64:
      return AGX_SIZE_64;
   default:
      UNREACHABLE("Invalid bitsize");
   }
}

static inline agx_index
agx_def_index(nir_def *ssa)
{
   return agx_get_vec_index(ssa->index, agx_size_for_bits(ssa->bit_size),
                            ssa->num_components);
}

static inline agx_index
agx_src_index(nir_src *src)
{
   return agx_def_index(src->ssa);
}

static inline agx_index
agx_vec_for_def(agx_context *ctx, nir_def *def)
{
   return agx_vec_temp(ctx, agx_size_for_bits(def->bit_size),
                       def->num_components);
}

static inline agx_index
agx_vec_for_intr(agx_context *ctx, nir_intrinsic_instr *instr)
{
   return agx_vec_for_def(ctx, &instr->def);
}

static inline unsigned
agx_num_predecessors(agx_block *block)
{
   return util_dynarray_num_elements(&block->predecessors, agx_block *);
}

static inline unsigned
agx_num_successors(agx_block *block)
{
   STATIC_ASSERT(ARRAY_SIZE(block->successors) == 2);
   return (block->successors[0] ? 1 : 0) + (block->successors[1] ? 1 : 0);
}

static inline agx_block *
agx_start_block(agx_context *ctx)
{
   agx_block *first = list_first_entry(&ctx->blocks, agx_block, link);
   assert(agx_num_predecessors(first) == 0);
   return first;
}

static inline agx_block *
agx_end_block(agx_context *ctx)
{
   agx_block *last = list_last_entry(&ctx->blocks, agx_block, link);
   assert(agx_num_successors(last) == 0);
   return last;
}

void agx_block_add_successor(agx_block *block, agx_block *successor);

/* Iterators for AGX IR */

#define agx_foreach_block(ctx, v)                                              \
   list_for_each_entry(agx_block, v, &ctx->blocks, link)

#define agx_foreach_block_safe(ctx, v)                                         \
   list_for_each_entry_safe(agx_block, v, &ctx->blocks, link)

#define agx_foreach_block_rev(ctx, v)                                          \
   list_for_each_entry_rev(agx_block, v, &ctx->blocks, link)

#define agx_foreach_block_from(ctx, from, v)                                   \
   list_for_each_entry_from(agx_block, v, from, &ctx->blocks, link)

#define agx_foreach_block_from_rev(ctx, from, v)                               \
   list_for_each_entry_from_rev(agx_block, v, from, &ctx->blocks, link)

#define agx_foreach_instr_in_block(block, v)                                   \
   list_for_each_entry(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_rev(block, v)                               \
   list_for_each_entry_rev(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_safe(block, v)                              \
   list_for_each_entry_safe(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_safe_rev(block, v)                          \
   list_for_each_entry_safe_rev(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_from(block, v, from)                        \
   list_for_each_entry_from(agx_instr, v, from, &(block)->instructions, link)

#define agx_foreach_instr_in_block_from_rev(block, v, from)                    \
   list_for_each_entry_from_rev(agx_instr, v, from, &(block)->instructions,    \
                                link)

#define agx_foreach_instr_global(ctx, v)                                       \
   agx_foreach_block(ctx, v_block)                                             \
      agx_foreach_instr_in_block(v_block, v)

#define agx_foreach_instr_global_rev(ctx, v)                                   \
   agx_foreach_block_rev(ctx, v_block)                                         \
      agx_foreach_instr_in_block_rev(v_block, v)

#define agx_foreach_instr_global_safe(ctx, v)                                  \
   agx_foreach_block(ctx, v_block)                                             \
      agx_foreach_instr_in_block_safe(v_block, v)

#define agx_foreach_instr_global_safe_rev(ctx, v)                              \
   agx_foreach_block_rev(ctx, v_block)                                         \
      agx_foreach_instr_in_block_safe_rev(v_block, v)

/* Based on set_foreach, expanded with automatic type casts */

#define agx_foreach_successor(blk, v)                                          \
   agx_block *v;                                                               \
   agx_block **_v;                                                             \
   for (_v = (agx_block **)&blk->successors[0], v = *_v;                       \
        v != NULL && _v < (agx_block **)&blk->successors[2]; _v++, v = *_v)

#define agx_foreach_predecessor(blk, v)                                        \
   util_dynarray_foreach(&blk->predecessors, agx_block *, v)

#define agx_foreach_src(ins, v) for (unsigned v = 0; v < ins->nr_srcs; ++v)

#define agx_foreach_src_rev(ins, v)                                            \
   for (signed v = ins->nr_srcs - 1; v >= 0; --v)

#define agx_foreach_dest(ins, v) for (unsigned v = 0; v < ins->nr_dests; ++v)

#define agx_foreach_dest_rev(ins, v)                                           \
   for (signed v = ins->nr_dests - 1; v >= 0; --v)

#define agx_foreach_ssa_src(ins, v)                                            \
   agx_foreach_src(ins, v)                                                     \
      if (ins->src[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_ssa_src_rev(ins, v)                                        \
   agx_foreach_src_rev(ins, v)                                                 \
      if (ins->src[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_reg_src(ins, v)                                            \
   agx_foreach_src(ins, v)                                                     \
      if (ins->src[v].type == AGX_INDEX_REGISTER)

#define agx_foreach_ssa_dest(ins, v)                                           \
   agx_foreach_dest(ins, v)                                                    \
      if (ins->dest[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_ssa_dest_rev(ins, v)                                       \
   agx_foreach_dest_rev(ins, v)                                                \
      if (ins->dest[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_reg_dest(ins, v)                                           \
   agx_foreach_dest(ins, v)                                                    \
      if (ins->dest[v].type == AGX_INDEX_REGISTER)

/* Phis only come at the start (after else instructions) so we stop as soon as
 * we hit a non-phi
 */
#define agx_foreach_phi_in_block(block, v)                                     \
   agx_foreach_instr_in_block(block, v)                                        \
      if (v->op == AGX_OPCODE_ELSE_ICMP || v->op == AGX_OPCODE_ELSE_FCMP)      \
         continue;                                                             \
      else if (v->op != AGX_OPCODE_PHI)                                        \
         break;                                                                \
      else

#define agx_foreach_phi_in_block_safe(block, v)                                \
   agx_foreach_instr_in_block_safe(block, v)                                   \
      if (v->op == AGX_OPCODE_ELSE_ICMP || v->op == AGX_OPCODE_ELSE_FCMP)      \
         continue;                                                             \
      else if (v->op != AGX_OPCODE_PHI)                                        \
         break;                                                                \
      else

/*
 * Find the index of a predecessor, used as the implicit order of phi sources.
 */
static inline unsigned
agx_predecessor_index(agx_block *succ, agx_block *pred)
{
   unsigned index = 0;

   agx_foreach_predecessor(succ, x) {
      if (*x == pred)
         return index;

      index++;
   }

   UNREACHABLE("Invalid predecessor");
}

static inline agx_block *
agx_prev_block(agx_block *ins)
{
   return list_last_entry(&(ins->link), agx_block, link);
}

static inline agx_instr *
agx_prev_op(agx_instr *ins)
{
   return list_last_entry(&(ins->link), agx_instr, link);
}

static inline agx_instr *
agx_first_instr(agx_block *block)
{
   if (list_is_empty(&block->instructions))
      return NULL;
   else
      return list_first_entry(&block->instructions, agx_instr, link);
}

static inline agx_instr *
agx_last_instr(agx_block *block)
{
   if (list_is_empty(&block->instructions))
      return NULL;
   else
      return list_last_entry(&block->instructions, agx_instr, link);
}

static inline agx_instr *
agx_next_op(agx_instr *ins)
{
   return list_first_entry(&(ins->link), agx_instr, link);
}

static inline agx_block *
agx_next_block(agx_block *block)
{
   return list_first_entry(&(block->link), agx_block, link);
}

static inline agx_block *
agx_exit_block(agx_context *ctx)
{
   agx_block *last = list_last_entry(&ctx->blocks, agx_block, link);
   assert(!last->successors[0] && !last->successors[1]);
   return last;
}

#define agx_worklist_init(ctx, w)        u_worklist_init(w, ctx->num_blocks, ctx)
#define agx_worklist_push_head(w, block) u_worklist_push_head(w, block, index)
#define agx_worklist_push_tail(w, block) u_worklist_push_tail(w, block, index)
#define agx_worklist_peek_head(w)        u_worklist_peek_head(w, agx_block, index)
#define agx_worklist_pop_head(w)         u_worklist_pop_head(w, agx_block, index)
#define agx_worklist_peek_tail(w)        u_worklist_peek_tail(w, agx_block, index)
#define agx_worklist_pop_tail(w)         u_worklist_pop_tail(w, agx_block, index)

/* Like in NIR, for use with the builder */

enum agx_cursor_option {
   agx_cursor_after_block,
   agx_cursor_before_instr,
   agx_cursor_after_instr
};

typedef struct {
   enum agx_cursor_option option;

   union {
      agx_block *block;
      agx_instr *instr;
   };
} agx_cursor;

static inline bool
agx_cursors_equal(agx_cursor a, agx_cursor b)
{
   if (a.option != b.option)
      return false;

   if (a.option == agx_cursor_after_block)
      return a.block == b.block;
   else
      return a.instr == b.instr;
}

static inline agx_cursor
agx_after_block(agx_block *block)
{
   return (agx_cursor){
      .option = agx_cursor_after_block,
      .block = block,
   };
}

static inline agx_cursor
agx_before_instr(agx_instr *instr)
{
   return (agx_cursor){
      .option = agx_cursor_before_instr,
      .instr = instr,
   };
}

static inline agx_cursor
agx_after_instr(agx_instr *instr)
{
   return (agx_cursor){
      .option = agx_cursor_after_instr,
      .instr = instr,
   };
}

static inline agx_cursor
agx_before_nonempty_block(agx_block *block)
{
   agx_instr *I = list_first_entry(&block->instructions, agx_instr, link);
   assert(I != NULL);

   return agx_before_instr(I);
}

static inline agx_cursor
agx_before_block(agx_block *block)
{
   if (list_is_empty(&block->instructions))
      return agx_after_block(block);
   else
      return agx_before_nonempty_block(block);
}

static inline bool
instr_after_logical_end(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_STOP:
   case AGX_OPCODE_EXPORT:
      return true;
   default:
      return false;
   }
}

/*
 * Get a cursor inserting at the logical end of the block. In particular, this
 * is before branches or control flow instructions, which occur after the
 * logical end but before the physical end.
 */
static inline agx_cursor
agx_after_block_logical(agx_block *block)
{
   /* Search for the first instruction that's not past the logical end */
   agx_foreach_instr_in_block_rev(block, I) {
      if (!instr_after_logical_end(I))
         return agx_after_instr(I);
   }

   /* If we got here, the block is either empty or entirely control flow */
   return agx_before_block(block);
}

/* Get a cursor at the start of a function, after any preloads */
static inline agx_cursor
agx_before_function(agx_context *ctx)
{
   agx_block *block = agx_start_block(ctx);

   agx_foreach_instr_in_block(block, I) {
      if (I->op != AGX_OPCODE_PRELOAD)
         return agx_before_instr(I);
   }

   /* The whole block is preloads, so insert at the end */
   return agx_after_block(block);
}

/* IR builder in terms of cursor infrastructure */

typedef struct {
   agx_context *shader;
   agx_cursor cursor;
} agx_builder;

static inline agx_builder
agx_init_builder(agx_context *ctx, agx_cursor cursor)
{
   return (agx_builder){
      .shader = ctx,
      .cursor = cursor,
   };
}

/* Insert an instruction at the cursor and move the cursor */

static inline void
agx_builder_insert(agx_cursor *cursor, agx_instr *I)
{
   switch (cursor->option) {
   case agx_cursor_after_instr:
      list_add(&I->link, &cursor->instr->link);
      cursor->instr = I;
      return;

   case agx_cursor_after_block:
      list_addtail(&I->link, &cursor->block->instructions);
      cursor->option = agx_cursor_after_instr;
      cursor->instr = I;
      return;

   case agx_cursor_before_instr:
      list_addtail(&I->link, &cursor->instr->link);
      cursor->option = agx_cursor_after_instr;
      cursor->instr = I;
      return;
   }

   UNREACHABLE("Invalid cursor option");
}

bool agx_instr_accepts_uniform(enum agx_opcode op, unsigned src_index,
                               unsigned value, enum agx_size size);

/* What a program is compiled again without (agx_compile_function_nir);
 * AGX_KEEP_MOTION: with the loop motion after all, asked for no more */
#define AGX_WITHOUT_LOWER_TIER (1 << 0)
#define AGX_WITHOUT_MOTION     (1 << 1)
#define AGX_KEEP_MOTION        (1 << 2)
#define AGX_WITHOUT_STACK      (1 << 3)
#define AGX_WITHOUT_RAY_ORDER  (1 << 4)

unsigned agx_without_to_fit(const agx_context *ctx);

agx_context *agx_translate_function(nir_shader *nir, nir_function_impl *impl,
                                    struct agx_shader_key *key,
                                    struct agx_shader_info *out);

/* Routines defined for AIR */
void agx_print_index(agx_index index, bool is_float, FILE *fp);
void agx_print_instr(const agx_instr *I, FILE *fp);
void agx_print_block(const agx_block *block, FILE *fp);
void agx_print_shader(const agx_context *ctx, FILE *fp);
void agx_optimizer_forward(agx_context *ctx);
void agx_optimizer_backward(agx_context *ctx);
void agx_lower_divergent_shuffle(agx_context *ctx);
void agx_lower_pseudo(agx_context *ctx);
void agx_lower_spill(agx_context *ctx);
void agx_lower_uniform_sources(agx_context *ctx);
void agx_opt_cse(agx_context *ctx);

/* Whether two instructions compute the same, their destinations' types too */
bool agx_instrs_equal(const agx_instr *a, const agx_instr *b);

/* Each block's immediate dominator, by index; the caller frees it */
agx_block **agx_idoms(agx_context *ctx);

/* AGX_G15_LAT=licm */
bool agx_opt_loop_motion(agx_context *ctx);
void agx_opt_compact_constants(agx_context *ctx);
void agx_opt_split_collect(agx_context *ctx);
void agx_opt_promote_constants(agx_context *ctx);
void agx_dce(agx_context *ctx, bool partial);
void agx_pressure_schedule(agx_context *ctx);
void agx_spill(agx_context *ctx, unsigned k, bool remat_only);

/* G15: how many 128-bit uniform rows (u4n:u4n+3) a texture instruction names:
 * its q5.6 level's or bias's, its two table pairs' and its two index slots'.
 * Five hang the GPU (agx_nir_opt_preamble.c, g15_keep_four_rows). Of the
 * sources that are uniforms, so exact once agx_lower_uniform_sources has run
 * and the bases that move have moved (agx_lower_g15_tex_base). A level or
 * bias that is not q5.6 is another instruction's operand (the packer's
 * pack_smpir ahead of the sample), whatever uniform it is. */
static inline unsigned
agx_g15_tex_uniform_rows(const agx_instr *I)
{
   static const uint8_t srcs[] = {1, 2, 3, 4, 6};
   unsigned rows[ARRAY_SIZE(srcs)], nr = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(srcs); ++i) {
      if (srcs[i] >= I->nr_srcs || I->src[srcs[i]].type != AGX_INDEX_UNIFORM ||
          (srcs[i] == 1 && !I->g15_bias_q56))
         continue;

      unsigned row = I->src[srcs[i]].value / 8;
      bool seen = false;
      for (unsigned j = 0; j < nr; ++j)
         seen |= rows[j] == row;

      if (!seen)
         rows[nr++] = row;
   }

   return nr;
}

/* The registers agx_spill holds back below those it fills, in 16-bit halves:
 * its temporaries for memory-memory swaps, or G15's table base pairs, which RA
 * reserves with everything below their end; under AGX_G15_SPILL=edge what
 * agx_ra holds alone */
static inline unsigned
agx_spill_reserved(const agx_context *ctx, bool remat_only)
{
   if (ctx->edge_temps)
      return ctx->low_held + (ctx->g15_tex_base ? 8 : 0);
   else if (ctx->g15_tex_base)
      return AGX_G15_TEX_BASE_REG + 8;
   else
      return remat_only ? 2 : 8;
}

void agx_repair_ssa(agx_context *ctx);
void agx_reindex_ssa(agx_context *ctx);
void agx_ra(agx_context *ctx);
void agx_lower_64bit_postra(agx_context *ctx);
void agx_insert_waits(agx_context *ctx);

/* The scoreboard slots agx_insert_waits assigns: two, or on G15 with
 * AGX_G15_LAT=groups the free result groups (agx3_assign_groups): 3, 4 and 5,
 * and 1 in fragment and compute shaders (st_vary's, A3_VARY_G, elsewhere) */
#define AGX_MAX_SLOTS 4

unsigned agx_num_slots(const agx_context *ctx);
void agx_opt_empty_else(agx_context *ctx);
void agx_opt_else_copies(agx_context *ctx);
void agx_opt_break_copies(agx_context *ctx);
void agx_opt_hoist_fills(agx_context *ctx);
void agx_opt_register_cache(agx_context *ctx);
void agx_compute_postra_liveness(agx_context *ctx);
void agx_opt_uniform_dest_g15(agx_context *ctx);
unsigned agx3_packed_count(const agx_instr *I);
void agx_opt_break_if(agx_context *ctx);
void agx_opt_jmp_none(agx_context *ctx);

/* AGX_G15_CF=tailif */
bool agx_opt_tail_ifs(agx_context *ctx);
void agx_pack_binary(agx_context *ctx, struct util_dynarray *emission);

/* The last load and the last texture read packed, at the offset last in the
 * binary, and the instructions since (agx3_mark_run)
 */
struct agx3_runs {
   struct agx3_run {
      bool open;
      unsigned last, since;
   } run[2];
};
#define AGX3_RUN_LOAD 0
#define AGX3_RUN_TEX  1

void agx3_pack_instr(struct util_dynarray *emission,
                     struct util_dynarray *fixups, const agx_instr *I,
                     unsigned scratch_B, struct agx3_runs *runs);
void agx3_fixup_branches(struct util_dynarray *emission,
                         struct util_dynarray *fixups);
unsigned agx3_stack_size(const agx_instr *I, unsigned scratch_B);
unsigned agx3_cr_count(const agx_instr *I);
void agx3_assign_groups(agx_context *ctx);
void agx_lower_g15_tex_base(agx_context *ctx);
void agx3_assign_crs(agx_context *ctx);
void agx3_wait_tile_loads(agx_context *ctx);
void agx3_wait_srs(agx_context *ctx);
void agx3_fold_waits(agx_context *ctx);
void agx3_wait_spills(agx_context *ctx);
void agx3_wait_fills(agx_context *ctx);
void agx3_end_helpers(agx_context *ctx);

#ifndef NDEBUG
void agx_validate(agx_context *ctx, const char *after_str);
void agx_validate_ra(agx_context *ctx);
#else
static inline void
agx_validate(UNUSED agx_context *ctx, UNUSED const char *after_str)
{
}

static inline void
agx_validate_ra(UNUSED agx_context *ctx)
{
}
#endif

enum agx_size agx_split_width(const agx_instr *I);
bool agx_allows_16bit_immediate(agx_instr *I);
unsigned agx_negate_src_index(agx_instr *I);

static inline bool
agx_is_float_src(const agx_instr *I, unsigned s)
{
   struct agx_opcode_info info = agx_opcodes_info[I->op];
   bool fcmp = (I->op == AGX_OPCODE_FCMPSEL || I->op == AGX_OPCODE_FCMP);

   /* fcmp takes first 2 as floats but returns an integer */
   return info.is_float || (s < 2 && fcmp);
}

/* Whether an instruction may end pixels: a quad with none left ends with it */
static inline bool
agx_may_kill(const agx_instr *I)
{
   return I->op == AGX_OPCODE_SAMPLE_MASK || I->op == AGX_OPCODE_ZS_EMIT;
}

/*
 * Whether an instruction's result depends on which lanes run beside its own,
 * which a kill changes: right after it, a ballot counts no lane of a quad that
 * ended and a shuffle from one reads zero. So a read from before a kill does
 * not stand for one after it, nor may either cross it. The derivatives, which
 * only a quad's own lanes read, and the special registers of the active lanes
 * are of the coverage class instead.
 */
static inline bool
agx_reads_other_lanes(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_BALLOT:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_QUAD_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_QUAD_PREFIX:
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
      return true;
   default:
      return false;
   }
}

struct agx_copy {
   /* Base register destination of the copy */
   unsigned dest;

   /* Destination is memory */
   bool dest_mem;

   /* Source of the copy */
   agx_index src;

   /* Whether the copy has been handled. Callers must leave to false. */
   bool done;
};

void agx_emit_parallel_copies(agx_builder *b, struct agx_copy *copies,
                              unsigned n, unsigned num_regs);

/* As agx_emit_parallel_copies, with temp (a 32-bit aligned pair of halves no
 * copy reads or writes and that holds nothing live, or ~0 for none) free to
 * break a register cycle with */
void agx_emit_parallel_copies_temp(agx_builder *b, struct agx_copy *copies,
                                   unsigned n, unsigned num_regs,
                                   unsigned temp);

/* The copies of n whose destinations are memory, through the pairs of halves
 * temp: a copy through temp[0], a swap through temp[1] and temp[2] (the first
 * may be one of them) */
void agx_emit_memory_copies(agx_builder *b, struct agx_copy *copies,
                            unsigned n, unsigned num_regs,
                            const unsigned temp[3]);

void agx_compute_liveness(agx_context *ctx);
void agx_liveness_ins_update(struct u_sparse_bitset *live, agx_instr *I);

bool agx_nir_merge_uniform_loads(nir_shader *s);
bool agx_nir_opt_preamble(nir_shader *s, unsigned *sizes, bool g15);
/* A part of it, for its unit test: the texture pairs and slots of a shader
 * whose preamble is made, past reserved pushed halves; size is the preamble's
 * uniforms' */
bool agx_nir_g15_tex_pairs(nir_shader *nir, unsigned *size, unsigned reserved);
bool agx_nir_lower_load_mask(nir_shader *shader);
bool agx_nir_lower_ubo(nir_shader *shader);
bool agx_nir_lower_shared_bitsize(nir_shader *shader);
bool agx_nir_lower_frag_sidefx(nir_shader *s);

struct agx_cycle_estimate {
   /* ALU throughput */
   unsigned alu;

   /* Floating point and SCIB (select, conditional, integer, and boolean)
    * throughput.
    */
   unsigned f_scib;

   /* IC (Integer and complex) throughput */
   unsigned ic;
};

struct agx_cycle_estimate agx_estimate_cycles(agx_context *ctx);

bool agx_is_alu(const agx_instr *I);

extern int agx_compiler_debug;

#ifdef __cplusplus
} /* extern C */
#endif
