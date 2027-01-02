/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include "compiler/shader_enums.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

#ifdef __cplusplus
extern "C" {
#endif

/* clang-format off */
enum agx_compiler_dbg {
   AGX_DBG_OLDEPILOG   = BITFIELD_BIT(0),
   AGX_DBG_SHADERS     = BITFIELD_BIT(1),
   AGX_DBG_SHADERDB    = BITFIELD_BIT(2),
   AGX_DBG_VERBOSE     = BITFIELD_BIT(3),
   AGX_DBG_INTERNAL    = BITFIELD_BIT(4),
   AGX_DBG_NOVALIDATE  = BITFIELD_BIT(5),
   AGX_DBG_NOOPT       = BITFIELD_BIT(6),
   AGX_DBG_WAIT        = BITFIELD_BIT(7),
   AGX_DBG_NOPREAMBLE  = BITFIELD_BIT(8),
   AGX_DBG_DEMAND      = BITFIELD_BIT(9),
   AGX_DBG_NOSCHED     = BITFIELD_BIT(10),
   AGX_DBG_SPILL       = BITFIELD_BIT(11),
   AGX_DBG_NOPROMOTE   = BITFIELD_BIT(12),
   AGX_DBG_NOHINTS     = BITFIELD_BIT(13),
   AGX_DBG_LONGALU     = BITFIELD_BIT(14),
   AGX_DBG_WAITS       = BITFIELD_BIT(15),
   AGX_DBG_SYNCTEX     = BITFIELD_BIT(16),
   AGX_DBG_NOLATENCY   = BITFIELD_BIT(17),
   AGX_DBG_HELPERS     = BITFIELD_BIT(18),
   AGX_DBG_NOPERSPMUL  = BITFIELD_BIT(19),
   AGX_DBG_EXACTFMA    = BITFIELD_BIT(20),
   AGX_DBG_CRQUAD0     = BITFIELD_BIT(21),
   AGX_DBG_BIASCR      = BITFIELD_BIT(22),
   AGX_DBG_NODFDX      = BITFIELD_BIT(23),
   AGX_DBG_OLDBODY     = BITFIELD_BIT(24),
   AGX_DBG_OLDCOVWORD  = BITFIELD_BIT(25),
   AGX_DBG_NOSPECTEX   = BITFIELD_BIT(26),
   AGX_DBG_OLDSPILL    = BITFIELD_BIT(27),
   AGX_DBG_OLDZEXT     = BITFIELD_BIT(28),
   AGX_DBG_OLDTEXBASE  = BITFIELD_BIT(29),
   AGX_DBG_OLDMINMAX   = BITFIELD_BIT(30),
   AGX_DBG_OLDPTMARK   = BITFIELD_BIT(31),
};
/* clang-format on */

uint64_t agx_get_compiler_debug(void);

/*
 * G15's code generation arms, read once from environment variables (named in
 * agx_compile.c), their defaults on: each stays a switch, so that an A/B can
 * turn one off. They change the code, so agx_g15_latency_key goes into the
 * drivers' cache keys.
 *
 * AGX_G15_LAT, hiding load and sample latency (default every arm but check,
 * uniload and gcm), and AGX_G15_TEX_BUDGET, the occupancy tiers the
 * early issue may take (agx_pressure_schedule; default -2), and
 * AGX_G15_CS_TEX_BUDGET, the same for compute programs (default -8). check, debug builds
 * only, verifies every wait (agx_check_waits) and is off by default. fence and
 * xfence undo a cost of xblock: a shader that waits for the texture fence
 * before each texture inside an if had its reads waited for one at a time, as
 * xblock waits for every read at a fence. tg is threadgroup memory as Apple's
 * compute code reads it (agx_compile.c).
 */
enum agx_g15_lat {
   AGX_G15_LAT_LOAD   = BITFIELD_BIT(0),
   AGX_G15_LAT_XBLOCK = BITFIELD_BIT(1),
   AGX_G15_LAT_CRLOOP = BITFIELD_BIT(2),
   AGX_G15_LAT_CHECK  = BITFIELD_BIT(3),
   AGX_G15_LAT_FIT    = BITFIELD_BIT(4),
   AGX_G15_LAT_GROUPS = BITFIELD_BIT(5),
   AGX_G15_LAT_UNILOAD = BITFIELD_BIT(6),
   AGX_G15_LAT_GCM    = BITFIELD_BIT(7),
   AGX_G15_LAT_FENCE  = BITFIELD_BIT(8),
   AGX_G15_LAT_XFENCE = BITFIELD_BIT(9),
   AGX_G15_LAT_SPILLED = BITFIELD_BIT(10),
   AGX_G15_LAT_LASTUSE = BITFIELD_BIT(11),
   AGX_G15_LAT_BFLY   = BITFIELD_BIT(12),
   AGX_G15_LAT_BATCH  = BITFIELD_BIT(13),
   AGX_G15_LAT_ADDR   = BITFIELD_BIT(14),
   AGX_G15_LAT_SHUF   = BITFIELD_BIT(15),
   AGX_G15_LAT_CRSHARE = BITFIELD_BIT(16),
   AGX_G15_LAT_PCOMP = BITFIELD_BIT(17),
   AGX_G15_LAT_PADDR = BITFIELD_BIT(18),
   AGX_G15_LAT_LDFREE = BITFIELD_BIT(19),
   AGX_G15_LAT_PLEVEL = BITFIELD_BIT(20),
   AGX_G15_LAT_MLEVEL = BITFIELD_BIT(21),
   AGX_G15_LAT_VEC8 = BITFIELD_BIT(22),
   AGX_G15_LAT_CR3D = BITFIELD_BIT(23),
   AGX_G15_LAT_TG = BITFIELD_BIT(24),
   AGX_G15_LAT_CRGRAD = BITFIELD_BIT(26),
   AGX_G15_LAT_LOOPTHRU = BITFIELD_BIT(27),
   AGX_G15_LAT_SRED = BITFIELD_BIT(28),
   AGX_G15_LAT_SPACES = BITFIELD_BIT(29),
   AGX_G15_LAT_FITSPILL = BITFIELD_BIT(30),
   AGX_G15_LAT_CR64 = BITFIELD_BIT(31),
   AGX_G15_LAT_XTHRU = BITFIELD64_BIT(32),
   AGX_G15_LAT_SRWAIT = BITFIELD64_BIT(33),
   AGX_G15_LAT_CRXBLK = BITFIELD64_BIT(34),
   AGX_G15_LAT_ONEGROUP = BITFIELD64_BIT(35),
   AGX_G15_LAT_SHRINK = BITFIELD64_BIT(36),
   AGX_G15_LAT_PRETRY = BITFIELD64_BIT(37),
   AGX_G15_LAT_FILLEARLY = BITFIELD64_BIT(38),
   AGX_G15_LAT_TGIDX = BITFIELD64_BIT(39),
   AGX_G15_LAT_LICM = BITFIELD64_BIT(40),
   AGX_G15_LAT_TURNS = BITFIELD64_BIT(42),
   AGX_G15_LAT_SCSWAIT = BITFIELD64_BIT(44),
   AGX_G15_LAT_RAYLAT = BITFIELD64_BIT(45),
   AGX_G15_LAT_RAYLIVE = BITFIELD64_BIT(46),
   AGX_G15_LAT_RECORDS = BITFIELD64_BIT(43),
   AGX_G15_LAT_MEMOFF = BITFIELD64_BIT(47),
   AGX_G15_LAT_SHFL = BITFIELD64_BIT(48),
};

#define AGX_G15_LAT_DEFAULT                                                    \
   (AGX_G15_LAT_LOAD | AGX_G15_LAT_XBLOCK | AGX_G15_LAT_CRLOOP |               \
    AGX_G15_LAT_GROUPS | AGX_G15_LAT_FIT | AGX_G15_LAT_SPILLED |               \
    AGX_G15_LAT_LASTUSE | AGX_G15_LAT_BFLY | AGX_G15_LAT_BATCH |               \
    AGX_G15_LAT_ADDR | AGX_G15_LAT_SHUF | AGX_G15_LAT_CRSHARE |                \
    AGX_G15_LAT_PCOMP | AGX_G15_LAT_PADDR | AGX_G15_LAT_LDFREE |               \
    AGX_G15_LAT_PLEVEL | AGX_G15_LAT_MLEVEL | AGX_G15_LAT_VEC8 |               \
    AGX_G15_LAT_CR3D | AGX_G15_LAT_FENCE | AGX_G15_LAT_XFENCE |                \
    AGX_G15_LAT_TG | AGX_G15_LAT_CRGRAD | AGX_G15_LAT_LOOPTHRU |               \
    AGX_G15_LAT_SRED | AGX_G15_LAT_SPACES | AGX_G15_LAT_FITSPILL |             \
    AGX_G15_LAT_CR64 | AGX_G15_LAT_XTHRU | AGX_G15_LAT_SRWAIT |                \
    AGX_G15_LAT_CRXBLK | AGX_G15_LAT_ONEGROUP | AGX_G15_LAT_SHRINK |           \
    AGX_G15_LAT_PRETRY | AGX_G15_LAT_FILLEARLY | AGX_G15_LAT_TGIDX |           \
    AGX_G15_LAT_LICM | AGX_G15_LAT_TURNS | AGX_G15_LAT_SCSWAIT |               \
    AGX_G15_LAT_RAYLAT | AGX_G15_LAT_RAYLIVE | AGX_G15_LAT_RECORDS |           \
    AGX_G15_LAT_MEMOFF | AGX_G15_LAT_SHFL)

/* AGX_G15_TEXOPS, a texture's operands staged as Apple's are (agx_pack3.c,
 * agx_nir_opt_preamble.c; default every arm) */
enum agx_g15_texops {
   AGX_G15_TEXOPS_DIRECT    = BITFIELD_BIT(0),
   AGX_G15_TEXOPS_NOCOLLECT = BITFIELD_BIT(1),
   AGX_G15_TEXOPS_HOLDBASE  = BITFIELD_BIT(2),
   AGX_G15_TEXOPS_LOWPAIRS  = BITFIELD_BIT(3),
   AGX_G15_TEXOPS_TXFSS     = BITFIELD_BIT(4),
   AGX_G15_TEXOPS_FWDBASE   = BITFIELD_BIT(5),
   AGX_G15_TEXOPS_LAYER0    = BITFIELD_BIT(6),
   AGX_G15_TEXOPS_MASKED    = BITFIELD_BIT(7),
   AGX_G15_TEXOPS_GRADS     = BITFIELD_BIT(8),
   AGX_G15_TEXOPS_UIDX      = BITFIELD_BIT(9),
   AGX_G15_TEXOPS_F42HI     = BITFIELD_BIT(10),
   AGX_G15_TEXOPS_GATHER0   = BITFIELD_BIT(11),
   AGX_G15_TEXOPS_IMGW      = BITFIELD_BIT(12),
   AGX_G15_TEXOPS_HIDX      = BITFIELD_BIT(13),
   AGX_G15_TEXOPS_IDIRECT   = BITFIELD_BIT(14),
   AGX_G15_TEXOPS_SDIRECT   = BITFIELD_BIT(15),
   AGX_G15_TEXOPS_VDIRECT   = BITFIELD_BIT(16),
   AGX_G15_TEXOPS_TABPAIR   = BITFIELD_BIT(17),
   AGX_G15_TEXOPS_FILLGAP   = BITFIELD_BIT(18),
   AGX_G15_TEXOPS_WORDGAP   = BITFIELD_BIT(19),
   AGX_G15_TEXOPS_BYADDR    = BITFIELD_BIT(20),
   AGX_G15_TEXOPS_LOOPBASE  = BITFIELD_BIT(21),
};

#define AGX_G15_TEXOPS_DEFAULT                                                 \
   (AGX_G15_TEXOPS_DIRECT | AGX_G15_TEXOPS_NOCOLLECT |                         \
    AGX_G15_TEXOPS_HOLDBASE | AGX_G15_TEXOPS_LOWPAIRS |                        \
    AGX_G15_TEXOPS_TXFSS | AGX_G15_TEXOPS_FWDBASE | AGX_G15_TEXOPS_LAYER0 |    \
    AGX_G15_TEXOPS_MASKED | AGX_G15_TEXOPS_GRADS | AGX_G15_TEXOPS_UIDX |       \
    AGX_G15_TEXOPS_F42HI | AGX_G15_TEXOPS_GATHER0 | AGX_G15_TEXOPS_IMGW |      \
    AGX_G15_TEXOPS_HIDX | AGX_G15_TEXOPS_IDIRECT | AGX_G15_TEXOPS_SDIRECT |    \
    AGX_G15_TEXOPS_VDIRECT | AGX_G15_TEXOPS_TABPAIR |                          \
    AGX_G15_TEXOPS_FILLGAP | AGX_G15_TEXOPS_WORDGAP |                          \
    AGX_G15_TEXOPS_BYADDR | AGX_G15_TEXOPS_LOOPBASE)

/* AGX_G15_MINLOD, the hardware's minimum LOD in the LOD word, not computed
 * (lower_tex_min_lod_g15; default all; hw names word,imm):
 * word, a bias's and gradients' minimum on 2D, 2D array and 3D textures, but
 * an array's bias; imm, an array's bias and minimum where its layer is 0 by
 * construction (a plain view read as an array of one:
 * hk_sampled_views_as_arrays), as F28's immediate layer and a 2D's LOD word
 * (Apple's Cyberpunk form). txf: a fetch of level 0 under a view's minimum
 * goes past the edge, not to a replaced result (agx_nir_lower_texture).
 * entry: such a fetch through a mutable descriptor reads the descriptor's
 * fetch entry instead, which Honeykrisp writes with the constants past the
 * edge reads where the minimum is not 0 (hk_descriptor_set.h): no select.
 * gather: with entry, a gather through such a descriptor too, which reads
 * the constants a fetch reads there. */
enum agx_g15_minlod {
   AGX_G15_MINLOD_WORD    = BITFIELD_BIT(0),
   AGX_G15_MINLOD_ARR_IMM = BITFIELD_BIT(1),
   AGX_G15_MINLOD_TXF     = BITFIELD_BIT(2),
   AGX_G15_MINLOD_ENTRY   = BITFIELD_BIT(3),
   AGX_G15_MINLOD_GATHER  = BITFIELD_BIT(4),
};

#define AGX_G15_MINLOD_DEFAULT                                                 \
   (AGX_G15_MINLOD_WORD | AGX_G15_MINLOD_ARR_IMM | AGX_G15_MINLOD_TXF |       \
    AGX_G15_MINLOD_ENTRY | AGX_G15_MINLOD_GATHER)

uint32_t agx_g15_minlod(void);

/* AGX_G15_SPILL, register pressure's code (default every arm):
 * st, spills and fills through the stack registers (mov stN, get_stack), not
 * ldtps and sttps (agx_lower_spill, a3_stack_reg); swap, a parallel copy's
 * cycle through a free register (agx_lower_parallel_copy); immphi, a spilled
 * phi's constant source written to its slot on the edge (do_copy); far, a
 * join does not reload what is stored already and used late
 * (compute_w_entry); top, the register file to r93 where no value is wider
 * than 8 halves (agx_register_allocate); join, a join's live-in values where
 * its dominator had them (reserve_live_in); split, a vector split into a
 * join's sources where the join's other sources are (pick_regs); edge, no
 * register held back for the copies between slots (emit_edge_copies); immonce,
 * an edge's constant moved once for every slot it goes to
 * (copy_constants_once) */
enum agx_g15_spill {
   AGX_G15_SPILL_ST   = BITFIELD_BIT(0),
   AGX_G15_SPILL_SWAP = BITFIELD_BIT(1),
   AGX_G15_SPILL_PHI  = BITFIELD_BIT(2),
   AGX_G15_SPILL_WANT = BITFIELD_BIT(3),
   AGX_G15_SPILL_PACK = BITFIELD_BIT(4),
   AGX_G15_SPILL_IMMPHI = BITFIELD_BIT(5),
   AGX_G15_SPILL_FAR = BITFIELD_BIT(6),
   AGX_G15_SPILL_TOP = BITFIELD_BIT(7),
   AGX_G15_SPILL_JOIN = BITFIELD_BIT(8),
   AGX_G15_SPILL_SPLIT = BITFIELD_BIT(9),
   AGX_G15_SPILL_WAR = BITFIELD_BIT(10),
   AGX_G15_SPILL_NEARPHI = BITFIELD_BIT(11),
   AGX_G15_SPILL_EDGE = BITFIELD_BIT(12),
   AGX_G15_SPILL_IMMONCE = BITFIELD_BIT(13),
};

#define AGX_G15_SPILL_DEFAULT                                                  \
   (AGX_G15_SPILL_ST | AGX_G15_SPILL_SWAP | AGX_G15_SPILL_PHI |               \
    AGX_G15_SPILL_WANT | AGX_G15_SPILL_PACK | AGX_G15_SPILL_IMMPHI |          \
    AGX_G15_SPILL_FAR | AGX_G15_SPILL_TOP | AGX_G15_SPILL_JOIN |             \
    AGX_G15_SPILL_SPLIT | AGX_G15_SPILL_WAR | AGX_G15_SPILL_NEARPHI |         \
    AGX_G15_SPILL_EDGE | AGX_G15_SPILL_IMMONCE)

/* AGX_G15_PRE, the preamble's code beside Apple's constant programs (default
 * all; none turns them off): scal, a uniform store of each element, not of a
 * vector gathered into registers first (G15 moves each element anyway); udst,
 * an ALU result that only a uniform store reads is written to the uniform by
 * its own instruction (agx_opt_uniform_dest_g15); heap32, a uniform texture
 * handle's descriptor address for a crawl in 32 bits, the load's index
 * (lower_load_from_texture_handle); regs, the preamble allocated in the whole
 * register file (agx_ra); loopw, an ALU instruction in a loop priced at four
 * times its cost a loop level in the choice of the preamble's values
 * (instr_cost_g15); loopc, a constant's use in a loop counted 16 times a
 * loop level in the choice of the constants promoted to uniforms
 * (agx_opt_promote_constants); ubase, a memory instruction reads a base the
 * preamble wrote from its uniform, and a load or a store names a base from
 * half 256 on, a pushed one too; usfu, rcp, rsqrt, log2 and exp2 likewise
 * their operand (agx_lower_uniform_sources).
 * It reaches the programs compiled at run time only: libagx's kernels, which
 * asahi_clc compiled with Mesa, keep the defaults of that build, so an A/B of
 * the switch says nothing of them. */
enum agx_g15_pre {
   AGX_G15_PRE_SCAL = BITFIELD_BIT(0),
   AGX_G15_PRE_UDST = BITFIELD_BIT(1),
   AGX_G15_PRE_HEAP32 = BITFIELD_BIT(2),
   AGX_G15_PRE_REGS = BITFIELD_BIT(3),
   AGX_G15_PRE_LOOPW = BITFIELD_BIT(4),
   AGX_G15_PRE_LOOPC = BITFIELD_BIT(5),
   AGX_G15_PRE_UBASE = BITFIELD_BIT(6),
   AGX_G15_PRE_USFU = BITFIELD_BIT(7),
};

#define AGX_G15_PRE_DEFAULT                                                    \
   (AGX_G15_PRE_SCAL | AGX_G15_PRE_UDST | AGX_G15_PRE_HEAP32 |                 \
    AGX_G15_PRE_REGS | AGX_G15_PRE_LOOPW | AGX_G15_PRE_LOOPC |                 \
    AGX_G15_PRE_UBASE | AGX_G15_PRE_USFU)

uint32_t agx_g15_pre(void);

/* AGX_G15_CF, control flow and barriers as Apple's G15 code has them (default
 * all): jmp, a jmp_exec_none over every if and else side of 5 instructions
 * or more, none over a shorter one, as Apple's, not Mesa's cost estimate,
 * which a side holding a barrier or a pixel fence keeps (agx_opt_jmp_none);
 * tgbar, a threadgroup barrier at threadgroup scope, 0x961 (a3_barrier);
 * elsec, an else side of copies alone (constants, uniforms, registers into
 * registers dead across the then side, after RA) made before the if, its else
 * dropped (agx_opt_else_copies); onetrip, a loop that never takes its back
 * edge (DXIL's breakable blocks) as plain control flow, as Apple's code has
 * none (agx_nir_opt_one_trip_loops); otunroll (off), with onetrip, a loop
 * around one may then be unrolled, not kept rolled as it was; otflag (on),
 * with onetrip, also the loops whose breaks need a flag; otundef (on), with
 * otflag in a loop, the body's variables undefined where the flag says a
 * break was taken, not carried round the loop around; selhoist (on), a min,
 * max, and or or of two selects on one condition that pick one value on the
 * same side is one select of the op (agx_nir_hoist_selects); arrsel, a load
 * of a local array of 8 elements or fewer at a computed index a select tree
 * of its elements, one cmpsel a node as Apple's, not an if-ladder whose sides
 * the elements' computations sink into (lower_short_array_loads); cvthoist, a
 * select of two conversions to float or of two bytes of one word the
 * conversion or byte of a select (agx_nir_hoist_converts); selaffine, a
 * select tree over constants that step evenly over its index's whole range
 * the index's multiple and sum (agx_nir_affine_selects), and (x & (2^n - 1))
 * << s one bitfield insert; addimm, in a block, x + c for constants past the
 * ALU's 8-bit immediate within 255 of the least the least's sum plus their
 * difference (agx_nir_share_add_imms); unread, a phi's source
 * on an edge no read of the phi can follow undefined
 * (agx_nir_opt_unread_phis); nocopy, with unread, no register written for it;
 * selneg, a negate or absolute value that a select picks as the select's own
 * source modifier (agx_optimizer_sel_fmov); tgunroll, a compute shader's
 * loop of a constant count that only reads threadgroup memory made to do up to
 * 16 passes in one, as Apple's, so that its loads are vectors and wait together
 * (agx_nir_unroll_shared_loops); mov4 (off), a register's or uniform's copy a
 * mov, 4 bytes to a register below r64, as Apple's, not a 10-byte bitop;
 * unswitch, a loop that asks in every pass what the whole draw knows made
 * two, one for each answer (agx_nir_unswitch_loops); selbranch, a block's
 * selects on what the whole draw knows, where one side is long, one if
 * (agx_nir_branch_selects); selchain, with selneg, also beside the result
 * of another select of floats (agx_optimizer_sel_fmov); cmpjoin, a
 * condition of n compares in n instructions, not n + 1 (agx_nir_join_compares);
 * ahead, the texture and image reads right behind an if, whose coordinates it
 * does not make, before it (agx_nir_hoist_join_reads); brkcopy, a conditional
 * break's copies of the loop's results, into registers the lanes that stay do
 * not read, made before its if, which is then one instruction with the break
 * (agx_opt_break_copies); scalelin, a linear function of a pixel's place
 * times what the whole draw knows as one linear function, its factors the
 * preamble's (agx_nir_scale_linear); sqrtadd, in compute shaders,
 * a square root plus a value as one ffma of its reciprocal root, as Apple's;
 * diffs, t - (z + d) beside t - z as that less d (agx_nir_share_differences);
 * tested, with ahead, a texture read in an if that only asks whether the read's
 * place is in a range before that if (agx_nir_hoist_tested_reads)
 */
enum agx_g15_cf {
   AGX_G15_CF_JMP = BITFIELD_BIT(0),
   AGX_G15_CF_TGBAR = BITFIELD_BIT(1),
   AGX_G15_CF_ELSEC = BITFIELD_BIT(2),
   AGX_G15_CF_ONETRIP = BITFIELD_BIT(3),
   AGX_G15_CF_OTUNROLL = BITFIELD_BIT(4),
   AGX_G15_CF_OTFLAG = BITFIELD_BIT(5),
   AGX_G15_CF_OTUNDEF = BITFIELD_BIT(6),
   AGX_G15_CF_SELHOIST = BITFIELD_BIT(7),
   AGX_G15_CF_ARRSEL = BITFIELD_BIT(8),
   AGX_G15_CF_CVTHOIST = BITFIELD_BIT(9),
   AGX_G15_CF_SELAFFINE = BITFIELD_BIT(10),
   AGX_G15_CF_ADDIMM = BITFIELD_BIT(11),
   AGX_G15_CF_UNREAD = BITFIELD_BIT(12),
   AGX_G15_CF_NOCOPY = BITFIELD_BIT(13),
   AGX_G15_CF_SELNEG = BITFIELD_BIT(14),
   AGX_G15_CF_TGUNROLL = BITFIELD_BIT(15),
   AGX_G15_CF_MOV4 = BITFIELD_BIT(16),
   AGX_G15_CF_UNSWITCH = BITFIELD_BIT(17),
   AGX_G15_CF_SELBRANCH = BITFIELD_BIT(18),
   AGX_G15_CF_SELCHAIN = BITFIELD_BIT(19),
   AGX_G15_CF_CMPJOIN = BITFIELD_BIT(20),
   AGX_G15_CF_TAILIF = BITFIELD_BIT(21),
   AGX_G15_CF_AHEAD = BITFIELD_BIT(22),
   AGX_G15_CF_BRKCOPY = BITFIELD_BIT(23),
   AGX_G15_CF_GROUPID = BITFIELD_BIT(24),
   AGX_G15_CF_LODFOLD = BITFIELD_BIT(25),
   AGX_G15_CF_LOOPSCALE = BITFIELD_BIT(26),
   AGX_G15_CF_PHIMOD = BITFIELD_BIT(27),
   AGX_G15_CF_SCALELIN = BITFIELD_BIT(28),
   AGX_G15_CF_SQRTADD = BITFIELD_BIT(29),
   AGX_G15_CF_DIFFS = BITFIELD_BIT(30),
   AGX_G15_CF_TESTED = BITFIELD_BIT(31),
};

#define AGX_G15_CF_DEFAULT                                                     \
   (AGX_G15_CF_JMP | AGX_G15_CF_TGBAR | AGX_G15_CF_ELSEC |                     \
    AGX_G15_CF_ONETRIP | AGX_G15_CF_OTFLAG | AGX_G15_CF_OTUNDEF |              \
    AGX_G15_CF_SELHOIST | AGX_G15_CF_ARRSEL | AGX_G15_CF_CVTHOIST |            \
    AGX_G15_CF_SELAFFINE | AGX_G15_CF_ADDIMM | AGX_G15_CF_UNREAD |             \
    AGX_G15_CF_NOCOPY | AGX_G15_CF_SELNEG | AGX_G15_CF_TGUNROLL |              \
    AGX_G15_CF_UNSWITCH | AGX_G15_CF_SELBRANCH | AGX_G15_CF_SELCHAIN |         \
    AGX_G15_CF_CMPJOIN | AGX_G15_CF_TAILIF | AGX_G15_CF_AHEAD |                \
    AGX_G15_CF_BRKCOPY | AGX_G15_CF_GROUPID | AGX_G15_CF_LODFOLD |             \
    AGX_G15_CF_LOOPSCALE | AGX_G15_CF_PHIMOD | AGX_G15_CF_SCALELIN |           \
    AGX_G15_CF_SQRTADD | AGX_G15_CF_DIFFS | AGX_G15_CF_TESTED)

uint32_t agx_g15_cf(void);

uint64_t agx_g15_parse_switches(const char *name, const char *str,
                                const struct debug_named_value *switches,
                                uint64_t dfault);

/* DEBUG_GET_ONCE_FLAGS_OPTION by that parser */
#define AGX_G15_SWITCHES(suffix, name, switches, dfault)                       \
   static uint64_t debug_get_option_##suffix(void)                             \
   {                                                                           \
      static bool initialized = false;                                         \
      static uint64_t value;                                                   \
      if (unlikely(!p_atomic_read(&initialized))) {                            \
         const char *str = debug_get_option_cached(name, NULL);                \
         p_atomic_set(&value,                                                  \
                      agx_g15_parse_switches(name, str, switches, dfault));    \
         p_atomic_set(&initialized, true);                                     \
      }                                                                        \
      return value;                                                            \
   }

/* AGX_G15_UNPACK, NIR's unpack_unorm_4x8 in the hardware's unpack (Apple's
 * normflt), not four extracts, conversions and multiplies (agx_emit_alu;
 * Honeykrisp keeps the op past NIR's lowering, hk_get_nir_options; default
 * f32,vtx, none turns it off): f32, two unpack rg8unorm to 32-bit pairs, as
 * Apple's G15 code has; vtx, a 16-bit normalized load (a vertex attribute's)
 * loaded as halves and converted by unpack rg16snorm or rg16unorm a pair, as
 * Apple's vertex code, not a conversion, multiply and clamp a channel
 * (lower_load_format_g15), with NIR's unpack_snorm_2x16 and unpack_unorm_2x16
 * kept for it; pkf, the 10:10:10:2 normalized and 11:11:10 float formats'
 * words (a tile's, a vertex attribute's) by the hardware's unpack_float and
 * pack_float, one instruction a word as Apple's, not a field's extract,
 * conversion and scale each (agx_nir_unpack_isa_format, lower_store);
 * fields, a shader's own unpacking of such a word or of bytes by the same
 * instructions (opt_unpack_fields); dot8, a packed dot product of bytes
 * (SPIR-V's OpSDot, D3D's dot4add) in floats, not NIR's eight extracts and
 * four integer multiplies (agx_nir_lower_dot8); sad, a sum of absolute
 * differences of bytes (D3D's msad4, a motion search) in floats, not an extract
 * a byte and four integer operations a difference (agx_nir_lower_sad); sadtg,
 * the threadgroup memory that only such sums read holds each word's even and
 * odd bytes apart (agx_nir_split_shared_bytes) */
enum agx_g15_unpack {
   AGX_G15_UNPACK_F32 = BITFIELD_BIT(0),
   AGX_G15_UNPACK_VTX = BITFIELD_BIT(1),
   AGX_G15_UNPACK_PKF = BITFIELD_BIT(2),
   AGX_G15_UNPACK_FIELDS = BITFIELD_BIT(3),
   AGX_G15_UNPACK_DOT8 = BITFIELD_BIT(4),
   AGX_G15_UNPACK_SAD = BITFIELD_BIT(5),
   AGX_G15_UNPACK_SADTG = BITFIELD_BIT(6),
};

#define AGX_G15_UNPACK_DEFAULT                                                 \
   (AGX_G15_UNPACK_F32 | AGX_G15_UNPACK_VTX | AGX_G15_UNPACK_PKF |            \
    AGX_G15_UNPACK_FIELDS | AGX_G15_UNPACK_DOT8 | AGX_G15_UNPACK_SAD |         \
    AGX_G15_UNPACK_SADTG)

uint32_t agx_g15_unpack(void);

/* AGX_G15_FS, a fragment shader's inputs and pass type (default all): centre, a
 * Honeykrisp main shader built for its pipeline's one sample
 * (hk_fs_key::one_sample) iterates its centroid and interpolateAtSample
 * inputs at the pixel centre, which is the one sample's place, and projects
 * them with W's flagged iteration and the multiplies naming the coefficient
 * registers (agx_emit_load_vary), not by loading each input's coefficients,
 * testing its plane and selecting (agx_nir_lower_interpolation), as GL's
 * one-sample programs already do (agx_nir_lower_monolithic_msaa); marks, a
 * draw that leaves colour targets out keeps an opaque pass type and every draw
 * marks the colour components it writes, as Metal's (agx_fs_link_marks), in
 * both drivers, and no program's code depends on it */
enum agx_g15_fs {
   AGX_G15_FS_CENTRE = BITFIELD_BIT(0),
   AGX_G15_FS_MARKS = BITFIELD_BIT(1),
};

#define AGX_G15_FS_DEFAULT (AGX_G15_FS_CENTRE | AGX_G15_FS_MARKS)

uint32_t agx_g15_fs(void);

uint64_t agx_g15_latency(void);
int32_t agx_g15_tex_budget(void);
int32_t agx_g15_cs_tex_budget(void);
int32_t agx_g15_spill_budget(void);
uint32_t agx_g15_texops(void);
uint32_t agx_g15_spill(void);

/* G15: the end, in 16-bit units, of the uniforms a q5.6 level or bias reaches.
 * F42's (a read beside an immediate layer, AGX_G15_TEXOPS=layer0) is a 9-bit
 * index: Apple's Cyberpunk 2077 programs read one at u145 (denoiser
 * aa822c6c1f3fe4be, 0xa24); F28's stays below 256, as Mesa has only run it. */
static inline unsigned
agx_g15_q56_reach(bool layer0)
{
   return layer0 && (agx_g15_texops() & AGX_G15_TEXOPS_F42HI) ? 512 : 256;
}

unsigned agx_g15_max_reg(void);
int agx_g15_tex_slack(void);
unsigned agx_g15_if_limit(void);

/* No fence after an image atomic or store that no read follows; off with
 * AGX_IMG_FENCE=all (agx_nir_lower_texture.c) */
bool agx_img_fence_tail(void);
uint64_t agx_g15_latency_key(void);

#ifdef __cplusplus
} /* extern C */
#endif
