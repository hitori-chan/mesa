/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * Copyright 2016 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile.h"
#include <ctype.h>
#include "asahi/clc/asahi_clc.h"
#include "asahi/isa/disasm.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "compiler/nir/nir_format_convert.h"
#include "util/bitset.h"
#include "util/glheader.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_opcodes.h"
#include "glsl_types.h"
#include "nir.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "nir_opcodes.h"
#include "shader_enums.h"

/* Cache-line align shader programs. This matches the prop compiler. */
#define AGX_CODE_ALIGN 0x80

/* clang-format off */
static const struct debug_named_value agx_debug_options[] = {
   {"shaders",   AGX_DBG_SHADERS,	"Dump shaders in NIR and AIR"},
   {"shaderdb",  AGX_DBG_SHADERDB,	"Print statistics"},
   {"verbose",   AGX_DBG_VERBOSE,	"Disassemble verbosely"},
   {"internal",  AGX_DBG_INTERNAL,	"Dump even internal shaders"},
   {"novalidate",AGX_DBG_NOVALIDATE,"Skip IR validation in debug builds"},
   {"noopt",     AGX_DBG_NOOPT,     "Disable backend optimizations"},
   {"wait",      AGX_DBG_WAIT,      "Wait after all async instructions"},
   {"nopreamble",AGX_DBG_NOPREAMBLE,"Do not use shader preambles"},
   {"demand",    AGX_DBG_DEMAND,    "Bound tightly to register demand"},
   {"nosched",   AGX_DBG_NOSCHED,   "Do not schedule the shader"},
   {"spill",     AGX_DBG_SPILL,     "Spill (almost) everything"},
   {"nopromote", AGX_DBG_NOPROMOTE, "Do not promote constants to uniforms"},
   {"nohints",   AGX_DBG_NOHINTS,   "G15: pack no register-cache hints"},
   {"longalu",   AGX_DBG_LONGALU,   "G15: pack the float arithmetic in its longest forms"},
   {"waits",     AGX_DBG_WAITS,     "G15: keep each wait an instruction of its own"},
   {"synctex",   AGX_DBG_SYNCTEX,   "G15: wait for each texture's result at once"},
   {"nolatency", AGX_DBG_NOLATENCY, "G15: schedule by register pressure alone, not to hide the textures' latency"},
   {"helpers",   AGX_DBG_HELPERS,   "G15: keep the quads' helper lanes to a fragment shader's end, not end them at its last sample"},
   {"noperspmul", AGX_DBG_NOPERSPMUL, "G15: project by dividing by the iterated 1/W, not with the coefficient-register multiply"},
   {"exactfma",  AGX_DBG_EXACTFMA,  "G15: redo the exact fp32 fmas at the flush boundary in graphics shaders too"},
   {"crquad0",   AGX_DBG_CRQUAD0,   "G15: give a 1D or 2D texture with a LOD word cr0, not the next free quad of crs"},
   {"biascr",    AGX_DBG_BIASCR,    "G15: pack a uniform bias into cr3 at every sample, not into F28's uniform in the preamble"},
   {"oldepilog", AGX_DBG_OLDEPILOG, "Fragment epilogs as m3-main's: only alphas aliased, a blend product per channel, colours copied to the export registers"},
   {"nodfdx",    AGX_DBG_NODFDX,    "G15: derivatives as quad swaps and subtractions, not dfdx and dfdy"},
   {"oldbody",   AGX_DBG_OLDBODY,   "(a + #b) * #c as fadd and fmul, not one fma; G15: a sample's coordinates moved into its crs, not written there by the perspective multiply"},
   {"oldcovword", AGX_DBG_OLDCOVWORD, "G15: coverage words built for an unknown sample count, and no Honeykrisp main shader built for its pipeline's one sample"},
   {"nospectex", AGX_DBG_NOSPECTEX, "G15: a loop's branches keep their samples, not run where the branch would not"},
   {"oldspill",  AGX_DBG_OLDSPILL,  "The spiller fills a loop header's registers by next use alone, values live through the loop included"},
   {"oldzext",   AGX_DBG_OLDZEXT,   "A 64-bit add of a zero-extended 32-bit value takes it as a register pair, not as a zero-extended source"},
   {"oldtexbase", AGX_DBG_OLDTEXBASE, "G15: a texture's table bases moved to their reserved pairs before each texture, from registers, not once while the pairs hold them"},
   {"oldminmax", AGX_DBG_OLDMINMAX, "Flush each 32-bit min and max of a chain, not only its last"},
   {"oldptmark", AGX_DBG_OLDPTMARK, "G15: a punch-through draw marks no tile buffer words, so the background's load runs under it"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

DEBUG_GET_ONCE_FLAGS_OPTION(agx_compiler_debug, "AGX_MESA_DEBUG",
                            agx_debug_options, 0)

int agx_compiler_debug = 0;

/*
 * Pad binary to a given alignment and return aligned offset into the binary.
 */
static unsigned
agx_pad_binary(struct util_dynarray *dyn, uint32_t align)
{
   if (dyn->size % align) {
      unsigned ngrow = align - (dyn->size % align);
      util_dynarray_grow_zero(dyn, uint8_t, ngrow);
   }

   assert((dyn->size % align) == 0);
   return dyn->size;
}

uint64_t
agx_get_compiler_debug(void)
{
   return debug_get_option_agx_compiler_debug();
}

/* G15's code generation arms (agx_debug.h), each on by default. A list with
 * signs changes the default ("AGX_G15_LAT=-licm,+check"); one without replaces
 * it, as Mesa's other lists do: "AGX_G15_LAT=check" alone turns every arm off
 * and checks the waits, an empty one turns them off. A name that is not there
 * is told: a switch misspelt, or of another build, else measures as one without
 * effect. A list of names with signs and without is told too, and taken by its
 * first name. AGX_G15_TEX_BUDGET=0 keeps the early issue within the shader's own
 * occupancy tier. */
uint64_t
agx_g15_parse_switches(const char *name, const char *str,
                       const struct debug_named_value *switches,
                       uint64_t dfault)
{
   if (!str || !strcmp(str, "help"))
      return debug_parse_flags_option(name, str, switches, dfault);

   uint64_t all = 0, value = 0;
   unsigned names = 0, with_sign = 0;
   bool change = false;

   for (const struct debug_named_value *it = switches; it->name; ++it)
      all |= it->value;

   /* Names end where they do for Mesa's parser, but a sign belongs to its name */
   for (const char *s = str; *s;) {
      bool sign = *s == '+' || *s == '-', off = *s == '-';
      s += sign;

      size_t n = 0;
      while (isalnum((unsigned char)s[n]) || s[n] == '_')
         ++n;

      if (!n && !sign) {
         ++s;
         continue;
      }

      if (!names++ && sign) {
         change = true;
         value = dfault;
      }
      with_sign += sign;

      const struct debug_named_value *it = switches;

      while (it->name && (strlen(it->name) != n || strncmp(it->name, s, n)))
         ++it;

      if (it->name)
         value = off ? value & ~it->value : value | it->value;
      else if (n == 3 && !strncmp(s, "all", n))
         value = off ? 0 : all;
      else if (n != 4 || strncmp(s, "none", n))
         fprintf(stderr, "%s: no switch \"%.*s\"\n", name, (int)n, s);

      s += n;
   }

   if (with_sign && with_sign != names) {
      fprintf(stderr, "%s=%s: names with signs and without, taken as %s\n", name,
              str, change ? "a change of the default" : "a list of its own");
   }

   return value;
}

/* clang-format off */
static const struct debug_named_value agx_g15_minlod_options[] = {
   {"word", AGX_G15_MINLOD_WORD,    "G15: a bias's or gradients' minimum LOD in the LOD word (agx_pack3.c), not computed (lower_tex_min_lod_g15)"},
   {"imm",  AGX_G15_MINLOD_ARR_IMM, "G15: an array's bias and minimum LOD with a layer 0 by construction: F28's immediate layer and the LOD word"},
   {"hw",   AGX_G15_MINLOD_WORD | AGX_G15_MINLOD_ARR_IMM, "G15: both"},
   {"txf",  AGX_G15_MINLOD_TXF, "G15: a fetch of level 0 under a view's minimum goes past the edge, not to a replaced result"},
   {"entry", AGX_G15_MINLOD_ENTRY, "G15: such a fetch through a mutable descriptor reads its fetch entry (hk_descriptor_set.h), no select"},
   {"gather", AGX_G15_MINLOD_GATHER, "G15: with entry, a gather through such a descriptor reads its fetch entry, no select of its result"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_minlod_opt, "AGX_G15_MINLOD",
                 agx_g15_minlod_options, AGX_G15_MINLOD_DEFAULT)

uint32_t
agx_g15_minlod(void)
{
   return debug_get_option_agx_g15_minlod_opt();
}

/* clang-format off */
static const struct debug_named_value agx_g15_pre_options[] = {
   {"scal", AGX_G15_PRE_SCAL, "G15: the preamble stores each element of a vector to its uniform, not the vector gathered into registers first (G15 moves each element anyway)"},
   {"heap32", AGX_G15_PRE_HEAP32, "G15: a uniform texture handle's descriptor address for a crawl is the table plus the entries' bytes in 32 bits, which the load takes as its index, not a 64-bit product"},
   {"udst", AGX_G15_PRE_UDST, "G15: in the preamble, an ALU result only a uniform store reads is written to the uniform by its own instruction, as Apple's constant programs (agx_opt_uniform_dest_g15)"},
   {"loopw", AGX_G15_PRE_LOOPW, "G15: an ALU instruction in a loop is priced at four times its cost a loop level in the choice of the preamble's values (instr_cost_g15)"},
   {"loopc", AGX_G15_PRE_LOOPC, "G15: a constant's use in a loop counts 16 times a loop level in the choice of the constants promoted to uniforms (agx_opt_promote_constants)"},
   {"ubase", AGX_G15_PRE_UBASE, "G15: a load's, store's or atomic's base the preamble wrote is read from its uniform, not a register pair's copy (agx_lower_uniform_sources)"},
   {"usfu", AGX_G15_PRE_USFU, "G15: rcp, rsqrt, log2 and exp2 read a uniform in place, not a register's copy"},
   {"regs", AGX_G15_PRE_REGS, "G15: the preamble is allocated in the whole register file, not the demand's occupancy step, and its constants are not rematerialized to save a wave"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_pre_opt, "AGX_G15_PRE",
                 agx_g15_pre_options, AGX_G15_PRE_DEFAULT)

uint32_t
agx_g15_pre(void)
{
   return debug_get_option_agx_g15_pre_opt();
}

/* clang-format off */
static const struct debug_named_value agx_g15_cf_options[] = {
   {"jmp", AGX_G15_CF_JMP, "G15: a jmp_exec_none over every if and else side of 5 instructions or more without a barrier or pixel fence, as Apple's code has, not Mesa's cost estimate (agx_opt_jmp_none)"},
   {"tgbar", AGX_G15_CF_TGBAR, "G15: a threadgroup barrier at threadgroup scope (0x961), as Apple's threadgroup_barrier(mem_threadgroup), not 0x361 (a3_barrier)"},
   {"elsec", AGX_G15_CF_ELSEC, "G15: an if whose else side only copies constants, uniforms or registers into registers dead across its then side has the copies made before the if, as Apple's code, and its else dropped (agx_opt_else_copies)"},
   {"onetrip", AGX_G15_CF_ONETRIP, "G15: a loop that never takes its back edge (DXIL's breakable blocks, loop { ... break }, with breaks inside nested ifs) as plain control flow, a flag where a break sits below the body's top level, as Apple's code has no such loop (agx_nir_opt_one_trip_loops)"},
   {"otunroll", AGX_G15_CF_OTUNROLL, "G15: with onetrip, a loop around a one-trip loop may be unrolled once the one-trip loop is gone (nir_opt_loop_unroll's own rule), not kept as it was (dont_unroll)"},
   {"otflag", AGX_G15_CF_OTFLAG, "G15: with onetrip, also the one-trip loops whose breaks need the flag (a break inside an if whose side does not always leave); without it those stay loops"},
   {"otundef", AGX_G15_CF_OTUNDEF, "G15: with otflag, in a loop, the one-trip body's variables are undefined on the side of an if (flag) that a lane which broke takes, so that none is carried round the loop around for that lane (agx_nir_opt_one_trip_loops)"},
   {"arrsel", AGX_G15_CF_ARRSEL, "G15: a load of a local array of 8 elements or fewer at a computed index as a select tree of its elements (one cmpsel a node, as Apple's), not an if-ladder"},
   {"cvthoist", AGX_G15_CF_CVTHOIST, "G15: a select of two conversions to float is the conversion of a select, and a select of two bytes of one word the byte at a selected offset, so an indexed local array of converted bytes converts and extracts once, not once an element (agx_nir_hoist_converts)"},
   {"selaffine", AGX_G15_CF_SELAFFINE, "G15: a select tree over constants that step evenly over its index's whole range is the index's multiple and sum, {0, 8, 16, 24}[x & 3] the shift (x & 3) << 3, not three cmpsel (agx_nir_affine_selects); and (x & (2^n - 1)) << s one bitfield insert of n bits, not an and and a shift"},
   {"addimm", AGX_G15_CF_ADDIMM, "G15: in a block, x + c for constants c past the ALU's 8-bit immediate and within 255 of the least is the least's sum plus the difference, an immediate, so one mov_imm serves them, not one each (agx_nir_share_add_imms: Cyberpunk 2077's lighting loop, a light's words at x * 6 + 0x103 to 0x106)"},
   {"unread", AGX_G15_CF_UNREAD, "G15: a phi's source on an edge that no read of the phi can follow, by the conditions of the ifs both are in, is undefined: a variable set and read under one condition does not live round the loop (agx_nir_opt_unread_phis)"},
   {"nocopy", AGX_G15_CF_NOCOPY, "G15: no register is written on such an edge (agx_nir_mark_unread_phis)"},
   {"selneg", AGX_G15_CF_SELNEG, "G15: a float negate or absolute value that a select picks is the select's own source modifier, as Apple's max(-x, 0), where the other value is a float ALU result or zero (agx_optimizer_sel_fmov)"},
   {"tgunroll", AGX_G15_CF_TGUNROLL, "G15: a compute shader's loop of a constant count that only reads threadgroup memory does up to 16 passes in one, as Apple's, its loads vectors that wait together (agx_nir_unroll_shared_loops)"},
   {"mov4", AGX_G15_CF_MOV4, "G15: a register's or uniform's copy is a mov (4 bytes to a register below r64), as Apple's code, not a 10-byte bitop"},
   {"unswitch", AGX_G15_CF_UNSWITCH, "G15: a loop that asks in every pass what the whole draw knows, a constant buffer's flag, is two loops behind one test, each without the side it does not take (agx_nir_unswitch_loops)"},
   {"selbranch", AGX_G15_CF_SELBRANCH, "G15: a block's selects on what the whole draw knows, a constant buffer's flag, are one if where one side is 12 instructions or more, a texture counting 8, which the draw then skips (agx_nir_branch_selects)"},
   {"cmpjoin", AGX_G15_CF_CMPJOIN, "G15: a branch's or select's condition of n compares is n - 1 selects of what the last compare reads and that compare, not n selects of a bool and a compare with zero (agx_nir_join_compares)"},
   {"tailif", AGX_G15_CF_TAILIF, "G15: an if without an else, or a loop, that ends another if keeps no level of its own: its lanes wait for the outer pop_exec, and its own is gone (agx_opt_tail_ifs)"},
   {"ahead", AGX_G15_CF_AHEAD, "G15: the texture and image reads right behind an if, whose coordinates the if does not make, are issued before it, beside the reads the if waits for: a filter's next tap (agx_nir_hoist_join_reads). Dropped where it makes the program spill more"},
   {"brkcopy", AGX_G15_CF_BRKCOPY, "G15: a conditional break's copies of the loop's results are made before its if, which becomes one instruction with the break, as Apple's (agx_opt_break_copies)"},
   {"groupid", AGX_G15_CF_GROUPID, "G15: a compute shader that reads textures and asks of its workgroup only where it is takes the workgroup's and the local position from the invocation's in the grid, so that its launch may group the invocations otherwise (agx_nir_lower_group_ids)"},
   {"lodfold", AGX_G15_CF_LODFOLD, "G15: an explicit LOD's sampler bias, view minimum and Direct3D step are one add and one max, their sums made ahead, not a conversion, two adds and a max (hk_nir_fold_lod_g15)"},
   {"loopscale", AGX_G15_CF_LOOPSCALE, "G15: in a loop, a sample's position that is a sum with an offset times a scale, both the same in every pass, is one ffma with the scaled offset, which moves out of the loop where registers allow (agx_nir_scale_in_loops)"},
   {"phimod", AGX_G15_CF_PHIMOD, "G15: a phi of absolute values or of negations is one of the values, the modifier behind it, where a float op reads it for free (agx_nir_opt_phi_mods)"},
   {"selchain", AGX_G15_CF_SELCHAIN, "G15: with selneg, the other value may be another select of float ALU results: min(min(|a|, |b|), |c|) as two selects, no third instruction for |c| (agx_optimizer_sel_fmov)"},
   {"scalelin", AGX_G15_CF_SCALELIN, "G15: (x * v + c) * u, v and u the draw's constants and c a power of two, is x * (u * v) + u * c, one instruction, its factors the preamble's: a position rebuilt from a pixel's place and a depth (agx_nir_scale_linear)"},
   {"sqrtadd", AGX_G15_CF_SQRTADD, "G15: sqrt(x) + c is one ffma of x's reciprocal root, x and c, as Apple's, not a multiply and an add, in compute shaders"},
   {"diffs", AGX_G15_CF_DIFFS, "G15: t - (z + d) in a block that has t - z is that less d, one instruction, as the samples of a march's step against the ray's depth (agx_nir_share_differences)"},
   {"tested", AGX_G15_CF_TESTED, "G15: with ahead, a texture read in an if that only asks whether the read's place is in a range, as a filter's taps at the picture's edge, issues before that if, which is then mostly a select (agx_nir_hoist_tested_reads)"},
   {"selhoist", AGX_G15_CF_SELHOIST, "G15: a min, max, and or or of two selects on one condition that pick the same value on one side is one select of the op, select(c, x, op(y, z)) for op(select(c, x, y), select(c, x, z)): a uniform condition's select of each gathered texel before their max is made once after it, as Apple's code has no select there (agx_nir_hoist_selects)"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_cf_opt, "AGX_G15_CF", agx_g15_cf_options,
                 AGX_G15_CF_DEFAULT)

uint32_t
agx_g15_cf(void)
{
   return debug_get_option_agx_g15_cf_opt();
}

/* clang-format off */
static const struct debug_named_value agx_g15_unpack_options[] = {
   {"f32", AGX_G15_UNPACK_F32, "G15: unpackUnorm4x8 as two hardware unpacks to 32-bit pairs (unpack rg8unorm, Apple's normflt), not four extracts, conversions and multiplies"},
   {"fields", AGX_G15_UNPACK_FIELDS, "G15: a shader's own unpacking of a 10:10:10:2 word, a byte or a 16-bit half (a field's extract, conversion and scale by a constant) by the hardware's unpack (unpack rgb10a2_unorm_to_float, rg8unorm, rg16unorm), as Apple's compiler does"},
   {"pkf", AGX_G15_UNPACK_PKF, "G15: a 10:10:10:2 normalized or 11:11:10 float word (a tile's, a vertex attribute's) unpacked and packed by one hardware instruction (unpack rgb10a2_unorm_to_float, rg11b10f_to_float; pack rgb10a2_unorm, rg11b10f), as Apple's, not a field's extract, conversion and scale each"},
   {"vtx", AGX_G15_UNPACK_VTX, "G15: a 16-bit normalized load (a vertex attribute's) as halves and one hardware unpack a pair (unpack rg16snorm, rg16unorm), as Apple's vertex code, not a conversion, multiply and clamp a channel; unpackSnorm2x16 and unpackUnorm2x16 the same"},
   {"dot8", AGX_G15_UNPACK_DOT8, "G15: a packed dot product of bytes (SPIR-V's OpSDot, D3D's dot4add) in floats, its bytes as half floats, not eight extracts and four integer multiplies (agx_nir_lower_dot8)"},
   {"sad", AGX_G15_UNPACK_SAD, "G15: a sum of absolute differences of bytes (D3D's msad4, a motion search) in floats, its bytes as half floats of the words they came from, not an extract a byte and four integer operations a difference (agx_nir_lower_sad)"},
   {"sadtg", AGX_G15_UNPACK_SADTG, "G15: threadgroup memory that only such sums read holds each word's even and odd bytes apart, split as it is written, not at each read (agx_nir_split_shared_bytes)"},
   DEBUG_NAMED_VALUE_END
};

static const struct debug_named_value agx_g15_fs_options[] = {
   {"centre", AGX_G15_FS_CENTRE, "G15: a Honeykrisp main shader built for its pipeline's one sample iterates its centroid and interpolateAtSample inputs at the pixel centre, the one sample's place, projected as Apple's, not from loaded coefficients (agx_nir_lower_interpolation)"},
   {"marks", AGX_G15_FS_MARKS, "G15: a draw that leaves colour targets or components out and reads none is opaque, and every draw marks the components it writes, as Metal's, so that the hardware drops the work behind it, not translucent with nothing marked (agx_fs_link_marks)"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_unpack_opt, "AGX_G15_UNPACK",
                 agx_g15_unpack_options, AGX_G15_UNPACK_DEFAULT)

uint32_t
agx_g15_unpack(void)
{
   return debug_get_option_agx_g15_unpack_opt();
}

AGX_G15_SWITCHES(agx_g15_fs_opt, "AGX_G15_FS", agx_g15_fs_options,
                 AGX_G15_FS_DEFAULT)

uint32_t
agx_g15_fs(void)
{
   return debug_get_option_agx_g15_fs_opt();
}

/* clang-format off */
static const struct debug_named_value agx_g15_lat_options[] = {
   {"load",   AGX_G15_LAT_LOAD,   "G15: issue device loads early as textures (agx_pressure_schedule)"},
   {"xblock", AGX_G15_LAT_XBLOCK, "G15: wait for a load or texture at its first reader in any block, not at each block's end (agx_insert_waits)"},
   {"crloop", AGX_G15_LAT_CRLOOP, "G15: a loop header's busy coordinate registers from its back edge, not all of them (agx3_assign_crs)"},
   {"fit",    AGX_G15_LAT_FIT,    "G15: an early schedule past the budget retried under a lower target, not dropped (agx_pressure_schedule)"},
   {"groups", AGX_G15_LAT_GROUPS, "G15: loads and textures in result groups 3, 4 and 5, and 1 in fragment and compute shaders, not 3 and 4 alone (agx_insert_waits)"},
   {"uniload", AGX_G15_LAT_UNILOAD, "G15: a load from a uniform address that several branches repeat is done once (agx_nir_merge_uniform_loads)"},
   {"gcm",    AGX_G15_LAT_GCM,    "G15: code that several branches repeat moves ahead of them (nir_opt_gcm, value numbering), not on by default"},
   {"fence",  AGX_G15_LAT_FENCE,  "G15: in control flow, the texture fence is waited for once on a path, not before each texture (agx_wait_pixel_mask)"},
   {"xfence", AGX_G15_LAT_XFENCE, "G15: with xblock, a pixel fence waits for reads of other blocks only (agx_insert_waits)"},
   {"spilled", AGX_G15_LAT_SPILLED, "G15: early issue in a shader whose pressure is over the registers too (agx_pressure_schedule)"},
   {"bfly", AGX_G15_LAT_BFLY, "G15: a shuffle_xor by a constant is one instruction, not four shuffles (agx_nir_lower_subgroups)"},
   {"batch", AGX_G15_LAT_BATCH, "G15: a load and a texture read say whether another follows close behind, as Apple's (agx3_mark_run)"},
   {"addr", AGX_G15_LAT_ADDR, "G15: a load's and a store's index in bytes where its shift is not the format's, not a 64-bit add before it (agx_nir_lower_address)"},
   {"shuf", AGX_G15_LAT_SHUF, "G15: a shuffle's lane from its own register, not copied to r0h first (agx_lower_divergent_shuffle)"},
   {"crshare", AGX_G15_LAT_CRSHARE, "G15: texture reads at the same coordinates in a block share their coordinate registers, written once (agx3_share_crs)"},
   {"pcomp",   AGX_G15_LAT_PCOMP, "G15: the preamble stores only the components of a vector that are read"},
   {"paddr",   AGX_G15_LAT_PADDR, "G15: a texture's descriptor address in the preamble is its table plus its whole index times 32, not the index's halves added one by one"},
   {"ldfree",  AGX_G15_LAT_LDFREE, "G15: the scheduler may reorder loads that no store or barrier separates"},
   {"plevel",  AGX_G15_LAT_PLEVEL, "G15: the preamble issues its loads level by level: all that need no other first, then those that need those"},
   {"mlevel",  AGX_G15_LAT_MLEVEL, "G15: the main program's blocks in the same way, within the early loads' budget, where they wait less by the same model"},
   {"sred",    AGX_G15_LAT_SRED, "G15: a reduction of the SIMD group or quad and the SIMD group's exclusive and inclusive scans of 16- and 32-bit values are one instruction (sRed, qRed), as Apple's, not shuffles (agx_nir_lower_subgroups)"},
   {"vec8",    AGX_G15_LAT_VEC8, "G15: a vector of bytes in one load"},
   {"cr3d",    AGX_G15_LAT_CR3D, "G15: a 3D read takes any free quad of coordinate registers, as Apple's, not cr0 alone"},
   {"crgrad",  AGX_G15_LAT_CRGRAD, "G15: a 1D or 2D read with gradients takes any free eight coordinate registers (cr0, cr8, cr16, cr24), as Apple's, not cr0 alone, so it does not wait for the one before it (agx3_assign_crs)"},
   {"tgidx",   AGX_G15_LAT_TGIDX, "G15: a threadgroup address c << k (k 1-4) as the instruction's index c and shift k, its base zero, as Apple's index form (agx_nir_shared_index, agx_local_index)"},
   {"tg",      AGX_G15_LAT_TG, "G15: threadgroup memory as Apple's: vector accesses, a constant offset in the instruction, loads issued early and waited for at their first reader"},
   {"loopthru", AGX_G15_LAT_LOOPTHRU, "G15: in a shader over the registers, a loop's blocks issue reads early within the budget without the values the loop carries through unread, which the spiller stores on the way in (agx_pressure_schedule)"},
   {"xthru", AGX_G15_LAT_XTHRU, "G15: in a shader over the registers, a block outside loops whose reads the budget held back is scheduled again without the values live through it unread, which the spiller stores before it (agx_pressure_schedule)"},
   {"lastuse", AGX_G15_LAT_LASTUSE, "G15: last-use marks in divergent blocks, by each lane's own liveness (agx_opt_register_cache)"},
   {"spaces", AGX_G15_LAT_SPACES, "G15: a read or write of threadgroup memory keeps no order with one of device memory, images or textures, which it cannot alias, as the barriers, atomics and coherent accesses still keep (agx_pressure_schedule)"},
   {"fitspill", AGX_G15_LAT_FITSPILL, "G15: a main program that spills where its early issue went past its own occupancy tier is compiled again within that tier (agx_compile_function_nir)"},
   {"srwait", AGX_G15_LAT_SRWAIT, "G15: a special register read (get_sr) waited for at its first reader, as Apple's, not at once (agx3_wait_srs)"},
   {"crxblock", AGX_G15_LAT_CRXBLK, "G15: with crshare, a texture read in a block that follows its only predecessor reads the crs of one there at the same coordinates (a branch side's read, as Apple's), and a shared read's coordinate registers count as unread, so their copies go (agx3_share_crs)"},
   {"onegroup", AGX_G15_LAT_ONEGROUP, "G15: with xblock, a read whose first reader is that of a group's reads in flight joins that group, as Apple's, so the reader waits for one group in its own field, not for two in a wait instruction (agx_insert_waits)"},
   {"cr64", AGX_G15_LAT_CR64, "G15: a texture read (not a gather) whose coordinates find cr0-cr31 held by reads in flight takes crs up to cr63, as Apple's, not a wait (agx3_assign_crs)"},
   {"fillearly", AGX_G15_LAT_FILLEARLY, "G15: a fill (a stack load after RA) takes the free register its block left untouched longest and issues as early in its block as that register allows, as Apple's are, not just before its reader (agx_opt_hoist_fills)"},
   {"pretry", AGX_G15_LAT_PRETRY, "G15: a preamble the allocator cannot fit is scheduled again with less of the file (120, then 88 halves) before it is dropped"},
   {"shrink", AGX_G15_LAT_SHRINK, "a vector load reads only the words its readers use, from the first of them, as Apple's (nir_opt_shrink_vectors in agx_optimize_loop_nir)"},
   {"licm",   AGX_G15_LAT_LICM, "G15: arithmetic a loop does the same in every pass done once before it, while the loop's registers stay within the program's peak or its occupancy tier (agx_opt_loop_motion)"},
   {"turns",  AGX_G15_LAT_TURNS, "G15: a loop whose subgroup takes turns by a value (x == readFirstInvocation(x)) runs every invocation's own in each pass (agx_nir_opt_turns)"},
   {"scswait", AGX_G15_LAT_SCSWAIT, "G15: a load of the ray unit's SCS memory waited for at its first reader (agx3_wait_tile_loads)"},
   {"raylat", AGX_G15_LAT_RAYLAT, "G15: the ray unit's programs ordered by every instruction's latency (agx_pressure_schedule)"},
   {"raylive", AGX_G15_LAT_RAYLIVE, "G15: a value held over a ray is made again behind it where constants, uniforms, the invocation's place and what is held anyway make it (agx_nir_remake_past_rays)"},
   {"records", AGX_G15_LAT_RECORDS, "G15: a loop whose records lie in their buffer whole or not at all asks once a record, behind one test before it (agx_nir_opt_records)"},
   {"memoff", AGX_G15_LAT_MEMOFF, "G15: a constant in a load's or a store's address is the instruction's byte offset, as Apple's, not an addition before it (agx_nir_lower_address)"},
   {"shfl", AGX_G15_LAT_SHFL, "G15: the bit interleave of an image atomic's address is one instruction (shfl), as Apple's, not shifts and masks (lower_interleave_g15)"},
   {"check",  AGX_G15_LAT_CHECK,  "G15, debug builds: check every load's and texture's wait over every path (agx_check_waits), whichever arms are on"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_lat, "AGX_G15_LAT", agx_g15_lat_options,
                 AGX_G15_LAT_DEFAULT)
DEBUG_GET_ONCE_NUM_OPTION(agx_g15_tex_budget, "AGX_G15_TEX_BUDGET", -2)
DEBUG_GET_ONCE_NUM_OPTION(agx_g15_cs_tex_budget, "AGX_G15_CS_TEX_BUDGET", -8)
DEBUG_GET_ONCE_NUM_OPTION(agx_g15_spill_budget, "AGX_G15_SPILL_BUDGET", 0)

/* clang-format off */
static const struct debug_named_value agx_g15_spill_options[] = {
   {"st",   AGX_G15_SPILL_ST,   "G15: spills and fills through the stack registers (mov stN, get_stack), not ldtps and sttps (agx_lower_spill, a3_stack_mem)"},
   {"swap", AGX_G15_SPILL_SWAP, "G15: a parallel copy's cycle through a free register, n + 1 moves, not n - 1 xor swaps (agx_lower_parallel_copy)"},
   {"phi",  AGX_G15_SPILL_PHI,  "a phi takes the register most of its sources are in, before the phis no source's register is free for (pick_phi_reg)"},
   {"want", AGX_G15_SPILL_WANT, "the register a join's other sources are in is kept for the sources defined later (want_reg)"},
   {"pack", AGX_G15_SPILL_PACK, "a value takes the free register in the fullest group of 8 halves, which keeps whole groups free (find_regs_packed)"},
   {"immphi", AGX_G15_SPILL_IMMPHI, "G15: a spilled phi's constant or uniform source is written to its slot on the edge, not copied there from a slot the program's start fills (agx_spill, do_copy)"},
   {"far", AGX_G15_SPILL_FAR, "G15: a join does not reload a value that only some of its predecessors hold in a register when its next use is 200 instructions or more away and every predecessor holding it has stored it already; it is filled at its use (compute_w_entry)"},
   {"join", AGX_G15_SPILL_JOIN, "G15: a join's live-in values take the registers of the predecessor that kept the most of them where the join's dominator had them, not always the first predecessor's: a value moved inside an if is moved back once at that side's end, not at every enclosing if's other side and the loop's back edge (reserve_live_in)"},
   {"split", AGX_G15_SPILL_SPLIT, "G15: a vector whose split gives a join's sources (a texture's result on one side of an if) takes the registers the join's other sources are in, as the scalars would: the side's copies before the join go (pick_regs)"},
   {"war", AGX_G15_SPILL_WAR, "G15: a spill to a stack register waits for the fills of it still in flight, as Apple's (agx3_wait_fills)"},
   {"nearphi", AGX_G15_SPILL_NEARPHI, "G15: a phi used soon after its join stays a register candidate when a predecessor has its source in memory: that edge fills the source (once for every phi it feeds) instead of every predecessor storing its own and the join filling them all (compute_w_entry)"},
   {"edge", AGX_G15_SPILL_EDGE, "G15: the copies between spill slots on a join's edge go through registers free there, or saved around them, and a program that spills holds none back for them: r1-r3, and below the table base pairs what those left unused (emit_edge_copies)"},
   {"immonce", AGX_G15_SPILL_IMMONCE, "G15: a constant or uniform that a join's edge puts in several spill slots is moved to the copies' register once, or taken from the register it goes to on that edge (copy_constants_once)"},
   {"top", AGX_G15_SPILL_TOP, "G15: where no value is wider than 8 halves, the register file ends at r93 as Apple's, not at r91, the last multiple of 8 halves: r92 and r93 hold values of 4 halves or fewer (agx_g15_file_align), in a program with no value bound below the file (live range splitting's fallback for one can find no region for what it moves: Elden Ring)"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_spill, "AGX_G15_SPILL",
                 agx_g15_spill_options, AGX_G15_SPILL_DEFAULT)

/* clang-format off */
static const struct debug_named_value agx_g15_texops_options[] = {
   {"direct",    AGX_G15_TEXOPS_DIRECT,    "G15: a texture coordinate's last ALU op (fadd, fmul, ffma, a bitop, a select) writes its cr itself (agx3_assign_crs)"},
   {"nocollect", AGX_G15_TEXOPS_NOCOLLECT, "G15: a coordinate's cr is moved from where the coordinate lives, the coordinate vector's copies dropped (agx3_assign_crs)"},
   {"holdbase",  AGX_G15_TEXOPS_HOLDBASE,  "G15: a reserved pair that holds a register table base is not moved again while the register keeps it (agx_lower_g15_tex_base)"},
   {"lowpairs",  AGX_G15_TEXOPS_LOWPAIRS,  "G15: a uniform texture or sampler index's descriptor address in a preamble pair below u32, named with index 0 (agx_nir_opt_preamble)"},
   {"txfss",     AGX_G15_TEXOPS_TXFSS,     "G15, with lowpairs: a fetch's sampler, the entry after its texture, from the texture's pair with index 1"},
   {"fwdbase",   AGX_G15_TEXOPS_FWDBASE,   "G15: a register table base read by one texture alone is computed into its reserved pair (agx_lower_g15_tex_base)"},
   {"loopbase",  AGX_G15_TEXOPS_LOOPBASE,  "G15: a loop whose textures all take one uniform table base through a reserved pair has it moved there once before the loop, not in each pass (agx_lower_g15_tex_base)"},
   {"layer0",    AGX_G15_TEXOPS_LAYER0,    "G15: a 2D array's layer 0 by construction is the sample's immediate, an explicit level F42's (a constant or a uniform), as Apple's"},
   {"masked",    AGX_G15_TEXOPS_MASKED,    "G15: a read of some channels takes registers for those alone, as Apple's (G13's reads write four whatever the mask)"},
   {"grads",     AGX_G15_TEXOPS_GRADS,     "G15, with nocollect and direct: a gradient read's gradient words and minimum LOD as its coordinates, and a coordinate or gradient vector's copy that several textures read dropped for all of them (agx3_assign_crs)"},
   {"f42hi",     AGX_G15_TEXOPS_F42HI,     "G15, with layer0: a q5.6 level or bias beside an immediate layer, F42's uniform, anywhere below u256 (its 9-bit index), as Apple's: a texture's other uniforms stay below u128"},
   {"gather0",   AGX_G15_TEXOPS_GATHER0,   "G15, with layer0: a gather of a 2D array's layer 0 by construction without a compare in the same form, its layer the immediate, two crs, not four (Apple's code 13, with a constant offset 795, bit 84 clear)"},
   {"imgw",      AGX_G15_TEXOPS_IMGW,      "G15, with nocollect: an image write's coordinates and data are moved to their crs from where they live, the vectors' copies dropped, as Apple's (agx3_assign_crs)"},
   {"hidx",      AGX_G15_TEXOPS_HIDX,      "G15, with lowpairs: a texture's or sampler's index the main program computes from uniforms alone moves to the preamble even where it saves less than its move, so the handle takes a pair (agx_nir_opt_preamble)"},
   {"idirect",   AGX_G15_TEXOPS_IDIRECT,   "G15, with direct: a coordinate's last asr, bfeil or float-to-integer convert writes its cr itself, as Apple's (asr cr0, r11.sx, 4; convert f_to_s32, cr2, r6), not a register and a mov, also right before the texture (agx3_assign_crs)"},
   {"sdirect",   AGX_G15_TEXOPS_SDIRECT,   "G15, with direct: an integer select or min/max (smin, umin, smax, umax) writes its texture's cr also right before the texture, as Apple's (smin cr3, ^r7, u27 then texture_load), not a register and a mov (agx3_assign_crs)"},
   {"vdirect",   AGX_G15_TEXOPS_VDIRECT,   "G15: an output's last ALU op (fadd, fmul, ffma, a bitop, a select) writes its st_var's cr itself, as Apple's vertex shaders (fadd cr3, ^r0, u27 then st_var ^cr3), not a register and a mov (agx3_assign_crs)"},
   {"uidx",      AGX_G15_TEXOPS_UIDX,      "G15: a uniform texture or sampler index that gets no lowpairs pair in a 64-bit preamble slot below u64 the instruction reads (ts/ss bit 0 with bit 8), on its descriptor set's pushed table; a wide index whole (agx_nir_opt_preamble)"},
   {"fillgap",   AGX_G15_TEXOPS_FILLGAP,   "G15, with direct: an ALU instruction after a texture moves between the texture and the float ALU op that ends a coordinate right before it, which then writes the cr itself (agx3_assign_crs)"},
   {"wordgap",   AGX_G15_TEXOPS_WORDGAP,   "G15, with direct: the float ALU op that ends a coordinate writes its cr itself also where only the read's own level, bias, offset, minimum or reference word stands between the two, as Apple's (ffma cr1 then pack_smpir2 cr3)"},
   {"byaddr",    AGX_G15_TEXOPS_BYADDR,    "G15: a compute loop's nearest samples of one channel load an uncompressed r16 image's texels by their address where the descriptors allow it, the loop split by that (agx_nir_read_texels)"},
   {"tabpair",   AGX_G15_TEXOPS_TABPAIR,   "G15, with lowpairs: the textures and samplers at constant offsets from one draw-constant index past 16 bits (a descriptor table's) share the address of that index, one pair, and name their offsets as immediates (lower_wide_handle_g15, agx_nir_opt_preamble)"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(agx_g15_texops_opt, "AGX_G15_TEXOPS",
                 agx_g15_texops_options, AGX_G15_TEXOPS_DEFAULT)

uint32_t
agx_g15_texops(void)
{
   return debug_get_option_agx_g15_texops_opt();
}

uint64_t
agx_g15_latency(void)
{
   return debug_get_option_agx_g15_lat();
}

int32_t
agx_g15_tex_budget(void)
{
   return debug_get_option_agx_g15_tex_budget();
}

int32_t
agx_g15_cs_tex_budget(void)
{
   return debug_get_option_agx_g15_cs_tex_budget();
}

int32_t
agx_g15_spill_budget(void)
{
   return debug_get_option_agx_g15_spill_budget();
}

uint32_t
agx_g15_spill(void)
{
   return debug_get_option_agx_g15_spill();
}

/* The arms in force, for the drivers' cache keys: AGX_G15_LAT in bits 0 up,
 * AGX_G15_SPILL 8 up, AGX_G15_TEXOPS 16 up, AGX_G15_MINLOD 24 up and the
 * budget 32 up. The register file's bound (AGX_G15_MAX_REG), the compute
 * programs' bound by their workgroup (AGX_G15_WG_CAP) and the early samples'
 * slack (AGX_G15_TEX_SLACK) change the code too, and no bit is left: each is
 * a 64-bit tag mixed in when it is not its default, so that the default's key,
 * and the caches made under it, stay as they were. */
/* The ALU instructions of an if's two sides that are run on every lane, a
 * select picking the result (nir_opt_peephole_select); a G15 arm */
DEBUG_GET_ONCE_NUM_OPTION(agx_g15_if_limit, "AGX_G15_IF_LIMIT", 8)

unsigned
agx_g15_if_limit(void)
{
   return debug_get_option_agx_g15_if_limit();
}

uint64_t
agx_g15_latency_key(void)
{
   uint64_t key = (agx_g15_latency() & 0xff) |
                  ((uint64_t)(agx_g15_spill() & 0xff) << 8) |
                  ((uint64_t)(agx_g15_texops() & 0xff) << 16) |
                  ((uint64_t)agx_g15_minlod() << 24) |
                  ((uint64_t)(uint32_t)agx_g15_tex_budget() << 32);

   /* AGX_G15_CS_TEX_BUDGET */
   key ^= 0x9e3779b97f4a7c15ull * (uint64_t)(uint32_t)agx_g15_cs_tex_budget();

   /* AGX_G15_TEXOPS past its 8 bits */
   if (agx_g15_texops() >> 8)
      key ^= 0x8cb92ba72f3d8dd7ull * (1 + (uint64_t)(agx_g15_texops() >> 8));

   /* AGX_G15_SPILL past its 8 bits */
   if (agx_g15_spill() >> 8)
      key ^= 0xe7037ed1a0b428dbull * (1 + (uint64_t)(agx_g15_spill() >> 8));

   /* AGX_G15_LAT past its 8 bits */
   if (agx_g15_latency() >> 8)
      key ^= 0xff51afd7ed558ccdull * (1 + (uint64_t)(agx_g15_latency() >> 8));

   if (agx_g15_max_reg())
      key ^= 0x9e3779b97f4a7c15ull * (1 + (uint64_t)agx_g15_max_reg());

   if (agx_g15_spill_budget())
      key ^= 0xc4ceb9fe1a85ec53ull *
             (1 + (uint64_t)(uint32_t)agx_g15_spill_budget());

   if (!agx_g15_wg_cap())
      key ^= 0xc2b2ae3d27d4eb4full;

   if (agx_g15_tex_slack() != AGX_G15_MAX_HALFREGS) {
      key ^= 0x165667b19e3779f9ull *
             (1 + (uint64_t)(uint32_t)agx_g15_tex_slack());
   }

   if (agx_g15_if_limit() != 8)
      key ^= 0x27d4eb2f165667c5ull * (1 + (uint64_t)agx_g15_if_limit());

   if (!agx_img_fence_tail())
      key ^= 0xbf58476d1ce4e5b9ull;

   if (agx_g15_pre() != AGX_G15_PRE_DEFAULT)
      key ^= 0x94d049bb133111ebull * (1 + (uint64_t)agx_g15_pre());

   if (agx_g15_cf() != AGX_G15_CF_DEFAULT)
      key ^= 0xd6e8feb86659fd93ull * (1 + (uint64_t)agx_g15_cf());

   if (agx_g15_unpack() != AGX_G15_UNPACK_DEFAULT)
      key ^= 0x5851f42d4c957f2dull * (1 + (uint64_t)agx_g15_unpack());
   if (agx_g15_fs() != AGX_G15_FS_DEFAULT)
      key ^= 0xa0761d6478bd642full * (1 + (uint64_t)agx_g15_fs());

   return key;
}

static agx_index
agx_cached_preload(agx_context *ctx, unsigned base, enum agx_size size)
{
   if (agx_is_null(ctx->preloaded[base])) {
      agx_block *block = agx_start_block(ctx);
      agx_builder b = agx_init_builder(ctx, agx_before_block(block));
      ctx->preloaded[base] = agx_preload(&b, agx_register(base, size));
   }

   return ctx->preloaded[base];
}

static agx_index
agx_tess_coord_x(agx_builder *b)
{
   return agx_cached_preload(b->shader, 4, AGX_SIZE_32);
}

static agx_index
agx_tess_coord_y(agx_builder *b)
{
   return agx_cached_preload(b->shader, 6, AGX_SIZE_32);
}

static agx_index
agx_vertex_id_zero_base(agx_builder *b)
{
   return agx_cached_preload(b->shader, AGX_ABI_VIN_VERTEX_ID_ZERO_BASE,
                             AGX_SIZE_32);
}

/* G15 programs read a value the hardware gives them in a special register once,
 * at the start of the shader */
static agx_index
agx_cached_sr(agx_context *ctx, agx_index *cache, enum agx_sr sr)
{
   if (agx_is_null(*cache)) {
      agx_builder b = agx_init_builder(ctx, agx_before_function(ctx));
      *cache = agx_get_sr(&b, 32, sr);
   }

   return *cache;
}

/* The vertex and instance IDs: G13 preloads them (r5 and r6), G15's vertex
 * shaders read special registers (as demo15's does). A vertex shader linked
 * after a prolog takes the prolog's exports in r5 and r6 instead, as on G13,
 * since the prolog remaps the vertex ID for adjacency. A software vertex shader
 * (compute) keeps the preloaded ABI. */
static bool
agx_ids_in_sr(const agx_builder *b)
{
   return b->shader->key->dev.gpu_generation >= 15 &&
          b->shader->stage == MESA_SHADER_VERTEX && !b->shader->key->vs_prolog;
}

static agx_index
agx_vertex_id(agx_builder *b)
{
   if (agx_ids_in_sr(b)) {
      return agx_cached_sr(b->shader, &b->shader->vertex_id_sr,
                           AGX_SR_VERTEX_ID);
   }

   return agx_cached_preload(b->shader, AGX_ABI_VIN_VERTEX_ID, AGX_SIZE_32);
}

static agx_index
agx_instance_id(agx_builder *b)
{
   if (agx_ids_in_sr(b)) {
      return agx_cached_sr(b->shader, &b->shader->instance_id_sr,
                           AGX_SR_INSTANCE_ID);
   }

   return agx_cached_preload(b->shader, AGX_ABI_VIN_INSTANCE_ID, AGX_SIZE_32);
}

#define VARYING_NUM_COMPONENTS (VARYING_SLOT_MAX * 4)

struct coefficient_info {
   BITSET_DECLARE(smooth, VARYING_NUM_COMPONENTS);
   BITSET_DECLARE(flat, VARYING_NUM_COMPONENTS);
   BITSET_DECLARE(noperspective, VARYING_NUM_COMPONENTS);

   /* Per-vertex inputs, flat at each of the primitive's three vertices */
   BITSET_DECLARE(vertex[3], VARYING_NUM_COMPONENTS);
};

static BITSET_WORD *
bitset_for_interp(struct coefficient_info *info, enum glsl_interp_mode mode)
{
   /* clang-format off */
   switch (mode) {
   case INTERP_MODE_NONE:
   case INTERP_MODE_SMOOTH:         return info->smooth;
   case INTERP_MODE_NOPERSPECTIVE:  return info->noperspective;
   case INTERP_MODE_FLAT:           return info->flat;
   default:                         UNREACHABLE("invalid interp mode");
   }
   /* clang-format on */
}

static bool
gather_cf(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   /* First handle frag coord loads */
   struct coefficient_info *info = data;
   if (intr->intrinsic == nir_intrinsic_load_frag_coord_z) {
      BITSET_SET(info->noperspective, VARYING_SLOT_POS + 2);
      return false;
   }
   if (intr->intrinsic == nir_intrinsic_load_frag_coord_w) {
      BITSET_SET(info->noperspective, VARYING_SLOT_POS + 3);
      return false;
   }

   /* Look for input loads and grab the instruction with the interp mode */
   nir_intrinsic_instr *bary;
   unsigned nr = 1;

   if (intr->intrinsic == nir_intrinsic_load_coefficients_agx) {
      bary = intr;
      /* Always load a scalar */
   } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      bary = nir_src_as_intrinsic(intr->src[0]);
      nr = intr->num_components;

      /* Perspective interpolation internally reads W */
      if (nir_intrinsic_interp_mode(bary) != INTERP_MODE_NOPERSPECTIVE)
         BITSET_SET(info->noperspective, VARYING_SLOT_POS + 3);
   } else {
      return false;
   }

   BITSET_WORD *set = bitset_for_interp(data, nir_intrinsic_interp_mode(bary));
   if (intr->intrinsic == nir_intrinsic_load_coefficients_agx &&
       nir_intrinsic_base(intr)) {
      assert(nir_intrinsic_interp_mode(intr) == INTERP_MODE_FLAT);
      set = info->vertex[nir_intrinsic_base(intr) - 1];
   }

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_src *offset = nir_get_io_offset_src(intr);

   /* Mark the exact range for direct loads to minimize CF registers, but mark a
    * conservative bounding range for indirect array access.
    */
   if (nir_src_is_const(*offset)) {
      unsigned location = sem.location + nir_src_as_uint(*offset);
      unsigned start_comp = (location * 4) + nir_intrinsic_component(intr);

      BITSET_SET_COUNT(set, start_comp, nr);
   } else {
      unsigned start_comp = (sem.location * 4) + nir_intrinsic_component(intr);
      bool compact = sem.location == VARYING_SLOT_CLIP_DIST0 ||
                     sem.location == VARYING_SLOT_CLIP_DIST1;
      unsigned stride = compact ? 1 : 4;

      /* For now we have to assign CF for the whole vec4 to make indirect
       * indexiing work. This could be optimized later.
       */
      nr = stride;

      for (unsigned i = 0; i < sem.num_slots; ++i) {
         BITSET_SET_COUNT(set, start_comp + (i * stride), nr);
      }
   }

   return false;
}

/*
 * We assign all coefficient registers up front to ensure we have a consistent
 * layout required for indirects to work.
 */
static void
assign_coefficient_regs(nir_shader *nir, struct agx_varyings_fs *var)
{
   struct coefficient_info info = {0};
   nir_shader_intrinsics_pass(nir, gather_cf, nir_metadata_all, &info);

   /* W */
   if (BITSET_TEST(info.noperspective, VARYING_SLOT_POS + 3)) {
      var->bindings[var->nr_bindings++] = (struct agx_cf_binding){
         .cf_base = var->nr_cf++,
         .slot = VARYING_SLOT_POS,
         .offset = 3,
         .count = 1,
         .smooth = true,
      };
   }

   /* Z */
   if (BITSET_TEST(info.noperspective, VARYING_SLOT_POS + 2)) {
      var->bindings[var->nr_bindings++] = (struct agx_cf_binding){
         .cf_base = var->nr_cf++,
         .slot = VARYING_SLOT_POS,
         .offset = 2,
         .count = 1,
         .smooth = true,
      };

      var->reads_z = true;
   }

   static_assert(VARYING_SLOT_POS == 0, "special and handled first");

   for (unsigned i = VARYING_SLOT_POS + 1; i < VARYING_SLOT_MAX; ++i) {
      bool smooth = BITSET_TEST_COUNT(info.smooth, i * 4, 4);
      bool flat = BITSET_TEST_COUNT(info.flat, i * 4, 4);
      bool noperspective = BITSET_TEST_COUNT(info.noperspective, i * 4, 4);

      if (!(smooth || flat || noperspective))
         continue;

      /* From the GLSL 4.60 spec ("Input Layout Qualifiers"):
       *
       *    when location aliasing, the aliases sharing the location must have
       *    the same underlying numerical type and bit width (floating-point or
       *    integer, 32-bit versus 64-bit, etc.) and the same auxiliary storage
       *    and interpolation qualification.
       *
       * SPIR-V should obey this as well although the spec text is muddier.
       */
      assert((smooth + flat + noperspective) == 1 &&
             "slots must have consistent interpolation");

      BITSET_WORD *set = smooth ? info.smooth
                         : flat ? info.flat
                                : info.noperspective;

      /* Find the start offset */
      unsigned offset = 0;
      for (offset = 0; offset < 4 && !BITSET_TEST(set, (i * 4) + offset);
           ++offset)
         ;

      /* Find the end offset. TODO: Do we ever need to split into two bindings
       * to handle e.g. x_zw read masks?
       */
      unsigned count = 0;
      for (unsigned c = offset; c < 4; ++c) {
         if (BITSET_TEST(set, (i * 4) + c))
            count = c - offset + 1;
      }
      assert(count >= 1 && (count + offset) <= 4);

      var->bindings[var->nr_bindings++] = (struct agx_cf_binding){
         .cf_base = var->nr_cf,
         .slot = i,
         .offset = offset,
         .count = count,
         .smooth = !flat,
         .perspective = smooth,
      };

      var->nr_cf += count;
   }

   /* Per-vertex inputs: one binding at shade model "flat vertex 1", whose
    * register holds the primitive's three vertices' values as its three
    * coefficients (flatprobe: register k is vertex k, in the primitive's
    * order), over the range read at any vertex.
    */
   for (unsigned i = VARYING_SLOT_POS + 1; i < VARYING_SLOT_MAX; ++i) {
      unsigned offset = 4, end = 0;

      for (unsigned v = 0; v < 3; ++v) {
         for (unsigned c = 0; c < 4; ++c) {
            if (BITSET_TEST(info.vertex[v], (i * 4) + c)) {
               offset = MIN2(offset, c);
               end = MAX2(end, c + 1);
            }
         }
      }

      if (offset >= end)
         continue;

      var->bindings[var->nr_bindings++] = (struct agx_cf_binding){
         .cf_base = var->nr_cf,
         .slot = i,
         .offset = offset,
         .count = end - offset,
         .flat_vertex = 2,
      };

      var->nr_cf += end - offset;
   }
}

static agx_index
agx_get_cf(agx_context *ctx, gl_varying_slot slot, unsigned offset,
           unsigned flat_vertex)
{
   struct agx_varyings_fs *varyings = &ctx->out->varyings.fs;

   /* We already have an appropriate binding, find it */
   for (unsigned b = 0; b < varyings->nr_bindings; ++b) {
      if (varyings->bindings[b].slot == slot &&
          varyings->bindings[b].flat_vertex == flat_vertex &&
          (slot != VARYING_SLOT_POS ||
           offset == varyings->bindings[b].offset)) {

         signed cf_offset = offset - varyings->bindings[b].offset;
         assert(cf_offset >= 0);

         return agx_immediate(varyings->bindings[b].cf_base + cf_offset);
      }
   }

   UNREACHABLE("all coefficient registers preassigned");
}

/* Builds a 64-bit hash table key for an index */
static uint64_t
agx_index_to_key(agx_index idx)
{
   STATIC_ASSERT(sizeof(idx) <= sizeof(uint64_t));

   uint64_t key = 0;
   memcpy(&key, &idx, sizeof(idx));
   return key;
}

/*
 * Extract a single channel out of a vector source. We split vectors with
 * p_split so we can use the split components directly, without emitting a
 * machine instruction. This has advantages of RA, as the split can usually be
 * optimized away.
 */
static agx_index
agx_emit_extract(agx_builder *b, agx_index vec, unsigned channel)
{
   agx_index *components = _mesa_hash_table_u64_search(b->shader->allocated_vec,
                                                       agx_index_to_key(vec));

   assert(components != NULL && "missing agx_emit_collect_to");

   return components[channel];
}

static agx_index
agx_extract_nir_src(agx_builder *b, nir_src src, unsigned channel)
{
   agx_index idx = agx_src_index(&src);

   /* We only deal with scalars, extract a single scalar if needed */
   if (nir_src_num_components(src) > 1)
      return agx_emit_extract(b, idx, channel);
   else
      return idx;
}

static void
agx_cache_collect(agx_builder *b, agx_index dst, unsigned nr_srcs,
                  agx_index *srcs)
{
   /* Lifetime of a hash table entry has to be at least as long as the table */
   agx_index *channels = ralloc_array(b->shader, agx_index, nr_srcs);

   for (unsigned i = 0; i < nr_srcs; ++i)
      channels[i] = srcs[i];

   _mesa_hash_table_u64_insert(b->shader->allocated_vec, agx_index_to_key(dst),
                               channels);
}

/*
 * Combine multiple scalars into a vector destination. This corresponds to
 * collect, lowered to moves (a shuffle in general) after register allocation.
 *
 * To optimize vector extractions, we record the individual channels
 */
static agx_instr *
agx_emit_collect_to(agx_builder *b, agx_index dst, unsigned nr_srcs,
                    agx_index *srcs)
{
   agx_cache_collect(b, dst, nr_srcs, srcs);

   if (nr_srcs == 1)
      return agx_mov_to(b, dst, srcs[0]);

   agx_instr *I = agx_collect_to(b, dst, nr_srcs);

   agx_foreach_src(I, s)
      I->src[s] = srcs[s];

   return I;
}

static agx_index
agx_emit_collect(agx_builder *b, unsigned nr_srcs, agx_index *srcs)
{
   agx_index dst = agx_vec_temp(b->shader, srcs[0].size, nr_srcs);
   agx_emit_collect_to(b, dst, nr_srcs, srcs);
   return dst;
}

static agx_index
agx_vec2(agx_builder *b, agx_index s0, agx_index s1)
{
   return agx_emit_collect(b, 2, (agx_index[]){s0, s1});
}

static agx_index
agx_pad_to_32(agx_builder *b, agx_index s)
{
   assert(s.size == AGX_SIZE_16);
   assert(agx_channels(s) == 1);

   agx_index srcs[2] = {s, agx_undef(AGX_SIZE_16)};
   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 1);
   agx_emit_collect_to(b, dst, 2, srcs);
   return dst;
}

static agx_index
agx_recollect_vector(agx_builder *b, nir_src vec)
{
   agx_index comps[4];
   unsigned nr = nir_src_num_components(vec);

   for (unsigned i = 0; i < nr; ++i)
      comps[i] = agx_extract_nir_src(b, vec, i);

   return agx_emit_collect(b, nr, comps);
}

/*
 * Extract the lower or upper N-bits from a (2*N)-bit quantity. We use a split
 * without null destinations to let us CSE (and coalesce) the splits when both x
 * and y are split.
 */
static agx_instr *
agx_subdivide_to(agx_builder *b, agx_index dst, agx_index s0, unsigned comp)
{
   assert((s0.size == (dst.size + 1)) && "only 2x subdivide handled");
   assert((comp == 0 || comp == 1) && "too many components");

   /* Handle immediates specially so we don't have to constant fold splits. */
   if (s0.type == AGX_INDEX_IMMEDIATE) {
      unsigned bits = 16 * agx_size_align_16(dst.size);
      return agx_mov_imm_to(b, dst, (s0.value >> bits) & BITFIELD64_MASK(bits));
   }

   agx_instr *split = agx_split(b, 2, s0);
   split->dest[comp] = dst;
   split->dest[1 - comp] = agx_temp(b->shader, dst.size);
   return split;
}

void
agx_block_add_successor(agx_block *block, agx_block *successor)
{
   assert(block != NULL && successor != NULL);

   /* Cull impossible edges */
   if (block->unconditional_jumps)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(block->successors); ++i) {
      if (block->successors[i]) {
         if (block->successors[i] == successor)
            return;
         else
            continue;
      }

      block->successors[i] = successor;
      util_dynarray_append(&successor->predecessors, block);
      return;
   }

   UNREACHABLE("Too many successors");
}

/*
 * Splits an n-component vector (vec) into n scalar destinations (dests) using a
 * split pseudo-instruction.
 *
 * Pre-condition: dests is filled with agx_null().
 */
static void
agx_emit_split(agx_builder *b, agx_index *dests, agx_index vec, unsigned n)
{
   agx_instr *I = agx_split(b, n, vec);

   agx_foreach_dest(I, d) {
      dests[d] = agx_temp(b->shader, vec.size);
      I->dest[d] = dests[d];
   }
}

static void
agx_emit_cached_split(agx_builder *b, agx_index vec, unsigned n)
{
   agx_index dests[4] = {agx_null(), agx_null(), agx_null(), agx_null()};
   agx_emit_split(b, dests, vec, n);
   agx_cache_collect(b, vec, n, dests);
}

static void
agx_emit_load_const(agx_builder *b, nir_load_const_instr *instr)
{
   /* Ensure we've been scalarized and bit size lowered */
   unsigned bit_size = instr->def.bit_size;
   assert(instr->def.num_components == 1);

   /* Emit move, later passes can inline/push if useful */
   agx_mov_imm_to(b, agx_def_index(&instr->def),
                  nir_const_value_as_uint(instr->value[0], bit_size));
}

/*
 * Implement mul_high of 32-bit sources by doing a 32x32->64-bit multiply and
 * extracting only the high word.
 */
static agx_instr *
agx_mul_high_to(agx_builder *b, agx_index dst, agx_index P, agx_index Q,
                bool is_signed)
{
   assert(P.size == Q.size && "source sizes must match");
   assert(P.size == dst.size && "dest size must match");
   assert(P.size != AGX_SIZE_64 && "64x64 multiply should have been lowered");

   static_assert(AGX_SIZE_64 == (AGX_SIZE_32 + 1), "enum wrong");
   static_assert(AGX_SIZE_32 == (AGX_SIZE_16 + 1), "enum wrong");

   if (!is_signed) {
      P = agx_abs(P);
      Q = agx_abs(Q);
   }

   agx_index product = agx_temp(b->shader, P.size + 1);
   agx_imad_to(b, product, P, Q, agx_zero(), 0);

   return agx_subdivide_to(b, dst, product, 1);
}

static enum agx_format
agx_format_for_pipe(enum pipe_format format)
{
#define CASE(x)                                                                \
   if (format == (enum pipe_format)AIL_ISA_FORMAT_##x)                         \
      return AGX_FORMAT_##x;

   CASE(I8);
   CASE(I16);
   CASE(I32);
   CASE(F16);
   CASE(U8NORM);
   CASE(S8NORM);
   CASE(U16NORM);
   CASE(S16NORM);
   CASE(RGB10A2);
   CASE(SRGBA8);
   CASE(RG11B10F);
   CASE(RGB9E5);

#undef CASE
   UNREACHABLE("Invalid format");
}

static agx_index
cf_for_intrinsic(agx_builder *b, nir_intrinsic_instr *intr)
{
   /* Determine the base location, taking into account a constant offset */
   unsigned location = nir_intrinsic_io_semantics(intr).location;
   bool compact = location == VARYING_SLOT_CLIP_DIST0 ||
                  location == VARYING_SLOT_CLIP_DIST1;

   nir_src *offset = nir_get_io_offset_src(intr);
   if (nir_src_is_const(*offset)) {
      /* XXX: NIR is broken and uses constant offsets in slots but dynamic
       * offsets in scalars for compact varyings. This needs to be fixed
       * upstream.
       */
      location += nir_src_as_uint(*offset);
   }

   unsigned flat_vertex = intr->intrinsic == nir_intrinsic_load_coefficients_agx
                             ? nir_intrinsic_base(intr)
                             : 0;
   agx_index I = agx_get_cf(b->shader, location, nir_intrinsic_component(intr),
                            flat_vertex);

   /* If we have a non-constant offset, we add it to the CF. Offsets are in
    * vec4 slots (unless we're compact) but the CF is in components, so we need
    * to shift the offset by 2 before adding.
    */
   if (!nir_src_is_const(*offset)) {
      I = agx_iadd(b, I, agx_src_index(offset), compact ? 0 : 2);
   }

   return I;
}

static enum agx_interpolation
agx_interp_for_bary(nir_intrinsic_instr *bary, agx_index *sample_index)
{
   switch (bary->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      return AGX_INTERPOLATION_CENTER;

   case nir_intrinsic_load_barycentric_centroid:
      return AGX_INTERPOLATION_CENTROID;

   case nir_intrinsic_load_barycentric_at_sample:
      *sample_index = agx_src_index(&bary->src[0]);
      return AGX_INTERPOLATION_SAMPLE;

   default:
      UNREACHABLE("should have been lowered");
   }
}

static void
agx_emit_load_vary(agx_builder *b, agx_index dest, nir_intrinsic_instr *instr)
{
   ASSERTED unsigned components = instr->num_components;
   nir_intrinsic_instr *bary = nir_src_as_intrinsic(instr->src[0]);

   assert(components >= 1 && components <= 4);

   agx_index sample_index = agx_zero();
   enum agx_interpolation interp = agx_interp_for_bary(bary, &sample_index);

   /* A constant sample index is an immediate for G15's iter (samples 0-3) */
   if (b->shader->key->dev.gpu_generation >= 15 &&
       interp == AGX_INTERPOLATION_SAMPLE && nir_src_is_const(bary->src[0]))
      sample_index = agx_immediate(nir_src_as_uint(bary->src[0]));

   /* G15's iter takes a pixel location (the centre or samples 0-3) or the
    * coordinates itrcoords computes from a 32-bit register: a sample index
    * in its low half, or for the centroid the coverage and the sample mask
    * input, the operands of Apple's coords.centroid (spec: draws.md,
    * Multisampling). G15 has no readable sample mask input: the coverage
    * stands in for it. */
   if (b->shader->key->dev.gpu_generation >= 15 &&
       (interp == AGX_INTERPOLATION_CENTROID ||
        (interp == AGX_INTERPOLATION_SAMPLE &&
         (sample_index.type != AGX_INDEX_IMMEDIATE ||
          sample_index.value > 3)))) {
      agx_index src = sample_index;
      if (interp == AGX_INTERPOLATION_CENTROID) {
         agx_index cvg = agx_get_sr_coverage(b, 16, AGX_SR_COVERAGE_MASK);
         src = agx_vec2(b, cvg, cvg);
      } else if (src.type == AGX_INDEX_IMMEDIATE) {
         src = agx_mov_imm(b, 32, src.value);
      } else if (src.size == AGX_SIZE_16) {
         src = agx_vec2(b, src, agx_zero());
      }

      sample_index = agx_temp(b->shader, AGX_SIZE_32);
      agx_itrcoords_to(b, sample_index, src, interp);
      interp = AGX_INTERPOLATION_COORDS;
   }

   bool perspective =
      nir_intrinsic_interp_mode(bary) != INTERP_MODE_NOPERSPECTIVE;

   agx_index I = cf_for_intrinsic(b, instr);

   /* For perspective interpolation, we project (multiply by 1/W). G15 has no
    * projected iteration: at the pixel centre agx_nir_lower_interpolation
    * leaves it here for Apple's sequence (or, with AGX_MESA_DEBUG=noperspmul,
    * divides its iterated value by the iterated 1/W): W's flagged iteration,
    * its reciprocal and per channel the iteration times it, the reciprocal and
    * the multiplies naming the coefficient registers.
    */
   if (perspective && b->shader->key->dev.gpu_generation >= 15 &&
       interp == AGX_INTERPOLATION_CENTER &&
       !(agx_compiler_debug & AGX_DBG_NOPERSPMUL)) {
      assert(I.type == AGX_INDEX_IMMEDIATE && "a constant offset");
      agx_index J = agx_get_cf(b->shader, VARYING_SLOT_POS, 3, 0);
      agx_index w = agx_temp(b->shader, AGX_SIZE_32);
      agx_iter_to(b, w, J, sample_index, 1, interp, true);

      agx_index rw = agx_temp(b->shader, AGX_SIZE_32);
      agx_rcp_cf_to(b, rw, w, J);

      agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, components);
      agx_iter_to(b, v, I, sample_index, components, interp, false);

      agx_index c[4];
      agx_emit_split(b, c, v, components);

      for (unsigned i = 0; i < components; ++i) {
         agx_index d = agx_temp(b->shader, dest.size);
         agx_fmul_cf_to(b, d, c[i], rw, J, agx_immediate(I.value + i));
         c[i] = d;
      }

      agx_emit_collect_to(b, dest, components, c);
      return;
   } else if (perspective && b->shader->key->dev.gpu_generation < 15) {
      agx_index J = agx_get_cf(b->shader, VARYING_SLOT_POS, 3, 0);
      agx_iterproj_to(b, dest, I, J, sample_index, components, interp);
   } else {
      agx_iter_to(b, dest, I, sample_index, components, interp, false);
   }

   agx_emit_cached_split(b, dest, components);
}

/* G15: whether a fragment shader iterates a perspective input off the pixel
 * centre, which agx_nir_lower_interpolation projects from the input's
 * coefficients (a load_coefficients_agx of a perspective input) */
static bool
agx_g15_projects_off_centre(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_coefficients_agx)
               continue;

            enum glsl_interp_mode mode = nir_intrinsic_interp_mode(intr);
            if (mode != INTERP_MODE_NOPERSPECTIVE && mode != INTERP_MODE_FLAT &&
                mode != INTERP_MODE_EXPLICIT)
               return true;
         }
      }
   }

   return false;
}

/* G15: what a fragment shader's lane reads (derivatives, implicit LOD, quad
 * and subgroup operations) see across a merged quad. Triangle merging puts two
 * triangles' fragments in one quad, each lane iterating its own triangle's
 * coefficients, and dfdx, dfdy and the sampler's LOD are differences between
 * the quad's lanes (fragment-programs.md), so a quad read of interpolated data
 * reads the other triangle's plane: along the shared edge of dEQP's projected
 * mipmap quads, whose two triangles' 1/W planes differ, the LOD leaves the
 * tolerance. Which planes two triangles have is the vertex data's, not the
 * shader's, so only a value of the pixel's position, uniforms and memory read
 * at such addresses is the same function in either triangle; its quad reads
 * are exact where the whole quad reaches them (no loop, every enclosing branch
 * on such a value).
 *
 * Vulkan gives a quad one primitive ("each invocation in a quad scope instance
 * must be in the same primitive scope instance"), and so a derivative group. It
 * gives a subgroup none (a fragment subgroup need not even be of one command),
 * and without merging a subgroup already holds several triangles' quads. So a
 * subgroup operation stays valid in a merged quad whatever it reads: its lanes
 * are as many invocations as before, each covered by its own triangle, and a
 * lane the second triangle covers is no longer the first's helper.
 */
enum agx_quad_reads {
   /* None, or each exact */
   AGX_QUAD_READS_EXACT = 0,

   /* Derivatives or implicit LOD of other data */
   AGX_QUAD_READS_DERIVATIVES = BITFIELD_BIT(0),

   /* A subgroup operation of other data, which does not know the quads */
   AGX_QUAD_READS_SUBGROUP = BITFIELD_BIT(1),

   /* A quad operation of other data, or a full-quad shader */
   AGX_QUAD_READS_QUAD = BITFIELD_BIT(2),
};

/* A value of the pixel's position, uniforms and memory alone, given its
 * sources are */
static bool
agx_quad_exact_intrinsic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_samples_log2_agx:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_image_base_agx:
   case nir_intrinsic_bindless_sampler_agx:
      return true;
   default:
      return false;
   }
}

/* Reads other lanes of its quad or subgroup */
static bool
agx_is_lane_read(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr));

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_quad_ballot_agx:
   case nir_intrinsic_load_active_subgroup_invocation_agx:
   case nir_intrinsic_load_active_subgroup_count_agx:
      return true;
   default:
      return nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP);
   }
}

static bool
agx_is_derivative(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return true;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      return true;
   default:
      return false;
   }
}

/* A lane read of the subgroup, not of the quad: a reduction, scan, ballot, vote,
 * election, broadcast or shuffle. A cluster of four is taken for a quad (qRed
 * reads one).
 */
static bool
agx_is_subgroup_read(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_quad_ballot_agx ||
       nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_QUADGROUP))
      return false;

   unsigned cluster = nir_intrinsic_has_cluster_size(intr)
                         ? nir_intrinsic_cluster_size(intr)
                         : 0;
   return agx_is_lane_read(instr) && (cluster == 0 || cluster > 4);
}

/* nir_foreach_src goes on while this returns true */
static bool
agx_src_exact(nir_src *src, void *data)
{
   return BITSET_TEST((BITSET_WORD *)data, src->ssa->index);
}

static bool
agx_srcs_exact(nir_instr *instr, BITSET_WORD *exact)
{
   return nir_foreach_src(instr, agx_src_exact, exact);
}

/* The whole quad reaches the instruction: no loop around it, every branch
 * around it on an exact value */
static bool
agx_quad_reaches(nir_instr *instr, BITSET_WORD *exact)
{
   for (nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return false;

      if (n->type == nir_cf_node_if &&
          !BITSET_TEST(exact, nir_cf_node_as_if(n)->condition.ssa->index))
         return false;
   }

   return true;
}

/* The enum agx_quad_reads of a fragment shader */
static unsigned
agx_fs_quad_reads(nir_shader *nir)
{
   unsigned reads = AGX_QUAD_READS_EXACT;

   nir_foreach_function_impl(impl, nir) {
      BITSET_WORD *exact = BITSET_CALLOC(impl->ssa_alloc);

      /* In source order, which defines a value before its uses but for a
       * phi's, and every phi counts as inexact */
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            bool ok;

            switch (instr->type) {
            case nir_instr_type_load_const:
            case nir_instr_type_undef:
               ok = true;
               break;
            case nir_instr_type_alu:
            case nir_instr_type_tex:
               ok = agx_srcs_exact(instr, exact);
               break;
            case nir_instr_type_intrinsic:
               ok = agx_srcs_exact(instr, exact) &&
                    (agx_quad_exact_intrinsic(nir_instr_as_intrinsic(instr)) ||
                     agx_is_lane_read(instr));
               break;
            default:
               ok = false;
               break;
            }

            if (agx_is_lane_read(instr)) {
               ok &= agx_quad_reaches(instr, exact);

               if (!ok) {
                  reads |= agx_is_derivative(instr) ? AGX_QUAD_READS_DERIVATIVES
                           : agx_is_subgroup_read(instr)
                              ? AGX_QUAD_READS_SUBGROUP
                              : AGX_QUAD_READS_QUAD;
               }
            }

            if (def && ok)
               BITSET_SET(exact, def->index);
         }
      }

      free(exact);
   }

   return reads;
}

static void
agx_wait_pixel_mask(agx_builder *b, uint32_t mask)
{
   /* Background programs do not need to wait as they are the eldest pixels,
    * but on G15 a background program's stores before the fences lost the
    * upper half of 16-byte samples from the 121st 32x16 tile on (a 4-sample
    * RGBA32 clear in renderbuffers_storage_multisample), as if a later tile
    * reused tile memory an earlier one still held
    */
   if (b->shader->key->fs.ignore_tib_dependencies &&
       b->shader->key->dev.gpu_generation < 15) {
      assert(b->shader->nir->info.internal);
      return;
   }

   /* G15: Apple's fragment shaders wait on fence 0x200 before they access the
    * tilebuffer (demo15's: 0x200, then 0xC), and release it with the others
    */
   if (b->shader->key->dev.gpu_generation >= 15 && (mask & 0xD))
      mask |= 0x200;

   /* No need to wait twice on a fence */
   mask &= ~b->shader->already_pixel_waited;
   if (mask == 0) {
      return;
   }

   b->shader->out->pix_wait_mask |= mask;
   agx_wait_pix(b, mask);

   /* Only mark the fence as waited if we're not in control flow. Eventually we
    * should do something smarter with a dataflow.
    */
   if (b->shader->total_nesting == 0) {
      b->shader->already_pixel_waited |= mask;
   } else if (b->shader->key->dev.gpu_generation >= 15 &&
              (agx_g15_latency() & AGX_G15_LAT_FENCE)) {
      /* Fence 0x200 is released at the program's end only, so a wait holds
       * for the rest of this path (emit_if and emit_loop scope it). The
       * others are left alone: fence 1 is released by the tests.
       */
      b->shader->already_pixel_waited |= mask & 0x200;
   }
}

static agx_instr *
agx_emit_local_store_pixel(agx_builder *b, nir_intrinsic_instr *instr)
{
   bool explicit = nir_intrinsic_explicit_coord(instr);

   /* TODO: Reverse-engineer interactions with MRT */
   if (b->shader->stage == MESA_SHADER_FRAGMENT) {
      agx_wait_pixel_mask(b, 0xC);
   }

   agx_index coords = explicit ? agx_src_index(&instr->src[2]) : agx_null();
   unsigned mask = nir_intrinsic_write_mask(instr);
   enum agx_format format = agx_format_for_pipe(nir_intrinsic_format(instr));

   /* G15's tile data is raw: unorm8 channels are packed two to a 16-bit
    * register, as Apple's fltnorm does before its tile stores, and stored as
    * one 16- or 32-bit value, or as masked bytes (agx_nir_lower_tile_raw
    * leaves these). An sRGB target's channels are sRGB-encoded but its
    * alpha. */
   if (b->shader->key->dev.gpu_generation >= 15 &&
       (format == AGX_FORMAT_U8NORM || format == AGX_FORMAT_SRGBA8)) {
      /* A masked store, as Apple's: the channels it writes, compacted, packed
       * two to a 16-bit half and stored as bytes in one tile_store i8 with the
       * mask (Metal's G-buffer: i8, xyz from r3l_r3h; its helper: i8, xw from
       * r0h). The bytes it leaves keep their value.
       */
      if (mask != 0x3 && mask != 0xf) {
         assert(format == AGX_FORMAT_U8NORM);
         unsigned n = util_bitcount(mask), k = 0;
         agx_index c[4], h[2] = {agx_null(), agx_null()};

         u_foreach_bit(i, mask)
            c[k++] = agx_extract_nir_src(b, instr->src[0], i);

         for (unsigned i = 0; i < DIV_ROUND_UP(n, 2); i++) {
            h[i] = agx_temp(b->shader, AGX_SIZE_16);
            agx_pack_unorm_to(b, h[i], c[2 * i], c[MIN2(2 * i + 1, n - 1)],
                              AGX_PACK_MODE_RG8UNORM);
         }

         agx_index v = h[0];
         if (n > 2) {
            v = agx_temp(b->shader, AGX_SIZE_32);
            agx_emit_collect_to(b, v, 2, h);
         }

         b->shader->out->tag_write_disable = false;
         return agx_st_tile(b, v, agx_src_index(&instr->src[1]), coords,
                            AGX_FORMAT_I8, mask, nir_intrinsic_base(instr),
                            explicit);
      }

      assert(mask == 0x3 || mask == 0xf);
      bool srgb = format == AGX_FORMAT_SRGBA8;
      agx_index h[2];

      for (unsigned i = 0; i < util_last_bit(mask) / 2; i++) {
         enum agx_pack_mode mode = !srgb ? AGX_PACK_MODE_RG8UNORM
                                   : i == 0
                                      ? AGX_PACK_MODE_RG8UNORM_SRGB
                                      : AGX_PACK_MODE_RG8UNORM_SRGB_LINEAR;

         h[i] = agx_temp(b->shader, AGX_SIZE_16);
         agx_pack_unorm_to(
            b, h[i], agx_extract_nir_src(b, instr->src[0], 2 * i),
            agx_extract_nir_src(b, instr->src[0], 2 * i + 1), mode);
      }

      agx_index v = h[0];
      if (mask == 0xf) {
         v = agx_temp(b->shader, AGX_SIZE_32);
         agx_emit_collect_to(b, v, 2, h);
      }

      b->shader->out->tag_write_disable = false;
      return agx_st_tile(b, v, agx_src_index(&instr->src[1]), coords,
                         mask == 0xf ? AGX_FORMAT_I32 : AGX_FORMAT_I16, 0x1,
                         nir_intrinsic_base(instr), explicit);
   }

   /* Compact the registers according to the mask */
   agx_index compacted[4] = {agx_null()};

   unsigned compact_count = 0;
   u_foreach_bit(i, nir_intrinsic_write_mask(instr)) {
      compacted[compact_count++] = agx_extract_nir_src(b, instr->src[0], i);
   }

   agx_index collected = agx_emit_collect(b, compact_count, compacted);

   b->shader->out->tag_write_disable = false;
   return agx_st_tile(b, collected, agx_src_index(&instr->src[1]), coords,
                      format, mask, nir_intrinsic_base(instr), explicit);
}

/* A fragment program that knows its target holds one sample (a Honeykrisp main
 * shader built for its pipeline's, an epilog, a GL shader) builds the coverage
 * word as Apple's does for one sample: oldcovword builds it as for any count.
 */
static bool
agx_one_sample_g15(const struct agx_shader_key *key)
{
   return key->fs.nr_samples == 1 &&
          !(agx_compiler_debug & AGX_DBG_OLDCOVWORD);
}

/* G15's coverage word on a one-sample target, Apple's (depth-msaa.md, discard
 * and depth output): live in bit 0, the thread's is_active_thread flag in bit 4
 * and the target in bit 8, the flag again where the target holds the sample:
 * keep | active << 4 | active << 8 for a test, three instructions and the mov
 * to cr0, where any sample count's word takes the coverage (sr66) and a
 * multiply. A helper thread targets nothing. The fields' bits 1:3 name samples
 * the target lacks and change nothing (the replays), so the live mask needs
 * only its bit 0, which agx_nir_narrow_live_g15 leaves it; an immediate keeps
 * its four bits, as Apple's depth output (0xF).
 */
static agx_index
agx_coverage_word_one_g15(agx_builder *b, agx_index target, agx_index live)
{
   agx_index active = agx_get_sr_coverage(b, 32, AGX_SR_IS_ACTIVE_THREAD);
   agx_index x = active;

   if (target.type == AGX_INDEX_IMMEDIATE) {
      if (target.value & 1)
         x = agx_iadd(b, active, active, 4);
   } else {
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, t, target);
      x = agx_iadd(b, active, agx_and(b, t, active), 4);
   }

   if (live.type == AGX_INDEX_IMMEDIATE) {
      live = agx_immediate(live.value & 0xf);
   } else {
      agx_index l = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, l, live);
      live = l;
   }

   /* live + (active | target << 4) << 4, 32 bits wide: a built instruction's
    * destination takes its first source's size, a 16-bit immediate's for
    * zs_emit's live mask, and the stencil goes in bits 16:23 of the word.
    */
   agx_index w = agx_temp(b->shader, AGX_SIZE_32);
   agx_iadd_to(b, w, live, x, 4);
   return w;
}

/* G15: the sample mask is a value in cr0, applied by movmsk (AGX3.xml): the
 * live samples in bits 3:0, the thread's is_active_thread flag in bit 4 and
 * the target samples in bits 11:8, which Apple sets to the flag too (a helper
 * thread targets nothing). One sample per pixel (hardware boots #326-#329):
 * a four-sample target is not verified, the fields hold one bit per sample as
 * far as is known. zs_emit takes the same word (draws.md, depth output).
 * The target is limited to the covered samples: G13's all-samples target drew
 * the samples a pixel's other triangle covers, so alpha to coverage on a
 * two-triangle quad wrote one triangle's depth into the other's samples along
 * their shared diagonal (dEQP-VK multisample z_export.sample_mask_*_atc,
 * alpha_to_coverage_no_color_attachment). */
static agx_index
agx_coverage_word_g15(agx_builder *b, agx_index target, agx_index live)
{
   if (agx_one_sample_g15(b->shader->key))
      return agx_coverage_word_one_g15(b, target, live);

   agx_index active = agx_get_sr_coverage(b, 32, AGX_SR_IS_ACTIVE_THREAD);
   agx_index covered = agx_get_sr_coverage(b, 32, AGX_SR_COVERAGE_MASK);

   agx_index t = agx_temp(b->shader, AGX_SIZE_32);
   agx_index l = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_to(b, t, target);
   agx_mov_to(b, l, live);
   t = agx_and(b, t, covered);
   l = agx_and(b, l, agx_immediate(0xf));

   /* cr0 = active * (0x10 + target * 0x100) + live (iadd shifts by 4 at most) */
   agx_index t4 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index tt = agx_temp(b->shader, AGX_SIZE_32);
   agx_iadd_to(b, t4, agx_immediate(0), t, 4);
   agx_iadd_to(b, tt, agx_immediate(0x10), t4, 4);
   return agx_imad(b, active, tt, l, 0);
}

/* A partly live target is split: its dead samples are killed, then its live
 * ones tested with every sample live. Both forms are known per sample on a
 * multisampled target, the kill from the colour sample mask cases, the test
 * from zs_emit (dEQP-VK renderpass2 multisample: gl_SampleMask = ~0 << i);
 * one movmsk testing some samples of a target and killing the others is not,
 * and the stencil twins of those depth cases take it and fail. On a known
 * single-sampled target that movmsk is the pixel's own (boots #326-#329),
 * and a whole pixel's discard makes every sample live or none.
 */
static bool
agx_whole_live_g15(nir_scalar s)
{
   if (nir_scalar_is_const(s)) {
      unsigned c = nir_scalar_as_uint(s) & 0xf;
      return c == 0 || c == 0xf;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_bcsel:
      return agx_whole_live_g15(nir_scalar_chase_alu_src(s, 1)) &&
             agx_whole_live_g15(nir_scalar_chase_alu_src(s, 2));
   case nir_op_ixor:
      return agx_whole_live_g15(nir_scalar_chase_alu_src(s, 0)) &&
             agx_whole_live_g15(nir_scalar_chase_alu_src(s, 1));
   case nir_op_inot:
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
      return agx_whole_live_g15(nir_scalar_chase_alu_src(s, 0));
   default:
      return false;
   }
}

static agx_instr *
agx_emit_sample_mask_g15(agx_builder *b, nir_intrinsic_instr *instr,
                         bool tests)
{
   agx_index target = agx_src_index(&instr->src[0]);
   agx_index live = agx_src_index(&instr->src[1]);

   bool is_const = nir_src_is_const(instr->src[1]);
   unsigned c = is_const ? nir_src_as_uint(instr->src[1]) & 0xf : 0;

   /* The one-sample word folds the constant fields */
   if (agx_one_sample_g15(b->shader->key)) {
      if (nir_src_is_const(instr->src[0]))
         target = agx_immediate(nir_src_as_uint(instr->src[0]) & 0xf);

      if (is_const)
         live = agx_immediate(c);
   }

   if (b->shader->key->fs.nr_samples != 1 &&
       !agx_whole_live_g15(nir_get_scalar(instr->src[1].ssa, 0))) {
      agx_index t = agx_temp(b->shader, AGX_SIZE_16);
      agx_mov_to(b, t, target);

      agx_index dead = is_const ? agx_and(b, t, agx_immediate(~c & 0xf))
                                : agx_andn2(b, t, live);
      agx_index kill = agx_coverage_word_g15(b, dead, agx_immediate(0));

      /* The split's kill waits ahead of its test, as before */
      if (tests)
         agx_wait_pixel_mask(b, 0x1);

      agx_sample_mask(b, kill, agx_zero());

      target = agx_and(b, t, is_const ? agx_immediate(c) : live);
      live = agx_immediate(0xf);
   }

   /* The word first, then the wait: fence 1 orders the tests alone, so the
    * fragment holds it from its wait to its release, which Apple's programs
    * keep to the movmsk (mov cr0, wait_pix 1, movmsk, signal_pix 1: Grim
    * Dawn's G-buffer, 27.2.1) */
   agx_index word = agx_coverage_word_g15(b, target, live);

   if (tests)
      agx_wait_pixel_mask(b, 0x1);

   return agx_sample_mask(b, word, agx_zero());
}

/* G15: whether a main shader's test may release fence 1 at once, as Apple's
 * discarding programs do (wait_pix 1, movmsk, signal_pix 1: Grim Dawn's
 * G-buffer, 27.2.1), so that a later fragment on the pixel tests without
 * waiting through this one's shading and epilog: the test is the shader's only
 * coverage operation that tests (no other testing sample mask, no depth or
 * stencil output; the kills before it wait on no fence, as Apple's alpha to
 * coverage programs kill before their test), at the top level (every path
 * releases), of every sample of a one-sample target, outside a sample loop,
 * and not forced early. Its epilog then builds none: a discard's test targets
 * every sample only where Honeykrisp folds the tests into a main built for its
 * one sample, alpha to coverage off or run in the main and no depth or
 * stencil written in the epilog (hk_compile_nir); forced early tests, which
 * target every sample at the start (agx_nir_lower_sample_mask), may be
 * followed by an epilog's depth output.
 */
static bool
agx_test_releases_fence_g15(agx_builder *b, nir_intrinsic_instr *instr)
{
   const struct agx_shader_key *key = b->shader->key;

   if (b->shader->is_preamble || key->secondary ||
       key->fs.inside_sample_loop || key->fs.nr_samples != 1 ||
       b->shader->nir->info.fs.early_fragment_tests ||
       !nir_src_is_const(instr->src[0]) ||
       (nir_src_as_uint(instr->src[0]) & 0xf) != 0xf ||
       instr->instr.block->cf_node.parent->type != nir_cf_node_function)
      return false;

   unsigned ops = 0;
   nir_foreach_function_impl(impl, b->shader->nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(i, block) {
            if (i->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
            bool kills = intr->intrinsic == nir_intrinsic_sample_mask_agx &&
                         nir_src_is_const(intr->src[1]) &&
                         nir_src_as_uint(intr->src[1]) == 0;

            ops += (intr->intrinsic == nir_intrinsic_sample_mask_agx &&
                    !kills) ||
                   intr->intrinsic == nir_intrinsic_store_zs_agx;
         }
      }
   }

   return ops == 1;
}

/* Whether no depth or stencil output follows in this program on any path, so
 * that fence 1 may be released after this one. A program that writes each
 * sample's own has several, its sample loop unrolled: a release after the first
 * would let a later fragment test the other samples too early.
 */
static bool
agx_last_store_zs(nir_intrinsic_instr *instr)
{
   nir_block *block = instr->instr.block;
   if (block->cf_node.parent->type != nir_cf_node_function)
      return false;

   for (nir_instr *i = nir_instr_next(&instr->instr); i;
        i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_store_zs_agx)
         return false;
   }

   for (nir_block *next = nir_block_cf_tree_next(block); next;
        next = nir_block_cf_tree_next(next)) {
      nir_foreach_instr(i, next) {
         if (i->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(i)->intrinsic ==
                nir_intrinsic_store_zs_agx)
            return false;
      }
   }

   return true;
}

static agx_instr *
agx_emit_store_zs(agx_builder *b, nir_intrinsic_instr *instr)
{
   unsigned base = nir_intrinsic_base(instr);
   bool write_z = base & 1;
   bool write_s = base & 2;

   agx_index z = agx_src_index(&instr->src[1]);
   agx_index s = agx_src_index(&instr->src[2]);

   assert(!write_z || z.size == AGX_SIZE_32);
   assert(!write_s || s.size == AGX_SIZE_16);

   if (write_z && write_s) {
      agx_index u2u32 = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, u2u32, s);
      s = u2u32;
   }

   agx_index zs = (write_z && write_s) ? agx_vec2(b, z, s) : write_z ? z : s;

   /* Not necessarily a sample mask but overlapping hw mechanism... Should
    * maybe rename this flag to something more general.
    */
   b->shader->out->writes_sample_mask = true;
   b->shader->out->writes_zs = true;

   agx_wait_pixel_mask(b, 0x1);

   agx_index mask = agx_src_index(&instr->src[0]);
   if (b->shader->key->dev.gpu_generation < 15)
      return agx_zs_emit(b, mask, zs, base);

   if (agx_one_sample_g15(b->shader->key) && nir_src_is_const(instr->src[0]))
      mask = agx_immediate(nir_src_as_uint(instr->src[0]) & 0xf);

   /* G15 takes movmsk's coverage word with every sample live and the
    * instruction's samples as the target, as Apple's depth-output shader
    * builds it (draws.md, depth output).
    */

   /* The stencil goes in bits 16:23 of the coverage word, the depth in the
    * next register (Apple's depthf layout, draws.md). */
   agx_index word = agx_coverage_word_g15(b, mask, agx_immediate(0xf));
   assert(word.size == AGX_SIZE_32 && "the stencil goes in bits 16:23");
   if (write_s) {
      agx_index s32 = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, s32, agx_src_index(&instr->src[2]));
      word = agx_bfi(b, word, s32, agx_immediate(16), 8);
   }

   agx_instr *I = agx_zs_emit(b, word, zs, base);

   /* Apple's shader releases fence 1 right after its last zs_emit. A sample loop
    * waits again in its next pass, so it leaves the fence to the trailer.
    */
   if (!b->shader->key->fs.inside_sample_loop && agx_last_store_zs(instr)) {
      agx_signal_pix(b, 0x1);
      b->shader->out->pix_signal_mask |= 0x1;
   }

   return I;
}

static void
agx_emit_local_load_pixel(agx_builder *b, agx_index dest,
                          nir_intrinsic_instr *instr)
{
   agx_wait_pixel_mask(b, 0x8);

   unsigned nr_comps = instr->def.num_components;
   enum agx_format format = agx_format_for_pipe(nir_intrinsic_format(instr));

   /* G15's tile data is raw: unorm8 channels are unpacked two from a 16-bit
    * register to 16-bit floats, as Apple's normflt does after its tile loads
    * (agx_nir_lower_tile_raw leaves these). An sRGB target's channels are
    * decoded but its alpha. */
   if (b->shader->key->dev.gpu_generation >= 15 &&
       (format == AGX_FORMAT_U8NORM || format == AGX_FORMAT_SRGBA8)) {
      assert(nr_comps == 2 || nr_comps == 4);
      bool srgb = format == AGX_FORMAT_SRGBA8;
      agx_index raw =
         agx_temp(b->shader, nr_comps == 4 ? AGX_SIZE_32 : AGX_SIZE_16);
      agx_index halves[2] = {raw};
      agx_index c[4];

      agx_ld_tile_to(b, raw, agx_src_index(&instr->src[0]), agx_null(),
                     nr_comps == 4 ? AGX_FORMAT_I32 : AGX_FORMAT_I16, 0x1,
                     nir_intrinsic_base(instr), false);
      if (nr_comps == 4) {
         halves[0] = agx_temp(b->shader, AGX_SIZE_16);
         halves[1] = agx_temp(b->shader, AGX_SIZE_16);
         agx_subdivide_to(b, halves[0], raw, 0);
         agx_subdivide_to(b, halves[1], raw, 1);
      }

      for (unsigned i = 0; i < nr_comps / 2; i++) {
         enum agx_pack_mode mode = !srgb ? AGX_PACK_MODE_RG8UNORM
                                   : i == 0
                                      ? AGX_PACK_MODE_RG8UNORM_SRGB
                                      : AGX_PACK_MODE_RG8UNORM_SRGB_LINEAR;
         agx_index pair = agx_temp(b->shader, AGX_SIZE_32);

         agx_unpack_unorm_to(b, pair, halves[i], mode);
         for (unsigned j = 0; j < 2; j++) {
            agx_index h = agx_temp(b->shader, AGX_SIZE_16);
            agx_subdivide_to(b, h, pair, j);

            c[2 * i + j] = h;
            if (dest.size == AGX_SIZE_32) {
               c[2 * i + j] = agx_temp(b->shader, AGX_SIZE_32);
               agx_fmov_to(b, c[2 * i + j], h);
            }
         }
      }

      agx_emit_collect_to(b, dest, nr_comps, c);
      return;
   }

   agx_ld_tile_to(b, dest, agx_src_index(&instr->src[0]), agx_null(),
                  agx_format_for_pipe(nir_intrinsic_format(instr)),
                  BITFIELD_MASK(nr_comps), nir_intrinsic_base(instr), false);
   agx_emit_cached_split(b, dest, nr_comps);
}

static bool
nir_is_coherent(nir_intrinsic_instr *instr)
{
   return nir_intrinsic_access(instr) & (ACCESS_COHERENT | ACCESS_VOLATILE);
}

static void
agx_emit_load(agx_builder *b, agx_index dest, nir_intrinsic_instr *instr)
{
   agx_index addr = agx_src_index(&instr->src[0]);
   agx_index offset = agx_src_index(&instr->src[1]);
   enum agx_format fmt = agx_format_for_pipe(nir_intrinsic_format(instr));
   unsigned shift = AGX_MEM_SHIFT_OF(nir_intrinsic_base(instr));
   unsigned imm = AGX_MEM_OFFSET_OF(nir_intrinsic_base(instr));

   assert(shift <= 3 || (shift & AGX_MEM_BYTE_SHIFT));
   assert(!imm || b->shader->key->dev.gpu_generation >= 15);

   unsigned nr = instr->def.num_components;
   bool sign_extend = nir_intrinsic_sign_extend(instr);

   /* G15's device_load packs i8 data two bytes to a 16-bit register (AGX3.xml
    * memreg), where G13's zero-extends each component to its register. Such a
    * load is one load per component into the low half of the component's
    * register, masked.
    */
   if (b->shader->key->dev.gpu_generation >= 15 && fmt == AGX_FORMAT_I8) {
      agx_index comps[4];
      unsigned mask = 0xff;

      assert(nr <= 4);

      /* Or the bytes as the load packs them, two to a half */
      if (nr > 1 && (agx_g15_latency() & AGX_G15_LAT_VEC8)) {
         unsigned n = DIV_ROUND_UP(nr, 2);
         agx_index packed = agx_vec_temp(b->shader, AGX_SIZE_16, n);
         agx_index halves[2];

         agx_device_load_to(b, packed, addr,
                            sign_extend ? offset : agx_abs(offset), fmt,
                            BITFIELD_MASK(nr), shift, nir_is_coherent(instr))
            ->imm = imm;
         agx_emit_split(b, halves, packed, n);

         for (unsigned c = 0; c < nr; ++c) {
            agx_index half = halves[c / 2];
            comps[c] = agx_temp(b->shader, dest.size);
            if (c & 1) {
               agx_bfeil_to(b, comps[c], agx_zero(), half, agx_immediate(8), 8);
            } else {
               agx_and_to(b, comps[c], half, agx_immediate(mask));
            }
         }

         agx_emit_collect_to(b, dest, nr, comps);
         agx_emit_cached_split(b, dest, nr);
         return;
      }

      for (unsigned c = 0; c < nr; ++c) {
         agx_index idx = offset;
         unsigned idx_shift = shift;

         /* Component c is at element (offset << shift) + c */
         if (c > 0 && offset.type == AGX_INDEX_IMMEDIATE) {
            idx = agx_immediate((offset.value << shift) + c);
            idx_shift = 0;
         } else if (c > 0) {
            /* As wide as the offset: a 16-bit sum wraps past 64 KiB */
            idx = agx_temp(b->shader, offset.size);
            agx_iadd_to(b, idx, agx_immediate(c), offset, shift);
            idx_shift = 0;
         }

         agx_index tmp = agx_temp(b->shader, dest.size);
         agx_device_load_to(b, tmp, addr, sign_extend ? idx : agx_abs(idx), fmt,
                            0x1, idx_shift, nir_is_coherent(instr))
            ->imm = imm;
         comps[c] = agx_and(b, tmp, agx_immediate(mask));
      }

      agx_emit_collect_to(b, dest, nr, comps);
      agx_emit_cached_split(b, dest, nr);
      return;
   }

   /* Zero-extend offset if we're not sign-extending */
   if (!sign_extend)
      offset = agx_abs(offset);

   /* G15's i16 device_load writes 16-bit registers (AGX3.xml memreg type 0),
    * where G13's zero-extends each component to its register. A 16-bit load
    * into 32-bit registers loads 16-bit components and zero-extends them.
    */
   if (b->shader->key->dev.gpu_generation >= 15 && fmt == AGX_FORMAT_I16 &&
       dest.size == AGX_SIZE_32) {
      agx_index halves = agx_vec_temp(b->shader, AGX_SIZE_16, nr);
      agx_index comps[4];

      assert(nr <= 4);
      agx_device_load_to(b, halves, addr, offset, fmt, BITFIELD_MASK(nr), shift,
                         nir_is_coherent(instr))
         ->imm = imm;
      agx_emit_split(b, comps, halves, nr);

      for (unsigned c = 0; c < nr; ++c) {
         agx_index wide = agx_temp(b->shader, AGX_SIZE_32);
         agx_mov_to(b, wide, comps[c]);
         comps[c] = wide;
      }

      agx_emit_collect_to(b, dest, nr, comps);
      agx_emit_cached_split(b, dest, nr);
      return;
   }

   agx_device_load_to(b, dest, addr, offset, fmt, BITFIELD_MASK(nr), shift,
                      nir_is_coherent(instr))
      ->imm = imm;
   agx_emit_cached_split(b, dest, nr);
}

static void
agx_emit_store(agx_builder *b, nir_intrinsic_instr *instr)
{
   agx_index addr = agx_src_index(&instr->src[1]);
   agx_index offset = agx_src_index(&instr->src[2]);
   enum agx_format fmt = agx_format_for_pipe(nir_intrinsic_format(instr));
   unsigned shift = AGX_MEM_SHIFT_OF(nir_intrinsic_base(instr));
   unsigned imm = AGX_MEM_OFFSET_OF(nir_intrinsic_base(instr));

   assert(shift <= 3 || (shift & AGX_MEM_BYTE_SHIFT));
   assert(!imm || b->shader->key->dev.gpu_generation >= 15);

   /* Zero-extend offset if we're not sign-extending */
   if (!nir_intrinsic_sign_extend(instr))
      offset = agx_abs(offset);

   agx_device_store(b, agx_recollect_vector(b, instr->src[0]), addr, offset,
                    fmt, BITFIELD_MASK(nir_src_num_components(instr->src[0])),
                    shift, nir_is_coherent(instr))
      ->imm = imm;
}

/*
 * G15's device_load moves raw 8-, 16- and 32-bit integers (a3_mem_type): a load
 * in a format G13's converts (normalized, half float, RGB10A2, R11G11B10F,
 * sRGB) loads the integers and converts them in ALU.
 */
static bool
lower_load_format_g15(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_agx &&
       intr->intrinsic != nir_intrinsic_load_constant_agx)
      return false;

   enum pipe_format format = nir_intrinsic_format(intr);
   unsigned comps = intr->def.num_components;
   unsigned raw_comps = comps, raw_bits = 32;
   enum pipe_format raw_format = PIPE_FORMAT_R8_UINT;
   enum ail_isa_format isa;

   switch (format) {
   case PIPE_FORMAT_R8_UNORM:
      isa = AIL_ISA_FORMAT_U8NORM;
      break;
   case PIPE_FORMAT_R8_SNORM:
      isa = AIL_ISA_FORMAT_S8NORM;
      break;
   case PIPE_FORMAT_R8G8B8A8_SRGB:
      isa = AIL_ISA_FORMAT_SRGBA8;
      break;
   case PIPE_FORMAT_R16_UNORM:
      isa = AIL_ISA_FORMAT_U16NORM;
      raw_format = PIPE_FORMAT_R16_UINT;
      break;
   case PIPE_FORMAT_R16_SNORM:
      isa = AIL_ISA_FORMAT_S16NORM;
      raw_format = PIPE_FORMAT_R16_UINT;
      break;
   case PIPE_FORMAT_R16_FLOAT:
      isa = AIL_ISA_FORMAT_F16;
      raw_format = PIPE_FORMAT_R16_UINT;
      raw_bits = 16;
      break;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R11G11B10_FLOAT:
      isa = format == PIPE_FORMAT_R10G10B10A2_UNORM ? AIL_ISA_FORMAT_RGB10A2
                                                    : AIL_ISA_FORMAT_RG11B10F;
      raw_format = PIPE_FORMAT_R32_UINT;
      raw_comps = 1;
      break;
   default:
      return false;
   }

   /* AGX_G15_UNPACK=vtx: a 16-bit normalized format's channels as halves,
    * a pair to one hardware unpack (unpack_snorm_2x16, unpack_unorm_2x16) */
   bool unpack16 =
      (isa == AIL_ISA_FORMAT_S16NORM || isa == AIL_ISA_FORMAT_U16NORM) &&
      (agx_g15_unpack() & AGX_G15_UNPACK_VTX);
   if (unpack16)
      raw_bits = 16;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = intr->src[0].ssa, *index = intr->src[1].ssa;
   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   unsigned shift = nir_intrinsic_base(intr);
   bool sign_extend = nir_intrinsic_sign_extend(intr);
   nir_def *raw;

   if (intr->intrinsic == nir_intrinsic_load_agx) {
      raw = nir_load_agx(b, raw_comps, raw_bits, addr, index, .access = access,
                         .base = shift, .format = raw_format,
                         .sign_extend = sign_extend);
   } else {
      raw = nir_load_constant_agx(
         b, raw_comps, raw_bits, addr, index, .access = access, .base = shift,
         .format = raw_format, .sign_extend = sign_extend);
   }

   /* The conversion of a tile load (agx_nir_lower_tile_raw) */
   nir_def *value;
   if (unpack16) {
      nir_def *c[4];

      for (unsigned i = 0; i < comps; i += 2) {
         nir_def *hi = i + 1 < comps ? nir_channel(b, raw, i + 1)
                                     : nir_imm_intN_t(b, 0, 16);
         nir_def *w = nir_pack_32_2x16_split(b, nir_channel(b, raw, i), hi);
         nir_def *f = isa == AIL_ISA_FORMAT_S16NORM
                         ? nir_unpack_snorm_2x16(b, w)
                         : nir_unpack_unorm_2x16(b, w);

         c[i] = nir_channel(b, f, 0);
         if (i + 1 < comps)
            c[i + 1] = nir_channel(b, f, 1);
      }

      value = nir_vec(b, c, comps);
   } else {
      value = isa == AIL_ISA_FORMAT_F16
                 ? raw
                 : agx_nir_unpack_isa_format(b, raw, isa, comps);
   }

   if (format != PIPE_FORMAT_R16_FLOAT || intr->def.bit_size != 16)
      value = nir_f2fN(b, value, intr->def.bit_size);

   nir_def_replace(&intr->def, value);
   return true;
}

/*
 * A fragment shader's derivatives are G15's dfdx and dfdy (Apple's
 * f32dfdx, f32dfdy). Elsewhere (compute derivatives, which the instruction
 * is not known to serve) and with AGX_MESA_DEBUG=nodfdx, a derivative is the
 * difference across the quad, lane bit 0 being x and bit 1 y as in Metal's
 * quads.
 */
static bool
lower_derivatives_g15(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool x;

   switch (intr->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      x = true;
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      x = false;
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *v = intr->src[0].ssa;
   nir_def *other =
      x ? nir_quad_swap_horizontal(b, v) : nir_quad_swap_vertical(b, v);
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *second = nir_i2b(b, nir_iand_imm(b, lane, x ? 1 : 2));

   nir_def_replace(&intr->def, nir_bcsel(b, second, nir_fsub(b, v, other),
                                         nir_fsub(b, other, v)));
   return true;
}

/*
 * G15's bit interleave with AGX_G15_LAT=shfl off: spread each 16-bit source
 * over every other bit with shifts and masks.
 */
static nir_def *
spread_bits_g15(nir_builder *b, nir_def *x)
{
   static const uint32_t masks[] = {0x00ff00ff, 0x0f0f0f0f, 0x33333333,
                                    0x55555555};

   x = nir_iand_imm(b, nir_u2u32(b, x), 0xffff);

   for (unsigned i = 0; i < ARRAY_SIZE(masks); ++i)
      x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 8 >> i)), masks[i]);

   return x;
}

static bool
lower_interleave_g15(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_interleave)
      return false;

   b->cursor = nir_before_instr(&alu->instr);

   nir_def *x = spread_bits_g15(b, nir_ssa_for_alu_src(b, alu, 0));
   nir_def *y = spread_bits_g15(b, nir_ssa_for_alu_src(b, alu, 1));

   nir_def_replace(&alu->def, nir_ior(b, x, nir_ishl_imm(b, y, 1)));
   return true;
}

/* unpack_unorm_4x8 kept for G15's hardware unpack (AGX_G15_UNPACK,
 * hk_get_nir_options) where it does not take it: NIR's own lowering
 * (nir_opt_algebraic's), which the cleanup's algebraic passes finish */
static bool
lower_unpack_unorm_4x8(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_unpack_unorm_4x8)
      return false;

   b->cursor = nir_before_instr(&alu->instr);

   nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c[4];
   for (unsigned i = 0; i < 4; i++)
      c[i] = nir_extract_u8_imm(b, v, i);

   nir_def_replace(&alu->def,
                   nir_fdiv_imm(b, nir_u2f32(b, nir_vec(b, c, 4)), 255.0));
   return true;
}

/* A 32-bit value's unsigned field: the iand of a low mask (of a ushr), the
 * ushr (of an ishl), ubitfield_extract or extract_u8 and extract_u16, each by
 * constants */
static bool
unsigned_field(nir_scalar s, nir_scalar *x, unsigned *off, unsigned *bits)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (nir_op_infos[op].num_inputs < 2)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);

   switch (op) {
   case nir_op_iand: {
      if (nir_scalar_is_const(s0)) {
         nir_scalar t = s0;
         s0 = s1;
         s1 = t;
      }

      if (!nir_scalar_is_const(s1))
         return false;

      uint32_t mask = nir_scalar_as_uint(s1);
      if (!mask || (mask & (mask + 1)))
         return false;

      *off = 0;
      *x = s0;
      if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_ushr &&
          nir_scalar_is_const(nir_scalar_chase_alu_src(s0, 1))) {
         *off = nir_scalar_as_uint(nir_scalar_chase_alu_src(s0, 1)) & 31;
         *x = nir_scalar_chase_alu_src(s0, 0);
      }

      *bits = MIN2(util_bitcount(mask), 32 - *off);
      return true;
   }

   case nir_op_ushr: {
      if (!nir_scalar_is_const(s1))
         return false;

      unsigned r = nir_scalar_as_uint(s1) & 31;
      *off = r;
      *x = s0;
      if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_ishl &&
          nir_scalar_is_const(nir_scalar_chase_alu_src(s0, 1))) {
         unsigned l = nir_scalar_as_uint(nir_scalar_chase_alu_src(s0, 1)) & 31;
         if (l > r)
            return false;

         *off = r - l;
         *x = nir_scalar_chase_alu_src(s0, 0);
      }

      *bits = 32 - r;
      return true;
   }

   case nir_op_ubitfield_extract: {
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(s1) || !nir_scalar_is_const(s2))
         return false;

      *x = s0;
      *off = nir_scalar_as_uint(s1) & 31;
      *bits = MIN2(nir_scalar_as_uint(s2), 32 - *off);
      return *bits > 0;
   }

   case nir_op_extract_u8:
   case nir_op_extract_u16:
      if (!nir_scalar_is_const(s1))
         return false;

      *x = s0;
      *bits = op == nir_op_extract_u8 ? 8 : 16;
      *off = *bits * (nir_scalar_as_uint(s1) & (op == nir_op_extract_u8 ? 3 : 1));
      return true;

   default:
      return false;
   }
}

/*
 * AGX_G15_UNPACK=fields: a shader's own unpacking of a 10:10:10:2 word or of
 * bytes (a field cut from a 32-bit value, converted and scaled by a constant)
 * through the hardware's unpack, as Apple's compiler does (Cyberpunk 2077's
 * G-buffer programs: unpack rgb10a2_unorm_to_float and rg8unorm where the DXIL
 * shifts, masks, converts and scales). u2f32 of an n-bit field times K becomes
 * the field's unorm times K * (2^n - 1): the unorm's rounding stands in for
 * the integer conversion's, so only where every use is an fmul or an ffma
 * multiplying it by a constant, neither exact nor kept from reassociation.
 */
static bool
opt_unpack_fields(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_u2f32 || alu->def.num_components != 1)
      return false;

   nir_scalar x;
   unsigned off, bits;
   if (!unsigned_field(nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0),
                       &x, &off, &bits))
      return false;

   unsigned ch;
   if (bits == 10 && off < 30 && off % 10 == 0)
      ch = off / 10;
   else if (bits == 2 && off == 30)
      ch = 3;
   else if (bits == 8 && off % 8 == 0 &&
            (agx_g15_unpack() & AGX_G15_UNPACK_F32))
      ch = off / 8;
   else if (bits == 16 && off % 16 == 0 &&
            (agx_g15_unpack() & AGX_G15_UNPACK_VTX))
      ch = off / 16;
   else
      return false;

   double n = (1u << bits) - 1;

   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *u = nir_src_use_instr(use);
      if (u->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *m = nir_instr_as_alu(u);
      if ((m->op != nir_op_fmul && m->op != nir_op_ffma) ||
          m->def.bit_size != 32 ||
          (m->fp_math_ctrl & (nir_fp_exact | nir_fp_no_reassoc)))
         return false;

      unsigned i = container_of(use, nir_alu_src, src) - m->src;
      if (i > 1 || m->src[1 - i].src.ssa == &alu->def ||
          !nir_src_is_const(m->src[1 - i].src))
         return false;

      /* a finite constant whose scale overflows would turn a zero field's
       * product into 0 * inf, a NaN where the shader has 0 */
      double kv = nir_src_comp_as_float(m->src[1 - i].src,
                                        m->src[1 - i].swizzle[0]);
      if (isfinite(kv) && !isfinite((float)(kv * n)))
         return false;
   }

   b->cursor = nir_after_instr(&alu->instr);
   nir_def *w = nir_channel(b, x.def, x.comp);
   nir_def *v = bits == 8    ? nir_unpack_unorm_4x8(b, w)
                : bits == 16 ? nir_unpack_unorm_2x16(b, w)
                             : nir_unpack_unorm_10_10_10_2_agx(b, w);

   nir_foreach_use_including_if_safe(use, &alu->def) {
      nir_alu_instr *m = nir_instr_as_alu(nir_src_use_instr(use));
      unsigned i = container_of(use, nir_alu_src, src) - m->src;
      nir_alu_src *k = &m->src[1 - i];
      double kv = nir_src_comp_as_float(k->src, k->swizzle[0]);

      nir_src_rewrite(&k->src, nir_imm_float(b, kv * n));
      k->swizzle[0] = 0;
      nir_src_rewrite(use, v);
      m->src[i].swizzle[0] = ch;
   }

   return true;
}

/* unpack_snorm_2x16 and unpack_unorm_2x16 kept for G15's hardware unpack
 * (AGX_G15_UNPACK=vtx, hk_get_nir_options) where it does not take them: NIR's
 * own lowering (nir_opt_algebraic's) */
static bool
lower_unpack_2x16(nir_builder *b, nir_alu_instr *alu, void *data)
{
   bool snorm = alu->op == nir_op_unpack_snorm_2x16;
   if (!snorm && alu->op != nir_op_unpack_unorm_2x16)
      return false;

   b->cursor = nir_before_instr(&alu->instr);

   nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *f;
   if (snorm) {
      nir_def *c[2] = {nir_extract_i16(b, v, nir_imm_int(b, 0)),
                       nir_extract_i16(b, v, nir_imm_int(b, 1))};
      f = nir_fdiv_imm(b, nir_i2f32(b, nir_vec(b, c, 2)), 32767.0);
      f = nir_fmin_imm(b, nir_fmax_imm(b, f, -1.0), 1.0);
   } else {
      nir_def *c[2] = {nir_extract_u16(b, v, nir_imm_int(b, 0)),
                       nir_extract_u16(b, v, nir_imm_int(b, 1))};
      f = nir_fdiv_imm(b, nir_u2f32(b, nir_vec(b, c, 2)), 65535.0);
   }

   nir_def_replace(&alu->def, f);
   return true;
}

static void
two_sum(nir_builder *b, nir_def *p, nir_def *q, nir_def **s, nir_def **e)
{
   *s = nir_fadd(b, p, q);
   nir_def *bb = nir_fsub(b, *s, p);
   *e = nir_fadd(b, nir_fsub(b, p, nir_fsub(b, *s, bb)), nir_fsub(b, q, bb));
}

/*
 * G15's fp32 fma flushes a result that is tiny before rounding, even one that
 * rounds to 2^-126 (vkcompute f32fma, 2026-10-20); the product itself is not
 * flushed. An exact fma (SPV_KHR_fma, OpenCL's fma) that came out zero from
 * two nonzero factors redoes the fma scaled by 2^64, s = fma(x 2^64, y,
 * c 2^64) with x the smaller factor, and its error (ErrFma, Boldo and Muller)
 * decides the round to nearest at the boundary: the result is +-2^-126 if
 * s 2^-64 rounds there, else the zero stands. A c of 2^64 or more cannot give
 * a zero this way. The redo sits behind a branch on the zero: OpenCL's fma
 * and libclc's math take this path on every call, and inline the redo was
 * about 25 instructions an fma.
 */
static bool
lower_ffma32_exact_g15(nir_builder *b, nir_alu_instr *alu)
{
   b->cursor = nir_before_instr(&alu->instr);
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;

   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *r = nir_ffma(b, a, y, c);

   nir_if *nif = nir_push_if(b, nir_feq_imm(b, r, 0));
   nif->control = nir_selection_control_dont_flatten;
   nir_def *redo =
      nir_iand(b, nir_flt_imm(b, nir_fabs(b, c), 0x1p64),
               nir_iand(b, nir_fneu_imm(b, a, 0), nir_fneu_imm(b, y, 0)));

   nir_def *a_small = nir_fge(b, nir_fabs(b, y), nir_fabs(b, a));
   nir_def *xs = nir_fmul_imm(b, nir_bcsel(b, a_small, a, y), 0x1p64);
   nir_def *ys = nir_bcsel(b, a_small, y, a);
   nir_def *cs = nir_fmul_imm(b, c, 0x1p64);
   nir_def *s = nir_ffma(b, xs, ys, cs);

   nir_def *u1 = nir_fmul(b, xs, ys);
   nir_def *u2 = nir_ffma(b, xs, ys, nir_fneg(b, u1));
   nir_def *a1, *z, *b1, *b2, *r2, *r3;
   two_sum(b, cs, u2, &a1, &z);
   two_sum(b, u1, a1, &b1, &b2);
   nir_def *g = nir_fadd(b, nir_fsub(b, b1, s), b2);
   two_sum(b, g, z, &r2, &r3);
   nir_def *err = nir_bcsel(b, nir_fneu_imm(b, r2, 0), r2, r3);

   nir_def *abs_s = nir_fabs(b, s);
   nir_def *tie = nir_feq_imm(b, abs_s, 0x1.fffffep-63);
   nir_def *away = nir_ior(b, nir_feq_imm(b, err, 0),
                           nir_ige_imm(b, nir_ixor(b, err, s), 0));
   nir_def *up =
      nir_ior(b, nir_fge_imm(b, abs_s, 0x1p-62), nir_iand(b, tie, away));
   nir_def *min = nir_ior_imm(b, nir_iand_imm(b, s, 0x80000000), 0x00800000);
   nir_def *fixed = nir_bcsel(b, nir_iand(b, redo, up), min, r);

   nir_pop_if(b, NULL);
   nir_def_replace(&alu->def, nir_if_phi(b, fixed, r));
   b->fp_math_ctrl = fp_math_ctrl;
   return true;
}

/* The exact fp32 fmas are gathered first: each redo splits its block. An
 * OpenCL kernel (physical addressing) needs none: its CTS finds that the
 * device flushes a result tiny before rounding and checks fma() so (the
 * math_brute_force tininess probe), and fma() is always exact there, where
 * the redo's branch made it eight times slower.
 */
static bool
agx_nir_lower_ffma32_exact_g15(nir_shader *nir)
{
   if (mesa_shader_stage_is_compute(nir->info.stage) && nir->info.cs.ptr_size)
      return false;

   /* A graphics shader's exact fmas are D3D's precise dot products, which
    * DXVK marks and inlines: Grim Dawn's light shader has 23, each with a
    * compare, a branch and a cold block of about 65 operations that raises its
    * register count. D3D flushes denormals, and the CTS's opfma cases, whose
    * zero-result boundary the redo settles, are compute shaders.
    */
   if (!mesa_shader_stage_is_compute(nir->info.stage) &&
       !(agx_compiler_debug & AGX_DBG_EXACTFMA))
      return false;

   struct util_dynarray fmas;
   util_dynarray_init(&fmas, NULL);

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_ffma && alu->def.bit_size == 32 &&
                (alu->fp_math_ctrl & nir_fp_exact) == nir_fp_exact)
               util_dynarray_append(&fmas, alu);
         }
      }
   }

   bool progress = false;
   util_dynarray_foreach(&fmas, nir_alu_instr *, alu) {
      nir_builder b = nir_builder_create(
         nir_cf_node_get_function(&(*alu)->instr.block->cf_node));
      progress |= lower_ffma32_exact_g15(&b, *alu);
   }

   nir_foreach_function_impl(impl, nir)
      nir_progress(progress, impl, nir_metadata_none);

   util_dynarray_fini(&fmas);
   return progress;
}

/*
 * G15: a texture's size at its view's first level, in n dimensions, decoded
 * from its 32 B descriptor (width at bit 28, height at 42, depth at 110, the
 * first level at 172), and the descriptor's words lower_tex_lod_g15 reads too
 */
struct g15_tex_size {
   nir_def *desc, *w1, *w3, *w5, *first, *size;
};

static struct g15_tex_size
g15_tex_size(nir_builder *b, nir_def *handle, unsigned n)
{
   struct g15_tex_size t;
   nir_def *addr = nir_load_from_texture_handle_agx(b, handle);
   t.desc = nir_load_global_constant(b, 4, 32, addr);
   nir_def *w0 = nir_channel(b, t.desc, 0);
   t.w1 = nir_channel(b, t.desc, 1);
   t.w3 = nir_channel(b, t.desc, 3);
   t.w5 = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, addr, 20));

   nir_def *wh_lo = nir_ushr_imm(b, w0, 28);
   nir_def *width =
      nir_ior(b, wh_lo, nir_ishl_imm(b, nir_iand_imm(b, t.w1, 0x3ff), 4));
   nir_def *height = nir_ubitfield_extract_imm(b, t.w1, 10, 14);
   nir_def *depth = nir_ubitfield_extract_imm(b, t.w3, 14, 14);
   nir_def *size = nir_vec3(b, width, height, depth);
   size = nir_iadd_imm(b, nir_trim_vector(b, size, n), 1);

   t.first = nir_ubitfield_extract_imm(b, t.w5, 12, 4);
   t.size = nir_u2f32(b, nir_umax_imm(b, nir_ushr(b, size, t.first), 1));
   return t;
}

/*
 * G15: whether the hardware takes tex's minimum LOD (AGX_G15_MINLOD): a
 * bias's (lower_regular_texture's packed bias and minimum) or gradients' on a
 * 2D, 2D array or 3D texture, in the LOD word (the min-LOD kind f140 = 2,
 * agx_pack3.c's a3_tex_code_minlod), where the encoder tree has the form: no
 * compare with an array's bias, no 3D offset in the LOD word with a bias. An
 * array's bias and minimum only where its layer is 0 by construction, as
 * F28's immediate (imm); with a layer in a register, the hardware reads no
 * minimum where the tree's sequence puts it (agx_pack3.c's
 * a3_tex_minlod_word2), so it is computed.
 */
static bool
g15_minlod_hw(nir_shader *nir, nir_tex_instr *tex)
{
   uint32_t m = agx_g15_minlod();
   bool grad = tex->op == nir_texop_txd;
   bool shadow = nir_tex_instr_src_index(tex, nir_tex_src_comparator) >= 0;
   int oi = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   bool off_word = oi >= 0 && (shadow || !nir_src_is_const(tex->src[oi].src));

   if (!m || (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_3D))
      return false;

   if (grad)
      return nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0 &&
             (m & AGX_G15_MINLOD_WORD);

   if (tex->op != nir_texop_txb || nir->info.stage != MESA_SHADER_FRAGMENT ||
       nir_tex_instr_src_index(tex, nir_tex_src_lod_bias_min_agx) < 0 ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && off_word))
      return false;

   /* A layer 0 by construction (a plain view read as an array of one) is
    * F28's immediate (imm): the forms have every offset and compare */
   if (tex->is_array && (m & AGX_G15_MINLOD_ARR_IMM) &&
       (tex->backend_flags & AGX_TEXTURE_FLAG_LAYER_ZERO))
      return true;

   if (tex->is_array)
      return false;

   return m & AGX_G15_MINLOD_WORD;
}

/*
 * G15: a LOD clamp (a min LOD: Vulkan's MinLod operand, GL's textureClampARB)
 * the hardware takes (g15_minlod_hw, AGX_G15_MINLOD) stays. Otherwise sample
 * with gradients instead: the given ones, or an implicit LOD's coordinate
 * derivatives scaled by 2^bias, and where their LOD (lower_tex_lod_g15's
 * footprint, plus the bias) is below the clamp, isotropic gradients of LOD
 * min. A fragment shader's 2D, 2D array and 3D samples only. Not verified on
 * the hardware (its LOD may weigh anisotropy where the footprint does not).
 */
static bool
lower_tex_min_lod_g15(nir_builder *b, nir_tex_instr *tex, void *data)
{
   int mi = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   int pi = nir_tex_instr_src_index(tex, nir_tex_src_lod_bias_min_agx);
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   bool grad = tex->op == nir_texop_txd;

   if (g15_minlod_hw(b->shader, tex))
      return false;

   if ((grad ? mi : pi) < 0 || ci < 0 || ti < 0 ||
       (!grad && tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       (!grad && b->shader->info.stage != MESA_SHADER_FRAGMENT) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D))
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   unsigned n = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   nir_def *bias = nir_imm_float(b, 0.0), *min, *dx, *dy;

   if (grad) {
      min = nir_f2f32(b, nir_steal_tex_src(tex, nir_tex_src_min_lod));
      dx = nir_steal_tex_src(tex, nir_tex_src_ddx);
      dy = nir_steal_tex_src(tex, nir_tex_src_ddy);
   } else {
      nir_def *p = nir_steal_tex_src(tex, nir_tex_src_lod_bias_min_agx);
      bias = nir_f2f32(b, nir_unpack_32_2x16_split_x(b, p));
      min = nir_f2f32(b, nir_unpack_32_2x16_split_y(b, p));

      int ci2 = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
      nir_def *coord = nir_trim_vector(b, tex->src[ci2].src.ssa, n);
      dx = nir_ddx(b, coord);
      dy = nir_ddy(b, coord);
   }

   dx = nir_f2f32(b, nir_trim_vector(b, dx, n));
   dy = nir_f2f32(b, nir_trim_vector(b, dy, n));

   int ti2 = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   nir_def *size = g15_tex_size(b, tex->src[ti2].src.ssa, n).size;

   nir_def *scale = nir_fexp2(b, bias);
   dx = nir_fmul(b, dx, scale);
   dy = nir_fmul(b, dy, scale);

   nir_def *sx = nir_fmul(b, dx, size), *sy = nir_fmul(b, dy, size);
   nir_def *rho2 = nir_fmax(b, nir_fdot(b, sx, sx), nir_fdot(b, sy, sy));
   nir_def *lod = nir_fmul_imm(b, nir_flog2(b, rho2), 0.5);
   nir_def *clamped = nir_fge(b, min, lod);

   /* One texel of level min along each axis in turn */
   nir_def *texel = nir_fdiv(b, nir_fexp2(b, min), size);
   nir_def *zero = nir_imm_float(b, 0.0);
   nir_def *ix[3], *iy[3];
   for (unsigned c = 0; c < n; ++c) {
      ix[c] = c == 0 ? nir_channel(b, texel, 0) : zero;
      iy[c] = c == 1 ? nir_channel(b, texel, 1) : zero;
   }

   dx = nir_bcsel(b, clamped, nir_vec(b, ix, n), dx);
   dy = nir_bcsel(b, clamped, nir_vec(b, iy, n), dy);

   tex->op = nir_texop_txd;
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
   return true;
}

/*
 * G15's LOD query, smp bit 85 (Apple's compiler sets it for an smp intrinsic's
 * query flag), is not run: its result layout is not traced. Here the LOD is
 * computed instead: log2 of the larger footprint of the coordinates'
 * derivatives scaled by the size (g15_tex_size), plus the bias; x clamps it to
 * the sampler's LOD range (its state's 9:0 and 19:10, q4.6) and the texture's
 * levels (last level at bit 176 when mipmapped, bit 58). A cube's query keeps
 * its direction (lower_cube_g15): its footprint is that of the face
 * coordinates, the quotient rule's derivatives as nir_lower_tex's
 * lower_gradient_cube_map takes them (dEQP-VK textureQueryLod cubes read the
 * direction's x and y as a 2D coordinate). A null descriptor
 * (agx_set_null_texture, at the zero page) queries 0, as G13's hardware query
 * of it: its 1x1x1 size gave a fragment's 3D query of gl_FragCoord.xyz, whose z
 * slopes, a small positive LOD (dEQP-VK robustness2's null_descriptor 3D
 * fragment cases). Not verified on the hardware otherwise.
 */
static bool
lower_tex_lod_g15(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_lod)
      return false;

   int ci = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   int si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (ci < 0 || ti < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   unsigned n = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   nir_def *coord = nir_trim_vector(b, tex->src[ci].src.ssa, n);

   struct g15_tex_size t = g15_tex_size(b, tex->src[ti].src.ssa, n);
   nir_def *desc = t.desc, *w1 = t.w1, *w3 = t.w3, *w5 = t.w5;
   nir_def *first = t.first, *size = t.size;

   nir_def *dx, *dy;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *p = nir_trim_vector(b, tex->src[ci].src.ssa, 3);
      nir_def *ddx = nir_ddx(b, p), *ddy = nir_ddy(b, p);
      nir_def *a = nir_fabs(b, p);
      nir_def *ax = nir_channel(b, a, 0), *ay = nir_channel(b, a, 1);
      nir_def *az = nir_channel(b, a, 2);
      nir_def *is_z = nir_fge(b, az, nir_fmax(b, ax, ay));
      nir_def *is_y = nir_fge(b, ay, nir_fmax(b, ax, az));

      /* The major axis last: z, else y (xzy), else x (yzx) */
      unsigned xzy[3] = {0, 2, 1}, yzx[3] = {1, 2, 0};
      nir_def *v[3] = {p, ddx, ddy};
      for (unsigned i = 0; i < 3; ++i) {
         v[i] = nir_bcsel(b, is_z, v[i],
                          nir_bcsel(b, is_y, nir_swizzle(b, v[i], xzy, 3),
                                    nir_swizzle(b, v[i], yzx, 3)));
      }

      /* d(Q.xy / Q.z) in the face's [-1, 1], to texels: half the size */
      nir_def *rcp = nir_frcp(b, nir_channel(b, v[0], 2));
      nir_def *q = nir_fmul(b, nir_trim_vector(b, v[0], 2), rcp);
      nir_def *half = nir_fmul_imm(b, size, 0.5);
      nir_def *d[2];
      for (unsigned i = 0; i < 2; ++i) {
         nir_def *dq = v[1 + i];
         nir_def *dz = nir_fmul(b, q, nir_channel(b, dq, 2));
         d[i] = nir_fmul(b, rcp, nir_fsub(b, nir_trim_vector(b, dq, 2), dz));
         d[i] = nir_fmul(b, d[i], half);
      }
      dx = d[0];
      dy = d[1];
   } else {
      dx = nir_fmul(b, nir_ddx(b, coord), size);
      dy = nir_fmul(b, nir_ddy(b, coord), size);
   }
   nir_def *rx2 = nir_fdot(b, dx, dx), *ry2 = nir_fdot(b, dy, dy);
   nir_def *rho2 = nir_fmax(b, rx2, ry2);
   nir_def *lod = nir_fmul_imm(b, nir_flog2(b, rho2), 0.5);

   /* The levels: last level - first level + 1 when mipmapped */
   nir_def *mip = nir_i2b(b, nir_iand_imm(b, w1, 1 << 26));
   nir_def *last = nir_isub(b, nir_ubitfield_extract_imm(b, w5, 16, 4), first);
   nir_def *max_level =
      nir_u2f32(b, nir_bcsel(b, mip, last, nir_imm_int(b, 0)));

   nir_def *lo = nir_imm_float(b, 0.0), *hi = max_level, *mip_filter = NULL;
   if (si >= 0) {
      nir_intrinsic_instr *s = nir_src_as_intrinsic(tex->src[si].src);
      if (s && s->intrinsic == nir_intrinsic_bindless_sampler_agx) {
         nir_def *entry =
            nir_bindless_image_agx(b, nir_u2u32(b, s->src[1].ssa),
                                   .desc_set = nir_intrinsic_desc_set(s));
         nir_def *state = nir_load_global_constant(
            b, 1, 32, nir_load_from_texture_handle_agx(b, entry));
         nir_def *min_lod = nir_fmul_imm(
            b, nir_u2f32(b, nir_iand_imm(b, state, 0x3ff)), 1.0 / 64.0);
         nir_def *max_lod = nir_fmul_imm(
            b, nir_u2f32(b, nir_ubitfield_extract_imm(b, state, 10, 10)),
            1.0 / 64.0);
         lo = min_lod;
         hi = nir_fmin(b, max_lod, max_level);
         mip_filter = nir_ubitfield_extract_imm(b, state, 27, 2);

         /* Anisotropic, the larger footprint over N samples, log2(rho_max /
          * N) with N = min(rho_max / rho_min, the maximum), that is
          * log2(max(rho_min, rho_max / the maximum)). Vulkan writes the
          * ratio's ceiling; Direct3D's hardware takes the ratio, and with
          * the ceiling a ratio a rounding over an integer drops a level
          * (vkd3d-proton's test_sampler_feedback_implicit_lod_aniso). The
          * state's 22:20 hold log2 of the maximum: 0, isotropic.
          */
         nir_def *log2_max =
            nir_u2f32(b, nir_ubitfield_extract_imm(b, state, 20, 3));
         nir_def *rmin2 = nir_fmin(b, rx2, ry2);
         nir_def *spread =
            nir_fmul(b, rho2, nir_fexp2(b, nir_fmul_imm(b, log2_max, -2.0)));
         lod = nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, rmin2, spread)), 0.5);
      }
   }

   int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bi >= 0)
      lod = nir_fadd(b, lod, nir_f2f32(b, tex->src[bi].src.ssa));

   nir_def *x = nir_fmin(b, nir_fmax(b, lod, lo), hi);
   x = nir_fmax(b, nir_fmin(b, x, max_level), nir_imm_float(b, 0.0));

   /* The level accessed: rounded with a nearest mip filter (ceil(x + 0.5) - 1,
    * as Vulkan's level selection), the base level with none */
   if (mip_filter) {
      nir_def *nearest =
         nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, x, 0.5)), -1.0);
      x = nir_bcsel(b, nir_ieq_imm(b, mip_filter, 1 /* nearest */), nearest, x);
      x = nir_bcsel(b, nir_ieq_imm(b, mip_filter, 0 /* none */),
                    nir_imm_float(b, 0.0), x);
   }

   nir_def *res = nir_vec2(b, x, lod);
   nir_def *null = nir_iand(
      b, nir_ieq_imm(b, nir_channel(b, desc, 2), AGX_ZERO_PAGE_ADDRESS >> 4),
      nir_ieq_imm(b, nir_iand_imm(b, w3, 0xfff), 0));
   res = nir_bcsel(b, null, nir_imm_vec2(b, 0.0, 0.0), res);
   if (tex->def.bit_size != 32)
      res = nir_f2fN(b, res, tex->def.bit_size);

   nir_def_replace(&tex->def, nir_pad_vector(b, res, tex->def.num_components));
   return true;
}

/*
 * Hardware bindless texture sources are specified as a 64-bit uniform base
 * address summed with a 32-bit register index. We model in NIR with the
 * bindless_image_agx intrinsic.
 */
/* The index a bindless handle's source idx names in its table, and the table's
 * base in *base */
static agx_index
agx_translate_bindless_index(agx_builder *b, nir_src *handle, agx_index *base,
                             unsigned idx)
{
   nir_intrinsic_instr *intr = nir_src_as_intrinsic(*handle);

   /* G15: a table base in registers (lower_wide_texture_index_g15), or with
    * AGX_G15_TEXOPS=lowpairs a descriptor's address in a preamble pair the
    * instruction names, with a small immediate index (agx_nir_opt_preamble) */
   if (intr->intrinsic == nir_intrinsic_bindless_image_base_agx) {
      nir_intrinsic_instr *pair = nir_src_as_intrinsic(intr->src[1]);
      nir_intrinsic_instr *slot = nir_src_as_intrinsic(intr->src[0]);

      /* AGX_G15_TEXOPS=uidx: the index in a 64-bit preamble slot below u64
       * (a 64-bit index is uidx's alone), the table a pushed pair below u32
       * (agx_nir_opt_preamble) */
      if ((agx_g15_texops() & AGX_G15_TEXOPS_UIDX) && pair && slot &&
          slot->intrinsic == nir_intrinsic_load_preamble &&
          slot->def.bit_size == 64 && slot->def.num_components == 1 &&
          nir_intrinsic_preamble_class(slot) == nir_preamble_class_general &&
          (nir_intrinsic_base(slot) & 3) == 0 &&
          nir_intrinsic_base(slot) + 4 <= 128 &&
          pair->intrinsic == nir_intrinsic_load_preamble &&
          pair->def.bit_size == 64 && pair->def.num_components == 1 &&
          (nir_intrinsic_base(pair) & 3) == 0 &&
          nir_intrinsic_base(pair) + 4 <= 64) {
         *base = agx_uniform(nir_intrinsic_base(pair), AGX_SIZE_64);
         return agx_uniform(nir_intrinsic_base(slot), AGX_SIZE_64);
      }

      if ((agx_g15_texops() & AGX_G15_TEXOPS_LOWPAIRS) && pair &&
          pair->intrinsic == nir_intrinsic_load_preamble &&
          pair->def.bit_size == 64 && pair->def.num_components == 1 &&
          (nir_intrinsic_base(pair) & 3) == 0 &&
          nir_intrinsic_base(pair) < 64 && nir_src_is_const(intr->src[0]) &&
          nir_src_as_uint(intr->src[0]) < 256) {
         *base = agx_uniform(nir_intrinsic_base(pair), AGX_SIZE_64);
         return agx_immediate(nir_src_as_uint(intr->src[0]));
      }

      b->shader->g15_tex_base = true;
      *base = agx_src_index(&intr->src[1]);
      return agx_src_index(&intr->src[0]);
   }

   assert(intr->intrinsic == nir_intrinsic_bindless_image_agx ||
          intr->intrinsic == nir_intrinsic_bindless_sampler_agx);

   *base = agx_uniform(nir_intrinsic_desc_set(intr), AGX_SIZE_64);

   /* G15's instructions name a table's pair below u32 only: a base past it
    * (a vertex shader's many uniforms) moves to the reserved pair
    * (agx_lower_g15_tex_base) */
   if (b->shader->key->dev.gpu_generation >= 15 &&
       ((base->value & 3) || base->value >= 64))
      b->shader->g15_tex_base = true;

   /* G15 takes a constant index below 256 as an immediate (its texture
    * instructions index the table by an 8-bit immediate in their short form);
    * a larger one goes in a register, whose low half the instruction reads */
   if (b->shader->key->dev.gpu_generation >= 15 &&
       nir_src_is_const(intr->src[idx]) &&
       nir_src_as_uint(intr->src[idx]) < 256)
      return agx_immediate(nir_src_as_uint(intr->src[idx]));

   return agx_src_index(&intr->src[idx]);
}

static agx_index
agx_translate_bindless_handle(agx_builder *b, nir_src *handle, agx_index *base)
{
   return agx_translate_bindless_index(b, handle, base, 0);
}

/* G15: a sampler handle (bindless_sampler_agx) as an index into the sampler
 * table at the "descriptor set" uniform pair */
static agx_index
agx_translate_sampler_g15(agx_builder *b, nir_src *handle, agx_index *base)
{
   return agx_translate_bindless_index(b, handle, base, 1);
}

/* A held register base that I writes is no longer held */
static void
agx_g15_tex_base_written(const agx_instr *I, agx_index *cur)
{
   for (unsigned i = 0; i < 2; ++i) {
      if (cur[i].type != AGX_INDEX_REGISTER)
         continue;

      agx_foreach_dest(I, d) {
         agx_index D = I->dest[d];
         if (D.type == AGX_INDEX_REGISTER &&
             D.value < cur[i].value + agx_index_size_16(cur[i]) &&
             D.value + agx_index_size_16(D) > cur[i].value)
            cur[i] = agx_null();
      }

      /* A swap writes its sources */
      if (I->op == AGX_OPCODE_SWAP) {
         agx_foreach_src(I, s) {
            agx_index S = I->src[s];
            if (cur[i].type == AGX_INDEX_REGISTER &&
                S.type == AGX_INDEX_REGISTER &&
                S.value < cur[i].value + agx_index_size_16(cur[i]) &&
                S.value + agx_index_size_16(S) > cur[i].value)
               cur[i] = agx_null();
         }
      }
   }
}

static bool
agx_reg_overlaps(agx_index x, agx_index y)
{
   return x.type == AGX_INDEX_REGISTER && y.type == AGX_INDEX_REGISTER &&
          x.value < y.value + agx_index_size_16(y) &&
          y.value < x.value + agx_index_size_16(x);
}

static bool
agx_instr_touches(const agx_instr *I, agx_index x, bool reads, bool writes)
{
   if (reads) {
      agx_foreach_src(I, s) {
         if (agx_reg_overlaps(I->src[s], x))
            return true;
      }
   }

   if (writes) {
      agx_foreach_dest(I, d) {
         if (agx_reg_overlaps(I->dest[d], x))
            return true;
      }
   }

   return false;
}

/* AGX_G15_TEXOPS=fwdbase: I's table base (its source s, in registers) computed
 * into the reserved pair itself, where I alone reads it: the 64-bit iadd that
 * gives it is in I's block, and between the two nothing reads or writes the
 * base or the pair. Liveness is from before the pass, which reads the bases in
 * place and writes no other register. */
static bool
agx_forward_g15_tex_base(agx_block *block, agx_instr *I, unsigned s,
                         agx_index pair)
{
   agx_index base = I->src[s];

   if (base.type != AGX_INDEX_REGISTER || base.size != AGX_SIZE_64)
      return false;

   agx_foreach_src(I, t) {
      if (t != s && agx_reg_overlaps(I->src[t], base))
         return false;
   }

   agx_instr *def = NULL;

   for (agx_instr *W = agx_prev_op(I); W && &W->link != &block->instructions;
        W = agx_prev_op(W)) {
      if (agx_instr_touches(W, base, false, true)) {
         def = W;
         break;
      }

      if (agx_instr_touches(W, base, true, false) ||
          agx_instr_touches(W, pair, true, true))
         return false;
   }

   if (!def || def->op != AGX_OPCODE_IADD || def->nr_dests != 1 ||
       !agx_is_equiv(def->dest[0], base) || def->dest[0].size != AGX_SIZE_64)
      return false;

   /* Dead after I, but for what I itself writes */
   BITSET_DECLARE(live, AGX_NUM_REGS);
   memcpy(live, block->reg_live_out, sizeof(live));

   agx_foreach_instr_in_block_rev(block, J) {
      agx_foreach_reg_dest(J, d) {
         BITSET_CLEAR_COUNT(live, J->dest[d].value,
                            agx_index_size_16(J->dest[d]));
      }

      if (J == I)
         break;

      agx_foreach_reg_src(J, t) {
         BITSET_SET_COUNT(live, J->src[t].value, agx_index_size_16(J->src[t]));
      }
   }

   for (unsigned i = 0; i < agx_index_size_16(base); ++i) {
      if (BITSET_TEST(live, base.value + i))
         return false;
   }

   def->dest[0] = pair;
   return true;
}

static bool
agx_g15_reads_table(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD;
}

/* A texture instruction's source for each reserved pair: its texture table's
 * base and its sampler table's */
static const unsigned agx_g15_tex_base_src[2] = {2, 6};

static agx_index
agx_g15_tex_base_pair(unsigned i)
{
   return agx_register(AGX_G15_TEX_BASE_REG + 4 * i, AGX_SIZE_64);
}

/* Whether a table base goes through its reserved pair: one in registers, or a
 * uniform pair the instruction cannot name (it names those below u32) */
static bool
agx_g15_moves_base(agx_index base)
{
   return base.type == AGX_INDEX_REGISTER ||
          (base.type == AGX_INDEX_UNIFORM &&
           ((base.value & 3) != 0 || base.value >= 64));
}

static bool
agx_same_base(agx_index a, agx_index b)
{
   return agx_is_equiv(a, b) && a.size == b.size;
}

/* Whether every pass of the loop at header, whose blocks are body, that comes
 * round to the header again runs block: no way leads from the header round to
 * itself past it. A pass that leaves the loop may: a loop that leaves in its
 * first pass ahead of block has then moved the base for nothing, once. */
static bool
agx_g15_in_every_pass(agx_context *ctx, agx_block *header, agx_block *block,
                      const BITSET_WORD *body)
{
   if (block == header)
      return true;

   BITSET_WORD *seen = BITSET_CALLOC(ctx->num_blocks);
   agx_block **stack = malloc(ctx->num_blocks * sizeof(*stack));
   unsigned top = 0;
   bool every = true;

   BITSET_SET(seen, header->index);
   stack[top++] = header;

   while (top && every) {
      agx_block *at = stack[--top];

      agx_foreach_successor(at, succ) {
         if (succ == header) {
            every = false;
         } else if (succ != block && BITSET_TEST(body, succ->index) &&
                    !BITSET_TEST(seen, succ->index)) {
            BITSET_SET(seen, succ->index);
            stack[top++] = succ;
         }
      }
   }

   free(seen);
   free(stack);
   return every;
}

/* AGX_G15_TEXOPS=loopbase: a loop whose textures all take one uniform table
 * base through a reserved pair, one of them in every pass, has the pair hold
 * it from before the loop on. The block ahead of the loop moves it there at
 * its end, unless it holds it already, and forced names it for each of the
 * loop's blocks: nothing else writes the pair in there, so no texture of the
 * loop moves it again. Without this the loop's header knows nothing of what
 * its back edges hold, and the first texture of each pass moved the base.
 *
 * pos is each block's place in the program's order, held what each block
 * lowered so far leaves in the pairs. Returns the pairs so held. */
static unsigned
agx_g15_hoist_loop_tex_bases(agx_context *ctx, agx_block *header,
                             const unsigned *pos, agx_index *held,
                             agx_index *forced)
{
   BITSET_WORD *body = BITSET_CALLOC(ctx->num_blocks);
   agx_block **stack = malloc(ctx->num_blocks * sizeof(*stack));
   agx_block *before = NULL;
   unsigned top = 0, bases = 0;
   bool natural = true;

   /* The loop's blocks: the header, and those that reach a back edge without
    * it. All of them lie behind the header. */
   BITSET_SET(body, header->index);

   agx_foreach_predecessor(header, pred) {
      if (pos[(*pred)->index] < pos[header->index]) {
         natural &= before == NULL;
         before = *pred;
      } else if (!BITSET_TEST(body, (*pred)->index)) {
         BITSET_SET(body, (*pred)->index);
         stack[top++] = *pred;
      }
   }

   while (top && natural) {
      agx_block *at = stack[--top];

      agx_foreach_predecessor(at, pred) {
         if (pos[(*pred)->index] < pos[header->index]) {
            natural = false;
         } else if (!BITSET_TEST(body, (*pred)->index)) {
            BITSET_SET(body, (*pred)->index);
            stack[top++] = *pred;
         }
      }
   }

   /* One way in, from a block that leads nowhere else: what it moves, only
    * the loop pays for */
   if (!natural || !before || before->successors[0] != header ||
       before->successors[1])
      goto out;

   /* The move goes behind that block's last instruction and ahead of its
    * control flow, so that must leave the lanes as they are: a jump, or the
    * loop's own push_exec (an if of every lane, with nowhere to go). A
    * pop_exec there would bring lanes into the loop that the move never ran
    * for. */
   agx_foreach_instr_in_block_rev(before, I) {
      if (!instr_after_logical_end(I))
         break;

      if (I->op != AGX_OPCODE_JMP_EXEC_ANY &&
          I->op != AGX_OPCODE_JMP_EXEC_NONE &&
          !(I->op == AGX_OPCODE_IF_FCMP && !I->target))
         goto out;
   }

   for (unsigned i = 0; i < 2; ++i) {
      agx_index pair = agx_g15_tex_base_pair(i);
      agx_index base = agx_null();
      bool only = true, every = false;

      /* An outer loop holds the pair through this one already */
      if (!agx_is_null(forced[2 * header->index + i]))
         continue;

      agx_foreach_block(ctx, block) {
         if (!BITSET_TEST(body, block->index))
            continue;

         agx_foreach_instr_in_block(block, I) {
            /* A preamble's uniform store changes what the pair would hold;
             * nothing but this pass writes the pair itself */
            if (I->op == AGX_OPCODE_UNIFORM_STORE ||
                agx_instr_touches(I, pair, I->op == AGX_OPCODE_SWAP, true))
               only = false;

            if (!agx_g15_reads_table(I))
               continue;

            agx_index b = I->src[agx_g15_tex_base_src[i]];

            if (!agx_g15_moves_base(b))
               continue;

            if (b.type != AGX_INDEX_UNIFORM ||
                (!agx_is_null(base) && !agx_same_base(base, b))) {
               only = false;
            } else {
               base = b;
               every = every ||
                       agx_g15_in_every_pass(ctx, header, block, body);
            }
         }
      }

      if (!only || !every || agx_is_null(base))
         continue;

      if (!agx_same_base(held[2 * before->index + i], base)) {
         agx_builder b =
            agx_init_builder(ctx, agx_after_block_logical(before));

         agx_mov_to(&b, pair, base);
         held[2 * before->index + i] = base;
      }

      unsigned n;
      BITSET_FOREACH_SET(n, body, ctx->num_blocks)
         forced[2 * n + i] = base;

      ++bases;
   }

out:
   free(body);
   free(stack);
   return bases;
}

/* G15: a texture or sampler table base in registers, or in a uniform pair the
 * instruction cannot name (it names a pair below r32 or u32), moves to its
 * reserved pair: the texture's at AGX_G15_TEX_BASE_REG, the sampler's after
 * it */
void
agx_lower_g15_tex_base(agx_context *ctx)
{
   /* The uniform pair each reserved pair holds at a block's end (null where
    * not known). Nothing else writes the reserved pairs and a uniform keeps
    * its value through the main program, so a pair that holds a texture's
    * uniform base on every path to it is not written again: a loop of eight
    * fetches of one table moved its two bases before each fetch. A back
    * edge's state is not known at the loop's header, but where the whole
    * loop holds one base (AGX_G15_TEXOPS=loopbase,
    * agx_g15_hoist_loop_tex_bases); else the first texture of each pass moves
    * them. A base in registers moves every time, but with
    * AGX_G15_TEXOPS=holdbase, where it is held until written. */
   agx_index *held = calloc(2 * ctx->num_blocks, sizeof(agx_index));
   agx_index *forced = calloc(2 * ctx->num_blocks, sizeof(agx_index));
   unsigned *pos = calloc(ctx->num_blocks, sizeof(unsigned));
   BITSET_WORD *done = BITSET_CALLOC(ctx->num_blocks);
   bool loopbase = (agx_g15_texops() & AGX_G15_TEXOPS_LOOPBASE) &&
                   !(agx_compiler_debug & AGX_DBG_OLDTEXBASE);
   unsigned nr = 0, loop_bases = 0;

   agx_foreach_block(ctx, block)
      pos[block->index] = nr++;

   agx_foreach_block(ctx, block) {
      agx_index cur[2] = {agx_null(), agx_null()};
      bool first = true, header = false;

      agx_foreach_predecessor(block, pred)
         header |= !BITSET_TEST(done, (*pred)->index);

      if (header && loopbase) {
         loop_bases +=
            agx_g15_hoist_loop_tex_bases(ctx, block, pos, held, forced);
      }

      agx_foreach_predecessor(block, pred) {
         for (unsigned i = 0; i < 2; ++i) {
            agx_index h = BITSET_TEST(done, (*pred)->index)
                             ? held[2 * (*pred)->index + i]
                             : agx_null();

            if (first)
               cur[i] = h;
            else if (!agx_same_base(cur[i], h))
               cur[i] = agx_null();
         }

         first = false;
      }

      for (unsigned i = 0; i < 2; ++i) {
         if (!agx_is_null(forced[2 * block->index + i]))
            cur[i] = forced[2 * block->index + i];
      }

      agx_foreach_instr_in_block(block, I) {
         /* a preamble's uniform store changes what a held pair would hold */
         if (I->op == AGX_OPCODE_UNIFORM_STORE)
            cur[0] = cur[1] = agx_null();

         if (!agx_g15_reads_table(I)) {
            agx_g15_tex_base_written(I, cur);
            continue;
         }

         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));

         for (unsigned i = 0; i < 2; ++i) {
            const unsigned s = agx_g15_tex_base_src[i];
            agx_index base = I->src[s];

            /* a pair the instruction names (below u32) is read in place */
            if (!agx_g15_moves_base(base))
               continue;

            agx_index pair = agx_g15_tex_base_pair(i);

            /* AGX_G15_TEXOPS=holdbase: a register base is held as a uniform
             * one, until the register is written (the half-size CS of
             * Cyberpunk's moved one table's base before each of its loop's
             * ten gathers) */
            bool held = base.type == AGX_INDEX_UNIFORM ||
                        (agx_g15_texops() & AGX_G15_TEXOPS_HOLDBASE);
            bool have = held && agx_same_base(cur[i], base) &&
                        !(agx_compiler_debug & AGX_DBG_OLDTEXBASE);

            if (!have && (agx_g15_texops() & AGX_G15_TEXOPS_FWDBASE) &&
                !(agx_compiler_debug & AGX_DBG_OLDTEXBASE) &&
                agx_forward_g15_tex_base(block, I, s, pair)) {
               cur[i] = agx_null();
               I->src[s] = pair;
               continue;
            }

            if (!have)
               agx_mov_to(&b, pair, base);

            cur[i] = held ? base : agx_null();
            I->src[s] = pair;
         }

         agx_g15_tex_base_written(I, cur);
      }

      held[2 * block->index] = cur[0];
      held[2 * block->index + 1] = cur[1];
      BITSET_SET(done, block->index);
   }

   /* Of the compile that is kept: one made again starts here again */
   if (ctx->out)
      ctx->out->loop_bases = MIN2(loop_bases, 255);

   free(held);
   free(forced);
   free(pos);
   free(done);
}

/* A preload of a register that is held throughout moves out of it, after the
 * other preloads and before anything writes a register:
 *
 * - r0's halves, the nesting counter's and the zero of divergent shuffles: a
 *   main fragment shader without control flow may leave a colour there
 *   (agx_shader_info::colour_src), and its epilog may have some, around the
 *   store of a target that is not in the tile.
 * - G15: the reserved pairs of the table bases (a vertex shader's IDs, r4 to r6
 *   from its prolog), which are written before each texture instruction that
 *   names them, past register allocation, which keeps them free.
 *
 * r0 first: its upper half may be held by nothing, and free for what moves.
 */
static void
agx_move_preloads_off_held(agx_context *ctx)
{
   unsigned low = ctx->any_quad_divergent_shuffle ? 2 : ctx->any_cf ? 1 : 0;
   unsigned base = ctx->g15_tex_base ? AGX_G15_TEX_BASE_REG : 0;
   unsigned base_end = ctx->g15_tex_base ? AGX_G15_TEX_BASE_REG + 8 : 0;

   agx_block *block = agx_start_block(ctx);
   agx_instr *first = NULL;

   agx_foreach_instr_in_block(block, I) {
      if (I->op != AGX_OPCODE_PRELOAD) {
         first = I;
         break;
      }
   }

   agx_builder b = agx_init_builder(
      ctx, first ? agx_before_instr(first) : agx_after_block(block));

   for (unsigned bases = 0; bases < 2; ++bases) {
      agx_foreach_instr_in_block_safe(block, I) {
         if (I->op != AGX_OPCODE_PRELOAD)
            break;

         unsigned reg = I->src[0].value;
         unsigned end = reg + agx_size_align_16(I->src[0].size);

         if (bases ? (reg < base_end && end > base) : reg < low) {
            agx_mov_to(&b, I->dest[0], I->src[0]);
            agx_remove_instruction(I);
         }
      }
   }
}

/* G15: a preamble runs in the entry program, which cannot read back the
 * uniforms it writes; it reads pushed word N from register N +
 * AGX_G15_PUSH_REG instead, where the entry program loaded it (agx_esl.c) */
static agx_index
agx_g15_pushed(agx_builder *b, unsigned halfs, enum agx_size size)
{
   unsigned reg = 2 * AGX_G15_PUSH_REG + (halfs & ~1);

   if (size == AGX_SIZE_64) {
      agx_index words[2] = {
         agx_cached_preload(b->shader, reg, AGX_SIZE_32),
         agx_cached_preload(b->shader, reg + 2, AGX_SIZE_32),
      };
      agx_index v = agx_temp(b->shader, AGX_SIZE_64);
      agx_emit_collect_to(b, v, 2, words);
      return v;
   }

   agx_index word = agx_cached_preload(b->shader, reg, AGX_SIZE_32);
   if (size == AGX_SIZE_32)
      return word;

   agx_index v = agx_temp(b->shader, AGX_SIZE_16);
   agx_subdivide_to(b, v, word, halfs & 1);
   return v;
}

/* Preambles write directly to uniform registers, so move from uniform to GPR */
static agx_instr *
agx_emit_load_preamble(agx_builder *b, agx_index dst,
                       nir_intrinsic_instr *instr)
{
   agx_index srcs[4] = {agx_null()};
   unsigned dim = instr->def.num_components;
   assert(dim <= ARRAY_SIZE(srcs) && "shouldn't see larger vectors");

   unsigned base = nir_intrinsic_base(instr);
   unsigned stride = agx_size_align_16(dst.size);
   bool g15 =
      b->shader->is_preamble && b->shader->key->dev.gpu_generation >= 15;

   for (unsigned i = 0; i < dim; ++i) {
      unsigned halfs = base + i * stride;

      if (g15 && halfs + 2 * stride <= 2 * AGX_G15_PUSH_WORDS)
         srcs[i] = agx_g15_pushed(b, halfs, dst.size);
      else
         srcs[i] = agx_uniform(halfs, dst.size);
   }

   return agx_emit_collect_to(b, dst, dim, srcs);
}

static agx_instr *
agx_emit_store_preamble(agx_builder *b, nir_intrinsic_instr *instr)
{
   nir_preamble_class cls = nir_intrinsic_preamble_class(instr);
   unsigned base = nir_intrinsic_base(instr);

   if (cls != nir_preamble_class_general) {
      agx_index heap, offset;
      offset = agx_translate_bindless_handle(b, &instr->src[0], &heap);

      /* base is 32-bit units for images but 16-bit for samplers, hence the
       * division difference to convert into texture/sampler state units.
       */
      if (cls == nir_preamble_class_image)
         return agx_tex_state_store(b, heap, offset, base / 2);
      else
         return agx_sampler_state_store(b, heap, offset, base);
   }

   agx_index vec = agx_src_index(&instr->src[0]);
   unsigned stride = agx_size_align_16(vec.size);
   unsigned nr = nir_src_num_components(instr->src[0]);

   /* G15 packs a store of n elements as n movs (a3_uniform_store): a store of
    * each saves the copies that would gather them into one vector */
   unsigned per = 4 / stride;
   if (b->shader->key->dev.gpu_generation >= 15 &&
       (agx_g15_pre() & AGX_G15_PRE_SCAL))
      per = 1;

   for (unsigned i = 0; i < nr; i += per) {
      agx_index data[4] = {0};
      unsigned count = MIN2(per, nr - i);

      for (unsigned c = 0; c < count; ++c) {
         data[c] = agx_extract_nir_src(b, instr->src[0], i + c);
      }

      agx_uniform_store(b, agx_emit_collect(b, count, data),
                        agx_immediate(base + i * stride), BITFIELD_MASK(count));
   }

   return NULL;
}

static enum agx_dim
agx_tex_dim(enum glsl_sampler_dim dim, bool array)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      return array ? AGX_DIM_1D_ARRAY : AGX_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      return array ? AGX_DIM_2D_ARRAY : AGX_DIM_2D;

   case GLSL_SAMPLER_DIM_MS:
      return array ? AGX_DIM_2D_MS_ARRAY : AGX_DIM_2D_MS;

   case GLSL_SAMPLER_DIM_3D:
      assert(!array && "3D arrays unsupported");
      return AGX_DIM_3D;

   case GLSL_SAMPLER_DIM_CUBE:
      return array ? AGX_DIM_CUBE_ARRAY : AGX_DIM_CUBE;

   case GLSL_SAMPLER_DIM_BUF:
      UNREACHABLE("Buffer textures should have been lowered");

   default:
      UNREACHABLE("Invalid sampler dim\n");
   }
}

/*
 * G15's end-of-tile block write (imgwblk) takes the image's descriptor by
 * address and explicit coordinates. The coordinates are the tile's first
 * pixel, the tile's position in the grid times its size, which the hardware
 * gives the program as the threadgroup's position and its dispatch size, as
 * in demo15's end-of-tile program. The descriptors' addresses are 64-bit
 * uniforms, one per render target (the IR's index), that the entry program
 * loads; the offset is the render target's offset in the tilebuffer.
 *
 * Only the non-layered 2D forms (one sample or multisampled) with implicit
 * coordinates and a constant render target are built. What imgwblk's layer
 * operand holds is not known: the other forms keep G13's operands, which the
 * packer rejects.
 */
static bool
agx_block_image_store_g15_supported(const nir_intrinsic_instr *instr)
{
   return instr->intrinsic == nir_intrinsic_image_store_block_agx &&
          nir_src_is_const(instr->src[0]) &&
          (nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_2D ||
           nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_MS) &&
          !nir_intrinsic_explicit_coord(instr);
}

static agx_instr *
agx_emit_block_image_store_g15(agx_builder *b, nir_intrinsic_instr *instr)
{
   unsigned rt = nir_src_as_uint(instr->src[0]);
   agx_index offset = agx_src_index(&instr->src[1]);

   if (nir_src_is_const(instr->src[1]) &&
       nir_src_as_uint(instr->src[1]) < BITFIELD_BIT(16))
      offset = agx_immediate(nir_src_as_uint(instr->src[1]));

   agx_index x = agx_temp(b->shader, AGX_SIZE_32);
   agx_index y = agx_temp(b->shader, AGX_SIZE_32);
   agx_index w = agx_temp(b->shader, AGX_SIZE_32);
   agx_index h = agx_temp(b->shader, AGX_SIZE_32);

   agx_mov_to(b, w,
              agx_get_sr(b, 16, AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_X));
   agx_mov_to(b, h,
              agx_get_sr(b, 16, AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_Y));
   agx_imad_to(b, x, agx_get_sr(b, 32, AGX_SR_THREADGROUP_POSITION_IN_GRID_X),
               w, agx_zero(), 0);
   agx_imad_to(b, y, agx_get_sr(b, 32, AGX_SR_THREADGROUP_POSITION_IN_GRID_Y),
               h, agx_zero(), 0);

   bool ms = nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_MS;
   bool array = nir_intrinsic_image_array(instr);

   /* A layered target's layer (the tile's) is a third coordinate, whose low
    * half pack_imgwir takes */
   agx_index coords;
   if (array) {
      agx_index layer = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, layer, agx_src_index(&instr->src[2]));
      coords = agx_emit_collect(b, 3, (agx_index[]){x, y, layer});
   } else {
      coords = agx_vec2(b, x, y);
   }

   return agx_block_image_store(
      b, agx_uniform(4 * rt, AGX_SIZE_64), agx_immediate(rt), offset, coords,
      agx_format_for_pipe(nir_intrinsic_format(instr)),
      agx_tex_dim(ms ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D, array), true);
}

static agx_instr *
agx_emit_block_image_store(agx_builder *b, nir_intrinsic_instr *instr)
{
   if (b->shader->key->dev.gpu_generation >= 15 &&
       agx_block_image_store_g15_supported(instr))
      return agx_emit_block_image_store_g15(b, instr);

   agx_index offset = agx_src_index(&instr->src[1]);
   agx_index coords = agx_src_index(&instr->src[2]);
   enum agx_format format = agx_format_for_pipe(nir_intrinsic_format(instr));

   bool ms = nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_MS;
   bool array = nir_intrinsic_image_array(instr);
   enum agx_dim dim = agx_tex_dim(nir_intrinsic_image_dim(instr), array);
   bool explicit = nir_intrinsic_explicit_coord(instr);

   /* Modified coordinate descriptor */
   if (!explicit) {
      if (array) {
         agx_index layer = coords;
         coords = agx_temp(b->shader, AGX_SIZE_32);
         agx_emit_collect_to(b, coords, 2,
                             (agx_index[]){
                                ms ? agx_mov_imm(b, 16, 0) : layer,
                                ms ? layer : agx_undef(AGX_SIZE_16),
                             });
      } else {
         coords = agx_null();
      }
   }

   agx_index base, index;
   if (instr->intrinsic == nir_intrinsic_bindless_image_store_block_agx) {
      index = agx_translate_bindless_handle(b, &instr->src[0], &base);

      /* G15 takes a constant index as an immediate */
      assert(base.size == AGX_SIZE_64);
      assert(index.size == AGX_SIZE_32 || index.type == AGX_INDEX_IMMEDIATE);
   } else {
      base = agx_zero();
      index = agx_src_index(&instr->src[0]);

      assert(index.size == AGX_SIZE_16);
   }

   // XXX: how does this possibly work
   if (format == AGX_FORMAT_F16)
      format = AGX_FORMAT_I16;

   return agx_block_image_store(b, base, index, offset, coords, format, dim,
                                explicit);
}

static agx_instr *
agx_load_compute_dimension(agx_builder *b, agx_index dst,
                           nir_intrinsic_instr *instr, enum agx_sr base)
{
   unsigned dim = instr->def.num_components;
   unsigned size = instr->def.bit_size;
   assert(size == 16 || size == 32);

   agx_index srcs[] = {
      agx_get_sr(b, size, base + 0),
      agx_get_sr(b, size, base + 1),
      agx_get_sr(b, size, base + 2),
   };

   return agx_emit_collect_to(b, dst, dim, srcs);
}

static enum agx_atomic_opc
translate_atomic_opcode(nir_atomic_op op)
{
   /* clang-format off */
   switch (op) {
   case nir_atomic_op_iadd:    return AGX_ATOMIC_OPC_ADD;
   case nir_atomic_op_imin:    return AGX_ATOMIC_OPC_IMIN;
   case nir_atomic_op_umin:    return AGX_ATOMIC_OPC_UMIN;
   case nir_atomic_op_imax:    return AGX_ATOMIC_OPC_IMAX;
   case nir_atomic_op_umax:    return AGX_ATOMIC_OPC_UMAX;
   case nir_atomic_op_iand:    return AGX_ATOMIC_OPC_AND;
   case nir_atomic_op_ior:     return AGX_ATOMIC_OPC_OR;
   case nir_atomic_op_ixor:    return AGX_ATOMIC_OPC_XOR;
   case nir_atomic_op_xchg:    return AGX_ATOMIC_OPC_XCHG;
   case nir_atomic_op_cmpxchg: return AGX_ATOMIC_OPC_CMPXCHG;
   case nir_atomic_op_fadd:    return AGX_ATOMIC_OPC_FADD;
   default: UNREACHABLE("unknown atomic opcode");
   }
   /* clang-format on */
}

/*
 * The "base" of a local load/store/atomic can be zero but no other immediates.
 * This would be a little silly to handle when inlining immediates, so we
 * instead exclude these ops from immediate inlining and just handle 0 specially
 * when translating.
 */
static agx_index
agx_local_base(nir_src src)
{
   if (nir_src_is_const(src) && nir_src_as_uint(src) == 0)
      return agx_zero();
   else
      return agx_src_index(&src);
}

static void
agx_emit_atomic(agx_builder *b, agx_index dst, nir_intrinsic_instr *instr,
                bool local)
{
   enum agx_atomic_opc op =
      translate_atomic_opcode(nir_intrinsic_atomic_op(instr));
   agx_index base =
      local ? agx_local_base(instr->src[0]) : agx_src_index(&instr->src[0]);
   agx_index value = agx_src_index(&instr->src[local ? 1 : 2]);
   agx_index index = local ? agx_zero() : agx_src_index(&instr->src[1]);

   /* cmpxchg (only) takes 2 sources, passed in consecutive registers */
   if (op == AGX_ATOMIC_OPC_CMPXCHG) {
      agx_index value2 = agx_src_index(&instr->src[local ? 2 : 3]);
      value = agx_vec2(b, value2, value);
   }

   if (local) {
      assert(base.size == AGX_SIZE_16);
      agx_local_atomic_to(b, dst, value, base, index, op);
   } else {
      assert(base.size == AGX_SIZE_64);
      agx_atomic_to(b, dst, value, base, index, op);
   }
}

static enum agx_format
format_for_bitsize(unsigned bitsize)
{
   switch (bitsize) {
   case 8:
      return AGX_FORMAT_I8;
   case 16:
      return AGX_FORMAT_I16;
   case 32:
      return AGX_FORMAT_I32;
   default:
      UNREACHABLE("should've been lowered");
   }
}

/* A local load's or store's constant byte offset, NIR's base: G15's ldtg and
 * sttg add it to the address (a3_local_mem). Only AGX_G15_LAT=tg puts one
 * there (agx_optimize_nir). */
static uint32_t
agx_local_offset(agx_builder *b, nir_intrinsic_instr *instr)
{
   uint32_t offset = nir_intrinsic_base(instr);
   assert(offset == 0 || b->shader->key->dev.gpu_generation >= 15);
   assert(offset <= INT16_MAX);
   return offset;
}

/* AGX_G15_LAT=tgidx: a threadgroup address x << k in 16 bits (k 1-4, the form
 * agx_nir_shared_index leaves) as the instruction's index x, which it shifts
 * by k (a3_local_mem), the base zero: the shift's own instruction goes. */
static bool
agx_local_index(agx_builder *b, nir_src src, agx_index *index,
                unsigned *shift)
{
   if (b->shader->key->dev.gpu_generation < 15 ||
       !(agx_g15_latency() & AGX_G15_LAT_TGIDX))
      return false;

   nir_alu_instr *shl = nir_src_as_alu(src);
   if (!shl || shl->op != nir_op_ishl || shl->def.num_components != 1 ||
       shl->def.bit_size != 16 || !nir_src_is_const(shl->src[1].src))
      return false;

   unsigned k = nir_alu_src_as_uint(shl->src[1]) & 15;
   if (k < 1 || k > 4)
      return false;

   *index = agx_extract_nir_src(b, shl->src[0].src, shl->src[0].swizzle[0]);
   *shift = k;
   return true;
}

static void
agx_emit_local_load(agx_builder *b, agx_index dst, nir_intrinsic_instr *instr)
{
   agx_index base, index = agx_zero();
   unsigned shift = 0;
   if (agx_local_index(b, instr->src[0], &index, &shift))
      base = agx_zero();
   else
      base = agx_local_base(instr->src[0]);
   assert(base.size == AGX_SIZE_16);

   enum agx_format format = format_for_bitsize(instr->def.bit_size);
   unsigned nr = instr->def.num_components;
   unsigned mask = BITFIELD_MASK(nr);

   agx_instr *I = agx_local_load_to(b, dst, base, index, format, mask);
   I->imm = agx_local_offset(b, instr);
   I->shift = shift;
   agx_emit_cached_split(b, dst, nr);
}

static void
agx_emit_local_store(agx_builder *b, nir_intrinsic_instr *instr)
{
   agx_index value = agx_src_index(&instr->src[0]);
   agx_index base, index = agx_zero();
   unsigned shift = 0;
   if (agx_local_index(b, instr->src[1], &index, &shift))
      base = agx_zero();
   else
      base = agx_local_base(instr->src[1]);
   assert(base.size == AGX_SIZE_16);

   enum agx_format format = format_for_bitsize(nir_src_bit_size(instr->src[0]));
   unsigned mask = BITFIELD_MASK(
      nir_src_num_components(instr->src[0])); /* XXX: there's a write mask */

   agx_instr *I = agx_local_store(b, value, base, index, format, mask);
   I->imm = agx_local_offset(b, instr);
   I->shift = shift;
}

static void
agx_emit_load_scratch(agx_builder *b, agx_index dst, nir_intrinsic_instr *instr)
{
   agx_index offset = agx_src_index(&instr->src[0]);
   enum agx_format format = format_for_bitsize(instr->def.bit_size);
   unsigned nr = instr->def.num_components;
   unsigned mask = BITFIELD_MASK(nr);

   agx_stack_load_to(b, dst, offset, format, mask);
   agx_emit_cached_split(b, dst, nr);
   b->shader->any_scratch = true;
}

static void
agx_emit_store_scratch(agx_builder *b, nir_intrinsic_instr *instr)
{
   agx_index value = agx_recollect_vector(b, instr->src[0]);
   agx_index offset = agx_src_index(&instr->src[1]);
   enum agx_format format = format_for_bitsize(nir_src_bit_size(instr->src[0]));
   unsigned mask = BITFIELD_MASK(nir_src_num_components(instr->src[0]));

   agx_stack_store(b, value, offset, format, mask);
   b->shader->any_scratch = true;
}

/*
 * The channels of a texture's or an image load's destination. G13 writes four
 * registers whatever the mask. G15 writes the mask's alone: Apple's programs
 * hold one read's result in the registers after another's while both are in
 * flight (Cyberpunk 2077: one-channel samples at once into r8 to r12, in order
 * and out of it; two and three channels and 16-bit results too).
 */
static unsigned
agx_tex_channels(agx_builder *b, nir_def *def, bool masked, bool sparse)
{
   if (sparse)
      return 8;

   if (!masked || b->shader->key->dev.gpu_generation < 15 ||
       !(agx_g15_texops() & AGX_G15_TEXOPS_MASKED))
      return 4;

   unsigned n = util_bitcount(nir_def_components_read(def));
   return n ? n : 4;
}

static unsigned
agx_expand_tex_to(agx_builder *b, nir_def *def, agx_index src, bool masked)
{
   unsigned nr_channels = def->num_components;
   nir_component_mask_t mask = nir_def_components_read(def);

   if (!masked)
      mask = (nir_component_mask_t)BITFIELD_MASK(nr_channels);

   agx_index packed_channels[8] = {agx_null()};
   agx_index unpacked_channels[8] = {agx_null()};

   /* Hardware writes the masked components contiguously, expand out for NIR */
   unsigned nr_packed = agx_channels(src);
   if (nr_packed == 1)
      packed_channels[0] = src;
   else
      agx_emit_split(b, packed_channels, src, nr_packed);

   /* A result sampled at 32 bits for a 16-bit def (agx_emit_tex) */
   if (src.size == AGX_SIZE_32 && def->bit_size == 16) {
      for (unsigned i = 0; i < nr_packed; ++i) {
         agx_index h = agx_temp(b->shader, AGX_SIZE_16);
         agx_fmov_to(b, h, packed_channels[i]);
         packed_channels[i] = h;
      }

      src.size = AGX_SIZE_16;
   }

   for (unsigned i = 0; i < nr_channels; ++i) {
      unpacked_channels[i] =
         (mask & BITFIELD_BIT(i))
            ? packed_channels[util_bitcount(mask & BITFIELD_MASK(i))]
            : agx_undef(src.size);
   }

   agx_emit_collect_to(b, agx_def_index(def), nr_channels, unpacked_channels);
   return mask;
}

static agx_instr *
agx_emit_image_load(agx_builder *b, agx_index dst, nir_intrinsic_instr *intr)
{
   agx_index ms_index = agx_src_index(&intr->src[2]);
   agx_index lod = agx_src_index(&intr->src[3]);
   enum agx_lod_mode lod_mode = AGX_LOD_MODE_LOD_MIN;
   bool sparse = intr->intrinsic == nir_intrinsic_image_sparse_load ||
                 intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;

   agx_index bindless = agx_immediate(0), texture;
   if (intr->intrinsic == nir_intrinsic_bindless_image_load ||
       intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {

      texture = agx_translate_bindless_handle(b, &intr->src[0], &bindless);
   } else if (nir_src_is_const(intr->src[0]) &&
              nir_src_as_uint(intr->src[0]) < 0x100) {
      texture = agx_immediate(nir_src_as_uint(intr->src[0]));
   } else {
      texture = agx_src_index(&intr->src[0]);
   }

   assert(nir_src_num_components(intr->src[1]) == 4);
   agx_index coord[4] = {
      agx_extract_nir_src(b, intr->src[1], 0),
      agx_extract_nir_src(b, intr->src[1], 1),
      agx_extract_nir_src(b, intr->src[1], 2),
      agx_extract_nir_src(b, intr->src[1], 3),
   };

   /* Get the image dimension. Cubes are lowered to 2D, since they are logically
    * equivalent for imageLoad, but out-of-bounds behaviour for cubes on G13
    * is wrong according to Piglit's arb_shader_image_load_store-invalid.
    *
    * This requires a matching transform in the driver.
    */
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);

   if (dim == GLSL_SAMPLER_DIM_CUBE) {
      dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   }

   bool is_ms = dim == GLSL_SAMPLER_DIM_MS;
   unsigned coord_comps = glsl_get_sampler_dim_coordinate_components(dim);
   if (is_ms && b->shader->key->dev.gpu_generation >= 15) {
      /* G15's word: the sample index at bit 12, an array's layer clamped to
       * 0x7ff below it (lower_regular_texture) */
      agx_index sample = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, sample, ms_index);

      agx_index base = agx_immediate(0);
      if (is_array) {
         agx_index layer = coord[coord_comps];
         agx_index max = agx_mov_imm(b, 32, 0x7ff);
         base = agx_icmpsel(b, layer, max, layer, max, AGX_ICOND_ULT);
      }

      agx_index word = agx_temp(b->shader, AGX_SIZE_32);
      agx_bfi_to(b, word, base, sample, agx_immediate(12), 4);
      coord[coord_comps++] = word;
   } else if (is_array && is_ms) {
      agx_index layer = agx_temp(b->shader, AGX_SIZE_16);
      agx_subdivide_to(b, layer, coord[coord_comps], 0);

      assert(ms_index.size == AGX_SIZE_16);
      agx_index tmp = agx_temp(b->shader, AGX_SIZE_32);
      agx_emit_collect_to(b, tmp, 2, (agx_index[]){ms_index, layer});
      coord[coord_comps++] = tmp;
   } else if (is_ms) {
      agx_index tmp = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, tmp, ms_index);
      coord[coord_comps++] = tmp;
   } else if (is_array) {
      coord_comps++;
   }

   /* Multisampled images do not support mipmapping. G15 fetches at level 0,
    * as agx_emit_tex */
   if (is_ms && b->shader->key->dev.gpu_generation >= 15) {
      lod = agx_immediate(0);
   } else if (is_ms) {
      lod_mode = AGX_LOD_MODE_AUTO_LOD;
      lod = agx_zero();
   }

   agx_index coords = agx_emit_collect(b, coord_comps, coord);
   agx_index tmp =
      agx_vec_temp(b->shader, dst.size,
                   agx_tex_channels(b, &intr->def, !sparse, sparse));
   agx_index sampler = agx_immediate(0), sampler_base = agx_null();

   /* G15 reads an image as a fetch with the txf sampler, whose handle its
    * drivers put in the sample index's place, or the LOD's for a
    * multisampled image (lower_image_load_g15). An image_load, unlike a
    * texture_load, stays in order with the image writes; at most a read-only
    * image's load became a txf. */
   if (b->shader->key->dev.gpu_generation >= 15) {
      b->shader->out->uses_sampler_heap = true;
      sampler = agx_translate_sampler_g15(
         b, is_ms ? &intr->src[3] : &intr->src[2], &sampler_base);

      /* As agx_emit_tex: after the pixel fence */
      if (b->shader->stage == MESA_SHADER_FRAGMENT)
         agx_wait_pixel_mask(b, 0x200);
   }

   agx_instr *I =
      agx_image_load_to(b, tmp, coords, lod, bindless, texture, sampler,
                        agx_null(), sampler_base, agx_tex_dim(dim, is_array),
                        lod_mode, 0, false, sparse, nir_is_coherent(intr));
   I->mask = agx_expand_tex_to(b, &intr->def, tmp, !sparse);

   b->shader->out->uses_txf = true;
   b->shader->out->sampler_state_count =
      MAX2(b->shader->out->sampler_state_count, 1);
   return NULL;
}

static agx_instr *
agx_emit_export(agx_builder *b, unsigned base, nir_src src)
{
   agx_builder b_ = *b;
   agx_cursor after_cursor = agx_after_block(agx_exit_block(b->shader));
   b_.cursor = after_cursor;

   for (unsigned c = 0; c < nir_src_num_components(src); ++c) {
      agx_index chan = agx_extract_nir_src(b, src, c);
      unsigned stride = agx_size_align_16(chan.size);

      agx_export(&b_, chan, base + (c * stride));
   }

   if (agx_cursors_equal(b->cursor, after_cursor)) {
      b->cursor = agx_after_block_logical(b->cursor.block);
   }

   return NULL;
}

static agx_instr *
agx_load_exported_to(agx_builder *b, agx_index dst, unsigned base, unsigned nr)
{
   agx_index chans[4] = {0};
   unsigned stride = agx_size_align_16(dst.size);

   for (unsigned c = 0; c < nr; ++c) {
      chans[c] = agx_cached_preload(b->shader, base + c * stride, dst.size);
   }

   return agx_emit_collect_to(b, dst, nr, chans);
}

static agx_instr *
agx_emit_image_store(agx_builder *b, nir_intrinsic_instr *instr)
{
   /* See remarks in agx_emit_image_load */
   enum glsl_sampler_dim glsl_dim = nir_intrinsic_image_dim(instr);
   bool is_array = nir_intrinsic_image_array(instr);

   if (glsl_dim == GLSL_SAMPLER_DIM_CUBE) {
      glsl_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   }

   enum agx_dim dim = agx_tex_dim(glsl_dim, is_array);
   assert(glsl_dim != GLSL_SAMPLER_DIM_MS && "needs to be lowered");

   agx_index base, index;
   if (instr->intrinsic == nir_intrinsic_bindless_image_store) {
      index = agx_translate_bindless_handle(b, &instr->src[0], &base);

      /* G15 takes a constant index as an immediate */
      assert(base.size == AGX_SIZE_64);
      assert(index.size == AGX_SIZE_32 || index.type == AGX_INDEX_IMMEDIATE);
   } else {
      base = agx_zero();
      index = agx_src_index(&instr->src[0]);

      assert(index.size == AGX_SIZE_16);
   }

   agx_index coords4 = agx_src_index(&instr->src[1]);
   agx_index lod = agx_src_index(&instr->src[4]);
   assert(lod.size == AGX_SIZE_16);

   int coord_components = glsl_get_sampler_dim_coordinate_components(glsl_dim);
   if (is_array)
      coord_components++;

   agx_index coord_comps[4] = {};
   for (unsigned i = 0; i < coord_components; ++i)
      coord_comps[i] = agx_emit_extract(b, coords4, i);

   agx_index coords = agx_emit_collect(b, coord_components, coord_comps);
   agx_index data = agx_src_index(&instr->src[3]);

   /* If the image format has less than 4 components, nir_opt_shrink_stores can
    * shrink the store. But the IR still expects 4 components: pad with undef.
    */
   if (nir_src_num_components(instr->src[3]) < 4) {
      agx_index chan[4] = {agx_null()};

      for (unsigned i = 0; i < 4; ++i) {
         if (i < nir_src_num_components(instr->src[3]))
            chan[i] = agx_extract_nir_src(b, instr->src[3], i);
         else
            chan[i] = agx_undef(data.size);
      }

      data = agx_emit_collect(b, 4, chan);
   }

   /* Image stores act like tilebuffer stores when used for tib spilling */
   b->shader->out->tag_write_disable = false;

   return agx_image_write(b, data, coords, lod, base, index, dim,
                          nir_is_coherent(instr));
}

static enum agx_simd_op
translate_simd_op(nir_op op)
{
#define CASE(agx_, nir_)                                                       \
   case nir_op_##nir_:                                                         \
      return AGX_SIMD_OP_##agx_;

   switch (op) {
      CASE(AND, iand)
      CASE(FADD, fadd)
      CASE(OR, ior)
      CASE(FMUL, fmul)
      CASE(XOR, ixor)
      CASE(FMIN, fmin)
      CASE(FMAX, fmax)
      CASE(IADD, iadd)
      CASE(SMIN, imin)
      CASE(SMAX, imax)
      CASE(UMIN, umin)
      CASE(UMAX, umax)
   default:
      UNREACHABLE("unknown simd op");
   }
#undef CASE
}

/* A shuffle by a lane in a register, in a shader with control flow: before G15
 * an inactive thread's lane counts too (agx_lower_divergent_shuffle). Apple's
 * G15 code has no such care: Cyberpunk 2077's full-size compute shader writes
 * over the lane's register in the shuffle itself, in an if in an if in a loop
 * (simd_shuffle $r1, $r2, ^r1l at 0x17b4).
 */
static void
agx_note_divergent_shuffle(agx_context *ctx)
{
   if (ctx->key->dev.gpu_generation >= 15 &&
       (agx_g15_latency() & AGX_G15_LAT_SHUF))
      return;

   ctx->any_quad_divergent_shuffle |= ctx->any_cf;
}

static agx_instr *
agx_emit_intrinsic(agx_builder *b, nir_intrinsic_instr *instr)
{
   agx_index dst = nir_intrinsic_infos[instr->intrinsic].has_dest
                      ? agx_def_index(&instr->def)
                      : agx_null();
   mesa_shader_stage stage = b->shader->stage;

   switch (instr->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
      /* handled later via load_vary */
      return NULL;
   case nir_intrinsic_load_interpolated_input:
      assert(stage == MESA_SHADER_FRAGMENT);
      agx_emit_load_vary(b, dst, instr);
      return NULL;

   case nir_intrinsic_load_coefficients_agx:
      assert(stage == MESA_SHADER_FRAGMENT);
      agx_ldcf_to(b, dst, cf_for_intrinsic(b, instr), 1);
      agx_emit_cached_split(b, dst, 3);
      return NULL;

   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_constant_agx:
      agx_emit_load(b, dst, instr);
      return NULL;

   case nir_intrinsic_store_uvs_agx:
      assert(stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL);
      return agx_st_vary(b, agx_src_index(&instr->src[1]),
                         agx_src_index(&instr->src[0]));

   case nir_intrinsic_store_agx:
      agx_emit_store(b, instr);
      return NULL;

   case nir_intrinsic_store_shared:
      agx_emit_local_store(b, instr);
      return NULL;

   case nir_intrinsic_load_shared:
      agx_emit_local_load(b, dst, instr);
      return NULL;

   case nir_intrinsic_global_atomic_agx:
   case nir_intrinsic_global_atomic_swap_agx:
      agx_emit_atomic(b, dst, instr, false);
      return NULL;

   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      agx_emit_atomic(b, dst, instr, true);
      return NULL;

   case nir_intrinsic_store_zs_agx:
      assert(stage == MESA_SHADER_FRAGMENT);
      return agx_emit_store_zs(b, instr);

   case nir_intrinsic_store_local_pixel_agx:
      return agx_emit_local_store_pixel(b, instr);

   case nir_intrinsic_load_local_pixel_agx:
      assert(stage == MESA_SHADER_FRAGMENT);
      agx_emit_local_load_pixel(b, dst, instr);
      return NULL;

   case nir_intrinsic_load_pixel_coord:
      return agx_emit_collect_to(
         b, dst, 2,
         (agx_index[2]){
            agx_get_sr(b, 16, AGX_SR_THREAD_POSITION_IN_GRID_X),
            agx_get_sr(b, 16, AGX_SR_THREAD_POSITION_IN_GRID_Y),
         });

   case nir_intrinsic_load_frag_coord_z: {
      agx_index cf = agx_get_cf(b->shader, VARYING_SLOT_POS, 2, 0);

      return agx_iter_to(b, dst, cf, agx_zero(), 1, AGX_INTERPOLATION_CENTER,
                         false);
   }

   case nir_intrinsic_load_frag_coord_w: {
      agx_index cf = agx_get_cf(b->shader, VARYING_SLOT_POS, 3, 0);

      return agx_iter_to(b, dst, cf, agx_zero(), 1, AGX_INTERPOLATION_CENTER,
                         false);
   }

   case nir_intrinsic_sample_mask_agx: {
      assert(stage == MESA_SHADER_FRAGMENT);
      b->shader->out->writes_sample_mask = true;

      /* We need to wait_pix before running Z/S tests, but we don't need to
       * wait_pix before merely discarding. Omit the wait_pix when the affected
       * samples are unconditionally killed.
       */
      bool no_tests =
         nir_src_is_const(instr->src[1]) && nir_src_as_uint(instr->src[1]) == 0;

      if (b->shader->key->dev.gpu_generation >= 15) {
         agx_instr *I = agx_emit_sample_mask_g15(b, instr, !no_tests);

         if (!no_tests && agx_test_releases_fence_g15(b, instr)) {
            agx_signal_pix(b, 0x1);
            b->shader->out->pix_signal_mask |= 0x1;
         }

         return I;
      }

      if (!no_tests)
         agx_wait_pixel_mask(b, 0x1);

      return agx_sample_mask(b, agx_src_index(&instr->src[0]),
                             agx_src_index(&instr->src[1]));
   }

   case nir_intrinsic_load_back_face_agx:
      return agx_get_sr_to(b, dst, AGX_SR_BACKFACING);

   case nir_intrinsic_load_samples_log2_agx:
      return agx_get_sr_to(b, dst, AGX_SR_SAMPLES_LOG2);

   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_sample_mask:
      /* G15 has no readable sample mask input (draws.md, Multisampling): the
       * coverage (sr66, which Apple's per-sample shading reads) stands in
       * for it */
      if (instr->intrinsic == nir_intrinsic_load_sample_mask_in &&
          b->shader->key->dev.gpu_generation < 15)
         return agx_get_sr_to(b, dst, AGX_SR_INPUT_SAMPLE_MASK);

      return agx_get_sr_coverage_to(b, dst, AGX_SR_COVERAGE_MASK);

   case nir_intrinsic_load_helper_invocation:
      /* Compare special register to zero. We could lower this in NIR (letting
       * us fold in an inot) but meh?
       */
      return agx_icmp_to(b, dst,
                         agx_get_sr_coverage(b, 32, AGX_SR_IS_ACTIVE_THREAD),
                         agx_zero(), AGX_ICOND_UEQ, false);

   case nir_intrinsic_load_vertex_id_zero_base:
      assert(stage == MESA_SHADER_COMPUTE && "only for SW VS");
      return agx_mov_to(b, dst, agx_abs(agx_vertex_id_zero_base(b)));

   case nir_intrinsic_load_vertex_id:
      /* We don't assert the HW stage since we use this same ABI with SW VS */
      return agx_mov_to(b, dst, agx_abs(agx_vertex_id(b)));

   case nir_intrinsic_load_primitive_id:
      /* G15: a vertex shader reading the primitive ID is a tessellation
       * evaluation shader run by the hardware tessellator, whose patch ID is
       * a special register */
      if (agx_ids_in_sr(b)) {
         return agx_mov_to(b, dst,
                           agx_abs(agx_cached_sr(b->shader,
                                                 &b->shader->patch_id_sr,
                                                 AGX_SR_PATCH_ID)));
      }

      assert(stage == MESA_SHADER_TESS_EVAL);
      return agx_mov_to(b, dst, agx_abs(agx_vertex_id(b)));

   case nir_intrinsic_load_instance_id:
      return agx_mov_to(b, dst, agx_abs(agx_instance_id(b)));

   case nir_intrinsic_load_tess_coord_xy: {
      /* G15: as the patch ID, the hardware tessellator's u and v (f32,
       * inferred: Apple's shaders add and subtract them as floats) */
      if (agx_ids_in_sr(b)) {
         agx_index coords[] = {
            agx_cached_sr(b->shader, &b->shader->tess_u_sr, AGX_SR_TESS_U),
            agx_cached_sr(b->shader, &b->shader->tess_v_sr, AGX_SR_TESS_V),
         };

         return agx_emit_collect_to(b, dst, 2, coords);
      }

      assert(stage == MESA_SHADER_TESS_EVAL);

      agx_index coords[] = {agx_tess_coord_x(b), agx_tess_coord_y(b)};
      return agx_emit_collect_to(b, dst, 2, coords);
   }

   case nir_intrinsic_load_preamble:
      return agx_emit_load_preamble(b, dst, instr);

   case nir_intrinsic_store_preamble:
      return agx_emit_store_preamble(b, instr);

   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
      return agx_emit_image_load(b, dst, instr);

   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
      return agx_emit_image_store(b, instr);

   case nir_intrinsic_image_store_block_agx:
   case nir_intrinsic_bindless_image_store_block_agx:
      return agx_emit_block_image_store(b, instr);

   case nir_intrinsic_load_workgroup_id:
      return agx_load_compute_dimension(b, dst, instr,
                                        AGX_SR_THREADGROUP_POSITION_IN_GRID_X);

   case nir_intrinsic_load_workgroup_size:
      return agx_load_compute_dimension(b, dst, instr,
                                        AGX_SR_THREADS_PER_THREADGROUP_X);

   case nir_intrinsic_load_global_invocation_id:
      return agx_load_compute_dimension(b, dst, instr,
                                        AGX_SR_THREAD_POSITION_IN_GRID_X);

   case nir_intrinsic_load_local_invocation_id:
      return agx_load_compute_dimension(
         b, dst, instr, AGX_SR_THREAD_POSITION_IN_THREADGROUP_X);

   case nir_intrinsic_load_local_invocation_index:
      return agx_get_sr_to(b, dst, AGX_SR_THREAD_INDEX_IN_THREADGROUP);

   case nir_intrinsic_load_layer_id:
      return agx_get_sr_to(b, dst,
                           b->shader->key->dev.gpu_generation >= 15
                              ? AGX_SR_LAYER_ID
                              : AGX_SR_THREADGROUP_POSITION_IN_GRID_Z);

   case nir_intrinsic_barrier: {
      assert(!b->shader->is_preamble && "invalid");

      bool needs_image_barriers = false;

      if (nir_intrinsic_memory_scope(instr) != SCOPE_NONE) {
         nir_variable_mode modes = nir_intrinsic_memory_modes(instr);

         if (modes & (nir_var_mem_global | nir_var_image)) {
            agx_memory_barrier(b);

            /* Pull out all the big hammers to make cross-workgroup memory
             * barriers work.
             */
            if (nir_intrinsic_memory_scope(instr) >= SCOPE_QUEUE_FAMILY) {
               agx_unknown_barrier_1(b);
               agx_memory_barrier_2(b);

               /* These are observed on G13D. At some point we should figure out
                * what the individual opcodes do.
                */
               agx_device_barrier_2(b);
               agx_unknown_barrier_2(b);
               agx_memory_barrier_3(b);
               agx_device_barrier_1(b);
            }
         }

         if (modes & nir_var_image) {
            agx_image_barrier_1(b);
            agx_image_barrier_2(b);
            needs_image_barriers = true;
         }
      }

      /* Nothing to do for subgroup barriers */
      if (nir_intrinsic_execution_scope(instr) >= SCOPE_WORKGROUP) {
         assert(mesa_shader_stage_is_compute(b->shader->nir->info.stage));

         agx_threadgroup_barrier(b);
      }

      /* AGX_G15_LAT=tg: a fence on shared memory alone emits nothing, but the
       * threadgroup loads, freed from their order and waited for at their
       * reader, must not cross it: the message-passing guard read before its
       * payload (dEQP-VK memory_model.message_passing's workgroup payloads) */
      nir_variable_mode tg_modes = nir_intrinsic_memory_modes(instr);
      if (b->shader->key->dev.gpu_generation >= 15 &&
          (agx_g15_latency() & AGX_G15_LAT_TG) &&
          nir_intrinsic_memory_scope(instr) > SCOPE_INVOCATION &&
          (tg_modes & nir_var_mem_shared) &&
          !(tg_modes & (nir_var_mem_global | nir_var_image)) &&
          nir_intrinsic_execution_scope(instr) < SCOPE_WORKGROUP)
         agx_tg_fence(b);

      if (needs_image_barriers) {
         agx_image_barrier_3(b);
         agx_image_barrier_4(b);
      }

      return NULL;
   }

   case nir_intrinsic_fence_pbe_to_tex_agx: {
      agx_image_barrier_1(b);
      agx_image_barrier_2(b);
      agx_image_barrier_3(b);
      agx_image_barrier_4(b);
      return NULL;
   }

   case nir_intrinsic_fence_mem_to_tex_agx: {
      /* Flush out the atomic to main memory... Found experimentally... */
      agx_memory_barrier(b);
      agx_memory_barrier_2(b);

      /* TODO: Which ones do we actually need? */
      agx_image_barrier_1(b);
      agx_image_barrier_2(b);
      agx_image_barrier_3(b);
      agx_image_barrier_4(b);

      /* Flush out the texture cache */
      agx_flush_memory_to_texture(b);
      return NULL;
   }

   case nir_intrinsic_fence_pbe_to_tex_pixel_agx: {
      agx_image_barrier_1(b);
      agx_image_barrier_2(b);
      agx_flush_memory_to_texture(b);
      agx_image_barrier_3(b);
      return NULL;
   }

   case nir_intrinsic_fence_helper_exit_agx: {
      assert(b->shader->key->is_helper);
      agx_memory_barrier(b);
      agx_unknown_barrier_1(b);
      agx_memory_barrier_2(b);
      agx_unknown_barrier_2(b);
      agx_memory_barrier_3(b);
      return NULL;
   }

   case nir_intrinsic_begin_invocation_interlock: {
      agx_wait_pixel_mask(b, 0xC);
      return NULL;
   }

   /* The program releases the fences it waited on at its end (agx_linker.c):
    * the critical section runs to there */
   case nir_intrinsic_end_invocation_interlock:
      return NULL;

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      return agx_dfdx_to(b, dst, agx_src_index(&instr->src[0]));

   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      return agx_dfdy_to(b, dst, agx_src_index(&instr->src[0]));

   case nir_intrinsic_load_subgroup_invocation:
      return agx_get_sr_to(b, dst, AGX_SR_THREAD_INDEX_IN_SUBGROUP);

   case nir_intrinsic_load_subgroup_id:
      return agx_get_sr_to(b, dst, AGX_SR_SUBGROUP_INDEX_IN_THREADGROUP);

   case nir_intrinsic_load_active_subgroup_invocation_agx:
      return agx_get_sr_coverage_to(b, dst,
                                    AGX_SR_ACTIVE_THREAD_INDEX_IN_SUBGROUP);

   case nir_intrinsic_load_active_subgroup_count_agx:
      return agx_get_sr_coverage_to(b, dst,
                                    AGX_SR_TOTAL_ACTIVE_THREADS_IN_SUBGROUP);

   case nir_intrinsic_reduce: {
      assert((instr->def.bit_size == 1 || instr->def.bit_size == 16 ||
              instr->def.bit_size == 32) &&
             "should've been lowered");

      unsigned cluster_size = nir_intrinsic_cluster_size(instr);
      assert(cluster_size == 0 || cluster_size == 4 || cluster_size >= 32);

      enum agx_simd_op op =
         translate_simd_op(nir_intrinsic_reduction_op(instr));

      agx_index src0 = agx_src_index(&instr->src[0]);

      if (cluster_size == 4)
         return agx_quad_reduce_to(b, dst, src0, op);
      else
         return agx_simd_reduce_to(b, dst, src0, op);
   }

   case nir_intrinsic_exclusive_scan: {
      assert((instr->def.bit_size == 1 || instr->def.bit_size == 16 ||
              instr->def.bit_size == 32) &&
             "should've been lowered");

      return agx_simd_prefix_to(
         b, dst, agx_src_index(&instr->src[0]),
         translate_simd_op(nir_intrinsic_reduction_op(instr)));
   }

   case nir_intrinsic_read_invocation: {
      /* TODO: Check if we're actually inside divergent control flow */
      agx_note_divergent_shuffle(b->shader);

      /* Lane ID guaranteed to be uniform */
      return agx_shuffle_to(b, dst, agx_src_index(&instr->src[0]),
                            agx_src_index(&instr->src[1]));
   }

   case nir_intrinsic_quad_broadcast: {
      /* TODO: Check if we're actually inside divergent control flow */
      agx_note_divergent_shuffle(b->shader);

      /* Lane ID guaranteed to be uniform */
      return agx_quad_shuffle_to(b, dst, agx_src_index(&instr->src[0]),
                                 agx_src_index(&instr->src[1]));
   }

   case nir_intrinsic_quad_swap_horizontal: {
      return agx_quad_shuffle_xor_to(b, dst, agx_src_index(&instr->src[0]),
                                     agx_immediate(1));
   }

   case nir_intrinsic_quad_swap_vertical: {
      return agx_quad_shuffle_xor_to(b, dst, agx_src_index(&instr->src[0]),
                                     agx_immediate(2));
   }

   case nir_intrinsic_quad_swap_diagonal: {
      return agx_quad_shuffle_xor_to(b, dst, agx_src_index(&instr->src[0]),
                                     agx_immediate(3));
   }

   case nir_intrinsic_shuffle_xor: {
      unsigned m = nir_src_as_uint(instr->src[1]);

      if (m < 4) {
         return agx_quad_shuffle_xor_to(b, dst, agx_src_index(&instr->src[0]),
                                        agx_immediate(m));
      }

      return agx_shuffle_xor_to(b, dst, agx_src_index(&instr->src[0]),
                                agx_immediate(m));
   }

   case nir_intrinsic_simd_shuffle_up_agx:
      return agx_shuffle_up_to(b, dst, agx_src_index(&instr->src[0]),
                               agx_immediate(nir_intrinsic_base(instr)));

   case nir_intrinsic_simd_shuffle_down_agx:
      return agx_shuffle_down_to(b, dst, agx_src_index(&instr->src[0]),
                                 agx_immediate(nir_intrinsic_base(instr)));

   case nir_intrinsic_ballot: {
      return agx_ballot_to(b, dst, agx_src_index(&instr->src[0]));
   }

   case nir_intrinsic_quad_ballot_agx: {
      return agx_quad_ballot_to(b, dst, agx_src_index(&instr->src[0]));
   }

   case nir_intrinsic_yield_agx:
      return agx_yield(b, agx_src_index(&instr->src[0]));

   case nir_intrinsic_allocate_uvb_agx:
      assert(b->shader->key->dev.gpu_generation >= 15);
      return agx_allocate_uvb(b, agx_src_index(&instr->src[0]),
                              agx_src_index(&instr->src[1]));

   case nir_intrinsic_store_uvb_agx:
      assert(b->shader->key->dev.gpu_generation >= 15);
      return agx_uvb_store(b, agx_src_index(&instr->src[0]),
                           nir_intrinsic_base(instr));

   case nir_intrinsic_load_mesh_primdata_lo_agx:
      return agx_get_sr_to(b, dst, AGX_SR_MESH_PRIMDATA_LO);

   case nir_intrinsic_load_mesh_primdata_hi_agx:
      return agx_get_sr_to(b, dst, AGX_SR_MESH_PRIMDATA_HI);

   case nir_intrinsic_store_mesh_child_count_agx:
      assert(b->shader->key->dev.gpu_generation >= 15);
      return agx_st_child_count(b, agx_src_index(&instr->src[0]));

   case nir_intrinsic_doorbell_agx: {
      return agx_doorbell(b, nir_src_as_uint(instr->src[0]));
   }

   case nir_intrinsic_stack_map_agx: {
      return agx_stack_map(b, agx_src_index(&instr->src[1]),
                           nir_src_as_uint(instr->src[0]));
   }

   case nir_intrinsic_stack_unmap_agx: {
      return agx_stack_unmap_to(b, dst, nir_src_as_uint(instr->src[0]));
   }

   case nir_intrinsic_load_scs_agx: {
      unsigned nr = instr->def.num_components;
      unsigned bits = instr->def.bit_size;

      assert((bits == 16 || bits == 32) && nr <= 4);
      agx_scs_load_to(b, dst, agx_src_index(&instr->src[0]), agx_zero(),
                      bits == 16 ? AGX_FORMAT_I16 : AGX_FORMAT_I32,
                      BITFIELD_MASK(nr), 0, nir_intrinsic_base(instr));
      agx_emit_cached_split(b, dst, nr);
      return NULL;
   }

   case nir_intrinsic_store_scs_agx: {
      unsigned bits = nir_src_bit_size(instr->src[0]);

      assert(bits == 16 || bits == 32);
      return agx_scs_store(b, agx_src_index(&instr->src[0]),
                           agx_src_index(&instr->src[1]), agx_zero(),
                           bits == 16 ? AGX_FORMAT_I16 : AGX_FORMAT_I32,
                           nir_intrinsic_write_mask(instr), 0,
                           nir_intrinsic_base(instr));
   }

   case nir_intrinsic_barrier_ray_agx:
      return agx_ray_barrier(b, nir_intrinsic_base(instr));

   case nir_intrinsic_release_scs_agx:
      return agx_scs_release(b, agx_src_index(&instr->src[0]), agx_zero(),
                             nir_intrinsic_flags(instr), 0,
                             nir_intrinsic_base(instr));

   case nir_intrinsic_intersect_ray_agx:
      /* any stage: the command its stage runs in carries the unit's state
       * (hk_queue.c), a compute command's or a render stage's
       */
      b->shader->out->uses_ray_unit = true;
      return agx_intersect_ray(
         b, agx_src_index(&instr->src[0]), agx_src_index(&instr->src[1]),
         agx_src_index(&instr->src[2]), agx_src_index(&instr->src[3]),
         agx_src_index(&instr->src[4]), agx_src_index(&instr->src[5]), 0);

   /* 4: Metal's kernels' (spec agx-g15c/ray-tracing.md, The instructions) */
   case nir_intrinsic_continue_ray_agx:
      return agx_continue_ray(b, agx_src_index(&instr->src[0]), 4);

   case nir_intrinsic_update_bvh_agx:
      return agx_update_bvh(b, agx_src_index(&instr->src[0]),
                            agx_src_index(&instr->src[1]));

   case nir_intrinsic_load_ray_slot_agx:
      return agx_get_sr_to(b, dst, AGX_SR_RAY_SLOT);

   case nir_intrinsic_load_ray_token_agx:
      return agx_get_sr_to(b, dst, AGX_SR_RAY_TOKEN);

   case nir_intrinsic_load_ray_pointer_agx:
      return agx_get_sr_to(b, dst, AGX_SR_RAY_POINTER);

   case nir_intrinsic_load_scratch:
      agx_emit_load_scratch(b, dst, instr);
      return NULL;

   case nir_intrinsic_store_scratch:
      agx_emit_store_scratch(b, instr);
      return NULL;

   case nir_intrinsic_load_core_id:
      return agx_get_sr_to(b, dst, AGX_SR_CORE_ID);

   case nir_intrinsic_load_helper_op_id_agx:
      assert(b->shader->key->is_helper);
      return agx_get_sr_barrier_to(b, dst, AGX_SR_HELPER_OP);

   case nir_intrinsic_load_helper_arg_lo_agx:
      assert(b->shader->key->is_helper);
      return agx_get_sr_barrier_to(b, dst, AGX_SR_HELPER_ARG_L);

   case nir_intrinsic_load_helper_arg_hi_agx:
      assert(b->shader->key->is_helper);
      return agx_get_sr_barrier_to(b, dst, AGX_SR_HELPER_ARG_H);

   case nir_intrinsic_load_exported_agx:
      return agx_load_exported_to(b, dst, nir_intrinsic_base(instr),
                                  instr->def.num_components);

   case nir_intrinsic_export_agx:
      return agx_emit_export(b, nir_intrinsic_base(instr), instr->src[0]);

   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_image_base_agx:
   case nir_intrinsic_bindless_sampler_agx:
      /* These must always be chased */
      return NULL;

   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
      UNREACHABLE("Sample shading should have been lowered");

   default:
      fprintf(stderr, "Unhandled intrinsic %s\n",
              nir_intrinsic_infos[instr->intrinsic].name);
      UNREACHABLE("Unhandled intrinsic");
   }
}

static agx_index
agx_alu_src_index(agx_builder *b, nir_alu_src src)
{
   /* Check well-formedness of the input NIR */
   ASSERTED unsigned bitsize = nir_src_bit_size(src.src);
   unsigned comps = nir_src_num_components(src.src);
   unsigned channel = src.swizzle[0];

   assert(bitsize == 1 || bitsize == 8 || bitsize == 16 || bitsize == 32 ||
          bitsize == 64);
   assert(channel < comps);

   return agx_extract_nir_src(b, src.src, channel);
}

/*
 * Emit an instruction translating (s0 * s1) + (s2 << s3). Assuming s3 is
 * constant, this is an imad instruction. If s1 == 1, then this is optimized to
 * an iadd instruction, which is faster.
 */
static agx_instr *
agx_emit_imadshl_agx(agx_builder *b, nir_alu_instr *alu, agx_index dst,
                     agx_index s0, agx_index s1, agx_index s2, agx_index s3)
{
   /* If the shift is not constant, use a variable shift. This should never
    * happen in practice but we don't want to constrain the NIR.
    */
   unsigned shift;
   if (!nir_src_is_const(alu->src[3].src)) {
      s2 = agx_bfi(b, agx_immediate(0), s2, s3, 0);
      shift = 0;
   } else {
      shift = nir_alu_src_as_uint(alu->src[3]);
   }

   assert(shift <= 4 && "domain restriction on the input NIR");

   /* Emit iadd if possible, else imad */
   if (nir_src_is_const(alu->src[1].src) &&
       nir_alu_src_as_uint(alu->src[1]) == 1) {

      return agx_iadd_to(b, dst, s0, s2, shift);
   } else if (shift && b->shader->key->dev.gpu_generation >= 15) {
      /* G15's imadd has no shift: shift the addend with an iadd first */
      agx_index t = agx_temp(b->shader, dst.size);
      agx_iadd_to(b, t, agx_immediate(0), s2, shift);
      return agx_imad_to(b, dst, s0, s1, t, 0);
   } else {
      return agx_imad_to(b, dst, s0, s1, s2, shift);
   }
}

static bool
is_conversion_to_8bit(nir_op op)
{
   switch (op) {
   case nir_op_i2i8:
   case nir_op_u2u8:
   case nir_op_f2i8:
   case nir_op_f2u8:
   case nir_op_b2i8:
      return true;
   default:
      return false;
   }
}

static agx_instr *
agx_fminmax_to(agx_builder *b, agx_index dst, agx_index s0, agx_index s1,
               nir_alu_instr *alu)
{
   /* The hardware gtn/ltn modes are unfortunately incorrect for signed zeros */
   assert(!nir_alu_instr_is_signed_zero_preserve(alu) &&
          "should've been lowered");

   assert((alu->def.bit_size == 16) ==
             (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
          "fp32 should be lowered");

   bool fmax = alu->op == nir_op_fmax || alu->op == nir_op_fmax_agx;
   enum agx_fcond fcond = fmax ? AGX_FCOND_GTN : AGX_FCOND_LTN;

   /* Calculate min/max with the appropriate hardware instruction. This will not
    * handle denorms, but we were already lowered for that.
    */
   return agx_fcmpsel_to(b, dst, s0, s1, s0, s1, fcond);
}

/*
 * AGX_G15_CF=selaffine: (x & (2^n - 1)) << s, with s constant and s + n at most
 * 32, is x's n low bits inserted at s: the insert's mask is the and's, one
 * instruction for two (a byte lookup's offset, (i & 3) << 3, from
 * agx_nir_affine_selects). The and stays where something else reads it.
 */
static bool
agx_ishl_of_low_bits(agx_builder *b, nir_alu_instr *shl, nir_alu_src **x,
                     unsigned *n, unsigned *s)
{
   if (b->shader->key->dev.gpu_generation < 15 ||
       !(agx_g15_cf() & AGX_G15_CF_SELAFFINE) || shl->def.bit_size != 32 ||
       !nir_src_is_const(shl->src[1].src))
      return false;

   nir_alu_instr *msk = nir_src_as_alu(shl->src[0].src);
   if (!msk || msk->op != nir_op_iand || msk->def.num_components != 1 ||
       msk->def.bit_size != 32)
      return false;

   *s = nir_alu_src_as_uint(shl->src[1]) & 31;
   for (unsigned i = 0; i < 2; i++) {
      if (!nir_src_is_const(msk->src[i].src) ||
          nir_src_is_const(msk->src[1 - i].src))
         continue;

      uint64_t m = nir_alu_src_as_uint(msk->src[i]) & 0xffffffffull;
      if (m == 0 || m == 0xffffffffull || (m & (m + 1)))
         return false;

      *n = util_bitcount64(m);
      *x = &msk->src[1 - i];
      return *n + *s <= 32;
   }

   return false;
}

/* The root that source i of an add takes the multiply of (agx_try_sqrt_add),
 * perhaps through a negate. alone: only where nothing else reads either. */
static nir_alu_instr *
sqrt_add_root(nir_alu_instr *add, unsigned i, bool alone, bool *neg)
{
   const unsigned fixed = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
   nir_alu_instr *root = nir_src_as_alu(add->src[i].src);

   if (add->op != nir_op_fadd || add->def.bit_size != 32 ||
       (add->fp_math_ctrl & fixed))
      return NULL;

   *neg = root && root->op == nir_op_fneg &&
          (!alone || list_is_singular(&root->def.uses));
   if (*neg)
      root = nir_src_as_alu(root->src[0].src);

   if (!root || root->op != nir_op_fsqrt || (root->fp_math_ctrl & fixed) ||
       (alone && !list_is_singular(&root->def.uses)))
      return NULL;

   return root;
}

/*
 * AGX_G15_CF=sqrtadd: sqrt(x) + c, the root read by the add alone. A root is x
 * times its reciprocal root (0 at 0), so the add takes that multiply. x lives
 * as long as the root then, one register more, which cost fragment shaders at
 * their last register a step of threads, so in compute shaders alone.
 */
static agx_instr *
agx_try_sqrt_add(agx_builder *b, nir_alu_instr *add, agx_index dst)
{
   if (b->shader->key->dev.gpu_generation < 15 ||
       !(agx_g15_cf() & AGX_G15_CF_SQRTADD) ||
       b->shader->key->places_vertices ||
       !mesa_shader_stage_is_compute(b->shader->stage))
      return NULL;

   for (unsigned i = 0; i < 2; i++) {
      bool neg;
      nir_alu_instr *root = sqrt_add_root(add, i, true, &neg);

      if (!root)
         continue;

      agx_index x = agx_alu_src_index(b, root->src[0]);
      agx_index c = agx_alu_src_index(b, add->src[1 - i]);
      agx_index r = agx_srsqrt(b, x);
      return agx_ffma_to(b, dst, neg ? agx_neg(r) : r, x, c);
   }

   return NULL;
}

/* A conversion to fewer bits reads it, perhaps through a saturate
 * (agx_optimizer_fmov_rev) */
static bool
read_at_fewer_bits(const nir_def *def)
{
   nir_foreach_use(src, def) {
      nir_instr *instr = nir_src_use_instr(src);
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_f2fmp:
         return true;
      case nir_op_fsat:
         if (read_at_fewer_bits(&alu->def))
            return true;
         break;
      default:
         break;
      }
   }

   return false;
}

/* An add that would take the root's multiply reads it, perhaps through a
 * negate (agx_try_sqrt_add) */
static bool
read_by_sqrt_add(const nir_def *def)
{
   nir_foreach_use(src, def) {
      nir_instr *instr = nir_src_use_instr(src);
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      bool neg;

      if (alu->op == nir_op_fneg && read_by_sqrt_add(&alu->def))
         return true;

      for (unsigned i = 0; alu->op == nir_op_fadd && i < 2; ++i) {
         if (alu->src[i].src.ssa == def && sqrt_add_root(alu, i, false, &neg))
            return true;
      }
   }

   return false;
}

/*
 * The folds that take a value into its reader or the reader into it only where
 * nothing else reads it, and that leave out a rounding: its reader's bits hang
 * on how many readers it has. A pass that runs behind the algebraic ones and
 * gives a value readers or takes some asks here, for each value as it finds it,
 * and leaves those of one reader with one and the others with more. A new fold
 * of that kind goes in here; FoldsWhenAlone.EveryFoldIsKnown finds one that is
 * not. A saturate at the same size folds as well, to the same bits.
 */
bool
agx_folds_when_alone(const nir_def *def)
{
   nir_instr *instr = nir_def_instr((nir_def *)def);

   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_ddy_fine:
         return read_at_fewer_bits(def);
      default:
         return false;
      }
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_op op = nir_instr_as_alu(instr)->op;
   return nir_alu_type_get_base_type(nir_op_infos[op].output_type) ==
             nir_type_float &&
          (read_at_fewer_bits(def) || read_by_sqrt_add(def));
}

static agx_instr *
agx_emit_alu(agx_builder *b, nir_alu_instr *instr)
{
   unsigned srcs = nir_op_infos[instr->op].num_inputs;
   unsigned sz = instr->def.bit_size;
   unsigned src_sz = srcs ? nir_src_bit_size(instr->src[0].src) : 0;
   ASSERTED unsigned comps = instr->def.num_components;

   assert(comps == 1 || nir_op_is_vec_or_mov(instr->op) ||
          instr->op == nir_op_unpack_unorm_4x8 ||
          instr->op == nir_op_unpack_snorm_2x16 ||
          instr->op == nir_op_unpack_unorm_2x16 ||
          instr->op == nir_op_unpack_unorm_10_10_10_2_agx ||
          instr->op == nir_op_unpack_11f11f10f_agx);
   assert(sz == 1 ||
          ((nir_op_is_vec_or_mov(instr->op) ||
            is_conversion_to_8bit(instr->op) || instr->op == nir_op_bcsel) &&
           sz == 8) ||
          sz == 16 || sz == 32 || sz == 64);

   agx_index dst = agx_def_index(&instr->def);
   agx_index s0 = srcs > 0 ? agx_alu_src_index(b, instr->src[0]) : agx_null();
   agx_index s1 = srcs > 1 ? agx_alu_src_index(b, instr->src[1]) : agx_null();
   agx_index s2 = srcs > 2 ? agx_alu_src_index(b, instr->src[2]) : agx_null();
   agx_index s3 = srcs > 3 ? agx_alu_src_index(b, instr->src[3]) : agx_null();

   agx_index i0 = agx_immediate(0);
   agx_index i1 = agx_immediate(1);

#define UNOP(nop, aop)                                                         \
   case nir_op_##nop:                                                          \
      return agx_##aop##_to(b, dst, s0);
#define BINOP(nop, aop)                                                        \
   case nir_op_##nop:                                                          \
      return agx_##aop##_to(b, dst, s0, s1);

   switch (instr->op) {
      UNOP(f2f16, fmov);
      UNOP(f2f16_rtne, fmov);
      UNOP(f2f32, fmov);
      UNOP(fround_even, roundeven);
      UNOP(ftrunc, trunc);
      UNOP(ffloor, floor);
      UNOP(fceil, ceil);
      UNOP(frcp, rcp);
      UNOP(frsq, rsqrt);
      UNOP(flog2, log2);
      UNOP(fexp2, exp2);

      UNOP(mov, mov);
      UNOP(u2u32, mov);
      UNOP(bitfield_reverse, bitrev);
      UNOP(bit_count, popcount);
      UNOP(ufind_msb, ffs);
      BINOP(iand, and);
      BINOP(ior, or);
      BINOP(ixor, xor);

   case nir_op_interleave:
      b->shader->out->interleaves = MIN2(b->shader->out->interleaves + 1, 255);
      return agx_intl_to(b, dst, s0, s1);

   case nir_op_fadd: {
      agx_instr *I = agx_try_sqrt_add(b, instr, dst);
      if (I)
         return I;

      if (instr->def.bit_size == 16)
         return agx_hadd_to(b, dst, s0, s1);
      else
         return agx_fadd_to(b, dst, s0, s1);
   }

   case nir_op_fmul:
      if (instr->def.bit_size == 16)
         return agx_hmul_to(b, dst, s0, s1);
      else
         return agx_fmul_to(b, dst, s0, s1);

   case nir_op_ffma:
      if (instr->def.bit_size == 16)
         return agx_hfma_to(b, dst, s0, s1, s2);
      else
         return agx_ffma_to(b, dst, s0, s1, s2);

   case nir_op_fsat: {
      agx_instr *I = agx_fadd_to(b, dst, s0, agx_negzero());
      if (instr->def.bit_size == 16)
         I->op = AGX_OPCODE_HADD;

      I->saturate = true;
      return I;
   }

   case nir_op_feq:
      return agx_fcmp_to(b, dst, s0, s1, AGX_FCOND_EQ, false);
   case nir_op_flt:
      return agx_fcmp_to(b, dst, s0, s1, AGX_FCOND_LT, false);
   case nir_op_fge:
      return agx_fcmp_to(b, dst, s0, s1, AGX_FCOND_GE, false);
   case nir_op_fneu:
      return agx_fcmp_to(b, dst, s0, s1, AGX_FCOND_EQ, true);

   case nir_op_ieq:
      return agx_icmp_to(b, dst, s0, s1, AGX_ICOND_UEQ, false);
   case nir_op_ine:
      return agx_icmp_to(b, dst, s0, s1, AGX_ICOND_UEQ, true);
   case nir_op_ilt:
      return agx_icmp_to(b, dst, s0, s1, AGX_ICOND_SLT, false);
   case nir_op_ige:
      return agx_icmp_to(b, dst, s0, s1, AGX_ICOND_SLT, true);
   case nir_op_ult:
      return agx_icmp_to(b, dst, s0, s1, AGX_ICOND_ULT, false);
   case nir_op_uge:
      return agx_icmp_to(b, dst, s0, s1, AGX_ICOND_ULT, true);

   case nir_op_inot:
      if (sz == 1)
         return agx_xor_to(b, dst, s0, i1);
      else
         return agx_not_to(b, dst, s0);

   case nir_op_b2b1:
      return agx_icmp_to(b, dst, s0, i0, AGX_ICOND_UEQ, true);

   case nir_op_fsqrt:
      return agx_fmul_to(b, dst, s0, agx_srsqrt(b, s0));
   case nir_op_fabs:
      return agx_fmov_to(b, dst, agx_abs(s0));
   case nir_op_fneg:
      return agx_fmov_to(b, dst, agx_neg(s0));

   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      return agx_fminmax_to(b, dst, s0, s1, instr);

   case nir_op_imin:
      return agx_icmpsel_to(b, dst, s0, s1, s0, s1, AGX_ICOND_SLT);
   case nir_op_imax:
      return agx_icmpsel_to(b, dst, s0, s1, s0, s1, AGX_ICOND_SGT);
   case nir_op_umin:
      return agx_icmpsel_to(b, dst, s0, s1, s0, s1, AGX_ICOND_ULT);
   case nir_op_umax:
      return agx_icmpsel_to(b, dst, s0, s1, s0, s1, AGX_ICOND_UGT);
   case nir_op_bounds_agx:
      /* end offset > bound ? 0 : data */
      return agx_icmpsel_to(b, dst, s1, s2, agx_zero(), s0, AGX_ICOND_UGT);

   case nir_op_iadd:
      return agx_iadd_to(b, dst, s0, s1, 0);
   case nir_op_imadshl_agx:
      return agx_emit_imadshl_agx(b, instr, dst, s0, s1, s2, s3);
   case nir_op_imsubshl_agx:
      return agx_emit_imadshl_agx(b, instr, dst, s0, s1, agx_neg(s2), s3);
   case nir_op_isub:
      return agx_iadd_to(b, dst, s0, agx_neg(s1), 0);
   case nir_op_ineg:
      return agx_iadd_to(b, dst, i0, agx_neg(s0), 0);
   case nir_op_imul:
      return agx_imad_to(b, dst, s0, s1, i0, 0);
   case nir_op_umul_2x32_64:
      return agx_imad_to(b, dst, agx_abs(s0), agx_abs(s1), i0, 0);
   case nir_op_imul_2x32_64:
      return agx_imad_to(b, dst, s0, s1, i0, 0);
   case nir_op_umul_high:
      return agx_mul_high_to(b, dst, s0, s1, false);
   case nir_op_imul_high:
      return agx_mul_high_to(b, dst, s0, s1, true);

   case nir_op_ishl: {
      unsigned n, s;
      nir_alu_src *x;
      if (agx_ishl_of_low_bits(b, instr, &x, &n, &s))
         return agx_bfi_to(b, dst, i0, agx_alu_src_index(b, *x),
                           agx_immediate(s), n);

      return agx_bfi_to(b, dst, i0, s0, s1, 0);
   }
   case nir_op_ushr:
      return agx_ushr_to(b, dst, s0, s1);
   case nir_op_ishr:
      return agx_asr_to(b, dst, s0, s1);

   case nir_op_extr_agx:
      return agx_extr_to(b, dst, s0, s1, s2,
                         nir_alu_src_as_uint(instr->src[3]));

   case nir_op_ubitfield_extract: {
      unsigned m = nir_alu_src_as_uint(instr->src[2]);
      assert(m != 0 && "should've been optimized");

      /* Disable masking if the whole thing is used */
      if (m >= 32)
         m = 0;

      return agx_bfeil_to(b, dst, i0, s0, s1, m);
   }

   case nir_op_bcsel:
      return agx_icmpsel_to(b, dst, s0, i0, s2, s1, AGX_ICOND_UEQ);

   case nir_op_i2i32: {
      if (src_sz == 8) {
         /* Sign extend in software, NIR likes 8-bit conversions */
         agx_index ishl16 = agx_bfi(b, i0, s0, agx_immediate(8), 0);
         return agx_asr_to(b, dst, ishl16, agx_immediate(8));
      } else {
         assert(s0.size == AGX_SIZE_16 && "other conversions lowered");
         return agx_signext_to(b, dst, s0);
      }
   }

   case nir_op_i2i16: {
      if (src_sz == 8) {
         /* Sign extend in software, NIR likes 8-bit conversions */
         agx_index ishl16 = agx_bfi(b, i0, s0, agx_immediate(8), 0);
         return agx_asr_to(b, dst, ishl16, agx_immediate(8));
      } else {
         assert(s0.size == AGX_SIZE_32 && "other conversions lowered");
         return agx_subdivide_to(b, dst, s0, 0);
      }
   }

   case nir_op_u2u16: {
      if (s0.size == AGX_SIZE_32)
         return agx_subdivide_to(b, dst, s0, 0);
      else
         return agx_mov_to(b, dst, s0);
   }

   /* It will be put into a 16-bit register, but zero out the garbage. We could
    * optimize this in the future but it ensures correctness for u2u16(u2u8(x))
    * sequences.
    */
   case nir_op_u2u8:
   case nir_op_i2i8:
      return agx_and_to(b, dst, s0, agx_immediate(0xFF));

   case nir_op_iadd_sat: {
      agx_instr *I = agx_iadd_to(b, dst, s0, s1, 0);
      I->saturate = true;
      return I;
   }

   case nir_op_isub_sat: {
      agx_instr *I = agx_iadd_to(b, dst, s0, agx_neg(s1), 0);
      I->saturate = true;
      return I;
   }

   case nir_op_uadd_sat: {
      agx_instr *I = agx_iadd_to(b, dst, agx_abs(s0), agx_abs(s1), 0);
      I->saturate = true;
      return I;
   }

   case nir_op_usub_sat: {
      agx_instr *I = agx_iadd_to(b, dst, agx_abs(s0), agx_neg(agx_abs(s1)), 0);
      I->saturate = true;
      return I;
   }

   case nir_op_fsin_agx: {
      agx_index fixup;

      /* G15 has sin_pt_2 (its sinc) but no sin_pt_1: fold the quadrant q in
       * [0, 4) into [-1, 1] as sin_pt_1 does: q, 2 - q or q - 4 */
      if (b->shader->key->dev.gpu_generation >= 15) {
         agx_index hi =
            agx_fcmpsel(b, s0, agx_immediate_f(3.0),
                        agx_fadd(b, agx_neg(s0), agx_immediate_f(2.0)),
                        agx_fadd(b, s0, agx_immediate_f(-4.0)), AGX_FCOND_LT);
         fixup = agx_fcmpsel(b, s0, agx_immediate_f(1.0), s0, hi, AGX_FCOND_LT);
      } else {
         fixup = agx_sin_pt_1(b, s0);
      }

      agx_index sinc = agx_sin_pt_2(b, fixup);
      return agx_fmul_to(b, dst, sinc, fixup);
   }

   case nir_op_f2i16:
      return agx_convert_to(b, dst, agx_immediate(AGX_CONVERT_F_TO_S16), s0,
                            AGX_ROUND_RTZ);

   case nir_op_f2i32:
      return agx_convert_to(b, dst, agx_immediate(AGX_CONVERT_F_TO_S32), s0,
                            AGX_ROUND_RTZ);

   case nir_op_f2u16:
      return agx_convert_to(b, dst, agx_immediate(AGX_CONVERT_F_TO_U16), s0,
                            AGX_ROUND_RTZ);

   case nir_op_f2u32:
      return agx_convert_to(b, dst, agx_immediate(AGX_CONVERT_F_TO_U32), s0,
                            AGX_ROUND_RTZ);

   case nir_op_u2f16:
   case nir_op_u2f32: {
      if (src_sz == 64)
         UNREACHABLE("64-bit conversions unimplemented");

      enum agx_convert mode = (src_sz == 32)   ? AGX_CONVERT_U32_TO_F
                              : (src_sz == 16) ? AGX_CONVERT_U16_TO_F
                                               : AGX_CONVERT_U8_TO_F;

      return agx_convert_to(b, dst, agx_immediate(mode), s0, AGX_ROUND_RTE);
   }

   case nir_op_i2f16:
   case nir_op_i2f32: {
      if (src_sz == 64)
         UNREACHABLE("64-bit conversions unimplemented");

      enum agx_convert mode = (src_sz == 32)   ? AGX_CONVERT_S32_TO_F
                              : (src_sz == 16) ? AGX_CONVERT_S16_TO_F
                                               : AGX_CONVERT_S8_TO_F;

      return agx_convert_to(b, dst, agx_immediate(mode), s0, AGX_ROUND_RTE);
   }

   case nir_op_pack_32_2x16_split:
   case nir_op_pack_64_2x32_split: {
      agx_index idx[] = {s0, s1};
      return agx_emit_collect_to(b, dst, 2, idx);
   }

   case nir_op_unpack_unorm_4x8: {
      /* G15 (AGX_G15_UNPACK; else lower_unpack_unorm_4x8): the hardware's
       * unpack, two channels from each 16-bit half to a 32-bit pair, as
       * Apple's normflt */
      assert(b->shader->key->dev.gpu_generation >= 15 &&
             (agx_g15_unpack() & AGX_G15_UNPACK_F32));
      agx_index halves[2], c[4];

      for (unsigned i = 0; i < 2; i++)
         halves[i] = agx_temp(b->shader, AGX_SIZE_16);

      agx_instr *split = agx_split(b, 2, s0);
      split->dest[0] = halves[0];
      split->dest[1] = halves[1];

      for (unsigned i = 0; i < 2; i++) {
         agx_index pair = agx_temp(b->shader, AGX_SIZE_64);
         agx_unpack_unorm_to(b, pair, halves[i], AGX_PACK_MODE_RG8UNORM);

         for (unsigned j = 0; j < 2; j++)
            c[2 * i + j] = agx_temp(b->shader, AGX_SIZE_32);

         agx_instr *ps = agx_split(b, 2, pair);
         ps->dest[0] = c[2 * i];
         ps->dest[1] = c[2 * i + 1];
      }

      return agx_emit_collect_to(b, dst, 4, c);
   }

   case nir_op_unpack_unorm_10_10_10_2_agx:
   case nir_op_unpack_11f11f10f_agx: {
      /* G15 (AGX_G15_UNPACK=pkf): one unpack_float to the vector, its
       * channels split as a load's */
      assert(b->shader->key->dev.gpu_generation >= 15);
      agx_unpack_float_to(b, dst, s0,
                          instr->op == nir_op_unpack_unorm_10_10_10_2_agx
                             ? AGX_UNPACK_FLOAT_MODE_RGB10A2_UNORM_TO_FLOAT
                             : AGX_UNPACK_FLOAT_MODE_RG11B10F_TO_FLOAT);
      agx_emit_cached_split(b, dst, comps);
      return NULL;
   }

   case nir_op_pack_unorm_10_10_10_2_agx:
   case nir_op_pack_11f11f10f_agx: {
      /* G15 (AGX_G15_UNPACK=pkf): one pack_float of the channels. An 11:11:10
       * word's fourth source, which the mode ignores, is Apple's immediate 1/64
       * (fimm 1): a zero there decodes as the operand's first case. */
      assert(b->shader->key->dev.gpu_generation >= 15);
      bool rgb10a2 = instr->op == nir_op_pack_unorm_10_10_10_2_agx;
      agx_index c[4];

      /* (the op reads four or three channels through the swizzle, from a
       * source that may have fewer: vec2(0, b).xxy) */
      assert(nir_ssa_alu_instr_src_components(instr, 0) == (rgb10a2 ? 4 : 3));
      for (unsigned i = 0; i < 4; i++) {
         c[i] = (i == 3 && !rgb10a2)
                   ? agx_immediate_f(0.015625)
                   : agx_extract_nir_src(b, instr->src[0].src,
                                         instr->src[0].swizzle[i]);
      }

      return agx_pack_float_to(b, dst, c[0], c[1], c[2], c[3],
                               rgb10a2 ? AGX_PACK_FLOAT_MODE_RGB10A2_UNORM
                                       : AGX_PACK_FLOAT_MODE_RG11B10F);
   }

   case nir_op_unpack_snorm_2x16:
   case nir_op_unpack_unorm_2x16: {
      /* G15 (AGX_G15_UNPACK=vtx; else lower_unpack_2x16): the hardware's
       * unpack of a 32-bit source's halves to a 32-bit pair, as Apple's
       * vertex code (unpack rg16snorm, $r14_r15, ^r12l_r12h) */
      assert(b->shader->key->dev.gpu_generation >= 15 &&
             (agx_g15_unpack() & AGX_G15_UNPACK_VTX));
      agx_index pair = agx_temp(b->shader, AGX_SIZE_64);
      agx_unpack_unorm_to(b, pair, s0,
                          instr->op == nir_op_unpack_snorm_2x16
                             ? AGX_PACK_MODE_RG16SNORM
                             : AGX_PACK_MODE_RG16UNORM);

      agx_index c[2] = {agx_temp(b->shader, AGX_SIZE_32),
                        agx_temp(b->shader, AGX_SIZE_32)};
      agx_instr *ps = agx_split(b, 2, pair);
      ps->dest[0] = c[0];
      ps->dest[1] = c[1];
      return agx_emit_collect_to(b, dst, 2, c);
   }

   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_32_2x16_split_x:
      return agx_subdivide_to(b, dst, s0, 0);

   case nir_op_unpack_64_2x32_split_y:
   case nir_op_unpack_32_2x16_split_y:
      return agx_subdivide_to(b, dst, s0, 1);

   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4: {
      agx_index idx[] = {s0, s1, s2, s3};
      return agx_emit_collect_to(b, dst, srcs, idx);
   }

   case nir_op_vec8:
   case nir_op_vec16:
      UNREACHABLE("should've been lowered");

   default:
      fprintf(stderr, "Unhandled ALU op %s\n", nir_op_infos[instr->op].name);
      UNREACHABLE("Unhandled ALU instruction");
   }
}

static enum agx_lod_mode
agx_lod_mode_for_nir(nir_texop op, bool biased, bool min_lod, bool lod_is_zero)
{
   switch (op) {
   case nir_texop_tex:
   case nir_texop_tg4:
      /* We could support this for tex, but it's never actually seen because tex
       * is always turned into txb to implement sampler LOD bias in Vulkan.
       */
      assert(!min_lod && "unimplemented");

      return AGX_LOD_MODE_AUTO_LOD;
   case nir_texop_txb:
      return min_lod ? AGX_LOD_MODE_AUTO_LOD_BIAS_MIN
                     : AGX_LOD_MODE_AUTO_LOD_BIAS;
   case nir_texop_lod:
      assert(!min_lod);
      return biased ? AGX_LOD_MODE_AUTO_LOD_BIAS : AGX_LOD_MODE_AUTO_LOD;
   case nir_texop_txd:
      return min_lod ? AGX_LOD_MODE_LOD_GRAD_MIN : AGX_LOD_MODE_LOD_GRAD;
   case nir_texop_txl:
   case nir_texop_txf:
      assert(!min_lod);
      return lod_is_zero ? AGX_LOD_MODE_AUTO_LOD : AGX_LOD_MODE_LOD_MIN;
   case nir_texop_txf_ms:
      assert(!min_lod);
      assert(lod_is_zero && "no mipmapping");
      return AGX_LOD_MODE_AUTO_LOD;
   default:
      UNREACHABLE("Unhandled texture op");
   }
}

static enum agx_gather
agx_gather_for_nir(nir_tex_instr *tex)
{
   if (tex->op == nir_texop_tg4) {
      enum agx_gather components[] = {
         AGX_GATHER_R,
         AGX_GATHER_G,
         AGX_GATHER_B,
         AGX_GATHER_A,
      };

      assert(tex->component < ARRAY_SIZE(components));
      return components[tex->component];
   } else {
      return AGX_GATHER_NONE;
   }
}

static void
agx_emit_tex(agx_builder *b, nir_tex_instr *instr)
{
   agx_index coords = agx_null(), bindless = agx_immediate(0),
             texture = agx_immediate(instr->texture_index),
             sampler = agx_immediate(instr->sampler_index),
             lod = agx_immediate(0), compare = agx_null(),
             packed_offset = agx_null(), sampler_base = agx_null();
   bool g15 = b->shader->key->dev.gpu_generation >= 15;

   /* Default to the txf sampler at ss0 */
   if (!nir_tex_instr_need_sampler(instr)) {
      sampler = agx_immediate(0);
   }

   bool lod_is_zero = true;

   for (unsigned i = 0; i < instr->num_srcs; ++i) {
      agx_index index = agx_src_index(&instr->src[i].src);

      switch (instr->src[i].src_type) {
      case nir_tex_src_backend1:
         coords = index;
         break;

      case nir_tex_src_backend2:
         packed_offset = index;
         break;

      case nir_tex_src_lod:
      case nir_tex_src_bias:
         lod = index;
         lod_is_zero = nir_src_is_const(instr->src[i].src) &&
                       nir_src_as_uint(instr->src[i].src) == 0;
         break;

      case nir_tex_src_lod_bias_min_agx:
         assert(index.size == AGX_SIZE_32);
         lod = index;
         break;

      case nir_tex_src_comparator:
         assert(index.size == AGX_SIZE_32);
         compare = index;
         break;

      case nir_tex_src_texture_offset:
         texture = index;
         break;
      case nir_tex_src_sampler_handle:
         b->shader->out->uses_sampler_heap = true;
         nir_intrinsic_instr *intr = nir_src_as_intrinsic(instr->src[i].src);
         if (intr &&
             (intr->intrinsic == nir_intrinsic_bindless_sampler_agx ||
              intr->intrinsic == nir_intrinsic_bindless_image_base_agx)) {
            /* Heap offset; on G15 the index into the sampler table (its base
             * in registers for a wide index) */
            if (g15)
               sampler = agx_translate_sampler_g15(b, &instr->src[i].src,
                                                   &sampler_base);
            else
               sampler = agx_src_index(&intr->src[1]);
         } else {
            sampler = index;
         }
         break;

      case nir_tex_src_texture_handle:
         texture =
            agx_translate_bindless_handle(b, &instr->src[i].src, &bindless);
         break;

      case nir_tex_src_min_lod:
         assert(instr->op == nir_texop_txd && "other cases lowered");
         break;

      case nir_tex_src_ddx: {
         int y_idx = nir_tex_instr_src_index(instr, nir_tex_src_ddy);
         assert(y_idx >= 0 && "we only handle gradients");

         int min_idx = nir_tex_instr_src_index(instr, nir_tex_src_min_lod);
         bool has_min = min_idx >= 0;
         agx_index min;

         unsigned n = nir_tex_instr_src_size(instr, y_idx);
         assert((n == 2 || n == 3) && "other sizes not supported");

         agx_index index2 = agx_src_index(&instr->src[y_idx].src);

         if (has_min) {
            min = agx_src_index(&instr->src[min_idx].src);

            /* Undef extend to 32-bit since our IR is iffy */
            min = agx_pad_to_32(b, min);
         }

         /* We explicitly don't cache about the split cache for this */
         unsigned chans = (2 * n) + (has_min ? 1 : 0);
         lod = agx_vec_temp(b->shader, AGX_SIZE_32, chans);
         agx_instr *I = agx_collect_to(b, lod, chans);

         for (unsigned i = 0; i < n; ++i) {
            I->src[(2 * i) + 0] = agx_emit_extract(b, index, i);
            I->src[(2 * i) + 1] = agx_emit_extract(b, index2, i);
         }

         if (has_min)
            I->src[2 * n] = min;

         break;
      }

      case nir_tex_src_ddy:
         /* handled above */
         break;

      default:
         UNREACHABLE("Unexpected texture source");
      }
   }

   bool has_min_lod =
      nir_tex_instr_src_index(instr, nir_tex_src_lod_bias_min_agx) >= 0 ||
      nir_tex_instr_src_index(instr, nir_tex_src_min_lod) >= 0;

   bool has_bias = (has_min_lod && instr->op != nir_texop_txd) ||
                   (nir_tex_instr_src_index(instr, nir_tex_src_bias) >= 0);

   enum agx_lod_mode lod_mode =
      agx_lod_mode_for_nir(instr->op, has_bias, has_min_lod, lod_is_zero);

   if (lod_mode == AGX_LOD_MODE_AUTO_LOD) {
      /* Ignored logically but asserted 0 */
      lod = agx_immediate(0);

      /* G15 computes an automatic LOD from derivatives in fragment shaders
       * only; level 0 is an explicit level (Apple's compute shaders) */
      if (g15 && (b->shader->stage != MESA_SHADER_FRAGMENT ||
                  instr->op == nir_texop_txl || instr->op == nir_texop_txf ||
                  instr->op == nir_texop_txf_ms))
         lod_mode = AGX_LOD_MODE_LOD_MIN;
   }

   agx_index dst = agx_def_index(&instr->def);

   /* Pack shadow reference value (compare) and packed offset together */
   agx_index compare_offset = agx_null();

   if (!agx_is_null(compare) && !agx_is_null(packed_offset))
      compare_offset = agx_vec2(b, compare, packed_offset);
   else if (!agx_is_null(packed_offset))
      compare_offset = packed_offset;
   else if (!agx_is_null(compare))
      compare_offset = compare;

   /* G15: Apple's fragment shaders wait on fence 0x200 before they sample
    * (the ftex capture). Sampled before it, the texture instructions of
    * neighbouring primitives read each other's coordinates (boot #313).
    */
   if (g15 && b->shader->stage == MESA_SHADER_FRAGMENT)
      agx_wait_pixel_mask(b, 0x200);

   /* A gather's or a compare's 16-bit result is not tried on G15: those
    * sample at 32 bits and narrow (agx_expand_tex_to) */
   bool narrow = g15 && dst.size == AGX_SIZE_16 &&
                 (instr->op == nir_texop_tg4 || !agx_is_null(compare));
   bool masked = (instr->op != nir_texop_tg4) && !instr->is_sparse;
   agx_index tmp = agx_vec_temp(
      b->shader, narrow ? AGX_SIZE_32 : dst.size,
      agx_tex_channels(b, &instr->def, masked && instr->op != nir_texop_lod,
                       instr->is_sparse));
   agx_instr *I = agx_texture_sample_to(
      b, tmp, coords, lod, bindless, texture, sampler, compare_offset,
      sampler_base, agx_tex_dim(instr->sampler_dim, instr->is_array), lod_mode,
      0, !agx_is_null(packed_offset), !agx_is_null(compare),
      instr->op == nir_texop_lod, agx_gather_for_nir(instr), instr->is_sparse);

   /* G15: a q5.6 bias names its uniform, which F28 takes */
   if (instr->backend_flags & AGX_TEXTURE_FLAG_BIAS_Q56) {
      bool level = instr->op == nir_texop_txl;
      int bi = nir_tex_instr_src_index(
         instr, level ? nir_tex_src_lod : nir_tex_src_bias);
      nir_intrinsic_instr *load = nir_src_as_intrinsic(instr->src[bi].src);
      assert(g15 && load && load->intrinsic == nir_intrinsic_load_preamble &&
             lod_mode == (level ? AGX_LOD_MODE_LOD_MIN
                                : AGX_LOD_MODE_AUTO_LOD_BIAS));
      I->src[1] = agx_uniform(nir_intrinsic_base(load), AGX_SIZE_16);
      I->g15_bias_q56 = true;
   }

   I->g15_layer0 = instr->backend_flags & AGX_TEXTURE_FLAG_LAYER_IMM;

   /* G15: a bias and a minimum with a layer 0 by construction, the layer as
    * F28's immediate (AGX_G15_MINLOD's imm, g15_minlod_hw) */
   if (g15 && lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN &&
       (instr->backend_flags & AGX_TEXTURE_FLAG_LAYER_ZERO) &&
       (agx_g15_minlod() & AGX_G15_MINLOD_ARR_IMM))
      I->g15_layer_imm = true;

   if (instr->op == nir_texop_txf || instr->op == nir_texop_txf_ms) {
      I->op = AGX_OPCODE_TEXTURE_LOAD;
      b->shader->out->uses_txf = true;
      b->shader->out->sampler_state_count =
         MAX2(b->shader->out->sampler_state_count, 1);
   }

   /* Destination masking doesn't seem to work properly for gathers (because
    * it's mostly pointless), but it does show up in the lowering of
    * textureGatherOffsets. Don't try to mask the destination for gathers.
    *
    * TODO: Check if it works with sparse.
    */
   I->mask = agx_expand_tex_to(b, &instr->def, tmp, masked);
}

static void
agx_emit_jump(agx_builder *b, nir_jump_instr *instr)
{
   if (instr->type == nir_jump_halt) {
      agx_stop(b);
   } else {
      assert(instr->type == nir_jump_break);
      agx_block_add_successor(b->shader->current_block, b->shader->break_block);
      agx_break(b, b->shader->loop_nesting + 1, b->shader->break_block);
   }

   b->shader->current_block->unconditional_jumps = true;
}

static void
agx_emit_phi(agx_builder *b, nir_phi_instr *instr)
{
   agx_instr *I =
      agx_phi_to(b, agx_def_index(&instr->def), exec_list_length(&instr->srcs));

   /* Deferred */
   I->phi = instr;
}

/* Look up the AGX block corresponding to a given NIR block. Used when
 * translating phi nodes after emitting all blocks.
 */
static agx_block *
agx_from_nir_block(agx_context *ctx, nir_block *block)
{
   return ctx->indexed_nir_blocks[block->index];
}

static bool
agx_marks_unread_phis(const struct agx_shader_key *key)
{
   return key->dev.gpu_generation >= 15 && (agx_g15_cf() & AGX_G15_CF_NOCOPY);
}

static void
agx_emit_phi_deferred(agx_context *ctx, agx_block *block, agx_instr *I)
{
   nir_phi_instr *phi = I->phi;
   I->phi = NULL;

   /* Guaranteed by lower_phis_to_scalar */
   assert(phi->def.num_components == 1);

   nir_foreach_phi_src(src, phi) {
      agx_block *pred = agx_from_nir_block(ctx, src->pred);
      unsigned i = agx_predecessor_index(block, pred);
      assert(i < I->nr_srcs);

      /* Nothing reads the phi past this edge (agx_nir_mark_unread_phis; where
       * that did not run, the flags are another pass's) */
      if (agx_marks_unread_phis(ctx->key) && nir_src_is_undef(src->src) &&
          nir_def_instr(src->src.ssa)->pass_flags == AGX_NIR_UNREAD)
         I->src[i] = agx_undef(I->dest[0].size);
      else
         I->src[i] = agx_src_index(&src->src);
   }
}

static void
agx_emit_phis_deferred(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      agx_foreach_phi_in_block(block, I)
         agx_emit_phi_deferred(ctx, block, I);
   }
}

static void
agx_emit_undef(agx_builder *b, nir_undef_instr *instr)
{
   /* For now, just lower undefs to zero. This doesn't matter too much, since
    * the lowering happens in NIR and this just allows for late lowering passes
    * to result in undefs.
    */
   if (instr->def.num_components > 1) {
      assert(instr->def.num_components <= 4);
      agx_index zero = agx_mov_imm(b, instr->def.bit_size, 0);

      agx_emit_collect_to(b, agx_def_index(&instr->def),
                          instr->def.num_components,
                          (agx_index[4]){zero, zero, zero, zero});
   } else {
      agx_mov_imm_to(b, agx_def_index(&instr->def), 0);
   }
}

static void
agx_emit_instr(agx_builder *b, struct nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      agx_emit_load_const(b, nir_instr_as_load_const(instr));
      break;

   case nir_instr_type_intrinsic:
      agx_emit_intrinsic(b, nir_instr_as_intrinsic(instr));
      break;

   case nir_instr_type_alu:
      agx_emit_alu(b, nir_instr_as_alu(instr));
      break;

   case nir_instr_type_tex:
      agx_emit_tex(b, nir_instr_as_tex(instr));
      break;

   case nir_instr_type_jump:
      agx_emit_jump(b, nir_instr_as_jump(instr));
      break;

   case nir_instr_type_phi:
      agx_emit_phi(b, nir_instr_as_phi(instr));
      break;

   case nir_instr_type_undef:
      agx_emit_undef(b, nir_instr_as_undef(instr));
      break;

   default:
      UNREACHABLE("should've been lowered");
   }
}

static agx_block *
agx_create_block(agx_context *ctx)
{
   agx_block *blk = rzalloc(ctx, agx_block);

   /* This is conservative, TODO: divergence analysis */
   blk->divergent = ctx->total_nesting > 0;
   blk->cold = ctx->in_cold;

   util_dynarray_init(&blk->predecessors, blk);

   return blk;
}

static agx_block *
emit_block(agx_context *ctx, nir_block *block)
{
   if (ctx->after_block) {
      ctx->current_block = ctx->after_block;
      ctx->after_block = NULL;
   } else {
      ctx->current_block = agx_create_block(ctx);
   }

   agx_block *blk = ctx->current_block;
   list_addtail(&blk->link, &ctx->blocks);
   list_inithead(&blk->instructions);

   ctx->indexed_nir_blocks[block->index] = blk;

   agx_builder _b = agx_init_builder(ctx, agx_after_block(blk));

   nir_foreach_instr(instr, block) {
      agx_emit_instr(&_b, instr);
   }

   return blk;
}

static agx_block *emit_cf_list(agx_context *ctx, struct exec_list *list);

/* The blocks of one side of an if; those of a test of records that fails are
 * cold */
static agx_block *
emit_side(agx_context *ctx, struct exec_list *list)
{
   bool in_cold = ctx->in_cold;
   if (ctx->out->record_loops)
      ctx->in_cold |= agx_nir_is_cold(
         exec_node_data(nir_cf_node, exec_list_get_head(list), node));

   agx_block *start = emit_cf_list(ctx, list);
   ctx->in_cold = in_cold;
   return start;
}

static void
emit_if(agx_context *ctx, nir_if *nif)
{
   agx_block *first_block = ctx->current_block;
   agx_builder _b = agx_init_builder(ctx, agx_after_block(first_block));
   agx_index cond = agx_src_index(&nif->condition);

   agx_instr *if_ = agx_if_icmp(&_b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true,
                                NULL /* filled in later */);
   ctx->loop_nesting++;
   ctx->total_nesting++;

   /* A wait on one side holds on that side; after the if, what both hold */
   uint16_t waited = ctx->already_pixel_waited;

   /* Emit the two subblocks. */
   agx_block *if_block = emit_side(ctx, &nif->then_list);
   agx_block *end_then = ctx->current_block;
   uint16_t waited_then = ctx->already_pixel_waited;

   _b.cursor = agx_after_block(ctx->current_block);
   ctx->already_pixel_waited = waited;

   agx_block *else_block = emit_side(ctx, &nif->else_list);
   agx_block *end_else = ctx->current_block;
   ctx->already_pixel_waited &= waited_then;

   /* If the "if" fails, we fallthrough to the else */
   if_->target = else_block;

   /* Insert an else instruction at the beginning of the else block. We use
    * "else_fcmp 0.0, 0.0, eq" as unconditional else, matching the blob.
    *
    * If it fails, we fall through to the logical end of the last else block.
    */
   _b.cursor = agx_before_block(else_block);
   agx_else_fcmp(&_b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, end_else);

   /* The block after the if runs at the if's own nesting, every thread that
    * entered it active again after the pop_exec: divergent only inside other
    * control flow, so a shader's top-level code after its first if keeps its
    * last-use flags.
    */
   ctx->loop_nesting--;
   ctx->total_nesting--;

   ctx->after_block = agx_create_block(ctx);

   agx_block_add_successor(first_block, if_block);
   agx_block_add_successor(first_block, else_block);
   agx_block_add_successor(end_then, ctx->after_block);
   agx_block_add_successor(end_else, ctx->after_block);

   _b.cursor = agx_after_block(ctx->current_block);
   agx_pop_exec(&_b, 1);
}

static void
emit_loop(agx_context *ctx, nir_loop *nloop)
{
   assert(!nir_loop_has_continue_construct(nloop));
   /* We only track nesting within the innermost loop, so push and reset */
   unsigned pushed_nesting = ctx->loop_nesting;
   ctx->loop_nesting = 0;
   ctx->total_nesting++;

   /* A wait in the loop holds in the loop: a thread may leave before it */
   uint16_t waited = ctx->already_pixel_waited;

   agx_block *popped_break = ctx->break_block;

   ctx->break_block = agx_create_block(ctx);
   agx_block *loop_header = agx_create_block(ctx);

   /* If we are emitting a loop inside other control flow, there might be
    * threads masked off (TODO: divergence analysis), so push_exec them so
    * we get the lower nesting count values to ourselves.
    */
   agx_builder _b = agx_init_builder(ctx, agx_after_block(ctx->current_block));
   if (ctx->total_nesting > 1)
      agx_push_exec(&_b, 1);

   /* Fallthrough to loop header */
   agx_block_add_successor(ctx->current_block, loop_header);

   /* Emit the loop */
   ctx->after_block = loop_header;
   loop_header->loop_header = true;
   agx_block *start_block = emit_cf_list(ctx, &nloop->body);

   _b.cursor = agx_after_block(ctx->current_block);
   agx_jmp_exec_any(&_b, start_block);
   agx_pop_exec(&_b, 1);
   agx_block_add_successor(ctx->current_block, loop_header);

   /* Pop off */
   ctx->after_block = ctx->break_block;
   ctx->break_block = popped_break;

   /* Update shader-db stats */
   ++ctx->loop_count;

   /* All nested control flow must have finished */
   assert(ctx->loop_nesting == 0);

   /* Restore loop nesting (we might be inside an if inside an outer loop) */
   ctx->loop_nesting = pushed_nesting;
   ctx->total_nesting--;
   ctx->already_pixel_waited = waited;

   /* The break block, made inside the loop's nesting, runs after it, all its
    * threads active again after the pop_exec
    */
   ctx->after_block->divergent = ctx->total_nesting > 0;
}

/* Before the first control flow structure, the nesting counter needs to be
 * zeroed for correct operation. This only happens at most once, since by
 * definition this occurs at the end of the first block, which dominates the
 * rest of the program. */

static void
emit_first_cf(agx_context *ctx)
{
   if (ctx->any_cf)
      return;

   agx_builder _b = agx_init_builder(ctx, agx_after_block(ctx->current_block));
   agx_begin_cf(&_b);
   ctx->any_cf = true;
}

static agx_block *
emit_cf_list(agx_context *ctx, struct exec_list *list)
{
   agx_block *start_block = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         agx_block *block = emit_block(ctx, nir_cf_node_as_block(node));

         if (!start_block)
            start_block = block;

         break;
      }

      case nir_cf_node_if:
         emit_first_cf(ctx);
         emit_if(ctx, nir_cf_node_as_if(node));
         break;

      case nir_cf_node_loop:
         emit_first_cf(ctx);
         emit_loop(ctx, nir_cf_node_as_loop(node));
         break;

      default:
         UNREACHABLE("Unknown control flow");
      }
   }

   return start_block;
}

static void
agx_set_st_vary_final(agx_context *ctx)
{
   agx_foreach_instr_global_rev(ctx, I) {
      if (I->op == AGX_OPCODE_ST_VARY) {
         I->last = true;
         return;
      }
   }

   /* If we got here, there was no varying written. We need to mark that. */
   agx_block *last_block = list_last_entry(&ctx->blocks, agx_block, link);
   agx_builder _b = agx_init_builder(ctx, agx_after_block_logical(last_block));
   agx_no_varyings(&_b);
}

static void
agx_calc_stats(agx_context *ctx, unsigned size, struct agx2_stats *stats)
{
   struct agx_cycle_estimate cycles = agx_estimate_cycles(ctx);
   uint32_t old_preamble_inst = stats->preamble_inst;

   *stats = (struct agx2_stats){
      .alu = cycles.alu,
      .fscib = cycles.f_scib,
      .ic = cycles.ic,
      .code_size = size,
      .gprs = ctx->max_reg,
      .uniforms = ctx->out->push_count,
      .scratch = ctx->scratch_size_B,
      .threads = agx_occupancy_for_register_count(ctx->max_reg).max_threads,
      .loops = ctx->loop_count,
      .preamble_inst = old_preamble_inst,
   };

   /* Count instructions */
   agx_foreach_instr_global(ctx, I) {
      stats->instrs++;

      if (I->op == AGX_OPCODE_STACK_STORE)
         stats->spills++;
      else if (I->op == AGX_OPCODE_STACK_LOAD)
         stats->fills++;
   }
}

/*
 * Sine and cosine are implemented via the sin_pt_1 and sin_pt_2 opcodes for
 * heavy lifting. sin_pt_2 implements sinc in the first quadrant, expressed in
 * turns (sin (tau x) / x), while sin_pt_1 implements a piecewise sign/offset
 * fixup to transform a quadrant angle [0, 4] to [-1, 1]. The NIR opcode
 * fsin_agx models the fixup, sinc, and multiply to obtain sine, so we just
 * need to change units from radians to quadrants modulo turns. Cosine is
 * implemented by shifting by one quadrant: cos(x) = sin(x + tau/4).
 */
static bool
agx_lower_sincos(nir_builder *b, nir_alu_instr *alu, UNUSED void *_)
{
   if (alu->op != nir_op_fsin && alu->op != nir_op_fcos)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_mov_alu(b, alu->src[0], 1);
   nir_def *turns = nir_fmul_imm(b, x, M_1_PI * 0.5f);

   if (alu->op == nir_op_fcos)
      turns = nir_fadd_imm(b, turns, 0.25f);

   nir_def *quadrants = nir_fmul_imm(b, nir_ffract(b, turns), 4.0);
   nir_def_replace(&alu->def, nir_fsin_agx(b, quadrants));
   return true;
}

static bool
agx_lower_front_face(struct nir_builder *b, nir_intrinsic_instr *intr,
                     UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_front_face)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_rewrite_uses(&intr->def, nir_inot(b, nir_load_back_face_agx(b, 1)));
   return true;
}

/*
 * Standard NIR optimization loop. This is run in agx_preprocess_nir, then once
 * again at shader variant compile time. Unless there was a complex shader key,
 * the latter run should be almost a no-op.
 */
static void
agx_optimize_loop_nir(nir_shader *nir)
{
   /* A pass is run again only once another has changed the shader since it
    * last ran (algebraic and loop unrolling also after their own progress).
    */
   struct set *skip = _mesa_pointer_set_create(NULL);
   bool progress;

   do {
      progress = false;

      NIR_LOOP_PASS(progress, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_remove_phis);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);

      /* A vector load of which only some words are read loads those alone,
       * its start moved to the first: Cyberpunk 2077's lighting shader read
       * 61 of the 80 words its light loop loaded, all Apple's loaded */
      if (agx_g15_latency() & AGX_G15_LAT_SHRINK)
         NIR_LOOP_PASS(progress, skip, nir, nir_opt_shrink_vectors, true);

      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dead_cf);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_cse);

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = agx_g15_if_limit(),
         .expensive_alu_ok = true,
      };
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_peephole_select,
                    &peephole_select_options);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_phi_precision);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_undef);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_loop_unroll);

      if (agx_g15_cf() & AGX_G15_CF_ONETRIP)
         NIR_LOOP_PASS(progress, skip, nir, agx_nir_opt_one_trip_loops,
                       agx_g15_cf() & AGX_G15_CF_OTUNROLL,
                       agx_g15_cf() & AGX_G15_CF_OTFLAG,
                       agx_g15_cf() & AGX_G15_CF_OTUNDEF);

      if (agx_g15_cf() & AGX_G15_CF_UNREAD)
         NIR_LOOP_PASS(progress, skip, nir, agx_nir_opt_unread_phis);
   } while (progress);

   _mesa_set_destroy(skip, NULL);
}

bool
agx_mem_vectorize_cb(unsigned align_mul, unsigned align_offset,
                     unsigned bit_size, unsigned num_components,
                     int64_t hole_size, nir_intrinsic_instr *low,
                     nir_intrinsic_instr *high, void *data)
{
   if (hole_size > 0)
      return false;

   /* Must be aligned to the size of the load */
   unsigned align = nir_combined_align(align_mul, align_offset);
   if ((bit_size / 8) > align)
      return false;

   if (num_components > 4)
      return false;

   if (bit_size > 32)
      return false;

   /* data, when set, points to whether the target is G15. G15 packs i8 data
    * two bytes to a 16-bit register where the IR keeps one byte per register,
    * so 8-bit accesses stay scalar (mem_access_size_align_cb); its stack
    * instructions move at most 8 bytes (a3_stack_mem).
    */
   const bool *g15 = data;
   if (g15 && *g15 && bit_size == 8)
      return false;
   if (g15 && *g15 && num_components * bit_size > 64 &&
       (low->intrinsic == nir_intrinsic_load_scratch ||
        low->intrinsic == nir_intrinsic_store_scratch))
      return false;

   /* A local store writes every component of its vector (its write mask is
    * not encoded: agx_emit_local_store), so only whole stores merge */
   if (low->intrinsic == nir_intrinsic_store_shared &&
       (nir_intrinsic_write_mask(low) !=
           nir_component_mask(nir_src_num_components(low->src[0])) ||
        nir_intrinsic_write_mask(high) !=
           nir_component_mask(nir_src_num_components(high->src[0]))))
      return false;

   return true;
}

/* AGX_G15_LAT=tg: a shared access's offset taken back to its 32 bits, the
 * u2u16 agx_nir_lower_shared_bitsize put on it dropped, so that the
 * vectorizer and nir_opt_offsets see its arithmetic; agx_optimize_nir puts the
 * conversion back after them. */
static bool
agx_widen_shared_offset(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *_)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   nir_src *offset = nir_get_io_offset_src(intr);
   if (!nir_def_is_alu(offset->ssa))
      return false;

   nir_alu_instr *cvt = nir_def_as_alu(offset->ssa);
   if (cvt->op != nir_op_u2u16 || cvt->src[0].src.ssa->bit_size != 32 ||
       cvt->src[0].src.ssa->num_components != 1)
      return false;

   nir_src_rewrite(offset, cvt->src[0].src.ssa);
   return true;
}

static bool
set_speculate(nir_builder *b, nir_instr *instr, UNUSED void *_)
{
   if (instr->type == nir_instr_type_intrinsic &&
       nir_intrinsic_has_access(nir_instr_as_intrinsic(instr))) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      nir_intrinsic_set_access(
         intr, ACCESS_CAN_SPECULATE | nir_intrinsic_access(intr));
      return true;
   }

   if (instr->type == nir_instr_type_tex) {
      nir_instr_as_tex(instr)->can_speculate = true;
      return true;
   }

   return false;
}

/*
 * D3D11.3 16.8.2: a derivative in varying control flow reads its neighbours'
 * values, and shaders rely on that for a value computed outside the branch.
 * nir_opt_sink takes an input or a coordinate into the branch, where a disabled
 * lane's register stays unwritten and reads 0. G15: bring a derivative or a
 * quad shuffle, with what it reads, back above the outermost varying branch or
 * loop it can leave: a value of the loop's pass leaves the branches in the
 * loop. What depends on the branch (a phi, an image load) stays, as undefined
 * as on any GPU.
 */
struct hoist_above_cf {
   nir_cf_node *top;
   unsigned budget;
};

static bool
cf_holds_block(nir_cf_node *top, nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n == top)
         return true;
   }

   return false;
}

static bool
can_hoist_src_cb(nir_src *src, void *data)
{
   struct hoist_above_cf *h = data;
   nir_instr *instr = nir_def_instr(src->ssa);

   if (!cf_holds_block(h->top, instr->block))
      return true;

   if (h->budget-- == 0 || !nir_instr_can_speculate(instr))
      return false;

   return nir_foreach_src(instr, can_hoist_src_cb, h);
}

static bool
hoist_src_cb(nir_src *src, void *data)
{
   struct hoist_above_cf *h = data;
   nir_instr *instr = nir_def_instr(src->ssa);

   if (cf_holds_block(h->top, instr->block)) {
      nir_foreach_src(instr, hoist_src_cb, h);
      nir_instr_move(nir_before_cf_node(h->top), instr);
   }

   return true;
}

static bool
hoist_lane_reads_g15(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   if (intr->intrinsic != nir_intrinsic_quad_swap_horizontal &&
       intr->intrinsic != nir_intrinsic_quad_swap_vertical &&
       !agx_is_derivative(instr))
      return false;

   nir_src *src = &intr->src[0];
   struct hoist_above_cf h = {0};

   for (nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop ||
          (n->type == nir_cf_node_if &&
           nir_src_is_divergent(&nir_cf_node_as_if(n)->condition))) {
         struct hoist_above_cf above = {.top = n, .budget = 256};

         /* What a node holds, the nodes around it hold too */
         if (!can_hoist_src_cb(src, &above))
            break;

         h.top = n;
      }
   }

   if (!h.top)
      return false;

   hoist_src_cb(src, &h);

   /* The swap or derivative too: its result in the branch needs no lane the
    * branch disabled */
   nir_instr_move(nir_before_cf_node(h.top), instr);
   return true;
}

bool
agx_nir_hoist_lane_reads(nir_shader *s)
{
   nir_divergence_analysis(s);
   return nir_shader_instructions_pass(s, hoist_lane_reads_g15,
                                       nir_metadata_control_flow, NULL);
}

/* A one-sample target reads bit 0 of a sample mask's live mask
 * (agx_coverage_word_one_g15). A select of two constants, a discard's
 * keep-or-kill, keeps its select with the constants' bit 0, Apple's cmpsel of
 * 0 and 1; any other live mask is ANDed with 1. After the optimizations, which
 * have made the discard's live mask such a select.
 */
static bool
agx_nir_narrow_live_g15(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_sample_mask_agx)
      return false;

   nir_def *live = intr->src[1].ssa;
   nir_alu_instr *alu = nir_def_as_alu_or_null(live);
   nir_def *bit;

   b->cursor = nir_before_instr(&intr->instr);

   if (nir_src_is_const(intr->src[1])) {
      uint64_t c = nir_src_as_uint(intr->src[1]);
      if (c <= 1)
         return false;

      bit = nir_imm_intN_t(b, c & 1, live->bit_size);
   } else if (alu && alu->op == nir_op_bcsel &&
              nir_src_is_const(alu->src[1].src) &&
              nir_src_is_const(alu->src[2].src)) {
      uint64_t x = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]);
      uint64_t y = nir_src_comp_as_uint(alu->src[2].src, alu->src[2].swizzle[0]);
      if (x <= 1 && y <= 1)
         return false;

      bit = nir_bcsel(b, nir_mov_alu(b, alu->src[0], 1),
                      nir_imm_intN_t(b, x & 1, live->bit_size),
                      nir_imm_intN_t(b, y & 1, live->bit_size));
   } else if (alu && alu->op == nir_op_iand &&
              ((nir_src_is_const(alu->src[0].src) &&
                nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[0]) == 1) ||
               (nir_src_is_const(alu->src[1].src) &&
                nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) == 1))) {
      return false;
   } else {
      bit = nir_iand_imm(b, live, 1);
   }

   nir_src_rewrite(&intr->src[1], bit);
   return true;
}

/* The bytes of a sample a G15 tile load or store reaches, [*lo, *hi): its base
 * and its components at its raw format's size (agx_nir_lower_tile_raw leaves
 * I8, I16, I32 and the unorm8 vectors), or false where not known: a packed
 * format, or a store's explicit coordinates.
 */
static bool
agx_tile_bytes_g15(nir_intrinsic_instr *intr, unsigned *lo, unsigned *hi)
{
   bool load = intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
   unsigned size_B;

   if (!load && nir_intrinsic_explicit_coord(intr))
      return false;

   switch ((enum ail_isa_format)nir_intrinsic_format(intr)) {
   case AIL_ISA_FORMAT_I8:
   case AIL_ISA_FORMAT_U8NORM:
   case AIL_ISA_FORMAT_S8NORM:
   case AIL_ISA_FORMAT_SRGBA8:
      size_B = 1;
      break;
   case AIL_ISA_FORMAT_I16:
   case AIL_ISA_FORMAT_F16:
   case AIL_ISA_FORMAT_U16NORM:
   case AIL_ISA_FORMAT_S16NORM:
      size_B = 2;
      break;
   case AIL_ISA_FORMAT_I32:
      size_B = 4;
      break;
   default:
      return false;
   }

   unsigned comps =
      load ? intr->def.num_components : intr->src[0].ssa->num_components;
   *lo = nir_intrinsic_base(intr);
   *hi = *lo + size_B * comps;
   return true;
}

/* Whether a tile load may move above an instruction: one with no side effect,
 * or a tile store of other bytes; not another tile load, so that the loads
 * keep their order.
 */
static bool
agx_tile_load_may_cross_g15(nir_instr *instr, nir_intrinsic_instr *load)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      break;
   default:
      return false;
   }

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   unsigned llo, lhi, slo, shi;

   switch (intr->intrinsic) {
   case nir_intrinsic_store_local_pixel_agx:
      return agx_tile_bytes_g15(load, &llo, &lhi) &&
             agx_tile_bytes_g15(intr, &slo, &shi) &&
             (shi <= llo || lhi <= slo);
   case nir_intrinsic_load_local_pixel_agx:
      return false;
   case nir_intrinsic_load_exported_agx:
      return true;
   default:
      return nir_intrinsic_infos[intr->intrinsic].flags &
             NIR_INTRINSIC_CAN_REORDER;
   }
}

/* G15: a fragment program's tile loads move up their block, above the
 * arithmetic and the stores of other bytes, a constant source with them, so
 * that they issue together before the blends read them, as Apple's programs
 * issue every blended target's tile load before the first blend (Grim Dawn's
 * small blending programs, 27.2.1: five loads in 6-12 instructions), each
 * waited for at its first reader (agx3_wait_tile_loads). Mesa's epilog loaded,
 * blended and stored one target at a time: five tile round trips in series a
 * fragment. After the optimizations: nir_opt_sink sinks each load to its
 * readers.
 */
static bool
agx_nir_hoist_tile_loads_g15(nir_shader *s)
{
   bool any = false;

   nir_foreach_function_impl(impl, s) {
      bool progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            unsigned lo, hi;
            if (load->intrinsic != nir_intrinsic_load_local_pixel_agx ||
                !agx_tile_bytes_g15(load, &lo, &hi))
               continue;

            unsigned nr_srcs = nir_intrinsic_infos[load->intrinsic].num_srcs;
            nir_instr *carry[NIR_INTRINSIC_MAX_INPUTS];
            unsigned nr_carry = 0;
            bool crossed = false;
            nir_instr *pos = nir_instr_prev(instr);

            for (; pos; pos = nir_instr_prev(pos)) {
               bool is_src = false;
               for (unsigned i = 0; i < nr_srcs; ++i)
                  is_src |= nir_def_instr(load->src[i].ssa) == pos;

               /* A constant source moves with the load, any other stops it */
               if (is_src) {
                  if (pos->type != nir_instr_type_load_const &&
                      pos->type != nir_instr_type_undef)
                     break;

                  carry[nr_carry++] = pos;
               } else if (agx_tile_load_may_cross_g15(pos, load)) {
                  crossed = true;
               } else {
                  break;
               }
            }

            if (!crossed)
               continue;

            nir_cursor at = pos ? nir_after_instr(pos)
                                : nir_before_block_after_phis(block);

            for (int i = nr_carry - 1; i >= 0; --i) {
               nir_instr_move(at, carry[i]);
               at = nir_after_instr(carry[i]);
            }

            nir_instr_move(at, instr);
            progress = true;
         }
      }

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}

/*
 * AGX_G15_CF=selaffine: a select tree whose leaves are constants and whose
 * conditions compare one index with constants gives, over the index's whole
 * range [0, ub] (range analysis), the values its leaves give. Where those step
 * evenly, f(i) = f(0) + i (f(1) - f(0)) modulo the bit size, it is that
 * multiply and add: agx_nir_hoist_converts makes a byte lookup's offset such a
 * tree, {0, 8, 16, 24}[x & 3] as three cmpsel, which is (x & 3) << 3, one
 * bitfield insert (Cyberpunk 2077's G-buffer vertex shader 21d3e859 has 8).
 * The values are checked at every index of the range, so an index the tree
 * clamps is never extrapolated; replaced only where the arithmetic costs
 * fewer instructions than the tree's selects.
 */
#define AFFINE_MAX_RANGE 64
#define AFFINE_MAX_NODES 15

struct affine_node {
   bool leaf;
   uint64_t value;
   nir_op op;
   uint64_t k;
   bool index_first;
   uint8_t then_node, else_node;
};

struct affine_tree {
   struct affine_node n[AFFINE_MAX_NODES];
   unsigned count, selects;
   nir_scalar index;
   bool has_index;
};

static int
affine_build(struct affine_tree *t, nir_scalar s, bool root)
{
   if (t->count == AFFINE_MAX_NODES)
      return -1;

   unsigned me = t->count++;
   if (nir_scalar_is_const(s)) {
      t->n[me] = (struct affine_node){.leaf = true,
                                      .value = nir_scalar_as_uint(s)};
      return me;
   }

   /* an inner select read elsewhere stays, and the tree saves nothing */
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bcsel ||
       (!root && !list_is_singular(&s.def->uses)))
      return -1;

   nir_scalar c = nir_scalar_chase_alu_src(s, 0);
   if (!nir_scalar_is_alu(c))
      return -1;

   nir_op op = nir_scalar_alu_op(c);
   if (op != nir_op_ilt && op != nir_op_ige && op != nir_op_ult &&
       op != nir_op_uge && op != nir_op_ieq && op != nir_op_ine)
      return -1;

   nir_scalar a = nir_scalar_chase_alu_src(c, 0);
   nir_scalar b = nir_scalar_chase_alu_src(c, 1);
   bool index_first = nir_scalar_is_const(b);
   if (index_first == nir_scalar_is_const(a))
      return -1;

   nir_scalar index = index_first ? a : b;
   uint64_t k = nir_scalar_as_uint(index_first ? b : a);
   if (t->has_index) {
      if (!nir_scalar_equal(index, t->index))
         return -1;
   } else {
      if (index.def->bit_size < 8 || index.def->bit_size > 32)
         return -1;

      t->index = index;
      t->has_index = true;
   }

   int then_node = affine_build(t, nir_scalar_chase_alu_src(s, 1), false);
   if (then_node < 0)
      return -1;

   int else_node = affine_build(t, nir_scalar_chase_alu_src(s, 2), false);
   if (else_node < 0)
      return -1;

   t->selects++;
   t->n[me] = (struct affine_node){
      .op = op,
      .k = k,
      .index_first = index_first,
      .then_node = then_node,
      .else_node = else_node,
   };
   return me;
}

/* the tree's value at index v, 0 <= v < 2^(bits - 1) */
static uint64_t
affine_eval(const struct affine_tree *t, unsigned node, uint64_t v)
{
   const struct affine_node *n = &t->n[node];
   if (n->leaf)
      return n->value;

   unsigned bits = t->index.def->bit_size;
   uint64_t ku = n->k & BITFIELD64_MASK(bits);
   int64_t ks = util_sign_extend(n->k, bits);
   int64_t vs = v;
   bool c;

   switch (n->op) {
   case nir_op_ilt:
      c = n->index_first ? vs < ks : ks < vs;
      break;
   case nir_op_ige:
      c = n->index_first ? vs >= ks : ks >= vs;
      break;
   case nir_op_ult:
      c = n->index_first ? v < ku : ku < v;
      break;
   case nir_op_uge:
      c = n->index_first ? v >= ku : ku >= v;
      break;
   case nir_op_ieq:
      c = v == ku;
      break;
   case nir_op_ine:
      c = v != ku;
      break;
   default:
      UNREACHABLE("not a comparison the tree takes");
   }

   return affine_eval(t, c ? n->then_node : n->else_node, v);
}

static bool
affine_select(nir_builder *b, nir_alu_instr *sel, struct hash_table *range_ht)
{
   unsigned bits = sel->def.bit_size;
   if (bits < 8 || bits > 32)
      return false;

   struct affine_tree t = {0};
   if (affine_build(&t, nir_get_scalar(&sel->def, 0), true) < 0 ||
       t.selects < 2)
      return false;

   uint32_t ub = nir_unsigned_upper_bound(b->shader, range_ht, t.index);
   if (ub > AFFINE_MAX_RANGE)
      return false;

   uint64_t mask = BITFIELD64_MASK(bits);
   uint64_t f0 = affine_eval(&t, 0, 0) & mask;
   uint64_t d = ub ? (affine_eval(&t, 0, 1) - f0) & mask : 0;
   for (uint64_t v = 2; v <= ub; v++) {
      if ((affine_eval(&t, 0, v) & mask) != ((f0 + v * d) & mask))
         return false;
   }

   unsigned cost = (d > 1) + (d != 0 && f0 != 0);
   if (cost >= t.selects)
      return false;

   b->cursor = nir_before_instr(&sel->instr);
   nir_def *i = nir_u2uN(b, nir_channel(b, t.index.def, t.index.comp), bits);
   nir_def_replace(&sel->def, nir_iadd_imm(b, nir_imul_imm(b, i, d), f0));
   return true;
}

static bool
agx_nir_affine_selects(nir_shader *nir)
{
   struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool p = false;

      /* the range cache's keys are the impl's own SSA indices */
      _mesa_hash_table_clear(range_ht, NULL);

      /* a tree's root before its nodes */
      nir_foreach_block_reverse(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
                !list_is_empty(&alu->def.uses))
               p |= affine_select(&b, alu, range_ht);
         }
      }

      progress |= nir_progress(p, impl, nir_metadata_control_flow);
   }

   _mesa_hash_table_destroy(range_ht, NULL);
   return progress;
}

/*
 * AGX_G15_CF=addimm: x + c, for a constant c past the ALU's 8-bit immediate
 * (or its negation), takes a mov_imm. Where one block adds several such
 * constants within 255 of the least to one x, they are the least's sum plus
 * their difference, an immediate: Cyberpunk 2077's lighting loop reads a
 * light's descriptor words at x * 6 + 0x103 to 0x106, four mov_imm an
 * iteration, one after. After the last algebraic pass, which would fold the
 * constants together again.
 */
static bool
add_imm_of(nir_alu_instr *alu, nir_scalar *x, uint32_t *c)
{
   if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      if (!nir_src_is_const(alu->src[i].src) ||
          nir_src_is_const(alu->src[1 - i].src))
         continue;

      *c = nir_alu_src_as_uint(alu->src[i]);
      *x = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1 - i);
      return *c >= 256 && -*c >= 256;
   }

   return false;
}

static int
add_imm_compare(const void *a, const void *b)
{
   const uint32_t *x = a, *y = b;
   return x[0] < y[0] ? -1 : x[0] > y[0];
}

/* one group rewritten, or false: each leaves fewer such sums */
static bool
share_add_imms_block(nir_builder *b, nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;

      /* the first such sum of an x in the block, and the others after it */
      nir_alu_instr *first = nir_instr_as_alu(instr);
      nir_scalar x;
      uint32_t c0;
      if (!add_imm_of(first, &x, &c0))
         continue;

      nir_alu_instr *members[16];
      uint32_t key[16][2];
      unsigned n = 0;
      for (nir_instr *it = instr; it && n < ARRAY_SIZE(members);
           it = nir_instr_next(it)) {
         nir_scalar y;
         uint32_t c;
         if (it->type == nir_instr_type_alu &&
             add_imm_of(nir_instr_as_alu(it), &y, &c) &&
             nir_scalar_equal(x, y)) {
            members[n] = nir_instr_as_alu(it);
            key[n][0] = c;
            key[n][1] = n;
            n++;
         }
      }

      /* the least constant and those within 255 of it, two at least */
      qsort(key, n, sizeof(key[0]), add_imm_compare);
      unsigned k = 1;
      while (k < n && key[k][0] - key[0][0] < 256)
         k++;

      if (k < 2 || key[k - 1][0] == key[0][0])
         continue;

      b->cursor = nir_before_instr(&first->instr);
      nir_def *t =
         nir_iadd_imm(b, nir_channel(b, x.def, x.comp), key[0][0]);

      for (unsigned i = 0; i < k; i++) {
         nir_alu_instr *m = members[key[i][1]];
         b->cursor = nir_before_instr(&m->instr);
         nir_def_replace(&m->def, nir_iadd_imm(b, t, key[i][0] - key[0][0]));
      }

      return true;
   }

   return false;
}

static bool
agx_nir_share_add_imms(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool p = false;

      nir_foreach_block(block, impl) {
         while (share_add_imms_block(&b, block))
            p = true;
      }

      progress |= nir_progress(p, impl, nir_metadata_control_flow);
   }

   return progress;
}

/*
 * Whether another shader may have to come to the same position or depth, bit
 * for bit, for an equal depth test: what rounds the arithmetic otherwise in
 * the one and not the other stays out.
 */
static bool
agx_agrees_on_position(const nir_shader *nir, const struct agx_shader_key *key)
{
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH);

   return key->places_vertices ||
          !mesa_shader_stage_is_compute(nir->info.stage);
}

void
agx_optimize_nir(nir_shader *nir, bool soft_fault, uint16_t *preamble_size,
                 uint8_t *ts_count, uint8_t *ss_count, bool g15, bool agrees,
                 bool rt_kernel, bool *ahead, unsigned *records,
                 unsigned *mem_offsets, unsigned *tested)
{
   /* This runs only once up front since other optimizations don't affect it */
   NIR_PASS(_, nir, nir_opt_shrink_stores, true);

   agx_optimize_loop_nir(nir);

   /* Before the vectorizer: the words of a record are not apart any more */
   if (*records) {
      bool versioned = false;
      NIR_PASS(versioned, nir, agx_nir_opt_records, records);

      if (versioned)
         agx_optimize_loop_nir(nir);
   }

   if (g15 && (agx_g15_cf() & AGX_G15_CF_UNSWITCH)) {
      /* The two loops' other flags once the sides not taken are gone */
      for (unsigned i = 0; i < 3; ++i) {
         bool unswitched = false;
         NIR_PASS(unswitched, nir, agx_nir_unswitch_loops);

         if (!unswitched)
            break;
         agx_optimize_loop_nir(nir);
      }
   }

   /* The texels of agx_nir_read_texels, once their loop has no ifs between */
   if (g15 && (agx_g15_texops() & AGX_G15_TEXOPS_BYADDR) &&
       !nir->options->lower_unpack_unorm_2x16) {
      bool paired = false;
      NIR_PASS(paired, nir, agx_nir_pair_unpacks);

      if (paired)
         agx_optimize_loop_nir(nir);
   }

   /* Before the vectorizer, which makes one load of the copies' */
   if (g15 && (agx_g15_cf() & AGX_G15_CF_TGUNROLL)) {
      bool unrolled = false;
      NIR_PASS(unrolled, nir, agx_nir_unroll_shared_loops);

      if (unrolled)
         agx_optimize_loop_nir(nir);
   }

   /* If soft fault is enabled, we can freely speculate everything. That lets us
    * peephole select and form preambles more aggressively.
    */
   if (soft_fault) {
      NIR_PASS(_, nir, nir_shader_instructions_pass, set_speculate,
               nir_metadata_control_flow, NULL);
   }

   /* Dropped with the reads ahead of an if where the program spills for them */
   if (*ahead && soft_fault && (agx_g15_cf() & AGX_G15_CF_TESTED))
      NIR_PASS(_, nir, agx_nir_hoist_tested_reads, tested);

   /* Peephole select again after setting the speculate flag but before
    * vectorizing. This cleans up short-circuit loads in unrolled loops.
    *
    * G15: a loop's samples with no implicit derivative leave their branches,
    * which soft faults make safe, so that a search loop's samples issue
    * together and are waited for once an iteration, not each in its branch.
    *
    * XXX: Set indirect_load_ok once we can investigate CTS flakes.
    */
   nir_opt_peephole_select_options peephole_select_options = {
      .limit = agx_g15_if_limit(),
      .expensive_alu_ok = true,
      .tex_ok = g15 && soft_fault &&
                !(agx_compiler_debug & AGX_DBG_NOSPECTEX),
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);

   /* AGX_G15_LAT=tg: threadgroup memory read as Apple's G15 compute code
    * reads it (D3DMetal's Cyberpunk 2077 kernels, 27.2): a vector a load or
    * store where the IR has its components one by one (threadgroup_load i32
    * xyzw), and the constant part of the address in the instruction's offset
    * (`threadgroup_load ..., 0, 0, 3072`), where each access had its own
    * add; the loads waited for at their first reader (agx3_wait_tile_loads)
    * and issued early (agx_pressure_schedule). ldtg's offset is a signed 16-bit
    * byte offset (AGX3.xml). The arithmetic is seen in 32 bits until the
    * offsets are folded, below. */
   bool tg = g15 && (agx_g15_latency() & AGX_G15_LAT_TG);
   if (tg) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, agx_widen_shared_offset,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, nir_opt_load_store_vectorize,
            &(const nir_load_store_vectorize_options){
               .modes = nir_var_mem_global | nir_var_mem_constant |
                        nir_var_shader_temp | (tg ? nir_var_mem_shared : 0),
               .callback = agx_mem_vectorize_cb,
               .cb_data = &g15,
            });

   NIR_PASS(_, nir, nir_lower_pack);
   NIR_PASS(_, nir, nir_opt_algebraic);

   nir_divergence_analysis(nir);
   bool progress = false;

   static const nir_lower_subgroups_options subgroups_options = {
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_elect = true,
      .lower_subgroup_masks = true,
   };

   NIR_PASS(progress, nir, nir_opt_uniform_atomics, true);

   /* Lower addressing modes. The sooner we do this, the sooner we get rid of
    * amul/aadd instructions and can let nir_opt_algebraic do its job. But we
    * want to vectorize first since nir_opt_load_store_vectorize doesn't know
    * how to handle our loads. Likewise for uniform atomic optimization.
    */
   NIR_PASS(_, nir, agx_nir_lower_address,
            g15 && (agx_g15_latency() & AGX_G15_LAT_ADDR),
            g15 && (agx_g15_latency() & AGX_G15_LAT_MEMOFF), mem_offsets);

   NIR_PASS(progress, nir, nir_opt_uniform_subgroup, &subgroups_options);
   if (progress) {
      NIR_PASS(_, nir, agx_nir_lower_subgroups, g15);
   }

   /* The above create operations that need lowering/optimizing */
   struct set *skip = _mesa_pointer_set_create(NULL);
   do {
      progress = false;

      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
   } while (progress);
   _mesa_set_destroy(skip, NULL);

   /* AGX_G15_LAT=tg: the constants into the instructions' offsets once
    * nir_opt_algebraic has made explicit I/O's amul an imul, whose range
    * nir_opt_offsets' no-wrap proof reads (an amul has none: no offset was
    * folded before it), then the 16-bit offsets the instructions take */
   if (tg) {
      NIR_PASS(_, nir, nir_opt_offsets,
               &(const nir_opt_offsets_options){.shared_max = INT16_MAX});
      NIR_PASS(_, nir, agx_nir_lower_shared_bitsize);
   }

   progress = false;

   /* If address lowering made progress, clean up before forming preambles.
    * Otherwise the optimized preambles might just be constants! Do it before
    * lowering int64 too, to avoid lowering constant int64 arithmetic.
    */
   if (progress) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Only lower int64 after optimizing address arithmetic, so that u2u64/i2i64
    * conversions remain.
    */
   progress = false;
   NIR_PASS(progress, nir, nir_lower_int64);

   /* If we lowered actual int64 arithmetic (not folded into the address
    * calculations), then clean up after the lowering.
    */
   if (progress) {
      skip = _mesa_pointer_set_create(NULL);

      do {
         progress = false;

         NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);
         NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);
         NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
      } while (progress);

      _mesa_set_destroy(skip, NULL);
   }

   /* Reassociate before forming preambles because it makes preambles more
    * effective. Clean up after.
    */
   nir_opt_reassociate_loop(
      nir, nir_reassociate_scalar_math | nir_reassociate_cse_heuristic);

   if (g15 && (agx_g15_cf() & AGX_G15_CF_SCALELIN) && !agrees && !rt_kernel) {
      progress = false;
      NIR_PASS(progress, nir, agx_nir_scale_linear);

      if (progress) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_opt_cse);
      }
   }

   if (g15 && (agx_g15_cf() & AGX_G15_CF_DIFFS) && !agrees)
      NIR_PASS(_, nir, agx_nir_share_differences);

   if (g15 && (agx_g15_cf() & AGX_G15_CF_LOOPSCALE) && !agrees)
      NIR_PASS(_, nir, agx_nir_scale_in_loops);

   if (g15 && (agx_g15_cf() & AGX_G15_CF_PHIMOD))
      NIR_PASS(_, nir, agx_nir_opt_phi_mods);

   /* Lower fmin/fmax before optimizing preambles so we can see across uniform
    * expressions. Do it after nir_opt_reassociate because nir_opt_reassociate
    * should work on unlowered fmin/fmax.
    */
   NIR_PASS(_, nir, agx_nir_lower_fminmax);

   /* Force preamble generation for internal shaders since hk's meta copies
    * depend on it for correctness with imgwblk intrinsics.
    */
   if (preamble_size &&
       (!(agx_compiler_debug & AGX_DBG_NOPREAMBLE) || nir->info.internal)) {
      unsigned sizes[] = {
         *preamble_size,
         ts_count ? *ts_count : 1000 /* large finite */,
         ss_count ? *ss_count : 1000 /* large finite */,
      };

      /* Don't clobber txf sampler */
      if (sizes[2] == 0)
         sizes[2]++;

      if (g15 && soft_fault && (agx_g15_latency() & AGX_G15_LAT_GCM))
         NIR_PASS(_, nir, nir_opt_gcm, true);

      if (g15 && (agx_g15_latency() & AGX_G15_LAT_UNILOAD))
         NIR_PASS(_, nir, agx_nir_merge_uniform_loads);

      NIR_PASS(_, nir, agx_nir_opt_preamble, sizes, g15);

      *preamble_size = sizes[0];

      if (ts_count)
         *ts_count = sizes[1];

      /* if something other than the txf sampler is written... */
      if (ss_count && sizes[2] > 1)
         *ss_count = sizes[2];
   }

   /* Forming preambles may dramatically reduce the instruction count
    * in certain blocks, causing some if-else statements to become
    * trivial. We want to peephole select those, given that control flow
    * prediction instructions are costly.
    *
    * We need to lower int64 again to deal with the resulting 64-bit csels.
    */
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_lower_int64);

   /* We need to lower fmin/fmax again after nir_opt_algebraic_late due to f2fmp
    * wackiness. This is usually a no-op but is required for correctness in
    * GLES.
    */
   NIR_PASS(_, nir, nir_opt_algebraic_late);
   NIR_PASS(_, nir, agx_nir_lower_fminmax);

   /* (a + #b) * #c as one fma, a * c + b * c, as Apple's compiler emits it
    * (Grim Dawn's terrain: (x - 0.9) * 10 is its ffma x, 10.0, -9.0, sat).
    * After the late fusion, so a product an fadd already took stays fused. */
   if (!(agx_compiler_debug & AGX_DBG_OLDBODY))
      NIR_PASS(_, nir, agx_nir_distribute_fmul);

   /* G15 returns 16-bit texels where every use converts them to 16 bits (a
    * mediump sampler's in GLES): half the texture unit's result width, as
    * Apple's half-precision code samples. 16 bilinear taps a pixel ran at 245
    * against 187 Gtexel/s (vkbench tex, 2026-11-01). */
   if (g15) {
      nir_opt_16bit_tex_image_options opts = {
         .rounding_mode = nir_rounding_mode_undef,
         .opt_tex_dest_types = nir_type_float,
      };

      NIR_PASS(_, nir, nir_opt_16bit_tex_image, &opts);
   }

   /* Before the shifts are fused or lowered */
   if (g15 && (agx_g15_unpack() & AGX_G15_UNPACK_FIELDS))
      NIR_PASS(_, nir, nir_shader_alu_pass, opt_unpack_fields,
               nir_metadata_control_flow, NULL);

   /* Fuse add/sub/multiplies/shifts after running opt_algebraic_late to fuse
    * isub but before shifts are lowered.
    */
   skip = _mesa_pointer_set_create(NULL);
   do {
      progress = false;

      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_cse);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir,
                                   agx_nir_fuse_algebraic_late);
   } while (progress);
   _mesa_set_destroy(skip, NULL);

   /* Before optimizing bounds checks, we need to clean up and index defs so
    * optimize_bounds does the right thing.
    */
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);

   nir_foreach_function_impl(impl, nir) {
      nir_index_ssa_defs(impl);
   }

   /* Do remaining lowering late, since this inserts &s for shifts so we want to
    * do it after fusing constant shifts. Constant folding will clean up.
    */
   NIR_PASS(_, nir, agx_nir_lower_algebraic_late);
   NIR_PASS(_, nir, agx_nir_fuse_selects);
   /* (again until it stops: the algebraic pass does not revisit the selects
    * its replacements build, the byte extracts' selects below a conversion's,
    * whose replaced conversions must be gone for their sources to be used
    * once) */
   if (g15 && (agx_g15_cf() & AGX_G15_CF_CVTHOIST)) {
      bool hoisted;
      do {
         hoisted = false;
         NIR_PASS(hoisted, nir, agx_nir_hoist_converts);
         if (hoisted)
            NIR_PASS(_, nir, nir_opt_dce);
      } while (hoisted);
   }
   if (g15 && (agx_g15_cf() & AGX_G15_CF_SELHOIST))
      NIR_PASS(_, nir, agx_nir_hoist_selects);
   /* after the hoists, which build the byte offsets' trees */
   if (g15 && (agx_g15_cf() & AGX_G15_CF_SELAFFINE))
      NIR_PASS(_, nir, agx_nir_affine_selects);
   if (g15 && (agx_g15_cf() & AGX_G15_CF_ADDIMM))
      NIR_PASS(_, nir, agx_nir_share_add_imms);
   if (g15 && (agx_g15_cf() & AGX_G15_CF_CMPJOIN))
      NIR_PASS(_, nir, agx_nir_join_compares);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);

   /* Last, when what the constant program computes has left the sides */
   if (g15 && (agx_g15_cf() & AGX_G15_CF_SELBRANCH))
      NIR_PASS(_, nir, agx_nir_branch_selects);

   /* After the last pass that makes or removes an if, before the sinking,
    * which leaves the coordinates beside their reads
    */
   if (*ahead) {
      *ahead = *tested;
      NIR_PASS(*ahead, nir, agx_nir_hoist_join_reads);
   }

   /* Cleanup optimizations */
   nir_move_options move_all = nir_move_const_undef | nir_move_load_ubo |
                               nir_move_load_input | nir_move_load_frag_coord |
                               nir_move_comparisons | nir_move_copies |
                               nir_move_load_ssbo | nir_move_alu;

   NIR_PASS(_, nir, nir_opt_sink, move_all);
   NIR_PASS(_, nir, nir_opt_move, move_all);

   /* After the constant program took what it takes; the copies below drop what
    * nothing reads then */
   if (*records) {
      bool remade = false;
      NIR_PASS(remade, nir, agx_nir_remake_cold);

      if (remade)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   if (g15 && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, agx_nir_hoist_lane_reads);

   NIR_PASS(progress, nir, nir_lower_all_phis_to_scalar);

   /* After lowering phis to scalar, we must copy prop/DCE for correctness. RA
    * can't deal with dead phis.
    */
   do {
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      progress = false;
   } while (progress);
}

/*
 * Varyings that are used as texture coordinates should be kept at fp32, because
 * fp16 does not have enough precision for large textures. It's technically
 * conformant not to, but every app gets this wrong.
 */
static bool
gather_texcoords(nir_builder *b, nir_tex_instr *tex, void *data)
{
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   if (!coord)
      return false;

   nir_scalar x = nir_scalar_resolved(coord, 0);
   nir_scalar y = nir_scalar_resolved(coord, 1);
   nir_intrinsic_instr *intr = nir_scalar_as_intrinsic(x);

   if (x.def == y.def && intr &&
       intr->intrinsic == nir_intrinsic_load_interpolated_input) {

      uint64_t *mask = data;
      *mask |= BITFIELD64_BIT(nir_intrinsic_io_semantics(intr).location);
   }

   return false;
}

/*
 * Build a bit mask of varyings (by location) that are used as texture
 * coordinates. This information is needed by lower_mediump_io.
 */
uint64_t
agx_gather_texcoords(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   uint64_t mask = 0;
   nir_shader_tex_pass(nir, gather_texcoords, nir_metadata_all, &mask);
   return mask;
}

static nir_mem_access_size_align
mem_access_size_align_cb(nir_intrinsic_op intrin, uint8_t bytes,
                         uint8_t bit_size, uint32_t align,
                         uint32_t align_offset, bool offset_is_const,
                         enum gl_access_qualifier access, const void *cb_data)
{
   bool g15 = *(const uint8_t *)cb_data >= 15;
   unsigned max_comps = 4;

   align = nir_combined_align(align, align_offset);

   assert(util_is_power_of_two_nonzero(align));

   if ((bytes & 1) || (align == 1))
      bit_size = 8;
   else if ((bytes & 2) || (align == 2))
      bit_size = 16;
   else if (bit_size >= 32 || g15)
      bit_size = 32;

   /* G15 packs i8 data two bytes to a 16-bit register (AGX3.xml memreg),
    * where the IR keeps one byte per register: an aligned access moves
    * 32-bit words and an unaligned one a byte at a time.
    */
   if (g15 && bit_size == 8)
      max_comps = 1;

   /* G15's stack instructions move at most 8 bytes (two 32-bit components as
    * 16-bit halves, a3_stack_mem)
    */
   if (g15 && (intrin == nir_intrinsic_load_scratch ||
               intrin == nir_intrinsic_store_scratch))
      max_comps = MIN2(max_comps, 8 / (bit_size / 8));

   return (nir_mem_access_size_align){
      .num_components = MIN2(bytes / (bit_size / 8), max_comps),
      .bit_size = bit_size,
      .align = bit_size / 8,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static unsigned
lower_bit_size_callback(const nir_instr *instr, UNUSED void *_)
{
   if (instr->type == nir_instr_type_intrinsic) {
      /* Handle small subgroup ops */
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      case nir_intrinsic_reduce:
      case nir_intrinsic_exclusive_scan:
      case nir_intrinsic_inclusive_scan:
         /* The identity for iand doesn't work for lowered 1-bit booleans, so
          * lower that explicitly.
          */
         if (nir_intrinsic_reduction_op(intr) == nir_op_iand &&
             intr->def.bit_size == 1)
            return 16;

         /* In general, we have 16-bit ops instead of 8-bit, so lower those. */
         return intr->def.bit_size == 8 ? 16 : 0;
      default:
         return 0;
      }
   } else if (instr->type == nir_instr_type_alu) {
      /* Lower 8-bit ALU to 16-bit. We check the destination, as we do not want
       * to lower conversions from 8-bit to larger types. Those conversions get
       * implemented natively.
       */
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      switch (alu->op) {
      case nir_op_bitfield_reverse:
         return alu->def.bit_size < 32 ? 32 : 0;
      default:
         break;
      }

      if (alu->def.bit_size == 8 && !is_conversion_to_8bit(alu->op))
         return 16;
      else if (alu->def.bit_size == 1 && alu->src[0].src.ssa->bit_size == 8)
         return 16 /* comparisons */;
   }

   return 0;
}

/* s as z * mul + add modulo 2^32, its constant factors and terms folded */
static nir_scalar
g15_split_index(nir_scalar s, uint32_t *mul, uint32_t *add)
{
   *mul = 1;
   *add = 0;
   s = nir_scalar_chase_movs(s);

   while (nir_scalar_is_alu(s) && s.def->bit_size == 32) {
      nir_op op = nir_scalar_alu_op(s);
      if (op != nir_op_iadd && op != nir_op_imul && op != nir_op_amul &&
          op != nir_op_ishl)
         break;

      unsigned c = 1;
      if (op != nir_op_ishl &&
          nir_scalar_is_const(nir_scalar_chase_alu_src(s, 0)))
         c = 0;

      nir_scalar k = nir_scalar_chase_alu_src(s, c);
      if (!nir_scalar_is_const(k))
         break;

      uint32_t v = nir_scalar_as_uint(k);
      if (op == nir_op_iadd)
         *add += v * *mul;
      else
         *mul *= op == nir_op_ishl ? 1u << (v & 31) : v;

      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - c));
   }

   return s;
}

/* Whether def is the same for the whole draw or dispatch, from uniforms and
 * constant memory alone: what the preamble can compute */
static bool
g15_draw_constant(nir_def *def, unsigned depth)
{
   nir_instr *instr = nir_def_instr(def);
   if (depth == 0)
      return false;

   if (instr->type == nir_instr_type_load_const)
      return true;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!g15_draw_constant(alu->src[i].src.ssa, depth - 1))
            return false;
      }

      return true;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_preamble)
      return true;

   return (intr->intrinsic == nir_intrinsic_load_constant_agx ||
           intr->intrinsic == nir_intrinsic_load_global_constant) &&
          g15_draw_constant(intr->src[0].ssa, depth - 1) &&
          (nir_intrinsic_infos[intr->intrinsic].num_srcs < 2 ||
           g15_draw_constant(intr->src[1].ssa, depth - 1));
}

/*
 * AGX_G15_TEXOPS=tabpair: a Direct3D descriptor table's textures are at
 * constant offsets from one draw-constant index, 3 z + c in 32 B entries.
 * Lowered one by one each asks the preamble for an index and a base of its
 * own, and where the uniforms are full none gets them: Cyberpunk 2077's
 * lighting shader computes 34 such handles from four indices in its main
 * program. So the base is the address of the entry at the draw-constant part,
 * the same value for all of them, and c is the index the instruction names
 * (an 8-bit immediate).
 *
 * The entry is the one the lowering below reads, table + ((index << 5) mod
 * 2^32): z's part may wrap where the sum does not (z = -1, c = 3), so a part
 * in the last 8 KiB below 2^32, which c <= 255 can carry past it, counts as
 * negative. That is exact for a table under 2^27 - 256 entries
 * (HK_MAX_DESCRIPTORS is 2^20).
 *
 * z that varies, or that comes from anything but uniforms and constant memory,
 * and a c past 255 are left to the lowering below.
 */
static bool
lower_table_handle_g15(nir_builder *b, nir_src *src, nir_scalar index,
                       unsigned table)
{
   uint32_t mul, add;
   nir_scalar z = g15_split_index(index, &mul, &add);

   if (add >= 256 || z.def->bit_size != 32 || nir_scalar_is_const(z) ||
       !g15_draw_constant(z.def, 8))
      return false;

   /* where z is, so that every handle of the table reads one definition */
   nir_cursor cursor = b->cursor;
   b->cursor = nir_after_def(z.def);

   const uint32_t bias = 256 * 32;
   nir_def *offset = nir_imul_imm(b, nir_mov_scalar(b, z), mul << 5);
   offset = nir_u2u64(b, nir_iadd_imm(b, offset, bias));
   nir_def *base = nir_load_preamble(b, 1, 64, table);
   base = nir_iadd(b, base, nir_iadd_imm(b, offset, -(int64_t)bias));

   b->cursor = cursor;
   nir_src_rewrite(src,
                   nir_bindless_image_base_agx(b, nir_imm_int(b, add), base));
   return true;
}

/*
 * G15's texture instructions read a register index into the texture or sampler
 * table as 16 bits (texture.md). An index that may reach 65536 takes the table
 * moved by its high bits instead: the base plus (index & ~0xffff) * 32 entries'
 * bytes, in registers, which the instructions name in place of the uniform
 * pair.
 */
static bool
lower_wide_handle_g15(nir_builder *b, nir_src *src, struct hash_table *range_ht,
                      bool tex)
{
   nir_intrinsic_instr *handle = nir_src_as_intrinsic(*src);
   if (!handle)
      return false;

   /* a sampler handle's index is its second source */
   unsigned s;
   if (handle->intrinsic == nir_intrinsic_bindless_image_agx)
      s = 0;
   else if (handle->intrinsic == nir_intrinsic_bindless_sampler_agx)
      s = 1;
   else
      return false;

   nir_scalar index = nir_get_scalar(handle->src[s].ssa, 0);
   if (nir_unsigned_upper_bound(b->shader, range_ht, index) < 0x10000)
      return false;

   const uint32_t tab = AGX_G15_TEXOPS_TABPAIR | AGX_G15_TEXOPS_LOWPAIRS;
   if (tex && (agx_g15_texops() & tab) == tab &&
       lower_table_handle_g15(b, src, index, nir_intrinsic_desc_set(handle)))
      return true;

   /* a table's offsets fit 32 bits (2^27 entries): a mask of those
    * (agx_nir_table_entry_g15) goes, as the shift drops what it does */
   nir_def *idx = nir_u2u32(b, handle->src[s].ssa);
   if (nir_scalar_is_alu(index) && nir_scalar_alu_op(index) == nir_op_iand &&
       idx->bit_size == index.def->bit_size) {
      nir_scalar mask = nir_scalar_chase_alu_src(index, 1);
      if (nir_scalar_is_const(mask) &&
          nir_scalar_as_uint(mask) == AGX_G15_TABLE_ENTRY_MASK)
         idx = nir_mov_scalar(b, nir_scalar_chase_alu_src(index, 0));
   }

   nir_def *base = nir_load_preamble(b, 1, 64, nir_intrinsic_desc_set(handle));
   nir_def *high = nir_ishl_imm(b, nir_iand_imm(b, idx, 0xffff0000), 5);
   base = nir_iadd(b, base, nir_u2u64(b, high));
   nir_src_rewrite(src, nir_bindless_image_base_agx(b, idx, base));
   return true;
}

static bool
lower_wide_texture_index_g15(nir_builder *b, nir_instr *instr, void *data)
{
   b->cursor = nir_before_instr(instr);

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      bool progress = false;

      for (unsigned i = 0; i < tex->num_srcs; ++i) {
         if (tex->src[i].src_type == nir_tex_src_texture_handle ||
             tex->src[i].src_type == nir_tex_src_sampler_handle)
            progress |= lower_wide_handle_g15(b, &tex->src[i].src, data, true);
      }

      return progress;
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_bindless_image_load &&
          intr->intrinsic != nir_intrinsic_bindless_image_sparse_load)
         return false;

      /* the image, and the txf sampler in the sample index's or LOD's place
       * (agx_emit_image_load) */
      bool progress = false;
      unsigned nr_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < nr_srcs; ++i)
         progress |= lower_wide_handle_g15(b, &intr->src[i], data, false);

      return progress;
   } else {
      return false;
   }
}

/* G15: a texture index masked to the 16 bits the instructions read (the
 * drivers' sign of a table below 65536 entries) needs no mask once
 * lower_wide_texture_index_g15 has seen it. And they read a sampler by its
 * index alone: its offset in bytes, for G13's heap, goes, or the preamble
 * would compute it and a uniform hold it for no one. */
static bool
drop_texture_index_mask_g15(nir_builder *b, nir_intrinsic_instr *intr,
                            UNUSED void *data)
{
   bool progress = false;
   nir_src *src;
   if (intr->intrinsic == nir_intrinsic_bindless_image_agx) {
      src = &intr->src[0];
   } else if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      if (!nir_src_is_const(intr->src[0])) {
         b->cursor = nir_before_instr(&intr->instr);
         nir_src_rewrite(&intr->src[0], nir_imm_int(b, 0));
         progress = true;
      }

      src = &intr->src[1];
   } else {
      return false;
   }

   nir_scalar s = nir_get_scalar(src->ssa, 0);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand)
      return progress;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar mask = nir_scalar_chase_alu_src(s, i);
      if (nir_scalar_is_const(mask) && nir_scalar_as_uint(mask) == 0xffff) {
         b->cursor = nir_before_instr(&intr->instr);
         nir_src_rewrite(src,
                         nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 1 - i)));
         return true;
      }
   }

   return progress;
}

/* The address of a texture or PBE descriptor, for libagx's descriptor crawls
 * (buffer offsets, sizes, texel addresses). G13's handle is a byte offset;
 * G15's counts 32 B entries, as agx_translate_bindless_handle hands it to the
 * texture and image instructions. */
static bool
lower_load_from_texture_handle(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   const struct agx_shader_key *key = data;

   if (intr->intrinsic != nir_intrinsic_load_from_texture_handle_agx)
      return false;

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);

   b->cursor = nir_instr_remove(&intr->instr);

   /* G15, a table base in registers (a wide index, the ray unit's any-hits:
    * hk_ray_user_lower_uniforms): the entry is the index's low 16 bits, as
    * the texture instructions read it, its high bits already in the base */
   if (handle->intrinsic == nir_intrinsic_bindless_image_base_agx) {
      nir_def *entry = nir_iand_imm(b, handle->src[0].ssa, 0xffff);
      nir_def_rewrite_uses(
         &intr->def, nir_iadd(b, handle->src[1].ssa,
                              nir_u2u64(b, nir_imul_imm(b, entry, 32))));
      return true;
   }

   nir_def *base = nir_load_preamble(b, 1, 64, nir_intrinsic_desc_set(handle));
   nir_def *offset = nir_u2u64(b, handle->src[0].ssa);

   /* AGX_G15_PRE=heap32: the entries' bytes in 32 bits, as the wide index's
    * (a table's offsets fit 32 bits: lower_wide_handle_g15), which the load
    * takes as its index (agx_nir_lower_address), not a 64-bit product added
    * to the base: a descriptor crawl's address was four instructions. For a
    * uniform handle only, whose crawl the preamble runs: in a main program
    * the 64-bit address serves the crawl's loads at once, where the 32-bit
    * index is added to each (the ray-tracing kernels' main +0.13 %). */
   if (key->dev.gpu_generation >= 15 &&
       (agx_g15_pre() & AGX_G15_PRE_HEAP32) &&
       !nir_src_is_divergent(&handle->src[0])) {
      nir_def *index = nir_u2u32(b, handle->src[0].ssa);
      offset = nir_u2u64(b, nir_imul_imm(b, index, 32));
   } else if (key->dev.gpu_generation >= 15) {
      offset = nir_imul_imm(b, offset, 32);
   }

   nir_def_rewrite_uses(&intr->def, nir_iadd(b, base, offset));
   return true;
}

static bool
lower_sink_address(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ro_sink_address_poly:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      return true;
   case nir_intrinsic_ro_to_rw_poly: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(
         &intr->def,
         nir_bcsel(b, nir_ieq_imm(b, intr->src[0].ssa, AGX_ZERO_PAGE_ADDRESS),
                   nir_imm_int64(b, AGX_SCRATCH_PAGE_ADDRESS),
                   intr->src[0].ssa));
      return true;
   }
   default:
      break;
   }

   return false;
}

static void
agx_remove_unreachable_block(agx_block *block)
{
   /* Delete the edges */
   agx_foreach_successor(block, succ) {
      unsigned block_idx = agx_predecessor_index(succ, block);

      /* Remove the corresponding predecessor from the successor */
      struct util_dynarray *blocks = &succ->predecessors;
      int remaining = agx_num_predecessors(succ) - (block_idx + 1);
      assert(remaining >= 0);

      memcpy(util_dynarray_element(blocks, agx_block *, block_idx),
             util_dynarray_element(blocks, agx_block *, block_idx + 1),
             remaining * sizeof(agx_block *));
      blocks->size -= sizeof(agx_block *);

      /* Remove the corresponding source from the phis */
      agx_foreach_phi_in_block(succ, phi) {
         assert(block_idx + 1 <= phi->nr_srcs);

         memcpy(phi->src + block_idx, phi->src + block_idx + 1,
                (phi->nr_srcs - (block_idx + 1)) * sizeof(phi->src[0]));

         phi->nr_srcs--;

         /* This might cause phis to become trivial. Lower 1-source phis to
          * moves and let copyprop take it from here.
          */
         if (phi->nr_srcs == 1) {
            /* What no read follows is a zero, as agx_emit_undef's */
            bool unread = phi->src[0].type == AGX_INDEX_UNDEF;

            phi->op = unread ? AGX_OPCODE_MOV_IMM : AGX_OPCODE_MOV;
            phi->nr_srcs -= unread;
         }
      }
   }

   /* Remove the successor from the predecessor. */
   block->successors[0] = NULL;
   block->successors[1] = NULL;

   /* Note: we do not remove the block itself, although it is now fully orphaned
    * in the control flow graph. We still need it in source order if it has any
    * pop_exec instructions, for a loop continue block.
    *
    * TODO: Is there a better way to handle this?
    *
    * Affects: dEQP-VK.graphicsfuzz.cov-matching-if-always-true-inside-loop
    */
}

/*
 * NIR sometimes contains unreachable blocks (e.g. due to infinite loops). These
 * blocks have no predecessors, but do have successors and can contribute to
 * phis. They are dead and do not need to be here. Further, they violate the IR
 * invariant:
 *
 *    Live-in sources are live-out in all predecessors.
 *
 * ...which RA depends on when handling live range splits. The simplest solution
 * is to simply delete these dead blocks. Fortunately, because they are
 * unreachable, this does not have any ill effects. Notably, this cannot
 * introduce critical edges.
 *
 * Deleting a block may cause a successor to become unreachable, so we use a
 * fixed-point algorithm to converge.
 */
static void
agx_remove_unreachable_blocks(agx_context *ctx)
{
   agx_block *start = agx_start_block(ctx);
   bool progress;

   do {
      progress = false;

      agx_foreach_block_safe(ctx, pred) {
         if (pred != start && agx_num_predecessors(pred) == 0 &&
             agx_num_successors(pred) > 0) {

            agx_remove_unreachable_block(pred);
            progress = true;
         }
      }
   } while (progress);
}

static bool
agx_should_dump(nir_shader *nir, unsigned agx_dbg_bit)
{
   return (agx_compiler_debug & agx_dbg_bit) &&
          !(nir->info.internal && !(agx_compiler_debug & AGX_DBG_INTERNAL));
}

#define AGX_PASS(shader, pass, ...)                                            \
   do {                                                                        \
      pass(shader, ##__VA_ARGS__);                                             \
      agx_validate(ctx, #pass);                                                \
   } while (0)

struct agx_again {
   /* What a compile asks of the next, 0 when its program stands */
   unsigned without;

   /* The threads the loop motion left, for the compile without it to beat */
   unsigned motion_threads;

   /* The halves left free of early reads, for a kernel that waits for rays to
    * have no stack */
   unsigned less;
};

/* A function's instructions, optimized, before its registers matter */
agx_context *
agx_translate_function(nir_shader *nir, nir_function_impl *impl,
                       struct agx_shader_key *key, struct agx_shader_info *out)
{
   nir_index_blocks(impl);
   nir_index_ssa_defs(impl);

   agx_context *ctx = rzalloc(NULL, agx_context);
   ctx->nir = nir;
   ctx->is_preamble = impl->function->is_preamble;
   ctx->out = out;
   ctx->key = key;
   ctx->stage = nir->info.stage;
   ctx->allocated_vec = _mesa_hash_table_u64_create(ctx);
   ctx->indexed_nir_blocks = rzalloc_array(ctx, agx_block *, impl->num_blocks);
   list_inithead(&ctx->blocks);

   if (ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble) {
      ctx->any_cf = key->fs.inside_sample_loop;
   }

   ctx->alloc = impl->ssa_alloc;
   emit_cf_list(ctx, &impl->body);
   agx_emit_phis_deferred(ctx);

   /* Index blocks now that we're done emitting so the order is consistent. Do
    * this before agx_remove_unreachable_blocks so we match NIR indexing. This
    * makes for easier debugging.
    */
   agx_foreach_block(ctx, block) {
      block->index = ctx->num_blocks++;
   }

   agx_remove_unreachable_blocks(ctx);

   /* Only allocate scratch if it's statically used, regardless of if the NIR
    * info claims otherwise.
    */
   if (ctx->any_scratch) {
      assert(!ctx->is_preamble && "preambles don't use scratch");
      ctx->scratch_size_B = align(nir->scratch_size, 16);
   }

   /* Stop the main shader or preamble shader after the exit block. For real
    * functions, we would return here.
    */
   if (!ctx->key->no_stop || ctx->is_preamble) {
      agx_block *last_block = list_last_entry(&ctx->blocks, agx_block, link);
      agx_builder _b = agx_init_builder(ctx, agx_after_block(last_block));
      agx_stop(&_b);
   }

   agx_validate(ctx, "IR translation");

   if (likely(!(agx_compiler_debug & AGX_DBG_NOOPT))) {
      /* Eliminate dead instructions before CSE to avoid silly scheduling */
      AGX_PASS(ctx, agx_dce, false);

      /* CSE before eliminating dead destinations so that subdivision is
       * optimized properly.
       */
      AGX_PASS(ctx, agx_opt_cse);

      /* After DCE, use counts are right so we can run the optimizer. */
      AGX_PASS(ctx, agx_optimizer_backward);
      AGX_PASS(ctx, agx_optimizer_forward);
      AGX_PASS(ctx, agx_opt_compact_constants);

      /* After inlining constants, promote what's left */
      if (key->promote_constants && !key->secondary &&
          !(agx_compiler_debug & AGX_DBG_NOPROMOTE)) {
         AGX_PASS(ctx, agx_opt_promote_constants);
      }
   }

   return ctx;
}

/* What a program that spills is to be compiled again without, 0 when the
 * spills are its own: first the early issue past its own tier, then the ray
 * unit's order, which a program may keep within that tier. */
unsigned
agx_without_to_fit(const agx_context *ctx)
{
   if (!(agx_g15_latency() & AGX_G15_LAT_FITSPILL))
      return 0;

   if (ctx->early_past_own)
      return AGX_WITHOUT_LOWER_TIER;

   return ctx->ray_ordered ? AGX_WITHOUT_RAY_ORDER : 0;
}

static unsigned
agx_compile_function_nir_impl(nir_shader *nir, nir_function_impl *impl,
                              struct agx_shader_key *key,
                              struct util_dynarray *binary,
                              struct agx_shader_info *out, unsigned without,
                              struct agx_again *again,
                              unsigned preamble_halfregs)
{
   agx_context *ctx = agx_translate_function(nir, impl, key, out);
   ctx->early_own_tier = without & AGX_WITHOUT_LOWER_TIER;
   ctx->ray_unordered = without & AGX_WITHOUT_RAY_ORDER;
   ctx->early_less = again ? again->less : 0;
   ctx->preamble_halfregs = preamble_halfregs;

   /* For correctness, lower uniform sources after copyprop (for correctness,
    * as copyprop creates uniform sources). To keep register pressure in
    * check, lower after CSE, since moves are cheaper than registers.
    */
   AGX_PASS(ctx, agx_lower_uniform_sources);

   /* RA correctness depends on DCE */
   AGX_PASS(ctx, agx_dce, true);

   /* The values the passes above left in loops, before the scheduler counts
    * the registers */
   if (ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
       likely(!(agx_compiler_debug & AGX_DBG_NOOPT)) &&
       (agx_g15_latency() & AGX_G15_LAT_LICM) && !(without & AGX_WITHOUT_MOTION))
      AGX_PASS(ctx, agx_opt_loop_motion);

   if (agx_should_dump(nir, AGX_DBG_SHADERS))
      agx_print_shader(ctx, stdout);

   if (likely(!(agx_compiler_debug & AGX_DBG_NOSCHED))) {
      AGX_PASS(ctx, agx_pressure_schedule);
   }

   if (agx_should_dump(nir, AGX_DBG_SHADERS))
      agx_print_shader(ctx, stdout);

   agx_move_preloads_off_held(ctx);

   /* After scheduling, which would move the uses it splits off */
   if (likely(!(agx_compiler_debug & AGX_DBG_NOOPT)))
      AGX_PASS(ctx, agx_opt_split_collect);

   agx_ra(ctx);
   if (ctx->ra_failed) {
      out->preamble_too_big = true;
      ralloc_free(ctx);
      return 0;
   }

   /* AGX_G15_LAT=fitspill: the early issue may take a program a tier or two
    * down (AGX_G15_TEX_BUDGET), but the allocator needs more than the
    * scheduler's estimate, and a program whose own pressure fits can then
    * spill: Cyberpunk 2077's G-buffer shader (8677a4a3) went to 175 halves
    * with 11 spills and 11 fills, 692 instructions, where within its tier it
    * takes 159 halves, no spill, 616 instructions (Apple's fc060c36: 156
    * halves, none). Such a program is compiled again within its own tier, as is
    * one that fits only without the spiller's registers (edge_temps).
    */
   bool spills = ctx->scratch_size_B > ctx->spill_base_B || ctx->edge_temps;

   if (again && spills && agx_without_to_fit(ctx)) {
      again->without = agx_without_to_fit(ctx);
      ralloc_free(ctx);
      return 0;
   }

   /* AGX_G15_LAT=licm keeps to the registers of the scheduler's count, and the
    * early issue or the allocator may still take the program to a lower tier
    * with the moved values held through the loop: four of Elden Ring's fragment
    * shaders, 95 to 111 halves. Fewer threads cost more than the loop saves, so
    * a program that might have had more is compiled without the motion, and
    * with it again when that has no more. One that spills goes without. */
   unsigned threads =
      agx_occupancy_for_register_count(ctx->max_reg).max_threads;

   if (again && ctx->motion_threads && !(without & AGX_KEEP_MOTION) &&
       (spills || threads < ctx->motion_threads)) {
      again->without = AGX_WITHOUT_MOTION;
      again->motion_threads = spills ? 0 : threads;
      ralloc_free(ctx);
      return 0;
   }

   if (again && (without & AGX_WITHOUT_MOTION) && again->motion_threads &&
       (spills || threads <= again->motion_threads)) {
      again->without = AGX_KEEP_MOTION;
      again->motion_threads = 0;
      ralloc_free(ctx);
      return 0;
   }

   /* AGX_G15_LAT=raylive: the registers that values remade behind a ray leave
    * free are filled with early reads, by the scheduler's count, which has
    * neither the allocator's reserve nor the holes behind vec3s: of Cyberpunk
    * 2077's reflections (9832 instructions) four such reads in flight took 4
    * halves too many. A stack slows every ray of the kernel (spec
    * ray-tracing.md), so one whose own order fits is ordered again with that
    * much less for them. */
   if (again && !again->less && ctx->out->ray_held && ctx->own_fits &&
       ctx->scratch_size_B > ctx->spill_base_B) {
      again->without = AGX_WITHOUT_STACK;
      again->less = MAX2(ctx->over_file, 4);
      ralloc_free(ctx);
      return 0;
   }

   agx_validate(ctx, "agx_ra");
   if (ctx->g15_tex_base) {
      agx_compute_postra_liveness(ctx);
      agx_lower_g15_tex_base(ctx);
   }
   agx_lower_64bit_postra(ctx);

   /* G15's thread-private stack needs no adjust: the entry program's specTPR
    * allocates it (agx3_stack_size) */
   if (ctx->scratch_size_B > 0 && ctx->key->dev.gpu_generation < 15) {
      /* Apple always allocate 40 more bytes in the entrypoint and align to 4. */
      uint64_t stack_size = align(DIV_ROUND_UP(ctx->scratch_size_B, 4) + 10, 4);

      assert(stack_size < INT16_MAX);

      agx_block *start_block = agx_start_block(ctx);
      agx_builder _b = agx_init_builder(ctx, agx_before_block(start_block));
      agx_stack_adjust(&_b, stack_size);

      /* If we're going to execute multiple times, make sure we clean up after
       * ourselves, else the hardware faults.
       */
      if (ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble &&
          ctx->key->fs.inside_sample_loop) {

         _b = agx_init_builder(ctx, agx_after_block(agx_end_block(ctx)));
         agx_stack_adjust(&_b, -stack_size);
      }

      if (ctx->is_preamble)
         out->preamble_scratch_size = stack_size;
      else
         out->scratch_size = stack_size;
   }

   if ((ctx->stage == MESA_SHADER_VERTEX ||
        ctx->stage == MESA_SHADER_TESS_EVAL) &&
       !impl->function->is_preamble && !ctx->key->secondary)
      agx_set_st_vary_final(ctx);

   /* G15: an else side of copies alone made before its if, so it goes */
   if (ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
       (agx_g15_cf() & AGX_G15_CF_ELSEC))
      agx_opt_else_copies(ctx);

   /* G15: a break's copies made before its if, so the if goes */
   if (ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
       (agx_g15_cf() & AGX_G15_CF_BRKCOPY))
      agx_opt_break_copies(ctx);

   /* G15: fills as early as their registers allow */
   if (ctx->key->dev.gpu_generation >= 15 &&
       (agx_g15_latency() & AGX_G15_LAT_FILLEARLY))
      agx_opt_hoist_fills(ctx);

   agx_insert_waits(ctx);
   agx_opt_empty_else(ctx);
   agx_opt_break_if(ctx);
   agx_opt_jmp_none(ctx);

   if (ctx->key->dev.gpu_generation >= 15 && (agx_g15_cf() & AGX_G15_CF_TAILIF))
      agx_opt_tail_ifs(ctx);

   if (ctx->any_quad_divergent_shuffle)
      agx_lower_divergent_shuffle(ctx);

   agx_lower_pseudo(ctx);

   if (ctx->is_preamble && ctx->key->dev.gpu_generation >= 15 &&
       (agx_g15_pre() & AGX_G15_PRE_UDST))
      agx_opt_uniform_dest_g15(ctx);

   /* Set last-use bits after lowering pseudo for best results. */
   agx_opt_register_cache(ctx);

   if (agx_should_dump(nir, AGX_DBG_SHADERS))
      agx_print_shader(ctx, stdout);

   /* Upload constants before the binary instead after to reduce the chance they
    * get prefetched into the i-cache, when we want them only in the d-cache.
    * Also helps fill the padding space for small preambles.
    */
   if (ctx->out->rodata.size_16 && !impl->function->is_preamble) {
      ctx->out->rodata.offset = agx_pad_binary(binary, 4);
      unsigned size_16 = ctx->out->rodata.size_16;

      uint16_t *ro = util_dynarray_grow(binary, uint16_t, size_16);
      memcpy(ro, ctx->rodata, size_16 * 2);

      /* The code names them by their uniform alone */
      if (agx_should_dump(nir, AGX_DBG_SHADERS)) {
         printf("constants: %u", (unsigned)ctx->out->rodata.base_uniform);
         for (unsigned i = 0; i < size_16; ++i)
            printf(" %x", (unsigned)((const uint16_t *)ctx->rodata)[i]);
         printf("\n");
      }
   }

   unsigned offset = agx_pad_binary(binary, AGX_CODE_ALIGN);
   agx_pack_binary(ctx, binary);

   unsigned nr_gprs = ctx->max_reg + 1;

   /* If the preamble uses scratch (due to spilling), we need to set maximal
    * GPRs. Do it here so the driver doesn't have to worry about it.
    */
   if (impl->function->is_preamble)
      out->nr_preamble_gprs = ctx->scratch_size_B ? 256 : nr_gprs;
   else
      out->nr_gprs = nr_gprs;

   if (impl->function->is_preamble) {
      uint32_t instrs = 0;
      agx_foreach_instr_global(ctx, I) {
         instrs++;
      }

      ctx->out->stats.preamble_inst = instrs;
   } else {
      agx_calc_stats(ctx, binary->size, &ctx->out->stats);
   }

   /*
    * Disassemble if the environment variable is set. Also disassemble to
    * /dev/null in debug builds as a smoke test - a legally encoded shader
    * should not hit any disassembler errors.
    */
   bool dump_shaders = agx_should_dump(nir, AGX_DBG_SHADERS);
   FILE *fp = dump_shaders ? stdout : NULL;
#ifndef NDEBUG
   /* A sandbox may refuse /dev/null (Chromium's GPU process): no self-test
    * there, where the disassembler would print to NULL
    */
   if (!dump_shaders)
      fp = fopen("/dev/null", "w");
   bool selftest = !dump_shaders && fp;
#else
   bool selftest = false;
#endif

   if (fp) {
      bool g15 = key->dev.gpu_generation >= 15;
      bool errors = g15 ? agx3_disassemble(binary->data + offset,
                                           binary->size - offset, fp)
                        : agx2_disassemble(binary->data + offset,
                                           binary->size - offset, fp);

      if (errors) {
         /* In a self-test, disassemble again to get something the user can look
          * at to figure out what went wrong.
          */
         if (selftest && g15) {
            agx3_disassemble(binary->data + offset, binary->size - offset,
                             stderr);
         } else if (selftest) {
            agx2_disassemble(binary->data + offset, binary->size - offset,
                             stderr);
         }

         UNREACHABLE("Disassembly error hit.");
      }

      if (selftest) {
         fclose(fp);
      }
   }

   ralloc_free(ctx);
   return offset;
}

/* Preprocess NIR independent of shader state */
/*
 * AGX_G15_CF=arrsel: a load of a local array of 8 elements or fewer at a
 * computed index is a select tree of its elements' direct loads, each node
 * one cmpsel after agx_nir_fuse_selects, as Apple's code has it (Cyberpunk
 * 2077's G-buffer vertex code, three a four-entry lookup). An if-ladder
 * (nir_lower_indirect_derefs_to_if_else_trees, which takes the rest) lets the
 * elements' computations sink into its sides, which peephole_select then no
 * longer flattens. Out of bounds, the ladder's choice: the first or last
 * element.
 */
static nir_def *select_tree_load(nir_builder *b, nir_intrinsic_instr *orig,
                                 nir_deref_instr *parent,
                                 nir_deref_instr **path);

static nir_def *
select_tree(nir_builder *b, nir_intrinsic_instr *orig, nir_deref_instr *parent,
            nir_deref_instr **path, int start, int end)
{
   if (start == end - 1) {
      return select_tree_load(
         b, orig, nir_build_deref_array_imm(b, parent, start), path + 1);
   }

   int mid = start + (end - start) / 2;
   nir_def *lo = select_tree(b, orig, parent, path, start, mid);
   nir_def *hi = select_tree(b, orig, parent, path, mid, end);
   return nir_bcsel(b, nir_ilt_imm(b, (*path)->arr.index.ssa, mid), lo, hi);
}

static nir_def *
select_tree_load(nir_builder *b, nir_intrinsic_instr *orig,
                 nir_deref_instr *parent, nir_deref_instr **path)
{
   for (; *path; path++) {
      nir_deref_instr *d = *path;
      if (d->deref_type == nir_deref_type_array &&
          !nir_src_is_const(d->arr.index))
         return select_tree(b, orig, parent, path, 0,
                            glsl_get_length(parent->type));

      parent = nir_build_deref_follower(b, parent, d);
   }

   return nir_load_deref_with_access(b, parent, nir_intrinsic_access(orig));
}

static bool
lower_short_array_loads(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is_one_of(deref,
                                 nir_var_function_temp | nir_var_shader_temp))
      return false;

   unsigned len = 1;
   bool indirect = false;
   for (nir_deref_instr *d = deref; d->deref_type != nir_deref_type_var;) {
      nir_deref_instr *p = nir_deref_instr_parent(d);
      if (!p)
         return false;

      if (d->deref_type == nir_deref_type_array &&
          !nir_src_is_const(d->arr.index)) {
         /* a cooperative matrix's elements, as the ladder leaves them */
         if (glsl_type_is_cmat(p->type))
            return false;

         len *= glsl_get_length(p->type);
         indirect = true;
      }

      d = p;
   }

   if (!indirect || len > 8)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_path path;
   nir_deref_path_init(&path, deref, NULL);
   nir_def *v = select_tree_load(b, intr, path.path[0], &path.path[1]);
   nir_deref_path_finish(&path);
   nir_def_replace(&intr->def, v);
   return true;
}

bool
agx_preprocess_nir_for(nir_shader *nir, unsigned gpu_generation)
{
   if (!nir)
      return false;

   bool turns = false;

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   /* Lower large arrays to scratch and small arrays to csel */
   NIR_PASS(_, nir, nir_lower_vars_to_scratch, 256,
            glsl_get_natural_size_align_bytes, glsl_get_word_size_align_bytes);
   if (agx_g15_cf() & AGX_G15_CF_ARRSEL)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_short_array_loads,
               nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, ~0);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, agx_nir_lower_frag_sidefx);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   }

   /* Clean up deref gunk after lowering I/O */
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_alu);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);
   NIR_PASS(_, nir, nir_shader_alu_pass, agx_lower_sincos,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, agx_lower_front_face,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, agx_nir_lower_subgroups, false);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   /* After lowering, run through the standard suite of NIR optimizations. We
    * will run through the loop later, once we have the shader key, but if we
    * run now, that run will ideally be almost a no-op.
    */
   agx_optimize_loop_nir(nir);

   /* Before anything asks whether a handle or an index is the subgroup's */
   if (gpu_generation >= 15 && (agx_g15_latency() & AGX_G15_LAT_TURNS)) {
      NIR_PASS(turns, nir, agx_nir_opt_turns);

      if (turns)
         agx_optimize_loop_nir(nir);
   }

   /* Lower idiv after an optimization loop so we can constant fold more before
    * nir_opt_idiv_const.
    */
   NIR_PASS(_, nir, nir_opt_idiv_const, 16);

   nir_lower_idiv_options idiv_options = {
      .allow_fp16 = true,
      .fp32_udiv_correction = true,
   };

   NIR_PASS(_, nir, nir_lower_idiv, &idiv_options);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   /* We're lowered away all variables. Remove them all for smaller shaders. */
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_all, NULL);
   nir->info.io_lowered = true;

   /* Move before lowering */
   nir_move_options move_all = nir_move_const_undef | nir_move_load_ubo |
                               nir_move_load_input | nir_move_load_frag_coord |
                               nir_move_comparisons | nir_move_copies |
                               nir_move_load_ssbo | nir_move_alu;

   NIR_PASS(_, nir, nir_opt_sink, move_all);
   NIR_PASS(_, nir, nir_opt_move, move_all);
   NIR_PASS(_, nir, agx_nir_lower_shared_bitsize);

   return turns;
}

void
agx_preprocess_nir(nir_shader *nir)
{
   agx_preprocess_nir_for(nir, 0);
}

/* AGX_G15_LAT=tgidx: a threadgroup address u2u16(c << k) (k 1-4: an ishl,
 * or an imadshl_agx whose product is zero) becomes ishl(u2u16(c), k), which
 * agx_local_index takes as the instruction's index and shift, as Apple's G15
 * code addresses threadgroup memory (D3DMetal's Cyberpunk 2077 kernels:
 * `threadgroup_load 5, i32, x, r7, u30l, ^r2h, lsl 2, 0`, the shift 2, 3 or 4
 * whatever the width; its base a uniform, ours zero). The u2u16 is made
 * where the 16-bit address was, so it lives as that did: c's own 32 bits held
 * instead took one of the corpus's kernels from 159 to 183 halves, and one
 * made right after c lengthened the copies' lives in the spilling kernels.
 * The 16-bit address wraps where the shifted index may not: the two differ
 * only past 64 KiB, outside every threadgroup allocation. Last before the
 * backend, so that no pass folds the shift back. */
static bool
agx_nir_shared_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   nir_src *offset = nir_get_io_offset_src(intr);
   nir_alu_instr *cvt = nir_src_as_alu(*offset);
   if (!cvt || cvt->op != nir_op_u2u16 || cvt->def.num_components != 1 ||
       nir_src_bit_size(cvt->src[0].src) != 32)
      return false;

   nir_alu_instr *a = nir_src_as_alu(cvt->src[0].src);
   if (!a || a->def.num_components != 1)
      return false;

   nir_alu_src *c;
   unsigned k;
   if (a->op == nir_op_ishl && nir_src_is_const(a->src[1].src)) {
      c = &a->src[0];
      k = nir_alu_src_as_uint(a->src[1]) & 31;
   } else if (a->op == nir_op_imadshl_agx &&
              nir_src_is_const(a->src[3].src) &&
              ((nir_src_is_const(a->src[0].src) &&
                nir_alu_src_as_uint(a->src[0]) == 0) ||
               (nir_src_is_const(a->src[1].src) &&
                nir_alu_src_as_uint(a->src[1]) == 0))) {
      c = &a->src[2];
      k = nir_alu_src_as_uint(a->src[3]);
   } else {
      return false;
   }

   if (k < 1 || k > 4 || c->src.ssa->bit_size != 32)
      return false;

   /* where the 16-bit address was, once for all of its accesses */
   struct hash_table *made = data;
   struct hash_entry *he = _mesa_hash_table_search(made, cvt);
   nir_def *addr;
   if (he) {
      addr = he->data;
   } else {
      b->cursor = nir_before_instr(&cvt->instr);
      addr = nir_ishl_imm(
         b, nir_u2u16(b, nir_channel(b, c->src.ssa, c->swizzle[0])), k);
      _mesa_hash_table_insert(made, cvt, addr);
   }

   nir_src_rewrite(offset, addr);
   return true;
}

static bool
lower_printf_buffer(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *_)
{
   uint64_t value = 0;
   if (intr->intrinsic == nir_intrinsic_load_printf_buffer_address)
      value = LIBAGX_PRINTF_BUFFER_ADDRESS;
   else if (intr->intrinsic == nir_intrinsic_load_printf_buffer_size)
      value = LIBAGX_PRINTF_BUFFER_SIZE;
   else
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, value, intr->def.bit_size));
   return true;
}

/* A function's code appended to BINARY, its offset returned. A main program
 * that AGX_G15_LAT=fitspill or licm compiles again starts from the same NIR and
 * the info as it was, so an attempt leaves nothing behind.
 */
static unsigned
agx_compile_function_nir(nir_shader *nir, nir_function_impl *impl,
                         struct agx_shader_key *key,
                         struct util_dynarray *binary,
                         struct agx_shader_info *out)
{
   bool g15 = key->dev.gpu_generation >= 15 && !impl->function->is_preamble;
   struct agx_shader_info before = *out;
   struct agx_again again = {0};
   unsigned offset, without = 0, with_motion = 0;

   /* Each cause asks once at most, but fitspill's two once with the loop motion
    * and once without, where the early issue may fit: eight compiles at most */
   do {
      *out = before;
      again.without = 0;
      offset = agx_compile_function_nir_impl(nir, impl, key, binary, out,
                                             without, g15 ? &again : NULL, 0);
      assert(!(again.without & without));

      if (again.without == AGX_WITHOUT_MOTION) {
         with_motion = without;
         without = 0;
      } else if (again.without == AGX_KEEP_MOTION) {
         without = with_motion;
      }

      without |= again.without;
   } while (again.without);

   /* AGX_G15_LAT=pretry: a preamble cannot spill, and one the allocator
    * cannot fit was dropped whole, its work moved into the main program. The
    * level schedule keeps its reads under 152 halves by its own count, but
    * the allocator's vectors leave holes. Five of Cyberpunk 2077's compute
    * kernels lost their preambles so (one 898 instructions and 21:56 spills
    * without, 613 and none with), and with the vector loads narrowed
    * (AGX_G15_LAT=shrink) 42 of its lighting fragment shaders too (4,412
    * instructions and 288:289 spills against 3,645 and 132:104). Scheduled
    * again with less of the file, the preamble stays.
    */
   if (key->dev.gpu_generation >= 15 && impl->function->is_preamble &&
       (agx_g15_latency() & AGX_G15_LAT_PRETRY)) {
      static const unsigned halfregs[] = {120, 88};

      for (unsigned i = 0; i < ARRAY_SIZE(halfregs) && out->preamble_too_big;
           ++i) {
         *out = before;
         offset = agx_compile_function_nir_impl(nir, impl, key, binary, out, 0,
                                                NULL, halfregs[i]);
      }
   }

   return offset;
}

/* Whether a compute shader reads nothing of how its launch groups its
 * invocations: no workgroup, local or subgroup position, threadgroup memory,
 * barrier, subgroup or quad operation. Asked of the final NIR: what the
 * lowering folded by the application's workgroup size stays right, since the
 * application still sees that size, and what it added (a lock's index by the
 * workgroup) is seen. The order of its invocations' writes and atomics is
 * unspecified with either grouping.
 *
 * With positions, it may read the workgroup's and the local position, which
 * agx_nir_lower_group_ids makes from the invocation's in the grid. */
static bool
agx_cs_any_workgroup_size(nir_shader *nir, bool positions)
{
   if (nir->info.shared_size || nir->info.workgroup_size_variable ||
       nir->info.uses_control_barrier || nir->info.uses_memory_barrier ||
       nir->info.uses_wide_subgroup_intrinsics ||
       nir->info.derivative_group != DERIVATIVE_GROUP_NONE ||
       nir->info.cs.image_block_size_per_thread_agx)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr)))
               return false;

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP) ||
                nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_QUADGROUP))
               return false;

            switch (intr->intrinsic) {
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_local_invocation_id:
            case nir_intrinsic_load_local_invocation_index:
               if (!positions)
                  return false;
               break;
            case nir_intrinsic_load_workgroup_size:
            case nir_intrinsic_load_num_subgroups:
            case nir_intrinsic_load_subgroup_id:
            case nir_intrinsic_load_subgroup_invocation:
            case nir_intrinsic_load_subgroup_eq_mask:
            case nir_intrinsic_load_subgroup_ge_mask:
            case nir_intrinsic_load_subgroup_gt_mask:
            case nir_intrinsic_load_subgroup_le_mask:
            case nir_intrinsic_load_subgroup_lt_mask:
            /* What the subgroup operations became, which carry no semantic */
            case nir_intrinsic_load_active_subgroup_invocation_agx:
            case nir_intrinsic_load_active_subgroup_count_agx:
            case nir_intrinsic_quad_ballot_agx:
            case nir_intrinsic_simd_shuffle_up_agx:
            case nir_intrinsic_simd_shuffle_down_agx:
            case nir_intrinsic_barrier:
               return false;
            default:
               break;
            }
         }
      }
   }

   return true;
}

static bool
lower_group_ids(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   const uint16_t *size = b->shader->info.workgroup_size;

   if (intr->intrinsic != nir_intrinsic_load_workgroup_id &&
       intr->intrinsic != nir_intrinsic_load_local_invocation_id &&
       intr->intrinsic != nir_intrinsic_load_local_invocation_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *group[3], *local[3];

   for (unsigned i = 0; i < 3; ++i) {
      nir_def *chan = nir_channel(b, id, i);
      group[i] = nir_ushr_imm(b, chan, util_logbase2(size[i]));
      local[i] = nir_iand_imm(b, chan, size[i] - 1);
   }

   nir_def *repl;
   if (intr->intrinsic == nir_intrinsic_load_workgroup_id) {
      repl = nir_vec(b, group, 3);
   } else if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
      repl = nir_vec(b, local, 3);
   } else {
      repl = nir_iadd(b, nir_imul_imm(b, local[2], size[0] * size[1]),
                      nir_iadd(b, nir_imul_imm(b, local[1], size[0]),
                               local[0]));
   }

   nir_def_replace(&intr->def, nir_u2uN(b, repl, intr->def.bit_size));
   return true;
}

/*
 * A shader that works through a list of screen tiles reads the tile's index
 * from its workgroup's position, which alone would keep the application's
 * grouping. The launch's grid counts invocations whatever their grouping, so
 * the position in it gives the workgroup's and the local one, a shift and a
 * mask where the application's size is a power of two. Only for a shader that
 * reads textures: what another grouping gains is their cache's
 * (hk_launch_workgroup).
 *
 * No load of a position follows that is not of the grid's, so the final NIR
 * passes agx_cs_any_workgroup_size.
 */
bool
agx_nir_lower_group_ids(nir_shader *nir)
{
   const uint16_t *size = nir->info.workgroup_size;
   bool tex = false;

   if (nir->info.internal || !util_is_power_of_two_nonzero(size[0]) ||
       !util_is_power_of_two_nonzero(size[1]) ||
       !util_is_power_of_two_nonzero(size[2]) ||
       !agx_cs_any_workgroup_size(nir, true))
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            tex |= instr->type == nir_instr_type_tex;
      }
   }

   return tex && nir_shader_intrinsics_pass(nir, lower_group_ids,
                                            nir_metadata_control_flow, NULL);
}

static unsigned
agx_loop_gathers(nir_shader *nir, bool *reads)
{
   unsigned gathers = 0;
   *reads = false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *node = block->cf_node.parent;
         while (node && node->type != nir_cf_node_loop)
            node = node->parent;

         if (!node)
            continue;

         nir_foreach_instr(instr, block) {
            *reads |= instr->type == nir_instr_type_tex;
            gathers += instr->type == nir_instr_type_tex &&
                       nir_instr_as_tex(instr)->op == nir_texop_tg4;
         }
      }
   }

   return gathers;
}

/* AGX_G15_LAT=raylive: a client's rays gained nothing below 16 half registers
 * held, and 15 to 20 % from 80 to 16; what lies between is not measured */
#define AGX_G15_LEAST_HELD 32

/* and the instructions under which a program that it changed is always compared
 * with the one without it (agx_compile_shader_nir) */
#define AGX_G15_SHORT_RAYS 14000

static void
agx_compile_shader_nir_impl(nir_shader *nir, struct agx_shader_key *key,
                            struct agx_shader_part *out, bool no_preamble,
                            bool *remade, bool *ahead, unsigned *records)
{
   agx_compiler_debug = agx_get_compiler_debug();
   struct agx_shader_info *info = &out->info;

   struct util_dynarray binary = UTIL_DYNARRAY_INIT;

   memset(out, 0, sizeof *out);

   assert(nir->info.io_lowered &&
          "agx_preprocess_nir is called first, then the shader is specalized,"
          "then the specialized shader is compiled");

   /* If required, tag writes will be enabled by instruction selection */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      info->tag_write_disable = !nir->info.writes_memory;
      info->writes_memory = nir->info.writes_memory;
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_printf_buffer,
            nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, nir_lower_frag_coord_to_pixel_coord);

   if (key->dev.gpu_generation >= 15 && (agx_g15_cf() & AGX_G15_CF_GROUPID) &&
       nir->info.stage == MESA_SHADER_COMPUTE && !key->ray_program)
      NIR_PASS(_, nir, agx_nir_lower_group_ids);

   /* G15: a compute loop spinning on memory yields, as Apple's do */
   if (key->dev.gpu_generation >= 15 &&
       mesa_shader_stage_is_compute(nir->info.stage) && !key->ray_program)
      NIR_PASS(_, nir, agx_nir_insert_yields);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   /* G15's tile accesses move raw data. A multisampled fragment program's
    * stores write the covered samples only, the background program's too, as
    * Apple's (sr66 at 2 and 4 samples): under an opaque draw whose tile words
    * are marked the hardware hides the background in the samples the draw
    * covers, and a background storing every sample would overwrite them. */
   if (key->dev.gpu_generation >= 15)
      NIR_PASS(
         _, nir, agx_nir_lower_tile_raw,
         nir->info.stage == MESA_SHADER_FRAGMENT ? key->fs.nr_samples : 0);

   if (key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_load_format_g15,
               nir_metadata_control_flow, NULL);

   if (key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex_min_lod_g15,
               nir_metadata_control_flow, NULL);

   if (key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex_lod_g15,
               nir_metadata_control_flow, NULL);

   /* The application's derivatives and those of the passes above */
   if (key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, agx_nir_opt_position_derivs);

   if (key->dev.gpu_generation >= 15 &&
       (nir->info.stage != MESA_SHADER_FRAGMENT ||
        (agx_compiler_debug & AGX_DBG_NODFDX)))
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_derivatives_g15,
               nir_metadata_control_flow, NULL);

   /* The generic preprocessing left the reductions and scans G13 has */
   if (key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, agx_nir_lower_subgroups, true);

   if (key->dev.gpu_generation >= 15 && !(agx_g15_latency() & AGX_G15_LAT_SHFL))
      NIR_PASS(_, nir, nir_shader_alu_pass, lower_interleave_g15,
               nir_metadata_control_flow, NULL);

   if (key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, agx_nir_lower_ffma32_exact_g15);

   /* What NIR's own lowering left (hk_get_nir_options) */
   NIR_PASS(info->byte_dots, nir, agx_nir_lower_dot8);

   if (key->dev.gpu_generation >= 15 && (agx_g15_unpack() & AGX_G15_UNPACK_SAD))
      NIR_PASS(info->byte_sads, nir, agx_nir_lower_sad);

   if (key->dev.gpu_generation < 15 || !(agx_g15_unpack() & AGX_G15_UNPACK_F32))
      NIR_PASS(_, nir, nir_shader_alu_pass, lower_unpack_unorm_4x8,
               nir_metadata_control_flow, NULL);

   if (key->dev.gpu_generation < 15 || !(agx_g15_unpack() & AGX_G15_UNPACK_VTX))
      NIR_PASS(_, nir, nir_shader_alu_pass, lower_unpack_2x16,
               nir_metadata_control_flow, NULL);

   /* Late sysval lowering creates large loads. Load lowering creates unpacks */
   nir_lower_mem_access_bit_sizes_options lower_mem_access_options = {
      .modes = nir_var_mem_ssbo | nir_var_mem_constant |
               nir_var_mem_task_payload | nir_var_shader_temp |
               nir_var_function_temp | nir_var_mem_global | nir_var_mem_shared,
      .callback = mem_access_size_align_cb,
      .cb_data = &key->dev.gpu_generation,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &lower_mem_access_options);

   /* Optimize scratch access for silly internal CL shaders. A vertex prolog's
    * scratch is the main shader's stack, read there (agx_nir_vs_prolog).
    */
   bool vs_prolog_stack = key->secondary &&
                          nir->info.stage == MESA_SHADER_VERTEX &&
                          nir->scratch_size;

   if (nir->info.internal && !vs_prolog_stack) {
      NIR_PASS(_, nir, nir_lower_scratch_to_var);
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 256,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, ~0);
   }

   /* Cleanup 8-bit math before lowering */
   struct set *skip = _mesa_pointer_set_create(NULL);
   bool progress;
   do {
      progress = false;

      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dce);
   } while (progress);
   _mesa_set_destroy(skip, NULL);

   NIR_PASS(_, nir, nir_lower_bit_size, lower_bit_size_callback, NULL);

   /* Late blend lowering creates vectors */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);

   /* Late VBO lowering creates constant udiv instructions */
   NIR_PASS(_, nir, nir_opt_idiv_const, 16);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* Its texels are exact where the hardware's unpack stays one */
   if (key->dev.gpu_generation >= 15 &&
       (agx_g15_texops() & AGX_G15_TEXOPS_BYADDR) &&
       !nir->options->lower_unpack_unorm_2x16)
      NIR_PASS(_, nir, agx_nir_read_texels, key->dev.soft_fault);

   /* heap32 asks whether a handle is uniform */
   if (key->dev.gpu_generation >= 15 && (agx_g15_pre() & AGX_G15_PRE_HEAP32))
      nir_divergence_analysis(nir);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_load_from_texture_handle,
            nir_metadata_control_flow, key);

   if (key->dev.gpu_generation >= 15) {
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
      NIR_PASS(_, nir, nir_shader_instructions_pass,
               lower_wide_texture_index_g15, nir_metadata_control_flow,
               range_ht);
      _mesa_hash_table_destroy(range_ht, NULL);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, drop_texture_index_mask_g15,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_sink_address,
            nir_metadata_control_flow, NULL);

   info->push_count = key->reserved_preamble;
   info->record_loops = 0;
   info->loop_bases = 0;
   info->bases_in_place = 0;
   info->interleaves = 0;
   info->helpers_end_active = false;
   info->helpers_end_grad = false;
   info->helpers_end_pop = false;
   bool preamble = !key->secondary && !no_preamble;
   unsigned mem_offsets = 0;
   unsigned tested = 0;
   agx_optimize_nir(
      nir, key->dev.soft_fault, preamble ? &info->push_count : NULL,
      (!preamble || !key->promote_textures) ? NULL : &info->texture_state_count,
      (!preamble || !key->promote_textures) ? NULL : &info->sampler_state_count,
      key->dev.gpu_generation >= 15, agx_agrees_on_position(nir, key),
      key->rt_kernel, ahead, records, &mem_offsets, &tested);
   info->tested_reads = MIN2(tested, 255);

   info->mem_offsets = MIN2(mem_offsets, UINT8_MAX);
   if (*records)
      info->record_loops = agx_nir_count_cold(nir);

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->dev.gpu_generation >= 15 && agx_one_sample_g15(key)) {
      bool narrowed = false;
      NIR_PASS(narrowed, nir, nir_shader_intrinsics_pass,
               agx_nir_narrow_live_g15, nir_metadata_control_flow, NULL);

      if (narrowed)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      info->varyings.fs.nr_cf = key->fs.cf_base;
      assign_coefficient_regs(nir, &info->varyings.fs);
   }

   /* Last: the optimizations sink the tile loads to their readers */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->dev.gpu_generation >= 15)
      NIR_PASS(_, nir, agx_nir_hoist_tile_loads_g15);

   if (key->dev.gpu_generation >= 15 &&
       (agx_g15_latency() & AGX_G15_LAT_TGIDX)) {
      struct hash_table *made = _mesa_pointer_hash_table_create(NULL);
      bool idx = false;
      NIR_PASS(idx, nir, nir_shader_intrinsics_pass, agx_nir_shared_index,
               nir_metadata_control_flow, made);
      _mesa_hash_table_destroy(made, NULL);
      if (idx)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Behind every pass that merges equal values. remade: NULL, not at all;
    * else set where it changes anything, and left as it was where not. */
   if (remade) {
      bool progress = false;
      NIR_PASS(progress, nir, agx_nir_remake_past_rays, AGX_G15_LEAST_HELD,
               &info->ray_held, &info->ray_left);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_dce);
         *remade = true;
      }
   }

   /* The passes that move reads out of their ifs are done */
   if (agx_marks_unread_phis(key))
      agx_nir_mark_unread_phis(nir);

   if (agx_should_dump(nir, AGX_DBG_SHADERS))
      nir_print_shader(nir, stdout);

   info->local_size = nir->info.shared_size;

   nir_foreach_function_with_impl(func, impl, nir) {
      unsigned offset =
         agx_compile_function_nir(nir, impl, key, &binary, &out->info);

      if (info->preamble_too_big) {
         util_dynarray_fini(&binary);
         return;
      }

      if (func->is_preamble) {
         info->preamble_offset = offset;
         info->has_preamble = true;
      } else if (func->is_entrypoint) {
         info->main_offset = offset;
         info->main_size = binary.size - offset;
      } else {
         UNREACHABLE("General functions not yet supported");
      }
   }

   /* G15's entry program copies a short preamble at every draw and branches
    * to a long one (agx_esl.c): find its stop once
    */
   if (info->has_preamble && key->dev.gpu_generation >= 15) {
      int stop =
         agx3_stop_offset((uint8_t *)binary.data + info->preamble_offset,
                          binary.size - info->preamble_offset);
      info->preamble_size = MAX2(stop, 0);
   }

   info->stage = nir->info.stage;

   /* Check these outside the stage check since nir->info.stage is the hardware
    * stage and these are read in the vertex *software* stage.
    */
   info->uses_draw_id =
      BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_DRAW_ID);

   info->uses_base_param =
      BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FIRST_VERTEX) ||
      BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_BASE_VERTEX) ||
      BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_BASE_INSTANCE);

   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_TESS_EVAL) {
      info->nonzero_viewport = nir->info.outputs_written & VARYING_BIT_VIEWPORT;

      info->writes_layer_viewport =
         nir->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT);

   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* G15 merges where the quad reads are exact (agx_fs_quad_reads), and
       * where they are derivatives or subgroup operations at the linker's word
       * (Metal's rule: Apple's compiler disables merging for none of them)
       */
      bool wide = nir->info.uses_wide_subgroup_intrinsics;
      unsigned quad_reads = AGX_QUAD_READS_EXACT;
      if (nir->info.fs.require_full_quads)
         quad_reads = AGX_QUAD_READS_QUAD;
      else if (key->dev.gpu_generation >= 15)
         /* Asked of every shader: a quad vote is lowered to quad_ballot_agx,
          * which does not set needs_coarse_quad_helper_invocations */
         quad_reads = agx_fs_quad_reads(nir);
      else if (nir->info.fs.needs_coarse_quad_helper_invocations || wide)
         quad_reads = AGX_QUAD_READS_QUAD;

      info->disable_tri_merging_derivatives =
         quad_reads & AGX_QUAD_READS_DERIVATIVES;
      info->disable_tri_merging_subgroups =
         wide || (quad_reads & AGX_QUAD_READS_SUBGROUP);

      /* Apple's compiler disables merging for barycentric coordinates */
      info->disable_tri_merging =
         (quad_reads & AGX_QUAD_READS_QUAD) || nir->info.writes_memory ||
         agx_fs_reads_vertices(&info->varyings.fs);

      /* G15: a merged pair shades a pixel holding samples of both triangles
       * once, with the first triangle's flat inputs, so a strip's seams lose
       * their antialiasing. Apple's compiler disables merging for a flat input
       * at more than one sample (getDisableTriangleMerging, AGXCompilerCore
       * 27.2 0x229425858); the sample count is known at link time.
       */
      info->disable_tri_merging_msaa =
         key->dev.gpu_generation >= 15 && agx_fs_reads_flat(&info->varyings.fs);

      /* G15: a merged pair of a strip's or fan's triangles projects a
       * perspective input iterated at a sample, the centroid or an offset
       * wrong (dEQP-VK's barycentric weights cases, whose reference
       * pipelines interpolate so, pass whole without merging) */
      if (key->dev.gpu_generation >= 15 && agx_g15_projects_off_centre(nir))
         info->disable_tri_merging = true;

      /* Writing the sample mask requires tag writes */
      info->tag_write_disable &= !info->writes_sample_mask;

      /* Report a canonical depth layout. This happens at the end because the
       * sample mask lowering affects it.
       */
      enum gl_frag_depth_layout layout = nir->info.fs.depth_layout;

      /* Side effects happen whether the late tests pass or not, so the hardware
       * may drop no fragment by its depth before the shading
       */
      if (nir->info.writes_memory && !nir->info.fs.early_fragment_tests)
         info->depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      else if (!(nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)))
         info->depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
      else if (layout == FRAG_DEPTH_LAYOUT_NONE)
         info->depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      else
         info->depth_layout = layout;

      info->reads_tib = nir->info.fs.uses_fbfetch_output;
      info->early_fragment_tests = nir->info.fs.early_fragment_tests;
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      info->imageblock_stride = nir->info.cs.image_block_size_per_thread_agx;

      for (unsigned i = 0; i < 3; ++i) {
         info->workgroup_size[i] = nir->info.workgroup_size[i];
      }

      info->any_workgroup_size = agx_cs_any_workgroup_size(nir, false);
      info->loop_gathers = MIN2(agx_loop_gathers(nir, &info->loop_reads), UINT8_MAX);
   }

   /* The dynarray grows geometrically, so the capacity can be nearly twice the
    * binary. The binary is kept around for the lifetime of the shader (for
    * linking and for the pipeline cache), do not hold on to the slack.
    */
   util_dynarray_trim(&binary);

   out->binary = binary.data;
   info->binary_size = binary.size;
}

/* AGX_G15_CF=ahead: a read moved over an if holds its registers across it. That
 * is worth a step of the occupancy table: Cyberpunk 2077's ray-traced denoiser
 * 886 runs 14 % faster at 832 threads with its next tap's reads ahead than at
 * 1,024 without, while every tap's reads at the top, at 576, gave 5 % (the
 * 5365-taps client). A program that spills more for it is compiled without.
 *
 * Only one that spills is compiled again to know. Of 211 programs of Cyberpunk
 * 2077 and Elden Ring that did not, none had spilled without the rule either,
 * and what an if may take (MAX_HALVES) kept each over three quarters of its
 * threads. None can fall under half the most: the register file ends at 188
 * halves (AGX_G15_MAX_HALFREGS), 512 threads. nir: the shader as it came,
 * consumed. Returns whether the reads stay ahead.
 */
static bool
agx_keep_reads_ahead(nir_shader *nir, struct agx_shader_key *key,
                     struct agx_shader_part *out, bool no_preamble,
                     bool *remade, unsigned records)
{
   const struct agx2_stats *with = &out->info.stats;

   if (!(with->spills + with->fills))
      return true;

   struct agx_shader_part part;
   const struct agx2_stats *without = &part.info.stats;
   bool ahead = false;
   agx_compile_shader_nir_impl(nir, key, &part, no_preamble, remade, &ahead,
                               &records);

   /* The preamble is made before the reads move */
   assert(!part.info.preamble_too_big);

   /* More spills may fit in the same scratch, whose size is rounded */
   bool keep = with->scratch <= without->scratch &&
               with->spills + with->fills <= without->spills + without->fills;

   if (agx_should_dump(nir, AGX_DBG_SHADERS)) {
      printf("Reads ahead: of the last two programs the %s is kept\n\n",
             keep ? "first" : "second");
   }

   if (!keep)
      SWAP(*out, part);

   free(part.binary);
   return keep;
}

/* AGX_G15_LAT=records: a loop's second copy takes registers and a program's
 * stack too. That is not worth a step of the occupancy table, nor more stores
 * to the stack and loads from it. A program with all its threads and no stack
 * has nothing to lose. nir: the shader as it came, consumed. Returns whether
 * the loops stay two; if not, *ahead is the other program's.
 */
static bool
agx_keep_records(nir_shader *nir, struct agx_shader_key *key,
                 struct agx_shader_part *out, bool *remade, bool allow,
                 bool *ahead)
{
   const struct agx2_stats *with = &out->info.stats;
   unsigned stack = with->spills + with->fills;

   if (!out->info.preamble_too_big && !stack &&
       with->threads == agx_occupancy_for_register_count(0).max_threads)
      return true;

   struct agx_shader_part part;
   const struct agx2_stats *without = &part.info.stats;
   unsigned records = 0;
   bool moved = allow;
   agx_compile_shader_nir_impl(nir, key, &part, false, remade, &moved,
                               &records);

   bool keep = part.info.preamble_too_big && !out->info.preamble_too_big;

   if (part.info.preamble_too_big == out->info.preamble_too_big) {
      keep = with->threads >= without->threads &&
             stack <= without->spills + without->fills;
   }

   if (agx_should_dump(nir, AGX_DBG_SHADERS)) {
      printf("Records: of the last two programs the %s is kept\n\n",
             keep ? "first" : "second");
   }

   if (!keep) {
      SWAP(*out, part);
      *ahead = moved;
   }

   free(part.binary);
   return keep;
}

/* The compile and its second tries. remade: NULL, what is held over a ray is
 * not made again; else set where any of them did. nir becomes the kept
 * program's. Returns whether its reads moved over an if. */
static bool
agx_compile_shader_tries(nir_shader *nir, struct agx_shader_key *key,
                         struct agx_shader_part *out, bool *remade)
{
   /* G15: a preamble cannot spill (agx_ra). When one needs more registers
    * than G15 has (a long uniform computation, as fp64 builtins), compile
    * again without one from a copy taken before the preamble was made, and
    * let the main program spill.
    */
   nir_shader *copy = NULL;
   if (key->dev.gpu_generation >= 15 && !key->secondary)
      copy = nir_shader_clone(NULL, nir);

   /* In, whether reads may move over an if; out, whether any did */
   bool allow =
      copy && !nir->info.internal && (agx_g15_cf() & AGX_G15_CF_AHEAD);
   bool ahead = allow, no_preamble = false;

   /* In, whether loops may be made two; out, what that takes off them */
   const unsigned allow_records =
      copy && !nir->info.internal && (agx_g15_latency() & AGX_G15_LAT_RECORDS)
         ? 1
         : 0;
   unsigned records = allow_records;

   agx_compile_shader_nir_impl(nir, key, out, false, remade, &ahead, &records);

   if (records) {
      nir_shader *again = nir_shader_clone(NULL, copy);

      if (agx_keep_records(again, key, out, remade, allow, &ahead)) {
         ralloc_free(again);
      } else {
         nir_shader_replace(nir, again);
         records = 0;
      }
   }

   if (out->info.preamble_too_big) {
      nir_shader *again = allow ? nir_shader_clone(NULL, copy) : copy;

      ahead = allow;
      no_preamble = true;
      records = 0;
      agx_compile_shader_nir_impl(again, key, out, true, remade, &ahead,
                                  &records);

      if (again == copy)
         copy = NULL;

      /* The caller may print the NIR: that of the program that is kept */
      nir_shader_replace(nir, again);
   }

   if (ahead &&
       !agx_keep_reads_ahead(copy, key, out, no_preamble, remade, records)) {
      ahead = false;
      nir_shader_replace(nir, copy);
      copy = NULL;
   }

   ralloc_free(copy);
   return ahead;
}

static bool
agx_waits_for_rays(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_intersect_ray_agx ||
                op == nir_intrinsic_continue_ray_agx)
               return true;
         }
      }
   }

   return false;
}

void
agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                       struct agx_shader_part *out)
{
   /* AGX_G15_LAT=raylive: what is made again behind a ray may take more
    * registers there than it frees over it. A program that stores and fills
    * more for it is compiled as with the switch off, from a copy.
    *
    * 25 of Cyberpunk 2077's 39 kernels with rays use their stack with the pass
    * and without, and to compile them all twice took 47 % longer for its 48 ray
    * pipelines. So it is asked of a program with few accesses, which might have
    * none, and of a short one whatever it has: its own scratch, hit attributes,
    * counts among them and hides what the pass adds. Short is the most that
    * adds 1 % to those pipelines' time; the next longer kernel makes it 1.7 %.
    * Of the 19 kernels not asked, 18 have fewer accesses with the pass, up to
    * 18 %, and one has 0.5 % more.
    */
   bool remake = key->dev.gpu_generation >= 15 && !key->secondary &&
                 (agx_g15_latency() & AGX_G15_LAT_RAYLIVE) &&
                 agx_waits_for_rays(nir);
   nir_shader *copy = remake ? nir_shader_clone(NULL, nir) : NULL;
   bool remade = false;
   bool ahead =
      agx_compile_shader_tries(nir, key, out, remake ? &remade : NULL);
   const struct agx2_stats *with = &out->info.stats;

   unsigned stack = with->spills + with->fills;

   if (remade && stack &&
       (stack < with->instrs / 32 || with->instrs < AGX_G15_SHORT_RAYS)) {
      struct agx_shader_part part;
      const struct agx2_stats *without = &part.info.stats;
      bool ahead_without = agx_compile_shader_tries(copy, key, &part, NULL);

      if (with->scratch > without->scratch ||
          stack > without->spills + without->fills) {
         SWAP(*out, part);
         ahead = ahead_without;
         nir_shader_replace(nir, copy);
         copy = NULL;
      }

      free(part.binary);
   }

   /* Once a shader, of the program that is kept */
   if (agx_should_dump(nir, AGX_DBG_SHADERDB)) {
      agx2_stats_fprintf(stderr, _mesa_shader_stage_to_abbrev(nir->info.stage),
                         &out->info.stats);
      if (ahead)
         fprintf(stderr, "Reads ahead of an if\n");
   }

   ralloc_free(copy);
}
