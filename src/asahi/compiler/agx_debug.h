/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/macros.h"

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
 * AGX_G15_LAT, hiding load and sample latency (default
 * load,xblock,crloop,groups,fit), and AGX_G15_TEX_BUDGET, the occupancy tiers
 * the early issue may take (agx_pressure_schedule; default -2). check, debug
 * builds only, verifies every wait (agx_check_waits) and is off by default.
 */
enum agx_g15_lat {
   AGX_G15_LAT_LOAD   = BITFIELD_BIT(0),
   AGX_G15_LAT_XBLOCK = BITFIELD_BIT(1),
   AGX_G15_LAT_CRLOOP = BITFIELD_BIT(2),
   AGX_G15_LAT_CHECK  = BITFIELD_BIT(3),
   AGX_G15_LAT_FIT    = BITFIELD_BIT(4),
   AGX_G15_LAT_GROUPS = BITFIELD_BIT(5),
};

#define AGX_G15_LAT_DEFAULT                                                    \
   (AGX_G15_LAT_LOAD | AGX_G15_LAT_XBLOCK | AGX_G15_LAT_CRLOOP |               \
    AGX_G15_LAT_GROUPS | AGX_G15_LAT_FIT)

/* AGX_G15_TEXOPS, a texture's operands staged as Apple's are (agx_pack3.c,
 * agx_nir_opt_preamble.c; default direct,nocollect,holdbase,lowpairs,txfss) */
enum agx_g15_texops {
   AGX_G15_TEXOPS_DIRECT    = BITFIELD_BIT(0),
   AGX_G15_TEXOPS_NOCOLLECT = BITFIELD_BIT(1),
   AGX_G15_TEXOPS_HOLDBASE  = BITFIELD_BIT(2),
   AGX_G15_TEXOPS_LOWPAIRS  = BITFIELD_BIT(3),
   AGX_G15_TEXOPS_TXFSS     = BITFIELD_BIT(4),
};

#define AGX_G15_TEXOPS_DEFAULT                                                 \
   (AGX_G15_TEXOPS_DIRECT | AGX_G15_TEXOPS_NOCOLLECT |                         \
    AGX_G15_TEXOPS_HOLDBASE | AGX_G15_TEXOPS_LOWPAIRS | AGX_G15_TEXOPS_TXFSS)

/* AGX_G15_MINLOD, the hardware's minimum LOD in the LOD word, not computed
 * (lower_tex_min_lod_g15; default word,imm, which hw names too): word, a
 * bias's and gradients' minimum on 2D, 2D array and 3D textures, but an
 * array's bias; imm, an array's bias and minimum where its layer is 0 by
 * construction (a plain view read as an array of one:
 * hk_sampled_views_as_arrays), as F28's immediate layer and a 2D's LOD word
 * (Apple's Cyberpunk form). */
enum agx_g15_minlod {
   AGX_G15_MINLOD_WORD    = BITFIELD_BIT(0),
   AGX_G15_MINLOD_ARR_IMM = BITFIELD_BIT(1),
};

#define AGX_G15_MINLOD_DEFAULT (AGX_G15_MINLOD_WORD | AGX_G15_MINLOD_ARR_IMM)

uint32_t agx_g15_minlod(void);

/* AGX_G15_SPILL, register pressure's code (default st,swap): st, spills
 * and fills through the stack registers (mov stN, get_stack), not ldtps and
 * sttps (agx_lower_spill, a3_stack_reg); swap, a parallel copy's cycle
 * through a free register (agx_lower_parallel_copy) */
enum agx_g15_spill {
   AGX_G15_SPILL_ST   = BITFIELD_BIT(0),
   AGX_G15_SPILL_SWAP = BITFIELD_BIT(1),
};

#define AGX_G15_SPILL_DEFAULT (AGX_G15_SPILL_ST | AGX_G15_SPILL_SWAP)

/* AGX_G15_LOADS, a device load's address as Apple's (agx_nir_lower_address;
 * default byte,imm): byte, a register index shifted by any amount up to 4, so
 * in bytes too, not only by the format's shift and up; imm, a constant in the
 * load's byte offset */
enum agx_g15_loads {
   AGX_G15_LOADS_BYTE = BITFIELD_BIT(0),
   AGX_G15_LOADS_IMM  = BITFIELD_BIT(1),
};

#define AGX_G15_LOADS_DEFAULT (AGX_G15_LOADS_BYTE | AGX_G15_LOADS_IMM)

/* The largest byte offset a load takes: 15 bits, less what a byte vector's
 * last component adds */
#define AGX_G15_MAX_LOAD_OFFSET 0x7ffc

uint32_t agx_g15_loads(void);

uint32_t agx_g15_latency(void);
int32_t agx_g15_tex_budget(void);
uint32_t agx_g15_texops(void);
uint32_t agx_g15_spill(void);
uint64_t agx_g15_latency_key(void);

#ifdef __cplusplus
} /* extern C */
#endif
