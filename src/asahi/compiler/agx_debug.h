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
};
/* clang-format on */

uint64_t agx_get_compiler_debug(void);

/* G15's hardware minimum LOD, read once from AGX_G15_MINLOD (named in
 * agx_compile.c): word, the minimum in the LOD word (a bias's and gradients'
 * on 2D, 2D array and 3D textures, but an array's bias); imm, an array's
 * bias and minimum where its layer is 0 by construction (a plain view read as
 * an array of one: hk_sampled_views_as_arrays), as F28's immediate layer and
 * a 2D's LOD word (Apple's Cyberpunk form); hw, both. Build 1's word2, the
 * minimum in a second word in cr4, the hardware does not read
 * (g15mlod-client). The array forms under test, one at a time: a_cr2,
 * a_cr4lo and a_cr5 the second word elsewhere;
 * a_txd the bias as gradients' scale and the hardware's gradient minimum;
 * a_auto and a_f28 one word with the layer and the minimum and the bias
 * dropped (automatic LOD, F28's immediate 0: right only at bias 0). Unset,
 * lower_tex_min_lod_g15 computes the LOD as before. They change the code
 * too, so agx_g15_latency_key holds them (bits 24 up). */
enum agx_g15_minlod {
   AGX_G15_MINLOD_WORD     = BITFIELD_BIT(0),
   AGX_G15_MINLOD_ARR_IMM  = BITFIELD_BIT(1),
   AGX_G15_MINLOD_ARR_CR2  = BITFIELD_BIT(2),
   AGX_G15_MINLOD_ARR_CR4L = BITFIELD_BIT(3),
   AGX_G15_MINLOD_ARR_CR5  = BITFIELD_BIT(4),
   AGX_G15_MINLOD_ARR_TXD  = BITFIELD_BIT(5),
   AGX_G15_MINLOD_ARR_AUTO = BITFIELD_BIT(6),
   AGX_G15_MINLOD_ARR_F28  = BITFIELD_BIT(7),
};

/* the array forms the packer takes */
#define AGX_G15_MINLOD_ARR_PACKED                                              \
   (AGX_G15_MINLOD_ARR_CR2 | AGX_G15_MINLOD_ARR_CR4L | AGX_G15_MINLOD_ARR_CR5 | \
    AGX_G15_MINLOD_ARR_AUTO | AGX_G15_MINLOD_ARR_F28)

uint32_t agx_g15_minlod(void);

/* G15's latency arms, read once from AGX_G15_LAT (named below) and
 * AGX_G15_TEX_BUDGET (agx_pressure_schedule); unset, the code is as without
 * them. They change the code, so agx_g15_latency_key goes into the drivers'
 * cache keys. */
enum agx_g15_lat {
   AGX_G15_LAT_LOAD   = BITFIELD_BIT(0),
   AGX_G15_LAT_XBLOCK = BITFIELD_BIT(1),
   AGX_G15_LAT_CRLOOP = BITFIELD_BIT(2),
   AGX_G15_LAT_CHECK  = BITFIELD_BIT(3),
   AGX_G15_LAT_FIT    = BITFIELD_BIT(4),
   AGX_G15_LAT_GROUPS = BITFIELD_BIT(5),
};

/* G15's texture operand arms, read once from AGX_G15_TEXOPS (named in
 * agx_compile.c); unset, the code is as without them. They change the code
 * too, so agx_g15_latency_key holds them (bits 16 up). */
enum agx_g15_texops {
   AGX_G15_TEXOPS_DIRECT    = BITFIELD_BIT(0),
   AGX_G15_TEXOPS_NOCOLLECT = BITFIELD_BIT(1),
   AGX_G15_TEXOPS_HOLDBASE  = BITFIELD_BIT(2),
   AGX_G15_TEXOPS_LOWPAIRS  = BITFIELD_BIT(3),
   AGX_G15_TEXOPS_TXFSS     = BITFIELD_BIT(4),
};

/* G15's register-pressure arms, read once from AGX_G15_SPILL (named in
 * agx_compile.c); unset, the code is as without them. They change the code
 * too, so agx_g15_latency_key holds them (bits 8 up). */
enum agx_g15_spill {
   AGX_G15_SPILL_ST   = BITFIELD_BIT(0),
   AGX_G15_SPILL_SWAP = BITFIELD_BIT(1),
};

uint32_t agx_g15_latency(void);
int32_t agx_g15_tex_budget(void);
uint32_t agx_g15_texops(void);
uint32_t agx_g15_spill(void);
uint64_t agx_g15_latency_key(void);

#ifdef __cplusplus
} /* extern C */
#endif
