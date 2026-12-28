/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "asahi/compiler/agx_compile.h"
#include "util/simple_mtx.h"
#include "agx_esl.h"
#include "agx_tilebuffer.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "pool.h"

struct agx_precompiled_shader {
   struct agx_shader b;
   struct agx_bo *bo;
   uint64_t ptr;

   /* G15: the entry programs built for the kernel */
   struct agx_esl_cache esl;
};

struct agx_bg_eot_cache {
   struct agx_device *dev;
   struct agx_pool pool;
   simple_mtx_t lock;

   /* Map from agx_bg_eot_key to agx_bg_eot_shader */
   struct hash_table *ht;

   struct agx_precompiled_shader *precomp[LIBAGX_NUM_PROGRAMS];
};

/*
 * Get a precompiled shader, uploading if necessary. This is thread-safe.
 */
struct agx_precompiled_shader *
agx_get_precompiled(struct agx_bg_eot_cache *cache, unsigned program);

/*
 * Get the address of the cached helper program. This is thread-safe.
 */
uint64_t agx_helper_program(struct agx_bg_eot_cache *cache);

enum agx_bg_eot_op {
   AGX_BG_EOT_NONE,
   AGX_BG_CLEAR,
   AGX_BG_LOAD,
   AGX_EOT_STORE,
};

/* G15: a background program that loads render targets reads their texture
 * descriptors (2 per render target, 32 B each, the texture at 2 * rt) through
 * the 64-bit uniform at u0 and the sampler table's first entry through the
 * next one, ahead of the clear colours: a texture instruction names the pair of
 * a table below u32, which the eighth render target's colour reaches */
#define AGX_G15_BG_SAMPLER_UNIFORM 4

/* The depth buffer's texture in that table, for the stored depth's slot of the
 * tilebuffer (agx_tilebuffer_layout::depth_slot): past the spilled render
 * targets' entries and their sampler */
#define AGX_BG_DEPTH_ENTRY_G15 (AGX_SPILL_TXF_G15 + 1)

struct agx_bg_eot_key {
   struct agx_tilebuffer_layout tib;
   enum agx_bg_eot_op op[8];
   unsigned reserved_preamble;

   /* G15, end-of-tile programs: the render targets resolved by a second
    * block write of their tile into a 1-sample image, whose PBE's pointer is
    * the 64-bit uniform 4 * (8 + rt) (Metal's resolve slot 8 + rt) */
   unsigned resolve;

   /* G15, loading programs: the uniform (in 16-bit halves) of the sampler
    * table's base, 0 without */
   unsigned g15_sampler_uniform;

   /* Background programs of a tilebuffer with the stored depth's slot: where
    * it comes from, and the clear's value as float bits */
   enum agx_bg_eot_op depth_op;
   uint32_t depth_clear;
};

/* G15: places a loading program's sampler uniform (above) */
static inline void
agx_bg_eot_key_set_g15_sampler(struct agx_bg_eot_key *key)
{
   bool loads = key->depth_op == AGX_BG_LOAD;

   for (unsigned rt = 0; rt < ARRAY_SIZE(key->op); ++rt)
      loads |= key->op[rt] == AGX_BG_LOAD;

   if (loads)
      key->g15_sampler_uniform = AGX_G15_BG_SAMPLER_UNIFORM;
}

/* The uniform (in 16-bit halves) of a cleared render target's colour */
static inline unsigned
agx_bg_eot_clear_uniform(const struct agx_bg_eot_key *key, unsigned rt)
{
   return 4 + (key->g15_sampler_uniform ? 4 : 0) + 8 * rt;
}

struct agx_bg_eot_shader {
   struct agx_bg_eot_key key;
   struct agx_shader_info info;
   struct agx_bo *bo;
   uint64_t ptr;

   /* The CPU's copy of the code at ptr: G15's entry program copies the
    * preamble from it, the BO's mapping being write-combined */
   const void *binary;

   /* G15: the entry programs built for it */
   struct agx_esl_cache esl;
};

struct agx_bg_eot_shader *agx_get_bg_eot_shader(struct agx_bg_eot_cache *cache,
                                                struct agx_bg_eot_key *key);

void agx_bg_eot_init(struct agx_bg_eot_cache *cache, struct agx_device *dev);
void agx_bg_eot_cleanup(struct agx_bg_eot_cache *cache);
