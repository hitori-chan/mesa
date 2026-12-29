/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include "drm-uapi/asahi_drm.h"
#include "util/format/u_formats.h"
#include "agx_pack.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum render targets per framebuffer. This is NOT architectural, but it
 * is the ~universal API limit so there's no point in allowing more.
 */
#define AGX_MAX_RENDER_TARGETS (8)

/* G15's table of the spilled render targets' descriptors, which G15 indexes
 * in 32 B entries (the 24 B descriptors zero-padded): render target i's
 * texture at entry 2 * i, its PBE and the PBE's software word at 2 * i + 1,
 * then the txf sampler a spilled target's read fetches with */
#define AGX_SPILL_ENTRY_G15_B 32
#define AGX_SPILL_TXF_G15     (2 * AGX_MAX_RENDER_TARGETS)
#define AGX_SPILL_TABLE_G15_B ((AGX_SPILL_TXF_G15 + 1) * AGX_SPILL_ENTRY_G15_B)

/* Forward declarations to keep the header lean */
struct nir_shader;
struct nir_def;
struct nir_builder;

struct agx_tilebuffer_layout {
   /* Logical format of each render target. Use agx_tilebuffer_physical_format
    * to get the physical format.
    */
   enum pipe_format logical_format[AGX_MAX_RENDER_TARGETS];

   /* Which render targets are spilled. */
   bool spilled[AGX_MAX_RENDER_TARGETS];

   /* Offset into the sample of each render target. If a render target is
    * spilled, its offset is UNDEFINED. Use agx_tilebuffer_offset_B to access.
    */
   uint8_t _offset_B[AGX_MAX_RENDER_TARGETS];

   /* Total bytes per sample, rounded up as needed. Spilled render targets do
    * not count against this.
    */
   uint8_t sample_size_B;

   /* Number of samples per pixel */
   uint8_t nr_samples;

   /* If layered rendering is used */
   bool layered;

   /* G15: the tile from the sample count, samples of up to 128 B, and a
    * spilled render target is read by a fetch with the spill table's txf
    * sampler (AGX_SPILL_TXF_G15); it has no image load */
   bool g15;

   /* Selected tile size in pixels. Either 32*32, 32*16, or 16*16. */
   uint16_t tile_size;

   /* G15: a 32-bit float after the render targets holds the sample's stored
    * depth, for the emulated depth bounds test: no G15 fragment program reads
    * the depth buffer's tile. The background program loads it; nothing stores
    * it (agx_tilebuffer_add_depth_slot). */
   bool depth_slot;
   uint8_t depth_offset_B;

   /* USC word corresponding to this configuration of the tilebuffer (G13's;
    * G15's entry program takes the layout itself) */
   struct agx_usc_shared_packed usc;
};

static inline void
agx_tilebuffer_set_drm_cmd(struct drm_asahi_cmd_render *c,
                           const struct agx_tilebuffer_layout *layout)
{
   c->utile_width_px = layout->tile_size >= 32 * 16 ? 32 : 16;
   c->utile_height_px = layout->tile_size <= 32 * 16 ? 16 : 32;
}

/*
 * _offset_B is undefined for non-spilled render targets. This safe accessor
 * asserts that render targets are not spilled rather than returning garbage.
 */
static inline uint8_t
agx_tilebuffer_offset_B(struct agx_tilebuffer_layout *layout, unsigned rt)
{
   assert(rt < AGX_MAX_RENDER_TARGETS);
   assert(!layout->spilled[rt] && "precondition");

   return layout->_offset_B[rt];
}

static inline bool
agx_tilebuffer_spills(struct agx_tilebuffer_layout *layout)
{
   for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt) {
      if (layout->spilled[rt])
         return true;
   }

   return false;
}

struct agx_tilebuffer_layout
agx_build_tilebuffer_layout(const enum pipe_format *formats, uint8_t nr_cbufs,
                            uint8_t nr_samples, bool layered, bool g15);

void agx_tilebuffer_set_samples(struct agx_tilebuffer_layout *tib,
                                unsigned nr_samples);

void agx_tilebuffer_add_depth_slot(struct agx_tilebuffer_layout *tib);

bool agx_nir_lower_tilebuffer(struct nir_shader *shader,
                              struct agx_tilebuffer_layout *tib,
                              uint8_t *colormasks, unsigned *bindless_base,
                              struct nir_def *write_samples, bool *translucent);

bool agx_nir_lower_to_per_sample(struct nir_shader *shader);

bool agx_nir_lower_monolithic_msaa(struct nir_shader *shader,
                                   uint8_t nr_samples);

bool agx_nir_lower_sample_intrinsics(struct nir_shader *shader,
                                     bool ignore_sample_mask_without_msaa);

/* G15 has no readable sample count (draws.md, Multisampling): its log2 from
 * PPP_MULTISAMPLECTL, which holds one nonzero byte per sample from sample 0 */
struct nir_def *agx_nir_samples_log2_g15(struct nir_builder *b,
                                         struct nir_def *ppp_multisamplectl);

uint32_t agx_tilebuffer_total_size(struct agx_tilebuffer_layout *tib);

enum pipe_format
agx_tilebuffer_physical_format(struct agx_tilebuffer_layout *tib, unsigned rt);

bool agx_tilebuffer_supports_mask(struct agx_tilebuffer_layout *tib,
                                  unsigned rt);

void agx_tilebuffer_pack_usc(struct agx_tilebuffer_layout *tib);

uint32_t agx_tilebuffer_mark_units(const struct agx_tilebuffer_layout *tib,
                                   uint32_t written, bool *split);

#ifdef __cplusplus
} /* extern C */
#endif
