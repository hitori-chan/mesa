/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/macros.h"

#include "util/list.h"
#include "agx_abi.h"
#include "agx_esl.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_pack.h"
#include "agx_tilebuffer.h"
#include "agx_uvs.h"
#include "libagx_dgc.h"
#include "pool.h"
#include "shader_enums.h"

#include "hk_private.h"
#include "hk_shader.h"

#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"

#include "asahi/lib/agx_nir_lower_vbo.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

#include "vk_command_buffer.h"

#include <stdio.h>

struct hk_buffer;
struct hk_cmd_bo;
struct hk_cmd_pool;
struct hk_image_view;
struct hk_push_descriptor_set;
struct hk_video_session;
struct vk_video_session_parameters;
struct hk_shader;
struct hk_linked_shader;
struct agx_usc_builder;
struct vk_shader;

/* The vertex attribute slots of the root's draw arrays. A vertex shader
 * reading more (to AGX_MAX_ATTRIBS) takes every slot from the vi32 arrays at
 * the root's end instead, which the root's upload copies only then
 * (hk_cmd_buffer_upload_root): the draw arrays and every offset after them
 * stay, and with them every other shader's code. */
#define HK_ROOT_ATTRIBS 16

/** Root descriptor table. */
struct hk_root_descriptor_table {
   /* Address of this descriptor itself. Must be first for reflection. */
   uint64_t root_desc_addr;

   /* Descriptor set base addresses. Must follow root_desc_addr to match our
    * push layout.
    */
   uint64_t sets[HK_MAX_SETS];

   union {
      struct {
         uint32_t view_index;
         uint32_t ppp_multisamplectl;

         /* Vertex input state */
         uint64_t attrib_base[HK_ROOT_ATTRIBS];
         uint32_t attrib_clamps[HK_ROOT_ATTRIBS];
         uint32_t attrib_strides[HK_ROOT_ATTRIBS];

         /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
         uint64_t vertex_outputs;

         /* Address of vertex param buffer if geom/tess is used, else 0 */
         uint64_t vertex_params;

         /* Address of tessellation param buffer if tessellation used, else 0 */
         uint64_t tess_params;

         /* Address of geometry param buffer if GS is used, else 0 */
         uint64_t geometry_params;

         /* Address of mesh param buffer if a mesh shader is used, else 0 */
         uint64_t mesh_params;

         /* Pipeline statistics queries. This is a base address with flags. */
         uint64_t pipeline_stats;
         VkQueryPipelineStatisticFlags pipeline_stats_flags;

         float blend_constant[4];
         uint16_t no_epilog_discard;
         uint16_t _pad1;
         uint16_t api_sample_mask;
         uint16_t _pad2;
         uint16_t force_never_in_shader;
         uint16_t _pad3;
         uint16_t provoking;

         /* The rasterized primitive's vertices: 1, 2 or 3 */
         uint16_t rast_vertices;

         /* True if there is an API geometry shader. If false, there may still
          * be a geometry shader in use (notably for transform feedback) but it
          * should not contribute to pipeline statistics.
          */
         uint16_t api_gs;

         /* 1 / hk_graphics_state::guard_band, a half float */
         uint16_t inv_guard_band;

         /* Loaded as a whole word */
         uint32_t rasterization_stream;

         /* Conservative rasterization's extra overestimation size, while a
          * draw is widened (FullyCoveredEXT)
          */
         float conservative_extra;

         /* Mapping from varying slots written by the last vertex stage to UVS
          * indices. This mapping must be compatible with the fragment shader.
          *
          * In a hardware mesh draw with per-primitive data, whose own slot
          * (AGX_VARYING_SLOT_PRIMDATA) is not 0 then, a per-primitive output's
          * is its first dword in that data.
          */
         uint8_t uvs_index[VARYING_SLOT_MAX];
      } draw;
      struct {
         uint64_t group_count_addr;
         uint32_t base_group[3];
         uint32_t _pad;

         /* A ray-tracing dispatch's VkTraceRaysIndirectCommand2KHR */
         uint64_t rt_params;

         /* The range of the thread-private stack a dispatcher kernel's
          * frames take, the specTPR's end (hk_rt_pipeline.c)
          */
         uint32_t rt_stack[2];

         /* The pipeline's user slot (struct hk_ray_user) */
         uint32_t rt_user;
         uint32_t _pad2;
      } cs;
   };

   /* The device's locks for 64-bit atomics (hk_nir_lower_atomic64.c) */
   uint64_t atomic64_locks;

   /* Client push constants */
   uint8_t push[HK_MAX_PUSH_SIZE];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[HK_MAX_SETS];

   /* G15: the sampler a heap shader's fetches name (HK_HEAP_ROOT), a 32 B
    * table entry, so the table is 32 B aligned (HK_ROOT_ALIGNMENT) */
   struct agx_sampler_packed txf_sampler;
   uint32_t _pad_txf_sampler[6];

   /* Dynamic buffer bindings: the upload ends with the last one bound or in
    * reach of a shader (hk_descriptor_state::dynamic_end), here for most
    * applications */
   struct hk_buffer_address dynamic_buffers[HK_MAX_DYNAMIC_BUFFERS];

   /* The vertex input of a vertex shader reading more than HK_ROOT_ATTRIBS
    * slots, last */
   struct {
      uint64_t base[AGX_MAX_ATTRIBS];
      uint32_t clamps[AGX_MAX_ATTRIBS];
      uint32_t strides[AGX_MAX_ATTRIBS];
   } vi32;

   /* The least and greatest stored depth that pass the depth bounds test, for
    * a draw that tests; as vi32, only then uploaded */
   float depth_bounds[2];

   /* The range the viewports clamp the depth to, for a draw that also writes
    * it */
   float depth_clamp[2];
   uint32_t _pad_depth_bounds[4];
};

#define HK_ROOT_ALIGNMENT 32
static_assert(offsetof(struct hk_root_descriptor_table, txf_sampler) %
                    HK_ROOT_ALIGNMENT ==
                 0,
              "a table entry");
static_assert(sizeof(struct hk_root_descriptor_table) % HK_ROOT_ALIGNMENT == 0,
              "device-generated commands lay the tables out back to back");

/* helper macro for computing root descriptor byte offsets */
#define hk_root_descriptor_offset(member)                                      \
   offsetof(struct hk_root_descriptor_table, member)

/* The root's vertex input arrays a vertex shader of nr_slots reads */
static inline bool
hk_vi32(unsigned nr_slots)
{
   return nr_slots > HK_ROOT_ATTRIBS;
}

static inline unsigned
hk_root_attrib_base_B(bool wide)
{
   return wide ? hk_root_descriptor_offset(vi32.base)
               : hk_root_descriptor_offset(draw.attrib_base);
}

static inline unsigned
hk_root_attrib_clamps_B(bool wide)
{
   return wide ? hk_root_descriptor_offset(vi32.clamps)
               : hk_root_descriptor_offset(draw.attrib_clamps);
}

static inline unsigned
hk_root_attrib_strides_B(bool wide)
{
   return wide ? hk_root_descriptor_offset(vi32.strides)
               : hk_root_descriptor_offset(draw.attrib_strides);
}

struct hk_descriptor_state {
   bool root_dirty;
   struct hk_root_descriptor_table root;

   uint32_t set_sizes[HK_MAX_SETS];
   struct hk_descriptor_set *sets[HK_MAX_SETS];
   uint32_t sets_dirty;

   /* The end of what binds have written to root.dynamic_buffers and of what the
    * shaders bound so far can read there: the upload ends with it */
   uint8_t dynamic_end;

   /* The root's first HK_HEAP_SETS sets are the descriptor heaps' addresses
    * (hk_descriptor_heap.h): no set is bound */
   bool heap;

   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   uint32_t push_dirty;
};

/* A shader that reads a dynamic buffer nobody bound gets the root's zeros, not
 * what lies behind a shorter table */
static inline void
hk_descriptor_state_bind_shader(struct hk_descriptor_state *desc,
                                const struct hk_api_shader *shader)
{
   if (shader != NULL && shader->dynamic_end > desc->dynamic_end) {
      desc->dynamic_end = shader->dynamic_end;
      desc->root_dirty = true;
   }
}

struct hk_attachment {
   VkRenderingAttachmentFlagBitsKHR flags;

   VkFormat vk_format;
   struct hk_image_view *iview;

   VkResolveModeFlagBits resolve_mode;
   struct hk_image_view *resolve_iview;

   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkImageLayout layout, resolve_layout;

   /* The steps from 1 (hk_cmd_buffer::marks_steps) of the target and of what it
    * resolves into, 0 without marks */
   uint32_t marks_step, resolve_marks_step;

   bool clear;
   uint32_t clear_colour[4];

   /* The pass keeps what it wrote: a store op of STORE, or a resolve */
   bool store;
};

/* An address range [lo, hi), empty when hi is 0; one that grows covers both */
static inline void
hk_range_add(uint64_t *lo, uint64_t *hi, uint64_t b_lo, uint64_t b_hi)
{
   if (!b_hi)
      return;

   *lo = *hi ? MIN2(*lo, b_lo) : b_lo;
   *hi = MAX2(*hi, b_hi);
}

static inline bool
hk_range_overlaps(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi)
{
   return a_hi && b_hi && a_lo < b_hi && b_lo < a_hi;
}

/* A few address ranges; past HK_TS_RANGES the last grows to cover the rest */
#define HK_TS_RANGES 6

struct hk_ts_ranges {
   uint32_t count;
   struct {
      uint64_t lo, hi;
   } r[HK_TS_RANGES];
};

static inline void
hk_ts_ranges_add(struct hk_ts_ranges *s, uint64_t lo, uint64_t hi)
{
   /* Neighbours are one range: queries reset one by one, in either order */
   for (unsigned i = 0; i < s->count; ++i) {
      if (lo <= s->r[i].hi && s->r[i].lo <= hi) {
         hk_range_add(&s->r[i].lo, &s->r[i].hi, lo, hi);
         return;
      }
   }

   if (s->count < HK_TS_RANGES) {
      s->r[s->count].lo = lo;
      s->r[s->count++].hi = hi;
   } else {
      hk_range_add(&s->r[HK_TS_RANGES - 1].lo, &s->r[HK_TS_RANGES - 1].hi, lo,
                   hi);
   }
}

static inline bool
hk_ts_ranges_overlap(const struct hk_ts_ranges *s, uint64_t lo, uint64_t hi)
{
   for (unsigned i = 0; i < s->count; ++i) {
      if (hk_range_overlaps(s->r[i].lo, s->r[i].hi, lo, hi))
         return true;
   }

   return false;
}

struct hk_bg_eot {
   uint64_t usc;
   struct agx_counts_packed counts;

   /* An end-of-tile program that stores images with marks: each submission
    * writes its own (hk_write_marked_eot), as usc has none */
   const struct hk_marked_eot *marked;
};

/* G15: one of a render pass's attachments, as its 3D job's SLC range */
struct hk_slc_range {
   uint64_t va, size_B;
};

#define HK_SLC_RANGES (HK_MAX_RTS + 2)

struct hk_render_registers {
   uint32_t width, height, layers;
   uint32_t zls_width, zls_height;

   /* No image bounds the pass: its size is the application's render area */
   bool no_attachments;

   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   struct agx_zls_control_packed zls_control, zls_control_partial;
   uint32_t depth_dimensions;
   bool process_empty_tiles;
   enum u_tristate dbias_is_int;

   /* G15: the pass reads what the pass before stored (a resolve pass): its
    * vertex stage waits until those stores are visible */
   bool wait_stores;

   /* G15: a vertex stage in the pass stored to memory, which lands after the
    * pass has retired */
   bool vertex_stores;

   /* G15: an attachment's memory is laid out as a buffer sees it */
   bool linear_attachment;

   /* G15, compute: the timestamp queries the stream resets or copies, where a
    * timestamp the firmware still owes may land (hk_ts_owed) */
   struct hk_ts_ranges ts_touch;

   /* G15: a barrier from render work to render work came before the pass in
    * its command buffer, so its vertex stage does not run under the previous
    * pass's fragment stage */
   bool vertex_dep;

   /* G15: the pass is its command buffer's first: what the command buffers
    * submitted before it left counts too (hk_queue_head) */
   bool vertex_dep_head;

   /* G15: barriers that reach the pass's vertex stage only
    * through images (vertex_dep_image) or only to order its writes after
    * the previous pass's reads (vertex_dep_exec): they keep it from
    * overlapping only if its vertex side accesses images (vertex_images) or
    * stores (vertex_stores) */
   bool vertex_dep_image, vertex_dep_exec;

   /* G15: a draw's vertex side samples, reads or writes an image, or runs
    * stages before the hardware vertex shader (tessellation, geometry, mesh),
    * whose accesses are not followed */
   bool vertex_images;

   struct {
      uint32_t dimensions;
      uint64_t buffer, meta;
      uint32_t stride, meta_stride;
   } depth;

   struct {
      uint64_t buffer, meta;
      uint32_t stride, meta_stride;
   } stencil;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } bg;

   struct {
      struct hk_bg_eot main;

      /* A part's of a render that the firmware splits: it resolves too, as the
       * render's last part runs main on the tiles drawn in that part alone */
      struct hk_bg_eot partial;

      /* A stream's that the pass goes on after, and its parts' */
      struct hk_bg_eot store;
   } eot;

   /* G15: the attachments, sent as DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS: the
    * kernel lists them as the 3D job's SLC ranges by macOS's rule */
   struct hk_slc_range slc[HK_SLC_RANGES];
   uint32_t slc_count;
};

/* rpsubset (unless HK_PERFTEST=norpsubset): a render pass instance whose
 * attachments are some of those of the one before it in its command buffer,
 * which may go on in that one's render with its tilebuffer layout
 * (hk_rp_subset_offer). Offered as the pass begins, taken or left at its first
 * draw (hk_rp_subset_decide). */
#define HK_NO_SLOT 0xff

struct hk_rp_subset {
   /* The last stream of the pass before while the pass is offered, or NULL */
   struct hk_cs *prev;

   /* The pass's tilebuffer is laid out as the one's before, its colour
    * attachment i at render target slot[i] (HK_NO_SLOT without a view). tib is
    * that layout, once taken the pass's own. */
   bool taken;
   uint8_t slot[HK_MAX_RTS];
   struct agx_tilebuffer_layout tib;

   /* The render targets the pass leaves alone that the one before stored, which
    * their render stores at its end: their views and steps (hk_marks.h) */
   uint8_t rest;
   const struct hk_image_view *views[HK_MAX_RTS];
   uint32_t marks_step[HK_MAX_RTS];

   /* Only with shaders that access no image, and what the barriers between ask
    * (HK_RPM_ORDER_*) */
   bool no_images;
   uint8_t order;

   /* What the pass's first stream took as one that follows the pass before, not
    * the renders after its targets' stores (hk_cs_init_graphics) */
   VkPipelineStageFlags2 avail_mem, avail_img;
   bool head_live;
};

struct hk_rendering_state {
   VkRenderingFlagBits flags;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;

   uint32_t color_att_count;
   struct hk_attachment color_att[HK_MAX_RTS];
   struct hk_attachment depth_att;
   struct hk_attachment stencil_att;

   struct agx_tilebuffer_layout tilebuffer;
   struct hk_render_registers cr;

   /* G15: the colour attachments the end-of-tile program resolves, with no
    * resolve pass after */
   uint8_t eot_resolve;

   /* The depth and stencil accesses of the pass's draws (HK_ZS_*), its
    * graphics control streams, and its ZLS word's inputs: a pass in one
    * control stream loads an aspect only if it reads or writes it, and stores
    * it only if it writes it (hk_CmdEndRendering2KHR) */
   uint8_t zs_access;
   uint32_t nr_gfx_cs;

   /* A barrier came in the pass, or before it in a part with no stream
    * (hk_cmd_buffer::resume_apart): a resumed one with no stream yet does not
    * join the suspended one's render (hk_cs::resumes) */
   bool barrier;

   struct agx_zls zls_args;
   struct ail_layout *z_layout, *s_layout;

   /* The colour attachments whose store op is VK_ATTACHMENT_STORE_OP_STORE
    * (depth and stencil are stored whatever theirs: hk_trim_zls) */
   uint8_t stored;

   /* rpmerge: the pass may continue the one that ended before it
    * in this command buffer as one render (hk_rp_merge_begin), with what the
    * barriers between ask of the shaders (HK_RPM_ORDER_*) */
   bool merge;
   uint8_t merge_order;

   struct hk_rp_subset subset;

   /* Depth bounds: a draw since the stream began wrote depth, so the
    * tilebuffer's copy (agx_tilebuffer_layout::depth_slot) is not it */
   bool depth_slot_stale;
};

/* rpmerge: what the barriers between two passes joined in one
 * render ask of their shaders (hk_rp_merge_barrier). The later pass's
 * fragment stage, and its vertex stage, run before the earlier pass's
 * fragment stage has finished on every tile: a barrier whose destination
 * stages reach them has them store nothing (B_FS, B_ALL), since its earlier
 * reads might be of that memory. One that makes writes other than the
 * attachments' visible has the earlier passes store nothing (A).
 */
#define HK_RPM_ORDER_B_FS  BITFIELD_BIT(0)
#define HK_RPM_ORDER_B_ALL BITFIELD_BIT(1)
#define HK_RPM_ORDER_A     BITFIELD_BIT(2)

#define HK_ZS_READ_Z  BITFIELD_BIT(0)
#define HK_ZS_WRITE_Z BITFIELD_BIT(1)
#define HK_ZS_READ_S  BITFIELD_BIT(2)
#define HK_ZS_WRITE_S BITFIELD_BIT(3)
#define HK_ZS_ALL     BITFIELD_MASK(4)

/* Depth bounds test: the draw tests, the draw also keeps the tilebuffer's copy
 * of the stored depth current, the tilebuffer has that copy */
#define HK_DBT_TEST  BITFIELD_BIT(0)
#define HK_DBT_STORE BITFIELD_BIT(1)
#define HK_DBT_SLOT  BITFIELD_BIT(2)

struct hk_index_buffer_state {
   struct hk_addr_range buffer;
   enum agx_index_size size;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum hk_dirty {
   HK_DIRTY_VB = BITFIELD_BIT(0),
   HK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
   HK_DIRTY_PROVOKING = BITFIELD_BIT(2),
   HK_DIRTY_VARYINGS = BITFIELD_BIT(3),
};

/* Room for a draw's USC words on the stack: G15 only reads them back */
#define HK_USC_WORDS_STACK AGX_ESL_USC_MAX

/* G15, HK_G15_STUB (experimental, hk_cmd_draw.c): a direct draw's per-draw
 * vertex uniforms (first vertex, base instance, draw ID) are moved into their
 * push registers by a stub, which branches to an entry program the draws
 * share (agx_esl_stub) */
struct hk_g15_stub {
   /* This draw's: whether it takes a stub, the ranges, their values */
   bool active, base_param, draw_id;
   uint32_t values[3];

   /* The provided words, from the vertex program's USC words */
   unsigned nr_words;
   unsigned words[3];

   /* The shared entry program, 0 where the words cannot be provided, valid
    * for these USC words of this vertex program */
   bool valid;
   uint64_t shared;
   const void *shader, *linked;
   uint32_t usc_size;
   uint8_t usc[HK_USC_WORDS_STACK];

   /* HK_G15_STUB=2: ldshdr and specTPR, in the stub before its branch */
   uint32_t tail_size;
   uint8_t tail[32];
};

struct hk_graphics_state {
   struct hk_rendering_state render;
   struct hk_descriptor_state descriptors;

   enum hk_dirty dirty;

   /* The depth and stencil state with its no-op tests and writes taken out
    * (vk_optimize_depth_stencil_state), from hk_update_ds: what the hardware
    * is told and what the pass loads and stores
    */
   struct vk_depth_stencil_state ds;

   uint64_t root;
   uint64_t draw_params;
   uint64_t draw_id_ptr;
   struct hk_g15_stub g15_stub;

   /* During VK_EXT_device_generated_commands (hk_cmd_dgc.c) */
   struct {
      /* The sequences bind vertex buffers: the prolog reads the strides from
       * the root table.
       */
      bool dynamic_strides;

      /* The sequences bind index buffers */
      bool index_token, index_dx;
      uint32_t sequence;

      /* The current sequence's VkBindIndexBufferIndirectCommandEXT */
      uint64_t index_addr;

      /* Of struct libagx_dgc_vdm */
      struct util_dynarray *vdm;
   } dgc;

   /* During a multi-draw: its robust index draws, which one kernel launch
    * writes (hk_robust_batch_flush) */
   struct hk_robust_batch *robust;

   /* During a multi-draw: its input assembly counters are counted by one
    * kernel launch (hk_ia_update_multi), not a launch a draw */
   bool ia_batched;

   uint32_t shaders_dirty;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];

   /* Vertex buffers */
   struct hk_addr_range vb[AGX_MAX_VBUFS];

   /* What a vertex slot the bound shader reads takes of its attribute, for the
    * draws that change the buffers alone: elsize_B 0 for one not described,
    * shift the log2 of the size its loads count the stride in
    * (agx_vbo_internal_format) */
   struct {
      uint8_t binding, elsize_B, shift;
      uint32_t offset_B;
   } vb_slots[AGX_MAX_ATTRIBS];
   uint8_t nr_vb_slots;

   /* The bound vertex shader reads more than HK_ROOT_ATTRIBS slots: the root
    * holds them in vi32 */
   bool vi32;

   /* Transform feedback buffers */
   struct hk_addr_range xfb[4];

   /* Is transform feedback enabled? */
   bool xfb_enabled;

   /* Internal transform feedback offset vec4.
    *
    * TODO: Strictly could be global.
    */
   uint64_t xfb_offsets;

   /* Pointer to the GPU memory backing active transform feedback queries,
    * per-stream. Zero if no query is bound.
    */
   uint64_t xfb_query[4];

   /* The active mesh primitives generated query's report, else zero */
   uint64_t mesh_prims_query;

   struct hk_index_buffer_state index;
   enum agx_primitive topology;
   enum agx_object_type object_type;

   /* G15: the viewports last emitted were a mesh line draw's (hk_vp_lines) */
   bool vp_lines;

   /* G15: how many times the viewports the hardware clips at (hk_guard_band),
    * 0 before the first draw
    */
   uint8_t guard_band;

   /* G15: the occlusion query 2 word last emitted */
   uint32_t tib_written;

   /* Provoking vertex 0, 1, or 2. Usually 0 or 2 for FIRST/LAST. 1 can only be
    * set for tri fans.
    */
   uint8_t provoking;

   /* Whether triangles are rasterized conservatively, through the passthrough
    * geometry shader's conservative variant
    */
   bool conservative;

   /* Whether the mesh draws run in G15's mesh hardware (hk_mesh_hw_usable) */
   bool mesh_hw;

   struct {
      enum agx_visibility_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware contraint).
       */
      uint16_t index;
   } occlusion;

   /* Fast linked shader data structures */
   uint64_t varyings;
   struct agx_varyings_vs linked_varyings;

   uint32_t linked_dirty;
   struct hk_linked_shader *linked[MESA_SHADER_STAGES];

   /* What the linked programs' keys held that no dirty bit tells of
    * (hk_vs_key_dirty, hk_fs_key_dirty) */
   struct {
      /* The vertex key takes the draw's index size and restart */
      bool vs_per_draw;
      bool vs_dynamic_strides;
      bool fs_statistics, fs_conservative, fs_depth_never;
      uint8_t fs_depth_bounds;
   } key;

   /* The draw's depth bounds test (HK_DBT_*) */
   uint8_t depth_bounds;
   bool generate_primitive_id;

   /* The dwords of per-primitive data that the PPP was last told of */
   uint32_t ppp_prim_dwords;

   /* Whether blend constants are required by the active blend state */
   bool uses_blend_constant;

   /* Tessellation state */
   struct {
      uint64_t out_draws;
      uint64_t grids;
      struct hk_tess_info info;
      enum mesa_prim prim;

      /* The draw runs on G15's hardware tessellator (HK_PERFTEST=hwtess),
       * decided per draw: the TES's hardware tessellation variant is the
       * hardware vertex shader.
       */
      bool hw;

      /* The draw's vertex and control shaders run as one program, decided per
       * draw: the vertex shader's HK_VS_VARIANT_TCS */
      bool merged;

      /* The hardware tessellator's factor buffer, its size and the patches
       * of the draw, unrolled over its instances
       */
      uint64_t hw_factors;
      uint64_t hw_factors_size_B;
      uint32_t hw_patches;
   } tess;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct hk_compute_state {
   struct hk_descriptor_state descriptors;
   struct hk_api_shader *shader;
};

#define HK_SHADER_STAGE_ALL_RT                                                 \
   (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |         \
    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |       \
    VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)

struct hk_rt_state {
   struct hk_descriptor_state descriptors;

   /* The bound pipeline's kernel (hk_rt_pipeline.c) */
   struct hk_api_shader *shader;
   VkDeviceSize stack_size;
};

struct hk_cmd_push {
   void *map;
   uint64_t addr;
   uint32_t range;
   bool no_prefetch;
};

struct hk_scratch_req {
   bool main;
   bool preamble;
};

/*
 * Represents a firmware timestamp request.  Handle is a kernel timestamp object
 * handle, not a GEM handle.
 *
 * The kernel/firmware uses the handle/offset_B to write. We use the address to
 * read the results back. We could deduplicate this, but this is convenient.
 */
struct agx_timestamp_req {
   uint64_t addr;
   uint32_t handle;
   uint32_t offset_B;
};

/*
 * hk_cs represents a single control stream, to be enqueued either to the
 * CDM or VDM for compute/3D respectively.
 */
enum hk_cs_type {
   HK_CS_CDM,
   HK_CS_VDM,
};

/* A Depth bias/Scissor word in a VDM stream's PPP state: where it is and its
 * value as recorded (hk_flush_vp_state) */
struct hk_vp_word {
   uint32_t *map;
   uint32_t value;
};

struct hk_cs {
   struct list_head node;

   /* Parent command buffer. Convenience. */
   struct hk_cmd_buffer *cmd;

   /* Data master */
   enum hk_cs_type type;

   /* Address of the root control stream for the job */
   uint64_t addr;

   /* Fat pointer to the start of the current chunk of the control stream */
   struct agx_ptr chunk;

   /* Start pointer of the root control stream */
   void *start;

   /* Current pointer within the control stream */
   void *current;

   /* End pointer of the current chunk of the control stream */
   void *end;

   /* G15, HK_G15_VDMCALL (experimental): where the draw's words start, past
    * hk_flush_gfx_state's space check, for a draw moved into a called
    * sub-stream */
   void *draw_start;

   /* Whether a draw's vertex stage picks a layer */
   bool writes_layer;

   /* The far corner of the draws' scissors: a pass without attachments does
    * nothing past it. 0: not known. */
   uint32_t clip_width, clip_height;

   /* Whether a hardware mesh draw went out, after Metal's barrier */
   bool mesh_hw_barrier;

   /* Whether the sampler heap is required. Although we always must maintain the
    * heap for correctness, it's often not necessary since we can push lots of
    * samplers (especially for GL/DX11-era engines).
    */
   bool uses_sampler_heap;

   /* A dispatch issues ray queries on the ray unit (hk_ray_unit) */
   bool uses_ray_unit;

   /* A VDM control stream's vertex or fragment stage issues ray queries on
    * the ray unit: the render command carries that stage's state
    */
   bool ray_unit_vs, ray_unit_fs;

   /* The largest thread-private stack, in bytes a thread, of the programs
    * that issue ray queries on the unit: a CDM stream's, a VDM stream's
    * vertex and fragment stages' (the ray-query state's thread_stack, which
    * the kernel sizes the pool by)
    */
   uint32_t ray_unit_stack, ray_unit_vs_stack, ray_unit_fs_stack;

   /* Scratch requirements */
   struct {
      union {
         struct hk_scratch_req vs;
         struct hk_scratch_req cs;
      };

      struct hk_scratch_req fs;
   } scratch;

   /* Immediate writes, type libagx_imm_write. These all happen in parallel at
    * the end of the control stream. This accelerates queries. Implies CDM.
    */
   struct util_dynarray imm_writes;

   /* G15: a stream of what queries report behind a render. Only later compute
    * streams read it, so the next render need not wait for it. Implies CDM.
    */
   bool post_gfx;

   /* CDM: the step from 1 (hk_cmd_buffer::marks_steps) whose work this is, if
    * the submission finds that it asks for marks_work (enum agx_marks_work) */
   uint32_t marks_step;
   uint8_t marks_work;

   /* A post_gfx stream with a buffer marker's write
    * (hk_CmdWriteMarkerToMemoryAMD): a barrier may order it before a later
    * render's writes, so the next render waits for it.
    */
   bool marker;

   /* CDM: the launches that may run after a later render (hk_queue.c's render
    * chains): a post_gfx stream's, which report what the render before them
    * did, and buffer markers' writes. A stream whose launches are all such
    * moves behind a render chain it sits in.
    */
   uint32_t movable_cmds;

   /* CDM: the launches that clear a pass with no draw (hk_clear_fast) */
   uint32_t clear_cmds;

   /* VDM, G15: the stream is the last of a render pass instance that
    * suspends (VK_RENDERING_SUSPENDING_BIT), or the first of one that resumes
    * (VK_RENDERING_RESUMING_BIT): at submission a suspending stream and the
    * resuming one after it run as one render (hk_queue.c)
    */
   bool suspends, resumes;

   /* VDM: its render's end-of-tile programs resolve (eot_resolve) */
   bool resolves;

   /* VDM: the stream's render pass instance goes on in another one: the pass
    * is split (a barrier, the depth bias' kind), or suspended and resumed. All
    * its tiles hold is then needed, whatever the store ops: it stores with the
    * partial words and programs, and if its load ops clear (clears), the tiles
    * that nothing is drawn in too (hk_queue.c).
    */
   bool goes_on, clears;

   /* VDM: where the stream's terminate is, which a render chain makes a link
    * to the next stream (term_linked until the next submission)
    */
   uint32_t *terminate;
   bool term_linked;

   /* VDM: the render pass instance's image views, colour then depth and
    * stencil, which the streams of a render chain share */
   const void *att_views[HK_MAX_RTS + 2];

   /* VDM, rpmerge: the stream is the last of a render pass
    * instance that the next one in this command buffer continues
    * (merge_next), or the first of that next one (merge_prev, with what the
    * barriers between ask: HK_RPM_ORDER_*): a submission runs them as a
    * render chain's streams (hk_queue.c) */
   bool merge_next, merge_prev;
   uint8_t merge_order;

   /* VDM, rpsubset: of a merge_prev stream, its pass is on some of the targets
    * of the one before (struct hk_rp_subset), whose render ends with it: in
    * that render the end-of-tile program is joined_eot, which stores the
    * others too. subset_no_images: only if its shaders access no image. */
   bool subset, subset_no_images;
   struct hk_bg_eot joined_eot;

   /* VDM, xrpm (rpmerge across command buffers, unless
    * HK_PERFTEST=noxrpmerge): the stream is its command buffer's last and
    * ends a render pass instance the first pass of a later command buffer
    * may continue (xrpm_tail; xrpm_susp: it suspends, and a pass that
    * resumes it with no stream of its own ends it), or its command buffer's
    * first and begins a pass that may continue the one before
    * (xrpm_first; xrpm_clear: a clear in its background program,
    * xrpm_store_none: colour attachments it does not store). The pass's
    * shape, and for a tail what it stored and what the barriers after it in
    * its command buffer ask (as struct hk_rpm_state's) */
   bool xrpm_tail, xrpm_susp, xrpm_first, xrpm_clear;
   uint8_t xrpm_store_none;

   /* xrpm: for a first, the attachments its ops write (hk_rp_merge_writes) */
   uint16_t xrpm_writes;
   struct {
      uint32_t color_count, layer_count, view_mask, samples;
      uint8_t stored, order;
      uint16_t release;
      VkPipelineStageFlags2 reach;
   } xrpm;

   /* VDM: a draw's fragment shader writes memory, reads input attachments, and
    * samples, reads or writes an image */
   bool fs_stores;
   bool fs_input_attachments;
   bool fs_images;

   /* VDM: a draw of the application's, whose shaders and vertex fetch may read
    * any memory (meta's in a pass, its clears, read their own alone) */
   bool app_draws;

   /* VDM: the ZLS word before hk_trim_zls, and the depth and stencil
    * accesses of its pass's draws (HK_ZS_*; all of its attachments' for a
    * stream that is not its pass's last): a render chain that joins passes
    * loads and stores what its streams use (hk_queue.c) */
   struct agx_zls_control_packed zls_full;
   uint8_t zs_use;

   /* VDM: every Depth bias/Scissor word the stream wrote (struct hk_vp_word),
    * its indices into this stream's arrays; a render chain adds the arrays'
    * offsets in the chain's (vp_rebased until the next submission)
    */
   struct util_dynarray vp_words;
   bool vp_rebased;

   /* G15 CDM: a launch since the last barrier. Launches between Vulkan's
    * barriers run unordered (as Metal's concurrent encoder's); a stream's end
    * and an ordered launch after them emit the barrier (hk_cdm_order).
    */
   bool cdm_unordered;

   /* G15 CDM: launches kept back until the stream's next barrier, which they
    * follow (struct hk_held_launch, hk_cdm_hold)
    */
   struct util_dynarray held;

   /* G15 CDM: the last barrier emitted, between two launches of the job
    * (agx_cdm_barrier_in_job) until the stream's end makes it the job's last
    * (hk_cdm_end_job)
    */
   uint32_t *cdm_last_barrier;

   /* Statistics */
   struct {
      uint32_t calls, cmds, flushes, merged;
   } stats;

   /* Timestamp writes: compute end / fragment end, and a compute stream's
    * start, written before its first launch
    */
   struct {
      struct agx_timestamp_req start, end;
   } timestamp;

   /* Remaining state is for graphics only, ignored for compute */
   struct agx_tilebuffer_layout tib;

   struct util_dynarray scissor, depth_bias;
   uint64_t uploaded_scissor, uploaded_zbias;

   /* We can only set ppp_multisamplectl once per batch. has_sample_locations
    * tracks if we've committed to a set of sample locations yet. vk_meta
    * operations do not set has_sample_locations since they don't care and it
    * would interfere with the app-provided samples.
    *
    */
   bool has_sample_locations;
   uint32_t ppp_multisamplectl;

   struct hk_render_registers cr;

   /* Active restart index if one is set. Zero if there is no restart index set
    * yet, since Vulkan does not allow zero restart indices (unlike OpenGL).
    * This is used in place of dirty tracking, because dirty tracking
    * restart indices is complicated and just checking the saved value is cheap.
    */
   uint32_t restart_index;
};

/*
 * Helper to merge two compute control streams, concatenating the second control
 * stream to the first one. Must sync with hk_cs.
 */
static inline void
hk_cs_merge_cdm(struct hk_cs *a, const struct hk_cs *b)
{
   assert(a->type == HK_CS_CDM && b->type == HK_CS_CDM);
   assert(a->cmd == b->cmd);
   assert(!a->timestamp.end.handle && !b->timestamp.start.handle);
   assert(!a->cdm_unordered && "a stream ends ordered (hk_cdm_order)");
   assert(!a->held.size && !b->held.size && "and holds nothing back");

   agx_cdm_jump(a->current, b->addr);
   a->current = b->current;
   a->chunk = b->chunk;

   a->uses_sampler_heap |= b->uses_sampler_heap;
   a->uses_ray_unit |= b->uses_ray_unit;
   a->ray_unit_stack = MAX2(a->ray_unit_stack, b->ray_unit_stack);
   a->scratch.cs.main |= b->scratch.cs.main;
   a->scratch.cs.preamble |= b->scratch.cs.preamble;

   a->timestamp.end = b->timestamp.end;

   a->cr.wait_stores |= b->cr.wait_stores;
   for (unsigned i = 0; i < b->cr.ts_touch.count; ++i) {
      hk_ts_ranges_add(&a->cr.ts_touch, b->cr.ts_touch.r[i].lo,
                       b->cr.ts_touch.r[i].hi);
   }
   a->post_gfx &= b->post_gfx;
   a->marker |= b->marker;
   a->movable_cmds += b->movable_cmds;
   a->clear_cmds += b->clear_cmds;
   a->cdm_unordered = b->cdm_unordered;

   /* b's last barrier is the job's, unless b emitted none */
   if (b->stats.flushes)
      a->cdm_last_barrier = b->cdm_last_barrier;

   a->stats.calls += b->stats.calls;
   a->stats.cmds += b->stats.cmds;
   a->stats.flushes += b->stats.flushes;
   a->stats.merged++;
}

static inline uint64_t
hk_cs_current_addr(struct hk_cs *cs)
{
   return cs->chunk.gpu + ((uint8_t *)cs->current - (uint8_t *)cs->chunk.cpu);
}

struct hk_uploader {
   /** List of hk_cmd_bo */
   struct list_head bos;

   /* Current addresses */
   uint8_t *map;
   uint64_t base;
   uint32_t offset;
};

/* rpmerge: a render pass instance that ended, which the next may continue
 * as one render: its last stream (NULL for none), its attachments' views and
 * memory, the colour attachments it stored, its shape, and what the barriers
 * recorded since ask (HK_RPM_ORDER_*) */
struct hk_rpm_state {
   struct hk_cs *cs;
   const struct hk_image_view *views[HK_MAX_RTS + 2];
   struct {
      uint64_t lo, hi;
   } mem[HK_MAX_RTS + 2];
   uint32_t color_count, layer_count, view_mask, samples;
   uint8_t stored;
   uint8_t order;

   /* rpsubset: its tilebuffer's layout, and its steps on images with marks */
   struct agx_tilebuffer_layout tib;
   uint32_t marks_step[HK_MAX_RTS];

   /* rpmerge2 (unless HK_PERFTEST=norpmerge2): the stages the
    * attachments' accesses reach through the barriers recorded since
    * (hk_rp_merge_dependency) */
   VkPipelineStageFlags2 reach;

   /* xrpm (unless HK_PERFTEST=noxrpmerge): the pass suspended with cs, and
    * no pass has resumed it yet (susp), or one resumed it and ended with no
    * stream of its own, so that it ended with cs (resumed) */
   bool susp, resumed;

   /* xrpm: the attachments (by slot, views[]'s) whose memory a barrier
    * between made available to accesses other than as attachments inside a
    * render, which the next pass must write by its ops
    * (hk_rp_merge_dependency) */
   uint16_t release;
};

/* xrpm: a barrier recorded before a command buffer's first control stream,
 * as hk_rp_merge_dependency weighs it: its stages and accesses, and what it
 * names (an image's subresources, a buffer's range, or all memory); first: the
 * first of its command's; refuse: one no render honours (a queue family
 * transfer, accesses of VK_KHR_maintenance8's) */
struct hk_rpm_bar {
   VkPipelineStageFlags2 src, dst;
   VkAccessFlags2 src_access, dst_access;
   const struct hk_image *image;
   VkImageSubresourceRange range;
   uint64_t lo, hi;
   bool memory, first, refuse;
};

/* The most barriers a command buffer's head keeps for xrpm, past which its
 * first pass continues none */
#define HK_XRPM_MAX_BARS 64

struct hk_cmd_buffer {
   struct vk_command_buffer vk;

   struct {
      struct hk_graphics_state gfx;
      struct hk_compute_state cs;

      /* During VK_EXT_device_generated_commands: where the next root tables
       * go, for the kernels to fill.
       */
      struct agx_ptr dgc_roots;
      uint32_t dgc_roots_left;
      struct hk_rt_state rt;

      /* VK_EXT_conditional_rendering: the predicate's address while it is
       * active, else 0. hk_meta_begin suspends it.
       */
      struct {
         uint64_t addr;
         bool inverted;
      } cond;
   } state;

   /* The last background and end-of-tile programs by [store][partial]: most
    * passes take the ones of the pass before, and find them here without the
    * device's lock. Its release waits for the writes before it to land, the
    * ones to write-combined memory too, some 450 ns. */
   struct {
      struct agx_bg_eot_key key;
      struct agx_bg_eot_shader *shader;
   } bg_eot[2][2];

   /* Recording a resolve pass (of a render pass or vkCmdResolveImage) */
   bool resolving;

   /* VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: the command buffer may be
    * pending more than once, so a submission does not patch its streams
    * (hk_queue.c's render chains)
    */
   bool simultaneous;

   /* The next render's vertex_dep, vertex_dep_image and vertex_dep_exec
    * (struct hk_render_registers) */
   bool vertex_dep, vertex_dep_image, vertex_dep_exec;

   /* G15: no render recorded yet: the next is the command buffer's first
    * (head); no render whose vertex stage waits recorded yet (head_live), and
    * the barriers recorded until one is: their source stages (head_src) and
    * destination stages (head_dst), and the source stages of those that reach
    * the next render's vertex stage, as memory (head_mem) or through an image
    * (head_img). A chain from the writes that the command buffers before
    * made available runs through these (hk_queue_head). */
   bool head, head_live;
   VkPipelineStageFlags2 head_src, head_dst, head_mem, head_img;

   /* G15: at the end, what the barriers after the last render leave for the
    * next command buffer's first render: a dependency (tail_dep) or one
    * through images or of execution only (tail_soft), and the stages that
    * avail_mem and avail_img reach (tail_avail); whether it recorded a render
    * (rendered) */
   bool tail_dep, tail_soft, rendered;
   VkPipelineStageFlags2 tail_avail;

   /* The render pass instance suspended last has no control stream in its last
    * part, and that part began it or had a barrier: the part that resumes it
    * joins no render before it (hk_cs::resumes; in a later command buffer,
    * hk_chain_apart). */
   bool resume_apart;

   /* rpmerge: the render pass instance that ended last, which
    * the next may continue as one render (hk_rp_merge_begin) */
   struct hk_rpm_state rpm;

   /* xrpm: what the command buffer recorded before its first control
    * stream, which a submission weighs to join the last pass of a command
    * buffer before it to its first pass (hk_queue.c): the barriers (struct
    * hk_rpm_bar, by command), a render pass that resumed and ended with no
    * stream (resume_end, after bars_at_resume of them), and whether
    * something else that orders work came (refused) */
   struct {
      bool open, refused, resume_end;
      unsigned bars_at_resume, commands;
      struct util_dynarray bars;
   } xrpm;

   /* G15: the stages that writes from render work reach through barriers
    * that left the next render's vertex stage free, as memory (avail_mem)
    * or as an image's (avail_img), since the last render whose vertex stage
    * waited: a barrier from these stages may carry those writes on */
   VkPipelineStageFlags2 avail_mem, avail_img;

   struct {
      struct hk_uploader main, usc;
   } uploader;

   /* List of all recorded control streams */
   struct list_head control_streams;

   /* Current recorded control stream */
   struct {
      /* VDM stream for 3D */
      struct hk_cs *gfx;

      /* CDM stream for compute */
      struct hk_cs *cs;

      /* CDM stream that executes immediately before the current graphics
       * control stream. Used for geometry shading, tessellation, etc.
       */
      struct hk_cs *pre_gfx;

      /* CDM stream that will execute after the current graphics control stream
       * finishes. Used for queries.
       */
      struct hk_cs *post_gfx;
   } current_cs;

   /* Are we currently inside a vk_meta operation? This alters sample location
    * behaviour.
    */
   bool in_meta;

   /* Inside an acceleration-structure build (hk_CmdBuildAccelerationStructuresKHR):
    * on G15's ray unit, its dispatches unordered and its barriers kept in the
    * compute stream (hk_CmdPipelineBarrier2)
    */
   bool bvh_conc, bvh_stream;

   /* XXX: move me?
    *
    * Indirect draw generated by the indirect GS translator.
    */
   uint64_t geom_index_buffer;
   uint32_t geom_index_count;
   uint32_t geom_instance_count;

   /* The geometry heap whose address the command buffer recorded, a reference
    * on it, and whether the current render has emptied it */
   struct hk_geometry_heap *heap;
   bool uses_heap;

   /* Owned large BOs */
   struct util_dynarray large_bos;

   /* struct hk_marks_step: what it does to images with marks (hk_marks.h) */
   struct util_dynarray marks_steps;

   /* struct hk_marked_eot *, those of its renders */
   struct util_dynarray marked_eots;

   /* G15: the compute barriers without the write-back (uint32_t *), rewritten
    * with it when a submission finds the device's va_alias set
    */
   struct util_dynarray cdm_in_job;

   /* Video coding commands for the video queue (hk_video.c), and the
    * session and parameters being recorded with */
   struct {
      void *ctx;
      struct list_head ops;
      struct hk_video_session *session;
      struct vk_video_session_parameters *params;
   } video;
};

VK_DEFINE_HANDLE_CASTS(hk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops hk_cmd_buffer_ops;

static inline struct hk_cmd_pool *
hk_cmd_buffer_pool(struct hk_cmd_buffer *cmd)
{
   return (struct hk_cmd_pool *)cmd->vk.pool;
}

/*
 * The hardware vertex shader is supplied by the last geometry stage. The
 * geometry pipeline is vertex->tess->geometry so we search backwards. A mesh
 * pipeline has no vertex shader: its rasterization shader is the one.
 */
static inline struct hk_shader *
hk_bound_hw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];

   if (mesh && gfx->mesh_hw)
      return &mesh->variants[HK_MESH_VARIANT_HW];
   else if (mesh && gfx->conservative)
      return &mesh->variants[HK_MESH_VARIANT_RAST_CONSERVATIVE];
   else if (mesh)
      return &mesh->variants[HK_MESH_VARIANT_RAST];
   else if (gs && gfx->conservative)
      return &gs->variants[HK_GS_VARIANT_RAST_CONSERVATIVE];
   else if (gs)
      return &gs->variants[HK_GS_VARIANT_RAST];
   else if (tes && gfx->tess.hw)
      return &tes->variants[HK_TES_VARIANT_HW_TESS];
   else if (tes)
      return &tes->variants[HK_VS_VARIANT_HW];
   else
      return &vs->variants[HK_VS_VARIANT_HW];
}

static inline struct hk_shader *
hk_bound_sw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);

   if (!vs || hw_vs == &vs->variants[HK_VS_VARIANT_HW])
      return hw_vs;
   else if (gfx->tess.merged)
      return &vs->variants[HK_VS_VARIANT_TCS];
   else
      return &vs->variants[HK_VS_VARIANT_SW];
}

static inline struct hk_shader *
hk_bound_sw_vs_before_gs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *api = tes ?: vs;

   return &api->variants[HK_VS_VARIANT_SW];
}

/* Sizes are 64-bit: a draw's counts size some of these, and a size that wrapped
 * would give the GPU a small buffer to write past. One too large to allocate
 * sets the command buffer's error.
 */
struct agx_ptr hk_pool_alloc_internal(struct hk_cmd_buffer *cmd, uint64_t size,
                                      uint32_t alignment, bool usc);

uint64_t hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                        uint64_t size, uint32_t alignment);

static inline struct agx_ptr
hk_pool_alloc(struct hk_cmd_buffer *cmd, uint64_t size, uint32_t alignment)
{
   return hk_pool_alloc_internal(cmd, size, alignment, false);
}

static inline struct agx_ptr
hk_pool_usc_alloc(struct hk_cmd_buffer *cmd, uint64_t size, uint32_t alignment)
{
   return hk_pool_alloc_internal(cmd, size, alignment, true);
}

void hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_vdm_start(struct hk_cs *cs, bool usc_inval);
void hk_cmd_buffer_dependency(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info);

void hk_rp_merge_count(struct hk_device *dev, enum hk_rpm what);
void hk_rp_merge_report(struct hk_device *dev, bool final);
void hk_rp_merge_refuse(struct hk_cmd_buffer *cmd, enum hk_rpm why);
void hk_rp_merge_barrier(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info);
void hk_rp_merge_end(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_rp_merge_begin(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                       bool incomplete_render_area);
bool hk_rp_subset_admits(struct hk_cmd_buffer *cmd);
void hk_xrpm_barrier(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info);
void hk_xrpm_first(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   const VkRenderingInfo *info, bool incomplete_render_area);
void hk_xrpm_resume_end(struct hk_cmd_buffer *cmd);
void hk_xrpm_tail(struct hk_cmd_buffer *cmd);
bool hk_xrpm_joins(struct hk_device *dev, const struct hk_cs *a,
                   const struct hk_cs *b,
                   struct vk_command_buffer *const *between,
                   unsigned nr_between, uint8_t *order);
uint32_t hk_default_sample_positions(unsigned nr_samples);

/* A control stream's record, from the pool's free ones where it can: these come
 * with their arrays' storage, empty */
struct hk_cs *hk_cs_create(struct hk_cmd_buffer *cmd);
void hk_cs_destroy(struct hk_cs *cs);

static inline struct hk_cs *
hk_cmd_buffer_get_cs_general(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                             bool compute)
{
   if ((*ptr) == NULL) {
      /* Allocate root control stream. Most streams are short: it holds some
       * fifty draws beside the room hk_ensure_cs_has_space keeps free, and a
       * longer stream goes on in larger chunks. */
      size_t initial_size = 16384;
      struct agx_ptr root = hk_pool_alloc(cmd, initial_size, 1024);
      if (!root.cpu)
         return NULL;

      /* Allocate hk_cs for the new stream */
      struct hk_cs *cs = hk_cs_create(cmd);
      if (!cs) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }

      *cs = (struct hk_cs){
         .cmd = cmd,
         .type = compute ? HK_CS_CDM : HK_CS_VDM,
         .addr = root.gpu,
         .start = root.cpu,
         .chunk = root,
         .current = root.cpu,
         .end = root.cpu + initial_size,
         .post_gfx = ptr == &cmd->current_cs.post_gfx,
         .imm_writes = cs->imm_writes,
         .held = cs->held,
         .scissor = cs->scissor,
         .depth_bias = cs->depth_bias,
         .vp_words = cs->vp_words,
      };

      list_inithead(&cs->node);

      /* xrpm: the command buffer's head ends at its first stream */
      cmd->xrpm.open = false;

      bool before_gfx = (ptr == &cmd->current_cs.pre_gfx);

      /* Insert into the command buffer. We usually append to the end of the
       * command buffer, except for pre-graphics streams which go right before
       * the graphics workload. (This implies a level of out-of-order processing
       * that's allowed by Vulkan and required for efficient
       * geometry/tessellation shaders.)
       */
      if (before_gfx && cmd->current_cs.gfx) {
         list_addtail(&cs->node, &cmd->current_cs.gfx->node);
      } else {
         list_addtail(&cs->node, &cmd->control_streams);
      }

      *ptr = cs;

      if (!compute)
         hk_cs_init_graphics(cmd, cs);
   }

   assert(*ptr != NULL);
   return *ptr;
}

static inline struct hk_cs *
hk_cmd_buffer_get_cs(struct hk_cmd_buffer *cmd, bool compute)
{
   struct hk_cs **ptr = compute ? &cmd->current_cs.cs : &cmd->current_cs.gfx;
   return hk_cmd_buffer_get_cs_general(cmd, ptr, compute);
}

void hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            size_t space);

static inline uint64_t
hk_cs_alloc_for_indirect(struct hk_cs *cs, size_t size_B)
{
   hk_ensure_cs_has_space(cs->cmd, cs, size_B);

   uint64_t addr = hk_cs_current_addr(cs);
   cs->current += size_B;
   return addr;
}

static void
hk_cmd_buffer_dirty_all(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   vk_dynamic_graphics_state_dirty_all(dyn);
   gfx->dirty = ~0;
   gfx->shaders_dirty = ~0;
   gfx->linked_dirty = ~0;
   gfx->ppp_prim_dwords = UINT32_MAX;
   gfx->descriptors.root_dirty = true;
}

void hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_dispatch_timestamp_nop(struct hk_cmd_buffer *cmd);
void hk_cdm_order(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_cdm_end_job(struct hk_device *dev, struct hk_cs *cs);
void hk_va_alias_patch(struct hk_device *dev, struct hk_cmd_buffer *cmd);

static void
hk_cmd_buffer_end_compute_internal(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **ptr)
{
   if (*ptr) {
      struct hk_cs *cs = *ptr;

      /* G15's firmware from macOS 27 skips a CDM stream's timestamps, the
       * application's and the job's own times, when the stream launched
       * nothing, and a compute timestamp ends a stream of its own
       * (hk_CmdWriteTimestamp2): such a stream gets one thread to launch.
       * Not needed for macOS 14's firmware, harmless there.
       */
      if (ptr == &cmd->current_cs.cs &&
          (cs->timestamp.start.addr || cs->timestamp.end.addr) &&
          !cs->stats.cmds)
         hk_dispatch_timestamp_nop(cmd);

      /* This control stream may write immediates as it ends. Queue the writes
       * now that we're done emitting everything else.
       */
      if (cs->imm_writes.size) {
         hk_dispatch_imm_writes(cmd, cs);
      }

      /* What a post_gfx stream runs reports the render before it, and may run
       * later (hk_queue.c's render chains) */
      if (cs->post_gfx)
         cs->movable_cmds = cs->stats.cmds;

      /* What reads this stream's writes follows a barrier, also when a merge
       * makes it a later stream's start (merge_control_streams)
       */
      hk_cdm_order(cmd, cs);
   }

   *ptr = NULL;
}

static void
hk_cmd_buffer_end_compute(struct hk_cmd_buffer *cmd)
{
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
}

void hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd);
bool hk_clear_fast(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_clear_fast_report(struct hk_device *dev, bool final);
void hk_robust_batch_flush(struct hk_cmd_buffer *cmd);
struct hk_robust_batch *hk_robust_batch_begin(struct hk_cmd_buffer *cmd);
void hk_robust_batch_end(struct hk_cmd_buffer *cmd, struct hk_robust_batch *b);
void hk_dgc_vdm(struct hk_cmd_buffer *cmd, uint64_t params, uint64_t table,
                unsigned n, bool restart);
/* A second scope: its stages and those logically later */
VkPipelineStageFlags2 hk_second_scope(VkPipelineStageFlags2 dst);

/* Whether a dependency into those stages reaches a render's vertex stage */
bool hk_reaches_vertex_stage(VkPipelineStageFlags2 dst);

bool hk_ia_update_multi(struct hk_cmd_buffer *cmd, uint64_t draws,
                        uint32_t stride_B, uint64_t count, uint32_t n,
                        bool indexed, bool predicated);

/*
 * Drop an empty pass's stream, a render no more. What it took as one goes to
 * the next render: that it is its command buffer's first (hk_queue_head), and
 * the barriers before the pass, which order the renders after it too. Compute
 * work recorded in its place waits for the renders before it, but a render
 * behind that need not wait for it in its vertex stage (hk_queue.c).
 */
static inline void
hk_cmd_buffer_drop_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   assert(cs->type == HK_CS_VDM && !cs->stats.cmds);

   cmd->head |= cs->cr.vertex_dep_head;
   cmd->vertex_dep |= cs->cr.vertex_dep;
   cmd->vertex_dep_image |= cs->cr.vertex_dep_image;
   cmd->vertex_dep_exec |= cs->cr.vertex_dep_exec;

   list_del(&cs->node);
   hk_cs_destroy(cs);
}

static void
hk_cmd_buffer_end_graphics(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   bool g15 = hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15;

   /* clearfast: an empty pass's clears by compute, the pass
    * dropped (hk_cmd_buffer.c) */
   if (cs && cs->stats.cmds == 0 && g15) {
      bool kept = cmd->rpm.cs == cs;

      if (hk_clear_fast(cmd, cs)) {
         /* rpmerge: the pass is gone, its clears by compute */
         if (kept)
            cmd->rpm.cs = NULL;

         cs = NULL;
      }
   }

   /* G15 keeps an empty pass and clears through its background program. A
    * pass with nothing to clear only loads and stores its tiles back: it is
    * dropped. With a clear, the empty tiles are processed so that the
    * background program runs. */
   if (cs && cs->stats.cmds == 0 && g15 && !cs->cr.process_empty_tiles &&
       !cs->timestamp.end.handle) {
      const struct hk_rendering_state *render = &cmd->state.gfx.render;
      bool clears = render->depth_att.clear || render->stencil_att.clear;

      for (unsigned i = 0; i < render->color_att_count; ++i)
         clears |= render->color_att[i].clear;

      if (clears) {
         cs->cr.process_empty_tiles = true;
      } else {
         if (cmd->rpm.cs == cs)
            cmd->rpm.cs = NULL;

         hk_cmd_buffer_drop_graphics(cmd, cs);
         cs = NULL;
      }
   }

   if (cs && cs->stats.cmds == 0 && !g15) {
      hk_optimize_empty_vdm(cmd);
   } else if (cs) {
      assert((!cs->stats.cmds || cs->scissor.size) &&
             "each stream's first draw writes its scissor");

      /* Scissor and depth bias arrays are staged to dynamic arrays on the
       * CPU. When we end the control stream, they're done growing and are
       * ready for upload.
       */
      cs->uploaded_scissor =
         hk_pool_upload(cmd, cs->scissor.data, cs->scissor.size, 64);

      cs->uploaded_zbias =
         hk_pool_upload(cmd, cs->depth_bias.data, cs->depth_bias.size, 64);

      /* The arrays stay on the CPU too: a render chain copies them into its
       * own (hk_queue.c) */
      cs->terminate = cs->current;
      cs->current = agx_vdm_terminate(cs->current);
   }

   /* A multi-draw's robust index draws are written before the pass that
    * holds them */
   hk_robust_batch_flush(cmd);

   cmd->current_cs.gfx = NULL;

   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.pre_gfx);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   assert(cmd->current_cs.pre_gfx == NULL);
   assert(cmd->current_cs.post_gfx == NULL);

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
}

static inline uint64_t
hk_pipeline_stat_addr(struct hk_cmd_buffer *cmd,
                      VkQueryPipelineStatisticFlagBits stat)
{
   struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
   VkQueryPipelineStatisticFlags flags = root->draw.pipeline_stats_flags;

   if (flags & stat) {
      assert(!cmd->in_meta && "queries paused for meta");
      assert(util_bitcount(stat) == 1 && "by construction");

      /* Prefix sum to determine the compacted index in the query pool */
      uint32_t index = util_bitcount(flags & (stat - 1));

      return root->draw.pipeline_stats + (sizeof(uint64_t) * index);
   } else {
      /* Query disabled */
      return AGX_SCRATCH_PAGE_ADDRESS;
   }
}

static inline bool
hk_stat_enabled(uint64_t addr)
{
   return addr != AGX_SCRATCH_PAGE_ADDRESS;
}

void hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                                  const VkCommandBufferBeginInfo *pBeginInfo);
void hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                                 const VkCommandBufferBeginInfo *pBeginInfo);

void hk_cmd_invalidate_graphics_state(struct hk_cmd_buffer *cmd);
void hk_cmd_invalidate_compute_state(struct hk_cmd_buffer *cmd);

void hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                         const mesa_shader_stage *stages,
                         struct vk_shader **const shaders);

void hk_cmd_bind_graphics_shader(struct hk_cmd_buffer *cmd,
                                 const mesa_shader_stage stage,
                                 struct hk_api_shader *shader);

void hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                                struct hk_api_shader *shader);

void hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                               struct hk_addr_range addr_range);

static inline struct hk_descriptor_state *
hk_get_descriptors_state(struct hk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR:
      return &cmd->state.rt.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                          struct hk_descriptor_state *desc);

struct hk_meta_save {
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
   struct vk_dynamic_graphics_state dynamic;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];
   struct hk_addr_range vb0;
   struct hk_descriptor_set *desc0;
   bool has_push_desc0;
   bool heap;
   uint64_t set0_addr;
   enum agx_visibility_mode occlusion;
   uint64_t cond_addr;
   struct hk_push_descriptor_set push_desc0;
   VkQueryPipelineStatisticFlags pipeline_stats_flags;
   uint8_t push[HK_MAX_PUSH_SIZE];
};

void hk_meta_begin(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
                   VkPipelineBindPoint bind_point);
void hk_meta_end(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
                 VkPipelineBindPoint bind_point);
/* barrier: AGX_BARRIER_ALL for hk's own chained copies and fills,
 * AGX_BARRIER_NONE for the application's transfers (hk_transfer_barrier)
 */
void hk_cmd_copy(struct hk_cmd_buffer *cmd, uint64_t dst, uint64_t src,
                 size_t size, enum agx_barrier barrier);
void hk_fill_uint4(struct hk_cmd_buffer *cmd, uint64_t size_B, uint32_t layers,
                   enum agx_barrier barrier, uint64_t addr,
                   uint32_t layer_stride_uint4, const uint32_t value[4]);

void hk_cmd_fill(struct hk_cmd_buffer *cmd, uint64_t addr, size_t range,
                 uint32_t data, enum agx_barrier barrier);
void hk_image_transitions(struct hk_cmd_buffer *cmd,
                          const VkDependencyInfo *info);
bool hk_fill_metadata(struct hk_cmd_buffer *cmd, struct hk_image *image,
                      const VkImageSubresourceRange *range);
void hk_decompress_image(struct hk_cmd_buffer *cmd, struct hk_image *image);
void hk_cmd_dispatch_dgc(struct hk_cmd_buffer *cmd, uint64_t addr);
uint64_t hk_predicate_args(struct hk_cmd_buffer *cmd, uint64_t in,
                           uint64_t count, uint32_t n, uint32_t stride_B,
                           uint32_t words, bool gfx);
/* The draw is hk_draw's to change */
void hk_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id,
             struct agx_draw *draw);
void hk_draw_mesh(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                  struct agx_grid grid);
void hk_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer, uint32_t x,
                               uint32_t y, uint32_t z);

void hk_cmd_dispatch_indirect_addr(VkCommandBuffer commandBuffer,
                                   uint64_t addr);

void hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

/* The heaps a secondary command buffer inherits (hk_descriptor_heap.c) */
void hk_cmd_buffer_begin_heaps(struct hk_cmd_buffer *cmd,
                               const VkCommandBufferBeginInfo *pBeginInfo);

uint64_t hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

void hk_reserve_scratch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s);

uint32_t hk_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                             struct hk_linked_shader *linked);

unsigned hk_g15_stub_mode(void);
bool hk_g15_vdmcall(void);
uint32_t hk_upload_g15_stub_words(struct hk_cmd_buffer *cmd,
                                  struct hk_shader *s,
                                  struct hk_linked_shader *linked);
bool hk_g15_mdi_mode(void);
bool hk_g15_mdi_shared(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                       struct hk_linked_shader *linked);

uint64_t hk_upload_esl_va(struct hk_cmd_buffer *cmd,
                          const struct agx_esl_code *code,
                          enum agx_esl_stage stage, const uint8_t *usc);

void hk_spilled_rt_descs_g15(struct hk_cmd_buffer *cmd, uint8_t *dst);
void hk_usc_upload_spilled_rt_descs(struct agx_usc_builder *b,
                                    struct hk_cmd_buffer *cmd);

void hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs);

/* An ordered launch runs after every launch before it in its stream and
 * before every one after it: hk's own chained kernels. An unordered one (an
 * application's dispatch or transfer) is ordered only by Vulkan's barriers,
 * which end the stream.
 */
void hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                                 struct agx_cdm_launch_word_0_packed launch,
                                 uint32_t usc, struct agx_grid grid,
                                 struct agx_workgroup local_size, bool ordered);

void hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                          struct agx_shader_info *info, uint32_t usc,
                          struct agx_grid grid, struct agx_workgroup local_size,
                          bool ordered);

/* A launch that must follow the stream's unordered launches so far, and that
 * nothing before the stream's next ordered launch or end depends on: it waits
 * for the next barrier, so that several such pairs take one barrier.
 */
void hk_cdm_hold(struct hk_cs *cs, struct agx_shader_info *info, uint32_t usc,
                 struct agx_grid grid, struct agx_workgroup local_size);

static inline void
hk_dispatch_with_local_size(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, struct agx_grid grid,
                            struct agx_workgroup local_size, bool ordered)
{
   if (agx_is_shader_empty(&s->b))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t usc = hk_upload_usc_words(cmd, s, s->only_linked);

   hk_reserve_scratch(cmd, cs, s);
   hk_dispatch_with_usc(dev, cs, &s->b.info, usc, grid, local_size, ordered);
}

void hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         void *data, size_t data_size);

#define MESA_DISPATCH_PRECOMP hk_dispatch_precomp

void hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
                    bool after_gfx);

/* What a vertex shader's location reads */
struct hk_vertex_location {
   uint32_t binding;
   uint32_t offset_B;

   /* From there to the attribute's end, for the bounds */
   uint32_t size_B;

   /* As the shader's 32-bit loads take it */
   enum pipe_format format;
};

bool hk_vertex_location(const struct vk_vertex_input_state *vi, unsigned loc,
                        struct hk_vertex_location *out);

void agx_fill_velem_keys(const struct vk_vertex_input_state *vi,
                         uint64_t attribs_read, struct agx_velem_key *keys,
                         unsigned nr_keys);

struct agx_robustness hk_prolog_robustness(struct hk_device *dev);
