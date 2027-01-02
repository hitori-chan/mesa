/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include <assert.h>
#include "agx_abi.h"
#include "agx_bg_eot.h"
#include "agx_bo.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_device.h"
#include "agx_esl.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "agx_ppp.h"
#include "agx_tilebuffer.h"
#include "agx_usc.h"
#include "agx_uvs.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_geometry_heap.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_marks.h"
#include "hk_physical_device.h"
#include "hk_private.h"
#include "hk_shader.h"

#include "asahi/genxml/agx_pack.h"
#include "asahi/libagx/compression.h"
#include "asahi/libagx/heap.h"
#include "asahi/libagx/libagx.h"
#include "asahi/libagx/query.h"
#include "asahi/libagx/tessellator.h"
#include "poly/geometry.h"
#include "util/blend.h"
#include "util/format/format_utils.h"
#include "util/format/u_formats.h"
#include "util/half_float.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_prim.h"
#include "vulkan/vulkan_core.h"
#include "layout.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_intrinsics.h"
#include "nir_lower_blend.h"
#include "nir_xfb_info.h"
#include "pool.h"
#include "shader_enums.h"
#include "vk_blend.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_pipeline.h"
#include "vk_render_pass.h"
#include "vk_shader.h"
#include "vk_standard_sample_locations.h"
#include "vk_util.h"

#define IS_DIRTY(bit) BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_##bit)

#define IS_SHADER_DIRTY(bit)                                                   \
   (cmd->state.gfx.shaders_dirty & BITFIELD_BIT(MESA_SHADER_##bit))

#define IS_LINKED_DIRTY(bit)                                                   \
   (cmd->state.gfx.linked_dirty & BITFIELD_BIT(MESA_SHADER_##bit))

/* CTS coverage of indirect draws is pretty bad, so it's helpful to be able to
 * get some extra smoke testing.
 */
#define HK_TEST_INDIRECTS (0)

UNUSED static inline void
print_draw(struct agx_draw d, FILE *fp)
{
   if (agx_is_indirect(d.b))
      fprintf(fp, "indirect (buffer %" PRIx64 "):", d.b.ptr);
   else
      fprintf(fp, "direct (%ux%u):", d.b.count[0], d.b.count[1]);

   if (d.index_size)
      fprintf(fp, " index_size=%u", agx_index_size_to_B(d.index_size));
   else
      fprintf(fp, " non-indexed");

   if (d.restart)
      fprintf(fp, " restart");

   if (d.index_bias)
      fprintf(fp, " index_bias=%u", d.index_bias);

   if (d.start)
      fprintf(fp, " start=%u", d.start);

   if (d.start_instance)
      fprintf(fp, " start_instance=%u", d.start_instance);

   fprintf(fp, "\n");
}

static bool
hk_rast_discard(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* A non-zero rasterization stream acts as a rasterizer discard unless
    * there's a multistream geometry shader bound.
    */
   if (dyn->rs.rasterization_stream != 0) {
      struct hk_api_shader *gs = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
      return !gs || !gs->variants[HK_GS_VARIANT_COUNT].info.gs.multistream;
   }

   return dyn->rs.rasterizer_discard_enable;
}

static void
hk_cmd_buffer_dirty_render_pass(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* These depend on color attachment count */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

   /* These depend on the depth/stencil format */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);

   /* This may depend on render targets for ESO */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);

   /* This may depend on render targets */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
}

void
hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                             const VkCommandBufferBeginInfo *pBeginInfo)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
       (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
      char gcbiar_data[VK_GCBIARR_DATA_SIZE(HK_MAX_RTS)];
      const VkRenderingInfo *resume_info =
         vk_get_command_buffer_inheritance_as_rendering_resume(
            cmd->vk.level, pBeginInfo, gcbiar_data);
      if (resume_info) {
         hk_CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), resume_info);
      } else {
         const VkCommandBufferInheritanceRenderingInfo *inheritance_info =
            vk_get_command_buffer_inheritance_rendering_info(cmd->vk.level,
                                                             pBeginInfo);
         assert(inheritance_info);

         struct hk_rendering_state *render = &cmd->state.gfx.render;
         render->flags = inheritance_info->flags;
         render->area = (VkRect2D){};
         render->layer_count = 0;
         render->view_mask = inheritance_info->viewMask;
         render->tilebuffer.nr_samples = inheritance_info->rasterizationSamples;

         render->color_att_count = inheritance_info->colorAttachmentCount;
         for (uint32_t i = 0; i < render->color_att_count; i++) {
            render->color_att[i].vk_format =
               inheritance_info->pColorAttachmentFormats[i];
         }
         render->depth_att.vk_format = inheritance_info->depthAttachmentFormat;
         render->stencil_att.vk_format =
            inheritance_info->stencilAttachmentFormat;

         const VkRenderingAttachmentLocationInfoKHR att_loc_info_default = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
            .colorAttachmentCount = inheritance_info->colorAttachmentCount,
         };
         const VkRenderingAttachmentLocationInfoKHR *att_loc_info =
            vk_get_command_buffer_rendering_attachment_location_info(
               cmd->vk.level, pBeginInfo);
         if (att_loc_info == NULL)
            att_loc_info = &att_loc_info_default;

         vk_cmd_set_rendering_attachment_locations(&cmd->vk, att_loc_info);

         hk_cmd_buffer_dirty_render_pass(cmd);
      }
   }

   hk_cmd_buffer_dirty_all(cmd);

   /* If multiview is disabled, always read 0. If multiview is enabled,
    * hk_set_view_index will dirty the root each draw.
    */
   cmd->state.gfx.descriptors.root.draw.view_index = 0;
   cmd->state.gfx.descriptors.root_dirty = true;
}

void
hk_cmd_invalidate_graphics_state(struct hk_cmd_buffer *cmd)
{
   hk_cmd_buffer_dirty_all(cmd);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "...There is one exception to this rule - if the primary command
    *    buffer is inside a render pass instance, then the render pass and
    *    subpass state is not disturbed by executing secondary command
    *    buffers."
    *
    * We need to reset everything EXCEPT the render pass state.
    */
   struct hk_rendering_state render_save = cmd->state.gfx.render;
   memset(&cmd->state.gfx, 0, sizeof(cmd->state.gfx));
   cmd->state.gfx.render = render_save;
}

static void
hk_attachment_init(struct hk_attachment *att,
                   const VkRenderingAttachmentInfo *info)
{
   if (info == NULL || info->imageView == VK_NULL_HANDLE) {
      *att = (struct hk_attachment){
         .iview = NULL,
      };
      return;
   }

   VK_FROM_HANDLE(hk_image_view, iview, info->imageView);
   *att = (struct hk_attachment){
      .flags = vk_get_rendering_attachment_flags(info),
      .vk_format = iview->vk.format,
      .iview = iview,
      .load_op = info->loadOp,
      .store_op = info->storeOp,
      .layout = info->imageLayout,
   };

   if (info->resolveMode != VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(hk_image_view, res_iview, info->resolveImageView);
      att->resolve_mode = info->resolveMode;
      att->resolve_iview = res_iview;
      att->resolve_layout = info->resolveImageLayout;
   }
}

/* The attachment as the render pass began with it, for the background and
 * end-of-tile programs */
static VkRenderingAttachmentInfo
hk_attachment_info(const struct hk_attachment *att)
{
   VkRenderingAttachmentInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(att->iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = att->resolve_mode,
      .resolveImageView = hk_image_view_to_handle(att->resolve_iview),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = att->load_op,
      .storeOp = att->store_op,
   };

   static_assert(sizeof(info.clearValue) == sizeof(att->clear_colour));
   memcpy(&info.clearValue, att->clear_colour, sizeof(info.clearValue));
   return info;
}

VKAPI_ATTR void VKAPI_CALL
hk_GetRenderingAreaGranularityKHR(
   VkDevice device, const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   *pGranularity = (VkExtent2D){.width = 1, .height = 1};
}

static bool
is_attachment_stored(const VkRenderingAttachmentInfo *att)
{
   /* When resolving, we store the intermediate multisampled image as the
    * resolve is a separate control stream. This could be optimized.
    */
   return att->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
          att->resolveMode != VK_RESOLVE_MODE_NONE;
}

/* G15: the background or end-of-tile program's entry program (agx_esl.h)
 * for its USC words and its pass's tilebuffer (NULL for none yet); 0 when G15
 * cannot build it yet */
static uint64_t
hk_bg_eot_esl(struct hk_cmd_buffer *cmd, const uint8_t *usc,
              struct agx_bg_eot_shader *shader,
              const struct agx_tilebuffer_layout *tib, enum agx_esl_stage stage)
{
   struct agx_esl_code code =
      agx_esl_code_for_shader(shader->ptr, shader->binary, &shader->info, NULL);

   code.tib = tib;
   code.cache = &shader->esl;
   return hk_upload_esl_va(cmd, &code, stage, usc);
}

/* G15's block write takes the descriptor's address in a 64-bit uniform per
 * render target (the entry program loads it from memory: demo15's
 * end-of-tile data holds a pointer to the descriptor). There are no texture
 * state registers. */
static uint64_t
hk_upload_pbe_ptr_g15(struct hk_cmd_buffer *cmd,
                      const struct agx_pbe_packed *desc)
{
   uint64_t words[4] = {0};
   memcpy(words, desc, sizeof(*desc));

   /* Apple's descriptors are 32 bytes: the hardware may read the fourth word
    * of one, so the padding is zero. It ignores the low 5 bits of the
    * descriptor's address. */
   uint64_t desc_va = hk_pool_upload(cmd, words, sizeof(words), 32);
   return hk_pool_upload(cmd, &desc_va, sizeof(desc_va), 8);
}

/* Ahead of a clear of the whole view the runtime of render pass objects leaves
 * an attachment's change of layout to the driver. Marks alone ask for anything:
 * then it is a barrier, as every other change, and what the image held goes. */
static void
hk_marks_initial_layouts(struct hk_cmd_buffer *cmd,
                         const VkRenderingInfo *pRenderingInfo)
{
   VkImageMemoryBarrier2 barriers[HK_MAX_RTS];
   uint32_t count = 0;

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att =
         &pRenderingInfo->pColorAttachments[i];
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);

      if (!view || !container_of(view->vk.image, struct hk_image, vk)->marks ||
          !vk_find_struct_const(att->pNext,
                                RENDERING_ATTACHMENT_INITIAL_LAYOUT_INFO_MESA))
         continue;

      barriers[count++] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = att->imageLayout,
         .image = vk_image_to_handle(view->vk.image),
         .subresourceRange = vk_image_view_subresource_range(&view->vk),
      };
   }

   if (count) {
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(cmd),
                             &(VkDependencyInfo){
                                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                .imageMemoryBarrierCount = count,
                                .pImageMemoryBarriers = barriers,
                             });
   }
}

/* The pass's steps for what its end-of-tile programs store: once for all its
 * streams. Every target counts, whatever its store op, as a partial render
 * stores them all. A spilled one's draws write its texels themselves
 * (hk_decompress_spilled). */
static void
hk_marks_begin_render(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const bool resumes = render->flags & VK_RENDERING_RESUMING_BIT;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      struct hk_attachment *att = &render->color_att[i];

      if (att->iview && !render->tilebuffer.spilled[i])
         att->marks_step = hk_marks_render(cmd, att->iview, !resumes);

      /* Its last part alone resolves */
      if (render->eot_resolve & BITFIELD_BIT(i))
         att->resolve_marks_step =
            hk_marks_render(cmd, att->resolve_iview, true);
   }
}

/* One store of an end-of-tile program: its descriptor's address in uniform
 * start. With marks, which descriptor is known as the program is submitted. */
static void
hk_eot_store(struct hk_cmd_buffer *cmd, struct agx_usc_builder *b,
             struct hk_marked_eot *marked, const uint8_t *usc, unsigned start,
             const struct hk_image_view *view, uint32_t step, bool layered)
{
   const struct agx_pbe_packed *desc =
      layered ? &view->planes[0].layered_eot : &view->planes[0].eot;
   uint64_t slot = hk_upload_pbe_ptr_g15(cmd, desc);

   if (step && marked) {
      const struct agx_pbe_packed *plain = layered
                                              ? &view->planes[0].layered_eot_plain
                                              : &view->planes[0].eot_plain;

      marked->stores[marked->count++] = (struct hk_marked_store){
         .step = step,
         .usc_offset = b->head - usc,
         .start = start,
         .slots = {slot, hk_upload_pbe_ptr_g15(cmd, plain)},
      };
   }

   agx_usc_uniform(b, start, 4, slot);
}

/* Keep what the submission needs to write the program, with the command
 * buffer */
static struct hk_marked_eot *
hk_keep_marked_eot(struct hk_cmd_buffer *cmd, const struct hk_marked_eot *marked,
                   const uint8_t *usc, struct agx_bg_eot_shader *shader,
                   const struct agx_tilebuffer_layout *tib)
{
   struct hk_marked_eot *m = malloc(sizeof(*m));
   if (!m) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   *m = *marked;
   memcpy(m->usc, usc, sizeof(m->usc));
   m->tib = *tib;
   m->code =
      agx_esl_code_for_shader(shader->ptr, shader->binary, &shader->info, NULL);
   m->code.tib = &m->tib;
   m->code.cache = &shader->esl;

   util_dynarray_append(&cmd->marked_eots, m);
   return m;
}

/* A background or end-of-tile program of the pass. joined: the end-of-tile
 * program of the render the pass ends for the one before it, on more targets
 * (rpsubset), which stores the others too. */
static struct hk_bg_eot
hk_build_bg_eot(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                bool store, bool partial_render, bool resolves,
                bool incomplete_render_area, bool joined)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   /* The render targets of the tilebuffer: the pass's attachments, each at its
    * own index but in the tiles of the pass before */
   struct {
      const VkRenderingAttachmentInfo *info;
      const struct hk_image_view *view;
      uint32_t marks_step;
   } rts[HK_MAX_RTS] = {0};

   /* Construct the key */
   struct agx_bg_eot_key key = {.tib = render->tilebuffer};
   static_assert(AGX_BG_EOT_NONE == 0, "default initializer");

   key.tib.layered = (render->cr.layers > 1);

   bool needs_textures_for_spilled_rts =
      agx_tilebuffer_spills(&render->tilebuffer) && !partial_render && !store;

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att_info = &info->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE)
         continue;

      unsigned rt = render->subset.taken ? render->subset.slot[i] : i;
      rts[rt].info = att_info;
      rts[rt].view = render->color_att[i].iview;
      rts[rt].marks_step = render->color_att[i].marks_step;

      /* Partial render programs exist only to store/load the tilebuffer to
       * main memory. When render targets are already spilled to main memory,
       * there's nothing to do.
       */
      if (key.tib.spilled[rt] && (partial_render || store))
         continue;

      if (store) {
         bool should_store = is_attachment_stored(att_info);

         /* Resolved here, the samples are stored only for their own sake or
          * for the render pass resuming this one */
         if (resolves && (render->eot_resolve & BITFIELD_BIT(i))) {
            assert(rt == i && "a pass that resolves joins no other's tiles");
            key.resolve |= BITFIELD_BIT(rt);
            should_store = att_info->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                           (render->flags & VK_RENDERING_SUSPENDING_BIT);
         }

         /* Partial renders always need to flush to memory. */
         should_store |= partial_render;

         if (should_store)
            key.op[rt] = AGX_EOT_STORE;
      } else {
         bool load = att_info->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
         bool clear = att_info->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;

         /* The background program used for partial renders must always load
          * whatever was stored in the mid-frame end-of-tile program.
          */
         load |= partial_render;

         /* With an incomplete render area, we're forced to load back tiles and
          * then use the 3D pipe for the clear.
          */
         load |= incomplete_render_area;

         /* Don't read back spilled render targets, they're already in memory */
         load &= !key.tib.spilled[rt];

         /* This is a very frustrating corner case. From the spec:
          *
          *     VK_ATTACHMENT_STORE_OP_NONE specifies the contents within the
          *     render area are not accessed by the store operation as long as
          *     no values are written to the attachment during the render pass.
          *
          * With VK_ATTACHMENT_STORE_OP_NONE, we suppress stores on the main
          * end-of-tile program. Unfortunately, that's not enough: we also need
          * to preserve the contents throughout partial renders. The easiest way
          * to do that is forcing a load in the background program, so that
          * partial stores for unused attachments will be no-op'd by writing
          * existing contents.
          *
          * Optimizing this would require nontrivial tracking. Fortunately,
          * this is all Android gunk and we don't have to care too much for
          * dekstop games. So do the simple thing.
          */
         bool no_store = (att_info->storeOp == VK_ATTACHMENT_STORE_OP_NONE);
         bool no_store_wa = no_store && !load && !clear;
         if (no_store_wa) {
            perf_debug(cmd, "STORE_OP_NONE workaround");
         }

         load |= no_store_wa;

         /* Don't apply clears for spilled render targets when we clear the
          * render area explicitly after.
          */
         if (key.tib.spilled[rt] && incomplete_render_area)
            continue;

         if (load)
            key.op[rt] = AGX_BG_LOAD;
         else if (clear)
            key.op[rt] = AGX_BG_CLEAR;
      }
   }

   if (joined) {
      assert(store && render->subset.taken);

      u_foreach_bit(rt, render->subset.rest) {
         rts[rt].view = render->subset.views[rt];
         rts[rt].marks_step = render->subset.marks_step[rt];
         key.op[rt] = AGX_EOT_STORE;
      }
   }

   /* The stored depth's copy (hk_add_depth_slot): the clear's value in the
    * depth buffer's precision (D16's k as the hardware reads it back, k /
    * 65535 rounded once), else the depth buffer's contents, which the stream
    * before stored */
   if (key.tib.depth_slot && !store) {
      const VkRenderingAttachmentInfo *z = info->pDepthAttachment;

      if (z->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && !partial_render &&
          !incomplete_render_area) {
         float d = z->clearValue.depthStencil.depth;
         if (render->depth_att.vk_format == VK_FORMAT_D16_UNORM)
            d = agx_depth_to_unorm16(d) / 65535.0f;

         key.depth_op = AGX_BG_CLEAR;
         key.depth_clear = fui(d);
      } else {
         key.depth_op = AGX_BG_LOAD;
      }
   }

   /* G15 has no texture or sampler state registers (agx_bg_eot.h): a
    * loading program reads its render targets' descriptors through a table
    * at u0 (the texture of render target rt at entry 2 * rt) and its sampler
    * through a second pair, ahead of the clear colours, as Gallium's */
   bool g15 = dev->dev.params.gpu_generation >= 15;
   struct agx_ptr g15_tex = {0};

   if (g15)
      agx_bg_eot_key_set_g15_sampler(&key);

   /* Begin building the pipeline: a binding per render target and one per
    * resolved target */
   size_t usc_size = agx_usc_size(3 + 2 * HK_MAX_RTS);

   /* G15 reads the words back to build the entry program and the GPU never
    * sees them: on the stack, the pool's mapping being write-combined
    * (hk_upload_usc_words) */
   alignas(16) uint8_t stack[HK_USC_WORDS_STACK];
   struct agx_ptr t = {0};

   if (g15 && usc_size <= sizeof(stack))
      t.cpu = stack;
   else
      t = hk_pool_usc_alloc(cmd, usc_size, 64);

   if (!t.cpu)
      return (struct hk_bg_eot){.usc = t.gpu};

   struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);
   struct hk_marked_eot marked = {0};

   /* On G15 the spilled render targets' descriptors and the loaded ones share
    * the table at u0. A loaded target's background texture replaces its
    * entry 2 * rt, which the background program reads only for that load (a
    * spilled target's store takes its PBE at 2 * rt + 1). A spilled target
    * is loaded too, with VK_ATTACHMENT_STORE_OP_NONE (no_store_wa above). */
   bool loads_depth = key.depth_op == AGX_BG_LOAD;
   size_t depth_table_B = (AGX_BG_DEPTH_ENTRY_G15 + 1) * AGX_SPILL_ENTRY_G15_B;

   if (g15 && (needs_textures_for_spilled_rts || loads_depth)) {
      size_t size_B = loads_depth ? depth_table_B : AGX_SPILL_TABLE_G15_B;

      g15_tex = hk_pool_alloc(cmd, size_B, 64);
      if (!g15_tex.cpu)
         return (struct hk_bg_eot){.usc = 0};

      if (loads_depth)
         memset(g15_tex.cpu, 0, size_B);

      if (needs_textures_for_spilled_rts)
         hk_spilled_rt_descs_g15(cmd, g15_tex.cpu);

      if (loads_depth) {
         const struct hk_image_view *iview = render->depth_att.iview;
         const struct agx_texture_packed *desc =
            key.tib.layered ? &iview->planes[0].layered_background
                            : &iview->planes[0].background;

         memcpy((uint8_t *)g15_tex.cpu +
                   AGX_BG_DEPTH_ENTRY_G15 * AGX_SPILL_ENTRY_G15_B,
                desc, sizeof(*desc));
      }
   }

   bool uses_txf = loads_depth;
   unsigned uniforms = 0;
   unsigned nr_tex = 0;

   for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
      const VkRenderingAttachmentInfo *att_info = rts[rt].info;
      const struct hk_image_view *iview = rts[rt].view;

      if (key.op[rt] == AGX_BG_LOAD) {
         uses_txf = true;

         const struct agx_texture_packed *desc =
            key.tib.layered ? &iview->planes[0].layered_background
                            : &iview->planes[0].background;

         if (g15) {
            const unsigned entry_B = AGX_SPILL_ENTRY_G15_B;
            const unsigned size_B = 2 * entry_B * HK_MAX_RTS;

            if (!g15_tex.cpu) {
               g15_tex = hk_pool_alloc(cmd, size_B, 64);
               if (!g15_tex.cpu)
                  return (struct hk_bg_eot){.usc = 0};
               memset(g15_tex.cpu, 0, size_B);
            }

            memcpy((uint8_t *)g15_tex.cpu + 2 * entry_B * rt, desc,
                   sizeof(*desc));
            continue;
         }

         agx_usc_pack(&b, TEXTURE, cfg) {
            /* Shifted to match eMRT indexing, could be optimized */
            cfg.start = rt * 2;
            cfg.count = 1;
            cfg.buffer = hk_pool_upload(cmd, desc, sizeof(*desc), 8);
         }

         nr_tex = (rt * 2) + 1;
      } else if (key.op[rt] == AGX_BG_CLEAR) {
         static_assert(sizeof(att_info->clearValue.color) == 16, "fixed ABI");
         uint64_t colour =
            hk_pool_upload(cmd, &att_info->clearValue.color, 16, 16);

         unsigned at = agx_bg_eot_clear_uniform(&key, rt);

         agx_usc_uniform(&b, at, 8, colour);
         uniforms = MAX2(uniforms, at + 8);
      } else if (key.op[rt] == AGX_EOT_STORE) {
         const struct agx_pbe_packed *desc = key.tib.layered
                                                ? &iview->planes[0].layered_eot
                                                : &iview->planes[0].eot;

         if (g15) {
            hk_eot_store(cmd, &b, &marked, t.cpu, 4 * rt, iview,
                         rts[rt].marks_step, key.tib.layered);
            uniforms = MAX2(uniforms, 4 * rt + 4);
         } else {
            agx_usc_pack(&b, TEXTURE, cfg) {
               cfg.start = rt;
               cfg.count = 1;
               cfg.buffer = hk_pool_upload(cmd, desc, sizeof(*desc), 8);
            }

            nr_tex = rt + 1;
         }
      }

      if (key.resolve & BITFIELD_BIT(rt)) {
         hk_eot_store(cmd, &b, &marked, t.cpu, 4 * (8 + rt),
                      render->color_att[rt].resolve_iview,
                      render->color_att[rt].resolve_marks_step,
                      key.tib.layered);
         uniforms = MAX2(uniforms, 4 * (8 + rt) + 4);
      }
   }

   if (needs_textures_for_spilled_rts && !g15) {
      hk_usc_upload_spilled_rt_descs(&b, cmd);
      uniforms = MAX2(uniforms, 4);
   }

   if (g15_tex.cpu) {
      agx_usc_uniform(&b, 0, 4, hk_pool_upload(cmd, &g15_tex.gpu, 8, 8));
      uniforms = MAX2(uniforms, 4);
   }

   if (uses_txf && g15) {
      struct agx_ptr sampler = hk_pool_alloc(cmd, 32, 64);
      if (!sampler.cpu)
         return (struct hk_bg_eot){.usc = 0};

      agx_pack_bg_sampler_g15(sampler.cpu);

      agx_usc_uniform(&b, key.g15_sampler_uniform, 4,
                      hk_pool_upload(cmd, &sampler.gpu, 8, 8));
      uniforms = MAX2(uniforms, key.g15_sampler_uniform + 4);
   } else if (uses_txf) {
      agx_usc_push_packed(&b, SAMPLER, dev->dev.txf_sampler);
   }

   /* For attachmentless rendering, we don't know the sample count until
    * draw-time. But we have trivial bg/eot programs in that case too.
    */
   bool samples_known = key.tib.nr_samples >= 1;

   if (samples_known) {
      agx_usc_push_packed(&b, SHARED, &key.tib.usc);
   } else {
      assert(key.tib.sample_size_B == 0);
      agx_usc_shared_none(&b);

      key.tib.nr_samples = 1;
   }

   /* Get the shader */
   key.reserved_preamble = uniforms;
   struct agx_bg_eot_shader *shader = cmd->bg_eot[store][partial_render].shader;

   if (!shader || memcmp(&cmd->bg_eot[store][partial_render].key, &key,
                         sizeof(key))) {
      shader = agx_get_bg_eot_shader(&dev->bg_eot, &key);
      cmd->bg_eot[store][partial_render].key = key;
      cmd->bg_eot[store][partial_render].shader = shader;
   }

   agx_usc_pack(&b, SHADER, cfg) {
      cfg.code = agx_usc_addr(&dev->dev, shader->ptr);
      cfg.unk_2 = 0;
   }

   agx_usc_pack(&b, REGISTERS, cfg)
      cfg.register_count = shader->info.nr_gprs;

   if (shader->info.has_preamble) {
      agx_usc_pack(&b, PRESHADER, cfg) {
         cfg.code =
            agx_usc_addr(&dev->dev, shader->ptr + shader->info.preamble_offset);
      }
   } else {
      agx_usc_pack(&b, NO_PRESHADER, cfg)
         ;
   }

   struct hk_bg_eot ret = {.usc = t.gpu};

   /* G15 runs an entry program; usc is its VA */
   if (marked.count) {
      ret.marked = hk_keep_marked_eot(cmd, &marked, t.cpu, shader, &key.tib);
      ret.usc = 0;
   } else if (dev->dev.params.gpu_generation >= 15) {
      ret.usc =
         hk_bg_eot_esl(cmd, t.cpu, shader, samples_known ? &key.tib : NULL,
                       store ? AGX_ESL_END_OF_TILE : AGX_ESL_BACKGROUND);
   }

   agx_pack(&ret.counts, COUNTS, cfg) {
      cfg.uniform_register_count = shader->info.push_count;
      cfg.preshader_register_count = shader->info.nr_preamble_gprs;
      cfg.texture_state_register_count = nr_tex;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(uses_txf ? 1 : 0, false);
   }

   return ret;
}

/* The pass's programs, for its tilebuffer's layout */
static void
hk_build_programs(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                  bool incomplete_render_area)
{
   struct hk_render_registers *cr = &cmd->state.gfx.render.cr;
   const bool part = incomplete_render_area;

   cr->bg.main = hk_build_bg_eot(cmd, info, false, false, false, part, false);
   cr->eot.main = hk_build_bg_eot(cmd, info, true, false, true, part, false);
   cr->bg.partial = hk_build_bg_eot(cmd, info, false, true, false, part, false);
   cr->eot.store = hk_build_bg_eot(cmd, info, true, true, false, part, false);
   cr->eot.partial =
      cmd->state.gfx.render.eot_resolve
         ? hk_build_bg_eot(cmd, info, true, true, true, part, false)
         : cr->eot.store;
}

/* Whether a colour attachment's memory is laid out as a buffer over it sees it
 * (depth and stencil always tile). No buffer may read an optimal image's, though
 * hk_lies_in_rows puts some in rows.
 */
static bool
hk_linear_attachment(const struct hk_image_view *iview)
{
   if (!iview)
      return false;

   const struct hk_image *image =
      container_of(iview->vk.image, struct hk_image, vk);

   return image->vk.tiling != VK_IMAGE_TILING_OPTIMAL &&
          image->planes[iview->planes[0].image_plane].layout.tiling ==
             AIL_TILING_LINEAR;
}

static void
hk_merge_render_iview(struct hk_rendering_state *render,
                      struct hk_image_view *iview, bool zls)
{
   if (iview) {
      unsigned samples = iview->vk.image->samples;
      /* TODO: is this right for ycbcr? */
      unsigned level = iview->vk.base_mip_level;
      unsigned width = u_minify(iview->vk.image->extent.width, level);
      unsigned height = u_minify(iview->vk.image->extent.height, level);

      assert(render->tilebuffer.nr_samples == 0 ||
             render->tilebuffer.nr_samples == samples);
      render->tilebuffer.nr_samples = samples;

      /* TODO: Is this merging logic sound? Not sure how this is supposed to
       * work conceptually.
       */
      render->cr.width = MAX2(render->cr.width, width);
      render->cr.height = MAX2(render->cr.height, height);

      if (zls) {
         render->cr.zls_width = width;
         render->cr.zls_height = height;
      }
   }
}

/*
 * The depth and stencil stores are forced (below), so an attachment whose
 * contents the pass must keep is loaded, and the store writes back what was
 * there: VK_ATTACHMENT_STORE_OP_NONE without a clear, as the colour
 * attachments' STORE_OP_NONE workaround in hk_build_bg_eot. DXVK binds a
 * depth buffer a pass does not use with LOAD_OP_NONE and STORE_OP_NONE; the
 * store of the tile's undefined depth overwrote it (Grim Dawn's menu lost its
 * depth clear, and the fills tested against it vanished).
 */
static bool
hk_zs_keep(const VkRenderingAttachmentInfo *att)
{
   return att->storeOp == VK_ATTACHMENT_STORE_OP_NONE &&
          att->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR;
}

static struct agx_zls
hk_pack_zls_control(struct agx_zls_control_packed *packed,
                    struct ail_layout *z_layout, struct ail_layout *s_layout,
                    const VkRenderingAttachmentInfo *z,
                    const VkRenderingAttachmentInfo *s,
                    bool incomplete_render_area, bool partial_render,
                    bool depth_only)
{
   struct agx_zls zls = {.depth_only = z && depth_only};

   if (z) {
      /* XXX: Dropping Z stores is wrong if the render pass gets split into
       * multiple control streams (can that ever happen?) We need more ZLS
       * variants. Force || true for now.
       */
      zls.z_store = z->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    z->resolveMode != VK_RESOLVE_MODE_NONE || partial_render ||
                    true;

      zls.z_load = z->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || hk_zs_keep(z) ||
                   partial_render || incomplete_render_area;
   }

   if (s) {
      /* TODO:
       * Fail
       * dEQP-VK.renderpass.dedicated_allocation.formats.d32_sfloat_s8_uint.input.dont_care.store.self_dep_clear_draw_use_input_aspect
       * without the force
       * .. maybe a VkRenderPass emulation bug.
       */
      zls.s_store = s->storeOp == VK_ATTACHMENT_STORE_OP_STORE ||
                    s->resolveMode != VK_RESOLVE_MODE_NONE || partial_render ||
                    true;

      zls.s_load = s->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || hk_zs_keep(s) ||
                   partial_render || incomplete_render_area;
   }

   agx_pack_zls_control(packed, z_layout, s_layout, &zls);
   return zls;
}

/* G15: an attachment's bound level over the pass's layers, as Metal lists a
 * render target's written range (AGX::ResourceGroupUsage::
 * setAndBindRenderTarget, AGXMetalG15X_M1 0x2127b8574) */
static void
hk_add_slc_range(struct hk_render_registers *cr, uint64_t va,
                 const struct ail_layout *layout, unsigned level,
                 uint32_t layers)
{
   for (unsigned i = 0; i < cr->slc_count; ++i) {
      if (cr->slc[i].va == va)
         return;
   }

   if (cr->slc_count >= ARRAY_SIZE(cr->slc))
      return;

   uint64_t size_B = ail_get_level_size_B(layout, level);
   if (layers > 1)
      size_B += (uint64_t)(layers - 1) * layout->layer_stride_B;

   cr->slc[cr->slc_count++] = (struct hk_slc_range){
      .va = va,
      .size_B = size_B,
   };
}

/* Whether the render area leaves out some of the attachments: no fast clear */
static bool
hk_incomplete_render_area(const struct hk_rendering_state *render)
{
   return render->area.offset.x > 0 || render->area.offset.y > 0 ||
          render->area.extent.width < render->cr.width ||
          render->area.extent.height < render->cr.height ||
          (render->view_mask &&
           render->view_mask != BITFIELD64_MASK(render->cr.layers));
}

/* Spilled render targets are accessed as uncompressed images: decompress what
 * they hold, before the control stream to come */
static void
hk_decompress_spilled(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      struct hk_image_view *view = render->color_att[i].iview;
      if (view && render->tilebuffer.spilled[i]) {
         struct hk_image *image =
            container_of(view->vk.image, struct hk_image, vk);

         /* TODO: YCbCr interaction? */
         uint8_t plane = 0;
         uint8_t image_plane = view->planes[plane].image_plane;
         struct ail_layout *layout = &image->planes[image_plane].layout;

         if (ail_is_level_logically_compressed(layout,
                                               view->vk.base_mip_level)) {

            perf_debug(cmd, "Decompressing in-place");
            hk_marks_spill(cmd, image);

            unsigned level = view->vk.base_mip_level;
            unsigned layer = view->vk.base_array_layer;
            uint64_t metadata = hk_image_metadata_address(image, image_plane);

            struct agx_grid grid =
               agx_3d(ail_metadata_width_tl(layout, level) * 32,
                      ail_metadata_height_tl(layout, level), render->cr.layers);

            /* G15's kernel indexes 32 B slots and fetches with the txf
             * sampler; a multisampled image is stored at the index its
             * PBE's software word gives (compression.h) */
            if (hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15) {
               struct libagx_decompress_images_g15 imgs = {
                  .compressed = view->planes[plane].emrt_texture,
                  .uncompressed = view->planes[plane].emrt_pbe,
               };

               static_assert(sizeof(imgs.uncompressed_sw) ==
                             sizeof(view->planes[plane].emrt_g15_sw));
               memcpy(imgs.uncompressed_sw, &view->planes[plane].emrt_g15_sw,
                      sizeof(imgs.uncompressed_sw));
               agx_pack_txf_sampler(&imgs.txf);

               libagx_decompress_g15(
                  cmd, grid, AGX_BARRIER_ALL | AGX_PREGFX, layout, layer, level,
                  metadata, hk_pool_upload(cmd, &imgs, sizeof(imgs), 64));
               continue;
            }

            struct libagx_decompress_images imgs = {
               .compressed = view->planes[plane].emrt_texture,
               .uncompressed = view->planes[plane].emrt_pbe,
            };

            libagx_decompress(cmd, grid, AGX_BARRIER_ALL | AGX_PREGFX, layout,
                              layer, level, metadata,
                              hk_pool_upload(cmd, &imgs, sizeof(imgs), 64));
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   hk_marks_initial_layouts(cmd, pRenderingInfo);

   memset(render, 0, sizeof(*render));

   render->flags = pRenderingInfo->flags;
   render->barrier =
      cmd->resume_apart && (render->flags & VK_RENDERING_RESUMING_BIT);
   cmd->resume_apart = false;
   render->cr.wait_stores = cmd->resolving;
   render->area = pRenderingInfo->renderArea;
   render->view_mask = pRenderingInfo->viewMask;
   render->layer_count = pRenderingInfo->layerCount;
   render->tilebuffer.nr_samples = 0;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   render->color_att_count = pRenderingInfo->colorAttachmentCount;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      hk_attachment_init(&render->color_att[i],
                         &pRenderingInfo->pColorAttachments[i]);
   }

   hk_attachment_init(&render->depth_att, pRenderingInfo->pDepthAttachment);
   hk_attachment_init(&render->stencil_att, pRenderingInfo->pStencilAttachment);

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      if (pRenderingInfo->pColorAttachments[i].storeOp ==
          VK_ATTACHMENT_STORE_OP_STORE)
         render->stored |= BITFIELD_BIT(i);
   }

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      hk_merge_render_iview(render, render->color_att[i].iview, false);
      render->cr.linear_attachment |=
         hk_linear_attachment(render->color_att[i].iview) ||
         hk_linear_attachment(render->color_att[i].resolve_iview);
   }

   hk_merge_render_iview(
      render, render->depth_att.iview ?: render->stencil_att.iview, true);

   /* Infer for attachmentless. samples is inferred at draw-time. */
   render->cr.no_attachments = !render->cr.width;
   render->cr.width =
      MAX2(render->cr.width, render->area.offset.x + render->area.extent.width);

   render->cr.height = MAX2(render->cr.height,
                            render->area.offset.y + render->area.extent.height);

   if (!render->cr.zls_width) {
      render->cr.zls_width = render->cr.width;
      render->cr.zls_height = render->cr.height;
   }

   render->cr.layers = layer_count;

   /* Choose a tilebuffer layout given the framebuffer key */
   enum pipe_format formats[HK_MAX_RTS] = {0};
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      formats[i] = hk_format_to_pipe_format(render->color_att[i].vk_format);
   }

   /* For now, we force layered=true since it makes compatibility problems way
    * easier.
    */
   render->tilebuffer = agx_build_tilebuffer_layout(
      formats, render->color_att_count, render->tilebuffer.nr_samples, true,
      hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15);

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   hk_cmd_buffer_dirty_render_pass(cmd);

   /* Determine whether the render area is complete, enabling us to use a
    * fast-clear.
    *
    * TODO: If it is incomplete but tile aligned, it should be possibly to fast
    * clear with the appropriate settings. This is critical for performance.
    */
   bool incomplete_render_area = hk_incomplete_render_area(render);

   perf_debug(cmd, "Rendering %ux%ux%u@%u %s%s", render->cr.width,
              render->cr.height, render->cr.layers,
              render->tilebuffer.nr_samples,
              render->view_mask ? " multiview" : "",
              incomplete_render_area ? " incomplete" : "");

   /* G15 resolves a full render area's averaged colour attachments in the
    * end-of-tile program, as Metal does: a block write of the multisampled
    * tile into the 1-sample image. The block write averages every format
    * but the 32-bit floats, which Metal cannot resolve either, and sRGB
    * ones not in linear space; those and the integers' sample-zero resolves
    * keep the resolve pass. A suspended pass leaves the resolve to the one
    * resuming it, whose result is the final one. */
   if (hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15 &&
       render->tilebuffer.nr_samples > 1 && !incomplete_render_area &&
       !(render->flags & VK_RENDERING_SUSPENDING_BIT) &&
       !(hk_cmd_buffer_device(cmd)->perftest & HK_PERF_NOEOTRESOLVE)) {
      for (unsigned i = 0; i < render->color_att_count; ++i) {
         enum pipe_format f =
            agx_tilebuffer_physical_format(&render->tilebuffer, i);

         if (render->color_att[i].resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT &&
             !render->tilebuffer.spilled[i] &&
             !vk_format_is_srgb(render->color_att[i].vk_format) &&
             util_format_get_component_bits(f, UTIL_FORMAT_COLORSPACE_RGB, 0) !=
                32)
            render->eot_resolve |= BITFIELD_BIT(i);
      }
   }

   hk_marks_begin_render(cmd);

   hk_build_programs(cmd, pRenderingInfo, incomplete_render_area);

   render->cr.isp_bgobjvals = 0x300;

   const VkRenderingAttachmentInfo *attach_z = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *attach_s =
      pRenderingInfo->pStencilAttachment;

   struct ail_layout *z_layout = NULL, *s_layout = NULL;

   if (attach_z != NULL && attach_z != VK_NULL_HANDLE && attach_z->imageView) {
      struct hk_image_view *view = render->depth_att.iview;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      z_layout = &image->planes[0].layout;

      unsigned level = view->vk.base_mip_level;
      unsigned first_layer = view->vk.base_array_layer;

      const struct util_format_description *desc =
         util_format_description(hk_format_to_pipe_format(view->vk.format));

      assert(desc->format == PIPE_FORMAT_Z32_FLOAT ||
             desc->format == PIPE_FORMAT_Z16_UNORM ||
             desc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT);

      render->cr.depth.buffer =
         hk_image_base_address(image, 0) +
         ail_get_layer_level_B(z_layout, first_layer, level);

      /* Main stride in pages */
      assert((z_layout->depth_px == 1 ||
              util_is_aligned(z_layout->layer_stride_B, AIL_PAGESIZE)) &&
             "Page aligned Z layers");

      unsigned stride_pages = z_layout->layer_stride_B / AIL_PAGESIZE;
      render->cr.depth.stride = ((stride_pages - 1) << 14) | 1;

      assert(z_layout->tiling != AIL_TILING_LINEAR && "must tile");

      if (z_layout->compressed) {
         render->cr.depth.meta =
            hk_image_metadata_address(image, 0) +
            (first_layer * z_layout->compression_layer_stride_B) +
            z_layout->level_offsets_compressed_B[level];

         /* Meta stride in cache lines */
         assert(util_is_aligned(z_layout->compression_layer_stride_B,
                                AIL_CACHELINE) &&
                "Cacheline aligned Z meta layers");

         unsigned stride_lines =
            z_layout->compression_layer_stride_B / AIL_CACHELINE;
         render->cr.depth.meta_stride = (stride_lines - 1) << 14;
      }

      float clear_depth = attach_z->clearValue.depthStencil.depth;

      if (z_layout->format == PIPE_FORMAT_Z16_UNORM) {
         render->cr.isp_bgobjdepth = agx_depth_to_unorm16(clear_depth);
      } else {
         render->cr.isp_bgobjdepth = fui(clear_depth);
      }
   }

   if (attach_s != NULL && attach_s != VK_NULL_HANDLE && attach_s->imageView) {
      struct hk_image_view *view = render->stencil_att.iview;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      /* Stencil is always the last plane (possibly the only plane) */
      unsigned plane = image->plane_count - 1;
      s_layout = &image->planes[plane].layout;
      assert(s_layout->format == PIPE_FORMAT_S8_UINT);

      unsigned level = view->vk.base_mip_level;
      unsigned first_layer = view->vk.base_array_layer;

      render->cr.stencil.buffer =
         hk_image_base_address(image, plane) +
         ail_get_layer_level_B(s_layout, first_layer, level);

      /* Main stride in pages */
      assert((s_layout->depth_px == 1 ||
              util_is_aligned(s_layout->layer_stride_B, AIL_PAGESIZE)) &&
             "Page aligned S layers");
      unsigned stride_pages = s_layout->layer_stride_B / AIL_PAGESIZE;
      render->cr.stencil.stride = ((stride_pages - 1) << 14) | 1;

      if (s_layout->compressed) {
         render->cr.stencil.meta =
            hk_image_metadata_address(image, plane) +
            (first_layer * s_layout->compression_layer_stride_B) +
            s_layout->level_offsets_compressed_B[level];

         /* Meta stride in cache lines */
         assert(util_is_aligned(s_layout->compression_layer_stride_B,
                                AIL_CACHELINE) &&
                "Cacheline aligned S meta layers");

         unsigned stride_lines =
            s_layout->compression_layer_stride_B / AIL_CACHELINE;

         render->cr.stencil.meta_stride = (stride_lines - 1) << 14;
      }

      render->cr.isp_bgobjvals |= attach_s->clearValue.depthStencil.stencil;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dev->dev.params.gpu_generation >= 15 && !HK_PERF(dev, NOSLC)) {
      for (unsigned i = 0; i < render->color_att_count; ++i) {
         struct hk_image_view *view = render->color_att[i].iview;
         if (!view)
            continue;

         struct hk_image *image =
            container_of(view->vk.image, struct hk_image, vk);
         uint8_t image_plane = view->planes[0].image_plane;
         struct ail_layout *layout = &image->planes[image_plane].layout;
         unsigned level = view->vk.base_mip_level;

         hk_add_slc_range(
            &render->cr,
            hk_image_base_address(image, image_plane) +
               ail_get_layer_level_B(layout, view->vk.base_array_layer, level),
            layout, level, layer_count);
      }

      if (z_layout) {
         hk_add_slc_range(&render->cr, render->cr.depth.buffer, z_layout,
                          render->depth_att.iview->vk.base_mip_level,
                          layer_count);
      }

      if (s_layout) {
         hk_add_slc_range(&render->cr, render->cr.stencil.buffer, s_layout,
                          render->stencil_att.iview->vk.base_mip_level,
                          layer_count);
      }
   }

   /* G15: a pass with depth and no colour output, as Metal's framebuffer
    * marks one (fb+0x135F: a depth buffer, no colour attachment; Framebuffer
    * <G15> 0x24bf31fd8). Its draws may still take it away (hk_zls_draw). */
   bool depth_only = dev->dev.params.gpu_generation >= 15;
   for (unsigned i = 0; i < render->color_att_count; ++i)
      depth_only &= !render->color_att[i].iview;

   render->zls_args =
      hk_pack_zls_control(&render->cr.zls_control, z_layout, s_layout, attach_z,
                          attach_s, incomplete_render_area, false, depth_only);
   render->z_layout = z_layout;
   render->s_layout = s_layout;

   struct agx_zls partial = hk_pack_zls_control(
      &render->cr.zls_control_partial, z_layout, s_layout, attach_z, attach_s,
      incomplete_render_area, true, depth_only);

   /* A resumed pass has no stream that clears, whatever the load ops: its first
    * one loads what the suspended pass stored, after hk_trim_zls too */
   if (render->flags & VK_RENDERING_RESUMING_BIT)
      render->zls_args = partial;

   /* If multiview is disabled, always read 0. If multiview is enabled,
    * hk_set_view_index will dirty the root each draw.
    */
   cmd->state.gfx.descriptors.root.draw.view_index = 0;
   cmd->state.gfx.descriptors.root_dirty = true;

   hk_rp_merge_begin(cmd, pRenderingInfo, incomplete_render_area);

   /* A resumed pass's stream comes after the compute recorded before it, as
    * a new pass's does: a later launch must not join that stream ahead of the
    * pass, and a render chain may move a stream of markers behind it
    * (hk_queue.c).
    */
   if (render->flags & VK_RENDERING_RESUMING_BIT) {
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
      hk_cmd_buffer_end_compute(cmd);
      return;
   }

   /* The first control stream of the render pass is special since it gets
    * the clears. Create it and swap in the clear.
    */
   assert(!cmd->current_cs.gfx && "not already in a render pass");
   bool xrpm_head = cmd->xrpm.open;
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   if (!cs)
      return;

   /* The command buffer's first stream: its pass may continue the last one
    * of a command buffer before (xrpm, hk_cmd_buffer.c) */
   if (xrpm_head)
      hk_xrpm_first(cmd, cs, pRenderingInfo, incomplete_render_area);

   cs->cr.bg.main = render->cr.bg.main;
   cs->cr.zls_control = render->cr.zls_control;
   cs->zls_full = render->cr.zls_control;

   /* Reordering barrier for post-gfx, in case we had any. */
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   /* Don't reorder compute across render passes.
    *
    * TODO: Check if this is necessary if the proper PipelineBarriers are
    * handled... there may be CTS bugs...
    */
   hk_cmd_buffer_end_compute(cmd);

   /* If we spill colour attachments, we need to decompress them. This happens
    * at the start of the render; it is not re-emitted when resuming
    * secondaries. It could be hoisted to the start of the command buffer but
    * we're not that clever yet.
    */
   if (agx_tilebuffer_spills(&render->tilebuffer)) {
      perf_debug(cmd, "eMRT render pass");
      hk_decompress_spilled(cmd);
   }

   uint32_t clear_count = 0;
   VkClearAttachment clear_att[HK_MAX_RTS + 1];
   bool resolved_clear = false;

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE ||
          att_info->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;

      clear_att[clear_count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = att_info->clearValue,
      };

      render->color_att[i].clear = true;

      static_assert(sizeof(render->color_att[i].clear_colour) ==
                    sizeof(att_info->clearValue));
      memcpy(render->color_att[i].clear_colour, &att_info->clearValue,
             sizeof(att_info->clearValue));

      render->color_att[i].store = is_attachment_stored(att_info);
      resolved_clear |= render->color_att[i].store;
   }

   clear_att[clear_count] = (VkClearAttachment){
      .aspectMask = 0,
   };

   if (attach_z && attach_z->imageView != VK_NULL_HANDLE &&
       attach_z->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      clear_att[clear_count].clearValue.depthStencil.depth =
         attach_z->clearValue.depthStencil.depth;

      render->depth_att.clear = true;
      render->depth_att.clear_colour[0] =
         fui(attach_z->clearValue.depthStencil.depth);

      render->depth_att.store = is_attachment_stored(attach_z);
      resolved_clear |= render->depth_att.store;
   }

   if (attach_s != NULL && attach_s->imageView != VK_NULL_HANDLE &&
       attach_s->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
      clear_att[clear_count].clearValue.depthStencil.stencil =
         attach_s->clearValue.depthStencil.stencil;

      render->stencil_att.clear = true;
      render->stencil_att.clear_colour[1] =
         attach_s->clearValue.depthStencil.stencil;

      render->stencil_att.store = is_attachment_stored(attach_s);
      resolved_clear |= render->stencil_att.store;
   }

   if (clear_att[clear_count].aspectMask != 0)
      clear_count++;

   if (clear_count > 0 && incomplete_render_area) {
      const VkClearRect clear_rect = {
         .rect = render->area,
         .baseArrayLayer = 0,
         .layerCount = render->view_mask ? 1 : render->layer_count,
      };

      /* A load operation is never predicated: conditional rendering covers
       * vkCmdClearAttachments, not this clear made through it.
       */
      uint64_t cond_addr = cmd->state.cond.addr;
      cmd->state.cond.addr = 0;
      hk_CmdClearAttachments(hk_cmd_buffer_to_handle(cmd), clear_count,
                             clear_att, 1, &clear_rect);
      cmd->state.cond.addr = cond_addr;
   } else {
      /* If a tile is empty, we do not want to process it, as the redundant
       * roundtrip of memory-->tilebuffer-->memory wastes a tremendous amount of
       * memory bandwidth. Any draw marks a tile as non-empty, so we only need
       * to process empty tiles if the background+EOT programs have a side
       * effect. This is the case exactly when there is an attachment we are
       * fast clearing and then storing.
       */
      cs->cr.process_empty_tiles = resolved_clear;
      cs->clears = clear_count > 0;
   }
}

/*
 * hk_pack_zls_control stores depth and stencil whatever the store op, since a
 * pass split into several control streams must keep what each stream wrote.
 * An aspect no draw of the pass writes holds in memory what its tiles hold, so
 * no stream needs to store it, whatever the store op (DXVK's tiler path gives
 * STORE_OP_NONE to a read-only depth, dxvk_context.cpp adjustAttachmentLoad
 * StoreOps); an aspect no draw reads or writes needs no load either. Done for
 * a pass in one control stream in this command buffer, so that the stream
 * patched here is the one that loaded it. A suspended or resumed pass's part
 * too: each part is a stream of its own, and the draws' accesses are that
 * part's (hk_CmdBeginRendering starts them anew); a part that writes no
 * aspect leaves in memory what it loaded or what an earlier part stored, so
 * only a part that writes stores it (vkd3d-proton begins every pass
 * suspended: Elden Ring's light passes, which test depth without writing it,
 * stored depth and stencil every time). As Gallium's batches do (agx_pipe.c:
 * z_store = batch->resolve & PIPE_CLEAR_DEPTH). hk_render_zs_use gives the
 * accesses its loads and stores serve (HK_ZS_*), all of them but for such a
 * pass; a render that joins passes (rpmerge, render chains) serves its
 * passes' (hk_queue.c).
 */
static uint8_t
hk_render_zs_use(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (HK_PERF(dev, ZSSTORE) || render->nr_gfx_cs != 1)
      return HK_ZS_ALL;

   uint8_t a = render->zs_access;
   bool z_write = (a & HK_ZS_WRITE_Z) || render->depth_att.clear ||
                  render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE;
   bool s_write = (a & HK_ZS_WRITE_S) || render->stencil_att.clear ||
                  render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE;

   return (a & (HK_ZS_READ_Z | HK_ZS_READ_S)) | (z_write ? HK_ZS_WRITE_Z : 0) |
          (s_write ? HK_ZS_WRITE_S : 0);
}

static void
hk_trim_zls(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   uint8_t use = cs->zs_use;

   if (use == HK_ZS_ALL || (!render->z_layout && !render->s_layout))
      return;

   struct agx_zls zls = render->zls_args;
   zls.z_store &= !!(use & HK_ZS_WRITE_Z);
   zls.z_load &= !!(use & (HK_ZS_WRITE_Z | HK_ZS_READ_Z));
   zls.s_store &= !!(use & HK_ZS_WRITE_S);
   zls.s_load &= !!(use & (HK_ZS_WRITE_S | HK_ZS_READ_S));

   agx_pack_zls_control(&cs->cr.zls_control, render->z_layout, render->s_layout,
                        &zls);
}

/* The pass as it began, from its state */
struct hk_pass_info {
   VkRenderingAttachmentInfo color[HK_MAX_RTS], depth;
   VkRenderingInfo info;
};

static void
hk_pass_info_init(struct hk_pass_info *pass,
                  const struct hk_rendering_state *render)
{
   for (unsigned i = 0; i < render->color_att_count; ++i)
      pass->color[i] = hk_attachment_info(&render->color_att[i]);
   pass->depth = hk_attachment_info(&render->depth_att);

   pass->info = (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = pass->color,
      .pDepthAttachment = &pass->depth,
   };
}

/* rpsubset: the end-of-tile program of the render that the pass's first stream
 * ends for the pass before (hk_cs::joined_eot). goes_on: the pass goes on in
 * another stream, which loads what this one stores of its attachments. */
static struct hk_bg_eot
hk_build_joined_eot(struct hk_cmd_buffer *cmd, bool goes_on)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_pass_info pass;
   hk_pass_info_init(&pass, render);

   return hk_build_bg_eot(cmd, &pass.info, true, goes_on, !goes_on,
                          hk_incomplete_render_area(render), true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndRendering2KHR(VkCommandBuffer commandBuffer,
                       const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   /* The last control stream of the render pass is special since it gets its
    * stores dropped. Swap it in, unless the pass is suspended: the stream that
    * resumes it loads what this one stores.
    */
   struct hk_cs *cs = cmd->current_cs.gfx;
   if (cs) {
      cs->goes_on = render->flags & VK_RENDERING_SUSPENDING_BIT;
      if (!cs->goes_on) {
         cs->cr.eot.main = render->cr.eot.main;
         if (cs->subset)
            cs->joined_eot = hk_build_joined_eot(cmd, false);
      }

      cs->zls_full = cs->cr.zls_control;
      cs->zs_use = hk_render_zs_use(cmd);
      hk_trim_zls(cmd, cs);

      /* The pass goes on in the stream of the one that resumes it, which a
       * submission may run with this one as one render (hk_queue.c) */
      cs->suspends = render->flags & VK_RENDERING_SUSPENDING_BIT;
   }

   /* The next pass may continue this one (rpmerge); a resumed pass ended
    * with no stream ends a suspended one (xrpm) */
   hk_rp_merge_end(cmd, cs);
   if (!cs)
      hk_xrpm_resume_end(cmd);

   /* Only that control stream's end-of-tile program resolves, on every tile,
    * drawn or not: with no control stream (a resumed pass with no draws),
    * the resolve pass does */
   uint8_t eot_resolve = cs ? render->eot_resolve : 0;
   if (eot_resolve) {
      cs->cr.process_empty_tiles = true;
      cs->cr.eot.partial = render->cr.eot.partial;
      cs->resolves = true;
   }

   perf_debug(cmd, "End rendering");
   hk_cmd_buffer_end_graphics(cmd);

   bool need_resolve = false;

   /* Translate render state back to VK for meta */
   VkRenderingAttachmentInfo vk_color_att[HK_MAX_RTS];
   VkRenderingAttachmentFlagsInfoKHR vk_color_att_flags[HK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      VkResolveModeFlagBits resolve_mode =
         (eot_resolve & BITFIELD_BIT(i)) ? VK_RESOLVE_MODE_NONE
                                         : render->color_att[i].resolve_mode;
      if (resolve_mode != VK_RESOLVE_MODE_NONE)
         need_resolve = true;

      vk_color_att_flags[i] = (VkRenderingAttachmentFlagsInfoKHR) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = render->color_att[i].flags,
      };
      vk_color_att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &vk_color_att_flags[i],
         .imageView = hk_image_view_to_handle(render->color_att[i].iview),
         .imageLayout = render->color_att[i].layout,
         .resolveMode = resolve_mode,
         .resolveImageView =
            hk_image_view_to_handle(render->color_att[i].resolve_iview),
         .resolveImageLayout = render->color_att[i].resolve_layout,
      };
   }


   const VkRenderingAttachmentFlagsInfoKHR vk_depth_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->depth_att.flags,
   };
   const VkRenderingAttachmentInfo vk_depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_depth_att_flags,
      .imageView = hk_image_view_to_handle(render->depth_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = render->depth_att.resolve_mode,
      .resolveImageView =
         hk_image_view_to_handle(render->depth_att.resolve_iview),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   if (render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      need_resolve = true;

   const VkRenderingAttachmentFlagsInfoKHR vk_stencil_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->stencil_att.flags,
   };
   const VkRenderingAttachmentInfo vk_stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_stencil_att_flags,
      .imageView = hk_image_view_to_handle(render->stencil_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = render->stencil_att.resolve_mode,
      .resolveImageView =
         hk_image_view_to_handle(render->stencil_att.resolve_iview),
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   if (render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE)
      need_resolve = true;

   const VkRenderingInfo vk_render = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = vk_color_att,
      .pDepthAttachment = &vk_depth_att,
      .pStencilAttachment = &vk_stencil_att,
   };

   if (render->flags & VK_RENDERING_SUSPENDING_BIT) {
      need_resolve = false;

      cmd->resume_apart =
         render->nr_gfx_cs == 0 &&
         (render->barrier || !(render->flags & VK_RENDERING_RESUMING_BIT));
   }

   memset(render, 0, sizeof(*render));

   if (need_resolve) {
      perf_debug(cmd, "Resolving render pass, colour store op %u",
                 vk_color_att[0].storeOp);

      hk_meta_resolve_rendering(cmd, &vk_render);
   }
}

/* The descriptor of the command buffer's geometry heap, or 0 when there is
 * none, as the command buffer's error says */
static uint64_t
hk_heap(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* The heap's users run on the one graphics queue (hk_device::heap) */
   assert(hk_device_physical(dev)
             ->queue_families[cmd->vk.pool->queue_family_index]
             .queue_flags &
          VK_QUEUE_GRAPHICS_BIT);

   if (!cmd->heap) {
      cmd->heap = hk_geometry_heap_take(dev);

      if (!cmd->heap) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return 0;
      }
   }

   uint64_t tail = cmd->heap->bo->va->addr + cmd->heap->size_B;
   uint64_t addr = tail + offsetof(struct hk_heap_tail, heap);

   /* We need to free all allocations after each command buffer execution */
   if (!cmd->uses_heap) {
      perf_debug(cmd, "Freeing heap");

      /* Zeroing the allocated index frees everything. Ahead of the pass, its
       * first launch: every compute command waits for the renders before it
       * (hk_submit_cs), so what they took from the heap is read by then, and
       * no stream runs between this render and the next for it alone.
       */
      if (dev->dev.params.gpu_generation >= 15) {
         unsigned window = p_atomic_read(&dev->heap.window) & 1;

         libagx_heap_reset(
            cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, addr,
            tail + offsetof(struct hk_heap_tail, peak) + window * 4);
      } else {
         hk_queue_write(cmd, addr + offsetof(struct poly_heap, bottom), 0,
                        true /* after gfx */);
         hk_queue_write(cmd, addr + offsetof(struct poly_heap, refused), 0,
                        true /* after gfx */);
      }

      cmd->uses_heap = true;
   }

   return addr;
}

/* The memory it allocates from, as an index buffer */
static struct hk_addr_range
hk_heap_range(struct hk_cmd_buffer *cmd)
{
   if (!hk_heap(cmd))
      return (struct hk_addr_range){0};

   return (struct hk_addr_range){
      .addr = cmd->heap->bo->va->addr,
      .range = cmd->heap->size_B,
   };
}

static uint64_t
hk_upload_vertex_params(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   const uint32_t wg_size[3] = {64, 1, 1};

   struct poly_vertex_params params;
   poly_vertex_params_init(&params, 0, wg_size);

   /* XXX: We should deduplicate this logic */
   bool indirect = agx_is_indirect(draw.b) || draw.restart;

   if (!indirect)
      poly_vertex_params_set_draw(&params, draw.b.count[0], draw.b.count[1]);

   if (draw.indexed) {
      unsigned index_size_B = agx_index_size_to_B(draw.index_size);
      unsigned range_el = agx_draw_index_range_el(draw);

      params.index_buffer = poly_index_buffer(agx_draw_index_buffer(draw),
                                              range_el, 0, index_size_B,
                                              AGX_ZERO_PAGE_ADDRESS);

      params.index_buffer_range_el = range_el;
   }

   if (gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY]) {

      struct hk_shader *vs = hk_bound_sw_vs(gfx);
      params.outputs = vs->b.info.outputs;

      if (!indirect) {
         /* poly_tcs_in_size, in 64 bits */
         uint64_t verts = (uint64_t)draw.b.count[0] * draw.b.count[1];
         uint64_t vb_size = verts * poly_tcs_in_size(1, vs->b.info.outputs);

         /* Allocate if there are any outputs, or use the null sink to trap
          * reads if there aren't. Those reads are undefined but should not
          * fault. Affects:
          *
          *    dEQP-VK.pipeline.monolithic.no_position.explicit_declarations.basic.single_view.v0_g1
          */
         params.output_buffer = vb_size ? hk_pool_alloc(cmd, vb_size, 4).gpu
                                        : AGX_SCRATCH_PAGE_ADDRESS;
      }
   }

   desc->root.draw.vertex_outputs = params.outputs;

   return hk_pool_upload(cmd, &params, sizeof(params), 8);
}

static enum mesa_prim
hk_gs_in_prim(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];

   if (tes != NULL)
      return gfx->tess.prim;
   else
      return vk_topology_to_mesa(dyn->ia.primitive_topology);
}

static enum mesa_prim
hk_rast_prim(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   if (mesh != NULL) {
      return mesh->variants[HK_MESH_VARIANT_RAST].info.mesh.prim;
   } else if (gs != NULL) {
      return gs->variants[HK_GS_VARIANT_RAST].info.gs.mode;
   } else {
      switch (dyn->ia.primitive_topology) {
      case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
         return MESA_PRIM_LINES;
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
         return MESA_PRIM_TRIANGLES;
      default:
         return hk_gs_in_prim(cmd);
      }
   }
}

/*
 * The interpolation masks and, when widening, the conservative rasterization
 * parameters the rasterization shader reads (poly_conservative_corner)
 */
static void
hk_conservative_params(struct hk_cmd_buffer *cmd,
                       struct poly_geometry_params *params)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_shader *fs = hk_main_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT]);

   params->flat_outputs = fs->info.fs.interp.flat;
   params->linear_outputs = fs->info.fs.interp.linear;

   if (gfx->conservative) {
      struct hk_shader *rast = hk_bound_hw_vs(gfx);
      unsigned samples =
         gfx->render.tilebuffer.nr_samples ?: dyn->ms.rasterization_samples;
      float extra = dyn->rs.extra_primitive_overestimation_size;

      /* The fragment test keeps or kills whole pixels, so with MSAA the edges
       * move out by a pixel to cover every sample of a pixel kept. Without the
       * edge test, half a pixel: the rasterizer's own test of the centre.
       */
      bool edges = rast->info.conservative == AGX_CONSERVATIVE_BOX_EDGES;
      params->conservative_r =
         (edges && samples > 1 ? 1.0f : 0.5f) + extra + (1.0f / 256.0f);
      params->conservative_extra = extra;
      gfx->descriptors.root.draw.conservative_extra = extra;

      /* Widened draws go through the passthrough or a mesh shader, so the
       * hardware takes the front face as the API gives it, with no
       * tessellation flip (hk_flush_ppp_state)
       */
      if (dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE)
         params->conservative_flags |= POLY_CONSERVATIVE_FRONT_CCW;

      if (rast->info.conservative != AGX_CONSERVATIVE_NONE)
         params->conservative_flags |= POLY_CONSERVATIVE_TESTED;

      unsigned vp_count = MAX2(dyn->vp.viewport_count, 1);
      float vp[HK_MAX_VIEWPORTS][4];

      for (unsigned i = 0; i < vp_count; ++i) {
         const VkViewport *v = &dyn->vp.viewports[i];

         vp[i][0] = v->width * 0.5f;
         vp[i][1] = v->height * 0.5f;
         vp[i][2] = v->x + 0.5f * v->width;
         vp[i][3] = v->y + 0.5f * v->height;
      }

      params->conservative_viewports =
         hk_pool_upload(cmd, vp, vp_count * sizeof(vp[0]), 16);
      params->conservative_viewport_count = vp_count;
   }
}

static uint64_t
hk_upload_geometry_params(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct hk_shader *count = hk_count_gs_variant(gs);

   /* XXX: We should deduplicate this logic */
   bool indirect = agx_is_indirect(draw.b) ||
                   gfx->shaders[MESA_SHADER_TESS_EVAL] || draw.restart;
   enum mesa_prim mode = hk_gs_in_prim(cmd);

   if (draw.restart) {
      mode = u_decomposed_prim(mode);
   }

   const uint32_t wg_size[3] = {64, 1, 1};

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, mode, wg_size);

   hk_conservative_params(cmd, &params);

   if (gfx->xfb_enabled) {
      for (unsigned i = 0; i < ARRAY_SIZE(gfx->xfb); ++i) {
         params.xfb_base_original[i] = gfx->xfb[i].addr;
         /* The pre-GS kernel's size is 32-bit: a buffer of 4 GiB or more (a
          * whole one bound with no size) would wrap to a small size
          */
         params.xfb_size[i] = MIN2(gfx->xfb[i].range, UINT32_MAX);
         params.xfb_offs_ptrs[i] = gfx->xfb_offsets + i * sizeof(uint32_t);
      }
   } else {
      for (unsigned i = 0; i < ARRAY_SIZE(gfx->xfb); ++i) {
         params.xfb_offs_ptrs[i] = AGX_ZERO_PAGE_ADDRESS;
         params.xfb_base_original[i] = AGX_ZERO_PAGE_ADDRESS;
         params.xfb_size[i] = 0;
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(gfx->xfb_query); ++i) {
      uint64_t q = gfx->xfb_query[i];

      if (q) {
         params.xfb_prims_generated_counter[i] = q;
         params.prims_generated_counter[i] = q + sizeof(uint64_t);
      } else {
         params.xfb_prims_generated_counter[i] = AGX_SCRATCH_PAGE_ADDRESS;
         params.prims_generated_counter[i] = AGX_SCRATCH_PAGE_ADDRESS;
      }

      /* TODO: Optimize out? */
      params.xfb_overflow[i] = AGX_SCRATCH_PAGE_ADDRESS;
   }

   /* TODO: Optimize out? */
   params.xfb_any_overflow = AGX_SCRATCH_PAGE_ADDRESS;

   /* Calculate input primitive count for direct draws, and allocate the vertex
    * & count buffers. GPU calculates and allocates for indirect draws.
    */
   params.count_buffer_stride = count->info.gs.count_words * 4;

   if (!count->info.gs.prefix_sum && params.count_buffer_stride) {
      static const uint32_t zero[4] = {0};
      params.count_buffer = hk_pool_upload(cmd, zero, sizeof(zero), 4);
   }

   struct poly_gs_info *gsi = &count->info.gs;

   if (indirect) {
      if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         struct hk_addr_range heap = hk_heap_range(cmd);

         cmd->geom_index_buffer = heap.addr;
         cmd->geom_index_count = heap.range;
      } else {
         cmd->geom_index_count =
            poly_gs_rast_vertices(gsi->shape, gsi->max_indices, 1, 0);
      }
   } else {
      poly_geometry_params_set_draw(&params, mode, gsi->shape, gsi->max_indices,
                                    draw.b.count[0], draw.b.count[1]);

      uint64_t size =
         (uint64_t)params.input_primitives * params.count_buffer_stride;
      if (count->info.gs.prefix_sum && size) {
         params.count_buffer = hk_pool_alloc(cmd, size, 4).gpu;
      }

      cmd->geom_index_count = params.draw.index_count;
      cmd->geom_instance_count = params.draw.instance_count;

      if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         params.output_index_buffer =
            hk_pool_alloc(cmd, (uint64_t)cmd->geom_index_count * 4, 4).gpu;

         cmd->geom_index_buffer = params.output_index_buffer;
      }
   }

   if (gsi->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      cmd->geom_index_buffer =
         hk_pool_upload(cmd, count->info.gs.topology, gsi->max_indices * 4, 4);
   }

   desc->root_dirty = true;
   return hk_pool_upload(cmd, &params, sizeof(params), 8);
}

static void
hk_upload_tess_params(struct hk_cmd_buffer *cmd, struct poly_tess_params *out,
                      struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *tcs = hk_only_variant(gfx->shaders[MESA_SHADER_TESS_CTRL]);

   enum poly_tess_partitioning partitioning =
      gfx->tess.info.spacing == TESS_SPACING_EQUAL
         ? POLY_TESS_PARTITIONING_INTEGER
      : gfx->tess.info.spacing == TESS_SPACING_FRACTIONAL_ODD
         ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
         : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;

   struct poly_tess_params args = {
      /* The software tessellator's coordinates and indices */
      .heap = gfx->tess.hw ? 0 : hk_heap(cmd),
      .tcs_stride_el = tcs->info.tess.tcs_output_stride / 4,
      .statistic = hk_pipeline_stat_addr(
         cmd,
         VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT),

      .input_patch_size = dyn->ts.patch_control_points,
      .output_patch_size = tcs->info.tess.tcs_output_patch_size,
      .tcs_patch_constants = tcs->info.tess.tcs_nr_patch_outputs,
      .tcs_per_vertex_outputs = tcs->info.tess.tcs_per_vertex_outputs,
      .partitioning = partitioning,
      .points_mode = gfx->tess.info.points,
      .isolines = gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES,
   };

   if (!args.points_mode && gfx->tess.info.mode != TESS_PRIMITIVE_ISOLINES) {
      args.ccw = gfx->tess.info.ccw;
      args.ccw ^=
         dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }

   /* The hardware tessellator reads the levels from the factor buffer the
    * TCS writes, one struct per unrolled patch. It needs no tessellator
    * outputs: no coordinates, counts or draws.
    */
   if (gfx->tess.hw) {
      assert(!agx_is_indirect(draw.b));

      bool quad = gfx->tess.info.mode == TESS_PRIMITIVE_QUADS;
      bool fp32 = HK_PERF(dev, HWTESS32);
      unsigned in_patches = draw.b.count[0] / args.input_patch_size;
      unsigned unrolled_patches = in_patches * draw.b.count[1];

      uint64_t tcs_B = (uint64_t)unrolled_patches * args.tcs_stride_el * 4;
      uint64_t factors_B =
         (uint64_t)unrolled_patches * poly_tess_hw_factor_size(quad, fp32);

      args.tcs_buffer = hk_pool_alloc(cmd, tcs_B, 4).gpu;
      args.patches_per_instance = in_patches;
      args.nr_patches = unrolled_patches;
      args.hw_factors = hk_pool_alloc(cmd, factors_B, 16).gpu;
      args.hw_factors_quad = quad;
      args.hw_factors_fp32 = fp32;

      gfx->tess.out_draws = 0;
      gfx->tess.hw_factors = args.hw_factors;
      gfx->tess.hw_factors_size_B = factors_B;
      gfx->tess.hw_patches = unrolled_patches;
      memcpy(out, &args, sizeof(args));
      return;
   }

   uint32_t draw_stride_el = 5;
   size_t draw_stride_B = draw_stride_el * sizeof(uint32_t);

   args.patch_coord_buffer = hk_heap_range(cmd).addr;

   if (!agx_is_indirect(draw.b)) {
      unsigned in_patches = draw.b.count[0] / args.input_patch_size;
      unsigned unrolled_patches = in_patches * draw.b.count[1];

      uint64_t alloc = 0;
      uint64_t tcs_out_offs = alloc;
      alloc += (uint64_t)unrolled_patches * args.tcs_stride_el * 4;

      uint64_t patch_coord_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      uint64_t count_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      /* Single API draw */
      uint64_t draw_offs = alloc;
      alloc += draw_stride_B;

      struct agx_ptr blob = hk_pool_alloc(cmd, alloc, 4);
      args.tcs_buffer = blob.gpu + tcs_out_offs;
      args.patches_per_instance = in_patches;
      args.coord_allocs = blob.gpu + patch_coord_offs;
      args.nr_patches = unrolled_patches;
      args.out_draws = blob.gpu + draw_offs;
      args.counts = blob.gpu + count_offs;
   } else {
      /* Allocate 3x indirect global+local grids for VS/TCS/tess */
      uint32_t grid_stride = sizeof(uint32_t) * 6;
      gfx->tess.grids = hk_pool_alloc(cmd, grid_stride * 3, 4).gpu;

      args.out_draws = hk_pool_alloc(cmd, draw_stride_B, 4).gpu;
   }

   gfx->tess.out_draws = args.out_draws;
   memcpy(out, &args, sizeof(args));
}

/* Most mesh records a direct task draw allocates on the CPU */
#define HK_MESH_RECORDS_MAX_B (1ull << 30)

static void
hk_mesh_workgroup(struct hk_shader *s, uint32_t wg[3])
{
   for (unsigned i = 0; i < 3; ++i)
      wg[i] = s->b.info.workgroup_size[i];
}

static uint32_t
hk_mesh_draw_vertices(const struct poly_mesh_info *info)
{
   return info->max_primitives * mesa_vertices_per_prim(info->prim);
}

/*
 * Parameters of a mesh draw. A direct draw's first stage is set up here, an
 * indirect draw's by libagx_mesh_setup_indirect.
 */
static uint64_t
hk_upload_mesh_params(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                      struct agx_grid grid)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *task = gfx->shaders[MESA_SHADER_TASK];
   struct hk_shader *mesh =
      &gfx->shaders[MESA_SHADER_MESH]->variants[HK_MESH_VARIANT_MAIN];

   struct poly_mesh_params params = {
      .payloads = AGX_ZERO_PAGE_ADDRESS,
      .draw_id = draw_id,
   };

   if (task) {
      params.payload_stride =
         align(hk_only_variant(task)->info.mesh.payload_size, 16);
   }

   if (!agx_is_indirect(grid)) {
      uint32_t count[3] = {grid.count[0], grid.count[1], grid.count[2]};
      uint32_t stride =
         task ? params.payload_stride + 16 : mesh->info.mesh.record_stride;

      uint64_t total = (uint64_t)count[0] * count[1] * count[2];
      uint64_t alloc = 0;

      if (total <= POLY_MAX_MESH_WORKGROUPS && total * stride <= UINT32_MAX)
         alloc = hk_pool_alloc(cmd, total * stride, 16).gpu;

      if (!alloc) {
         mesa_logw_once("hk: a mesh draw whose outputs take over 4 GiB was "
                        "left out");
         count[0] = count[1] = count[2] = 0;
      }

      uint32_t wg[3];
      hk_mesh_workgroup(task ? hk_only_variant(task) : mesh, wg);

      poly_mesh_params_set_grid(&params, count, wg, alloc, task != NULL,
                                hk_mesh_draw_vertices(&mesh->info.mesh));

      /* With the task launches bounded at compile time, the mesh records are
       * allocated here too, up to HK_MESH_RECORDS_MAX_B, instead of from the
       * geometry heap. The bound is not the count: memory may go unused.
       */
      uint32_t launch = task ? hk_only_variant(task)->info.mesh.max_launch : 0;

      if (task && alloc && launch != UINT32_MAX && !gfx->mesh_hw) {
         uint64_t records = total * launch * mesh->info.mesh.record_stride;

         if (records && records <= HK_MESH_RECORDS_MAX_B)
            params.outputs = hk_pool_alloc(cmd, records, 16).gpu;
      }
   }

   /* The mesh hardware's grid of the launches follows, for the setup kernel */
   if (task && gfx->mesh_hw) {
      struct hk_mesh_hw_task_params hw = {.task = params};
      return hk_pool_upload(cmd, &hw, sizeof(hw), 8);
   }

   return hk_pool_upload(cmd, &params, sizeof(params), 8);
}

/* A hardware mesh draw's parameters (hk_nir_lower_mesh_hw.c): its grid, which
 * the passthrough object program and the mesh program read, an indirect draw's
 * from the command itself, as Metal's (mesh.md) */
static uint64_t
hk_upload_mesh_hw_params(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                         struct agx_grid grid)
{
   struct hk_mesh_hw_params params = {
      .grid = agx_is_indirect(grid)
                 ? grid.ptr
                 : hk_pool_upload(cmd, grid.count, sizeof(grid.count), 4),
      .draw_id = draw_id,
   };

   return hk_pool_upload(cmd, &params, sizeof(params), 8);
}

static struct hk_api_shader *
hk_build_meta_shader_locked(struct hk_device *dev, struct hk_internal_key *key,
                            hk_internal_builder_t builder)
{
   /* Try to get the cached shader */
   struct hash_entry *ent = _mesa_hash_table_search(dev->kernels.ht, key);
   if (ent)
      return ent->data;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, NULL);
   builder(&b, key->key);

   const struct vk_pipeline_robustness_state rs = {
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
   };

   struct vk_shader_compile_info info = {
      .stage = b.shader->info.stage,
      .nir = b.shader,
      .robustness = &rs,
   };

   hk_preprocess_nir_internal(dev->vk.physical, b.shader);

   struct hk_api_shader *s;
   if (hk_compile_shader(dev, &info, NULL, NULL, NULL, NULL, &s) != VK_SUCCESS)
      return NULL;

   /* ..and cache it before we return. The key is on the stack right now, so
    * clone it before using it as a hash table key. The clone is logically owned
    * by the hash table.
    */
   size_t total_key_size = sizeof(*key) + key->key_size;
   void *cloned_key = ralloc_memdup(dev->kernels.ht, key, total_key_size);

   _mesa_hash_table_insert(dev->kernels.ht, cloned_key, s);
   return s;
}

struct hk_api_shader *
hk_meta_shader(struct hk_device *dev, hk_internal_builder_t builder, void *data,
               size_t data_size)
{
   size_t total_key_size = sizeof(struct hk_internal_key) + data_size;

   struct hk_internal_key *key = alloca(total_key_size);
   key->builder = builder;
   key->key_size = data_size;

   if (data_size)
      memcpy(key->key, data, data_size);

   simple_mtx_lock(&dev->kernels.lock);
   struct hk_api_shader *s = hk_build_meta_shader_locked(dev, key, builder);
   simple_mtx_unlock(&dev->kernels.lock);

   return s;
}

static struct agx_draw
hk_draw_as_indexed_indirect(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   assert(draw.indexed);

   if (agx_is_indirect(draw.b))
      return draw;

   VkDrawIndexedIndirectCommand desc = {
      .indexCount = draw.b.count[0],
      .instanceCount = draw.b.count[1],
      .firstIndex = draw.start,
      .vertexOffset = draw.index_bias,
      .firstInstance = draw.start_instance,
   };

   return agx_draw_indexed_indirect(
      hk_pool_upload(cmd, &desc, sizeof(desc), 4), draw.index_buffer,
      draw.index_buffer_range_B, draw.index_size, draw.restart);
}

static struct agx_draw
hk_draw_without_restart(struct hk_cmd_buffer *cmd, struct agx_draw draw,
                        uint32_t draw_count)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   perf_debug(cmd, "Unrolling primitive restart due to GS/XFB");

   /* The unroll kernel assumes an indirect draw. Synthesize one if needed */
   draw = hk_draw_as_indexed_indirect(cmd, draw);

   /* Next, we unroll the index buffer used by the indirect draw */
   enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

   assert(draw_count == 1 && "TODO: multidraw");

   struct libagx_unroll_restart_args ia = {
      .heap = hk_heap(cmd),
      .index_buffer = draw.index_buffer,
      .in_draw = draw.b.ptr,
      .out_draw = hk_pool_alloc(cmd, 5 * sizeof(uint32_t) * draw_count, 4).gpu,
      .max_draws = 1 /* TODO: MDI */,
      .restart_index = dyn->ia.primitive_restart_index,
      .index_buffer_size_el = agx_draw_index_range_el(draw),
      .index_size_log2 = draw.index_size,
      .flatshade_first =
         dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
      .dgc_index =
         cmd->state.gfx.dgc.index_token ? cmd->state.gfx.dgc.index_addr : 0,
      .dgc_index_dx = cmd->state.gfx.dgc.index_dx,
   };

   libagx_unroll_restart_struct(cmd, agx_1d(1024 * draw_count),
                                AGX_BARRIER_ALL | AGX_PREGFX, ia,
                                poly_compact_prim(prim));

   struct hk_addr_range heap = hk_heap_range(cmd);

   return agx_draw_indexed_indirect(ia.out_draw, heap.addr, heap.range,
                                    draw.index_size, false /* restart */);
}

/* prebatch (G15, unless HK_PERFTEST=noprebatch): the vertex shader and the
 * geometry or tessellation control shader of a direct draw run as two compute
 * launches ahead of the render, the second behind the first. They share
 * nothing with another draw's: each draw has its own parameters, vertex
 * outputs, patches, factors and indices, and Vulkan orders the stores of two
 * draws' shaders only by a barrier, which ends the stream. So the vertex
 * launches of successive draws run beside each other and their second launches
 * after them, all behind one barrier (hk_cdm_hold), where each draw alone took
 * two. A draw that a kernel of ours prepares or finishes keeps its turn: an
 * ordered launch releases what is held back before it.
 */
static bool
hk_batches_prerast(struct hk_cmd_buffer *cmd, struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   return dev->dev.params.gpu_generation >= 15 && !HK_PERF(dev, NOPREBATCH) &&
          !HK_PERF(dev, CDMSERIAL) && !agx_is_indirect(draw.b) &&
          !cmd->state.gfx.dgc.index_token;
}

/* prepack (G15, unless HK_PERFTEST=noprepack): the workgroup for a launch
 * ahead of the render whose grid is a draw's vertices, primitives or patches
 * by its instances. The hardware gives each workgroup SIMD groups of its own:
 * a draw of a few vertices and many instances, or a tessellation control
 * shader at a patch a workgroup, ran 1 to 4 of their 32 lanes. The shaders
 * take their vertex, patch and instance from the place in the grid alone, so
 * a workgroup may take several of each. A control shader's, of `patch` output
 * vertices (0: another stage), holds whole patches and fits a SIMD group
 * (poly_nir_lower_tcs_any_workgroup). Off, and for a grid in memory, it is a
 * patch, or 64 vertices or primitives.
 */
static struct agx_workgroup
hk_prerast_workgroup(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                     unsigned patch)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   unsigned unit = MAX2(patch, 1), max = patch ? 32 : 64;

   if (dev->dev.params.gpu_generation < 15 || HK_PERF(dev, NOPREPACK) ||
       agx_is_indirect(grid))
      return agx_workgroup(patch ? patch : 64, 1, 1);

   unsigned x = CLAMP(grid.count[0], unit, max / unit * unit);
   unsigned best_x = x, best_y = 1;
   uint64_t fewest = UINT64_MAX;

   /* As wide as the draw first, then narrower and taller: the shape with the
    * fewest SIMD groups
    */
   for (;;) {
      unsigned y = CLAMP(grid.count[1], 1, max / x);
      uint64_t groups = (uint64_t)DIV_ROUND_UP(grid.count[0], x) *
                        DIV_ROUND_UP(grid.count[1], y) *
                        DIV_ROUND_UP(x * y, 32);

      if (groups < fewest) {
         fewest = groups;
         best_x = x;
         best_y = y;
      }

      if (x == unit || grid.count[1] <= 1)
         break;

      x = DIV_ROUND_UP(x / unit, 2) * unit;
   }

   return agx_workgroup(best_x, best_y, 1);
}

static struct agx_draw
hk_launch_gs_prerast(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     struct agx_draw draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct agx_grid grid_vs, grid_gs;

   struct hk_shader *vs = hk_bound_sw_vs_before_gs(gfx);
   struct hk_shader *main = hk_main_gs_variant(gs);
   struct hk_shader *count = hk_count_gs_variant(gs);
   struct hk_shader *pre_gs = hk_pre_gs_variant(gs);

   uint64_t vertex_params = desc->root.draw.vertex_params;
   uint64_t geometry_params = desc->root.draw.geometry_params;
   unsigned count_words = count->info.gs.count_words;

   if (false /* TODO */)
      perf_debug(cmd, "Transform feedbck");
   else if (count_words)
      perf_debug(cmd, "Geometry shader with counts");
   else
      perf_debug(cmd, "Geometry shader without counts");

   enum mesa_prim mode = hk_gs_in_prim(cmd);
   bool unrolled = draw.restart;

   if (draw.restart) {
      draw = hk_draw_without_restart(cmd, draw, 1);
      mode = u_decomposed_prim(mode);
   }

   /* With tessellation, it read the sequence's index buffer. */
   bool dgc_index = gfx->dgc.index_token && draw.indexed &&
                    !gfx->shaders[MESA_SHADER_TESS_EVAL];

   /* Setup grids */
   if (agx_is_indirect(draw.b)) {
      struct libagx_gs_setup_indirect_args gsi = {
         .heap = hk_heap(cmd),
         .index_buffer = draw.index_buffer,
         .draw = draw.b.ptr,
         .vp = desc->root.draw.vertex_params,
         .p = desc->root.draw.geometry_params,
         .vs_outputs = vs->b.info.outputs,
         .prim = mode,
         .is_prefix_summing = count->info.gs.prefix_sum,
         .max_indices = count->info.gs.max_indices,
         .shape = count->info.gs.shape,
         .dgc_index = dgc_index ? gfx->dgc.index_addr : 0,
         .dgc_index_dx = gfx->dgc.index_dx,
         .dgc_unrolled = unrolled,
      };

      if (draw.indexed) {
         gsi.index_size_B = agx_index_size_to_B(draw.index_size);
         gsi.index_buffer_range_el = agx_draw_index_range_el(draw);
      }

      libagx_gs_setup_indirect_struct(cmd, agx_1d(1),
                                      AGX_BARRIER_ALL | AGX_PREGFX, gsi);

      grid_vs = agx_grid_indirect_local(
         vertex_params + offsetof(struct poly_vertex_params, grid));

      grid_gs = agx_grid_indirect_local(
         geometry_params + offsetof(struct poly_geometry_params, grid));
   } else {
      grid_vs = grid_gs = draw.b;
      grid_gs.count[0] = u_decomposed_prims_for_vertices(mode, draw.b.count[0]);
   }

   struct agx_workgroup wg = hk_prerast_workgroup(cmd, grid_gs, 0);

   /* Transform feedback and various queries require extra dispatching,
    * determine if we need that here.
    */
   VkQueryPipelineStatisticFlagBits gs_queries =
      VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT |
      VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;

   struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
   bool xfb_or_queries =
      main->info.gs.xfb || (root->draw.pipeline_stats_flags & gs_queries);

   bool batch = hk_batches_prerast(cmd, draw) &&
                !gfx->shaders[MESA_SHADER_TESS_EVAL] && !xfb_or_queries;

   /* Launch the vertex shader first */
   hk_reserve_scratch(cmd, cs, vs);
   hk_dispatch_with_usc(dev, cs, &vs->b.info,
                        hk_upload_usc_words(cmd, vs,
                                            vs->info.stage == MESA_SHADER_VERTEX
                                               ? gfx->linked[MESA_SHADER_VERTEX]
                                               : vs->only_linked),
                        grid_vs, hk_prerast_workgroup(cmd, grid_vs, 0), !batch);

   if (xfb_or_queries) {
      /* If we need counts, launch the count shader and prefix sum the results. */
      if (count_words) {
         perf_debug(dev, "Geometry shader count");
         hk_dispatch_with_local_size(cmd, cs, count, grid_gs, wg, true);
      }

      if (count->info.gs.prefix_sum) {
         perf_debug(dev, "Geometry shader transform feedback prefix sum");
         libagx_prefix_sum_geom(cmd, agx_1d(1024 * count_words),
                                AGX_BARRIER_ALL | AGX_PREGFX, geometry_params);
      }

      /* Transform feedback / query program */
      perf_debug(dev, "Transform feedback / geometry query");
      hk_dispatch_with_local_size(cmd, cs, pre_gs, agx_1d(1),
                                  agx_workgroup(1, 1, 1), true);
   }

   /* Pre-rast geometry shader */
   if (!batch) {
      hk_dispatch_with_local_size(cmd, cs, main, grid_gs, wg, true);
   } else if (!agx_is_shader_empty(&main->b)) {
      hk_reserve_scratch(cmd, cs, main);
      hk_cdm_hold(cs, &main->b.info,
                  hk_upload_usc_words(cmd, main, main->only_linked), grid_gs,
                  wg);
   }

   if (poly_gs_indexed(count->info.gs.shape)) {
      enum agx_index_size index_size =
         agx_translate_index_size(poly_gs_index_size(count->info.gs.shape));

      if (agx_is_indirect(draw.b)) {
         return agx_draw_indexed_indirect(
            geometry_params + offsetof(struct poly_geometry_params, draw),
            cmd->geom_index_buffer, cmd->geom_index_count, index_size, true);
      } else {
         return agx_draw_indexed(cmd->geom_index_count,
                                 cmd->geom_instance_count, 0, 0, 0,
                                 cmd->geom_index_buffer,
                                 cmd->geom_index_count * 4, index_size, true);
      }
   } else {
      if (agx_is_indirect(draw.b)) {
         return agx_draw_indirect(geometry_params +
                                  offsetof(struct poly_geometry_params, draw));
      } else {
         return (struct agx_draw){
            .b = agx_3d(cmd->geom_index_count, cmd->geom_instance_count, 1),
         };
      }
   }
}

static struct agx_draw
hk_launch_tess(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
               struct agx_draw draw, uint64_t c_prims, uint64_t c_inv)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct agx_grid grid_vs, grid_tcs, grid_tess;

   struct hk_shader *vs = hk_bound_sw_vs(gfx);
   struct hk_shader *tcs = hk_only_variant(gfx->shaders[MESA_SHADER_TESS_CTRL]);

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t input_patch_size = dyn->ts.patch_control_points;
   uint64_t state = gfx->descriptors.root.draw.tess_params;
   struct hk_tess_info info = gfx->tess.info;

   perf_debug(cmd, "Tessellation");

   uint64_t tcs_stat = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT);

   /* Setup grids */
   if (agx_is_indirect(draw.b)) {
      perf_debug(cmd, "Indirect tessellation");

      struct libagx_tess_setup_indirect_args args = {
         .p = state,
         .grids = gfx->tess.grids,
         .indirect = draw.b.ptr,
         .vp = gfx->descriptors.root.draw.vertex_params,
         .vertex_outputs = vs->b.info.outputs,
         .tcs_statistic = hk_pipeline_stat_addr(
            cmd,
            VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT),
         .dgc_index = gfx->dgc.index_token ? gfx->dgc.index_addr : 0,
         .dgc_index_dx = gfx->dgc.index_dx,
      };

      if (draw.indexed) {
         args.in_index_buffer = draw.index_buffer;
         args.in_index_size_B = agx_index_size_to_B(draw.index_size);
         args.in_index_buffer_range_el = agx_draw_index_range_el(draw);
      }

      libagx_tess_setup_indirect_struct(cmd, agx_1d(1),
                                        AGX_BARRIER_ALL | AGX_PREGFX, args);

      uint32_t grid_stride = sizeof(uint32_t) * 6;
      grid_vs = agx_grid_indirect_local(gfx->tess.grids + 0 * grid_stride);
      grid_tcs = agx_grid_indirect_local(gfx->tess.grids + 1 * grid_stride);
      grid_tess = agx_grid_indirect_local(gfx->tess.grids + 2 * grid_stride);
   } else {
      uint32_t patches = draw.b.count[0] / input_patch_size;
      grid_vs = grid_tcs = draw.b;

      grid_tcs.count[0] = patches * tcs->info.tess.tcs_output_patch_size;
      grid_tess = agx_1d(patches * draw.b.count[1]);

      /* TCS invocation counter increments once per-patch of each instance */
      if (hk_stat_enabled(tcs_stat)) {
         perf_debug(cmd, "Direct TCS statistic");
         libagx_increment_statistic(cmd, agx_1d(1),
                                    AGX_BARRIER_ALL | AGX_PREGFX, tcs_stat,
                                    (uint64_t)patches * draw.b.count[1]);
      }
   }

   /* First launch the VS and TCS */
   bool batch = gfx->tess.hw && hk_batches_prerast(cmd, draw);
   struct agx_workgroup wg_tcs =
      hk_prerast_workgroup(cmd, grid_tcs, tcs->info.tess.tcs_output_patch_size);

   uint32_t usc_vs =
      hk_upload_usc_words(cmd, vs, gfx->linked[MESA_SHADER_VERTEX]);
   hk_reserve_scratch(cmd, cs, vs);

   if (gfx->tess.merged) {
      perf_debug(cmd, "Vertex and tessellation control shader in one launch");

      hk_dispatch_with_usc(dev, cs, &vs->b.info, usc_vs, grid_tcs, wg_tcs,
                           !batch);
   } else {
      uint32_t usc_tcs = hk_upload_usc_words(cmd, tcs, tcs->only_linked);
      hk_reserve_scratch(cmd, cs, tcs);

      hk_dispatch_with_usc(dev, cs, &vs->b.info, usc_vs, grid_vs,
                           hk_prerast_workgroup(cmd, grid_vs, 0), !batch);

      if (batch)
         hk_cdm_hold(cs, &tcs->b.info, usc_tcs, grid_tcs, wg_tcs);
      else
         hk_dispatch_with_usc(dev, cs, &tcs->b.info, usc_tcs, grid_tcs, wg_tcs,
                              true);
   }

   /* The hardware tessellator takes the levels the TCS wrote: the draw is
    * hk_vdm_tessellate's.
    */
   if (gfx->tess.hw) {
      perf_debug(cmd, "Hardware tessellation");
      return draw;
   }

   /* First generate counts, then prefix sum them, and then tessellate. */
   libagx_tessellate(cmd, grid_tess, AGX_BARRIER_ALL | AGX_PREGFX, info.mode,
                     POLY_TESS_MODE_COUNT, state);

   libagx_prefix_sum_tess(cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX,
                          state, c_prims, c_inv, c_prims || c_inv);

   libagx_tessellate(cmd, grid_tess, AGX_BARRIER_ALL | AGX_PREGFX, info.mode,
                     POLY_TESS_MODE_WITH_COUNTS, state);

   struct hk_addr_range heap = hk_heap_range(cmd);

   return agx_draw_indexed_indirect(gfx->tess.out_draws, heap.addr, heap.range,
                                    AGX_INDEX_SIZE_U32, false);
}

void
hk_cmd_bind_graphics_shader(struct hk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct hk_api_shader *shader)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* Null fragment shaders are annoying to handle, because we may still need an
    * actual fragment shader to attach a prolog to. Rather than adding special
    * cases, we just bind an empty fragment shader instead of NULL to make
    * everything work correctly.
    */
   if (stage == MESA_SHADER_FRAGMENT && shader == NULL) {
      shader = dev->null_fs;
   }

   assert(stage < ARRAY_SIZE(cmd->state.gfx.shaders));
   if (cmd->state.gfx.shaders[stage] == shader)
      return;

   cmd->state.gfx.shaders[stage] = shader;
   cmd->state.gfx.shaders_dirty |= BITFIELD_BIT(stage);
   hk_descriptor_state_bind_shader(&cmd->state.gfx.descriptors, shader);

   if (stage == MESA_SHADER_FRAGMENT) {
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   }

   /* A mesh shader replaces the input assembly's topology */
   if (stage == MESA_SHADER_MESH) {
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   }
}

/* The bound mesh shader's hardware variant */
static const struct hk_mesh_hw_info *
hk_mesh_hw_info(const struct hk_graphics_state *gfx)
{
   assert(gfx->mesh_hw);

   return &gfx->shaders[MESA_SHADER_MESH]
              ->variants[HK_MESH_VARIANT_HW]
              .info.mesh_hw;
}

static void
hk_flush_shaders(struct hk_cmd_buffer *cmd)
{
   if (cmd->state.gfx.shaders_dirty == 0)
      return;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   desc->root_dirty = true;

   /* Geometry shading overrides the restart index, reemit on rebind */
   if (IS_SHADER_DIRTY(GEOMETRY)) {
      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];

      desc->root.draw.api_gs = gs && !gs->is_passthrough;
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   }

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_api_shader *fs = gfx->shaders[MESA_SHADER_FRAGMENT];

   /* If we have a new VS/FS pair, UVS locations may have changed so need to
    * relink. We do this here because there's no dependence on the fast linked
    * shaders.
    */
   agx_assign_uvs(&gfx->linked_varyings, &hw_vs->info.uvs,
                  hk_main_fs_variant(fs)->info.fs.interp.flat,
                  hk_main_fs_variant(fs)->info.fs.interp.linear);

   for (unsigned i = 0; i < VARYING_SLOT_MAX; ++i) {
      desc->root.draw.uvs_index[i] = gfx->linked_varyings.slots[i];
   }

   if (gfx->shaders[MESA_SHADER_MESH] && gfx->mesh_hw) {
      const struct hk_mesh_hw_info *mi = hk_mesh_hw_info(gfx);

      for (unsigned i = 0; i < 32; ++i) {
         if (mi->prim_offset[i] != HK_MESH_HW_NO_PRIM_OUTPUT)
            desc->root.draw.uvs_index[VARYING_SLOT_VAR0 + i] =
               mi->prim_offset[i];
      }

      if (mi->prim_id_offset != HK_MESH_HW_NO_PRIM_OUTPUT)
         desc->root.draw.uvs_index[VARYING_SLOT_PRIMITIVE_ID] =
            mi->prim_id_offset;
   }
}

static struct agx_shader_part *
hk_get_prolog_epilog_locked(struct hk_device *dev, struct hk_internal_key *key,
                            hk_internal_builder_t builder, bool preprocess_nir,
                            bool stop, unsigned cf_base, unsigned nr_samples)
{
   /* Try to get the cached shader */
   struct hash_entry *ent = _mesa_hash_table_search(dev->prolog_epilog.ht, key);
   if (ent)
      return ent->data;

   nir_builder b = nir_builder_init_simple_shader(0, &agx_nir_options, NULL);
   builder(&b, key->key);

   if (preprocess_nir)
      agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev = agx_gather_device_key(&dev->dev),
      .secondary = true,
      .no_stop = !stop,
   };

   /* We always use dynamic sample shading in the GL driver. Indicate that. */
   if (b.shader->info.stage == MESA_SHADER_FRAGMENT) {
      backend_key.fs.cf_base = cf_base;
      backend_key.fs.nr_samples = nr_samples;

      if (b.shader->info.fs.uses_sample_shading)
         backend_key.fs.inside_sample_loop = true;
   }

   struct agx_shader_part *part =
      rzalloc(dev->prolog_epilog.ht, struct agx_shader_part);

   agx_compile_shader_nir(b.shader, &backend_key, part);

   ralloc_free(b.shader);

   /* ..and cache it before we return. The key is on the stack right now, so
    * clone it before using it as a hash table key. The clone is logically owned
    * by the hash table.
    */
   size_t total_key_size = sizeof(*key) + key->key_size;
   void *cloned_key = ralloc_memdup(dev->prolog_epilog.ht, key, total_key_size);

   _mesa_hash_table_insert(dev->prolog_epilog.ht, cloned_key, part);
   return part;
}

static struct agx_shader_part *
hk_get_prolog_epilog(struct hk_device *dev, const void *data, size_t data_size,
                     hk_internal_builder_t builder, bool preprocess_nir,
                     bool stop, unsigned cf_base, unsigned nr_samples)
{
   /* Build the meta shader key */
   size_t total_key_size = sizeof(struct hk_internal_key) + data_size;

   struct hk_internal_key *key = alloca(total_key_size);
   key->builder = builder;
   key->key_size = data_size;

   if (data_size)
      memcpy(key->key, data, data_size);

   simple_mtx_lock(&dev->prolog_epilog.lock);

   struct agx_shader_part *part = hk_get_prolog_epilog_locked(
      dev, key, builder, preprocess_nir, stop, cf_base, nr_samples);

   simple_mtx_unlock(&dev->prolog_epilog.lock);
   return part;
}

static struct hk_linked_shader *
hk_get_fast_linked_locked_vs(struct hk_device *dev, struct hk_shader *shader,
                             struct hk_fast_link_key_vs *key)
{
   struct agx_shader_part *prolog =
      hk_get_prolog_epilog(dev, &key->prolog, sizeof(key->prolog),
                           agx_nir_vs_prolog, false, false, 0, 0);

   struct hk_linked_shader *linked =
      hk_fast_link(dev, false, shader, prolog, NULL, 0, 1);

   struct hk_fast_link_key *key_clone =
      ralloc_memdup(shader->linked.ht, key, sizeof(*key));

   /* XXX: Fix this higher up the stack */
   linked->sw_indexing = !key->prolog.hw || key->prolog.adjacency;
   linked->b.uses_base_param |= linked->sw_indexing;

   linked->key = key_clone;
   _mesa_hash_table_insert(shader->linked.ht, key_clone, linked);
   return linked;
}

static bool
lower_fs_root(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_root_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT));
   return true;
}

static void
build_fs_prolog(nir_builder *b, const void *key)
{
   agx_nir_fs_prolog(b, key);

   /* Lower load_stat_query_address_agx, needed for FS statistics */
   NIR_PASS(_, b->shader, hk_lower_uvs_index, MESA_SHADER_FRAGMENT, 0, false);
   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lower_fs_root,
            nir_metadata_control_flow, NULL);
}

/* Whether a draw's epilog is the one a fragment shader's variant has in it, and
 * its prolog's coefficients come after the variant's: a colour no target takes
 * may leave it fewer inputs. A draw whose tilebuffer holds the stored depth, or
 * whose epilog tests or writes a depth of its own accord, takes the epilog.
 */
bool
hk_fs_colours_match(const struct hk_shader *shader,
                    const struct hk_shader *colours,
                    const struct hk_fast_link_key_fs *key)
{
   const struct agx_fs_epilog_key *epilog = &key->epilog;
   const struct hk_fs_colours *c = &colours->info.fs.colours;

   return epilog->nr_samples == 1 && key->nr_samples_shaded == 0 &&
          !epilog->force_small_tile && !epilog->depth_slot &&
          !epilog->store_depth && !epilog->bounds_test &&
          !epilog->depth_never &&
          (!key->prolog.cf_base ||
           key->prolog.cf_base == colours->b.info.varyings.fs.nr_cf) &&
          !memcmp(&epilog->link, &shader->info.fs.epilog_key,
                  sizeof(epilog->link)) &&
          !memcmp(&epilog->blend, &c->blend, sizeof(c->blend)) &&
          !memcmp(epilog->remap, c->remap, sizeof(c->remap)) &&
          !memcmp(epilog->rt_formats, c->rt_formats, sizeof(c->rt_formats));
}

/* A fragment shader's link for a draw's key: of the main shader and its parts,
 * or of the variant with its blending in it (colours), for a key it matches,
 * whose parts the main shader's link had already
 */
struct hk_linked_shader *
hk_link_fs(struct hk_device *dev, struct hk_shader *shader,
           struct hk_shader *colours, const struct hk_fast_link_key_fs *key)
{
   /* TODO: prolog without fs needs to work too... */
   bool needs_prolog =
      key->prolog.statistics || key->prolog.cull_distance_size ||
      key->prolog.conservative || key->prolog.api_sample_mask != 0xff ||
      key->prolog.bounds_samples;

   struct agx_shader_part *prolog = NULL;
   if (needs_prolog) {
      prolog = hk_get_prolog_epilog(dev, &key->prolog, sizeof(key->prolog),
                                    build_fs_prolog, false, false,
                                    key->prolog.cf_base, 0);
   }

   /* If sample shading is used, don't stop at the epilog, there's a
    * footer that the fast linker will insert to stop.
    */
   bool epilog_stop = (key->nr_samples_shaded == 0);

   /* The interpolated depth comes after the other parts' coefficients */
   struct agx_fs_epilog_key epilog_key = key->epilog;
   if (agx_fs_epilog_reads_z(&epilog_key) || epilog_key.store_depth) {
      epilog_key.cf_base = MAX2(shader->b.info.varyings.fs.nr_cf,
                                prolog ? prolog->info.varyings.fs.nr_cf : 0);
   }

   struct agx_shader_part *epilog = NULL;
   if (!colours) {
      epilog = hk_get_prolog_epilog(dev, &epilog_key, sizeof(epilog_key),
                                    agx_nir_fs_epilog, true, epilog_stop,
                                    epilog_key.cf_base, epilog_key.nr_samples);
   } else {
      perf_debug_dev(&dev->dev,
                     "Colours in the main: a fragment program with no epilog");
   }

   struct hk_linked_shader *linked =
      hk_fast_link(dev, true, colours ? colours : shader, prolog, epilog,
                   key->nr_samples_shaded, key->epilog.nr_samples);
   linked->main = colours;

   /* The variant stores what this key's epilog would, so its marks are the
    * same (agx_nir_lower_fs_colours_in_main)
    */
   if (agx_fs_link_marks(&linked->b, &key->epilog)) {
      perf_debug_dev(&dev->dev, "Opaque with colours left out: marks 0x%x",
                     linked->b.tib_written);
   }

   linked->key = ralloc_memdup(linked, key, sizeof(*key));
   return linked;
}

static struct hk_linked_shader *
hk_get_fast_linked_locked_fs(struct hk_device *dev, struct hk_shader *shader,
                             struct hk_fast_link_key_fs *key)
{
   /* The variant with its blending in it, for the colour state it has: its
    * pipeline's, which a draw leaves only where an attachment is not bound
    */
   struct hk_shader *colours = shader->linked.colours;
   if (colours && !hk_fs_colours_match(shader, colours, key))
      colours = NULL;

   struct hk_linked_shader *linked = hk_link_fs(dev, shader, colours, key);
   _mesa_hash_table_insert(shader->linked.ht, linked->key, linked);
   return linked;
}

/*
 * First, look for a fully linked variant. Else, build the required shader
 * parts and link.
 */
static struct hk_linked_shader *
hk_get_fast_linked(struct hk_device *dev, struct hk_shader *shader, void *key)
{
   size_t key_size = shader->info.stage == MESA_SHADER_VERTEX
                        ? sizeof(struct hk_fast_link_key_vs)
                        : sizeof(struct hk_fast_link_key_fs);

   /* Most draws want the variant of the shader's last one. The comparison is
    * the hash table's.
    */
   struct hk_linked_shader *linked = p_atomic_read(&shader->linked.last);
   if (linked && !memcmp(linked->key, key, key_size))
      return linked;

   simple_mtx_lock(&shader->linked.lock);

   struct hash_entry *ent = _mesa_hash_table_search(shader->linked.ht, key);

   if (ent)
      linked = ent->data;
   else if (shader->info.stage == MESA_SHADER_VERTEX)
      linked = hk_get_fast_linked_locked_vs(dev, shader, key);
   else if (shader->info.stage == MESA_SHADER_FRAGMENT)
      linked = hk_get_fast_linked_locked_fs(dev, shader, key);
   else
      UNREACHABLE("invalid stage");

   p_atomic_set(&shader->linked.last, linked);
   simple_mtx_unlock(&shader->linked.lock);
   return linked;
}

static void
hk_update_fast_linked(struct hk_cmd_buffer *cmd, struct hk_shader *shader,
                      void *key)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *new = hk_get_fast_linked(dev, shader, key);
   mesa_shader_stage stage = shader->info.stage;

   if (cmd->state.gfx.linked[stage] != new) {
      cmd->state.gfx.linked[stage] = new;
      cmd->state.gfx.linked_dirty |= BITFIELD_BIT(stage);
   }
}

static enum agx_polygon_mode
translate_polygon_mode(VkPolygonMode vk_mode)
{
   static_assert((enum agx_polygon_mode)VK_POLYGON_MODE_FILL ==
                 AGX_POLYGON_MODE_FILL);
   static_assert((enum agx_polygon_mode)VK_POLYGON_MODE_LINE ==
                 AGX_POLYGON_MODE_LINE);
   static_assert((enum agx_polygon_mode)VK_POLYGON_MODE_POINT ==
                 AGX_POLYGON_MODE_POINT);

   assert(vk_mode <= VK_POLYGON_MODE_POINT);
   return (enum agx_polygon_mode)vk_mode;
}

static enum agx_zs_func
translate_compare_op(VkCompareOp vk_mode)
{
   static_assert((enum agx_zs_func)VK_COMPARE_OP_NEVER == AGX_ZS_FUNC_NEVER);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_LESS == AGX_ZS_FUNC_LESS);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_EQUAL == AGX_ZS_FUNC_EQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_LESS_OR_EQUAL ==
                 AGX_ZS_FUNC_LEQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_GREATER ==
                 AGX_ZS_FUNC_GREATER);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_NOT_EQUAL ==
                 AGX_ZS_FUNC_NOT_EQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_GREATER_OR_EQUAL ==
                 AGX_ZS_FUNC_GEQUAL);
   static_assert((enum agx_zs_func)VK_COMPARE_OP_ALWAYS == AGX_ZS_FUNC_ALWAYS);

   assert(vk_mode <= VK_COMPARE_OP_ALWAYS);
   return (enum agx_zs_func)vk_mode;
}

static enum agx_stencil_op
translate_stencil_op(VkStencilOp vk_op)
{
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_KEEP ==
                 AGX_STENCIL_OP_KEEP);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_ZERO ==
                 AGX_STENCIL_OP_ZERO);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_REPLACE ==
                 AGX_STENCIL_OP_REPLACE);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_INCREMENT_AND_CLAMP ==
                 AGX_STENCIL_OP_INCR_SAT);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_DECREMENT_AND_CLAMP ==
                 AGX_STENCIL_OP_DECR_SAT);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_INVERT ==
                 AGX_STENCIL_OP_INVERT);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_INCREMENT_AND_WRAP ==
                 AGX_STENCIL_OP_INCR_WRAP);
   static_assert((enum agx_stencil_op)VK_STENCIL_OP_DECREMENT_AND_WRAP ==
                 AGX_STENCIL_OP_DECR_WRAP);

   return (enum agx_stencil_op)vk_op;
}

static void
hk_ppp_push_stencil_face(struct agx_ppp_update *ppp,
                         struct vk_stencil_test_face_state s, bool enabled,
                         bool g15_always)
{
   if (g15_always) {
      struct agx_fragment_stencil_packed always;
      agx_pack_stencil_always_g15(&always);
      agx_ppp_push_packed(ppp, &always, FRAGMENT_STENCIL);
   } else if (enabled) {
      agx_ppp_push(ppp, FRAGMENT_STENCIL, cfg) {
         cfg.compare = translate_compare_op(s.op.compare);
         cfg.write_mask = s.write_mask;
         cfg.read_mask = s.compare_mask;

         cfg.depth_pass = translate_stencil_op(s.op.pass);
         cfg.depth_fail = translate_stencil_op(s.op.depth_fail);
         cfg.stencil_fail = translate_stencil_op(s.op.fail);
      }
   } else {
      agx_ppp_push(ppp, FRAGMENT_STENCIL, cfg) {
         cfg.compare = AGX_ZS_FUNC_ALWAYS;
         cfg.write_mask = 0xFF;
         cfg.read_mask = 0xFF;

         cfg.depth_pass = AGX_STENCIL_OP_KEEP;
         cfg.depth_fail = AGX_STENCIL_OP_KEEP;
         cfg.stencil_fail = AGX_STENCIL_OP_KEEP;
      }
   }
}

/* Any of the state vk_optimize_depth_stencil_state reads */
static bool
hk_ds_dirty(const struct vk_dynamic_graphics_state *dyn)
{
   return IS_DIRTY(DS_DEPTH_TEST_ENABLE) || IS_DIRTY(DS_DEPTH_WRITE_ENABLE) ||
          IS_DIRTY(DS_DEPTH_COMPARE_OP) || IS_DIRTY(DS_STENCIL_TEST_ENABLE) ||
          IS_DIRTY(DS_STENCIL_OP) || IS_DIRTY(DS_STENCIL_COMPARE_MASK) ||
          IS_DIRTY(DS_STENCIL_WRITE_MASK) || IS_DIRTY(DS_STENCIL_REFERENCE);
}

/* The draw's depth and stencil state without its no-op tests and writes, as
 * Metal sets it: Grim Dawn's G-buffer on macOS 27.2.1 has the stencil test off
 * on its 102 draws whose stencil is KEEP and ALWAYS. The attachments are
 * pass state, and hk_CmdBeginRendering dirties everything.
 */
static void
hk_update_ds(struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (!hk_ds_dirty(dyn))
      return;

   VkImageAspectFlags aspects = 0;
   if (render->depth_att.vk_format != VK_FORMAT_UNDEFINED)
      aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
   if (render->stencil_att.vk_format != VK_FORMAT_UNDEFINED)
      aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;

   cmd->state.gfx.ds = dyn->ds;
   vk_optimize_depth_stencil_state(&cmd->state.gfx.ds, aspects, true);
}

static bool
hk_stencil_test_enabled(struct hk_cmd_buffer *cmd)
{
   return cmd->state.gfx.ds.stencil.test_enable;
}

/* The draw's depth and stencil accesses (HK_ZS_*), at most what it does: a
 * test reads, a test with writes or an op other than KEEP writes */
static uint8_t
hk_zs_access(struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_depth_stencil_state *ds = &cmd->state.gfx.ds;
   uint8_t access = 0;

   if (render->depth_att.vk_format != VK_FORMAT_UNDEFINED) {
      if (ds->depth.test_enable || dyn->ds.depth.bounds_test.enable)
         access |= HK_ZS_READ_Z;

      if (ds->depth.test_enable && ds->depth.write_enable)
         access |= HK_ZS_WRITE_Z;
   }

   if (hk_stencil_test_enabled(cmd)) {
      access |= HK_ZS_READ_S;

      const struct vk_stencil_test_face_state *faces[] = {
         &ds->stencil.front,
         &ds->stencil.back,
      };

      for (unsigned i = 0; i < ARRAY_SIZE(faces); ++i) {
         const struct vk_stencil_test_face_state *f = faces[i];

         if (f->write_mask && (f->op.pass != VK_STENCIL_OP_KEEP ||
                               f->op.fail != VK_STENCIL_OP_KEEP ||
                               f->op.depth_fail != VK_STENCIL_OP_KEEP))
            access |= HK_ZS_WRITE_S;
      }
   }

   return access;
}

/* G15: whether to enable agx_pack_stencil_always_g15's test: in a pass
 * without a depth or stencil attachment, as Metal. With one, Metal leaves the
 * test off for a draw with neither depth writes nor stencil (Grim Dawn's
 * lights on macOS 27.2.1: 116 draws, depth Lequal or Always, writes off).
 */
static bool
hk_g15_stencil_always(struct hk_cmd_buffer *cmd)
{
   const struct hk_rendering_state *render = &cmd->state.gfx.render;

   return hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15 &&
          render->depth_att.vk_format == VK_FORMAT_UNDEFINED &&
          render->stencil_att.vk_format == VK_FORMAT_UNDEFINED;
}

/* A G15 mesh draw of lines, its viewports 1/256 px lower (hk_flush_vp_state) */
static bool
hk_vp_lines(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   return hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15 &&
          gfx->object_type == AGX_OBJECT_TYPE_LINE &&
          gfx->shaders[MESA_SHADER_MESH] != NULL;
}

/* G15 clips at 1.5 times the clip volume, then moves each vertex into these
 * bounds, in pixels, and drops a primitive that reaches past 28672 (measured).
 * The clip of a 16384 wide viewport ends at them.
 */
#define HK_RASTER_MIN (-4096.0f)
#define HK_RASTER_MAX 20480.0f

static bool
hk_raster_holds(float origin, float size, unsigned band)
{
   float centre = origin + 0.5f * size, reach = 0.75f * band * fabsf(size);

   return centre - reach >= HK_RASTER_MIN && centre + reach <= HK_RASTER_MAX;
}

/* G15's guard band for the draw's viewports (hk_shader.c, lower_guard_band): as
 * wide as HK_GUARD_BAND, or as the rasterizer's bounds leave. A vertex between
 * them and the clip would be moved, its edges and its inputs with it. By the
 * viewports alone, so that two passes cover the same pixels.
 */
static unsigned
hk_guard_band(const struct vk_dynamic_graphics_state *dyn)
{
   unsigned band = HK_GUARD_BAND;

   for (uint32_t i = 0; i < dyn->vp.viewport_count; ++i) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      while (band > 1 && !(hk_raster_holds(vp->x, vp->width, band) &&
                           hk_raster_holds(vp->y, vp->height, band)))
         band /= 2;
   }

   return band;
}

/* A draw names its scissors and depth bias in the stream's arrays by 16-bit
 * indices. Whether the next draw's may not fit: the pass then goes on in
 * another stream. */
static bool
hk_vp_indices_full(const struct hk_cs *cs)
{
   return cs->scissor.size / AGX_SCISSOR_LENGTH >
             (1 << 16) - HK_MAX_VIEWPORTS ||
          cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH >= (1 << 16);
}

static void
hk_flush_vp_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t **out)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* We always need at least 1 viewport for the hardware. With rasterizer
    * discard the app may not supply any, but we can just program garbage.
    */
   unsigned count = MAX2(dyn->vp.viewport_count, 1);

   /* G15 breaks a tie at the diamonds' corners the other way from
    * dEQP-VK's mesh lines: a vertical line from one row edge to another
    * through the pixel centres fills a row early, as Metal's do. Vulkan's
    * Bresenham rule allows that (a fragment one pixel off, one more or
    * fewer), and the vertex pipeline's line cases accept it, a row edge's
    * lines too; misc.max_lines does not. A mesh draw's line viewports go
    * 1/256 px towards the higher rows, off those corners.
    */
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   gfx->vp_lines = hk_vp_lines(cmd);

   unsigned minx[HK_MAX_VIEWPORTS] = {0}, miny[HK_MAX_VIEWPORTS] = {0};
   unsigned maxx[HK_MAX_VIEWPORTS] = {0}, maxy[HK_MAX_VIEWPORTS] = {0};

   /* We implicitly scissor to the viewport. We need to do a min/max dance to
    * handle inverted viewports. A pixel the viewport covers in part is in.
    */
   for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      minx[i] = MAX2(MIN2(vp->x, vp->x + vp->width), 0.0f);
      miny[i] = MAX2(MIN2(vp->y, vp->y + vp->height), 0.0f);
      maxx[i] = MAX2(ceilf(MAX2(vp->x, vp->x + vp->width)), 0.0f);
      maxy[i] = MAX2(ceilf(MAX2(vp->y, vp->y + vp->height)), 0.0f);
   }

   /* Additionally clamp to the framebuffer so we don't rasterize
    * off-screen pixels. TODO: Is this necessary? the GL driver does this but
    * it might be cargoculted at this point.
    */
   for (unsigned i = 0; i < count; ++i) {
      minx[i] = MIN2(minx[i], cmd->state.gfx.render.cr.width);
      maxx[i] = MIN2(maxx[i], cmd->state.gfx.render.cr.width);
      miny[i] = MIN2(miny[i], cmd->state.gfx.render.cr.height);
      maxy[i] = MIN2(maxy[i], cmd->state.gfx.render.cr.height);
   }

   /* We additionally apply any API scissors */
   for (unsigned i = 0; i < dyn->vp.scissor_count; ++i) {
      const VkRect2D *s = &dyn->vp.scissors[i];

      minx[i] = MAX2(minx[i], s->offset.x);
      miny[i] = MAX2(miny[i], s->offset.y);
      maxx[i] = MIN2(maxx[i], s->offset.x + s->extent.width);
      maxy[i] = MIN2(maxy[i], s->offset.y + s->extent.height);
   }

   /* Upload a hardware scissor for each viewport, whether there's a
    * corresponding API scissor or not.
    */
   unsigned index = cs->scissor.size / AGX_SCISSOR_LENGTH;
   struct agx_scissor_packed *scissors =
      util_dynarray_grow_bytes(&cs->scissor, count, AGX_SCISSOR_LENGTH);

   for (unsigned i = 0; i < count; ++i) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      cs->clip_width = MAX2(cs->clip_width, maxx[i]);
      cs->clip_height = MAX2(cs->clip_height, maxy[i]);

      agx_pack(scissors + i, SCISSOR, cfg) {
         cfg.min_x = minx[i];
         cfg.min_y = miny[i];
         cfg.max_x = maxx[i];
         cfg.max_y = maxy[i];

         /* These settings in conjunction with the PPP control depth clip/clamp
          * settings implement depth clip/clamping. Properly setting them
          * together is required for conformant depth clip enable.
          *
          * TODO: Reverse-engineer the finer interactions here.
          */
         if (dyn->rs.depth_clamp_enable) {
            cfg.min_z = MIN2(vp->minDepth, vp->maxDepth);
            cfg.max_z = MAX2(vp->minDepth, vp->maxDepth);
         } else {
            cfg.min_z = 0.0;
            cfg.max_z = 1.0;
         }
      }
   }

   /* Upload state */
   struct AGX_PPP_HEADER present = {
      .depth_bias_scissor = true,
      .region_clip = true,
      .viewport = true,
      .viewport_count = count,
   };

   size_t size = agx_ppp_update_size(&present);
   struct agx_ptr T = hk_pool_alloc(cmd, size, AGX_PPP_HEADER_ALIGN);
   if (!T.cpu)
      return;

   struct agx_ppp_update ppp = agx_new_ppp_update(
      agx_vdm_ptr(&hk_cmd_buffer_device(cmd)->dev, T), size, &present);

   uint32_t *vp_word = (uint32_t *)ppp.head;

   agx_ppp_push(&ppp, DEPTH_BIAS_SCISSOR, cfg) {
      cfg.scissor = index;

      /* Use the current depth bias, we allocate linearly */
      unsigned count = cs->depth_bias.size / AGX_DEPTH_BIAS_LENGTH;
      cfg.depth_bias = count ? count - 1 : 0;
   };

   /* Its indices are this stream's: a render chain rebases them */
   struct hk_vp_word w = {.map = vp_word, .value = *vp_word};
   util_dynarray_append(&cs->vp_words, w);

   for (unsigned i = 0; i < count; ++i) {
      agx_ppp_push(&ppp, REGION_CLIP, cfg) {
         cfg.enable = true;
         cfg.min_x = minx[i] / 32;
         cfg.min_y = miny[i] / 32;
         cfg.max_x = DIV_ROUND_UP(MAX2(maxx[i], 1), 32);
         cfg.max_y = DIV_ROUND_UP(MAX2(maxy[i], 1), 32);
      }
   }

   agx_ppp_push(&ppp, VIEWPORT_CONTROL, cfg)
      ;

   /* Upload viewports */
   for (unsigned i = 0; i < count; ++i) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      agx_ppp_push(&ppp, VIEWPORT, cfg) {
         cfg.translate_x = vp->x + 0.5f * vp->width;
         cfg.translate_y = vp->y + 0.5f * vp->height;
         cfg.translate_z = vp->minDepth;

         if (gfx->vp_lines)
            cfg.translate_y += 1.0f / 256;

         cfg.scale_x = vp->width * 0.5f;
         cfg.scale_y = vp->height * 0.5f;
         cfg.scale_z = vp->maxDepth - vp->minDepth;

         /* G15's guard band (hk_shader.c) */
         if (hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15) {
            cfg.scale_x *= gfx->guard_band;
            cfg.scale_y *= gfx->guard_band;
         }
      }
   }

   agx_ppp_fini(out, &ppp);
}

static enum agx_object_type
translate_object_type(enum mesa_prim topology)
{
   static_assert(MESA_PRIM_LINES < MESA_PRIM_LINE_STRIP);
   static_assert(MESA_PRIM_TRIANGLES >= MESA_PRIM_LINE_STRIP);

   if (topology == MESA_PRIM_POINTS)
      return AGX_OBJECT_TYPE_POINT_SPRITE_UV01;
   else if (topology <= MESA_PRIM_LINE_STRIP)
      return AGX_OBJECT_TYPE_LINE;
   else
      return AGX_OBJECT_TYPE_TRIANGLE;
}

static enum agx_primitive
translate_hw_primitive_topology(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return AGX_PRIMITIVE_POINTS;
   case MESA_PRIM_LINES:
      return AGX_PRIMITIVE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return AGX_PRIMITIVE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return AGX_PRIMITIVE_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return AGX_PRIMITIVE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return AGX_PRIMITIVE_TRIANGLE_FAN;
   default:
      UNREACHABLE("Invalid hardware primitive topology");
   }
}

static inline enum agx_vdm_vertex
translate_vdm_vertex(unsigned vtx)
{
   static_assert(AGX_VDM_VERTEX_0 == 0);
   static_assert(AGX_VDM_VERTEX_1 == 1);
   static_assert(AGX_VDM_VERTEX_2 == 2);

   assert(vtx <= 2);
   return vtx;
}

static inline enum agx_ppp_vertex
translate_ppp_vertex(unsigned vtx)
{
   static_assert(AGX_PPP_VERTEX_0 == 0 + 1);
   static_assert(AGX_PPP_VERTEX_1 == 1 + 1);
   static_assert(AGX_PPP_VERTEX_2 == 2 + 1);

   assert(vtx <= 2);
   return vtx + 1;
}

static void
hk_flush_index(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_api_shader *gs = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
   uint32_t index = cmd->vk.dynamic_graphics_state.ia.primitive_restart_index;

   if (gs) {
      enum poly_gs_shape shape =
         gs->variants[HK_GS_VARIANT_COUNT].info.gs.shape;
      index = BITFIELD_MASK(8 * poly_gs_index_size(shape));
   }

   /* VDM State updates are relatively expensive, so only emit them when the
    * restart index changes. This is simpler than accurate dirty tracking.
    */
   if (cs->restart_index != index) {
      uint8_t *out = cs->current;
      agx_push(out, VDM_STATE, cfg) {
         cfg.restart_index_present = true;
      }

      agx_push(out, VDM_STATE_RESTART_INDEX, cfg) {
         cfg.value = index;
      }

      cs->current = out;
      cs->restart_index = index;
   }
}

/*
 * Return the given sample positions, packed into a 32-bit word with fixed
 * point nibbles for each x/y component of the (at most 4) samples. This is
 * suitable for programming the PPP_MULTISAMPLECTL control register.
 */
static uint32_t
hk_pack_ppp_multisamplectrl(const struct vk_sample_locations_state *sl)
{
   uint32_t ctrl = 0;

   for (int32_t i = sl->per_pixel - 1; i >= 0; i--) {
      VkSampleLocationEXT loc = sl->locations[i];

      uint32_t x = CLAMP(loc.x, 0.0f, 0.9375f) * 16.0;
      uint32_t y = CLAMP(loc.y, 0.0f, 0.9375f) * 16.0;

      assert(x <= 15);
      assert(y <= 15);

      /* Push bytes in reverse order so we can use constant shifts. */
      ctrl = (ctrl << 8) | (y << 4) | x;
   }

   return ctrl;
}

/*
 * Return the standard sample positions, prepacked as above for efficiency.
 */
uint32_t
hk_default_sample_positions(unsigned nr_samples)
{
   switch (nr_samples) {
   case 0:
   case 1:
      return 0x88;
   case 2:
      return 0x44cc;
   case 4:
      return 0xeaa26e26;
   default:
      UNREACHABLE("Invalid sample count");
   }
}

static void
hk_flush_ppp_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t **out)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *fs = hk_main_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT]);

   bool g15 = hk_cmd_buffer_device(cmd)->dev.params.gpu_generation >= 15;

   bool hw_vs_dirty = IS_SHADER_DIRTY(VERTEX) || IS_SHADER_DIRTY(TESS_EVAL) ||
                      IS_SHADER_DIRTY(GEOMETRY) || IS_SHADER_DIRTY(MESH);
   bool fs_dirty = IS_SHADER_DIRTY(FRAGMENT);

   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   bool linked_fs_dirty = IS_LINKED_DIRTY(FRAGMENT);

   bool varyings_dirty = gfx->dirty & HK_DIRTY_VARYINGS;
   uint32_t tib_written = g15 && fs && linked_fs ? linked_fs->b.tib_written : 0;

   /* gfx->ds mixes the depth and stencil state, so any of it dirties every
    * word built from it
    */
   bool ds_dirty = hk_ds_dirty(dyn);

   bool face_dirty = ds_dirty || IS_DIRTY(RS_LINE_WIDTH) ||
                     IS_DIRTY(RS_POLYGON_MODE) || fs_dirty;

   bool stencil_face_dirty = ds_dirty || (g15 && face_dirty);

   struct AGX_PPP_HEADER dirty = {
      .fragment_control =
         ds_dirty || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) ||
         IS_DIRTY(RS_DEPTH_BIAS_ENABLE) || gfx->dirty & HK_DIRTY_OCCLUSION,

      .fragment_control_2 =
         IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) || linked_fs_dirty,

      .fragment_front_face = face_dirty,
      .fragment_front_face_2 = fs_dirty || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY),
      .fragment_front_stencil = stencil_face_dirty,
      .fragment_back_face = face_dirty,
      .fragment_back_face_2 = fs_dirty || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY),
      .fragment_back_stencil = stencil_face_dirty,
      .output_select = hw_vs_dirty || linked_fs_dirty || varyings_dirty,
      .varying_counts_32 = varyings_dirty,
      .varying_counts_16 = varyings_dirty,
      .cull = IS_DIRTY(RS_CULL_MODE) ||
              IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) ||
              IS_DIRTY(RS_FRONT_FACE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
              IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_LINE_MODE) ||
              IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) ||
              (gfx->dirty & HK_DIRTY_PROVOKING) || IS_SHADER_DIRTY(TESS_CTRL) ||
              IS_SHADER_DIRTY(TESS_EVAL) || IS_DIRTY(TS_DOMAIN_ORIGIN),
      .cull_2 = varyings_dirty,

      .fragment_shader = fs_dirty || linked_fs_dirty || varyings_dirty ||
                         gfx->descriptors.root_dirty,

      .occlusion_query = gfx->dirty & HK_DIRTY_OCCLUSION,
      .occlusion_query_2 = g15 && tib_written != gfx->tib_written,
      .output_size = hw_vs_dirty,
      .viewport_count = 1, /* irrelevant */
   };

   dirty.fragment_shader &= !linked_fs->b.no_op;

   /* Calculate the update size. If it equals the header, there is nothing to
    * update so early-exit.
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool fc, fc2;
   size_t size = agx_ppp_update_size_gen(&dirty, dev->dev.params.gpu_generation,
                                         &fc, &fc2);

   /* G15's element at bit 19: the dwords of a primitive's data (mesh.md) */
   bool mesh_hw = gfx->shaders[MESA_SHADER_MESH] && gfx->mesh_hw;
   uint32_t prim_dwords = mesh_hw ? hk_mesh_hw_info(gfx)->prim_dwords : 0;
   if (g15 && varyings_dirty && prim_dwords != gfx->ppp_prim_dwords) {
      gfx->ppp_prim_dwords = prim_dwords;
      dirty.varying_counts_16 = true;
      size += sizeof(prim_dwords);
   }

   if (size == AGX_PPP_HEADER_LENGTH)
      return;

   /* Otherwise, allocate enough space for the update and push it. */
   assert(size > AGX_PPP_HEADER_LENGTH);

   struct agx_ptr T = hk_pool_alloc(cmd, size, AGX_PPP_HEADER_ALIGN);
   if (!T.cpu)
      return;

   struct agx_ppp_update ppp =
      agx_new_ppp_update(agx_vdm_ptr(&dev->dev, T), size, &dirty);

   if (fc) {
      agx_ppp_push(&ppp, FRAGMENT_CONTROL, cfg) {
         cfg.visibility_mode = gfx->occlusion.mode;
         cfg.stencil_test_enable = hk_stencil_test_enabled(cmd);

         /* TODO: Consider optimizing this? */
         cfg.two_sided_stencil = cfg.stencil_test_enable;
         cfg.stencil_test_enable |= hk_g15_stencil_always(cmd);

         cfg.depth_bias_enable = dyn->rs.depth_bias.enable &&
                                 gfx->object_type == AGX_OBJECT_TYPE_TRIANGLE;

         /* Always enable scissoring so we may scissor to the viewport (TODO:
          * optimize this out if the viewport is the default and the app does
          * not use the scissor test)
          */
         cfg.scissor_enable = true;

         /* This avoids broken derivatives along primitive edges */
         cfg.disable_tri_merging = gfx->object_type != AGX_OBJECT_TYPE_TRIANGLE;
      }
   }

   /* Annoying, rasterizer_discard seems to be ignored (sometimes?) in the
    * main fragment control word and has to be combined into the secondary
    * word for reliable behaviour.
    */
#define PUSH_FRAGMENT_CONTROL_2()                                              \
   agx_ppp_push_merged(&ppp, FRAGMENT_CONTROL, cfg,                            \
                       linked_fs->b.fragment_control) {                        \
      cfg.tag_write_disable = hk_rast_discard(cmd);                            \
   }

   if (fc2)
      PUSH_FRAGMENT_CONTROL_2();

   struct agx_fragment_face_packed fragment_face = {};
   struct agx_fragment_face_2_packed fragment_face_2 = {};

   if (dirty.fragment_front_face) {
      bool z_test = gfx->ds.depth.test_enable;

      agx_pack(&fragment_face, FRAGMENT_FACE, cfg) {
         cfg.line_width = agx_pack_line_width(dyn->rs.line.width);
         cfg.polygon_mode = translate_polygon_mode(dyn->rs.polygon_mode);
         cfg.disable_depth_write = !(z_test && gfx->ds.depth.write_enable);

         if (z_test && !gfx->descriptors.root.draw.force_never_in_shader)
            cfg.depth_function = translate_compare_op(gfx->ds.depth.compare_op);
         else
            cfg.depth_function = AGX_ZS_FUNC_ALWAYS;
      };

      agx_ppp_push_merged(&ppp, FRAGMENT_FACE, cfg, fragment_face) {
         cfg.stencil_reference = dyn->ds.stencil.front.reference;
      }
   }

#undef PUSH_FRAGMENT_CONTROL_2

   if (dirty.fragment_front_face_2) {
      agx_pack(&fragment_face_2, FRAGMENT_FACE_2, cfg) {
         cfg.object_type = gfx->object_type;
      }

      agx_merge(fragment_face_2, fs->frag_face, FRAGMENT_FACE_2);
      agx_ppp_push_packed(&ppp, &fragment_face_2, FRAGMENT_FACE_2);
   }

   if (dirty.fragment_front_stencil) {
      hk_ppp_push_stencil_face(&ppp, gfx->ds.stencil.front,
                               hk_stencil_test_enabled(cmd),
                               hk_g15_stencil_always(cmd));
   }

   if (dirty.fragment_back_face) {
      assert(dirty.fragment_front_face);

      agx_ppp_push_merged(&ppp, FRAGMENT_FACE, cfg, fragment_face) {
         cfg.stencil_reference = dyn->ds.stencil.back.reference;
      }
   }

   if (dirty.fragment_back_face_2) {
      assert(dirty.fragment_front_face_2);

      agx_ppp_push_packed(&ppp, &fragment_face_2, FRAGMENT_FACE_2);
   }

   if (dirty.fragment_back_stencil) {
      hk_ppp_push_stencil_face(&ppp, gfx->ds.stencil.back,
                               hk_stencil_test_enabled(cmd),
                               hk_g15_stencil_always(cmd));
   }

   if (dirty.output_select) {
      struct agx_output_select_packed osel = hw_vs->info.uvs.osel;

      agx_ppp_push_merged_blobs(&ppp, AGX_OUTPUT_SELECT_LENGTH, &osel,
                                &linked_fs->b.osel);
   }

   assert(g15 || dirty.varying_counts_32 == dirty.varying_counts_16);

   /* G15: the 16-bit counts are the second word of the counts 32 element */
   if (dirty.varying_counts_32) {
      agx_ppp_push_packed(&ppp, &gfx->linked_varyings.counts_32,
                          VARYING_COUNTS);

      agx_ppp_push_packed(&ppp, &gfx->linked_varyings.counts_16,
                          VARYING_COUNTS);
   }

   if (g15 && dirty.varying_counts_16) {
      memcpy(ppp.head, &prim_dwords, sizeof(prim_dwords));
      ppp.head += sizeof(prim_dwords);
   }

   if (dirty.cull) {
      agx_ppp_push(&ppp, CULL, cfg) {
         cfg.cull_front = dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT;
         cfg.cull_back = dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT;
         cfg.front_face_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;

         if (gfx->shaders[MESA_SHADER_TESS_CTRL] &&
             !gfx->shaders[MESA_SHADER_GEOMETRY]) {
            cfg.front_face_ccw ^= gfx->tess.info.ccw;
            cfg.front_face_ccw ^= dyn->ts.domain_origin ==
                                  VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
         }

         cfg.flat_shading_vertex = translate_ppp_vertex(gfx->provoking);
         cfg.rasterizer_discard = hk_rast_discard(cmd);

         /* We do not support unrestricted depth, so clamping is inverted from
          * clipping. This implementation seems to pass CTS without unrestricted
          * depth support.
          *
          * TODO: Make sure this is right with gl_FragDepth.
          */
         cfg.depth_clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
         cfg.depth_clamp = !cfg.depth_clip;

         cfg.primitive_msaa =
            gfx->object_type == AGX_OBJECT_TYPE_LINE &&
            dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
      }
   }

   if (dirty.cull_2) {
      agx_ppp_push(&ppp, CULL_2, cfg) {
         cfg.needs_primitive_id = gfx->generate_primitive_id;
         cfg.per_primitive_data = prim_dwords != 0;
         cfg.clamp_w = true;
      }
   }

   if (dirty.fragment_shader) {
      struct hk_shader *main_fs = linked_fs->main ? linked_fs->main : fs;

      /* TODO: Do less often? */
      hk_reserve_scratch(cmd, cs, main_fs);

      uint32_t pipeline = hk_upload_usc_words(cmd, main_fs, linked_fs);
      bool zs_out = g15 && linked_fs->b.writes_zs;

      if (g15) {
         agx_ppp_fragment_shader_g15(&ppp, dev->dev.shader_base, gfx->varyings,
                                     linked_fs->b.cf.nr_bindings, pipeline,
                                     zs_out);
      } else {
         agx_ppp_push_packed(&ppp, &linked_fs->fs_counts,
                             FRAGMENT_SHADER_WORD_0);

         agx_ppp_push(&ppp, FRAGMENT_SHADER_WORD_1, cfg) {
            cfg.pipeline = pipeline;
         }

         agx_ppp_push(&ppp, FRAGMENT_SHADER_WORD_2, cfg) {
            cfg.cf_bindings = gfx->varyings;
         }
      }

      agx_ppp_push(&ppp, FRAGMENT_SHADER_WORD_3, cfg) {
         cfg.unknown = zs_out;
      }
   }

   if (dirty.occlusion_query) {
      agx_ppp_push(&ppp, FRAGMENT_OCCLUSION_QUERY, cfg) {
         cfg.index = gfx->occlusion.index;
      }
   }

   if (dirty.occlusion_query_2) {
      agx_ppp_push(&ppp, FRAGMENT_OCCLUSION_QUERY_2, cfg) {
         cfg.unknown = tib_written;
      }

      gfx->tib_written = tib_written;
   }

   if (dirty.output_size) {
      agx_ppp_push(&ppp, OUTPUT_SIZE, cfg) {
         cfg.count = hw_vs->info.uvs.size;
      }
   }

   agx_ppp_fini(out, &ppp);
}

/*
 * Based somewhat on the calculation in the PowerVR driver, and mostly trial &
 * error to pass CTS. This is a mess.
 */
static float
hk_depth_bias_factor(VkFormat format, bool exact, bool force_unorm)
{
   if (format == VK_FORMAT_D16_UNORM) {
      return exact ? (1 << 16) : (1 << 15);
   } else if (force_unorm) {
      return exact ? (1ull << 24) : (1ull << 23);
   } else {
      return 1.0;
   }
}

static bool
uses_blend_constant(const struct vk_color_blend_state *cb)
{
   static_assert(VK_BLEND_FACTOR_CONSTANT_COLOR + 1 ==
                 VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR);

   static_assert(VK_BLEND_FACTOR_CONSTANT_COLOR + 2 ==
                 VK_BLEND_FACTOR_CONSTANT_ALPHA);

   static_assert(VK_BLEND_FACTOR_CONSTANT_COLOR + 3 ==
                 VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA);

   for (unsigned i = 0; i < cb->attachment_count; ++i) {
      unsigned factors[] = {
         cb->attachments[i].src_color_blend_factor,
         cb->attachments[i].src_alpha_blend_factor,
         cb->attachments[i].dst_color_blend_factor,
         cb->attachments[i].dst_alpha_blend_factor,
      };

      for (unsigned j = 0; j < ARRAY_SIZE(factors); ++j) {
         if (factors[j] >= VK_BLEND_FACTOR_CONSTANT_COLOR &&
             factors[j] <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA)
            return true;
      }
   }

   return false;
}

/* A 64-bit input is loaded as two dwords a component (hk_lower_nir), so its
 * formats are read as those. One of three or four components takes a second
 * location, which no attribute describes. False without an attribute.
 */
bool
hk_vertex_location(const struct vk_vertex_input_state *vi, unsigned loc,
                   struct hk_vertex_location *out)
{
   bool second = !(vi->attributes_valid & BITFIELD_BIT(loc));
   if (second && (!loc || !(vi->attributes_valid & BITFIELD_BIT(loc - 1))))
      return false;

   const struct vk_vertex_attribute_state *attr = &vi->attributes[loc - second];
   enum pipe_format format = hk_format_to_pipe_format(attr->format);
   unsigned words = hk_vertex_format_64bit_words(format);
   unsigned skip_B = second ? 16 : 0;

   if (second && words <= 4)
      return false;

   if (words) {
      words = second ? words - 4 : MIN2(words, 4);
      format = words == 2 ? PIPE_FORMAT_R32G32_UINT
                          : PIPE_FORMAT_R32G32B32A32_UINT;
   }

   *out = (struct hk_vertex_location){
      .binding = attr->binding,
      .offset_B = attr->offset + skip_B,
      .size_B = vk_format_get_blocksize(attr->format) - skip_B,
      .format = format,
   };
   return true;
}

/* A key for each location in attribs_read, in the slot the shader reads it
 * from: nir_recompute_io_bases compacts the read locations, so the Nth read
 * location is slot N (with ~0, each location its own). Locations run to the
 * vertex input state's 32, past maxVertexInputAttributes' 16: vkd3d-proton
 * gives a Direct3D 12 input register (32 of them) its number as the location.
 * A read location the vertex input does not describe gets an empty key
 * (PIPE_FORMAT_NONE): agx_nir_lower_vbo reads it as VK_KHR_maintenance9's
 * defaultVertexAttributeValue, zeros, without a load.
 */
void
agx_fill_velem_keys(const struct vk_vertex_input_state *vi,
                    uint64_t attribs_read, struct agx_velem_key *keys,
                    unsigned nr_keys)
{
   unsigned slot = 0;
   u_foreach_bit64(
      a, attribs_read & BITFIELD64_MASK(MESA_VK_MAX_VERTEX_ATTRIBUTES)) {
      if (slot >= nr_keys)
         break;

      struct hk_vertex_location attr;
      if (!hk_vertex_location(vi, a, &attr)) {
         keys[slot++] = (struct agx_velem_key){.format = PIPE_FORMAT_NONE};
         continue;
      }

      assert(vi->bindings_valid & BITFIELD_BIT(attr.binding));
      struct vk_vertex_binding_state binding = vi->bindings[attr.binding];

      keys[slot++] = (struct agx_velem_key){
         .format = attr.format,
         .stride = binding.stride,
         .divisor = binding.divisor,
         .instanced = binding.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
      };
   }
}

static void
hk_update_vb_slots(struct hk_graphics_state *gfx,
                   const struct vk_vertex_input_state *vi, uint32_t attribs_read)
{
   const unsigned nr = gfx->vi32 ? AGX_MAX_ATTRIBS : HK_ROOT_ATTRIBS;
   static_assert(ARRAY_SIZE(gfx->vb_slots) >= AGX_MAX_ATTRIBS, "every slot");

   unsigned slot = 0;
   u_foreach_bit(a, attribs_read) {
      /* Past the shader's last read slot */
      if (slot >= nr)
         break;

      struct hk_vertex_location attr;
      if (hk_vertex_location(vi, a, &attr)) {
         unsigned interchange_B =
            util_format_get_blocksize(agx_vbo_internal_format(attr.format));

         assert(util_is_power_of_two_nonzero(interchange_B));
         gfx->vb_slots[slot].binding = attr.binding;
         gfx->vb_slots[slot].elsize_B = attr.size_B;
         gfx->vb_slots[slot].shift = util_logbase2(interchange_B);
         gfx->vb_slots[slot].offset_B = attr.offset_B;
      } else {
         gfx->vb_slots[slot].elsize_B = 0;
      }

      ++slot;
   }

   gfx->nr_vb_slots = slot;
}

/* The vertex state block: the hardware vertex program's words, its entry
 * program at pipeline (a USC address), its outputs and the provoking vertex,
 * padded to 8 bytes. HK_G15_MDI's records take a copy (hk_g15_mdi). */
static uint8_t *
hk_push_vs_state(struct hk_cmd_buffer *cmd, uint8_t *out,
                 struct hk_shader *hw_vs, uint32_t pipeline)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   agx_push(out, VDM_STATE, cfg) {
      cfg.vertex_shader_word_0_present = true;
      cfg.vertex_shader_word_1_present = true;
      cfg.vertex_outputs_present = true;
      cfg.vertex_unknown_present = true;
   }

   /* G15's word 0 is not G13's counts word: bit 31 the program amplifies,
    * bits 19:8 its thread-invariant stack (for calls), the rest 0, so 0 for
    * every vertex program here, as Metal's (VertexProgramVariant::finalize,
    * AGXMetalG15X_M1_272 0x24bf57f84). G13's counts word holds its uniform,
    * texture, sampler, preamble register and CF counts in bits 22:1.
    */
   if (dev->dev.params.gpu_generation >= 15) {
      agx_push(out, VDM_STATE_VERTEX_SHADER_WORD_0, cfg)
         ;
   } else {
      agx_push_packed(out, hw_vs->counts, VDM_STATE_VERTEX_SHADER_WORD_0);
   }

   out = agx_push_vertex_shader_word_1(out, dev->dev.params.gpu_generation,
                                       dev->dev.shader_base, pipeline);
   agx_push_packed(out, hw_vs->info.uvs.vdm, VDM_STATE_VERTEX_OUTPUTS);

   agx_push(out, VDM_STATE_VERTEX_UNKNOWN, cfg) {
      cfg.flat_shading_control = translate_vdm_vertex(gfx->provoking);
      cfg.unknown_4 = cfg.unknown_5 = hk_rast_discard(cmd);
      cfg.generate_primitive_id = gfx->generate_primitive_id;
   }

   /* Pad up to a multiple of 8 bytes */
   memset(out, 0, 4);
   out += 4;
   return out;
}

/* HK_G15_STUB (experimental): whether this draw's per-draw vertex uniforms
 * go into a stub (agx_esl_stub). A direct draw of a plain hardware vertex
 * program that reads them: no geometry, tessellation or mesh stage, no
 * software indexing, transform feedback, adjacency or generated commands. The
 * words' reach is checked on the vertex program's USC words
 * (hk_upload_g15_stub), the draw falling back there. */
static bool
hk_g15_stub_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                 const struct agx_draw *draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_g15_stub *st = &gfx->g15_stub;
   st->active = false;

   if (!hk_g15_stub_mode())
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_VERTEX];

   bool base_param = linked->b.uses_base_param;
   bool uses_draw_id = hw_vs->b.info.uses_draw_id;

   if (dev->dev.params.gpu_generation < 15 || agx_is_indirect(draw->b) || !vs ||
       hw_vs != &vs->variants[HK_VS_VARIANT_HW] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_MESH] ||
       linked->sw_indexing || gfx->xfb_enabled || gfx->dgc.vdm ||
       mesa_prim_has_adjacency(
          vk_topology_to_mesa(dyn->ia.primitive_topology)) ||
       !(base_param || uses_draw_id))
      return false;

   unsigned n = 0;
   if (base_param) {
      st->values[n++] = draw->indexed ? draw->index_bias : draw->start;
      st->values[n++] = draw->start_instance;
   }

   if (uses_draw_id)
      st->values[n++] = draw_id;

   st->active = true;
   st->base_param = base_param;
   st->draw_id = uses_draw_id;
   return true;
}

/* The words a stub cannot provide are uploaded, as without one */
static void
hk_g15_stub_fallback(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_g15_stub *st = &gfx->g15_stub;
   unsigned n = 0;

   assert(st->active);
   st->active = false;

   if (st->base_param) {
      gfx->draw_params = hk_pool_upload(cmd, st->values, 8, 4);
      n += 2;
   }

   if (st->draw_id)
      gfx->draw_id_ptr = hk_pool_upload(cmd, &st->values[n], 4, 4);
}

/* Metal's barrier before an encoder's first mesh draw (mesh.md: whether the
 * hardware needs it is not known) */
#define HK_MESH_HW_BARRIER 0x21000100

/* The mesh state update (mesh.md), 14 words */
#define HK_MESH_HW_STATE 0x40000D2C

/*
 * G15: a mesh draw's state in the mesh hardware (hk_nir_lower_mesh_hw.c), as
 * Metal's (encodeAndEmitMeshRenderState, AGXMetalG15X_M1_272 0x24c426024,
 * mesh.md): every draw, in place of a vertex shader's VDM state and ahead of
 * the PPP updates, which are a vertex shader's draw's with the mesh program
 * as the hardware vertex shader. The dispatch follows (hk_draw_mesh_hw).
 */
static uint8_t *
hk_emit_mesh_hw_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint8_t *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];
   struct hk_shader *ms = &mesh->variants[HK_MESH_VARIANT_HW];
   struct hk_shader *os = &mesh->variants[HK_MESH_VARIANT_HW_OBJECT];
   const struct hk_mesh_hw_info *mi = &ms->info.mesh_hw;

   hk_reserve_scratch(cmd, cs, ms);
   hk_reserve_scratch(cmd, cs, os);

   uint64_t mesh_va =
      dev->dev.shader_base + hk_upload_usc_words(cmd, ms, ms->only_linked);
   uint64_t object_va =
      dev->dev.shader_base + hk_upload_usc_words(cmd, os, os->only_linked);

   unsigned slots = ms->info.uvs.size;
   unsigned max_prims = mi->max_primitives;
   assert(max_prims * mi->prim_dwords <= HK_MESH_HW_MAX_PRIMDATA_DWORDS);

   uint32_t w[14] = {
      HK_MESH_HW_STATE,

      /* The per-vertex slots (the PPP's output size), then the slots + 1, as
       * in each capture (Metal: plus the per-primitive slots and one more
       * with a flag of the compiler's reply, not decoded) */
      slots | ((slots + 1) << 8),

      /* Metal: 0x10, 0x30 with its context's byte +0x7FB0 clear. Here bit 5
       * is taken for rasterizer discard and bits 1:0 for the provoking
       * vertex, as in the vertex shader's VDM_STATE_VERTEX_UNKNOWN (guesses:
       * Metal's captures have neither) */
      0x10 | (hk_rast_discard(cmd) ? 0x20 : 0) |
         translate_vdm_vertex(gfx->provoking) |
         /* With per-primitive data, as Metal's: the primitive's ID is read,
          * and the data is there */
         (mi->prim_dwords ? (gfx->generate_primitive_id << 6) | (1 << 7) : 0),

      /* The view count - 1 (inferred; multiview draws as compute) */
      0,

      /* Per-thread scratch (inferred; G15 runs no spilling program yet) */
      0,

      /* Words 5-8: the object and mesh entry programs (below) */
      0, 0, 0, 0,

      /* The payload in KiB: none without a task shader */
      0,

      (max_prims - 1) | (((max_prims - 1) >> 4) << 16),

      mi->workgroup_size[0] | (mi->workgroup_size[1] << 11) |
         (mi->workgroup_size[2] << 22),

      /* A threadgroup's per-primitive data in dwords */
      max_prims * mi->prim_dwords,

      /* The vertex output in 16 B units, + 1 */
      DIV_ROUND_UP(mi->max_vertices * slots * 4, 16) + 1,
   };

   agx_pack(&w[5], VDM_STATE_VERTEX_SHADER_WORD_1_G15, cfg) {
      cfg.pipeline_hi = agx_g15_pipeline_hi(object_va);
      cfg.pipeline_lo = agx_g15_pipeline_lo(object_va);
   }

   agx_pack(&w[7], VDM_STATE_VERTEX_SHADER_WORD_1_G15, cfg) {
      cfg.pipeline_hi = agx_g15_pipeline_hi(mesh_va);
      cfg.pipeline_lo = agx_g15_pipeline_lo(mesh_va);
   }

   if (!cs->mesh_hw_barrier) {
      uint32_t barrier = HK_MESH_HW_BARRIER;
      memcpy(out, &barrier, 4);
      out += 4;
      cs->mesh_hw_barrier = true;
   }

   memcpy(out, w, sizeof(w));
   return out + sizeof(w);
}

/* Whether the keys of the programs a draw links (hk_fast_link_key_vs, _fs) may
 * differ from the last draw's: most draws change none of what they hold, and
 * keep the programs linked. With asserts the keys are made for every draw and
 * must give those programs. */
#ifdef NDEBUG
#define HK_CHECK_KEYS false
#else
#define HK_CHECK_KEYS true
#endif

static bool
hk_vs_key_dirty(const struct hk_graphics_state *gfx,
                const struct vk_dynamic_graphics_state *dyn, bool vgt_dirty)
{
   return vgt_dirty || gfx->key.vs_per_draw ||
          gfx->key.vs_dynamic_strides != gfx->dgc.dynamic_strides ||
          IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
          IS_DIRTY(VI_BINDING_STRIDES) || IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) ||
          IS_DIRTY(RS_PROVOKING_VERTEX);
}

static bool
hk_fs_key_dirty(const struct hk_graphics_state *gfx,
                const struct vk_dynamic_graphics_state *dyn, bool vgt_dirty,
                bool fs_dirty, bool statistics)
{
   if (gfx->key.fs_depth_bounds != gfx->depth_bounds)
      return true;

   /* The render targets' formats set the bits of the blend state
    * (hk_cmd_buffer_dirty_render_pass) */
   return vgt_dirty || fs_dirty || gfx->key.fs_statistics != statistics ||
          gfx->key.fs_conservative != gfx->conservative ||
          gfx->key.fs_depth_never !=
             (bool)gfx->descriptors.root.draw.force_never_in_shader ||
          IS_DIRTY(MS_RASTERIZATION_SAMPLES) || IS_DIRTY(MS_SAMPLE_MASK) ||
          IS_DIRTY(MS_ALPHA_TO_COVERAGE_ENABLE) ||
          IS_DIRTY(MS_ALPHA_TO_ONE_ENABLE) || IS_DIRTY(CB_LOGIC_OP) ||
          IS_DIRTY(CB_LOGIC_OP_ENABLE) || IS_DIRTY(CB_WRITE_MASKS) ||
          IS_DIRTY(CB_COLOR_WRITE_ENABLES) || IS_DIRTY(CB_ATTACHMENT_COUNT) ||
          IS_DIRTY(CB_BLEND_ENABLES) || IS_DIRTY(CB_BLEND_EQUATIONS) ||
          IS_DIRTY(CB_BLEND_ADVANCED) || IS_DIRTY(COLOR_ATTACHMENT_MAP);
}

static void
hk_flush_dynamic_state(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       uint32_t draw_id, const struct agx_draw *draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct hk_graphics_state *gfx = &cmd->state.gfx;

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_shader *sw_vs = hk_bound_sw_vs(gfx);

   /* Each mesh draw has its own parameters */
   if (!vk_dynamic_graphics_state_any_dirty(dyn) && !gfx->dirty &&
       !gfx->descriptors.root_dirty && !gfx->shaders_dirty &&
       !gfx->shaders[MESA_SHADER_MESH] && !sw_vs->b.info.uses_draw_id &&
       !sw_vs->b.info.uses_base_param &&
       !(gfx->linked[MESA_SHADER_VERTEX] &&
         gfx->linked[MESA_SHADER_VERTEX]->b.uses_base_param))
      return;

   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   assert(cs->current + 0x1000 < cs->end && "already ensured space");
   uint8_t *out = cs->current;

   struct hk_shader *fs = hk_main_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT]);

   bool gt_dirty = IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL) ||
                   IS_SHADER_DIRTY(GEOMETRY) || IS_SHADER_DIRTY(MESH);
   bool mesh = gfx->shaders[MESA_SHADER_MESH];
   bool vgt_dirty = IS_SHADER_DIRTY(VERTEX) || gt_dirty;
   bool fs_dirty = IS_SHADER_DIRTY(FRAGMENT);

   if (IS_DIRTY(CB_BLEND_CONSTANTS)) {
      static_assert(sizeof(desc->root.draw.blend_constant) ==
                       sizeof(dyn->cb.blend_constants),
                    "common size");

      memcpy(desc->root.draw.blend_constant, dyn->cb.blend_constants,
             sizeof(dyn->cb.blend_constants));
      desc->root_dirty = true;
   }

   if (IS_DIRTY(CB_BLEND_EQUATIONS) || IS_DIRTY(CB_BLEND_ENABLES)) {
      gfx->uses_blend_constant = uses_blend_constant(&dyn->cb);
   }

   if (IS_DIRTY(VP_VIEWPORTS) || IS_DIRTY(VP_VIEWPORT_COUNT) ||
       !gfx->guard_band) {
      unsigned band = hk_guard_band(dyn);

      if (band != gfx->guard_band) {
         gfx->guard_band = band;
         desc->root.draw.inv_guard_band = _mesa_float_to_half(1.0f / band);
         desc->root_dirty = true;
      }
   }

   if (IS_DIRTY(DS_DEPTH_BOUNDS_TEST_BOUNDS)) {
      desc->root.depth_bounds[0] = dyn->ds.depth.bounds_test.min;
      desc->root.depth_bounds[1] = dyn->ds.depth.bounds_test.max;
      desc->root_dirty = true;
   }

   if (IS_DIRTY(MS_SAMPLE_MASK) || IS_DIRTY(MS_RASTERIZATION_SAMPLES)) {
      /* The fragment shader's input coverage has no bits past the samples */
      desc->root.draw.api_sample_mask =
         dyn->ms.sample_mask &
         BITFIELD_MASK(MAX2(dyn->ms.rasterization_samples, 1));
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_RASTERIZATION_STREAM)) {
      desc->root.draw.rasterization_stream = dyn->rs.rasterization_stream;
      desc->root_dirty = true;

      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   }

   if (fs_dirty || IS_DIRTY(DS_DEPTH_TEST_ENABLE) ||
       IS_DIRTY(DS_DEPTH_COMPARE_OP)) {

      const struct hk_rendering_state *render = &cmd->state.gfx.render;
      bool has_z = render->depth_att.vk_format != VK_FORMAT_UNDEFINED;
      bool z_test = has_z && dyn->ds.depth.test_enable;

      desc->root.draw.force_never_in_shader =
         z_test && dyn->ds.depth.compare_op == VK_COMPARE_OP_NEVER && fs &&
         fs->info.fs.writes_memory && !fs->b.info.early_fragment_tests;

      desc->root_dirty = true;
   }

   /* The main shader must not run tests if the epilog will. */
   bool nontrivial_force_early =
      fs && (fs->b.info.early_fragment_tests &&
             (fs->b.info.writes_sample_mask || fs->info.fs.writes_memory));

   /* The fragment shading comes before the depth bounds test, and its side
    * effects happen for the samples that fail
    */
   bool late_bounds = (gfx->depth_bounds & HK_DBT_TEST) && fs &&
                      fs->info.fs.writes_memory &&
                      !fs->b.info.early_fragment_tests;

   /* Alpha to coverage runs in the epilog unless the main runs it */
   bool epilog_a2c = dyn->ms.alpha_to_coverage_enable && fs &&
                     !fs->info.fs.alpha_to_coverage &&
                     agx_fs_epilog_covers_alpha(&fs->info.fs.epilog_key);

   /* Early tests come before that coverage. The epilog then kills nothing, it
    * leaves the samples out of its colours' stores: the hardware tests before
    * the program, or the prolog or the main shader does if it kills some.
    */
   bool early_before_a2c = epilog_a2c && fs->b.info.early_fragment_tests;

   bool epilog_discards = (epilog_a2c && !early_before_a2c) || late_bounds ||
                          desc->root.draw.force_never_in_shader ||
                          (fs && (fs->info.fs.epilog_key.write_z ||
                                  fs->info.fs.epilog_key.write_s));
   epilog_discards &= !nontrivial_force_early;

   /* The epilog never tests again after them */
   assert(!early_before_a2c || !epilog_discards);

   if (fs_dirty || IS_DIRTY(MS_ALPHA_TO_COVERAGE_ENABLE) ||
       IS_DIRTY(DS_DEPTH_TEST_ENABLE) || IS_DIRTY(DS_DEPTH_COMPARE_OP) ||
       gfx->key.fs_depth_bounds != gfx->depth_bounds) {
      desc->root.draw.no_epilog_discard = !epilog_discards ? ~0 : 0;
      desc->root_dirty = true;
   }

   if (mesh) {
      /* The rasterization shader reads no vertex input: no prolog */
      if (gfx->linked[MESA_SHADER_VERTEX] != hw_vs->only_linked) {
         gfx->linked[MESA_SHADER_VERTEX] = hw_vs->only_linked;
         gfx->linked_dirty |= BITFIELD_BIT(MESA_SHADER_VERTEX);
      }
   } else if (hk_vs_key_dirty(gfx, dyn, vgt_dirty) || HK_CHECK_KEYS) {
      struct hk_fast_link_key_vs key = {
         .prolog.hw = (sw_vs == hw_vs),

         /* FIXME: handle pipeline robustness "properly" */
         .prolog.robustness.level =
            (dev->vk.enabled_features.robustBufferAccess2 ||
             dev->vk.enabled_features.pipelineRobustness)
               ? AGX_ROBUSTNESS_D3D
            : dev->vk.enabled_features.robustBufferAccess
               ? AGX_ROBUSTNESS_GL
               : AGX_ROBUSTNESS_DISABLED,

         .prolog.robustness.soft_fault = agx_has_soft_fault(&dev->dev),
         .prolog.static_vi = !sw_vs->info.vs.use_prolog,
         .prolog.dynamic_strides_B =
            gfx->dgc.dynamic_strides
               ? hk_root_attrib_strides_B(hk_vi32(hk_vs_attrib_slots(sw_vs)))
               : 0,
         .prolog.vin_stack_B = sw_vs->info.vs.vin_stack_B,
      };

      enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

      if (mesa_prim_has_adjacency(prim)) {
         if (draw->restart) {
            prim = u_decomposed_prim(prim);
         }

         key.prolog.adjacency = prim;
         key.prolog.flatshade_first =
            prim == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY &&
            dyn->rs.provoking_vertex !=
               VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
      }

      if (key.prolog.adjacency || !key.prolog.hw) {
         key.prolog.sw_index_size_B = !draw->indexed ? 0
                                      : gfx->dgc.index_token
                                         ? AGX_SW_INDEX_SIZE_DYNAMIC
                                         : agx_index_size_to_B(draw->index_size);
      }

      static_assert(sizeof(key.prolog.component_mask) ==
                    sizeof(sw_vs->info.vs.attrib_components_read));
      BITSET_COPY(key.prolog.component_mask,
                  sw_vs->info.vs.attrib_components_read);

      if (sw_vs->info.vs.use_prolog) {
         agx_fill_velem_keys(dyn->vi, sw_vs->info.vs.attribs_read,
                             key.prolog.attribs,
                             ARRAY_SIZE(key.prolog.attribs));

         unsigned slot = 0;
         u_foreach_bit(a, sw_vs->info.vs.attribs_read) {
            if (slot >= ARRAY_SIZE(key.prolog.attribs))
               break;

            struct hk_vertex_location attr;
            if (hk_vertex_location(dyn->vi, a, &attr)) {
               key.prolog.attribs[slot].stride =
                  gfx->dgc.dynamic_strides
                     ? 0
                     : dyn->vi_binding_strides[attr.binding];
            }

            ++slot;
         }
      }

      assert(hk_vs_key_dirty(gfx, dyn, vgt_dirty) ||
             hk_get_fast_linked(dev, sw_vs, &key) ==
                gfx->linked[MESA_SHADER_VERTEX]);

      hk_update_fast_linked(cmd, sw_vs, &key);
      gfx->key.vs_per_draw = key.prolog.adjacency || !key.prolog.hw;
      gfx->key.vs_dynamic_strides = gfx->dgc.dynamic_strides;
   }

   gfx->vi32 = !mesh && hk_vi32(hk_vs_attrib_slots(sw_vs));

   if (!mesh && (IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
                 IS_DIRTY(VI_BINDING_STRIDES) || vgt_dirty ||
                 (gfx->dirty & HK_DIRTY_VB))) {

      uint64_t *bases =
         gfx->vi32 ? desc->root.vi32.base : desc->root.draw.attrib_base;
      uint32_t *clamps =
         gfx->vi32 ? desc->root.vi32.clamps : desc->root.draw.attrib_clamps;
      uint32_t *strides =
         gfx->vi32 ? desc->root.vi32.strides : desc->root.draw.attrib_strides;

      if (IS_DIRTY(VI) || vgt_dirty)
         hk_update_vb_slots(gfx, dyn->vi, sw_vs->info.vs.attribs_read);

      for (unsigned slot = 0; slot < gfx->nr_vb_slots; ++slot) {
         const unsigned binding = gfx->vb_slots[slot].binding;

         if (gfx->vb_slots[slot].elsize_B) {
            const struct hk_addr_range *vb = &gfx->vb[binding];
            const uint32_t stride_B = dyn->vi_binding_strides[binding];

            clamps[slot] = agx_calculate_vbo_clamp(
               vb->addr, gfx->vb_slots[slot].elsize_B, vb->range, stride_B,
               gfx->vb_slots[slot].offset_B, &bases[slot]);

            strides[slot] = stride_B >> gfx->vb_slots[slot].shift;
         } else {
            bases[slot] = AGX_ZERO_PAGE_ADDRESS;
            clamps[slot] = 0;
            strides[slot] = 0;
         }
      }

      desc->root_dirty = true;
   }

   const bool statistics = hk_stat_enabled(hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT));

   if (hk_fs_key_dirty(gfx, dyn, vgt_dirty, fs_dirty, statistics) ||
       HK_CHECK_KEYS) {
      unsigned tib_sample_mask = BITFIELD_MASK(dyn->ms.rasterization_samples);
      unsigned api_sample_mask = dyn->ms.sample_mask & tib_sample_mask;
      bool has_sample_mask = api_sample_mask != tib_sample_mask;

      if (hw_vs->info.cull_distance_array_size) {
         perf_debug(cmd, "Emulating cull distance (size %u)",
                    hw_vs->info.cull_distance_array_size);
      }

      if (has_sample_mask) {
         perf_debug(cmd, "Emulating sample mask");
      }

      if (gfx->conservative) {
         perf_debug(cmd, "Conservative rasterization (fragment test %u)",
                    hw_vs->info.conservative);
      }

      unsigned samples_shaded = 0;
      if (fs->info.fs.epilog_key.sample_shading)
         samples_shaded = dyn->ms.rasterization_samples;

      struct hk_fast_link_key_fs key = {
         .prolog.statistics = statistics,
         .prolog.cull_distance_size = hw_vs->info.cull_distance_array_size,
         .prolog.conservative = gfx->conservative ? hw_vs->info.conservative
                                                  : AGX_CONSERVATIVE_NONE,
         .prolog.api_sample_mask = has_sample_mask ? api_sample_mask : 0xff,
         .nr_samples_shaded = samples_shaded,
      };

      if ((gfx->depth_bounds & HK_DBT_TEST) && !late_bounds) {
         key.prolog.bounds_samples = gfx->render.tilebuffer.nr_samples;
         key.prolog.depth_offset_B = gfx->render.tilebuffer.depth_offset_B;
         key.prolog.bounds_root_B =
            hk_root_descriptor_offset(depth_bounds);
      }

      bool prolog_discards = has_sample_mask || key.prolog.cull_distance_size ||
                             key.prolog.conservative ||
                             key.prolog.bounds_samples;

      bool needs_prolog = key.prolog.statistics || prolog_discards;

      if (needs_prolog) {
         /* With late main shader tests, the prolog runs tests if neither the
          * main shader nor epilog will.
          *
          * With (nontrivial) early main shader tests, the prolog does not
          * run tests, the tests will run at the start of the main shader.
          * This ensures tests are after API sample mask and cull distance
          * discards.
          */
         key.prolog.run_zs_tests = !nontrivial_force_early &&
                                   !fs->b.info.writes_sample_mask &&
                                   !epilog_discards && prolog_discards;

         if (key.prolog.cull_distance_size || key.prolog.conservative) {
            key.prolog.cf_base = fs->b.info.varyings.fs.nr_cf;
         }
      }

      key.epilog = (struct agx_fs_epilog_key){
         .link = fs->info.fs.epilog_key,
         .nr_samples = MAX2(dyn->ms.rasterization_samples, 1),
         .blend.alpha_to_coverage = epilog_a2c,
         .blend.alpha_to_one = dyn->ms.alpha_to_one_enable,
         .blend.logicop_enable = dyn->cb.logic_op_enable,
         .blend.logicop_func = vk_logic_op_to_pipe(dyn->cb.logic_op),
      };

      for (unsigned rt = 0; rt < ARRAY_SIZE(dyn->cal.color_map); ++rt) {
         int map = dyn->cal.color_map[rt];
         key.epilog.remap[rt] = map == MESA_VK_ATTACHMENT_UNUSED ? -1 : map;
      }

      if (dyn->ms.alpha_to_one_enable || key.epilog.blend.alpha_to_coverage ||
          dyn->cb.logic_op_enable) {

         perf_debug(
            cmd, "Epilog with%s%s%s",
            dyn->ms.alpha_to_one_enable ? " alpha-to-one" : "",
            key.epilog.blend.alpha_to_coverage ? " alpha-to-coverage" : "",
            dyn->cb.logic_op_enable ? " logic-op" : "");
      }

      key.epilog.link.already_ran_zs |=
         nontrivial_force_early || early_before_a2c;
      key.epilog.g15 = dev->dev.params.gpu_generation >= 15;
      key.epilog.marks = agx_fs_marks(key.epilog.g15);
      key.epilog.depth_never = desc->root.draw.force_never_in_shader;

      if (gfx->depth_bounds) {
         key.epilog.depth_slot = gfx->depth_bounds & HK_DBT_SLOT;
         key.epilog.store_depth = gfx->depth_bounds & HK_DBT_STORE;

         if (key.epilog.store_depth) {
            key.epilog.depth_unorm16 =
               gfx->render.depth_att.vk_format == VK_FORMAT_D16_UNORM;
            key.epilog.clamp_root_B = hk_root_descriptor_offset(depth_clamp);
         }

         if (late_bounds) {
            key.epilog.bounds_test = true;
            key.epilog.bounds_root_B = hk_root_descriptor_offset(depth_bounds);
         }
      }

      /* A main shader built for its pipeline's one sample, alpha to coverage
       * off or run in the main (hk_fs_key::one_sample), is drawn so: both are
       * static there */
      assert(!fs->info.fs.one_sample ||
             (key.epilog.nr_samples == 1 &&
              dyn->ms.alpha_to_coverage_enable ==
                 fs->info.fs.alpha_to_coverage));
      assert(!fs->info.fs.alpha_to_coverage || fs->info.fs.one_sample);

      struct hk_rendering_state *render = &cmd->state.gfx.render;

      /* rpsubset: the tilebuffer is the pass before's, each attachment at its
       * slot there; the draws write none of the other targets */
      const bool subset = render->subset.taken;
      if (subset) {
         for (unsigned rt = 0; rt < HK_MAX_RTS; ++rt) {
            key.epilog.remap[rt] = -1;
            key.epilog.rt_formats[rt] = render->tilebuffer.logical_format[rt];
            key.epilog.blend.rt[rt] = (struct agx_blend_rt_key){
               .mode = agx_pack_blend_standard(
                  PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
                  PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
            };
         }
      }

      for (uint32_t i = 0; i < render->color_att_count; i++) {
         const unsigned rt = subset ? render->subset.slot[i] : i;

         if (!subset) {
            key.epilog.rt_formats[i] =
               hk_format_to_pipe_format(render->color_att[i].vk_format);
         } else if (rt == HK_NO_SLOT) {
            continue;
         } else {
            int map = dyn->cal.color_map[i];
            key.epilog.remap[rt] = map == MESA_VK_ATTACHMENT_UNUSED ? -1 : map;
         }

         hk_blend_rt_key(&key.epilog.blend.rt[rt], &dyn->cb.attachments[i],
                         dyn->cb.color_write_enables & BITFIELD_BIT(i));
      }

      /* The key, not the link: the same key's is another once the variant with
       * the blending is in place (hk_shader_publish_colours) */
      assert(hk_fs_key_dirty(gfx, dyn, vgt_dirty, fs_dirty, statistics) ||
             !memcmp(gfx->linked[MESA_SHADER_FRAGMENT]->key, &key,
                     sizeof(key)));

      hk_update_fast_linked(cmd, fs, &key);
      gfx->key.fs_statistics = statistics;
      gfx->key.fs_conservative = gfx->conservative;
      gfx->key.fs_depth_never = desc->root.draw.force_never_in_shader;
      gfx->key.fs_depth_bounds = gfx->depth_bounds;
   }

   /* If the vertex shader uses draw parameters, vertex uniforms are dirty every
    * draw. Fragment uniforms are unaffected.
    *
    * For a direct draw, we upload the draw parameters as-if indirect to
    * avoid keying to indirectness. Under HK_G15_STUB a stub moves them into
    * their registers (hk_upload_g15_stub).
    */
   if (hk_g15_stub_draw(cmd, draw_id, draw)) {
      gfx->draw_params = 0;
      gfx->draw_id_ptr = 0;
   } else if (gfx->linked[MESA_SHADER_VERTEX]->b.uses_base_param) {
      if (agx_is_indirect(draw->b)) {
         gfx->draw_params = draw->b.ptr;

         if (draw->indexed) {
            gfx->draw_params +=
               offsetof(VkDrawIndexedIndirectCommand, vertexOffset);
         } else {
            gfx->draw_params += offsetof(VkDrawIndirectCommand, firstVertex);
         }
      } else {
         uint32_t params[] = {
            draw->indexed ? draw->index_bias : draw->start,
            draw->start_instance,
         };

         gfx->draw_params = hk_pool_upload(cmd, params, sizeof(params), 4);
      }
   } else {
      gfx->draw_params = 0;
   }

   if (gfx->g15_stub.active) {
      /* in the stub */
   } else if (sw_vs->b.info.uses_draw_id) {
      /* TODO: rodata? */
      gfx->draw_id_ptr = hk_pool_upload(cmd, &draw_id, 4, 4);
   } else {
      gfx->draw_id_ptr = 0;
   }

   if (IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || gt_dirty) {
      enum mesa_prim prim = hk_rast_prim(cmd);

      gfx->topology = translate_hw_primitive_topology(prim);
      gfx->object_type = translate_object_type(prim);

      gfx->descriptors.root.draw.rast_vertices = mesa_vertices_per_prim(prim);
      gfx->descriptors.root_dirty = true;
   }

   /* gfx->topology depends on the geometry shader, passthrough included */
   if (IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || IS_DIRTY(RS_PROVOKING_VERTEX) ||
       gt_dirty) {
      unsigned provoking;
      if (dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
         provoking = 2;
      else if (gfx->topology == AGX_PRIMITIVE_TRIANGLE_FAN)
         provoking = 1;
      else
         provoking = 0;

      if (provoking != gfx->provoking) {
         gfx->provoking = provoking;
         gfx->dirty |= HK_DIRTY_PROVOKING;

         gfx->descriptors.root.draw.provoking = provoking;
         gfx->descriptors.root_dirty = true;
      }
   }

   /* With attachmentless rendering, we don't know the sample count until draw
    * time, so we do a late tilebuffer fix up. But with rasterizer discard,
    * rasterization_samples might be 0.
    *
    * Note that we ignore dyn->ms.rasterization_samples when we do have a sample
    * count from an attachment. In Vulkan, these have to match anyway, but DX12
    * drivers are robust against this scenarios and vkd3d-proton will go out of
    * spec here. No reason we can't be robust here too.
    */
   if (dyn->ms.rasterization_samples && !gfx->render.tilebuffer.nr_samples) {
      agx_tilebuffer_set_samples(&gfx->render.tilebuffer,
                                 dyn->ms.rasterization_samples);

      cs->tib = gfx->render.tilebuffer;
   }

   if (IS_DIRTY(MS_SAMPLE_LOCATIONS) || IS_DIRTY(MS_SAMPLE_LOCATIONS_ENABLE) ||
       IS_DIRTY(MS_RASTERIZATION_SAMPLES)) {

      uint32_t ctrl;
      if (dyn->ms.sample_locations_enable) {
         ctrl = hk_pack_ppp_multisamplectrl(dyn->ms.sample_locations);
      } else {
         ctrl = hk_default_sample_positions(dyn->ms.rasterization_samples);
      }

      bool dont_commit = cmd->in_meta || dyn->ms.rasterization_samples == 0;

      if (!cs->has_sample_locations) {
         cs->ppp_multisamplectl = ctrl;

         /* If we're in vk_meta, do not commit to the sample locations yet.
          * vk_meta doesn't care, but the app will!
          */
         cs->has_sample_locations |= !dont_commit;
      } else {
         assert(dont_commit || cs->ppp_multisamplectl == ctrl);
      }

      gfx->descriptors.root.draw.ppp_multisamplectl = ctrl;
      gfx->descriptors.root_dirty = true;
   }

   /* Link varyings before uploading tessellation state, becuase the
    * gfx->generate_primitive_id boolean needs to be plumbed.
    */
   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   bool linked_vs_dirty = IS_LINKED_DIRTY(VERTEX);
   bool linked_fs_dirty = IS_LINKED_DIRTY(FRAGMENT);

   if ((gfx->dirty & HK_DIRTY_PROVOKING) || vgt_dirty || linked_fs_dirty) {
      unsigned bindings = linked_fs->b.cf.nr_bindings;
      if (bindings) {
         size_t linkage_size =
            AGX_CF_BINDING_HEADER_LENGTH + (bindings * AGX_CF_BINDING_LENGTH);

         struct agx_ptr t = hk_pool_usc_alloc(cmd, linkage_size, 16);
         if (!t.cpu)
            return;

         agx_link_varyings_vs_fs(
            t.cpu, &gfx->linked_varyings, hw_vs->info.uvs.user_size,
            &linked_fs->b.cf, gfx->provoking, 0, &gfx->generate_primitive_id);

         gfx->varyings = agx_usc_addr(&dev->dev, t.gpu);
      } else {
         gfx->varyings = 0;
      }

      gfx->dirty |= HK_DIRTY_VARYINGS;
   }

   if (gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || linked_vs->sw_indexing) {
      desc->root.draw.vertex_params = hk_upload_vertex_params(cmd, *draw);
      desc->root_dirty = true;
   }

   struct agx_ptr tess_args = {0};
   if (gfx->shaders[MESA_SHADER_TESS_EVAL]) {
      tess_args = hk_pool_alloc(cmd, sizeof(struct poly_tess_params), 4);
      gfx->descriptors.root.draw.tess_params = tess_args.gpu;
      gfx->descriptors.root_dirty = true;
   }

   if (gfx->shaders[MESA_SHADER_GEOMETRY]) {
      gfx->descriptors.root.draw.geometry_params =
         hk_upload_geometry_params(cmd, *draw);

      gfx->descriptors.root_dirty = true;
   }

   if (mesh && gfx->mesh_hw && !gfx->shaders[MESA_SHADER_TASK]) {
      gfx->descriptors.root.draw.mesh_params =
         hk_upload_mesh_hw_params(cmd, draw_id, draw->b);
      gfx->descriptors.root_dirty = true;
   } else if (mesh) {
      gfx->descriptors.root.draw.mesh_params =
         hk_upload_mesh_params(cmd, draw_id, draw->b);

      /* The conservative variant reads geometry parameters, only those */
      if (gfx->conservative) {
         struct poly_geometry_params params = {0};
         hk_conservative_params(cmd, &params);

         gfx->descriptors.root.draw.geometry_params =
            hk_pool_upload(cmd, &params, sizeof(params), 8);
      }

      gfx->descriptors.root_dirty = true;
   }

   /* Root must be uploaded after the above, which touch the root */
   if (gfx->descriptors.root_dirty) {
      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

      /* Tess parameters depend on the root address, so we defer the upload
       * until after uploading root. But the root depends on the tess address,
       * so we allocate tess parameters before uploading root.
       *
       * This whole mechanism is a mess ported over from the GL driver. I'm
       * planning to do a massive rework of indirect geom/tess so I'm trying not
       * to perfectionism it in the mean time.
       */
      if (tess_args.cpu) {
         hk_upload_tess_params(cmd, tess_args.cpu, *draw);
      }
   }

   /* Hardware dynamic state must be deferred until after the root and fast
    * linking, since it will use the root address and the linked shaders.
    */
   if (mesh && gfx->mesh_hw) {
      /* A hardware mesh draw's own state, every draw */
      out = hk_emit_mesh_hw_state(cmd, cs, out);
   } else if ((gfx->dirty & (HK_DIRTY_PROVOKING | HK_DIRTY_VARYINGS)) ||
              IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) || linked_vs_dirty ||
              vgt_dirty || gfx->descriptors.root_dirty || gfx->draw_id_ptr ||
              gfx->draw_params || gfx->g15_stub.active) {

      /* TODO: Do less often? */
      hk_reserve_scratch(cmd, cs, hw_vs);

      struct hk_linked_shader *linked_hw_vs =
         (hw_vs == sw_vs) ? linked_vs : hw_vs->only_linked;

      uint32_t pipeline = 0;
      if (gfx->g15_stub.active) {
         pipeline = hk_upload_g15_stub_words(cmd, hw_vs, linked_hw_vs);

         /* The words cannot be provided: upload them, as without a stub */
         if (!pipeline) {
            hk_g15_stub_fallback(cmd);
            perf_debug(cmd, "G15 stub: the vertex program's words");
         }
      }

      if (!pipeline)
         pipeline = hk_upload_usc_words(cmd, hw_vs, linked_hw_vs);

      out = hk_push_vs_state(cmd, out, hw_vs, pipeline);
      cs->writes_layer |= hw_vs->info.uvs.components[VARYING_SLOT_LAYER] != 0;
   }

   if (IS_DIRTY(RS_DEPTH_BIAS_FACTORS)) {
      void *ptr =
         util_dynarray_grow_bytes(&cs->depth_bias, 1, AGX_DEPTH_BIAS_LENGTH);

      bool exact = dyn->rs.depth_bias.exact;
      bool force_unorm =
         dyn->rs.depth_bias.representation ==
         VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;

      agx_pack(ptr, DEPTH_BIAS, cfg) {
         cfg.slope_scale = dyn->rs.depth_bias.slope_factor;
         cfg.clamp = dyn->rs.depth_bias.clamp;
         cfg.depth_bias = dyn->rs.depth_bias.constant_factor;
         cfg.depth_bias /= hk_depth_bias_factor(render->depth_att.vk_format,
                                                exact, force_unorm);
      }
   }

   /* Hardware viewport/scissor state is entangled with depth bias. */
   if (IS_DIRTY(RS_DEPTH_BIAS_FACTORS) || IS_DIRTY(VP_SCISSORS) ||
       IS_DIRTY(VP_SCISSOR_COUNT) || IS_DIRTY(VP_VIEWPORTS) ||
       IS_DIRTY(VP_VIEWPORT_COUNT) ||
       IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
       IS_DIRTY(RS_DEPTH_CLIP_ENABLE) || IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) ||
       gfx->vp_lines != hk_vp_lines(cmd)) {

      hk_flush_vp_state(cmd, cs, &out);
   }

   hk_flush_ppp_state(cmd, cs, &out);
   cs->current = out;

   vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->shaders_dirty = 0;
   gfx->linked_dirty = 0;
   gfx->dirty = 0;
   gfx->descriptors.root_dirty = false;
}

/* The most draws of one launch */
#define HK_ROBUST_BATCH_DRAWS (1u << 20)

/* A multi-draw's robust index draws, for one kernel launch after the last
 * (in the pre-graphics stream, before the pass's draws run). The draws of one
 * launch share the index buffer, restart, topology and index size. */
struct hk_robust_batch {
   struct util_dynarray draws; /* struct libagx_robust_index */
   uint64_t index_buffer;
   uint64_t index_buffer_range_B;
   uint16_t restart;
   enum agx_primitive topology;
   enum agx_index_size index_size;
};

void
hk_robust_batch_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_robust_batch *b = cmd->state.gfx.robust;
   if (!b)
      return;

   unsigned n = util_dynarray_num_elements(&b->draws, struct libagx_robust_index);
   if (!n)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint64_t table = hk_pool_upload(cmd, b->draws.data, b->draws.size, 8);

   /* The launch may end nothing: clear first */
   util_dynarray_clear(&b->draws);

   if (!table)
      return;

   /* Each draw's own words and heap memory, read by the render alone: no
    * barrier between them (hk_dispatch_with_usc_launch)
    */
   libagx_draw_robust_index_multi(cmd, agx_1d(32 * n), AGX_PREGFX, table,
                                  hk_heap(cmd), b->index_buffer,
                                  b->index_buffer_range_B, b->restart,
                                  b->topology, dev->dev.chip, b->index_size);
}

struct hk_robust_batch *
hk_robust_batch_begin(struct hk_cmd_buffer *cmd)
{
   assert(!cmd->state.gfx.robust && "multi-draws do not nest");

   struct hk_robust_batch *b = calloc(1, sizeof(*b));
   if (!b)
      return NULL;

   util_dynarray_init(&b->draws, NULL);
   cmd->state.gfx.robust = b;
   return b;
}

void
hk_robust_batch_end(struct hk_cmd_buffer *cmd, struct hk_robust_batch *b)
{
   if (!b)
      return;

   hk_robust_batch_flush(cmd);
   cmd->state.gfx.robust = NULL;
   util_dynarray_fini(&b->draws);
   free(b);
}

static void
hk_robust_batch_add(struct hk_cmd_buffer *cmd, uint64_t target,
                    struct agx_draw draw, enum agx_primitive topology)
{
   struct hk_robust_batch *b = cmd->state.gfx.robust;

   unsigned n = util_dynarray_num_elements(&b->draws, struct libagx_robust_index);

   /* Nor more draws than a launch counts, at 32 threads each, in 32 bits */
   if (n && (n >= HK_ROBUST_BATCH_DRAWS ||
             b->index_buffer != draw.index_buffer ||
             b->index_buffer_range_B != draw.index_buffer_range_B ||
             b->restart != draw.restart || b->topology != topology ||
             b->index_size != draw.index_size))
      hk_robust_batch_flush(cmd);

   b->index_buffer = draw.index_buffer;
   b->index_buffer_range_B = draw.index_buffer_range_B;
   b->restart = draw.restart;
   b->topology = topology;
   b->index_size = draw.index_size;

   struct libagx_robust_index d = {.target = target, .args = draw.b.ptr};
   util_dynarray_append(&b->draws, d);
}

/* Index fetch is robust on a device with any robustness: the hardware's own
 * fetch past the buffer is not (hk_needs_index_robustness) */
static bool
hk_index_robust(struct hk_device *dev)
{
   return dev->vk.enabled_features.robustBufferAccess ||
          dev->vk.enabled_features.robustBufferAccess2 ||
          dev->vk.enabled_features.pipelineRobustness;
}

/*
 * VK_EXT_device_generated_commands: the sequences' VDM words for an index
 * token (hk_cmd_dgc.c), each draw through the robust index draw against its
 * token's buffer where the device is robust, as hk_needs_index_robustness
 * takes a bound index buffer's.
 */
void
hk_dgc_vdm(struct hk_cmd_buffer *cmd, uint64_t params, uint64_t table,
           unsigned n, bool restart)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (hk_index_robust(dev)) {
      perf_debug(cmd, "lowering %u device-generated robust index draws", n);
      libagx_dgc_vdm_robust(cmd, agx_1d(32 * n), AGX_BARRIER_ALL | AGX_PREGFX,
                            params, table, hk_heap(cmd), restart,
                            dev->dev.chip);
   } else {
      libagx_dgc_vdm(cmd, agx_1d(n), AGX_BARRIER_ALL | AGX_PREGFX, params,
                     table, restart, dev->dev.chip);
   }
}

static bool
hk_needs_index_robustness(struct hk_cmd_buffer *cmd, struct agx_draw *draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (!draw->indexed)
      return false;

   /* Geometry or tessellation use robust software index buffer fetch anyway */
   if (gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL])
      return false;

   /* Soft fault does not cover the hardware index buffer fetch, use the zero
    * page instead.
    */
   if (draw->index_buffer_range_B == 0) {
      draw->index_buffer = AGX_ZERO_PAGE_ADDRESS;
      draw->index_buffer_range_B = 4;
      draw->start = 0;
      return false;
   }

   /* Nor do the draw's words bound more than 4 GiB of an indirect draw's */
   if (!agx_draw_index_range_fits(*draw))
      return true;

   if (!hk_index_robust(dev))
      return false;

   if (agx_is_indirect(draw->b))
      return true;

   return agx_direct_draw_overreads_indices(*draw);
}

/*
 * Conservative rasterization widens triangles in the passthrough geometry
 * shader. Only overestimation of filled triangles is supported.
 */
static bool
hk_rast_conservative(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   enum mesa_prim prim = cmd->state.gfx.shaders[MESA_SHADER_MESH]
                            ? hk_rast_prim(cmd)
                            : hk_gs_in_prim(cmd);

   return dyn->rs.conservative_mode ==
             VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT &&
          dyn->rs.polygon_mode == VK_POLYGON_MODE_FILL &&
          u_reduced_prim(prim) == MESA_PRIM_TRIANGLES && !hk_rast_discard(cmd);
}

/* Whether a mesh draw's triangles are widened for conservative rasterization */
static bool
hk_mesh_conservative(struct hk_cmd_buffer *cmd)
{
   struct hk_api_shader *mesh = cmd->state.gfx.shaders[MESA_SHADER_MESH];

   return hk_rast_conservative(cmd) &&
          mesh->variants[HK_MESH_VARIANT_RAST_CONSERVATIVE].code_size;
}

/*
 * Whether a mesh draw runs in G15's mesh hardware (hk_nir_lower_mesh_hw.c):
 * its variants compiled (a mesh shader the path covers, unless
 * HK_PERFTEST=swmesh), and none of what it does not cover:
 * conservative rasterization (the compute path's rasterization shader widens
 * the triangles), culled triangles drawn as lines or points, a primitive's ID
 * read by a fragment shader compiled apart, multiview (the view count is
 * presumably the state's third word, not verified) and the queries the compute
 * path counts after its mesh stage (hk_mesh_queries).
 */
static bool
hk_mesh_hw_usable(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];

   /* A shader binary from a run under swmesh keeps no variants */
   if (!(dev->perftest & HK_PERF_HWMESH) ||
       !mesh->variants[HK_MESH_VARIANT_HW].code_size ||
       !mesh->variants[HK_MESH_VARIANT_HW_OBJECT].code_size)
      return false;

   if (hk_mesh_conservative(cmd) || gfx->render.view_mask)
      return false;

   const struct hk_mesh_hw_info *mi =
      &mesh->variants[HK_MESH_VARIANT_HW].info.mesh_hw;

   /* A culled triangle still has its edges and corners */
   if (mi->culls &&
       cmd->vk.dynamic_graphics_state.rs.polygon_mode != VK_POLYGON_MODE_FILL)
      return false;

   /* The hardware's ID of a primitive is where its data is, the shader's one in
    * that data. A shader object or a pipeline library's fragment shader reads
    * the first, which serves every other stage in front of it: testing for the
    * data would cost those draws. */
   const struct hk_shader *fs =
      hk_main_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT]);
   if (mi->prim_id_offset != HK_MESH_HW_NO_PRIM_OUTPUT && fs &&
       fs->info.fs.flat_primitive_id)
      return false;

   const VkQueryPipelineStatisticFlags counted =
      VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT |
      VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;

   return !(gfx->descriptors.root.draw.pipeline_stats_flags & counted) &&
          !gfx->mesh_prims_query;
}

static void
hk_handle_passthrough_gs(struct hk_cmd_buffer *cmd, const struct agx_draw *draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];

   /* Mesh pipelines have no geometry stage: unbind a passthrough left over.
    * Their rasterization shader has its own conservative variant.
    */
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];
   if (mesh) {
      if (gs && gs->is_passthrough)
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, NULL);

      bool conservative = hk_mesh_conservative(cmd);

      if (conservative != hk_rast_conservative(cmd))
         perf_debug(cmd, "Conservative rasterization not widened");

      bool hw = hk_mesh_hw_usable(cmd);

      /* The variant is per draw: relink when it changes */
      if (gfx->conservative != conservative || gfx->mesh_hw != hw) {
         gfx->conservative = conservative;
         gfx->mesh_hw = hw;
         gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_MESH);
      }

      return;
   }

   /* The passthrough also depends on the primitive type, and on the state
    * conservative rasterization depends on.
    */
   if (!IS_SHADER_DIRTY(VERTEX) && !IS_SHADER_DIRTY(GEOMETRY) &&
       !IS_SHADER_DIRTY(TESS_CTRL) && !IS_SHADER_DIRTY(TESS_EVAL) &&
       !IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) && !IS_DIRTY(RS_CONSERVATIVE_MODE) &&
       !IS_DIRTY(RS_POLYGON_MODE) && !IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE) &&
       !IS_DIRTY(RS_RASTERIZATION_STREAM))
      return;

   /* If there's an application geometry shader, there's nothing to un/bind */
   if (gs && !gs->is_passthrough) {
      gfx->conservative = false;

      if (dyn->rs.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT)
         perf_debug(cmd, "Conservative rasterization with a geometry shader "
                         "is not widened");
      return;
   }

   /* Determine if we need a geometry shader to emulate XFB or conservative
    * rasterization
    */
   struct hk_shader *last_sw = hk_bound_sw_vs_before_gs(gfx);
   uint32_t xfb_outputs = last_sw->info.xfb_info.output_count;
   bool conservative = hk_rast_conservative(cmd);

   if (conservative && !last_sw->code_size) {
      perf_debug(cmd, "Conservative rasterization without a software VS");
      conservative = false;
   }

   /* For regression runs of the passthrough, without widening */
   bool forced = (dev->dev.debug & AGX_DBG_PASSTHROUGH_GS) &&
                 last_sw->code_size &&
                 u_reduced_prim(hk_gs_in_prim(cmd)) == MESA_PRIM_TRIANGLES;

   bool needs_gs = xfb_outputs || conservative || forced;

   /* If we don't need a GS but we do have a passthrough, unbind it */
   if (!needs_gs) {
      gfx->conservative = false;

      if (gs != NULL) {
         assert(gs->is_passthrough);
         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, NULL);
      }
      return;
   }

   /* Else, we need to bind a passthrough GS */
   size_t key_size = poly_passthrough_gs_key_size(xfb_outputs);
   struct poly_passthrough_gs_key *key = alloca(key_size);

   *key = (struct poly_passthrough_gs_key){
      .prim = u_decomposed_prim(hk_gs_in_prim(cmd)),
      .outputs = last_sw->b.info.outputs,
      .clip_distance_array_size = last_sw->info.clip_distance_array_size,
      .cull_distance_array_size = last_sw->info.cull_distance_array_size,
   };

   for (uint32_t i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++) {
      unsigned num_comps = 0;
      switch (i) {
         case VARYING_SLOT_TESS_LEVEL_OUTER:
         case VARYING_SLOT_TESS_LEVEL_INNER:
         case VARYING_SLOT_BOUNDING_BOX1:
            num_comps = 4;
            break;
         default:
            num_comps = nir_slot_num_components(i, MESA_SHADER_VERTEX);
            break;
      }
      key->output_components[i] = num_comps ?: 4;

      /* We don't care about VS varying types in AGX, just set everything to
       * uint32 to improve cache hits. */
      key->output_types[i] = nir_type_uint32;
   }

   if (xfb_outputs) {
      typed_memcpy(key->xfb_stride, last_sw->info.xfb_stride,
                   ARRAY_SIZE(key->xfb_stride));

      memcpy(&key->xfb_info, &last_sw->info.xfb_info,
             nir_xfb_info_size(xfb_outputs));
   }

   perf_debug(cmd, "Binding passthrough GS for%s%s\n",
              xfb_outputs ? " XFB" : "",
              conservative ? " conservative rasterization" : "");

   gs = hk_meta_shader(dev, poly_nir_passthrough_gs, key, key_size);
   gs->is_passthrough = true;

   if (conservative &&
       !gs->variants[HK_GS_VARIANT_RAST_CONSERVATIVE].code_size) {
      perf_debug(cmd, "Conservative rasterization not widened");
      conservative = false;
   }

   /* The variant is per draw: relink when it changes */
   if (gfx->conservative != conservative) {
      gfx->conservative = conservative;
      gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   }

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, gs);
}

/*
 * Whether a tessellated draw runs on G15's hardware tessellator
 * (unless HK_PERFTEST=swtess): a direct draw of triangles or quads outside
 * points mode, straight to the rasterizer. What the hardware path neither
 * counts nor feeds stays in software, as does every indirect draw.
 */
static bool
hk_tess_use_hw(struct hk_cmd_buffer *cmd, const struct agx_draw *draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_api_shader *tcs = gfx->shaders[MESA_SHADER_TESS_CTRL];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];

   if (!HK_PERF(dev, HWTESS) || !tcs || !tes)
      return false;

   /* A geometry shader, the passthrough for transform feedback and
    * conservative rasterization included, runs the TES as a compute shader
    */
   if (gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_MESH])
      return false;

   if (gfx->tess.info.points ||
       (gfx->tess.info.mode != TESS_PRIMITIVE_TRIANGLES &&
        gfx->tess.info.mode != TESS_PRIMITIVE_QUADS))
      return false;

   /* Shaders compiled under swtess, from a cache */
   if (!tes->variants[HK_TES_VARIANT_HW_TESS].code_size ||
       !hk_only_variant(tcs)->info.tess.hw_factors) {
      perf_debug(cmd, "Hardware tessellation: shaders without its variants");
      return false;
   }

   if (agx_is_indirect(draw->b)) {
      perf_debug(cmd, "Hardware tessellation: indirect draw in software");
      return false;
   }

   if (draw->b.count[0] < dyn->ts.patch_control_points)
      return false;

   /* The software tessellator counts these */
   if (hk_stat_enabled(hk_pipeline_stat_addr(
          cmd,
          VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT)) ||
       hk_stat_enabled(hk_pipeline_stat_addr(
          cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)) ||
       hk_stat_enabled(hk_pipeline_stat_addr(
          cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT))) {
      perf_debug(cmd, "Hardware tessellation: statistics in software");
      return false;
   }

   return true;
}

/*
 * Whether a tessellated draw runs its vertex and control shaders as one program
 * (tessmerge: hk_append_tcs): its patches have as many vertices as the control
 * shader puts out, and the vertex shader's variant holds the one bound.
 */
static bool
hk_tess_merges(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tcs = gfx->shaders[MESA_SHADER_TESS_CTRL];

   if (!vs || !tcs || HK_PERF(hk_cmd_buffer_device(cmd), NOTESSMERGE))
      return false;

   const struct hk_shader *both = &vs->variants[HK_VS_VARIANT_TCS];
   const struct hk_shader *tesc = hk_only_variant(tcs);

   return both->code_size && both->info.vs.tcs_id == tesc->info.tess.tcs_id &&
          cmd->vk.dynamic_graphics_state.ts.patch_control_points ==
             tesc->info.tess.tcs_output_patch_size;
}

static void
hk_zls_drop_depth_only(struct agx_zls_control_packed *zls)
{
   agx_unpack(NULL, zls, ZLS_CONTROL, z);
   z.unknown_0 = false;
   AGX_ZLS_CONTROL_pack((uint32_t *)zls, &z);
}

/*
 * G15: a draw whose fragment shader may write memory takes the depth-only bit
 * away from its stream and from the pass's streams after it, as Metal clears
 * it for a pass where a draw's fragment program has its flag +0x58A
 * (setRenderPipelineStateCommon 0x24c3f273c): the OR of the code generator's
 * has_global_stores, has_texture_stores, has_local_stores and
 * has_generic_stores (FragmentProgramVariant 0x24bf6a5f0). A discard, a depth
 * or stencil output, a sample mask and alpha to coverage keep it.
 */
static void
hk_zls_draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   if (!render->zls_args.depth_only)
      return;

   struct hk_shader *fs =
      hk_main_fs_variant(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]);

   if (!fs || !fs->info.fs.writes_memory)
      return;

   render->zls_args.depth_only = false;
   hk_zls_drop_depth_only(&render->cr.zls_control);
   hk_zls_drop_depth_only(&render->cr.zls_control_partial);
   hk_zls_drop_depth_only(&cs->cr.zls_control);
   hk_zls_drop_depth_only(&cs->zls_full);
}

/* The pass's tilebuffer has got another layout: its programs again, and its
 * stream's, NULL or one with no draw yet */
static void
hk_relayout_pass(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   bool first = cs && cs->cr.bg.main.usc == render->cr.bg.main.usc;

   struct hk_pass_info pass;
   hk_pass_info_init(&pass, render);
   hk_build_programs(cmd, &pass.info, hk_incomplete_render_area(render));

   /* Metal's mark of a pass with no colour output is not known to run the
    * programs a depth slot needs, nor with another pass's targets */
   if (render->zls_args.depth_only) {
      render->zls_args.depth_only = false;
      hk_zls_drop_depth_only(&render->cr.zls_control);
      hk_zls_drop_depth_only(&render->cr.zls_control_partial);

      if (cs) {
         hk_zls_drop_depth_only(&cs->cr.zls_control);
         hk_zls_drop_depth_only(&cs->zls_full);
      }
   }

   if (cs) {
      cs->tib = render->tilebuffer;
      cs->cr.bg.main = first ? render->cr.bg.main : render->cr.bg.partial;
      cs->cr.eot.main = render->cr.eot.store;
      cs->cr.bg.partial = render->cr.bg.partial;
      cs->cr.eot.partial = render->cr.eot.store;
   }

   /* The parts and their entry programs hold the tilebuffer's layout */
   hk_cmd_buffer_dirty_all(cmd);
}

/*
 * Depth bounds test on G15, which has no such test (Metal's setter for it is a
 * trap) and whose fragment programs cannot read the depth buffer's tile. The
 * tilebuffer keeps a copy of the stored depth in a slot of its own, which the
 * background program loads, and the fragment prolog tests that copy
 * (agx_nir_prolog_epilog.c, depth_bounds_test).
 *
 * The slot is added at the pass's first draw that tests: with no draw before
 * it, to its stream, whose background program takes the depth's clear or load;
 * else to a new stream, the depth stored between as in any split. A draw that
 * writes depth leaves the slot stale, and the next draw that tests starts a new
 * stream; one that tests too also stores its depth in the slot, for its own
 * later fragments (store_depth_slot). A deferred renderer's light volumes, after
 * its depth is drawn, take one split at most.
 */
static void
hk_add_depth_slot(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_cs *cs = cmd->current_cs.gfx;

   if (cs && (cs->stats.cmds || cs->subset)) {
      perf_debug(cmd, "Splitting control stream for the depth bounds test");
      hk_cmd_buffer_end_graphics(cmd);
      cs = NULL;
   }

   render->depth_slot_stale = false;

   /* rpsubset: the slot goes in the pass's own layout, for a render of its own
    */
   if (render->subset.taken) {
      render->tilebuffer = render->subset.tib;
      render->subset.taken = false;
   }

   /* The new stream's background program loads the slot */
   if (render->tilebuffer.depth_slot)
      return;

   bool spilled = agx_tilebuffer_spills(&render->tilebuffer);
   agx_tilebuffer_add_depth_slot(&render->tilebuffer);

   if (!spilled && agx_tilebuffer_spills(&render->tilebuffer)) {
      perf_debug(cmd, "Spilling a render target for the depth bounds test");
      hk_decompress_spilled(cmd);
   }

   hk_relayout_pass(cmd, cs);
}

/* rpsubset: the first draw of a pass that may go on in the tiles of the one
 * before it, on some of its targets (hk_rp_subset_offer) */
static void
hk_rp_subset_decide(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;

   /* The stored depth's copy would be a layout of its own */
   if (cmd->vk.dynamic_graphics_state.ds.depth.bounds_test.enable) {
      render->subset.prev = NULL;
      hk_rp_merge_count(hk_cmd_buffer_device(cmd), HK_RPM_TARGETS);
      return;
   }

   if (!hk_rp_subset_admits(cmd))
      return;

   perf_debug(cmd, "Render pass on some of the targets of the one before");
   SWAP(render->tilebuffer, render->subset.tib);
   hk_relayout_pass(cmd, cmd->current_cs.gfx);
   cmd->current_cs.gfx->joined_eot = hk_build_joined_eot(cmd, true);
}

/* The draw's depth bounds test, before the draw takes its control stream */
static void
hk_flush_depth_bounds(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rendering_state *render = &gfx->render;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   bool test = dyn->ds.depth.bounds_test.enable && render->depth_att.iview &&
               dev->dev.params.gpu_generation >= 15;

   /* Nothing to do for almost every draw */
   if (!test && !render->tilebuffer.depth_slot) {
      gfx->depth_bounds = 0;
      return;
   }

   /* Every depth a buffer may hold passes */
   if (test && dyn->ds.depth.bounds_test.min <= 0.0f &&
       dyn->ds.depth.bounds_test.max >= 1.0f &&
       (render->depth_att.vk_format == VK_FORMAT_D16_UNORM ||
        !dev->vk.enabled_extensions.EXT_depth_range_unrestricted))
      test = false;

   if (test && (!render->tilebuffer.depth_slot || render->depth_slot_stale))
      hk_add_depth_slot(cmd);

   bool writes = gfx->ds.depth.test_enable && gfx->ds.depth.write_enable;

   if (render->tilebuffer.depth_slot && writes)
      render->depth_slot_stale = true;

   if (test && writes) {
      float range[2] = {-INFINITY, INFINITY};

      if (dyn->rs.depth_clamp_enable) {
         /* One range for every viewport: the fragment's is not known here */
         SWAP(range[0], range[1]);

         for (unsigned i = 0; i < dyn->vp.viewport_count; ++i) {
            const VkViewport *vp = &dyn->vp.viewports[i];
            range[0] = MIN3(range[0], vp->minDepth, vp->maxDepth);
            range[1] = MAX3(range[1], vp->minDepth, vp->maxDepth);
         }
      }

      struct hk_root_descriptor_table *root = &gfx->descriptors.root;
      if (memcmp(root->depth_clamp, range, sizeof(range))) {
         memcpy(root->depth_clamp, range, sizeof(range));
         gfx->descriptors.root_dirty = true;
      }
   }

   if (test && !(gfx->depth_bounds & HK_DBT_TEST))
      gfx->descriptors.root_dirty = true;

   gfx->depth_bounds = (test ? HK_DBT_TEST : 0) |
                       (test && writes ? HK_DBT_STORE : 0) |
                       (render->tilebuffer.depth_slot ? HK_DBT_SLOT : 0);
}

static struct hk_cs *
hk_flush_gfx_state(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                   const struct agx_draw *draw)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   hk_update_ds(cmd);
   if (unlikely(gfx->render.subset.prev))
      hk_rp_subset_decide(cmd);
   hk_flush_depth_bounds(cmd);

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
   if (!cs)
      return NULL;

   if (unlikely(hk_vp_indices_full(cs))) {
      perf_debug(cmd, "Splitting control stream, out of scissor indices");

      hk_cmd_buffer_end_graphics(cmd);
      cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);
      if (!cs)
         return NULL;
   }

   gfx->render.zs_access |= hk_zs_access(cmd);
   hk_zls_draw(cmd, cs);

   /* Annoyingly,
    * VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT is
    * render pass state on Imaginapple but draw state in Vulkan. In practice,
    * Proton never changes it within a render pass, but we technically need to
    * handle the switch regardless. Do so early since `cs` will be invalidated
    * if we need to split the render pass to switch representation mid-frame.
    *
    * Note we only do this dance with depth bias is actually enabled to avoid
    * senseless control stream splits with DXVK.
    */
   if ((IS_DIRTY(RS_DEPTH_BIAS_FACTORS) || IS_DIRTY(RS_DEPTH_BIAS_ENABLE)) &&
       dyn->rs.depth_bias.enable) {

      bool dbias_is_int =
         (dyn->rs.depth_bias.representation ==
          VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT) ||
         (gfx->render.depth_att.vk_format == VK_FORMAT_D16_UNORM);

      /* Attempt to set dbias_is_int per the draw requirement. If this fails,
       * flush the control stream and set it on the new control stream.
       */
      bool succ = u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
      if (!succ) {
         perf_debug(cmd, "Splitting control stream due to depth bias");

         hk_cmd_buffer_end_graphics(cmd);
         cs = hk_cmd_buffer_get_cs(cmd, false /* compute */);

         succ = u_tristate_set(&cs->cr.dbias_is_int, dbias_is_int);
         assert(succ && "can always set tri-state on a new control stream");
      }
   }

   hk_ensure_cs_has_space(cmd, cs, 0x2000 /* TODO */);
   cs->draw_start = cs->current;

#ifndef NDEBUG
   if (unlikely(dev->dev.debug & AGX_DBG_DIRTY)) {
      hk_cmd_buffer_dirty_all(cmd);
   }
#endif

   /* Merge tess info before GS construction since that depends on
    * gfx->tess.prim
    */
   if ((IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) &&
       gfx->shaders[MESA_SHADER_TESS_CTRL]) {
      struct hk_api_shader *tcs = gfx->shaders[MESA_SHADER_TESS_CTRL];
      struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
      struct hk_shader *tese = hk_any_variant(tes);
      struct hk_shader *tesc = hk_only_variant(tcs);

      gfx->tess.info =
         hk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (gfx->tess.info.points) {
         gfx->tess.prim = MESA_PRIM_POINTS;
      } else if (gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES) {
         gfx->tess.prim = MESA_PRIM_LINES;
      } else {
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
      }
   }

   /* TODO: Try to reduce draw overhead of this */
   hk_handle_passthrough_gs(cmd, draw);

   /* The hardware tessellator's variant is per draw: relink when it changes */
   bool hw_tess = hk_tess_use_hw(cmd, draw);
   if (gfx->tess.hw != hw_tess) {
      gfx->tess.hw = hw_tess;
      gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   }

   /* So is the vertex shader's */
   bool merged = hk_tess_merges(cmd);
   if (gfx->tess.merged != merged) {
      gfx->tess.merged = merged;
      gfx->shaders_dirty |= BITFIELD_BIT(MESA_SHADER_VERTEX);
   }

   hk_flush_shaders(cmd);

   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   if (draw->restart || gfx->shaders[MESA_SHADER_GEOMETRY])
      hk_flush_index(cmd, cs);

   hk_flush_dynamic_state(cmd, cs, draw_id, draw);

   cs->app_draws |= !cmd->in_meta;

   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   cs->cr.vertex_stores |=
      gfx->xfb_enabled || (hw_vs && hw_vs->b.info.writes_memory);

   struct hk_shader *fs = hk_main_fs_variant(gfx->shaders[MESA_SHADER_FRAGMENT]);
   if (fs) {
      cs->fs_stores |= fs->info.fs.writes_memory;
      cs->fs_input_attachments |= fs->info.fs.reads_input_attachments;
      cs->fs_images |= fs->info.fs.accesses_images;
   }

   /* Only a plain vertex shader's accesses are followed */
   if (!cs->cr.vertex_images) {
      struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];

      cs->cr.vertex_images =
         !vs || hw_vs != &vs->variants[HK_VS_VARIANT_HW] ||
         gfx->shaders[MESA_SHADER_TESS_CTRL] ||
         gfx->shaders[MESA_SHADER_TESS_EVAL] ||
         gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_TASK] ||
         gfx->shaders[MESA_SHADER_MESH] || hw_vs->info.vs.accesses_images;
   }

   return cs;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                          VkDeviceSize offset, VkDeviceSize size,
                          VkIndexType indexType)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);

   cmd->state.gfx.index = (struct hk_index_buffer_state){
      .buffer = hk_buffer_addr_range(buffer, offset, size, true),
      .size = agx_translate_index_size(vk_index_type_to_bytes(indexType)),
   };
}

void
hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                          struct hk_addr_range addr_range)
{
   struct hk_addr_range *vb = &cmd->state.gfx.vb[vb_idx];

   /* Applications bind the same buffers again between draws */
   if (vb->addr == addr_range.addr && vb->range == addr_range.range)
      return;

   *vb = addr_range;
   cmd->state.gfx.dirty |= HK_DIRTY_VB;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                         uint32_t bindingCount, const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets,
                         const VkDeviceSize *pSizes,
                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (pStrides) {
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount,
                                        pStrides);
   }

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(hk_buffer, buffer, pBuffers[i]);
      uint32_t idx = firstBinding + i;

      uint64_t size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;
      const struct hk_addr_range addr_range =
         hk_buffer_addr_range(buffer, pOffsets[i], size, true);

      hk_cmd_bind_vertex_buffer(cmd, idx, addr_range);
   }
}

static bool
hk_set_view_index(struct hk_cmd_buffer *cmd, uint32_t view_idx)
{
   if (cmd->state.gfx.render.view_mask) {
      cmd->state.gfx.descriptors.root.draw.view_index = view_idx;
      cmd->state.gfx.descriptors.root_dirty = true;
   }

   return true;
}

/*
 * Iterator macro to duplicate a draw for each enabled view (when multiview is
 * enabled, else always view 0). Along with hk_lower_multiview, this forms the
 * world's worst multiview lowering.
 */
#define hk_foreach_view(cmd)                                                   \
   u_foreach_bit(view_idx, cmd->state.gfx.render.view_mask ?: 1)               \
      if (hk_set_view_index(cmd, view_idx))

static void
hk_ia_update(struct hk_cmd_buffer *cmd, struct agx_draw draw,
             uint64_t ia_vertices, uint64_t ia_prims, uint64_t vs_invocations,
             uint64_t c_prims, uint64_t c_inv)
{
   perf_debug(cmd, "Input assembly counters");

   uint64_t draw_ptr;
   if (agx_is_indirect(draw.b)) {
      draw_ptr = draw.b.ptr;
   } else {
      uint32_t desc[] = {draw.b.count[0], draw.b.count[1], 0};
      draw_ptr = hk_pool_upload(cmd, &desc, sizeof(desc), 4);
   }

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

   bool geom = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
   bool tess = cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL];

   /* Clipper counters depend on geom/tess outputs and must be written with the
    * geom/tess output. They are updated as IA counters only when geom/tess is
    * not used.
    */
   if (geom || tess) {
      c_prims = 0;
      c_inv = 0;
   }

   uint32_t patch_size = dyn->ts.patch_control_points;

   if (draw.restart) {
      uint32_t index_size_B = agx_index_size_to_B(draw.index_size);

      libagx_increment_ia_restart(
         cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX, ia_vertices, ia_prims,
         vs_invocations, c_prims, c_inv, draw_ptr, draw.index_buffer,
         agx_draw_index_range_el(draw), dyn->ia.primitive_restart_index,
         index_size_B, prim, patch_size);
   } else {
      libagx_increment_ia(cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX,
                          ia_vertices, ia_prims, vs_invocations, c_prims, c_inv,
                          draw_ptr, prim, patch_size);
   }
}

/*
 * A multi-draw's input assembly counters, which hk_draw would count with a
 * launch and a barrier a draw (hk_ia_update), in one launch over its n draws'
 * arguments, stride_B apart: the first *count of them when count is set, none
 * when predicated is set and conditional rendering's predicate fails (for
 * arguments hk_predicate_args has not zeroed). The draws' first words are
 * those of a VkDrawIndirectCommand or a VkDrawIndexedIndirectCommand. Returns
 * whether hk_draw is to skip its own (set in cmd->state.gfx.ia_batched until
 * the multi-draw ends): false when no counter is enabled.
 */
bool
hk_ia_update_multi(struct hk_cmd_buffer *cmd, uint64_t draws, uint32_t stride_B,
                   uint64_t count, uint32_t n, bool indexed, bool predicated)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   uint64_t ia_vertices = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT);
   uint64_t ia_prims = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT);
   uint64_t vs_invocations = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT);
   uint64_t c_inv = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT);
   uint64_t c_prims = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT);

   if (!(hk_stat_enabled(ia_vertices) || hk_stat_enabled(ia_prims) ||
         hk_stat_enabled(vs_invocations) || hk_stat_enabled(c_inv) ||
         hk_stat_enabled(c_prims)))
      return false;

   if (n == 0)
      return true;

   perf_debug(cmd, "Input assembly counters, %u draws", n);

   bool geom = gfx->shaders[MESA_SHADER_GEOMETRY];
   bool tess = gfx->shaders[MESA_SHADER_TESS_EVAL];

   /* hk_draw counts nothing for a draw it drops */
   if (tess && HK_PERF(dev, NOTESS))
      return true;

   /* As hk_ia_update: the clipper's counters go with the geometry or
    * tessellation output */
   if (geom || tess) {
      c_prims = 0;
      c_inv = 0;
   }

   /* A disabled counter is not added to at all (hk_ia_update's kernels write
    * the scratch page) */
   uint64_t *stats[] = {&ia_vertices, &ia_prims, &vs_invocations, &c_inv,
                        &c_prims};
   for (unsigned i = 0; i < ARRAY_SIZE(stats); i++) {
      if (!hk_stat_enabled(*stats[i]))
         *stats[i] = 0;
   }

   enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);
   uint32_t patch_size = dyn->ts.patch_control_points;
   uint32_t views = util_bitcount(gfx->render.view_mask ?: 1);
   uint64_t cond = predicated ? cmd->state.cond.addr : 0;
   assert(stride_B % 4 == 0);

   if (indexed && dyn->ia.primitive_restart_enable) {
      /* hk_draw's index buffer, hk_needs_index_robustness's zero page for an
       * empty one */
      struct hk_addr_range ib = gfx->index.buffer;
      if (ib.range == 0) {
         ib.addr = AGX_ZERO_PAGE_ADDRESS;
         ib.range = 4;
      }

      uint32_t groups = MIN2(n, 4096);

      libagx_increment_ia_restart_multi(
         cmd, agx_1d(32 * groups), AGX_BARRIER_ALL | AGX_PREGFX, ia_vertices,
         ia_prims, vs_invocations, c_prims, c_inv, draws, stride_B / 4, count,
         cond, cmd->state.cond.inverted, n, groups, views, ib.addr,
         agx_index_range_el(ib.range, gfx->index.size),
         dyn->ia.primitive_restart_index, agx_index_size_to_B(gfx->index.size),
         prim, patch_size);
   } else {
      /* A thread a draw, up to 256 workgroups */
      uint32_t threads = n < 1024 * 256 ? ALIGN_POT(n, 1024) : 1024 * 256;

      libagx_increment_ia_multi(
         cmd, agx_1d(threads), AGX_BARRIER_ALL | AGX_PREGFX, ia_vertices,
         ia_prims, vs_invocations, c_prims, c_inv, draws, stride_B / 4, count,
         cond, cmd->state.cond.inverted, n, threads, views, prim, patch_size);
   }

   return true;
}

/*
 * A draw on G15's hardware tessellator, as Apple's drawPatches emits it
 * (HWTessellationContext<G15>::drawPatches, AGXMetalG15X 27.2): a VDM state
 * update with the tessellation word and the factor scale, then the Tessellate
 * block. Its header is Apple's direct one whole, the per-bit meaning being
 * inferred (cmdbuf.xml).
 *
 * The draw's instances are unrolled into one run of patches, instance-major
 * as the TCS output and the factor buffer: one instance, the levels stepped
 * per patch, base patch and instance 0. A TES has no instance index to lose,
 * and the patch ID needs no instance stride or base.
 *
 * The winding bit set gives the software tessellator's order, on which the
 * cull state flips the front face for counter-clockwise and lower-left-origin
 * domains on both paths (hk_flush_ppp_state): clear, the 48
 * dEQP-VK.tessellation.winding cases fail, set they pass. The bit is named
 * after Metal's winding, whose y-up NDC reads the other way round in Vulkan's
 * y-down framebuffer (inferred).
 */
#define HK_VDM_TESSELLATE_DIRECT_G15 0xB2F00C00

static uint32_t *
hk_vdm_tessellate(struct hk_cmd_buffer *cmd, uint32_t *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   uint64_t factors = gfx->tess.hw_factors;
   enum gl_tess_spacing spacing = gfx->tess.info.spacing;

   assert(dev->dev.params.gpu_generation >= 15);

   agx_push(out, VDM_STATE, cfg) {
      cfg.tessellation_present = true;
      cfg.tessellation_scale_present = true;
   }

   agx_push(out, VDM_STATE_TESSELLATION, cfg) {
      cfg.step_function = AGX_STEP_FUNCTION_PER_PATCH;
      cfg.factor_type = HK_PERF(dev, HWTESS32) ? AGX_FACTOR_TYPE_FP32
                                               : AGX_FACTOR_TYPE_FP16;
      cfg.patch_type = gfx->tess.info.mode == TESS_PRIMITIVE_QUADS
                          ? AGX_PATCH_TYPE_QUADS
                          : AGX_PATCH_TYPE_TRIANGLES;
      cfg.unknown_21 = true;
      cfg.counterclockwise_winding = true;

      /* As hk_upload_tess_params's for the software tessellator. The level
       * cap is maxTessellationGenerationLevel, one less for fractional odd,
       * as Apple's encoding of Metal's 64.
       */
      if (spacing == TESS_SPACING_EQUAL) {
         cfg.partition_mode = AGX_PARTITION_MODE_INTEGER;
         cfg.max_tess_factor = 64;
      } else if (spacing == TESS_SPACING_FRACTIONAL_ODD) {
         cfg.partition_mode = AGX_PARTITION_MODE_FRACTIONAL_ODD;
         cfg.max_tess_factor = 63;
      } else {
         cfg.partition_mode = AGX_PARTITION_MODE_FRACTIONAL_EVEN;
         cfg.max_tess_factor = 64;
      }
   }

   /* Always applied: 1.0 */
   agx_push(out, VDM_STATE_TESSELLATION_SCALE, cfg) {
      cfg.scale = 1.0f;
   }

   *(out++) = HK_VDM_TESSELLATE_DIRECT_G15 | ((factors >> 32) & 0xff);

   agx_push(out, VDM_TESSELLATE_FACTOR_BUFFER, cfg) {
      cfg.factor_buffer_lo = factors;
   }

   agx_push(out, VDM_TESSELLATE_PATCH_COUNT, cfg) {
      cfg.patch_count = gfx->tess.hw_patches;
   }

   agx_push(out, VDM_TESSELLATE_INSTANCE_COUNT, cfg) {
      cfg.instance_count = 1;
   }

   agx_push(out, VDM_TESSELLATE_BASE, cfg) {
      cfg.base_patch = 0;
      cfg.base_instance = 0;
   }

   agx_push(out, VDM_TESSELLATE_INSTANCE_STRIDE, cfg) {
      cfg.instance_stride = 0;
   }

   agx_push(out, VDM_TESSELLATE_FACTOR_BUFFER_SIZE, cfg) {
      cfg.size_words = DIV_ROUND_UP(gfx->tess.hw_factors_size_B, 4);
   }

   agx_push(out, VDM_TESSELLATE_FACTOR_BUFFER_TOP, cfg) {
      cfg.factor_buffer_top = factors >> 40;
   }

   return out;
}

/* HK_G15_VDMCALL (experimental): a direct draw's VDM words, its state's
 * from hk_flush_gfx_state's to its draw's, move into a sub-stream that ends in
 * a return and that the render stream calls, as Apple's indirect command
 * buffers are (RenderContext<G15>::executeCommandsInBufferCommon,
 * AGXMetalG15X_M1_272 0x24c3eeeac): the call 0x900000hh, VA[31:0], the return
 * 0x28000000. The words are the in-stream ones, moved. */
static void
hk_g15_vdm_call(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint8_t *start = cs->draw_start, *end = cs->current;

   cs->draw_start = NULL;
   if (!start || start >= end)
      return;

   /* The return, then room for the VDM's overread (hk_ensure_cs_has_space) */
   size_t size = end - start;
   struct agx_ptr sub =
      hk_pool_alloc(cmd, size + AGX_VDM_BARRIER_LENGTH + 0x800, 256);
   if (!sub.cpu)
      return;

   memcpy(sub.cpu, start, size);
   agx_vdm_return((uint32_t *)((uint8_t *)sub.cpu + size));

   cs->current =
      agx_vdm_call((uint32_t *)start, agx_vdm_va(&dev->dev, sub.gpu));

   /* After the return the hardware holds the sub-stream's vertex state: the
    * next draw emits its own, as a GPU-written sub-stream's will need */
   cmd->state.gfx.dirty |= HK_DIRTY_VARYINGS;
}

/* Whether every count of a direct draw whose vertex stages run as compute fits
 * (LIBAGX_MAX_UNROLLED). A hardware vertex stage takes any draw.
 */
static bool
hk_unrolled_draw_fits(struct hk_cmd_buffer *cmd, const struct agx_draw *draw)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   bool tess = gfx->shaders[MESA_SHADER_TESS_EVAL];

   if (!tess && !gs)
      return true;

   uint64_t verts = (uint64_t)draw->b.count[0] * draw->b.count[1];
   if (verts > LIBAGX_MAX_UNROLLED)
      return false;

   if (tess) {
      struct hk_shader *tcs =
         hk_only_variant(gfx->shaders[MESA_SHADER_TESS_CTRL]);
      uint32_t in = cmd->vk.dynamic_graphics_state.ts.patch_control_points;

      return verts / MAX2(in, 1) * tcs->info.tess.tcs_output_patch_size <=
             LIBAGX_MAX_UNROLLED;
   }

   const struct poly_gs_info *gsi = &hk_count_gs_variant(gs)->info.gs;
   if (gsi->shape != POLY_GS_SHAPE_DYNAMIC_INDEXED)
      return true;

   /* The index buffer the shader writes, 4 bytes an index */
   uint64_t prims = (uint64_t)u_decomposed_prims_for_vertices(
                       hk_gs_in_prim(cmd), draw->b.count[0]) *
                    draw->b.count[1];
   return prims * gsi->max_indices <= UINT32_MAX / 4;
}

void
hk_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id, struct agx_draw *draw_)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* Filter trivial draws so we don't need to worry about null index buffers */
   if (!agx_is_indirect(draw_->b) &&
       (draw_->b.count[0] == 0 || draw_->b.count[1] == 0))
      return;

   /* Too large a draw for its vertex stages' buffers is out of memory */
   if (!agx_is_indirect(draw_->b) && !hk_unrolled_draw_fits(cmd, draw_)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   draw_->restart = dyn->ia.primitive_restart_enable && draw_->indexed;
   draw_->index_size = cmd->state.gfx.index.size;

   uint64_t stat_ia_verts = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT);

   uint64_t stat_ia_prims = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT);

   uint64_t stat_vs_inv = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT);

   uint64_t stat_c_inv = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT);

   uint64_t stat_c_prims = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT);

   bool ia_stats = hk_stat_enabled(stat_ia_verts) ||
                   hk_stat_enabled(stat_ia_prims) ||
                   hk_stat_enabled(stat_vs_inv) ||
                   hk_stat_enabled(stat_c_inv) || hk_stat_enabled(stat_c_prims);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_foreach_view(cmd) {
      struct agx_draw view_draw, *draw = draw_;

      if (cmd->state.gfx.render.view_mask) {
         view_draw = *draw_;
         draw = &view_draw;
      }

      struct hk_cs *cs = hk_flush_gfx_state(cmd, draw_id, draw);
      /* If we failed to allocate a control stream, we've already lost the
       * device. Just drop the draw so we don't crash.
       */
      if (!cs)
         return;

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      bool geom = cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
      bool tess = cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL];
      bool dgc_index = cmd->state.gfx.dgc.index_token && !geom && !tess;
      bool needs_idx_robust =
         !dgc_index && hk_needs_index_robustness(cmd, draw);
      bool adj = mesa_prim_has_adjacency(
         vk_topology_to_mesa(dyn->ia.primitive_topology));
      adj &= !geom;
      needs_idx_robust &= !adj;

      struct hk_cs *ccs = NULL;
      uint8_t *out = cs->current;
      assert(cs->current + 0x1000 < cs->end);

      if (tess && HK_PERF(dev, NOTESS))
         continue;

      cs->stats.calls++;

      if (geom || tess) {
         ccs =
            hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
         if (!ccs)
            return;
      }

      if (ia_stats && !cmd->state.gfx.ia_batched) {
         hk_ia_update(cmd, *draw, stat_ia_verts, stat_ia_prims, stat_vs_inv,
                      stat_c_prims, stat_c_inv);
      }

      if (tess) {
         *draw = hk_launch_tess(cmd, ccs, *draw, geom ? 0 : stat_c_prims,
                               geom ? 0 : stat_c_inv);
      }

      if (geom) {
         *draw = hk_launch_gs_prerast(cmd, ccs, *draw);
      }

      if (adj) {
         assert(!geom && "geometry shaders handle adj directly");
         enum mesa_prim prim = vk_topology_to_mesa(dyn->ia.primitive_topology);

         bool unrolled = draw->restart;

         if (draw->restart) {
            *draw = hk_draw_without_restart(cmd, *draw, 1);
            prim = u_decomposed_prim(prim);
         }

         if (agx_is_indirect(draw->b)) {
            const size_t size = sizeof(VkDrawIndexedIndirectCommand);
            static_assert(sizeof(VkDrawIndexedIndirectCommand) >
                             sizeof(VkDrawIndirectCommand),
                          "allocation size is conservative");

            uint64_t out_draw = hk_pool_alloc(cmd, size, 4).gpu;
            struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

            libagx_draw_without_adj(
               cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, out_draw,
               draw->b.ptr, desc->root.draw.vertex_params, draw->index_buffer,
               draw->indexed ? agx_draw_index_range_el(*draw) : 0,
               draw->indexed ? agx_index_size_to_B(draw->index_size) : 0, prim,
               dgc_index ? cmd->state.gfx.dgc.index_addr : 0,
               cmd->state.gfx.dgc.index_dx, unrolled);

            *draw = agx_draw_indirect(out_draw);
         } else {
            unsigned count = libagx_remap_adj_count(draw->b.count[0], prim);

            *draw = (struct agx_draw){
               .b = agx_3d(count, draw->b.count[1], 1),
            };
         }
      }

      enum agx_primitive topology = cmd->state.gfx.topology;
      if (needs_idx_robust) {
         assert(!geom && !tess && !adj);
         perf_debug(cmd, "lowering robust index buffer");

         cs->current = out;

         *draw = hk_draw_as_indexed_indirect(cmd, *draw);

         size_t size_B = libagx_draw_robust_index_vdm_size(dev->dev.chip);
         uint64_t target = hk_cs_alloc_for_indirect(cs, size_B);

         if (cmd->state.gfx.robust) {
            hk_robust_batch_add(cmd, target, *draw, topology);
         } else {
            libagx_draw_robust_index(
               cmd, agx_1d(32), AGX_PREGFX, target, hk_heap(cmd), draw->b.ptr,
               draw->index_buffer, draw->index_buffer_range_B, draw->restart,
               topology, dev->dev.chip, draw->index_size);
         }
      } else if (dgc_index && !adj) {
         /* hk_dgc_vdm's words */
         size_t size_B =
            hk_index_robust(dev)
               ? libagx_dgc_vdm_robust_size(dev->dev.chip, draw->restart)
               : libagx_dgc_vdm_size(dev->dev.chip, draw->restart);
         struct libagx_dgc_vdm vdm = {
            .target = hk_cs_alloc_for_indirect(cs, size_B),
            .args = draw->b.ptr,
            .sequence = cmd->state.gfx.dgc.sequence,
            .topology = topology,
         };

         util_dynarray_append(cmd->state.gfx.dgc.vdm, vdm);
      } else if (tess && cmd->state.gfx.tess.hw) {
         cs->current = (void *)hk_vdm_tessellate(cmd, (uint32_t *)out);
      } else {
         cs->current = (void *)agx_vdm_draw((uint32_t *)out, dev->dev.chip,
                                            *draw, topology);

         /* The call is the render's command, counted below */
         if (hk_g15_vdmcall() && dev->dev.params.gpu_generation >= 15 &&
             !geom && !tess && !agx_is_indirect(draw->b))
            hk_g15_vdm_call(cmd, cs);
      }

      cs->stats.cmds++;
   }
}

/*
 * VK_EXT_conditional_rendering: a kernel copies n commands' arguments of the
 * given words from in, stride_B apart, packed at the address returned, each
 * zeroed if the predicate fails or, with a count, past *count. A draw's run
 * before the render pass's graphics, a dispatch's in the compute stream. The
 * predicate is read at each command, which the extension allows.
 */
uint64_t
hk_predicate_args(struct hk_cmd_buffer *cmd, uint64_t in, uint64_t count,
                  uint32_t n, uint32_t stride_B, uint32_t words, bool gfx)
{
   uint64_t out = hk_pool_alloc(cmd, (uint64_t)n * words * 4, 4).gpu;

   libagx_predicate_indirect(
      cmd, agx_1d(n), gfx ? AGX_BARRIER_ALL | AGX_PREGFX : AGX_BARRIER_ALL, out,
      in, count, cmd->state.cond.addr, cmd->state.cond.inverted, stride_B / 4,
      words);
   return out;
}

/* A direct command's arguments under conditional rendering */
static uint64_t
hk_predicate_direct(struct hk_cmd_buffer *cmd, const void *data, size_t size_B,
                    uint32_t n, bool gfx)
{
   uint64_t in = hk_pool_upload(cmd, data, size_B * n, 4);
   return hk_predicate_args(cmd, in, 0, n, size_B, size_B / 4, gfx);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct agx_draw draw;

   if (vertexCount == 0 || instanceCount == 0)
      return;

   if (HK_TEST_INDIRECTS || cmd->state.cond.addr) {
      uint32_t data[] = {
         vertexCount,
         instanceCount,
         firstVertex,
         firstInstance,
      };

      if (cmd->state.cond.addr)
         draw = agx_draw_indirect(
            hk_predicate_direct(cmd, data, sizeof(data), 1, true));
      else
         draw = agx_draw_indirect(hk_pool_upload(cmd, data, sizeof(data), 4));
   } else {
      draw = (struct agx_draw){
         .b = agx_3d(vertexCount, instanceCount, 1),
         .start = firstVertex,
         .start_instance = firstInstance,
      };
   }

   hk_draw(cmd, 0, &draw);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount, uint32_t firstInstance,
                   uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (cmd->state.cond.addr && drawCount && instanceCount) {
      VkDrawIndirectCommand *data =
         malloc(sizeof(VkDrawIndirectCommand) * drawCount);
      if (!data) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      for (unsigned i = 0; i < drawCount; ++i) {
         data[i] = (VkDrawIndirectCommand){
            .vertexCount = pVertexInfo->vertexCount,
            .instanceCount = instanceCount,
            .firstVertex = pVertexInfo->firstVertex,
            .firstInstance = firstInstance,
         };
         pVertexInfo = ((void *)pVertexInfo) + stride;
      }

      uint64_t args =
         hk_predicate_direct(cmd, data, sizeof(*data), drawCount, true);
      free(data);

      for (unsigned i = 0; i < drawCount; ++i) {
         struct agx_draw draw = agx_draw_indirect(args + sizeof(*data) * i);

         hk_draw(cmd, i, &draw);
      }

      return;
   }

   for (unsigned i = 0; i < drawCount; ++i) {
      struct agx_draw draw = {
         .b = agx_3d(pVertexInfo->vertexCount, instanceCount, 1),
         .start = pVertexInfo->firstVertex,
         .start_instance = firstInstance,
      };

      hk_draw(cmd, i, &draw);
      pVertexInfo = ((void *)pVertexInfo) + stride;
   }
}

static void
hk_draw_indexed(VkCommandBuffer commandBuffer, uint32_t draw_id,
                uint32_t indexCount, uint32_t instanceCount,
                uint32_t firstIndex, int32_t vertexOffset,
                uint32_t firstInstance)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct agx_draw draw;
   struct hk_addr_range buf = cmd->state.gfx.index.buffer;

   if (cmd->state.cond.addr) {
      if (indexCount == 0 || instanceCount == 0)
         return;

      uint32_t data[] = {
         indexCount, instanceCount, firstIndex, vertexOffset, firstInstance,
      };
      uint64_t addr = hk_predicate_direct(cmd, data, sizeof(data), 1, true);

      draw = agx_draw_indexed_indirect(addr, buf.addr, buf.range, 0, 0);
   } else if (HK_TEST_INDIRECTS && draw_id == 0) {
      uint32_t data[] = {
         indexCount, instanceCount, firstIndex, vertexOffset, firstInstance,
      };
      uint64_t addr = hk_pool_upload(cmd, data, sizeof(data), 4);

      draw = agx_draw_indexed_indirect(addr, buf.addr, buf.range, 0, 0);
   } else {
      draw =
         agx_draw_indexed(indexCount, instanceCount, firstIndex, vertexOffset,
                          firstInstance, buf.addr, buf.range, 0, 0);
   }

   hk_draw(cmd, draw_id, &draw);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   hk_draw_indexed(commandBuffer, 0, indexCount, instanceCount, firstIndex,
                   vertexOffset, firstInstance);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount, uint32_t firstInstance,
                          uint32_t stride, const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (cmd->state.cond.addr && drawCount && instanceCount) {
      VkDrawIndexedIndirectCommand *data =
         malloc(sizeof(VkDrawIndexedIndirectCommand) * drawCount);
      if (!data) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      for (unsigned i = 0; i < drawCount; ++i) {
         data[i] = (VkDrawIndexedIndirectCommand){
            .indexCount = pIndexInfo->indexCount,
            .instanceCount = instanceCount,
            .firstIndex = pIndexInfo->firstIndex,
            .vertexOffset = pVertexOffset != NULL ? *pVertexOffset
                                                  : pIndexInfo->vertexOffset,
            .firstInstance = firstInstance,
         };
         pIndexInfo = ((void *)pIndexInfo) + stride;
      }

      uint64_t args =
         hk_predicate_direct(cmd, data, sizeof(*data), drawCount, true);
      free(data);

      struct hk_addr_range buf = cmd->state.gfx.index.buffer;
      for (unsigned i = 0; i < drawCount; ++i) {
         struct agx_draw draw = agx_draw_indexed_indirect(
            args + sizeof(*data) * i, buf.addr, buf.range, 0, 0);

         hk_draw(cmd, i, &draw);
      }

      return;
   }

   for (unsigned i = 0; i < drawCount; ++i) {
      const uint32_t vertex_offset =
         pVertexOffset != NULL ? *pVertexOffset : pIndexInfo->vertexOffset;

      hk_draw_indexed(commandBuffer, i, pIndexInfo->indexCount, instanceCount,
                      pIndexInfo->firstIndex, vertex_offset, firstInstance);

      pIndexInfo = ((void *)pIndexInfo) + stride;
   }
}

/*
 * HK_G15_MDI (default on): a multi-draw's draws as one VDM call into records
 * a kernel writes before the pass (libagx_mdi_g15, libagx_dgc.h's struct
 * libagx_mdi), as Apple's indirect command buffers run (gpu-mdi.md's Q3).
 * The state is flushed once, as for the first draw; a vertex program that
 * reads its draw's parameters gets a shared entry program for the flush
 * (hk_g15_shared) and a stub a draw, branching to it. Returns false where the
 * draws take the CPU's loop: the flush it may have done leaves the stream as
 * any draw's would.
 *
 * Memory per call: (draw_count + 1) records (64 B with a stub, the index list
 * alone without) plus 0x800 B, and draw_count 64 B stubs in the USC pool.
 */

/* What keeps a multi-draw from one call before the flush: the rest of
 * gpu-mdi.md's eligibility follows it (hk_g15_mdi) */
static const char *
hk_g15_mdi_ineligible(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (!gfx->shaders[MESA_SHADER_VERTEX])
      return "no vertex shader";

   if (gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_MESH])
      return "tessellation, geometry or mesh";

   if (gfx->xfb_enabled)
      return "transform feedback";

   if (mesa_prim_has_adjacency(vk_topology_to_mesa(dyn->ia.primitive_topology)))
      return "adjacency";

   /* Each view flushes its own state (hk_foreach_view): a call a view is not
    * written yet */
   if (gfx->render.view_mask)
      return "multiview";

   if (gfx->dgc.vdm)
      return "generated commands";

   return NULL;
}

static bool
hk_g15_mdi(struct hk_cmd_buffer *cmd, uint64_t args, uint32_t stride_B,
           uint64_t count, uint32_t draw_count, bool indexed)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_g15_stub *st = &gfx->g15_stub;
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   if (!hk_g15_mdi_mode() || dev->dev.params.gpu_generation < 15 || !draw_count)
      return false;

   if (hk_g15_mdi_ineligible(cmd))
      return false;

   /* hk_draw's: the restart and index size are the state's */
   struct hk_addr_range buf = gfx->index.buffer;
   struct agx_draw draw =
      indexed ? agx_draw_indexed_indirect(args, buf.addr, buf.range, 0, 0)
              : agx_draw_indirect(args);
   draw.restart = dyn->ia.primitive_restart_enable && draw.indexed;
   draw.index_size = gfx->index.size;

   struct hk_cs *cs = hk_flush_gfx_state(cmd, 0, &draw);

   /* The device is lost: dropped, as hk_draw drops a draw */
   if (!cs)
      return true;

   /* What the flush settles: the linked vertex program, a passthrough
    * geometry shader */
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_VERTEX];

   if (hw_vs != &vs->variants[HK_VS_VARIANT_HW] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || linked->sw_indexing)
      return false;

   /* The zero page for an empty index buffer, as hk_draw has it */
   bool robust = hk_needs_index_robustness(cmd, &draw);
   bool base_param = linked->b.uses_base_param;
   bool uses_draw_id = hw_vs->b.info.uses_draw_id;
   bool stub = base_param || uses_draw_id;

   struct libagx_mdi p = {
      .args = args,
      .count = count,
      .cond = cmd->state.cond.addr,
      .cond_inv = cmd->state.cond.inverted,
      .index_buffer = draw.indexed ? draw.index_buffer : 0,
      .index_buffer_range_B = draw.indexed ? draw.index_buffer_range_B : 0,
      .draw_count = draw_count,
      .stride_B = stride_B,
      .indexed = draw.indexed,
      .restart = draw.restart,
      .index_size = draw.index_size,
      .topology = gfx->topology,
      .chip = dev->dev.chip,
      .list_B = robust ? libagx_draw_robust_index_vdm_size(dev->dev.chip)
                       : agx_vdm_draw_size(dev->dev.chip, draw),
   };

   if (stub) {
      /* The shared entry program, for this flush's words */
      st->base_param = base_param;
      st->draw_id = uses_draw_id;

      if (!hk_g15_mdi_shared(cmd, hw_vs, linked))
         return false;

      /* The stub's template: its mov_imms of 0, their offsets */
      static const uint32_t zeros[LIBAGX_MDI_MAX_IMM] = {0};
      uint8_t stack[AGX_ESL_STUB_MAX];
      struct util_dynarray template;
      util_dynarray_init_from_stack(&template, stack, sizeof(stack));

      assert(st->nr_words <= LIBAGX_MDI_MAX_IMM);
      agx_esl_stub(&template, st->words, zeros, st->nr_words, st->tail,
                   st->tail_size, st->shared, p.imm_offset);

      assert(template.size <= sizeof(p.stub));
      memcpy(p.stub, template.data, template.size);
      p.stub_B = template.size;
      util_dynarray_fini(&template);

      /* In hk_usc_words' order of the words */
      if (base_param) {
         p.imm_value[p.nr_imm++] = LIBAGX_MDI_FIRST;
         p.imm_value[p.nr_imm++] = LIBAGX_MDI_BASE_INSTANCE;
      }

      if (uses_draw_id)
         p.imm_value[p.nr_imm++] = LIBAGX_MDI_DRAW_ID;

      assert(p.nr_imm == st->nr_words);
      p.nr_fields = agx3_mov_imm_fields(p.field_start, p.field_size,
                                        p.field_vpos, LIBAGX_MDI_MAX_FIELDS);

      /* The vertex state block, its word 1 the kernel's */
      uint8_t *end = hk_push_vs_state(cmd, (uint8_t *)p.vs_state, hw_vs, 0);
      p.vs_B = end - (uint8_t *)p.vs_state;
      p.vs_word1_B =
         AGX_VDM_STATE_LENGTH + AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH;
      p.record_B = 64;
      assert(p.vs_B <= sizeof(p.vs_state) && p.vs_B + p.list_B <= p.record_B);
   } else {
      p.record_B = p.list_B;
   }

   uint64_t slots = (uint64_t)draw_count + 1;
   uint64_t records_B = slots * p.record_B + 0x800;
   uint64_t stubs_B = (uint64_t)draw_count * LIBAGX_MDI_STUB_B;

   if (records_B > UINT32_MAX || stubs_B > UINT32_MAX)
      return false;

   struct agx_ptr records = hk_pool_alloc(cmd, records_B, 256);
   struct agx_ptr stubs = {0};
   if (stub)
      stubs = hk_pool_usc_alloc(cmd, stubs_B, 64);

   /* Out of memory: the command buffer has its error */
   if (!records.cpu || (stub && !stubs.cpu))
      return true;

   /* The draws' input assembly counters, one launch: the records count none
    * (the arguments as the kernel reads them, its count and predicate) */
   hk_ia_update_multi(cmd, args, stride_B, count, draw_count, draw.indexed,
                      true);

   p.records = records.gpu;
   p.stubs = stubs.gpu;

   /* A return in the first slot, for a kernel that does not run (no G15
    * build): its first thread writes there */
   agx_vdm_return(records.cpu);

   uint64_t params = hk_pool_upload(cmd, &p, sizeof(p), 8);

   if (robust) {
      /* 32 threads a slot, which a launch counts in 32 bits */
      const uint32_t max_slots = 1u << 26;

      for (uint64_t first = 0; first < slots; first += max_slots) {
         uint32_t n = MIN2(slots - first, max_slots);

         libagx_mdi_g15_robust(cmd, agx_1d(32 * n),
                               AGX_BARRIER_ALL | AGX_PREGFX, params,
                               hk_heap(cmd), first);
      }
   } else {
      libagx_mdi_g15(cmd, agx_1d(slots), AGX_BARRIER_ALL | AGX_PREGFX, params);
   }

   cs->current =
      agx_vdm_call((uint32_t *)cs->current, agx_vdm_va(&dev->dev, records.gpu));
   cs->stats.calls++;
   cs->stats.cmds++;

   /* After the return the hardware holds the last record's vertex state */
   gfx->dirty |= HK_DIRTY_VARYINGS;
   return true;
}

static void
hk_draw_indirect_inner(VkCommandBuffer commandBuffer, uint64_t base,
                       uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* From the Vulkan 1.3.238 spec:
    *
    *    VUID-vkCmdDrawIndirect-drawCount-00476
    *
    *    "If drawCount is greater than 1, stride must be a multiple of 4 and
    *    must be greater than or equal to sizeof(VkDrawIndirectCommand)"
    *
    * and
    *
    *    "If drawCount is less than or equal to one, stride is ignored."
    */
   if (drawCount > 1) {
      assert(stride % 4 == 0);
      assert(stride >= sizeof(VkDrawIndirectCommand));
   }

   /* The draws' input assembly counters: one launch */
   cmd->state.gfx.ia_batched =
      drawCount > 1 &&
      hk_ia_update_multi(cmd, base, stride, 0, drawCount, false, false);

   for (unsigned draw_id = 0; draw_id < drawCount; ++draw_id) {
      struct agx_draw draw =
         agx_draw_indirect(base + (uint64_t)stride * draw_id);

      hk_draw(cmd, draw_id, &draw);
   }

   cmd->state.gfx.ia_batched = false;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                   VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   uint64_t addr = hk_buffer_address_ro(buffer, offset);

   if (drawCount > 1 && hk_g15_mdi(cmd, addr, stride, 0, drawCount, false))
      return;

   if (cmd->state.cond.addr && drawCount) {
      addr = hk_predicate_args(cmd, addr, 0, drawCount, stride, 4, true);
      stride = sizeof(VkDrawIndirectCommand);
   }

   hk_draw_indirect_inner(commandBuffer, addr, drawCount, stride);
}

static void
hk_draw_indexed_indirect_inner(VkCommandBuffer commandBuffer, uint64_t buffer,
                               uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* From the Vulkan 1.3.238 spec:
    *
    *    VUID-vkCmdDrawIndexedIndirect-drawCount-00528
    *
    *    "If drawCount is greater than 1, stride must be a multiple of 4 and
    *    must be greater than or equal to
    * sizeof(VkDrawIndexedIndirectCommand)"
    *
    * and
    *
    *    "If drawCount is less than or equal to one, stride is ignored."
    */
   if (drawCount > 1) {
      assert(stride % 4 == 0);
      assert(stride >= sizeof(VkDrawIndexedIndirectCommand));
   }

   /* The draws' robust index kernels: one launch after the last */
   struct hk_robust_batch *robust =
      drawCount > 1 ? hk_robust_batch_begin(cmd) : NULL;

   /* and their input assembly counters: one launch */
   cmd->state.gfx.ia_batched =
      drawCount > 1 &&
      hk_ia_update_multi(cmd, buffer, stride, 0, drawCount, true, false);

   for (unsigned draw_id = 0; draw_id < drawCount; ++draw_id) {
      uint64_t addr = buffer + (uint64_t)stride * draw_id;
      struct hk_addr_range buf = cmd->state.gfx.index.buffer;

      struct agx_draw draw =
         agx_draw_indexed_indirect(addr, buf.addr, buf.range, 0, 0);

      hk_draw(cmd, draw_id, &draw);
   }

   cmd->state.gfx.ia_batched = false;
   hk_robust_batch_end(cmd, robust);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                          VkDeviceSize offset, uint32_t drawCount,
                          uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   uint64_t addr = hk_buffer_address_ro(buffer, offset);

   if (drawCount > 1 && hk_g15_mdi(cmd, addr, stride, 0, drawCount, true))
      return;

   if (cmd->state.cond.addr && drawCount) {
      addr = hk_predicate_args(cmd, addr, 0, drawCount, stride, 5, true);
      stride = sizeof(VkDrawIndexedIndirectCommand);
   }

   hk_draw_indexed_indirect_inner(commandBuffer, addr, drawCount, stride);
}

/* What bounds an indirect count draw: maxDrawCount may be any number, as the
 * count the GPU reads may not run past the buffer
 * (VUID-vkCmdDrawIndirectCount-countBuffer-02717), and memory is set aside for
 * each draw that may run */
static uint32_t
hk_max_draws(const struct hk_buffer *buffer, uint64_t offset, uint32_t stride_B,
             uint32_t args_B, uint32_t max_draws)
{
   if (offset + args_B > buffer->vk.size)
      return 0;

   uint64_t fit =
      (buffer->vk.size - offset - args_B) / MAX2(stride_B, args_B) + 1;

   return MIN2(max_draws, fit);
}

/*
 * To implement drawIndirectCount generically, we dispatch a compute kernel to
 * patch the indirect buffer and then we dispatch the predicated maxDrawCount
 * indirect draws.
 */
static void
hk_draw_indirect_count(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                       VkDeviceSize offset, VkBuffer countBuffer,
                       VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                       uint32_t stride, bool indexed)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(hk_buffer, count_buffer, countBuffer);

   perf_debug(cmd, "Draw indirect count");

   assert((stride % 4) == 0 && "aligned");

   size_t out_stride = sizeof(uint32_t) * (indexed ? 5 : 4);
   maxDrawCount =
      hk_max_draws(buffer, offset, stride, out_stride, maxDrawCount);
   if (maxDrawCount == 0)
      return;

   uint64_t in = hk_buffer_address_ro(buffer, offset);
   uint64_t count_addr = hk_buffer_address_ro(count_buffer, countBufferOffset);

   if (hk_g15_mdi(cmd, in, stride, count_addr, maxDrawCount, indexed))
      return;

   uint64_t patched = hk_pool_alloc(cmd, out_stride * maxDrawCount, 4).gpu;

   /* Out of memory: the command buffer has its error */
   if (!patched)
      return;

   libagx_predicate_indirect(
      cmd, agx_1d(maxDrawCount), AGX_BARRIER_ALL | AGX_PREGFX, patched, in,
      count_addr, cmd->state.cond.addr, cmd->state.cond.inverted, stride / 4,
      out_stride / 4);

   if (indexed) {
      hk_draw_indexed_indirect_inner(commandBuffer, patched, maxDrawCount,
                                     out_stride);
   } else {
      hk_draw_indirect_inner(commandBuffer, patched, maxDrawCount, out_stride);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirectCount(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                        VkDeviceSize offset, VkBuffer countBuffer,
                        VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                        uint32_t stride)
{
   hk_draw_indirect_count(commandBuffer, _buffer, offset, countBuffer,
                          countBufferOffset, maxDrawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                               VkDeviceSize offset, VkBuffer countBuffer,
                               VkDeviceSize countBufferOffset,
                               uint32_t maxDrawCount, uint32_t stride)
{
   hk_draw_indirect_count(commandBuffer, _buffer, offset, countBuffer,
                          countBufferOffset, maxDrawCount, stride, true);
}

static uint64_t
hk_mesh_stat(struct hk_cmd_buffer *cmd, VkQueryPipelineStatisticFlagBits stat)
{
   uint64_t addr = hk_pipeline_stat_addr(cmd, stat);
   return hk_stat_enabled(addr) ? addr : 0;
}

/*
 * The active queries a mesh draw counts, after its mesh stage. Its primitives
 * are those it rasterizes, its records' counts, which a primitive culled in
 * the shader (CullPrimitiveEXT) is among, as RADV counts them. They reach the
 * clipper too: the clipping statistics count them as hk_ia_update counts a
 * draw's input primitives, before clipping.
 */
static void
hk_mesh_queries(struct hk_cmd_buffer *cmd, uint64_t params, bool task,
                const struct poly_mesh_info *info)
{
   VkQueryPipelineStatisticFlagBits ts =
      VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT;

   uint64_t ts_inv = task ? hk_mesh_stat(cmd, ts) : 0;
   uint64_t ms_inv = hk_mesh_stat(
      cmd, VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT);
   uint64_t c_prims =
      hk_mesh_stat(cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT);
   uint64_t c_inv =
      hk_mesh_stat(cmd, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT);
   uint64_t prims = cmd->state.gfx.mesh_prims_query;

   if (!(ts_inv || ms_inv || c_prims || c_inv || prims))
      return;

   perf_debug(cmd, "Mesh draw queries");
   libagx_mesh_queries(cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX, params,
                       ts_inv, ms_inv, prims, c_prims, c_inv,
                       info->record_stride, info->max_primitives);
}

/* The mesh dispatch (mesh.md): G13's index list header with bit 28 */
#define HK_MESH_HW_DISPATCH 0x70000000

/* Metal's passthrough object program's threadgroup (mesh.md) */
#define HK_MESH_HW_PASSTHROUGH_THREADS 3

/*
 * G15: a mesh draw in the mesh hardware, after its state
 * (hk_emit_mesh_hw_state): the 7-word dispatch, as Metal's for a mesh
 * pipeline without an object function (HWGeometryPipelineContext::
 * drawMeshThreadgroups, AGXMetalG15X_M1_272 0x24c3f72dc): the object grid in
 * threads, then its threadgroup, a passthrough threadgroup of 3 threads. One
 * launches a grid of up to HK_MESH_HW_MAX_CHILDREN; a larger one takes
 * HK_MESH_HW_BOXES, and so does one that only the programs read, an indirect
 * draw's or a task shader's launches (hk_mesh_hw_one).
 */
static void
hk_draw_mesh_hw(struct hk_cmd_buffer *cmd, struct hk_cs *cs, bool one)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   uint32_t *out = cs->current;

   *(out++) = HK_MESH_HW_DISPATCH | (gfx->topology << 8);

   *(out++) = HK_MESH_HW_PASSTHROUGH_THREADS * (one ? 1 : HK_MESH_HW_BOXES);
   *(out++) = 1;
   *(out++) = 1;

   *(out++) = HK_MESH_HW_PASSTHROUGH_THREADS;
   *(out++) = 1;
   *(out++) = 1;

   cs->current = out;
   cs->stats.calls++;
   cs->stats.cmds++;
}

/* Whether one object threadgroup launches all of a draw's mesh workgroups,
 * known when it is recorded: by its grid, or with a task shader by the most
 * that each of its workgroups launches */
static bool
hk_mesh_hw_one(struct agx_grid grid, struct hk_shader *ts)
{
   if (agx_is_indirect(grid))
      return false;

   uint64_t total = (uint64_t)grid.count[0] * grid.count[1] * grid.count[2];
   if (!ts)
      return total <= HK_MESH_HW_MAX_CHILDREN;

   /* Their grid is rounded up to 1,024 by libagx_mesh_setup_hw_from_task */
   uint32_t launch = ts->info.mesh.max_launch;
   return launch != UINT32_MAX && total <= POLY_MAX_MESH_WORKGROUPS &&
          total * launch <= HK_MESH_HW_MAX_CHILDREN - 1023;
}

/*
 * Mesh draws run the task and mesh stages as compute before the render pass,
 * then rasterize the mesh workgroups' outputs (poly_nir_lower_mesh.c), or on
 * G15 run the mesh stage in the mesh hardware (hk_draw_mesh_hw), with the task
 * stage as compute still.
 */
void
hk_draw_mesh(struct hk_cmd_buffer *cmd, uint32_t draw_id, struct agx_grid grid)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   /* Filter trivial draws */
   if (!agx_is_indirect(grid) &&
       (grid.count[0] == 0 || grid.count[1] == 0 || grid.count[2] == 0))
      return;

   hk_foreach_view(cmd) {
      struct hk_cs *cs =
         hk_flush_gfx_state(cmd, draw_id, &(struct agx_draw){.b = grid});
      if (!cs)
         return;

      perf_debug(
         cmd, gfx->mesh_hw ? "Mesh draw in hardware" : "Mesh draw as compute");

      struct hk_api_shader *task = gfx->shaders[MESA_SHADER_TASK];
      struct hk_shader *ts = task ? hk_only_variant(task) : NULL;

      if (gfx->mesh_hw && !ts) {
         hk_draw_mesh_hw(cmd, cs, hk_mesh_hw_one(grid, NULL));
         continue;
      }

      struct hk_cs *ccs =
         hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
      if (!ccs)
         return;

      struct hk_shader *main =
         &gfx->shaders[MESA_SHADER_MESH]->variants[HK_MESH_VARIANT_MAIN];

      const struct poly_mesh_info *info = &main->info.mesh;
      uint64_t params = gfx->descriptors.root.draw.mesh_params;
      uint32_t wg[3];

      if (agx_is_indirect(grid)) {
         hk_mesh_workgroup(ts ?: main, wg);

         libagx_mesh_setup_indirect(
            cmd, agx_1d(1), AGX_BARRIER_ALL | AGX_PREGFX, params, hk_heap(cmd),
            grid.ptr, wg[0], wg[1], wg[2], info->record_stride,
            hk_mesh_draw_vertices(info), ts != NULL);
      }

      if (ts) {
         hk_mesh_workgroup(ts, wg);
         hk_dispatch_with_local_size(
            cmd, ccs, ts,
            agx_grid_indirect_local(
               params + offsetof(struct poly_mesh_params, task_grid)),
            agx_workgroup(wg[0], wg[1], wg[2]), true);

         if (gfx->mesh_hw) {
            libagx_mesh_setup_hw_from_task(
               cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX, params,
               params + offsetof(struct hk_mesh_hw_task_params, grid));

            hk_draw_mesh_hw(cmd, cs, hk_mesh_hw_one(grid, ts));
            continue;
         }

         hk_mesh_workgroup(main, wg);
         libagx_mesh_setup_from_task(
            cmd, agx_1d(1024), AGX_BARRIER_ALL | AGX_PREGFX, params,
            hk_heap(cmd), wg[0], wg[1], wg[2], info->record_stride,
            hk_mesh_draw_vertices(info));
      }

      hk_mesh_workgroup(main, wg);
      hk_dispatch_with_local_size(
         cmd, ccs, main,
         agx_grid_indirect_local(params +
                                 offsetof(struct poly_mesh_params, mesh_grid)),
         agx_workgroup(wg[0], wg[1], wg[2]), true);

      hk_mesh_queries(cmd, params, ts != NULL, info);

      struct agx_draw draw =
         agx_draw_indirect(params + offsetof(struct poly_mesh_params, draw));

      cs->stats.calls++;
      cs->current = (void *)agx_vdm_draw((uint32_t *)cs->current, dev->dev.chip,
                                         draw, gfx->topology);
      cs->stats.cmds++;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksEXT(VkCommandBuffer commandBuffer, uint32_t groupCountX,
                       uint32_t groupCountY, uint32_t groupCountZ)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (cmd->state.cond.addr) {
      if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
         return;

      VkDrawMeshTasksIndirectCommandEXT data = {groupCountX, groupCountY,
                                                groupCountZ};
      hk_draw_mesh(cmd, 0,
                   agx_grid_indirect(
                      hk_predicate_direct(cmd, &data, sizeof(data), 1, true)));
      return;
   }

   hk_draw_mesh(cmd, 0, agx_3d(groupCountX, groupCountY, groupCountZ));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksIndirectEXT(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                               VkDeviceSize offset, uint32_t drawCount,
                               uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   uint64_t base = hk_buffer_address_ro(buffer, offset);

   if (cmd->state.cond.addr && drawCount) {
      base = hk_predicate_args(cmd, base, 0, drawCount, stride, 3, true);
      stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
   }

   for (unsigned draw_id = 0; draw_id < drawCount; ++draw_id) {
      hk_draw_mesh(cmd, draw_id,
                   agx_grid_indirect(base + (uint64_t)stride * draw_id));
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer commandBuffer,
                                    VkBuffer _buffer, VkDeviceSize offset,
                                    VkBuffer countBuffer,
                                    VkDeviceSize countBufferOffset,
                                    uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(hk_buffer, count_buffer, countBuffer);

   perf_debug(cmd, "Draw mesh tasks indirect count");

   /* As hk_draw_indirect_count */
   size_t out_stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
   maxDrawCount =
      hk_max_draws(buffer, offset, stride, out_stride, maxDrawCount);
   if (maxDrawCount == 0)
      return;

   uint64_t patched = hk_pool_alloc(cmd, out_stride * maxDrawCount, 4).gpu;

   /* Out of memory: the command buffer has its error */
   if (!patched)
      return;

   uint64_t in = hk_buffer_address_ro(buffer, offset);
   uint64_t count_addr = hk_buffer_address_ro(count_buffer, countBufferOffset);

   libagx_predicate_indirect(
      cmd, agx_1d(maxDrawCount), AGX_BARRIER_ALL | AGX_PREGFX, patched, in,
      count_addr, cmd->state.cond.addr, cmd->state.cond.inverted, stride / 4,
      out_stride / 4);

   for (unsigned draw_id = 0; draw_id < maxDrawCount; ++draw_id) {
      hk_draw_mesh(cmd, draw_id,
                   agx_grid_indirect(patched + out_stride * draw_id));
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer,
                               uint32_t instanceCount, uint32_t firstInstance,
                               VkBuffer counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset, uint32_t vertexStride)
{
   UNREACHABLE("TODO");
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer,
                                      uint32_t firstBinding,
                                      uint32_t bindingCount,
                                      const VkBuffer *pBuffers,
                                      const VkDeviceSize *pOffsets,
                                      const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(hk_buffer, buffer, pBuffers[i]);
      uint32_t idx = firstBinding + i;
      uint64_t size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;

      gfx->xfb[idx] = hk_buffer_addr_range(buffer, pOffsets[i], size, false);
   }
}

static void
hk_begin_end_xfb(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                 uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                 const VkDeviceSize *pCounterBufferOffsets, bool begin)

{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   gfx->xfb_enabled = begin;

   /* If we haven't reserved XFB offsets yet for the command buffer, do so. */
   if (!gfx->xfb_offsets) {
      gfx->xfb_offsets = hk_pool_alloc(cmd, 4 * sizeof(uint32_t), 4).gpu;
   }

   struct libagx_xfb_counter_copy params = {};
   unsigned copies = 0;

   /* For CmdBeginTransformFeedbackEXT, we need to initialize everything */
   if (begin) {
      for (copies = 0; copies < 4; ++copies) {
         params.dest[copies] = gfx->xfb_offsets + copies * sizeof(uint32_t);
      }
   }

   if (pCounterBuffers == NULL)
      counterBufferCount = 0;

   for (unsigned i = 0; i < counterBufferCount; ++i) {
      if (pCounterBuffers[i] == VK_NULL_HANDLE)
         continue;

      VK_FROM_HANDLE(hk_buffer, buffer, pCounterBuffers[i]);

      uint64_t offset = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
      uint64_t cb_addr = hk_buffer_address_rw(buffer, offset);
      uint32_t cmd_idx = firstCounterBuffer + i;

      if (begin) {
         params.src[cmd_idx] = cb_addr;
      } else {
         params.dest[copies] = cb_addr;
         params.src[copies] = gfx->xfb_offsets + cmd_idx * sizeof(uint32_t);
         ++copies;
      }
   }

   if (begin)
      copies = 4;

   if (copies > 0) {
      perf_debug(cmd, "XFB counter copy");

      libagx_copy_xfb_counters(cmd, agx_1d(copies),
                               AGX_BARRIER_ALL | AGX_PREGFX,
                               hk_pool_upload(cmd, &params, sizeof(params), 8));
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                                uint32_t firstCounterBuffer,
                                uint32_t counterBufferCount,
                                const VkBuffer *pCounterBuffers,
                                const VkDeviceSize *pCounterBufferOffsets)
{
   hk_begin_end_xfb(commandBuffer, firstCounterBuffer, counterBufferCount,
                    pCounterBuffers, pCounterBufferOffsets, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                              uint32_t firstCounterBuffer,
                              uint32_t counterBufferCount,
                              const VkBuffer *pCounterBuffers,
                              const VkDeviceSize *pCounterBufferOffsets)
{
   hk_begin_end_xfb(commandBuffer, firstCounterBuffer, counterBufferCount,
                    pCounterBuffers, pCounterBufferOffsets, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginConditionalRenderingEXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, pConditionalRenderingBegin->buffer);

   /* Read where the GPU writes it, as hk_CmdDispatchIndirect does */
   cmd->state.cond.addr =
      hk_buffer_address(buffer, pConditionalRenderingBegin->offset, false);
   cmd->state.cond.inverted = pConditionalRenderingBegin->flags &
                              VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond.addr = 0;
}
