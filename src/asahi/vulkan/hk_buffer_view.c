/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_buffer_view.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_nir_lower_vbo.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"

#include "agx_helpers.h"
#include "agx_nir_texture.h"
#include "agx_pack.h"
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "vk_acceleration_structure.h"

VkFormatFeatureFlags2
hk_get_buffer_format_features(struct hk_physical_device *pdev,
                              VkFormat vk_format)
{
   VkFormatFeatureFlags2 features = 0;
   enum pipe_format p_format = hk_format_to_pipe_format(vk_format);

   /* VkFormatProperties: "If format is block-compressed [...] then
    * bufferFeatures must not support any features for the format."
    */
   if (p_format == PIPE_FORMAT_NONE || util_format_is_compressed(p_format))
      return 0;

   if (agx_vbo_supports_format(p_format) ||
       hk_vertex_format_64bit_words(p_format))
      features |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;

   if (ail_pixel_format[p_format].texturable &&
       !util_format_is_depth_or_stencil(p_format)) {

      features |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;

      /* RGB32 specially supported for uniform texel buffers only. */
      if (util_is_power_of_two_nonzero(util_format_get_blocksize(p_format))) {
         features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                     VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
      }

      if (p_format == PIPE_FORMAT_R32_UINT ||
          p_format == PIPE_FORMAT_R32_SINT ||
          (p_format == PIPE_FORMAT_R32_FLOAT &&
           pdev->dev.params.gpu_generation >= 15))
         features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   }

   if (pdev->vk.supported_extensions.KHR_acceleration_structure &&
       vk_acceleration_struct_vtx_format_supported(vk_format))
      features |=
         VK_FORMAT_FEATURE_2_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR;

   return features;
}

static void
buffer_view_swizzle(enum pipe_format format, uint8_t swizzle[4])
{
   /* Broadcast depth and stencil */
   bool zs = util_format_is_depth_or_stencil(format);
   assert(!util_format_is_depth_and_stencil(format) &&
          "separate stencil always used");

   for (unsigned c = 0; c < 4; ++c)
      swizzle[c] = zs ? 0 : util_format_description(format)->swizzle[c];
}

void
hk_pack_texel_buffer_g15(enum pipe_format format, uint64_t ro_addr,
                         uint64_t rw_addr, uint32_t elements,
                         struct agx_texture_packed *tex,
                         struct agx_pbe_packed *pbe)
{
   uint8_t swizzle[4];
   buffer_view_swizzle(format, swizzle);

   /* As hk_CreateBufferView: a 16 B aligned base and a tail in texels */
   assert((ro_addr & 0xf) == (rw_addr & 0xf));
   uint32_t blocksize_B = util_format_get_blocksize(format);
   uint32_t tail_el = hk_texel_buffer_tail_el(ro_addr, blocksize_B);
   uint32_t tail_B = tail_el * blocksize_B;

   agx_pack_buffer_texture_g15(tex, format, swizzle, ro_addr - tail_B, elements,
                               tail_el);
   agx_pack_buffer_pbe_g15(pbe, format, rw_addr - tail_B, elements, tail_el);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkBufferView *pBufferView)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_buffer, buffer, pCreateInfo->buffer);
   struct hk_buffer_view *view;

   view = vk_buffer_view_create(&device->vk, pCreateInfo, pAllocator,
                                sizeof(*view));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   enum pipe_format format = hk_format_to_pipe_format(view->vk.format);
   const struct util_format_description *desc = util_format_description(format);

   uint8_t format_swizzle[4];
   buffer_view_swizzle(format, format_swizzle);

   /* Decompose the offset into a multiple of 16-bytes (which we can include in
    * the address) and an extra texel-aligned tail offset of up to 15 bytes.
    *
    * This lets us offset partially in the shader instead, getting
    * around alignment restrictions on the base address pointer.
    */
   uint32_t blocksize_B = util_format_get_blocksize(format);
   uint32_t tail_offset_el = hk_texel_buffer_tail_el(view->vk.offset, blocksize_B);
   uint32_t tail_offset_B = tail_offset_el * blocksize_B;
   uint64_t head_offset_B = view->vk.offset - tail_offset_B;
   uint64_t rw_base = hk_buffer_address_rw(buffer, 0) + head_offset_B;
   uint64_t ro_base = hk_buffer_address_ro(buffer, 0) + head_offset_B;

   if (device->dev.params.gpu_generation >= 15) {
      hk_pack_texel_buffer_g15(format, ro_base + tail_offset_B,
                               rw_base + tail_offset_B, view->vk.elements,
                               &view->tex, &view->pbe);

      /* A sparse residency buffer's fetch reads its page's bit: the view's
       * texel x is at head_offset_B + (tail_offset_el + x) * blocksize. A
       * start before the buffer's wraps at 48 bits, 2^34 pages: the shader's
       * 32-bit page number drops the carry.
       */
      if (buffer->residency) {
         static_assert(HK_MAX_BUFFER_SIZE <= (1ull << 46), "32-bit pages");
         view->residency_bitmap = buffer->residency->va->addr;
         view->residency_view = (head_offset_B & BITFIELD64_MASK(48)) |
                                ((uint64_t)blocksize_B << 48);
      }

      *pBufferView = hk_buffer_view_to_handle(view);
      return VK_SUCCESS;
   }

   agx_pack(&view->tex, TEXTURE, cfg) {
      cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
      cfg.layout = AGX_LAYOUT_LINEAR;
      cfg.channels = ail_pixel_format[format].channels;
      cfg.type = ail_pixel_format[format].type;
      cfg.swizzle_r = agx_channel_from_pipe(format_swizzle[0]);
      cfg.swizzle_g = agx_channel_from_pipe(format_swizzle[1]);
      cfg.swizzle_b = agx_channel_from_pipe(format_swizzle[2]);
      cfg.swizzle_a = agx_channel_from_pipe(format_swizzle[3]);

      cfg.width = AGX_TEXTURE_BUFFER_WIDTH;
      cfg.height = DIV_ROUND_UP(view->vk.elements, cfg.width);
      cfg.first_level = cfg.last_level = 0;

      cfg.address = ro_base;
      cfg.buffer_size_sw = view->vk.elements;
      cfg.buffer_offset_sw = tail_offset_el;

      cfg.srgb = (desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB);
      cfg.srgb_2_channel = cfg.srgb && util_format_colormask(desc) == 0x3;

      cfg.depth = 1;
      cfg.stride = (cfg.width * util_format_get_blocksize(format)) - 16;
   }

   agx_pack(&view->pbe, PBE, cfg) {
      cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
      cfg.layout = AGX_LAYOUT_LINEAR;
      cfg.channels = ail_pixel_format[format].channels;
      cfg.type = ail_pixel_format[format].type;
      cfg.srgb = util_format_is_srgb(format);

      cfg.swizzle_r = agx_pbe_swizzle(desc, 0);
      cfg.swizzle_g = agx_pbe_swizzle(desc, 1);
      cfg.swizzle_b = agx_pbe_swizzle(desc, 2);
      cfg.swizzle_a = agx_pbe_swizzle(desc, 3);

      cfg.buffer = rw_base;
      cfg.buffer_offset_sw = tail_offset_el;

      cfg.width = AGX_TEXTURE_BUFFER_WIDTH;
      cfg.height = DIV_ROUND_UP(view->vk.elements, cfg.width);
      cfg.level = 0;
      cfg.stride = (cfg.width * util_format_get_blocksize(format)) - 4;
      cfg.layers = 1;
      cfg.levels = 1;
   };

   *pBufferView = hk_buffer_view_to_handle(view);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyBufferView(VkDevice _device, VkBufferView bufferView,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_buffer_view, view, bufferView);

   if (!view)
      return;

   vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
}
