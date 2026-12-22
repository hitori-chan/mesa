/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_sampler.h"

#include "hk_descriptor_heap.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

#include "vk_format.h"
#include "vk_sampler.h"

#include "asahi/genxml/agx_pack.h"
#include "asahi/lib/agx_helpers.h"

static inline uint32_t
translate_address_mode(VkSamplerAddressMode addr_mode)
{
#define MODE(VK, AGX_) [VK_SAMPLER_ADDRESS_MODE_##VK] = AGX_WRAP_##AGX_
   static const uint8_t translate[] = {
      MODE(REPEAT, REPEAT),
      MODE(MIRRORED_REPEAT, MIRRORED_REPEAT),
      MODE(CLAMP_TO_EDGE, CLAMP_TO_EDGE),
      MODE(CLAMP_TO_BORDER, CLAMP_TO_BORDER),
      MODE(MIRROR_CLAMP_TO_EDGE, MIRRORED_CLAMP_TO_EDGE),
   };
#undef MODE

   assert(addr_mode < ARRAY_SIZE(translate));
   return translate[addr_mode];
}

static uint32_t
translate_texsamp_compare_op(VkCompareOp op)
{
#define OP(VK, AGX_) [VK_COMPARE_OP_##VK] = AGX_COMPARE_FUNC_##AGX_
   static const uint8_t translate[] = {
      OP(NEVER, NEVER),
      OP(LESS, LESS),
      OP(EQUAL, EQUAL),
      OP(LESS_OR_EQUAL, LEQUAL),
      OP(GREATER, GREATER),
      OP(NOT_EQUAL, NOT_EQUAL),
      OP(GREATER_OR_EQUAL, GEQUAL),
      OP(ALWAYS, ALWAYS),
   };
#undef OP

   assert(op < ARRAY_SIZE(translate));
   return translate[op];
}

static enum agx_filter
translate_filter(VkFilter filter)
{
   static_assert((enum agx_filter)VK_FILTER_NEAREST == AGX_FILTER_NEAREST);
   static_assert((enum agx_filter)VK_FILTER_LINEAR == AGX_FILTER_LINEAR);

   return (enum agx_filter)filter;
}

static enum agx_mip_filter
translate_mipfilter(VkSamplerMipmapMode mode)
{
   switch (mode) {
   case VK_SAMPLER_MIPMAP_MODE_NEAREST:
      return AGX_MIP_FILTER_NEAREST;

   case VK_SAMPLER_MIPMAP_MODE_LINEAR:
      return AGX_MIP_FILTER_LINEAR;

   default:
      UNREACHABLE("Invalid filter");
   }
}

static bool
uses_border(const struct vk_sampler_state *state)
{
   return state->address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          state->address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          state->address_mode_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
}

static enum agx_border_colour
is_border_color_custom(VkBorderColor color, bool workaround_rgba4)
{
   switch (color) {
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      /* We may need to workaround RGBA4 UNORM issues with opaque black. This
       * only affects float opaque black, there are no pure integer RGBA4
       * formats to worry about.
       */
      return workaround_rgba4;

   case VK_BORDER_COLOR_INT_CUSTOM_EXT:
   case VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:
      return true;

   default:
      return false;
   }
}

/* Translate an American VkBorderColor into a Canadian agx_border_colour. G15
 * takes a custom border from the descriptor (hk_descriptor_set.h); G13
 * emulates it with a clamp-to-1 and a clamp-to-0 sampler.
 */
static enum agx_border_colour
translate_border_color(VkBorderColor color, bool custom_to_1,
                       bool workaround_rgba4, bool g15)
{
   if (is_border_color_custom(color, workaround_rgba4)) {
      if (g15)
         return AGX_BORDER_COLOUR_CUSTOM;

      return custom_to_1 ? AGX_BORDER_COLOUR_OPAQUE_WHITE
                         : AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   }

   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
      return AGX_BORDER_COLOUR_TRANSPARENT_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      return AGX_BORDER_COLOUR_OPAQUE_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      return AGX_BORDER_COLOUR_OPAQUE_WHITE;

   default:
      UNREACHABLE("invalid");
   }
}

static void
pack_sampler(const struct hk_physical_device *pdev,
             const struct vk_sampler_state *state, bool custom_to_1,
             bool workaround_rgba4, struct agx_sampler_packed *out)
{
   agx_pack(out, SAMPLER, cfg) {
      /* A minimum LOD above 0 must stay above 0 (agx_round_min_lod), and the
       * maximum must not fall below it
       */
      float min_lod = agx_round_min_lod(state->min_lod);

      cfg.minimum_lod = min_lod;
      cfg.maximum_lod = MAX2(state->max_lod, min_lod);
      cfg.magnify = translate_filter(state->mag_filter);
      cfg.minify = translate_filter(state->min_filter);
      cfg.mip_filter = translate_mipfilter(state->mipmap_mode);
      cfg.wrap_s = translate_address_mode(state->address_mode_u);
      cfg.wrap_t = translate_address_mode(state->address_mode_v);
      cfg.wrap_r = translate_address_mode(state->address_mode_w);
      cfg.pixel_coordinates = state->unnormalized_coordinates;

      cfg.seamful_cube_maps =
         state->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;

      if (state->compare_enable) {
         cfg.compare_func = translate_texsamp_compare_op(state->compare_op);
         cfg.compare_enable = true;
      }

      if (state->anisotropy_enable) {
         cfg.maximum_anisotropy =
            util_next_power_of_two(MAX2(state->max_anisotropy, 1));
      } else {
         cfg.maximum_anisotropy = 1;
      }

      if (uses_border(state)) {
         cfg.border_colour = translate_border_color(
            state->border_color, custom_to_1, workaround_rgba4,
            pdev->dev.params.gpu_generation >= 15);
      }
   }
}

void
hk_pack_heap_sampler(const struct hk_physical_device *pdev,
                     const struct vk_sampler_state *state, bool srgb,
                     struct hk_heap_sampler_descriptor *out)
{
   memset(out, 0, sizeof(*out));
   pack_sampler(pdev, state, true, false, &out->sampler);

   if (uses_border(state) && vk_border_color_is_custom(state->border_color)) {
      const uint32_t *value = state->border_color_value.uint32;

      if (state->format != VK_FORMAT_UNDEFINED) {
         agx_pack_border(&out->border, value,
                         hk_format_to_pipe_format(state->format));
      } else if (vk_border_color_is_int(state->border_color)) {
         agx_pack_border(&out->border, value, PIPE_FORMAT_R32G32B32A32_UINT);
      } else if (srgb) {
         agx_pack_border(&out->border, value, PIPE_FORMAT_R8G8B8A8_SRGB);
      } else {
         hk_g15_pack_border_no_format(&out->border, value);
      }
   }

   out->lod_bias_fp16 = _mesa_float_to_half(state->mip_lod_bias);
   if (state->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST)
      out->level_step_fp16 = _mesa_float_to_half(1.0f / 64.0f);
}

void
hk_pack_embedded_sampler(const struct hk_physical_device *pdev,
                         const struct vk_sampler_state *state,
                         struct hk_heap_sampler_descriptor out[2])
{
   hk_pack_heap_sampler(pdev, state, false, &out[0]);

   if (state->has_ycbcr_conversion) {
      struct vk_sampler_state chroma = *state;
      chroma.mag_filter = chroma.min_filter =
         state->ycbcr_conversion.chroma_filter;
      hk_pack_heap_sampler(pdev, &chroma, false, &out[1]);
   } else {
      hk_pack_heap_sampler(pdev, state, true, &out[1]);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateSampler(VkDevice device,
                 const VkSamplerCreateInfo *info /* pCreateInfo */,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_sampler *sampler;
   VkResult result;

   sampler = vk_sampler_create(&dev->vk, info, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* G13's RGBA4 workaround emulates opaque black as a custom border. G15's
    * samplers keep the hardware's opaque black (RGBA4 not verified) */
   bool workaround_rgba4 = dev->vk.enabled_features.customBorderColors &&
                           dev->dev.params.gpu_generation < 15;
   struct vk_sampler_state state;
   vk_sampler_state_init(&state, info);

   bool custom_border =
      uses_border(&state) &&
      is_border_color_custom(info->borderColor, workaround_rgba4);

   /* Sanity check the noborder setting. There's no way to recover from it being
    * wrong but at least we can make noise to lint for errors in the driconf.
    */
   static bool warned_custom_border = false;
   if (HK_PERF(dev, NOBORDER) && custom_border && !warned_custom_border &&
       dev->dev.params.gpu_generation < 15) {
      fprintf(stderr, "custom border colour used, but emulation is disabled\n");
      fprintf(stderr, "border %u\n", info->borderColor);
      fprintf(stderr, "unnorm %X\n", info->unnormalizedCoordinates);
      fprintf(stderr, "compare %X\n", info->compareEnable);
      fprintf(stderr, "value: %X, %X, %X, %X\n",
              sampler->vk.border_color_value.uint32[0],
              sampler->vk.border_color_value.uint32[1],
              sampler->vk.border_color_value.uint32[2],
              sampler->vk.border_color_value.uint32[3]);
      fprintf(stderr, "wraps: %X, %X, %X\n", info->addressModeU,
              info->addressModeV, info->addressModeW);
      warned_custom_border = true;
   }

   struct agx_sampler_packed samp;
   pack_sampler(pdev, &state, true, workaround_rgba4, &samp);

   /* LOD bias passed in the descriptor set */
   sampler->lod_bias_fp16 = _mesa_float_to_half(info->mipLodBias);

   result =
      hk_sampler_heap_add(dev, samp, &sampler->planes[sampler->plane_count].hw);
   if (result != VK_SUCCESS) {
      hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
      return result;
   }

   sampler->plane_count++;

   /* In order to support CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT, we
    * need multiple sampler planes: at minimum we will need one for luminance
    * (the default), and one for chroma.  Each sampler plane needs its own
    * sampler table entry.  However, sampler table entries are very rare on
    * G13, and each plane would burn one of those. So we make sure to allocate
    * only the minimum amount that we actually need (i.e., either 1 or 2), and
    * then just copy the last sampler plane out as far as we need to fill the
    * number of image planes.
    */
   if (sampler->vk.ycbcr_conversion) {
      assert(!uses_border(&state) &&
             "consequence of VUID-VkSamplerCreateInfo-addressModeU-01646");

      const VkFilter chroma_filter =
         sampler->vk.ycbcr_conversion->state.chroma_filter;
      if (info->magFilter != chroma_filter ||
          info->minFilter != chroma_filter) {
         struct vk_sampler_state plane2 = state;
         plane2.mag_filter = chroma_filter;
         plane2.min_filter = chroma_filter;

         pack_sampler(pdev, &plane2, false, workaround_rgba4, &samp);
         result = hk_sampler_heap_add(
            dev, samp, &sampler->planes[sampler->plane_count].hw);

         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return result;
         }

         sampler->plane_count++;
      }
   } else if (custom_border && dev->dev.params.gpu_generation >= 15) {
      /* G15's hardware takes the border from the descriptor, packed for the
       * image view's format when the descriptor is written. The hardware
       * applies the view's swizzle to it, so it is recorded unswizzled. */
      sampler->custom_border = sampler->vk.border_color_value;
      sampler->has_border = true;
   } else if (custom_border) {
      /* If the sampler uses custom border colours, we need both clamp-to-1
       * and clamp-to-0 variants. We treat these as planes.
       */
      pack_sampler(pdev, &state, false, workaround_rgba4, &samp);
      result = hk_sampler_heap_add(dev, samp,
                                   &sampler->planes[sampler->plane_count].hw);

      if (result != VK_SUCCESS) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return result;
      }

      sampler->plane_count++;

      /* We also need to record the border.
       *
       * If there is a border colour component mapping, we need to swizzle with
       * it. Otherwise, we can assume there's nothing to do.
       */
      VkClearColorValue bc = sampler->vk.border_color_value;

      const VkSamplerBorderColorComponentMappingCreateInfoEXT *swiz_info =
         vk_find_struct_const(
            info->pNext,
            SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);

      if (swiz_info) {
         const bool is_int = vk_border_color_is_int(info->borderColor);
         bc = vk_swizzle_color_value(bc, swiz_info->components, is_int);
      }

      sampler->custom_border = bc;
      sampler->has_border = true;
   }

   *pSampler = hk_sampler_to_handle(sampler);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroySampler(VkDevice device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_sampler, sampler, _sampler);

   if (!sampler)
      return;

   for (uint8_t plane = 0; plane < sampler->plane_count; plane++) {
      hk_sampler_heap_remove(dev, sampler->planes[plane].hw);
   }

   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}
