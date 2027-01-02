/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_image.h"
#include "asahi/compiler/agx_debug.h"
#include "asahi/layout/layout.h"
#include "drm-uapi/drm_fourcc.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"

#include "agx_bo.h"
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_marks.h"
#include "hk_physical_device.h"

#include "vk_format.h"

/* Minimum alignment encodable for our descriptors. The hardware texture/PBE
 * descriptors require 16-byte alignment. Our software PBE atomic descriptor
 * requires 128-byte alignment, but we could relax that one if we wanted.
 */
#define HK_PLANE_ALIGN_B 128

/* However, exposing the standard sparse block sizes requires using the standard
 * alignment 65k.
 */
#define HK_SPARSE_ALIGN_B 65536

static VkFormatFeatureFlags2
hk_get_image_plane_format_features(struct hk_physical_device *pdev,
                                   VkFormat vk_format, VkImageTiling tiling)
{
   VkFormatFeatureFlags2 features = 0;

   /* This optional format needs hacks for opaque black, so hide for
    * performance. We might specially enable this for Proton / behind a driconf.
    */
   if (vk_format == VK_FORMAT_A8_UNORM_KHR)
      return 0;

   enum pipe_format p_format = hk_format_to_pipe_format(vk_format);
   if (p_format == PIPE_FORMAT_NONE)
      return 0;

   /* NPOT formats only supported for texel buffers */
   if (!util_is_power_of_two_nonzero(util_format_get_blocksize(p_format)))
      return 0;

   /* Linear block-compressed images are all sorts of problematic, not sure
    * if AGX even supports them. Don't try.
    */
   if (util_format_is_compressed(p_format) && tiling != VK_IMAGE_TILING_OPTIMAL)
      return 0;

   /* G15: R64 is a storage format for 64-bit image atomics, read and written
    * as R32G32_UINT (hk_nir_lower_image_r64), never sampled or rendered. With
    * sparseResidencyImage2D, Vulkan requires sparse residency of a 2D optimal
    * image of any such format with a power-of-two texel: it is R32G32's.
    * sparseImageInt64Atomics stays off.
    */
   if (p_format == PIPE_FORMAT_R64_UINT || p_format == PIPE_FORMAT_R64_SINT) {
      if (pdev->dev.params.gpu_generation < 15)
         return 0;

      features = VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                 VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

      if (tiling == VK_IMAGE_TILING_OPTIMAL)
         features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;

      return features;
   }

   if (ail_pixel_format[p_format].texturable) {
      features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
      features |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;

      /* We can sample integer formats but it doesn't make sense to linearly
       * filter them.
       */
      if (!util_format_is_pure_integer(p_format)) {
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      }

      if (vk_format_has_depth(vk_format)) {
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
      }
   }

   if (ail_pixel_format[p_format].renderable) {
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                  VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
                  VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
   }

   if (vk_format_is_depth_or_stencil(vk_format)) {
      if (!(p_format == PIPE_FORMAT_Z32_FLOAT ||
            p_format == PIPE_FORMAT_S8_UINT ||
            p_format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ||
            p_format == PIPE_FORMAT_Z16_UNORM) ||
          tiling == VK_IMAGE_TILING_LINEAR)
         return 0;

      features |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   }

   /* Our image atomic lowering doesn't bother to handle linear. G15 adds
    * fp32 (VK_EXT_shader_atomic_float).
    */
   if ((p_format == PIPE_FORMAT_R32_UINT || p_format == PIPE_FORMAT_R32_SINT ||
        (p_format == PIPE_FORMAT_R32_FLOAT &&
         pdev->dev.params.gpu_generation >= 15)) &&
       tiling == VK_IMAGE_TILING_OPTIMAL) {

      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;
   }

   if (features != 0) {
      features |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
      features |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
      features |= VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT;

      if (vk_format_has_depth(vk_format)) {
         features |= VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_COMPUTE_QUEUE_BIT_KHR |
                     VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_TRANSFER_QUEUE_BIT_KHR;
      }
      if (vk_format_has_stencil(vk_format)) {
         features |= VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_COMPUTE_QUEUE_BIT_KHR |
                     VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_TRANSFER_QUEUE_BIT_KHR;
      }
   }

   return features;
}

VkFormatFeatureFlags2
hk_get_image_format_features(struct hk_physical_device *pdev,
                             VkFormat vk_format, VkImageTiling tiling)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(vk_format);
   if (ycbcr_info == NULL)
      return hk_get_image_plane_format_features(pdev, vk_format, tiling);

   /* For multi-plane, we get the feature flags of each plane separately,
    * then take their intersection as the overall format feature flags
    */
   VkFormatFeatureFlags2 features = ~0ull;
   bool cosited_chroma = false;
   for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
      const struct vk_format_ycbcr_plane *plane_info =
         &ycbcr_info->planes[plane];
      features &=
         hk_get_image_plane_format_features(pdev, plane_info->format, tiling);
      if (plane_info->denominator_scales[0] > 1 ||
          plane_info->denominator_scales[1] > 1)
         cosited_chroma = true;
   }
   if (features == 0)
      return 0;

   /* Uh... We really should be able to sample from YCbCr */
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
   assert(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

   /* These aren't allowed for YCbCr formats */
   features &=
      ~(VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT);

   /* This is supported on all YCbCr formats */
   features |=
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;

   if (ycbcr_info->n_planes > 1) {
      /* DISJOINT_BIT implies that each plane has its own separate binding,
       * while SEPARATE_RECONSTRUCTION_FILTER_BIT implies that luma and chroma
       * each have their own, separate filters, so these two bits make sense
       * for multi-planar formats only.
       *
       * For MIDPOINT_CHROMA_SAMPLES_BIT, NVIDIA HW on single-plane interleaved
       * YCbCr defaults to COSITED_EVEN, which is inaccurate and fails tests.
       * This can be fixed with a NIR tweak but for now, we only enable this bit
       * for multi-plane formats. See Issue #9525 on the mesa/main tracker.
       */
      features |=
         VK_FORMAT_FEATURE_DISJOINT_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT |
         VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;
   }

   if (cosited_chroma)
      features |= VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT;

   if (tiling == VK_IMAGE_TILING_OPTIMAL &&
       hk_video_format_supported(pdev, vk_format)) {
      features |= VK_FORMAT_FEATURE_2_VIDEO_DECODE_OUTPUT_BIT_KHR |
                  VK_FORMAT_FEATURE_2_VIDEO_DECODE_DPB_BIT_KHR;
   }

   return features;
}

static VkFormatFeatureFlags2
vk_image_usage_to_format_features(VkImageUsageFlagBits2KHR usage_flag)
{
   assert(util_bitcount64(usage_flag) == 1);
   switch (usage_flag) {
   case VK_IMAGE_USAGE_TRANSFER_SRC_BIT:
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_BLIT_SRC_BIT;
   case VK_IMAGE_USAGE_TRANSFER_DST_BIT:
      return VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_BLIT_DST_BIT;
   case VK_IMAGE_USAGE_SAMPLED_BIT:
      return VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   case VK_IMAGE_USAGE_STORAGE_BIT:
      return VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   case VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   case VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT:
      return VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   default:
      return 0;
   }
}

static bool
hk_can_compress(const struct agx_device *dev, VkFormat format, unsigned plane,
                unsigned width, unsigned height, unsigned samples,
                VkImageCreateFlagBits flags, VkImageUsageFlagBits usage,
                const void *pNext, bool drawn_copies)
{
   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(format);
   bool copy_destination = false;

   if (ycbcr_info) {
      format = ycbcr_info->planes[plane].format;
      width /= ycbcr_info->planes[plane].denominator_scales[0];
      height /= ycbcr_info->planes[plane].denominator_scales[0];
   } else if (format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      format = (plane == 0) ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_S8_UINT;
   }

   /* Allow disabling compression for debugging */
   if (dev->debug & AGX_DBG_NOCOMPRESS)
      return false;

   /* G15 compresses colour, depth and stencil images, as Gallium and Apple
    * (ASAHI_MESA_DEBUG=nocompresszs leaves depth and stencil uncompressed:
    * Grim Dawn's menu frame took 5 % more GPU time so, 2026-11-08). Its
    * compute copies write with imgwci, which cannot write a compressed image,
    * so a copy into a compressed one is drawn (hk_copy_requires_gfx, through
    * a format of its compression class). D3D's render targets and depth
    * buffers, DXVK's, are all created with TRANSFER_DST: Grim Dawn's frame
    * spent 12 % more GPU time with its render targets uncompressed
    * (2026-11-02). Metal compresses every private texture of a compressible
    * format at least 16 pixels a side, its blits' uploads included, and DXVK
    * gives every texture TRANSFER_DST, so an image a copy writes compresses
    * too (drawn_copies: an optimal image, Honeykrisp's own layout).
    *
    * Not a modifier's image, nor a multi-planar one: hk_copy_requires_gfx
    * reads plane 0, and a plane's view in a drawn copy is not proven. Nor
    * under ASAHI_MESA_DEBUG=nocompresscopy, which keeps a copy destination
    * uncompressed unless it is a render target.
    */
   if (dev->params.gpu_generation >= 15) {
      if (vk_format_is_depth_or_stencil(format) &&
          (dev->debug & AGX_DBG_NOCOMPRESSZS))
         return false;

      if ((usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
          !(usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
         if (!drawn_copies || ycbcr_info ||
             (dev->debug & AGX_DBG_NOCOMPRESSCOPY)) {
            perf_debug_dev(dev, "No compression: G15 copy destination");
            return false;
         }

         copy_destination = true;
      }

      /* A copy reads a compressed image through its own format (hk_cmd_meta.c).
       * B10G11R11 compresses, as Metal compresses every Direct3D render
       * target of that format without the unordered-access flag (D3DMetal
       * 4.0b3's CreateTextureDescriptorFromResourceDesc; Elden Ring's light
       * targets: 43.07 to 50.63 fps). Its copies go through its own format:
       * the texture unit's decode, the tile store's pack (the hardware's
       * pack rg11b10f with AGX_G15_UNPACK=pkf, else
       * nir_format_pack_11f11f10f; a NaN kept a NaN), a buffer's side
       * converted exactly (hk_meta_pack_11f11f10f, vk_meta's unpack through
       * nir_format_unpack_rgba). Every value comes back exact but a NaN's
       * payload: G15's texture unit decodes every B10G11R11 NaN to
       * 0x7fc00000, a texture of type Uint reads no raw field, and its
       * f32-to-f16 conversion quiets them too, so such a NaN comes back the
       * format's quiet NaN. HK_PERFTEST=nomfcomp leaves it uncompressed. The
       * minifloat RGB9E5's roundtrip through its own format rounds: it stays
       * uncompressed.
       */
      enum pipe_format p = hk_format_to_pipe_format(format);
      if (p == PIPE_FORMAT_R9G9B9E5_FLOAT ||
          (p == PIPE_FORMAT_R11G11B10_FLOAT &&
           (hk_perftest_env() & HK_PERF_NOMFCOMP))) {
         perf_debug_dev(dev, "No compression: G15 minifloat copies");
         return false;
      }
   }

   /* TODO: Handle compression with sparse. This should be doable but it's a bit
    * subtle. Correctness first.
    */
   if (flags & (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      perf_debug_dev(dev, "No compression: sparse");
      return false;
   }

   /* Image compression is not (yet?) supported with host image copies,
    * although the vendor driver does support something similar if I recall.
    * Compression is not supported in hardware for storage images or mutable
    * formats in general.
    *
    * Feedback loops are problematic with compression. The GL driver bans them.
    * Interestingly, the relevant CTS tests pass on G13G and G14C, but not on
    * G13D. For now, conservatively ban compression with feedback loops.
    */
   if (usage &
       (VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT | VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)) {

      perf_debug_dev(
         dev, "No compression: incompatible usage -%s%s%s",
         (usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT) ? " host-transfer" : "",
         (usage & VK_IMAGE_USAGE_STORAGE_BIT) ? " storage" : "",
         (usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)
            ? " feedback-loop"
            : "");
      return false;
   }

   enum pipe_format p_format = hk_format_to_pipe_format(format);

   /* Check for format compatibility if mutability is enabled. */
   if (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
      const struct VkImageFormatListCreateInfo *format_list =
         (void *)vk_find_struct_const(pNext, IMAGE_FORMAT_LIST_CREATE_INFO);

      if (!format_list || format_list->viewFormatCount == 0)
         return false;

      for (unsigned i = 0; i < format_list->viewFormatCount; ++i) {
         if (format_list->pViewFormats[i] == VK_FORMAT_UNDEFINED)
            continue;

         enum pipe_format view_format =
            hk_format_to_pipe_format(format_list->pViewFormats[i]);

         if (!ail_formats_compatible(p_format, view_format)) {
            perf_debug_dev(dev, "No compression: incompatible image view");
            return false;
         }
      }
   }

   if (!ail_can_compress(p_format, width, height, samples)) {
      perf_debug_dev(dev, "No compression: invalid layout %s %ux%ux%u",
                     util_format_short_name(p_format), width, height, samples);
      return false;
   }

   /* What ASAHI_MESA_DEBUG=nocompresscopy leaves uncompressed */
   if (copy_destination) {
      perf_debug_dev(dev, "Compressed: G15 copy destination %s %ux%ux%u",
                     util_format_short_name(p_format), width, height, samples);
   }

   return true;
}

bool
hk_can_compress_format(const struct agx_device *dev, VkFormat format)
{
   /* Check compressability of a sufficiently large image of the same
    * format, since we don't have dimensions here. This is lossy for
    * small images, but that's ok.
    *
    * Likewise, we do not set flags as flags only disable compression.
    */
   return hk_can_compress(dev, format, 0, 64, 64, 1, 0, 0, NULL, false);
}

/*
 * Apple Interchange, the layout the display controller scans out compressed
 * (Gallium's agx_interchange_offered): G15 only (not with
 * ASAHI_MESA_DEBUG=noix), for the 8- and 10-bit RGB formats. Its tiles are
 * always compressed, so it serves only what compression does, and only a 2D
 * image of one level, one layer and one sample (the caller checks the
 * levels and layers).
 */
bool
hk_can_interchange(const struct agx_device *dev, VkFormat format,
                   unsigned width, unsigned height, unsigned samples,
                   VkImageCreateFlagBits flags, VkImageUsageFlagBits usage,
                   const void *pNext)
{
   if (dev->params.gpu_generation < 15 || (dev->debug & AGX_DBG_NOIX))
      return false;

   switch (hk_format_to_pipe_format(format)) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      break;
   default:
      return false;
   }

   return samples == 1 && !(flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
          hk_can_compress(dev, format, 0, width, height, samples, flags, usage,
                          pNext, false);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);

   const VkImageUsageFlags2KHR all_usage =
      vk_image_format_info_2_usage(pImageFormatInfo) |
      vk_image_format_info_2_stencil_usage(pImageFormatInfo);

   const VkPhysicalDeviceExternalImageFormatInfo *external_info =
      vk_find_struct_const(pImageFormatInfo->pNext,
                           PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);

   /* Initialize to zero in case we return VK_ERROR_FORMAT_NOT_SUPPORTED */
   memset(&pImageFormatProperties->imageFormatProperties, 0,
          sizeof(pImageFormatProperties->imageFormatProperties));

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pImageFormatInfo->format);

   /* For the purposes of these checks, we don't care about all the extra
    * YCbCr features and we just want the accumulation of features available
    * to all planes of the given format.
    */
   VkFormatFeatureFlags2 features;
   if (ycbcr_info == NULL) {
      features = hk_get_image_plane_format_features(
         pdev, pImageFormatInfo->format, pImageFormatInfo->tiling);
   } else {
      features = ~0ull;
      assert(ycbcr_info->n_planes > 0);
      for (uint8_t plane = 0; plane < ycbcr_info->n_planes; plane++) {
         const VkFormat plane_format = ycbcr_info->planes[plane].format;
         features &= hk_get_image_plane_format_features(
            pdev, plane_format, pImageFormatInfo->tiling);
      }
   }

   /* Sparse + host-image-copy doesn't make sense. Forbid it. */
   if (pImageFormatInfo->flags & (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                                  VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      features &= ~VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT;

      /* We also do not support sparse RGB32 uniform texel buffers, as we do not
       * have residency query support for this interaction and there are no
       * known use cases.
       */
      if (!util_is_power_of_two_nonzero(
             vk_format_get_blocksize(pImageFormatInfo->format))) {

         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
   }

   if (pImageFormatInfo->flags & (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                                  VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
       (all_usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (features == 0)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* Decode pictures: 2D NV12 or P010, optimal (linear as the AVD writes it),
    * one layer and level (a layer past the first cannot be a V4L2 CAPTURE
    * buffer, which starts at its dma-buf's start) */
   const bool video = hk_video_usage(all_usage);
   VkExtent2D video_extent = {0, 0};
   if (video) {
      if (!hk_video_format_supported(pdev, pImageFormatInfo->format) ||
          pImageFormatInfo->tiling != VK_IMAGE_TILING_OPTIMAL ||
          pImageFormatInfo->type != VK_IMAGE_TYPE_2D ||
          (pImageFormatInfo->flags &
           (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
            VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_DISJOINT_BIT |
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) ||
          (all_usage & (VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR |
                        VK_IMAGE_USAGE_VIDEO_ENCODE_DST_BIT_KHR |
                        VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR |
                        VK_IMAGE_USAGE_VIDEO_DECODE_SRC_BIT_KHR)))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;

      VkResult result =
         hk_video_check_profile_list(pdev, pImageFormatInfo->pNext);
      if (result != VK_SUCCESS)
         return result;

      if (!hk_video_profiles_take(pdev, pImageFormatInfo->pNext,
                                  pImageFormatInfo->format, &video_extent))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* The compressed modifier serves only the usages compression takes
    * (hk_modifier_features)
    */
   const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info =
      vk_find_struct_const(pImageFormatInfo->pNext,
                           PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       mod_info &&
       mod_info->drmFormatModifier ==
          DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED &&
       !hk_can_compress(&pdev->dev, pImageFormatInfo->format, 0, 64, 64, 1,
                        pImageFormatInfo->flags, pImageFormatInfo->usage,
                        pImageFormatInfo->pNext, false))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const bool interchange =
      pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
      mod_info &&
      mod_info->drmFormatModifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE;

   if (interchange &&
       !hk_can_interchange(&pdev->dev, pImageFormatInfo->format, 64, 64, 1,
                           pImageFormatInfo->flags, pImageFormatInfo->usage,
                           pImageFormatInfo->pNext))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (ycbcr_info && pImageFormatInfo->type != VK_IMAGE_TYPE_2D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* From the Vulkan 1.3.279 spec:
    *
    *    VUID-VkImageCreateInfo-tiling-04121
    *
    *    "If tiling is VK_IMAGE_TILING_LINEAR, flags must not contain
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    *
    *    VUID-VkImageCreateInfo-imageType-00970
    *
    *    "If imageType is VK_IMAGE_TYPE_1D, flags must not contain
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    */
   if (pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT &&
       (pImageFormatInfo->type == VK_IMAGE_TYPE_1D ||
        pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* VUID-VkImageCreateInfo-imageType-00972: "If the sparseResidencyImage3D
    * feature is not enabled, and imageType is VK_IMAGE_TYPE_3D, flags must
    * not contain VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    */
   if (pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_3D &&
       !pdev->vk.supported_features.sparseResidencyImage3D)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* From the Vulkan 1.3.279 spec:
    *
    *    VUID-VkImageCreateInfo-flags-09403
    *
    *    "If flags contains VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, flags
    *    must not include VK_IMAGE_CREATE_SPARSE_ALIASED_BIT,
    *    VK_IMAGE_CREATE_SPARSE_BINDING_BIT, or
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT"
    */
   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) &&
       (pImageFormatInfo->flags & (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
                                   VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                   VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   /* Multiplane formats are not supported with sparse residency. This has no
    * known use cases and is forbidden in other APIs.
    *
    * Neither is depth/stencil: this is a hardware limitation on G13. Hardware
    * support is added with G14, but that's not implemented yet. We could
    * emulate on G13 but it'd be fiddly. Fortunately, vkd3d-proton doesn't need
    * sparse depth, as RADV has the same limitation!
    */
   if ((ycbcr_info ||
        vk_format_is_depth_or_stencil(pImageFormatInfo->format)) &&
       (pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   const uint32_t max_dim = 16384;
   VkExtent3D maxExtent;
   uint32_t maxArraySize;
   switch (pImageFormatInfo->type) {
   case VK_IMAGE_TYPE_1D:
      maxExtent = (VkExtent3D){max_dim, 1, 1};
      maxArraySize = 2048;
      break;
   case VK_IMAGE_TYPE_2D:
      maxExtent = (VkExtent3D){max_dim, max_dim, 1};
      maxArraySize = 2048;
      break;
   case VK_IMAGE_TYPE_3D:
      /* G15 stores, loads and copies no slice past 2048 of a deeper 3D image,
       * and at 2049 slices reads every slice as the first (vk3d, 2026-10-31):
       * Metal's limit too, while width and height reach 16384.
       */
      maxExtent =
         (VkExtent3D){max_dim, max_dim,
                      pdev->dev.params.gpu_generation >= 15 ? 2048 : max_dim};
      maxArraySize = 1;
      break;
   default:
      UNREACHABLE("Invalid image type");
   }
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
      maxArraySize = 1;

   assert(util_is_power_of_two_nonzero(max_dim));
   uint32_t maxMipLevels = util_logbase2(max_dim) + 1;
   if (ycbcr_info != NULL || pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
      maxMipLevels = 1;

   if (interchange) {
      maxMipLevels = 1;
      maxArraySize = 1;
   }

   VkSampleCountFlags sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
       pImageFormatInfo->type == VK_IMAGE_TYPE_2D && ycbcr_info == NULL &&
       (features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       !(pImageFormatInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)) {

      sampleCounts =
         VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   }

   /* From the Vulkan 1.2.199 spec:
    *
    *    "VK_IMAGE_CREATE_EXTENDED_USAGE_BIT specifies that the image can be
    *    created with usage flags that are not supported for the format the
    *    image is created with but are supported for at least one format a
    *    VkImageView created from the image can have."
    *
    * If VK_IMAGE_CREATE_EXTENDED_USAGE_BIT is set, views can be created with
    * different usage than the image so we can't always filter on usage.
    * There is one exception to this below for storage.
    */
   VkImageUsageFlags2KHR view_usage = all_usage;
   if (pImageFormatInfo->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
      view_usage = 0;

   if (view_usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) {
      if (!(features & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
   }

   u_foreach_bit64(b, view_usage) {
      VkFormatFeatureFlags2 usage_features =
         vk_image_usage_to_format_features(1ull << b);
      if (usage_features && !(features & usage_features))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   const VkExternalMemoryProperties *ext_mem_props = NULL;
   if (external_info != NULL && external_info->handleType != 0) {
      bool tiling_has_explicit_layout;
      switch (pImageFormatInfo->tiling) {
      case VK_IMAGE_TILING_LINEAR:
      case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
         tiling_has_explicit_layout = true;
         break;
      case VK_IMAGE_TILING_OPTIMAL:
         tiling_has_explicit_layout = false;
         break;
      default:
         UNREACHABLE("Unsupported VkImageTiling");
      }

      switch (external_info->handleType) {
      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
         /* No special restrictions */
         if (tiling_has_explicit_layout) {
            /* With an explicit memory layout, we don't care which type of
             * fd the image belongs too. Both OPAQUE_FD and DMA_BUF are
             * interchangeable here.
             */
            ext_mem_props = &hk_dma_buf_mem_props;
         } else {
            ext_mem_props = &hk_opaque_fd_mem_props;
         }
         break;

      case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
         if (!tiling_has_explicit_layout) {
            return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                             "VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT "
                             "requires VK_IMAGE_TILING_LINEAR or "
                             "VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT");
         }
         ext_mem_props = &hk_dma_buf_mem_props;
         break;

      default:
         /* From the Vulkan 1.3.256 spec:
          *
          *    "If handleType is not compatible with the [parameters] in
          *    VkPhysicalDeviceImageFormatInfo2, then
          *    vkGetPhysicalDeviceImageFormatProperties2 returns
          *    VK_ERROR_FORMAT_NOT_SUPPORTED."
          */
         return vk_errorf(pdev, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "unsupported VkExternalMemoryTypeFlagBits 0x%x",
                          external_info->handleType);
      }
   }

   const unsigned plane_count =
      vk_format_get_plane_count(pImageFormatInfo->format);

   /* From the Vulkan 1.3.259 spec, VkImageCreateInfo:
    *
    *    VUID-VkImageCreateInfo-imageCreateFormatFeatures-02260
    *
    *    "If format is a multi-planar format, and if imageCreateFormatFeatures
    *    (as defined in Image Creation Limits) does not contain
    *    VK_FORMAT_FEATURE_DISJOINT_BIT, then flags must not contain
    *    VK_IMAGE_CREATE_DISJOINT_BIT"
    *
    * This is satisfied trivially because we support DISJOINT on all
    * multi-plane formats.  Also,
    *
    *    VUID-VkImageCreateInfo-format-01577
    *
    *    "If format is not a multi-planar format, and flags does not include
    *    VK_IMAGE_CREATE_ALIAS_BIT, flags must not contain
    *    VK_IMAGE_CREATE_DISJOINT_BIT"
    */
   if (plane_count == 1 &&
       !(pImageFormatInfo->flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       (pImageFormatInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (ycbcr_info &&
       ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) ||
        (pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (video) {
      maxExtent.width = MIN2(maxExtent.width, video_extent.width);
      maxExtent.height = MIN2(maxExtent.height, video_extent.height);
      maxMipLevels = 1;
      maxArraySize = 1;
      sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   }

   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = maxExtent,
      .maxMipLevels = maxMipLevels,
      .maxArrayLayers = maxArraySize,
      .sampleCounts = sampleCounts,
      .maxResourceSize = UINT32_MAX, /* TODO */
   };

   vk_foreach_struct(sType, s, pImageFormatProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES: {
         VkExternalImageFormatProperties *p = s;
         /* From the Vulkan 1.3.256 spec:
          *
          *    "If handleType is 0, vkGetPhysicalDeviceImageFormatProperties2
          *    will behave as if VkPhysicalDeviceExternalImageFormatInfo was
          *    not present, and VkExternalImageFormatProperties will be
          *    ignored."
          *
          * This is true if and only if ext_mem_props == NULL
          */
         if (ext_mem_props != NULL)
            p->externalMemoryProperties = *ext_mem_props;
         break;
      }
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES: {
         VkSamplerYcbcrConversionImageFormatProperties *ycbcr_props = s;
         ycbcr_props->combinedImageSamplerDescriptorCount = plane_count;
         break;
      }
      case VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT: {
         VkHostImageCopyDevicePerformanceQueryEXT *hic_props = s;

         hic_props->optimalDeviceAccess = hic_props->identicalMemoryLayout =
            !(pImageFormatInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
              hk_can_compress_format(&pdev->dev, pImageFormatInfo->format));
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   return VK_SUCCESS;
}

static VkSparseImageFormatProperties
hk_fill_sparse_image_fmt_props(enum pipe_format format, unsigned samples,
                               VkImageType type, VkImageAspectFlags aspects)
{
   /* Apple tile sizes are exactly 16KiB. The Vulkan standard block sizes are
    * sized to be exactly 64KiB. Fortunately, they correspond directly to the
    * Apple sizes (except for MSAA 2x), just doubled in each dimensions. Our
    * sparse binding code gangs together 4 hardware tiles into an API tile. We
    * just need to derive the correct size here.
    */
   unsigned blocksize_B = util_format_get_blocksize(format) * samples;
   struct ail_tile ail_size = ail_get_max_tile_size(blocksize_B);

   VkExtent3D granularity = {
      ail_size.width_el * 2 * util_format_get_blockwidth(format),
      ail_size.height_el * 2 * util_format_get_blockheight(format),
      1,
   };

   VkSparseImageFormatFlags flags = VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT;

   /* A 3D image's slices are layers (ail), each page in one slice, so its
    * block is the 2D one, one slice deep: not the standard 3D shape, whose
    * 64 KiB span 16 to 32 slices. The binding code steps the slices of a
    * bind's extent as an array's layers (hk_sparse_image_bind_memory), and
    * the single mip tail holds every slice's tail.
    */
   if (type == VK_IMAGE_TYPE_3D)
      flags |= VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT;

   return (VkSparseImageFormatProperties){
      .aspectMask = aspects,
      .flags = flags,
      .imageGranularity = granularity,
   };
}

VKAPI_ATTR void VKAPI_CALL
hk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   VkResult result;

   /* Check if the given format info is valid first before returning sparse
    * props.  The easiest way to do this is to just call
    * hk_GetPhysicalDeviceImageFormatProperties2()
    */
   const VkPhysicalDeviceImageFormatInfo2 img_fmt_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = pFormatInfo->format,
      .type = pFormatInfo->type,
      .tiling = pFormatInfo->tiling,
      .usage = pFormatInfo->usage,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
   };

   VkImageFormatProperties2 img_fmt_props2 = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = NULL,
   };

   result = hk_GetPhysicalDeviceImageFormatProperties2(
      physicalDevice, &img_fmt_info, &img_fmt_props2);
   if (result != VK_SUCCESS) {
      *pPropertyCount = 0;
      return;
   }

   const VkImageFormatProperties *props = &img_fmt_props2.imageFormatProperties;
   if (!(pFormatInfo->samples & props->sampleCounts)) {
      *pPropertyCount = 0;
      return;
   }

   VK_OUTARRAY_MAKE_TYPED(VkSparseImageFormatProperties2, out, pProperties,
                          pPropertyCount);

   VkImageAspectFlags aspects = vk_format_aspects(pFormatInfo->format);

   vk_outarray_append_typed(VkSparseImageFormatProperties2, &out, props)
   {
      props->properties = hk_fill_sparse_image_fmt_props(
         vk_format_to_pipe_format(pFormatInfo->format), pFormatInfo->samples,
         pFormatInfo->type, aspects);
   }
}

static bool
hk_can_compress_create_info(struct hk_device *dev, unsigned plane,
                            const VkImageCreateInfo *info, bool drawn_copies)
{
   return hk_can_compress(&dev->dev, info->format, plane, info->extent.width,
                          info->extent.height, info->samples, info->flags,
                          info->usage, info->pNext, drawn_copies);
}

/* Rows cost the texture unit nothing in an image of 512 KB, but for a filter of
 * 256 texels in width (17 %); in one of 2 MB a filter of 64 costs 6 to 25 %. A
 * quarter of a 3024 x 1964 frame each way, 756 x 491, is to be under the limit:
 * Cyberpunk 2077 gains with its depth of that size in rows.
 */
#define HK_ROWS_MAX_TEXELS (768 * 512)

/* The depth a screen-space march walks over, a part of the frame's as r16 that
 * a compute shader wrote: agx_nir_read_texels reads it from memory, which takes
 * a texel's place in rows in 4 operations and in the GPU's tiles in 16. The
 * usage may name a colour attachment, as Direct3D 12 games' does: a render draws
 * to rows too. Not an image OpenGL may import, which would take it for tiled,
 * nor one that may alias a plane of a multi-planar image (both are created
 * disjoint), nor one the host copies: it copies between images of one layout,
 * and what it saves of one is good for every image of the format (the layouts'
 * UUID).
 */
static bool
hk_lies_in_rows(const struct hk_device *dev, const VkImageCreateInfo *info)
{
   const VkExternalMemoryImageCreateInfo *shared =
      vk_find_struct_const(info->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);

   return dev->dev.params.gpu_generation >= 15 &&
          (agx_g15_texops() & AGX_G15_TEXOPS_BYADDR) &&
          info->format == VK_FORMAT_R16_UNORM &&
          info->imageType == VK_IMAGE_TYPE_2D && info->mipLevels == 1 &&
          info->arrayLayers == 1 && info->samples == VK_SAMPLE_COUNT_1_BIT &&
          info->extent.width * info->extent.height <= HK_ROWS_MAX_TEXELS &&
          (info->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
          (info->usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
          !(info->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_HOST_TRANSFER_BIT)) &&
          !(info->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                           VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                           VK_IMAGE_CREATE_DISJOINT_BIT)) &&
          !(shared && shared->handleTypes);
}

/* Smaller storage targets stay uncompressed: their transitions cost more than
 * their bytes. Cyberpunk 2077 at 3024 x 1890 has 54 above it. */
#define HK_STORAGE_TARGET_MIN_TEXELS 1500000

/* Whether an image is a colour target that shaders write too, and may compress
 * all the same (hk_marks.h). One subresource: a transition then takes all of
 * it. */
static bool
hk_compresses_storage(struct hk_device *dev, const struct hk_image *image,
                      const VkImageCreateInfo *info)
{
   const VkImageUsageFlags2KHR usage = vk_image_usage_flags(info);
   const VkImageUsageFlags2KHR needed =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
   const VkImageUsageFlags2KHR allowed = needed | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageCreateFlags2KHR allowed_flags =
      VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
      VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
   const uint64_t texels = (uint64_t)info->extent.width * info->extent.height;

   if ((usage & needed) != needed || (usage & ~allowed) ||
       (image->vk.create_flags & ~allowed_flags) ||
       !hk_storage_targets_compress(
          &dev->dev, hk_physical_device_instance(hk_device_physical(dev))))
      return false;

   return info->tiling == VK_IMAGE_TILING_OPTIMAL &&
          info->imageType == VK_IMAGE_TYPE_2D && info->mipLevels == 1 &&
          info->arrayLayers == 1 && info->samples == VK_SAMPLE_COUNT_1_BIT &&
          image->plane_count == 1 && !image->vk.external_handle_types &&
          !vk_find_struct_const(info->pNext, WSI_IMAGE_CREATE_INFO_MESA) &&
          (texels >= HK_STORAGE_TARGET_MIN_TEXELS || HK_PERF(dev, STCOMPALL)) &&
          !hk_lies_in_rows(dev, info) &&
          hk_can_compress(&dev->dev, info->format, 0, info->extent.width,
                          info->extent.height, info->samples, info->flags,
                          usage & ~VK_IMAGE_USAGE_STORAGE_BIT, info->pNext,
                          true);
}

static enum ail_tiling
hk_map_tiling(struct hk_device *dev, const VkImageCreateInfo *info,
              uint64_t modifier)
{
   switch (info->tiling) {
   case VK_IMAGE_TILING_LINEAR:
      return AIL_TILING_LINEAR;

   case VK_IMAGE_TILING_OPTIMAL:
      if (!hk_lies_in_rows(dev, info))
         return AIL_TILING_GPU;

      perf_debug_dev(&dev->dev, "In rows: an r16 image of %u x %u, usage 0x%x",
                     info->extent.width, info->extent.height, info->usage);
      return AIL_TILING_LINEAR;

   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      return ail_drm_modifier_to_tiling(modifier);

   default:
      UNREACHABLE("invalid tiling");
   }
}

static enum ail_tiling
hk_map_compression(struct hk_device *dev, const VkImageCreateInfo *info,
                   unsigned plane, uint64_t modifier)
{
   switch (info->tiling) {
   case VK_IMAGE_TILING_LINEAR:
      return false;

   case VK_IMAGE_TILING_OPTIMAL:
      return !hk_lies_in_rows(dev, info) &&
             hk_can_compress_create_info(dev, plane, info, true);

   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      return ail_is_drm_modifier_compressed(modifier);

   default:
      UNREACHABLE("invalid tiling");
   }
}

static uint32_t
modifier_get_score(uint64_t mod)
{
   switch (mod) {
   /* First, as Gallium picks it: the display controller scans it out */
   case DRM_FORMAT_MOD_APPLE_INTERCHANGE:
      return 15;

   case DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED:
      return 10;

   case DRM_FORMAT_MOD_APPLE_GPU_TILED:
      return 5;

   case DRM_FORMAT_MOD_LINEAR:
      return 1;

   default:
      return 0;
   }
}

static uint64_t
choose_drm_format_mod(struct hk_device *dev, uint8_t plane_count,
                      const VkImageCreateInfo *info, uint32_t modifier_count,
                      const uint64_t *modifiers)
{
   uint64_t best_mod = UINT64_MAX;
   uint32_t best_score = 0;
   bool can_compress = true;

   for (uint8_t plane = 0; plane < plane_count; plane++) {
      if (!hk_can_compress_create_info(dev, plane, info, false))
         can_compress = false;
   }

   bool can_interchange =
      plane_count == 1 && info->imageType == VK_IMAGE_TYPE_2D &&
      info->mipLevels == 1 && info->arrayLayers == 1 &&
      hk_can_interchange(&dev->dev, info->format, info->extent.width,
                         info->extent.height, info->samples, info->flags,
                         info->usage, info->pNext);

   for (uint32_t i = 0; i < modifier_count; ++i) {
      if (!can_compress &&
          modifiers[i] == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED)
         continue;

      if (!can_interchange && modifiers[i] == DRM_FORMAT_MOD_APPLE_INTERCHANGE)
         continue;

      uint32_t score = modifier_get_score(modifiers[i]);
      if (score > best_score) {
         best_mod = modifiers[i];
         best_score = score;
      }
   }

   if (best_score > 0)
      return best_mod;
   else
      return DRM_FORMAT_MOD_INVALID;
}

static VkResult
hk_image_init(struct hk_device *dev, struct hk_image *image,
              const VkImageCreateInfo *pCreateInfo)
{
   vk_image_init(&dev->vk, &image->vk, pCreateInfo);

   if ((image->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
       image->vk.samples > 1) {
      image->vk.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
      image->vk.stencil_usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   }

   if (image->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
      image->vk.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   if (image->vk.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
      image->vk.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

   image->plane_count = vk_format_get_plane_count(pCreateInfo->format);
   image->disjoint = image->plane_count > 1 &&
                     (pCreateInfo->flags & VK_IMAGE_CREATE_DISJOINT_BIT);

   /* We do not support interleaved depth/stencil. Instead, we decompose to
    * a depth plane and a stencil plane.
    */
   if (image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      image->plane_count = 2;
   }

   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) {
      /* Sparse multiplane is not supported. Sparse depth/stencil not supported
       * on G13 so we're fine there too.
       */
      assert(image->plane_count == 1);
   }

   const struct VkImageDrmFormatModifierExplicitCreateInfoEXT
      *mod_explicit_info = NULL;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      assert(!image->vk.wsi_legacy_scanout);
      mod_explicit_info = vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

      uint64_t modifier = DRM_FORMAT_MOD_INVALID;

      if (mod_explicit_info) {
         modifier = mod_explicit_info->drmFormatModifier;
      } else {
         const struct VkImageDrmFormatModifierListCreateInfoEXT *mod_list_info =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

         modifier = choose_drm_format_mod(dev, image->plane_count, pCreateInfo,
                                          mod_list_info->drmFormatModifierCount,
                                          mod_list_info->pDrmFormatModifiers);
      }

      assert(modifier != DRM_FORMAT_MOD_INVALID);
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_INVALID);
      image->vk.drm_format_mod = modifier;
   }

   /* A decode picture takes the layout of the AVD's CAPTURE format: linear
    * NV12 or P010, its rows and chroma where the node puts them, the decoder's
    * reference copy and motion vectors after (hk_video.c) */
   if (hk_video_usage(image->vk.usage)) {
      struct hk_physical_device *pdev = hk_device_physical(dev);

      if (!hk_video_get_layout(pdev, pCreateInfo->format, pCreateInfo->pNext,
                               pCreateInfo->extent.width,
                               pCreateInfo->extent.height,
                               &image->video_layout))
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      image->video = true;
   }

   image->storage_compressed = hk_compresses_storage(dev, image, pCreateInfo);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(pCreateInfo->format);
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      VkFormat format =
         ycbcr_info ? ycbcr_info->planes[plane].format : pCreateInfo->format;

      if (format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         format = (plane == 0) ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_S8_UINT;
      }

      const uint8_t width_scale =
         ycbcr_info ? ycbcr_info->planes[plane].denominator_scales[0] : 1;
      const uint8_t height_scale =
         ycbcr_info ? ycbcr_info->planes[plane].denominator_scales[1] : 1;

      uint32_t linear_stride_B = 0;
      if (mod_explicit_info &&
          image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR)
         linear_stride_B = mod_explicit_info->pPlaneLayouts[plane].rowPitch;

      /* An exporter places each plane itself: a VA-API NV12 surface's chroma
       * plane sits at its own offset in the one buffer, not after the luma
       * plane's size as hk would put it.
       */
      if (mod_explicit_info) {
         image->planes[plane].explicit_offset = true;
         image->planes[plane].offset_B =
            mod_explicit_info->pPlaneLayouts[plane].offset;
      }

      if (image->video) {
         linear_stride_B = image->video_layout.pitch_B;
         image->planes[plane].explicit_offset = true;
         image->planes[plane].offset_B =
            plane ? image->video_layout.chroma_offset_B : 0;
      }

      bool compressed =
         image->storage_compressed ||
         (!image->video && hk_map_compression(dev, pCreateInfo, plane,
                                              image->vk.drm_format_mod));

      image->planes[plane].layout = (struct ail_layout){
         .tiling = image->video
                      ? AIL_TILING_LINEAR
                      : hk_map_tiling(dev, pCreateInfo, image->vk.drm_format_mod),
         .compressed = compressed,
         .mipmapped_z = pCreateInfo->imageType == VK_IMAGE_TYPE_3D,
         .format = hk_format_to_pipe_format(format),

         .linear_stride_B = linear_stride_B,

         .width_px = pCreateInfo->extent.width / width_scale,
         .height_px = pCreateInfo->extent.height / height_scale,
         .depth_px = MAX2(pCreateInfo->extent.depth, pCreateInfo->arrayLayers),

         .levels = pCreateInfo->mipLevels,
         .sample_count_sa = pCreateInfo->samples,
         .writeable_image = !compressed,

         /* TODO: Maybe optimize this, our GL driver doesn't bother though */
         .renderable = true,
      };

      ail_make_miptree(&image->planes[plane].layout);

      if (image->storage_compressed)
         image->planes[plane].layout.size_B =
            image->planes[plane].layout.metadata_offset_B;
   }

   return VK_SUCCESS;
}

static VkResult
hk_image_plane_alloc_vma(struct hk_device *dev, struct hk_image_plane *plane,
                         VkImageCreateFlags create_flags)
{
   const bool sparse_bound = create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   const bool sparse_resident =
      create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
   assert(sparse_bound || !sparse_resident);

   if (sparse_bound) {
      uint64_t size = align64(plane->layout.size_B, HK_SPARSE_ALIGN_B);
      plane->va = agx_va_alloc(&dev->dev, size, AIL_PAGESIZE, 0, 0);
      if (plane->va == NULL) {
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Sparse VMA allocation failed");
      }

      plane->addr = plane->va->addr;
      hk_va_alias_on(dev);

      /* Reads use the hardware texture unit's sparse handling, which gives
       * residency queries too, but for the mip tail, which no sparse map
       * covers, and for software texture atomics, which take the texel's
       * address. On G15 an unbound page of an image with sparse residency is
       * unmapped: both read 0 there, and the PBE's stores are dropped. No
       * depth or stencil image has sparse residency, so no other unit reaches
       * one.
       *
       * Otherwise bind scratch pages to discard writes. An atomic or a read of
       * an unbound mip tail then returns what was last written to them.
       */
      VkResult result = sparse_resident && hk_unbound_unmapped(dev)
                           ? hk_bind_unbound(dev, plane->va, size)
                           : hk_bind_scratch(dev, plane->va, 0, size, true);
      if (result != VK_SUCCESS)
         return vk_errorf(dev, result, "Sparse binding failed");
   }

   if (sparse_resident) {
      plane->sparse_map =
         agx_bo_create(&dev->dev, plane->layout.sparse_table_size_B,
                       AIL_PAGESIZE, 0, "Sparse map");
      if (plane->sparse_map == NULL) {
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Sparse map allocation failed");
      }

      /* Zero-initialize the sparse map. This ensures all tiles are disabled,
       * which provides correct behaviour for unmapped tiles.
       */
      memset(agx_bo_map(plane->sparse_map), 0,
             plane->layout.sparse_table_size_B);
   }

   return VK_SUCCESS;
}

static void
hk_image_plane_finish(struct hk_device *dev, struct hk_image_plane *plane,
                      VkImageCreateFlags create_flags,
                      const VkAllocationCallbacks *pAllocator)
{
   if (plane->va) {
      agx_va_free(&dev->dev, plane->va, true);
   }

   agx_bo_unreference(&dev->dev, plane->sparse_map);
}

static void
hk_image_finish(struct hk_device *dev, struct hk_image *image,
                const VkAllocationCallbacks *pAllocator)
{
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      hk_image_plane_finish(dev, &image->planes[plane], image->vk.create_flags,
                            pAllocator);
   }

   hk_image_unbind_marks(dev, image);
   vk_image_finish(&image->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_image *image;
   VkResult result;

   if (wsi_common_is_swapchain_image(pCreateInfo))
      return wsi_common_create_swapchain_image(&pdev->wsi_device, pCreateInfo,
                                               pImage);

   image = vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*image), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!image)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = hk_image_init(dev, image, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, image);
      return result;
   }

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      result = hk_image_plane_alloc_vma(dev, &image->planes[plane],
                                        image->vk.create_flags);
      if (result != VK_SUCCESS) {
         hk_image_finish(dev, image, pAllocator);
         vk_free2(&dev->vk.alloc, pAllocator, image);
         return result;
      }
   }

   *pImage = hk_image_to_handle(image);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyImage(VkDevice device, VkImage _image,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_image, image, _image);

   if (!image)
      return;

   hk_image_finish(dev, image, pAllocator);
   vk_free2(&dev->vk.alloc, pAllocator, image);
}

static void
hk_image_plane_add_req(struct hk_image_plane *plane, bool sparse,
                       uint64_t *size_B, uint32_t *align_B)
{
   unsigned plane_align_B = sparse ? HK_SPARSE_ALIGN_B : HK_PLANE_ALIGN_B;
   assert(util_is_power_of_two_or_zero64(*align_B));
   assert(util_is_power_of_two_or_zero64(plane_align_B));

   *align_B = MAX2(*align_B, plane_align_B);

   if (plane->explicit_offset) {
      *size_B = MAX2(*size_B, plane->offset_B + plane->layout.size_B);
      return;
   }

   *size_B = align64(*size_B, plane_align_B);
   *size_B += plane->layout.size_B;
}

static void
hk_get_image_memory_requirements(struct hk_device *dev, struct hk_image *image,
                                 VkImageAspectFlags aspects,
                                 VkMemoryRequirements2 *pMemoryRequirements)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   uint32_t memory_types = (1 << pdev->mem_type_count) - 1;
   bool sparse =
      image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT);

   uint64_t size_B = 0;
   uint32_t align_B = 0;
   if (image->disjoint) {
      uint8_t plane = hk_image_aspects_to_plane(image, aspects);
      hk_image_plane_add_req(&image->planes[plane], sparse, &size_B, &align_B);
   } else {
      for (unsigned plane = 0; plane < image->plane_count; plane++)
         hk_image_plane_add_req(&image->planes[plane], sparse, &size_B,
                                &align_B);
   }

   /* For sparse binding, we need to pad to the standard alignment so we don't
    * clobber over things when we bind memory.
    */
   if (sparse) {
      size_B = align64(size_B, align_B);
   }

   /* A decode picture is a dma-buf the AVD writes from its start, the motion
    * vectors last (hk_video_picture_size): at the start of memory of the type
    * that can be exported */
   if (image->video) {
      memory_types = BITFIELD_BIT(pdev->video.mem_type);
      align_B = MAX2(align_B, 16384);
      size_B = align64(MAX2(size_B, image->video_layout.size_B), 16384);
   }

   pMemoryRequirements->memoryRequirements.memoryTypeBits = memory_types;
   pMemoryRequirements->memoryRequirements.alignment = align_B;
   pMemoryRequirements->memoryRequirements.size = size_B;

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = ext;
         dedicated->prefersDedicatedAllocation = image->video;
         dedicated->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetImageMemoryRequirements2(VkDevice device,
                               const VkImageMemoryRequirementsInfo2 *pInfo,
                               VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_image, image, pInfo->image);

   const VkImagePlaneMemoryRequirementsInfo *plane_info =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   const VkImageAspectFlags aspects =
      image->disjoint ? plane_info->planeAspect : image->vk.aspects;

   hk_get_image_memory_requirements(dev, image, aspects, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceImageMemoryRequirements(VkDevice device,
                                    const VkDeviceImageMemoryRequirements *pInfo,
                                    VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   ASSERTED VkResult result;
   struct hk_image image = {0};

   result = hk_image_init(dev, &image, pInfo->pCreateInfo);
   assert(result == VK_SUCCESS);

   const VkImageAspectFlags aspects =
      image.disjoint ? pInfo->planeAspect : image.vk.aspects;

   hk_get_image_memory_requirements(dev, &image, aspects, pMemoryRequirements);

   hk_image_finish(dev, &image, NULL);
}

static VkSparseImageMemoryRequirements
hk_fill_sparse_image_memory_reqs(const struct ail_layout *layout,
                                 VkImageType type, VkImageAspectFlags aspects)
{
   VkSparseImageFormatProperties sparse_format_props =
      hk_fill_sparse_image_fmt_props(layout->format, layout->sample_count_sa,
                                     type, aspects);

   unsigned tail_level = layout->mip_tail_first_lod;
   assert(tail_level <= layout->levels);
   VkSparseImageMemoryRequirements sparse_memory_reqs = {
      .formatProperties = sparse_format_props,
      .imageMipTailFirstLod = layout->mip_tail_first_lod,
      .imageMipTailStride = 0,
   };

   /* imageMipTailSize must be aligned to the sparse block size (65k). This
    * requires us to manage the miptail manually, because 16k is the actual
    * hardware alignment here so we need to give the illusion of extra
    * padding. Annoying!
    */
   if (tail_level == 0) {
      sparse_memory_reqs.imageMipTailSize =
         align64(layout->size_B, HK_SPARSE_ALIGN_B);

      sparse_memory_reqs.imageMipTailOffset = 0;
   } else if (tail_level < layout->levels) {
      sparse_memory_reqs.imageMipTailSize =
         align64(layout->mip_tail_stride * layout->depth_px, HK_SPARSE_ALIGN_B);

      /* TODO: sparse metadata */
      sparse_memory_reqs.imageMipTailOffset = HK_MIP_TAIL_START_OFFSET;
   } else {
      sparse_memory_reqs.imageMipTailSize = 0;
      sparse_memory_reqs.imageMipTailOffset = HK_MIP_TAIL_START_OFFSET;
   }

   return sparse_memory_reqs;
}

static void
hk_get_image_sparse_memory_requirements(
   struct hk_device *dev, struct hk_image *image, VkImageAspectFlags aspects,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   VK_OUTARRAY_MAKE_TYPED(VkSparseImageMemoryRequirements2, out,
                          pSparseMemoryRequirements,
                          pSparseMemoryRequirementCount);

   /* From the Vulkan 1.3.279 spec:
    *
    *    "The sparse image must have been created using the
    *    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT flag to retrieve valid sparse
    *    image memory requirements."
    */
   if (!(image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT))
      return;

   /* We don't support multiplane sparse for now */
   if (image->plane_count > 1)
      return;

   vk_outarray_append_typed(VkSparseImageMemoryRequirements2, &out, reqs)
   {
      reqs->memoryRequirements = hk_fill_sparse_image_memory_reqs(
         &image->planes[0].layout, image->vk.image_type, aspects);
   };
}

VKAPI_ATTR void VKAPI_CALL
hk_GetImageSparseMemoryRequirements2(
   VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_image, image, pInfo->image);

   const VkImageAspectFlags aspects = image->vk.aspects;

   hk_get_image_sparse_memory_requirements(dev, image, aspects,
                                           pSparseMemoryRequirementCount,
                                           pSparseMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceImageSparseMemoryRequirements(
   VkDevice device, const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   ASSERTED VkResult result;
   struct hk_image image = {0};

   result = hk_image_init(dev, &image, pInfo->pCreateInfo);
   assert(result == VK_SUCCESS);

   const VkImageAspectFlags aspects =
      image.disjoint ? pInfo->planeAspect : image.vk.aspects;

   hk_get_image_sparse_memory_requirements(dev, &image, aspects,
                                           pSparseMemoryRequirementCount,
                                           pSparseMemoryRequirements);

   hk_image_finish(dev, &image, NULL);
}

static void
hk_get_image_subresource_layout(UNUSED struct hk_device *dev,
                                struct hk_image *image,
                                const VkImageSubresource2KHR *pSubresource,
                                VkSubresourceLayout2KHR *pLayout)
{
   const VkImageSubresource *isr = &pSubresource->imageSubresource;

   const uint8_t p = hk_image_aspects_to_plane(image, isr->aspectMask);
   const struct hk_image_plane *plane = &image->planes[p];

   uint64_t offset_B = 0;
   if (plane->explicit_offset) {
      offset_B = plane->offset_B;
   } else if (!image->disjoint) {
      uint32_t align_B = 0;
      /* TODO: sparse? */
      for (unsigned plane = 0; plane < p; plane++)
         hk_image_plane_add_req(&image->planes[plane], false, &offset_B,
                                &align_B);
   }
   offset_B +=
      ail_get_layer_level_B(&plane->layout, isr->arrayLayer, isr->mipLevel);

   bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;

   pLayout->subresourceLayout = (VkSubresourceLayout){
      .offset = offset_B,
      .size = ail_get_level_size_B(&plane->layout, isr->mipLevel),

      /* From the spec:
       *
       *     It is legal to call vkGetImageSubresourceLayout2KHR with a image
       *     created with tiling equal to VK_IMAGE_TILING_OPTIMAL, but the
       * members of VkSubresourceLayout2KHR::subresourceLayout will have
       * undefined values in this case.
       *
       * So don't collapse with mips.
       */
      .rowPitch = isr->mipLevel
                     ? 0
                     : ail_get_wsi_stride_B(&plane->layout, isr->mipLevel),
      .arrayPitch = is_3d ? 0 : plane->layout.layer_stride_B,
      .depthPitch = is_3d ? plane->layout.layer_stride_B : 0,
   };

   VkSubresourceHostMemcpySizeEXT *memcpy_size =
      vk_find_struct(pLayout, SUBRESOURCE_HOST_MEMCPY_SIZE_EXT);
   if (memcpy_size) {
      memcpy_size->size = pLayout->subresourceLayout.size;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetImageSubresourceLayout2KHR(VkDevice device, VkImage _image,
                                 const VkImageSubresource2KHR *pSubresource,
                                 VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_image, image, _image);

   hk_get_image_subresource_layout(dev, image, pSubresource, pLayout);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceImageSubresourceLayoutKHR(
   VkDevice device, const VkDeviceImageSubresourceInfoKHR *pInfo,
   VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   ASSERTED VkResult result;
   struct hk_image image = {0};

   result = hk_image_init(dev, &image, pInfo->pCreateInfo);
   assert(result == VK_SUCCESS);

   hk_get_image_subresource_layout(dev, &image, pInfo->pSubresource, pLayout);

   hk_image_finish(dev, &image, NULL);
}

static void
hk_image_plane_bind(struct hk_device *dev, struct hk_image_plane *plane,
                    struct hk_device_memory *mem, uint64_t base_B,
                    uint64_t *offset_B)
{
   /* an imported plane where its exporter put it, from the binding's offset */
   if (plane->explicit_offset)
      *offset_B = base_B + plane->offset_B;
   else
      *offset_B = align64(*offset_B, HK_PLANE_ALIGN_B);

   if (plane->va) {
#if 0
      agx_bo_bind_vma(dev->ws_dev,
                             mem->bo,
                             plane->addr,
                             plane->va,
                             *offset_B,
                             plane->nil.pte_kind);
#endif
      UNREACHABLE("todo");
   } else {
      plane->addr = mem->bo->va->addr + *offset_B;
      plane->metadata_addr = plane->addr + plane->layout.metadata_offset_B;
      plane->map = agx_bo_map(mem->bo) + *offset_B;
      plane->rem = mem->bo->size - (*offset_B);
   }

   *offset_B += plane->layout.size_B;
}

/*
 * G15 decodes a zeroed subtile mode as a compressed block, so a compressed
 * image not yet written would read back garbage where an uncompressed one
 * reads its memory. As Gallium at creation, mark every subtile uncompressed
 * when the image is bound (Apple's memory is always mapped), but only in memory
 * Honeykrisp allocated: imported memory holds its exporter's image, and an
 * alias shares its contents with an image already bound.
 */
static void
hk_image_plane_init_metadata(struct hk_device *dev,
                             struct hk_image_plane *plane)
{
   const struct ail_layout *layout = &plane->layout;

   if (dev->dev.params.gpu_generation < 15 || !layout->compressed)
      return;

   ail_init_metadata_g15(layout, plane->map);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BindImageMemory2(VkDevice device, uint32_t bindInfoCount,
                    const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; ++i) {
      VK_FROM_HANDLE(hk_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(hk_image, image, pBindInfos[i].image);
      bool alias = image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT;

      /* Ignore this struct on Android, we cannot access swapchain structures
       * there. */
#ifdef HK_USE_WSI_PLATFORM
      if (!mem) {
         const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
            vk_find_struct_const(pBindInfos[i].pNext,
                                 BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);
         assert(swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE);
         mem = hk_device_memory_from_handle(wsi_common_get_memory(
            swapchain_info->swapchain, swapchain_info->imageIndex));

         /* The swapchain's own image is bound to it already */
         alias = true;
      }
#endif

      assert(mem);
      bool init_metadata =
         !alias && !mem->vk.import_handle_type && !image->storage_compressed;
      uint64_t offset_B = pBindInfos[i].memoryOffset;
      if (image->disjoint) {
         const VkBindImagePlaneMemoryInfo *plane_info = vk_find_struct_const(
            pBindInfos[i].pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
         uint8_t plane =
            hk_image_aspects_to_plane(image, plane_info->planeAspect);
         hk_image_plane_bind(dev, &image->planes[plane], mem,
                             pBindInfos[i].memoryOffset, &offset_B);

         if (init_metadata)
            hk_image_plane_init_metadata(dev, &image->planes[plane]);
      } else {
         for (unsigned plane = 0; plane < image->plane_count; plane++) {
            hk_image_plane_bind(dev, &image->planes[plane], mem,
                                pBindInfos[i].memoryOffset, &offset_B);

            if (init_metadata)
               hk_image_plane_init_metadata(dev, &image->planes[plane]);
         }
      }

      if (image->video) {
         image->video_mem = mem;
         image->video_offset = pBindInfos[i].memoryOffset;

         /* The CPU may hold lines of the new memory (the kernel zeroed its
          * pages), which the AVD's writes would pass under */
         hk_video_invalidate(image);
      }

      VkResult bound = VK_SUCCESS;
      if (image->storage_compressed)
         bound = hk_image_bind_marks(dev, image);

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status != NULL && status->pResult != NULL)
         *status->pResult = bound;

      if (bound != VK_SUCCESS)
         result = bound;
   }

   return result;
}

static uint32_t
hk_plane_index(VkFormat format, VkImageAspectFlags aspect_mask)
{
   switch (aspect_mask) {
   default:
      assert(aspect_mask != VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT);
      return 0;
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return 1;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return 2;
   case VK_IMAGE_ASPECT_STENCIL_BIT:
      return format == VK_FORMAT_D32_SFLOAT_S8_UINT;
   }
}

static void
hk_copy_memory_to_image(struct hk_device *device, struct hk_image *dst_image,
                        const VkMemoryToImageCopyEXT *info, bool copy_memcpy)
{
   unsigned plane =
      hk_plane_index(dst_image->vk.format, info->imageSubresource.aspectMask);
   const struct ail_layout *layout = &dst_image->planes[plane].layout;

   VkOffset3D offset = info->imageOffset;
   VkExtent3D extent = info->imageExtent;
   uint64_t src_width = info->memoryRowLength ?: extent.width;
   uint64_t src_height = info->memoryImageHeight ?: extent.height;

   uint32_t blocksize_B = util_format_get_blocksize(layout->format);

   /* Align width and height to block */
   src_width =
      DIV_ROUND_UP(src_width, util_format_get_blockwidth(layout->format));
   src_height =
      DIV_ROUND_UP(src_height, util_format_get_blockheight(layout->format));

   uint64_t src_pitch = src_width * blocksize_B;

   unsigned start_layer = (dst_image->vk.image_type == VK_IMAGE_TYPE_3D)
                             ? offset.z
                             : info->imageSubresource.baseArrayLayer;
   uint32_t layers =
      MAX2(extent.depth, vk_image_subresource_layer_count(
                            &dst_image->vk, &info->imageSubresource));

   unsigned level = info->imageSubresource.mipLevel;
   uint64_t image_offset = ail_get_layer_level_B(layout, start_layer, level);
   uint64_t dst_layer_stride = layout->layer_stride_B;
   uint64_t src_layer_stride = copy_memcpy
                                  ? ail_get_level_size_B(layout, level)
                                  : (src_width * src_height * blocksize_B);
   bool tiled = ail_is_level_twiddled_uncompressed(
      layout, info->imageSubresource.mipLevel);

   const char *src = (const char *)info->pHostPointer;
   char *dst = (char *)dst_image->planes[plane].map + image_offset;
   for (unsigned layer = 0; layer < layers;
        layer++, src += src_layer_stride, dst += dst_layer_stride) {
      if (copy_memcpy) {
         memcpy(dst, src, ail_get_level_size_B(layout, level));
      } else if (!tiled) {
         uint64_t dst_pitch = ail_get_linear_stride_B(layout, level);
         /*TODO:comp*/
         for (unsigned y = 0; y < extent.height; y++) {
            memcpy(dst + dst_pitch * (y + offset.y) + offset.x * blocksize_B,
                   src + src_pitch * y, extent.width * blocksize_B);
         }
      } else {
         ail_tile(dst, (void *)src, layout, level, src_pitch, offset.x,
                  offset.y, extent.width, extent.height);
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CopyMemoryToImageEXT(VkDevice _device,
                        const VkCopyMemoryToImageInfoEXT *info)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_image, dst_image, info->dstImage);

   for (unsigned i = 0; i < info->regionCount; i++) {
      hk_copy_memory_to_image(device, dst_image, &info->pRegions[i],
                              info->flags & VK_HOST_IMAGE_COPY_MEMCPY_EXT);
   }

   return VK_SUCCESS;
}

static void
hk_copy_image_to_memory(struct hk_device *device, struct hk_image *src_image,
                        const VkImageToMemoryCopyEXT *info, bool copy_memcpy)
{
   unsigned plane =
      hk_plane_index(src_image->vk.format, info->imageSubresource.aspectMask);
   const struct ail_layout *layout = &src_image->planes[plane].layout;

   VkOffset3D offset = info->imageOffset;
   VkExtent3D extent = info->imageExtent;
   uint64_t dst_width = info->memoryRowLength ?: extent.width;
   uint64_t dst_height = info->memoryImageHeight ?: extent.height;

#if 0
   copy_compressed(src_image->vk.format, &offset, &extent, &dst_width,
                   &dst_height);
#endif

   uint32_t blocksize_B = util_format_get_blocksize(layout->format);

   /* Align width and height to block */
   dst_width =
      DIV_ROUND_UP(dst_width, util_format_get_blockwidth(layout->format));
   dst_height =
      DIV_ROUND_UP(dst_height, util_format_get_blockheight(layout->format));

   uint64_t dst_pitch = dst_width * blocksize_B;

   unsigned start_layer = (src_image->vk.image_type == VK_IMAGE_TYPE_3D)
                             ? offset.z
                             : info->imageSubresource.baseArrayLayer;
   uint32_t layers =
      MAX2(extent.depth, vk_image_subresource_layer_count(
                            &src_image->vk, &info->imageSubresource));
   unsigned level = info->imageSubresource.mipLevel;

   uint64_t image_offset = ail_get_layer_level_B(layout, start_layer, level);
   uint64_t src_layer_stride = layout->layer_stride_B;
   uint64_t dst_layer_stride = copy_memcpy
                                  ? ail_get_level_size_B(layout, level)
                                  : (dst_width * dst_height * blocksize_B);

   bool tiled = ail_is_level_twiddled_uncompressed(
      layout, info->imageSubresource.mipLevel);

   const char *src = (const char *)src_image->planes[plane].map + image_offset;
   char *dst = (char *)info->pHostPointer;
   for (unsigned layer = 0; layer < layers;
        layer++, src += src_layer_stride, dst += dst_layer_stride) {

      if (copy_memcpy) {
         memcpy(dst, src, dst_layer_stride);
      } else if (!tiled) {
         /* TODO: comp */
         uint64_t src_pitch = ail_get_linear_stride_B(layout, level);
         for (unsigned y = 0; y < extent.height; y++) {
            memcpy(dst + dst_pitch * y,
                   src + src_pitch * (y + offset.y) + offset.x * blocksize_B,
                   extent.width * blocksize_B);
         }
      } else {
         ail_detile((void *)src, dst, layout, info->imageSubresource.mipLevel,
                    dst_pitch, offset.x, offset.y, extent.width, extent.height);
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CopyImageToMemoryEXT(VkDevice _device,
                        const VkCopyImageToMemoryInfoEXT *info)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_image, image, info->srcImage);

   /* A decode picture: drop what the CPU holds of it before and after, so
    * neither this read nor a GPU's after the next decode sees stale lines */
   hk_video_invalidate(image);

   for (unsigned i = 0; i < info->regionCount; i++) {
      hk_copy_image_to_memory(device, image, &info->pRegions[i],
                              info->flags & VK_HOST_IMAGE_COPY_MEMCPY_EXT);
   }

   hk_video_invalidate(image);

   return VK_SUCCESS;
}

static void
hk_copy_image_to_image_cpu(struct hk_device *device, struct hk_image *src_image,
                           struct hk_image *dst_image, const VkImageCopy2 *info,
                           bool copy_memcpy)
{
   unsigned src_plane =
      hk_plane_index(src_image->vk.format, info->srcSubresource.aspectMask);
   unsigned dst_plane =
      hk_plane_index(dst_image->vk.format, info->dstSubresource.aspectMask);

   const struct ail_layout *src_layout = &src_image->planes[src_plane].layout;
   const struct ail_layout *dst_layout = &dst_image->planes[dst_plane].layout;

   VkOffset3D src_offset = info->srcOffset;
   VkOffset3D dst_offset = info->dstOffset;
   VkExtent3D extent = info->extent;
   uint32_t layers_to_copy = MAX2(
      info->extent.depth,
      vk_image_subresource_layer_count(&src_image->vk, &info->srcSubresource));

   /* See comment above. */
#if 0
   copy_compressed(src_image->vk.format, &src_offset, &extent, NULL, NULL);
   copy_compressed(dst_image->vk.format, &dst_offset, NULL, NULL, NULL);
#endif

   unsigned src_start_layer = (src_image->vk.image_type == VK_IMAGE_TYPE_3D)
                                 ? src_offset.z
                                 : info->srcSubresource.baseArrayLayer;
   unsigned dst_start_layer = (dst_image->vk.image_type == VK_IMAGE_TYPE_3D)
                                 ? dst_offset.z
                                 : info->dstSubresource.baseArrayLayer;

   uint64_t src_layer_stride = src_layout->layer_stride_B;
   uint64_t dst_layer_stride = dst_layout->layer_stride_B;

   uint32_t dst_block_B = util_format_get_blocksize(dst_layout->format);
   uint32_t src_block_B = util_format_get_blocksize(src_layout->format);

   uint64_t src_image_offset = ail_get_layer_level_B(
      src_layout, src_start_layer, info->srcSubresource.mipLevel);
   uint64_t dst_image_offset = ail_get_layer_level_B(
      dst_layout, dst_start_layer, info->dstSubresource.mipLevel);

   bool src_tiled = ail_is_level_twiddled_uncompressed(
      src_layout, info->srcSubresource.mipLevel);
   bool dst_tiled = ail_is_level_twiddled_uncompressed(
      dst_layout, info->dstSubresource.mipLevel);

   const char *src =
      (const char *)src_image->planes[src_plane].map + src_image_offset;
   char *dst = (char *)dst_image->planes[dst_plane].map + dst_image_offset;
   for (unsigned layer = 0; layer < layers_to_copy;
        layer++, src += src_layer_stride, dst += dst_layer_stride) {

      if (copy_memcpy) {
         uint64_t src_size =
            ail_get_level_size_B(src_layout, info->srcSubresource.mipLevel);
         uint64_t dst_size =
            ail_get_level_size_B(dst_layout, info->dstSubresource.mipLevel);

         assert(src_size == dst_size);
         memcpy(dst, src, src_size);
      } else if (!src_tiled && !dst_tiled) {
         /* TODO comp */
         uint64_t src_pitch =
            ail_get_linear_stride_B(src_layout, info->srcSubresource.mipLevel);

         uint64_t dst_pitch =
            ail_get_linear_stride_B(dst_layout, info->dstSubresource.mipLevel);

         for (unsigned y = 0; y < extent.height; y++) {
            memcpy(dst + dst_pitch * (y + dst_offset.y) +
                      dst_offset.x * dst_block_B,
                   src + src_pitch * (y + src_offset.y) +
                      src_offset.x * src_block_B,
                   extent.width * src_block_B);
         }
      } else if (!src_tiled) {
         UNREACHABLE("todo");
#if 0
         fdl6_memcpy_linear_to_tiled(
            dst_offset.x, dst_offset.y, extent.width, extent.height, dst,
            src + src_pitch * src_offset.y + src_offset.x * src_layout->cpp,
            dst_layout, info->dstSubresource.mipLevel, src_pitch,
            &device->physical_device->ubwc_config);
#endif
      } else if (!dst_tiled) {
         UNREACHABLE("todo");
#if 0
         fdl6_memcpy_tiled_to_linear(
            src_offset.x, src_offset.y, extent.width, extent.height,
            dst + dst_pitch * dst_offset.y + dst_offset.x * dst_layout->cpp,
            src, src_layout, info->dstSubresource.mipLevel, dst_pitch,
            &device->physical_device->ubwc_config);
#endif
      } else {
         unsigned src_level = info->srcSubresource.mipLevel;
         unsigned dst_level = info->dstSubresource.mipLevel;
         uint32_t block_width = src_layout->tilesize_el[src_level].width_el;
         uint32_t block_height = src_layout->tilesize_el[src_level].height_el;

         /* Twiddled images have a single "tile" sized to the entire image, so
          * break it up so we'll fit.
          */
         if (src_layout->tiling == AIL_TILING_TWIDDLED) {
            block_width = block_height = MIN2(block_width, 32);
         }

         /* Work tile-by-tile, holding the unswizzled tile in a temporary
          * buffer.
          */
         uint64_t temp_tile[AIL_PAGESIZE / sizeof(uint64_t)];
         uint32_t temp_pitch = block_width * src_block_B;
         assert(temp_pitch * block_height <= sizeof(temp_tile));

         /* The copy counts in pixels: whole blocks, for an ASTC block of 5 or
          * 6 pixels too */
         block_width *= util_format_get_blockwidth(src_layout->format);
         block_height *= util_format_get_blockheight(src_layout->format);

         for (unsigned by = src_offset.y / block_height;
              by * block_height < src_offset.y + extent.height; by++) {
            uint32_t src_y_start = MAX2(src_offset.y, by * block_height);
            uint32_t dst_y_start = src_y_start - src_offset.y + dst_offset.y;
            uint32_t height =
               MIN2((by + 1) * block_height, src_offset.y + extent.height) -
               src_y_start;
            for (unsigned bx = src_offset.x / block_width;
                 bx * block_width < src_offset.x + extent.width; bx++) {
               uint32_t src_x_start = MAX2(src_offset.x, bx * block_width);
               uint32_t dst_x_start = src_x_start - src_offset.x + dst_offset.x;
               uint32_t width =
                  MIN2((bx + 1) * block_width, src_offset.x + extent.width) -
                  src_x_start;

               ail_detile((void *)src, temp_tile, src_layout, src_level,
                          temp_pitch, src_x_start, src_y_start, width, height);
               ail_tile(dst, temp_tile, dst_layout, dst_level, temp_pitch,
                        dst_x_start, dst_y_start, width, height);
            }
         }
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CopyImageToImageEXT(VkDevice _device,
                       const VkCopyImageToImageInfoEXT *pCopyImageToImageInfo)
{
   VK_FROM_HANDLE(hk_device, device, _device);
   VK_FROM_HANDLE(hk_image, src_image, pCopyImageToImageInfo->srcImage);
   VK_FROM_HANDLE(hk_image, dst_image, pCopyImageToImageInfo->dstImage);

   hk_video_invalidate(src_image);
   bool copy_memcpy =
      pCopyImageToImageInfo->flags & VK_HOST_IMAGE_COPY_MEMCPY_EXT;

   for (uint32_t i = 0; i < pCopyImageToImageInfo->regionCount; ++i) {
      if (src_image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         VkImageCopy2 info = pCopyImageToImageInfo->pRegions[i];
         u_foreach_bit(b, info.dstSubresource.aspectMask) {
            info.srcSubresource.aspectMask = BITFIELD_BIT(b);
            info.dstSubresource.aspectMask = BITFIELD_BIT(b);
            hk_copy_image_to_image_cpu(device, src_image, dst_image, &info,
                                       copy_memcpy);
         }
         continue;
      }

      hk_copy_image_to_image_cpu(device, src_image, dst_image,
                                 pCopyImageToImageInfo->pRegions + i,
                                 copy_memcpy);
   }

   hk_video_invalidate(src_image);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_TransitionImageLayoutEXT(
   VkDevice device, uint32_t transitionCount,
   const VkHostImageLayoutTransitionInfoEXT *transitions)
{
   /* We don't do anything with layouts so this should be a no-op */
   return VK_SUCCESS;
}
