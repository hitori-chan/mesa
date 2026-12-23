/*
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_descriptor_heap on G15: the descriptors written to the application's
 * memory and the heaps bound (hk_descriptor_heap.h). The shaders' side is
 * hk_nir_lower_descriptor_heap.c. */

#include "hk_descriptor_heap.h"

#include "agx_helpers.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"

#include "util/half_float.h"
#include "vk_format.h"

static void
write_image(struct hk_device *dev, VkDescriptorType type,
            const VkImageDescriptorInfoEXT *info,
            const VkHostAddressRangeEXT *dst)
{
   const bool storage = type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   const bool reads_min_lod =
      hk_physical_device_instance(hk_device_physical(dev))
         ->drirc.misc.image_view_min_lod;

   if (info == NULL) {
      struct hk_heap_image_descriptor desc = {};
      agx_set_null_texture(&desc.tex, true);

      if (storage)
         agx_set_null_pbe(&desc.pbe, true);
      else if (reads_min_lod)
         desc.fetch = desc.tex;

      memcpy(dst->address, &desc, sizeof(desc));
      return;
   }

   struct hk_image_view view;
   hk_image_view_init_heap(dev, &view, info->pView, type);

   /* A YCbCr view's planes are adjacent descriptors */
   for (unsigned p = 0;
        p < view.plane_count &&
        (p + 1) * sizeof(struct hk_heap_image_descriptor) <= dst->size;
        ++p) {
      struct hk_heap_image_descriptor desc = {};

      if (storage) {
         desc.tex = view.planes[p].ro_storage;
         desc.pbe = view.planes[p].storage;
         desc.pbe_sw = view.planes[p].storage_g15_sw;
      } else {
         desc.tex = type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                       ? view.planes[p].ia
                       : view.planes[p].sampled;

         if (reads_min_lod) {
            float min_lod = MAX2(view.vk.min_lod - view.vk.base_mip_level, 0.0);

            desc.min_lod_fp16 = _mesa_float_to_half(min_lod);
            desc.min_lod_uint16 = min_lod;
            hk_g15_fetch_entry(&desc.fetch, &desc.tex, desc.min_lod_uint16);
         }
      }

      memcpy((uint8_t *)dst->address + p * sizeof(desc), &desc, sizeof(desc));
   }

   vk_image_view_finish(&view.vk);
}

static void
write_texel_buffer(struct hk_device *dev,
                   const VkTexelBufferDescriptorInfoEXT *info, void *dst)
{
   struct hk_heap_image_descriptor desc = {};

   if (info == NULL || info->addressRange.size == 0) {
      agx_set_null_texture(&desc.tex, true);
      agx_set_null_pbe(&desc.pbe, true);
      memcpy(dst, &desc, sizeof(desc));
      return;
   }

   const uint64_t addr = info->addressRange.address;
   const struct hk_sparse_range range = hk_find_sparse_range(dev, addr);
   enum pipe_format format = hk_format_to_pipe_format(info->format);
   unsigned blocksize_B = util_format_get_blocksize(format);

   hk_pack_texel_buffer_g15(format, range.ro_addr, addr,
                            info->addressRange.size / blocksize_B, &desc.tex,
                            &desc.pbe);

   if (range.residency) {
      uint32_t tail_el = hk_texel_buffer_tail_el(range.offset_B, blocksize_B);
      uint64_t word = hk_heap_pack_residency(
         range.residency, range.offset_B - tail_el * blocksize_B, blocksize_B);
      memcpy(desc.residency, &word, sizeof(word));
   }

   memcpy(dst, &desc, sizeof(desc));
}

static void
write_buffer(struct hk_device *dev, VkDescriptorType type,
             const VkDeviceAddressRangeEXT *range, void *dst)
{
   struct hk_buffer_address desc = {.base_addr = AGX_ZERO_PAGE_ADDRESS};

   if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
      desc.base_addr = range ? range->address : 0;
   } else if (range && range->size) {
      assert(range->size <= UINT32_MAX);
      desc.base_addr = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                          ? hk_find_sparse_range(dev, range->address).ro_addr
                          : range->address;
      desc.size = range->size;
   }

   memcpy(dst, &desc, sizeof(desc));
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_WriteResourceDescriptorsEXT(VkDevice device, uint32_t resourceCount,
                               const VkResourceDescriptorInfoEXT *pResources,
                               const VkHostAddressRangeEXT *pDescriptors)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   for (uint32_t i = 0; i < resourceCount; i++) {
      const VkResourceDescriptorInfoEXT *info = &pResources[i];

      switch (info->type) {
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         write_image(dev, info->type, info->data.pImage, &pDescriptors[i]);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_texel_buffer(dev, info->data.pTexelBuffer,
                            pDescriptors[i].address);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         write_buffer(dev, info->type, info->data.pAddressRange,
                      pDescriptors[i].address);
         break;

      default:
         UNREACHABLE("not a resource descriptor");
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_WriteSamplerDescriptorsEXT(VkDevice device, uint32_t samplerCount,
                              const VkSamplerCreateInfo *pSamplers,
                              const VkHostAddressRangeEXT *pDescriptors)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   for (uint32_t i = 0; i < samplerCount; i++) {
      struct vk_sampler_state state;
      struct hk_heap_sampler_descriptor desc;

      vk_sampler_state_init(&state, &pSamplers[i]);
      hk_pack_heap_sampler(hk_device_physical(dev), &state, false, &desc);
      memcpy(pDescriptors[i].address, &desc, sizeof(desc));
   }

   return VK_SUCCESS;
}

/* No capture and replay: an image has no opaque data */
VKAPI_ATTR VkResult VKAPI_CALL
hk_GetImageOpaqueCaptureDataEXT(UNUSED VkDevice device,
                                UNUSED uint32_t imageCount,
                                UNUSED const VkImage *pImages,
                                UNUSED VkHostAddressRangeEXT *pDatas)
{
   return VK_SUCCESS;
}

/* A heap serves every bind point, and binding one unbinds every set */
static void
bind_heap(struct hk_cmd_buffer *cmd, unsigned index,
          const VkBindHeapInfoEXT *info)
{
   struct hk_descriptor_state *states[] = {
      &cmd->state.gfx.descriptors,
      &cmd->state.cs.descriptors,
      &cmd->state.rt.descriptors,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(states); ++i) {
      struct hk_descriptor_state *desc = states[i];

      if (!desc->heap) {
         memset(desc->sets, 0, sizeof(desc->sets));
         desc->push_dirty = 0;
         desc->heap = true;
      }

      if (desc->root.sets[index] != info->heapRange.address) {
         desc->root.sets[index] = info->heapRange.address;
         desc->root_dirty = true;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindResourceHeapEXT(VkCommandBuffer commandBuffer,
                          const VkBindHeapInfoEXT *pBindInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   bind_heap(cmd, HK_HEAP_RESOURCE, pBindInfo);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBindSamplerHeapEXT(VkCommandBuffer commandBuffer,
                         const VkBindHeapInfoEXT *pBindInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   bind_heap(cmd, HK_HEAP_SAMPLER, pBindInfo);
}

void
hk_cmd_buffer_begin_heaps(struct hk_cmd_buffer *cmd,
                          const VkCommandBufferBeginInfo *pBeginInfo)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY)
      return;

   const VkCommandBufferInheritanceDescriptorHeapInfoEXT *info =
      vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                           COMMAND_BUFFER_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT);
   if (info == NULL)
      return;

   if (info->pSamplerHeapBindInfo)
      bind_heap(cmd, HK_HEAP_SAMPLER, info->pSamplerHeapBindInfo);

   if (info->pResourceHeapBindInfo)
      bind_heap(cmd, HK_HEAP_RESOURCE, info->pResourceHeapBindInfo);
}

/* Push data is the push constants' memory, for every bind point */
VKAPI_ATTR void VKAPI_CALL
hk_CmdPushDataEXT(VkCommandBuffer commandBuffer,
                  const VkPushDataInfoEXT *pPushDataInfo)
{
   const VkPushConstantsInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL,
      .offset = pPushDataInfo->offset,
      .size = pPushDataInfo->data.size,
      .pValues = pPushDataInfo->data.address,
   };

   hk_CmdPushConstants2KHR(commandBuffer, &info);
}
