/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "libagx/query.h"
#include "vulkan/vulkan_core.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_pack.h"
#include "agx_scratch.h"
#include "agx_tilebuffer.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_nir_ray_tracing.h"
#include "util/os_misc.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "pool.h"

#include <stdlib.h>

void
hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                            const VkCommandBufferBeginInfo *pBeginInfo)
{
}

void
hk_cmd_invalidate_compute_state(struct hk_cmd_buffer *cmd)
{
   memset(&cmd->state.cs, 0, sizeof(cmd->state.cs));
}

void
hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                           struct hk_api_shader *shader)
{
   cmd->state.cs.shader = shader;
}

void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   assert(cs->type == HK_CS_CDM);
   assert(cs->current + AGX_CDM_BARRIER_LENGTH < cs->end &&
          "caller must ensure space");

   cs->current = agx_cdm_barrier(cs->current, dev->dev.chip);

   cs->stats.flushes++;
}

void
hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                            struct agx_cdm_launch_word_0_packed launch,
                            uint32_t usc, struct agx_grid grid,
                            struct agx_workgroup wg)
{
   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);
   cs->stats.cmds++;

   if (dev->dev.params.gpu_generation >= 15 && !usc) {
      fprintf(stderr, "G15: dispatch skipped (no entry program)\n");
      return;
   }

   cs->current = agx_cdm_launch(cs->current, dev->dev.chip, grid, wg, launch,
                                dev->dev.shader_base, usc);

   hk_cdm_cache_flush(dev, cs);
}

void
hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                     struct agx_shader_info *info, uint32_t usc,
                     struct agx_grid grid, struct agx_workgroup local_size)
{
   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = info->texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(info->sampler_state_count, false);
      cfg.uniform_register_count = info->push_count;
      cfg.preshader_register_count = info->nr_preamble_gprs;
   }

   /* [tr] a ray-unit dispatch: HK_HWRT_LAUNCH=1 sets the launch's two
    * words Metal's ray-query kernels carry (metal-compute.md, The launch
    * block: word 0 bit 23, the complexity hint; word 1 18:0 0x60, the
    * thread-invariant spill), and with HK_HWRT_TRACE the launch's first two
    * words and the shader's coordinate registers (the entry program's
    * specTPR) print. The space first, so the launch lands at cs->current.
    */
   if (dev->dev.params.gpu_generation >= 15 && info->uses_ray_unit && usc) {
      hk_ensure_cs_has_space(cs->cmd, cs, 0x2000);
      uint32_t *at = (uint32_t *)cs->current;
      hk_dispatch_with_usc_launch(dev, cs, launch, usc, grid, local_size);
      if (os_get_option("HK_HWRT_LAUNCH") &&
          atoi(os_get_option("HK_HWRT_LAUNCH"))) {
         at[0] |= BITFIELD_BIT(23);
         at[1] |= 0x60;
      }
      /* [tr] the two apart: HK_HWRT_LAUNCH_W0 and _W1, masks OR'd into the
       * words (0x800000 and 0x60 Metal's), printed once a process
       */
      static uint32_t w0 = UINT32_MAX, w1;
      if (w0 == UINT32_MAX) {
         const char *s0 = os_get_option("HK_HWRT_LAUNCH_W0");
         const char *s1 = os_get_option("HK_HWRT_LAUNCH_W1");
         w0 = s0 ? strtoul(s0, NULL, 0) : 0;
         w1 = s1 ? strtoul(s1, NULL, 0) : 0;
         if (w0 || w1)
            fprintf(stderr, "hwrt-launch: words 0 and 1 OR %#x %#x\n", w0,
                    w1);
      }
      at[0] |= w0;
      at[1] |= w1;
      if (hk_hwrt_trace_va)
         fprintf(stderr,
                 "hwrt-trace: ray-unit dispatch: launch %08x %08x, cr_count %u,"
                 " stack %u\n",
                 at[0], at[1], info->cr_count, info->stack_size);
      return;
   }

   hk_dispatch_with_usc_launch(dev, cs, launch, usc, grid, local_size);
}

/* A direct grid counts workgroups, unless in_threads: invocations, the last
 * workgroup of each dimension partial.
 */
static void
dispatch(struct hk_cmd_buffer *cmd, struct agx_grid grid, bool in_threads)
{
   struct hk_shader *s = hk_only_variant(cmd->state.cs.shader);
   if (agx_is_shader_empty(&s->b))
      return;

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return;

   struct agx_workgroup local_size =
      agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                    s->b.info.workgroup_size[2]);

   uint64_t stat = hk_pipeline_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);

   if (hk_stat_enabled(stat)) {
      perf_debug(cmd, "CS invocation statistic");
      uint64_t grid = cmd->state.cs.descriptors.root.cs.group_count_addr;

      libagx_increment_cs_invocations(cmd, agx_1d(1), AGX_BARRIER_ALL, grid,
                                      stat, agx_workgroup_threads(local_size));
   }

   if (!agx_is_indirect(grid) && !in_threads) {
      grid.count[0] *= local_size.x;
      grid.count[1] *= local_size.y;
      grid.count[2] *= local_size.z;
   }

   hk_dispatch_with_local_size(cmd, cs, s, grid, local_size);
   cs->stats.calls++;

   /* [tr] a ray-query kernel's first dispatch on the unit (trace_rays' line) */
   if (s->b.info.uses_ray_unit && !s->tr_dispatched) {
      s->tr_dispatched = true;
      fprintf(stderr,
              "hwrt-trace: rq dispatch: workgroup %ux%ux%u, ray unit 1, stack "
              "%u B, scratch %u B, gprs %u, code %u B\n",
              s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
              s->b.info.workgroup_size[2], s->b.info.stack_size,
              s->b.info.scratch_size, s->b.info.nr_gprs, s->b.info.binary_size);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.base_group[0] = baseGroupX;
   desc->root.cs.base_group[1] = baseGroupY;
   desc->root.cs.base_group[2] = baseGroupZ;

   /* We don't want to key the shader to whether we're indirectly dispatching,
    * so treat everything as indirect.
    */
   VkDispatchIndirectCommand group_count = {
      .x = groupCountX,
      .y = groupCountY,
      .z = groupCountZ,
   };

   if (cmd->state.cond.addr) {
      if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
         return;

      uint64_t in = hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
      uint64_t addr =
         hk_predicate_args(cmd, in, 0, 1, sizeof(group_count), 3, false);

      desc->root.cs.group_count_addr = addr;
      dispatch(cmd, agx_grid_indirect(addr), false);
      return;
   }

   desc->root.cs.group_count_addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);

   dispatch(cmd, agx_3d(groupCountX, groupCountY, groupCountZ), false);
}

/* The common acceleration-structure builder's unaligned dispatch */
void
hk_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y,
                          uint32_t z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   const struct hk_shader *s = hk_only_variant(cmd->state.cs.shader);
   VkDispatchIndirectCommand group_count = {
      .x = DIV_ROUND_UP(x, s->b.info.workgroup_size[0]),
      .y = DIV_ROUND_UP(y, s->b.info.workgroup_size[1]),
      .z = DIV_ROUND_UP(z, s->b.info.workgroup_size[2]),
   };

   memset(desc->root.cs.base_group, 0, sizeof(desc->root.cs.base_group));
   desc->root.cs.group_count_addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);

   dispatch(cmd, agx_3d(x, y, z), true);
}

/* An indirect dispatch whose group counts are at a GPU address (the G15
 * structure encoder's levels)
 */
void
hk_cmd_dispatch_indirect_addr(VkCommandBuffer commandBuffer, uint64_t addr)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   memset(desc->root.cs.base_group, 0, sizeof(desc->root.cs.base_group));
   desc->root.cs.group_count_addr = addr;
   dispatch(cmd, agx_grid_indirect(addr), false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   /* The CDM fetches the group counts through the address it is given, and a
    * sparse buffer's read-only shadow of a page a GPU copy just wrote through
    * the read-write mapping can still read as stale: use the read-write one.
    */
   uint64_t dispatch_addr = hk_buffer_address(buffer, offset, false);
   assert(dispatch_addr != 0);

   if (cmd->state.cond.addr) {
      dispatch_addr = hk_predicate_args(
         cmd, dispatch_addr, 0, 1, sizeof(VkDispatchIndirectCommand), 3, false);
   }

   desc->root.cs.group_count_addr = dispatch_addr;
   dispatch(cmd, agx_grid_indirect(dispatch_addr), false);
}

/* A dispatch of VK_EXT_device_generated_commands, its group counts at addr */
void
hk_cmd_dispatch_dgc(struct hk_cmd_buffer *cmd, uint64_t addr)
{
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;
   desc->root.cs.group_count_addr = addr;

   dispatch(cmd, agx_grid_indirect(addr), false);
}

/* A ray-tracing pipeline's kernel (hk_rt_pipeline.c) reads its
 * VkTraceRaysIndirectCommand2KHR at params. A direct grid counts rays; an
 * indirect one is an indirect-local grid: rays, then the workgroup.
 */
static void
trace_rays(struct hk_cmd_buffer *cmd, uint64_t params, struct agx_grid grid)
{
   struct hk_descriptor_state *desc = &cmd->state.rt.descriptors;
   struct hk_shader *s = hk_only_variant(cmd->state.rt.shader);
   if (!s || agx_is_shader_empty(&s->b))
      return;

   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.rt_params = params;

   if (s->info.cs.rt_stack) {
      desc->root.cs.rt_stack[0] = s->info.cs.rt_stack_base;
      desc->root.cs.rt_stack[1] = hk_rt_stack_end(cmd, s);
   }

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return;

   struct agx_workgroup local_size =
      agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                    s->b.info.workgroup_size[2]);

   hk_dispatch_with_local_size(cmd, cs, s, grid, local_size);
   cs->stats.calls++;

   /* [tr] each kernel's first dispatch: whether it issues the ray unit's
    * walk, its stack, scratch, registers and code (each arm's proof, the
    * disk cache warm or not)
    */
   if (!s->tr_dispatched) {
      s->tr_dispatched = true;
      char size[48] = "indirect";
      if (grid.mode == AGX_CDM_MODE_DIRECT)
         snprintf(size, sizeof(size), "%ux%ux%u", grid.count[0],
                  grid.count[1], grid.count[2]);
      fprintf(stderr,
              "hwrt-trace: rt dispatch: %s rays, workgroup %ux%ux%u, ray unit "
              "%u, stack %u B, scratch %u B, gprs %u, code %u B\n",
              size, s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
              s->b.info.workgroup_size[2], s->b.info.uses_ray_unit,
              s->b.info.stack_size, s->b.info.scratch_size, s->b.info.nr_gprs,
              s->b.info.binary_size);
   }

   /* [tr] HK_HWRT_SPLIT=1: each trace ends its compute command, a job of
    * its own in asahi/jobs (a dispatch's GPU time)
    */
   static int split = -1;
   if (split < 0)
      split = os_get_option("HK_HWRT_SPLIT") && atoi(os_get_option("HK_HWRT_SPLIT"));
   if (split)
      hk_cmd_buffer_end_compute(cmd);
}

static uint64_t
upload_rt_params(struct hk_cmd_buffer *cmd,
                 const VkStridedDeviceAddressRegionKHR *raygen,
                 const VkStridedDeviceAddressRegionKHR *miss,
                 const VkStridedDeviceAddressRegionKHR *hit,
                 const VkStridedDeviceAddressRegionKHR *callable,
                 uint32_t width, uint32_t height, uint32_t depth)
{
   VkTraceRaysIndirectCommand2KHR params = {
      .raygenShaderRecordAddress = raygen->deviceAddress,
      .raygenShaderRecordSize = raygen->size,
      .missShaderBindingTableAddress = miss->deviceAddress,
      .missShaderBindingTableSize = miss->size,
      .missShaderBindingTableStride = miss->stride,
      .hitShaderBindingTableAddress = hit->deviceAddress,
      .hitShaderBindingTableSize = hit->size,
      .hitShaderBindingTableStride = hit->stride,
      .callableShaderBindingTableAddress = callable->deviceAddress,
      .callableShaderBindingTableSize = callable->size,
      .callableShaderBindingTableStride = callable->stride,
      .width = width,
      .height = height,
      .depth = depth,
   };

   return hk_pool_upload(cmd, &params, sizeof(params), 16);
}

/* The grid of a dispatch whose size is at size: copied on the GPU */
static struct agx_grid
indirect_rt_grid(struct hk_cmd_buffer *cmd, uint64_t size)
{
   const struct hk_shader *s = hk_only_variant(cmd->state.rt.shader);
   uint32_t grid[6] = {
      0,
      0,
      0,
      s->b.info.workgroup_size[0],
      s->b.info.workgroup_size[1],
      s->b.info.workgroup_size[2],
   };

   uint64_t addr = hk_pool_upload(cmd, grid, sizeof(grid), 16);
   hk_cmd_copy(cmd, addr, size, 3 * sizeof(uint32_t));

   return agx_grid_indirect_local(addr);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   uint32_t width, uint32_t height, uint32_t depth)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (!cmd->state.rt.shader || !width || !height || !depth)
      return;

   uint64_t params =
      upload_rt_params(cmd, pRaygenShaderBindingTable, pMissShaderBindingTable,
                       pHitShaderBindingTable, pCallableShaderBindingTable,
                       width, height, depth);

   trace_rays(cmd, params, agx_3d(width, height, depth));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (!cmd->state.rt.shader)
      return;

   /* The size is the indirect command's, a VkTraceRaysIndirectCommandKHR */
   uint64_t params = upload_rt_params(
      cmd, pRaygenShaderBindingTable, pMissShaderBindingTable,
      pHitShaderBindingTable, pCallableShaderBindingTable, 0, 0, 0);

   hk_cmd_copy(cmd, params + offsetof(VkTraceRaysIndirectCommand2KHR, width),
               indirectDeviceAddress, 3 * sizeof(uint32_t));

   trace_rays(cmd, params, indirect_rt_grid(cmd, indirectDeviceAddress));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   if (!cmd->state.rt.shader)
      return;

   uint64_t size =
      indirectDeviceAddress + offsetof(VkTraceRaysIndirectCommand2KHR, width);

   trace_rays(cmd, indirectDeviceAddress, indirect_rt_grid(cmd, size));
}
