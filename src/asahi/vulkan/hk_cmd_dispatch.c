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
#include "hk_descriptor_heap.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "pool.h"
#include "util/u_atomic.h"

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
   hk_descriptor_state_bind_shader(&cmd->state.cs.descriptors, shader);
}

void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   assert(cs->type == HK_CS_CDM);
   assert(cs->current + AGX_CDM_BARRIER_LENGTH < cs->end &&
          "caller must ensure space");

   if (dev->dev.params.gpu_generation >= 15 && !HK_PERF(dev, CDMWB) &&
       !p_atomic_read(&dev->va_alias)) {
      cs->cdm_last_barrier = cs->current;
      util_dynarray_append_typed(&cs->cmd->cdm_in_job, uint32_t *,
                                 (uint32_t *)cs->current);
      cs->current = agx_cdm_barrier_in_job(cs->current);
   } else {
      cs->cdm_last_barrier = NULL;
      cs->current = agx_cdm_barrier(cs->current, dev->dev.chip);
   }

   cs->stats.flushes++;
   cs->cdm_unordered = false;
}

/* G15: a stream's last barrier, as it terminates, writes the caches back for
 * what reads the job's results outside it (agx_cdm_barrier_in_job). The
 * stream ends ordered (hk_cmd_buffer_end_compute_internal), so a stream that
 * launched anything ends in that barrier, which becomes the job's (a merge
 * carries the later stream's). Were anything after it, one more goes after
 * that, in the slack every emission leaves (hk_ensure_cs_has_space).
 */
void
hk_cdm_end_job(struct hk_device *dev, struct hk_cs *cs)
{
   assert(cs->type == HK_CS_CDM && !cs->cdm_unordered);

   if (!cs->cdm_last_barrier)
      return;

   if (cs->cdm_last_barrier + 1 == (uint32_t *)cs->current)
      agx_cdm_barrier(cs->cdm_last_barrier, dev->dev.chip);
   else
      cs->current = agx_cdm_barrier(cs->current, dev->dev.chip);

   cs->cdm_last_barrier = NULL;
}

/* A resource with addresses of its own: from now on, every compute barrier
 * writes the caches back and every render starts with the USC cache
 * invalidated (hk_device's va_alias). Without the write-back, 130 of
 * dEQP-VK.sparse_resources's cases read stale data through another address
 * of what a launch wrote in the same job.
 */
void
hk_va_alias_on(struct hk_device *dev)
{
   if (p_atomic_read(&dev->va_alias))
      return;

   if (!p_atomic_xchg(&dev->va_alias, 1) && HK_PERF(dev, CDMSTATS))
      fprintf(stderr, "hk-exp: cdm: writeback on\n");
}

/* G15: as a submission takes a command buffer, its renders' starts get the
 * invalidation and its in-job barriers the write-back once the device needs
 * them, also those recorded before
 */
void
hk_va_alias_patch(struct hk_device *dev, struct hk_cmd_buffer *cmd)
{
   if (!p_atomic_read(&dev->va_alias)) {
      static bool said;
      if (HK_PERF(dev, CDMSTATS) && !said &&
          util_dynarray_num_elements(&cmd->cdm_in_job, uint32_t *)) {
         said = true;
         fprintf(stderr, "hk-exp: cdm: in-job barriers on\n");
      }
      return;
   }

   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         hk_vdm_start(cs, true);
   }

   util_dynarray_foreach(&cmd->cdm_in_job, uint32_t *, w)
      agx_cdm_barrier(*w, dev->dev.chip);

   util_dynarray_clear(&cmd->cdm_in_job);
}

static struct agx_cdm_launch_word_0_packed
hk_cdm_launch_word(const struct agx_shader_info *info)
{
   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = info->texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(info->sampler_state_count, false);
      cfg.uniform_register_count = info->push_count;
      cfg.preshader_register_count = info->nr_preamble_gprs;
   }

   return launch;
}

static void
hk_cdm_emit_launch(struct hk_device *dev, struct hk_cs *cs,
                   struct agx_cdm_launch_word_0_packed launch, uint32_t usc,
                   struct agx_grid grid, struct agx_workgroup wg)
{
   cs->stats.cmds++;
   cs->current = agx_cdm_launch(cs->current, dev->dev.chip, grid, wg, launch,
                                dev->dev.shader_base, usc);
}

struct hk_held_launch {
   struct agx_cdm_launch_word_0_packed launch;
   uint32_t usc;
   struct agx_grid grid;
   struct agx_workgroup wg;
};

void
hk_cdm_hold(struct hk_cs *cs, struct agx_shader_info *info, uint32_t usc,
            struct agx_grid grid, struct agx_workgroup wg)
{
   assert(cs->type == HK_CS_CDM);

   if (!usc) {
      fprintf(stderr, "G15: dispatch skipped (no entry program)\n");
      return;
   }

   struct hk_held_launch held = {
      .launch = hk_cdm_launch_word(info),
      .usc = usc,
      .grid = grid,
      .wg = wg,
   };

   util_dynarray_append(&cs->held, held);
}

/* The launches held back: behind the barrier they waited for, unordered among
 * themselves
 */
static void
hk_cdm_release(struct hk_device *dev, struct hk_cs *cs)
{
   unsigned nr = util_dynarray_num_elements(&cs->held, struct hk_held_launch);

   if (likely(!nr))
      return;

   perf_debug(dev, "%u launches behind one barrier", nr);

   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);
   if (cs->cdm_unordered)
      hk_cdm_cache_flush(dev, cs);

   util_dynarray_foreach(&cs->held, struct hk_held_launch, held) {
      hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);
      hk_cdm_emit_launch(dev, cs, held->launch, held->usc, held->grid,
                         held->wg);
   }

   util_dynarray_clear(&cs->held);
   cs->cdm_unordered = true;
}

/* The barrier after the unordered launches since the last one, if any */
void
hk_cdm_order(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   hk_cdm_release(hk_cmd_buffer_device(cmd), cs);

   if (!cs->cdm_unordered)
      return;

   hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
   hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
}

/*
 * G15: Metal emits the barrier after every dispatch of a serial encoder alone.
 * A concurrent encoder's dispatches get none, and its memoryBarrierWithScope:
 * and memoryBarrierWithResources: emit the serial one, whatever the scope
 * (AGXMetalG15X_M1_272: performEnqueueKernel 0x24be9cdbc, encodeBarrier
 * 0x24be97820, 0x24bf0361c, 0x24bf036e4). Vulkan orders dispatches only at
 * the application's barriers, which end the stream (hk_cdm_order): an
 * unordered launch gets none. HK_PERFTEST=cdmserial keeps one after every
 * launch; G13 and G14 keep it always.
 */
void
hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                            struct agx_cdm_launch_word_0_packed launch,
                            uint32_t usc, struct agx_grid grid,
                            struct agx_workgroup wg, bool ordered)
{
   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);

   if (dev->dev.params.gpu_generation >= 15 && !usc) {
      cs->stats.cmds++;
      fprintf(stderr, "G15: dispatch skipped (no entry program)\n");
      return;
   }

   ordered |= dev->dev.params.gpu_generation < 15 || HK_PERF(dev, CDMSERIAL);

   if (ordered) {
      hk_cdm_release(dev, cs);

      if (cs->cdm_unordered) {
         hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);
         hk_cdm_cache_flush(dev, cs);
      }
   }

   hk_cdm_emit_launch(dev, cs, launch, usc, grid, wg);

   if (ordered)
      hk_cdm_cache_flush(dev, cs);
   else
      cs->cdm_unordered = true;
}

void
hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                     struct agx_shader_info *info, uint32_t usc,
                     struct agx_grid grid, struct agx_workgroup local_size,
                     bool ordered)
{
   hk_dispatch_with_usc_launch(dev, cs, hk_cdm_launch_word(info), usc, grid,
                               local_size, ordered);
}

/* 512 threads: 8x64, 16x32 where the grid has no more rows than that, so that
 * no workgroup is a partial one */
static struct agx_workgroup
hk_launch_tile(unsigned rows)
{
   return rows <= 32 ? agx_workgroup(16, 32, 1) : agx_workgroup(8, 64, 1);
}

/*
 * G15: the workgroup a launch takes, 8x64 where the shader cannot tell it from
 * its own (any_workgroup_size). The hardware deals a workgroup's invocations to
 * SIMD groups row by row, so one of 8 columns gets tiles of 8x4 where 16 give
 * 16x2 and 32 a row, and its 16 SIMD groups are neighbours: what they read
 * stands closer together. Metal grows a shape too, but only to whole SIMD
 * groups (AGXMetalG15X_M1_273: directTGSizeOptimization 0x24e14ec0c).
 *
 * The application's shape stays for a grid of slices, for one too small to keep
 * the cores level to its end, for an indirect one, whose counts the hardware
 * multiplies by the launch's own shape (hk_regroup_indirect), and for the ray
 * unit's kernels, whose threads a core are capped by memory a workgroup
 * (hk_residency_pad). A kernel
 * capped for its gathers (hk_gather_cap) keeps its workgroup's threads, which
 * that memory was sized by, and takes the 8 columns.
 * HK_PERFTEST=noregroup keeps it always.
 */
static struct agx_workgroup
hk_launch_workgroup(struct hk_device *dev, const struct agx_shader_info *info,
                    struct agx_grid grid, struct agx_workgroup wg)
{
   if (dev->dev.params.gpu_generation < 15 || HK_PERF(dev, NOREGROUP) ||
       !info->any_workgroup_size || info->uses_ray_unit ||
       agx_is_indirect(grid))
      return wg;

   struct agx_workgroup tile = hk_launch_tile(grid.count[1]);
   unsigned threads = agx_workgroup_threads(tile);
   const unsigned min_groups_per_core = 32;

   if (wg.y == 1 || wg.z != 1 || agx_workgroup_threads(wg) >= threads ||
       grid.count[1] == 1 || grid.count[2] != 1 ||
       (uint64_t)grid.count[0] * grid.count[1] <
          (uint64_t)threads * min_groups_per_core *
             agx_get_num_cores(&dev->dev))
      return wg;

   if (hk_gather_cap(dev, info)) {
      threads = agx_workgroup_threads(wg);
      tile = agx_workgroup(8, threads / 8, 1);
      if (threads % 32)
         return wg;
   }

   /* The compiler bounded the registers by the application's workgroup */
   if (agx_occupancy_for_register_count(info->nr_gprs).max_threads < threads)
      return wg;

   return tile;
}

/*
 * G15: the same for an indirect dispatch, whose counts only the GPU knows: a
 * kernel ahead of it writes the invocations and the workgroup an indirect-local
 * launch reads, as Metal's driver-tg-opt (AGXMetalG15X_M1_273:
 * insertIndirectTGOptKernel 0x24dc35c58). The launch then waits for that kernel,
 * so only where a shader's texture reads in a loop are worth the wait.
 */
static struct agx_grid
hk_regroup_indirect(struct hk_cmd_buffer *cmd,
                    const struct agx_shader_info *info, struct agx_grid grid,
                    struct agx_workgroup wg)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_workgroup tile = hk_launch_tile(64);
   const unsigned min_groups_per_core = 32;

   if (dev->dev.params.gpu_generation < 15 || HK_PERF(dev, NOREGROUP) ||
       grid.mode != AGX_CDM_MODE_INDIRECT_GLOBAL || !info->any_workgroup_size || info->uses_ray_unit || !info->loop_reads ||
       hk_gather_cap(dev, info) || wg.y == 1 || wg.z != 1 ||
       agx_workgroup_threads(wg) >= agx_workgroup_threads(tile) ||
       agx_occupancy_for_register_count(info->nr_gprs).max_threads <
          agx_workgroup_threads(tile))
      return grid;

   uint64_t addr = hk_pool_alloc(cmd, 6 * sizeof(uint32_t), 16).gpu;
   if (!addr)
      return grid;

   libagx_regroup_indirect(cmd, agx_1d(1), AGX_BARRIER_ALL, addr, grid.ptr,
                           wg.x, wg.y, wg.z, tile.x, tile.y,
                           agx_workgroup_threads(tile) * min_groups_per_core *
                              agx_get_num_cores(&dev->dev));

   return agx_grid_indirect_local(addr);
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

   if (!in_threads && !cmd->in_meta) {
      local_size = hk_launch_workgroup(hk_cmd_buffer_device(cmd), &s->b.info,
                                       grid, local_size);
      grid = hk_regroup_indirect(cmd, &s->b.info, grid, local_size);
   }

   /* vk_meta's dispatches keep their order: its operations are hk's own. A
    * structure build's on G15's ray unit do not: the builder puts a barrier
    * between its dependent passes, and a pass's dispatches (one a build or a
    * geometry) touch apart, as Metal's concurrent encoder runs them
    */
   hk_dispatch_with_local_size(cmd, cs, s, grid, local_size,
                               cmd->in_meta && !cmd->bvh_conc);
   cs->stats.calls++;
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
   desc->root.cs.rt_user = cmd->state.rt.shader->ray_user.slot;

   /* The user slot's program has no uniforms: it finds the kernel's embedded
    * samplers through the root (hk_ray_user_lower_uniforms) */
   if (s->embedded_addr) {
      desc->sets[HK_HEAP_EMBEDDED] = NULL;
      desc->root.sets[HK_HEAP_EMBEDDED] = s->embedded_addr;
   }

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

   hk_dispatch_with_local_size(cmd, cs, s, grid, local_size, true);
   cs->stats.calls++;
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
   hk_cmd_copy(cmd, addr, size, 3 * sizeof(uint32_t), AGX_BARRIER_ALL);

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
               indirectDeviceAddress, 3 * sizeof(uint32_t), AGX_BARRIER_ALL);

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
