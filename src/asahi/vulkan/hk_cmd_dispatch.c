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
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "pool.h"

#include <stdarg.h>
#include <stdlib.h>
#include "util/u_debug.h"

void
hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                            const VkCommandBufferBeginInfo *pBeginInfo)
{
}

/* [tr] HK_TR_CSNOBAR's proof: the barriers dropped, counted once a process
 * at the first and every 4096th
 */
void
hk_tr_nobar_dropped(void)
{
   static uint64_t n;
   if ((n++ & 4095) == 0)
      fprintf(stderr, "hk: [tr] csnobar: %" PRIu64 " barriers dropped\n", n);
}

/* [tr] cbar: HK_TR_CSWORD=WORD (hex): HK_TR_CSNOBAR's window writes its
 * barriers as WORD instead of dropping them (Metal's 0x60000160 against our
 * 0x60000173: metal-compute.md "The barrier"), nothing owed
 */
static uint32_t tr_csword;

bool
hk_tr_nobar_word(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   static uint64_t n;

   if (!tr_csword)
      return false;

   hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
   *(uint32_t *)cs->current = tr_csword;
   cs->current = (uint8_t *)cs->current + AGX_CDM_BARRIER_LENGTH;
   cs->stats.flushes++;
   if ((n++ & 4095) == 0)
      fprintf(stderr, "hk: [tr] csword: %" PRIu64 " barriers as 0x%08x\n",
              n, tr_csword);
   return true;
}

/* [tr] cbar: HK_TR_CSNOBAR's window ends (why: count, launch, render, end,
 * kernel, indirect). A barrier it owes goes where it was, at the end of the
 * stream that left it out. Proof lines: the first three windows a process
 * with their dispatches (instructions:invocations), then every 256th.
 */
void
hk_tr_nobar_end(struct hk_cmd_buffer *cmd, const char *why)
{
   static uint32_t windows, restored;

   if (!cmd->tr_nobar && !cmd->tr_nobar_pend && !cmd->tr_nobar_owed)
      return;

   bool owed = cmd->tr_nobar_owed != NULL;
   if (owed) {
      struct hk_cs *a = cmd->tr_nobar_owed;
      hk_ensure_cs_has_space(cmd, a, AGX_CDM_BARRIER_LENGTH);
      hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), a);
      p_atomic_inc(&restored);
   }

   uint32_t w = p_atomic_inc_return(&windows);
   if (cmd->tr_nobar_log || (w & 255) == 0)
      fprintf(stderr,
              "hk: [tr] csnobar: window %u ends (%s), %u dispatches, %u "
              "barriers %s, %s restored (%u so far): %.*s\n",
              w, why, cmd->tr_nobar_n, cmd->tr_nobar_dropped - owed,
              tr_csword ? "as the word" : "dropped",
              owed ? "one" : "none", restored, (int)cmd->tr_nobar_len,
              cmd->tr_nobar_buf);

   cmd->tr_nobar = cmd->tr_nobar_pend = cmd->tr_nobar_skip = 0;
   cmd->tr_nobar_owed = NULL;
   cmd->tr_nobar_log = false;
   cmd->tr_nobar_n = cmd->tr_nobar_dropped = cmd->tr_nobar_len = 0;
}

/* [tr] cbar: HK_TR_BARLOG's log: what a command buffer records after the
 * trigger (dispatches, kernels, renders, barriers), printed once it holds N
 * barriers or the command buffer ends
 */
void
hk_tr_barlog_add(struct hk_cmd_buffer *cmd, const char *fmt, ...)
{
   if (!cmd->tr_barlog || cmd->tr_barlog_len >= sizeof(cmd->tr_barlog_buf) - 1)
      return;

   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(cmd->tr_barlog_buf + cmd->tr_barlog_len,
                     sizeof(cmd->tr_barlog_buf) - cmd->tr_barlog_len, fmt, ap);
   va_end(ap);
   if (n > 0)
      cmd->tr_barlog_len = MIN2(cmd->tr_barlog_len + n,
                                sizeof(cmd->tr_barlog_buf) - 1);
}

/* [tr] cbar: HK_TR_BARLOG, the dispatch's first eight push constant words:
 * vkd3d-proton's root table offsets into the descriptor heap (cs-stream's
 * SPIR-V reaches every heap slot as one of them plus a constant)
 */
static void
hk_tr_barlog_push(struct hk_cmd_buffer *cmd)
{
   if (!cmd->tr_barlog)
      return;

   uint32_t p[8];
   memcpy(p, cmd->state.cs.descriptors.root.push, sizeof(p));
   hk_tr_barlog_add(cmd, " p%x,%x,%x,%x,%x,%x,%x,%x", p[0], p[1], p[2], p[3],
                    p[4], p[5], p[6], p[7]);
}

void
hk_tr_barlog_flush(struct hk_cmd_buffer *cmd, const char *why)
{
   if (!cmd->tr_barlog)
      return;

   fprintf(stderr, "hk: [tr] barlog (%s):%.*s\n", why,
           (int)cmd->tr_barlog_len, cmd->tr_barlog_buf);
   cmd->tr_barlog = cmd->tr_barlog_len = 0;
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
   cs->cdm_unordered = false;
}

/* The barrier after the unordered launches since the last one, if any */
void
hk_cdm_order(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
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
   cs->stats.cmds++;

   /* [tr] cbar: a direct dispatch of HK_TR_CSNOBAR's window keeps the barrier
    * the window left out dropped; any other launch restores it and ends the
    * window
    */
   struct hk_cmd_buffer *tcmd = cs->cmd;
   if (tcmd->tr_nobar || tcmd->tr_nobar_owed) {
      if (tcmd->tr_nobar_launch)
         tcmd->tr_nobar_owed = NULL;
      else
         hk_tr_nobar_end(tcmd, "launch");
   }

   if (dev->dev.params.gpu_generation >= 15 && !usc) {
      fprintf(stderr, "G15: dispatch skipped (no entry program)\n");
      return;
   }

   ordered |= dev->dev.params.gpu_generation < 15 || HK_PERF(dev, CDMSERIAL);

   if (ordered && cs->cdm_unordered)
      hk_cdm_cache_flush(dev, cs);

   cs->current = agx_cdm_launch(cs->current, dev->dev.chip, grid, wg, launch,
                                dev->dev.shader_base, usc);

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
   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = info->texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(info->sampler_state_count, false);
      cfg.uniform_register_count = info->push_count;
      cfg.preshader_register_count = info->nr_preamble_gprs;
   }

   hk_dispatch_with_usc_launch(dev, cs, launch, usc, grid, local_size, ordered);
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

   /* [tr] cbar: an indirect dispatch ends HK_TR_CSNOBAR's window first, its
    * owed barrier restored before it; a direct one of the window is logged
    * for the first windows
    */
   if ((cmd->tr_nobar || cmd->tr_nobar_owed) &&
       (agx_is_indirect(grid) || cmd->in_meta))
      hk_tr_nobar_end(cmd, agx_is_indirect(grid) ? "indirect" : "meta");

   hk_tr_barlog_add(cmd, " D%u:%" PRIu64 "%s", s->b.info.stats.instrs,
                    agx_is_indirect(grid) ? 0 :
                    (uint64_t)grid.count[0] * grid.count[1] * grid.count[2],
                    agx_is_indirect(grid) ? "i" : cmd->in_meta ? "m" : "");
   hk_tr_barlog_push(cmd);

   cmd->tr_nobar_launch = cmd->tr_nobar != 0;
   if (cmd->tr_nobar_launch) {
      cmd->tr_nobar_n++;
      if (cmd->tr_nobar_log && cmd->tr_nobar_len < sizeof(cmd->tr_nobar_buf) - 32)
         cmd->tr_nobar_len += snprintf(
            cmd->tr_nobar_buf + cmd->tr_nobar_len,
            sizeof(cmd->tr_nobar_buf) - cmd->tr_nobar_len, " %u:%" PRIu64,
            s->b.info.stats.instrs,
            (uint64_t)grid.count[0] * grid.count[1] * grid.count[2]);
   }

   /* vk_meta's dispatches keep their order: its operations are hk's own. A
    * structure build's on G15's ray unit do not: the builder puts a barrier
    * between its dependent passes, and a pass's dispatches (one a build or a
    * geometry) touch apart, as Metal's concurrent encoder runs them
    */
   hk_dispatch_with_local_size(cmd, cs, s, grid, local_size,
                               cmd->in_meta && !cmd->bvh_conc);
   cmd->tr_nobar_launch = false;
   cs->stats.calls++;

   /* [tr] HK_TR_PASSLOG: the stream's shaders, their dispatches and the
    * invocations of the direct ones
    */
   unsigned k;
   for (k = 0; k < ARRAY_SIZE(cs->stats.tr_cs); ++k) {
      if (!cs->stats.tr_cs[k].key) {
         cs->stats.tr_cs[k].key = s;
         cs->stats.tr_cs[k].instrs = s->b.info.stats.instrs;
         cs->stats.tr_cs[k].size = s->b.info.stats.code_size;
         cs->stats.tr_cs[k].threads = s->b.info.stats.threads;
         cs->stats.tr_cs[k].gprs = s->b.info.stats.gprs;
         cs->stats.tr_cs[k].alu = s->b.info.stats.alu;
         cs->stats.tr_cs[k].spills =
            s->b.info.stats.spills + s->b.info.stats.fills;
         cs->stats.tr_cs[k].scratch = s->b.info.stats.scratch;
         cs->stats.tr_cs[k].wg = agx_workgroup_threads(local_size);
      }
      if (cs->stats.tr_cs[k].key == s) {
         cs->stats.tr_cs[k].n++;
         if (agx_is_indirect(grid))
            cs->stats.tr_cs[k].indirect++;
         else
            cs->stats.tr_cs[k].inv += (uint64_t)grid.count[0] *
                                      grid.count[1] * grid.count[2];
         break;
      }
   }
   if (k == ARRAY_SIZE(cs->stats.tr_cs))
      cs->stats.tr_cs_other++;

   /* [tr] HK_TR_CSNOBAR=LO-HI[:N[:MIN[:SKIP]]]: a direct dispatch of MIN
    * invocations or more (a million) of a shader with LO to HI instructions
    * starts a stream of N dispatches (13: Cyberpunk 2077's raster compute
    * stream, its first shader 2,160 instructions on r350) whose CDM barriers
    * are dropped but the last's (hk_cmd_buffer_end_compute_internal), wrong
    * results allowed (cs0). cbar: with SKIP the window opens after the
    * barriers of the trigger's stream and the next SKIP - 1 streams with
    * dispatches (1: the ray-traced reflections' denoisers after their second
    * trace; 3: the raster stream's barrier between its two chains alone); it
    * also ends at any other launch, a render or the command buffer's end,
    * the barrier before that restored (hk_tr_nobar_end). The first three
    * windows a process are logged.
    */
   static int nobar_lo = -1, nobar_hi, nobar_n = 13, nobar_min = 1000000,
              nobar_skip;
   static uint32_t nobar_logged;
   if (nobar_lo < 0) {
      const char *e = getenv("HK_TR_CSNOBAR");
      nobar_lo = nobar_hi = 0;
      if (e && sscanf(e, "%d-%d:%d:%d:%d", &nobar_lo, &nobar_hi, &nobar_n,
                      &nobar_min, &nobar_skip) >= 2)
         fprintf(stderr, "hk: [tr] csnobar: a stream from a direct dispatch "
                 "of %d-%d instructions over %d invocations or more, %d "
                 "dispatches, SKIP %d (the window after the trigger's barrier "
                 "and SKIP - 1 more)\n", nobar_lo, nobar_hi, nobar_min,
                 nobar_n, nobar_skip);
      else
         nobar_lo = 0;

      e = getenv("HK_TR_CSWORD");
      if (nobar_lo && e && (tr_csword = strtoul(e, NULL, 16)))
         fprintf(stderr, "hk: [tr] csword: the window's barriers as 0x%08x\n",
                 tr_csword);
   }

   if (nobar_lo && !agx_is_indirect(grid) && !cmd->tr_nobar &&
       !cmd->tr_nobar_pend &&
       (uint64_t)grid.count[0] * grid.count[1] * grid.count[2] >=
          (uint64_t)nobar_min &&
       s->b.info.stats.instrs >= (unsigned)nobar_lo &&
       s->b.info.stats.instrs <= (unsigned)nobar_hi) {
      if (nobar_skip > 0) {
         cmd->tr_nobar_pend = nobar_n;
         cmd->tr_nobar_skip = nobar_skip;
      } else {
         cmd->tr_nobar = nobar_n;
      }
      cmd->tr_nobar_n = cmd->tr_nobar_dropped = 0;
      cmd->tr_nobar_log = p_atomic_inc_return(&nobar_logged) <= 3;
      cmd->tr_nobar_len = cmd->tr_nobar_log
         ? snprintf(cmd->tr_nobar_buf, sizeof(cmd->tr_nobar_buf),
                    "trigger %u:%" PRIu64 ";", s->b.info.stats.instrs,
                    (uint64_t)grid.count[0] * grid.count[1] * grid.count[2])
         : 0;
   }

   /* [tr] cbar: HK_TR_BARLOG=LO-HI:N[:MIN]: a direct dispatch of MIN
    * invocations or more (a million) of a shader with LO to HI instructions
    * starts a log of what its command buffer records next, to its Nth
    * barrier: each dispatch (instructions:invocations, i indirect, m meta), a
    * libagx kernel (K), a render (R) and a barrier's memory, buffer and image
    * barriers (stages and accesses in hex, an image's address and layouts),
    * the first three triggers a process
    */
   static int barlog_lo = -1, barlog_hi, barlog_n, barlog_min = 1000000;
   static uint32_t barlog_logged;
   if (barlog_lo < 0) {
      const char *e = getenv("HK_TR_BARLOG");
      barlog_lo = barlog_hi = 0;
      if (e && sscanf(e, "%d-%d:%d:%d", &barlog_lo, &barlog_hi, &barlog_n,
                      &barlog_min) >= 3)
         fprintf(stderr, "hk: [tr] barlog: from a direct dispatch of %d-%d "
                 "instructions over %d invocations or more, %d barriers\n",
                 barlog_lo, barlog_hi, barlog_min, barlog_n);
      else
         barlog_lo = 0;
   }

   if (barlog_lo && !cmd->tr_barlog && !agx_is_indirect(grid) &&
       (uint64_t)grid.count[0] * grid.count[1] * grid.count[2] >=
          (uint64_t)barlog_min &&
       s->b.info.stats.instrs >= (unsigned)barlog_lo &&
       s->b.info.stats.instrs <= (unsigned)barlog_hi &&
       p_atomic_inc_return(&barlog_logged) <= 3) {
      cmd->tr_barlog = barlog_n;
      cmd->tr_barlog_len = 0;
      hk_tr_barlog_add(cmd, " T%u:%" PRIu64, s->b.info.stats.instrs,
                       (uint64_t)grid.count[0] * grid.count[1] *
                          grid.count[2]);
      hk_tr_barlog_push(cmd);
   }

   /* [tr] HK_TR_CSPLIT=1: each dispatch ends its compute command, so with
    * ASAHI_MESA_DEBUG=nomerge it is a job of its own and the pass log times
    * it apart (cs-stream)
    */
   static int csplit = -1;
   if (csplit < 0) {
      csplit = debug_get_bool_option("HK_TR_CSPLIT", false);
      if (csplit)
         fprintf(stderr, "hk: [tr] csplit: each dispatch its own command\n");
   }

   if (csplit)
      hk_cmd_buffer_end_compute(cmd);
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

   /* [tr] HK_TR_PASSLOG: the stream's shaders, their dispatches and the
    * invocations of the direct ones
    */
   unsigned k;
   for (k = 0; k < ARRAY_SIZE(cs->stats.tr_cs); ++k) {
      if (!cs->stats.tr_cs[k].key) {
         cs->stats.tr_cs[k].key = s;
         cs->stats.tr_cs[k].instrs = s->b.info.stats.instrs;
         cs->stats.tr_cs[k].size = s->b.info.stats.code_size;
         cs->stats.tr_cs[k].threads = s->b.info.stats.threads;
         cs->stats.tr_cs[k].gprs = s->b.info.stats.gprs;
         cs->stats.tr_cs[k].alu = s->b.info.stats.alu;
         cs->stats.tr_cs[k].spills =
            s->b.info.stats.spills + s->b.info.stats.fills;
         cs->stats.tr_cs[k].scratch = s->b.info.stats.scratch;
         cs->stats.tr_cs[k].wg = agx_workgroup_threads(local_size);
      }
      if (cs->stats.tr_cs[k].key == s) {
         cs->stats.tr_cs[k].n++;
         if (agx_is_indirect(grid))
            cs->stats.tr_cs[k].indirect++;
         else
            cs->stats.tr_cs[k].inv += (uint64_t)grid.count[0] *
                                      grid.count[1] * grid.count[2];
         break;
      }
   }
   if (k == ARRAY_SIZE(cs->stats.tr_cs))
      cs->stats.tr_cs_other++;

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
