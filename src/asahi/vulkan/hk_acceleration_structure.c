/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* Acceleration structures: Mesa's common builder (vk_acceleration_structure.c)
 * writes its intermediate tree, encode.comp turns it into Honeykrisp's
 * (bvh/hk_bvh_defines.h), which hk_nir_ray_tracing.c walks. Under hwrt (on
 * G15 by default with the kernel's ray-unit features, agx_open_device;
 * ASAHI_MESA_DEBUG=nohwrt keeps Honeykrisp's), encode_g15.comp writes G15's
 * ray-intersection format instead (bvh/hk_bvh_g15.h), which the ray unit
 * walks; copy_g15.comp copies them, and their serialization is not done.
 * Under hwrt each structure takes a slot in the device's BVH heap when it is
 * made (hk_ray_heap_bind).
 */

#include "asahi/compiler/agx_compile.h"
#include "bvh/hk_bvh_defines.h"
#include "bvh/hk_bvh_g15.h"
#include "hk_ray_programs.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_nir_ray_tracing.h"
#include "hk_physical_device.h"
#include "vk_acceleration_structure.h"
#include "vk_meta.h"

static const uint32_t encode_spv[] = {
#include "bvh/encode.spv.h"
};

static const uint32_t encode_g15_spv[] = {
#include "bvh/encode_g15.spv.h"
};

static const uint32_t encode_g15_group_spv[] = {
#include "bvh/encode_g15_group.spv.h"
};

static const uint32_t copy_g15_spv[] = {
#include "bvh/copy_g15.spv.h"
};

static const uint32_t copy_spv[] = {
#include "bvh/copy.spv.h"
};

static_assert(sizeof(struct hk_bvh_header) == HK_BVH_ROOT_NODE_OFFSET,
              "the root follows the header");
static_assert(sizeof(struct hk_bvh_box_node) == HK_BVH_NODE_PREFETCH_SIZE,
              "the walk loads a box node");
static_assert(offsetof(struct hk_bvh_header, bounds) == 0,
              "the builder reads a bottom level's bounds at its address");
static_assert(sizeof(struct hk_bvh_instance_node) % 8 == 0 &&
                 sizeof(struct hk_bvh_box_node) % 8 == 0,
              "64-bit pointers stay aligned");

static const struct vk_acceleration_structure_build_args hk_build_args = {
   .subgroup_size = 32,
   .bvh_bounds_offset = offsetof(struct hk_bvh_header, bounds),
   .root_flags_offset = -1,
   .morton_sort_workgroup_size = 512,
   .morton_sort_kvs_per_thread = 2,
   /* G15 stalls a core's other workgroups while one spins: the single
      dispatch's waits can hang */
   .morton_sort_per_step = true,
   /* Morton codes over the scene's cube, 21 bits an axis
      (hk_get_build_config's 64-bit keys) */
   .morton_cube = true,
};

static uint32_t
hk_leaf_node_size(VkGeometryTypeKHR type)
{
   switch (type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      return sizeof(struct hk_bvh_triangle_node);
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      return sizeof(struct hk_bvh_aabb_node);
   default:
      return sizeof(struct hk_bvh_instance_node);
   }
}

/* The header, a box per internal node (at least the root), the leaves, and a
 * box node's size after them: the walk loads that much from every node.
 */
static uint64_t
hk_as_size(VkGeometryTypeKHR type, uint32_t leaf_count)
{
   uint64_t boxes = MAX2(leaf_count, 2) - 1;

   return sizeof(struct hk_bvh_header) +
          boxes * sizeof(struct hk_bvh_box_node) +
          (uint64_t)leaf_count * hk_leaf_node_size(type) +
          HK_BVH_NODE_PREFETCH_SIZE;
}

static bool
hk_hwrt(const struct hk_device *dev)
{
   return dev->dev.params.gpu_generation >= 15 &&
          (dev->dev.debug & AGX_DBG_HWRT);
}

/* The BVH heap: 16-byte entries {tree VA, 0}, as Metal's (its
 * bvh_state_words_heap, spec agx-g15c/ray-tracing.md, The uniforms), slot 0
 * unused as Metal's. The push's update_bvh takes the slot as a 16-bit
 * immediate or a register; ours passes the instance leaf's 32-bit word in a
 * register, which reaches slots past 16 bits (a structure at slot 65536
 * walked). 131072 slots, 2 MiB: a structure and its 65536 bottom levels, as
 * dEQP-VK's largest builds make; ours, not Metal's limit (not known).
 */
#define HK_RAY_HEAP_SLOTS 131072

struct hk_acceleration_structure {
   struct vk_acceleration_structure vk;
   /* its slot in the BVH heap, 0 without one */
   uint32_t slot;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_acceleration_structure, vk.base,
                               VkAccelerationStructureKHR,
                               VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR)

static uint64_t
hk_ray_heap_va(const struct hk_device *dev)
{
   return dev->ray_unit.heap ? dev->ray_unit.heap->va->addr : 0;
}

/* A slot for the structure. Its memory may be bound after it is made, so the
 * build and the copies write its entry (encode_g15.comp, copy_g15.comp).
 */
static VkResult
hk_ray_heap_bind(struct hk_device *dev, struct hk_acceleration_structure *as)
{
   if (!dev->ray_unit.heap)
      return VK_SUCCESS;

   simple_mtx_lock(&dev->ray_unit.lock);
   unsigned slot = util_idalloc_alloc(&dev->ray_unit.slots);
   if (slot >= HK_RAY_HEAP_SLOTS) {
      util_idalloc_free(&dev->ray_unit.slots, slot);
      simple_mtx_unlock(&dev->ray_unit.lock);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "the BVH heap's %u slots are taken", HK_RAY_HEAP_SLOTS);
   }
   dev->ray_unit.live++;
   simple_mtx_unlock(&dev->ray_unit.lock);

   as->slot = slot;
   return VK_SUCCESS;
}

static void
hk_ray_heap_unbind(struct hk_device *dev, struct hk_acceleration_structure *as)
{
   if (!as->slot)
      return;

   uint64_t *entry = (uint64_t *)agx_bo_map(dev->ray_unit.heap) + 2 * as->slot;
   /* [tr] the entry as the unit last read it, before it is cleared */
   if (dev->ray_unit.trace) {
      fprintf(stderr,
              "hwrt-trace: heap slot %u: %#" PRIx64 " %#" PRIx64
              " (structure %#" PRIx64 ")\n",
              as->slot, entry[0], entry[1], vk_acceleration_structure_get_va(&as->vk));
   }
   entry[0] = entry[1] = 0;

   simple_mtx_lock(&dev->ray_unit.lock);
   util_idalloc_free(&dev->ray_unit.slots, as->slot);
   assert(dev->ray_unit.live > 0);
   dev->ray_unit.live--;
   simple_mtx_unlock(&dev->ray_unit.lock);
}

/* vk_common_CreateAccelerationStructureKHR's, with a slot */
VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateAccelerationStructureKHR(
   VkDevice device, const VkAccelerationStructureCreateInfoKHR *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkAccelerationStructureKHR *pAccelerationStructure)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(vk_buffer, buffer, pCreateInfo->buffer);

   struct hk_acceleration_structure *as =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*as),
                       VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
   if (!as)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   as->vk.buffer = buffer;
   as->vk.offset = pCreateInfo->offset;
   as->vk.size = pCreateInfo->size;

   if (pCreateInfo->deviceAddress &&
       vk_acceleration_structure_get_va(&as->vk) !=
          pCreateInfo->deviceAddress) {
      vk_object_free(&dev->vk, pAllocator, as);
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   }

   VkResult result = hk_ray_heap_bind(dev, as);
   if (result != VK_SUCCESS) {
      vk_object_free(&dev->vk, pAllocator, as);
      return result;
   }

   *pAccelerationStructure = hk_acceleration_structure_to_handle(as);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateAccelerationStructure2KHR(
   VkDevice device, const VkAccelerationStructureCreateInfo2KHR *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkAccelerationStructureKHR *pAccelerationStructure)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   struct hk_acceleration_structure *as =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*as),
                       VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
   if (!as)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   as->vk.addr = pCreateInfo->addressRange.address;
   as->vk.size = pCreateInfo->addressRange.size;

   VkResult result = hk_ray_heap_bind(dev, as);
   if (result != VK_SUCCESS) {
      vk_object_free(&dev->vk, pAllocator, as);
      return result;
   }

   *pAccelerationStructure = hk_acceleration_structure_to_handle(as);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyAccelerationStructureKHR(
   VkDevice device, VkAccelerationStructureKHR accelerationStructure,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_acceleration_structure, as, accelerationStructure);

   if (!as)
      return;

   hk_ray_heap_unbind(dev, as);
   vk_object_free(&dev->vk, pAllocator, as);
}

/* Honeykrisp's header and the 16 KiB alignment, then the tree: blocks 0 to
 * 2, every inner node but the root and every leaf entry a block (at most
 * 2 n + 3 blocks; an instance's entry two, then the transforms and the
 * instance map), then Metal's header.
 */
static uint64_t
hk_as_size_g15(VkGeometryTypeKHR type, uint32_t leaf_count)
{
   uint64_t n = MAX2(leaf_count, 1);

   if (type == VK_GEOMETRY_TYPE_INSTANCES_KHR)
      return HK_G15_PAD + HK_G15_INST_HEADER(n) + HK_G15_HEADER_SIZE;

   return HK_G15_PAD + (2 * n + 3) * HK_G15_BLOCK + HK_G15_HEADER_SIZE;
}

static VkDeviceSize
hk_get_as_size(VkDevice device,
               const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   if (hk_hwrt(dev)) {
      return hk_as_size_g15(vk_get_as_geometry_type(state->build_info),
                            state->leaf_node_count);
   }

   return hk_as_size(vk_get_as_geometry_type(state->build_info),
                     state->leaf_node_count);
}

/* The G15 encoder's state and tasks: a task an inner node */
static uint64_t
hk_g15_state_offset(const struct vk_acceleration_structure_build_state *state)
{
   return align64(state->scratch.header_offset + sizeof(struct vk_ir_header),
                  8);
}

static VkDeviceSize
hk_get_encode_scratch_size(
   VkDevice device, const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   if (!hk_hwrt(dev))
      return 0;

   return 8 + sizeof(struct hk_g15_encode_state) +
          MAX2(state->leaf_node_count, 2) * sizeof(struct hk_g15_task);
}

/* H-PLOC where the common builder takes PLOC (a top level, a bottom level
 * built to be traced), LBVH where it takes LBVH (four leaves or fewer, a fast
 * or updatable build). PLOC's workgroups wait on each other's progress at
 * every pass, which G15 does not promise; H-PLOC's subgroups climb LBVH's
 * radix tree, the second to reach a node going on with both halves, as
 * LBVH's own build does, so none waits. Its clusters merge by surface area,
 * as PLOC's do, where LBVH splits by the boxes' centres alone. G15's quad
 * leaves hold two triangles that share an edge: the builder's pairing pass
 * finds them (VK_BUILD_FLAG_HAS_QUADS), for either builder.
 *
 * The Morton codes take 64 bits over the scene's cube for both (morton_cube):
 * with 8 bits an axis, each normalized on its own, a scene long on one axis
 * splits its short axes first, into columns along the long one, and a ray
 * along a column it misses walks every leaf of it before its own hit (the
 * CTS's ray_query.stress: 60,000 triangles up z, 40,000 iterations a ray).
 */
static void
hk_get_build_config(VkDevice device,
                    struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_PLOC)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_HPLOC;

   state->config.u64_keys = true;

   if (hk_hwrt(dev) &&
       vk_get_as_geometry_type(state->build_info) ==
          VK_GEOMETRY_TYPE_TRIANGLES_KHR)
      state->config.late_pair_compression = true;
}

static VkResult
hk_get_pipeline(struct hk_device *dev, const char *name, const uint32_t *spv,
                uint32_t spv_size, uint32_t push_size, VkPipeline *pipeline,
                VkPipelineLayout *layout)
{
   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = push_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &range, name, strlen(name), layout);
   if (result != VK_SUCCESS)
      return result;

   *pipeline = vk_meta_lookup_pipeline(&dev->meta, name, strlen(name));
   if (*pipeline != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkShaderModuleCreateInfo module = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
   };

   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &module,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
      .layout = *layout,
   };

   return vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, name,
                                          strlen(name), pipeline);
}

/* The levels a tree of n leaves can take (encode_g15.comp): a node opens the
 * binary tree until it has eight children or only leaves, so one over at most
 * eight leaves holds them all, and one over more has eight children, each
 * over a leaf at least (the common builder's inner nodes have two children
 * over its active leaves), the largest over n - 7 at most: 24 from 169
 * leaves. A build past HK_G15_GROUP_LEAVES takes a dispatch and a barrier a
 * level, and every barrier starts the next dispatch in a new control stream
 * (64 KiB of the command pool), held until the command buffer is reset; the
 * smaller ones take one workgroup each of one dispatch (hk_encode_g15_group).
 */
static uint32_t
hk_g15_levels(uint32_t leaves)
{
   uint32_t n = MAX2(leaves, 8);
   return MIN2(HK_G15_MAX_LEVELS, 1 + DIV_ROUND_UP(n - 8, HK_G15_FANOUT - 1));
}

static struct hk_encode_g15_args
hk_encode_g15_args(struct hk_device *dev,
                   const struct vk_acceleration_structure_build_state *state,
                   uint32_t level)
{
   VK_FROM_HANDLE(vk_acceleration_structure, dst,
                  state->build_info->dstAccelerationStructure);
   uint64_t scratch = state->build_info->scratchData.deviceAddress;
   uint64_t va = vk_acceleration_structure_get_va(dst);
   uint64_t st = scratch + hk_g15_state_offset(state);

   return (struct hk_encode_g15_args){
      .intermediate_bvh = scratch + state->scratch.ir_offset,
      .output_header = va,
      .output_bvh = hk_g15_tree(va),
      .header = scratch + state->scratch.header_offset,
      .state = st,
      .tasks = st + sizeof(struct hk_g15_encode_state),
      .leaf_node_count = state->leaf_node_count,
      .geometry_type = vk_get_as_geometry_type(state->build_info),
      .level = level,
      .build_flags = state->config.build_flags,
      .heap = hk_ray_heap_va(dev),
      .slot = hk_acceleration_structure_from_handle(
                 state->build_info->dstAccelerationStructure)
                 ->slot,
   };
}

/* [tr] HK_HWRT_ENCODE=ladder: every build on the ladder, a dispatch a level
 * (hwrt-r332's encoder: the A/B's unit arm)
 */
static bool
hk_tr_encode_ladder(void)
{
   static int ladder = -1;
   if (ladder < 0) {
      const char *e = os_get_option("HK_HWRT_ENCODE");
      ladder = e && !strcmp(e, "ladder");
   }
   return ladder;
}

/* Whether a build is encoded whole by one workgroup (HK_G15_GROUP_LEAVES) */
static bool
hk_g15_one_group(const struct vk_acceleration_structure_build_state *state)
{
   if (hk_tr_encode_ladder())
      return false;
   return state->leaf_node_count <= HK_G15_GROUP_LEAVES;
}

/* [tr] the encoder's batches (vkCmdBuildAccelerationStructuresKHR calls), a
 * line at the first and every 1,024th: their builds by leaves (24 levels
 * from 169), those one workgroup encodes, the leaves, and the dispatches and
 * pipeline barriers the encoder recorded (the state's fills included)
 */
static struct {
   uint64_t batches, builds, group, leaves, dispatches, barriers;
   uint64_t by_leaves[4];
} hk_tr_enc;

static void
hk_tr_encode_count(const struct vk_acceleration_structure_build_state *states,
                   uint32_t build_count, uint32_t small, uint32_t levels)
{
   uint64_t leaves = 0;
   uint64_t by[4] = {0};
   for (uint32_t i = 0; i < build_count; i++) {
      uint32_t n = states[i].leaf_node_count;
      leaves += n;
      by[n <= 168 ? 0 : n <= 4096 ? 1 : n <= HK_G15_GROUP_LEAVES ? 2 : 3]++;
   }
   uint32_t large = build_count - small;
   uint64_t dispatches = (small ? 1 : 0) + large * (levels + 2);
   uint64_t barriers = 1 + (large ? levels + 2 : 0);

   p_atomic_add(&hk_tr_enc.builds, build_count);
   p_atomic_add(&hk_tr_enc.group, small);
   p_atomic_add(&hk_tr_enc.leaves, leaves);
   p_atomic_add(&hk_tr_enc.dispatches, dispatches);
   p_atomic_add(&hk_tr_enc.barriers, barriers);
   for (unsigned k = 0; k < 4; k++)
      p_atomic_add(&hk_tr_enc.by_leaves[k], by[k]);
   uint64_t b = p_atomic_inc_return(&hk_tr_enc.batches);
   if (b == 1 || b % 1024 == 0) {
      fprintf(stderr,
              "hwrt-build: %.3f s: batches %" PRIu64 ", builds %" PRIu64
              " (one group %" PRIu64 "; leaves <=168 %" PRIu64
              ", <=4096 %" PRIu64 ", <=65536 %" PRIu64 ", more %" PRIu64
              "), leaves %" PRIu64 ", encoder dispatches %" PRIu64
              ", barriers %" PRIu64 "%s\n",
              os_time_get_nano() / 1e9, b, p_atomic_read(&hk_tr_enc.builds),
              p_atomic_read(&hk_tr_enc.group),
              p_atomic_read(&hk_tr_enc.by_leaves[0]),
              p_atomic_read(&hk_tr_enc.by_leaves[1]),
              p_atomic_read(&hk_tr_enc.by_leaves[2]),
              p_atomic_read(&hk_tr_enc.by_leaves[3]),
              p_atomic_read(&hk_tr_enc.leaves),
              p_atomic_read(&hk_tr_enc.dispatches),
              p_atomic_read(&hk_tr_enc.barriers),
              hk_tr_encode_ladder() ? " (HK_HWRT_ENCODE=ladder)" : "");
   }
}

/* The small builds, one workgroup each in one dispatch: each clears its
 * state, encodes its levels between the workgroup's barriers and writes
 * block 1 and the headers (encode_g15.comp, HK_G15_ONE_GROUP)
 */
static void
hk_encode_g15_group(VkCommandBuffer commandBuffer,
                    struct vk_acceleration_structure_build_state *states,
                    uint32_t build_count, uint32_t small)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   VkResult result = hk_get_pipeline(
      dev, "hk-bvh-encode-g15-group", encode_g15_group_spv,
      sizeof(encode_g15_group_spv), sizeof(struct hk_encode_g15_group_args),
      &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct hk_encode_g15_args *builds =
      malloc(small * sizeof(struct hk_encode_g15_args));
   if (!builds) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint32_t n = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      if (hk_g15_one_group(&states[i]))
         builds[n++] = hk_encode_g15_args(dev, &states[i], 0);
   }
   assert(n == small);

   const struct hk_encode_g15_group_args push = {
      .builds = hk_pool_upload(cmd, builds, n * sizeof(*builds), 16),
   };
   free(builds);

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   disp->CmdDispatch(commandBuffer, n, 1, 1);
}

static void
hk_encode_g15(VkCommandBuffer commandBuffer,
              struct vk_acceleration_structure_build_state *states,
              uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   uint32_t small = 0;
   for (uint32_t i = 0; i < build_count; i++)
      small += hk_g15_one_group(&states[i]);

   /* [tr] the ladder's levels, for the count */
   uint32_t tr_levels = 1;
   for (uint32_t i = 0; i < build_count; i++) {
      if (!hk_g15_one_group(&states[i]))
         tr_levels = MAX2(tr_levels, hk_g15_levels(states[i].leaf_node_count));
   }
   hk_tr_encode_count(states, build_count, small, tr_levels);

   /* The state aliases the sort buffers the builder's passes used */
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   if (small)
      hk_encode_g15_group(commandBuffer, states, build_count, small);
   if (small == build_count)
      return;

   for (uint32_t i = 0; i < build_count; i++) {
      if (hk_g15_one_group(&states[i]))
         continue;
      uint64_t scratch = states[i].build_info->scratchData.deviceAddress;
      hk_cmd_fill(cmd, scratch + hk_g15_state_offset(&states[i]),
                  sizeof(struct hk_g15_encode_state), 0);
   }
   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   VkResult result = hk_get_pipeline(
      dev, "hk-bvh-encode-g15", encode_g15_spv, sizeof(encode_g15_spv),
      sizeof(struct hk_encode_g15_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);

   /* Every large build's level, then a barrier: a level's tasks and its
    * indirect dispatch are the previous level's writes; the levels the
    * largest build can take, then the last pass (level HK_G15_MAX_LEVELS)
    */
   uint32_t levels = 1;
   for (uint32_t i = 0; i < build_count; i++) {
      if (!hk_g15_one_group(&states[i]))
         levels = MAX2(levels, hk_g15_levels(states[i].leaf_node_count));
   }
   /* [tr] HK_HWRT_LEVELS=N: N levels whatever the leaves (24: build 1's) */
   if (os_get_option("HK_HWRT_LEVELS"))
      levels = CLAMP(atoi(os_get_option("HK_HWRT_LEVELS")), 1, HK_G15_MAX_LEVELS);

   for (uint32_t l = 0; l <= levels; l++) {
      uint32_t level = l == levels ? HK_G15_MAX_LEVELS : l;
      for (uint32_t i = 0; i < build_count; i++) {
         if (hk_g15_one_group(&states[i]))
            continue;

         const struct hk_encode_g15_args push =
            hk_encode_g15_args(dev, &states[i], level);

         disp->CmdPushConstants(commandBuffer, layout,
                                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                &push);

         if (level == 0 || level == HK_G15_MAX_LEVELS) {
            hk_cmd_dispatch_unaligned(commandBuffer, 1, 1, 1);
         } else {
            hk_cmd_dispatch_indirect_addr(
               commandBuffer, push.state + offsetof(struct hk_g15_encode_state,
                                                    dispatch[level]));
         }
      }

      vk_bvh_build_barrier_compute_to_compute(commandBuffer, true);
   }
}

static void
hk_encode(VkCommandBuffer commandBuffer, struct vk_device *vk_dev,
          struct vk_meta_device *meta,
          const struct vk_acceleration_structure_build_args *args,
          struct vk_acceleration_structure_build_state *states,
          uint32_t build_count, bool flushed_compute_after_init_update_scratch)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   if (hk_hwrt(dev)) {
      hk_encode_g15(commandBuffer, states, build_count);
      return;
   }

   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   VkResult result =
      hk_get_pipeline(dev, "hk-bvh-encode", encode_spv, sizeof(encode_spv),
                      sizeof(struct hk_encode_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);

   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR type = vk_get_as_geometry_type(state->build_info);
      uint64_t scratch = state->build_info->scratchData.deviceAddress;

      const struct hk_encode_args push = {
         .intermediate_bvh = scratch + state->scratch.ir_offset,
         .output_bvh = vk_acceleration_structure_get_va(dst),
         .header = scratch + state->scratch.header_offset,
         .size = hk_as_size(type, state->leaf_node_count),
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = type,
      };

      disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(push), &push);

      /* Invocation 0 writes the header, also of an empty structure */
      hk_cmd_dispatch_unaligned(commandBuffer, MAX2(state->leaf_node_count, 1),
                                1, 1);
   }
}

static void
hk_write_buffer_cp(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                   void *data, uint32_t size)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   hk_cmd_copy(cmd, addr, hk_pool_upload(cmd, data, size, 4), size);
}

/* hk_cmd_copy's dispatch is a compute one: the pipeline barrier the builder
 * puts after these writes orders them.
 */
static void
hk_flush_buffer_write_cp(VkCommandBuffer commandBuffer)
{
}

static void
hk_cmd_fill_buffer_addr(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                        VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   hk_cmd_fill(cmd, addr, size, data);
}

static const struct vk_acceleration_structure_build_ops hk_build_ops = {
   .get_build_config = hk_get_build_config,
   .get_as_size = hk_get_as_size,
   .get_encode_scratch_size = hk_get_encode_scratch_size,
   .encode = hk_encode,
};

void
hk_device_init_accel_struct(struct hk_device *dev)
{
   dev->vk.as_build_ops = &hk_build_ops;
   dev->vk.write_buffer_cp = hk_write_buffer_cp;
   dev->vk.flush_buffer_write_cp = hk_flush_buffer_write_cp;
   dev->vk.cmd_dispatch_unaligned = hk_cmd_dispatch_unaligned;
   dev->vk.cmd_fill_buffer_addr = hk_cmd_fill_buffer_addr;
}

/* The driver programs' stack and spill pages per core: Apple's 44; ours are
 * not measured
 */
#define HK_RAY_STACK_PAGES   44
/* 14 leaf kinds x 8 variants x 8 leaf slots, 16 bytes an entry (27.x's
 * firmware: 0x1A040 = 0)
 */
#define HK_RAY_TABLE_SIZE    0x3800

/* The ray unit's state for a compute command (the kernel's
 * DRM_ASAHI_COMPUTE_RAY_QUERY): the SCS's 4 KiB pages per core are its
 * layout's end rounded up plus one, their list's a 256th of them, as Metal
 * sizes them (t8: 815 and 4; with instances 1550 and 7).
 */
static struct drm_asahi_cmd_compute_ray_query
hk_ray_unit_state(uint64_t table, uint64_t default_entry[2])
{
   uint64_t rays = HK_RAY_CLIQUES * 32;
   uint64_t end = HK_RAY_STACKS + 8 * HK_RAY_DEPTH * rays +
                  HK_RAY_DRIVER_DATA * rays;
   uint32_t pages = DIV_ROUND_UP(end, 4096) + 1;

   return (struct drm_asahi_cmd_compute_ray_query){
      .table = table,
      .table_size = HK_RAY_TABLE_SIZE,
      .window = table,
      .window_last_page = 0,
      .default_entry = {default_entry[0], default_entry[1]},
      .scs_pages = pages,
      .scs_list_pages = DIV_ROUND_UP(pages, 256),
      .stack_pages = HK_RAY_STACK_PAGES,
      .cliques = HK_RAY_CLIQUES,
      .depth = HK_RAY_DEPTH,
   };
}

/* A table entry's high word (spec agx-g15c/ray-tracing-programs.md): the
 * program's shader info as Apple's triangle entries carry it, which the
 * replays' markers ran in every slot; the default entry's, Apple's
 */
#define HK_RAY_W1_SLOT    (0x800001D0ull << 32)
#define HK_RAY_W1_PUSH    (0x80000180ull << 32)
#define HK_RAY_W1_POP     (0x80000100ull << 32)
#define HK_RAY_W1_DEFAULT 0x16000000000ull

/* The slots, 27.x's layout (leaf + 8 (variant + 8 group)): the instance
 * leaf's push and pop, the BLAS's quad leaf under variant 1 (blas-1123's
 * table), and the box records' leaves 0 and 1 under variant 1 (group 8,
 * typeIdx[5]: entries 512 + 8 variant + leaf; Metal's
 * getCommonDriverIntersectionShaderInfos gives each variant two box records)
 */
#define HK_RAY_PUSH 584
#define HK_RAY_POP  585
#define HK_RAY_QUAD 10
#define HK_RAY_BOX  520

/* A program's stub, as Metal's compute entry's tail (the replays' hwasm.stub):
 * speclm, ldshdr of the body (64 B aligned, its size class from its size),
 * spectpr with no coordinate registers or stack, stop: 32 bytes
 */
static void
hk_ray_stub(uint8_t *out, uint64_t body, size_t size)
{
   static const uint8_t speclm[8] = {0x77, 0x00, 0x2a, 0x41, 0, 0, 0, 0};
   static const uint8_t spectpr[10] = {0xf7, 0x00, 0x2a, 0, 0, 0, 0, 0, 0, 0};
   static const uint8_t stop[4] = {0x0e, 0, 0, 0};
   static const uint8_t size_class[4] = {2, 0, 1, 3};
   uint64_t lo = 0x2A0177 | ((body >> 6) << 23);
   uint16_t hi = (size_class[MIN2(size >> 7, 3)] << 1) | ((body >> 47) & 1);

   assert((body & 63) == 0 && body < BITFIELD64_BIT(48));
   memcpy(out, speclm, 8);
   memcpy(out + 8, &lo, 8);
   memcpy(out + 16, &hi, 2);
   memcpy(out + 18, spectpr, 10);
   memcpy(out + 28, stop, 4);
}

/* The driver table, in a 16 KiB page of its own, which is the window: its
 * entries start the driver programs through their stubs
 * (ray-tracing-programs.md). The push, the pop, the quad leaf's and, on the
 * candidate path, the box leaf's start ours (hk_ray_programs.c); every
 * other slot and the default the miss, which answers as the replays'
 * markers did (no hit, the walk goes on), so no leaf the unit meets starts
 * an unmapped program. The opaque path's flags cull boxes in the unit (u53
 * bit 4), so its box slots keep the miss.
 */
/* [tr] HK_HWRT_TRACE (hk_nir_ray_tracing.h) */
uint64_t hk_hwrt_trace_va;

/* [tr] the trace's records at the device's end, on stderr: each program's
 * per ray and group lane, each query's per invocation
 */
static const uint32_t *hk_ray_trace_map;
/* [tr] the BVH heap, whose first entries the dump prints */
static const uint64_t *hk_ray_heap_map;

static void
hk_ray_trace_dump(void)
{
   static const char *const names[HK_RAY_PROGRAMS] = {"miss", "push", "pop",
                                                      "quad", "box"};
   const uint32_t *w = hk_ray_trace_map;
   if (!w)
      return;
   hk_ray_trace_map = NULL;
   unsigned starts[HK_RAY_PROGRAMS] = {0}, records[HK_RAY_PROGRAMS] = {0};
   unsigned queries = 0, hits = 0;

   for (unsigned p = 0; p < HK_RAY_PROGRAMS; ++p) {
      for (unsigned r = 0; r < HK_RAY_TRACE_PROG / 32; ++r) {
         const uint32_t *x = w + (p * HK_RAY_TRACE_PROG + r * 32) / 4;
         if (!x[0] && !x[1] && !x[6])
            continue;
         records[p]++;
         starts[p] += x[0] & 0xffff;
         float f;
         memcpy(&f, &x[7], 4);
         fprintf(stderr,
                 "hwrt-trace: %s slot %u g %u: w0 %#x starts %u sr105 %#x "
                 "leaf %#x:%08x sr104 %u lane %u count %u index %u reply %#x "
                 "extra %#x (%g)\n",
                 names[p], r / 4, r % 4, x[0], x[0] & 0xffff, x[1],
                 x[3] & 0xffff, x[2], x[4], x[5] & 0xff, (x[5] >> 8) & 0xff,
                 (x[5] >> 16) & 0xff, x[6], x[7], f);
      }
   }
   for (unsigned i = 0; i < 4096; ++i) {
      const uint32_t *x = w + (HK_RAY_TRACE_QUERY + i * 32) / 4;
      if (!x[0])
         continue;
      queries++;
      hits += (x[2] >> 30) != 0;
      float t;
      memcpy(&t, &x[5], 4);
      fprintf(stderr,
              "hwrt-trace: query %u: loops %u slot %u cc %#x %#x header %#x "
              "t %g cc+4 at the loop's end %#x w7 %#x\n",
              i, x[0] & 0xffff, x[1], x[2], x[3], x[4], t, x[6], x[7]);
      const uint32_t *y = w + (HK_RAY_TRACE_QUERY2 + i * 16) / 4;
      float tr, to;
      memcpy(&tr, &y[0], 4);
      memcpy(&to, &y[2], 4);
      fprintf(stderr,
              "hwrt-trace: query %u before the unit: tmax %g w7 %#x (register "
              "base), tmax %g (offset 0x8018) mark %#x\n",
              i, tr, y[1], to, y[3]);
   }
   /* the candidate path's issue records and what the push read */
   unsigned issues = 0, ran_ahead = 0, push_reads = 0, push_flagless = 0;
   for (unsigned i = 0; i < 4096; ++i) {
      const uint32_t *x = w + (HK_RAY_TRACE_QUERY3 + i * 32) / 4;
      if ((x[0] >> 24) != 0x5c)
         continue;
      issues++;
      float tm;
      memcpy(&tm, &x[4], 4);
      unsigned slot = (x[0] >> 8) & 0xfff;
      /* the push's records for the slot at the device's end */
      unsigned now = 0;
      for (unsigned g = 0; g < 4; ++g)
         now += w[(1 * HK_RAY_TRACE_PROG + (slot * 4 + g) * 32) / 4] & 0xffff;
      ran_ahead += now > x[7];
      fprintf(stderr,
              "hwrt-trace: issue %u: slot %u candx %#x rec %#x header stored %#x read "
              "back %#x, tmax %g, instance %#x; read after intersect_ray %#x; "
              "push starts at the walk's end %u, at the device's end %u\n",
              i, slot, (x[0] & 0xff) | ((x[0] >> 20) & 0xf) << 8, x[1], x[2], x[3],
              tm, x[5], x[6], x[7], now);
   }
   for (unsigned r = 0; r < 4096 * 4; ++r) {
      const uint32_t *x = w + (HK_RAY_TRACE_PUSH2 + r * 16) / 4;
      if (!x[3])
         continue;
      push_reads++;
      push_flagless += x[0] != ~0u && !((x[0] >> 1) & 0x3f);
      float tm;
      memcpy(&tm, &x[2], 4);
      fprintf(stderr,
              "hwrt-trace: push %u g %u read: header %#x (flags %#x) instance "
              "%#x tmax %g rec %#x\n",
              r / 4, r % 4, x[0], (x[0] >> 1) & 0x3f, x[1], tm, x[3]);
   }
   if (issues || push_reads)
      fprintf(stderr,
              "hwrt-trace: issues %u (the walk not ended when the kernel went "
              "on: %u); push reads %u, %u of them no ray flags in the "
              "Header\n",
              issues, ran_ahead, push_reads, push_flagless);
   for (unsigned i = 0; hk_ray_heap_map && i < 8; ++i) {
      if (hk_ray_heap_map[2 * i] || hk_ray_heap_map[2 * i + 1])
         fprintf(stderr, "hwrt-trace: heap %u: %#" PRIx64 " %#" PRIx64 "\n", i,
                 hk_ray_heap_map[2 * i], hk_ray_heap_map[2 * i + 1]);
   }
   hk_ray_heap_map = NULL;
   fprintf(stderr,
           "hwrt-trace: walks left in the unit %u, issues on a slot so left "
           "%u, walks drained %u\n",
           w[HK_RAY_TRACE_LEFT / 4], w[HK_RAY_TRACE_LEFT / 4 + 1],
           w[HK_RAY_TRACE_LEFT / 4 + 2]);
   fprintf(stderr,
           "hwrt-trace: starts miss %u push %u pop %u quad %u box %u; records "
           "%u %u %u %u %u; queries %u, committed %u\n",
           starts[0], starts[1], starts[2], starts[3], starts[4], records[0],
           records[1], records[2], records[3], records[4], queries, hits);
}

/* [tr] HK_HWRT_HIST's histograms (hk_nir_ray_tracing.h), per program: its
 * launches and lanes, the lanes a launch, the launches' share by active
 * lanes (1, 2-4, 5-8, 9-16, 17-31, 32) and its lanes' by leaf count; the
 * queries' groups and lanes at intersect_ray and the bit-62 loop's resumes;
 * then each program's launches and lanes a query lane (a ray)
 */
static void
hk_ray_hist_dump(const uint32_t *h)
{
   static const char *const names[HK_RAY_PROGRAMS] = {"miss", "push", "pop",
                                                      "quad", "box"};
   static const unsigned cut[] = {1, 4, 8, 16, 31, 32};
   const uint32_t *q = h + HK_RAY_HIST_QUERY;
   double groups = 0, rays = 0;
   for (unsigned n = 0; n <= 32; ++n) {
      groups += q[3 + n];
      rays += (double)n * q[3 + n];
   }
   fprintf(stderr,
           "hwrt-hist: queries: %.0f groups, %.0f lanes (%.2f a group), %u "
           "resumes\n",
           groups, rays, groups ? rays / groups : 0, q[2]);
   for (unsigned p = 0; p < HK_RAY_PROGRAMS; ++p) {
      const uint32_t *x = h + p * HK_RAY_HIST_PROG;
      double launches = 0, lanes = 0;
      for (unsigned n = 0; n <= 32; ++n) {
         launches += x[n];
         lanes += (double)n * x[n];
      }
      char share[160] = "", counts[160] = "";
      unsigned lo = 0, at = 0;
      for (unsigned c = 0; c < ARRAY_SIZE(cut); ++c) {
         double k = 0;
         for (unsigned n = lo; n <= cut[c]; ++n)
            k += x[n];
         at += snprintf(share + at, sizeof(share) - at, " <=%u %.1f%%", cut[c],
                        launches ? 100 * k / launches : 0);
         lo = cut[c] + 1;
      }
      at = 0;
      for (unsigned v = 0; v < 8; ++v)
         at += snprintf(counts + at, sizeof(counts) - at, " %u:%u", v, x[40 + v]);
      fprintf(stderr,
              "hwrt-hist: %s: %.0f launches, %.0f lanes (%.2f a launch;%s), "
              "lanes by leaf count%s; a ray %.3f launches, %.3f lanes\n",
              names[p], launches, lanes, launches ? lanes / launches : 0, share,
              counts, rays ? launches / rays : 0, rays ? lanes / rays : 0);
   }
}

VkResult
hk_ray_unit_init(struct hk_device *dev)
{
   if (!hk_hwrt(dev) ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_RAY_QUERY))
      return VK_SUCCESS;

   /* [tr] the trace buffer, before the programs are compiled with its VA */
   if (os_get_option("HK_HWRT_TRACE")) {
      dev->ray_unit.trace = agx_bo_create(&dev->dev, HK_RAY_TRACE_SIZE, 0, 0,
                                          "Ray unit trace");
      if (dev->ray_unit.trace) {
         memset(agx_bo_map(dev->ray_unit.trace), 0, HK_RAY_TRACE_SIZE);
         hk_hwrt_trace_va = dev->ray_unit.trace->va->addr;
         /* at the device's end, or at exit if the device never ends (a
          * lost device, a failed wait): the mapping outlives the GPU
          */
         static bool registered;
         hk_ray_trace_map = agx_bo_map(dev->ray_unit.trace);
         if (!registered) {
            registered = true;
            atexit(hk_ray_trace_dump);
         }
         fprintf(stderr, "hwrt-trace: buffer at %#" PRIx64 "\n",
                 hk_hwrt_trace_va);
      }
   }

   /* [tr] HK_HWRT_HIST: the histograms, before the programs are compiled
    * with their VA
    */
   if (os_get_option("HK_HWRT_HIST") && atoi(os_get_option("HK_HWRT_HIST"))) {
      dev->ray_unit.hist =
         agx_bo_create(&dev->dev, HK_RAY_HIST_SIZE, 0, 0, "Ray unit histograms");
      if (dev->ray_unit.hist) {
         memset(agx_bo_map(dev->ray_unit.hist), 0, HK_RAY_HIST_SIZE);
         hk_hwrt_hist_va = dev->ray_unit.hist->va->addr;
      }
   }
   if (dev->ray_unit.trace || dev->ray_unit.hist)
      fprintf(stderr, "hwrt-trace: candidate programs: push %u, quad %u, box %u\n",
              hk_hwrt_cand_prog(0), hk_hwrt_cand_prog(1), hk_hwrt_cand());
   /* HK_HWRT_PROGRAMS, a test of the walk: the compiled programs installed,
    * of m (the miss, in every slot and the default), p (the push and the
    * pop), q (the quad leaf's) and b (the box leaf's, the candidate path's);
    * "pqb" when unset, "none" the hand-made miss alone
    */
   static const struct {
      enum hk_ray_program p;
      char c;
      unsigned slot;
      uint64_t w1;
   } ours[] = {
      {HK_RAY_PROGRAM_MISS, 'm', 0, 0},
      {HK_RAY_PROGRAM_PUSH, 'p', HK_RAY_PUSH, HK_RAY_W1_PUSH},
      {HK_RAY_PROGRAM_POP, 'p', HK_RAY_POP, HK_RAY_W1_POP},
      {HK_RAY_PROGRAM_QUAD, 'q', HK_RAY_QUAD, HK_RAY_W1_SLOT},
      {HK_RAY_PROGRAM_BOX, 'b', HK_RAY_BOX, HK_RAY_W1_SLOT},
   };
   const char *want = os_get_option("HK_HWRT_PROGRAMS");
   struct agx_shader_part bins[ARRAY_SIZE(ours)] = {0};
   bool on[ARRAY_SIZE(ours)];

   /* each program a 64-byte stub, then its body: the hand-made miss's first */
   size_t size = 64 + ALIGN_POT(sizeof(hk_ray_miss), 64);
   for (unsigned i = 0; i < ARRAY_SIZE(ours); ++i) {
      on[i] = strchr(want ? want : "pqb", ours[i].c) != NULL &&
              (ours[i].p != HK_RAY_PROGRAM_BOX || hk_hwrt_cand());
      if (on[i]) {
         hk_ray_program_compile(dev, ours[i].p, &bins[i]);
         size += 64 + ALIGN_POT(bins[i].info.binary_size, 64);
      }
   }

   dev->ray_unit.programs =
      agx_bo_create(&dev->dev, ALIGN_POT(size, 0x4000), 0,
                    AGX_BO_EXEC | AGX_BO_LOW_VA, "Ray unit driver programs");
   if (!dev->ray_unit.programs) {
      for (unsigned i = 0; i < ARRAY_SIZE(ours); ++i)
         free(bins[i].binary);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   uint8_t *code = agx_bo_map(dev->ray_unit.programs);
   uint64_t code_va = dev->ray_unit.programs->va->addr;
   uint64_t at[ARRAY_SIZE(ours)];
   memset(code, 0, ALIGN_POT(size, 0x4000));
   memcpy(code + 64, hk_ray_miss, sizeof(hk_ray_miss));
   hk_ray_stub(code, code_va + 64, sizeof(hk_ray_miss));

   size_t off = 64 + ALIGN_POT(sizeof(hk_ray_miss), 64);
   for (unsigned i = 0; i < ARRAY_SIZE(ours); ++i) {
      if (!on[i])
         continue;
      unsigned len = bins[i].info.binary_size;
      memcpy(code + off + 64, bins[i].binary, len);
      hk_ray_stub(code + off, code_va + off + 64, len);
      at[i] = code_va + off;
      off += 64 + ALIGN_POT(len, 64);
      free(bins[i].binary);
      /* [tr] where each compiled program went, its size and registers;
       * HK_HWRT_DUMP=DIR its body as DIR/<c><slot>.bin
       */
      if (dev->ray_unit.trace) {
         fprintf(stderr,
                 "hwrt-trace: program %c%u: stub %#" PRIx64 ", %u bytes, "
                 "%u half-registers\n",
                 ours[i].c, ours[i].slot, at[i], len, bins[i].info.nr_gprs);
         const char *dir = os_get_option("HK_HWRT_DUMP");
         char path[512];
         if (dir && snprintf(path, sizeof(path), "%s/%c%u.bin", dir, ours[i].c,
                             ours[i].slot) < (int)sizeof(path)) {
            FILE *f = fopen(path, "wb");
            if (f) {
               fwrite(code + at[i] - code_va + 64, 1, len, f);
               fclose(f);
            }
         }
      }
   }
   uint64_t miss_va = on[0] ? at[0] : code_va;

   dev->ray_unit.table =
      agx_bo_create(&dev->dev, 0x4000, 0x4000, 0, "Ray unit driver table");
   if (!dev->ray_unit.table) {
      agx_bo_unreference(&dev->dev, dev->ray_unit.programs);
      dev->ray_unit.programs = NULL;
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   uint64_t *table = agx_bo_map(dev->ray_unit.table);
   memset(table, 0, 0x4000);
   for (unsigned i = 0; i < HK_RAY_TABLE_SIZE / 16; ++i) {
      table[2 * i + 0] = miss_va;
      table[2 * i + 1] = HK_RAY_W1_SLOT;
   }

   /* the push and the pop (instance leaves, variant 1) with Apple's words */
   table[2 * HK_RAY_PUSH + 1] = HK_RAY_W1_PUSH;
   table[2 * HK_RAY_POP + 1] = HK_RAY_W1_POP;
   for (unsigned i = 1; i < ARRAY_SIZE(ours); ++i) {
      if (on[i])
         table[2 * ours[i].slot + 0] = at[i];
      /* the box program also in the second box record's slot (leaf 1) */
      if (on[i] && ours[i].p == HK_RAY_PROGRAM_BOX)
         table[2 * (ours[i].slot + 1) + 0] = at[i];
   }

   uint64_t miss[2] = {miss_va, HK_RAY_W1_DEFAULT};
   dev->ray_unit.state = hk_ray_unit_state(dev->ray_unit.table->va->addr, miss);
   assert(dev->ray_unit.state.scs_pages == 1550);

   dev->ray_unit.heap = agx_bo_create(&dev->dev, HK_RAY_HEAP_SLOTS * 16, 0, 0,
                                      "BVH heap");
   if (!dev->ray_unit.heap) {
      agx_bo_unreference(&dev->dev, dev->ray_unit.table);
      agx_bo_unreference(&dev->dev, dev->ray_unit.programs);
      dev->ray_unit.table = NULL;
      dev->ray_unit.programs = NULL;
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   memset(agx_bo_map(dev->ray_unit.heap), 0, HK_RAY_HEAP_SLOTS * 16);
   if (dev->ray_unit.trace)
      hk_ray_heap_map = agx_bo_map(dev->ray_unit.heap);
   simple_mtx_init(&dev->ray_unit.lock, mtx_plain);
   util_idalloc_init(&dev->ray_unit.slots, 1024);
   util_idalloc_reserve(&dev->ray_unit.slots, 0);
   return VK_SUCCESS;
}

void
hk_ray_unit_finish(struct hk_device *dev)
{
   /* [tr] the unit's commands, traced or not */
   if (dev->ray_unit.table)
      fprintf(stderr, "hwrt-trace: ray-unit commands %u%s\n",
              dev->ray_unit.tr_commands, hk_hwrt_cand() ? " (candidate path)" : "");

   if (dev->ray_unit.hist) {
      hk_ray_hist_dump(agx_bo_map(dev->ray_unit.hist));
      agx_bo_unreference(&dev->dev, dev->ray_unit.hist);
      dev->ray_unit.hist = NULL;
      hk_hwrt_hist_va = 0;
   }
   if (dev->ray_unit.trace) {
      hk_ray_trace_dump();
      agx_bo_unreference(&dev->dev, dev->ray_unit.trace);
      dev->ray_unit.trace = NULL;
      hk_hwrt_trace_va = 0;
   }

   if (dev->ray_unit.heap) {
      /* an acceleration structure the application left behind */
      assert(dev->ray_unit.live == 0);
      util_idalloc_fini(&dev->ray_unit.slots);
      simple_mtx_destroy(&dev->ray_unit.lock);
      agx_bo_unreference(&dev->dev, dev->ray_unit.heap);
   }

   agx_bo_unreference(&dev->dev, dev->ray_unit.table);
   agx_bo_unreference(&dev->dev, dev->ray_unit.programs);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetAccelerationStructureBuildSizesKHR(
   VkDevice device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   vk_get_as_build_sizes(device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, &hk_build_args);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_meta_save save;

   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   vk_cmd_build_acceleration_structures(commandBuffer, &dev->vk, &dev->meta,
                                        infoCount, pInfos, ppBuildRangeInfos,
                                        &hk_build_args);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

/* G15's tree moves to the destination's 16 KiB boundary (copy_g15.comp):
 * 16 bytes an invocation, up to the destination's room for a tree
 */
static void
hk_cmd_copy_g15(struct hk_cmd_buffer *cmd, struct vk_acceleration_structure *src,
                struct vk_acceleration_structure *dst)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   VkCommandBuffer commandBuffer = hk_cmd_buffer_to_handle(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   struct hk_meta_save save;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   VkResult result = hk_get_pipeline(
      dev, "hk-bvh-copy-g15", copy_g15_spv, sizeof(copy_g15_spv),
      sizeof(struct hk_copy_g15_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const struct hk_copy_g15_args push = {
      .src = vk_acceleration_structure_get_va(src),
      .dst = vk_acceleration_structure_get_va(dst),
      .heap = hk_ray_heap_va(dev),
      .slot = container_of(dst, struct hk_acceleration_structure, vk)->slot,
   };
   uint64_t room = dst->size > HK_G15_PAD ? dst->size - HK_G15_PAD : 0;

   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   hk_cmd_dispatch_unaligned(commandBuffer, MAX2(room / 16, 1), 1, 1);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

/* copy.comp in MODE over src: the dispatch's group counts at indirect when it
 * is not 0, else an invocation a word of max_size
 */
static void
hk_cmd_bvh_copy(struct hk_cmd_buffer *cmd, uint64_t src, uint64_t dst,
                uint64_t max_size, uint64_t indirect, uint32_t mode)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkCommandBuffer commandBuffer = hk_cmd_buffer_to_handle(cmd);
   struct hk_meta_save save;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   VkResult result =
      hk_get_pipeline(dev, "hk-bvh-copy", copy_spv, sizeof(copy_spv),
                      sizeof(struct hk_copy_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct hk_copy_args push = {.src = src, .dst = dst, .mode = mode};
   memcpy(push.uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(push.uuid + VK_UUID_SIZE / 4, pdev->vk.properties.pipelineCacheUUID,
          VK_UUID_SIZE);

   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(push), &push);
   if (indirect)
      hk_cmd_dispatch_dgc(cmd, indirect);
   else
      hk_cmd_dispatch_unaligned(commandBuffer, DIV_ROUND_UP(max_size, 4), 1, 1);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

/* The bytes of a structure are all it is (its node references are offsets),
 * and the copy takes as many as its header says, a clone's or a compaction's
 * alike. Not the objects' sizes: an application may make a structure the
 * rest of its buffer (vkd3d-proton does, D3D12 having no size), and a copy
 * that long writes over whatever the buffer holds after the destination.
 */
VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   uint64_t src_va = vk_acceleration_structure_get_va(src);

   if (hk_hwrt(hk_cmd_buffer_device(cmd))) {
      hk_cmd_copy_g15(cmd, src, dst);
      return;
   }

   hk_cmd_bvh_copy(cmd, src_va, vk_acceleration_structure_get_va(dst), 0,
                   src_va + offsetof(struct hk_bvh_header, copy_dispatch_size),
                   HK_COPY_MODE_COPY);
}

/* At most one instance per 120 bytes of the structure */
static uint64_t
hk_max_serialized_size(uint64_t as_size)
{
   return sizeof(struct vk_accel_struct_serialization_header) +
          as_size / sizeof(struct hk_bvh_instance_node) * sizeof(uint64_t) +
          as_size;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);

   hk_cmd_bvh_copy(cmd, vk_acceleration_structure_get_va(src),
                   pInfo->dst.deviceAddress, hk_max_serialized_size(src->size),
                   0, HK_COPY_MODE_SERIALIZE);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);

   hk_cmd_bvh_copy(cmd, pInfo->src.deviceAddress,
                   vk_acceleration_structure_get_va(dst), dst->size, 0,
                   HK_COPY_MODE_DESERIALIZE);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   bool compat =
      memcmp(pVersionInfo->pVersionData, pdev->vk.properties.driverUUID,
             VK_UUID_SIZE) == 0 &&
      memcmp(pVersionInfo->pVersionData + VK_UUID_SIZE,
             pdev->vk.properties.pipelineCacheUUID, VK_UUID_SIZE) == 0;

   *pCompatibility =
      compat ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
             : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}
