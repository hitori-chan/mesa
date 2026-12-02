/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* Acceleration structures: Mesa's common builder (vk_acceleration_structure.c)
 * writes its intermediate tree, encode.comp turns it into Honeykrisp's
 * (bvh/hk_bvh_defines.h), which hk_nir_ray_tracing.c walks; refit.comp
 * updates a bottom level of it in place of a build. Under hwrt (on
 * G15 by default with the kernel's ray-unit features, agx_open_device;
 * ASAHI_MESA_DEBUG=nohwrt keeps Honeykrisp's), encode_g15.comp writes G15's
 * ray-intersection format instead (bvh/hk_bvh_g15.h), which the ray unit
 * walks; refit_g15.comp updates it, copy_g15.comp copies it, and its
 * serialization is not done.
 * Under hwrt each structure takes a slot in the device's BVH heap when it is
 * made (hk_ray_heap_bind).
 */

#include "asahi/compiler/agx_compile.h"
#include "asahi/genxml/agx_pack.h"
#include "asahi/lib/agx_helpers.h"
#include "util/os_time.h"
#include "bvh/hk_bvh_defines.h"
#include "bvh/hk_bvh_g15.h"
#include "hk_ray_programs.h"
#include "util/os_misc.h"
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

static const uint32_t refit_spv[] = {
#include "bvh/refit.spv.h"
};

static const uint32_t refit_init_spv[] = {
#include "bvh/refit_init.spv.h"
};

static const uint32_t refit_g15_spv[] = {
#include "bvh/refit_g15.spv.h"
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

/* The sort a dispatch a step: G15 stalls a core's other workgroups while one
 * spins, and the single dispatch's waits can hang. Morton codes over the
 * scene's cube, 21 bits an axis (hk_get_build_config's 64-bit keys).
 */
#define HK_BUILD_ARGS                                                          \
   .subgroup_size = 32,                                                        \
   .bvh_bounds_offset = offsetof(struct hk_bvh_header, bounds),                \
   .root_flags_offset = -1, .morton_sort_workgroup_size = 512,                 \
   .morton_sort_kvs_per_thread = 2, .morton_sort_per_step = true,              \
   .morton_cube = true

static const struct vk_acceleration_structure_build_args hk_build_args = {
   HK_BUILD_ARGS,
};

/* A bottom level's update refits its tree, Honeykrisp's (refit.comp) or
 * G15's (refit_g15.comp); under HK_PERFTEST=noupdate it is built whole
 */
static const struct vk_acceleration_structure_build_args hk_build_args_update = {
   HK_BUILD_ARGS,
   .has_update = true,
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

/* The boxes of a tree of n leaves, the root's at least */
static uint32_t
hk_box_count(uint32_t leaf_count)
{
   return MAX2(leaf_count, 2) - 1;
}

/* The header, a box per internal node (at least the root), the leaves, and a
 * box node's size after them: the walk loads that much from every node. An
 * updatable structure's parent links after them, a word a node.
 */
static uint64_t
hk_as_size(VkGeometryTypeKHR type, uint32_t leaf_count, bool updatable)
{
   uint64_t boxes = hk_box_count(leaf_count);
   uint64_t size = HK_BVH_PARENTS(sizeof(struct hk_bvh_header) +
                                     boxes * sizeof(struct hk_bvh_box_node),
                                  (uint64_t)leaf_count, hk_leaf_node_size(type));

   if (updatable)
      size += (leaf_count + boxes) * sizeof(uint32_t);

   return size;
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
 * 2, an updatable structure's node table (hk_g15_refit_node), every inner
 * node but the root and every leaf entry a block (at most 2 n + 3 blocks;
 * an instance's entry two, then the transforms and the instance map), then
 * Metal's header.
 */
static uint64_t
hk_as_size_g15(VkGeometryTypeKHR type, uint32_t leaf_count, bool updatable)
{
   uint64_t n = MAX2(leaf_count, 1);

   if (type == VK_GEOMETRY_TYPE_INSTANCES_KHR)
      return HK_G15_PAD + HK_G15_INST_HEADER(n) + HK_G15_HEADER_SIZE;

   uint64_t blocks = 2 * n + 3 + (updatable ? HK_G15_REFIT_BLOCKS(n) : 0);
   return HK_G15_PAD + blocks * HK_G15_BLOCK + HK_G15_HEADER_SIZE;
}

static VkDeviceSize
hk_get_as_size(VkDevice device,
               const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   if (hk_hwrt(dev)) {
      return hk_as_size_g15(vk_get_as_geometry_type(state->build_info),
                            state->leaf_node_count, state->config.updateable);
   }

   return hk_as_size(vk_get_as_geometry_type(state->build_info),
                     state->leaf_node_count, state->config.updateable);
}

/* A counter a box, then its children's two boxes (refit.comp); G15's, a
 * counter a node, then its children's eight (refit_g15.comp)
 */
static VkDeviceSize
hk_get_update_scratch_size(
   VkDevice device, const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   uint64_t boxes = hk_box_count(state->leaf_node_count);

   if (hk_hwrt(dev))
      return HK_G15_REFIT_SCRATCH((uint64_t)MAX2(state->leaf_node_count, 1));

   return boxes * (sizeof(uint32_t) + 2 * sizeof(struct vk_aabb));
}

static bool
hk_is_update(const struct vk_acceleration_structure_build_state *state)
{
   return state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE;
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
 * finds them (VK_BUILD_FLAG_HAS_QUADS), for either builder. It pairs by
 * equal positions, which an update need not keep, so an updatable structure
 * (refit_g15.comp keeps its quads) pairs none.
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

   if (hk_hwrt(dev) && !state->config.updateable &&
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
 * leaves. A build past HK_G15_GROUP_BOUND takes a dispatch and a barrier a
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

/* [tr] rt-utable: HK_TR_LEAFOFF=MASK, the geometries (0-3) whose quad leaves
 * get bits 15:8 = 1 (encode_g15.comp, write_leaf)
 */
static uint32_t
hk_tr_leafoff(void)
{
   static int mask = -1;
   if (mask < 0) {
      const char *v = os_get_option("HK_TR_LEAFOFF");
      mask = v ? strtoul(v, NULL, 0) & 0xf : 0;
      if (mask)
         fprintf(stderr, "hk-utable: leaf offset 1 on geometries %#x\n", mask);
   }
   return mask;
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
      .build_flags = state->config.build_flags |
                     (hk_tr_leafoff() << HK_G15_TR_LEAFOFF_SHIFT),
      .heap = hk_ray_heap_va(dev),
      .slot = hk_acceleration_structure_from_handle(
                 state->build_info->dstAccelerationStructure)
                 ->slot,
      .updatable = state->config.updateable,
   };
}

/* Whether a build is encoded whole by one workgroup (HK_G15_GROUP_BOUND) */
static bool
hk_g15_one_group(const struct vk_acceleration_structure_build_state *state)
{
   return state->leaf_node_count <= HK_G15_GROUP_BOUND;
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
                  sizeof(struct hk_g15_encode_state), 0, AGX_BARRIER_ALL);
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

/* G15's preparation: each update's counters cleared in one dispatch
 * (refit.comp's HK_REFIT_INIT over the scratch alone), and an update to
 * another structure a copy of the source (copy_g15.comp, as Metal's
 * encodeRefit copies first), which the refit then updates in place.
 * hk_encode's barrier orders them before the refit.
 */
static void
hk_init_update_scratch_g15(
   VkCommandBuffer commandBuffer,
   const struct vk_acceleration_structure_build_state *states,
   uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   uint32_t n = 0;
   for (uint32_t i = 0; i < build_count; i++)
      n += hk_is_update(&states[i]);

   VkResult result = hk_get_pipeline(dev, "hk-bvh-refit-init", refit_init_spv,
                                     sizeof(refit_init_spv),
                                     sizeof(struct hk_refit_args), &pipeline,
                                     &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct hk_refit_init *inits = malloc(n * sizeof(*inits));
   if (!inits) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint32_t k = 0, groups = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (!hk_is_update(state))
         continue;

      uint32_t nodes = HK_G15_REFIT_NODES(MAX2(state->leaf_node_count, 1));
      inits[k++] = (struct hk_refit_init){
         .scratch = state->build_info->scratchData.deviceAddress,
         .counters = nodes,
         .first_group = groups,
         .words = nodes,
      };
      groups += DIV_ROUND_UP(nodes, HK_REFIT_WORKGROUP);
   }

   const struct hk_refit_args push = {
      .geometries = hk_pool_upload(cmd, inits, n * sizeof(*inits), 16),
      .count = n,
   };
   free(inits);

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   disp->CmdDispatch(commandBuffer, groups, 1, 1);

   bool copy_bound = false;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (!hk_is_update(state))
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, src,
                     state->build_info->srcAccelerationStructure);
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     state->build_info->dstAccelerationStructure);
      if (src == dst)
         continue;

      if (!copy_bound) {
         result = hk_get_pipeline(dev, "hk-bvh-copy-g15", copy_g15_spv,
                                  sizeof(copy_g15_spv),
                                  sizeof(struct hk_copy_g15_args), &pipeline,
                                  &layout);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipeline);
         copy_bound = true;
      }

      const struct hk_copy_g15_args copy = {
         .src = vk_acceleration_structure_get_va(src),
         .dst = vk_acceleration_structure_get_va(dst),
         .heap = hk_ray_heap_va(dev),
         .slot = container_of(dst, struct hk_acceleration_structure, vk)->slot,
      };
      uint64_t room = dst->size > HK_G15_PAD ? dst->size - HK_G15_PAD : 0;

      disp->CmdPushConstants(commandBuffer, layout,
                             VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(copy),
                             &copy);
      hk_cmd_dispatch_unaligned(commandBuffer, MAX2(room / 16, 1), 1, 1);
   }
}

/* Each update's counters cleared, and an update to another structure given
 * what the refit does not write, in one dispatch (refit.comp's
 * HK_REFIT_INIT): the header (but its bounds) and the parent links, or the
 * whole of an empty structure. hk_encode's barrier orders it before the
 * refit.
 */
static void
hk_init_update_scratch(VkCommandBuffer commandBuffer,
                       const struct vk_acceleration_structure_build_state *states,
                       uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   if (hk_hwrt(dev)) {
      hk_init_update_scratch_g15(commandBuffer, states, build_count);
      return;
   }

   uint32_t n = 0;
   for (uint32_t i = 0; i < build_count; i++)
      n += hk_is_update(&states[i]);

   VkResult result = hk_get_pipeline(dev, "hk-bvh-refit-init", refit_init_spv,
                                     sizeof(refit_init_spv),
                                     sizeof(struct hk_refit_args), &pipeline,
                                     &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct hk_refit_init *inits = malloc(n * sizeof(*inits));
   if (!inits) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint32_t k = 0, groups = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (!hk_is_update(state))
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, src,
                     state->build_info->srcAccelerationStructure);
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR type = vk_get_as_geometry_type(state->build_info);
      uint32_t leaves = state->leaf_node_count;
      uint32_t boxes = hk_box_count(leaves);

      struct hk_refit_init init = {
         .src = vk_acceleration_structure_get_va(src),
         .dst = vk_acceleration_structure_get_va(dst),
         .scratch = state->build_info->scratchData.deviceAddress,
         .counters = boxes,
         .parents = HK_BVH_PARENTS(sizeof(struct hk_bvh_header) +
                                      boxes * sizeof(struct hk_bvh_box_node),
                                   leaves, hk_leaf_node_size(type)),
         .first_group = groups,
      };

      /* To another structure: the header and the parent links, or an empty
       * one's header and root, which no refit writes
       */
      if (src != dst) {
         if (leaves) {
            init.head_words = sizeof(struct hk_bvh_header) / 4;
            init.parent_words = leaves + boxes;
         } else {
            init.head_words = (sizeof(struct hk_bvh_header) +
                               sizeof(struct hk_bvh_box_node)) / 4;
         }
      }

      init.words =
         MAX2(init.counters, init.head_words + init.parent_words);
      groups += DIV_ROUND_UP(init.words, HK_REFIT_WORKGROUP);
      inits[k++] = init;
   }

   const struct hk_refit_args push = {
      .geometries = hk_pool_upload(cmd, inits, n * sizeof(*inits), 16),
      .count = n,
   };
   free(inits);

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   disp->CmdDispatch(commandBuffer, groups, 1, 1);
}

/* A batch's updates, all their geometries in one dispatch of refit.comp:
 * each geometry's leaves a run of workgroups
 */
static void
hk_refit(VkCommandBuffer commandBuffer,
         struct vk_acceleration_structure_build_state *states,
         uint32_t build_count, bool barrier)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   uint32_t n = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      if (!hk_is_update(&states[i]))
         continue;
      for (uint32_t j = 0; j < states[i].build_info->geometryCount; j++)
         n += states[i].build_range_infos[j].primitiveCount != 0;
   }

   if (n == 0)
      return;

   /* after hk_init_update_scratch's clears and copies */
   if (barrier)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   VkResult result = hk_get_pipeline(dev, "hk-bvh-refit", refit_spv,
                                     sizeof(refit_spv),
                                     sizeof(struct hk_refit_args), &pipeline,
                                     &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct hk_refit_geometry *geoms = malloc(n * sizeof(*geoms));
   if (!geoms) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint32_t k = 0, groups = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (!hk_is_update(state))
         continue;

      const VkAccelerationStructureBuildGeometryInfoKHR *info =
         state->build_info;
      VK_FROM_HANDLE(vk_acceleration_structure, src,
                     info->srcAccelerationStructure);
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     info->dstAccelerationStructure);

      uint32_t first_id = 0;
      for (uint32_t j = 0; j < info->geometryCount; j++) {
         const VkAccelerationStructureGeometryKHR *geom =
            info->pGeometries ? &info->pGeometries[j] : info->ppGeometries[j];
         const VkAccelerationStructureBuildRangeInfoKHR *range =
            &state->build_range_infos[j];

         if (range->primitiveCount) {
            geoms[k++] = (struct hk_refit_geometry){
               .geom = vk_fill_geometry_data(info->type, first_id, j, geom,
                                             range),
               .src = vk_acceleration_structure_get_va(src),
               .dst = vk_acceleration_structure_get_va(dst),
               .scratch = info->scratchData.deviceAddress,
               .leaf_node_count = state->leaf_node_count,
               .first_group = groups,
               .primitive_count = range->primitiveCount,
            };
            groups += DIV_ROUND_UP(range->primitiveCount, HK_REFIT_WORKGROUP);
         }

         first_id += range->primitiveCount;
      }
   }
   assert(k == n);

   const struct hk_refit_args push = {
      .geometries = hk_pool_upload(cmd, geoms, n * sizeof(*geoms), 16),
      .count = n,
   };
   free(geoms);

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   disp->CmdDispatch(commandBuffer, groups, 1, 1);
}

/* G15's: a batch's updates in one dispatch of refit_g15.comp, each update's
 * node table a run of workgroups, its geometries' data by geometry index
 */
static void
hk_refit_g15(VkCommandBuffer commandBuffer,
             struct vk_acceleration_structure_build_state *states,
             uint32_t build_count, bool barrier)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkPipeline pipeline;
   VkPipelineLayout layout;

   uint32_t n = 0;
   for (uint32_t i = 0; i < build_count; i++)
      n += hk_is_update(&states[i]) && states[i].leaf_node_count != 0;

   if (n == 0)
      return;

   /* after hk_init_update_scratch's clears and copies */
   if (barrier)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   VkResult result = hk_get_pipeline(dev, "hk-bvh-refit-g15", refit_g15_spv,
                                     sizeof(refit_g15_spv),
                                     sizeof(struct hk_refit_args), &pipeline,
                                     &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct hk_refit_g15 *updates = malloc(n * sizeof(*updates));
   if (!updates) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint32_t k = 0, groups = 0;
   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      if (!hk_is_update(state) || state->leaf_node_count == 0)
         continue;

      const VkAccelerationStructureBuildGeometryInfoKHR *info =
         state->build_info;
      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     info->dstAccelerationStructure);

      struct vk_bvh_geometry_data *geoms =
         malloc(info->geometryCount * sizeof(*geoms));
      if (!geoms) {
         free(updates);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      uint32_t first_id = 0;
      for (uint32_t j = 0; j < info->geometryCount; j++) {
         const VkAccelerationStructureGeometryKHR *geom =
            info->pGeometries ? &info->pGeometries[j] : info->ppGeometries[j];
         const VkAccelerationStructureBuildRangeInfoKHR *range =
            &state->build_range_infos[j];

         geoms[j] = vk_fill_geometry_data(info->type, first_id, j, geom, range);
         first_id += range->primitiveCount;
      }

      uint32_t nodes = HK_G15_REFIT_NODES(state->leaf_node_count);
      updates[k++] = (struct hk_refit_g15){
         .dst = vk_acceleration_structure_get_va(dst),
         .scratch = info->scratchData.deviceAddress,
         .geometries = hk_pool_upload(
            cmd, geoms, info->geometryCount * sizeof(*geoms), 16),
         .geometry_type = vk_get_as_geometry_type(info),
         .first_group = groups,
         .node_bound = nodes,
      };
      groups += DIV_ROUND_UP(nodes, HK_REFIT_WORKGROUP);
      free(geoms);
   }
   assert(k == n);

   const struct hk_refit_args push = {
      .geometries = hk_pool_upload(cmd, updates, n * sizeof(*updates), 16),
      .count = n,
   };
   free(updates);

   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                         pipeline);
   disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(push), &push);
   disp->CmdDispatch(commandBuffer, groups, 1, 1);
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

   uint32_t builds = 0;
   for (uint32_t i = 0; i < build_count; i++)
      builds += !hk_is_update(&states[i]);

   /* G15's builds, then its updates after the encoder's first barrier, or
    * the updates alone after the one their scratch's clears need
    */
   if (hk_hwrt(dev)) {
      if (builds == build_count) {
         hk_encode_g15(commandBuffer, states, build_count);
      } else if (builds == 0) {
         hk_refit_g15(commandBuffer, states, build_count,
                      !flushed_compute_after_init_update_scratch);
      } else {
         struct vk_acceleration_structure_build_state *b =
            malloc(builds * sizeof(*b));
         if (!b) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         uint32_t k = 0;
         for (uint32_t i = 0; i < build_count; i++) {
            if (!hk_is_update(&states[i]))
               b[k++] = states[i];
         }
         hk_encode_g15(commandBuffer, b, builds);
         free(b);
         hk_refit_g15(commandBuffer, states, build_count, false);
      }
      return;
   }

   /* The updates alone, after the barrier their scratch's clears need */
   if (builds == 0) {
      hk_refit(commandBuffer, states, build_count,
               !flushed_compute_after_init_update_scratch);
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
      if (hk_is_update(state))
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR type = vk_get_as_geometry_type(state->build_info);
      uint64_t scratch = state->build_info->scratchData.deviceAddress;
      bool updatable = state->config.updateable;

      const struct hk_encode_args push = {
         .intermediate_bvh = scratch + state->scratch.ir_offset,
         .output_bvh = vk_acceleration_structure_get_va(dst),
         .header = scratch + state->scratch.header_offset,
         .size = hk_as_size(type, state->leaf_node_count, updatable),
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = type,
         .updatable = updatable,
      };

      disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(push), &push);

      /* Invocation 0 writes the header, also of an empty structure */
      hk_cmd_dispatch_unaligned(commandBuffer, MAX2(state->leaf_node_count, 1),
                                1, 1);
   }

   /* The updates beside the builds, after the same barrier: no structure is
    * both one's and a build's
    */
   if (builds < build_count)
      hk_refit(commandBuffer, states, build_count, false);
}

static void
hk_write_buffer_cp(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                   void *data, uint32_t size)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   hk_cmd_copy(cmd, addr, hk_pool_upload(cmd, data, size, 4), size,
               AGX_BARRIER_ALL);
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

   hk_cmd_fill(cmd, addr, size, data, AGX_BARRIER_ALL);
}

static const struct vk_acceleration_structure_build_ops hk_build_ops = {
   .get_build_config = hk_get_build_config,
   .get_as_size = hk_get_as_size,
   .get_encode_scratch_size = hk_get_encode_scratch_size,
   .get_update_scratch_size = hk_get_update_scratch_size,
   .init_update_scratch = hk_init_update_scratch,
   .encode = hk_encode,
};

static const struct vk_acceleration_structure_build_args *
hk_get_build_args(const struct hk_device *dev)
{
   if (HK_PERF(dev, NOUPDATE))
      return &hk_build_args;

   return &hk_build_args_update;
}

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
 * spectpr backing crs coordinate registers (0 the driver programs'; [tr]
 * rt-utable's markers their own under HK_TR_UTABLE_CR) and no stack, stop:
 * 32 bytes
 */
static void
hk_ray_stub(uint8_t *out, uint64_t body, size_t size, unsigned crs)
{
   static const uint8_t speclm[8] = {0x77, 0x00, 0x2a, 0x41, 0, 0, 0, 0};
   static const uint8_t stop[4] = {0x0e, 0, 0, 0};
   struct util_dynarray spectpr;
   util_dynarray_init(&spectpr, NULL);
   agx3_emit_spectpr(&spectpr, crs, 0);
   assert(spectpr.size == 10);
   static const uint8_t size_class[4] = {2, 0, 1, 3};
   uint64_t lo = 0x2A0177 | ((body >> 6) << 23);
   uint16_t hi = (size_class[MIN2(size >> 7, 3)] << 1) | ((body >> 47) & 1);

   assert((body & 63) == 0 && body < BITFIELD64_BIT(48));
   memcpy(out, speclm, 8);
   memcpy(out + 8, &lo, 8);
   memcpy(out + 16, &hi, 2);
   memcpy(out + 18, spectpr.data, 10);
   memcpy(out + 28, stop, 4);
   util_dynarray_fini(&spectpr);
}

/* [tr] rt-utable (hk_nir_ray_tracing.h): the log, its count and records
 * zeroed, then the markers' texture: an RGBA32F row, texel i (100 + i,
 * 200 + i, 300 + i, 400 + i), its descriptor and a nearest sampler in
 * texel coordinates
 */
static VkResult
hk_tr_utable_log(struct hk_device *dev)
{
   struct agx_bo *bo =
      agx_bo_create(&dev->dev, HK_TR_LOG_SIZE, 0, 0, "rt-utable log");
   if (!bo)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   uint8_t *m = agx_bo_map(bo);
   uint64_t va = bo->va->addr;
   static const uint8_t swizzle[4] = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y,
                                      PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W};
   memset(m, 0, HK_TR_LOG_SIZE);
   agx_pack_buffer_texture_g15(m + HK_TR_LOG_TEX, PIPE_FORMAT_R32G32B32A32_FLOAT,
                               swizzle, va + HK_TR_LOG_TEXELS, 4, 0);
   agx_pack(m + HK_TR_LOG_SMP, SAMPLER, cfg) {
      cfg.minimum_lod = 0.0f;
      cfg.maximum_lod = INFINITY;
      cfg.magnify = AGX_FILTER_NEAREST;
      cfg.minify = AGX_FILTER_NEAREST;
      cfg.mip_filter = AGX_MIP_FILTER_NONE;
      cfg.wrap_s = AGX_WRAP_CLAMP_TO_EDGE;
      cfg.wrap_t = AGX_WRAP_CLAMP_TO_EDGE;
      cfg.wrap_r = AGX_WRAP_CLAMP_TO_EDGE;
      cfg.pixel_coordinates = true;
      cfg.compare_func = AGX_COMPARE_FUNC_ALWAYS;
   }
   float *t = (float *)(m + HK_TR_LOG_TEXELS);
   for (unsigned i = 0; i < 4; ++i) {
      for (unsigned c = 0; c < 4; ++c)
         t[4 * i + c] = 100.0f * (c + 1) + i;
   }

   dev->ray_unit.tr_log = bo;
   hk_tr_utable_set(0, va);
   return VK_SUCCESS;
}

/* [tr] rt-utable: the distinct markers a page (entries 0-127); the rest of
 * the page starts its stray one
 */
#define HK_TR_MARKERS 128

/* The driver table, in a 16 KiB page of its own, which is the window: its
 * entries start the driver programs through their stubs
 * (ray-tracing-programs.md). The push, the pop, the quad leaf's and, on the
 * candidate path, the box leaf's start ours (hk_ray_programs.c); every
 * other slot and the default the miss, which answers as the replays'
 * markers did (no hit, the walk goes on), so no leaf the unit meets starts
 * an unmapped program. The opaque path's flags cull boxes in the unit (u53
 * bit 4), so its box slots keep the miss.
 *
 * [tr] rt-utable (HK_TR_UTABLE=1): the window two pages, 4 GiB-aligned, the
 * driver table in the first, the user table in the second; the driver
 * programs also at variant 0's entries (2, 512, 576, 577), for D = 0; every
 * other entry of both pages a marker, its own for entries 0-127 of a page,
 * the page's stray one past them; the default the miss.
 */
VkResult
hk_ray_unit_init(struct hk_device *dev)
{
   if (!hk_hwrt(dev) ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_RAY_QUERY))
      return VK_SUCCESS;

   const struct hk_tr_utable *tr = hk_tr_utable();
   if (tr->on) {
      VkResult result = hk_tr_utable_log(dev);
      if (result != VK_SUCCESS)
         return result;
   }

   /* HK_HWRT_PROGRAMS, a test of the walk: the compiled programs installed,
    * of m (the miss, in every slot and the default), p (the push and the
    * pop), q (the quad leaf's) and b (the box leaf's, the candidate path's);
    * "pqb" when unset, "none" the hand-made miss alone
    */
   struct hk_ray_slot {
      enum hk_ray_program p;
      char c;
      unsigned slot;
      uint64_t w1;
   };
   static const struct hk_ray_slot ours1[] = {
      {HK_RAY_PROGRAM_MISS, 'm', 0, 0},
      {HK_RAY_PROGRAM_PUSH, 'p', HK_RAY_PUSH, HK_RAY_W1_PUSH},
      {HK_RAY_PROGRAM_POP, 'p', HK_RAY_POP, HK_RAY_W1_POP},
      {HK_RAY_PROGRAM_QUAD, 'q', HK_RAY_QUAD, HK_RAY_W1_SLOT},
      {HK_RAY_PROGRAM_BOX, 'b', HK_RAY_BOX, HK_RAY_W1_SLOT},
      /* [tr] rt-utable: variant 0's */
      {HK_RAY_PROGRAM_PUSH, 'p', HK_RAY_PUSH - 8, HK_RAY_W1_PUSH},
      {HK_RAY_PROGRAM_POP, 'p', HK_RAY_POP - 8, HK_RAY_W1_POP},
      {HK_RAY_PROGRAM_QUAD, 'q', HK_RAY_QUAD - 8, HK_RAY_W1_SLOT},
      {HK_RAY_PROGRAM_BOX, 'b', HK_RAY_BOX - 8, HK_RAY_W1_SLOT},
   };
   const struct hk_ray_slot *ours = ours1;
   const unsigned n_ours = tr->on ? ARRAY_SIZE(ours1) : 5;
   const char *want = os_get_option("HK_HWRT_PROGRAMS");
   struct agx_shader_part bins[ARRAY_SIZE(ours1)] = {0};
   bool on[ARRAY_SIZE(ours1)];

   /* each program a 64-byte stub, then its body: the hand-made miss's first */
   size_t size = 64 + ALIGN_POT(sizeof(hk_ray_miss), 64);
   for (unsigned i = 0; i < n_ours; ++i) {
      on[i] = strchr(want ? want : "pqb", ours[i].c) != NULL &&
              (ours[i].p != HK_RAY_PROGRAM_BOX || hk_hwrt_cand());
      if (on[i]) {
         hk_ray_program_compile(dev, ours[i].p, ours[i].slot, &bins[i]);
         size += 64 + ALIGN_POT(bins[i].info.binary_size, 64);
      }
   }

   /* [tr] rt-utable: the markers, entry e of page g at 128 g + e, the
    * pages' stray ones at 256 and 257; NULL where a page's entry is a
    * driver program's (or, with HK_TR_UTABLE_HDR, the user table's header)
    */
   struct agx_shader_part *marks = NULL;
   unsigned n_marks = 0;
   int64_t t0 = os_time_get_nano();
   if (tr->on) {
      marks = calloc(2 * HK_TR_MARKERS + 2, sizeof(*marks));
      for (unsigned m = 0; m < 2 * HK_TR_MARKERS + 2; ++m) {
         unsigned g = m < 2 * HK_TR_MARKERS ? m / HK_TR_MARKERS : m - 2 * HK_TR_MARKERS;
         unsigned e = m < 2 * HK_TR_MARKERS ? m % HK_TR_MARKERS : 0xffff;
         bool taken = false;
         for (unsigned i = 1; i < n_ours; ++i) {
            taken |= g == 0 && on[i] &&
                     (e == ours[i].slot ||
                      (ours[i].p == HK_RAY_PROGRAM_BOX && e == ours[i].slot + 1));
         }
         if (taken || (g == 1 && tr->hdr && e < 8))
            continue;
         hk_ray_marker_compile(dev, HK_TR_TAG('M', g, e), tr->tex, &marks[m]);
         size += 64 + ALIGN_POT(marks[m].info.binary_size, 64);
         n_marks++;
      }
   }

   dev->ray_unit.programs =
      agx_bo_create(&dev->dev, ALIGN_POT(size, 0x4000), 0,
                    AGX_BO_EXEC | AGX_BO_LOW_VA, "Ray unit driver programs");
   if (!dev->ray_unit.programs) {
      for (unsigned i = 0; i < n_ours; ++i)
         free(bins[i].binary);
      for (unsigned m = 0; marks && m < 2 * HK_TR_MARKERS + 2; ++m)
         free(marks[m].binary);
      free(marks);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   uint8_t *code = agx_bo_map(dev->ray_unit.programs);
   uint64_t code_va = dev->ray_unit.programs->va->addr;
   uint64_t at[ARRAY_SIZE(ours1)];
   memset(code, 0, ALIGN_POT(size, 0x4000));
   memcpy(code + 64, hk_ray_miss, sizeof(hk_ray_miss));
   hk_ray_stub(code, code_va + 64, sizeof(hk_ray_miss), 0);

   size_t off = 64 + ALIGN_POT(sizeof(hk_ray_miss), 64);
   for (unsigned i = 0; i < n_ours; ++i) {
      if (!on[i])
         continue;
      unsigned len = bins[i].info.binary_size;
      memcpy(code + off + 64, bins[i].binary, len);
      hk_ray_stub(code + off, code_va + off + 64, len, 0);
      at[i] = code_va + off;
      off += 64 + ALIGN_POT(len, 64);
      free(bins[i].binary);
   }
   uint64_t miss_va = on[0] ? at[0] : code_va;

   uint64_t *mark_va = NULL;
   unsigned mark_max = 0, mark_cr = 0;
   if (tr->on) {
      mark_va = calloc(2 * HK_TR_MARKERS + 2, sizeof(uint64_t));
      for (unsigned m = 0; m < 2 * HK_TR_MARKERS + 2; ++m) {
         if (!marks[m].binary)
            continue;
         unsigned len = marks[m].info.binary_size;
         memcpy(code + off + 64, marks[m].binary, len);
         unsigned crs = tr->cr ? marks[m].info.cr_count : 0;
         hk_ray_stub(code + off, code_va + off + 64, len, crs);
         mark_cr = MAX2(mark_cr, crs);
         mark_va[m] = code_va + off;
         off += 64 + ALIGN_POT(len, 64);
         mark_max = MAX2(mark_max, len);
         free(marks[m].binary);
      }
      free(marks);
   }

   /* [tr] rt-utable: two pages at a 4 GiB boundary, past agx_bo_create's
    * 32-bit alignment
    */
   const unsigned pages = tr->on ? 2 : 1;
   if (tr->on) {
      dev->ray_unit.table =
         dev->dev.ops.bo_alloc(&dev->dev, 0x8000, 1ull << 32, 0);
      if (dev->ray_unit.table) {
         p_atomic_set(&dev->ray_unit.table->refcnt, 1);
         dev->ray_unit.table->label = "rt-utable window";
      }
   } else {
      dev->ray_unit.table =
         agx_bo_create(&dev->dev, 0x4000, 0x4000, 0, "Ray unit driver table");
   }
   if (!dev->ray_unit.table) {
      agx_bo_unreference(&dev->dev, dev->ray_unit.programs);
      dev->ray_unit.programs = NULL;
      free(mark_va);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   uint64_t *table = agx_bo_map(dev->ray_unit.table);
   memset(table, 0, 0x4000 * pages);
   for (unsigned i = 0; i < HK_RAY_TABLE_SIZE / 16; ++i) {
      table[2 * i + 0] = miss_va;
      table[2 * i + 1] = HK_RAY_W1_SLOT;
   }

   /* [tr] rt-utable: every entry of the two pages a marker, the driver
    * programs' then written over the first page's
    */
   if (tr->on) {
      for (unsigned g = 0; g < 2; ++g) {
         for (unsigned e = 0; e < 0x4000 / 16; ++e) {
            unsigned m = e < HK_TR_MARKERS ? g * HK_TR_MARKERS + e
                                           : 2 * HK_TR_MARKERS + g;
            uint64_t *w = table + 2 * (g * 0x4000 / 16 + e);
            w[0] = mark_va[m] ? mark_va[m] : miss_va;
            w[1] = HK_RAY_W1_SLOT;
         }
      }
      /* Metal's header (UserIntersectionFunctionTableGen1): +0x70 the
       * functions' buffer block (none), +0x78 the slot count
       */
      if (tr->hdr) {
         uint64_t *h = table + 0x4000 / 8;
         memset(h, 0, 0x80);
         h[0x78 / 8] = 4;
      }
   }

   /* the push and the pop (instance leaves, variant 1) with Apple's words */
   for (unsigned i = 1; i < n_ours; ++i) {
      if (on[i]) {
         table[2 * ours[i].slot + 0] = at[i];
         table[2 * ours[i].slot + 1] = ours[i].w1;
      }
      /* the box program also in the second box record's slot (leaf 1) */
      if (on[i] && ours[i].p == HK_RAY_PROGRAM_BOX)
         table[2 * (ours[i].slot + 1) + 0] = at[i];
   }
   if (!on[1]) {
      table[2 * HK_RAY_PUSH + 1] = HK_RAY_W1_PUSH;
      table[2 * HK_RAY_POP + 1] = HK_RAY_W1_POP;
   }

   uint64_t miss[2] = {miss_va, HK_RAY_W1_DEFAULT};
   dev->ray_unit.state = hk_ray_unit_state(dev->ray_unit.table->va->addr, miss);
   /* Metal's 1550 with its 92-byte record; ours holds the candidates too */
   assert(dev->ray_unit.state.scs_pages == 2126);

   if (tr->on) {
      uint64_t win = dev->ray_unit.table->va->addr;
      dev->ray_unit.state.window_last_page = pages - 1;
      hk_tr_utable_set((uint32_t)(win + 0x4000), tr->log);
      fprintf(stderr,
              "hk-utable: window %#" PRIx64 " (low word %#x) last page %u; user "
              "table %#" PRIx64 " C %#x; D %u u53 %s%#x ID4 %u HDR %u TEX %u "
              "CR %u; markers %u (largest %u B, %.0f ms), programs %zu B; "
              "markers' stubs back %u crs; driver "
              "P %u %u O %u %u Q %u %u; log %#" PRIx64 "\n",
              win, (uint32_t)win, pages - 1, win + 0x4000, tr->c_val, tr->d,
              tr->u53 < 0 ? "driver's " : "", tr->u53 < 0 ? 0x21 : tr->u53,
              tr->idata, tr->hdr, tr->tex, tr->cr, n_marks, mark_max,
              (os_time_get_nano() - t0) / 1e6, size, mark_cr, HK_RAY_PUSH,
              HK_RAY_PUSH - 8, HK_RAY_POP, HK_RAY_POP - 8, HK_RAY_QUAD,
              HK_RAY_QUAD - 8, tr->log);
   }
   free(mark_va);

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
   simple_mtx_init(&dev->ray_unit.lock, mtx_plain);
   util_idalloc_init(&dev->ray_unit.slots, 1024);
   util_idalloc_reserve(&dev->ray_unit.slots, 0);
   return VK_SUCCESS;
}

/* [tr] rt-utable: the log (hk_ray_programs.c, rp_tr_log): the starts by
 * kind and entry, by ray, then a line a record
 */
static void
hk_tr_utable_print(struct hk_device *dev)
{
   static const char kinds[HK_TR_KINDS] = {'M', 'Q', 'P', 'O'};
   const uint8_t *m = agx_bo_map(dev->ray_unit.tr_log);
   const uint32_t *hist = (const uint32_t *)(m + HK_TR_LOG_HIST);
   const uint32_t *cnt = (const uint32_t *)(m + HK_TR_LOG_CNT);
   const uint32_t *recs = (const uint32_t *)(m + HK_TR_LOG_REC);
   unsigned starts = 0, rays = 0, nrec = 0;

   for (unsigned i = 0; i < HK_TR_KINDS * 2 * 1025; ++i)
      starts += hist[i];
   for (unsigned r = 0; r < HK_TR_RAYS; ++r) {
      unsigned n = 0;
      for (unsigned k = 0; k < HK_TR_KINDS; ++k)
         n += cnt[r * HK_TR_KINDS + k];
      rays += n != 0;
   }
   for (unsigned i = 0; i < HK_TR_RAYS * HK_TR_KINDS * HK_TR_LANES; ++i)
      nrec += recs[16 * i] != 0;
   fprintf(stderr, "hk-utable: log %u starts, %u rays, %u records\n", starts,
           rays, nrec);
   if (hk_tr_utable()->tex) {
      const uint32_t *ks = (const uint32_t *)(m + HK_TR_LOG_KSAMPLE);
      fprintf(stderr, "hk-utable: kernel sample %#x %#x\n", ks[0], ks[1]);
   }

   for (unsigned i = 0; i < HK_TR_KINDS * 2 * 1025; ++i) {
      if (!hist[i])
         continue;
      unsigned k = i / (2 * 1025), g = (i / 1025) % 2, e = i % 1025;
      char entry[16];
      if (e == 1024)
         snprintf(entry, sizeof(entry), "stray");
      else
         snprintf(entry, sizeof(entry), "%u", e);
      fprintf(stderr, "hk-utable: starts %c%u:%s %u\n", kinds[k], g, entry,
              hist[i]);
   }

   for (unsigned r = 0; r < HK_TR_RAYS; ++r) {
      const uint32_t *c = cnt + r * HK_TR_KINDS;
      if (c[0] | c[1] | c[2] | c[3])
         fprintf(stderr, "hk-utable: ray %u starts M %u Q %u P %u O %u\n", r,
                 c[0], c[1], c[2], c[3]);
   }

   for (unsigned i = 0; i < HK_TR_RAYS * HK_TR_KINDS * HK_TR_LANES; ++i) {
      const uint32_t *w = recs + 16 * i;
      if (!w[0])
         continue;
      char entry[16];
      if ((w[0] & 0xffff) == 0xffff)
         snprintf(entry, sizeof(entry), "stray");
      else
         snprintf(entry, sizeof(entry), "%u", w[0] & 0xffff);
      fprintf(stderr,
              "hk-utable: rec %u %c%u:%s sr105 %#x w80 %#x leaf %#06x:%08x "
              "w0 %#x geom %#x lane %u/%u/%u tok %#x c4 %#x hdr %#x inst %#x "
              "%#x e %#x %#x c0 %#x ray %u\n",
              i, (char)(w[0] >> 24), (w[0] >> 16) & 0xff, entry, w[1], w[2],
              w[5] & 0xffff, w[4], w[3], w[11], w[6] & 0xff, (w[6] >> 8) & 0xff,
              w[6] >> 16, w[7], w[5], w[8], w[9], w[10], w[12], w[13], w[14],
              i / (HK_TR_KINDS * HK_TR_LANES));
   }
}

void
hk_ray_unit_finish(struct hk_device *dev)
{
   if (dev->ray_unit.heap) {
      /* an acceleration structure the application left behind */
      assert(dev->ray_unit.live == 0);
      util_idalloc_fini(&dev->ray_unit.slots);
      simple_mtx_destroy(&dev->ray_unit.lock);
      agx_bo_unreference(&dev->dev, dev->ray_unit.heap);
   }

   if (dev->ray_unit.tr_log) {
      hk_tr_utable_print(dev);
      agx_bo_unreference(&dev->dev, dev->ray_unit.tr_log);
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
   VK_FROM_HANDLE(hk_device, dev, device);

   vk_get_as_build_sizes(device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, hk_get_build_args(dev));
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
                                        hk_get_build_args(dev));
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
