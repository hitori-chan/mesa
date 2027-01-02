/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"

#include "agx_bg_eot.h"
#include "agx_helpers.h"
#include "agx_scratch.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_table.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_marks.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#include "asahi/compiler/agx_debug.h"
#include "asahi/genxml/agx_pack.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "vulkan/vulkan_core.h"
#include "vulkan/wsi/wsi_common.h"
#include "layout.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_debug_utils.h"
#include "vk_device.h"
#include "vk_pipeline_cache.h"
#include "vk_shader.h"

#include <fcntl.h>
#include <xf86drm.h>

/* clang-format off */
static const struct debug_named_value hk_perf_options[] = {
   {"notess",    HK_PERF_NOTESS,   "Skip draws with tessellation"},
   {"noborder",  HK_PERF_NOBORDER, "Disable custom border colour emulation"},
   {"nobarrier", HK_PERF_NOBARRIER,"Ignore pipeline barriers"},
   {"batch",     HK_PERF_BATCH,    "Batch submissions"},
   {"norobust",  HK_PERF_NOROBUST, "Disable robustness"},
   {"nobatch",   HK_PERF_NOBATCH,  "One command per submission"},
   {"noeotresolve", HK_PERF_NOEOTRESOLVE, "Resolve in a pass of its own"},
   {"noslc",     HK_PERF_NOSLC,    "G15: no SLC ranges for a render pass's attachments"},
   {"hostbarrier", HK_PERF_HOSTBARRIER, "G15: barriers across kinds wait for the firmware's post-process"},
   {"allext",    HK_PERF_ALLEXT,   "virtio: every swapchain image on every submit"},
   {"nooverlap", HK_PERF_NOOVERLAP, "G15: no render's vertex stage under the previous render's fragment stage"},
   {"zsstore",   HK_PERF_ZSSTORE,  "Load and store depth and stencil as the pass begins, written or not"},
   {"imgchain",  HK_PERF_IMGCHAIN, "G15: an image barrier chained to memory writes holds the next vertex stage"},
   {"swtess",    HK_PERF_SWTESS,   "G15: tessellate in compute shaders, not the hardware tessellator"},
   {"hwtess32",  HK_PERF_HWTESS32, "G15: the hardware tessellator with FP32 factors"},
   {"serialcompile", HK_PERF_SERIALCOMPILE, "Compile a pipeline's stages one after another on the calling thread"},
   {"nobackendcache", HK_PERF_NOBACKENDCACHE, "Compile every stage, not a result kept for the same input"},
   {"nolowercache", HK_PERF_NOLOWERCACHE, "Lower every stage, not a result kept for the same input"},
   {"synccompile", HK_PERF_SYNCCOMPILE, "Compile a pipeline's stages before its creation returns"},
   {"swmesh",    HK_PERF_SWMESH,   "G15: run every mesh draw as compute, none in the mesh hardware"},
   {"cdmserial", HK_PERF_CDMSERIAL, "G15: a barrier after every compute launch, as Metal's serial encoder"},
   {"noupdate",  HK_PERF_NOUPDATE, "Build an acceleration structure's update whole, not refit"},
   {"tri1",      HK_PERF_TRI1,     "G15: a ray's leaves tested one after another on one lane, not a lane each"},
   {"nochain",   HK_PERF_NOCHAIN,  "G15: a suspended render pass and the one resuming it run as two renders"},
   {"noahunit",  HK_PERF_NOAHUNIT, "G15: a non-opaque triangle's any-hit runs in the issuing kernel after a hand-back, not in the ray unit's program"},
   {"instcull",  HK_PERF_INSTCULL, "G15: a ray tested against an instance's box before it enters the instance"},
   {"varclamp",  HK_PERF_VARCLAMP, "a descriptor index of a variable-count binding is clamped to the layout's count, an upper bound of the set's, as other bindings' are"},
   {"norpmerge", HK_PERF_NORPMERGE, "G15: a render pass and the next one on its attachments run as two renders, not one"},
   {"rpmstats",  HK_PERF_RPMSTATS, "G15: the render passes joined and refused on stderr (hk-exp: rpmerge:)"},
   {"noclearfast", HK_PERF_NOCLEARFAST, "G15: a render pass with no draw whose stored clears are all on compressed levels runs as a render, not as Metal's fast clear (its tiles set solid by compute)"},
   {"clearfill", HK_PERF_CLEARFILL, "G15: such a pass's clears on uncompressed levels are filled by compute too"},
   {"cfstats",   HK_PERF_CFSTATS,  "G15: the passes cleared by compute and kept on stderr (hk-exp: clearfast:)"},
   {"ahuloop",   HK_PERF_AHULOOP,  "G15: a ray's non-opaque leaves tested and their any-hits run one after another on its first lane in the user slot's program, not a lane each, and a payload word written back as read stays a store"},
   {"ahustats",  HK_PERF_AHUSTATS, "G15: each user slot's program on stderr as it is built (hk-exp: ahu:)"},
   {"norpmerge2", HK_PERF_NORPMERGE2, "G15: a barrier between two passes on the same attachments splits them into two renders whenever it concerns the attachments (rp-merge's rule only)"},
   {"norpsubset", HK_PERF_NORPSUBSET, "G15: a render pass on some of the attachments of the one before it runs as a render of its own (rpmerge joins those on the same attachments alone)"},
   {"headwait",  HK_PERF_HEADWAIT, "G15: a command buffer's first render waits for the renders before it, whatever the command buffers before left"},
   {"nomfcomp",  HK_PERF_NOMFCOMP, "G15: leave B10G11R11 images uncompressed (Metal compresses a Direct3D render target of that format)"},
   {"noxrpmerge", HK_PERF_NOXRPMERGE, "G15: rpmerge neither continues a suspended pass that a pass resumed with no draws ended (vkd3d-proton ends each so) nor joins a command buffer's last pass to a later one's first"},
   {"cdmwb",     HK_PERF_CDMWB,    "G15: every compute barrier writes the GPU's caches back to memory, not a job's last alone"},
   {"cdmstats",  HK_PERF_CDMSTATS, "G15: when a device's compute barriers start writing the caches back, and its first submission without, on stderr (hk-exp: cdm:)"},
   {"keepvary",  HK_PERF_KEEPVARY, "A pipeline with no fragment shader keeps its last vertex stage's varyings, which nothing reads"},
   {"notrisub",  HK_PERF_NOTRISUB, "G15: no triangle merging, which Metal does, for fragment shaders with subgroup operations (reductions, scans, ballots, votes, broadcasts, shuffles; never for quad operations)"},
   {"nodescheap", HK_PERF_NODESCHEAP, "G15: no VK_EXT_descriptor_heap: vkd3d-proton, which takes it where it is, keeps to descriptor sets"},
   {"noregroup", HK_PERF_NOREGROUP, "G15: a dispatch keeps the application's workgroup size where its shader cannot tell it"},
   {"depwait",   HK_PERF_DEPWAIT,  "G15: a memory barrier between renders holds the next vertex stage whether or not a shader stored before it"},
   {"nogathercap", HK_PERF_NOGATHERCAP, "G15: no cap on the threads a core keeps of a compute shader that gathers in a loop"},
   {"nostcomp",  HK_PERF_NOSTCOMP, "G15: a colour target that shaders write stays uncompressed whatever hk_compress_storage_targets says"},
   {"stcompall", HK_PERF_STCOMPALL, "G15: such a target compresses in every application, whatever its size, from its first render"},
   {"clearwait", HK_PERF_CLEARWAIT, "G15: a render's vertex stage waits for the driver's own fast clears before it, as its fragment stage does"},
   {"nosemdep",  HK_PERF_NOSEMDEP, "G15: a semaphore of the queue's own work holds no vertex stage"},
   {"blendmain", HK_PERF_BLENDMAIN, "G15: a fragment shader that blends is compiled with its pipeline's blending in it too, for the draws with that colour state, as Metal's; the epilog's for the others (hk_blend_in_main, on for DXVK)"},
   {"noblendmain", HK_PERF_NOBLENDMAIN, "G15: it is not, whatever hk_blend_in_main says"},
   {"noprebatch", HK_PERF_NOPREBATCH, "G15: each draw with a tessellation control or geometry shader launches it and its vertex shader behind barriers of its own"},
   {"noprepack", HK_PERF_NOPREPACK, "G15: the compute ahead of a tessellated or geometry shader draw runs a workgroup a patch or 64 vertices, a workgroup of its own for each instance"},
   {"notessmerge", HK_PERF_NOTESSMERGE, "G15: a tessellated draw's vertex and control shaders run as two launches, and no program holds both"},
   {"nofillwide", HK_PERF_NOFILLWIDE, "G15: a fill writes 16 bytes a thread, not 64 (libagx_fill_uint4x4)"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

AGX_G15_SWITCHES(hk_perftest_env, "HK_PERFTEST", hk_perf_options, 0)

uint64_t
hk_perftest_env(void)
{
   return debug_get_option_hk_perftest_env();
}

uint64_t
hk_parse_perftest(const struct hk_physical_device *pdev)
{
   const struct hk_instance *instance =
      hk_physical_device_instance((struct hk_physical_device *)pdev);
   uint64_t perftest = hk_perftest_env();

   if (instance->drirc.misc.disable_border_emulation)
      perftest |= HK_PERF_NOBORDER;

   if (instance->drirc.misc.blend_in_main)
      perftest |= HK_PERF_BLENDMAIN;

   if (pdev->dev.params.gpu_generation < 15 ||
       (perftest & HK_PERF_NOBLENDMAIN))
      perftest &= ~HK_PERF_BLENDMAIN;

   /* G15 tessellates triangle and quad domains in hardware, as Metal; G13's
    * tessellator is not ours */
   if (pdev->dev.params.gpu_generation >= 15 && !(perftest & HK_PERF_SWTESS))
      perftest |= HK_PERF_HWTESS;
   else
      perftest &= ~(HK_PERF_HWTESS | HK_PERF_HWTESS32);

   /* G15 runs a mesh shader without a task shader in its mesh hardware, as
    * Metal (hk_nir_lower_mesh_hw.c) */
   if (pdev->dev.params.gpu_generation >= 15 && !(perftest & HK_PERF_SWMESH))
      perftest |= HK_PERF_HWMESH;
   else
      perftest &= ~HK_PERF_HWMESH;

   return perftest;
}

/*
 * We preupload some constants so we can cheaply reference later without extra
 * allocation and copying.
 *
 * TODO: This is small, don't waste a whole BO.
 */
static VkResult
hk_upload_rodata(struct hk_device *dev)
{
   dev->rodata.bo =
      agx_bo_create(&dev->dev, AGX_SAMPLER_LENGTH, 0, 0, "Read only data");

   if (!dev->rodata.bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   uint8_t *map = agx_bo_map(dev->rodata.bo);
   uint32_t offs = 0;

   offs = align(offs, 8);
   agx_pack(&dev->dev.txf_sampler, USC_SAMPLER, cfg) {
      cfg.start = 0;
      cfg.count = 1;
      cfg.buffer = dev->rodata.bo->va->addr + offs;
   }

   agx_pack_txf_sampler((struct agx_sampler_packed *)(map + offs));
   offs += AGX_SAMPLER_LENGTH;

   /* A BO from the cache may hold old words: the locks start free */
   size_t size = HK_ATOMIC64_LOCKS * sizeof(uint32_t);
   dev->atomic64_locks =
      agx_bo_create(&dev->dev, size, 0, 0, "64-bit atomic locks");
   if (!dev->atomic64_locks)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   memset(agx_bo_map(dev->atomic64_locks), 0, size);
   return VK_SUCCESS;
}

static uint32_t
internal_key_hash(const void *key_)
{
   const struct hk_internal_key *key = key_;

   return _mesa_hash_data(key, sizeof(struct hk_internal_key) + key->key_size);
}

static bool
internal_key_equal(const void *a_, const void *b_)
{
   const struct hk_internal_key *a = a_;
   const struct hk_internal_key *b = b_;

   return a->builder == b->builder && a->key_size == b->key_size &&
          memcmp(a->key, b->key, a->key_size) == 0;
}

static VkResult
hk_init_internal_shaders(struct hk_internal_shaders *s)
{
   s->ht = _mesa_hash_table_create(NULL, internal_key_hash, internal_key_equal);
   if (!s->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   simple_mtx_init(&s->lock, mtx_plain);
   return VK_SUCCESS;
}

static void
hk_destroy_internal_shaders(struct hk_device *dev,
                            struct hk_internal_shaders *s, bool part)
{
   hash_table_foreach(s->ht, ent) {
      if (part) {
         struct agx_shader_part *part = ent->data;
         free(part->binary);

         /* The agx_shader_part itself is ralloc'd against the hash table so
          * will be freed.
          */
      } else {
         struct hk_api_shader *obj = ent->data;
         hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
      }
   }

   _mesa_hash_table_destroy(s->ht, NULL);
   simple_mtx_destroy(&s->lock);
}

DERIVE_HASH_TABLE(agx_sampler_packed);

static VkResult
hk_init_sampler_heap(struct hk_device *dev, struct hk_sampler_heap *h)
{
   h->ht = agx_sampler_packed_table_create(NULL);
   if (!h->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result =
      hk_descriptor_table_init(dev, &h->table, AGX_SAMPLER_LENGTH, 1024, 1024);

   if (result != VK_SUCCESS) {
      ralloc_free(h->ht);
      return result;
   }

   simple_mtx_init(&h->lock, mtx_plain);
   return VK_SUCCESS;
}

static void
hk_destroy_sampler_heap(struct hk_device *dev, struct hk_sampler_heap *h)
{
   hk_descriptor_table_finish(dev, &h->table);
   ralloc_free(h->ht);
   simple_mtx_destroy(&h->lock);
}

static VkResult
hk_sampler_heap_add_locked(struct hk_device *dev, struct hk_sampler_heap *h,
                           struct agx_sampler_packed desc,
                           struct hk_rc_sampler **out)
{
   struct hash_entry *ent = _mesa_hash_table_search(h->ht, &desc);
   if (ent != NULL) {
      *out = ent->data;

      assert((*out)->refcount != 0);
      (*out)->refcount++;

      return VK_SUCCESS;
   }

   struct hk_rc_sampler *rc = ralloc(h->ht, struct hk_rc_sampler);
   if (!rc)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   uint32_t index;
   VkResult result =
      hk_descriptor_table_add(dev, &h->table, &desc, sizeof(desc), &index);
   if (result != VK_SUCCESS) {
      ralloc_free(rc);
      return result;
   }

   *rc = (struct hk_rc_sampler){
      .key = desc,
      .refcount = 1,
      .index = index,
   };

   _mesa_hash_table_insert(h->ht, &rc->key, rc);
   *out = rc;

   return VK_SUCCESS;
}

VkResult
hk_sampler_heap_add(struct hk_device *dev, struct agx_sampler_packed desc,
                    struct hk_rc_sampler **out)
{
   struct hk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   VkResult result = hk_sampler_heap_add_locked(dev, h, desc, out);
   simple_mtx_unlock(&h->lock);

   return result;
}

static void
hk_sampler_heap_remove_locked(struct hk_device *dev, struct hk_sampler_heap *h,
                              struct hk_rc_sampler *rc)
{
   assert(rc->refcount != 0);
   rc->refcount--;

   if (rc->refcount == 0) {
      hk_descriptor_table_remove(dev, &h->table, rc->index);
      _mesa_hash_table_remove_key(h->ht, &rc->key);
      ralloc_free(rc);
   }
}

void
hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   struct hk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   hk_sampler_heap_remove_locked(dev, h, rc);
   simple_mtx_unlock(&h->lock);
}

static VkResult
hk_check_status(struct vk_device *device)
{
   struct hk_device *dev = container_of(device, struct hk_device, vk);

   /* vk_device_set_lost counts the device as lost before it returns: another
    * thread may have marked the queue and not counted it yet. Debug messengers
    * get the queue's reason too, as the application may make no other call.
    */
   vk_foreach_queue(vk_queue, device) {
      struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
      if (hk_queue_check_status(dev, queue) != VK_SUCCESS)
         return vk_device_set_lost(&dev->vk, "The GPU's work was lost");
   }

   return vk_check_printf_status(&dev->vk, &dev->dev.printf);
}

static VkResult
hk_get_timestamp(struct vk_device *device, uint64_t *timestamp)
{
   struct hk_device *dev = container_of(device, struct hk_device, vk);
   *timestamp = agx_get_gpu_timestamp(&dev->dev);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct hk_device *dev;
   struct hk_instance *instance = (struct hk_instance *)pdev->vk.instance;

   dev = vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*dev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;

   /* For secondary command buffer support, overwrite any command entrypoints
    * in the main device-level dispatch table with
    * vk_cmd_enqueue_unless_primary_Cmd*.
    */
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_cmd_enqueue_unless_primary_device_entrypoints, true);

   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &hk_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   /* Populate primary cmd_dispatch table */
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch,
                                             &hk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch,
                                             &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dev->cmd_dispatch, &vk_common_device_entrypoints, false);

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.command_dispatch_table = &dev->cmd_dispatch;

   drmDevicePtr drm_device = NULL;
   int ret = drmGetDeviceFromDevId(pdev->render_dev, 0, &drm_device);
   if (ret != 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get DRM device: %m");
      goto fail_init;
   }

   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   dev->dev.fd = open(path, O_RDWR | O_CLOEXEC);
   if (dev->dev.fd < 0) {
      drmFreeDevice(&drm_device);
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to open device %s", path);
      goto fail_init;
   }

   dev->perftest = pdev->perftest;

   if (HK_PERF(dev, NOROBUST)) {
      dev->vk.enabled_features.robustBufferAccess = false;
      dev->vk.enabled_features.robustBufferAccess2 = false;
      dev->vk.enabled_features.robustImageAccess = false;
      dev->vk.enabled_features.robustImageAccess2 = false;
      dev->vk.enabled_features.pipelineRobustness = false;
   }

   bool succ = agx_open_device(NULL, &dev->dev);
   drmFreeDevice(&drm_device);
   if (!succ) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get DRM device: %m");
      goto fail_fd;
   }

   dev->dev.tri_merge_derivatives =
      pdev->dev.params.gpu_generation >= 15 &&
      instance->drirc.misc.tri_merge_derivatives;
   dev->dev.tri_merge_subgroups =
      pdev->dev.params.gpu_generation >= 15 && !HK_PERF(dev, NOTRISUB);

   if (!hk_g15_robust_bind_sink(&dev->dev, &dev->g15_rob_sink)) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "HK_G15_ROBUST: failed to bind the sink page");
      goto fail_dev;
   }

   vk_device_set_drm_fd(&dev->vk, dev->dev.fd);
   dev->vk.command_buffer_ops = &hk_cmd_buffer_ops;
   dev->vk.check_status = hk_check_status;
   dev->vk.get_timestamp = hk_get_timestamp;

   /* This holds for current platforms. We do not currently implement
    * timestamp scaling, this would require changes in the query copy kernel
    * as well. Calibrated timestamps depends on this.
    */
   assert(dev->dev.user_timestamp_to_ns.num ==
             dev->dev.user_timestamp_to_ns.den &&
          "user timestamps are in ns");

   result = hk_init_sampler_heap(dev, &dev->samplers);
   if (result != VK_SUCCESS)
      goto fail_dev;

   result = hk_descriptor_table_init(
      dev, &dev->occlusion_queries, sizeof(uint64_t), AGX_MAX_OCCLUSION_QUERIES,
      AGX_MAX_OCCLUSION_QUERIES);
   if (result != VK_SUCCESS)
      goto fail_samplers;

   result = hk_upload_rodata(dev);
   if (result != VK_SUCCESS)
      goto fail_queries;

   /* XXX: error handling, and should this even go on the device? */
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);
   if (!dev->bg_eot.ht) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_rodata;
   }

   result = hk_init_internal_shaders(&dev->prolog_epilog);
   if (result != VK_SUCCESS)
      goto fail_bg_eot;

   result = hk_init_internal_shaders(&dev->kernels);
   if (result != VK_SUCCESS)
      goto fail_internal_shaders;

   /* The video queue blocks in its submits, on a thread (hk_video.c); a
    * GPU queue that waits on its semaphores then waits for their submit */
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      if (pdev->video.present && pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex ==
                                    pdev->video.queue_family) {
         vk_device_enable_threaded_submit(&dev->vk);
         break;
      }
   }

   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      for (unsigned q = 0; q < pCreateInfo->pQueueCreateInfos[i].queueCount;
           q++) {
         result = hk_queue_init(dev, &pCreateInfo->pQueueCreateInfos[i], q);
         if (result != VK_SUCCESS)
            goto fail_queues;
      }
   }

   struct vk_pipeline_cache_create_info cache_info = {
      .weak_ref = true,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &cache_info, NULL);
   if (dev->vk.mem_cache == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_queues;
   }

   result = hk_device_init_meta(dev);
   if (result != VK_SUCCESS)
      goto fail_mem_cache;

   hk_device_init_accel_struct(dev);

   result = hk_ray_unit_init(dev);
   if (result != VK_SUCCESS)
      goto fail_meta;

   /* Precompile an empty fragment shader that can be used to handle API-level
    * null fragment shaders. We do this at device-time to make binds cheap.
    * Regardless, compiling this shader should be fast.
    */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "empty FS");
   struct vk_shader_compile_info info = {
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .stage = MESA_SHADER_FRAGMENT,
   };
   hk_compile_shader(dev, &info, NULL, NULL, pAllocator, NULL, &dev->null_fs);
   if (!dev->null_fs) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_ray_unit;
   }

   *pDevice = hk_device_to_handle(dev);

   simple_mtx_init(&dev->scratch.lock, mtx_plain);
   simple_mtx_init(&dev->bind_lock, mtx_plain);
   hk_marks_init(dev);
   hk_geometry_heap_init(dev);
   hk_result_cache_init(&dev->backend_cache);
   hk_result_cache_init(&dev->lower_cache);
   simple_mtx_init(&dev->later.lock, mtx_plain);
   list_inithead(&dev->later.parked);
   agx_scratch_init(&dev->dev, &dev->scratch.vs);
   agx_scratch_init(&dev->dev, &dev->scratch.fs);
   agx_scratch_init(&dev->dev, &dev->scratch.cs);

   u_rwlock_init(&dev->sparse_buffers.lock);
   rb_tree_init(&dev->sparse_buffers.tree);

   u_rwlock_init(&dev->external_bos.lock);
   dev->external_bos.counts = UTIL_DYNARRAY_INIT;
   dev->external_bos.list = UTIL_DYNARRAY_INIT;

   return VK_SUCCESS;

fail_ray_unit:
   hk_ray_unit_finish(dev);
fail_meta:
   hk_device_finish_meta(dev);
fail_mem_cache:
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
fail_queues:
   vk_foreach_queue_safe(iter, &dev->vk) {
      struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
      hk_queue_finish(dev, queue);
   }
   hk_destroy_internal_shaders(dev, &dev->kernels, false);
fail_internal_shaders:
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
fail_bg_eot:
   agx_bg_eot_cleanup(&dev->bg_eot);
fail_rodata:
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
   agx_bo_unreference(&dev->dev, dev->atomic64_locks);
fail_queries:
   hk_descriptor_table_finish(dev, &dev->occlusion_queries);
fail_samplers:
   hk_destroy_sampler_heap(dev, &dev->samplers);
fail_dev:
   agx_bo_unreference(&dev->dev, dev->g15_rob_sink);
   agx_close_device(&dev->dev);
fail_fd:
   close(dev->dev.fd);
fail_init:
   vk_device_finish(&dev->vk);
fail_alloc:
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (!dev)
      return;

   hk_rp_merge_report(dev, true);
   hk_clear_fast_report(dev, true);

   util_dynarray_fini(&dev->external_bos.counts);
   util_dynarray_fini(&dev->external_bos.list);
   u_rwlock_destroy(&dev->external_bos.lock);
   u_rwlock_destroy(&dev->sparse_buffers.lock);

   /* Each pipeline was destroyed, so each of its stages compiled */
   if (dev->later.ok) {
      util_queue_finish(&dev->later.queue);
      util_queue_destroy(&dev->later.queue);
   }

   /* The last of them handed on what was parked. Of the pipelines destroyed,
    * the variants being compiled are finished, the others are not begun */
   if (dev->colours.ok) {
      util_queue_finish(&dev->colours.queue);
      util_queue_destroy(&dev->colours.queue);
   }

   simple_mtx_destroy(&dev->later.lock);

   if (dev->compile.ok)
      util_queue_destroy(&dev->compile.queue);

   hk_result_cache_finish(&dev->backend_cache);
   hk_result_cache_finish(&dev->lower_cache);

   hk_device_finish_meta(dev);
   hk_destroy_internal_shaders(dev, &dev->kernels, false);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);

   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);

   vk_foreach_queue_safe(iter, &dev->vk) {
      struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
      hk_queue_finish(dev, queue);
   }

   vk_device_finish(&dev->vk);

   agx_scratch_fini(&dev->scratch.vs);
   agx_scratch_fini(&dev->scratch.fs);
   agx_scratch_fini(&dev->scratch.cs);
   simple_mtx_destroy(&dev->scratch.lock);
   simple_mtx_destroy(&dev->bind_lock);
   hk_marks_finish(dev);

   if (dev->null_fs) {
      hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, pAllocator);
   }

   hk_destroy_sampler_heap(dev, &dev->samplers);
   hk_descriptor_table_finish(dev, &dev->occlusion_queries);
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
   agx_bo_unreference(&dev->dev, dev->atomic64_locks);
   hk_geometry_heap_finish(dev);
   agx_bo_unreference(&dev->dev, dev->g15_rob_sink);
   hk_ray_unit_finish(dev);
   agx_bg_eot_cleanup(&dev->bg_eot);
   agx_close_device(&dev->dev);
   vk_free(&dev->vk.alloc, dev);
}
