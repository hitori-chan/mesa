/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* Ray-tracing pipelines. The common runtime (vk_pipeline.c) compiles each
 * stage to a holder of its NIR and links a pipeline's groups, its libraries'
 * included, through link_rt_pipeline: one compute kernel
 * (hk_nir_rt_pipeline.c), bound at the ray-tracing bind point. Tier 1
 * inlines every stage; tier 2, for recursion, loops over the stages split at
 * their calls, their frames on the thread-private stack. A group handle
 * names its shaders by content, so a handle is the same in every pipeline
 * and library, and replays.
 */

#include <stdio.h>

#include "agx_esl.h"
#include "bvh/hk_bvh_g15.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_nir_ray_tracing.h"
#include "hk_shader.h"

#include "util/blob.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "nir_serialize.h"
#include "vk_log.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_sampler.h"

struct hk_rt_stage_shader {
   struct vk_shader vk;

   /* Its NIR's content, never 0: a null group's */
   uint64_t id;
   struct vk_pipeline_robustness_state rs;

   /* What of its flags the kernel needs, and a descriptor heap shader's
    * embedded samplers, which its NIR numbers */
   VkShaderCreateFlagsEXT flags;
   struct vk_sampler_state *samplers;
   uint32_t sampler_count;

   void *nir;
   uint32_t nir_size;
};

static void
hk_rt_stage_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                    const VkAllocationCallbacks *pAllocator)
{
   struct hk_rt_stage_shader *s =
      container_of(vk_shader, struct hk_rt_stage_shader, vk);

   free(s->samplers);
   free(s->nir);
   vk_shader_free(vk_dev, pAllocator, &s->vk);
}

static bool
hk_rt_stage_serialize(struct vk_device *vk_dev,
                      const struct vk_shader *vk_shader, struct blob *blob)
{
   const struct hk_rt_stage_shader *s =
      container_of(vk_shader, struct hk_rt_stage_shader, vk);

   /* The stage first, as hk_api_shader_serialize */
   blob_write_uint8(blob, vk_shader->stage);
   blob_write_uint64(blob, s->id);
   blob_write_uint32(blob, vk_shader->stack_size);
   blob_write_bytes(blob, &s->rs, sizeof(s->rs));
   blob_write_uint32(blob, s->flags);
   blob_write_uint32(blob, s->sampler_count);
   blob_write_bytes(blob, s->samplers, s->sampler_count * sizeof(*s->samplers));
   blob_write_uint32(blob, s->nir_size);
   blob_write_bytes(blob, s->nir, s->nir_size);

   return !blob->out_of_memory;
}

static VkResult
hk_rt_stage_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props)
   {
      props->stages = mesa_to_vk_shader_stage(vk_shader->stage);
      props->subgroupSize = 32;
      VK_COPY_STR(props->name, _mesa_shader_stage_to_string(vk_shader->stage));
      VK_PRINT_STR(props->description,
                   "%s shader, inlined into its pipeline's kernel",
                   _mesa_shader_stage_to_string(vk_shader->stage));
   }

   return vk_outarray_status(&out);
}

static VkResult
hk_rt_stage_get_executable_statistics(
   UNUSED struct vk_device *device, UNUSED const struct vk_shader *vk_shader,
   UNUSED uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics,
                          statistic_count);
   return vk_outarray_status(&out);
}

static VkResult
hk_rt_stage_get_executable_internal_representations(
   UNUSED struct vk_device *device, UNUSED const struct vk_shader *vk_shader,
   UNUSED uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out,
                          internal_representations,
                          internal_representation_count);
   return vk_outarray_status(&out);
}

static const struct vk_shader_ops hk_rt_stage_ops = {
   .destroy = hk_rt_stage_destroy,
   .serialize = hk_rt_stage_serialize,
   .get_executable_properties = hk_rt_stage_get_executable_properties,
   .get_executable_statistics = hk_rt_stage_get_executable_statistics,
   .get_executable_internal_representations =
      hk_rt_stage_get_executable_internal_representations,
};

static VkResult
hk_rt_stage_init(struct hk_device *dev,
                 const struct vk_shader_compile_info *info, uint64_t id,
                 uint32_t stack_size, const void *nir, uint32_t nir_size,
                 const VkAllocationCallbacks *pAllocator,
                 struct vk_shader **shader_out)
{
   struct hk_rt_stage_shader *s = vk_shader_zalloc(
      &dev->vk, &hk_rt_stage_ops, info->stage, pAllocator, sizeof(*s));
   if (s == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const size_t samplers_size =
      info->embedded_sampler_count * sizeof(*s->samplers);

   s->nir = malloc(nir_size);
   s->samplers = samplers_size ? malloc(samplers_size) : NULL;
   if (s->nir == NULL || (samplers_size && s->samplers == NULL)) {
      hk_rt_stage_destroy(&dev->vk, &s->vk, pAllocator);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   memcpy(s->nir, nir, nir_size);
   s->nir_size = nir_size;
   s->id = id;
   s->rs = *info->robustness;

   s->flags = info->flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
   s->sampler_count = info->embedded_sampler_count;
   if (samplers_size)
      memcpy(s->samplers, info->embedded_samplers, samplers_size);

   /* Its frame in a dispatcher kernel (tier 2); an inlining kernel's
    * scratch is sized when it is linked
    */
   s->vk.stack_size = stack_size;

   *shader_out = &s->vk;
   return VK_SUCCESS;
}

static VkResult
hk_rt_stage_create(struct hk_device *dev,
                   const struct vk_shader_compile_info *info,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shader_out)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, info->nir, false);

   if (blob.out_of_memory) {
      blob_finish(&blob);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint8_t stage = info->stage;
   struct mesa_blake3 ctx;
   blake3_hash hash;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &stage, sizeof(stage));
   _mesa_blake3_update(&ctx, blob.data, blob.size);

   if (hk_uses_heaps(info)) {
      static const char heap[] = "descriptor heap";
      _mesa_blake3_update(&ctx, heap, sizeof(heap));
      _mesa_blake3_update(
         &ctx, info->embedded_samplers,
         info->embedded_sampler_count * sizeof(*info->embedded_samplers));
   }

   _mesa_blake3_final(&ctx, hash);

   uint64_t id;
   memcpy(&id, hash, sizeof(id));
   if (id == 0)
      id = 1;

   VkResult result =
      hk_rt_stage_init(dev, info, id, hk_nir_rt_stage_stack_size(info->nir),
                       blob.data, blob.size, pAllocator, shader_out);
   blob_finish(&blob);
   return result;
}

VkResult
hk_compile_rt_stages(struct hk_device *dev, uint32_t shader_count,
                     struct vk_shader_compile_info *infos,
                     const VkAllocationCallbacks *pAllocator,
                     struct vk_shader **shaders_out)
{
   VkResult result = VK_SUCCESS;
   uint32_t i;

   for (i = 0; i < shader_count && result == VK_SUCCESS; i++) {
      result = hk_rt_stage_create(dev, &infos[i], pAllocator, &shaders_out[i]);
      ralloc_free(infos[i].nir);
   }

   if (result != VK_SUCCESS) {
      for (uint32_t j = i; j < shader_count; j++)
         ralloc_free(infos[j].nir);

      for (uint32_t j = 0; j + 1 < i; j++)
         vk_shader_destroy(&dev->vk, shaders_out[j], pAllocator);

      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
   }

   return result;
}

VkResult
hk_rt_stage_deserialize(struct hk_device *dev, struct blob_reader *blob,
                        mesa_shader_stage stage,
                        const VkAllocationCallbacks *pAllocator,
                        struct vk_shader **shader_out)
{
   uint64_t id = blob_read_uint64(blob);
   uint32_t stack_size = blob_read_uint32(blob);

   struct vk_pipeline_robustness_state rs;
   blob_copy_bytes(blob, &rs, sizeof(rs));

   struct vk_shader_compile_info info = {
      .stage = stage,
      .robustness = &rs,
   };
   info.flags = blob_read_uint32(blob);
   info.embedded_sampler_count = blob_read_uint32(blob);

   size_t samplers_size =
      info.embedded_sampler_count * sizeof(struct vk_sampler_state);
   const void *samplers = blob_read_bytes(blob, samplers_size);

   uint32_t nir_size = blob_read_uint32(blob);
   const void *nir = blob_read_bytes(blob, nir_size);

   if (blob->overrun || id == 0)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   info.embedded_samplers = samplers;
   return hk_rt_stage_init(dev, &info, id, stack_size, nir, nir_size,
                           pAllocator, shader_out);
}

/* {general or closest hit, any hit, intersection, 0} */
static void
hk_rt_group_handle(const struct vk_shader **shaders, uint32_t shader_count,
                   void *output)
{
   uint64_t ids[HK_RT_HANDLE_SIZE / 8] = {0};

   for (uint32_t i = 0; i < shader_count; i++) {
      const struct hk_rt_stage_shader *s =
         container_of(shaders[i], struct hk_rt_stage_shader, vk);

      switch (s->vk.stage) {
      case MESA_SHADER_ANY_HIT:
         ids[1] = s->id;
         break;
      case MESA_SHADER_INTERSECTION:
         ids[2] = s->id;
         break;
      default:
         ids[0] = s->id;
         break;
      }
   }

   memcpy(output, ids, sizeof(ids));
}

void
hk_write_rt_shader_group(UNUSED struct vk_device *device,
                         UNUSED VkRayTracingShaderGroupTypeKHR type,
                         const struct vk_shader **shaders,
                         uint32_t shader_count, void *output)
{
   hk_rt_group_handle(shaders, shader_count, output);
}

void
hk_write_rt_shader_group_replay_handle(UNUSED struct vk_device *device,
                                       const struct vk_shader **shaders,
                                       uint32_t shader_count, void *output)
{
   hk_rt_group_handle(shaders, shader_count, output);
}

/* A handle is its shaders' contents: replaying needs nothing */
void
hk_replay_rt_shader_group(UNUSED struct vk_device *device,
                          UNUSED VkRayTracingShaderGroupTypeKHR type,
                          UNUSED uint32_t shader_count,
                          UNUSED struct vk_shader **shaders,
                          UNUSED const void *replay_data)
{
}

/* The spec's default stack size from the stages' frames, as
 * vk_create_rt_pipeline computes it
 */
static uint32_t
hk_rt_default_stack(const struct hk_rt_stage_shader *const *holders,
                    uint32_t count, uint32_t depth)
{
   uint32_t max[MESA_SHADER_CALLABLE + 1] = {0};
   uint32_t any = 0;

   for (uint32_t i = 0; i < count; i++) {
      uint32_t size = holders[i]->vk.stack_size;
      max[holders[i]->vk.stage] = MAX2(max[holders[i]->vk.stage], size);
      any = MAX2(any, size);
   }

   uint32_t first =
      MAX3(max[MESA_SHADER_CLOSEST_HIT], max[MESA_SHADER_MISS],
           max[MESA_SHADER_INTERSECTION] + max[MESA_SHADER_ANY_HIT]);
   uint32_t deeper = MAX2(max[MESA_SHADER_CLOSEST_HIT], max[MESA_SHADER_MISS]);

   uint32_t size = max[MESA_SHADER_RAYGEN] + MIN2(1, depth) * first +
                   (depth > 1 ? depth - 1 : 0) * deeper +
                   2 * max[MESA_SHADER_CALLABLE];

   return MAX2(size, any);
}

static void
hk_merge_robustness(struct vk_pipeline_robustness_state *rs,
                    const struct vk_pipeline_robustness_state *stage)
{
   /* Each behaviour's enum grows with its strength */
   rs->storage_buffers = MAX2(rs->storage_buffers, stage->storage_buffers);
   rs->uniform_buffers = MAX2(rs->uniform_buffers, stage->uniform_buffers);
   rs->vertex_inputs = MAX2(rs->vertex_inputs, stage->vertex_inputs);
   rs->images = MAX2(rs->images, stage->images);
   rs->null_uniform_buffer_descriptor |= stage->null_uniform_buffer_descriptor;
   rs->null_storage_buffer_descriptor |= stage->null_storage_buffer_descriptor;
}

/* A stage's embedded samplers follow the stages' before it in the kernel's */
static bool
shift_embedded_sampler(UNUSED nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (!tex->embedded_sampler)
      return false;

   tex->sampler_index += *(const uint32_t *)data;
   return true;
}

VkResult
hk_link_rt_pipeline(struct vk_device *vk_dev,
                    const struct vk_rt_link_info *info,
                    const VkAllocationCallbacks *pAllocator,
                    struct vk_shader **shader_out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   const nir_shader_compiler_options *options =
      hk_get_nir_options(vk_dev->physical, MESA_SHADER_COMPUTE, NULL);
   VkResult result = VK_SUCCESS;

   void *mem_ctx = ralloc_context(NULL);
   uint32_t max_stages = MAX2(info->group_count * 3, 1);
   struct hk_rt_stage *stages =
      rzalloc_array(mem_ctx, struct hk_rt_stage, max_stages);
   const struct hk_rt_stage_shader **holders =
      rzalloc_array(mem_ctx, const struct hk_rt_stage_shader *, max_stages);
   struct hk_rt_group *groups =
      rzalloc_array(mem_ctx, struct hk_rt_group, MAX2(info->group_count, 1));
   uint32_t stage_count = 0;

   struct vk_pipeline_robustness_state rs = vk_robustness_disabled;

   for (uint32_t g = 0; g < info->group_count; g++) {
      const struct vk_rt_link_group *group = &info->groups[g];
      groups[g] = (struct hk_rt_group){
         .general = HK_RT_UNUSED,
         .closest_hit = HK_RT_UNUSED,
         .any_hit = HK_RT_UNUSED,
         .intersection = HK_RT_UNUSED,
      };

      for (uint32_t i = 0; i < group->shader_count; i++) {
         const struct hk_rt_stage_shader *s =
            container_of(group->shaders[i], struct hk_rt_stage_shader, vk);

         /* Equal IDs are the same shader: inlined once a ladder */
         uint32_t index = 0;
         while (index < stage_count && stages[index].id != s->id)
            index++;

         if (index == stage_count) {
            stages[stage_count].id = s->id;
            holders[stage_count++] = s;
         }

         /* The ID leaves the robustness out: the same shader may come again
          * with a stronger one
          */
         hk_merge_robustness(&rs, &s->rs);

         switch (s->vk.stage) {
         case MESA_SHADER_CLOSEST_HIT:
            groups[g].closest_hit = index;
            break;
         case MESA_SHADER_ANY_HIT:
            groups[g].any_hit = index;
            break;
         case MESA_SHADER_INTERSECTION:
            groups[g].intersection = index;
            break;
         default:
            groups[g].general = index;
            break;
         }
      }
   }

   VkShaderCreateFlagsEXT flags = 0;
   uint32_t sampler_count = 0;
   for (uint32_t i = 0; i < stage_count; i++) {
      flags |= holders[i]->flags;
      sampler_count += holders[i]->sampler_count;
   }

   struct vk_sampler_state *samplers =
      ralloc_array(mem_ctx, struct vk_sampler_state, MAX2(sampler_count, 1));

   /* How the user slot's program and the kernel bind and check their
    * resources */
   struct vk_shader_compile_info compile_info = {
      .stage = MESA_SHADER_COMPUTE,
      .flags = flags,
      .robustness = &rs,
      .set_layout_count = info->layout != NULL ? info->layout->set_count : 0,
      .set_layouts = info->layout != NULL ? info->layout->set_layouts : NULL,
      .embedded_sampler_count = sampler_count,
      .embedded_samplers = samplers,
   };

   uint32_t first_sampler = 0;
   for (uint32_t i = 0; i < stage_count; i++) {
      struct blob_reader blob;
      blob_reader_init(&blob, holders[i]->nir, holders[i]->nir_size);
      stages[i].nir = nir_deserialize(mem_ctx, options, &blob);

      if (stages[i].nir == NULL) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }

      if (holders[i]->sampler_count) {
         NIR_PASS(_, stages[i].nir, nir_shader_tex_pass, shift_embedded_sampler,
                  nir_metadata_all, &first_sampler);
         typed_memcpy(&samplers[first_sampler], holders[i]->samplers,
                      holders[i]->sampler_count);
         first_sampler += holders[i]->sampler_count;
      }
   }

   /* Under hwrt the structures are G15's, which only the ray unit walks */
   const bool hwrt = dev->dev.params.gpu_generation >= 15 &&
                     (dev->dev.debug & AGX_DBG_HWRT);

   struct hk_rt_kernel_info kernel_info = {
      .stages = stages,
      .stage_count = stage_count,
      .groups = groups,
      .group_count = info->group_count,
      .skip_triangles =
         info->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR,
      .skip_aabbs =
         info->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR,
      .max_recursion_depth = info->max_recursion_depth,
      .trace = hk_hwrt_pipe(hwrt) ? HK_RT_TRACE_QUERY
               : hwrt         ? HK_RT_TRACE_MISS
                              : HK_RT_TRACE_WALK,
      .g15 = hwrt,
      .ray_user_loop = HK_PERF(dev, AHULOOP),
   };

   /* The any-hits in a user slot's program, run where the unit meets the
    * hit, as Metal's intersection functions: no hand-back to the kernel. The
    * payload words they touch go through the ray's SCS payload (in, out).
    */
   struct hk_ray_user user = {0};
   bool user_full = false;
   uint8_t payload_in = 0, payload_out = 0;
   if (hwrt && hk_ray_user_enabled(dev)) {
      const char *why = hk_nir_rt_user_refusal(&kernel_info);
      nir_shader *p = NULL;
      bool lanes = false;
      if (!why) {
         p = hk_nir_build_rt_user_program(options, &kernel_info, &payload_in,
                                          &payload_out, &lanes, &why);
      }
      if (p) {
         hk_preprocess_nir_internal(vk_dev->physical, p);
         hk_lower_rt_user_program(dev, p, &compile_info);
         NIR_PASS(_, p, hk_ray_user_lower_uniforms);

         struct agx_shader_part bin = {0};
         why = hk_ray_user_compile(dev, p, &bin);
         if (HK_PERF(dev, AHUSTATS)) {
            fprintf(stderr,
                    "hk-exp: ahu: %s, %u B, %u registers, payload in 0x%x out "
                    "0x%x%s%s\n",
                    lanes ? "a lane a leaf" : "the first lane's loop",
                    bin.info.binary_size, bin.info.nr_gprs / 2, payload_in,
                    payload_out, why ? ", refused: " : "", why ? why : "");
         }
         if (!why) {
            user.code = bin.binary;
            user.code_size = bin.info.binary_size;
            user.cr_count = bin.info.cr_count;

            /* with every slot taken the kernel runs its any-hits */
            if (hk_ray_user_install(dev, &user)) {
               kernel_info.ray_user = true;
               kernel_info.ray_payload_in = payload_in;
               kernel_info.ray_payload_out = payload_out;
            } else {
               hk_ray_user_release(dev, &user);
               user_full = true;
            }
         } else {
            free(bin.binary);
         }
         ralloc_free(p);
      }
   }

   bool dispatcher;
   struct hk_api_shader *obj;
   struct hk_shader *s;

kernel:
   dispatcher = (dev->dev.debug & AGX_DBG_RTDISPATCH) ||
                hk_nir_rt_needs_dispatcher(&kernel_info);

   for (;;) {
      nir_shader *nir = dispatcher
                           ? hk_nir_build_rt_dispatcher(options, &kernel_info)
                           : hk_nir_build_rt_kernel(options, &kernel_info);

      hk_preprocess_nir_internal(vk_dev->physical, nir);
      const nir_lower_compute_system_values_options csv_options = {0};
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);

      compile_info.nir = nir;
      result = hk_compile_rt_kernel(dev, &compile_info, pAllocator, &obj);
      if (result != VK_SUCCESS) {
         hk_ray_user_release(dev, &user);
         goto out;
      }

      s = hk_only_variant(obj);

      /* An inlining kernel keeps every inlined stage's payload frame in its
       * own stack (one scratch array once an access is indirect): past what
       * a thread can have, the dispatcher holds only the frames of the calls
       * under way
       */
      if (dispatcher || s->b.info.stack_size <= AGX_ESL_MAX_STACK_B)
         break;

      vk_shader_destroy(vk_dev, &obj->vk, pAllocator);
      dispatcher = true;
   }

   s->info.cs.ray_tracing = true;
   s->info.cs.rt_stack = dispatcher;

   if (dispatcher) {
      /* The frames start past the kernel's own stack: its scratch, its
       * spills and a device atomic's result word (agx3_stack_size)
       */
      s->info.cs.rt_stack_base = ALIGN_POT(s->b.info.stack_size, 16);
      s->info.cs.rt_default_stack =
         hk_rt_default_stack(holders, stage_count, info->max_recursion_depth);

      /* A thread's stack is under 16 KiB (AGX_ESL_MAX_STACK_B): a pipeline
       * whose default stack, the one its maxPipelineRayRecursionDepth
       * needs, does not fit is refused. Past a kernel stack of about 560 B,
       * depth 31 fits closest-hit and miss frames up to about 500 B.
       */
      uint64_t end =
         (uint64_t)s->info.cs.rt_stack_base + s->info.cs.rt_default_stack;
      if (end > AGX_ESL_MAX_STACK_B) {
         hk_ray_user_release(dev, &user);
         vk_shader_destroy(vk_dev, &obj->vk, pAllocator);
         result = vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "the ray-tracing stack takes %" PRIu64
                            " B of the %u a thread can have",
                            end, AGX_ESL_MAX_STACK_B);
         goto out;
      }

      /* A user slot's trace needs the payload copy's room past the frames
       * (hk_rt_stack_end): where the default stack fits only without it,
       * the kernel runs its any-hits itself, as with every slot taken */
      if (user.slot && end + 4 * HK_RAY_PAYLOAD_WORDS > AGX_ESL_MAX_STACK_B) {
         vk_shader_destroy(vk_dev, &obj->vk, pAllocator);
         hk_ray_user_release(dev, &user);
         kernel_info.ray_user = false;
         kernel_info.ray_payload_in = 0;
         kernel_info.ray_payload_out = 0;
         goto kernel;
      }
   }

   obj->ray_user = user;
   obj->ray_user_full = user_full;
   *shader_out = &obj->vk;

out:
   ralloc_free(mem_ctx);
   return result;
}

void
hk_cmd_set_rt_state(UNUSED struct vk_command_buffer *vk_cmd,
                    UNUSED struct vk_pipeline_layout *layout,
                    UNUSED VkDeviceSize scratch_size,
                    UNUSED uint32_t ray_queries,
                    UNUSED const uint8_t *dynamic_descriptor_offsets)
{
   /* The kernel carries its scratch, its descriptors are the bind point's */
}

void
hk_cmd_set_rt_stack_size(struct vk_command_buffer *vk_cmd,
                         VkDeviceSize stack_size)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   /* Used by dispatcher kernels only: an inlining one has a fixed scratch */
   cmd->state.rt.stack_size = stack_size;
}

/* A dispatcher kernel's stack end for a dispatch: its frames' base plus the
 * pipeline's stack size, the default or the one set
 */
uint32_t
hk_rt_stack_end(struct hk_cmd_buffer *cmd, const struct hk_shader *s)
{
   uint32_t base = s->info.cs.rt_stack_base;
   uint64_t stack = cmd->state.rt.stack_size;

   /* A dynamic stack size not set yet */
   if (stack == 0)
      stack = s->info.cs.rt_default_stack;

   /* With a user slot a trace copies the payload words its program uses,
    * up to 28 B past a small payload's end (payload_copy): hk_upload_esl
    * gives the thread that much past the frames' end, which must fit too.
    */
   uint32_t max = AGX_ESL_MAX_STACK_B;
   if (cmd->state.rt.shader->ray_user.slot)
      max -= 4 * HK_RAY_PAYLOAD_WORDS;

   /* Linking checked the default against the whole. A size set past what a
    * thread can have is clamped, the default too when the copy's room does
    * not fit: the kernel stops a thread whose next frame would not fit
    * (hk_nir_rt_pipeline.c, build_cases).
    */
   if (base + stack > max) {
      mesa_logw_once("a ray-tracing stack of %" PRIu64 " B clamped to %u B",
                     stack, max - base);
      stack = max - base;
   }

   return base + stack;
}

void
hk_cmd_bind_rt_shader(struct vk_command_buffer *vk_cmd,
                      struct vk_shader *shader)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   cmd->state.rt.shader =
      shader != NULL ? container_of(shader, struct hk_api_shader, vk) : NULL;
   hk_descriptor_state_bind_shader(&cmd->state.rt.descriptors,
                                   cmd->state.rt.shader);
}
