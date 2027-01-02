/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "asahi/compiler/agx_compile.h"
#include "poly/nir/poly_nir.h"
#include "util/disk_cache.h"
#include "util/macros.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "agx_pack.h"
#include "agx_usc.h"
#include "agx_uvs.h"

#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_private.h"

#include "shader_enums.h"
#include "vk_pipeline_cache.h"

#include "nir_defines.h"

#include "vk_graphics_state.h"
#include "vk_shader.h"

struct hk_physical_device;
struct hk_pipeline_compilation_ctx;
struct vk_descriptor_set_layout;
struct vk_graphics_pipeline_state;
struct vk_pipeline_cache;
struct vk_pipeline_layout;
struct vk_pipeline_robustness_state;
struct vk_shader_module;

struct hk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing  : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct hk_tess_info) == 4, "packed");

static struct hk_tess_info
hk_tess_info_merge(struct hk_tess_info a, struct hk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct hk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

/*
 * G15's mesh stage in hardware (hk_nir_lower_mesh_hw.c, spec/agx-g15c/mesh.md):
 * a mesh draw is one VDM state update and one dispatch, the object and mesh
 * programs compute-form programs the VDM runs. On G15 unless
 * HK_PERFTEST=swmesh; a draw it does not cover runs as compute
 * (hk_mesh_hw_usable), and a task shader always does.
 */
struct hk_mesh_hw_info {
   /* The declared maxima and the primitive (an enum mesa_prim) */
   uint16_t max_vertices;
   uint16_t max_primitives;
   uint8_t prim;

   /* A task shader launches the workgroups (struct hk_mesh_hw_task_params) */
   uint8_t task;

   /* The threadgroup the hardware runs (pad_threadgroup) */
   uint16_t workgroup_size[3];

   /* A primitive's data in dwords, 0 for none, and in it the first dword of
    * each user location that is a per-primitive output, else
    * HK_MESH_HW_NO_PRIM_OUTPUT */
   uint16_t prim_dwords;

   /* The same for the primitive's ID */
   uint8_t prim_id_offset;

   /* Culled triangles lose their area (cull_triangles): filled ones only */
   uint8_t culls;
   uint8_t prim_offset[32];
};
static_assert(sizeof(struct hk_mesh_hw_info) == 48, "packed");

#define HK_MESH_HW_NO_PRIM_OUTPUT 0xff

/* What root.draw.mesh_params points to in a hardware mesh draw */
struct hk_mesh_hw_params {
   /* {x, y, z}: the draw's workgroup count, an indirect draw's own command */
   uint64_t grid;
   uint32_t draw_id;
   uint32_t _pad;
};

/* The same with a task shader, whose stage runs as compute ahead of the pass:
 * its own parameters, then a grid that holds the mesh workgroups its
 * workgroups launched, total of them, the first ones by x and then y
 * (libagx_mesh_setup_hw_from_task) */
struct hk_mesh_hw_task_params {
   struct poly_mesh_params task;
   uint32_t grid[3];
   uint32_t total;
};

/* The mesh threadgroups an object threadgroup may launch: from one that
 * launches 2^20, none runs (meshgrid, 2026-11-13: 65535 x 16 drew, 1024 x
 * 1024 nothing), and Metal's maxTotalThreadgroupsPerMeshGrid is 2^20 by
 * default. A larger draw takes several (hk_nir_lower_mesh_hw.c). */
#define HK_MESH_HW_MAX_CHILDREN ((1u << 20) - 1)

/* The object threadgroups that launch any grid within Vulkan's limits */
#define HK_MESH_HW_BOXES 5

/* Metal's limits on G15 (constructRenderPipeline, mesh.md), and the
 * threadgroup memory a program may have */
#define HK_MESH_HW_MAX_VERTICES   256
#define HK_MESH_HW_MAX_PRIMITIVES 512
#define HK_MESH_HW_MAX_SHARED_B   32768

/* A threadgroup's per-primitive data in dwords (the state's word 12) */
#define HK_MESH_HW_MAX_PRIMDATA_DWORDS 0x1fff

/* A pipeline's colour state where it is static: what a fragment shader with its
 * blending in it is compiled for (HK_FS_VARIANT_COLOURS), the epilog's key
 * without what the main shader gives it */
struct hk_fs_colours {
   struct agx_blend_key blend;
   int8_t remap[8];
   enum pipe_format rt_formats[8];
};
static_assert(sizeof(struct hk_fs_colours) == 76, "packed");

struct hk_shader_info {
   union {
      struct {
         uint32_t attribs_read;
         BITSET_DECLARE(attrib_components_read, AGX_MAX_ATTRIBS * 4);
         bool use_prolog;
         /* The shader samples, reads or writes an image */
         bool accesses_images;

         /* With the prolog, the stack offset of the slots past
          * AGX_ABI_VIN_REG_SLOTS (agx_nir_lower_vs_input_to_prolog), 0 with
          * none */
         uint16_t vin_stack_B;

         /* HK_VS_VARIANT_TCS: the control shader in it (tess.tcs_id) */
         uint64_t tcs_id;
      } vs;

      struct {
         struct agx_interp_info interp;
         struct agx_fs_epilog_link_info epilog_key;

         bool reads_sample_mask;
         bool post_depth_coverage;
         bool uses_sample_shading;
         bool early_fragment_tests;
         bool writes_memory;
         bool reads_input_attachments;
         /* The shader samples, reads or writes an image */
         bool accesses_images;

         /* Builds a coverage word, built for its pipeline's one sample
          * (hk_fs_key::one_sample) with alpha to coverage off, or on and run
          * in the main (alpha_to_coverage) */
         bool one_sample;
         bool alpha_to_coverage;

         /* HK_FS_VARIANT_COLOURS: colours is the colour state in the code */
         bool in_main;

         /* Reads the primitive's ID as a vertex or geometry shader gives it: not
          * compiled behind a mesh shader, where it is a per-primitive input */
         bool flat_primitive_id;
         uint8_t _pad[2];
         struct hk_fs_colours colours;
      } fs;

      struct {
         uint64_t tcs_per_vertex_outputs;

         /* A control shader's name by its code (hk_tcs_pair), 0 without */
         uint64_t tcs_id;

         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct hk_tess_info info;

         /* The TCS writes its levels to a hardware tessellator's factor
          * buffer as well (poly_nir_lower_tcs_hw_factors)
          */
         bool hw_factors;
      } tess;

      struct poly_gs_info gs;

      struct {
         /* A ray-tracing pipeline's kernel (hk_rt_pipeline.c), whose root
          * table is the ray-tracing bind point's
          */
         bool ray_tracing;

         /* A dispatcher kernel, whose frames sit on the thread-private stack
          * from rt_stack_base: the specTPR adds the pipeline's stack size,
          * rt_default_stack until one is set.
          */
         bool rt_stack;
         uint32_t rt_stack_base;
         uint32_t rt_default_stack;
      } cs;

      /* Task and mesh shaders */
      struct poly_mesh_info mesh;

      /* A mesh shader's hardware variants */
      struct hk_mesh_hw_info mesh_hw;

      /* Used to initialize the union for other stages */
      uint8_t _pad[32];
   };

   struct agx_unlinked_uvs_layout uvs;

   /* Transform feedback buffer strides */
   uint8_t xfb_stride[MAX_XFB_BUFFERS];

   mesa_shader_stage stage : 8;
   uint8_t clip_distance_array_size;
   uint8_t cull_distance_array_size;
   uint8_t set_count;

   /* The uniform pair with the address of the embedded samplers' table, or 0:
    * the root's pair is never past it */
   uint16_t embedded_uniform;

   /* Conservative rasterization variant: enum agx_conservative_test */
   uint8_t conservative;

   /* XXX: is there a less goofy way to do this? I really don't want dynamic
    * allocation here.
    */
   nir_xfb_info xfb_info;
   nir_xfb_output_info xfb_outputs[64];
};

/*
 * Hash table keys for fast-linked shader variants. These contain the entire
 * prolog/epilog key so we only do 1 hash table lookup instead of 2 in the
 * general case where the linked shader is already ready.
 */
struct hk_fast_link_key_vs {
   struct agx_vs_prolog_key prolog;
};

struct hk_fast_link_key_fs {
   unsigned nr_samples_shaded;
   struct agx_fs_prolog_key prolog;
   struct agx_fs_epilog_key epilog;
};

struct hk_shader {
   struct agx_shader_part b;

   struct hk_shader_info info;
   struct agx_fragment_face_2_packed frag_face;
   struct agx_counts_packed counts;

   const void *code_ptr;
   uint32_t code_size;

   const void *data_ptr;
   uint32_t data_size;

   /* BO for any uploaded shader part */
   struct agx_bo *bo;

   /* Cache of fast linked variants */
   struct {
      simple_mtx_t lock;
      struct hash_table *ht;

      /* The variant the last lookup found, read without the lock: a variant
       * lives as long as its shader
       */
      struct hk_linked_shader *last;

      /* A fragment shader's HK_FS_VARIANT_COLOURS once draws may link it, and
       * the links it took the place of, which a command buffer may hold
       * (hk_shader_publish_colours) */
      struct hk_shader *colours;
      struct hk_linked_shader *retired;
   } linked;

   /* If there's only a single possibly linked variant, direct pointer. TODO:
    * Union with the cache to save some space?
    */
   struct hk_linked_shader *only_linked;

   /* Address to the uploaded preamble section. Preambles are uploaded
    * separately from fast-linked main shaders.
    */
   uint64_t preamble_addr;

   /* Address of the start of the shader data section */
   uint64_t data_addr;

   /* A heap shader's table of embedded samplers, two entries each, and its
    * address (hk_descriptor_heap.h) */
   void *embedded;
   uint32_t embedded_size;
   uint64_t embedded_addr;
};

enum hk_vs_variant {
   /* Hardware vertex shader, when next stage is fragment */
   HK_VS_VARIANT_HW,

   /* Hardware compute shader, when next is geometry/tessellation */
   HK_VS_VARIANT_SW,

   /* The same with the pipeline's tessellation control shader behind it, for
    * the draws whose patches have as many vertices as that one puts out. None
    * (code_size 0) where the two do not go together.
    */
   HK_VS_VARIANT_TCS,

   HK_VS_VARIANTS,
};

/* A tessellation evaluation shader has one more: the hardware vertex shader
 * fed by the hardware tessellator (HK_PERFTEST=hwtess on G15), compiled only
 * with that knob, for triangle and quad domains outside points mode.
 */
#define HK_TES_VARIANT_HW_TESS (HK_VS_VARIANT_SW + 1)
#define HK_TES_VARIANTS        (HK_VS_VARIANT_SW + 2)

enum hk_gs_variant {
   /* Hardware vertex shader used for rasterization */
   HK_GS_VARIANT_RAST,

   /* Main compute shader */
   HK_GS_VARIANT_MAIN,

   /* Count compute shader */
   HK_GS_VARIANT_COUNT,

   /* Pre-GS compute shader */
   HK_GS_VARIANT_PRE,

   /* Hardware vertex shader for conservative rasterization, only for the
    * passthrough geometry shader
    */
   HK_GS_VARIANT_RAST_CONSERVATIVE,

   HK_GS_VARIANTS,
};

enum hk_mesh_variant {
   /* Hardware vertex shader used for rasterization */
   HK_MESH_VARIANT_RAST,

   /* Same, widening triangles for conservative rasterization */
   HK_MESH_VARIANT_RAST_CONSERVATIVE,

   /* Main compute shader */
   HK_MESH_VARIANT_MAIN,

   /* G15: the hardware mesh program, and the passthrough object program for
    * a mesh shader without a task shader (hk_nir_lower_mesh_hw.c) */
   HK_MESH_VARIANT_HW,
   HK_MESH_VARIANT_HW_OBJECT,

   HK_MESH_VARIANTS,
};

enum hk_fs_variant {
   /* Linked with an epilog for the draw's colour state */
   HK_FS_VARIANT_MAIN,

   /* G15, hk_blend_in_main: with its pipeline's blending and tile accesses in it
    * (agx_nir_lower_fs_colours_in_main), linked with no epilog by a draw with
    * the colour state it was compiled for (hk_shader_info::fs.colours). It comes after the pipeline can be drawn
    * with, or never (hk_colours_job): a draw takes it from the main variant's
    * linked.colours */
   HK_FS_VARIANT_COLOURS,

   HK_FS_VARIANTS,
};

/* clang-format off */
static const char *hk_gs_variant_name[] = {
   [HK_GS_VARIANT_RAST] = "Rasterization",
   [HK_GS_VARIANT_MAIN] = "Main",
   [HK_GS_VARIANT_COUNT] = "Count",
   [HK_GS_VARIANT_PRE] = "Pre-GS",
   [HK_GS_VARIANT_RAST_CONSERVATIVE] = "Conservative rasterization",
};
/* clang-format on */

static inline unsigned
hk_num_variants(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return HK_VS_VARIANTS;

   case MESA_SHADER_TESS_EVAL:
      return HK_TES_VARIANTS;

   case MESA_SHADER_GEOMETRY:
      return HK_GS_VARIANTS;

   case MESA_SHADER_MESH:
      return HK_MESH_VARIANTS;

   case MESA_SHADER_FRAGMENT:
      return HK_FS_VARIANTS;

   default:
      return 1;
   }
}

struct hk_later_job;

/*
 * An hk_api shader maps 1:1 to a VkShader object. An hk_api_shader may contain
 * multiple hardware hk_shader's, built at shader compile time. This complexity
 * is required to efficiently implement the legacy geometry pipeline.
 */
struct hk_api_shader {
   struct vk_shader vk;

   /* Signalled once the variants are compiled: a graphics pipeline's stages
    * compile on the device's pool after its creation returns
    * (hk_compile_shaders_later). Every reader of the variants waits first
    * (hk_api_shader_wait). */
   struct util_queue_fence ready;

   /* The compile's result, an error when it failed after creation returned */
   VkResult result;

   /* One past the last of the root's dynamic buffers that its set layouts let it
    * read, bound or not (hk_descriptor_state::dynamic_end) */
   uint8_t dynamic_end;

   /* Until it is compiled, the job that compiles it, the disk cache the shader
    * puts itself in then and its key (put_when_compiled) */
   simple_mtx_t later_lock;
   struct hk_later_job *later_job;
   struct disk_cache *disk_cache;
   cache_key disk_key;

   /* A fragment shader's HK_FS_VARIANT_COLOURS: whether it has one, what it is
    * compiled from by its hash, which names it in the disk cache
    * (hk_colours_load), and the job that brings it, NULL where it is here */
   bool has_colours;
   blake3_hash colours_hash;
   struct hk_colours_job *colours_job;

   /* Is this an internal passthrough geometry shader? */
   bool is_passthrough;

   /* A ray-tracing pipeline's kernel: its any-hits' program in a user slot
    * (hk_link_rt_pipeline), released with it
    */
   struct hk_ray_user ray_user;

   /* Every slot was taken when it was linked, so it runs the any-hits itself:
    * not for the caches, whose key says nothing of the slots
    */
   bool ray_user_full;

   char *debug_nir_dump;
   char *debug_agx_dump;

   struct hk_shader variants[];
};

void hk_api_shader_wait_later(struct hk_api_shader *obj);

static inline void
hk_api_shader_wait(struct hk_api_shader *obj)
{
   if (!util_queue_fence_is_signalled(&obj->ready))
      hk_api_shader_wait_later(obj);
}

#define hk_foreach_variant(api_shader, var)                                    \
   for (struct hk_shader *var = api_shader->variants;                          \
        var < api_shader->variants + hk_num_variants(api_shader->vk.stage);    \
        ++var)

static const char *
hk_variant_name(struct hk_api_shader *obj, struct hk_shader *variant)
{
   unsigned i = variant - obj->variants;
   assert(i < hk_num_variants(obj->vk.stage));

   if (hk_num_variants(obj->vk.stage) == 1) {
      return NULL;
   } else if (obj->vk.stage == MESA_SHADER_GEOMETRY) {
      assert(i < ARRAY_SIZE(hk_gs_variant_name));
      return hk_gs_variant_name[i];
   } else if (obj->vk.stage == MESA_SHADER_MESH) {
      return i == HK_MESH_VARIANT_RAST ? "Rasterization"
             : i == HK_MESH_VARIANT_RAST_CONSERVATIVE
                ? "Conservative rasterization"
             : i == HK_MESH_VARIANT_HW        ? "Hardware"
             : i == HK_MESH_VARIANT_HW_OBJECT ? "Hardware passthrough object"
                                              : "Main";
   } else if (obj->vk.stage == MESA_SHADER_VERTEX && i == HK_VS_VARIANT_TCS) {
      return "Software, with tessellation control";
   } else if (i == HK_TES_VARIANT_HW_TESS) {
      assert(obj->vk.stage == MESA_SHADER_TESS_EVAL);
      return "Hardware tessellation";
   } else if (obj->vk.stage == MESA_SHADER_FRAGMENT) {
      return i == HK_FS_VARIANT_COLOURS ? "With its blending" : NULL;
   } else {
      assert(i < 2);
      return i == HK_VS_VARIANT_SW ? "Software" : "Hardware";
   }
}

static struct hk_shader *
hk_only_variant(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;

   assert(hk_num_variants(obj->vk.stage) == 1);
   return &obj->variants[0];
}

/* A vertex shader's attribute slots: the last one read, plus one */
static inline unsigned
hk_vs_attrib_slots(const struct hk_shader *s)
{
   return DIV_ROUND_UP(BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);
}

static struct hk_shader *
hk_any_variant(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;

   return &obj->variants[0];
}

static struct hk_shader *
hk_main_fs_variant(struct hk_api_shader *obj)
{
   return obj ? &obj->variants[HK_FS_VARIANT_MAIN] : NULL;
}

static struct hk_shader *
hk_main_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_MAIN];
}

static struct hk_shader *
hk_count_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_COUNT];
}

static struct hk_shader *
hk_pre_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_PRE];
}

#define HK_MAX_LINKED_USC_SIZE                                                 \
   (AGX_USC_PRESHADER_LENGTH + AGX_USC_FRAGMENT_PROPERTIES_LENGTH +            \
    AGX_USC_REGISTERS_LENGTH + AGX_USC_SHADER_LENGTH + AGX_USC_SHARED_LENGTH + \
    AGX_USC_SAMPLER_LENGTH + (AGX_USC_UNIFORM_LENGTH * 10))

struct hk_linked_shader {
   struct agx_linked_shader b;

   /* Its key in hk_shader::linked, NULL for only_linked */
   const void *key;

   /* The next one in hk_shader::linked.retired */
   struct hk_linked_shader *next;

   /* The main shader linked, where it is not the shader whose cache this is in:
    * a fragment shader's HK_FS_VARIANT_COLOURS */
   struct hk_shader *main;

   /* True if the VS prolog uses software indexing, either for geom/tess or
    * adjacency primitives.
    */
   bool sw_indexing;

   /* Distinct from hk_shader::counts due to addition of cf_binding_count, which
    * is delayed since it depends on cull distance.
    */
   struct agx_fragment_shader_word_0_packed fs_counts;

   /* Baked USC words to bind this linked shader */
   struct {
      uint8_t data[HK_MAX_LINKED_USC_SIZE];
      size_t size;
   } usc;
};

struct hk_linked_shader *
hk_fast_link(struct hk_device *dev, bool fragment, struct hk_shader *main,
             struct agx_shader_part *prolog, struct agx_shader_part *epilog,
             unsigned nr_samples_shaded, unsigned nr_samples);

bool hk_fs_colours_match(const struct hk_shader *shader,
                         const struct hk_shader *colours,
                         const struct hk_fast_link_key_fs *key);

struct hk_linked_shader *
hk_link_fs(struct hk_device *dev, struct hk_shader *shader,
           struct hk_shader *colours, const struct hk_fast_link_key_fs *key);

void hk_blend_rt_key(struct agx_blend_rt_key *key,
                     const struct vk_color_blend_attachment_state *cb,
                     bool write_enable);

extern const struct vk_device_shader_ops hk_device_shader_ops;

uint64_t
hk_physical_device_compiler_flags(const struct hk_physical_device *pdev);

/* G15 storage buffer access as Apple's compiler does it, read once from
 * HK_G15_ROBUST (named in hk_shader.c), every arm but addr on by default; each
 * stays a switch for an A/B. They change the code, so the value goes into the cache
 * keys (hk_physical_device_init_pipeline_cache). */
enum hk_g15_robust {
   HK_G15_ROB_VEC = BITFIELD_BIT(0),
   HK_G15_ROB_LOAD = BITFIELD_BIT(1),
   HK_G15_ROB_STORE = BITFIELD_BIT(2),
   HK_G15_ROB_ATOMIC = BITFIELD_BIT(3),
   HK_G15_ROB_UBOW = BITFIELD_BIT(4),
   HK_G15_ROB_AMUL = BITFIELD_BIT(5),
   HK_G15_ROB_ADDR = BITFIELD_BIT(6),
};

#define HK_G15_ROB_DEFAULT                                                     \
   (HK_G15_ROB_VEC | HK_G15_ROB_LOAD | HK_G15_ROB_STORE | HK_G15_ROB_ATOMIC |  \
    HK_G15_ROB_UBOW | HK_G15_ROB_AMUL | HK_G15_ROB_ADDR)

uint32_t hk_g15_robust(void);

struct agx_device;
struct agx_bo;
uint32_t hk_g15_robust_in_force(const struct agx_device *dev);
bool hk_g15_robust_bind_sink(struct agx_device *dev, struct agx_bo **sink);

static inline nir_address_format
hk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
      return nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

nir_def *hk_load_inv_guard_band(nir_builder *b);

bool hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage,
                        unsigned nr_vbos, bool g15);

bool hk_nir_lower_fully_covered(nir_shader *s);

/* A gather whose view has the integer minimum LOD min_lod */
void hk_nir_gather_min_lod(nir_builder *b, nir_tex_instr *tex,
                           nir_def *min_lod);

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool g15, bool d3d_nearest_mip,
                         bool sampler_by_view, bool buffer_w_zero,
                         bool ubo_w_zero, bool no_variable_count_clamp);

/* After either: an explicit LOD's bias, minimum and step in two operations */
bool hk_nir_fold_lod_g15(nir_shader *nir);

/* The same for a shader of descriptor heaps, G15 (hk_descriptor_heap.h) */
bool hk_nir_lower_descriptor_heap(nir_shader *nir,
                                  const struct vk_shader_compile_info *info,
                                  bool d3d_nearest_mip);

static inline bool
hk_uses_heaps(const struct vk_shader_compile_info *info)
{
   return info->flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
}

/* heap: a shader of descriptor heaps */
bool hk_nir_lower_image_loads_g15(nir_shader *nir, bool heap);
bool hk_nir_lower_sparse_texel_buffers_g15(nir_shader *nir, bool heap);

bool hk_nir_lower_atomic64(nir_shader *nir);

bool hk_nir_lower_mesh_hw(nir_shader *nir, bool task,
                          struct hk_mesh_hw_info *info,
                          struct agx_unlinked_uvs_layout *uvs);
nir_shader *
hk_build_mesh_hw_passthrough(const nir_shader_compiler_options *options,
                             bool task);
bool hk_nir_lower_shared_atomic64(nir_shader *nir);
bool hk_nir_lower_image_r64(nir_shader *nir);

struct hk_tcs_pair;

VkResult hk_compile_shader(struct hk_device *dev,
                           struct vk_shader_compile_info *info,
                           const struct vk_graphics_pipeline_state *state,
                           const struct vk_features *features,
                           const VkAllocationCallbacks *pAllocator,
                           const struct hk_tcs_pair *pair,
                           struct hk_api_shader **shader_out);

void hk_result_cache_init(struct hk_result_cache *cache);
void hk_result_cache_finish(struct hk_result_cache *cache);

void hk_preprocess_nir_internal(struct vk_physical_device *vk_pdev,
                                nir_shader *nir);

/* hk_nir_lower_doubles.c */
bool hk_nir_uses_doubles(const nir_shader *nir);
void hk_nir_lower_doubles(struct hk_physical_device *pdev, nir_shader *nir);

/* A ray-tracing pipeline's user-slot program (hk_rt_pipeline.c), lowered as
 * its kernel is
 */
void hk_lower_rt_user_program(struct hk_device *dev, nir_shader *nir,
                              const struct vk_shader_compile_info *info);

void hk_api_shader_destroy(struct vk_device *vk_dev,
                           struct vk_shader *vk_shader,
                           const VkAllocationCallbacks *pAllocator);

const nir_shader_compiler_options *
hk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs);

/* Ray-tracing pipelines (hk_rt_pipeline.c) */
struct blob_reader;
struct vk_command_buffer;
struct vk_pipeline_layout;

VkResult hk_compile_rt_stages(struct hk_device *dev, uint32_t shader_count,
                              struct vk_shader_compile_info *infos,
                              const VkAllocationCallbacks *pAllocator,
                              struct vk_shader **shaders_out);

VkResult hk_compile_rt_kernel(struct hk_device *dev,
                              struct vk_shader_compile_info *info,
                              const VkAllocationCallbacks *pAllocator,
                              struct hk_api_shader **shader_out);

VkResult hk_rt_stage_deserialize(struct hk_device *dev,
                                 struct blob_reader *blob,
                                 mesa_shader_stage stage,
                                 const VkAllocationCallbacks *pAllocator,
                                 struct vk_shader **shader_out);

void hk_write_rt_shader_group(struct vk_device *device,
                              VkRayTracingShaderGroupTypeKHR type,
                              const struct vk_shader **shaders,
                              uint32_t shader_count, void *output);

void hk_write_rt_shader_group_replay_handle(struct vk_device *device,
                                            const struct vk_shader **shaders,
                                            uint32_t shader_count,
                                            void *output);

void hk_replay_rt_shader_group(struct vk_device *device,
                               VkRayTracingShaderGroupTypeKHR type,
                               uint32_t shader_count,
                               struct vk_shader **shaders,
                               const void *replay_data);

VkResult hk_link_rt_pipeline(struct vk_device *device,
                             const struct vk_rt_link_info *info,
                             const VkAllocationCallbacks *pAllocator,
                             struct vk_shader **shader_out);

void hk_cmd_set_rt_state(struct vk_command_buffer *cmd,
                         struct vk_pipeline_layout *layout,
                         VkDeviceSize scratch_size, uint32_t ray_queries,
                         const uint8_t *dynamic_descriptor_offsets);

void hk_cmd_set_rt_stack_size(struct vk_command_buffer *cmd,
                              VkDeviceSize stack_size);

void hk_cmd_bind_rt_shader(struct vk_command_buffer *cmd,
                           struct vk_shader *shader);

struct hk_cmd_buffer;
uint32_t hk_rt_stack_end(struct hk_cmd_buffer *cmd, const struct hk_shader *s);

struct hk_api_shader *hk_meta_shader(struct hk_device *dev,
                                     hk_internal_builder_t builder, void *data,
                                     size_t data_size);

/*
 * G15: the threads a core keeps of a compute shader that searches a texture, 0
 * for no cap. Each of its SIMD groups holds the texels of its own neighbourhood
 * in the texture cache, and with all that fit on a core resident they evict one
 * another's. An ambient occlusion pass of 150 gathers a pixel, its time at 512
 * threads a core over uncapped by the gathers' distance: 0.64 at 8 texels, 0.88
 * at 16, 0.95 at 32, 0.97 at 64, 1.10 at 1, where the cache holds them all.
 * Fewer than 8 gathers in its loops, or a workgroup under a SIMD group: not
 * measured, left alone. HK_PERFTEST=nogathercap turns it off.
 */
static inline unsigned
hk_gather_cap(struct hk_device *dev, const struct agx_shader_info *info)
{
   if (dev->dev.params.gpu_generation < 15 || HK_PERF(dev, NOGATHERCAP) ||
       info->stage != MESA_SHADER_COMPUTE || info->uses_ray_unit ||
       info->loop_gathers < 8 ||
       info->workgroup_size[0] * info->workgroup_size[1] *
             info->workgroup_size[2] < 32)
      return 0;

   return 512;
}
