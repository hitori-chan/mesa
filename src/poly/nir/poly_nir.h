/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "poly/geometry.h"
#include "nir.h"
#include "nir_xfb_info.h"
#include "shader_enums.h"

struct nir_def *poly_load_per_vertex_input(struct nir_builder *b,
                                           nir_intrinsic_instr *intr,
                                           struct nir_def *vertex);

nir_def *poly_nir_load_vertex_id(struct nir_builder *b, nir_def *id);

bool poly_nir_lower_sw_vs(struct nir_shader *s);

bool poly_nir_lower_vs_before_gs(struct nir_shader *vs);

struct poly_gs_info {
   /* Output primitive mode for geometry shaders */
   enum mesa_prim mode;

   /* Number of words per primitive in the count buffer */
   unsigned count_words;

   /* Per-input primitive stride of the output index buffer */
   unsigned max_indices;

   /* Whether the GS includes transform feedback at a compile-time level */
   bool xfb;

   /* Whether a prefix sum is required on the count outputs. Implies xfb */
   bool prefix_sum;

   /* Whether the GS writes to a stream other than stream #0 */
   bool multistream;

   /* Shape of the rasterization draw, named by the instance ID */
   enum poly_gs_shape shape;

   /* Static topology used if shape = POLY_GS_SHAPE_STATIC_INDEXED */
   uint8_t topology[64];
};

/* Internal varyings written by the conservative rasterization shader for a
 * fragment-side test: the triangle's bounding box and its three edge functions
 * in pixels, both linear. Tessellation levels never reach a fragment shader.
 */
#define POLY_VARYING_SLOT_CONSERVATIVE_BOX   VARYING_SLOT_TESS_LEVEL_OUTER
#define POLY_VARYING_SLOT_CONSERVATIVE_EDGES VARYING_SLOT_TESS_LEVEL_INNER

/* poly_conservative_weights' results: poly_conservative_corner's "what" 0 to
 * 4, then whether the last vertex provokes
 */
#define POLY_CONSERVATIVE_WEIGHTS 6

void poly_conservative_weights(struct nir_builder *b, nir_def **pos,
                               nir_def *corner, nir_def *viewport,
                               nir_def **weights);

nir_def *poly_conservative_output(struct nir_builder *b, gl_varying_slot slot,
                                  nir_def **corners, nir_def *value,
                                  nir_def **weights,
                                  unsigned clip_distance_array_size);

void poly_conservative_store_test(struct nir_builder *b, nir_def **weights);

bool poly_nir_lower_gs(struct nir_shader *gs, struct nir_shader **gs_count,
                       struct nir_shader **gs_copy,
                       struct nir_shader **gs_copy_conservative,
                       struct nir_shader **pre_gs, struct poly_gs_info *info);

bool poly_nir_lower_tcs(struct nir_shader *tcs,
                        bool can_ignore_shader_out_barriers);
bool poly_nir_lower_tcs_any_workgroup(struct nir_shader *tcs);

/* What a control shader takes of the vertex shader's outputs when both are one
 * kernel (poly_nir_append_tcs), by the slot */
struct poly_tcs_inputs {
   /* Read by an invocation of its own vertex, in registers */
   uint64_t own;

   /* The components read of another vertex, in threadgroup memory */
   uint8_t shared[VARYING_SLOT_TESS_MAX];

   /* The threadgroup memory of a vertex */
   uint16_t stride_B;
};

bool poly_nir_can_append_tcs(struct nir_shader *vs, struct nir_shader *tcs);

bool poly_nir_lower_tcs_inputs(struct nir_shader *tcs,
                               struct poly_tcs_inputs *in);

bool poly_nir_append_tcs(struct nir_shader *vs, struct nir_shader *tcs,
                         const struct poly_tcs_inputs *in);

void poly_nir_tes_write_primitive_id(struct nir_shader *tes);
bool poly_nir_lower_tes(struct nir_shader *tes, bool to_hw_vs);
bool poly_nir_lower_tcs_hw_factors(struct nir_shader *tcs);
bool poly_nir_lower_tes_hw(struct nir_shader *tes);

uint64_t poly_tcs_per_vertex_outputs(const struct nir_shader *nir);

unsigned poly_tcs_output_stride(const struct nir_shader *nir);

bool poly_nir_lower_sysvals(struct nir_shader *nir);

struct poly_mesh_info {
   /* Slots of a mesh workgroup's output record, a vec4 per vertex or per
    * primitive each
    */
   uint64_t vertex_outputs;
   uint64_t primitive_outputs;

   /* Bytes per output record */
   uint32_t record_stride;

   uint16_t max_vertices;
   uint16_t max_primitives;

   /* Rasterized primitive: points, lines or triangles */
   uint8_t prim;
   uint8_t _pad;

   /* Task shader: payload bytes per task workgroup */
   uint16_t payload_size;

   /* Task shader: most mesh workgroups one task workgroup launches, UINT32_MAX
    * if not bounded at compile time
    */
   uint32_t max_launch;
};

bool poly_nir_lower_mesh(struct nir_shader *mesh, bool task, bool multiview,
                         struct nir_shader **rast,
                         struct nir_shader **rast_conservative,
                         struct poly_mesh_info *info);

bool poly_nir_lower_task(struct nir_shader *task, struct poly_mesh_info *info);

struct poly_passthrough_gs_key {
   /* Bit mask of outputs written by the VS/TES, to be passed through */
   uint64_t outputs;

   /* Type of each output varying written by the VS/TES */
   nir_alu_type output_types[NUM_TOTAL_VARYING_SLOTS];

   /* Number of components written for each output by the VS/TES */
   unsigned output_components[NUM_TOTAL_VARYING_SLOTS];

   /* Clip/cull sizes, implies clip/cull written in output */
   uint8_t clip_distance_array_size;
   uint8_t cull_distance_array_size;

   /* Transform feedback buffer strides */
   uint8_t xfb_stride[MAX_XFB_BUFFERS];

   /* Decomposed primitive */
   enum mesa_prim prim;

   /* Transform feedback info. Must use poly_passthrough_gs_key_size to get the
    * key size */
    nir_xfb_info xfb_info;
 };

static inline size_t
poly_passthrough_gs_key_size(uint16_t output_count)
{
   return (sizeof(struct poly_passthrough_gs_key) - sizeof(nir_xfb_info)) +
      nir_xfb_info_size(output_count);
}


void poly_nir_passthrough_gs(struct nir_builder *b, const void *key_);
