/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 *
 * From lavapipe's lvp_acceleration_structure.h.
 */

/* Honeykrisp's acceleration structures, shared by the encode shader and the
 * driver. A binary tree in lavapipe's node layout, walked in software by
 * hk_nir_ray_tracing.c: the header, the box nodes (the root first), then the
 * leaves, padded to a box node's size, since the walk loads 56 bytes of every
 * node. A node reference is the node's byte offset from the header with its
 * type (hk_bvh_node_*) in the low two bits, so a structure is position
 * independent: a copy or compaction is a copy of its bytes.
 */

#ifndef HK_BVH_DEFINES_H
#define HK_BVH_DEFINES_H

#ifdef VULKAN
#define VK_UUID_SIZE 16
#else
#include <vulkan/vulkan.h>
#endif

#include "vk_bvh_defines.h"

#define HK_GEOMETRY_OPAQUE (1u << 31)

#define HK_INSTANCE_FORCE_OPAQUE                 (1u << 31)
#define HK_INSTANCE_NO_FORCE_NOT_OPAQUE          (1u << 30)
#define HK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE (1u << 29)
#define HK_INSTANCE_TRIANGLE_FLIP_FACING         (1u << 28)

#define hk_bvh_node_triangle 0
#define hk_bvh_node_internal 1
#define hk_bvh_node_instance 2
#define hk_bvh_node_aabb     3

/* 48 bytes */
struct hk_bvh_triangle_node {
   float coords[3][3];
   uint32_t padding;
   uint32_t primitive_id;
   /* flags in the upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 32 bytes */
struct hk_bvh_aabb_node {
   vk_aabb bounds;
   uint32_t primitive_id;
   /* flags in the upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 120 bytes */
struct hk_bvh_instance_node {
   /* the bottom level's header; its root is at HK_BVH_ROOT_NODE */
   uint64_t bvh_ptr;
   /* lower 24 bits the custom instance index, upper 8 bits the visibility mask */
   uint32_t custom_instance_and_mask;
   /* lower 24 bits the SBT offset, upper 8 bits VkGeometryInstanceFlagsKHR */
   uint32_t sbt_offset_and_flags;
   mat3x4 wto_matrix;
   uint32_t padding;
   uint32_t instance_id;
   /* the object-to-world matrix, transposed from the instance's transform */
   mat3x4 otw_matrix;
};

/* 56 bytes; a child is HK_BVH_INVALID_NODE when absent */
struct hk_bvh_box_node {
   vk_aabb bounds[2];
   uint32_t children[2];
};

/* 64 bytes */
struct hk_bvh_header {
   vk_aabb bounds;
   uint64_t compacted_size;
   uint64_t serialization_size;
   uint64_t instance_count;
   uint32_t leaf_nodes_offset;
   /* a copy's workgroups (HK_COPY_WORKGROUP words each over compacted_size),
    * a VkDispatchIndirectCommand: the host never knows the size
    */
   uint32_t copy_dispatch_size[3];
};


/* The root box node is the first node after the header; an empty structure's
 * has no child.
 */
#define HK_BVH_ROOT_NODE_OFFSET 64
#define HK_BVH_ROOT_NODE        (HK_BVH_ROOT_NODE_OFFSET | hk_bvh_node_internal)
#define HK_BVH_INVALID_NODE     0xFFFFFFFF

/* The walk loads this much of every node: a box node. */
#define HK_BVH_NODE_PREFETCH_SIZE 56

/* The walk's stack, for both levels: the farther children not yet walked, at
 * most one a level of the path. Neither builder bounds a tree's depth under
 * it (LBVH's over 64-bit Morton codes, ties broken by index, is at most
 * 63 + log2(n) deep, H-PLOC's has no bound); a push past the end is clamped
 * into it (hk_build_push_stack). No tree is flattened.
 */
#define HK_BVH_STACK_SIZE 128

struct hk_encode_args {
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   REF(vk_ir_header) header;
   /* the structure's size, hk_get_as_size's */
   uint64_t size;
   uint32_t leaf_node_count;
   uint32_t geometry_type;
   /* built to be updated: the parent links written (HK_BVH_PARENTS) */
   uint32_t updatable;
   uint32_t padding;
};

/* An updatable structure (a bottom level built with ALLOW_UPDATE) keeps each
 * node's parent after the walk's pad, 32 bits a node: leaf i's at i, box i's
 * at the leaf count plus i, the parent box's index shifted left once with
 * the node's slot in it (bit 0), the root's HK_BVH_INVALID_NODE. A refit
 * (refit.comp) climbs them from the leaves. Its builds take every primitive
 * (the builder's ALWAYS_ACTIVE), so a structure of n leaves has
 * max(n, 2) - 1 boxes, by either builder.
 */
#define HK_BVH_PARENTS(leaf_nodes_offset, leaf_count, leaf_size)               \
   ((leaf_nodes_offset) + (leaf_count) * (leaf_size) + HK_BVH_NODE_PREFETCH_SIZE)

/* A refit's workgroup, one leaf an invocation */
#define HK_REFIT_WORKGROUP 64

/* A refit's geometry: its primitives are leaves first_id (the geometry
 * data's) on, their workgroups first_group on in the batch's one dispatch.
 * The update scratch holds a counter a box (the children that reached it)
 * and then each box's two children's boxes, unwidened.
 */
struct hk_refit_geometry {
   vk_bvh_geometry_data geom;
   VOID_REF src;
   VOID_REF dst;
   VOID_REF scratch;
   uint32_t leaf_node_count;
   uint32_t first_group;
   uint32_t primitive_count;
   uint32_t padding;
};

/* A refit's preparation (refit.comp under HK_REFIT_INIT), one dispatch for
 * the batch's updates: each update's counters cleared, and an update to
 * another structure given what the refit does not write, the header (and an
 * empty structure's root) and the parent links, as words: word i of the
 * update's run is counter i, head word i, then parent link i - head_words.
 */
struct hk_refit_init {
   VOID_REF src;
   VOID_REF dst;
   VOID_REF scratch;
   uint32_t counters;
   /* words copied from the structure's start, 0 in place */
   uint32_t head_words;
   /* the parent links' offset, and their words copied (0 in place) */
   uint32_t parents;
   uint32_t parent_words;
   uint32_t first_group;
   /* the run's words, the larger of the counters and the copy's */
   uint32_t words;
};

struct hk_refit_args {
   /* the batch's hk_refit_geometry (hk_refit_init under HK_REFIT_INIT), by
    * first_group
    */
   VOID_REF geometries;
   uint32_t count;
   uint32_t padding;
};

#ifdef VULKAN
TYPE(hk_bvh_header, 8);
TYPE(hk_bvh_box_node, 4);
TYPE(hk_bvh_triangle_node, 4);
TYPE(hk_bvh_aabb_node, 4);
TYPE(hk_bvh_instance_node, 8);
TYPE(hk_refit_geometry, 8);
TYPE(hk_refit_init, 8);

#define HK_FLT_EPSILON 1.1920928955078125e-7

/* A child's box in its parent, widened a little for watertightness
 * (lavapipe's): the encoder's and the refit's
 */
vk_aabb
hk_bvh_widen(vk_aabb box)
{
   box.min -= max(abs(box.min), vec3(1.0)) * HK_FLT_EPSILON;
   box.max += max(abs(box.max), vec3(1.0)) * HK_FLT_EPSILON;
   return box;
}
#endif

#define HK_COPY_MODE_SERIALIZE   0
#define HK_COPY_MODE_DESERIALIZE 1
#define HK_COPY_MODE_COPY        2

/* copy.comp's workgroup, one 32-bit word an invocation */
#define HK_COPY_WORKGROUP 64

/* A serialized structure is the common header (the driver's and the format's
 * UUIDs, the sizes, the instance count), the instances' bottom-level
 * pointers, then the structure's bytes.
 */
struct hk_copy_args {
   VOID_REF src;
   VOID_REF dst;
   /* the serialized header's two UUIDs */
   uint32_t uuid[8];
   uint32_t mode;
   uint32_t padding;
};

#endif
