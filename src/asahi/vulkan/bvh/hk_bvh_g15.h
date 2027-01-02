/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* G15's acceleration structures: the ray-intersection unit's BVH format,
 * generation 1, as Metal's builder writes it. 64-byte blocks: block 0 the
 * root node, blocks 1 and 2 the structure's fields, then the inner nodes and
 * the leaf entries from block 3, then Metal's header (0xb8 bytes). The unit
 * takes a structure 16 KiB aligned (Metal's builds are; one at a heap offset
 * of 0x1000 was refused): Honeykrisp's header (hk_bvh_header, what the
 * copies, the queries and the builder's bounds read use) stays at the
 * structure's address, the unit's words (hk_g15_unit) after it, and the tree
 * starts at the next 16 KiB boundary after them (hk_g15_tree). An inner node
 * is eight 64-bit words: bits
 * 63-22 of word i child i's box, seven bits a bound on a grid from the node's
 * origin; bits 21-0 of the eight the node's header (the origin, the scale
 * exponents, the child base B, the inner and leaf child counts, the leaf
 * type). A node's inner children are blocks B to B + a - 1, its leaf entries
 * the blocks after. Two triangles that share an edge are a quad leaf, a
 * lone one a quad leaf with its third vertex repeated and both IDs its own;
 * a box is a 48-byte entry, a node's packed from its first leaf block.
 */

#ifndef HK_BVH_G15_H
#define HK_BVH_G15_H

#include "hk_bvh_defines.h"

#define HK_G15_BLOCK       64
#define HK_G15_FIRST_BLOCK 3
#define HK_G15_FANOUT      8
#define HK_G15_HEADER_SIZE 0xb8
/* its room in a structure, whose size is a multiple of a copy's 16 bytes */
#define HK_G15_HEADER_ROOM 0xc0
#define HK_G15_ALIGN       16384

/* After Honeykrisp's header, the ray unit's words: the structure's slot in
 * the device's BVH heap, 0 for none (intersect_ray's and update_bvh's B), and
 * the heap's address (their A). The build and the copies write them and the
 * slot's entry in the heap, {the tree's address, 0}; a query reads them, and
 * an instance leaf holds its bottom level's slot. The entry is there before
 * the build too, from when the application has the structure's address
 * (hk_ray_heap_entry): a top level may be deserialized before its bottom
 * levels, which it finds by their trees' addresses in the heap. After the
 * slots' entries the heap holds the slots ever taken, the search's bound.
 */
#define HK_G15_HEAP_SLOTS 131072
struct hk_g15_unit {
   uint32_t slot;
   uint32_t pad;
   uint64_t heap;
};

#define HK_G15_UNIT   64
#define HK_G15_PREFIX 128

/* Where the tree of the structure at va starts, past the two headers */
#define hk_g15_tree(va)                                                        \
   (((va) + HK_G15_PREFIX + HK_G15_ALIGN - 1) / HK_G15_ALIGN * HK_G15_ALIGN)

/* The bytes a structure needs beyond its tree, wherever it is placed: the
 * headers and the alignment
 */
#define HK_G15_PAD (HK_G15_PREFIX + HK_G15_ALIGN)

/* G15's ray-unit SCS in Metal's layout (spec agx-g15c/ray-tracing.md, SCS
 * memory): 96 cliques of 32 rays; the traversal stacks from 0x58000, 8 bytes
 * an entry, then the driver payload, the per-ray record (DriverData). 232
 * entries are Metal's with one instance level, as the replays ran (Run 1,
 * #706): 112 a tree, 2 the instance, rounded up to 8. An inner child still to
 * visit takes one and a leaf none: a walk of a bottom level that keeps more
 * than 230 loses hits, with no sign of it (Metal's 112 are 16 levels of 7,
 * inferred; no builder here keeps to that). The record is Metal's 92 bytes,
 * the candidates' segment of our own (HK_RAY_HITS), then the payload's
 * (HK_RAY_PAYLOAD), 892 bytes a ray.
 */
#define HK_RAY_CLIQUES     96
#define HK_RAY_DEPTH       232
#define HK_RAY_DRIVER_DATA                                                     \
   (92 + HK_RAY_HIT_SLOTS * 4 * 8 + HK_RAY_PAYLOAD_WORDS * 4)
#define HK_RAY_STACKS      0x58000
#define HK_RAY_RECORDS                                                         \
   (HK_RAY_STACKS + 8 * HK_RAY_DEPTH * HK_RAY_CLIQUES * 32)
/* The packed layout word: the depth, the instance levels, the cliques; the
 * user payload, the driver payload's bytes a ray
 */
#define HK_RAY_LAYOUT_LO   (HK_RAY_DEPTH | 1 << 16 | HK_RAY_CLIQUES << 24)
#define HK_RAY_LAYOUT_HI   (HK_RAY_DRIVER_DATA << 16)

/* SCS addresses: DriverParameters, the rays (32 bytes a slot) and their
 * object-space copies, and the record's segments (each a clique's 32 lanes
 * together)
 */
#define HK_RAY_PARAMS      0x6000
#define HK_RAY_RAYS        0x8000
#define HK_RAY_OBJECT      0x20000
#define HK_RAY_HEADER      0x000
#define HK_RAY_COMMITTED   0x100
#define HK_RAY_TRIANGLE    0x200
#define HK_RAY_INSTANCE    0x780
#define HK_RAY_LEAF        0xA00

/* The candidate path: the hits the quad and box programs find on
 * non-opaque triangles and on boxes, kept in the record as Metal's query
 * keeps them in RayQueryCandidates (agx.commit_parallel.triangle, the
 * runtime library: the count in its metadata word, the ray handed back,
 * code 3, once the count + 8 passes the compiler's capacity): each program
 * appends its hits and the walk goes on; once more than eight wait, the next
 * group could overflow, so the ray is handed back (CommittedCommon bit 62,
 * as the unit's own request for it). A group adds HK_RAY_HIT_GROUP at most:
 * a node's eight leaf children, each a quad of two triangles a ray may both
 * hit (Metal's eight are a triangle a leaf, inferred): the slots are the
 * eight kept and a group's sixteen (with sixteen slots, a group with more
 * hits than the slots left lost the rest: dEQP-VK.ray_query.stress's
 * stacked triangles, inferred). The issuing kernel hands each hit to the
 * shader as a candidate, as tested, and resumes the walk, or, the walk
 * over, hands on what is left. 24 hits a ray, four 8-byte rows each, a
 * lane's 8 bytes on: hit j's row r at HK_RAY_HITS + 0x400 j + 0x100 r:
 * t and u; v and the primitive ID; the geometry ID with bit 31 a triangle's
 * front facing or a box's opacity, and the leaf's low word with the
 * triangle in bit 0 (bit 1 a box); the instance leaf's low word, and the
 * leaf's bits 47:32 with the instance leaf's in 31:16. Their count is the
 * word at 0x600 (Metal's IntersectionFunctionBufferUserData, which our
 * programs leave unused).
 */
#define HK_RAY_HB_META     0x600

/* A pipeline trace's state for its user slot's program (hk_ray_user_quad),
 * in Metal's IntersectionFunctionBufferData, which the unit and the driver
 * programs leave unused: a lane's 8 bytes, the root descriptor table's
 * address (bits 47:0), the trace's SBT record offset in 51:48 and stride in
 * 55:52 (Vulkan's four bits each)
 */
#define HK_RAY_USER_DATA   0x500
#define HK_RAY_HIT_GROUP   16
#define HK_RAY_HIT_SLOTS   (8 + HK_RAY_HIT_GROUP)
#define HK_RAY_HITS        (92 * 32)
#define HK_RAY_HIT_ROW     0x100
#define HK_RAY_HIT_STRIDE  (4 * HK_RAY_HIT_ROW)

/* A pipeline trace's payload for its user slot's program, as Metal's
 * air.payload is a pointer into SCS UserData (AGCLLVMUserIntersectionShader,
 * spec ray-tracing.md): the words the program touches, which the issuing
 * kernel copies in before the walk and back after it; 32-bit word w of a
 * lane at HK_RAY_PAYLOAD + 0x80 w + 4 lane, after the candidates' rows
 */
#define HK_RAY_PAYLOAD_WORDS 8
#define HK_RAY_PAYLOAD       ((92 + HK_RAY_HIT_SLOTS * 4 * 8) * 32)

/* The committed triangle's quad leaf, for its vertex positions: the address's
 * low word with the triangle in bit 0 (a leaf is 64-byte aligned), and bits
 * 47:32. Each commit writes them, the quad programs' and the kernel's
 * confirm, in two 4-byte segments the unit and our programs leave unused
 * (Metal's IntersectionFunctionBufferCommittedFunctionId and
 * CommittedCurveData, which its own commit programs write), a lane's 4
 * bytes on.
 */
#define HK_RAY_PRIM_LO     0x700
#define HK_RAY_PRIM_HI     0x380

/* The levels of the 8-wide tree that take a dispatch each in a large build;
 * one workgroup encodes those under them, however many (HK_G15_TAIL). There is
 * no bound to dispatch: a node opens its largest child, so beside boxes each
 * smaller than the last it takes one level of the binary tree, of which an
 * LBVH over 64-bit Morton codes has up to 63 + log2(n) and H-PLOC any number.
 */
#define HK_G15_LEVELS 24

/* hk_encode_g15_args::level past the dispatched levels: those under them, and
 * the pass that writes the leaves, block 1 and the headers
 */
#define HK_G15_TAIL HK_G15_LEVELS
#define HK_G15_LAST (HK_G15_LEVELS + 1)

/* The blocks from HK_G15_FIRST_BLOCK that the inner nodes but the root and the
 * leaf entries of n leaves take at most
 */
#define HK_G15_TREE_BLOCKS(n) (2 * (n))
#define HK_G15_INST_BLOCKS(n) (3 * (n) + 1)

/* An instance structure of n leaves keeps the object-to-world transforms
 * (48 bytes an instance, by columns) and the instance map (16 bytes an
 * instance) after the most blocks its tree can take (every leaf entry two
 * blocks), then Metal's header, then our own list of the instances' bottom
 * levels (hk_g15_bottom), past the end that block 1 gives, for serialization
 */
#define HK_G15_INST_TRANSFORMS(n)                                              \
   ((HK_G15_FIRST_BLOCK + HK_G15_INST_BLOCKS(n)) * HK_G15_BLOCK)
#define HK_G15_INST_MAP(n)        (HK_G15_INST_TRANSFORMS(n) + 48 * (n))
#define HK_G15_INST_HEADER(n)                                                  \
   ((HK_G15_INST_MAP(n) + 16 * (n) + HK_G15_BLOCK - 1) / HK_G15_BLOCK *        \
    HK_G15_BLOCK)
#define HK_G15_INST_BOTTOMS(n) (HK_G15_INST_HEADER(n) + HK_G15_HEADER_ROOM)

/* An instance with a leaf, in the order the encoder wrote the leaves: its
 * bottom level's address as the application knows it (the leaf has the tree's
 * alone, 16 KiB aligned) and its leaf's offset in the tree
 */
struct hk_g15_bottom {
   uint64_t structure;
   uint32_t leaf;
   uint32_t pad;
};

/* The least of a tree an instance takes */
#define HK_G15_INST_BYTES (3 * HK_G15_BLOCK + 48 + 16 + 16)

/* Leaf entry types (the entry's first byte, also the node's word 7 bits
 * 15-8 when all its leaf entries share it)
 */
#define HK_G15_LEAF_QUAD_OPAQUE 0x48
#define HK_G15_LEAF_QUAD        0x50
#define HK_G15_LEAF_NONE        0x1f
#define HK_G15_LEAF_MIXED       0x5f
#define HK_G15_LEAF_BOX         0x18
#define HK_G15_LEAF_INSTANCE    0x1a

/* An instance leaf's bottom-level tree, its address (the leaf's word 1 is the
 * bottom level's slot)
 */
#define HK_G15_INST_TREE 0x58

/* Block 1 (0x40 to 0xbf) */
/* 0x0100f032 | leaves << 28 (generation 1; 0 boxes, 2 quads, 8 instances),
 * byte 0x47 8
 */
#define HK_G15_B1_ID              0x40
#define HK_G15_B1_ID_QUADS_LO     0x2100f032u
#define HK_G15_B1_ID_QUADS_HI     0x08000000u
#define HK_G15_B1_ID_INSTANCES_LO 0x8100f032u
#define HK_G15_B1_ID_BOXES_LO     0x0100f032u
#define HK_G15_B1_END             0x48 /* the header + 0xb8 */
#define HK_G15_B1_BOUNDS          0x50
#define HK_G15_B1_TRANSFORMS      0x68
#define HK_G15_B1_HEADER          0x70
#define HK_G15_B1_REFIT           0x78
#define HK_G15_B1_INSTANCES       0x80
#define HK_G15_B1_OFFSET_88       0x88
#define HK_G15_B1_VA              0x90
#define HK_G15_B1_OFFSET_98       0x98

/* The encoder's state, in the build's encode scratch: the next free block,
 * the inner nodes written, the deepest level reached, the leaf entries
 * recorded (a top level's hk_g15_bottoms), then each level's task count
 * (level l's at l % HK_G15_LEVELS, cleared before the level above it runs)
 * and a large build's indirect dispatches, the tail's the last; the tasks and
 * the records follow (HK_G15_TASK_SCRATCH).
 *
 * A builder's tree fits in the structure's blocks, its leaves' records and a
 * level's tasks. One that does not is none, so a scratch overwritten while the
 * structure was built (a node under itself has no end): the node that would
 * pass a bound writes nothing, sets cut and, in the next level's count,
 * HK_G15_CUT, which ends the levels; the structure is then an empty one.
 */
struct hk_g15_encode_state {
   uint32_t blocks;
   uint32_t nodes;
   uint32_t depth;
   uint32_t leaves;
   uint32_t cut;
   uint32_t count[HK_G15_LEVELS];
   uint32_t dispatch[HK_G15_TAIL + 1][3];
};

#define HK_G15_CUT 0x80000000u

/* An inner node to write: the block it goes to, its parent link
 * (hk_g15_refit_node) and its IR node's two children, which its parent read
 * while opening
 */
struct hk_g15_task {
   uint32_t block;
   uint32_t parent;
   uint32_t child[2];
};

/* A leaf entry to write: its byte in the tree, its IR leaf */
struct hk_g15_leaf_record {
   uint32_t at;
   uint32_t ir_offset;
};

/* A level's tasks are in one of two regions, by the level's parity, so that a
 * task is read beside the level's count and not after the counts before it;
 * each holds the most inner nodes that n leaves take. The leaf records follow.
 */
#define HK_G15_TASK_NODES(n)   HK_G15_REFIT_NODES(n)
#define HK_G15_TASK_RECORDS(n) (2 * HK_G15_TASK_NODES(n) * 16)
#define HK_G15_TASK_SCRATCH(n) (HK_G15_TASK_RECORDS(n) + (n) * 8)

struct hk_encode_g15_args {
   VOID_REF intermediate_bvh;
   /* Honeykrisp's header, at the structure's address */
   REF(hk_bvh_header) output_header;
   /* the tree, hk_g15_tree(the structure's address) */
   VOID_REF output_bvh;
   REF(vk_ir_header) header;
   VOID_REF state;
   VOID_REF tasks;
   uint32_t leaf_node_count;
   uint32_t geometry_type;
   /* the level, HK_G15_TAIL or HK_G15_LAST */
   uint32_t level;
   /* the builder's VK_BUILD_FLAG_*: with HAS_QUADS each IR leaf is followed
    * by its pair (vk_ir_triangle_node_quad)
    */
   uint32_t build_flags;
   /* the structure's hk_g15_unit */
   uint64_t heap;
   uint32_t slot;
   /* a bottom level built with ALLOW_UPDATE: the refit's node table */
   uint32_t updatable;
};

/* A build of HK_G15_GROUP_BOUND leaves or fewer is encoded whole by one
 * workgroup of HK_G15_GROUP_SIZE invocations, its levels apart by the
 * workgroup's barriers: every such build of a batch a workgroup of one
 * dispatch (encode_g15.comp under HK_G15_ONE_GROUP), as Metal builds its
 * small structures in one dispatch (encodeBuildSmallBVHs, about 2,048
 * primitives, inferred). Past it a build takes a dispatch a level, each
 * after a pipeline barrier, its nodes over every core: one workgroup on one
 * core made Cyberpunk 2077's frame 1.7 ms longer (1.2 %) with its larger
 * builds (its top level about 17,800 instances) one group's up to 65,536
 * leaves. The one-group path holds up to HK_G15_GROUP_LEAVES.
 */
#define HK_G15_GROUP_SIZE   256
#define HK_G15_GROUP_BOUND  4096
#define HK_G15_GROUP_LEAVES 65536

struct hk_encode_g15_group_args {
   /* the builds' hk_encode_g15_args, workgroup i's at i */
   VOID_REF builds;
};

/* A copy: the structures' addresses, Honeykrisp's headers, and the
 * destination's hk_g15_unit. A serialized structure is the common header
 * (vk_accel_struct_serialization_header), the bottom levels' addresses, then
 * Honeykrisp's header and the tree without the alignment before it. To
 * deserialize one takes two passes, the bytes and then the instance leaves,
 * which point at the bottom levels in the serialized list.
 */
#define HK_COPY_G15_CLONE       0
#define HK_COPY_G15_SERIALIZE   1
#define HK_COPY_G15_DESERIALIZE 2
#define HK_COPY_G15_BOTTOMS     3

struct hk_copy_g15_args {
   VOID_REF src;
   VOID_REF dst;
   uint64_t heap;
   uint32_t slot;
   uint32_t mode;
   /* the serialized header's two UUIDs */
   uint32_t uuid[8];
};

/* An updatable bottom level's refit (refit_g15.comp). The build keeps a
 * table of its inner nodes from block HK_G15_FIRST_BLOCK (block 1's
 * HK_G15_B1_REFIT points at it), in the order the encoder wrote them
 * (Metal's header's inner-node count of them): each node's block and its
 * parent link, the parent's index << 3 | the node's slot in it, or
 * 0xffffffff for the root. Its blocks are taken before the tree's, from the
 * bound below: a node of the encoder's has eight children or only leaves, at
 * least two, so n leaves take at most (4 n - 1) / 7 nodes. A structure built
 * without ALLOW_UPDATE has no table, byte for byte as before.
 */
struct hk_g15_refit_node {
   uint32_t block;
   uint32_t parent;
};

#define HK_G15_REFIT_NODES(n) ((2 * (n)) / 3 + 2)
#define HK_G15_REFIT_BLOCKS(n)                                                 \
   ((HK_G15_REFIT_NODES(n) * 8 + HK_G15_BLOCK - 1) / HK_G15_BLOCK)

/* The update scratch: a counter a node of the table, of the arrivals it
 * has had (its inner children's and its own leaves' invocation), then each
 * node's eight children's float boxes, node i's at the bound's counters +
 * 8 i
 */
#define HK_G15_REFIT_SCRATCH(n) (HK_G15_REFIT_NODES(n) * (4 + 8 * 24))

/* An update to refit: the structure (Honeykrisp's header, after the
 * preparation's copy when the source is another), its update scratch, the
 * geometries' vk_bvh_geometry_data by geometry index, the geometry type, its
 * first workgroup in the dispatch (an invocation a node of the table) and
 * the table's bound, HK_G15_REFIT_NODES(the leaves)
 */
struct hk_refit_g15 {
   VOID_REF dst;
   VOID_REF scratch;
   VOID_REF geometries;
   uint32_t geometry_type;
   uint32_t first_group;
   uint32_t node_bound;
   uint32_t pad;
};

#ifdef VULKAN
TYPE(hk_g15_encode_state, 4);
TYPE(hk_g15_task, 4);
TYPE(hk_g15_leaf_record, 4);
TYPE(hk_g15_refit_node, 4);
TYPE(hk_refit_g15, 8);
TYPE(hk_g15_unit, 8);
TYPE(hk_encode_g15_args, 8);
TYPE(hk_g15_bottom, 8);
#endif

#endif
