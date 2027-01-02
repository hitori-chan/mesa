/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include "asahi/layout/layout.h"

struct nir_shader;
struct nir_instr;
struct nir_builder;
struct nir_def;
struct nir_intrinsic_instr;
struct nir_tex_instr;
struct nir_cf_node;

/* A device load's or store's .base with this bit is its index's shift in bytes
 * (G15's, 0 to 4), without it in elements */
#define AGX_MEM_BYTE_SHIFT 8

/* and above its low four bits a constant offset in bytes, which G15 adds to the
 * base and the shifted index */
#define AGX_MEM_OFFSET(bytes)   ((bytes) << 4)
#define AGX_MEM_SHIFT_OF(base)  ((base) & 15)
#define AGX_MEM_OFFSET_OF(base) ((unsigned)(base) >> 4)

bool agx_nir_lower_address(struct nir_shader *shader, bool byte_index,
                           bool offsets, unsigned *nr_offsets);
bool agx_nir_lower_algebraic_late(struct nir_shader *shader);
bool agx_nir_cleanup_amul(struct nir_shader *shader);
bool agx_nir_fuse_lea(struct nir_shader *shader);
bool agx_nir_lower_lea(struct nir_shader *shader);
bool agx_nir_fuse_selects(struct nir_shader *shader);
bool agx_nir_hoist_selects(struct nir_shader *shader);
bool agx_nir_hoist_converts(struct nir_shader *shader);
bool agx_nir_fuse_algebraic_late(struct nir_shader *shader);
bool agx_nir_distribute_fmul(struct nir_shader *shader);
bool agx_nir_fence_images(struct nir_shader *shader);
bool agx_nir_lower_layer(struct nir_shader *s);
bool agx_nir_lower_clip_distance(struct nir_shader *s);
bool agx_nir_lower_subgroups(struct nir_shader *s, bool g15);
bool agx_nir_insert_yields(struct nir_shader *s);
bool agx_nir_opt_one_trip_loops(struct nir_shader *s, bool unroll_outer,
                                bool flagged, bool left_undef);
/* A phi source nothing reads past its edge (agx_nir_mark_unread_phis) */
#define AGX_NIR_UNREAD (1)
bool agx_nir_opt_unread_phis(struct nir_shader *s);
void agx_nir_mark_unread_phis(struct nir_shader *s);
bool agx_nir_unroll_shared_loops(struct nir_shader *s);
bool agx_nir_read_texels(struct nir_shader *s, bool soft_fault);
bool agx_nir_pair_unpacks(struct nir_shader *s);
bool agx_nir_opt_phi_mods(struct nir_shader *s);
bool agx_nir_scale_in_loops(struct nir_shader *s);
bool agx_nir_share_differences(struct nir_shader *s);
bool agx_nir_opt_records(struct nir_shader *s, unsigned *gain);
bool agx_nir_is_cold(const struct nir_cf_node *node);
bool agx_nir_remake_cold(struct nir_shader *s);
unsigned agx_nir_count_cold(struct nir_shader *s);
bool agx_nir_opt_turns(struct nir_shader *s);
bool agx_folds_when_alone(const struct nir_def *def);
bool agx_nir_remake_past_rays(struct nir_shader *s, unsigned least,
                              unsigned *held, unsigned *left);
bool agx_nir_unswitch_loops(struct nir_shader *s);

/* agx_nir_unswitch_loops.c, for agx_nir_opt_records too */
struct nir_function_impl;
struct nir_loop;
struct hash_table;
/* The most instructions a loop may hold to be made two */
#define AGX_MAX_VERSIONED_INSTRS 1024
bool agx_nir_can_version_loop(struct nir_loop *loop, unsigned most,
                              unsigned *size, unsigned *pass);
struct nir_loop *agx_nir_version_loop(struct nir_function_impl *impl,
                                      struct nir_loop *loop,
                                      struct nir_def *flag,
                                      struct hash_table *map);
unsigned agx_nir_unswitch_gain(struct nir_function_impl *impl,
                               struct nir_loop *loop);
bool agx_nir_lower_group_ids(struct nir_shader *s);
bool agx_nir_branch_selects(struct nir_shader *s);
bool agx_nir_join_compares(struct nir_shader *s);
bool agx_nir_lower_dot8(struct nir_shader *s);
bool agx_nir_lower_sad(struct nir_shader *s);
bool agx_nir_split_shared_bytes(struct nir_shader *s, unsigned max_size);
bool agx_nir_hoist_join_reads(struct nir_shader *s);
bool agx_nir_hoist_tested_reads(struct nir_shader *s, unsigned *reads);
bool agx_nir_hoist_lane_reads(struct nir_shader *s);
bool agx_nir_scale_linear(struct nir_shader *s);
bool agx_nir_lower_fminmax(struct nir_shader *s);
bool agx_nir_lower_tile_raw(struct nir_shader *s, unsigned nr_samples);
void agx_optimize_nir(struct nir_shader *nir, bool soft_fault,
                      uint16_t *preamble_size, uint8_t *ts_count,
                      uint8_t *ss_count, bool g15, bool agrees, bool rt_kernel,
                      bool *ahead, unsigned *records, unsigned *mem_offsets,
                      unsigned *tested);
struct nir_def *agx_nir_unpack_isa_format(struct nir_builder *b,
                                          struct nir_def *raw,
                                          enum ail_isa_format format,
                                          unsigned n);

bool agx_nir_lower_texture_early(struct nir_shader *s, bool support_lod_bias);
bool agx_nir_lower_texture(struct nir_shader *s);
bool agx_nir_lower_texture_gen(struct nir_shader *s, bool g15);
bool agx_nir_lower_cube_g15(struct nir_shader *s);
bool agx_nir_lower_branch_lod_g15(struct nir_shader *s);
bool agx_nir_opt_position_derivs(struct nir_shader *s);
struct nir_def *agx_nir_table_entry_g15(struct nir_builder *b,
                                        struct nir_def *offset_B, unsigned add);
void agx_nir_lower_image_load_g15(struct nir_builder *b,
                                  struct nir_intrinsic_instr *intr,
                                  struct nir_def *sampler);
bool agx_nir_lower_multisampled_image_store(struct nir_shader *s, bool g15);
bool agx_nir_needs_texture_crawl(struct nir_instr *instr);
