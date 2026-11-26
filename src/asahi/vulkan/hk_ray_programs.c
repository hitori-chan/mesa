/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* G15's ray-unit driver programs, which the unit starts at a leaf (spec
 * agx-g15c/ray-tracing-programs.md), built in NIR and compiled once a device
 * as ray programs (agx_shader_key.ray_program): r0-r63, no uniforms, no
 * stack. A program's lanes are candidate leaves, up to four of one ray
 * together, the ray's first lane the group's index 0. It answers each ray
 * with one word in its token's SCS memory and ends with barrier 2312, then
 * stop (the compiler's).
 *
 * The record and the rays are in Metal's layout, as the issuing kernel lays
 * them out (hk_nir_lower_ray_queries.c, rq_unit_query).
 */

#include <float.h>

#include "asahi/compiler/agx_compile.h"
#include "bvh/hk_bvh_g15.h"
#include "hk_device.h"
#include "hk_nir_ray_tracing.h"
#include "util/os_misc.h"

/* The candidate path, the default; HK_HWRT_CAND=0 the opaque path
 * (hk_nir_ray_tracing.h)
 */
bool
hk_hwrt_cand(void)
{
   static int cand = -1;
   if (cand < 0) {
      const char *v = os_get_option("HK_HWRT_CAND");
      cand = !v || atoi(v);
   }
   return cand;
}

/* Ray-tracing pipelines' traces as ray queries under hwrt, HK_HWRT_PIPE
 * set the choice (hk_nir_ray_tracing.h)
 */
bool
hk_hwrt_pipe(bool hwrt)
{
   static int pipe = -2;
   if (pipe == -2) {
      const char *v = os_get_option("HK_HWRT_PIPE");
      pipe = v ? !!atoi(v) : -1;
   }
   return pipe < 0 ? hwrt : pipe;
}

/* HK_HWRT_ELECT=1 (hk_nir_ray_tracing.h) */
bool
hk_hwrt_elect(void)
{
   static int elect = -1;
   if (elect < 0)
      elect = os_get_option("HK_HWRT_ELECT") && atoi(os_get_option("HK_HWRT_ELECT"));
   return elect;
}

/* A program's inputs: the token's SCS memory (sr104 x 512), the lane (sr2),
 * the lane's count and index in its ray's group (token + 2 lane), the
 * leaves' address bits 47:32 and in 31:16 the unit's request for the ray
 * back (token + 0xC4), and the ray's slot (sr105 11:0; 16:12 the copy the
 * walk is on, which Apple's programs never read: each knows its variant's)
 */
struct hk_rp {
   nir_def *token;
   nir_def *lane;
   nir_def *count;
   nir_def *index;
   nir_def *word;
   nir_def *vrid;
   nir_def *rec;
   nir_def *rl;
};

/* [tr] HK_HWRT_CAND_PROG (hk_nir_ray_tracing.h) */
bool
hk_hwrt_cand_prog(unsigned bit)
{
   const char *v = os_get_option("HK_HWRT_CAND_PROG");
   return v ? (atoi(v) >> bit) & 1 : hk_hwrt_cand();
}

/* [tr] HK_HWRT_CANDX (hk_nir_ray_tracing.h) */
bool
hk_hwrt_candx(unsigned bit)
{
   const char *v = os_get_option("HK_HWRT_CANDX");
   return v && ((strtoul(v, NULL, 0) >> bit) & 1);
}

/* [tr] HK_HWRT_HIST (hk_nir_ray_tracing.h) */
uint64_t hk_hwrt_hist_va;

/* [tr] HK_HWRT_TRACE: the program being built and the trace buffer's VA
 * (hk_ray_program_compile)
 */
static unsigned rp_trace_prog;
static uint64_t rp_trace_va;

/* [tr] the ray's record (its slot x 4 + its lane in the group) */
static nir_def *
rp_trace_at(nir_builder *b, struct hk_rp *p)
{
   nir_def *n = nir_iadd(b, nir_imul_imm(b, p->vrid, 4), nir_iand_imm(b, p->index, 3));
   return nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, n, 32)),
                       rp_trace_va + rp_trace_prog * HK_RAY_TRACE_PROG);
}

/* [tr] at the start, before a reply overwrites the token: the starts' count
 * and the program, sr105, the leaf's low word, the token's +0xC4 word;
 * sr104 and the lane, count and index
 */
static void
rp_trace_begin(nir_builder *b, struct hk_rp *p, nir_def *ci)
{
   if (!rp_trace_va)
      return;
   nir_def *at = rp_trace_at(b, p);
   nir_def *n = nir_load_global(b, 1, 32, at, .align_mul = 32);
   n = nir_ior_imm(b, nir_iadd_imm(b, nir_iand_imm(b, n, 0xffff), 1),
                   0x7e000000 | rp_trace_prog << 16);
   nir_def *lo = nir_load_scs_agx(
      b, 1, 32, nir_iadd(b, p->token, nir_imul_imm(b, p->lane, 4)), .base = 0x40);
   nir_store_global(b,
                    nir_vec4(b, n, nir_u2u32(b, nir_load_ray_pointer_agx(b)), lo,
                             p->word),
                    at, .align_mul = 32);
   nir_store_global(b,
                    nir_vec2(b, nir_u2u32(b, nir_load_ray_token_agx(b)),
                             nir_ior(b, p->lane, nir_ishl_imm(b, ci, 8))),
                    nir_iadd_imm(b, at, 16), .align_mul = 16);
}

/* [tr] at the end: the lane's reply (0 for none) and a word of the
 * program's
 */
static void
rp_trace_end(nir_builder *b, struct hk_rp *p, nir_def *reply, nir_def *extra)
{
   if (!rp_trace_va)
      return;
   nir_store_global(b, nir_vec2(b, reply, extra),
                    nir_iadd_imm(b, rp_trace_at(b, p), 24), .align_mul = 8);
}

static nir_def *rp_ray(nir_builder *b, struct hk_rp *p);

/* [tr] what the push read (HK_RAY_TRACE_PUSH2): the Header, InstanceData,
 * the world ray's tmax, the record's address. Nothing is built untraced: the
 * scs load would stay (build 4's push instruction for instruction)
 */
static void
rp_trace_push(nir_builder *b, struct hk_rp *p, nir_def *h, nir_def *inst,
              nir_def *rec8)
{
   if (!rp_trace_va)
      return;
   nir_def *tmax = nir_load_scs_agx(b, 1, 32, rp_ray(b, p), .base = 0x18);
   nir_def *n = nir_iadd(b, nir_imul_imm(b, p->vrid, 4), nir_iand_imm(b, p->index, 3));
   nir_def *at = nir_iadd_imm(b, nir_u2u64(b, nir_imul_imm(b, n, 16)),
                              rp_trace_va + HK_RAY_TRACE_PUSH2);
   nir_store_global(b, nir_vec4(b, h, inst, tmax, rec8), at, .align_mul = 16);
}

static struct hk_rp
rp_begin(nir_builder *b)
{
   struct hk_rp p;
   p.token = nir_imul_imm(b, nir_u2u32(b, nir_load_ray_token_agx(b)), 512);
   p.lane = nir_load_subgroup_invocation(b);

   nir_def *ci = nir_u2u32(
      b, nir_load_scs_agx(b, 1, 16, nir_iadd(b, p.token, nir_imul_imm(b, p.lane, 2)),
                          .base = 0));
   p.count = nir_iand_imm(b, ci, 0xff);
   p.index = nir_ushr_imm(b, ci, 8);
   p.word = nir_load_scs_agx(b, 1, 32, p.token, .base = 0xc4);

   nir_def *ptr = nir_u2u32(b, nir_load_ray_pointer_agx(b));
   p.vrid = nir_iand_imm(b, ptr, 0xfff);

   /* The ray's record, a clique's 32 rays together (8 bytes a lane in the
    * segments the programs touch but the instance leaves')
    */
   p.rec = nir_iadd_imm(
      b, nir_imul_imm(b, nir_iand_imm(b, p.vrid, 0xfe0), HK_RAY_DRIVER_DATA),
      HK_RAY_RECORDS);
   p.rl = nir_iand_imm(b, p.vrid, 31);
   rp_trace_begin(b, &p, ci);
   /* [tr] HK_HWRT_HIST: the launch by its active lanes, its lanes by their
    * ray's leaf count
    */
   if (hk_hwrt_hist_va) {
      unsigned h = rp_trace_prog * HK_RAY_HIST_PROG;
      hk_nir_hist_by_lanes(b, h);
      nir_def *c = nir_umin(b, p.count, nir_imm_int(b, 7));
      for (unsigned v = 0; v < 8; ++v)
         hk_nir_hist_count(b, h + 40 + v, nir_ieq_imm(b, c, v));
   }
   return p;
}

static nir_def *
rp_rec8(nir_builder *b, struct hk_rp *p)
{
   return nir_iadd(b, p->rec, nir_imul_imm(b, p->rl, 8));
}

static nir_def *
rp_rec6(nir_builder *b, struct hk_rp *p)
{
   return nir_iadd(b, p->rec, nir_imul_imm(b, p->rl, 6));
}

static nir_def *
rp_rec4(nir_builder *b, struct hk_rp *p)
{
   return nir_iadd(b, p->rec, nir_imul_imm(b, p->rl, 4));
}

/* The ray's world copy; the object-space copy is HK_RAY_OBJECT above it */
static nir_def *
rp_ray(nir_builder *b, struct hk_rp *p)
{
   return nir_iadd_imm(b, nir_imul_imm(b, p->vrid, 32), HK_RAY_RAYS);
}

/* A candidate's leaf: its low word at token + 0x40 + 4 lane */
static nir_def *
rp_leaf(nir_builder *b, struct hk_rp *p, nir_def *lane)
{
   nir_def *lo = nir_load_scs_agx(
      b, 1, 32, nir_iadd(b, p->token, nir_imul_imm(b, lane, 4)), .base = 0x40);
   return nir_pack_64_2x32_split(b, lo, nir_iand_imm(b, p->word, 0xffff));
}

/* The ray's answer, at token + 4 (lane - index): code << 13 | the copy
 * (bit 12) | the slot
 */
static void
rp_reply(nir_builder *b, struct hk_rp *p, nir_def *word)
{
   nir_def *at = nir_iadd(
      b, p->token, nir_imul_imm(b, nir_isub(b, p->lane, p->index), 4));
   nir_store_scs_agx(b, word, at, .base = 0, .write_mask = 1);
}

static void
rp_store(nir_builder *b, nir_def *value, nir_def *addr, unsigned base)
{
   nir_store_scs_agx(b, value, addr, .base = base,
                     .write_mask = nir_component_mask(value->num_components));
}

/* A committed triangle's quad leaf, the triangle in bit 0, for its vertex
 * positions (HK_RAY_PRIM_LO, _HI)
 */
static void
rp_commit_leaf(nir_builder *b, struct hk_rp *p, nir_def *leaf, unsigned tri)
{
   nir_def *rec4 = rp_rec4(b, p);
   rp_store(b, nir_ior_imm(b, nir_unpack_64_2x32_split_x(b, leaf), tri), rec4,
            HK_RAY_PRIM_LO);
   rp_store(b, nir_iand_imm(b, nir_unpack_64_2x32_split_y(b, leaf), 0xffff),
            rec4, HK_RAY_PRIM_HI);
}

/* The unit asks for the ray back (token + 0xC6): code 3, with
 * CommittedCommon bit 62 set, which the issuing kernel waits on
 */
static nir_def *
rp_hand_back(nir_builder *b, struct hk_rp *p, nir_def *rec8, nir_def *code)
{
   nir_def *back = nir_ine_imm(b, nir_ushr_imm(b, p->word, 16), 0);
   nir_push_if(b, back);
   {
      nir_def *cc = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_COMMITTED + 4);
      rp_store(b, nir_ior_imm(b, cc, 1u << 30), rec8, HK_RAY_COMMITTED + 4);
   }
   nir_pop_if(b, NULL);
   return nir_bcsel(b, back, nir_imm_int(b, 3), code);
}

/* The miss: the default entry's and every leaf's but ours (Apple's
 * agx.commit_parallel_miss, o_miss.ll): the group's first lane answers code
 * 1 and the slot, no copy bit, nothing here, the walk goes on
 */
static void
rp_miss(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);

   nir_def *reply, *zero = nir_imm_int(b, 0);
   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      nir_def *code = rp_hand_back(b, &p, rp_rec8(b, &p), nir_imm_int(b, 1));
      reply = nir_ior(b, nir_ishl_imm(b, code, 13), p.vrid);
      rp_reply(b, &p, reply);
   }
   nir_pop_if(b, NULL);
   reply = nir_if_phi(b, reply, zero);
   rp_trace_end(b, &p, reply, zero);
}

/* The instance leaf's push (Apple's agx.cliqueS_transform_and_commit, variant
 * 1): a ray whose mask the instance's misses is skipped (code 1); else the
 * walk goes on in the bottom level's tree (update_bvh, the heap's entry the
 * leaf's +0x04) on the object-space copy (bit 12), the Header's flags 6:1
 * its ray flags (16:21); the Header records the level (23:19) and the
 * instance's facing flip (13), the record the candidate instance leaf, and
 * the copy the ray in the instance's object space. The token's +0x80 word a
 * lane is the leaf's function-table offset with the record's addend.
 *
 * The instance leaf (encode_g15.comp, write_instance_leaf): +0x04 the heap
 * entry, +0x08 the binding-table offset << 4 | Vulkan's instance flags,
 * +0x0C the mask, +0x10 the world-to-object transform by columns, +0x40 the
 * bottom level's bounds.
 */
static void
rp_push(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);
   nir_def *leaf = rp_leaf(b, &p, p.lane);
   nir_def *rec8 = rp_rec8(b, &p);
   nir_def *head = nir_load_global(b, 4, 32, leaf, .align_mul = 64);
   nir_def *inst = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_INSTANCE);
   nir_def *mask = nir_iand(b, nir_channel(b, inst, 0), nir_channel(b, head, 3));

   nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, mask, 0xff), 0));
   {
      /* Apple's order (o_push1.ll; Run 1's inst2-push-apple descended):
       * the reply, the token's +0x80 word and update_bvh, then the record
       * and the ray, which leaves the transform the most registers
       */
      nir_def *flags = nir_channel(b, head, 2);
      nir_def *h = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HEADER);
      /* The bottom level's walk keeps the query's flags. On the candidate
       * path their bit 0 (force opaque) makes the unit start the quad's
       * program at every leaf, and the instance's forced opacity goes only
       * in the Header's 15:14 (below), which that program reads. Apple's
       * push (o_push1.ll, %303-%318) also puts it in flags 1:0 (1 opaque, 2
       * not), but Apple's query issues D 5-7; under our D 1 the unit starts
       * no program at a leaf forced non-opaque (flags 1:0 = 2) and the
       * instance's triangles were lost (#757, 2026-11-26: 27 of 35 rays
       * right with an instance of each kind)
       */
      nir_def *f6 = nir_iand_imm(b, nir_ushr_imm(b, h, 1), 0x3f);
      /* [tr] HK_HWRT_CANDX bit 4: build 3's reply, Apple's: flags 1:0 the
       * instance's forced opacity (1 opaque, 2 not) unless the ray forced one
       */
      if (hk_hwrt_cand_prog(0) && hk_hwrt_candx(4)) {
         nir_def *unforced = nir_ieq_imm(b, nir_iand_imm(b, h, 0xc000), 0);
         nir_def *f52 = nir_iand_imm(b, f6, 0x3c);
         f6 = nir_bcsel(b, nir_iand(b, unforced, nir_test_mask(b, flags, 4)),
                        nir_ior_imm(b, f52, 1), f6);
         f6 = nir_bcsel(b, nir_iand(b, unforced, nir_test_mask(b, flags, 8)),
                        nir_ior_imm(b, f52, 2), f6);
      }
      nir_def *ray_flags = nir_ishl_imm(b, f6, 16);
      nir_def *reply = nir_ior(b, ray_flags, nir_ior_imm(b, p.vrid, 0x1000));
      rp_reply(b, &p, reply);
      /* [tr] the reply, the leaf's heap index: here, so that nothing of
       * the trace's lives through the transform (r0-r31, as build 11)
       */
      rp_trace_end(b, &p, reply, nir_channel(b, head, 1));
      rp_trace_push(b, &p, h, nir_channel(b, inst, 0), rec8);
      rp_store(b, nir_iadd(b, nir_ushr_imm(b, flags, 4), nir_channel(b, inst, 1)),
               nir_iadd(b, p.token, nir_imul_imm(b, p.lane, 4)), 0x80);
      nir_def *heap = nir_pack_64_2x32(
         b, nir_load_scs_agx(b, 2, 32, nir_imm_int(b, 0), .base = HK_RAY_PARAMS + 0x30));
      nir_update_bvh_agx(b, heap, nir_channel(b, head, 1));

      nir_def *h2 = nir_ior(
         b, nir_ior_imm(b, nir_iand_imm(b, h, ~0xf82000u), 0x80000),
         nir_ishl_imm(b, nir_iand_imm(b, flags, 2), 12));
      /* The candidate path: the instance's forced opacity (its flags 2 and
       * 3, Vulkan's FORCE_OPAQUE and FORCE_NO_OPAQUE; non-opaque first when
       * both are set) in the Header's 15:14 unless the ray forced one, as
       * Apple's push (o_push1.ll, %308-%317); the pop restores the ray's
       * from 12:10
       */
      if (hk_hwrt_cand_prog(0)) {
         nir_def *inst_force = nir_bcsel(
            b, nir_test_mask(b, flags, 8), nir_imm_int(b, 0x8000),
            nir_bcsel(b, nir_test_mask(b, flags, 4), nir_imm_int(b, 0x4000),
                      nir_imm_int(b, 0)));
         h2 = nir_ior(b, h2,
                      nir_bcsel(b, nir_test_mask(b, h, 0xc000),
                                nir_imm_int(b, 0), inst_force));
      }
      rp_store(b, h2, rec8, HK_RAY_HEADER);
      nir_def *rec6 = rp_rec6(b, &p);
      nir_def *lo = nir_unpack_64_2x32_split_x(b, leaf);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, leaf);
      rp_store(b, nir_u2u16(b, lo), rec6, HK_RAY_LEAF + 0xc0);
      rp_store(b, nir_u2u16(b, nir_ushr_imm(b, lo, 16)), rec6, HK_RAY_LEAF + 0xc2);
      rp_store(b, nir_u2u16(b, hi), rec6, HK_RAY_LEAF + 0xc4);

      /* the ray's options (word 7 bits 19:16), less the culls if the
       * instance disables them
       */
      nir_def *world = rp_ray(b, &p);
      nir_def *r0 = nir_load_scs_agx(b, 4, 32, world, .base = 0);
      nir_def *r1 = nir_load_scs_agx(b, 4, 32, world, .base = 0x10);
      nir_def *options = nir_iand_imm(b, nir_channel(b, r1, 3), 0xf0000);
      options = nir_bcsel(b, nir_test_mask(b, flags, 1),
                          nir_iand_imm(b, options, ~0xc0000), options);
      nir_def *o[3] = {nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                       nir_channel(b, r1, 0)};
      nir_def *d[3] = {nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                       nir_channel(b, r1, 1)};

      /* The transform, 12 floats by columns (column c, row r at 3 c + r),
       * in three vec4s, each taken in before the next is loaded
       */
      nir_def *oo[3], *od[3];
      for (unsigned q = 0; q < 3; ++q) {
         nir_def *m = nir_load_global(b, 4, 32, nir_iadd_imm(b, leaf, 0x10 + 16 * q),
                                      .align_mul = 16);
         for (unsigned j = 0; j < 4; ++j) {
            unsigned i = 4 * q + j, c = i / 3, r = i % 3;
            nir_def *mi = nir_channel(b, m, j);
            if (c == 3) {
               oo[r] = nir_fadd(b, oo[r], mi);
            } else if (c == 0) {
               oo[r] = nir_fmul(b, mi, o[0]);
               od[r] = nir_fmul(b, mi, d[0]);
            } else {
               oo[r] = nir_ffma(b, mi, o[c], oo[r]);
               od[r] = nir_ffma(b, mi, d[c], od[r]);
            }
         }
      }

      nir_def *bmin =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x40), .align_mul = 64);
      nir_def *bmax =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x4c), .align_mul = 4);
      nir_def *w7 = hk_nir_ray_word7(b, nir_vec(b, oo, 3), nir_vec(b, od, 3),
                                     bmin, bmax, options);

      nir_def *obj = nir_iadd_imm(b, world, HK_RAY_OBJECT);
      rp_store(b, nir_vec4(b, oo[0], od[0], oo[1], od[1]), obj, 0);
      rp_store(b, nir_vec4(b, oo[2], od[2], nir_channel(b, r1, 2), w7), obj,
               0x10);
   }
   nir_push_else(b, NULL);
   {
      nir_def *skip = nir_ior_imm(b, p.vrid, 1 << 13);
      rp_reply(b, &p, skip);
      rp_trace_end(b, &p, skip, nir_channel(b, head, 1));
      rp_trace_push(b, &p, nir_imm_int(b, ~0), nir_channel(b, inst, 0), rec8);
   }
   nir_pop_if(b, NULL);
}

/* The pop (Apple's agx.cliqueS_pop_commit_end, o_pop1.ll): the object
 * copy's tmax, the nearest hit's in the bottom level, to the world ray; the
 * Header's 15:13 back from 12:10, its level (23:19) cleared; every lane
 * answers at token + 4 lane, code 0 on the world copy
 */
static void
rp_pop(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);
   nir_def *rec8 = rp_rec8(b, &p);
   nir_def *world = rp_ray(b, &p);
   nir_def *t = nir_load_scs_agx(b, 1, 32, nir_iadd_imm(b, world, HK_RAY_OBJECT),
                                 .base = 0x18);
   rp_store(b, t, world, 0x18);

   nir_def *h = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HEADER);
   h = nir_ior(b, nir_iand_imm(b, h, ~0xf8e000u),
               nir_iand_imm(b, nir_ishl_imm(b, h, 3), 0xe000));
   rp_store(b, h, rec8, HK_RAY_HEADER);
   rp_store(b, p.vrid, nir_iadd(b, p.token, nir_imul_imm(b, p.lane, 4)), 0);
   rp_trace_end(b, &p, p.vrid, t);
}

/* The ray as the triangle test takes it (Woop, Benthin and Wald's
 * watertight test, the ray's word 7 holding its axes): the origin along kx,
 * ky and kz, the shear, and the byte offsets of the leaf's rows of kx, ky
 * and kz
 */
struct rp_wbw {
   nir_def *o[3], *s[3], *row[3];
};

/* A quad leaf's vertex n, sheared: x, y and z (encode_g15.comp, write_leaf:
 * the rows of x, y and z at +0x04, +0x14, +0x24)
 */
static void
rp_vertex(nir_builder *b, nir_def *leaf, struct rp_wbw *r, unsigned n,
          nir_def *out[3])
{
   nir_def *v[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *at = nir_iadd(b, leaf, nir_u2u64(b, nir_iadd_imm(b, r->row[i], 4 + 4 * n)));
      v[i] = nir_fsub(b, nir_load_global(b, 1, 32, at, .align_mul = 4), r->o[i]);
   }
   out[0] = nir_ffma(b, nir_fneg(b, r->s[0]), v[2], v[0]);
   out[1] = nir_ffma(b, nir_fneg(b, r->s[1]), v[2], v[1]);
   out[2] = nir_fmul(b, r->s[2], v[2]);
}

struct rp_hit {
   nir_def *hit, *t, *w[3], *front;
};

/* Vulkan's watertightness (40.1.1): a ray through a shared edge, or a
 * closed fan's shared vertex, hits one of the triangles. The software walk's
 * tie-break (hk_nir_ray_tracing.c, hk_build_intersect_ray_tri), in the
 * sheared frame where the ray runs along z: an edge belongs to the triangle
 * whose edge v0 -> v1 points along -x (along -y when it runs along y), the
 * two triangles' copies running opposite ways; a vertex to the triangle
 * whose other two vertices lie on either side of x = 0, the first not in
 * front of it and the second in front, which the winding makes one.
 */
static nir_def *
rp_edge_ours(nir_builder *b, nir_def *v0[3], nir_def *v1[3])
{
   nir_def *tx = nir_fsub(b, v1[0], v0[0]);
   nir_def *ty = nir_fsub(b, v1[1], v0[1]);
   return nir_bcsel(b, nir_feq_imm(b, tx, 0.0), nir_flt_imm(b, ty, 0.0),
                    nir_flt_imm(b, tx, 0.0));
}

static nir_def *
rp_vertex_ours(nir_builder *b, nir_def *v0[3], nir_def *v1[3], nir_def *v2[3])
{
   nir_def *e0 = nir_fsub(b, v1[0], v0[0]);
   nir_def *e1 = nir_fsub(b, v2[0], v0[0]);
   return nir_iand(b, nir_fle_imm(b, e0, 0.0), nir_fgt_imm(b, e1, 0.0));
}

/* The triangle (A, B, C): within its edges (U, V, W of one sign), not edge
 * on (det 0), tmin < t < tmax, not culled. Front facing is det > 0, as
 * Vulkan's (lavapipe's reading of the same test), flipped by the
 * instance's flag. A ray through a shared edge or vertex (U, V or W 0) hits
 * one triangle (rp_edge_ours): without it the candidate path handed both to
 * the shader (#757, 2026-11-26: the CTS's watertightness.singlehit, a ray
 * through an eight-triangle fan's centre, counted 2).
 */
static struct rp_hit
rp_triangle(nir_builder *b, nir_def *A[3], nir_def *B[3], nir_def *C[3],
            nir_def *tmin, nir_def *tmax, nir_def *cull_back,
            nir_def *cull_front, nir_def *flip)
{
   nir_def *zero = nir_imm_float(b, 0.0);

   /* Exact, as the test's: a fused a b - c d is not antisymmetric, so the
    * quad's shared edge would leak and a lone triangle's T1 (v3 = v2) would
    * not be degenerate
    */
   uint32_t math = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *U = nir_fsub(b, nir_fmul(b, C[0], B[1]), nir_fmul(b, C[1], B[0]));
   nir_def *V = nir_fsub(b, nir_fmul(b, A[0], C[1]), nir_fmul(b, A[1], C[0]));
   nir_def *W = nir_fsub(b, nir_fmul(b, B[0], A[1]), nir_fmul(b, B[1], A[0]));
   b->fp_math_ctrl = math;

   nir_def *neg = nir_ior(b, nir_ior(b, nir_flt(b, U, zero), nir_flt(b, V, zero)),
                          nir_flt(b, W, zero));
   nir_def *pos = nir_ior(b, nir_ior(b, nir_flt(b, zero, U), nir_flt(b, zero, V)),
                          nir_flt(b, zero, W));
   nir_def *inside = nir_inot(b, nir_iand(b, neg, pos));

   /* on an edge or a vertex, the tie-break; rare, so behind an if */
   nir_def *ea = nir_feq(b, U, zero);
   nir_def *eb = nir_feq(b, V, zero);
   nir_def *ec = nir_feq(b, W, zero);
   nir_def *inside_edge;
   nir_push_if(b, nir_ior(b, ea, nir_ior(b, eb, ec)));
   {
      b->fp_math_ctrl = nir_fp_exact;
      nir_def *on_edge = nir_ior(
         b, nir_ior(b, nir_iand(b, ea, rp_edge_ours(b, B, C)),
                    nir_iand(b, eb, rp_edge_ours(b, C, A))),
         nir_iand(b, ec, rp_edge_ours(b, A, B)));
      nir_def *va = nir_iand(b, eb, ec);
      nir_def *vb = nir_iand(b, ea, ec);
      nir_def *vc = nir_iand(b, ea, eb);
      nir_def *on_vertex = nir_ior(
         b, nir_ior(b, nir_iand(b, va, rp_vertex_ours(b, A, B, C)),
                    nir_iand(b, vb, rp_vertex_ours(b, B, C, A))),
         nir_iand(b, vc, rp_vertex_ours(b, C, A, B)));
      nir_def *vertex = nir_ior(b, va, nir_ior(b, vb, vc));
      b->fp_math_ctrl = math;
      inside_edge = nir_iand(b, nir_iand(b, inside, on_edge),
                             nir_ior(b, nir_inot(b, vertex), on_vertex));
   }
   nir_pop_if(b, NULL);
   inside = nir_if_phi(b, inside_edge, inside);
   nir_def *det = nir_fadd(b, U, nir_fadd(b, V, W));
   nir_def *T = nir_ffma(b, U, A[2], nir_ffma(b, V, B[2], nir_fmul(b, W, C[2])));
   nir_def *rcp = nir_frcp(b, det);

   struct rp_hit h;
   h.t = nir_fmul(b, T, rcp);
   h.front = nir_ixor(b, nir_flt(b, zero, det), flip);
   nir_def *culled = nir_bcsel(b, h.front, cull_front, cull_back);
   h.hit = nir_iand(b, inside, nir_fneu(b, det, zero));
   h.hit = nir_iand(b, h.hit, nir_iand(b, nir_flt(b, tmin, h.t), nir_flt(b, h.t, tmax)));
   h.hit = nir_iand(b, h.hit, nir_inot(b, culled));
   h.w[0] = nir_fmul(b, U, rcp);
   h.w[1] = nir_fmul(b, V, rcp);
   h.w[2] = nir_fmul(b, W, rcp);
   return h;
}

/* The quad leaf's (variant 1, entry 10; Apple's triangle_test and
 * agx.commit_parallel.triangle, o_tri2v1.ll): the ray the object-space copy
 * (variant 1's, the ray at +0x20000 whatever sr105 says), the reply's bit
 * 12 set. T0 = (v0, v1, v2) and T1 = (v2, v1, v3),
 * each stored with its rotation r (its primitive word's 31:30), its vertex
 * k the original's (k + r) mod 3. The group's first lane walks the group's
 * leaves in turn (Apple's lanes test one each and reduce with shuffles),
 * commits the nearest hit as it goes and answers: 2 for a hit when the ray
 * takes the first (word 7 bit 16), 0 for a hit, 1 for none, 3 when the unit
 * asks for the ray back.
 */
static void
rp_quad(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);
   nir_def *reply, *tbest, *zero = nir_imm_int(b, 0);

   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      nir_def *rec8 = rp_rec8(b, &p);
      nir_def *rec6 = rp_rec6(b, &p);
      nir_def *ray = nir_iadd_imm(b, rp_ray(b, &p), HK_RAY_OBJECT);
      nir_def *hdr = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_HEADER);
      nir_def *h = nir_channel(b, hdr, 0);
      nir_def *tmin = nir_channel(b, hdr, 1);
      nir_def *r0 = nir_load_scs_agx(b, 4, 32, ray, .base = 0);
      nir_def *r1 = nir_load_scs_agx(b, 4, 32, ray, .base = 0x10);
      nir_def *o = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                            nir_channel(b, r1, 0));
      nir_def *d = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                            nir_channel(b, r1, 1));
      nir_def *w7 = nir_channel(b, r1, 3);

      /* word 7: kz in 1:0, kx in 21:20, ky in 23:22 */
      nir_def *k[3] = {nir_ubitfield_extract_imm(b, w7, 20, 2),
                       nir_ubitfield_extract_imm(b, w7, 22, 2),
                       nir_iand_imm(b, w7, 3)};
      struct rp_wbw r;
      for (unsigned i = 0; i < 3; ++i) {
         r.o[i] = nir_vector_extract(b, o, k[i]);
         r.row[i] = nir_imul_imm(b, k[i], 16);
      }
      r.s[2] = nir_frcp(b, nir_vector_extract(b, d, k[2]));
      r.s[0] = nir_fmul(b, nir_vector_extract(b, d, k[0]), r.s[2]);
      r.s[1] = nir_fmul(b, nir_vector_extract(b, d, k[1]), r.s[2]);

      nir_def *cull_back = nir_test_mask(b, w7, 1 << 18);
      nir_def *cull_front = nir_test_mask(b, w7, 1 << 19);
      nir_def *flip = nir_test_mask(b, h, 1 << 13);

      nir_variable *best =
         nir_local_variable_create(b->impl, glsl_float_type(), "best");
      nir_variable *hit =
         nir_local_variable_create(b->impl, glsl_bool_type(), "hit");
      nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_store_var(b, best, nir_channel(b, r1, 2), 1);
      nir_store_var(b, hit, nir_imm_false(b), 1);
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_def *count = nir_umax(b, p.count, nir_imm_int(b, 1));

      nir_push_loop(b);
      {
         nir_def *n = nir_load_var(b, i);
         nir_break_if(b, nir_uge(b, n, count));
         nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);

         nir_def *leaf = rp_leaf(b, &p, nir_iadd(b, p.lane, n));

         /* a triangle at a time, its three vertices loaded for it and its
          * IDs on a hit: r0-r47 where the four vertices at once took r0-r53
          * (r0-r31 would need the walk's state out of registers)
          */
         for (unsigned tri = 0; tri < 2; ++tri) {
            static const unsigned corners[2][3] = {{0, 1, 2}, {2, 1, 3}};
            nir_def *v[3][3];
            for (unsigned j = 0; j < 3; ++j)
               rp_vertex(b, leaf, &r, corners[tri][j], v[j]);
            struct rp_hit x =
               rp_triangle(b, v[0], v[1], v[2], tmin, nir_load_var(b, best),
                           cull_back, cull_front, flip);

            nir_push_if(b, x.hit);
            {
               nir_def *ids = nir_load_global(
                  b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
               nir_def *id = nir_channel(b, ids, 1 + tri);
               nir_def *rot = nir_ushr_imm(b, id, 30);

               /* Vulkan's (u, v), the original's vertices 1 and 2:
                * w[(1 - r) mod 3], w[(2 - r) mod 3]
                */
               nir_def *u = nir_bcsel(b, nir_ieq_imm(b, rot, 0), x.w[1],
                                      nir_bcsel(b, nir_ieq_imm(b, rot, 1),
                                                x.w[0], x.w[2]));
               nir_def *vv = nir_bcsel(b, nir_ieq_imm(b, rot, 0), x.w[2],
                                       nir_bcsel(b, nir_ieq_imm(b, rot, 1),
                                                 x.w[1], x.w[0]));
               nir_def *geom = nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff);

               nir_store_var(b, best, x.t, 1);
               nir_store_var(b, hit, nir_imm_true(b), 1);
               rp_store(b,
                        nir_vec2(b,
                                 nir_ior_imm(b, nir_iand_imm(b, id, 0x3fffffff),
                                             1u << 30),
                                 nir_ior(b, geom,
                                         nir_bcsel(b, x.front,
                                                   nir_imm_int(b, 1u << 31),
                                                   nir_imm_int(b, 0)))),
                        rec8, HK_RAY_COMMITTED);
               rp_store(b, nir_vec2(b, u, vv), rec8, HK_RAY_TRIANGLE);
               rp_commit_leaf(b, &p, leaf, tri);
            }
            nir_pop_if(b, NULL);
         }
      }
      nir_pop_loop(b, NULL);

      nir_def *found = nir_load_var(b, hit);
      nir_def *code = nir_imm_int(b, 1);
      nir_push_if(b, found);
      nir_def *hit_code;
      {
         /* tmax, the committed instance leaf (the push's candidate), the
          * Header's 28:24 = 1
          */
         rp_store(b, nir_load_var(b, best), ray, 0x18);
         for (unsigned j = 0; j < 3; ++j) {
            rp_store(b,
                     nir_load_scs_agx(b, 1, 16, rec6,
                                      .base = HK_RAY_LEAF + 0xc0 + 2 * j),
                     rec6, HK_RAY_LEAF + 2 * j);
         }
         rp_store(b,
                  nir_ior_imm(b, nir_iand_imm(b, h, ~0x1f000000u), 0x01000000),
                  rec8, HK_RAY_HEADER);
         hit_code = nir_bcsel(b, nir_test_mask(b, w7, 1 << 16),
                              nir_imm_int(b, 2), nir_imm_int(b, 0));
      }
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, hit_code, code);

      /* accept-any ends the ray: no hand-back */
      nir_def *back = nir_ine_imm(b, code, 2);
      nir_push_if(b, back);
      nir_def *code2 = rp_hand_back(b, &p, rec8, code);
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, code2, code);

      reply = nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000));
      rp_reply(b, &p, reply);
      tbest = nir_load_var(b, best);
   }
   nir_pop_if(b, NULL);
   /* [tr] the reply, the nearest t (tmax for none) */
   reply = nir_if_phi(b, reply, zero);
   tbest = nir_if_phi(b, tbest, zero);
   rp_trace_end(b, &p, reply, tbest);
}

/* The ray's axes and shear from word 7 (kz 1:0, kx 21:20, ky 23:22), its face
 * culls (18 back, 19 front) and the Header's facing flip (13): the quad
 * program's setup, shared with the issuing kernel's candidate test
 */
void
hk_g15_wbw_init(nir_builder *b, nir_def *o, nir_def *d, nir_def *w7,
                nir_def *header, struct hk_g15_wbw *r)
{
   nir_def *k[3] = {nir_ubitfield_extract_imm(b, w7, 20, 2),
                    nir_ubitfield_extract_imm(b, w7, 22, 2),
                    nir_iand_imm(b, w7, 3)};
   for (unsigned i = 0; i < 3; ++i) {
      r->o[i] = nir_vector_extract(b, o, k[i]);
      r->row[i] = nir_imul_imm(b, k[i], 16);
   }
   r->s[2] = nir_frcp(b, nir_vector_extract(b, d, k[2]));
   r->s[0] = nir_fmul(b, nir_vector_extract(b, d, k[0]), r->s[2]);
   r->s[1] = nir_fmul(b, nir_vector_extract(b, d, k[1]), r->s[2]);
   r->cull_back = nir_test_mask(b, w7, 1 << 18);
   r->cull_front = nir_test_mask(b, w7, 1 << 19);
   r->flip = nir_test_mask(b, header, 1 << 13);
}

/* rp_vertex with the vertex's index a value */
static void
rp_vertex_n(nir_builder *b, nir_def *leaf, const struct hk_g15_wbw *r,
            nir_def *n, nir_def *out[3])
{
   nir_def *v[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *off = nir_iadd(b, nir_iadd_imm(b, r->row[i], 4), nir_imul_imm(b, n, 4));
      nir_def *at = nir_iadd(b, leaf, nir_u2u64(b, off));
      v[i] = nir_fsub(b, nir_load_global(b, 1, 32, at, .align_mul = 4), r->o[i]);
   }
   out[0] = nir_ffma(b, nir_fneg(b, r->s[0]), v[2], v[0]);
   out[1] = nir_ffma(b, nir_fneg(b, r->s[1]), v[2], v[1]);
   out[2] = nir_fmul(b, r->s[2], v[2]);
}

/* A quad leaf's triangle tri (T0 = v0 v1 v2, T1 = v2 v1 v3) as the quad
 * program tests it (rp_triangle), with its IDs and Vulkan's barycentrics
 * (the stored rotation undone: the original's vertices 1 and 2 are
 * w[(1 - r) mod 3] and w[(2 - r) mod 3])
 */
struct hk_g15_tri
hk_g15_tri_test(nir_builder *b, nir_def *leaf, nir_def *tri,
                const struct hk_g15_wbw *r, nir_def *tmin, nir_def *tmax)
{
   nir_def *n[3] = {nir_imul_imm(b, tri, 2), nir_imm_int(b, 1),
                    nir_iadd_imm(b, tri, 2)};
   nir_def *v[3][3];
   for (unsigned j = 0; j < 3; ++j)
      rp_vertex_n(b, leaf, r, n[j], v[j]);

   struct rp_hit x = rp_triangle(b, v[0], v[1], v[2], tmin, tmax, r->cull_back,
                                 r->cull_front, r->flip);
   nir_def *ids =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
   nir_def *id = nir_bcsel(b, nir_ieq_imm(b, tri, 0), nir_channel(b, ids, 1),
                           nir_channel(b, ids, 2));
   nir_def *rot = nir_ushr_imm(b, id, 30);

   struct hk_g15_tri h;
   h.hit = x.hit;
   h.t = x.t;
   h.front = x.front;
   h.u = nir_bcsel(b, nir_ieq_imm(b, rot, 0), x.w[1],
                   nir_bcsel(b, nir_ieq_imm(b, rot, 1), x.w[0], x.w[2]));
   h.v = nir_bcsel(b, nir_ieq_imm(b, rot, 0), x.w[2],
                   nir_bcsel(b, nir_ieq_imm(b, rot, 1), x.w[1], x.w[0]));
   h.prim = nir_iand_imm(b, id, 0x3fffffff);
   h.geom = nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff);
   return h;
}

/* The quad leaf's program on the candidate path (HK_HWRT_CAND): as rp_quad,
 * but a leaf's opacity is its type's (0x48 opaque, 0x50 not: bits 4:0 8 or
 * 16, Apple's test, d5.ll) unless the Header's 15:14 force it (1 opaque, 2
 * not), and the Header's 17 culls the opaque, 18 the others (the ray's
 * opacity cull), 4:3 every one (the flags' 0x0C in 6:1: skip triangles, which
 * the unit's own culls already take). An opaque leaf's hits are committed
 * here; a non-opaque leaf with a hit nearer than the nearest committed is
 * handed back to the issuing kernel (HK_RAY_HB_*), which tests it again and
 * hands its hits to the shader as candidates. A hand-back is code 3 with
 * CommittedCommon bit 62, as the unit's own request for the ray back; with
 * accept-first and a commit here the ray ends (code 2) and the leaves handed
 * back are dropped.
 */
static void
rp_quad_cand(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);
   nir_def *reply, *extra, *zero = nir_imm_int(b, 0);

   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      nir_def *rec8 = rp_rec8(b, &p);
      nir_def *rec6 = rp_rec6(b, &p);
      nir_def *ray = nir_iadd_imm(b, rp_ray(b, &p), HK_RAY_OBJECT);
      nir_def *hdr = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_HEADER);
      nir_def *h = nir_channel(b, hdr, 0);
      nir_def *tmin = nir_channel(b, hdr, 1);
      nir_def *r0 = nir_load_scs_agx(b, 4, 32, ray, .base = 0);
      nir_def *r1 = nir_load_scs_agx(b, 4, 32, ray, .base = 0x10);
      nir_def *o = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                            nir_channel(b, r1, 0));
      nir_def *d = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                            nir_channel(b, r1, 1));
      nir_def *w7 = nir_channel(b, r1, 3);
      struct hk_g15_wbw r;
      hk_g15_wbw_init(b, o, d, w7, h, &r);

      nir_def *forced = nir_iand_imm(b, h, 0xc000);

      nir_variable *best =
         nir_local_variable_create(b->impl, glsl_float_type(), "best");
      nir_variable *hit =
         nir_local_variable_create(b->impl, glsl_bool_type(), "hit");
      nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_variable *nb = nir_local_variable_create(b->impl, glsl_uint_type(), "nb");
      nir_store_var(b, best, nir_channel(b, r1, 2), 1);
      nir_store_var(b, hit, nir_imm_false(b), 1);
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_store_var(b, nb, nir_imm_int(b, 0), 1);
      nir_def *count = nir_umax(b, p.count, nir_imm_int(b, 1));

      nir_push_loop(b);
      {
         nir_def *n = nir_load_var(b, i);
         nir_break_if(b, nir_uge(b, n, count));
         nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);

         nir_def *leaf = rp_leaf(b, &p, nir_iadd(b, p.lane, n));
         nir_def *type = nir_load_global(b, 1, 32, leaf, .align_mul = 64);
         nir_def *opaque = nir_iand(
            b,
            nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, type, 31), 8),
                    nir_ieq_imm(b, forced, 0x4000)),
            nir_ine_imm(b, forced, 0x8000));
         nir_def *culled = nir_bcsel(b, opaque, nir_test_mask(b, h, 1 << 17),
                                     nir_test_mask(b, h, 1 << 18));
         culled = nir_ior(b, culled, nir_ieq_imm(b, nir_iand_imm(b, h, 0x18), 0x18));

         nir_push_if(b, nir_inot(b, culled));
         {
            nir_push_if(b, opaque);
            {
               for (unsigned tri = 0; tri < 2; ++tri) {
                  struct hk_g15_tri x =
                     hk_g15_tri_test(b, leaf, nir_imm_int(b, tri), &r, tmin,
                                     nir_load_var(b, best));
                  nir_push_if(b, x.hit);
                  {
                     nir_store_var(b, best, x.t, 1);
                     nir_store_var(b, hit, nir_imm_true(b), 1);
                     rp_store(b,
                              nir_vec2(b, nir_ior_imm(b, x.prim, 1u << 30),
                                       nir_ior(b, x.geom,
                                               nir_bcsel(b, x.front,
                                                         nir_imm_int(b, 1u << 31),
                                                         nir_imm_int(b, 0)))),
                              rec8, HK_RAY_COMMITTED);
                     rp_store(b, nir_vec2(b, x.u, x.v), rec8, HK_RAY_TRIANGLE);
                     rp_commit_leaf(b, &p, leaf, tri);
                  }
                  nir_pop_if(b, NULL);
               }
            }
            nir_push_else(b, NULL);
            {
               /* either triangle nearer than the nearest committed */
               nir_def *any = nir_imm_false(b);
               for (unsigned tri = 0; tri < 2; ++tri) {
                  struct hk_g15_tri x =
                     hk_g15_tri_test(b, leaf, nir_imm_int(b, tri), &r, tmin,
                                     nir_load_var(b, best));
                  any = nir_ior(b, any, x.hit);
               }
               nir_push_if(b, any);
               {
                  nir_def *k = nir_load_var(b, nb);
                  nir_def *lo = nir_unpack_64_2x32_split_x(b, leaf);
                  for (unsigned j = 0; j < HK_RAY_HB_LEAVES; ++j) {
                     nir_push_if(b, nir_ieq_imm(b, k, j));
                     rp_store(b, lo, rec8, HK_RAY_HB_AT(j));
                     nir_pop_if(b, NULL);
                  }
                  nir_store_var(b, nb, nir_iadd_imm(b, k, 1), 1);
               }
               nir_pop_if(b, NULL);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);

      nir_def *found = nir_load_var(b, hit);
      nir_def *code = nir_imm_int(b, 1);
      nir_push_if(b, found);
      nir_def *hit_code;
      {
         rp_store(b, nir_load_var(b, best), ray, 0x18);
         for (unsigned j = 0; j < 3; ++j) {
            rp_store(b,
                     nir_load_scs_agx(b, 1, 16, rec6,
                                      .base = HK_RAY_LEAF + 0xc0 + 2 * j),
                     rec6, HK_RAY_LEAF + 2 * j);
         }
         rp_store(b,
                  nir_ior_imm(b, nir_iand_imm(b, h, ~0x1f000000u), 0x01000000),
                  rec8, HK_RAY_HEADER);
         hit_code = nir_bcsel(b, nir_test_mask(b, w7, 1 << 16),
                              nir_imm_int(b, 2), nir_imm_int(b, 0));
      }
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, hit_code, code);

      /* accept-any ends the ray: no hand-back */
      nir_push_if(b, nir_ine_imm(b, code, 2));
      nir_def *code2;
      {
         nir_def *k = nir_load_var(b, nb);
         nir_push_if(b, nir_ine_imm(b, k, 0));
         {
            /* the count (15: more leaves than slots, the rest lost), the
             * leaves' high bits; bit 62, which the kernel waits on
             */
            nir_def *cnt = nir_bcsel(b, nir_ugt_imm(b, k, HK_RAY_HB_LEAVES),
                                     nir_imm_int(b, HK_RAY_HB_LEAVES | 0x8000), k);
            rp_store(b,
                     nir_ior(b, cnt, nir_ishl_imm(b, nir_iand_imm(b, p.word, 0xffff), 16)),
                     rec8, HK_RAY_HB_META);
            nir_def *cc = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_COMMITTED + 4);
            rp_store(b, nir_ior_imm(b, cc, 1u << 30), rec8, HK_RAY_COMMITTED + 4);
         }
         nir_pop_if(b, NULL);
         nir_def *back = rp_hand_back(b, &p, rec8, code);
         code2 = nir_bcsel(b, nir_ine_imm(b, k, 0), nir_imm_int(b, 3), back);
      }
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, code2, code);

      reply = nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000));
      rp_reply(b, &p, reply);
      /* [tr] the leaves handed back in 31:16, the nearest t's high bits */
      extra = nir_ior(b, nir_ishl_imm(b, nir_load_var(b, nb), 16),
                      nir_ushr_imm(b, nir_load_var(b, best), 16));
   }
   nir_pop_if(b, NULL);
   /* [tr] the reply, the hand-back's count */
   reply = nir_if_phi(b, reply, zero);
   extra = nir_if_phi(b, extra, zero);
   rp_trace_end(b, &p, reply, extra);
}

/* A box leaf's test against a ray (o, the reciprocal of d with a zero
 * component's FLT_MAX, as the software walk's node test): the slabs' entry
 * and exit clamped to [tmin, tmax], a hit when the entry is not past the
 * exit, the box active (min.x not NaN). Vulkan's interval is closed, so a
 * ray with tmin = tmax inside the box, or one entering it at the nearest
 * committed t, has it as a candidate. Apple's test is this one
 * (agx.bounding_box_test: fcmp ole on the clamped entry and exit;
 * AGXCompilerCore_272 buildBoundingBoxIntersectionTest 0x2294444ec), but
 * its commit appends a box only while the entry is below the ray's tmax
 * (agx.commit_parallel.bounding_box: fcmp olt against RayCore +0x18;
 * commitIntersectionTestParallel 0x229445e5c), which drops both. The leaf
 * (encode_g15.comp, write_box_leaf): min at +0x04, max at +0x10.
 */
struct hk_g15_box
hk_g15_box_test(nir_builder *b, nir_def *leaf, nir_def *o, nir_def *inv,
                nir_def *tmin, nir_def *tmax)
{
   nir_def *lo = nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 4), .align_mul = 4);
   nir_def *hi = nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x10), .align_mul = 16);
   nir_def *a = nir_fmul(b, nir_fsub(b, lo, o), inv);
   nir_def *c = nir_fmul(b, nir_fsub(b, hi, o), inv);
   nir_def *near = nir_fmin(b, a, c), *far = nir_fmax(b, a, c);
   nir_def *t0 = nir_fmax(b, nir_fmax(b, nir_channel(b, near, 0), nir_channel(b, near, 1)),
                          nir_fmax(b, nir_channel(b, near, 2), tmin));
   nir_def *t1 = nir_fmin(b, nir_fmin(b, nir_channel(b, far, 0), nir_channel(b, far, 1)),
                          nir_fmin(b, nir_channel(b, far, 2), tmax));
   nir_def *x = nir_channel(b, lo, 0);

   struct hk_g15_box r;
   r.hit = nir_iand(b, nir_fge(b, t1, t0), nir_feq(b, x, x));
   r.t = t0;
   return r;
}

/* A box leaf's opacity (its geometry word, the leaf's +0x1c: bit 31 unless
 * the Header's 15:14 force it, 1 opaque, 2 not) and whether the ray culls it
 * (the Header's 18:17, the ray's opacity cull: 1 culls the opaque, 2 the
 * others), Apple's (agx.bounding_box_test's query variants; Metal's query
 * stores its opacity cull mode there, agx.intersection_query.next)
 */
void
hk_g15_box_flags(nir_builder *b, nir_def *gw, nir_def *header,
                 nir_def **opaque, nir_def **culled)
{
   nir_def *forced = nir_iand_imm(b, header, 0xc000);
   *opaque = nir_bcsel(b, nir_test_mask(b, gw, 1u << 31),
                       nir_ine_imm(b, forced, 0x8000),
                       nir_ieq_imm(b, forced, 0x4000));
   *culled = nir_ieq(b, nir_ubitfield_extract_imm(b, header, 17, 2),
                     nir_bcsel(b, *opaque, nir_imm_int(b, 1), nir_imm_int(b, 2)));
}

/* The box leaf's program on the candidate path (table entries 520 and 521:
 * the box records' leaves 0 and 1 under variant 1; the unit starts it at a
 * box leaf while the query's flags (u53) lack bit 4, as Metal's query
 * leaves it unless it culls boxes). Apple's program for its query
 * (agx.bounding_box_test and agx.commit_parallel.bounding_box, variants 5-7)
 * commits nothing: it appends each box the ray enters below tmax, unless
 * culled by its opacity, to RayQueryCandidates (20 bytes: the leaf's +4, a
 * flags word, box 0x2801 | 0x80 opaque, | 0x280 not, the entry t and tmax),
 * answers code 1 (the walk goes on) and hands the ray back (code 3) once
 * more than two wait; the query reports a box candidate and the shader's
 * generated t commits it (agx.intersection_query.commit, the type 2). Ours
 * hands back every box the ray meets in its closed interval (tmax
 * included: hk_g15_box_test) as the quad program hands back non-opaque quad
 * leaves (HK_RAY_HB_*): the issuing kernel tests them again, buffers them
 * as AABB candidates and resumes the walk. The Header's bit 31 (Metal's for
 * a box cull, with u53 bit 4) culls every box.
 */
static void
rp_box_cand(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);
   nir_def *reply, *extra, *zero = nir_imm_int(b, 0);

   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      nir_def *rec8 = rp_rec8(b, &p);
      nir_def *ray = nir_iadd_imm(b, rp_ray(b, &p), HK_RAY_OBJECT);
      nir_def *hdr = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_HEADER);
      nir_def *h = nir_channel(b, hdr, 0);
      nir_def *tmin = nir_channel(b, hdr, 1);
      nir_def *r0 = nir_load_scs_agx(b, 4, 32, ray, .base = 0);
      nir_def *r1 = nir_load_scs_agx(b, 4, 32, ray, .base = 0x10);
      nir_def *o = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                            nir_channel(b, r1, 0));
      nir_def *d = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                            nir_channel(b, r1, 1));
      nir_def *inv = nir_bcsel(b, nir_feq_imm(b, d, 0.0), nir_imm_vec3(b, FLT_MAX, FLT_MAX, FLT_MAX),
                               nir_frcp(b, d));
      nir_def *tmax = nir_channel(b, r1, 2);
      nir_def *skip = nir_test_mask(b, h, 1u << 31);

      nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "i");
      nir_variable *nb = nir_local_variable_create(b->impl, glsl_uint_type(), "nb");
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_store_var(b, nb, nir_imm_int(b, 0), 1);
      nir_def *count = nir_umax(b, p.count, nir_imm_int(b, 1));

      nir_push_loop(b);
      {
         nir_def *n = nir_load_var(b, i);
         nir_break_if(b, nir_uge(b, n, count));
         nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);

         nir_def *leaf = rp_leaf(b, &p, nir_iadd(b, p.lane, n));
         nir_def *gw =
            nir_load_global(b, 1, 32, nir_iadd_imm(b, leaf, 0x1c), .align_mul = 4);
         nir_def *opaque, *culled;
         hk_g15_box_flags(b, gw, h, &opaque, &culled);
         nir_push_if(b, nir_inot(b, nir_ior(b, culled, skip)));
         {
            struct hk_g15_box x = hk_g15_box_test(b, leaf, o, inv, tmin, tmax);
            nir_push_if(b, x.hit);
            {
               nir_def *k = nir_load_var(b, nb);
               nir_def *lo = nir_unpack_64_2x32_split_x(b, leaf);
               for (unsigned j = 0; j < HK_RAY_HB_LEAVES; ++j) {
                  nir_push_if(b, nir_ieq_imm(b, k, j));
                  rp_store(b, lo, rec8, HK_RAY_HB_AT(j));
                  nir_pop_if(b, NULL);
               }
               nir_store_var(b, nb, nir_iadd_imm(b, k, 1), 1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);

      /* the boxes handed back as rp_quad_cand hands back its leaves: the
       * count (15: more than the slots, the rest lost), the leaves' bits
       * 47:32, bit 62; else the walk goes on (code 1), or the unit's own
       * request for the ray back
       */
      nir_def *k = nir_load_var(b, nb);
      nir_push_if(b, nir_ine_imm(b, k, 0));
      {
         nir_def *cnt = nir_bcsel(b, nir_ugt_imm(b, k, HK_RAY_HB_LEAVES),
                                  nir_imm_int(b, HK_RAY_HB_LEAVES | 0x8000), k);
         rp_store(b,
                  nir_ior(b, cnt, nir_ishl_imm(b, nir_iand_imm(b, p.word, 0xffff), 16)),
                  rec8, HK_RAY_HB_META);
         nir_def *cc = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_COMMITTED + 4);
         rp_store(b, nir_ior_imm(b, cc, 1u << 30), rec8, HK_RAY_COMMITTED + 4);
      }
      nir_pop_if(b, NULL);
      nir_def *back = rp_hand_back(b, &p, rec8, nir_imm_int(b, 1));
      nir_def *code = nir_bcsel(b, nir_ine_imm(b, k, 0), nir_imm_int(b, 3), back);

      reply = nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000));
      rp_reply(b, &p, reply);
      /* [tr] the boxes handed back in 31:16, tmax's high bits */
      extra = nir_ior(b, nir_ishl_imm(b, k, 16), nir_ushr_imm(b, tmax, 16));
   }
   nir_pop_if(b, NULL);
   /* [tr] the reply, the hand-back's count */
   reply = nir_if_phi(b, reply, zero);
   extra = nir_if_phi(b, extra, zero);
   rp_trace_end(b, &p, reply, extra);
}

static void (*const rp_build[HK_RAY_PROGRAMS])(nir_builder *) = {
   [HK_RAY_PROGRAM_MISS] = rp_miss,
   [HK_RAY_PROGRAM_PUSH] = rp_push,
   [HK_RAY_PROGRAM_POP] = rp_pop,
   [HK_RAY_PROGRAM_QUAD] = rp_quad,
   [HK_RAY_PROGRAM_BOX] = rp_box_cand,
};

static const char *const rp_name[HK_RAY_PROGRAMS] = {
   [HK_RAY_PROGRAM_MISS] = "hk_ray_miss",
   [HK_RAY_PROGRAM_PUSH] = "hk_ray_push",
   [HK_RAY_PROGRAM_POP] = "hk_ray_pop",
   [HK_RAY_PROGRAM_QUAD] = "hk_ray_quad",
   [HK_RAY_PROGRAM_BOX] = "hk_ray_box",
};

/* Compiles program p into bin (bin->binary malloc'ed). Its stub gives it no
 * stack: the compiler neither spills nor goes past r63 for a ray program.
 */
void
hk_ray_program_compile(struct hk_device *dev, enum hk_ray_program p,
                       struct agx_shader_part *bin)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s",
                                                  rp_name[p]);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   rp_trace_prog = p;
   rp_trace_va = dev->ray_unit.trace ? dev->ray_unit.trace->va->addr : 0;
   if (p == HK_RAY_PROGRAM_QUAD && hk_hwrt_cand_prog(1))
      rp_quad_cand(&b);
   else
      rp_build[p](&b);
   nir_barrier_ray_agx(&b, .base = 2312);

   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {
      .dev = agx_gather_device_key(&dev->dev),
      .secondary = true,
      .ray_program = true,
   };
   agx_compile_shader_nir(b.shader, &key, bin);
   ralloc_free(b.shader);

   assert(bin->info.stack_size == 0 && bin->info.scratch_size == 0);
   assert(bin->info.nr_gprs <= 128);
}
