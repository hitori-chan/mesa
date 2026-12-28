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
#include "asahi/compiler/agx_debug.h"
#include "bvh/hk_bvh_g15.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_heap.h"
#include "hk_device.h"
#include "hk_nir_ray_tracing.h"
#include "hk_physical_device.h"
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

/* One lane a group writes the unit's words unless HK_HWRT_ELECT=0
 * (hk_nir_ray_tracing.h) */
bool
hk_hwrt_elect(void)
{
   static int elect = -1;
   if (elect < 0)
      elect = !os_get_option("HK_HWRT_ELECT") || atoi(os_get_option("HK_HWRT_ELECT"));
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
   /* where rp_reply writes, when a program has it ready */
   nir_def *reply;
   /* the push's: the device's pipelines use user slots (hk_ray_user_enabled) */
   bool user;
};

/* The ray's record, a clique's 32 rays together (8 bytes a lane in the
 * segments the programs touch but the instance leaves')
 */
static void
rp_record(nir_builder *b, struct hk_rp *p)
{
   p->rec = nir_iadd_imm(
      b, nir_imul_imm(b, nir_iand_imm(b, p->vrid, 0xfe0), HK_RAY_DRIVER_DATA),
      HK_RAY_RECORDS);
   p->rl = nir_iand_imm(b, p->vrid, 31);
}

/* The inputs without the record */
static struct hk_rp
rp_begin_lane(nir_builder *b)
{
   struct hk_rp p = {0};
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
   return p;
}

static struct hk_rp
rp_begin(nir_builder *b)
{
   struct hk_rp p = rp_begin_lane(b);
   rp_record(b, &p);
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

nir_def *
hk_ray_payload_addr(nir_builder *b, nir_def *ray, unsigned w)
{
   assert(w < HK_RAY_PAYLOAD_WORDS);
   nir_def *rec = nir_imul_imm(b, nir_iand_imm(b, ray, 0xfe0), HK_RAY_DRIVER_DATA);
   return nir_iadd_imm(b, nir_iadd(b, rec, nir_imul_imm(b, nir_iand_imm(b, ray, 31), 4)),
                       HK_RAY_RECORDS + HK_RAY_PAYLOAD + 0x80 * w);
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
static nir_def *
rp_reply_at(nir_builder *b, struct hk_rp *p)
{
   return nir_iadd(b, p->token,
                   nir_imul_imm(b, nir_isub(b, p->lane, p->index), 4));
}

static void
rp_reply(nir_builder *b, struct hk_rp *p, nir_def *word)
{
   nir_def *at = p->reply ? p->reply : rp_reply_at(b, p);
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

/* The hits a ray's programs keep in the record for the issuing kernel
 * (hk_bvh_g15.h, HK_RAY_HITS): their count, from what the earlier groups
 * left. Nothing else is held across the group's loop: a program has 64
 * registers and cannot spill
 */
struct rp_hits {
   nir_variable *n;
};

static struct rp_hits
rp_hits_begin(nir_builder *b, struct hk_rp *p, nir_def *rec8)
{
   struct rp_hits h;
   h.n = nir_local_variable_create(b->impl, glsl_uint_type(), "hits");
   nir_store_var(b,
                 h.n,
                 nir_iand_imm(b, nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HB_META),
                              0x1f),
                 1);
   return h;
}

/* A hit appended: t, the barycentrics, the primitive ID, the geometry word
 * (bit 31 a triangle's front facing or a box's opacity) and the leaf's low
 * word with its flags (the triangle in bit 0, bit 1 a box). A group adds
 * HK_RAY_HIT_GROUP at most and a ray with more than eight waiting is handed
 * back, so the slots do not overflow; the check keeps a stray group in
 * bounds
 */
static void
rp_hits_add(nir_builder *b, struct hk_rp *p, struct rp_hits *h, nir_def *rec8,
            nir_def *t, nir_def *u, nir_def *v, nir_def *prim, nir_def *geom,
            nir_def *leaf_lo)
{
   nir_def *k = nir_load_var(b, h->n);
   nir_push_if(b, nir_ult_imm(b, k, HK_RAY_HIT_SLOTS));
   {
      /* the instance leaf the walk is in (CandidateInstanceLeaf) */
      nir_def *rec6 = nir_iadd(b, p->rec, nir_imul_imm(b, p->rl, 6));
      nir_def *halves[3];
      for (unsigned i = 0; i < 3; ++i) {
         halves[i] = nir_u2u32(
            b, nir_load_scs_agx(b, 1, 16, rec6, .base = HK_RAY_LEAF + 0xc0 + 2 * i));
      }
      nir_def *at = nir_iadd(b, rec8, nir_imul_imm(b, k, HK_RAY_HIT_STRIDE));
      rp_store(b, nir_vec2(b, t, u), at, HK_RAY_HITS);
      rp_store(b, nir_vec2(b, v, prim), at, HK_RAY_HITS + HK_RAY_HIT_ROW);
      rp_store(b, nir_vec2(b, geom, leaf_lo), at, HK_RAY_HITS + 2 * HK_RAY_HIT_ROW);
      rp_store(b,
               nir_vec2(b, nir_ior(b, halves[0], nir_ishl_imm(b, halves[1], 16)),
                        nir_ior(b, nir_iand_imm(b, p->word, 0xffff),
                                nir_ishl_imm(b, halves[2], 16))),
               at, HK_RAY_HITS + 3 * HK_RAY_HIT_ROW);
      nir_store_var(b, h->n, nir_iadd_imm(b, k, 1), 1);
   }
   nir_pop_if(b, NULL);
}

/* The group's end: the count kept; with more than eight waiting the ray is
 * handed back (code 3 and CommittedCommon bit 62, Metal's query's test:
 * the count + 8 past its capacity), else the group's code, or the unit's
 * own request for the ray back
 */
static nir_def *
rp_hits_end(nir_builder *b, struct hk_rp *p, struct rp_hits *h, nir_def *rec8,
            nir_def *code)
{
   nir_def *k = nir_load_var(b, h->n);
   rp_store(b, k, rec8, HK_RAY_HB_META);
   nir_def *full = nir_ugt_imm(b, k, HK_RAY_HIT_SLOTS - HK_RAY_HIT_GROUP);
   nir_push_if(b, full);
   {
      nir_def *cc = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_COMMITTED + 4);
      rp_store(b, nir_ior_imm(b, cc, 1u << 30), rec8, HK_RAY_COMMITTED + 4);
   }
   nir_pop_if(b, NULL);
   nir_def *back = rp_hand_back(b, p, rec8, code);
   return nir_bcsel(b, full, nir_imm_int(b, 3), back);
}

/* The miss: the default entry's and every leaf's but ours (Apple's
 * agx.commit_parallel_miss, o_miss.ll): the group's first lane answers code
 * 1 and the slot, no copy bit, nothing here, the walk goes on
 */
static void
rp_miss(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);

   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      nir_def *code = rp_hand_back(b, &p, rp_rec8(b, &p), nir_imm_int(b, 1));
      rp_reply(b, &p, nir_ior(b, nir_ishl_imm(b, code, 13), p.vrid));
   }
   nir_pop_if(b, NULL);
}

/* The ray in the instance's object space, for the push: its options (word 7
 * bits 19:16), origin, direction and tmax
 */
struct rp_object {
   nir_def *options, *tmax, *o[3], *d[3];
};

static struct rp_object
rp_push_transform(nir_builder *b, nir_def *leaf, nir_def *world, nir_def *flags)
{
   struct rp_object x;

   /* the ray's options (word 7 bits 19:16), less the culls if the
    * instance disables them
    */
   nir_def *r0 = nir_load_scs_agx(b, 4, 32, world, .base = 0);
   nir_def *r1 = nir_load_scs_agx(b, 4, 32, world, .base = 0x10);
   nir_def *options = nir_iand_imm(b, nir_channel(b, r1, 3), 0xf0000);
   x.options = nir_bcsel(b, nir_test_mask(b, flags, 1),
                         nir_iand_imm(b, options, ~0xc0000), options);
   x.tmax = nir_channel(b, r1, 2);
   nir_def *o[3] = {nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                    nir_channel(b, r1, 0)};
   nir_def *d[3] = {nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                    nir_channel(b, r1, 1)};

   /* The transform, 12 floats by columns (column c, row r at 3 c + r),
    * in three vec4s, each taken in before the next is loaded
    */
   for (unsigned q = 0; q < 3; ++q) {
      nir_def *m = nir_load_global(b, 4, 32, nir_iadd_imm(b, leaf, 0x10 + 16 * q),
                                   .align_mul = 16);
      for (unsigned j = 0; j < 4; ++j) {
         unsigned i = 4 * q + j, c = i / 3, r = i % 3;
         nir_def *mi = nir_channel(b, m, j);
         if (c == 3) {
            x.o[r] = nir_fadd(b, x.o[r], mi);
         } else if (c == 0) {
            x.o[r] = nir_fmul(b, mi, o[0]);
            x.d[r] = nir_fmul(b, mi, d[0]);
         } else {
            x.o[r] = nir_ffma(b, mi, o[c], x.o[r]);
            x.d[r] = nir_ffma(b, mi, d[c], x.d[r]);
         }
      }
   }

   return x;
}

/* Whether the object-space ray, over tmin to tmax, misses the instance's box
 * for certain, as Apple's push tests it (agx.cliqueS_transform_and_commit,
 * label 1870): the slab test on the box grown by the error the triangle test
 * can make. Apple grows it by 5 x 2^-24 of the reach (word 7's key before it
 * is rounded) and rounds each step outward (a bcsel and an fmul a step);
 * here it grows by four times that, and the rest covers the roundings of
 * this test's steps (with the reciprocal's, under 6 x 2^-24 of the reach)
 * and of the triangle's t. Exact, so that the sum is not reordered, but the
 * reciprocal, whose exact form is four instructions more.
 *
 * It lets the ray in when it cannot tell: a NaN (0 x infinity for a ray along
 * a face, a coordinate that is not finite) drops its own bound, for fmax_agx
 * and fmin_agx return the other operand.
 */
static nir_def *
rp_instance_miss(nir_builder *b, const struct hk_ray_axes *a, nir_def *const d[3],
                 nir_def *tmin, nir_def *tmax)
{
   const uint32_t math = b->fp_math_ctrl;
   const uint32_t exact = nir_fp_exact | nir_fp_preserve_nan | nir_fp_preserve_inf;
   nir_def *t0 = tmin, *t1 = tmax;

   b->fp_math_ctrl = exact;
   nir_def *grow = nir_fmul_imm(b, a->reach, uif(0x35A00000));
   for (unsigned i = 0; i < 3; ++i) {
      /* the corners as a and 1/d have them, the signs turned: -1/d. Its
       * sign, not d's, picks the near one: -0 is below no zero
       */
      nir_def *lo = nir_fadd(b, a->lo[i], grow);
      nir_def *hi = nir_fsub(b, a->hi[i], grow);
      b->fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf;
      nir_def *inv = nir_frcp(b, nir_fneg(b, d[i]));
      b->fp_math_ctrl = exact;
      nir_def *back = nir_flt(b, nir_imm_float(b, 0.0), inv);
      t0 = nir_fmax_agx(b, t0, nir_fmul(b, nir_bcsel(b, back, hi, lo), inv));
      t1 = nir_fmin_agx(b, t1, nir_fmul(b, nir_bcsel(b, back, lo, hi), inv));
   }
   nir_def *miss = nir_flt(b, t1, t0);

   b->fp_math_ctrl = math;
   return miss;
}

/* What the push of an entered instance answers and records: the reply, the
 * token's +0x80 word, update_bvh, the Header and the candidate instance leaf
 */
static void
rp_push_enter(nir_builder *b, struct hk_rp *p, nir_def *leaf, nir_def *rec8,
              nir_def *head, nir_def *inst, nir_def *h)
{
   nir_def *flags = nir_channel(b, head, 2);
   /* The bottom level's walk keeps the query's flags. On the candidate
    * path their bit 0 (force opaque) makes the unit start the quad's
    * program at every leaf, and the instance's forced opacity goes only
    * in the Header's 15:14 (below), which that program reads. Apple's
    * push also puts it in flags 1:0 (1 opaque, 2 not) with a function table
    * (agx.cliqueS_transform_and_commit). A leaf the unit does not take as
    * opaque starts entry 2 + 8 x the +0x80 word's slot, not D's entry (spec
    * ray-tracing.md, User intersection functions): with flags 1:0 = 2 and
    * the word Apple's, an instance at SBT offset k started the miss in entry
    * 2 + 8 k and its triangles were lost (#757: 27 of 35 rays right with an
    * instance of each kind). A pipeline trace with a user slot names it in
    * the +0x80 word, so its instances force their opacity in the flags as
    * Apple's: the leaves of one forced non-opaque start the slot's program,
    * the opaque ones too, and none is handed back.
    */
   nir_def *f6 = nir_iand_imm(b, nir_ushr_imm(b, h, 1), 0x3f);
   if (p->user) {
      nir_def *force = nir_bcsel(
         b, nir_test_mask(b, flags, 8), nir_imm_int(b, 2),
         nir_bcsel(b, nir_test_mask(b, flags, 4), nir_imm_int(b, 1),
                   nir_imm_int(b, 0)));
      nir_def *keep = nir_ior(b, nir_test_mask(b, h, 0xc000),
                              nir_ieq_imm(b, nir_channel(b, inst, 1), 0));
      f6 = nir_bcsel(b, keep, f6, nir_ior(b, f6, force));
   }
   /* With user slots the +0x80 word is the record's InstanceData +4 alone:
    * a pipeline trace's slot (hk_nir_lower_ray_queries.c), every instance
    * of it the same, its program reading the instance's SBT offset itself;
    * 0 for the other queries, which force opaque and so never reach a slot.
    * Otherwise Apple's: the instance's offset added.
    */
   nir_def *slot_word = p->user
                           ? nir_channel(b, inst, 1)
                           : nir_iadd(b, nir_ushr_imm(b, flags, 4),
                                      nir_channel(b, inst, 1));
   nir_def *ray_flags = nir_ishl_imm(b, f6, 16);
   rp_reply(b, p, nir_ior(b, ray_flags, nir_ior_imm(b, p->vrid, 0x1000)));
   rp_store(b, slot_word, nir_iadd(b, p->token, nir_imul_imm(b, p->lane, 4)), 0x80);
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
   if (hk_hwrt_cand()) {
      nir_def *inst_force = nir_bcsel(
         b, nir_test_mask(b, flags, 8), nir_imm_int(b, 0x8000),
         nir_bcsel(b, nir_test_mask(b, flags, 4), nir_imm_int(b, 0x4000),
                   nir_imm_int(b, 0)));
      h2 = nir_ior(b, h2,
                   nir_bcsel(b, nir_test_mask(b, h, 0xc000),
                             nir_imm_int(b, 0), inst_force));
   }
   rp_store(b, h2, rec8, HK_RAY_HEADER);
   nir_def *rec6 = rp_rec6(b, p);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, leaf);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, leaf);
   rp_store(b, nir_u2u16(b, lo), rec6, HK_RAY_LEAF + 0xc0);
   rp_store(b, nir_u2u16(b, nir_ushr_imm(b, lo, 16)), rec6, HK_RAY_LEAF + 0xc2);
   rp_store(b, nir_u2u16(b, hi), rec6, HK_RAY_LEAF + 0xc4);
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
 * With cull (HK_PERFTEST=instcull) a ray that misses the instance's box is
 * skipped too, as Apple's push skips it: the top level's nodes only hold a
 * world-space box around the turned box. The box is the bottom level's
 * bounds as the top level's build read them, which its world-space boxes
 * were made from.
 *
 * The instance leaf (encode_g15.comp, write_instance_leaf): +0x04 the heap
 * entry, +0x08 the binding-table offset << 4 | Vulkan's instance flags,
 * +0x0C the mask, +0x10 the world-to-object transform by columns, +0x40 the
 * bottom level's bounds.
 */
static void
rp_push_build(nir_builder *b, bool cull, bool user)
{
   struct hk_rp p = rp_begin(b);
   p.user = user;
   nir_def *leaf = rp_leaf(b, &p, p.lane);
   nir_def *rec8 = rp_rec8(b, &p);
   nir_def *head = nir_load_global(b, 4, 32, leaf, .align_mul = 64);
   nir_def *inst = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_INSTANCE);
   nir_def *mask = nir_iand(b, nir_channel(b, inst, 0), nir_channel(b, head, 3));
   /* three replies share it */
   if (cull)
      p.reply = rp_reply_at(b, &p);

   nir_push_if(b, nir_ine_imm(b, nir_iand_imm(b, mask, 0xff), 0));
   {
      nir_def *flags = nir_channel(b, head, 2);
      nir_def *hdr =
         nir_load_scs_agx(b, cull ? 2 : 1, 32, rec8, .base = HK_RAY_HEADER);
      nir_def *h = nir_channel(b, hdr, 0);

      /* Without the test, Apple's order (o_push1.ll; Run 1's inst2-push-apple
       * descended): the reply, the token's +0x80 word and update_bvh, then
       * the record and the ray, which leaves the transform the most registers
       */
      if (!cull)
         rp_push_enter(b, &p, leaf, rec8, head, inst, h);

      nir_def *world = rp_ray(b, &p);
      struct rp_object x = rp_push_transform(b, leaf, world, flags);
      nir_def *bmin =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x40), .align_mul = 64);
      nir_def *bmax =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x4c), .align_mul = 4);
      nir_def *od = nir_vec(b, x.d, 3);
      struct hk_ray_axes axes =
         hk_nir_ray_axes(b, nir_vec(b, x.o, 3), od, bmin, bmax);

      nir_if *enter = NULL;
      if (cull) {
         enter = nir_push_if(b, nir_inot(b, rp_instance_miss(b, &axes, x.d,
                                                             nir_channel(b, hdr, 1),
                                                             x.tmax)));
         rp_push_enter(b, &p, leaf, rec8, head, inst, h);
      }

      nir_def *w7 = hk_nir_ray_axes_word7(b, &axes, od, x.options);
      nir_def *obj = nir_iadd_imm(b, world, HK_RAY_OBJECT);
      rp_store(b, nir_vec4(b, x.o[0], x.d[0], x.o[1], x.d[1]), obj, 0);
      rp_store(b, nir_vec4(b, x.o[2], x.d[2], x.tmax, w7), obj, 0x10);

      if (cull) {
         nir_push_else(b, enter);
         {
            rp_reply(b, &p, nir_ior_imm(b, p.vrid, 1 << 13));
         }
         nir_pop_if(b, enter);
      }
   }
   nir_push_else(b, NULL);
   {
      rp_reply(b, &p, nir_ior_imm(b, p.vrid, 1 << 13));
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

      rp_reply(b, &p,
               nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000)));
   }
   nir_pop_if(b, NULL);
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
 * here; a non-opaque leaf's hits nearer than the nearest committed are kept
 * for the issuing kernel (rp_hits_add), which hands them to the shader as
 * candidates. With accept-first and a commit here the ray ends (code 2) and
 * the hits kept are dropped.
 */
static void
rp_quad_cand(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);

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
      nir_store_var(b, best, nir_channel(b, r1, 2), 1);
      nir_store_var(b, hit, nir_imm_false(b), 1);
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      struct rp_hits hs = rp_hits_begin(b, &p, rec8);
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
               /* each triangle nearer than the nearest committed, kept */
               nir_def *lo = nir_unpack_64_2x32_split_x(b, leaf);
               for (unsigned tri = 0; tri < 2; ++tri) {
                  struct hk_g15_tri x =
                     hk_g15_tri_test(b, leaf, nir_imm_int(b, tri), &r, tmin,
                                     nir_load_var(b, best));
                  nir_push_if(b, x.hit);
                  {
                     nir_def *geom = nir_ior(
                        b, x.geom,
                        nir_bcsel(b, x.front, nir_imm_int(b, 1u << 31), nir_imm_int(b, 0)));
                     rp_hits_add(b, &p, &hs, rec8, x.t, x.u, x.v, x.prim, geom,
                                 nir_ior_imm(b, lo, tri));
                  }
                  nir_pop_if(b, NULL);
               }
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
      nir_def *code2 = rp_hits_end(b, &p, &hs, rec8, code);
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, code2, code);

      rp_reply(b, &p,
               nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000)));
   }
   nir_pop_if(b, NULL);
}

/* A leaf's two triangles, T0 = (v0, v1, v2) and T1 = (v2, v1, v3), as
 * rp_triangle tests each, tested together: the four vertices sheared once,
 * the shared edge computed once and the tie-break behind one if. The same
 * operations in the same order, so the same hits bit for bit but the sign of a
 * zero barycentric (W1, the shared edge, is U0 negated).
 */
struct rp_pair {
   nir_def *hit[2], *t[2], *front[2], *e[2][3], *rcp[2];
};

/* rp_triangle's inside test with the tie-break, for a triangle the ray may be
 * on an edge or a vertex of: U, V and W of one sign, the zero ones' edges and
 * vertices this triangle's, its det not 0
 */
static nir_def *
rp_inside_edge(nir_builder *b, nir_def *A[3], nir_def *B[3], nir_def *C[3],
               nir_def *e[3], nir_def *det)
{
   nir_def *neg = nir_imm_false(b), *pos = nir_imm_false(b);
   for (unsigned i = 0; i < 3; ++i) {
      neg = nir_ior(b, neg, nir_flt_imm(b, e[i], 0.0));
      pos = nir_ior(b, pos, nir_fgt_imm(b, e[i], 0.0));
   }
   nir_def *ea = nir_feq_imm(b, e[0], 0.0);
   nir_def *eb = nir_feq_imm(b, e[1], 0.0);
   nir_def *ec = nir_feq_imm(b, e[2], 0.0);
   uint32_t math = b->fp_math_ctrl;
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
   b->fp_math_ctrl = math;
   nir_def *vertex = nir_ior(b, va, nir_ior(b, vb, vc));
   nir_def *edge = nir_ior(b, ea, nir_ior(b, eb, ec));
   nir_def *ours = nir_ior(b, nir_inot(b, edge),
                           nir_iand(b, on_edge,
                                    nir_ior(b, nir_inot(b, vertex), on_vertex)));
   return nir_iand(b, nir_iand(b, ours, nir_fneu_imm(b, det, 0.0)),
                   nir_inot(b, nir_iand(b, neg, pos)));
}

static struct rp_pair
rp_triangle_pair(nir_builder *b, nir_def *leaf, const struct hk_g15_wbw *r,
                 nir_def *tmin, nir_def *tmax)
{
   /* the rows of kx, ky and kz, a vertex a component */
   nir_def *v[4][3];
   nir_def *row[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *at = nir_iadd(b, leaf, nir_u2u64(b, nir_iadd_imm(b, r->row[i], 4)));
      row[i] = nir_load_global(b, 4, 32, at, .align_mul = 4);
   }
   for (unsigned n = 0; n < 4; ++n) {
      nir_def *p[3];
      for (unsigned i = 0; i < 3; ++i)
         p[i] = nir_fsub(b, nir_channel(b, row[i], n), r->o[i]);
      v[n][0] = nir_ffma(b, nir_fneg(b, r->s[0]), p[2], p[0]);
      v[n][1] = nir_ffma(b, nir_fneg(b, r->s[1]), p[2], p[1]);
      v[n][2] = nir_fmul(b, r->s[2], p[2]);
   }

   static const unsigned corner[2][3] = {{0, 1, 2}, {2, 1, 3}};
   struct rp_pair x;

   /* exact: rp_triangle */
   uint32_t math = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   for (unsigned k = 0; k < 2; ++k) {
      nir_def **A = v[corner[k][0]], **B = v[corner[k][1]], **C = v[corner[k][2]];
      x.e[k][0] = nir_fsub(b, nir_fmul(b, C[0], B[1]), nir_fmul(b, C[1], B[0]));
      x.e[k][1] = nir_fsub(b, nir_fmul(b, A[0], C[1]), nir_fmul(b, A[1], C[0]));
      x.e[k][2] = k == 0 ? nir_fsub(b, nir_fmul(b, B[0], A[1]), nir_fmul(b, B[1], A[0]))
                         : nir_fneg(b, x.e[0][0]);
   }
   /* W + (U + V), the order rp_triangle's is compiled to: the sum of three
    * rounds by its order, and the hits' last bits follow it
    */
   nir_def *det[2];
   for (unsigned k = 0; k < 2; ++k)
      det[k] = nir_fadd(b, x.e[k][2], nir_fadd(b, x.e[k][0], x.e[k][1]));
   b->fp_math_ctrl = math;

   /* No edge 0: inside when the three have one sign (a NaN's t fails below), so
    * their signs compare as bits and det is not 0. T1's W is U0 negated.
    */
   nir_def *U0 = x.e[0][0], *V0 = x.e[0][1], *W0 = x.e[0][2];
   nir_def *U1 = x.e[1][0], *V1 = x.e[1][1];
   nir_def *inside[2] = {
      nir_ige_imm(b, nir_ior(b, nir_ixor(b, U0, V0), nir_ixor(b, U0, W0)), 0),
      nir_ige_imm(b,
                  nir_ior(b, nir_ixor(b, U1, V1), nir_inot(b, nir_ixor(b, U1, U0))),
                  0),
   };

   /* the smallest of the five edges is 0: the rare case, with the tie-break */
   nir_def *least = U0, *others[4] = {V0, W0, U1, V1};
   for (unsigned i = 0; i < 4; ++i) {
      least = nir_bcsel(b, nir_flt(b, nir_fabs(b, others[i]), nir_fabs(b, least)),
                        others[i], least);
   }
   nir_def *exact[2];
   nir_push_if(b, nir_feq_imm(b, least, 0.0));
   {
      for (unsigned k = 0; k < 2; ++k) {
         exact[k] = rp_inside_edge(b, v[corner[k][0]], v[corner[k][1]],
                                   v[corner[k][2]], x.e[k], det[k]);
      }
   }
   nir_pop_if(b, NULL);
   for (unsigned k = 0; k < 2; ++k)
      inside[k] = nir_if_phi(b, exact[k], inside[k]);

   for (unsigned k = 0; k < 2; ++k) {
      nir_def **A = v[corner[k][0]], **B = v[corner[k][1]], **C = v[corner[k][2]];
      nir_def *U = x.e[k][0], *V = x.e[k][1], *W = x.e[k][2];
      nir_def *T = nir_ffma(b, U, A[2], nir_ffma(b, V, B[2], nir_fmul(b, W, C[2])));

      x.rcp[k] = nir_frcp(b, det[k]);
      x.t[k] = nir_fmul(b, T, x.rcp[k]);
      x.front[k] = nir_ixor(b, nir_fgt_imm(b, det[k], 0.0), r->flip);
      nir_def *culled = nir_bcsel(b, x.front[k], r->cull_front, r->cull_back);
      nir_def *hit = nir_iand(b, inside[k],
                              nir_iand(b, nir_flt(b, tmin, x.t[k]),
                                       nir_flt(b, x.t[k], tmax)));
      x.hit[k] = nir_iand(b, hit, nir_inot(b, culled));
   }
   return x;
}

/* A hit's IDs and barycentrics, as hk_g15_tri_test gives them */
static void
rp_hit_words(nir_builder *b, nir_def *ids, nir_def *tri1, nir_def *e[3],
             nir_def *rcp, nir_def *front, nir_def **prim, nir_def **geom,
             nir_def **u, nir_def **v)
{
   nir_def *id = nir_bcsel(b, tri1, nir_channel(b, ids, 2), nir_channel(b, ids, 1));
   nir_def *rot = nir_ushr_imm(b, id, 30);
   nir_def *r0 = nir_ieq_imm(b, rot, 0), *r1 = nir_ieq_imm(b, rot, 1);
   *u = nir_fmul(b, nir_bcsel(b, r0, e[1], nir_bcsel(b, r1, e[0], e[2])), rcp);
   *v = nir_fmul(b, nir_bcsel(b, r0, e[2], nir_bcsel(b, r1, e[1], e[0])), rcp);
   *prim = nir_iand_imm(b, id, 0x3fffffff);
   *geom = nir_ior(b, nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff),
                   nir_bcsel(b, front, nir_imm_int(b, 1u << 31), nir_imm_int(b, 0)));
}

/* A hit appended to the record at slot k, as rp_hits_add */
static void
rp_hit_store(nir_builder *b, struct hk_rp *p, nir_def *rec8, nir_def *k,
             nir_def *t, nir_def *u, nir_def *v, nir_def *prim, nir_def *geom,
             nir_def *leaf_lo, nir_def *inst_lo, nir_def *inst_hi)
{
   nir_push_if(b, nir_ult_imm(b, k, HK_RAY_HIT_SLOTS));
   {
      nir_def *at = nir_iadd(b, rec8, nir_imul_imm(b, k, HK_RAY_HIT_STRIDE));
      rp_store(b, nir_vec2(b, t, u), at, HK_RAY_HITS);
      rp_store(b, nir_vec2(b, v, prim), at, HK_RAY_HITS + HK_RAY_HIT_ROW);
      rp_store(b, nir_vec2(b, geom, leaf_lo), at, HK_RAY_HITS + 2 * HK_RAY_HIT_ROW);
      rp_store(b,
               nir_vec2(b, inst_lo,
                        nir_ior(b, nir_iand_imm(b, p->word, 0xffff),
                                nir_ishl_imm(b, inst_hi, 16))),
               at, HK_RAY_HITS + 3 * HK_RAY_HIT_ROW);
   }
   nir_pop_if(b, NULL);
}

/* The smaller of two t, neither a NaN */
static nir_def *
rp_nearer(nir_builder *b, nir_def *x, nir_def *y)
{
   return nir_bcsel(b, nir_flt(b, x, y), x, y);
}

/* rp_quad_cand with a lane a leaf (unless HK_PERFTEST=tri1), as Apple's: the
 * unit gives a ray up to four lanes (the entry's word, HK_RAY_W1_SLOT), next to
 * each other, each with a leaf of its own at token + 0x40 + 4 lane and the
 * group's count and the lane's index in it at token + 2 lane. Every lane tests
 * its leaf against the ray's tmax, then:
 *
 * - Opaque hits: each lane reads the others' nearest t by shuffles (Apple's
 *   agx.commit_parallel.triangle compares the same way). The nearest lane
 *   commits, the first of two equal ones, which is the one rp_quad_cand keeps;
 *   all know the group's nearest t.
 * - Non-opaque hits nearer than that are kept in the ray's record, the lanes in
 *   order: a lane's slot is the hits of the lanes before it (ballots).
 *   rp_quad_cand also keeps some hits past an opaque one it meets later in the
 *   group; the issuing kernel drops those.
 * - The first lane answers for the ray, as rp_quad_cand.
 *
 * No lane reads what another lane stored: the committing lane writes the
 * hand-back's bit itself, the first lane writes it only when no lane commits.
 */
static void
rp_quad_cand4(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);
   nir_def *rec8 = rp_rec8(b, &p);
   nir_def *ray = nir_iadd_imm(b, rp_ray(b, &p), HK_RAY_OBJECT);
   nir_def *hdr = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_HEADER);
   nir_def *h = nir_channel(b, hdr, 0);
   nir_def *tmin = nir_channel(b, hdr, 1);
   nir_def *r0 = nir_load_scs_agx(b, 4, 32, ray, .base = 0);
   nir_def *r1 = nir_load_scs_agx(b, 4, 32, ray, .base = 0x10);
   nir_def *kept = nir_iand_imm(
      b, nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HB_META), 0x1f);
   nir_def *o = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                         nir_channel(b, r1, 0));
   nir_def *d = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                         nir_channel(b, r1, 1));
   nir_def *w7 = nir_channel(b, r1, 3);
   nir_def *tmax = nir_channel(b, r1, 2);
   struct hk_g15_wbw r;
   hk_g15_wbw_init(b, o, d, w7, h, &r);

   /* the leaf's opacity and culls: rp_quad_cand */
   nir_def *leaf = rp_leaf(b, &p, p.lane);
   nir_def *type = nir_load_global(b, 1, 32, leaf, .align_mul = 64);
   nir_def *forced = nir_ubitfield_extract_imm(b, h, 14, 2);
   nir_def *opaque =
      nir_iand(b,
               nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, type, 31), 8),
                       nir_ieq_imm(b, forced, 1)),
               nir_ine_imm(b, forced, 2));
   nir_def *culled = nir_bcsel(
      b, opaque, nir_ine_imm(b, nir_ubitfield_extract_imm(b, h, 17, 1), 0),
      nir_ine_imm(b, nir_ubitfield_extract_imm(b, h, 18, 1), 0));
   culled = nir_ior(b, culled, nir_ieq_imm(b, nir_iand_imm(b, h, 0x18), 0x18));

   struct rp_pair x = rp_triangle_pair(b, leaf, &r, tmin, tmax);
   for (unsigned k = 0; k < 2; ++k)
      x.hit[k] = nir_iand(b, x.hit[k], nir_inot(b, culled));

   /* this lane's nearest opaque hit, T0 of two equal ones */
   nir_def *inf = nir_imm_float(b, INFINITY);
   nir_def *far1 = nir_inot(b, nir_iand(b, x.hit[1], nir_flt(b, x.t[1], x.t[0])));
   nir_def *tri1 = nir_inot(
      b, nir_iand(b, x.hit[0], nir_ior(b, nir_inot(b, opaque), far1)));
   nir_def *t = nir_bcsel(b, tri1, x.t[1], x.t[0]);
   nir_def *mine = nir_bcsel(
      b, nir_iand(b, opaque, nir_ior(b, x.hit[0], x.hit[1])), t, inf);

   /* the group's, of the lanes before this one and of those after it; a
    * count of 0 read as 1, as rp_quad_cand does (the unit gave 1 to 4) */
   nir_def *count = nir_umax(b, p.count, nir_imm_int(b, 1));
   nir_def *before = NULL, *after = NULL;
   for (unsigned k = 1; k < 4; ++k) {
      nir_def *up = nir_bcsel(b, nir_uge_imm(b, p.index, k),
                              nir_simd_shuffle_up_agx(b, mine, .base = k), inf);
      nir_def *down =
         nir_bcsel(b, nir_ult(b, nir_iadd_imm(b, p.index, k), count),
                   nir_simd_shuffle_down_agx(b, mine, .base = k), inf);
      before = k == 1 ? up : rp_nearer(b, up, before);
      after = k == 1 ? down : rp_nearer(b, down, after);
   }
   nir_def *commits = nir_iand(b, nir_flt(b, mine, before), nir_fge(b, after, mine));
   nir_def *nearest = rp_nearer(b, mine, rp_nearer(b, before, after));
   nir_def *found = nir_flt(b, nearest, inf);

   /* the non-opaque hits to keep, and their slots */
   nir_def *keep[2], *votes[2];
   for (unsigned k = 0; k < 2; ++k) {
      keep[k] = nir_iand(b, nir_iand(b, x.hit[k], nir_inot(b, opaque)),
                         nir_flt(b, x.t[k], nearest));
      votes[k] = nir_ballot(b, 1, 32, keep[k]);
   }
   nir_def *group =
      nir_ishl(b, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), count), -1),
               nir_isub(b, p.lane, p.index));
   nir_def *lower = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), p.lane), -1);
   nir_def *slot = kept, *total = kept;
   for (unsigned k = 0; k < 2; ++k) {
      votes[k] = nir_iand(b, votes[k], group);
      slot = nir_iadd(b, slot, nir_bit_count(b, nir_iand(b, votes[k], lower)));
      total = nir_iadd(b, total, nir_bit_count(b, votes[k]));
   }
   total = nir_umin(b, total, nir_imm_int(b, HK_RAY_HIT_SLOTS));

   /* the ray's answer: rp_quad_cand and rp_hits_end */
   nir_def *ends = nir_iand(b, found, nir_ine_imm(b, nir_ubitfield_extract_imm(b, w7, 16, 1), 0));
   nir_def *back = nir_iand(
      b, nir_inot(b, ends),
      nir_ior(b, nir_ugt_imm(b, total, HK_RAY_HIT_SLOTS - HK_RAY_HIT_GROUP),
              nir_ine_imm(b, nir_ushr_imm(b, p.word, 16), 0)));

   nir_push_if(b, nir_ior(b, commits, nir_ior(b, keep[0], keep[1])));
   {
      /* the triangle committed, or the first of those kept */
      nir_def *two = nir_bcsel(b, opaque, tri1, nir_inot(b, keep[0]));
      nir_def *e[3];
      for (unsigned i = 0; i < 3; ++i)
         e[i] = nir_bcsel(b, two, x.e[1][i], x.e[0][i]);
      nir_def *ids =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
      nir_def *prim, *geom, *u, *v;
      rp_hit_words(b, ids, two, e, nir_bcsel(b, two, x.rcp[1], x.rcp[0]),
                   nir_bcsel(b, two, x.front[1], x.front[0]), &prim, &geom, &u, &v);
      nir_def *lo = nir_unpack_64_2x32_split_x(b, leaf);
      nir_def *leaf_tri = nir_ior(b, lo, nir_b2i32(b, two));

      /* the instance leaf the walk is in */
      nir_def *rec6 = rp_rec6(b, &p);
      nir_def *halves[3];
      for (unsigned i = 0; i < 3; ++i)
         halves[i] = nir_load_scs_agx(b, 1, 16, rec6, .base = HK_RAY_LEAF + 0xc0 + 2 * i);

      nir_push_if(b, opaque);
      {
         rp_store(b,
                  nir_vec2(b, nir_ior_imm(b, prim, 1u << 30),
                           nir_ior(b, geom, nir_ishl_imm(b, nir_b2i32(b, back), 30))),
                  rec8, HK_RAY_COMMITTED);
         rp_store(b, nir_vec2(b, u, v), rec8, HK_RAY_TRIANGLE);
         nir_def *rec4 = rp_rec4(b, &p);
         rp_store(b, leaf_tri, rec4, HK_RAY_PRIM_LO);
         rp_store(b, nir_iand_imm(b, p.word, 0xffff), rec4, HK_RAY_PRIM_HI);
         rp_store(b, mine, ray, 0x18);
         for (unsigned i = 0; i < 3; ++i)
            rp_store(b, halves[i], rec6, HK_RAY_LEAF + 2 * i);
         rp_store(b, nir_ior_imm(b, nir_iand_imm(b, h, ~0x1f000000u), 0x01000000),
                  rec8, HK_RAY_HEADER);
      }
      nir_push_else(b, NULL);
      {
         nir_def *inst_lo = nir_ior(b, nir_u2u32(b, halves[0]),
                                    nir_ishl_imm(b, nir_u2u32(b, halves[1]), 16));
         nir_def *inst_hi = nir_u2u32(b, halves[2]);
         rp_hit_store(b, &p, rec8, slot, nir_bcsel(b, two, x.t[1], x.t[0]), u, v,
                      prim, geom, leaf_tri, inst_lo, inst_hi);
         /* both triangles of a folded quad */
         nir_push_if(b, nir_iand(b, keep[0], keep[1]));
         {
            rp_hit_words(b, ids, nir_imm_true(b), x.e[1], x.rcp[1], x.front[1],
                         &prim, &geom, &u, &v);
            rp_hit_store(b, &p, rec8, nir_iadd_imm(b, slot, 1), x.t[1], u, v, prim,
                         geom, nir_ior_imm(b, lo, 1), inst_lo, inst_hi);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      /* accept-any drops the hits kept (code 2) */
      nir_push_if(b, nir_inot(b, ends));
      rp_store(b, total, rec8, HK_RAY_HB_META);
      nir_pop_if(b, NULL);
      nir_push_if(b, nir_iand(b, back, nir_inot(b, found)));
      {
         nir_def *cc = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_COMMITTED + 4);
         rp_store(b, nir_ior_imm(b, cc, 1u << 30), rec8, HK_RAY_COMMITTED + 4);
      }
      nir_pop_if(b, NULL);
      nir_def *code = nir_bcsel(b, found, nir_imm_int(b, 0), nir_imm_int(b, 1));
      code = nir_bcsel(b, ends, nir_imm_int(b, 2), code);
      code = nir_bcsel(b, back, nir_imm_int(b, 3), code);
      rp_reply(b, &p,
               nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000)));
   }
   nir_pop_if(b, NULL);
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
 * keeps every box the ray meets in its closed interval (tmax included:
 * hk_g15_box_test) as the quad program keeps its hits (rp_hits_add): the
 * issuing kernel hands them to the shader as AABB candidates. The Header's
 * bit 31 (Metal's for a box cull, with u53 bit 4) culls every box.
 */
static void
rp_box_cand(nir_builder *b)
{
   struct hk_rp p = rp_begin(b);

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
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      struct rp_hits hs = rp_hits_begin(b, &p, rec8);
      nir_def *count = nir_umax(b, p.count, nir_imm_int(b, 1));

      nir_push_loop(b);
      {
         nir_def *n = nir_load_var(b, i);
         nir_break_if(b, nir_uge(b, n, count));
         nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);

         nir_def *leaf = rp_leaf(b, &p, nir_iadd(b, p.lane, n));
         nir_def *ids =
            nir_load_global(b, 2, 32, nir_iadd_imm(b, leaf, 0x1c), .align_mul = 4);
         nir_def *gw = nir_channel(b, ids, 0);
         nir_def *opaque, *culled;
         hk_g15_box_flags(b, gw, h, &opaque, &culled);
         nir_push_if(b, nir_inot(b, nir_ior(b, culled, skip)));
         {
            struct hk_g15_box x = hk_g15_box_test(b, leaf, o, inv, tmin, tmax);
            nir_push_if(b, x.hit);
            {
               /* the entry t, no barycentrics, the opacity in bit 31 */
               nir_def *zf = nir_imm_float(b, 0.0);
               nir_def *geom = nir_ior(
                  b, nir_iand_imm(b, gw, 0x3fffffff),
                  nir_bcsel(b, opaque, nir_imm_int(b, 1u << 31), nir_imm_int(b, 0)));
               rp_hits_add(b, &p, &hs, rec8, x.t, zf, zf,
                           nir_iand_imm(b, nir_channel(b, ids, 1), 0x3fffffff), geom,
                           nir_ior_imm(b, nir_unpack_64_2x32_split_x(b, leaf), 2));
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);

      /* the boxes kept as rp_quad_cand keeps its hits; the walk goes on
       * (code 1) unless more than eight wait, or the unit asks for the ray
       */
      nir_def *code = rp_hits_end(b, &p, &hs, rec8, nir_imm_int(b, 1));

      rp_reply(b, &p,
               nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000)));
   }
   nir_pop_if(b, NULL);
}

static void (*const rp_build[HK_RAY_PROGRAMS])(nir_builder *) = {
   [HK_RAY_PROGRAM_MISS] = rp_miss,
   /* the push: rp_push_build */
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

/* A ray program's backend compile; under AGX_MESA_DEBUG one at a time, as
 * the shaders' (hk_compile_nir), so that their dumps do not mix
 */
static void
rp_compile(struct hk_device *dev, nir_shader *nir, struct agx_shader_part *bin)
{
   struct agx_shader_key key = {
      .dev = agx_gather_device_key(&dev->dev),
      .secondary = true,
      .ray_program = true,
   };

   simple_mtx_t *lock = NULL;
   if (agx_get_compiler_debug())
      lock = &hk_device_physical(dev)->debug_compile_lock;

   if (lock)
      simple_mtx_lock(lock);
   agx_compile_shader_nir(nir, &key, bin);
   if (lock)
      simple_mtx_unlock(lock);

   if (bin->info.latency_blocks) {
      perf_debug_dev(&dev->dev, "Ray unit: %u blocks of %s ordered by latency",
                     bin->info.latency_blocks, nir->info.name);
   }
}

/* Compiles program p into bin (bin->binary malloc'ed). Its stub gives it no
 * stack, and the compiler keeps a ray program within r63: a driver program
 * that spilled would fail the assertion here.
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

   if (p == HK_RAY_PROGRAM_QUAD && hk_hwrt_cand() && !HK_PERF(dev, TRI1))
      rp_quad_cand4(&b);
   else if (p == HK_RAY_PROGRAM_QUAD && hk_hwrt_cand())
      rp_quad_cand(&b);
   else if (p == HK_RAY_PROGRAM_PUSH)
      rp_push_build(&b, HK_PERF(dev, INSTCULL), hk_ray_user_enabled(dev));
   else
      rp_build[p](&b);
   nir_barrier_ray_agx(&b, .base = 2312);

   agx_preprocess_nir(b.shader);
   rp_compile(dev, b.shader, bin);
   ralloc_free(b.shader);

   assert(bin->info.stack_size == 0 && bin->info.scratch_size == 0);
   assert(bin->info.nr_gprs <= 128);
}

/* A quad leaf's two triangles against a ray, the four vertices loaded once */
static void
rp_quad_test(nir_builder *b, nir_def *leaf, const struct hk_g15_wbw *r,
             nir_def *tmin, nir_def *tmax, struct rp_hit x[2])
{
   nir_def *v[4][3];
   nir_def *axis[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *at =
         nir_iadd(b, leaf, nir_u2u64(b, nir_iadd_imm(b, r->row[i], 4)));
      axis[i] =
         nir_fsub(b, nir_load_global(b, 4, 32, at, .align_mul = 4), r->o[i]);
   }
   for (unsigned n = 0; n < 4; ++n) {
      nir_def *c[3];
      for (unsigned i = 0; i < 3; ++i)
         c[i] = nir_channel(b, axis[i], n);
      v[n][0] = nir_ffma(b, nir_fneg(b, r->s[0]), c[2], c[0]);
      v[n][1] = nir_ffma(b, nir_fneg(b, r->s[1]), c[2], c[1]);
      v[n][2] = nir_fmul(b, r->s[2], c[2]);
   }
   x[0] = rp_triangle(b, v[0], v[1], v[2], tmin, tmax, r->cull_back,
                      r->cull_front, r->flip);
   x[1] = rp_triangle(b, v[2], v[1], v[3], tmin, tmax, r->cull_back,
                      r->cull_front, r->flip);
}

/* A leaf's inputs read again, the record's address with them, for a block no
 * earlier computation of them dominates (CSE would merge them with it and
 * hold its registers until here)
 */
static struct hk_rp
rp_again(nir_builder *b, const struct hk_rp *p)
{
   struct hk_rp q = *p;
   rp_record(b, &q);
   q.word = nir_load_scs_agx(b, 1, 32, q.token, .base = 0xc4);
   return q;
}

/* A ray-tracing pipeline's user-slot program (hk_rt_pipeline.c): the quad
 * leaf's test as rp_quad_cand's, but a non-opaque leaf's hit nearer than the
 * nearest committed runs the pipeline's any-hit here (hit, the pipeline's
 * builder), as Metal's intersection function wraps its body
 * (AGCLLVMUserIntersectionShaderPass): accepted, it commits as an opaque
 * hit does; with terminate (or the ray's accept-first) the ray ends, code 2.
 * No hit is handed back; the unit's own request for the ray is answered
 * (rp_hand_back), but for an ended ray. The unit starts it at a leaf it does
 * not take as opaque, so the Header's forced opacity (15:14) and culls (17,
 * 18, 4:3) are read again here: a leaf forced opaque commits without the
 * any-hit.
 *
 * Metal's form, which keeps the ray in SCS memory around the body, not in
 * registers (agx.ray_driver_test_hit, has_more_results, commit_parallel):
 * both triangles tested, the nearer first, the other only if that one is
 * ignored; the any-hit's values read where it starts; a commit writes t over
 * the ray's tmax, which the next leaf's test reads. Held across the any-hit:
 * the token, the lane, the ray's slot, the loop's counter, the two hits'
 * t, u and v. The earlier form held the ray, its test's shear, the record's
 * addresses and the descriptor sets' (92 registers with Cyberpunk 2077's
 * alpha tests against r0-r63).
 */
static void
rp_user_quad_loop(nir_builder *b, hk_ray_user_hit_fn hit_fn, void *data)
{
   struct hk_rp p = rp_begin_lane(b);

   nir_push_if(b, nir_ieq_imm(b, p.index, 0));
   {
      p.index = nir_imm_int(b, 0);

      nir_function_impl *impl = b->impl;
      nir_variable *hit =
         nir_local_variable_create(impl, glsl_bool_type(), "hit");
      nir_variable *end =
         nir_local_variable_create(impl, glsl_bool_type(), "end");
      nir_variable *i = nir_local_variable_create(impl, glsl_uint_type(), "i");
      /* the leaf's hits: t, u, v; the triangle (bit 0), the front face (1) */
      nir_variable *x_tuv[2], *x_info[2], *x_has[2], *x_opaque;
      for (unsigned j = 0; j < 2; ++j) {
         x_tuv[j] = nir_local_variable_create(impl, glsl_vec_type(3), "tuv");
         x_info[j] = nir_local_variable_create(impl, glsl_uint_type(), "info");
         x_has[j] = nir_local_variable_create(impl, glsl_bool_type(), "has");
      }
      x_opaque = nir_local_variable_create(impl, glsl_bool_type(), "opaque");

      nir_store_var(b, hit, nir_imm_false(b), 1);
      nir_store_var(b, end, nir_imm_false(b), 1);
      nir_store_var(b, i, nir_imm_int(b, 0), 1);
      nir_def *count = nir_umax(b, p.count, nir_imm_int(b, 1));

      nir_push_loop(b);
      {
         nir_def *n = nir_load_var(b, i);
         nir_break_if(b, nir_ior(b, nir_uge(b, n, count), nir_load_var(b, end)));
         nir_store_var(b, i, nir_iadd_imm(b, n, 1), 1);
         nir_def *lane = nir_iadd(b, p.lane, n);

         for (unsigned j = 0; j < 2; ++j) {
            nir_store_var(b, x_has[j], nir_imm_false(b), 1);
            nir_store_var(b, x_tuv[j], nir_undef(b, 3, 32), 7);
            nir_store_var(b, x_info[j], nir_undef(b, 1, 32), 1);
         }
         nir_store_var(b, x_opaque, nir_undef(b, 1, 1), 1);

         /* The test, in a block of its own (a quad leaf's type is 8 or 16 in
          * 4:0, so it always runs): nothing it computes is held past it
          */
         struct hk_rp l = p;
         l.word = nir_load_scs_agx(b, 1, 32, p.token, .base = 0xc4);
         nir_def *leaf1 = rp_leaf(b, &l, lane);
         nir_def *type = nir_load_global(b, 1, 32, leaf1, .align_mul = 64);
         nir_push_if(b, nir_test_mask(b, type, 0x18));
         {
            struct hk_rp q = rp_again(b, &p);
            nir_def *rec8 = rp_rec8(b, &q);
            nir_def *ray = nir_iadd_imm(b, rp_ray(b, &q), HK_RAY_OBJECT);
            nir_def *hdr =
               nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_HEADER);
            nir_def *h = nir_channel(b, hdr, 0);
            nir_def *tmin = nir_channel(b, hdr, 1);
            nir_def *r0 = nir_load_scs_agx(b, 4, 32, ray, .base = 0);
            nir_def *r1 = nir_load_scs_agx(b, 4, 32, ray, .base = 0x10);
            nir_def *o = nir_vec3(b, nir_channel(b, r0, 0),
                                  nir_channel(b, r0, 2), nir_channel(b, r1, 0));
            nir_def *d = nir_vec3(b, nir_channel(b, r0, 1),
                                  nir_channel(b, r0, 3), nir_channel(b, r1, 1));
            struct hk_g15_wbw r;
            hk_g15_wbw_init(b, o, d, nir_channel(b, r1, 3), h, &r);

            nir_def *forced = nir_iand_imm(b, h, 0xc000);
            nir_def *opaque =
               nir_iand(b,
                        nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, type, 31), 8),
                                nir_ieq_imm(b, forced, 0x4000)),
                        nir_ine_imm(b, forced, 0x8000));
            nir_def *culled = nir_bcsel(b, opaque, nir_test_mask(b, h, 1 << 17),
                                        nir_test_mask(b, h, 1 << 18));
            culled = nir_ior(b, culled,
                             nir_ieq_imm(b, nir_iand_imm(b, h, 0x18), 0x18));

            struct rp_hit x[2];
            rp_quad_test(b, leaf1, &r, tmin, nir_channel(b, r1, 2), x);
            nir_def *h0 = nir_iand(b, x[0].hit, nir_inot(b, culled));
            nir_def *h1 = nir_iand(b, x[1].hit, nir_inot(b, culled));

            nir_push_if(b, nir_ior(b, h0, h1));
            {
               /* Vulkan's (u, v), as hk_g15_tri_test's */
               nir_def *ids = nir_load_global(
                  b, 3, 32, nir_iadd_imm(b, leaf1, 0x34), .align_mul = 4);
               nir_def *tuv[2], *info[2];
               for (unsigned j = 0; j < 2; ++j) {
                  nir_def *rot =
                     nir_ushr_imm(b, nir_channel(b, ids, 1 + j), 30);
                  nir_def *is0 = nir_ieq_imm(b, rot, 0),
                          *is1 = nir_ieq_imm(b, rot, 1);
                  nir_def *u =
                     nir_bcsel(b, is0, x[j].w[1],
                               nir_bcsel(b, is1, x[j].w[0], x[j].w[2]));
                  nir_def *v =
                     nir_bcsel(b, is0, x[j].w[2],
                               nir_bcsel(b, is1, x[j].w[1], x[j].w[0]));
                  tuv[j] = nir_vec3(b, x[j].t, u, v);
                  info[j] = nir_bcsel(b, x[j].front, nir_imm_int(b, 2 | j),
                                      nir_imm_int(b, j));
               }
               nir_def *swap = nir_iand(
                  b, h1,
                  nir_ior(b, nir_inot(b, h0), nir_flt(b, x[1].t, x[0].t)));
               nir_store_var(b, x_tuv[0], nir_bcsel(b, swap, tuv[1], tuv[0]),
                             7);
               nir_store_var(b, x_tuv[1], nir_bcsel(b, swap, tuv[0], tuv[1]),
                             7);
               nir_store_var(b, x_info[0], nir_bcsel(b, swap, info[1], info[0]),
                             1);
               nir_store_var(b, x_info[1], nir_bcsel(b, swap, info[0], info[1]),
                             1);
               nir_store_var(b, x_has[0], nir_imm_true(b), 1);
               nir_store_var(b, x_has[1], nir_iand(b, h0, h1), 1);
               nir_store_var(b, x_opaque, opaque, 1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);

         /* the hits, the nearer first, until one is accepted: a loop, so the
          * any-hit is inlined once
          */
         nir_push_loop(b);
         {
            nir_break_if(b, nir_inot(b, nir_load_var(b, x_has[0])));
            nir_def *tuv = nir_load_var(b, x_tuv[0]);
            nir_def *info = nir_load_var(b, x_info[0]);

            nir_def *accept = nir_imm_true(b), *term = nir_imm_false(b);
            nir_def *ah_accept, *ah_term;
            nir_push_if(b, nir_inot(b, nir_load_var(b, x_opaque)));
            {
               struct hk_rp q = rp_again(b, &p);
               nir_def *leaf = rp_leaf(b, &q, lane);
               nir_def *rec8 = rp_rec8(b, &q), *rec6 = rp_rec6(b, &q);
               nir_def *world = rp_ray(b, &q);
               nir_def *ids = nir_load_global(
                  b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
               nir_def *tri = nir_iand_imm(b, info, 1);
               nir_def *id =
                  nir_bcsel(b, nir_ieq_imm(b, tri, 0), nir_channel(b, ids, 1),
                            nir_channel(b, ids, 2));

               nir_def *w0 = nir_load_scs_agx(b, 4, 32, world, .base = 0);
               nir_def *w1 = nir_load_scs_agx(b, 4, 32, world, .base = 0x10);
               nir_def *halves[3];
               for (unsigned j = 0; j < 3; ++j) {
                  halves[j] = nir_u2u64(
                     b, nir_load_scs_agx(b, 1, 16, rec6,
                                         .base = HK_RAY_LEAF + 0xc0 + 2 * j));
               }
               struct hk_ray_user_hit uh = {
                  .t = nir_channel(b, tuv, 0),
                  .u = nir_channel(b, tuv, 1),
                  .v = nir_channel(b, tuv, 2),
                  .prim = nir_iand_imm(b, id, 0x3fffffff),
                  .geom = nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff),
                  .front = nir_test_mask(b, info, 2),
                  .leaf = nir_ior(b, leaf, nir_u2u64(b, tri)),
                  .inst = nir_ior(
                     b, nir_ior(b, halves[0], nir_ishl_imm(b, halves[1], 16)),
                     nir_ishl_imm(b, halves[2], 32)),
                  .tmin = nir_load_scs_agx(b, 1, 32, rec8,
                                           .base = HK_RAY_HEADER + 4),
                  .origin =
                     nir_vec3(b, nir_channel(b, w0, 0), nir_channel(b, w0, 2),
                              nir_channel(b, w1, 0)),
                  .dir = nir_vec3(b, nir_channel(b, w0, 1),
                                  nir_channel(b, w0, 3), nir_channel(b, w1, 1)),
                  .udata =
                     nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_USER_DATA),
               };
               hit_fn(b, data, &uh, &ah_accept, &ah_term);
            }
            nir_pop_if(b, NULL);
            accept = nir_if_phi(b, ah_accept, accept);
            term = nir_if_phi(b, ah_term, term);

            nir_push_if(b, accept);
            {
               struct hk_rp q = rp_again(b, &p);
               nir_def *leaf = rp_leaf(b, &q, lane);
               nir_def *rec8 = rp_rec8(b, &q), *rec4 = rp_rec4(b, &q);
               nir_def *ray = nir_iadd_imm(b, rp_ray(b, &q), HK_RAY_OBJECT);
               nir_def *ids = nir_load_global(
                  b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
               nir_def *tri = nir_iand_imm(b, info, 1);
               nir_def *id =
                  nir_bcsel(b, nir_ieq_imm(b, tri, 0), nir_channel(b, ids, 1),
                            nir_channel(b, ids, 2));
               nir_def *prim = nir_iand_imm(b, id, 0x3fffffff);
               nir_def *geom =
                  nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff);
               nir_def *front = nir_ishl_imm(b, nir_iand_imm(b, info, 2), 30);

               rp_store(b, nir_channel(b, tuv, 0), ray, 0x18);
               rp_store(b,
                        nir_vec2(b, nir_ior_imm(b, prim, 1u << 30),
                                 nir_ior(b, geom, front)),
                        rec8, HK_RAY_COMMITTED);
               rp_store(b, nir_channels(b, tuv, 6), rec8, HK_RAY_TRIANGLE);
               rp_store(b, nir_ior(b, nir_unpack_64_2x32_split_x(b, leaf), tri),
                        rec4, HK_RAY_PRIM_LO);
               rp_store(
                  b,
                  nir_iand_imm(b, nir_unpack_64_2x32_split_y(b, leaf), 0xffff),
                  rec4, HK_RAY_PRIM_HI);

               nir_def *w7 = nir_load_scs_agx(b, 1, 32, ray, .base = 0x1c);
               nir_store_var(b, hit, nir_imm_true(b), 1);
               nir_store_var(
                  b, end, nir_ior(b, term, nir_test_mask(b, w7, 1 << 16)), 1);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);

            nir_store_var(b, x_tuv[0], nir_load_var(b, x_tuv[1]), 7);
            nir_store_var(b, x_info[0], nir_load_var(b, x_info[1]), 1);
            nir_store_var(b, x_has[0], nir_load_var(b, x_has[1]), 1);
            nir_store_var(b, x_has[1], nir_imm_false(b), 1);
         }
         nir_pop_loop(b, NULL);
      }
      nir_pop_loop(b, NULL);

      nir_def *code = nir_imm_int(b, 1), *hit_code;
      nir_push_if(b, nir_load_var(b, hit));
      {
         struct hk_rp q = rp_again(b, &p);
         nir_def *rec8 = rp_rec8(b, &q), *rec6 = rp_rec6(b, &q);
         for (unsigned j = 0; j < 3; ++j) {
            rp_store(b,
                     nir_load_scs_agx(b, 1, 16, rec6,
                                      .base = HK_RAY_LEAF + 0xc0 + 2 * j),
                     rec6, HK_RAY_LEAF + 2 * j);
         }
         nir_def *h = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HEADER);
         rp_store(b,
                  nir_ior_imm(b, nir_iand_imm(b, h, ~0x1f000000u), 0x01000000),
                  rec8, HK_RAY_HEADER);
         hit_code = nir_bcsel(b, nir_load_var(b, end), nir_imm_int(b, 2),
                              nir_imm_int(b, 0));
      }
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, hit_code, code);

      nir_push_if(b, nir_ine_imm(b, code, 2));
      struct hk_rp r = rp_again(b, &p);
      nir_def *code2 = rp_hand_back(b, &r, rp_rec8(b, &r), code);
      nir_pop_if(b, NULL);
      code = nir_if_phi(b, code2, code);

      rp_reply(b, &p,
               nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, p.vrid, 0x1000)));
   }
   nir_pop_if(b, NULL);
   nir_barrier_ray_agx(b, .base = 2312);
}

/* The leaf's test of a user slot's program (rp_user_quad_loop's): its two
 * hits, the nearer first, in x (t, u, v; info bit 0 the triangle, bit 1 the
 * front face; has), and whether the leaf commits without its any-hit
 */
struct rp_user_hits {
   nir_variable *tuv[2], *info[2], *has[2], *opaque;
};

static struct rp_user_hits
rp_user_hits_init(nir_builder *b)
{
   nir_function_impl *impl = b->impl;
   struct rp_user_hits x;
   for (unsigned j = 0; j < 2; ++j) {
      x.tuv[j] = nir_local_variable_create(impl, glsl_vec_type(3), "tuv");
      x.info[j] = nir_local_variable_create(impl, glsl_uint_type(), "info");
      x.has[j] = nir_local_variable_create(impl, glsl_bool_type(), "has");
      nir_store_var(b, x.has[j], nir_imm_false(b), 1);
      nir_store_var(b, x.tuv[j], nir_undef(b, 3, 32), 7);
      nir_store_var(b, x.info[j], nir_undef(b, 1, 32), 1);
   }
   x.opaque = nir_local_variable_create(impl, glsl_bool_type(), "opaque");
   nir_store_var(b, x.opaque, nir_undef(b, 1, 1), 1);
   return x;
}

static void
rp_user_test(nir_builder *b, const struct hk_rp *p, nir_def *lane,
             const struct rp_user_hits *x)
{
   struct hk_rp l = *p;
   l.word = nir_load_scs_agx(b, 1, 32, p->token, .base = 0xc4);
   nir_def *leaf1 = rp_leaf(b, &l, lane);
   nir_def *type = nir_load_global(b, 1, 32, leaf1, .align_mul = 64);
   nir_push_if(b, nir_test_mask(b, type, 0x18));
   {
      struct hk_rp q = rp_again(b, p);
      nir_def *rec8 = rp_rec8(b, &q);
      nir_def *ray = nir_iadd_imm(b, rp_ray(b, &q), HK_RAY_OBJECT);
      nir_def *hdr = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_HEADER);
      nir_def *h = nir_channel(b, hdr, 0);
      nir_def *tmin = nir_channel(b, hdr, 1);
      nir_def *r0 = nir_load_scs_agx(b, 4, 32, ray, .base = 0);
      nir_def *r1 = nir_load_scs_agx(b, 4, 32, ray, .base = 0x10);
      nir_def *o = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                            nir_channel(b, r1, 0));
      nir_def *d = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                            nir_channel(b, r1, 1));
      struct hk_g15_wbw r;
      hk_g15_wbw_init(b, o, d, nir_channel(b, r1, 3), h, &r);

      nir_def *forced = nir_iand_imm(b, h, 0xc000);
      nir_def *opaque =
         nir_iand(b,
                  nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, type, 31), 8),
                          nir_ieq_imm(b, forced, 0x4000)),
                  nir_ine_imm(b, forced, 0x8000));
      nir_def *culled = nir_bcsel(b, opaque, nir_test_mask(b, h, 1 << 17),
                                  nir_test_mask(b, h, 1 << 18));
      culled = nir_ior(b, culled,
                       nir_ieq_imm(b, nir_iand_imm(b, h, 0x18), 0x18));

      struct rp_hit t[2];
      rp_quad_test(b, leaf1, &r, tmin, nir_channel(b, r1, 2), t);
      nir_def *h0 = nir_iand(b, t[0].hit, nir_inot(b, culled));
      nir_def *h1 = nir_iand(b, t[1].hit, nir_inot(b, culled));

      nir_push_if(b, nir_ior(b, h0, h1));
      {
         /* Vulkan's (u, v), as hk_g15_tri_test's */
         nir_def *ids = nir_load_global(
            b, 3, 32, nir_iadd_imm(b, leaf1, 0x34), .align_mul = 4);
         nir_def *tuv[2], *info[2];
         for (unsigned j = 0; j < 2; ++j) {
            nir_def *rot = nir_ushr_imm(b, nir_channel(b, ids, 1 + j), 30);
            nir_def *is0 = nir_ieq_imm(b, rot, 0), *is1 = nir_ieq_imm(b, rot, 1);
            nir_def *u = nir_bcsel(b, is0, t[j].w[1],
                                   nir_bcsel(b, is1, t[j].w[0], t[j].w[2]));
            nir_def *v = nir_bcsel(b, is0, t[j].w[2],
                                   nir_bcsel(b, is1, t[j].w[1], t[j].w[0]));
            tuv[j] = nir_vec3(b, t[j].t, u, v);
            info[j] = nir_bcsel(b, t[j].front, nir_imm_int(b, 2 | j),
                                nir_imm_int(b, j));
         }
         nir_def *swap = nir_iand(
            b, h1, nir_ior(b, nir_inot(b, h0), nir_flt(b, t[1].t, t[0].t)));
         nir_store_var(b, x->tuv[0], nir_bcsel(b, swap, tuv[1], tuv[0]), 7);
         nir_store_var(b, x->tuv[1], nir_bcsel(b, swap, tuv[0], tuv[1]), 7);
         nir_store_var(b, x->info[0], nir_bcsel(b, swap, info[1], info[0]), 1);
         nir_store_var(b, x->info[1], nir_bcsel(b, swap, info[0], info[1]), 1);
         nir_store_var(b, x->has[0], nir_imm_true(b), 1);
         nir_store_var(b, x->has[1], nir_iand(b, h0, h1), 1);
         nir_store_var(b, x->opaque, opaque, 1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

/* The any-hit on the hit (tuv, info) of the leaf at lane, as
 * rp_user_quad_loop builds it: accept and terminate
 */
static void
rp_user_anyhit(nir_builder *b, const struct hk_rp *p, nir_def *lane,
               nir_def *tuv, nir_def *info, hk_ray_user_hit_fn hit_fn,
               void *data, nir_def **accept, nir_def **term)
{
   struct hk_rp q = rp_again(b, p);
   nir_def *leaf = rp_leaf(b, &q, lane);
   nir_def *rec8 = rp_rec8(b, &q), *rec6 = rp_rec6(b, &q);
   nir_def *world = rp_ray(b, &q);
   nir_def *ids =
      nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
   nir_def *tri = nir_iand_imm(b, info, 1);
   nir_def *id = nir_bcsel(b, nir_ieq_imm(b, tri, 0), nir_channel(b, ids, 1),
                           nir_channel(b, ids, 2));

   nir_def *w0 = nir_load_scs_agx(b, 4, 32, world, .base = 0);
   nir_def *w1 = nir_load_scs_agx(b, 4, 32, world, .base = 0x10);
   nir_def *halves[3];
   for (unsigned j = 0; j < 3; ++j) {
      halves[j] = nir_u2u64(
         b, nir_load_scs_agx(b, 1, 16, rec6, .base = HK_RAY_LEAF + 0xc0 + 2 * j));
   }
   struct hk_ray_user_hit uh = {
      .t = nir_channel(b, tuv, 0),
      .u = nir_channel(b, tuv, 1),
      .v = nir_channel(b, tuv, 2),
      .prim = nir_iand_imm(b, id, 0x3fffffff),
      .geom = nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff),
      .front = nir_test_mask(b, info, 2),
      .leaf = nir_ior(b, leaf, nir_u2u64(b, tri)),
      .inst = nir_ior(b, nir_ior(b, halves[0], nir_ishl_imm(b, halves[1], 16)),
                      nir_ishl_imm(b, halves[2], 32)),
      .tmin = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HEADER + 4),
      .origin = nir_vec3(b, nir_channel(b, w0, 0), nir_channel(b, w0, 2),
                         nir_channel(b, w1, 0)),
      .dir = nir_vec3(b, nir_channel(b, w0, 1), nir_channel(b, w0, 3),
                      nir_channel(b, w1, 1)),
      .udata = nir_load_scs_agx(b, 2, 32, rec8, .base = HK_RAY_USER_DATA),
   };
   hit_fn(b, data, &uh, accept, term);
}

/* rp_user_quad_loop with a lane a leaf, as Apple's: D3DMetal's any-hit
 * programs for Cyberpunk 2077 (its shader cache, `9180bd2c`, 801
 * instructions) test the lane's own leaf and run the any-hit on its hits on
 * every lane, then pick the ray's commit with three shuffles up and three
 * down (agx.ray_driver_test_hit, agx.ray_has_more_results,
 * agx.commit_parallel.triangle). The unit gives a ray up to four lanes
 * (HK_RAY_W1_SLOT), each with a leaf. Each lane tests its leaf against the
 * ray's tmax and runs the any-hit on its hits, the nearer first, until one
 * is accepted; the ray's nearest accepted hit commits on its own lane
 * (rp_quad_cand4's shuffles) and ends the walk when its any-hit terminated
 * or the ray takes the first hit. That is a walk that met the group's
 * leaves with the nearest accepted hit first: an any-hit past it would not
 * have run, nor a terminate past it ended the walk. So it is built only for
 * any-hits that write nothing the ray's other lanes read
 * (hk_nir_build_rt_user_program). No lane reads what another stored: the
 * committing lane writes the hand-back's bit itself, the first lane writes
 * it only when no lane commits, and answers for the ray.
 */
static void
rp_user_quad_lanes(nir_builder *b, hk_ray_user_hit_fn hit_fn, void *data)
{
   struct hk_rp p = rp_begin_lane(b);
   nir_function_impl *impl = b->impl;
   nir_def *inf = nir_imm_float(b, INFINITY);

   struct rp_user_hits x = rp_user_hits_init(b);
   /* the hit this lane's any-hits accepted (t inf for none), its info and
    * whether its any-hit terminated
    */
   nir_variable *a_tuv = nir_local_variable_create(impl, glsl_vec_type(3), "acc");
   nir_variable *a_info = nir_local_variable_create(impl, glsl_uint_type(), "acc_info");
   nir_variable *a_term = nir_local_variable_create(impl, glsl_bool_type(), "acc_term");
   nir_store_var(b, a_tuv, nir_vec3(b, inf, nir_imm_float(b, 0.0), nir_imm_float(b, 0.0)), 7);
   nir_store_var(b, a_info, nir_imm_int(b, 0), 1);
   nir_store_var(b, a_term, nir_imm_false(b), 1);

   rp_user_test(b, &p, p.lane, &x);

   /* the lane's hits, the nearer first, until one is accepted: a loop, so the
    * any-hit is inlined once
    */
   nir_push_loop(b);
   {
      nir_break_if(b, nir_inot(b, nir_load_var(b, x.has[0])));
      nir_def *tuv = nir_load_var(b, x.tuv[0]);
      nir_def *info = nir_load_var(b, x.info[0]);

      nir_def *accept = nir_imm_true(b), *term = nir_imm_false(b);
      nir_def *ah_accept, *ah_term;
      nir_push_if(b, nir_inot(b, nir_load_var(b, x.opaque)));
      rp_user_anyhit(b, &p, p.lane, tuv, info, hit_fn, data, &ah_accept, &ah_term);
      nir_pop_if(b, NULL);
      accept = nir_if_phi(b, ah_accept, accept);
      term = nir_if_phi(b, ah_term, term);

      nir_push_if(b, accept);
      {
         nir_store_var(b, a_tuv, tuv, 7);
         nir_store_var(b, a_info, info, 1);
         nir_store_var(b, a_term, term, 1);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);

      nir_store_var(b, x.tuv[0], nir_load_var(b, x.tuv[1]), 7);
      nir_store_var(b, x.info[0], nir_load_var(b, x.info[1]), 1);
      nir_store_var(b, x.has[0], nir_load_var(b, x.has[1]), 1);
      nir_store_var(b, x.has[1], nir_imm_false(b), 1);
   }
   nir_pop_loop(b, NULL);

   /* the group's nearest accepted hit: rp_quad_cand4's shuffles, a count of
    * 0 read as 1
    */
   struct hk_rp q = rp_again(b, &p);
   nir_def *tuv = nir_load_var(b, a_tuv);
   nir_def *info = nir_load_var(b, a_info);
   nir_def *mine = nir_channel(b, tuv, 0);
   nir_def *count = nir_umax(b, q.count, nir_imm_int(b, 1));
   nir_def *before = NULL, *after = NULL;
   for (unsigned k = 1; k < 4; ++k) {
      nir_def *up = nir_bcsel(b, nir_uge_imm(b, q.index, k),
                              nir_simd_shuffle_up_agx(b, mine, .base = k), inf);
      nir_def *down =
         nir_bcsel(b, nir_ult(b, nir_iadd_imm(b, q.index, k), count),
                   nir_simd_shuffle_down_agx(b, mine, .base = k), inf);
      before = k == 1 ? up : rp_nearer(b, up, before);
      after = k == 1 ? down : rp_nearer(b, down, after);
   }
   nir_def *commits = nir_iand(b, nir_flt(b, mine, before), nir_fge(b, after, mine));
   nir_def *nearest = rp_nearer(b, mine, rp_nearer(b, before, after));
   nir_def *found = nir_flt(b, nearest, inf);

   /* the walk ends when the committed hit's any-hit terminated or the ray
    * takes the first hit (word 7 bit 16); else the unit may ask for the ray
    * back
    */
   nir_def *rec8 = rp_rec8(b, &q);
   nir_def *ray = nir_iadd_imm(b, rp_ray(b, &q), HK_RAY_OBJECT);
   nir_def *w7 = nir_load_scs_agx(b, 1, 32, ray, .base = 0x1c);
   nir_def *group =
      nir_ishl(b, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), count), -1),
               nir_isub(b, q.lane, q.index));
   nir_def *terms = nir_iand(
      b, nir_ballot(b, 1, 32, nir_iand(b, commits, nir_load_var(b, a_term))), group);
   nir_def *ends = nir_iand(b, found, nir_ior(b, nir_test_mask(b, w7, 1 << 16),
                                              nir_ine_imm(b, terms, 0)));
   nir_def *back = nir_iand(b, nir_inot(b, ends),
                            nir_ine_imm(b, nir_ushr_imm(b, q.word, 16), 0));

   nir_push_if(b, commits);
   {
      nir_def *leaf = rp_leaf(b, &q, q.lane);
      nir_def *rec4 = rp_rec4(b, &q), *rec6 = rp_rec6(b, &q);
      nir_def *ids =
         nir_load_global(b, 3, 32, nir_iadd_imm(b, leaf, 0x34), .align_mul = 4);
      nir_def *tri = nir_iand_imm(b, info, 1);
      nir_def *id = nir_bcsel(b, nir_ieq_imm(b, tri, 0), nir_channel(b, ids, 1),
                              nir_channel(b, ids, 2));
      nir_def *prim = nir_iand_imm(b, id, 0x3fffffff);
      nir_def *geom = nir_iand_imm(b, nir_channel(b, ids, 0), 0x3fffffff);
      nir_def *front = nir_ishl_imm(b, nir_iand_imm(b, info, 2), 30);

      rp_store(b, mine, ray, 0x18);
      rp_store(b,
               nir_vec2(b, nir_ior_imm(b, prim, 1u << 30),
                        nir_ior(b, nir_ior(b, geom, front),
                                nir_ishl_imm(b, nir_b2i32(b, back), 30))),
               rec8, HK_RAY_COMMITTED);
      rp_store(b, nir_channels(b, tuv, 6), rec8, HK_RAY_TRIANGLE);
      rp_store(b, nir_ior(b, nir_unpack_64_2x32_split_x(b, leaf), tri), rec4,
               HK_RAY_PRIM_LO);
      rp_store(b, nir_iand_imm(b, nir_unpack_64_2x32_split_y(b, leaf), 0xffff),
               rec4, HK_RAY_PRIM_HI);
      for (unsigned j = 0; j < 3; ++j) {
         rp_store(b,
                  nir_load_scs_agx(b, 1, 16, rec6, .base = HK_RAY_LEAF + 0xc0 + 2 * j),
                  rec6, HK_RAY_LEAF + 2 * j);
      }
      nir_def *h = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_HEADER);
      rp_store(b, nir_ior_imm(b, nir_iand_imm(b, h, ~0x1f000000u), 0x01000000),
               rec8, HK_RAY_HEADER);
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_ieq_imm(b, q.index, 0));
   {
      nir_push_if(b, nir_iand(b, back, nir_inot(b, found)));
      {
         nir_def *cc = nir_load_scs_agx(b, 1, 32, rec8, .base = HK_RAY_COMMITTED + 4);
         rp_store(b, nir_ior_imm(b, cc, 1u << 30), rec8, HK_RAY_COMMITTED + 4);
      }
      nir_pop_if(b, NULL);
      nir_def *code = nir_bcsel(b, found, nir_imm_int(b, 0), nir_imm_int(b, 1));
      code = nir_bcsel(b, ends, nir_imm_int(b, 2), code);
      code = nir_bcsel(b, back, nir_imm_int(b, 3), code);
      rp_reply(b, &q,
               nir_ior(b, nir_ishl_imm(b, code, 13), nir_ior_imm(b, q.vrid, 0x1000)));
   }
   nir_pop_if(b, NULL);
   nir_barrier_ray_agx(b, .base = 2312);
}

/* A ray-tracing pipeline's user-slot program: a lane a leaf, or the first
 * lane walking the leaves (rp_user_quad_loop)
 */
void
hk_ray_user_quad(nir_builder *b, hk_ray_user_hit_fn hit_fn, void *data,
                 bool lanes)
{
   if (lanes)
      rp_user_quad_lanes(b, hit_fn, data);
   else
      rp_user_quad_loop(b, hit_fn, data);
}

/* The program's uniforms from memory: a ray program has none. The root
 * table's address from the record (HK_RAY_USER_DATA, the issuing kernel's),
 * a descriptor set's from the root table, and a texture's or sampler's
 * handle as G15's table base in registers (lower_wide_texture_index_g15's
 * form), the set's entries 32 bytes each. Each is loaded at its uses' common
 * dominator, inside the any-hit, so the leaf's test and the commit do not
 * hold it.
 */
struct rp_user_uniforms {
   struct util_dynarray root_uses, set_uses[HK_MAX_SETS];

   /* sets[HK_HEAP_ROOT] is the root table itself */
   nir_def *root, *sets[HK_MAX_SETS + 1];
};

/* Before the first of the instructions, or at the end of their dominator */
static nir_cursor
rp_before_uses(struct util_dynarray *uses)
{
   nir_block *lca = NULL;
   util_dynarray_foreach(uses, nir_instr *, I)
      lca = nir_dominance_lca(lca, (*I)->block);

   nir_foreach_instr(instr, lca) {
      util_dynarray_foreach(uses, nir_instr *, I) {
         if (*I == instr)
            return nir_before_instr(instr);
      }
   }
   return nir_after_block_before_jump(lca);
}

static bool
rp_user_uniform_set(nir_intrinsic_instr *intr, unsigned *set)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_descriptor_set_agx:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      *set = nir_intrinsic_desc_set(intr);
      assert(*set < HK_MAX_SETS || *set == HK_HEAP_ROOT);
      return true;
   default:
      return false;
   }
}

static bool
rp_user_uniform(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct rp_user_uniforms *u = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      nir_def_replace(&intr->def, u->root);
      return true;
   case nir_intrinsic_load_descriptor_set_agx:
      nir_def_replace(&intr->def, u->sets[nir_intrinsic_desc_set(intr)]);
      return true;
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx: {
      /* the entry: a sampler's second source */
      unsigned s = intr->intrinsic == nir_intrinsic_bindless_sampler_agx;
      nir_def *idx = nir_u2u32(b, intr->src[s].ssa);
      nir_def *base = u->sets[nir_intrinsic_desc_set(intr)];
      nir_def *high = nir_ishl_imm(b, nir_iand_imm(b, idx, 0xffff0000), 5);
      base = nir_iadd(b, base, nir_u2u64(b, high));
      nir_def_replace(&intr->def, nir_bindless_image_base_agx(b, idx, base));
      return true;
   }
   default:
      return false;
   }
}

bool
hk_ray_user_lower_uniforms(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct rp_user_uniforms u = {0};

   util_dynarray_init(&u.root_uses, NULL);
   for (unsigned s = 0; s < HK_MAX_SETS; ++s)
      util_dynarray_init(&u.set_uses[s], NULL);

   nir_metadata_require(impl, nir_metadata_dominance_lca);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         unsigned set;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool is_set = rp_user_uniform_set(intr, &set);
         if (is_set && set != HK_HEAP_ROOT)
            util_dynarray_append(&u.set_uses[set], instr);
         if (is_set || intr->intrinsic == nir_intrinsic_load_root_agx)
            util_dynarray_append(&u.root_uses, instr);
      }
   }

   if (util_dynarray_num_elements(&u.root_uses, nir_instr *)) {
      nir_cursor at[HK_MAX_SETS];
      for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
         if (util_dynarray_num_elements(&u.set_uses[s], nir_instr *))
            at[s] = rp_before_uses(&u.set_uses[s]);
      }

      nir_builder b = nir_builder_at(rp_before_uses(&u.root_uses));
      struct hk_rp p = {
         .vrid = nir_iand_imm(&b, nir_u2u32(&b, nir_load_ray_pointer_agx(&b)),
                              0xfff),
      };
      rp_record(&b, &p);
      nir_def *ud =
         nir_load_scs_agx(&b, 2, 32, rp_rec8(&b, &p), .base = HK_RAY_USER_DATA);
      u.root = nir_pack_64_2x32_split(
         &b, nir_channel(&b, ud, 0),
         nir_iand_imm(&b, nir_channel(&b, ud, 1), 0xffff));
      u.sets[HK_HEAP_ROOT] = u.root;

      for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
         if (!util_dynarray_num_elements(&u.set_uses[s], nir_instr *))
            continue;
         nir_builder sb = nir_builder_at(nir_cursor_current_block(at[s]) ==
                                               nir_def_block(u.root)
                                            ? nir_after_def(u.root)
                                            : at[s]);
         u.sets[s] = nir_load_global_constant(
            &sb, 1, 64,
            nir_iadd_imm(&sb, u.root, hk_root_descriptor_offset(sets) + 8 * s));
      }

      nir_shader_intrinsics_pass(nir, rp_user_uniform,
                                 nir_metadata_control_flow, &u);
   }

   util_dynarray_fini(&u.root_uses);
   for (unsigned s = 0; s < HK_MAX_SETS; ++s)
      util_dynarray_fini(&u.set_uses[s]);
   return u.root != NULL;
}

/* Compiles a user-slot program as the driver programs are; NULL when it
 * fits, else why not: the unit's program has r0-r63, no uniforms, no stack
 * and no scratch
 */
const char *
hk_ray_user_compile(struct hk_device *dev, nir_shader *nir,
                    struct agx_shader_part *bin)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_preamble:
            case nir_intrinsic_load_root_agx:
            case nir_intrinsic_load_descriptor_set_agx:
            case nir_intrinsic_bindless_image_agx:
            case nir_intrinsic_bindless_sampler_agx:
            case nir_intrinsic_load_sysval_agx:
               return "a uniform";
            default:
               break;
            }
         }
      }
   }

   rp_compile(dev, nir, bin);

   if (bin->info.stack_size || bin->info.scratch_size)
      return "a stack";
   if (bin->info.push_count || bin->info.has_preamble)
      return "uniforms";
   if (bin->info.nr_gprs > 128)
      return "registers past r63";
   return NULL;
}
