/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_video_h264.h"

#include <string.h>

#include "util/macros.h"

/* The slice header parse reads at most this much of the escaped NAL unit: a
 * header with 32 references' modifications and weights is under 1 KiB.
 */
#define HK_H264_HEADER_MAX 2048

/* Bits of an RBSP: the emulation prevention bytes removed first, so the
 * reader's position is the V4L2 header_bit_size directly (the kernel finds
 * the escaped offset itself, avd-h264.c stream_slice).
 */
struct hk_bits {
   uint8_t buf[HK_H264_HEADER_MAX];
   size_t size;
   size_t pos;
   bool error;
};

static void
hk_bits_init(struct hk_bits *b, const uint8_t *data, size_t size)
{
   size_t n = 0;
   unsigned zeros = 0;

   for (size_t i = 0; i < size && n < sizeof(b->buf); i++) {
      if (zeros >= 2 && data[i] == 3) {
         zeros = 0;
         continue;
      }

      zeros = data[i] == 0 ? zeros + 1 : 0;
      b->buf[n++] = data[i];
   }

   b->size = n * 8;
   b->pos = 0;
   b->error = false;
}

static uint32_t
hk_bits_u(struct hk_bits *b, unsigned n)
{
   uint32_t v = 0;

   for (unsigned i = 0; i < n; i++) {
      if (b->pos >= b->size) {
         b->error = true;
         return 0;
      }

      v = (v << 1) | ((b->buf[b->pos / 8] >> (7 - (b->pos % 8))) & 1);
      b->pos++;
   }

   return v;
}

static bool
hk_bits_flag(struct hk_bits *b)
{
   return hk_bits_u(b, 1);
}

static uint32_t
hk_bits_ue(struct hk_bits *b)
{
   unsigned zeros = 0;

   while (!b->error && hk_bits_u(b, 1) == 0) {
      if (++zeros > 31) {
         b->error = true;
         return 0;
      }
   }

   if (b->error)
      return 0;

   return (uint32_t)((UINT64_C(1) << zeros) - 1 + hk_bits_u(b, zeros));
}

static int32_t
hk_bits_se(struct hk_bits *b)
{
   uint32_t k = hk_bits_ue(b);

   return (k & 1) ? (int32_t)((k + 1) / 2) : -(int32_t)(k / 2);
}

const uint8_t *
hk_h264_skip_start_code(const uint8_t *data, size_t *size)
{
   if (*size >= 3 && data[0] == 0 && data[1] == 0 && data[2] == 1) {
      *size -= 3;
      return data + 3;
   }

   if (*size >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 0 &&
       data[3] == 1) {
      *size -= 4;
      return data + 4;
   }

   return data;
}

enum {
   HK_H264_P = 0,
   HK_H264_B = 1,
   HK_H264_I = 2,
   HK_H264_SP = 3,
   HK_H264_SI = 4,
};

static void
hk_h264_parse_mods(struct hk_bits *b, struct hk_h264_slice *s, unsigned list)
{
   s->num_mods[list] = 0;

   if (!hk_bits_flag(b))
      return;

   for (;;) {
      uint32_t idc = hk_bits_ue(b);
      if (b->error || idc == 3)
         return;

      if (idc > 5 || s->num_mods[list] >= HK_H264_MAX_MODS) {
         b->error = true;
         return;
      }

      /* 0 and 1: abs_diff_pic_num_minus1, 2: long_term_pic_num; 4 and 5 are
       * MVC's abs_diff_view_idx_minus1, which a slice of nal_unit_type 1 or
       * 5 does not carry */
      if (idc > 2) {
         b->error = true;
         return;
      }

      s->mods[list][s->num_mods[list]].idc = idc;
      s->mods[list][s->num_mods[list]].value = hk_bits_ue(b);
      s->num_mods[list]++;
   }
}

static void
hk_h264_parse_weights(struct hk_bits *b, struct hk_h264_slice *s,
                      unsigned chroma_array_type)
{
   struct v4l2_ctrl_h264_pred_weights *w = &s->weights;

   w->luma_log2_weight_denom = hk_bits_ue(b);
   w->chroma_log2_weight_denom =
      chroma_array_type != 0 ? hk_bits_ue(b) : 0;

   if (w->luma_log2_weight_denom > 7 || w->chroma_log2_weight_denom > 7) {
      b->error = true;
      return;
   }

   unsigned lists = s->slice_type == HK_H264_B ? 2 : 1;
   for (unsigned l = 0; l < lists; l++) {
      struct v4l2_h264_weight_factors *f = &w->weight_factors[l];

      for (unsigned i = 0; i <= s->num_ref_idx_active_minus1[l]; i++) {
         f->luma_weight[i] = 1 << w->luma_log2_weight_denom;
         f->luma_offset[i] = 0;
         if (hk_bits_flag(b)) {
            f->luma_weight[i] = hk_bits_se(b);
            f->luma_offset[i] = hk_bits_se(b);
         }

         for (unsigned j = 0; j < 2; j++) {
            f->chroma_weight[i][j] = 1 << w->chroma_log2_weight_denom;
            f->chroma_offset[i][j] = 0;
         }

         if (chroma_array_type != 0 && hk_bits_flag(b)) {
            for (unsigned j = 0; j < 2; j++) {
               f->chroma_weight[i][j] = hk_bits_se(b);
               f->chroma_offset[i][j] = hk_bits_se(b);
            }
         }
      }
   }

   s->has_weights = true;
}

static void
hk_h264_skip_marking(struct hk_bits *b, const struct hk_h264_slice *s)
{
   if (s->nal_unit_type == 5) {
      hk_bits_flag(b); /* no_output_of_prior_pics_flag */
      hk_bits_flag(b); /* long_term_reference_flag */
      return;
   }

   if (!hk_bits_flag(b)) /* adaptive_ref_pic_marking_mode_flag */
      return;

   for (unsigned n = 0; n < 66 && !b->error; n++) {
      uint32_t mmco = hk_bits_ue(b);
      if (mmco == 0)
         return;

      if (mmco == 1 || mmco == 3)
         hk_bits_ue(b); /* difference_of_pic_nums_minus1 */
      if (mmco == 2)
         hk_bits_ue(b); /* long_term_pic_num */
      if (mmco == 3 || mmco == 6)
         hk_bits_ue(b); /* long_term_frame_idx */
      if (mmco == 4)
         hk_bits_ue(b); /* max_long_term_frame_idx_plus1 */
      if (mmco > 6)
         b->error = true;
   }

   b->error = true;
}

bool
hk_h264_parse_slice(const uint8_t *data, size_t size,
                    const StdVideoH264SequenceParameterSet *sps,
                    const StdVideoH264PictureParameterSet *pps,
                    struct hk_h264_slice *s)
{
   struct hk_bits bits;
   struct hk_bits *b = &bits;

   memset(s, 0, sizeof(*s));
   hk_bits_init(b, data, size);

   if (hk_bits_flag(b)) /* forbidden_zero_bit */
      return false;

   s->nal_ref_idc = hk_bits_u(b, 2);
   s->nal_unit_type = hk_bits_u(b, 5);
   if (s->nal_unit_type != 1 && s->nal_unit_type != 5)
      return false;

   s->first_mb_in_slice = hk_bits_ue(b);
   uint32_t slice_type = hk_bits_ue(b);
   if (slice_type > 9)
      return false;

   s->slice_type = slice_type % 5;
   s->pic_parameter_set_id = hk_bits_ue(b);

   /* The SPS and the PPS are as the application parsed them from the file */
   if (sps->log2_max_frame_num_minus4 > 12 ||
       sps->log2_max_pic_order_cnt_lsb_minus4 > 12)
      return false;

   if (sps->flags.separate_colour_plane_flag)
      hk_bits_u(b, 2); /* colour_plane_id */

   s->frame_num = hk_bits_u(b, sps->log2_max_frame_num_minus4 + 4);

   bool field_pic = false;
   if (!sps->flags.frame_mbs_only_flag) {
      field_pic = hk_bits_flag(b);
      if (field_pic)
         hk_bits_flag(b); /* bottom_field_flag */
   }

   if (s->nal_unit_type == 5)
      s->idr_pic_id = hk_bits_ue(b);

   size_t poc_start = b->pos;
   if (sps->pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_0) {
      s->pic_order_cnt_lsb =
         hk_bits_u(b, sps->log2_max_pic_order_cnt_lsb_minus4 + 4);
      if (pps->flags.bottom_field_pic_order_in_frame_present_flag &&
          !field_pic)
         s->delta_pic_order_cnt_bottom = hk_bits_se(b);
   }

   if (sps->pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_1 &&
       !sps->flags.delta_pic_order_always_zero_flag) {
      s->delta_pic_order_cnt[0] = hk_bits_se(b);
      if (pps->flags.bottom_field_pic_order_in_frame_present_flag &&
          !field_pic)
         s->delta_pic_order_cnt[1] = hk_bits_se(b);
   }
   s->pic_order_cnt_bit_size = b->pos - poc_start;

   if (pps->flags.redundant_pic_cnt_present_flag)
      s->redundant_pic_cnt = hk_bits_ue(b);

   if (s->slice_type == HK_H264_B)
      s->direct_spatial_mv_pred = hk_bits_flag(b);

   if (pps->num_ref_idx_l0_default_active_minus1 > 31 ||
       pps->num_ref_idx_l1_default_active_minus1 > 31)
      return false;

   s->num_ref_idx_active_minus1[0] = pps->num_ref_idx_l0_default_active_minus1;
   s->num_ref_idx_active_minus1[1] = pps->num_ref_idx_l1_default_active_minus1;

   if (s->slice_type == HK_H264_P || s->slice_type == HK_H264_SP ||
       s->slice_type == HK_H264_B) {
      if (hk_bits_flag(b)) { /* num_ref_idx_active_override_flag */
         uint32_t n0 = hk_bits_ue(b);
         uint32_t n1 = s->slice_type == HK_H264_B ? hk_bits_ue(b) : 0;

         if (n0 > 31 || n1 > 31)
            return false;

         s->num_ref_idx_active_minus1[0] = n0;
         if (s->slice_type == HK_H264_B)
            s->num_ref_idx_active_minus1[1] = n1;
      }
   }

   if (s->slice_type != HK_H264_I && s->slice_type != HK_H264_SI)
      hk_h264_parse_mods(b, s, 0);
   if (s->slice_type == HK_H264_B)
      hk_h264_parse_mods(b, s, 1);

   unsigned chroma_array_type =
      sps->flags.separate_colour_plane_flag ? 0 : sps->chroma_format_idc;

   if ((pps->flags.weighted_pred_flag &&
        (s->slice_type == HK_H264_P || s->slice_type == HK_H264_SP)) ||
       (pps->weighted_bipred_idc == STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_EXPLICIT &&
        s->slice_type == HK_H264_B))
      hk_h264_parse_weights(b, s, chroma_array_type);

   if (s->nal_ref_idc != 0) {
      size_t marking_start = b->pos;
      hk_h264_skip_marking(b, s);
      s->dec_ref_pic_marking_bit_size = b->pos - marking_start;
   }

   if (pps->flags.entropy_coding_mode_flag && s->slice_type != HK_H264_I &&
       s->slice_type != HK_H264_SI)
      s->cabac_init_idc = hk_bits_ue(b);

   s->slice_qp_delta = hk_bits_se(b);

   if (s->slice_type == HK_H264_SP || s->slice_type == HK_H264_SI) {
      if (s->slice_type == HK_H264_SP)
         s->sp_for_switch = hk_bits_flag(b);
      s->slice_qs_delta = hk_bits_se(b);
   }

   if (pps->flags.deblocking_filter_control_present_flag) {
      s->disable_deblocking_filter_idc = hk_bits_ue(b);
      if (s->disable_deblocking_filter_idc != 1) {
         s->slice_alpha_c0_offset_div2 = hk_bits_se(b);
         s->slice_beta_offset_div2 = hk_bits_se(b);
      }
   }

   /* No slice groups: Vulkan has no FMO, and the AVD refuses them */
   s->header_bit_size = b->pos;

   return !b->error && s->cabac_init_idc <= 2 &&
          s->disable_deblocking_filter_idc <= 2;
}

/* 8.2.4.1: PicNum of a short-term frame, FrameNumWrap */
static int32_t
hk_h264_pic_num(const struct hk_h264_ref *r, uint32_t cur_frame_num,
                uint32_t max_frame_num)
{
   return r->frame_num > cur_frame_num
             ? (int32_t)r->frame_num - (int32_t)max_frame_num
             : (int32_t)r->frame_num;
}

struct hk_h264_list {
   const struct hk_h264_ref *e[33];
   unsigned n;
};

static void
hk_h264_sort(const struct hk_h264_ref **e, unsigned n,
             int (*cmp)(const struct hk_h264_ref *, const struct hk_h264_ref *,
                        const void *),
             const void *data)
{
   /* insertion sort: at most 16 entries */
   for (unsigned i = 1; i < n; i++) {
      const struct hk_h264_ref *x = e[i];
      unsigned j = i;

      while (j > 0 && cmp(e[j - 1], x, data) > 0) {
         e[j] = e[j - 1];
         j--;
      }

      e[j] = x;
   }
}

struct hk_h264_sort_data {
   uint32_t cur_frame_num, max_frame_num;
};

static int
hk_h264_pic_num_desc(const struct hk_h264_ref *a, const struct hk_h264_ref *b,
                     const void *data)
{
   const struct hk_h264_sort_data *d = data;
   int32_t pa = hk_h264_pic_num(a, d->cur_frame_num, d->max_frame_num);
   int32_t pb = hk_h264_pic_num(b, d->cur_frame_num, d->max_frame_num);

   return pa < pb ? 1 : pa > pb ? -1 : 0;
}

static int
hk_h264_long_term_asc(const struct hk_h264_ref *a, const struct hk_h264_ref *b,
                      UNUSED const void *data)
{
   return a->frame_num > b->frame_num ? 1 : a->frame_num < b->frame_num ? -1 : 0;
}

static int
hk_h264_poc_desc(const struct hk_h264_ref *a, const struct hk_h264_ref *b,
                 UNUSED const void *data)
{
   return a->poc < b->poc ? 1 : a->poc > b->poc ? -1 : 0;
}

static int
hk_h264_poc_asc(const struct hk_h264_ref *a, const struct hk_h264_ref *b,
                UNUSED const void *data)
{
   return a->poc > b->poc ? 1 : a->poc < b->poc ? -1 : 0;
}

/* The long-term frames, by LongTermPicNum, appended (8.2.4.2.1, 8.2.4.2.3) */
static void
hk_h264_append_long_term(struct hk_h264_list *l,
                         const struct hk_h264_ref *refs, unsigned ref_count)
{
   unsigned start = l->n;

   for (unsigned i = 0; i < ref_count; i++) {
      if (refs[i].long_term)
         l->e[l->n++] = &refs[i];
   }

   hk_h264_sort(l->e + start, l->n - start, hk_h264_long_term_asc, NULL);
}

/* 8.2.4.3: the modification of one list, frames only */
static void
hk_h264_modify(struct hk_h264_list *l, const struct hk_h264_slice *s,
               unsigned list, const struct hk_h264_ref *refs,
               unsigned ref_count, uint32_t cur_frame_num,
               uint32_t max_frame_num)
{
   unsigned num_active = s->num_ref_idx_active_minus1[list] + 1;
   int32_t pic_num_pred = cur_frame_num;
   unsigned ref_idx = 0;

   /* The list is one longer than the active count while it is modified */
   for (unsigned i = l->n; i <= num_active; i++)
      l->e[i] = NULL;

   for (unsigned m = 0; m < s->num_mods[list] && ref_idx < num_active; m++) {
      uint8_t idc = s->mods[list][m].idc;
      uint32_t value = s->mods[list][m].value;
      const struct hk_h264_ref *pic = NULL;
      bool long_term = idc == 2;
      int32_t num = 0;

      if (!long_term) {
         int32_t abs_diff = value + 1;
         int32_t no_wrap;

         if (idc == 0) {
            no_wrap = pic_num_pred - abs_diff;
            if (no_wrap < 0)
               no_wrap += max_frame_num;
         } else {
            no_wrap = pic_num_pred + abs_diff;
            if (no_wrap >= (int32_t)max_frame_num)
               no_wrap -= max_frame_num;
         }

         pic_num_pred = no_wrap;
         num = no_wrap > (int32_t)cur_frame_num ? no_wrap - (int32_t)max_frame_num
                                                : no_wrap;

         for (unsigned i = 0; i < ref_count; i++) {
            if (!refs[i].long_term &&
                hk_h264_pic_num(&refs[i], cur_frame_num, max_frame_num) == num)
               pic = &refs[i];
         }
      } else {
         num = value;
         for (unsigned i = 0; i < ref_count; i++) {
            if (refs[i].long_term && (int32_t)refs[i].frame_num == num)
               pic = &refs[i];
         }
      }

      for (unsigned c = num_active; c > ref_idx; c--)
         l->e[c] = l->e[c - 1];
      l->e[ref_idx++] = pic;

      unsigned n = ref_idx;
      for (unsigned c = ref_idx; c <= num_active; c++) {
         const struct hk_h264_ref *e = l->e[c];
         bool same = e != NULL && e->long_term == long_term &&
                     (long_term ? (int32_t)e->frame_num
                                : hk_h264_pic_num(e, cur_frame_num,
                                                  max_frame_num)) == num;
         if (!same)
            l->e[n++] = e;
      }
   }

   /* What modification moved past the initial list stays in it; a slot no
    * picture filled is NULL */
   l->n = num_active;
}

static void
hk_h264_to_v4l2(const struct hk_h264_list *l, unsigned num_active,
                struct v4l2_h264_reference out[32])
{
   /* A slot past the list's pictures is "no reference picture", which a
    * conforming slice never uses; it gets the first picture rather than an
    * index past the dpb array, which stream_slice would read */
   uint8_t fallback = l->n && l->e[0] ? l->e[0]->dpb_index : 0;

   for (unsigned i = 0; i < 32; i++) {
      const struct hk_h264_ref *e = i < num_active && i < l->n ? l->e[i] : NULL;

      out[i].fields = V4L2_H264_FRAME_REF;
      out[i].index = e ? e->dpb_index : fallback;
   }
}

void
hk_h264_ref_lists(const StdVideoH264SequenceParameterSet *sps,
                  const struct hk_h264_slice *s,
                  const struct hk_h264_ref *refs, unsigned ref_count,
                  uint32_t cur_frame_num, int32_t cur_poc,
                  struct v4l2_h264_reference list0[32],
                  struct v4l2_h264_reference list1[32])
{
   const uint32_t max_frame_num = 1u << (sps->log2_max_frame_num_minus4 + 4);
   const struct hk_h264_sort_data sort = {cur_frame_num, max_frame_num};
   struct hk_h264_list l[2] = {0};

   memset(list0, 0, 32 * sizeof(*list0));
   memset(list1, 0, 32 * sizeof(*list1));

   if (s->slice_type == HK_H264_I || s->slice_type == HK_H264_SI)
      return;

   if (s->slice_type != HK_H264_B) {
      /* 8.2.4.2.1: short-term by PicNum descending, then long-term */
      for (unsigned i = 0; i < ref_count; i++) {
         if (!refs[i].long_term)
            l[0].e[l[0].n++] = &refs[i];
      }
      hk_h264_sort(l[0].e, l[0].n, hk_h264_pic_num_desc, &sort);
      hk_h264_append_long_term(&l[0], refs, ref_count);
   } else {
      /* 8.2.4.2.3: short-term by POC, the past first in list 0 and the
       * future first in list 1, then long-term */
      const struct hk_h264_ref *before[16], *after[16];
      unsigned nb = 0, na = 0;

      for (unsigned i = 0; i < ref_count; i++) {
         if (refs[i].long_term)
            continue;
         if (refs[i].poc <= cur_poc)
            before[nb++] = &refs[i];
         else
            after[na++] = &refs[i];
      }

      hk_h264_sort(before, nb, hk_h264_poc_desc, NULL);
      hk_h264_sort(after, na, hk_h264_poc_asc, NULL);

      for (unsigned i = 0; i < nb; i++)
         l[0].e[l[0].n++] = before[i];
      for (unsigned i = 0; i < na; i++)
         l[0].e[l[0].n++] = after[i];
      hk_h264_append_long_term(&l[0], refs, ref_count);

      for (unsigned i = 0; i < na; i++)
         l[1].e[l[1].n++] = after[i];
      for (unsigned i = 0; i < nb; i++)
         l[1].e[l[1].n++] = before[i];
      hk_h264_append_long_term(&l[1], refs, ref_count);

      if (l[1].n > 1 && l[0].n == l[1].n &&
          !memcmp(l[0].e, l[1].e, l[0].n * sizeof(l[0].e[0]))) {
         const struct hk_h264_ref *t = l[1].e[0];
         l[1].e[0] = l[1].e[1];
         l[1].e[1] = t;
      }
   }

   unsigned lists = s->slice_type == HK_H264_B ? 2 : 1;
   for (unsigned i = 0; i < lists; i++) {
      unsigned num_active = s->num_ref_idx_active_minus1[i] + 1;

      /* 8.2.4.2: entries past the active count are discarded */
      l[i].n = MIN2(l[i].n, num_active);

      hk_h264_modify(&l[i], s, i, refs, ref_count, cur_frame_num,
                     max_frame_num);
      hk_h264_to_v4l2(&l[i], num_active, i ? list1 : list0);
   }
}

static uint8_t
hk_h264_level_idc(StdVideoH264LevelIdc level)
{
   static const uint8_t levels[] = {
      10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62,
   };

   return (unsigned)level < ARRAY_SIZE(levels) ? levels[level] : 0;
}

void
hk_h264_fill_sps(const StdVideoH264SequenceParameterSet *sps,
                 struct v4l2_ctrl_h264_sps *out)
{
   memset(out, 0, sizeof(*out));

   out->profile_idc = sps->profile_idc;
   out->constraint_set_flags =
      (sps->flags.constraint_set0_flag ? V4L2_H264_SPS_CONSTRAINT_SET0_FLAG : 0) |
      (sps->flags.constraint_set1_flag ? V4L2_H264_SPS_CONSTRAINT_SET1_FLAG : 0) |
      (sps->flags.constraint_set2_flag ? V4L2_H264_SPS_CONSTRAINT_SET2_FLAG : 0) |
      (sps->flags.constraint_set3_flag ? V4L2_H264_SPS_CONSTRAINT_SET3_FLAG : 0) |
      (sps->flags.constraint_set4_flag ? V4L2_H264_SPS_CONSTRAINT_SET4_FLAG : 0) |
      (sps->flags.constraint_set5_flag ? V4L2_H264_SPS_CONSTRAINT_SET5_FLAG : 0);
   out->level_idc = hk_h264_level_idc(sps->level_idc);
   out->seq_parameter_set_id = sps->seq_parameter_set_id;
   out->chroma_format_idc = sps->chroma_format_idc;
   out->bit_depth_luma_minus8 = sps->bit_depth_luma_minus8;
   out->bit_depth_chroma_minus8 = sps->bit_depth_chroma_minus8;
   out->log2_max_frame_num_minus4 = sps->log2_max_frame_num_minus4;
   out->pic_order_cnt_type = sps->pic_order_cnt_type;
   out->log2_max_pic_order_cnt_lsb_minus4 =
      sps->log2_max_pic_order_cnt_lsb_minus4;
   out->max_num_ref_frames = sps->max_num_ref_frames;
   out->num_ref_frames_in_pic_order_cnt_cycle =
      sps->num_ref_frames_in_pic_order_cnt_cycle;
   for (unsigned i = 0; i < sps->num_ref_frames_in_pic_order_cnt_cycle &&
                        sps->pOffsetForRefFrame && i < 255;
        i++)
      out->offset_for_ref_frame[i] = sps->pOffsetForRefFrame[i];
   out->offset_for_non_ref_pic = sps->offset_for_non_ref_pic;
   out->offset_for_top_to_bottom_field = sps->offset_for_top_to_bottom_field;
   out->pic_width_in_mbs_minus1 = sps->pic_width_in_mbs_minus1;
   out->pic_height_in_map_units_minus1 = sps->pic_height_in_map_units_minus1;

   out->flags =
      (sps->flags.separate_colour_plane_flag
          ? V4L2_H264_SPS_FLAG_SEPARATE_COLOUR_PLANE : 0) |
      (sps->flags.qpprime_y_zero_transform_bypass_flag
          ? V4L2_H264_SPS_FLAG_QPPRIME_Y_ZERO_TRANSFORM_BYPASS : 0) |
      (sps->flags.delta_pic_order_always_zero_flag
          ? V4L2_H264_SPS_FLAG_DELTA_PIC_ORDER_ALWAYS_ZERO : 0) |
      (sps->flags.gaps_in_frame_num_value_allowed_flag
          ? V4L2_H264_SPS_FLAG_GAPS_IN_FRAME_NUM_VALUE_ALLOWED : 0) |
      (sps->flags.frame_mbs_only_flag ? V4L2_H264_SPS_FLAG_FRAME_MBS_ONLY : 0) |
      (sps->flags.mb_adaptive_frame_field_flag
          ? V4L2_H264_SPS_FLAG_MB_ADAPTIVE_FRAME_FIELD : 0) |
      (sps->flags.direct_8x8_inference_flag
          ? V4L2_H264_SPS_FLAG_DIRECT_8X8_INFERENCE : 0);
}

void
hk_h264_fill_pps(const StdVideoH264SequenceParameterSet *sps,
                 const StdVideoH264PictureParameterSet *pps,
                 bool scaling_matrix_present, struct v4l2_ctrl_h264_pps *out)
{
   memset(out, 0, sizeof(*out));

   out->pic_parameter_set_id = pps->pic_parameter_set_id;
   out->seq_parameter_set_id = pps->seq_parameter_set_id;
   out->num_slice_groups_minus1 = 0;
   out->num_ref_idx_l0_default_active_minus1 =
      pps->num_ref_idx_l0_default_active_minus1;
   out->num_ref_idx_l1_default_active_minus1 =
      pps->num_ref_idx_l1_default_active_minus1;
   out->weighted_bipred_idc = pps->weighted_bipred_idc;

   /* Both are the PPS's syntax elements, as V4L2 takes them, but FFmpeg adds
    * QpBdOffset, 6 a bit past 8, to both. pic_init_qs_minus26 tells: it serves
    * SP and SI slices, which no High profile has, so encoders leave it at 0.
    */
   int qp_bias = 6 * sps->bit_depth_luma_minus8;
   if (pps->pic_init_qs_minus26 <= qp_bias / 2)
      qp_bias = 0;

   out->pic_init_qp_minus26 = pps->pic_init_qp_minus26 - qp_bias;
   out->pic_init_qs_minus26 = pps->pic_init_qs_minus26 - qp_bias;
   out->chroma_qp_index_offset = pps->chroma_qp_index_offset;
   out->second_chroma_qp_index_offset = pps->second_chroma_qp_index_offset;

   out->flags =
      (pps->flags.entropy_coding_mode_flag
          ? V4L2_H264_PPS_FLAG_ENTROPY_CODING_MODE : 0) |
      (pps->flags.bottom_field_pic_order_in_frame_present_flag
          ? V4L2_H264_PPS_FLAG_BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT : 0) |
      (pps->flags.weighted_pred_flag ? V4L2_H264_PPS_FLAG_WEIGHTED_PRED : 0) |
      (pps->flags.deblocking_filter_control_present_flag
          ? V4L2_H264_PPS_FLAG_DEBLOCKING_FILTER_CONTROL_PRESENT : 0) |
      (pps->flags.constrained_intra_pred_flag
          ? V4L2_H264_PPS_FLAG_CONSTRAINED_INTRA_PRED : 0) |
      (pps->flags.redundant_pic_cnt_present_flag
          ? V4L2_H264_PPS_FLAG_REDUNDANT_PIC_CNT_PRESENT : 0) |
      (pps->flags.transform_8x8_mode_flag
          ? V4L2_H264_PPS_FLAG_TRANSFORM_8X8_MODE : 0) |
      (scaling_matrix_present ? V4L2_H264_PPS_FLAG_SCALING_MATRIX_PRESENT : 0);
}

/* Frame zig-zag scans (8.5.6, 8.5.7): scan position to raster position */
static const uint8_t hk_h264_zigzag_4x4[16] = {
   0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
};

static const uint8_t hk_h264_zigzag_8x8[64] = {
   0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
   12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
   58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

void
hk_h264_fill_scaling(const StdVideoH264ScalingLists *lists,
                     struct v4l2_ctrl_h264_scaling_matrix *out)
{
   for (unsigned i = 0; i < 6; i++) {
      for (unsigned k = 0; k < 16; k++)
         out->scaling_list_4x4[i][hk_h264_zigzag_4x4[k]] =
            lists->ScalingList4x4[i][k];

      for (unsigned k = 0; k < 64; k++)
         out->scaling_list_8x8[i][hk_h264_zigzag_8x8[k]] =
            lists->ScalingList8x8[i][k];
   }
}

void
hk_h264_fill_slice_params(const struct hk_h264_slice *s,
                          const struct v4l2_h264_reference list0[32],
                          const struct v4l2_h264_reference list1[32],
                          struct v4l2_ctrl_h264_slice_params *out)
{
   memset(out, 0, sizeof(*out));

   out->header_bit_size = s->header_bit_size;
   out->first_mb_in_slice = s->first_mb_in_slice;
   out->slice_type = s->slice_type;
   out->redundant_pic_cnt = s->redundant_pic_cnt;
   out->cabac_init_idc = s->cabac_init_idc;
   out->slice_qp_delta = s->slice_qp_delta;
   out->slice_qs_delta = s->slice_qs_delta;
   out->disable_deblocking_filter_idc = s->disable_deblocking_filter_idc;
   out->slice_alpha_c0_offset_div2 = s->slice_alpha_c0_offset_div2;
   out->slice_beta_offset_div2 = s->slice_beta_offset_div2;
   out->num_ref_idx_l0_active_minus1 = s->num_ref_idx_active_minus1[0];
   out->num_ref_idx_l1_active_minus1 = s->num_ref_idx_active_minus1[1];

   memcpy(out->ref_pic_list0, list0, sizeof(out->ref_pic_list0));
   memcpy(out->ref_pic_list1, list1, sizeof(out->ref_pic_list1));

   if (s->direct_spatial_mv_pred)
      out->flags |= V4L2_H264_SLICE_FLAG_DIRECT_SPATIAL_MV_PRED;
   if (s->sp_for_switch)
      out->flags |= V4L2_H264_SLICE_FLAG_SP_FOR_SWITCH;
}
