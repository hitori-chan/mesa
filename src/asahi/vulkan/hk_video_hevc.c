/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_video_hevc.h"

#include <string.h>

#include "util/bitscan.h"
#include "util/macros.h"

/* The header parse reads at most this much of the escaped NAL unit: 1,024
 * entry points (a CTB row each of 16 in 16,384 lines) are 4 KiB */
#define HK_HEVC_HEADER_MAX 8192

struct hk_hevc_bits {
   uint8_t buf[HK_HEVC_HEADER_MAX];
   size_t size, pos;
   bool error;
};

static void
hk_bits_init(struct hk_hevc_bits *b, const uint8_t *data, size_t size)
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
hk_bits_u(struct hk_hevc_bits *b, unsigned n)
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
hk_bits_flag(struct hk_hevc_bits *b)
{
   return hk_bits_u(b, 1);
}

static uint32_t
hk_bits_ue(struct hk_hevc_bits *b)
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
hk_bits_se(struct hk_hevc_bits *b)
{
   uint32_t k = hk_bits_ue(b);

   return (k & 1) ? (int32_t)((k + 1) / 2) : -(int32_t)(k / 2);
}

/* ue(v) and se(v) with a range: out of it is an error */
static uint32_t
hk_bits_ue_max(struct hk_hevc_bits *b, uint32_t max)
{
   uint32_t v = hk_bits_ue(b);

   if (v > max) {
      b->error = true;
      return 0;
   }

   return v;
}

static int32_t
hk_bits_se_range(struct hk_hevc_bits *b, int32_t min, int32_t max)
{
   int32_t v = hk_bits_se(b);

   if (v < min || v > max) {
      b->error = true;
      return 0;
   }

   return v;
}

/* Ceil(Log2(n)) */
static unsigned
hk_log2_ceil(uint32_t n)
{
   unsigned l = 0;

   while ((UINT64_C(1) << l) < n)
      l++;

   return l;
}

const uint8_t *
hk_hevc_skip_start_code(const uint8_t *data, size_t *size)
{
   for (unsigned n = 3; n <= 4; n++) {
      if (*size >= n && data[0] == 0 && data[1] == 0 &&
          (n == 3 || data[2] == 0) && data[n - 1] == 1) {
         *size -= n;
         return data + n;
      }
   }

   return data;
}

size_t
hk_hevc_nal_size(const uint8_t *data, size_t size)
{
   for (size_t i = 0; i + 2 < size;) {
      const uint8_t *one = memchr(data + i + 2, 1, size - i - 2);
      if (!one)
         break;

      if (!one[-1] && !one[-2]) {
         size = one - data - 2;
         break;
      }

      i = one - data - 1;
   }

   while (size && !data[size - 1])
      size--;

   return size;
}

/* st_ref_pic_set()'s syntax, from the SPS or a slice header */
struct hk_hevc_rps_syntax {
   bool inter;
   bool delta_sign;
   unsigned delta_idx_minus1, abs_delta_minus1;
   uint32_t used_by_curr, use_delta;

   unsigned num_negative, num_positive;
   uint32_t delta_s0_minus1[HK_HEVC_MAX_REFS];
   uint32_t delta_s1_minus1[HK_HEVC_MAX_REFS];
   uint32_t used_s0, used_s1;
};

/* 7.4.8: one set of the list, from the ones before it */
static bool
hk_hevc_derive_rps(const struct hk_hevc_rps_syntax *s,
                   const struct hk_hevc_rps *sets, unsigned idx,
                   struct hk_hevc_rps *out)
{
   memset(out, 0, sizeof(*out));

   if (!s->inter) {
      if (s->num_negative > HK_HEVC_MAX_REFS ||
          s->num_positive > HK_HEVC_MAX_REFS - s->num_negative)
         return false;

      int32_t d = 0;
      out->num_negative = s->num_negative;
      for (unsigned i = 0; i < s->num_negative; i++) {
         d -= (int32_t)s->delta_s0_minus1[i] + 1;
         out->delta_s0[i] = d;
      }

      d = 0;
      out->num_positive = s->num_positive;
      for (unsigned i = 0; i < s->num_positive; i++) {
         d += (int32_t)s->delta_s1_minus1[i] + 1;
         out->delta_s1[i] = d;
      }

      out->used_s0 = s->used_s0;
      out->used_s1 = s->used_s1;
      return true;
   }

   if (s->delta_idx_minus1 + 1 > idx)
      return false;

   const struct hk_hevc_rps *r = &sets[idx - (s->delta_idx_minus1 + 1)];
   const unsigned n = r->num_negative + r->num_positive;
   const int32_t delta =
      (s->delta_sign ? -1 : 1) * ((int32_t)s->abs_delta_minus1 + 1);
   unsigned i = 0;

#define PUT(list, used, d, j)                                                  \
   do {                                                                        \
      if (i >= HK_HEVC_MAX_REFS)                                               \
         return false;                                                         \
      if ((s->used_by_curr >> (j)) & 1)                                        \
         out->used |= 1u << i;                                                 \
      out->list[i++] = (d);                                                    \
   } while (0)

   /* (7-61) */
   for (int j = (int)r->num_positive - 1; j >= 0; j--) {
      int32_t d = r->delta_s1[j] + delta;
      if (d < 0 && ((s->use_delta >> (r->num_negative + j)) & 1))
         PUT(delta_s0, used_s0, d, r->num_negative + j);
   }
   if (delta < 0 && ((s->use_delta >> n) & 1))
      PUT(delta_s0, used_s0, delta, n);
   for (unsigned j = 0; j < r->num_negative; j++) {
      int32_t d = r->delta_s0[j] + delta;
      if (d < 0 && ((s->use_delta >> j) & 1))
         PUT(delta_s0, used_s0, d, j);
   }
   out->num_negative = i;

   /* (7-62) */
   i = 0;
   for (int j = (int)r->num_negative - 1; j >= 0; j--) {
      int32_t d = r->delta_s0[j] + delta;
      if (d > 0 && ((s->use_delta >> j) & 1))
         PUT(delta_s1, used_s1, d, j);
   }
   if (delta > 0 && ((s->use_delta >> n) & 1))
      PUT(delta_s1, used_s1, delta, n);
   for (unsigned j = 0; j < r->num_positive; j++) {
      int32_t d = r->delta_s1[j] + delta;
      if (d > 0 && ((s->use_delta >> (r->num_negative + j)) & 1))
         PUT(delta_s1, used_s1, d, r->num_negative + j);
   }
   out->num_positive = i;
#undef PUT

   return out->num_negative + out->num_positive <= HK_HEVC_MAX_REFS;
}

static bool
hk_hevc_sps_rps(const StdVideoH265SequenceParameterSet *sps,
                struct hk_hevc_rps sets[STD_VIDEO_H265_MAX_SHORT_TERM_REF_PIC_SETS])
{
   if (sps->num_short_term_ref_pic_sets >
          STD_VIDEO_H265_MAX_SHORT_TERM_REF_PIC_SETS ||
       (sps->num_short_term_ref_pic_sets && !sps->pShortTermRefPicSet))
      return false;

   for (unsigned i = 0; i < sps->num_short_term_ref_pic_sets; i++) {
      const StdVideoH265ShortTermRefPicSet *p = &sps->pShortTermRefPicSet[i];
      struct hk_hevc_rps_syntax s = {
         .inter = p->flags.inter_ref_pic_set_prediction_flag,
         .delta_sign = p->flags.delta_rps_sign,
         /* Not in the bitstream for an SPS' set: inferred 0 */
         .delta_idx_minus1 = 0,
         .abs_delta_minus1 = p->abs_delta_rps_minus1,
         .used_by_curr = p->used_by_curr_pic_flag,
         /* Inferred 1 where the picture is used */
         .use_delta = p->use_delta_flag | p->used_by_curr_pic_flag,
         .num_negative = p->num_negative_pics,
         .num_positive = p->num_positive_pics,
         .used_s0 = p->used_by_curr_pic_s0_flag,
         .used_s1 = p->used_by_curr_pic_s1_flag,
      };

      for (unsigned j = 0; j < HK_HEVC_MAX_REFS; j++) {
         s.delta_s0_minus1[j] = p->delta_poc_s0_minus1[j];
         s.delta_s1_minus1[j] = p->delta_poc_s1_minus1[j];
      }

      if (!hk_hevc_derive_rps(&s, sets, i, &sets[i]))
         return false;
   }

   return true;
}

/* st_ref_pic_set(num_short_term_ref_pic_sets), in a slice header */
static bool
hk_hevc_parse_rps(struct hk_hevc_bits *b, const struct hk_hevc_rps *sets,
                  unsigned num_sets, struct hk_hevc_rps *out)
{
   struct hk_hevc_rps_syntax s = {0};

   if (num_sets)
      s.inter = hk_bits_flag(b);

   if (s.inter) {
      s.delta_idx_minus1 = hk_bits_ue_max(b, num_sets - 1);
      s.delta_sign = hk_bits_flag(b);
      s.abs_delta_minus1 = hk_bits_ue_max(b, (1 << 15) - 1);
      if (b->error)
         return false;

      const struct hk_hevc_rps *r = &sets[num_sets - 1 - s.delta_idx_minus1];
      for (unsigned j = 0; j <= r->num_negative + r->num_positive; j++) {
         bool used = hk_bits_flag(b);
         bool use_delta = used || hk_bits_flag(b);

         s.used_by_curr |= (uint32_t)used << j;
         s.use_delta |= (uint32_t)use_delta << j;
      }
   } else {
      s.num_negative = hk_bits_ue_max(b, HK_HEVC_MAX_REFS);
      s.num_positive = hk_bits_ue_max(b, HK_HEVC_MAX_REFS - s.num_negative);
      if (b->error)
         return false;

      for (unsigned i = 0; i < s.num_negative; i++) {
         s.delta_s0_minus1[i] = hk_bits_ue_max(b, (1 << 15) - 1);
         s.used_s0 |= (uint32_t)hk_bits_flag(b) << i;
      }
      for (unsigned i = 0; i < s.num_positive; i++) {
         s.delta_s1_minus1[i] = hk_bits_ue_max(b, (1 << 15) - 1);
         s.used_s1 |= (uint32_t)hk_bits_flag(b) << i;
      }
   }

   return !b->error && hk_hevc_derive_rps(&s, sets, num_sets, out);
}

/* pred_weight_table() (7.3.6.3), the chroma offsets as (7-56) derives them */
static void
hk_hevc_parse_weights(struct hk_hevc_bits *b, struct hk_hevc_slice *s,
                      unsigned chroma_array_type)
{
   struct v4l2_hevc_pred_weight_table *w = &s->weights;

   w->luma_log2_weight_denom = hk_bits_ue_max(b, 7);
   if (chroma_array_type != 0)
      w->delta_chroma_log2_weight_denom = hk_bits_se_range(b, -7, 7);

   const int denom =
      w->luma_log2_weight_denom + w->delta_chroma_log2_weight_denom;
   if (b->error || denom < 0 || denom > 7) {
      b->error = true;
      return;
   }

   for (unsigned l = 0; l < (s->slice_type == 0 ? 2 : 1); l++) {
      int8_t *luma_w = l ? w->delta_luma_weight_l1 : w->delta_luma_weight_l0;
      int8_t *luma_o = l ? w->luma_offset_l1 : w->luma_offset_l0;
      int8_t(*chroma_w)[2] =
         l ? w->delta_chroma_weight_l1 : w->delta_chroma_weight_l0;
      int8_t(*chroma_o)[2] = l ? w->chroma_offset_l1 : w->chroma_offset_l0;
      uint32_t luma = 0, chroma = 0;

      for (unsigned i = 0; i < s->num_ref_idx_active[l]; i++)
         luma |= (uint32_t)hk_bits_flag(b) << i;
      for (unsigned i = 0; chroma_array_type && i < s->num_ref_idx_active[l]; i++)
         chroma |= (uint32_t)hk_bits_flag(b) << i;

      for (unsigned i = 0; i < s->num_ref_idx_active[l]; i++) {
         if ((luma >> i) & 1) {
            luma_w[i] = hk_bits_se_range(b, -128, 127);
            luma_o[i] = hk_bits_se_range(b, -128, 127);
         }

         for (unsigned j = 0; ((chroma >> i) & 1) && j < 2; j++) {
            int delta = hk_bits_se_range(b, -128, 127);
            int offset = hk_bits_se_range(b, -512, 511);
            int weight = (1 << denom) + delta;

            chroma_w[i][j] = delta;
            chroma_o[i][j] =
               CLAMP(128 + offset - ((128 * weight) >> denom), -128, 127);
         }
      }
   }
}

/* The stream's bytes before the RBSP's byte n */
static size_t
hk_hevc_escaped(const uint8_t *data, size_t size, size_t n)
{
   unsigned zeros = 0;
   size_t i = 0;

   for (size_t out = 0; i < size && out < n; i++) {
      if (zeros >= 2 && data[i] == 3) {
         zeros = 0;
         continue;
      }

      zeros = data[i] == 0 ? zeros + 1 : 0;
      out++;
   }

   return i;
}

bool
hk_hevc_parse_slice(const uint8_t *data, size_t size,
                    const StdVideoH265SequenceParameterSet *sps,
                    const StdVideoH265PictureParameterSet *pps,
                    const struct hk_hevc_slice *prev, struct hk_hevc_slice *s)
{
   struct hk_hevc_bits bits;
   struct hk_hevc_bits *b = &bits;
   const unsigned chroma_array_type =
      sps->flags.separate_colour_plane_flag ? 0 : sps->chroma_format_idc;

   hk_bits_init(b, data, size);

   if (hk_bits_flag(b)) /* forbidden_zero_bit */
      return false;

   unsigned nal_unit_type = hk_bits_u(b, 6);
   unsigned layer_id = hk_bits_u(b, 6);
   unsigned temporal_id_plus1 = hk_bits_u(b, 3);

   /* A VCL NAL unit of the base layer: 10 to 15 and 22 to 31 are reserved */
   if (nal_unit_type > 21 || (nal_unit_type > 9 && nal_unit_type < 16) ||
       layer_id)
      return false;

   const bool irap = nal_unit_type >= 16;
   const bool idr = nal_unit_type == 19 || nal_unit_type == 20;
   const bool first = hk_bits_flag(b);
   const bool no_output_of_prior_pics = irap && hk_bits_flag(b);
   const uint32_t pps_id = hk_bits_ue_max(b, 63);

   const unsigned log2_ctb = sps->log2_min_luma_coding_block_size_minus3 + 3 +
                             sps->log2_diff_max_min_luma_coding_block_size;
   if (log2_ctb < 3 || log2_ctb > 6)
      return false;

   const uint32_t ctb = 1u << log2_ctb;
   const uint32_t ctbs =
      DIV_ROUND_UP(sps->pic_width_in_luma_samples, ctb) *
      DIV_ROUND_UP(sps->pic_height_in_luma_samples, ctb);

   bool dependent = false;
   uint32_t addr = 0;
   if (!first) {
      if (pps->flags.dependent_slice_segments_enabled_flag)
         dependent = hk_bits_flag(b);
      addr = hk_bits_u(b, hk_log2_ceil(ctbs));
   }

   if (b->error || addr >= ctbs)
      return false;

   if (dependent) {
      if (!prev)
         return false;
      *s = *prev;
   } else {
      memset(s, 0, sizeof(*s));
   }

   s->nal_unit_type = nal_unit_type;
   s->temporal_id_plus1 = temporal_id_plus1;
   s->first_slice_segment = first;
   s->no_output_of_prior_pics = no_output_of_prior_pics;
   s->pps_id = pps_id;
   s->dependent = dependent;
   s->segment_addr = addr;
   s->num_entry_points = 0;

   if (!dependent) {
      hk_bits_u(b, pps->num_extra_slice_header_bits);

      s->slice_type = hk_bits_ue_max(b, 2);
      if (pps->flags.output_flag_present_flag)
         hk_bits_flag(b); /* pic_output_flag */
      if (sps->flags.separate_colour_plane_flag)
         s->colour_plane_id = hk_bits_u(b, 2);

      if (!idr) {
         const unsigned poc_bits = sps->log2_max_pic_order_cnt_lsb_minus4 + 4;
         struct hk_hevc_rps sets[STD_VIDEO_H265_MAX_SHORT_TERM_REF_PIC_SETS];
         struct hk_hevc_rps slice_rps;
         const struct hk_hevc_rps *rps = &slice_rps;
         const unsigned num_sets = sps->num_short_term_ref_pic_sets;

         if (!hk_hevc_sps_rps(sps, sets))
            return false;

         s->pic_order_cnt_lsb = hk_bits_u(b, poc_bits);

         if (!hk_bits_flag(b)) { /* short_term_ref_pic_set_sps_flag */
            size_t start = b->pos;

            if (!hk_hevc_parse_rps(b, sets, num_sets, &slice_rps))
               return false;
            s->st_rps_bits = b->pos - start;
         } else {
            unsigned idx = hk_bits_u(b, hk_log2_ceil(num_sets));

            if (idx >= num_sets)
               return false;
            rps = &sets[idx];
         }

         s->num_pic_total_curr =
            util_bitcount(rps->used_s0) + util_bitcount(rps->used_s1);

         if (sps->flags.long_term_ref_pics_present_flag) {
            const StdVideoH265LongTermRefPicsSps *lt = sps->pLongTermRefPicsSps;
            size_t start = b->pos;
            unsigned n_sps = 0;

            if (sps->num_long_term_ref_pics_sps) {
               if (!lt)
                  return false;
               n_sps = hk_bits_ue_max(b, sps->num_long_term_ref_pics_sps);
            }
            unsigned n_pics = hk_bits_ue_max(b, HK_HEVC_MAX_REFS);
            if (b->error || n_sps + n_pics > HK_HEVC_MAX_REFS)
               return false;

            for (unsigned i = 0; i < n_sps + n_pics; i++) {
               bool used;

               if (i < n_sps) {
                  unsigned idx =
                     hk_bits_u(b, hk_log2_ceil(sps->num_long_term_ref_pics_sps));
                  if (idx >= sps->num_long_term_ref_pics_sps)
                     return false;
                  used = (lt->used_by_curr_pic_lt_sps_flag >> idx) & 1;
               } else {
                  hk_bits_u(b, poc_bits); /* poc_lsb_lt */
                  used = hk_bits_flag(b);
               }

               s->num_pic_total_curr += used;
               if (hk_bits_flag(b)) /* delta_poc_msb_present_flag */
                  hk_bits_ue(b);    /* delta_poc_msb_cycle_lt */
            }
            s->lt_rps_bits = b->pos - start;
         }

         if (sps->flags.sps_temporal_mvp_enabled_flag)
            s->temporal_mvp = hk_bits_flag(b);
      }

      if (sps->flags.sample_adaptive_offset_enabled_flag) {
         s->sao_luma = hk_bits_flag(b);
         if (chroma_array_type != 0)
            s->sao_chroma = hk_bits_flag(b);
      }

      s->collocated_from_l0 = true;

      if (s->slice_type != 2) {
         const bool is_b = s->slice_type == 0;

         s->num_ref_idx_active[0] = pps->num_ref_idx_l0_default_active_minus1 + 1;
         if (is_b)
            s->num_ref_idx_active[1] =
               pps->num_ref_idx_l1_default_active_minus1 + 1;

         if (hk_bits_flag(b)) { /* num_ref_idx_active_override_flag */
            s->num_ref_idx_active[0] = hk_bits_ue_max(b, 14) + 1;
            if (is_b)
               s->num_ref_idx_active[1] = hk_bits_ue_max(b, 14) + 1;
         }

         if (b->error || s->num_ref_idx_active[0] > HK_HEVC_MAX_REFS ||
             s->num_ref_idx_active[1] > HK_HEVC_MAX_REFS ||
             s->num_pic_total_curr == 0)
            return false;

         if (pps->flags.lists_modification_present_flag &&
             s->num_pic_total_curr > 1) {
            const unsigned n = hk_log2_ceil(s->num_pic_total_curr);

            for (unsigned l = 0; l < (is_b ? 2 : 1); l++) {
               s->list_mod[l] = hk_bits_flag(b);
               for (unsigned i = 0;
                    s->list_mod[l] && i < s->num_ref_idx_active[l]; i++)
                  s->list_entry[l][i] = hk_bits_u(b, n);
            }
         }

         if (is_b)
            s->mvd_l1_zero = hk_bits_flag(b);
         if (pps->flags.cabac_init_present_flag)
            s->cabac_init = hk_bits_flag(b);

         if (s->temporal_mvp) {
            if (is_b)
               s->collocated_from_l0 = hk_bits_flag(b);

            const unsigned n = s->num_ref_idx_active[!s->collocated_from_l0];
            if (n > 1)
               s->collocated_ref_idx = hk_bits_ue_max(b, n - 1);
         }

         if ((pps->flags.weighted_pred_flag && !is_b) ||
             (pps->flags.weighted_bipred_flag && is_b))
            hk_hevc_parse_weights(b, s, chroma_array_type);

         s->five_minus_max_num_merge_cand = hk_bits_ue_max(b, 4);
      }

      s->qp_delta = hk_bits_se_range(b, -87, 87);
      if (pps->flags.pps_slice_chroma_qp_offsets_present_flag) {
         s->cb_qp_offset = hk_bits_se_range(b, -12, 12);
         s->cr_qp_offset = hk_bits_se_range(b, -12, 12);
      }

      s->deblocking_disabled = pps->flags.pps_deblocking_filter_disabled_flag;
      s->beta_offset_div2 = pps->pps_beta_offset_div2;
      s->tc_offset_div2 = pps->pps_tc_offset_div2;
      if (pps->flags.deblocking_filter_override_enabled_flag &&
          hk_bits_flag(b)) { /* deblocking_filter_override_flag */
         s->deblocking_disabled = hk_bits_flag(b);
         if (!s->deblocking_disabled) {
            s->beta_offset_div2 = hk_bits_se_range(b, -6, 6);
            s->tc_offset_div2 = hk_bits_se_range(b, -6, 6);
         }
      }

      s->loop_filter_across =
         pps->flags.pps_loop_filter_across_slices_enabled_flag;
      if (s->loop_filter_across &&
          (s->sao_luma || s->sao_chroma || !s->deblocking_disabled))
         s->loop_filter_across = hk_bits_flag(b);
   }

   if (pps->flags.tiles_enabled_flag ||
       pps->flags.entropy_coding_sync_enabled_flag) {
      /* At most a CTB each */
      uint32_t n = hk_bits_ue_max(b, ctbs);

      if (n) {
         unsigned len = hk_bits_ue_max(b, 31) + 1;

         if (b->error)
            return false;

         /* The decoder wants a tile's offsets; a CTB row's are skipped */
         if (pps->flags.tiles_enabled_flag && n > HK_HEVC_MAX_ENTRY)
            return false;

         for (uint32_t i = 0; i < n && !b->error; i++) {
            uint32_t v = hk_bits_u(b, len);

            if (i < HK_HEVC_MAX_ENTRY)
               s->entry_point[i] = v + 1;
         }
         s->num_entry_points = n;
      }
   }

   if (pps->flags.slice_segment_header_extension_present_flag) {
      uint32_t n = hk_bits_ue_max(b, 256);

      for (uint32_t i = 0; i < n && !b->error; i++)
         hk_bits_u(b, 8);
   }

   /* byte_alignment(): a one, then zeros */
   if (!hk_bits_flag(b))
      return false;
   while (b->pos % 8) {
      if (hk_bits_flag(b))
         return false;
   }

   if (b->error)
      return false;

   /* The last byte has that one, so no escape is right after it */
   s->data_byte_offset = hk_hevc_escaped(data, size, b->pos / 8);

   return true;
}

static bool
hk_hevc_ref_list(const struct hk_hevc_slice *s, unsigned l,
                 const struct hk_hevc_ref_set *set, uint8_t *out)
{
   const uint8_t *order[3] = {l ? set->after : set->before,
                              l ? set->before : set->after, set->lt};
   const unsigned count[3] = {l ? set->num_after : set->num_before,
                              l ? set->num_before : set->num_after, set->num_lt};
   const unsigned total = count[0] + count[1] + count[2];
   uint8_t temp[2 * HK_HEVC_MAX_REFS];
   unsigned n = 0;

   /* The lists' entries count NumPicTotalCurr pictures: a set with fewer or
    * more would name the wrong ones */
   if (!total || total != s->num_pic_total_curr || total > HK_HEVC_MAX_REFS)
      return false;

   const unsigned want = MAX2(s->num_ref_idx_active[l], total);
   while (n < want) {
      for (unsigned k = 0; k < 3; k++) {
         for (unsigned i = 0; i < count[k] && n < want; i++)
            temp[n++] = order[k][i];
      }
   }

   for (unsigned i = 0; i < s->num_ref_idx_active[l]; i++) {
      unsigned e = s->list_mod[l] ? s->list_entry[l][i] : i;

      if (e >= want)
         return false;
      out[i] = temp[e];
   }

   return true;
}

bool
hk_hevc_ref_lists(const struct hk_hevc_slice *s,
                  const struct hk_hevc_ref_set *set,
                  uint8_t list0[HK_HEVC_MAX_REFS],
                  uint8_t list1[HK_HEVC_MAX_REFS])
{
   memset(list0, 0xff, HK_HEVC_MAX_REFS);
   memset(list1, 0xff, HK_HEVC_MAX_REFS);

   if (s->slice_type == 2)
      return true;

   return hk_hevc_ref_list(s, 0, set, list0) &&
          (s->slice_type != 0 || hk_hevc_ref_list(s, 1, set, list1));
}

void
hk_hevc_fill_sps(const StdVideoH265SequenceParameterSet *sps,
                 struct v4l2_ctrl_hevc_sps *out)
{
   const StdVideoH265DecPicBufMgr *m = sps->pDecPicBufMgr;
   const unsigned top =
      MIN2(sps->sps_max_sub_layers_minus1, STD_VIDEO_H265_SUBLAYERS_LIST_SIZE - 1);

   *out = (struct v4l2_ctrl_hevc_sps){
      .video_parameter_set_id = sps->sps_video_parameter_set_id,
      .seq_parameter_set_id = sps->sps_seq_parameter_set_id,
      .pic_width_in_luma_samples = sps->pic_width_in_luma_samples,
      .pic_height_in_luma_samples = sps->pic_height_in_luma_samples,
      .bit_depth_luma_minus8 = sps->bit_depth_luma_minus8,
      .bit_depth_chroma_minus8 = sps->bit_depth_chroma_minus8,
      .log2_max_pic_order_cnt_lsb_minus4 =
         sps->log2_max_pic_order_cnt_lsb_minus4,
      .sps_max_dec_pic_buffering_minus1 =
         m ? m->max_dec_pic_buffering_minus1[top] : 0,
      .sps_max_num_reorder_pics = m ? m->max_num_reorder_pics[top] : 0,
      .sps_max_latency_increase_plus1 =
         m ? m->max_latency_increase_plus1[top] : 0,
      .log2_min_luma_coding_block_size_minus3 =
         sps->log2_min_luma_coding_block_size_minus3,
      .log2_diff_max_min_luma_coding_block_size =
         sps->log2_diff_max_min_luma_coding_block_size,
      .log2_min_luma_transform_block_size_minus2 =
         sps->log2_min_luma_transform_block_size_minus2,
      .log2_diff_max_min_luma_transform_block_size =
         sps->log2_diff_max_min_luma_transform_block_size,
      .max_transform_hierarchy_depth_inter =
         sps->max_transform_hierarchy_depth_inter,
      .max_transform_hierarchy_depth_intra =
         sps->max_transform_hierarchy_depth_intra,
      .pcm_sample_bit_depth_luma_minus1 = sps->pcm_sample_bit_depth_luma_minus1,
      .pcm_sample_bit_depth_chroma_minus1 =
         sps->pcm_sample_bit_depth_chroma_minus1,
      .log2_min_pcm_luma_coding_block_size_minus3 =
         sps->log2_min_pcm_luma_coding_block_size_minus3,
      .log2_diff_max_min_pcm_luma_coding_block_size =
         sps->log2_diff_max_min_pcm_luma_coding_block_size,
      .num_short_term_ref_pic_sets = sps->num_short_term_ref_pic_sets,
      .num_long_term_ref_pics_sps = sps->num_long_term_ref_pics_sps,
      .chroma_format_idc = sps->chroma_format_idc,
      .sps_max_sub_layers_minus1 = sps->sps_max_sub_layers_minus1,
   };

#define FLAG(std, v4l2)                                                        \
   if (sps->flags.std)                                                         \
      out->flags |= V4L2_HEVC_SPS_FLAG_##v4l2
   FLAG(separate_colour_plane_flag, SEPARATE_COLOUR_PLANE);
   FLAG(scaling_list_enabled_flag, SCALING_LIST_ENABLED);
   FLAG(amp_enabled_flag, AMP_ENABLED);
   FLAG(sample_adaptive_offset_enabled_flag, SAMPLE_ADAPTIVE_OFFSET);
   FLAG(pcm_enabled_flag, PCM_ENABLED);
   FLAG(pcm_loop_filter_disabled_flag, PCM_LOOP_FILTER_DISABLED);
   FLAG(long_term_ref_pics_present_flag, LONG_TERM_REF_PICS_PRESENT);
   FLAG(sps_temporal_mvp_enabled_flag, SPS_TEMPORAL_MVP_ENABLED);
   FLAG(strong_intra_smoothing_enabled_flag, STRONG_INTRA_SMOOTHING_ENABLED);
#undef FLAG
}

void
hk_hevc_fill_pps(const StdVideoH265PictureParameterSet *pps,
                 struct v4l2_ctrl_hevc_pps *out)
{
   *out = (struct v4l2_ctrl_hevc_pps){
      .pic_parameter_set_id = pps->pps_pic_parameter_set_id,
      .num_extra_slice_header_bits = pps->num_extra_slice_header_bits,
      .num_ref_idx_l0_default_active_minus1 =
         pps->num_ref_idx_l0_default_active_minus1,
      .num_ref_idx_l1_default_active_minus1 =
         pps->num_ref_idx_l1_default_active_minus1,
      .init_qp_minus26 = pps->init_qp_minus26,
      .diff_cu_qp_delta_depth = pps->diff_cu_qp_delta_depth,
      .pps_cb_qp_offset = pps->pps_cb_qp_offset,
      .pps_cr_qp_offset = pps->pps_cr_qp_offset,
      .pps_beta_offset_div2 = pps->pps_beta_offset_div2,
      .pps_tc_offset_div2 = pps->pps_tc_offset_div2,
      .log2_parallel_merge_level_minus2 = pps->log2_parallel_merge_level_minus2,
   };

   if (pps->flags.tiles_enabled_flag) {
      out->num_tile_columns_minus1 = pps->num_tile_columns_minus1;
      out->num_tile_rows_minus1 = pps->num_tile_rows_minus1;

      for (unsigned i = 0; i < MIN2(ARRAY_SIZE(out->column_width_minus1),
                                    ARRAY_SIZE(pps->column_width_minus1));
           i++)
         out->column_width_minus1[i] = pps->column_width_minus1[i];
      for (unsigned i = 0; i < MIN2(ARRAY_SIZE(out->row_height_minus1),
                                    ARRAY_SIZE(pps->row_height_minus1));
           i++)
         out->row_height_minus1[i] = pps->row_height_minus1[i];
   }

#define FLAG(std, v4l2)                                                        \
   if (pps->flags.std)                                                         \
      out->flags |= V4L2_HEVC_PPS_FLAG_##v4l2
   FLAG(dependent_slice_segments_enabled_flag, DEPENDENT_SLICE_SEGMENT_ENABLED);
   FLAG(output_flag_present_flag, OUTPUT_FLAG_PRESENT);
   FLAG(sign_data_hiding_enabled_flag, SIGN_DATA_HIDING_ENABLED);
   FLAG(cabac_init_present_flag, CABAC_INIT_PRESENT);
   FLAG(constrained_intra_pred_flag, CONSTRAINED_INTRA_PRED);
   FLAG(transform_skip_enabled_flag, TRANSFORM_SKIP_ENABLED);
   FLAG(cu_qp_delta_enabled_flag, CU_QP_DELTA_ENABLED);
   FLAG(pps_slice_chroma_qp_offsets_present_flag,
        PPS_SLICE_CHROMA_QP_OFFSETS_PRESENT);
   FLAG(weighted_pred_flag, WEIGHTED_PRED);
   FLAG(weighted_bipred_flag, WEIGHTED_BIPRED);
   FLAG(transquant_bypass_enabled_flag, TRANSQUANT_BYPASS_ENABLED);
   FLAG(tiles_enabled_flag, TILES_ENABLED);
   FLAG(entropy_coding_sync_enabled_flag, ENTROPY_CODING_SYNC_ENABLED);
   FLAG(loop_filter_across_tiles_enabled_flag, LOOP_FILTER_ACROSS_TILES_ENABLED);
   FLAG(pps_loop_filter_across_slices_enabled_flag,
        PPS_LOOP_FILTER_ACROSS_SLICES_ENABLED);
   FLAG(deblocking_filter_override_enabled_flag,
        DEBLOCKING_FILTER_OVERRIDE_ENABLED);
   FLAG(pps_deblocking_filter_disabled_flag, PPS_DISABLE_DEBLOCKING_FILTER);
   FLAG(lists_modification_present_flag, LISTS_MODIFICATION_PRESENT);
   FLAG(slice_segment_header_extension_present_flag,
        SLICE_SEGMENT_HEADER_EXTENSION_PRESENT);
   FLAG(deblocking_filter_control_present_flag,
        DEBLOCKING_FILTER_CONTROL_PRESENT);
   FLAG(uniform_spacing_flag, UNIFORM_SPACING);
#undef FLAG
}

/* 6.5.3: an up-right diagonal list of a size x size block to raster order */
static void
hk_hevc_raster(const uint8_t *in, unsigned size, uint8_t *out)
{
   unsigned i = 0;

   for (unsigned d = 0; d < 2 * size - 1; d++) {
      for (unsigned x = d < size ? 0 : d - size + 1; x < size && x <= d; x++)
         out[(d - x) * size + x] = in[i++];
   }
}

void
hk_hevc_fill_scaling(const StdVideoH265ScalingLists *l,
                     struct v4l2_ctrl_hevc_scaling_matrix *out)
{
   memset(out, 0, sizeof(*out));

   for (unsigned i = 0; i < 6; i++) {
      hk_hevc_raster(l->ScalingList4x4[i], 4, out->scaling_list_4x4[i]);
      hk_hevc_raster(l->ScalingList8x8[i], 8, out->scaling_list_8x8[i]);
      hk_hevc_raster(l->ScalingList16x16[i], 8, out->scaling_list_16x16[i]);
      out->scaling_list_dc_coef_16x16[i] = l->ScalingListDCCoef16x16[i];
   }

   for (unsigned i = 0; i < 2; i++) {
      hk_hevc_raster(l->ScalingList32x32[i], 8, out->scaling_list_32x32[i]);
      out->scaling_list_dc_coef_32x32[i] = l->ScalingListDCCoef32x32[i];
   }
}

void
hk_hevc_fill_slice_params(const struct hk_hevc_slice *s, size_t size,
                          int32_t poc, bool tiles,
                          const uint8_t list0[HK_HEVC_MAX_REFS],
                          const uint8_t list1[HK_HEVC_MAX_REFS],
                          struct v4l2_ctrl_hevc_slice_params *out)
{
   *out = (struct v4l2_ctrl_hevc_slice_params){
      .bit_size = size * 8,
      .data_byte_offset = s->data_byte_offset,
      .num_entry_point_offsets = tiles ? s->num_entry_points : 0,
      .nal_unit_type = s->nal_unit_type,
      .nuh_temporal_id_plus1 = s->temporal_id_plus1,
      .slice_type = s->slice_type,
      .colour_plane_id = s->colour_plane_id,
      .slice_pic_order_cnt = poc,
      .collocated_ref_idx = s->collocated_ref_idx,
      .five_minus_max_num_merge_cand = s->five_minus_max_num_merge_cand,
      .slice_qp_delta = s->qp_delta,
      .slice_cb_qp_offset = s->cb_qp_offset,
      .slice_cr_qp_offset = s->cr_qp_offset,
      .slice_beta_offset_div2 = s->beta_offset_div2,
      .slice_tc_offset_div2 = s->tc_offset_div2,
      .slice_segment_addr = s->segment_addr,
      .short_term_ref_pic_set_size = s->st_rps_bits,
      .long_term_ref_pic_set_size = s->lt_rps_bits,
      .pred_weight_table = s->weights,
   };

   if (s->slice_type != 2) {
      out->num_ref_idx_l0_active_minus1 = s->num_ref_idx_active[0] - 1;
      memcpy(out->ref_idx_l0, list0, sizeof(out->ref_idx_l0));
   }
   if (s->slice_type == 0) {
      out->num_ref_idx_l1_active_minus1 = s->num_ref_idx_active[1] - 1;
      memcpy(out->ref_idx_l1, list1, sizeof(out->ref_idx_l1));
   }

#define FLAG(cond, v4l2)                                                       \
   if (cond)                                                                   \
      out->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_##v4l2
   FLAG(s->sao_luma, SLICE_SAO_LUMA);
   FLAG(s->sao_chroma, SLICE_SAO_CHROMA);
   FLAG(s->temporal_mvp, SLICE_TEMPORAL_MVP_ENABLED);
   FLAG(s->mvd_l1_zero, MVD_L1_ZERO);
   FLAG(s->cabac_init, CABAC_INIT);
   FLAG(s->collocated_from_l0, COLLOCATED_FROM_L0);
   FLAG(s->deblocking_disabled, SLICE_DEBLOCKING_FILTER_DISABLED);
   FLAG(s->loop_filter_across, SLICE_LOOP_FILTER_ACROSS_SLICES_ENABLED);
   FLAG(s->dependent, DEPENDENT_SLICE_SEGMENT);
#undef FLAG
}
