/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_video_vp9.h"

#include <string.h>

#include "util/macros.h"

bool
hk_vp9_fill_frame(const StdVideoDecodeVP9PictureInfo *pic, uint32_t width,
                  uint32_t height, struct v4l2_ctrl_vp9_frame *out)
{
   const StdVideoVP9ColorConfig *color = pic->pColorConfig;
   const StdVideoVP9LoopFilter *lf = pic->pLoopFilter;
   const StdVideoVP9Segmentation *seg = pic->pSegmentation;
   const bool key = pic->frame_type == STD_VIDEO_VP9_FRAME_TYPE_KEY;

   if (!width || !height || width > 65536 || height > 65536 || !color || !lf)
      return false;

   /* A tile is at least four superblocks wide (6.2.14) */
   const unsigned sb_cols = DIV_ROUND_UP(width, 64);
   if (pic->tile_rows_log2 > 2 || pic->tile_cols_log2 > 6 ||
       (pic->tile_cols_log2 && (sb_cols >> pic->tile_cols_log2) < 4))
      return false;

   *out = (struct v4l2_ctrl_vp9_frame){
      .lf.level = lf->loop_filter_level,
      .lf.sharpness = lf->loop_filter_sharpness,
      .lf.flags = (lf->flags.loop_filter_delta_enabled
                      ? V4L2_VP9_LOOP_FILTER_FLAG_DELTA_ENABLED : 0) |
                  (lf->flags.loop_filter_delta_update
                      ? V4L2_VP9_LOOP_FILTER_FLAG_DELTA_UPDATE : 0),
      .quant.base_q_idx = pic->base_q_idx,
      .quant.delta_q_y_dc = pic->delta_q_y_dc,
      .quant.delta_q_uv_dc = pic->delta_q_uv_dc,
      .quant.delta_q_uv_ac = pic->delta_q_uv_ac,
      .frame_width_minus_1 = width - 1,
      .frame_height_minus_1 = height - 1,
      .render_width_minus_1 = width - 1,
      .render_height_minus_1 = height - 1,
      /* Bit 0 is the intra frame's */
      .ref_frame_sign_bias = (pic->ref_frame_sign_bias_mask >> 1) & 7,
      /* 0 and 1 both reset nothing (7.2) */
      .reset_frame_context = pic->reset_frame_context == 3
                                ? V4L2_VP9_RESET_FRAME_CTX_ALL
                             : pic->reset_frame_context == 2
                                ? V4L2_VP9_RESET_FRAME_CTX_SPEC
                                : V4L2_VP9_RESET_FRAME_CTX_NONE,
      .frame_context_idx = pic->frame_context_idx,
      .profile = pic->profile,
      .bit_depth = color->BitDepth,
      .interpolation_filter = pic->interpolation_filter,
      .tile_cols_log2 = pic->tile_cols_log2,
      .tile_rows_log2 = pic->tile_rows_log2,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(out->lf.ref_deltas); i++)
      out->lf.ref_deltas[i] = lf->loop_filter_ref_deltas[i];
   for (unsigned i = 0; i < ARRAY_SIZE(out->lf.mode_deltas); i++)
      out->lf.mode_deltas[i] = lf->loop_filter_mode_deltas[i];

   if (pic->flags.segmentation_enabled && seg) {
      out->seg.flags =
         V4L2_VP9_SEGMENTATION_FLAG_ENABLED |
         (seg->flags.segmentation_update_map
             ? V4L2_VP9_SEGMENTATION_FLAG_UPDATE_MAP : 0) |
         (seg->flags.segmentation_temporal_update
             ? V4L2_VP9_SEGMENTATION_FLAG_TEMPORAL_UPDATE : 0) |
         (seg->flags.segmentation_update_data
             ? V4L2_VP9_SEGMENTATION_FLAG_UPDATE_DATA : 0) |
         (seg->flags.segmentation_abs_or_delta_update
             ? V4L2_VP9_SEGMENTATION_FLAG_ABS_OR_DELTA_UPDATE : 0);

      memcpy(out->seg.tree_probs, seg->segmentation_tree_probs,
             sizeof(out->seg.tree_probs));
      memcpy(out->seg.pred_probs, seg->segmentation_pred_prob,
             sizeof(out->seg.pred_probs));

      for (unsigned i = 0; i < ARRAY_SIZE(out->seg.feature_enabled); i++) {
         out->seg.feature_enabled[i] =
            seg->FeatureEnabled[i] & V4L2_VP9_SEGMENT_FEATURE_ENABLED_MASK;

         for (unsigned j = 0; j < V4L2_VP9_SEG_LVL_MAX; j++) {
            if (seg->FeatureEnabled[i] & BITFIELD_BIT(j))
               out->seg.feature_data[i][j] = seg->FeatureData[i][j];
         }
      }
   }

#define FLAG(cond, v4l2)                                                       \
   if (cond)                                                                   \
      out->flags |= V4L2_VP9_FRAME_FLAG_##v4l2
   FLAG(key, KEY_FRAME);
   FLAG(pic->flags.show_frame, SHOW_FRAME);
   FLAG(pic->flags.error_resilient_mode, ERROR_RESILIENT);
   FLAG(!key && pic->flags.intra_only, INTRA_ONLY);
   FLAG(pic->flags.allow_high_precision_mv, ALLOW_HIGH_PREC_MV);
   FLAG(pic->flags.refresh_frame_context && !pic->flags.error_resilient_mode,
        REFRESH_FRAME_CTX);
   FLAG(pic->flags.frame_parallel_decoding_mode, PARALLEL_DEC_MODE);
   FLAG(color->subsampling_x, X_SUBSAMPLING);
   FLAG(color->subsampling_y, Y_SUBSAMPLING);
   FLAG(color->flags.color_range, COLOR_RANGE_FULL_SWING);
#undef FLAG

   return true;
}

/* The boolean decoder (9.2) */
struct hk_vp9_bool {
   const uint8_t *data, *end;
   uint32_t value; /* the next byte's bits below the decoder's eight */
   unsigned range, bits;
};

static bool
hk_vp9_bool(struct hk_vp9_bool *b, unsigned prob)
{
   const unsigned split = 1 + (((b->range - 1) * prob) >> 8);
   bool bit;

   if (!b->bits) {
      b->value |= b->data < b->end ? *b->data++ : 0;
      b->bits = 8;
   }

   if (b->value >= split << 8) {
      b->value -= split << 8;
      b->range -= split;
      bit = true;
   } else {
      b->range = split;
      bit = false;
   }

   while (b->range < 128) {
      if (!b->bits) {
         b->value |= b->data < b->end ? *b->data++ : 0;
         b->bits = 8;
      }

      b->range <<= 1;
      b->value <<= 1;
      b->bits--;
   }

   return bit;
}

static bool
hk_vp9_bool_init(struct hk_vp9_bool *b, const uint8_t *data, size_t size)
{
   if (!size)
      return false;

   *b = (struct hk_vp9_bool){
      .data = data + 1,
      .end = data + size,
      .value = (uint32_t)data[0] << 8,
      .range = 255,
   };

   /* The marker bit */
   return !hk_vp9_bool(b, 128);
}

static unsigned
hk_vp9_literal(struct hk_vp9_bool *b, unsigned n)
{
   unsigned v = 0;

   while (n--)
      v = (v << 1) | hk_vp9_bool(b, 128);

   return v;
}

/* inv_map_table (6.3.5): 7, 20 .. 254, then the others in order */
static uint8_t
hk_vp9_inv_map(unsigned i)
{
   if (i < 20)
      return 7 + 13 * i;

   /* Twelve others between two of the first twenty, six before them */
   i -= 20;
   return MIN2(i < 6 ? i + 1 : i + 2 + (i - 6) / 12, 253);
}

/* diff_update_prob (6.3.3): the remapped delta, 0 for none */
static void
hk_vp9_diff(struct hk_vp9_bool *b, uint8_t *probs, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      unsigned v;

      if (!hk_vp9_bool(b, 252))
         continue;

      /* decode_term_subexp (6.3.4) */
      if (!hk_vp9_literal(b, 1)) {
         v = hk_vp9_literal(b, 4);
      } else if (!hk_vp9_literal(b, 1)) {
         v = hk_vp9_literal(b, 4) + 16;
      } else if (!hk_vp9_literal(b, 1)) {
         v = hk_vp9_literal(b, 5) + 32;
      } else {
         v = hk_vp9_literal(b, 7);
         if (v < 65)
            v += 64;
         else
            v = (v << 1) - 1 + hk_vp9_literal(b, 1);
      }

      probs[i] = hk_vp9_inv_map(v);
   }
}

/* update_mv_prob (6.3.17): the new probability, 0 for none */
static void
hk_vp9_mv(struct hk_vp9_bool *b, uint8_t *probs, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      if (hk_vp9_bool(b, 252))
         probs[i] = (hk_vp9_literal(b, 7) << 1) | 1;
   }
}

bool
hk_vp9_parse_compressed_header(const uint8_t *data, size_t size,
                               struct v4l2_ctrl_vp9_frame *frame,
                               struct v4l2_ctrl_vp9_compressed_hdr *out)
{
   const struct v4l2_vp9_quantization *q = &frame->quant;
   const bool lossless = !q->base_q_idx && !q->delta_q_y_dc &&
                         !q->delta_q_uv_dc && !q->delta_q_uv_ac;
   const bool intra = frame->flags & (V4L2_VP9_FRAME_FLAG_KEY_FRAME |
                                      V4L2_VP9_FRAME_FLAG_INTRA_ONLY);
   struct hk_vp9_bool b;

   memset(out, 0, sizeof(*out));
   frame->reference_mode = V4L2_VP9_REFERENCE_MODE_SINGLE_REFERENCE;

   if (!hk_vp9_bool_init(&b, data, size))
      return false;

   out->tx_mode = V4L2_VP9_TX_MODE_ONLY_4X4;
   if (!lossless) {
      out->tx_mode = hk_vp9_literal(&b, 2);
      if (out->tx_mode == V4L2_VP9_TX_MODE_ALLOW_32X32)
         out->tx_mode += hk_vp9_literal(&b, 1);
   }

   if (out->tx_mode == V4L2_VP9_TX_MODE_SELECT) {
      hk_vp9_diff(&b, &out->tx8[0][0], sizeof(out->tx8));
      hk_vp9_diff(&b, &out->tx16[0][0], sizeof(out->tx16));
      hk_vp9_diff(&b, &out->tx32[0][0], sizeof(out->tx32));
   }

   for (unsigned t = 0;
        t <= MIN2(out->tx_mode, V4L2_VP9_TX_MODE_ALLOW_32X32); t++) {
      if (!hk_vp9_literal(&b, 1))
         continue;

      for (unsigned i = 0; i < 2; i++) {
         for (unsigned j = 0; j < 2; j++) {
            /* The first band has three contexts, the others six */
            for (unsigned k = 0; k < 6; k++)
               hk_vp9_diff(&b, &out->coef[t][i][j][k][0][0], k ? 18 : 9);
         }
      }
   }

   hk_vp9_diff(&b, out->skip, sizeof(out->skip));

   if (intra)
      return true;

   hk_vp9_diff(&b, &out->inter_mode[0][0], sizeof(out->inter_mode));
   if (frame->interpolation_filter == V4L2_VP9_INTERP_FILTER_SWITCHABLE)
      hk_vp9_diff(&b, &out->interp_filter[0][0], sizeof(out->interp_filter));
   hk_vp9_diff(&b, out->is_inter, sizeof(out->is_inter));

   /* Compound prediction needs references of two directions */
   const unsigned bias = frame->ref_frame_sign_bias & 7;
   if (bias != 0 && bias != 7 && hk_vp9_literal(&b, 1))
      frame->reference_mode = hk_vp9_literal(&b, 1)
                                 ? V4L2_VP9_REFERENCE_MODE_SELECT
                                 : V4L2_VP9_REFERENCE_MODE_COMPOUND_REFERENCE;

   if (frame->reference_mode == V4L2_VP9_REFERENCE_MODE_SELECT)
      hk_vp9_diff(&b, out->comp_mode, sizeof(out->comp_mode));
   if (frame->reference_mode != V4L2_VP9_REFERENCE_MODE_COMPOUND_REFERENCE)
      hk_vp9_diff(&b, &out->single_ref[0][0], sizeof(out->single_ref));
   if (frame->reference_mode != V4L2_VP9_REFERENCE_MODE_SINGLE_REFERENCE)
      hk_vp9_diff(&b, out->comp_ref, sizeof(out->comp_ref));

   hk_vp9_diff(&b, &out->y_mode[0][0], sizeof(out->y_mode));
   hk_vp9_diff(&b, &out->partition[0][0], sizeof(out->partition));

   hk_vp9_mv(&b, out->mv.joint, sizeof(out->mv.joint));
   for (unsigned i = 0; i < 2; i++) {
      hk_vp9_mv(&b, &out->mv.sign[i], 1);
      hk_vp9_mv(&b, out->mv.classes[i], sizeof(out->mv.classes[i]));
      hk_vp9_mv(&b, &out->mv.class0_bit[i], 1);
      hk_vp9_mv(&b, out->mv.bits[i], sizeof(out->mv.bits[i]));
   }
   for (unsigned i = 0; i < 2; i++) {
      hk_vp9_mv(&b, &out->mv.class0_fr[i][0][0], sizeof(out->mv.class0_fr[i]));
      hk_vp9_mv(&b, out->mv.fr[i], sizeof(out->mv.fr[i]));
   }
   if (frame->flags & V4L2_VP9_FRAME_FLAG_ALLOW_HIGH_PREC_MV) {
      for (unsigned i = 0; i < 2; i++) {
         hk_vp9_mv(&b, &out->mv.class0_hp[i], 1);
         hk_vp9_mv(&b, &out->mv.hp[i], 1);
      }
   }

   return true;
}

bool
hk_vp9_check_tiles(const uint8_t *data, size_t size, unsigned cols_log2,
                   unsigned rows_log2)
{
   if (cols_log2 > 6 || rows_log2 > 2)
      return false;

   for (unsigned i = (1u << (cols_log2 + rows_log2)) - 1; i; i--) {
      if (size < 4)
         return false;

      const uint32_t tile = (uint32_t)data[0] << 24 | data[1] << 16 |
                            data[2] << 8 | data[3];
      if (!tile || tile > size - 4)
         return false;

      data += 4 + (size_t)tile;
      size -= 4 + (size_t)tile;
   }

   return size > 0;
}
