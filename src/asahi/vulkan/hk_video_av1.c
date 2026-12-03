/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_video_av1.h"

#include <stdlib.h>
#include <string.h>

#include "util/macros.h"
#include "util/u_math.h"

#define HK_AV1_SUPERRES_NUM       8
#define HK_AV1_SUPERRES_DENOM_MIN 9
#define HK_AV1_WARP_BITS          16

void
hk_av1_fill_sequence(const StdVideoAV1SequenceHeader *seq,
                     struct v4l2_ctrl_av1_sequence *out)
{
   const StdVideoAV1ColorConfig *color = seq->pColorConfig;

   *out = (struct v4l2_ctrl_av1_sequence){
      .seq_profile = seq->seq_profile,
      .order_hint_bits = seq->flags.enable_order_hint
                            ? seq->order_hint_bits_minus_1 + 1
                            : 0,
      .bit_depth = color ? color->BitDepth : 8,
      .max_frame_width_minus_1 = seq->max_frame_width_minus_1,
      .max_frame_height_minus_1 = seq->max_frame_height_minus_1,
   };

#define FLAG(cond, v4l2)                                                       \
   if (cond)                                                                   \
      out->flags |= V4L2_AV1_SEQUENCE_FLAG_##v4l2
   FLAG(seq->flags.still_picture, STILL_PICTURE);
   FLAG(seq->flags.use_128x128_superblock, USE_128X128_SUPERBLOCK);
   FLAG(seq->flags.enable_filter_intra, ENABLE_FILTER_INTRA);
   FLAG(seq->flags.enable_intra_edge_filter, ENABLE_INTRA_EDGE_FILTER);
   FLAG(seq->flags.enable_interintra_compound, ENABLE_INTERINTRA_COMPOUND);
   FLAG(seq->flags.enable_masked_compound, ENABLE_MASKED_COMPOUND);
   FLAG(seq->flags.enable_warped_motion, ENABLE_WARPED_MOTION);
   FLAG(seq->flags.enable_dual_filter, ENABLE_DUAL_FILTER);
   FLAG(seq->flags.enable_order_hint, ENABLE_ORDER_HINT);
   FLAG(seq->flags.enable_jnt_comp, ENABLE_JNT_COMP);
   FLAG(seq->flags.enable_ref_frame_mvs, ENABLE_REF_FRAME_MVS);
   FLAG(seq->flags.enable_superres, ENABLE_SUPERRES);
   FLAG(seq->flags.enable_cdef, ENABLE_CDEF);
   FLAG(seq->flags.enable_restoration, ENABLE_RESTORATION);
   FLAG(seq->flags.film_grain_params_present, FILM_GRAIN_PARAMS_PRESENT);
   FLAG(color && color->flags.mono_chrome, MONO_CHROME);
   FLAG(color && color->flags.color_range, COLOR_RANGE);
   FLAG(color && color->flags.separate_uv_delta_q, SEPARATE_UV_DELTA_Q);
   FLAG(!color || color->subsampling_x, SUBSAMPLING_X);
   FLAG(!color || color->subsampling_y, SUBSAMPLING_Y);
#undef FLAG
}

/* Round2Signed (4.7) */
static int64_t
hk_av1_round2_signed(int64_t x, unsigned n)
{
   int64_t half = n ? INT64_C(1) << (n - 1) : 0;

   return x < 0 ? -((-x + half) >> n) : (x + half) >> n;
}

static int32_t
hk_av1_clip16(int64_t x)
{
   return CLAMP(x, INT16_MIN, INT16_MAX);
}

bool
hk_av1_warp_valid(const int32_t p[6])
{
   if (p[2] <= 0)
      return false;

   /* resolveDivisor (7.11.3.7); Div_Lut[f] is Round2(1 << 22, 256 + f) */
   const unsigned n = util_logbase2(p[2]);
   const int64_t e = p[2] - (INT64_C(1) << n);
   const int64_t f = n > 8 ? (e + (INT64_C(1) << (n - 9))) >> (n - 8)
                           : e << (8 - n);
   const int64_t den = 256 + f;
   const int64_t factor = ((INT64_C(1) << 22) + den / 2) / den;
   const unsigned shift = n + 14;

   const int64_t v = (int64_t)p[4] * (1 << HK_AV1_WARP_BITS);
   const int64_t w = (int64_t)p[3] * p[4];

   int32_t alpha = hk_av1_clip16((int64_t)p[2] - (1 << HK_AV1_WARP_BITS));
   int32_t beta = hk_av1_clip16(p[3]);
   int32_t gamma = hk_av1_clip16(hk_av1_round2_signed(v * factor, shift));
   int32_t delta =
      hk_av1_clip16(p[5] - hk_av1_round2_signed(w * factor, shift) -
                    (INT64_C(1) << HK_AV1_WARP_BITS));

   alpha = hk_av1_round2_signed(alpha, 6) * 64;
   beta = hk_av1_round2_signed(beta, 6) * 64;
   gamma = hk_av1_round2_signed(gamma, 6) * 64;
   delta = hk_av1_round2_signed(delta, 6) * 64;

   return 4 * abs(alpha) + 7 * abs(beta) < (1 << HK_AV1_WARP_BITS) &&
          4 * abs(gamma) + 4 * abs(delta) < (1 << HK_AV1_WARP_BITS);
}

/* One direction's tiles: the starts in 4x4 units (the end too) and the sizes in
 * superblocks. A client may leave the arrays of a uniform spacing out. */
static bool
hk_av1_fill_tiles(const uint16_t *starts, const uint16_t *sizes, unsigned count,
                  bool uniform, unsigned mi_end, unsigned sb_shift,
                  unsigned max, uint32_t *out_starts, uint32_t *out_sizes)
{
   const unsigned sbs = DIV_ROUND_UP(mi_end, 1u << sb_shift);

   if (!count || count > max || (!sizes && !uniform && !starts))
      return false;

   if (!sizes && !starts) {
      /* 5.9.15: a power of two of columns or rows, the last ones short */
      unsigned log2 = util_logbase2_ceil(count);
      unsigned size = (sbs + (1u << log2) - 1) >> log2;

      for (unsigned i = 0; i < count; i++) {
         if (i * size >= sbs)
            return false;

         out_starts[i] = (i * size) << sb_shift;
         out_sizes[i] = MIN2(size, sbs - i * size) - 1;
      }
   } else {
      unsigned sb = 0;

      for (unsigned i = 0; i < count; i++) {
         if (!sizes)
            sb = starts[i] >> sb_shift;

         unsigned size = sizes ? sizes[i] + 1
                         : i + 1 < count
                            ? (starts[i + 1] >> sb_shift) - sb
                            : sbs - sb;
         if (!size || sb + size > sbs)
            return false;

         out_starts[i] = sb << sb_shift;
         out_sizes[i] = size - 1;
         sb += size;
      }
   }

   out_starts[count] = mi_end;
   return true;
}

bool
hk_av1_fill_frame(const StdVideoAV1SequenceHeader *seq,
                  const StdVideoDecodeAV1PictureInfo *pic,
                  uint32_t upscaled_width, uint32_t height,
                  struct v4l2_ctrl_av1_frame *out)
{
   const StdVideoAV1TileInfo *ti = pic->pTileInfo;
   const unsigned denom = pic->flags.use_superres
                             ? pic->coded_denom + HK_AV1_SUPERRES_DENOM_MIN
                             : HK_AV1_SUPERRES_NUM;
   const unsigned width =
      (upscaled_width * HK_AV1_SUPERRES_NUM + denom / 2) / denom;
   const unsigned sb_shift = seq->flags.use_128x128_superblock ? 5 : 4;

   memset(out, 0, sizeof(*out));

   if (!ti || !pic->pQuantization || !upscaled_width || !height || denom > 16)
      return false;

   if (!hk_av1_fill_tiles(ti->pMiColStarts, ti->pWidthInSbsMinus1, ti->TileCols,
                          ti->flags.uniform_tile_spacing_flag,
                          2 * ((width + 7) >> 3), sb_shift,
                          V4L2_AV1_MAX_TILE_COLS, out->tile_info.mi_col_starts,
                          out->tile_info.width_in_sbs_minus_1) ||
       !hk_av1_fill_tiles(ti->pMiRowStarts, ti->pHeightInSbsMinus1,
                          ti->TileRows, ti->flags.uniform_tile_spacing_flag,
                          2 * ((height + 7) >> 3), sb_shift,
                          V4L2_AV1_MAX_TILE_ROWS, out->tile_info.mi_row_starts,
                          out->tile_info.height_in_sbs_minus_1) ||
       ti->TileCols * ti->TileRows > HK_AV1_MAX_TILES)
      return false;

   out->tile_info.tile_cols = ti->TileCols;
   out->tile_info.tile_rows = ti->TileRows;
   out->tile_info.context_update_tile_id = ti->context_update_tile_id;
   out->tile_info.tile_size_bytes =
      ti->TileCols * ti->TileRows > 1 ? ti->tile_size_bytes_minus_1 + 1 : 0;
   if (ti->flags.uniform_tile_spacing_flag)
      out->tile_info.flags |= V4L2_AV1_TILE_INFO_FLAG_UNIFORM_TILE_SPACING;

   const StdVideoAV1Quantization *q = pic->pQuantization;
   out->quantization = (struct v4l2_av1_quantization){
      .base_q_idx = q->base_q_idx,
      .delta_q_y_dc = q->DeltaQYDc,
      .delta_q_u_dc = q->DeltaQUDc,
      .delta_q_u_ac = q->DeltaQUAc,
      .delta_q_v_dc = q->DeltaQVDc,
      .delta_q_v_ac = q->DeltaQVAc,
      .qm_y = q->qm_y,
      .qm_u = q->qm_u,
      .qm_v = q->qm_v,
      .delta_q_res = pic->delta_q_res,
      .flags =
         (q->flags.using_qmatrix ? V4L2_AV1_QUANTIZATION_FLAG_USING_QMATRIX : 0) |
         (q->flags.diff_uv_delta ? V4L2_AV1_QUANTIZATION_FLAG_DIFF_UV_DELTA : 0) |
         (pic->flags.delta_q_present ? V4L2_AV1_QUANTIZATION_FLAG_DELTA_Q_PRESENT
                                     : 0),
   };

   out->superres_denom = denom;

   if (pic->flags.segmentation_enabled) {
      out->segmentation.flags =
         V4L2_AV1_SEGMENTATION_FLAG_ENABLED |
         (pic->flags.segmentation_update_map
             ? V4L2_AV1_SEGMENTATION_FLAG_UPDATE_MAP : 0) |
         (pic->flags.segmentation_temporal_update
             ? V4L2_AV1_SEGMENTATION_FLAG_TEMPORAL_UPDATE : 0) |
         (pic->flags.segmentation_update_data
             ? V4L2_AV1_SEGMENTATION_FLAG_UPDATE_DATA : 0);

      static const int16_t limits[V4L2_AV1_SEG_LVL_MAX] = {255, 63, 63, 63,
                                                           63, 7};
      const StdVideoAV1Segmentation *s = pic->pSegmentation;
      for (unsigned i = 0; s && i < V4L2_AV1_MAX_SEGMENTS; i++) {
         for (unsigned j = 0; j < V4L2_AV1_SEG_LVL_MAX; j++) {
            if (!(s->FeatureEnabled[i] & BITFIELD_BIT(j)))
               continue;

            out->segmentation.feature_enabled[i] |=
               V4L2_AV1_SEGMENT_FEATURE_ENABLED(j);
            /* Clip3 of 5.9.14: the kernel refuses a value past it */
            out->segmentation.feature_data[i][j] =
               CLAMP(s->FeatureData[i][j],
                     j < V4L2_AV1_SEG_LVL_REF_FRAME ? -limits[j] : 0,
                     limits[j]);
            out->segmentation.last_active_seg_id = i;
            if (j >= V4L2_AV1_SEG_LVL_REF_FRAME)
               out->segmentation.flags |=
                  V4L2_AV1_SEGMENTATION_FLAG_SEG_ID_PRE_SKIP;
         }
      }
   }

   const StdVideoAV1LoopFilter *lf = pic->pLoopFilter;
   if (lf) {
      for (unsigned i = 0; i < ARRAY_SIZE(out->loop_filter.level); i++)
         out->loop_filter.level[i] = lf->loop_filter_level[i];
      for (unsigned i = 0; i < ARRAY_SIZE(out->loop_filter.ref_deltas); i++)
         out->loop_filter.ref_deltas[i] = lf->loop_filter_ref_deltas[i];
      for (unsigned i = 0; i < ARRAY_SIZE(out->loop_filter.mode_deltas); i++)
         out->loop_filter.mode_deltas[i] = lf->loop_filter_mode_deltas[i];

      out->loop_filter.sharpness = lf->loop_filter_sharpness;
      if (lf->flags.loop_filter_delta_enabled)
         out->loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_ENABLED;
      if (lf->flags.loop_filter_delta_update)
         out->loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_UPDATE;
   }
   out->loop_filter.delta_lf_res = pic->delta_lf_res;
   if (pic->flags.delta_lf_present)
      out->loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_LF_PRESENT;
   if (pic->flags.delta_lf_multi)
      out->loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_LF_MULTI;

   const StdVideoAV1CDEF *cdef = pic->pCDEF;
   if (cdef) {
      out->cdef.damping_minus_3 = cdef->cdef_damping_minus_3;
      out->cdef.bits = cdef->cdef_bits;
      /* A secondary strength of 3 means 4 (5.9.19); clients give either */
#define SEC(x) ((x) == 3 ? 4 : (x))
      for (unsigned i = 0; i < MIN2(1u << (cdef->cdef_bits & 3),
                                    V4L2_AV1_CDEF_MAX);
           i++) {
         out->cdef.y_pri_strength[i] = cdef->cdef_y_pri_strength[i];
         out->cdef.y_sec_strength[i] = SEC(cdef->cdef_y_sec_strength[i]);
         out->cdef.uv_pri_strength[i] = cdef->cdef_uv_pri_strength[i];
         out->cdef.uv_sec_strength[i] = SEC(cdef->cdef_uv_sec_strength[i]);
      }
#undef SEC
   }

   const StdVideoAV1LoopRestoration *lr = pic->pLoopRestoration;
   if (pic->flags.UsesLr && lr) {
      unsigned log2[V4L2_AV1_NUM_PLANES_MAX];

      for (unsigned i = 0; i < V4L2_AV1_NUM_PLANES_MAX; i++) {
         /* log2 of the size less 5, as clients and drivers have it */
         unsigned v = lr->LoopRestorationSize[i];
         log2[i] = v >= 64 ? util_logbase2(v) : v + 5;

         out->loop_restoration.frame_restoration_type[i] =
            (enum v4l2_av1_frame_restoration_type)lr->FrameRestorationType[i];
      }

      if (log2[0] < 6 || log2[0] > 8 || log2[1] > log2[0] ||
          log2[0] - log2[1] > 1)
         return false;

      /* usesChromaLr is not the planes' in FFmpeg where V alone has it */
      out->loop_restoration.flags =
         V4L2_AV1_LOOP_RESTORATION_FLAG_USES_LR |
         (lr->FrameRestorationType[1] || lr->FrameRestorationType[2]
             ? V4L2_AV1_LOOP_RESTORATION_FLAG_USES_CHROMA_LR
             : 0);
      out->loop_restoration.lr_unit_shift = log2[0] - 6;
      out->loop_restoration.lr_uv_shift = log2[0] - log2[1];
      for (unsigned i = 0; i < V4L2_AV1_NUM_PLANES_MAX; i++)
         out->loop_restoration.loop_restoration_size[i] =
            1u << (i ? log2[1] : log2[0]);
   }

   const StdVideoAV1GlobalMotion *gm = pic->pGlobalMotion;
   for (unsigned i = 0; i < V4L2_AV1_TOTAL_REFS_PER_FRAME; i++) {
      static const int32_t identity[6] = {
         0, 0, 1 << HK_AV1_WARP_BITS, 0, 0, 1 << HK_AV1_WARP_BITS,
      };
      const unsigned type = i && gm ? gm->GmType[i] : 0;

      if (type > V4L2_AV1_WARP_MODEL_AFFINE)
         return false;

      const int32_t *p = type ? gm->gm_params[i] : identity;

      /* No frame header codes a larger one (5.9.25) */
      for (unsigned j = 0; j < 6; j++) {
         const int64_t max = j < 2 ? 1 << 22 : 1 << 13;

         if (llabs((int64_t)p[j] - identity[j]) > max)
            return false;
      }

      out->global_motion.type[i] = (enum v4l2_av1_warp_model)type;
      for (unsigned j = 0; j < 6; j++)
         out->global_motion.params[i][j] = p[j];

      if (type)
         out->global_motion.flags[i] |= V4L2_AV1_GLOBAL_MOTION_FLAG_IS_GLOBAL;
      if (type == V4L2_AV1_WARP_MODEL_ROTZOOM)
         out->global_motion.flags[i] |= V4L2_AV1_GLOBAL_MOTION_FLAG_IS_ROT_ZOOM;
      if (type == V4L2_AV1_WARP_MODEL_TRANSLATION)
         out->global_motion.flags[i] |=
            V4L2_AV1_GLOBAL_MOTION_FLAG_IS_TRANSLATION;

      if (!hk_av1_warp_valid(p))
         out->global_motion.invalid |= V4L2_AV1_GLOBAL_MOTION_IS_INVALID(i);
   }

   out->skip_mode_frame[0] = pic->SkipModeFrame[0];
   out->skip_mode_frame[1] = pic->SkipModeFrame[1];
   out->primary_ref_frame = pic->primary_ref_frame;
   out->frame_type = (enum v4l2_av1_frame_type)pic->frame_type;
   out->order_hint = pic->OrderHint;
   out->upscaled_width = upscaled_width;
   out->interpolation_filter =
      pic->flags.is_filter_switchable
         ? V4L2_AV1_INTERPOLATION_FILTER_SWITCHABLE
         : (enum v4l2_av1_interpolation_filter)pic->interpolation_filter;
   out->tx_mode = (enum v4l2_av1_tx_mode)pic->TxMode;
   out->frame_width_minus_1 = width - 1;
   out->frame_height_minus_1 = height - 1;
   out->render_width_minus_1 = upscaled_width - 1;
   out->render_height_minus_1 = height - 1;
   out->current_frame_id = pic->current_frame_id;
   out->refresh_frame_flags = pic->refresh_frame_flags;

#define FLAG(std, v4l2)                                                        \
   if (pic->flags.std)                                                         \
      out->flags |= V4L2_AV1_FRAME_FLAG_##v4l2
   FLAG(error_resilient_mode, ERROR_RESILIENT_MODE);
   FLAG(disable_cdf_update, DISABLE_CDF_UPDATE);
   FLAG(allow_screen_content_tools, ALLOW_SCREEN_CONTENT_TOOLS);
   FLAG(force_integer_mv, FORCE_INTEGER_MV);
   FLAG(allow_intrabc, ALLOW_INTRABC);
   FLAG(use_superres, USE_SUPERRES);
   FLAG(allow_high_precision_mv, ALLOW_HIGH_PRECISION_MV);
   FLAG(is_motion_mode_switchable, IS_MOTION_MODE_SWITCHABLE);
   FLAG(use_ref_frame_mvs, USE_REF_FRAME_MVS);
   FLAG(disable_frame_end_update_cdf, DISABLE_FRAME_END_UPDATE_CDF);
   FLAG(allow_warped_motion, ALLOW_WARPED_MOTION);
   FLAG(reference_select, REFERENCE_SELECT);
   FLAG(reduced_tx_set, REDUCED_TX_SET);
   FLAG(frame_size_override_flag, FRAME_SIZE_OVERRIDE);
   FLAG(buffer_removal_time_present_flag, BUFFER_REMOVAL_TIME_PRESENT);
   FLAG(frame_refs_short_signaling, FRAME_REFS_SHORT_SIGNALING);
   FLAG(skip_mode_present, SKIP_MODE_PRESENT);
   /* The flag is set where the mode is allowed (5.9.22) */
   FLAG(skip_mode_present, SKIP_MODE_ALLOWED);
#undef FLAG

   return true;
}

bool
hk_av1_fill_grain(const StdVideoAV1SequenceHeader *seq,
                  const StdVideoDecodeAV1PictureInfo *pic,
                  struct hk_av1_grain_params *out)
{
   const StdVideoAV1FilmGrain *g = pic->pFilmGrain;
   const StdVideoAV1ColorConfig *color = seq->pColorConfig;

   if (!pic->flags.apply_grain || !g ||
       g->num_y_points > ARRAY_SIZE(out->point_y_value) ||
       g->num_cb_points > ARRAY_SIZE(out->point_cb_value) ||
       g->num_cr_points > ARRAY_SIZE(out->point_cr_value))
      return false;

   *out = (struct hk_av1_grain_params){
      .grain_seed = g->grain_seed,
      .num_y_points = g->num_y_points,
      .num_cb_points = g->num_cb_points,
      .num_cr_points = g->num_cr_points,
      .chroma_scaling_from_luma = g->flags.chroma_scaling_from_luma,
      .grain_scaling_minus_8 = g->grain_scaling_minus_8,
      .ar_coeff_lag = g->ar_coeff_lag,
      .ar_coeff_shift_minus_6 = g->ar_coeff_shift_minus_6,
      .grain_scale_shift = g->grain_scale_shift,
      .cb_mult = g->cb_mult,
      .cb_luma_mult = g->cb_luma_mult,
      .cb_offset = g->cb_offset,
      .cr_mult = g->cr_mult,
      .cr_luma_mult = g->cr_luma_mult,
      .cr_offset = g->cr_offset,
      .overlap_flag = g->flags.overlap_flag,
      .clip_to_restricted_range = g->flags.clip_to_restricted_range,
      .bit_depth = color ? color->BitDepth : 8,
      .subsampling_x = color ? color->subsampling_x : 1,
      .subsampling_y = color ? color->subsampling_y : 1,
      .mono_chrome = color && color->flags.mono_chrome,
      .mc_identity = color && color->matrix_coefficients ==
                                 STD_VIDEO_AV1_MATRIX_COEFFICIENTS_IDENTITY,
   };

   memcpy(out->point_y_value, g->point_y_value, g->num_y_points);
   memcpy(out->point_y_scaling, g->point_y_scaling, g->num_y_points);
   memcpy(out->point_cb_value, g->point_cb_value, g->num_cb_points);
   memcpy(out->point_cb_scaling, g->point_cb_scaling, g->num_cb_points);
   memcpy(out->point_cr_value, g->point_cr_value, g->num_cr_points);
   memcpy(out->point_cr_scaling, g->point_cr_scaling, g->num_cr_points);

   /* Coded bytes in a signed type */
   for (unsigned i = 0; i < ARRAY_SIZE(out->ar_coeffs_y); i++)
      out->ar_coeffs_y[i] = (uint8_t)g->ar_coeffs_y_plus_128[i] - 128;
   for (unsigned i = 0; i < ARRAY_SIZE(out->ar_coeffs_cb); i++) {
      out->ar_coeffs_cb[i] = (uint8_t)g->ar_coeffs_cb_plus_128[i] - 128;
      out->ar_coeffs_cr[i] = (uint8_t)g->ar_coeffs_cr_plus_128[i] - 128;
   }

   return hk_av1_grain_supported(out);
}
