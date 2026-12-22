/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * H.264 for the AVD's stateless V4L2 decoder: what Vulkan's Std structures
 * leave to the driver. The decoder takes one slice per job with its parsed
 * header (header_bit_size, the final reference lists, the weights), which
 * Vulkan does not give: only the slices' offsets. So each slice header is
 * parsed here (H.264 7.3.3) and the lists built (8.2.4), frames only: the
 * AVD decodes no interlaced picture (avd_h264_validate_sps).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <linux/videodev2.h>

#include "vk_video/vulkan_video_codec_h264std.h"
#include "vk_video/vulkan_video_codec_h264std_decode.h"

#define HK_H264_MAX_MODS 33

struct hk_h264_slice {
   uint8_t nal_ref_idc;
   uint8_t nal_unit_type;

   uint32_t first_mb_in_slice;
   /* 0 P, 1 B, 2 I, 3 SP, 4 SI (slice_type % 5) */
   uint8_t slice_type;
   uint32_t pic_parameter_set_id;
   uint32_t frame_num;
   uint32_t idr_pic_id;
   uint32_t pic_order_cnt_lsb;
   int32_t delta_pic_order_cnt_bottom;
   int32_t delta_pic_order_cnt[2];
   uint32_t redundant_pic_cnt;
   bool direct_spatial_mv_pred;
   uint8_t num_ref_idx_active_minus1[2];

   /* ref_pic_list_modification(): modification_of_pic_nums_idc and its
    * argument, per list, 3 not stored */
   struct {
      uint8_t idc;
      uint32_t value;
   } mods[2][HK_H264_MAX_MODS];
   uint8_t num_mods[2];

   uint8_t cabac_init_idc;
   int32_t slice_qp_delta;
   bool sp_for_switch;
   int32_t slice_qs_delta;
   uint8_t disable_deblocking_filter_idc;
   int8_t slice_alpha_c0_offset_div2;
   int8_t slice_beta_offset_div2;

   /* pred_weight_table() with the defaults filled in, as V4L2 takes it */
   struct v4l2_ctrl_h264_pred_weights weights;
   bool has_weights;

   /* Bits of the RBSP from the NAL header's first bit to slice_data() */
   uint32_t header_bit_size;
   uint32_t pic_order_cnt_bit_size;
   uint32_t dec_ref_pic_marking_bit_size;
};

/* A reference picture of the current frame, as the lists see it */
struct hk_h264_ref {
   /* Its entry in v4l2_ctrl_h264_decode_params::dpb */
   uint8_t dpb_index;
   bool long_term;
   /* FrameNum, or LongTermFrameIdx when long_term */
   uint32_t frame_num;
   /* PicOrderCnt(frame): the smaller of its fields' */
   int32_t poc;
};

/* Skips a start code prefix, returns the NAL unit's first byte */
const uint8_t *hk_h264_skip_start_code(const uint8_t *data, size_t *size);

/* Parses the slice header of the NAL unit at data (its header byte first).
 * Returns false on a malformed or unsupported header.
 */
bool hk_h264_parse_slice(const uint8_t *data, size_t size,
                         const StdVideoH264SequenceParameterSet *sps,
                         const StdVideoH264PictureParameterSet *pps,
                         struct hk_h264_slice *slice);

/* The final RefPicList0/1 of a frame's slice (8.2.4), as V4L2 references to
 * dpb entries. cur_frame_num and cur_poc are the current picture's.
 */
void hk_h264_ref_lists(const StdVideoH264SequenceParameterSet *sps,
                       const struct hk_h264_slice *slice,
                       const struct hk_h264_ref *refs, unsigned ref_count,
                       uint32_t cur_frame_num, int32_t cur_poc,
                       struct v4l2_h264_reference list0[32],
                       struct v4l2_h264_reference list1[32]);

void hk_h264_fill_sps(const StdVideoH264SequenceParameterSet *sps,
                      struct v4l2_ctrl_h264_sps *out);

void hk_h264_fill_pps(const StdVideoH264SequenceParameterSet *sps,
                      const StdVideoH264PictureParameterSet *pps,
                      bool scaling_matrix_present,
                      struct v4l2_ctrl_h264_pps *out);

/* Lists in the bitstream's zig-zag order (StdVideoH264ScalingLists, as
 * vk_video_derive_h264_scaling_list gives them) to V4L2's raster order.
 */
void hk_h264_fill_scaling(const StdVideoH264ScalingLists *lists,
                          struct v4l2_ctrl_h264_scaling_matrix *out);

void hk_h264_fill_slice_params(const struct hk_h264_slice *slice,
                               const struct v4l2_h264_reference list0[32],
                               const struct v4l2_h264_reference list1[32],
                               struct v4l2_ctrl_h264_slice_params *out);
