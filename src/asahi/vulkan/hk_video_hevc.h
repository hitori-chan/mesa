/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * HEVC for the AVD's stateless V4L2 decoder: what Vulkan's Std structures
 * leave to the driver. The decoder takes a frame's slice segments in one job,
 * each with its parsed header (the final reference lists, the weights, where
 * the slice data starts), and Vulkan gives only the segments' offsets. So each
 * slice segment header is parsed here (H.265 7.3.6) and the lists built
 * (8.3.4). Main and Main 10: no multilayer, range or screen content extension.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <linux/videodev2.h>

#include "vk_video/vulkan_video_codec_h265std.h"
#include "vk_video/vulkan_video_codec_h265std_decode.h"

#define HK_HEVC_MAX_REFS  16
/* V4L2_CID_STATELESS_HEVC_ENTRY_POINT_OFFSETS' dimension on the AVD */
#define HK_HEVC_MAX_ENTRY 256
/* V4L2_CID_STATELESS_HEVC_SLICE_PARAMS' dimension on the AVD, the most a level
 * allows (A.4.1) */
#define HK_HEVC_MAX_SLICES 600

struct hk_hevc_slice {
   uint8_t nal_unit_type;
   uint8_t temporal_id_plus1;

   bool first_slice_segment;
   bool no_output_of_prior_pics;
   bool dependent;
   uint32_t pps_id;
   uint32_t segment_addr;

   /* From here to the entry points a dependent segment has the values of the
    * independent one before it */
   uint8_t slice_type; /* 0 B, 1 P, 2 I */
   uint8_t colour_plane_id;
   uint32_t pic_order_cnt_lsb;
   uint32_t st_rps_bits, lt_rps_bits;
   bool temporal_mvp;
   bool sao_luma, sao_chroma;
   uint8_t num_ref_idx_active[2];
   bool list_mod[2];
   uint8_t list_entry[2][HK_HEVC_MAX_REFS];
   bool mvd_l1_zero;
   bool cabac_init;
   bool collocated_from_l0;
   uint8_t collocated_ref_idx;
   struct v4l2_hevc_pred_weight_table weights;
   uint8_t five_minus_max_num_merge_cand;
   int8_t qp_delta, cb_qp_offset, cr_qp_offset;
   bool deblocking_disabled;
   int8_t beta_offset_div2, tc_offset_div2;
   bool loop_filter_across;

   uint32_t num_entry_points;
   uint32_t entry_point[HK_HEVC_MAX_ENTRY];

   /* Where slice_segment_data() starts, in bytes of the NAL unit as it is in
    * the stream, from its header's first */
   uint32_t data_byte_offset;
};

const uint8_t *hk_hevc_skip_start_code(const uint8_t *data, size_t *size);

/* The bytes of the NAL unit at data, to the next start code or the end, without
 * trailing zeros: the kernel takes a slice's size to be its NAL unit's */
size_t hk_hevc_nal_size(const uint8_t *data, size_t size);

/* Parses the slice segment header of the NAL unit at data (its header's first
 * byte first). prev is the segment before it in the picture, NULL for the
 * first. Returns false on a malformed or unsupported header.
 *
 * num_pic_total_curr (NumPicTotalCurr) is the count of the picture's
 * RefPicSetStCurrBefore, StCurrAfter and LtCurr, and st_rps_bits its
 * NumBitsForSTRefPicSetInSlice: the sets themselves are not read. The SPS'
 * cannot be derived from what clients give: FFmpeg puts the derived sets'
 * flags where the Std structure has the inter predicted ones' syntax.
 */
bool hk_hevc_parse_slice(const uint8_t *data, size_t size,
                         const StdVideoH265SequenceParameterSet *sps,
                         const StdVideoH265PictureParameterSet *pps,
                         unsigned num_pic_total_curr, unsigned st_rps_bits,
                         const struct hk_hevc_slice *prev,
                         struct hk_hevc_slice *slice);

/* The reference picture set's entries in the decoder's DPB (PocStCurrBefore,
 * PocStCurrAfter, PocLtCurr) */
struct hk_hevc_ref_set {
   uint8_t before[HK_HEVC_MAX_REFS], after[HK_HEVC_MAX_REFS];
   uint8_t lt[HK_HEVC_MAX_REFS];
   unsigned num_before, num_after, num_lt;
};

/* RefPicList0/1 of a slice (8.3.4). Returns false if a list names a picture
 * the set does not have. */
bool hk_hevc_ref_lists(const struct hk_hevc_slice *slice,
                       const struct hk_hevc_ref_set *set,
                       uint8_t list0[HK_HEVC_MAX_REFS],
                       uint8_t list1[HK_HEVC_MAX_REFS]);

void hk_hevc_fill_sps(const StdVideoH265SequenceParameterSet *sps,
                      struct v4l2_ctrl_hevc_sps *out);

void hk_hevc_fill_pps(const StdVideoH265PictureParameterSet *pps,
                      struct v4l2_ctrl_hevc_pps *out);

/* Lists in the bitstream's up-right diagonal order (as
 * vk_video_derive_h265_scaling_list gives them) to V4L2's raster order */
void hk_hevc_fill_scaling(const StdVideoH265ScalingLists *lists,
                          struct v4l2_ctrl_hevc_scaling_matrix *out);

/* A slice segment of size bytes, its NAL unit header first, no start code.
 * tiles: pps_tiles_enabled_flag; the decoder takes entry points with it alone.
 */
void hk_hevc_fill_slice_params(const struct hk_hevc_slice *slice, size_t size,
                               int32_t poc, bool tiles,
                               const uint8_t list0[HK_HEVC_MAX_REFS],
                               const uint8_t list1[HK_HEVC_MAX_REFS],
                               struct v4l2_ctrl_hevc_slice_params *out);
