/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * AV1 for the AVD's stateless V4L2 decoder: Vulkan's Std structures carry the
 * whole parsed frame header, so this only translates. The decoder takes a
 * frame in one job, its tiles with their offsets. Main profile, 8 and 10 bits,
 * 4:2:0. The AVD has no film grain synthesis (AppleAVD hands the parameters up
 * to VideoToolbox): hk_video_av1_grain.c adds it on the CPU.
 *
 * The V4L2 reference slots are the seven reference names here, not the
 * bitstream's eight buffers, which Vulkan does not name: the kernel keeps a
 * picture's CDFs and order hints with its buffer and finds them by timestamp.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include <linux/videodev2.h>

#include "hk_video_av1_grain.h"

#include "vk_video/vulkan_video_codec_av1std.h"
#include "vk_video/vulkan_video_codec_av1std_decode.h"

#define HK_AV1_MAX_TILES V4L2_AV1_MAX_TILE_COUNT

void hk_av1_fill_sequence(const StdVideoAV1SequenceHeader *seq,
                          struct v4l2_ctrl_av1_sequence *out);

/* upscaled_width, height: the picture's coded extent. Returns false on a frame
 * the decoder cannot take. */
bool hk_av1_fill_frame(const StdVideoAV1SequenceHeader *seq,
                       const StdVideoDecodeAV1PictureInfo *pic,
                       uint32_t upscaled_width, uint32_t height,
                       struct v4l2_ctrl_av1_frame *out);

/* Whether a warp's shear is in range (warpValid, AV1 7.11.3.6) */
bool hk_av1_warp_valid(const int32_t params[6]);

/* Returns false when the picture has no grain, or one that cannot be added */
bool hk_av1_fill_grain(const StdVideoAV1SequenceHeader *seq,
                       const StdVideoDecodeAV1PictureInfo *pic,
                       struct hk_av1_grain_params *out);
