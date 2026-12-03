/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * VP9 for the AVD's stateless V4L2 decoder: the uncompressed header's values
 * come from Vulkan's Std structures, the compressed header's (the probability
 * updates, the transform and reference modes) from the bitstream. The kernel
 * keeps the probability contexts. Profiles 0 and 2, 8 and 10 bits.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <linux/videodev2.h>

#include "vk_video/vulkan_video_codec_vp9std.h"
#include "vk_video/vulkan_video_codec_vp9std_decode.h"

/* The sizes of the headers, the references and the reference mode are left to
 * the caller and to hk_vp9_parse_compressed_header() */
bool hk_vp9_fill_frame(const StdVideoDecodeVP9PictureInfo *pic, uint32_t width,
                       uint32_t height, struct v4l2_ctrl_vp9_frame *out);

/* Reads the compressed header (6.3); fills in frame->reference_mode */
bool hk_vp9_parse_compressed_header(const uint8_t *data, size_t size,
                                    struct v4l2_ctrl_vp9_frame *frame,
                                    struct v4l2_ctrl_vp9_compressed_hdr *out);

/* Whether the tiles are inside the frame's data, which starts after the
 * headers */
bool hk_vp9_check_tiles(const uint8_t *data, size_t size, unsigned cols_log2,
                        unsigned rows_log2);
