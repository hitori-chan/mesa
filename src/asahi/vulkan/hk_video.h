/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * Vulkan Video decode on the AVD, Apple's video decoder, through its
 * stateless V4L2 node. The kernel builds the AVD's instruction stream from
 * the V4L2 controls; Honeykrisp translates the Std structures into them and
 * drives the node request-less (the driver supports requests but does not
 * require them): S_EXT_CTRLS at the current value, QBUF, and DQBUF before the
 * next controls, a decode at a time per session. The video queue runs on the
 * CPU, its waits and signals there.
 *
 * A picture is one buffer as the node's CAPTURE format lays it out: linear
 * NV12 or P010, the decoder's reference copy and the motion vectors after it
 * (avd_fill_decoded_pixfmt; the vectors' size is the codec's). An image with a decode usage takes that layout,
 * from VIDIOC_G_FMT, and memory of its own type that can become a dma-buf,
 * which the session queues as a fixed CAPTURE buffer.
 */

#pragma once

#include "hk_private.h"

#include "util/simple_mtx.h"
#include "vk_video.h"

#include <linux/videodev2.h>

struct hk_cmd_buffer;
struct hk_device;
struct hk_image;
struct hk_physical_device;
struct hk_queue;
struct vk_queue;
struct vk_queue_submit;
struct agx_bo;
struct agx_device;

/* The transport, a seam for a test backend */
struct hk_v4l2_ops {
   int (*open)(const char *path);
   int (*close)(int fd);
   int (*ioctl)(int fd, unsigned long request, void *arg);
   void *(*mmap)(int fd, size_t size, uint64_t offset);
   void (*munmap)(void *map, size_t size);
   /* poll(2) on one fd: the revents, 0 at the timeout, -1 on an error */
   int (*poll)(int fd, short events, int timeout_ms);
   /* A picture's dma-buf; agx_bo_export if NULL */
   int (*export_bo)(struct agx_device *dev, struct agx_bo *bo);
};

#define HK_VIDEO_LAYOUT_CACHE 8

enum hk_video_codec {
   HK_VIDEO_CODEC_H264,
   HK_VIDEO_CODEC_HEVC,
   HK_VIDEO_CODEC_AV1,
   HK_VIDEO_CODEC_VP9,
   HK_VIDEO_CODEC_COUNT,
};

struct hk_video_layout {
   uint32_t width, height; /* the image's extent */
   VkFormat format;
   uint32_t codecs; /* the codecs it must serve, bits of hk_video_codec */

   uint32_t fmt_width, fmt_height; /* the CAPTURE format's */
   uint32_t pitch_B;
   uint64_t chroma_offset_B;
   uint64_t size_B;
};

struct hk_video_limits {
   bool present;
   uint32_t min_width, min_height;
   uint32_t max_width, max_height;
};

/* The decoder, found at physical device creation */
struct hk_video_node {
   bool present;
   char path[32];
   const struct hk_v4l2_ops *ops;

   struct hk_video_limits codecs[HK_VIDEO_CODEC_COUNT];

   /* The queue family and the memory type for decode pictures */
   uint8_t queue_family;
   uint8_t mem_type;

   simple_mtx_t layout_lock;
   struct hk_video_layout layouts[HK_VIDEO_LAYOUT_CACHE];
   unsigned layout_next;
};

void hk_video_probe(struct hk_physical_device *pdev);
void hk_video_finish_pdev(struct hk_physical_device *pdev);

/* The VkVideoCodecOperationFlagsKHR the node decodes */
VkVideoCodecOperationFlagsKHR
hk_video_codec_operations(const struct hk_physical_device *pdev);

/* Whether a codec decodes to the format */
bool hk_video_format_supported(const struct hk_physical_device *pdev,
                               VkFormat format);

/* The layout of a decode picture of this format and extent, for the codecs of
 * the VkVideoProfileListInfoKHR in pnext; false if the node fails */
bool hk_video_get_layout(struct hk_physical_device *pdev, VkFormat format,
                         const void *pnext, uint32_t width, uint32_t height,
                         struct hk_video_layout *layout);

/* VK_SUCCESS if every profile of a VkVideoProfileListInfoKHR in pnext is one
 * the decoder takes */
VkResult hk_video_check_profile_list(const struct hk_physical_device *pdev,
                                     const void *pnext);

/* Whether the profiles of the VkVideoProfileListInfoKHR in pnext decode to
 * the format, and the largest extent all of them take */
bool hk_video_profiles_take(const struct hk_physical_device *pdev,
                            const void *pnext, VkFormat format,
                            VkExtent2D *max_extent);

static inline bool
hk_video_usage(VkImageUsageFlags usage)
{
   return usage & (VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR |
                   VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR);
}

/* A CAPTURE buffer index of a session: a picture's dma-buf */
struct hk_video_capture {
   struct agx_bo *bo;
   int fd;
   /* The timestamp of its last decode, 0 before one */
   uint64_t ts;
   uint64_t last_use;
   /* AV1's OrderHint of that decode */
   uint8_t order_hint;
};

#define HK_VIDEO_OUTPUT_BUFFERS 4
#define HK_VIDEO_MAX_CAPTURE    32
#define HK_VIDEO_MAX_SLOTS      17

struct hk_av1_grain_state;

struct hk_video_session {
   struct vk_video_session vk;
   enum hk_video_codec codec;

   int fd;
   bool streaming;

   /* The configured CAPTURE format, from the destination's layout */
   struct hk_video_layout layout;
   /* The bytes of a picture's memory the decoder has */
   uint64_t picture_B;
   uint32_t output_size_B;

   struct {
      void *map;
      size_t size;
   } output[HK_VIDEO_OUTPUT_BUFFERS];
   unsigned output_count;

   struct hk_video_capture capture[HK_VIDEO_MAX_CAPTURE];
   unsigned capture_count;

   /* The picture of each DPB slot, kept bound whether or not a command names
    * the slot. Only compared, never followed. */
   struct agx_bo *slots[HK_VIDEO_MAX_SLOTS];

   uint64_t next_ts;
   uint64_t use_clock;

   /* AV1 film grain's buffers */
   struct hk_av1_grain_state *grain;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_video_session, vk.base, VkVideoSessionKHR,
                               VK_OBJECT_TYPE_VIDEO_SESSION_KHR)

VkResult hk_video_queue_submit(struct vk_queue *queue,
                               struct vk_queue_submit *submit);

bool hk_cmd_buffer_is_video(struct hk_cmd_buffer *cmd);
void hk_video_cmd_reset_query_pool(struct hk_cmd_buffer *cmd,
                                   VkQueryPool pool, uint32_t first,
                                   uint32_t count);
void hk_video_cmd_query(struct hk_cmd_buffer *cmd, VkQueryPool pool,
                        uint32_t query, bool begin);
struct hk_event;
void hk_video_cmd_event(struct hk_cmd_buffer *cmd, struct hk_event *event,
                        VkResult value);
void hk_video_cmd_free(struct hk_cmd_buffer *cmd);

/* Before the CPU reads a picture the AVD wrote */
void hk_video_invalidate(struct hk_image *image);
