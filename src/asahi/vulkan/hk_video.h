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
 * NV12, the decoder's reference copy and the motion vectors after it
 * (avd_fill_decoded_pixfmt). An image with a decode usage takes that layout,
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

struct hk_video_layout {
   uint32_t width, height; /* the image's extent */

   uint32_t fmt_width, fmt_height; /* the CAPTURE format's */
   uint32_t pitch_B;
   uint64_t chroma_offset_B;
   uint64_t size_B;
};

/* The decoder, found at physical device creation */
struct hk_video_node {
   bool present;
   char path[32];
   const struct hk_v4l2_ops *ops;

   uint32_t min_width, min_height;
   uint32_t max_width, max_height;
   uint32_t step_width, step_height;

   /* The queue family and the memory type for decode pictures */
   uint8_t queue_family;
   uint8_t mem_type;

   simple_mtx_t layout_lock;
   struct hk_video_layout layouts[HK_VIDEO_LAYOUT_CACHE];
   unsigned layout_next;
};

void hk_video_probe(struct hk_physical_device *pdev);
void hk_video_finish_pdev(struct hk_physical_device *pdev);

/* The layout of a decode picture of this extent; false if the node fails */
bool hk_video_get_layout(struct hk_physical_device *pdev, uint32_t width,
                         uint32_t height, struct hk_video_layout *layout);

/* VK_SUCCESS if every profile of a VkVideoProfileListInfoKHR in pnext is one
 * the decoder takes */
VkResult hk_video_check_profile_list(const void *pnext);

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
};

#define HK_VIDEO_OUTPUT_BUFFERS 4
#define HK_VIDEO_MAX_CAPTURE    32

struct hk_video_session {
   struct vk_video_session vk;

   int fd;
   bool streaming;

   /* The configured CAPTURE format, from the destination's layout */
   struct hk_video_layout layout;
   uint32_t output_size_B;

   struct {
      void *map;
      size_t size;
   } output[HK_VIDEO_OUTPUT_BUFFERS];
   unsigned output_count;

   struct hk_video_capture capture[HK_VIDEO_MAX_CAPTURE];
   unsigned capture_count;

   uint64_t next_ts;
   uint64_t use_clock;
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
