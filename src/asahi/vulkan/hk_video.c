/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "hk_video.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_event.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "hk_video_av1.h"
#include "hk_video_h264.h"
#include "hk_video_hevc.h"
#include "hk_video_vp9.h"

#include "asahi/lib/agx_bo.h"
#include "util/cache_ops.h"
#include "util/list.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_util.h"

/* The kernel's watchdog fails a job after 2 s (avd-drv.c); a DQBUF waits
 * longer than that before the session is reset */
#define HK_VIDEO_TIMEOUT_MS 4000

/* --- transport ---------------------------------------------------------- */

static int
hk_v4l2_open(const char *path)
{
   return open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
}

static int
hk_v4l2_close(int fd)
{
   return close(fd);
}

static int
hk_v4l2_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;

   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN) &&
            request != VIDIOC_DQBUF);

   return ret;
}

static void *
hk_v4l2_mmap(int fd, size_t size, uint64_t offset)
{
   void *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
   return map == MAP_FAILED ? NULL : map;
}

static void
hk_v4l2_munmap(void *map, size_t size)
{
   munmap(map, size);
}

static int
hk_v4l2_poll(int fd, short events, int timeout_ms)
{
   struct pollfd p = {.fd = fd, .events = events};
   int ret;

   do {
      ret = poll(&p, 1, timeout_ms);
   } while (ret == -1 && errno == EINTR);

   return ret <= 0 ? ret : p.revents;
}

static const struct hk_v4l2_ops hk_v4l2_real = {
   .open = hk_v4l2_open,
   .close = hk_v4l2_close,
   .ioctl = hk_v4l2_ioctl,
   .mmap = hk_v4l2_mmap,
   .munmap = hk_v4l2_munmap,
   .poll = hk_v4l2_poll,
};

/* --- the node ----------------------------------------------------------- */

static bool
hk_video_sysfs_name(unsigned n, char *name, size_t size)
{
   char path[64];
   snprintf(path, sizeof(path), "/sys/class/video4linux/video%u/name", n);

   FILE *f = fopen(path, "re");
   if (!f)
      return false;

   bool ok = fgets(name, size, f) != NULL;
   fclose(f);
   return ok;
}

static const uint32_t hk_video_fourcc[HK_VIDEO_CODEC_COUNT] = {
   [HK_VIDEO_CODEC_H264] = V4L2_PIX_FMT_H264_SLICE,
   [HK_VIDEO_CODEC_HEVC] = V4L2_PIX_FMT_HEVC_SLICE,
   [HK_VIDEO_CODEC_AV1] = V4L2_PIX_FMT_AV1_FRAME,
   [HK_VIDEO_CODEC_VP9] = V4L2_PIX_FMT_VP9_FRAME,
};

static bool
hk_video_try_node(struct hk_video_node *v, const struct hk_v4l2_ops *ops,
                  const char *path)
{
   int fd = ops->open(path);
   if (fd < 0)
      return false;

   struct v4l2_capability cap = {0};
   bool ok = ops->ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0 &&
             !strcmp((const char *)cap.driver, "avd");

   uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps
                                                             : cap.capabilities;
   ok = ok && (caps & V4L2_CAP_VIDEO_M2M_MPLANE) && (caps & V4L2_CAP_STREAMING);

   bool any = false;
   for (unsigned i = 0; ok; i++) {
      struct v4l2_fmtdesc desc = {
         .index = i,
         .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      };
      if (ops->ioctl(fd, VIDIOC_ENUM_FMT, &desc))
         break;

      for (unsigned c = 0; c < HK_VIDEO_CODEC_COUNT; c++) {
         struct v4l2_frmsizeenum size = {
            .index = 0,
            .pixel_format = hk_video_fourcc[c],
         };

         if (desc.pixelformat != hk_video_fourcc[c] ||
             ops->ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &size) ||
             size.type == V4L2_FRMSIZE_TYPE_DISCRETE)
            continue;

         v->codecs[c] = (struct hk_video_limits){
            .present = true,
            .min_width = size.stepwise.min_width,
            .min_height = size.stepwise.min_height,
            .max_width = size.stepwise.max_width,
            .max_height = size.stepwise.max_height,
         };
         any = true;
      }
   }

   if (any)
      snprintf(v->path, sizeof(v->path), "%s", path);

   ops->close(fd);
   return any;
}

void
hk_video_probe(struct hk_physical_device *pdev)
{
   struct hk_video_node *v = &pdev->video;
   const struct hk_v4l2_ops *ops = &hk_v4l2_real;

   memset(v, 0, sizeof(*v));
   simple_mtx_init(&v->layout_lock, mtx_plain);

   if (debug_get_bool_option("HK_NO_VIDEO", false))
      return;

   for (unsigned n = 0; n < 16 && !v->present; n++) {
      char path[32], name[64];
      snprintf(path, sizeof(path), "/dev/video%u", n);

      /* sysfs names the node without opening it, which powers up a camera;
       * a sandbox without sysfs opens each node and asks it */
      if (hk_video_sysfs_name(n, name, sizeof(name))) {
         if (strncmp(name, "avd", 3) || (name[3] != '\n' && name[3] != 0))
            continue;
      } else if (access(path, F_OK)) {
         continue;
      }

      v->present = hk_video_try_node(v, ops, path);
   }

   v->ops = ops;
}

void
hk_video_finish_pdev(struct hk_physical_device *pdev)
{
   simple_mtx_destroy(&pdev->video.layout_lock);
}

/* A control at its current value */
static int
hk_video_set_ctrl(const struct hk_v4l2_ops *ops, int fd, uint32_t id, void *ptr,
                  uint32_t size)
{
   struct v4l2_ext_control ctrl = {.id = id, .size = size, .ptr = ptr};
   struct v4l2_ext_controls ctrls = {
      .which = V4L2_CTRL_WHICH_CUR_VAL,
      .count = 1,
      .controls = &ctrl,
   };

   return ops->ioctl(fd, VIDIOC_S_EXT_CTRLS, &ctrls);
}

/* A codec's header picks the CAPTURE format (avd_s_ctrl). S_FMT forgets the
 * format but not the header, and a control set to the value it has is not
 * passed on: a header of another depth goes before it, or an 8-bit stream's
 * next one, with pictures queued, would be a format change (EBUSY). */
static int
hk_video_set_h264_sps(const struct hk_v4l2_ops *ops, int fd,
                      const struct v4l2_ctrl_h264_sps *sps)
{
   struct v4l2_ctrl_h264_sps tmp = *sps;

   tmp.profile_idc = 110;
   tmp.bit_depth_luma_minus8 = sps->bit_depth_luma_minus8 ? 0 : 2;
   tmp.bit_depth_chroma_minus8 = tmp.bit_depth_luma_minus8;

   int ret = hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_H264_SPS, &tmp,
                               sizeof(tmp));
   if (ret)
      return ret;

   tmp = *sps;
   return hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_H264_SPS, &tmp,
                            sizeof(tmp));
}

static int
hk_video_set_hevc_sps(const struct hk_v4l2_ops *ops, int fd,
                      const struct v4l2_ctrl_hevc_sps *sps)
{
   struct v4l2_ctrl_hevc_sps tmp = *sps;

   tmp.bit_depth_luma_minus8 = sps->bit_depth_luma_minus8 ? 0 : 2;
   tmp.bit_depth_chroma_minus8 = tmp.bit_depth_luma_minus8;

   int ret = hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_HEVC_SPS, &tmp,
                               sizeof(tmp));
   if (ret)
      return ret;

   tmp = *sps;
   return hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_HEVC_SPS, &tmp,
                            sizeof(tmp));
}

static int
hk_video_set_av1_sequence(const struct hk_v4l2_ops *ops, int fd,
                          const struct v4l2_ctrl_av1_sequence *seq)
{
   struct v4l2_ctrl_av1_sequence tmp = *seq;

   tmp.bit_depth = seq->bit_depth == 8 ? 10 : 8;

   int ret = hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_AV1_SEQUENCE, &tmp,
                               sizeof(tmp));
   if (ret)
      return ret;

   tmp = *seq;
   return hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_AV1_SEQUENCE, &tmp,
                            sizeof(tmp));
}

/* The frame alone picks the CAPTURE format: the compressed header's values are
 * of no use to it */
static int
hk_video_set_vp9_frame(const struct hk_v4l2_ops *ops, int fd,
                       const struct v4l2_ctrl_vp9_frame *frame)
{
   struct v4l2_ctrl_vp9_frame tmp = *frame;

   tmp.profile = frame->bit_depth == 8 ? 2 : 0;
   tmp.bit_depth = frame->bit_depth == 8 ? 10 : 8;

   int ret = hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_VP9_FRAME, &tmp,
                               sizeof(tmp));
   if (ret)
      return ret;

   tmp = *frame;
   return hk_video_set_ctrl(ops, fd, V4L2_CID_STATELESS_VP9_FRAME, &tmp,
                            sizeof(tmp));
}

static uint32_t
hk_video_capture_fourcc(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
      return V4L2_PIX_FMT_NV12;
   case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
      return V4L2_PIX_FMT_P010;
   default:
      return 0;
   }
}

/* The codecs that decode to the format */
static uint32_t
hk_video_format_codecs(const struct hk_video_node *v, VkFormat format)
{
   uint32_t codecs = 0;

   if (!v->present || !hk_video_capture_fourcc(format))
      return 0;

   for (unsigned c = 0; c < HK_VIDEO_CODEC_COUNT; c++) {
      if (v->codecs[c].present)
         codecs |= BITFIELD_BIT(c);
   }

   return codecs;
}

bool
hk_video_format_supported(const struct hk_physical_device *pdev,
                          VkFormat format)
{
   return hk_video_format_codecs(&pdev->video, format) != 0;
}

static bool
hk_video_node_layout(const struct hk_video_node *v, enum hk_video_codec codec,
                     VkFormat format, uint32_t width, uint32_t height,
                     struct hk_video_layout *l)
{
   const struct hk_v4l2_ops *ops = v->ops;
   int fd = ops->open(v->path);
   if (fd < 0)
      return false;

   struct v4l2_format out = {
      .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      .fmt.pix_mp = {
         .width = width,
         .height = height,
         .pixelformat = hk_video_fourcc[codec],
         .num_planes = 1,
      },
   };
   struct v4l2_format cap = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};

   bool ok = ops->ioctl(fd, VIDIOC_S_FMT, &out) == 0;

   /* 8-bit is the node's default */
   if (ok && format != VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) {
      if (codec == HK_VIDEO_CODEC_HEVC) {
         struct v4l2_ctrl_hevc_sps sps = {
            .pic_width_in_luma_samples = width,
            .pic_height_in_luma_samples = height,
            .bit_depth_luma_minus8 = 2,
            .bit_depth_chroma_minus8 = 2,
            .chroma_format_idc = 1,
         };

         ok = hk_video_set_hevc_sps(ops, fd, &sps) == 0;
      } else if (codec == HK_VIDEO_CODEC_H264) {
         struct v4l2_ctrl_h264_sps sps = {
            .profile_idc = STD_VIDEO_H264_PROFILE_IDC_HIGH_10,
            .chroma_format_idc = 1,
            .bit_depth_luma_minus8 = 2,
            .bit_depth_chroma_minus8 = 2,
            .max_num_ref_frames = 1,
            .pic_width_in_mbs_minus1 = DIV_ROUND_UP(width, 16) - 1,
            .pic_height_in_map_units_minus1 = DIV_ROUND_UP(height, 16) - 1,
            .flags = V4L2_H264_SPS_FLAG_FRAME_MBS_ONLY,
         };

         ok = hk_video_set_h264_sps(ops, fd, &sps) == 0;
      } else if (codec == HK_VIDEO_CODEC_VP9) {
         struct v4l2_ctrl_vp9_frame frame = {
            .flags = V4L2_VP9_FRAME_FLAG_KEY_FRAME |
                     V4L2_VP9_FRAME_FLAG_X_SUBSAMPLING |
                     V4L2_VP9_FRAME_FLAG_Y_SUBSAMPLING,
            .profile = 2,
            .bit_depth = 10,
            .frame_width_minus_1 = width - 1,
            .frame_height_minus_1 = height - 1,
         };

         ok = hk_video_set_vp9_frame(ops, fd, &frame) == 0;
      } else {
         struct v4l2_ctrl_av1_sequence seq = {
            .flags = V4L2_AV1_SEQUENCE_FLAG_SUBSAMPLING_X |
                     V4L2_AV1_SEQUENCE_FLAG_SUBSAMPLING_Y,
            .bit_depth = 10,
            .max_frame_width_minus_1 = width - 1,
            .max_frame_height_minus_1 = height - 1,
         };

         assert(codec == HK_VIDEO_CODEC_AV1);
         ok = hk_video_set_av1_sequence(ops, fd, &seq) == 0;
      }
   }

   ok = ok && ops->ioctl(fd, VIDIOC_G_FMT, &cap) == 0 &&
        cap.fmt.pix_mp.pixelformat == hk_video_capture_fourcc(format) &&
        cap.fmt.pix_mp.num_planes == 1;

   if (ok) {
      *l = (struct hk_video_layout){
         .width = width,
         .height = height,
         .format = format,
         .fmt_width = cap.fmt.pix_mp.width,
         .fmt_height = cap.fmt.pix_mp.height,
         .pitch_B = cap.fmt.pix_mp.plane_fmt[0].bytesperline,
         .chroma_offset_B = (uint64_t)cap.fmt.pix_mp.plane_fmt[0].bytesperline *
                            cap.fmt.pix_mp.height,
         .size_B = cap.fmt.pix_mp.plane_fmt[0].sizeimage,
      };
   }

   ops->close(fd);
   return ok;
}

/* The codec of a profile, COUNT if none of ours */
static enum hk_video_codec
hk_video_profile_codec(const VkVideoProfileInfoKHR *profile)
{
   switch (profile->videoCodecOperation) {
   case VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR:
      return HK_VIDEO_CODEC_H264;
   case VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR:
      return HK_VIDEO_CODEC_HEVC;
   case VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR:
      return HK_VIDEO_CODEC_AV1;
   case VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR:
      return HK_VIDEO_CODEC_VP9;
   default:
      return HK_VIDEO_CODEC_COUNT;
   }
}

/* The codecs of a profile list, or with none all that decode to the format */
static uint32_t
hk_video_image_codecs(const struct hk_video_node *v, const void *pnext,
                      VkFormat format)
{
   const VkVideoProfileListInfoKHR *list =
      vk_find_struct_const(pnext, VIDEO_PROFILE_LIST_INFO_KHR);

   if (!list || !list->profileCount)
      return hk_video_format_codecs(v, format);

   uint32_t codecs = 0;
   for (unsigned i = 0; i < list->profileCount; i++) {
      enum hk_video_codec c = hk_video_profile_codec(&list->pProfiles[i]);
      if (c < HK_VIDEO_CODEC_COUNT)
         codecs |= BITFIELD_BIT(c);
   }

   return codecs & hk_video_format_codecs(v, format);
}

/* The rows and the chroma are the format's, the end (the motion vectors) is
 * the codec's: the largest of the codecs' serves them all, as the kernel finds
 * the vectors from the buffer's end (avd_plane_end) */
static bool
hk_video_codecs_layout(const struct hk_video_node *v, uint32_t codecs,
                       VkFormat format, uint32_t width, uint32_t height,
                       struct hk_video_layout *layout)
{
   bool found = false;

   u_foreach_bit(c, codecs) {
      struct hk_video_layout l;

      if (!hk_video_node_layout(v, c, format, width, height, &l))
         return false;

      if (!found) {
         *layout = l;
      } else if (l.pitch_B != layout->pitch_B ||
                 l.fmt_height != layout->fmt_height ||
                 l.chroma_offset_B != layout->chroma_offset_B) {
         return false;
      } else {
         layout->size_B = MAX2(layout->size_B, l.size_B);
      }
      found = true;
   }

   layout->codecs = codecs;
   return found;
}

bool
hk_video_get_layout(struct hk_physical_device *pdev, VkFormat format,
                    const void *pnext, uint32_t width, uint32_t height,
                    struct hk_video_layout *layout)
{
   struct hk_video_node *v = &pdev->video;
   bool found = false;

   if (!v->present)
      return false;

   const uint32_t codecs = hk_video_image_codecs(v, pnext, format);

   simple_mtx_lock(&v->layout_lock);
   for (unsigned i = 0; i < HK_VIDEO_LAYOUT_CACHE && !found; i++) {
      const struct hk_video_layout *l = &v->layouts[i];

      if (l->size_B && l->width == width && l->height == height &&
          l->format == format && l->codecs == codecs) {
         *layout = *l;
         found = true;
      }
   }

   if (!found &&
       hk_video_codecs_layout(v, codecs, format, width, height, layout)) {
      v->layouts[v->layout_next] = *layout;
      v->layout_next = (v->layout_next + 1) % HK_VIDEO_LAYOUT_CACHE;
      found = true;
   }
   simple_mtx_unlock(&v->layout_lock);

   if (!found)
      mesa_loge("hk: video: no CAPTURE format for %ux%u (format %u, codecs "
                "0x%x) on %s", width, height, format, codecs, v->path);

   return found;
}

/* --- capabilities ------------------------------------------------------- */

static VkResult
hk_video_check_h264_profile(const VkVideoProfileInfoKHR *profile)
{
   const VkVideoDecodeH264ProfileInfoKHR *h264 =
      vk_find_struct_const(profile->pNext, VIDEO_DECODE_H264_PROFILE_INFO_KHR);
   if (!h264)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   switch (h264->stdProfileIdc) {
   case STD_VIDEO_H264_PROFILE_IDC_BASELINE:
   case STD_VIDEO_H264_PROFILE_IDC_MAIN:
   case STD_VIDEO_H264_PROFILE_IDC_HIGH:
   case STD_VIDEO_H264_PROFILE_IDC_HIGH_10:
      break;
   default:
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   }

   /* An interleaved-lines profile is taken, as RADV does and the CTS asks by
    * default: its progressive streams decode. An interlaced one fails at its
    * first decode, where avd_h264_validate_sps refuses !frame_mbs_only.
    * Separate field planes would need a layer per field.
    */
   if (h264->pictureLayout ==
       VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_INTERLACED_SEPARATE_PLANES_BIT_KHR)
      return VK_ERROR_VIDEO_PICTURE_LAYOUT_NOT_SUPPORTED_KHR;

   /* High 10 takes 8-bit streams too */
   if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR &&
       (h264->stdProfileIdc != STD_VIDEO_H264_PROFILE_IDC_HIGH_10 ||
        profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR))
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   return VK_SUCCESS;
}

static VkResult
hk_video_check_hevc_profile(const VkVideoProfileInfoKHR *profile)
{
   const VkVideoDecodeH265ProfileInfoKHR *h265 =
      vk_find_struct_const(profile->pNext, VIDEO_DECODE_H265_PROFILE_INFO_KHR);
   if (!h265)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   switch (h265->stdProfileIdc) {
   case STD_VIDEO_H265_PROFILE_IDC_MAIN:
   case STD_VIDEO_H265_PROFILE_IDC_MAIN_STILL_PICTURE:
      if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      break;
   case STD_VIDEO_H265_PROFILE_IDC_MAIN_10:
      if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR &&
          profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      break;
   default:
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   }

   return VK_SUCCESS;
}

static VkResult
hk_video_check_av1_profile(const VkVideoProfileInfoKHR *profile)
{
   const VkVideoDecodeAV1ProfileInfoKHR *av1 =
      vk_find_struct_const(profile->pNext, VIDEO_DECODE_AV1_PROFILE_INFO_KHR);

   if (!av1 || av1->stdProfile != STD_VIDEO_AV1_PROFILE_MAIN)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR &&
       profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   return VK_SUCCESS;
}

static VkResult
hk_video_check_vp9_profile(const VkVideoProfileInfoKHR *profile)
{
   const VkVideoDecodeVP9ProfileInfoKHR *vp9 =
      vk_find_struct_const(profile->pNext, VIDEO_DECODE_VP9_PROFILE_INFO_KHR);

   if (!vp9)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   switch (vp9->stdProfile) {
   case STD_VIDEO_VP9_PROFILE_0:
      if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;
   case STD_VIDEO_VP9_PROFILE_2:
      if (profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR)
         return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;
      return VK_SUCCESS;
   default:
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;
   }
}

static VkResult
hk_video_check_profile(const struct hk_physical_device *pdev,
                       const VkVideoProfileInfoKHR *profile)
{
   enum hk_video_codec codec = hk_video_profile_codec(profile);

   if (codec == HK_VIDEO_CODEC_COUNT || !pdev->video.codecs[codec].present)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   VkResult result = codec == HK_VIDEO_CODEC_H264
                        ? hk_video_check_h264_profile(profile)
                     : codec == HK_VIDEO_CODEC_HEVC
                        ? hk_video_check_hevc_profile(profile)
                     : codec == HK_VIDEO_CODEC_AV1
                        ? hk_video_check_av1_profile(profile)
                        : hk_video_check_vp9_profile(profile);
   if (result != VK_SUCCESS)
      return result;

   if (profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR ||
       profile->chromaBitDepth != profile->lumaBitDepth)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   return VK_SUCCESS;
}

static VkFormat
hk_video_profile_format(const VkVideoProfileInfoKHR *profile)
{
   return profile->lumaBitDepth == VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR
             ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
             : VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
}

VkVideoCodecOperationFlagsKHR
hk_video_codec_operations(const struct hk_physical_device *pdev)
{
   const struct hk_video_limits *c = pdev->video.codecs;

   return (c[HK_VIDEO_CODEC_H264].present
              ? VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
              : 0) |
          (c[HK_VIDEO_CODEC_HEVC].present
              ? VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR
              : 0) |
          (c[HK_VIDEO_CODEC_AV1].present
              ? VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR
              : 0) |
          (c[HK_VIDEO_CODEC_VP9].present
              ? VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR
              : 0);
}

VkResult
hk_video_check_profile_list(const struct hk_physical_device *pdev,
                            const void *pnext)
{
   const VkVideoProfileListInfoKHR *list =
      vk_find_struct_const(pnext, VIDEO_PROFILE_LIST_INFO_KHR);

   for (unsigned i = 0; list && i < list->profileCount; i++) {
      VkResult result = hk_video_check_profile(pdev, &list->pProfiles[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

bool
hk_video_profiles_take(const struct hk_physical_device *pdev,
                       const void *pnext, VkFormat format,
                       VkExtent2D *max_extent)
{
   const struct hk_video_node *v = &pdev->video;
   const VkVideoProfileListInfoKHR *list =
      vk_find_struct_const(pnext, VIDEO_PROFILE_LIST_INFO_KHR);

   for (unsigned i = 0; list && i < list->profileCount; i++) {
      if (hk_video_profile_format(&list->pProfiles[i]) != format)
         return false;
   }

   const uint32_t codecs = hk_video_image_codecs(v, pnext, format);

   *max_extent = (VkExtent2D){UINT32_MAX, UINT32_MAX};
   u_foreach_bit(c, codecs) {
      max_extent->width = MIN2(max_extent->width, v->codecs[c].max_width);
      max_extent->height = MIN2(max_extent->height, v->codecs[c].max_height);
   }

   return codecs != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceVideoCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                         const VkVideoProfileInfoKHR *pVideoProfile,
                                         VkVideoCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   const struct hk_video_node *v = &pdev->video;

   VkResult result = hk_video_check_profile(pdev, pVideoProfile);
   if (result != VK_SUCCESS)
      return result;

   const enum hk_video_codec codec = hk_video_profile_codec(pVideoProfile);
   static const VkExtensionProperties std[HK_VIDEO_CODEC_COUNT] = {
      [HK_VIDEO_CODEC_H264] = {VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME,
                               VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION},
      [HK_VIDEO_CODEC_HEVC] = {VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_EXTENSION_NAME,
                               VK_STD_VULKAN_VIDEO_CODEC_H265_DECODE_SPEC_VERSION},
      [HK_VIDEO_CODEC_AV1] = {VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_EXTENSION_NAME,
                              VK_STD_VULKAN_VIDEO_CODEC_AV1_DECODE_SPEC_VERSION},
      [HK_VIDEO_CODEC_VP9] = {VK_STD_VULKAN_VIDEO_CODEC_VP9_DECODE_EXTENSION_NAME,
                              VK_STD_VULKAN_VIDEO_CODEC_VP9_DECODE_SPEC_VERSION},
   };
   const struct hk_video_limits *lim = &v->codecs[codec];

   pCapabilities->flags = VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR;

   /* The bitstream is copied by the CPU into the node's OUTPUT buffers */
   pCapabilities->minBitstreamBufferOffsetAlignment = 1;
   pCapabilities->minBitstreamBufferSizeAlignment = 1;
   pCapabilities->pictureAccessGranularity = (VkExtent2D){16, 16};
   pCapabilities->minCodedExtent = (VkExtent2D){lim->min_width, lim->min_height};
   pCapabilities->maxCodedExtent = (VkExtent2D){lim->max_width, lim->max_height};
   pCapabilities->maxDpbSlots = 17;
   pCapabilities->maxActiveReferencePictures = 16;
   pCapabilities->stdHeaderVersion = std[codec];

   vk_foreach_struct(sType, ext, pCapabilities->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR: {
         VkVideoDecodeCapabilitiesKHR *dec = ext;
         /* The picture the AVD writes is the reference it reads */
         dec->flags = VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR: {
         VkVideoDecodeH264CapabilitiesKHR *h264 = ext;
         /* 4K60, the node's largest size, not measured. Its level control
          * says 5.1 and is not read; FFmpeg takes a stream of a higher level
          * than this one to the CPU. */
         h264->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_2;
         h264->fieldOffsetGranularity = (VkOffset2D){0, 0};
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_CAPABILITIES_KHR: {
         VkVideoDecodeH265CapabilitiesKHR *h265 = ext;
         /* 8K60, not measured; the level control as H.264's */
         h265->maxLevelIdc = STD_VIDEO_H265_LEVEL_IDC_6_1;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_CAPABILITIES_KHR: {
         VkVideoDecodeAV1CapabilitiesKHR *av1 = ext;
         /* The node has no level for AV1: 8K60, not measured */
         av1->maxLevel = STD_VIDEO_AV1_LEVEL_6_1;
         break;
      }
      case VK_STRUCTURE_TYPE_VIDEO_DECODE_VP9_CAPABILITIES_KHR: {
         VkVideoDecodeVP9CapabilitiesKHR *vp9 = ext;
         /* Nor for VP9: 4K60, the node's largest size, not measured */
         vp9->maxLevel = STD_VIDEO_VP9_LEVEL_5_1;
         break;
      }
      default:
         break;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceVideoFormatPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceVideoFormatInfoKHR *pVideoFormatInfo,
   uint32_t *pVideoFormatPropertyCount,
   VkVideoFormatPropertiesKHR *pVideoFormatProperties)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkVideoFormatPropertiesKHR, out,
                          pVideoFormatProperties, pVideoFormatPropertyCount);

   const VkImageUsageFlags decode = VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR |
                                    VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR;
   const VkImageUsageFlags video =
      decode | VK_IMAGE_USAGE_VIDEO_DECODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR |
      VK_IMAGE_USAGE_VIDEO_ENCODE_DST_BIT_KHR |
      VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
   const VkImageUsageFlags usage = pVideoFormatInfo->imageUsage;

   if (!(usage & decode) || (usage & video & ~decode))
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   const VkVideoProfileListInfoKHR *list =
      vk_find_struct_const(pVideoFormatInfo->pNext, VIDEO_PROFILE_LIST_INFO_KHR);
   if (!list || !list->profileCount)
      return VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR;

   VkResult result = hk_video_check_profile_list(pdev, pVideoFormatInfo->pNext);
   if (result != VK_SUCCESS)
      return result;

   /* Profiles of two bit depths share no format */
   const VkFormat format = hk_video_profile_format(&list->pProfiles[0]);
   VkExtent2D extent;
   if (!hk_video_profiles_take(pdev, pVideoFormatInfo->pNext, format, &extent))
      return vk_outarray_status(&out);

   vk_outarray_append_typed(VkVideoFormatPropertiesKHR, &out, p) {
      p->format = format;
      p->componentMapping = (VkComponentMapping){
         VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY,
      };
      p->imageCreateFlags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                            VK_IMAGE_CREATE_ALIAS_BIT;
      p->imageType = VK_IMAGE_TYPE_2D;
      p->imageTiling = VK_IMAGE_TILING_OPTIMAL;
      /* COINCIDE only: a picture is both output and reference */
      p->imageUsageFlags = decode | VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                           VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
   }

   return vk_outarray_status(&out);
}

/* --- sessions ----------------------------------------------------------- */

static void
hk_video_release_captures(struct hk_device *dev, struct hk_video_session *s)
{
   for (unsigned i = 0; i < ARRAY_SIZE(s->capture); i++) {
      struct hk_video_capture *c = &s->capture[i];

      if (c->fd >= 0)
         close(c->fd);
      if (c->bo)
         agx_bo_unreference(&dev->dev, c->bo);

      *c = (struct hk_video_capture){.fd = -1};
   }
}

static void
hk_video_unconfigure(struct hk_device *dev, struct hk_video_session *s)
{
   const struct hk_v4l2_ops *ops = hk_device_physical(dev)->video.ops;

   if (s->fd < 0)
      return;

   if (s->streaming) {
      int type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
      ops->ioctl(s->fd, VIDIOC_STREAMOFF, &type);
      type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      ops->ioctl(s->fd, VIDIOC_STREAMOFF, &type);
      s->streaming = false;
   }

   hk_video_release_captures(dev, s);
   struct v4l2_requestbuffers req = {
      .count = 0,
      .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
      .memory = V4L2_MEMORY_DMABUF,
   };
   ops->ioctl(s->fd, VIDIOC_REQBUFS, &req);
   s->capture_count = 0;

   for (unsigned i = 0; i < s->output_count; i++)
      ops->munmap(s->output[i].map, s->output[i].size);
   s->output_count = 0;

   req = (struct v4l2_requestbuffers){
      .count = 0,
      .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      .memory = V4L2_MEMORY_MMAP,
   };
   ops->ioctl(s->fd, VIDIOC_REQBUFS, &req);

   memset(&s->layout, 0, sizeof(s->layout));
   memset(s->slots, 0, sizeof(s->slots));
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateVideoSessionKHR(VkDevice _device,
                         const VkVideoSessionCreateInfoKHR *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkVideoSessionKHR *pVideoSession)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   VkResult result = hk_video_check_profile(pdev, pCreateInfo->pVideoProfile);
   if (result != VK_SUCCESS)
      return result;

   struct hk_video_session *s =
      vk_zalloc2(&dev->vk.alloc, pAllocator, sizeof(*s), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!s)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_video_session_init(&dev->vk, &s->vk, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_free2(&dev->vk.alloc, pAllocator, s);
      return result;
   }

   s->codec = hk_video_profile_codec(pCreateInfo->pVideoProfile);

   for (unsigned i = 0; i < ARRAY_SIZE(s->capture); i++)
      s->capture[i].fd = -1;

   /* Each session is a V4L2 context of its own: its decoder state and its
    * buffers */
   s->fd = pdev->video.ops->open(pdev->video.path);
   if (s->fd < 0) {
      vk_video_session_finish(&s->vk);
      vk_free2(&dev->vk.alloc, pAllocator, s);
      return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                       "video: %s: %m", pdev->video.path);
   }

   *pVideoSession = hk_video_session_to_handle(s);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyVideoSessionKHR(VkDevice _device, VkVideoSessionKHR videoSession,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(hk_video_session, s, videoSession);

   if (!s)
      return;

   hk_video_unconfigure(dev, s);
   hk_device_physical(dev)->video.ops->close(s->fd);
   hk_av1_grain_state_free(s->grain);

   vk_video_session_finish(&s->vk);
   vk_free2(&dev->vk.alloc, pAllocator, s);
}

/* The decoder's scratch belongs to the V4L2 context */
VKAPI_ATTR VkResult VKAPI_CALL
hk_GetVideoSessionMemoryRequirementsKHR(
   VkDevice _device, VkVideoSessionKHR videoSession,
   uint32_t *pMemoryRequirementsCount,
   VkVideoSessionMemoryRequirementsKHR *pMemoryRequirements)
{
   VK_OUTARRAY_MAKE_TYPED(VkVideoSessionMemoryRequirementsKHR, out,
                          pMemoryRequirements, pMemoryRequirementsCount);
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BindVideoSessionMemoryKHR(
   VkDevice _device, VkVideoSessionKHR videoSession,
   uint32_t videoSessionBindMemoryCount,
   const VkBindVideoSessionMemoryInfoKHR *pBindSessionMemoryInfos)
{
   return VK_SUCCESS;
}

/* --- recording ---------------------------------------------------------- */

enum hk_video_op_type {
   HK_VIDEO_OP_BEGIN,
   HK_VIDEO_OP_DECODE,
   HK_VIDEO_OP_QUERY_RESET,
   HK_VIDEO_OP_QUERY_BEGIN,
   HK_VIDEO_OP_QUERY_END,
   HK_VIDEO_OP_EVENT,
};

#define HK_VIDEO_MAX_REFS 16

struct hk_video_ref {
   struct hk_image *image;
   bool layer_ok;
   int32_t slot;

   union {
      StdVideoDecodeH264ReferenceInfo h264;
      StdVideoDecodeH265ReferenceInfo h265;
   };
};

/* A decode's Std structures, what the parse reads without the pointers it
 * does not, and the controls they make */
struct hk_video_h264 {
   StdVideoDecodeH264PictureInfo pic;
   StdVideoH264SequenceParameterSet sps;
   StdVideoH264PictureParameterSet pps;

   struct v4l2_ctrl_h264_sps v4l2_sps;
   struct v4l2_ctrl_h264_pps v4l2_pps;
   struct v4l2_ctrl_h264_scaling_matrix scaling;
};

struct hk_video_h265 {
   StdVideoDecodeH265PictureInfo pic;
   StdVideoH265SequenceParameterSet sps;
   StdVideoH265PictureParameterSet pps;

   struct v4l2_ctrl_hevc_sps v4l2_sps;
   struct v4l2_ctrl_hevc_pps v4l2_pps;
   struct v4l2_ctrl_hevc_scaling_matrix scaling;
};

struct hk_video_av1 {
   struct v4l2_ctrl_av1_sequence sequence;
   struct v4l2_ctrl_av1_frame frame;
   int32_t slots[VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR];
   uint32_t *sizes; /* the tiles', slice_count of them */

   /* The output with film grain: the decoded picture is then the setup slot's
    * (hk_video_decode.dst) */
   struct hk_image *grain_dst;
   bool grain_layer_ok;
   struct hk_av1_grain_params grain;
};

struct hk_video_vp9 {
   struct v4l2_ctrl_vp9_frame frame;
   int32_t slots[VK_MAX_VIDEO_VP9_REFERENCES_PER_FRAME_KHR];
   uint32_t uncompressed_offset, compressed_offset, tiles_offset;
};

struct hk_video_decode {
   struct hk_buffer *src;
   uint64_t src_offset, src_range;

   struct hk_image *dst;
   bool dst_layer_ok;
   int32_t setup_slot; /* the DPB slot dst is for, or -1 */

   uint32_t slice_count;
   uint32_t *slice_offsets;

   bool have_params;
   union {
      struct hk_video_h264 *h264;
      struct hk_video_h265 *h265;
      struct hk_video_av1 *av1;
      struct hk_video_vp9 *vp9;
   };

   unsigned ref_count;
   struct hk_video_ref refs[HK_VIDEO_MAX_REFS];
};

struct hk_video_op {
   struct list_head link;
   enum hk_video_op_type type;

   union {
      struct {
         struct hk_video_session *session;
         unsigned active_count;
         struct agx_bo *active[HK_VIDEO_MAX_REFS + 1];
      } begin;

      struct hk_video_decode *decode;

      struct {
         struct hk_query_pool *pool;
         uint32_t first, count;
      } query;

      struct {
         struct hk_event *event;
         VkResult value;
      } event;
   };
};

bool
hk_cmd_buffer_is_video(struct hk_cmd_buffer *cmd)
{
   struct hk_physical_device *pdev =
      hk_device_physical(hk_cmd_buffer_device(cmd));

   return pdev->video.present &&
          cmd->vk.pool->queue_family_index == pdev->video.queue_family;
}

static struct hk_video_op *
hk_video_add_op(struct hk_cmd_buffer *cmd, enum hk_video_op_type type)
{
   if (!cmd->video.ctx)
      cmd->video.ctx = ralloc_context(NULL);

   struct hk_video_op *op = rzalloc(cmd->video.ctx, struct hk_video_op);
   if (!op) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   op->type = type;
   list_addtail(&op->link, &cmd->video.ops);
   return op;
}

void
hk_video_cmd_free(struct hk_cmd_buffer *cmd)
{
   ralloc_free(cmd->video.ctx);
   cmd->video.ctx = NULL;
   cmd->video.session = NULL;
   cmd->video.params = NULL;
   list_inithead(&cmd->video.ops);
}

static struct hk_image *
hk_video_picture(const VkVideoPictureResourceInfoKHR *res, bool *layer_ok)
{
   VK_FROM_HANDLE(hk_image_view, iview, res->imageViewBinding);

   /* A layer of an array image cannot be a CAPTURE buffer: the node takes a
    * dma-buf from its start (hk_GetPhysicalDeviceImageFormatProperties2
    * gives decode images one layer) */
   *layer_ok = iview->vk.base_array_layer + res->baseArrayLayer == 0;
   return container_of(iview->vk.image, struct hk_image, vk);
}

static struct agx_bo *
hk_video_picture_bo(const struct hk_image *image)
{
   return image->video_mem ? image->video_mem->bo : NULL;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginVideoCodingKHR(VkCommandBuffer commandBuffer,
                          const VkVideoBeginCodingInfoKHR *pBeginInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_video_session, s, pBeginInfo->videoSession);
   VK_FROM_HANDLE(vk_video_session_parameters, params,
                  pBeginInfo->videoSessionParameters);

   cmd->video.session = s;
   cmd->video.params = params;

   struct hk_video_op *op = hk_video_add_op(cmd, HK_VIDEO_OP_BEGIN);
   if (!op)
      return;

   op->begin.session = s;

   /* The pictures bound to DPB slots stay CAPTURE buffers: a reference
    * cannot move to another index (the kernel finds it by timestamp) */
   for (unsigned i = 0; i < pBeginInfo->referenceSlotCount; i++) {
      const VkVideoReferenceSlotInfoKHR *slot = &pBeginInfo->pReferenceSlots[i];
      bool layer_ok;

      if (slot->slotIndex < 0 || !slot->pPictureResource ||
          op->begin.active_count >= ARRAY_SIZE(op->begin.active))
         continue;

      struct hk_image *image = hk_video_picture(slot->pPictureResource, &layer_ok);
      op->begin.active[op->begin.active_count++] = hk_video_picture_bo(image);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdControlVideoCodingKHR(VkCommandBuffer commandBuffer,
                            const VkVideoCodingControlInfoKHR *pCodingControlInfo)
{
   /* A reset leaves the decoder nothing to forget: a V4L2 stateless context
    * keeps only the pictures, found again by each decode's references */
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndVideoCodingKHR(VkCommandBuffer commandBuffer,
                        const VkVideoEndCodingInfoKHR *pEndCodingInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   cmd->video.session = NULL;
   cmd->video.params = NULL;
}

static bool
hk_video_has_params(const struct hk_cmd_buffer *cmd)
{
   return cmd->video.params ||
          (cmd->video.session->vk.flags &
           VK_VIDEO_SESSION_CREATE_INLINE_SESSION_PARAMETERS_BIT_KHR);
}

static bool
hk_video_record_h264(struct hk_cmd_buffer *cmd,
                     const VkVideoDecodeInfoKHR *info,
                     const VkVideoDecodeH264PictureInfoKHR *pic,
                     struct hk_video_decode *d)
{
   struct hk_video_h264 *h = rzalloc(cmd->video.ctx, struct hk_video_h264);
   if (!h)
      return false;

   d->h264 = h;
   h->pic = *pic->pStdPictureInfo;

   const StdVideoH264SequenceParameterSet *sps = NULL;
   const StdVideoH264PictureParameterSet *pps = NULL;
   if (hk_video_has_params(cmd))
      vk_video_get_h264_parameters(&cmd->video.session->vk, cmd->video.params,
                                   info, pic, &sps, &pps);
   if (!sps || !pps)
      return true;

   StdVideoH264ScalingLists lists;
   bool scaling = sps->flags.seq_scaling_matrix_present_flag ||
                  pps->flags.pic_scaling_matrix_present_flag;

   d->have_params = true;
   h->sps = *sps;
   h->sps.pOffsetForRefFrame = NULL;
   h->sps.pScalingLists = NULL;
   h->sps.pSequenceParameterSetVui = NULL;
   h->pps = *pps;
   h->pps.pScalingLists = NULL;

   hk_h264_fill_sps(sps, &h->v4l2_sps);
   hk_h264_fill_pps(sps, pps, scaling, &h->v4l2_pps);
   if (scaling) {
      vk_video_derive_h264_scaling_list(sps, pps, &lists);
      hk_h264_fill_scaling(&lists, &h->scaling);
   }

   return true;
}

static bool
hk_video_record_h265(struct hk_cmd_buffer *cmd,
                     const VkVideoDecodeInfoKHR *info,
                     const VkVideoDecodeH265PictureInfoKHR *pic,
                     struct hk_video_decode *d)
{
   struct hk_video_h265 *h = rzalloc(cmd->video.ctx, struct hk_video_h265);
   if (!h)
      return false;

   d->h265 = h;
   h->pic = *pic->pStdPictureInfo;

   const StdVideoH265SequenceParameterSet *sps = NULL;
   const StdVideoH265PictureParameterSet *pps = NULL;
   if (hk_video_has_params(cmd))
      vk_video_get_h265_parameters(&cmd->video.session->vk, cmd->video.params,
                                   info, pic, &sps, &pps);
   if (!sps || !pps)
      return true;

   d->have_params = true;
   h->sps = *sps;
   h->sps.pProfileTierLevel = NULL;
   h->sps.pDecPicBufMgr = NULL;
   h->sps.pScalingLists = NULL;
   h->sps.pShortTermRefPicSet = NULL;
   h->sps.pLongTermRefPicsSps = NULL;
   h->sps.pSequenceParameterSetVui = NULL;
   h->sps.pPredictorPaletteEntries = NULL;
   h->pps = *pps;
   h->pps.pScalingLists = NULL;
   h->pps.pPredictorPaletteEntries = NULL;

   hk_hevc_fill_sps(sps, &h->v4l2_sps);
   hk_hevc_fill_pps(pps, &h->v4l2_pps);

   const StdVideoH265ScalingLists *lists = NULL;
   if (sps->flags.scaling_list_enabled_flag)
      vk_video_derive_h265_scaling_list(sps, pps, &lists);
   if (lists)
      hk_hevc_fill_scaling(lists, &h->scaling);

   return true;
}

static bool
hk_video_record_av1(struct hk_cmd_buffer *cmd, const VkVideoDecodeInfoKHR *info,
                    const VkVideoDecodeAV1PictureInfoKHR *pic,
                    struct hk_video_decode *d)
{
   struct hk_video_av1 *a = rzalloc(cmd->video.ctx, struct hk_video_av1);
   if (!a)
      return false;

   d->av1 = a;
   a->sizes = ralloc_array(cmd->video.ctx, uint32_t, pic->tileCount);
   if (!a->sizes && pic->tileCount)
      return false;

   memcpy(a->sizes, pic->pTileSizes, pic->tileCount * sizeof(uint32_t));
   memcpy(a->slots, pic->referenceNameSlotIndices, sizeof(a->slots));

   const StdVideoAV1SequenceHeader *seq = NULL;
   if (hk_video_has_params(cmd))
      vk_video_get_av1_parameters(&cmd->video.session->vk, cmd->video.params,
                                  info, &seq);
   if (!seq)
      return true;

   const VkExtent2D extent = info->dstPictureResource.codedExtent;

   hk_av1_fill_sequence(seq, &a->sequence);
   d->have_params = hk_av1_fill_frame(seq, pic->pStdPictureInfo, extent.width,
                                      extent.height, &a->frame);

   /* A grained picture's reference is a picture of its own */
   if (cmd->video.session->vk.av1.film_grain_support &&
       pic->pStdPictureInfo->flags.apply_grain) {
      const VkVideoReferenceSlotInfoKHR *setup = info->pSetupReferenceSlot;

      if (!hk_av1_fill_grain(seq, pic->pStdPictureInfo, &a->grain) || !setup ||
          !setup->pPictureResource) {
         d->have_params = false;
         return true;
      }

      a->grain_dst = d->dst;
      a->grain_layer_ok = d->dst_layer_ok;
      d->dst = hk_video_picture(setup->pPictureResource, &d->dst_layer_ok);
   }

   return true;
}

static bool
hk_video_record_vp9(struct hk_cmd_buffer *cmd, const VkVideoDecodeInfoKHR *info,
                    const VkVideoDecodeVP9PictureInfoKHR *pic,
                    struct hk_video_decode *d)
{
   struct hk_video_vp9 *v = rzalloc(cmd->video.ctx, struct hk_video_vp9);
   if (!v)
      return false;

   const VkExtent2D extent = info->dstPictureResource.codedExtent;

   d->vp9 = v;
   v->uncompressed_offset = pic->uncompressedHeaderOffset;
   v->compressed_offset = pic->compressedHeaderOffset;
   v->tiles_offset = pic->tilesOffset;
   memcpy(v->slots, pic->referenceNameSlotIndices, sizeof(v->slots));
   d->have_params = hk_vp9_fill_frame(pic->pStdPictureInfo, extent.width,
                                      extent.height, &v->frame);
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDecodeVideoKHR(VkCommandBuffer commandBuffer,
                     const VkVideoDecodeInfoKHR *pDecodeInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, src, pDecodeInfo->srcBuffer);

   if (!cmd->video.session)
      return;

   const enum hk_video_codec codec = cmd->video.session->codec;
   const VkVideoDecodeH264PictureInfoKHR *h264 =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H264_PICTURE_INFO_KHR);
   const VkVideoDecodeH265PictureInfoKHR *h265 =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H265_PICTURE_INFO_KHR);
   const VkVideoDecodeAV1PictureInfoKHR *av1 =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_AV1_PICTURE_INFO_KHR);
   const VkVideoDecodeVP9PictureInfoKHR *vp9 =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_VP9_PICTURE_INFO_KHR);
   uint32_t count = 0;
   const uint32_t *src_offsets = NULL;

   switch (codec) {
   case HK_VIDEO_CODEC_H264:
      if (!h264)
         return;
      count = h264->sliceCount;
      src_offsets = h264->pSliceOffsets;
      break;
   case HK_VIDEO_CODEC_HEVC:
      if (!h265)
         return;
      count = h265->sliceSegmentCount;
      src_offsets = h265->pSliceSegmentOffsets;
      break;
   case HK_VIDEO_CODEC_AV1:
      if (!av1)
         return;
      count = av1->tileCount;
      src_offsets = av1->pTileOffsets;
      break;
   default:
      if (!vp9)
         return;
      break;
   }

   struct hk_video_op *op = hk_video_add_op(cmd, HK_VIDEO_OP_DECODE);
   if (!op)
      return;

   struct hk_video_decode *d = rzalloc(cmd->video.ctx, struct hk_video_decode);
   uint32_t *offsets = ralloc_array(cmd->video.ctx, uint32_t, count);
   if (!d || (!offsets && count)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   op->decode = d;
   d->src = src;
   d->src_offset = pDecodeInfo->srcBufferOffset;
   d->src_range = pDecodeInfo->srcBufferRange;
   d->dst = hk_video_picture(&pDecodeInfo->dstPictureResource, &d->dst_layer_ok);
   d->setup_slot = pDecodeInfo->pSetupReferenceSlot
                      ? pDecodeInfo->pSetupReferenceSlot->slotIndex
                      : -1;
   d->slice_count = count;
   d->slice_offsets = offsets;
   if (count)
      memcpy(offsets, src_offsets, count * sizeof(uint32_t));

   /* The parameters are what the session parameters hold now: the command
    * buffer takes them as recorded */
   if (codec == HK_VIDEO_CODEC_H264
          ? !hk_video_record_h264(cmd, pDecodeInfo, h264, d)
       : codec == HK_VIDEO_CODEC_HEVC
          ? !hk_video_record_h265(cmd, pDecodeInfo, h265, d)
       : codec == HK_VIDEO_CODEC_AV1
          ? !hk_video_record_av1(cmd, pDecodeInfo, av1, d)
          : !hk_video_record_vp9(cmd, pDecodeInfo, vp9, d)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      d->have_params = false;
      return;
   }

   for (unsigned i = 0; i < pDecodeInfo->referenceSlotCount &&
                        d->ref_count < HK_VIDEO_MAX_REFS;
        i++) {
      const VkVideoReferenceSlotInfoKHR *slot = &pDecodeInfo->pReferenceSlots[i];
      const VkVideoDecodeH264DpbSlotInfoKHR *info264 =
         vk_find_struct_const(slot->pNext, VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR);
      const VkVideoDecodeH265DpbSlotInfoKHR *info265 =
         vk_find_struct_const(slot->pNext, VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR);

      if ((codec == HK_VIDEO_CODEC_H264 && !info264) ||
          (codec == HK_VIDEO_CODEC_HEVC && !info265) || !slot->pPictureResource)
         continue;

      struct hk_video_ref *ref = &d->refs[d->ref_count++];
      ref->image = hk_video_picture(slot->pPictureResource, &ref->layer_ok);
      ref->slot = slot->slotIndex;
      if (codec == HK_VIDEO_CODEC_HEVC)
         ref->h265 = *info265->pStdReferenceInfo;
      else if (codec == HK_VIDEO_CODEC_H264)
         ref->h264 = *info264->pStdReferenceInfo;
   }
}

void
hk_video_cmd_reset_query_pool(struct hk_cmd_buffer *cmd, VkQueryPool pool,
                              uint32_t first, uint32_t count)
{
   struct hk_video_op *op = hk_video_add_op(cmd, HK_VIDEO_OP_QUERY_RESET);
   if (!op)
      return;

   op->query.pool = hk_query_pool_from_handle(pool);
   op->query.first = first;
   op->query.count = count;
}

void
hk_video_cmd_query(struct hk_cmd_buffer *cmd, VkQueryPool pool, uint32_t query,
                   bool begin)
{
   struct hk_video_op *op = hk_video_add_op(
      cmd, begin ? HK_VIDEO_OP_QUERY_BEGIN : HK_VIDEO_OP_QUERY_END);
   if (!op)
      return;

   op->query.pool = hk_query_pool_from_handle(pool);
   op->query.first = query;
   op->query.count = 1;
}

/* vkCmdSetEvent2 and vkCmdResetEvent2 on the video queue: the CPU writes the
 * event when the commands before it have run */
void
hk_video_cmd_event(struct hk_cmd_buffer *cmd, struct hk_event *event,
                   VkResult value)
{
   struct hk_video_op *op = hk_video_add_op(cmd, HK_VIDEO_OP_EVENT);
   if (!op)
      return;

   op->event.event = event;
   op->event.value = value;
}

/* --- execution ---------------------------------------------------------- */

struct hk_video_exec {
   struct hk_video_session *session;
   const struct hk_video_op *begin;

   struct hk_query_pool *query_pool;
   uint32_t query;
   int64_t status;
};

static int
hk_video_ioctl(struct hk_device *dev, int fd, unsigned long request,
               void *arg, const char *what)
{
   int ret = hk_device_physical(dev)->video.ops->ioctl(fd, request, arg);
   if (ret)
      mesa_loge("hk: video: %s: %s", what, strerror(errno));
   return ret;
}

/* The bytes of a picture's memory: the decoder has the session's picture_B of
 * them, the motion vectors at their end (avd_plane_end), whatever the memory's
 * size (GStreamer allocates an alignment more) */
static uint64_t
hk_video_picture_size(const struct hk_video_layout *layout)
{
   return align64(layout->size_B, 16384);
}

/* Whether pictures of the two layouts are laid out alike, whatever else their
 * images must serve and their size for it */
static bool
hk_video_same_pictures(const struct hk_video_layout *a,
                       const struct hk_video_layout *b)
{
   return a->width == b->width && a->height == b->height &&
          a->format == b->format && a->fmt_height == b->fmt_height &&
          a->pitch_B == b->pitch_B && a->chroma_offset_B == b->chroma_offset_B;
}

static bool
hk_video_configure(struct hk_device *dev, struct hk_video_session *s,
                   const struct hk_video_decode *d)
{
   const struct hk_v4l2_ops *ops = hk_device_physical(dev)->video.ops;
   const struct hk_video_layout *layout = &d->dst->video_layout;

   if (s->streaming && hk_video_same_pictures(&s->layout, layout) &&
       hk_video_picture_size(layout) >= s->picture_B)
      return true;

   /* A new picture size: the references go with the buffers, as at an IDR
    * picture, where a size can change */
   hk_video_unconfigure(dev, s);

   struct v4l2_format out = {
      .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      .fmt.pix_mp = {
         .width = layout->width,
         .height = layout->height,
         .pixelformat = hk_video_fourcc[s->codec],
         .num_planes = 1,
         /* A slice, or an HEVC picture's slices, is under a raw picture's
          * size */
         .plane_fmt[0].sizeimage = MAX2(
            align(layout->width * layout->height *
                     (hk_video_capture_fourcc(layout->format) ==
                            V4L2_PIX_FMT_P010 ? 3 : 1) * 3 / 2,
                  4096),
            1 << 20),
      },
   };
   if (hk_video_ioctl(dev, s->fd, VIDIOC_S_FMT, &out, "S_FMT OUTPUT"))
      return false;
   s->output_size_B = out.fmt.pix_mp.plane_fmt[0].sizeimage;

   /* The SPS picks the CAPTURE format (avd_s_ctrl), and the codec sizes its
    * buffers from it at STREAMON (avd_h264_start, avd_hevc_start) */
   int ret = s->codec == HK_VIDEO_CODEC_HEVC
                ? hk_video_set_hevc_sps(ops, s->fd, &d->h265->v4l2_sps)
             : s->codec == HK_VIDEO_CODEC_AV1
                ? hk_video_set_av1_sequence(ops, s->fd, &d->av1->sequence)
             : s->codec == HK_VIDEO_CODEC_VP9
                ? hk_video_set_vp9_frame(ops, s->fd, &d->vp9->frame)
                : hk_video_set_h264_sps(ops, s->fd, &d->h264->v4l2_sps);
   if (ret) {
      mesa_loge("hk: video: SPS: %s", strerror(errno));
      return false;
   }

   struct v4l2_format cap = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};
   if (hk_video_ioctl(dev, s->fd, VIDIOC_G_FMT, &cap, "G_FMT CAPTURE"))
      return false;

   /* The picture may be larger than this codec's, for another's */
   if (cap.fmt.pix_mp.pixelformat != hk_video_capture_fourcc(layout->format) ||
       cap.fmt.pix_mp.plane_fmt[0].bytesperline != layout->pitch_B ||
       cap.fmt.pix_mp.height != layout->fmt_height ||
       cap.fmt.pix_mp.plane_fmt[0].sizeimage > layout->size_B) {
      mesa_loge("hk: video: the CAPTURE format (%.4s, %u B rows, %u rows, "
                "%u B) is not the image's (%u B rows, %u rows, %" PRIu64 " B)",
                (const char *)&cap.fmt.pix_mp.pixelformat,
                cap.fmt.pix_mp.plane_fmt[0].bytesperline,
                cap.fmt.pix_mp.height, cap.fmt.pix_mp.plane_fmt[0].sizeimage,
                layout->pitch_B, layout->fmt_height, layout->size_B);
      return false;
   }

   s->picture_B = align64(cap.fmt.pix_mp.plane_fmt[0].sizeimage, 16384);

   struct v4l2_requestbuffers req = {
      .count = HK_VIDEO_MAX_CAPTURE,
      .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
      .memory = V4L2_MEMORY_DMABUF,
   };
   if (hk_video_ioctl(dev, s->fd, VIDIOC_REQBUFS, &req, "REQBUFS CAPTURE"))
      return false;
   s->capture_count = MIN2(req.count, HK_VIDEO_MAX_CAPTURE);

   /* The other codecs' pictures are one job */
   req = (struct v4l2_requestbuffers){
      .count = s->codec == HK_VIDEO_CODEC_H264 ? HK_VIDEO_OUTPUT_BUFFERS : 1,
      .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      .memory = V4L2_MEMORY_MMAP,
   };
   if (hk_video_ioctl(dev, s->fd, VIDIOC_REQBUFS, &req, "REQBUFS OUTPUT"))
      return false;

   for (unsigned i = 0; i < MIN2(req.count, HK_VIDEO_OUTPUT_BUFFERS); i++) {
      struct v4l2_plane plane = {0};
      struct v4l2_buffer buf = {
         .index = i,
         .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
         .memory = V4L2_MEMORY_MMAP,
         .length = 1,
         .m.planes = &plane,
      };
      if (hk_video_ioctl(dev, s->fd, VIDIOC_QUERYBUF, &buf, "QUERYBUF"))
         return false;

      s->output[i].size = plane.length;
      s->output[i].map = ops->mmap(s->fd, plane.length, plane.m.mem_offset);
      if (!s->output[i].map) {
         mesa_loge("hk: video: mmap of OUTPUT %u: %s", i, strerror(errno));
         return false;
      }
      s->output_count = i + 1;
   }

   if (!s->capture_count || !s->output_count)
      return false;

   int type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   if (hk_video_ioctl(dev, s->fd, VIDIOC_STREAMON, &type, "STREAMON OUTPUT"))
      return false;
   s->streaming = true; /* hk_video_unconfigure stops both, or the one on */
   type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   if (hk_video_ioctl(dev, s->fd, VIDIOC_STREAMON, &type, "STREAMON CAPTURE"))
      return false;

   s->layout = *layout;
   return true;
}

static int
hk_video_find_capture(struct hk_video_session *s, const struct agx_bo *bo)
{
   for (unsigned i = 0; i < s->capture_count; i++) {
      if (bo && s->capture[i].bo == bo)
         return i;
   }

   return -1;
}

/* A reference's CAPTURE index. For a picture this session did not decode (lost,
 * or refused), the last one it did, so that the video goes on, damaged, as it
 * does through VA-API: refused, each picture from it on would be refused in
 * turn, up to the next key frame. -1 before the first picture. */
static int
hk_video_find_reference(struct hk_video_session *s, const struct hk_image *ref,
                        const struct hk_image *dst)
{
   int idx = hk_video_find_capture(s, hk_video_picture_bo(ref));
   if (idx >= 0 && s->capture[idx].ts)
      return idx;

   idx = -1;
   for (unsigned i = 0; i < s->capture_count; i++) {
      const struct hk_video_capture *c = &s->capture[i];

      if (c->bo && c->ts && c->bo != hk_video_picture_bo(dst) &&
          (idx < 0 || c->ts > s->capture[idx].ts))
         idx = i;
   }

   return idx;
}

static bool
hk_video_bo_in(const struct agx_bo *bo, struct agx_bo *const *list,
               unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      if (list[i] == bo)
         return true;
   }

   return false;
}

/* The CAPTURE index of the destination: its own, a free one, or the least
 * recently used of the pictures in no DPB slot */
static int
hk_video_bind_capture(struct hk_device *dev, struct hk_video_session *s,
                      struct agx_bo *bo, struct agx_bo *const *keep,
                      unsigned keep_count)
{
   int idx = hk_video_find_capture(s, bo);
   if (idx >= 0)
      return idx;

   if (!(bo->flags & AGX_BO_SHAREABLE)) {
      mesa_loge("hk: video: a decode picture's memory is not of the video "
                "memory type");
      return -1;
   }

   for (unsigned i = 0; i < s->capture_count && idx < 0; i++) {
      if (!s->capture[i].bo)
         idx = i;
   }

   for (unsigned i = 0; i < s->capture_count && idx < 0; i++) {
      if (hk_video_bo_in(s->capture[i].bo, keep, keep_count))
         continue;
      if (idx < 0 || s->capture[i].last_use < s->capture[idx].last_use)
         idx = i;
   }

   if (idx < 0) {
      mesa_loge("hk: video: every CAPTURE buffer holds a reference");
      return -1;
   }

   struct hk_video_capture *c = &s->capture[idx];
   if (c->fd >= 0)
      close(c->fd);
   if (c->bo)
      agx_bo_unreference(&dev->dev, c->bo);

   const struct hk_v4l2_ops *ops = hk_device_physical(dev)->video.ops;
   c->fd = ops->export_bo ? ops->export_bo(&dev->dev, bo)
                          : agx_bo_export(&dev->dev, bo);
   c->bo = bo;
   c->ts = 0;
   agx_bo_reference(bo);

   if (c->fd < 0) {
      mesa_loge("hk: video: dma-buf export: %s", strerror(errno));
      c->bo = NULL;
      agx_bo_unreference(&dev->dev, bo);
      return -1;
   }

   return idx;
}

/* A dequeue of one buffer of the type, bounded */
static int
hk_video_dqbuf(struct hk_device *dev, struct hk_video_session *s, uint32_t type,
               uint32_t *flags)
{
   const struct hk_v4l2_ops *ops = hk_device_physical(dev)->video.ops;
   struct v4l2_plane plane = {0};
   struct v4l2_buffer buf = {
      .type = type,
      .memory = type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE ? V4L2_MEMORY_MMAP
                                                          : V4L2_MEMORY_DMABUF,
      .length = 1,
      .m.planes = &plane,
   };
   int64_t deadline = os_time_get_nano() + HK_VIDEO_TIMEOUT_MS * INT64_C(1000000);
   short event = type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE ? POLLOUT : POLLIN;

   for (;;) {
      if (ops->ioctl(s->fd, VIDIOC_DQBUF, &buf) == 0) {
         *flags = buf.flags;
         return buf.index;
      }

      if (errno != EAGAIN) {
         mesa_loge("hk: video: DQBUF: %s", strerror(errno));
         return -1;
      }

      int64_t left_ms = (deadline - os_time_get_nano()) / 1000000;
      if (left_ms <= 0) {
         mesa_loge("hk: video: no %s buffer back in %u ms",
                   type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE ? "OUTPUT"
                                                             : "CAPTURE",
                   HK_VIDEO_TIMEOUT_MS);
         return -1;
      }

      int revents = ops->poll(s->fd, event | POLLERR, left_ms);
      if (revents < 0 || (revents & POLLERR))
         usleep(1000);
   }
}

struct hk_video_slice {
   const uint8_t *data;
   size_t size;
   struct hk_h264_slice h;
};

static void
hk_video_set_status(struct hk_video_exec *x, bool ok)
{
   x->status = ok ? VK_QUERY_RESULT_STATUS_COMPLETE_KHR
                  : VK_QUERY_RESULT_STATUS_ERROR_KHR;
}

static bool
hk_video_check_picture(const struct hk_image *image, bool layer_ok,
                       const char *what)
{
   if (!image->video || !image->video_mem || !layer_ok) {
      mesa_loge("hk: video: the %s is not a decode picture of its own", what);
      return false;
   }

   /* The node takes the dma-buf from its start */
   if (image->video_offset != 0 ||
       image->video_mem->vk.size < hk_video_picture_size(&image->video_layout)) {
      mesa_loge("hk: video: the %s is not at its memory's start (offset %" PRIu64
                ", %" PRIu64 " B for a %" PRIu64 " B picture)",
                what, image->video_offset, (uint64_t)image->video_mem->vk.size,
                image->video_layout.size_B);
      return false;
   }

   return true;
}

/* The pictures this decode and the DPB slots hold stay bound */
static int
hk_video_bind_dst(struct hk_device *dev, struct hk_video_exec *x,
                  const struct hk_video_decode *d)
{
   struct agx_bo *keep[2 * HK_VIDEO_MAX_REFS + 2 + HK_VIDEO_MAX_SLOTS];
   unsigned keep_count = 0;

   if (x->begin) {
      for (unsigned i = 0; i < x->begin->begin.active_count; i++)
         keep[keep_count++] = x->begin->begin.active[i];
   }
   for (unsigned i = 0; i < d->ref_count; i++)
      keep[keep_count++] = hk_video_picture_bo(d->refs[i].image);

   /* A DPB slot holds its picture until another takes the slot */
   if (d->setup_slot >= 0 && d->setup_slot < HK_VIDEO_MAX_SLOTS)
      x->session->slots[d->setup_slot] = hk_video_picture_bo(d->dst);
   for (unsigned i = 0; i < HK_VIDEO_MAX_SLOTS; i++) {
      if (x->session->slots[i])
         keep[keep_count++] = x->session->slots[i];
   }

   return hk_video_bind_capture(dev, x->session, hk_video_picture_bo(d->dst),
                                keep, keep_count);
}

/* The bitstream, read on the CPU after the submit's waits */
static const uint8_t *
hk_video_bitstream(const struct hk_video_decode *d)
{
   if (!d->src->mem) {
      mesa_loge("hk: video: the bitstream buffer has no memory");
      return NULL;
   }

   if (d->src->mem_offset + d->src_offset + d->src_range >
       d->src->mem->bo->size) {
      mesa_loge("hk: video: the bitstream range is past its memory");
      return NULL;
   }

   return (const uint8_t *)agx_bo_map(d->src->mem->bo) + d->src->mem_offset +
          d->src_offset;
}

static bool
hk_video_slice_range(const struct hk_video_decode *d, unsigned i,
                     uint64_t *start, size_t *size)
{
   uint64_t end = i + 1 < d->slice_count ? d->slice_offsets[i + 1]
                                         : d->src_range;

   *start = d->slice_offsets[i];
   if (*start >= end || end > d->src_range) {
      mesa_loge("hk: video: slice %u at %" PRIu64 "..%" PRIu64 " of %" PRIu64
                " B", i, *start, end, d->src_range);
      return false;
   }

   *size = end - *start;
   return true;
}

/* Every job of a picture carries its timestamp, and the CAPTURE buffer takes
 * it: the next pictures find this one by it */
static struct timeval
hk_video_next_timestamp(struct hk_video_session *s)
{
   uint64_t ts_us = ++s->next_ts;

   return (struct timeval){
      .tv_sec = ts_us / 1000000,
      .tv_usec = ts_us % 1000000,
   };
}

static bool
hk_video_queue_output(struct hk_device *dev, struct hk_video_session *s,
                      unsigned out, size_t size, struct timeval tv, bool last)
{
   struct v4l2_plane plane = {.bytesused = size};
   struct v4l2_buffer buf = {
      .index = out,
      .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      .memory = V4L2_MEMORY_MMAP,
      .timestamp = tv,
      .length = 1,
      .m.planes = &plane,
      .flags = last ? 0 : V4L2_BUF_FLAG_M2M_HOLD_CAPTURE_BUF,
   };

   return !hk_video_ioctl(dev, s->fd, VIDIOC_QBUF, &buf, "QBUF OUTPUT");
}

static bool
hk_video_queue_capture(struct hk_device *dev, struct hk_video_session *s,
                       int idx)
{
   struct hk_video_capture *cap = &s->capture[idx];
   struct v4l2_plane plane = {
      .m.fd = cap->fd,
      .length = s->picture_B,
   };
   struct v4l2_buffer buf = {
      .index = idx,
      .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
      .memory = V4L2_MEMORY_DMABUF,
      .length = 1,
      .m.planes = &plane,
   };

   return !hk_video_ioctl(dev, s->fd, VIDIOC_QBUF, &buf, "QBUF CAPTURE");
}

/* 0, or the error: the decode of a picture with nothing queued yet then ends,
 * the node as it was. EBUSY alone is the node's: a format it was not set up
 * for, which the next decode does. */
static int
hk_video_set_ctrls(struct hk_device *dev, struct hk_video_session *s,
                   struct v4l2_ext_control *c, unsigned count)
{
   const struct hk_v4l2_ops *ops = hk_device_physical(dev)->video.ops;
   struct v4l2_ext_controls ctrls = {
      .which = V4L2_CTRL_WHICH_CUR_VAL,
      .count = count,
      .controls = c,
   };

   if (!ops->ioctl(s->fd, VIDIOC_S_EXT_CTRLS, &ctrls))
      return 0;

   int err = errno ? errno : EINVAL;
   mesa_loge("hk: video: controls: %s", strerror(err));
   return err;
}

/* A dequeue of a type; *decoded is cleared if the job failed */
static bool
hk_video_finish_buffer(struct hk_device *dev, struct hk_video_session *s,
                       uint32_t type, int want, bool *decoded)
{
   uint32_t flags = 0;
   int idx = hk_video_dqbuf(dev, s, type, &flags);

   if (idx < 0 || (want >= 0 && idx != want))
      return false;

   *decoded &= !(flags & V4L2_BUF_FLAG_ERROR);
   return true;
}

/* The end of a decode: the destination holds the picture of this timestamp */
static bool
hk_video_finish_picture(struct hk_device *dev, struct hk_video_session *s,
                        const struct hk_video_decode *d, int dst_idx,
                        struct timeval tv, bool ok, bool decoded)
{
   if (!ok) {
      /* The node's state is unknown: the next decode configures it anew */
      hk_video_unconfigure(dev, s);
      return false;
   }

   s->capture[dst_idx].ts = (uint64_t)tv.tv_sec * 1000000000ull +
                            (uint64_t)tv.tv_usec * 1000ull;
   s->capture[dst_idx].last_use = ++s->use_clock;
   for (unsigned i = 0; i < d->ref_count; i++) {
      int idx = hk_video_find_capture(s, hk_video_picture_bo(d->refs[i].image));
      if (idx >= 0)
         s->capture[idx].last_use = s->use_clock;
   }

   return decoded;
}

static bool
hk_video_decode_h264(struct hk_device *dev, struct hk_video_exec *x,
                     const struct hk_video_decode *d)
{
   struct hk_video_session *s = x->session;
   const struct hk_video_h264 *h = d->h264;

   /* The V4L2 DPB: the references, packed from 0 (the AVD numbers them in
    * this order, avd-h264.c stream_refs) */
   struct v4l2_ctrl_h264_decode_params dp = {0};
   struct hk_h264_ref refs[HK_VIDEO_MAX_REFS];
   unsigned dpb_count = 0;
   const uint32_t max_frame_num = 1u << (h->sps.log2_max_frame_num_minus4 + 4);

   for (unsigned i = 0; i < d->ref_count; i++) {
      const struct hk_video_ref *r = &d->refs[i];
      bool long_term = r->h264.flags.used_for_long_term_reference;

      refs[i] = (struct hk_h264_ref){
         .dpb_index = 0,
         .long_term = long_term,
         .frame_num = r->h264.FrameNum,
         .poc = MIN2(r->h264.PicOrderCnt[0], r->h264.PicOrderCnt[1]),
      };

      /* A frame inferred for a gap in frame_num holds a place in the lists
       * but no picture: no slice predicts from it */
      if (r->h264.flags.is_non_existing)
         continue;

      if (!hk_video_check_picture(r->image, r->layer_ok, "reference"))
         return false;

      int idx = hk_video_find_reference(s, r->image, d->dst);
      if (idx < 0) {
         mesa_loge("hk: video: a reference this session did not decode");
         return false;
      }

      struct v4l2_h264_dpb_entry *e = &dp.dpb[dpb_count];
      e->reference_ts = s->capture[idx].ts;
      e->frame_num = r->h264.FrameNum;
      e->pic_num = long_term ? r->h264.FrameNum
                   : r->h264.FrameNum > h->pic.frame_num
                      ? (int32_t)r->h264.FrameNum - (int32_t)max_frame_num
                      : r->h264.FrameNum;
      e->fields = V4L2_H264_FRAME_REF;
      e->top_field_order_cnt = r->h264.PicOrderCnt[0];
      e->bottom_field_order_cnt = r->h264.PicOrderCnt[1];
      e->flags = V4L2_H264_DPB_ENTRY_FLAG_VALID |
                 V4L2_H264_DPB_ENTRY_FLAG_ACTIVE |
                 (long_term ? V4L2_H264_DPB_ENTRY_FLAG_LONG_TERM : 0);
      refs[i].dpb_index = dpb_count++;
   }

   int dst_idx = hk_video_bind_dst(dev, x, d);
   if (dst_idx < 0)
      return false;

   const uint8_t *bits = hk_video_bitstream(d);
   if (!bits)
      return false;

   struct hk_video_slice *slices =
      calloc(d->slice_count, sizeof(struct hk_video_slice));
   if (!slices)
      return false;

   bool ok = true;
   bool p_frame = false, b_frame = false;
   for (unsigned i = 0; i < d->slice_count && ok; i++) {
      uint64_t start;
      size_t size;

      ok = hk_video_slice_range(d, i, &start, &size);
      if (!ok)
         break;

      slices[i].data = hk_h264_skip_start_code(bits + start, &size);
      /* A next start code's zero byte, left on a CAVLC slice, fails the AVD
       * until its watchdog's 2 s */
      while (size > 1 && !slices[i].data[size - 1])
         size--;
      slices[i].size = size;
      ok = hk_h264_parse_slice(slices[i].data, size, &h->sps, &h->pps,
                               &slices[i].h);
      if (!ok)
         mesa_loge("hk: video: slice %u of frame %u: a header the decoder "
                   "cannot take", i, h->pic.frame_num);

      p_frame |= slices[i].h.slice_type == 0;
      b_frame |= slices[i].h.slice_type == 1;
   }

   if (!ok) {
      free(slices);
      return false;
   }

   const struct hk_h264_slice *first = &slices[0].h;
   /* IdrPicFlag is nal_unit_type 5 (H.264 7.4.1.2.4), read from the slice
    * itself: dEQP-VK's H.264 decode leaves StdVideoDecodeH264PictureInfo's
    * IdrPicFlag 0 on every picture (vktVideoBaseDecodeUtils.cpp sets
    * is_intra, the field flags and is_reference only), and an IDR given to
    * the AVD as a non-IDR picture with an empty DPB never ends (its 2 s
    * watchdog). idr_pic_id from the same header. */
   const bool idr = first->nal_unit_type == 5;
   dp.nal_ref_idc = first->nal_ref_idc;
   dp.frame_num = h->pic.frame_num;
   dp.top_field_order_cnt = h->pic.PicOrderCnt[0];
   dp.bottom_field_order_cnt = h->pic.PicOrderCnt[1];
   dp.idr_pic_id = idr ? first->idr_pic_id : 0;
   dp.pic_order_cnt_lsb = first->pic_order_cnt_lsb;
   dp.delta_pic_order_cnt_bottom = first->delta_pic_order_cnt_bottom;
   dp.delta_pic_order_cnt0 = first->delta_pic_order_cnt[0];
   dp.delta_pic_order_cnt1 = first->delta_pic_order_cnt[1];
   dp.dec_ref_pic_marking_bit_size = first->dec_ref_pic_marking_bit_size;
   dp.pic_order_cnt_bit_size = first->pic_order_cnt_bit_size;
   dp.flags = (idr ? V4L2_H264_DECODE_PARAM_FLAG_IDR_PIC : 0) |
              (p_frame ? V4L2_H264_DECODE_PARAM_FLAG_PFRAME : 0) |
              (b_frame ? V4L2_H264_DECODE_PARAM_FLAG_BFRAME : 0);

   const struct timeval tv = hk_video_next_timestamp(s);
   const int32_t cur_poc = MIN2(h->pic.PicOrderCnt[0], h->pic.PicOrderCnt[1]);
   bool capture_queued = false;
   bool decoded = true;

   for (unsigned i = 0; i < d->slice_count && ok; i++) {
      const struct hk_video_slice *sl = &slices[i];
      const bool last = i + 1 == d->slice_count;
      unsigned out = i % s->output_count;
      struct v4l2_h264_reference list0[32], list1[32];
      struct v4l2_ctrl_h264_slice_params sp;

      hk_h264_ref_lists(&h->sps, &sl->h, refs, d->ref_count, h->pic.frame_num,
                        cur_poc, list0, list1);
      hk_h264_fill_slice_params(&sl->h, list0, list1, &sp);

      if (sl->size > s->output[out].size) {
         mesa_loge("hk: video: a %zu B slice for a %zu B buffer", sl->size,
                   s->output[out].size);
         ok = false;
         break;
      }
      memcpy(s->output[out].map, sl->data, sl->size);

      struct v4l2_ext_control c[] = {
         {.id = V4L2_CID_STATELESS_H264_SPS,
          .size = sizeof(h->v4l2_sps),
          .ptr = (void *)&h->v4l2_sps},
         {.id = V4L2_CID_STATELESS_H264_PPS,
          .size = sizeof(h->v4l2_pps),
          .ptr = (void *)&h->v4l2_pps},
         {.id = V4L2_CID_STATELESS_H264_SCALING_MATRIX,
          .size = sizeof(h->scaling),
          .ptr = (void *)&h->scaling},
         {.id = V4L2_CID_STATELESS_H264_DECODE_PARAMS,
          .size = sizeof(dp),
          .ptr = &dp},
         {.id = V4L2_CID_STATELESS_H264_SLICE_PARAMS,
          .size = sizeof(sp),
          .ptr = &sp},
         {.id = V4L2_CID_STATELESS_H264_PRED_WEIGHTS,
          .size = sizeof(sl->h.weights),
          .ptr = (void *)&sl->h.weights},
      };
      int err = hk_video_set_ctrls(dev, s, c, ARRAY_SIZE(c));
      if (err && err != EBUSY && !capture_queued) {
         free(slices);
         return false;
      }

      if (err || !hk_video_queue_output(dev, s, out, sl->size, tv, last)) {
         ok = false;
         break;
      }

      if (!capture_queued) {
         if (!hk_video_queue_capture(dev, s, dst_idx)) {
            ok = false;
            break;
         }
         capture_queued = true;
      }

      /* The next slice's controls wait until the job read this one's
       * (device_run reads the current values) */
      ok = hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, -1,
                                  &decoded);
   }

   ok = ok && hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                                     dst_idx, &decoded);

   free(slices);
   return hk_video_finish_picture(dev, s, d, dst_idx, tv, ok, decoded);
}

struct hk_video_hevc_slice {
   const uint8_t *data;
   size_t size;
   struct hk_hevc_slice h;
};

/* The set's entries in the V4L2 DPB; false if one is not a picture of it */
static bool
hk_video_hevc_set(const uint8_t *slots, const uint8_t *dpb_of_slot,
                  unsigned slot_count, uint8_t *out, unsigned *count)
{
   *count = 0;

   for (unsigned i = 0; i < STD_VIDEO_DECODE_H265_REF_PIC_SET_LIST_SIZE; i++) {
      if (slots[i] == STD_VIDEO_H265_NO_REFERENCE_PICTURE)
         break;

      if (slots[i] >= slot_count || dpb_of_slot[slots[i]] == 0xff) {
         mesa_loge("hk: video: a reference this session did not decode "
                   "(slot %u)", slots[i]);
         return false;
      }

      out[(*count)++] = dpb_of_slot[slots[i]];
   }

   return true;
}

/* The decoder takes a picture's slice segments in one job, their NAL units one
 * after the other */
static bool
hk_video_decode_h265(struct hk_device *dev, struct hk_video_exec *x,
                     const struct hk_video_decode *d)
{
   struct hk_video_session *s = x->session;
   const struct hk_video_h265 *h = d->h265;

   /* The V4L2 DPB: the references this session decoded, packed from 0. One it
    * did not is an error only where the picture's sets name it. */
   struct v4l2_ctrl_hevc_decode_params dp = {
      .pic_order_cnt_val = h->pic.PicOrderCntVal,
      .num_delta_pocs_of_ref_rps_idx = h->pic.NumDeltaPocsOfRefRpsIdx,
   };
   uint8_t dpb_of_slot[HK_VIDEO_MAX_REFS + 1];
   memset(dpb_of_slot, 0xff, sizeof(dpb_of_slot));

   for (unsigned i = 0; i < d->ref_count; i++) {
      const struct hk_video_ref *r = &d->refs[i];

      if (r->slot < 0 || r->slot >= (int)ARRAY_SIZE(dpb_of_slot) ||
          r->h265.flags.unused_for_reference)
         continue;

      if (!hk_video_check_picture(r->image, r->layer_ok, "reference"))
         return false;

      int idx = hk_video_find_reference(s, r->image, d->dst);
      if (idx < 0)
         continue;

      struct v4l2_hevc_dpb_entry *e = &dp.dpb[dp.num_active_dpb_entries];
      e->timestamp = s->capture[idx].ts;
      e->pic_order_cnt_val = r->h265.PicOrderCntVal;
      e->flags = r->h265.flags.used_for_long_term_reference
                    ? V4L2_HEVC_DPB_ENTRY_LONG_TERM_REFERENCE
                    : 0;
      dpb_of_slot[r->slot] = dp.num_active_dpb_entries++;
   }

   struct hk_hevc_ref_set set;
   if (!hk_video_hevc_set(h->pic.RefPicSetStCurrBefore, dpb_of_slot,
                          ARRAY_SIZE(dpb_of_slot), set.before, &set.num_before) ||
       !hk_video_hevc_set(h->pic.RefPicSetStCurrAfter, dpb_of_slot,
                          ARRAY_SIZE(dpb_of_slot), set.after, &set.num_after) ||
       !hk_video_hevc_set(h->pic.RefPicSetLtCurr, dpb_of_slot,
                          ARRAY_SIZE(dpb_of_slot), set.lt, &set.num_lt))
      return false;

   /* The set says which are long-term: FFmpeg leaves the flag of some unset */
   for (unsigned i = 0; i < set.num_lt; i++)
      dp.dpb[set.lt[i]].flags |= V4L2_HEVC_DPB_ENTRY_LONG_TERM_REFERENCE;

   dp.num_poc_st_curr_before = set.num_before;
   dp.num_poc_st_curr_after = set.num_after;
   dp.num_poc_lt_curr = set.num_lt;
   memcpy(dp.poc_st_curr_before, set.before, set.num_before);
   memcpy(dp.poc_st_curr_after, set.after, set.num_after);
   memcpy(dp.poc_lt_curr, set.lt, set.num_lt);

   int dst_idx = hk_video_bind_dst(dev, x, d);
   if (dst_idx < 0)
      return false;

   const uint8_t *bits = hk_video_bitstream(d);
   if (!bits)
      return false;

   const bool tiles = h->pps.flags.tiles_enabled_flag;
   const unsigned out = 0;
   struct hk_video_hevc_slice *slices = calloc(d->slice_count, sizeof(*slices));
   struct v4l2_ctrl_hevc_slice_params *params =
      calloc(d->slice_count, sizeof(*params));
   uint32_t entry[HK_HEVC_MAX_ENTRY] = {0};
   unsigned entry_count = 0;
   size_t total = 0;
   bool ok = slices && params && d->slice_count <= HK_HEVC_MAX_SLICES;

   for (unsigned i = 0; i < d->slice_count && ok; i++) {
      struct hk_video_hevc_slice *sl = &slices[i];
      uint8_t list0[HK_HEVC_MAX_REFS], list1[HK_HEVC_MAX_REFS];
      uint64_t start;
      size_t size;

      ok = hk_video_slice_range(d, i, &start, &size);
      if (!ok)
         break;

      sl->data = hk_hevc_skip_start_code(bits + start, &size);
      sl->size = hk_hevc_nal_size(sl->data, size);

      if (!hk_hevc_parse_slice(sl->data, sl->size, &h->sps, &h->pps,
                               set.num_before + set.num_after + set.num_lt,
                               h->pic.NumBitsForSTRefPicSetInSlice,
                               i ? &slices[i - 1].h : NULL, &sl->h) ||
          !hk_hevc_ref_lists(&sl->h, &set, list0, list1)) {
         mesa_loge("hk: video: slice segment %u of picture %d: a header the "
                   "decoder cannot take", i, h->pic.PicOrderCntVal);
         ok = false;
         break;
      }

      hk_hevc_fill_slice_params(&sl->h, sl->size, h->pic.PicOrderCntVal, tiles,
                                list0, list1, &params[i]);

      if (total + sl->size > s->output[out].size) {
         mesa_loge("hk: video: %zu B of slices for a %zu B buffer",
                   total + sl->size, s->output[out].size);
         ok = false;
         break;
      }
      memcpy((uint8_t *)s->output[out].map + total, sl->data, sl->size);
      total += sl->size;

      if (tiles) {
         if (entry_count + sl->h.num_entry_points > HK_HEVC_MAX_ENTRY) {
            mesa_loge("hk: video: over %u entry points", HK_HEVC_MAX_ENTRY);
            ok = false;
            break;
         }
         memcpy(entry + entry_count, sl->h.entry_point,
                sl->h.num_entry_points * sizeof(uint32_t));
         entry_count += sl->h.num_entry_points;
      }
   }

   if (!ok) {
      free(slices);
      free(params);
      return false;
   }

   /* From the slices' NAL units, as the H.264 decode has it and why */
   const unsigned nal = slices[0].h.nal_unit_type;
   dp.short_term_ref_pic_set_size = slices[0].h.st_rps_bits;
   dp.long_term_ref_pic_set_size = slices[0].h.lt_rps_bits;
   dp.flags = (nal >= 16 && nal <= 23 ? V4L2_HEVC_DECODE_PARAM_FLAG_IRAP_PIC : 0) |
              (nal == 19 || nal == 20 ? V4L2_HEVC_DECODE_PARAM_FLAG_IDR_PIC : 0) |
              (slices[0].h.no_output_of_prior_pics
                  ? V4L2_HEVC_DECODE_PARAM_FLAG_NO_OUTPUT_OF_PRIOR
                  : 0);

   const struct timeval tv = hk_video_next_timestamp(s);
   struct v4l2_ext_control c[] = {
      {.id = V4L2_CID_STATELESS_HEVC_SPS,
       .size = sizeof(h->v4l2_sps),
       .ptr = (void *)&h->v4l2_sps},
      {.id = V4L2_CID_STATELESS_HEVC_PPS,
       .size = sizeof(h->v4l2_pps),
       .ptr = (void *)&h->v4l2_pps},
      {.id = V4L2_CID_STATELESS_HEVC_SCALING_MATRIX,
       .size = sizeof(h->scaling),
       .ptr = (void *)&h->scaling},
      {.id = V4L2_CID_STATELESS_HEVC_DECODE_PARAMS,
       .size = sizeof(dp),
       .ptr = &dp},
      {.id = V4L2_CID_STATELESS_HEVC_SLICE_PARAMS,
       .size = d->slice_count * sizeof(*params),
       .ptr = params},
      {.id = V4L2_CID_STATELESS_HEVC_ENTRY_POINT_OFFSETS,
       .size = MAX2(entry_count, 1) * sizeof(uint32_t),
       .ptr = entry},
   };

   int err = hk_video_set_ctrls(dev, s, c, ARRAY_SIZE(c));
   bool decoded = true;
   ok = !err && hk_video_queue_output(dev, s, out, total, tv, true) &&
        hk_video_queue_capture(dev, s, dst_idx) &&
        hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, -1,
                               &decoded) &&
        hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                               dst_idx, &decoded);

   free(slices);
   free(params);
   if (err && err != EBUSY)
      return false;

   return hk_video_finish_picture(dev, s, d, dst_idx, tv, ok, decoded);
}

/* The decoded picture with film grain into the output. Both are left out of
 * the CPU's caches: a dirty line would later go over what the AVD wrote. */
static bool
hk_video_add_grain(struct hk_video_session *s, const struct hk_video_decode *d)
{
   const struct hk_video_av1 *a = d->av1;
   const struct hk_video_layout *l = &d->dst->video_layout;

   if (!hk_video_check_picture(a->grain_dst, a->grain_layer_ok, "output"))
      return false;

   if (a->grain_dst == d->dst ||
       !hk_video_same_pictures(&a->grain_dst->video_layout, l)) {
      mesa_loge("hk: video: the output with grain is not a picture of its own "
                "as the reference's");
      return false;
   }

   if (!s->grain)
      s->grain = hk_av1_grain_state_new();
   if (!s->grain)
      return false;

   uint8_t *src = agx_bo_map(d->dst->video_mem->bo);
   uint8_t *dst = agx_bo_map(a->grain_dst->video_mem->bo);
   const struct hk_av1_grain_image from = {
      .luma = src,
      .chroma = src + l->chroma_offset_B,
      .luma_pitch = l->pitch_B,
      .chroma_pitch = l->pitch_B,
   };
   const struct hk_av1_grain_image to = {
      .luma = dst,
      .chroma = dst + l->chroma_offset_B,
      .luma_pitch = l->pitch_B,
      .chroma_pitch = l->pitch_B,
   };

   hk_video_invalidate(d->dst);
   int ret = hk_av1_grain_apply(s->grain, &a->grain, &from, &to,
                                a->frame.upscaled_width,
                                a->frame.frame_height_minus_1 + 1);
   hk_video_invalidate(a->grain_dst);

   if (ret)
      mesa_loge("hk: video: no film grain was added");
   return !ret;
}

/* A frame in one job, its tiles one after the other */
static bool
hk_video_decode_av1(struct hk_device *dev, struct hk_video_exec *x,
                    const struct hk_video_decode *d)
{
   struct hk_video_session *s = x->session;
   const struct hk_video_av1 *a = d->av1;
   struct v4l2_ctrl_av1_frame frame = a->frame;
   const struct v4l2_ctrl_av1_film_grain grain = {0};
   const unsigned tiles = frame.tile_info.tile_cols * frame.tile_info.tile_rows;
   const bool intra = frame.frame_type == V4L2_AV1_KEY_FRAME ||
                      frame.frame_type == V4L2_AV1_INTRA_ONLY_FRAME;

   for (unsigned i = 0; i < V4L2_AV1_REFS_PER_FRAME; i++) {
      const struct hk_video_ref *r = NULL;

      frame.ref_frame_idx[i] = i;
      if (intra)
         continue;

      for (unsigned j = 0; j < d->ref_count && !r; j++) {
         if (a->slots[i] >= 0 && d->refs[j].slot == a->slots[i])
            r = &d->refs[j];
      }

      if (!r) {
         mesa_loge("hk: video: reference %u's slot %d has no picture", i,
                   a->slots[i]);
         return false;
      }

      if (!hk_video_check_picture(r->image, r->layer_ok, "reference"))
         return false;

      int idx = hk_video_find_reference(s, r->image, d->dst);
      if (idx < 0) {
         mesa_loge("hk: video: a reference this session did not decode");
         return false;
      }

      frame.reference_frame_ts[i] = s->capture[idx].ts;
      frame.order_hints[i + V4L2_AV1_REF_LAST_FRAME] =
         s->capture[idx].order_hint;
   }

   if (d->slice_count != tiles) {
      mesa_loge("hk: video: %u tiles for %u x %u", d->slice_count,
                frame.tile_info.tile_cols, frame.tile_info.tile_rows);
      return false;
   }

   int dst_idx = hk_video_bind_dst(dev, x, d);
   if (dst_idx < 0)
      return false;

   const uint8_t *bits = hk_video_bitstream(d);
   if (!bits)
      return false;

   const unsigned out = 0;
   struct v4l2_ctrl_av1_tile_group_entry *entries =
      calloc(tiles, sizeof(*entries));
   size_t total = 0;
   bool ok = entries != NULL;

   for (unsigned i = 0; i < tiles && ok; i++) {
      const uint64_t start = d->slice_offsets[i];
      const uint64_t size = a->sizes[i];

      if (start + size > d->src_range || total + size > s->output[out].size) {
         mesa_loge("hk: video: tile %u at %" PRIu64 "..%" PRIu64 " of %" PRIu64
                   " B", i, start, start + size, d->src_range);
         ok = false;
         break;
      }

      memcpy((uint8_t *)s->output[out].map + total, bits + start, size);
      entries[i] = (struct v4l2_ctrl_av1_tile_group_entry){
         .tile_offset = total,
         .tile_size = size,
         .tile_row = i / frame.tile_info.tile_cols,
         .tile_col = i % frame.tile_info.tile_cols,
      };
      total += size;
   }

   if (!ok) {
      free(entries);
      return false;
   }

   const struct timeval tv = hk_video_next_timestamp(s);
   struct v4l2_ext_control c[] = {
      {.id = V4L2_CID_STATELESS_AV1_SEQUENCE,
       .size = sizeof(a->sequence),
       .ptr = (void *)&a->sequence},
      {.id = V4L2_CID_STATELESS_AV1_FRAME,
       .size = sizeof(frame),
       .ptr = &frame},
      {.id = V4L2_CID_STATELESS_AV1_FILM_GRAIN,
       .size = sizeof(grain),
       .ptr = (void *)&grain},
      {.id = V4L2_CID_STATELESS_AV1_TILE_GROUP_ENTRY,
       .size = tiles * sizeof(*entries),
       .ptr = entries},
   };

   int err = hk_video_set_ctrls(dev, s, c, ARRAY_SIZE(c));
   bool decoded = true;
   ok = !err && hk_video_queue_output(dev, s, out, total, tv, true) &&
        hk_video_queue_capture(dev, s, dst_idx) &&
        hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, -1,
                               &decoded) &&
        hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                               dst_idx, &decoded);

   free(entries);
   if (err && err != EBUSY)
      return false;
   if (ok)
      s->capture[dst_idx].order_hint = frame.order_hint;

   decoded = hk_video_finish_picture(dev, s, d, dst_idx, tv, ok, decoded);
   return decoded && (!a->grain_dst || hk_video_add_grain(s, d));
}

/* A whole frame, its headers too, in one job. The kernel keeps the probability
 * contexts from frame to frame. */
static bool
hk_video_decode_vp9(struct hk_device *dev, struct hk_video_exec *x,
                    const struct hk_video_decode *d)
{
   struct hk_video_session *s = x->session;
   const struct hk_video_vp9 *v = d->vp9;
   struct v4l2_ctrl_vp9_frame frame = v->frame;
   struct v4l2_ctrl_vp9_compressed_hdr hdr;
   const bool intra = frame.flags & (V4L2_VP9_FRAME_FLAG_KEY_FRAME |
                                     V4L2_VP9_FRAME_FLAG_INTRA_ONLY);

   for (unsigned i = 0; i < ARRAY_SIZE(v->slots) && !intra; i++) {
      const struct hk_video_ref *r = NULL;

      for (unsigned j = 0; j < d->ref_count && !r; j++) {
         if (v->slots[i] >= 0 && d->refs[j].slot == v->slots[i])
            r = &d->refs[j];
      }

      if (!r) {
         mesa_loge("hk: video: reference %u's slot %d has no picture", i,
                   v->slots[i]);
         return false;
      }

      if (!hk_video_check_picture(r->image, r->layer_ok, "reference"))
         return false;

      int idx = hk_video_find_reference(s, r->image, d->dst);
      if (idx < 0) {
         mesa_loge("hk: video: a reference this session did not decode");
         return false;
      }

      const uint64_t ts = s->capture[idx].ts;
      switch (i) {
      case 0: frame.last_frame_ts = ts; break;
      case 1: frame.golden_frame_ts = ts; break;
      case 2: frame.alt_frame_ts = ts; break;
      }
   }

   const uint32_t uncompressed_B = v->compressed_offset - v->uncompressed_offset;
   const uint32_t compressed_B = v->tiles_offset - v->compressed_offset;

   if (v->compressed_offset <= v->uncompressed_offset ||
       v->tiles_offset <= v->compressed_offset ||
       v->tiles_offset >= d->src_range || uncompressed_B > UINT16_MAX ||
       compressed_B > UINT16_MAX) {
      mesa_loge("hk: video: a frame's headers at %u, %u, its tiles at %u of "
                "%" PRIu64 " B", v->uncompressed_offset, v->compressed_offset,
                v->tiles_offset, d->src_range);
      return false;
   }

   int dst_idx = hk_video_bind_dst(dev, x, d);
   if (dst_idx < 0)
      return false;

   const uint8_t *bits = hk_video_bitstream(d);
   if (!bits)
      return false;

   const unsigned out = 0;
   const size_t size = d->src_range - v->uncompressed_offset;
   if (size > s->output[out].size) {
      mesa_loge("hk: video: a frame of %zu B, %zu fit", size,
                s->output[out].size);
      return false;
   }

   /* Checked as copied: the client's buffer may change */
   uint8_t *copy = s->output[out].map;
   memcpy(copy, bits + v->uncompressed_offset, size);

   frame.uncompressed_header_size = uncompressed_B;
   frame.compressed_header_size = compressed_B;

   if (!hk_vp9_parse_compressed_header(copy + uncompressed_B, compressed_B,
                                       &frame, &hdr) ||
       !hk_vp9_check_tiles(copy + uncompressed_B + compressed_B,
                           size - uncompressed_B - compressed_B,
                           frame.tile_cols_log2, frame.tile_rows_log2)) {
      mesa_loge("hk: video: a damaged frame");
      return false;
   }

   const struct timeval tv = hk_video_next_timestamp(s);
   struct v4l2_ext_control c[] = {
      {.id = V4L2_CID_STATELESS_VP9_FRAME,
       .size = sizeof(frame),
       .ptr = &frame},
      {.id = V4L2_CID_STATELESS_VP9_COMPRESSED_HDR,
       .size = sizeof(hdr),
       .ptr = &hdr},
   };

   int err = hk_video_set_ctrls(dev, s, c, ARRAY_SIZE(c));
   if (err && err != EBUSY)
      return false;

   bool decoded = true;
   bool ok = !err && hk_video_queue_output(dev, s, out, size, tv, true) &&
             hk_video_queue_capture(dev, s, dst_idx) &&
             hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
                                    -1, &decoded) &&
             hk_video_finish_buffer(dev, s, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                                    dst_idx, &decoded);

   return hk_video_finish_picture(dev, s, d, dst_idx, tv, ok, decoded);
}

static bool
hk_video_decode(struct hk_device *dev, struct hk_video_exec *x,
                const struct hk_video_decode *d)
{
   struct hk_video_session *s = x->session;

   if (!d->have_params) {
      mesa_loge("hk: video: no parameters, or ones the decoder cannot take");
      return false;
   }

   /* VP9 lists no slices or tiles */
   if ((!d->slice_count && s->codec != HK_VIDEO_CODEC_VP9) ||
       !hk_video_check_picture(d->dst, d->dst_layer_ok, "destination"))
      return false;

   if (!hk_video_configure(dev, s, d)) {
      hk_video_unconfigure(dev, s);
      return false;
   }

   switch (s->codec) {
   case HK_VIDEO_CODEC_HEVC:
      return hk_video_decode_h265(dev, x, d);
   case HK_VIDEO_CODEC_AV1:
      return hk_video_decode_av1(dev, x, d);
   case HK_VIDEO_CODEC_VP9:
      return hk_video_decode_vp9(dev, x, d);
   default:
      return hk_video_decode_h264(dev, x, d);
   }
}

static void
hk_video_execute(struct hk_device *dev, struct hk_cmd_buffer *cmd)
{
   struct hk_video_exec x = {0};

   list_for_each_entry(struct hk_video_op, op, &cmd->video.ops, link) {
      switch (op->type) {
      case HK_VIDEO_OP_BEGIN:
         x.session = op->begin.session;
         x.begin = op;
         break;

      case HK_VIDEO_OP_DECODE:
         if (x.session) {
            bool ok = hk_video_decode(dev, &x, op->decode);
            hk_video_set_status(&x, ok);
         }
         break;

      case HK_VIDEO_OP_QUERY_RESET:
         for (uint32_t i = 0; i < op->query.count; i++)
            hk_query_pool_write_cpu(dev, op->query.pool, op->query.first + i,
                                    0, false);
         break;

      case HK_VIDEO_OP_QUERY_BEGIN:
         x.query_pool = op->query.pool;
         x.query = op->query.first;
         x.status = VK_QUERY_RESULT_STATUS_NOT_READY_KHR;
         break;

      case HK_VIDEO_OP_QUERY_END:
         hk_query_pool_write_cpu(dev, op->query.pool, op->query.first,
                                 x.status, true);
         x.query_pool = NULL;
         break;

      case HK_VIDEO_OP_EVENT:
         /* A release: the commands before it wrote on this thread */
         p_atomic_set(op->event.event->status, op->event.value);
         break;
      }
   }
}

VkResult
hk_video_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);
   struct hk_device *dev = hk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   VkResult result = vk_sync_wait_many(&dev->vk, submit->wait_count,
                                       submit->waits, VK_SYNC_WAIT_COMPLETE,
                                       UINT64_MAX);
   if (result != VK_SUCCESS)
      return vk_queue_set_lost(&queue->vk, "video: a wait failed");

   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      hk_video_execute(dev, cmd);
   }

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      result = vk_sync_signal(&dev->vk, submit->signals[i].sync,
                              submit->signals[i].signal_value);
      if (result != VK_SUCCESS)
         return vk_queue_set_lost(&queue->vk, "video: a signal failed");
   }

   return VK_SUCCESS;
}

/* The AVD writes memory past the CPU's caches: a line the CPU kept of a
 * picture (from its zeroing, or an earlier read) would read stale */
void
hk_video_invalidate(struct hk_image *image)
{
   if (!image->video || !image->video_mem)
      return;

   util_flush_inval_range(
      (uint8_t *)agx_bo_map(image->video_mem->bo) + image->video_offset,
      image->video_layout.size_B);
}
