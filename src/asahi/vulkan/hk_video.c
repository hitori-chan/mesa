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
#include "hk_video_h264.h"

#include "asahi/lib/agx_bo.h"
#include "util/cache_ops.h"
#include "util/list.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/ralloc.h"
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

   bool h264 = false;
   for (unsigned i = 0; ok && !h264; i++) {
      struct v4l2_fmtdesc desc = {
         .index = i,
         .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      };
      if (ops->ioctl(fd, VIDIOC_ENUM_FMT, &desc))
         break;
      h264 = desc.pixelformat == V4L2_PIX_FMT_H264_SLICE;
   }

   struct v4l2_frmsizeenum size = {
      .index = 0,
      .pixel_format = V4L2_PIX_FMT_H264_SLICE,
   };
   ok = ok && h264 && ops->ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &size) == 0 &&
        size.type != V4L2_FRMSIZE_TYPE_DISCRETE;

   if (ok) {
      v->min_width = size.stepwise.min_width;
      v->min_height = size.stepwise.min_height;
      v->max_width = size.stepwise.max_width;
      v->max_height = size.stepwise.max_height;
      v->step_width = MAX2(size.stepwise.step_width, 1);
      v->step_height = MAX2(size.stepwise.step_height, 1);
      snprintf(v->path, sizeof(v->path), "%s", path);
   }

   ops->close(fd);
   return ok;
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

static bool
hk_video_node_layout(const struct hk_video_node *v, uint32_t width,
                     uint32_t height, struct hk_video_layout *l)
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
         .pixelformat = V4L2_PIX_FMT_H264_SLICE,
         .num_planes = 1,
      },
   };
   struct v4l2_format cap = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};

   bool ok = ops->ioctl(fd, VIDIOC_S_FMT, &out) == 0 &&
             ops->ioctl(fd, VIDIOC_G_FMT, &cap) == 0 &&
             cap.fmt.pix_mp.pixelformat == V4L2_PIX_FMT_NV12 &&
             cap.fmt.pix_mp.num_planes == 1;

   if (ok) {
      *l = (struct hk_video_layout){
         .width = width,
         .height = height,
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

bool
hk_video_get_layout(struct hk_physical_device *pdev, uint32_t width,
                    uint32_t height, struct hk_video_layout *layout)
{
   struct hk_video_node *v = &pdev->video;
   bool found = false;

   if (!v->present)
      return false;

   simple_mtx_lock(&v->layout_lock);
   for (unsigned i = 0; i < HK_VIDEO_LAYOUT_CACHE && !found; i++) {
      if (v->layouts[i].size_B && v->layouts[i].width == width &&
          v->layouts[i].height == height) {
         *layout = v->layouts[i];
         found = true;
      }
   }

   if (!found && hk_video_node_layout(v, width, height, layout)) {
      v->layouts[v->layout_next] = *layout;
      v->layout_next = (v->layout_next + 1) % HK_VIDEO_LAYOUT_CACHE;
      found = true;
   }
   simple_mtx_unlock(&v->layout_lock);

   if (!found)
      mesa_loge("hk: video: no CAPTURE format for %ux%u on %s", width, height,
                v->path);

   return found;
}

/* --- capabilities ------------------------------------------------------- */

static VkResult
hk_video_check_profile(const VkVideoProfileInfoKHR *profile)
{
   if (profile->videoCodecOperation != VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   const VkVideoDecodeH264ProfileInfoKHR *h264 =
      vk_find_struct_const(profile->pNext, VIDEO_DECODE_H264_PROFILE_INFO_KHR);
   if (!h264)
      return VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR;

   switch (h264->stdProfileIdc) {
   case STD_VIDEO_H264_PROFILE_IDC_BASELINE:
   case STD_VIDEO_H264_PROFILE_IDC_MAIN:
   case STD_VIDEO_H264_PROFILE_IDC_HIGH:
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

   if (profile->chromaSubsampling != VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR ||
       profile->lumaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR ||
       profile->chromaBitDepth != VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR)
      return VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR;

   return VK_SUCCESS;
}

VkResult
hk_video_check_profile_list(const void *pnext)
{
   const VkVideoProfileListInfoKHR *list =
      vk_find_struct_const(pnext, VIDEO_PROFILE_LIST_INFO_KHR);

   for (unsigned i = 0; list && i < list->profileCount; i++) {
      VkResult result = hk_video_check_profile(&list->pProfiles[i]);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPhysicalDeviceVideoCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                         const VkVideoProfileInfoKHR *pVideoProfile,
                                         VkVideoCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   const struct hk_video_node *v = &pdev->video;

   VkResult result = hk_video_check_profile(pVideoProfile);
   if (result != VK_SUCCESS)
      return result;

   pCapabilities->flags = VK_VIDEO_CAPABILITY_SEPARATE_REFERENCE_IMAGES_BIT_KHR;

   /* The bitstream is copied by the CPU into the node's OUTPUT buffers */
   pCapabilities->minBitstreamBufferOffsetAlignment = 1;
   pCapabilities->minBitstreamBufferSizeAlignment = 1;
   pCapabilities->pictureAccessGranularity = (VkExtent2D){16, 16};
   pCapabilities->minCodedExtent = (VkExtent2D){v->min_width, v->min_height};
   pCapabilities->maxCodedExtent = (VkExtent2D){v->max_width, v->max_height};
   pCapabilities->maxDpbSlots = 17;
   pCapabilities->maxActiveReferencePictures = 16;
   snprintf(pCapabilities->stdHeaderVersion.extensionName,
            sizeof(pCapabilities->stdHeaderVersion.extensionName), "%s",
            VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME);
   pCapabilities->stdHeaderVersion.specVersion =
      VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION;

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
         /* The node's V4L2_CID_MPEG_VIDEO_H264_LEVEL maximum */
         h264->maxLevelIdc = STD_VIDEO_H264_LEVEL_IDC_5_1;
         h264->fieldOffsetGranularity = (VkOffset2D){0, 0};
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

   VkResult result = hk_video_check_profile_list(pVideoFormatInfo->pNext);
   if (result != VK_SUCCESS)
      return result;

   vk_outarray_append_typed(VkVideoFormatPropertiesKHR, &out, p) {
      p->format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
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
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateVideoSessionKHR(VkDevice _device,
                         const VkVideoSessionCreateInfoKHR *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkVideoSessionKHR *pVideoSession)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   VkResult result = hk_video_check_profile(pCreateInfo->pVideoProfile);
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
   StdVideoDecodeH264ReferenceInfo std;
};

struct hk_video_decode {
   struct hk_buffer *src;
   uint64_t src_offset, src_range;

   struct hk_image *dst;
   bool dst_layer_ok;

   StdVideoDecodeH264PictureInfo pic;
   uint32_t slice_count;
   uint32_t *slice_offsets;

   /* What the parse reads, without the pointers */
   StdVideoH264SequenceParameterSet sps;
   StdVideoH264PictureParameterSet pps;
   bool have_params;

   struct v4l2_ctrl_h264_sps v4l2_sps;
   struct v4l2_ctrl_h264_pps v4l2_pps;
   struct v4l2_ctrl_h264_scaling_matrix scaling;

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

static void
hk_video_strip_sps(StdVideoH264SequenceParameterSet *sps)
{
   sps->pOffsetForRefFrame = NULL;
   sps->pScalingLists = NULL;
   sps->pSequenceParameterSetVui = NULL;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDecodeVideoKHR(VkCommandBuffer commandBuffer,
                     const VkVideoDecodeInfoKHR *pDecodeInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_buffer, src, pDecodeInfo->srcBuffer);

   const VkVideoDecodeH264PictureInfoKHR *h264 =
      vk_find_struct_const(pDecodeInfo->pNext, VIDEO_DECODE_H264_PICTURE_INFO_KHR);
   if (!h264 || !cmd->video.session)
      return;

   struct hk_video_op *op = hk_video_add_op(cmd, HK_VIDEO_OP_DECODE);
   if (!op)
      return;

   struct hk_video_decode *d = rzalloc(cmd->video.ctx, struct hk_video_decode);
   uint32_t *offsets = ralloc_array(cmd->video.ctx, uint32_t, h264->sliceCount);
   if (!d || (!offsets && h264->sliceCount)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   op->decode = d;
   d->src = src;
   d->src_offset = pDecodeInfo->srcBufferOffset;
   d->src_range = pDecodeInfo->srcBufferRange;
   d->dst = hk_video_picture(&pDecodeInfo->dstPictureResource, &d->dst_layer_ok);
   d->pic = *h264->pStdPictureInfo;
   d->slice_count = h264->sliceCount;
   d->slice_offsets = offsets;
   memcpy(offsets, h264->pSliceOffsets, h264->sliceCount * sizeof(uint32_t));

   /* The parameters are what the session parameters hold now: the command
    * buffer takes them as recorded */
   const StdVideoH264SequenceParameterSet *sps = NULL;
   const StdVideoH264PictureParameterSet *pps = NULL;
   if (cmd->video.params ||
       (cmd->video.session->vk.flags &
        VK_VIDEO_SESSION_CREATE_INLINE_SESSION_PARAMETERS_BIT_KHR))
      vk_video_get_h264_parameters(&cmd->video.session->vk, cmd->video.params,
                                   pDecodeInfo, h264, &sps, &pps);

   if (sps && pps) {
      StdVideoH264ScalingLists lists;
      bool scaling = sps->flags.seq_scaling_matrix_present_flag ||
                     pps->flags.pic_scaling_matrix_present_flag;

      d->have_params = true;
      d->sps = *sps;
      d->pps = *pps;
      hk_video_strip_sps(&d->sps);
      d->pps.pScalingLists = NULL;

      hk_h264_fill_sps(sps, &d->v4l2_sps);
      hk_h264_fill_pps(pps, scaling, &d->v4l2_pps);
      if (scaling) {
         vk_video_derive_h264_scaling_list(sps, pps, &lists);
         hk_h264_fill_scaling(&lists, &d->scaling);
      }
   }

   for (unsigned i = 0; i < pDecodeInfo->referenceSlotCount &&
                        d->ref_count < HK_VIDEO_MAX_REFS;
        i++) {
      const VkVideoReferenceSlotInfoKHR *slot = &pDecodeInfo->pReferenceSlots[i];
      const VkVideoDecodeH264DpbSlotInfoKHR *info =
         vk_find_struct_const(slot->pNext, VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR);

      if (!info || !slot->pPictureResource)
         continue;

      struct hk_video_ref *ref = &d->refs[d->ref_count++];
      ref->image = hk_video_picture(slot->pPictureResource, &ref->layer_ok);
      ref->std = *info->pStdReferenceInfo;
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

static bool
hk_video_configure(struct hk_device *dev, struct hk_video_session *s,
                   const struct hk_video_layout *layout,
                   const struct v4l2_ctrl_h264_sps *sps)
{
   const struct hk_v4l2_ops *ops = hk_device_physical(dev)->video.ops;

   if (s->streaming && !memcmp(&s->layout, layout, sizeof(*layout)))
      return true;

   /* A new picture size: the references go with the buffers, as at an IDR
    * picture, where a size can change */
   hk_video_unconfigure(dev, s);

   struct v4l2_format out = {
      .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
      .fmt.pix_mp = {
         .width = layout->width,
         .height = layout->height,
         .pixelformat = V4L2_PIX_FMT_H264_SLICE,
         .num_planes = 1,
         /* A slice is under a raw picture's size */
         .plane_fmt[0].sizeimage =
            MAX2(align(layout->width * layout->height * 3 / 2, 4096), 1 << 20),
      },
   };
   if (hk_video_ioctl(dev, s->fd, VIDIOC_S_FMT, &out, "S_FMT OUTPUT"))
      return false;
   s->output_size_B = out.fmt.pix_mp.plane_fmt[0].sizeimage;

   /* The SPS picks the CAPTURE format (avd_s_ctrl), and the codec sizes its
    * buffers from it at STREAMON (avd_h264_start) */
   struct v4l2_ext_control ctrl = {
      .id = V4L2_CID_STATELESS_H264_SPS,
      .size = sizeof(*sps),
      .ptr = (void *)sps,
   };
   struct v4l2_ext_controls ctrls = {
      .which = V4L2_CTRL_WHICH_CUR_VAL,
      .count = 1,
      .controls = &ctrl,
   };
   if (hk_video_ioctl(dev, s->fd, VIDIOC_S_EXT_CTRLS, &ctrls, "SPS"))
      return false;

   struct v4l2_format cap = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE};
   if (hk_video_ioctl(dev, s->fd, VIDIOC_G_FMT, &cap, "G_FMT CAPTURE"))
      return false;

   if (cap.fmt.pix_mp.pixelformat != V4L2_PIX_FMT_NV12 ||
       cap.fmt.pix_mp.plane_fmt[0].bytesperline != layout->pitch_B ||
       cap.fmt.pix_mp.height != layout->fmt_height ||
       cap.fmt.pix_mp.plane_fmt[0].sizeimage != layout->size_B) {
      mesa_loge("hk: video: the CAPTURE format (%.4s, %u B rows, %u rows, "
                "%u B) is not the image's (%u B rows, %u rows, %" PRIu64 " B)",
                (const char *)&cap.fmt.pix_mp.pixelformat,
                cap.fmt.pix_mp.plane_fmt[0].bytesperline,
                cap.fmt.pix_mp.height, cap.fmt.pix_mp.plane_fmt[0].sizeimage,
                layout->pitch_B, layout->fmt_height, layout->size_B);
      return false;
   }

   struct v4l2_requestbuffers req = {
      .count = HK_VIDEO_MAX_CAPTURE,
      .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
      .memory = V4L2_MEMORY_DMABUF,
   };
   if (hk_video_ioctl(dev, s->fd, VIDIOC_REQBUFS, &req, "REQBUFS CAPTURE"))
      return false;
   s->capture_count = MIN2(req.count, HK_VIDEO_MAX_CAPTURE);

   req = (struct v4l2_requestbuffers){
      .count = HK_VIDEO_OUTPUT_BUFFERS,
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
   type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   if (hk_video_ioctl(dev, s->fd, VIDIOC_STREAMON, &type, "STREAMON CAPTURE"))
      return false;

   s->streaming = true;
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

   /* The node takes the dma-buf from its start, and the decoder writes the
    * motion vectors at its end (avd_plane_end): the picture owns its memory */
   if (image->video_offset != 0 ||
       image->video_mem->vk.size > align64(image->video_layout.size_B, 16384)) {
      mesa_loge("hk: video: the %s shares its memory (offset %" PRIu64
                ", %" PRIu64 " B for a %" PRIu64 " B picture)",
                what, image->video_offset, image->video_mem->vk.size,
                image->video_layout.size_B);
      return false;
   }

   return true;
}

static bool
hk_video_decode_h264(struct hk_device *dev, struct hk_video_exec *x,
                     const struct hk_video_decode *d)
{
   struct hk_video_session *s = x->session;

   if (!d->have_params) {
      mesa_loge("hk: video: no SPS %u or PPS %u", d->pic.seq_parameter_set_id,
                d->pic.pic_parameter_set_id);
      return false;
   }

   if (!hk_video_check_picture(d->dst, d->dst_layer_ok, "destination"))
      return false;

   if (!hk_video_configure(dev, s, &d->dst->video_layout, &d->v4l2_sps)) {
      hk_video_unconfigure(dev, s);
      return false;
   }

   /* The pictures this decode and the DPB slots hold stay bound */
   struct agx_bo *keep[2 * HK_VIDEO_MAX_REFS + 2];
   unsigned keep_count = 0;
   if (x->begin) {
      for (unsigned i = 0; i < x->begin->begin.active_count; i++)
         keep[keep_count++] = x->begin->begin.active[i];
   }
   for (unsigned i = 0; i < d->ref_count; i++)
      keep[keep_count++] = hk_video_picture_bo(d->refs[i].image);

   /* The V4L2 DPB: the references, packed from 0 (the AVD numbers them in
    * this order, avd-h264.c stream_refs) */
   struct v4l2_ctrl_h264_decode_params dp = {0};
   struct hk_h264_ref refs[HK_VIDEO_MAX_REFS];
   unsigned dpb_count = 0;
   const uint32_t max_frame_num = 1u << (d->sps.log2_max_frame_num_minus4 + 4);

   for (unsigned i = 0; i < d->ref_count; i++) {
      const struct hk_video_ref *r = &d->refs[i];
      bool long_term = r->std.flags.used_for_long_term_reference;

      refs[i] = (struct hk_h264_ref){
         .dpb_index = 0,
         .long_term = long_term,
         .frame_num = r->std.FrameNum,
         .poc = MIN2(r->std.PicOrderCnt[0], r->std.PicOrderCnt[1]),
      };

      /* A frame inferred for a gap in frame_num holds a place in the lists
       * but no picture: no slice predicts from it */
      if (r->std.flags.is_non_existing)
         continue;

      if (!hk_video_check_picture(r->image, r->layer_ok, "reference"))
         return false;

      int idx = hk_video_find_capture(s, hk_video_picture_bo(r->image));
      if (idx < 0 || !s->capture[idx].ts) {
         mesa_loge("hk: video: a reference this session did not decode");
         return false;
      }

      struct v4l2_h264_dpb_entry *e = &dp.dpb[dpb_count];
      e->reference_ts = s->capture[idx].ts;
      e->frame_num = r->std.FrameNum;
      e->pic_num = long_term ? r->std.FrameNum
                   : r->std.FrameNum > d->pic.frame_num
                      ? (int32_t)r->std.FrameNum - (int32_t)max_frame_num
                      : r->std.FrameNum;
      e->fields = V4L2_H264_FRAME_REF;
      e->top_field_order_cnt = r->std.PicOrderCnt[0];
      e->bottom_field_order_cnt = r->std.PicOrderCnt[1];
      e->flags = V4L2_H264_DPB_ENTRY_FLAG_VALID |
                 V4L2_H264_DPB_ENTRY_FLAG_ACTIVE |
                 (long_term ? V4L2_H264_DPB_ENTRY_FLAG_LONG_TERM : 0);
      refs[i].dpb_index = dpb_count++;
   }

   int dst_idx = hk_video_bind_capture(dev, s, hk_video_picture_bo(d->dst),
                                       keep, keep_count);
   if (dst_idx < 0)
      return false;

   /* The bitstream, read on the CPU after the submit's waits */
   if (!d->src->mem) {
      mesa_loge("hk: video: the bitstream buffer has no memory");
      return false;
   }

   const uint8_t *bits = (const uint8_t *)agx_bo_map(d->src->mem->bo) +
                         d->src->mem_offset + d->src_offset;
   if (d->src->mem_offset + d->src_offset + d->src_range >
       d->src->mem->bo->size) {
      mesa_loge("hk: video: the bitstream range is past its memory");
      return false;
   }

   if (!d->slice_count)
      return false;

   struct hk_video_slice *slices =
      calloc(d->slice_count, sizeof(struct hk_video_slice));
   if (!slices)
      return false;

   bool ok = true;
   bool p_frame = false, b_frame = false;
   for (unsigned i = 0; i < d->slice_count && ok; i++) {
      uint64_t start = d->slice_offsets[i];
      uint64_t end = i + 1 < d->slice_count ? d->slice_offsets[i + 1]
                                            : d->src_range;
      if (start >= end || end > d->src_range) {
         mesa_loge("hk: video: slice %u at %" PRIu64 "..%" PRIu64
                   " of %" PRIu64 " B", i, start, end, d->src_range);
         ok = false;
         break;
      }

      size_t size = end - start;
      slices[i].data = hk_h264_skip_start_code(bits + start, &size);
      slices[i].size = size;
      ok = hk_h264_parse_slice(slices[i].data, size, &d->sps, &d->pps,
                               &slices[i].h);
      if (!ok)
         mesa_loge("hk: video: slice %u of frame %u: a header the decoder "
                   "cannot take", i, d->pic.frame_num);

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
   dp.frame_num = d->pic.frame_num;
   dp.top_field_order_cnt = d->pic.PicOrderCnt[0];
   dp.bottom_field_order_cnt = d->pic.PicOrderCnt[1];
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

   /* Every slice of the picture carries its timestamp, and the CAPTURE
    * buffer takes it: the next pictures find this one by it */
   uint64_t ts_us = ++s->next_ts;
   struct timeval tv = {
      .tv_sec = ts_us / 1000000,
      .tv_usec = ts_us % 1000000,
   };
   const int32_t cur_poc = MIN2(d->pic.PicOrderCnt[0], d->pic.PicOrderCnt[1]);
   bool capture_queued = false;
   bool decoded = true;

   for (unsigned i = 0; i < d->slice_count && ok; i++) {
      const struct hk_video_slice *sl = &slices[i];
      const bool last = i + 1 == d->slice_count;
      unsigned out = i % s->output_count;
      struct v4l2_h264_reference list0[32], list1[32];
      struct v4l2_ctrl_h264_slice_params sp;

      hk_h264_ref_lists(&d->sps, &sl->h, refs, d->ref_count, d->pic.frame_num,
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
          .size = sizeof(d->v4l2_sps),
          .ptr = (void *)&d->v4l2_sps},
         {.id = V4L2_CID_STATELESS_H264_PPS,
          .size = sizeof(d->v4l2_pps),
          .ptr = (void *)&d->v4l2_pps},
         {.id = V4L2_CID_STATELESS_H264_SCALING_MATRIX,
          .size = sizeof(d->scaling),
          .ptr = (void *)&d->scaling},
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
      struct v4l2_ext_controls ctrls = {
         .which = V4L2_CTRL_WHICH_CUR_VAL,
         .count = ARRAY_SIZE(c),
         .controls = c,
      };
      if (hk_video_ioctl(dev, s->fd, VIDIOC_S_EXT_CTRLS, &ctrls, "controls")) {
         ok = false;
         break;
      }

      struct v4l2_plane plane = {.bytesused = sl->size};
      struct v4l2_buffer buf = {
         .index = out,
         .type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
         .memory = V4L2_MEMORY_MMAP,
         .timestamp = tv,
         .length = 1,
         .m.planes = &plane,
         .flags = last ? 0 : V4L2_BUF_FLAG_M2M_HOLD_CAPTURE_BUF,
      };
      if (hk_video_ioctl(dev, s->fd, VIDIOC_QBUF, &buf, "QBUF OUTPUT")) {
         ok = false;
         break;
      }

      if (!capture_queued) {
         struct hk_video_capture *cap = &s->capture[dst_idx];
         struct v4l2_plane cplane = {
            .m.fd = cap->fd,
            .length = cap->bo->size,
         };
         struct v4l2_buffer cbuf = {
            .index = dst_idx,
            .type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
            .memory = V4L2_MEMORY_DMABUF,
            .length = 1,
            .m.planes = &cplane,
         };
         if (hk_video_ioctl(dev, s->fd, VIDIOC_QBUF, &cbuf, "QBUF CAPTURE")) {
            ok = false;
            break;
         }
         capture_queued = true;
      }

      /* The next slice's controls wait until the job read this one's
       * (device_run reads the current values) */
      uint32_t flags = 0;
      if (hk_video_dqbuf(dev, s, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE, &flags) < 0) {
         ok = false;
         break;
      }
      decoded &= !(flags & V4L2_BUF_FLAG_ERROR);
   }

   if (ok) {
      uint32_t flags = 0;
      int idx = hk_video_dqbuf(dev, s, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                               &flags);
      ok = idx == dst_idx;
      decoded &= ok && !(flags & V4L2_BUF_FLAG_ERROR);
   }

   free(slices);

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
            bool ok = hk_video_decode_h264(dev, &x, op->decode);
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
         *op->event.event->status = op->event.value;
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
