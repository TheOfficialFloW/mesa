/*
 * Mesa 3-D graphics library
 *
 * Copyright © 2021, Google Inc.
 * Copyright (C) 2023 Roman Stratiienko (r.stratiienko@gmail.com)
 * SPDX-License-Identifier: MIT
 */

#include "u_gralloc_internal.h"

#include <hardware/gralloc.h>
#include <errno.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/log.h"

/* Defined in AIDL PixelFormat and frameworks/native PixelFormat.h, but absent
 * from legacy hardware/gralloc.h headers.
 */
#define HAL_PIXEL_FORMAT_R_8 0x38

enum chroma_order {
   YCbCr,
   YCrCb,
};

struct droid_yuv_format {
   /* Lookup keys */
   int native;                     /* HAL_PIXEL_FORMAT_ */
   enum chroma_order chroma_order; /* chroma order is {Cb, Cr} or {Cr, Cb} */
   int chroma_step; /* Distance in bytes between subsequent chroma pixels. */

   /* Result */
   int fourcc; /* DRM_FORMAT_ */
};

/* The following table is used to look up a DRI image FourCC based
 * on native format and information contained in android_ycbcr struct. */
static const struct droid_yuv_format droid_yuv_formats[] = {
   /* Native format, YCrCb, Chroma step, DRI image FourCC */
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCbCr, 1, DRM_FORMAT_YUV420},
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCrCb, 1, DRM_FORMAT_YVU420},
   {HAL_PIXEL_FORMAT_YV12, YCrCb, 1, DRM_FORMAT_YVU420},
   /* HACK: See droid_create_image_from_prime_fds() and
    * https://issuetracker.google.com/32077885. */
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCbCr, 1, DRM_FORMAT_YUV420},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCrCb, 1, DRM_FORMAT_YVU420},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCrCb, 1, DRM_FORMAT_AYUV},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCrCb, 1, DRM_FORMAT_XYUV8888},
};

static int
get_fourcc_yuv(int native, enum chroma_order chroma_order, int chroma_step)
{
   for (int i = 0; i < ARRAY_SIZE(droid_yuv_formats); ++i)
      if (droid_yuv_formats[i].native == native &&
          droid_yuv_formats[i].chroma_order == chroma_order &&
          droid_yuv_formats[i].chroma_step == chroma_step)
         return droid_yuv_formats[i].fourcc;

   return -1;
}

bool
is_hal_format_yuv(int native)
{
   for (int i = 0; i < ARRAY_SIZE(droid_yuv_formats); ++i)
      if (droid_yuv_formats[i].native == native)
         return true;

   return false;
}

int
get_hal_format_bpp(int native)
{
   int bpp;

   switch (native) {
   case HAL_PIXEL_FORMAT_RGBA_FP16:
   case HAL_PIXEL_FORMAT_DEPTH_32F_STENCIL_8:
      bpp = 8;
      break;
   case HAL_PIXEL_FORMAT_RGBA_8888:
   case HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED:
      /*
       * HACK: Hardcode this to RGBX_8888 as per cros_gralloc hack.
       * TODO: Remove this once https://issuetracker.google.com/32077885 is
       * fixed.
       */
   case HAL_PIXEL_FORMAT_RGBX_8888:
   case HAL_PIXEL_FORMAT_BGRA_8888:
   case HAL_PIXEL_FORMAT_RGBA_1010102:
   case HAL_PIXEL_FORMAT_DEPTH_24:
   case HAL_PIXEL_FORMAT_DEPTH_24_STENCIL_8:
   case HAL_PIXEL_FORMAT_DEPTH_32F:
      bpp = 4;
      break;
   case HAL_PIXEL_FORMAT_RGB_565:
   case HAL_PIXEL_FORMAT_DEPTH_16:
      bpp = 2;
      break;
   case HAL_PIXEL_FORMAT_STENCIL_8:
   case HAL_PIXEL_FORMAT_R_8:
      bpp = 1;
      break;
   default:
      bpp = 0;
      break;
   }

   return bpp;
}

int
get_fourcc_from_hal_format(int native)
{
   switch (native) {
   case HAL_PIXEL_FORMAT_RGB_565:
      return DRM_FORMAT_RGB565;
   case HAL_PIXEL_FORMAT_BGRA_8888:
      return DRM_FORMAT_ARGB8888;
   case HAL_PIXEL_FORMAT_RGBA_8888:
      return DRM_FORMAT_ABGR8888;
   case HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED:
      /*
       * HACK: Hardcode this to RGBX_8888 as per cros_gralloc hack.
       * TODO: Remove this once https://issuetracker.google.com/32077885 is
       * fixed.
       */
   case HAL_PIXEL_FORMAT_RGBX_8888:
      return DRM_FORMAT_XBGR8888;
   case HAL_PIXEL_FORMAT_RGBA_FP16:
      return DRM_FORMAT_ABGR16161616F;
   case HAL_PIXEL_FORMAT_RGBA_1010102:
      return DRM_FORMAT_ABGR2101010;
   /* DRM has no fourcc for depth/stencil; map to size-equivalent single/
    * dual-channel placeholders so AHB import flows can proceed.  Drivers
    * resolve the real format from the VkImage create info, not from this
    * value.
    */
   case HAL_PIXEL_FORMAT_STENCIL_8:
   case HAL_PIXEL_FORMAT_R_8:
      return DRM_FORMAT_R8;
   case HAL_PIXEL_FORMAT_DEPTH_16:
      return DRM_FORMAT_R16;
   case HAL_PIXEL_FORMAT_DEPTH_24:
   case HAL_PIXEL_FORMAT_DEPTH_24_STENCIL_8:
   case HAL_PIXEL_FORMAT_DEPTH_32F:
      return DRM_FORMAT_RG1616;
   case HAL_PIXEL_FORMAT_DEPTH_32F_STENCIL_8:
      return DRM_FORMAT_ABGR16161616F;
   default:
      mesa_logw("unsupported native buffer format 0x%x", native);
   }
   return -1;
}

/* Fill the bufferinfo structure using the information from the
 * android_ycbcr struct. fds[] are not filled by this function.
 */
int
bufferinfo_from_ycbcr(const struct android_ycbcr *ycbcr,
                      struct u_gralloc_buffer_handle *hnd,
                      struct u_gralloc_buffer_basic_info *out)
{
   enum chroma_order chroma_order =
      ((size_t)ycbcr->cr < (size_t)ycbcr->cb) ? YCrCb : YCbCr;

   /* .chroma_step is the byte distance between the same chroma channel
    * values of subsequent pixels, assumed to be the same for Cb and Cr. */
   int drm_fourcc =
      get_fourcc_yuv(hnd->hal_format, chroma_order, ycbcr->chroma_step);

   if (drm_fourcc == -1) {
      mesa_logw("unsupported YUV format, native = %x, chroma_order = %s, "
                "chroma_step = %zu",
                hnd->hal_format, chroma_order == YCbCr ? "YCbCr" : "YCrCb",
                ycbcr->chroma_step);
      return -EINVAL;
   }

   out->drm_fourcc = drm_fourcc;

   out->num_planes = ycbcr->chroma_step == 2 ? 2 : 3;
   /* When lock_ycbcr's usage argument contains no SW_READ/WRITE flags
    * it will return the .y/.cb/.cr pointers based on a NULL pointer,
    * so they can be interpreted as offsets. */
   out->offsets[0] = (size_t)ycbcr->y;
   /* We assume here that all the planes are located in one DMA-buf. */
   if (chroma_order == YCrCb) {
      out->offsets[1] = (size_t)ycbcr->cr;
      out->offsets[2] = (size_t)ycbcr->cb;
   } else {
      out->offsets[1] = (size_t)ycbcr->cb;
      out->offsets[2] = (size_t)ycbcr->cr;
   }

   /* .ystride is the line length (in bytes) of the Y plane,
    * .cstride is the line length (in bytes) of any of the remaining
    * Cb/Cr/CbCr planes, assumed to be the same for Cb and Cr for fully
    * planar formats. */
   out->strides[0] = ycbcr->ystride;
   out->strides[1] = out->strides[2] = ycbcr->cstride;

   return 0;
}

/* Selectively copied from AIDL android.hardware.graphics.common Dataspace and
 * ChromaSiting, which are not released as VNDK headers from API level 35 on
 * and are unavailable in NDK stub builds.
 */
enum u_gralloc_dataspace {
   DATASPACE_STANDARD_MASK = 63u << 16,
   DATASPACE_STANDARD_BT709 = 1u << 16,
   DATASPACE_STANDARD_BT601_625 = 2u << 16,
   DATASPACE_STANDARD_BT601_625_UNADJUSTED = 3u << 16,
   DATASPACE_STANDARD_BT601_525 = 4u << 16,
   DATASPACE_STANDARD_BT601_525_UNADJUSTED = 5u << 16,
   DATASPACE_STANDARD_BT2020 = 6u << 16,
   DATASPACE_STANDARD_BT2020_CONSTANT_LUMINANCE = 7u << 16,
   DATASPACE_RANGE_MASK = 7u << 27,
   DATASPACE_RANGE_FULL = 1u << 27,
   DATASPACE_RANGE_LIMITED = 2u << 27,
};

enum u_gralloc_chroma_siting {
   CHROMA_SITING_NONE = 0,
   CHROMA_SITING_UNKNOWN = 1,
   CHROMA_SITING_INTERSTITIAL = 2,
   CHROMA_SITING_COSITED_HORIZONTAL = 3,
   CHROMA_SITING_COSITED_VERTICAL = 4,
   CHROMA_SITING_COSITED_BOTH = 5,
};

/* Translate AIDL Dataspace and standard ChromaSiting values into DRI color
 * info, defaulting to BT.601, narrow range, and 0.5 chroma siting when
 * unknown or unspecified (0).
 */
void
u_gralloc_fill_color_info(uint32_t dataspace,
                          int64_t chroma_siting,
                          struct u_gralloc_buffer_color_info *out)
{
   switch (dataspace & DATASPACE_STANDARD_MASK) {
   case DATASPACE_STANDARD_BT709:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC709;
      break;
   case DATASPACE_STANDARD_BT2020:
   case DATASPACE_STANDARD_BT2020_CONSTANT_LUMINANCE:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC2020;
      break;
   case DATASPACE_STANDARD_BT601_625:
   case DATASPACE_STANDARD_BT601_625_UNADJUSTED:
   case DATASPACE_STANDARD_BT601_525:
   case DATASPACE_STANDARD_BT601_525_UNADJUSTED:
   default:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC601;
      break;
   }

   switch (dataspace & DATASPACE_RANGE_MASK) {
   case DATASPACE_RANGE_FULL:
      out->sample_range = __DRI_YUV_FULL_RANGE;
      break;
   case DATASPACE_RANGE_LIMITED:
   default:
      out->sample_range = __DRI_YUV_NARROW_RANGE;
      break;
   }

   switch (chroma_siting) {
   case CHROMA_SITING_COSITED_HORIZONTAL:
      out->horizontal_siting = __DRI_YUV_CHROMA_SITING_0;
      out->vertical_siting = __DRI_YUV_CHROMA_SITING_0_5;
      break;
   case CHROMA_SITING_COSITED_VERTICAL:
      out->horizontal_siting = __DRI_YUV_CHROMA_SITING_0_5;
      out->vertical_siting = __DRI_YUV_CHROMA_SITING_0;
      break;
   case CHROMA_SITING_COSITED_BOTH:
      out->horizontal_siting = __DRI_YUV_CHROMA_SITING_0;
      out->vertical_siting = __DRI_YUV_CHROMA_SITING_0;
      break;
   case CHROMA_SITING_INTERSTITIAL:
   default:
      out->horizontal_siting = __DRI_YUV_CHROMA_SITING_0_5;
      out->vertical_siting = __DRI_YUV_CHROMA_SITING_0_5;
      break;
   }
}
