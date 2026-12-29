/*
 * Mesa 3-D graphics library
 *
 * Copyright (C) 2023 Roman Stratiienko (r.stratiienko@gmail.com)
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hardware/gralloc.h>
#include <hardware/gralloc1.h>

#include "drm-uapi/drm_fourcc.h"

#include "util/log.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_memory.h"

#include "u_gralloc_internal.h"

/* Using this gralloc is not recommended for new distributions. */

#ifdef HAS_FREEDRENO
typedef void *(*qcom_sphal_load_fn)(const char *filename, int flag);
typedef int (*qcom_get_buffer_layout_fn)(const native_handle_t *hnd,
                                         uint32_t *strides,
                                         uint32_t *offsets,
                                         uint32_t *num_planes);
typedef void (*qcom_get_drm_format_fn)(uint32_t hal_format,
                                       uint32_t flags,
                                       uint32_t *drm_fourcc,
                                       uint64_t *modifier);
typedef void (*qcom_get_colorspace_fn)(const native_handle_t *hnd,
                                       int *color_space);
typedef int (*qcom_get_metadata_fn)(const native_handle_t *hnd,
                                    int param_type,
                                    void *param);
struct qti_buffer_info {
   int32_t width;
   int32_t height;
   int32_t format;
   int32_t layer_count;
   uint64_t usage;
};
static_assert(sizeof(struct qti_buffer_info) == 24,
              "qti_buffer_info ABI size mismatch");

struct qti_plane_layout_info {
   uint32_t component;
   uint32_t h_subsampling;
   uint32_t v_subsampling;
   uint32_t offset;
   int32_t step;
   int32_t stride;
   int32_t stride_bytes;
   int32_t scanlines;
   uint32_t size;
};
static_assert(sizeof(struct qti_plane_layout_info) == 36,
              "qti_plane_layout_info ABI size mismatch");

typedef int (*qcom_get_yuv_plane_info_fn)(const native_handle_t *hnd,
                                          struct android_ycbcr *ycbcr);
typedef int (*qcom_get_yuv_plane_layout_fn)(const struct qti_buffer_info *info,
                                            int format,
                                            int aligned_w,
                                            int aligned_h,
                                            int flags,
                                            int *plane_count,
                                            struct qti_plane_layout_info *planes);

/* Vendor QTI metadata and private_handle_t layout constants (Android 13). */
#define QTI_HANDLE_MAGIC 0x676d736dU /* 'gmsm' */
#define QTI_META_INTERLACED 0x4
#define QTI_META_PIXEL_FORMAT 0x1000
#define QTI_HANDLE_FLAGS_OFFSET 0x18
#define QTI_HANDLE_WIDTH_OFFSET 0x1c
#define QTI_HANDLE_HEIGHT_OFFSET 0x20
#define QTI_HANDLE_UNALIGNED_W_OFFSET 0x24
#define QTI_HANDLE_UNALIGNED_H_OFFSET 0x28
#define QTI_HANDLE_FORMAT_OFFSET 0x2c
#define QTI_HANDLE_USAGE_OFFSET 0x40
#define QTI_HANDLE_BASE_OFFSET 0x54
#define QTI_HANDLE_MIN_BYTES (QTI_HANDLE_BASE_OFFSET + sizeof(uint64_t))
#define QTI_PRIV_FLAGS_UBWC_ALIGNED 0x08000000U
#define QTI_PLANE_COMP_META 0x80000000U
#define QTI_MAX_PLANE_LAYOUTS 8
#define QCOM_MOD_FLAG_COMPRESSED 0x1ULL
#define QCOM_MOD_FLAG_DX 0x2ULL
#define QCOM_MOD_FLAG_TIGHT 0x4ULL

enum qti_color_space {
   QTI_CS_ITU_R_601 = 0,
   QTI_CS_ITU_R_601_FR = 1,
   QTI_CS_ITU_R_709 = 2,
   QTI_CS_ITU_R_2020 = 3,
   QTI_CS_ITU_R_2020_FR = 4,
};

static util_once_flag qcom_utils_once = UTIL_ONCE_FLAG_INIT;
static qcom_get_buffer_layout_fn cached_get_buffer_layout = NULL;
static qcom_get_drm_format_fn cached_get_drm_format = NULL;
static qcom_get_colorspace_fn cached_get_colorspace = NULL;
static qcom_get_metadata_fn cached_get_metadata = NULL;
static qcom_get_yuv_plane_info_fn cached_get_yuv_plane_info = NULL;
static qcom_get_yuv_plane_layout_fn cached_get_yuv_plane_layout = NULL;

static void *
open_vendor_lib(qcom_sphal_load_fn sphal_load, const char *name)
{
   void *lib = NULL;
   if (sphal_load)
      lib = sphal_load(name, RTLD_NOW | RTLD_LOCAL);
   if (!lib)
      lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
   if (lib)
      return lib;

#if defined(__LP64__)
   static const char *const vendor_dirs[] = { "/odm/lib64", "/vendor/lib64" };
#else
   static const char *const vendor_dirs[] = { "/odm/lib", "/vendor/lib" };
#endif
   for (size_t idx = 0; idx < ARRAY_SIZE(vendor_dirs); idx++) {
      char path[256];
      int len = snprintf(path, sizeof(path), "%s/%s", vendor_dirs[idx], name);
      if (len < 0 || len >= (int)sizeof(path))
         continue;
      lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (lib)
         return lib;
   }
   return NULL;
}

/* Open libgrallocutils.so and libqdMetaData.so directly and keep them loaded
 * for the process lifetime so cached function pointers stay valid after
 * destroy() closes gralloc_module->dso.
 */
static void
load_qcom_grallocutils_once(void)
{
   qcom_sphal_load_fn sphal_load = NULL;
   void *vndk = dlopen("libvndksupport.so", RTLD_NOW | RTLD_LOCAL);
   if (vndk)
      sphal_load = (qcom_sphal_load_fn)dlsym(vndk, "android_load_sphal_library");

   void *utils_lib = open_vendor_lib(sphal_load, "libgrallocutils.so");
   if (utils_lib) {
      cached_get_buffer_layout = (qcom_get_buffer_layout_fn)dlsym(
         utils_lib, "_ZN7gralloc15GetBufferLayoutEP16private_handle_tPjS2_S2_");
      cached_get_drm_format = (qcom_get_drm_format_fn)dlsym(
         utils_lib, "_ZN7gralloc12GetDRMFormatEjjPjPm");
      cached_get_colorspace = (qcom_get_colorspace_fn)dlsym(
         utils_lib, "_ZN7gralloc25GetColorSpaceFromMetadataEP16private_handle_tPi");
      cached_get_yuv_plane_info = (qcom_get_yuv_plane_info_fn)dlsym(
         utils_lib, "_ZN7gralloc15GetYUVPlaneInfoEPK16private_handle_tP13android_ycbcr");
      cached_get_yuv_plane_layout = (qcom_get_yuv_plane_layout_fn)dlsym(
         utils_lib, "_ZN7gralloc15GetYUVPlaneInfoERKNS_10BufferInfoEiiiiPiPNS_15PlaneLayoutInfoE");
   }

   void *meta_lib = open_vendor_lib(sphal_load, "libqdMetaData.so");
   if (meta_lib)
      cached_get_metadata = (qcom_get_metadata_fn)dlsym(meta_lib, "getMetaData");

   if (vndk)
      dlclose(vndk);
}
#endif

struct qcom_gralloc {
   struct u_gralloc base;
   hw_module_t *gralloc_module;
   gralloc1_device_t *gralloc1_device;
   void *perform_handle;
   int (* perform)(void *dev, int op, ...);
   struct u_gralloc *fallback_gralloc;
   simple_mtx_t fallback_mtx;
   bool fallback_init_done;
#ifdef HAS_FREEDRENO
   qcom_get_buffer_layout_fn get_buffer_layout;
   qcom_get_drm_format_fn get_drm_format;
   qcom_get_colorspace_fn get_colorspace;
   qcom_get_metadata_fn get_metadata;
   qcom_get_yuv_plane_info_fn get_yuv_plane_info;
   qcom_get_yuv_plane_layout_fn get_yuv_plane_layout;
#endif
};

#define GRALLOC1_FUNCTION_PERFORM 0x00001000 /* QCOM gralloc-specific */

static const char qcom_gralloc_name[] = "Graphics Memory Allocator Module";
static const char qcom_gralloc_author[] = "The Android Open Source Project";

static const char caf_gralloc_name[] = "Graphics Memory Module";
static const char caf_gralloc_author[] = "Code Aurora Forum";

#define QCOM_GRALLOC_PROBE_WIDTH 1024
#define QCOM_GRALLOC_PROBE_FORMAT 1 /* HAL_PIXEL_FORMAT_RGBA_8888 */

#define GRALLOC_MODULE_PERFORM_GET_STRIDE 2
#define GRALLOC_MODULE_PERFORM_GET_YUV_PLANE_INFO 7
#define GRALLOC_MODULE_PERFORM_GET_UBWC_FLAG 9

static int
fallback_gralloc_get_yuv_info(struct u_gralloc *gralloc,
                              struct u_gralloc_buffer_handle *hnd,
                              struct u_gralloc_buffer_basic_info *out)
{
   struct qcom_gralloc *gr = (struct qcom_gralloc *)gralloc;
   struct android_ycbcr ycbcr;
   int ret;

   memset(&ycbcr, 0, sizeof(ycbcr));
   ret = gr->perform(gr->perform_handle,
                     GRALLOC_MODULE_PERFORM_GET_YUV_PLANE_INFO,
                     hnd->handle, &ycbcr);
   if (ret) {
      /* HACK: See native_window_buffer_get_buffer_info() and
       * https://issuetracker.google.com/32077885.*/
      if (hnd->hal_format == HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED)
         return -EAGAIN;

      mesa_logw("gralloc->lock_ycbcr failed: %d", ret);
      return -EINVAL;
   }

   ret = bufferinfo_from_ycbcr(&ycbcr, hnd, out);
   if (ret)
      return ret;

   out->fds[1] = out->fds[0] = hnd->handle->data[0];
   if (out->num_planes == 3)
      out->fds[2] = hnd->handle->data[0];

   return 0;
}

#ifdef HAS_FREEDRENO
static bool
is_qti_private_handle(const native_handle_t *handle)
{
   if (!handle || handle->numFds != 2 || handle->numInts < 0)
      return false;

   size_t total_bytes =
      sizeof(native_handle_t) +
      ((size_t)handle->numFds + (size_t)handle->numInts) * sizeof(int);
   if (total_bytes < QTI_HANDLE_MIN_BYTES)
      return false;

   return (uint32_t)handle->data[handle->numFds] == QTI_HANDLE_MAGIC;
}

static bool
qcom_resolve_yuv_from_ycbcr(struct qcom_gralloc *gr,
                            const native_handle_t *handle,
                            uint64_t base_addr,
                            uint32_t *out_fourcc,
                            uint32_t strides[4],
                            uint32_t offsets[4],
                            uint32_t *num_planes)
{
   if (!gr->get_yuv_plane_info)
      return false;

   struct android_ycbcr ycbcr;
   memset(&ycbcr, 0, sizeof(ycbcr));
   if (gr->get_yuv_plane_info(handle, &ycbcr) != 0)
      return false;
   if (ycbcr.ystride == 0 || ycbcr.cstride == 0)
      return false;
   if (ycbcr.chroma_step != 1 && ycbcr.chroma_step != 2)
      return false;

   uintptr_t y_ptr = (uintptr_t)ycbcr.y;
   uintptr_t cb_ptr = (uintptr_t)ycbcr.cb;
   uintptr_t cr_ptr = (uintptr_t)ycbcr.cr;
   if (y_ptr < base_addr || cb_ptr < base_addr || cr_ptr < base_addr)
      return false;

   bool cr_first = cr_ptr < cb_ptr;
   offsets[0] = (uint32_t)(y_ptr - base_addr);
   strides[0] = (uint32_t)ycbcr.ystride;
   strides[1] = (uint32_t)ycbcr.cstride;
   if (ycbcr.chroma_step == 2) {
      *out_fourcc = cr_first ? DRM_FORMAT_NV21 : DRM_FORMAT_NV12;
      offsets[1] = (uint32_t)((cr_first ? cr_ptr : cb_ptr) - base_addr);
      *num_planes = 2;
   } else {
      *out_fourcc = cr_first ? DRM_FORMAT_YVU420 : DRM_FORMAT_YUV420;
      offsets[1] = (uint32_t)((cr_first ? cr_ptr : cb_ptr) - base_addr);
      offsets[2] = (uint32_t)((cr_first ? cb_ptr : cr_ptr) - base_addr);
      strides[2] = (uint32_t)ycbcr.cstride;
      *num_planes = 3;
   }
   return true;
}

/* Query full QTI plane layouts and fold each UBWC metadata plane offset into
 * its matching data plane so each offset points at the start of the combined
 * meta+data region expected by fdl6_layout_image.
 */
static int
qcom_fill_ubwc_yuv_layout(struct qcom_gralloc *gr,
                          const native_handle_t *handle,
                          const struct qti_buffer_info *buf_info,
                          int32_t real_format,
                          int32_t aligned_w,
                          int32_t aligned_h,
                          uint32_t strides[4],
                          uint32_t offsets[4],
                          uint32_t *num_planes)
{
   if (!gr->get_yuv_plane_layout)
      return -ENOTSUP;

   int interlaced = 0;
   if (gr->get_metadata) {
      int meta_interlaced = 0;
      if (gr->get_metadata(handle, QTI_META_INTERLACED, &meta_interlaced) == 0)
         interlaced = meta_interlaced != 0 ? 1 : 0;
   }

   struct qti_plane_layout_info planes[QTI_MAX_PLANE_LAYOUTS];
   memset(planes, 0, sizeof(planes));
   int plane_count = 0;
   int ret = gr->get_yuv_plane_layout(buf_info, real_format, aligned_w,
                                      aligned_h, interlaced, &plane_count,
                                      planes);
   if (ret != 0 || plane_count <= 0 || plane_count > QTI_MAX_PLANE_LAYOUTS)
      return -EINVAL;

   struct qti_plane_layout_info data_planes[4];
   struct qti_plane_layout_info meta_planes[4];
   uint32_t num_data = 0;
   uint32_t num_meta = 0;
   for (int idx = 0; idx < plane_count; idx++) {
      if (planes[idx].component & QTI_PLANE_COMP_META) {
         if (num_meta >= ARRAY_SIZE(meta_planes))
            return -EINVAL;
         meta_planes[num_meta++] = planes[idx];
      } else {
         if (num_data >= ARRAY_SIZE(data_planes))
            return -EINVAL;
         data_planes[num_data++] = planes[idx];
      }
   }

   if (num_data == 0 || (num_meta > 0 && num_meta != num_data))
      return -EINVAL;

   bool meta_used[4] = { false };
   for (uint32_t data_idx = 0; data_idx < num_data; data_idx++) {
      uint32_t plane_offset = data_planes[data_idx].offset;
      if (data_planes[data_idx].stride_bytes <= 0)
         return -EINVAL;

      if (num_meta > 0) {
         int match = -1;
         for (uint32_t meta_idx = 0; meta_idx < num_meta; meta_idx++) {
            uint32_t base_comp =
               meta_planes[meta_idx].component & ~QTI_PLANE_COMP_META;
            if (!meta_used[meta_idx] &&
                base_comp == data_planes[data_idx].component) {
               match = (int)meta_idx;
               break;
            }
         }
         if (match < 0 || meta_planes[match].offset > plane_offset)
            return -EINVAL;
         plane_offset = meta_planes[match].offset;
         meta_used[match] = true;
      }

      offsets[data_idx] = plane_offset;
      strides[data_idx] = (uint32_t)data_planes[data_idx].stride_bytes;
   }

   *num_planes = num_data;
   return 0;
}

static int
qcom_get_buffer_info_utils(struct qcom_gralloc *gr,
                           struct u_gralloc_buffer_handle *hnd,
                           struct u_gralloc_buffer_basic_info *out)
{
   if (!gr->get_buffer_layout || !gr->get_drm_format ||
       !hnd || !is_qti_private_handle(hnd->handle)) {
      return -ENOTSUP;
   }

   const uint8_t *raw = (const uint8_t *)hnd->handle;
   uint32_t handle_flags = 0;
   int32_t aligned_w = 0;
   int32_t aligned_h = 0;
   int32_t unaligned_w = 0;
   int32_t unaligned_h = 0;
   int32_t real_format = 0;
   uint64_t usage = 0;
   uint64_t base_addr = 0;
   memcpy(&handle_flags, raw + QTI_HANDLE_FLAGS_OFFSET, sizeof(handle_flags));
   memcpy(&aligned_w, raw + QTI_HANDLE_WIDTH_OFFSET, sizeof(aligned_w));
   memcpy(&aligned_h, raw + QTI_HANDLE_HEIGHT_OFFSET, sizeof(aligned_h));
   memcpy(&unaligned_w, raw + QTI_HANDLE_UNALIGNED_W_OFFSET, sizeof(unaligned_w));
   memcpy(&unaligned_h, raw + QTI_HANDLE_UNALIGNED_H_OFFSET, sizeof(unaligned_h));
   memcpy(&real_format, raw + QTI_HANDLE_FORMAT_OFFSET, sizeof(real_format));
   memcpy(&usage, raw + QTI_HANDLE_USAGE_OFFSET, sizeof(usage));
   memcpy(&base_addr, raw + QTI_HANDLE_BASE_OFFSET, sizeof(base_addr));
   if (real_format == 0)
      real_format = hnd->hal_format;

   if (gr->get_metadata) {
      int32_t meta_format = 0;
      if (gr->get_metadata(hnd->handle, QTI_META_PIXEL_FORMAT, &meta_format) == 0 &&
          meta_format != 0) {
         real_format = meta_format;
      }
   }

   uint32_t drm_fourcc = 0;
   uint64_t modifier = 0;
   gr->get_drm_format((uint32_t)real_format, handle_flags, &drm_fourcc, &modifier);

   bool is_qcom_mod = (modifier >> 56) == DRM_FORMAT_MOD_VENDOR_QCOM;
   /* Reject packed 10-bit (TP10) buffers instead of misinterpreting as NV12. */
   if (is_qcom_mod && (modifier & QCOM_MOD_FLAG_TIGHT))
      return -EINVAL;

   /* QTI GetDRMFormat reports P010 as NV12 with the DX modifier bit set. */
   if (is_qcom_mod && drm_fourcc == DRM_FORMAT_NV12 &&
       (modifier & QCOM_MOD_FLAG_DX)) {
      drm_fourcc = DRM_FORMAT_P010;
   }

   uint32_t strides[4] = { 0 };
   uint32_t offsets[4] = { 0 };
   uint32_t num_planes = 0;
   bool from_ycbcr = false;

   /* GetDRMFormat returns 0 for formats such as RGBA_FP16 and YCbCr_420_888. */
   if (drm_fourcc == 0 &&
       real_format != HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED &&
       real_format != HAL_PIXEL_FORMAT_YCbCr_420_888) {
      int mapped = get_fourcc_from_hal_format(real_format);
      if (mapped != -1)
         drm_fourcc = (uint32_t)mapped;
   }
   if (drm_fourcc == 0) {
      from_ycbcr = qcom_resolve_yuv_from_ycbcr(gr, hnd->handle, base_addr,
                                               &drm_fourcc, strides, offsets,
                                               &num_planes);
   }
   if (drm_fourcc == 0 &&
       hnd->hal_format != HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED &&
       hnd->hal_format != HAL_PIXEL_FORMAT_YCbCr_420_888) {
      int mapped = get_fourcc_from_hal_format(hnd->hal_format);
      if (mapped != -1)
         drm_fourcc = (uint32_t)mapped;
   }
   if (drm_fourcc == 0)
      return -ENOTSUP;

   bool handle_ubwc = (handle_flags & QTI_PRIV_FLAGS_UBWC_ALIGNED) != 0;
   bool is_ubwc = handle_ubwc ||
                  modifier == DRM_FORMAT_MOD_QCOM_COMPRESSED ||
                  (is_qcom_mod && (modifier & QCOM_MOD_FLAG_COMPRESSED));
   out->modifier =
      is_ubwc ? DRM_FORMAT_MOD_QCOM_COMPRESSED : DRM_FORMAT_MOD_LINEAR;

   int bpp = get_hal_format_bpp(real_format);
   if (bpp <= 0)
      bpp = get_hal_format_bpp(hnd->hal_format);

   if (!from_ycbcr) {
      int ret = gr->get_buffer_layout(hnd->handle, strides, offsets, &num_planes);
      if (ret != 0 || num_planes == 0 || num_planes > 4) {
         if (bpp > 0 && hnd->pixel_stride > 0) {
            num_planes = 1;
            strides[0] = (uint32_t)(hnd->pixel_stride * bpp);
            offsets[0] = 0;
         } else {
            return -EINVAL;
         }
      }
   }

   /* GetBufferLayout returns unaligned width*bpp for single-plane RGB and
    * zeroes plane offsets on UBWC YUV buffers (while android_ycbcr returns
    * data offsets rather than metadata-start offsets).
    */
   if (num_planes == 1 && hnd->pixel_stride > 0) {
      if (bpp > 0)
         strides[0] = (uint32_t)(hnd->pixel_stride * bpp);
      offsets[0] = 0;
   } else if (is_ubwc && num_planes > 1 &&
              (offsets[1] == 0 || from_ycbcr || num_planes == 4)) {
      struct qti_buffer_info buf_info = {
         .width = unaligned_w,
         .height = unaligned_h,
         .format = real_format,
         .layer_count = 1,
         .usage = usage,
      };
      int ret = qcom_fill_ubwc_yuv_layout(gr, hnd->handle, &buf_info,
                                          real_format, aligned_w, aligned_h,
                                          strides, offsets, &num_planes);
      if (ret != 0)
         return ret;
   }

   out->drm_fourcc = drm_fourcc;
   out->num_planes = (int)num_planes;
   for (uint32_t idx = 0; idx < num_planes; idx++) {
      out->fds[idx] = hnd->handle->data[0];
      out->strides[idx] = (int)strides[idx];
      out->offsets[idx] = (int)offsets[idx];
   }

   return 0;
}

static int
get_buffer_color_info(struct u_gralloc *gralloc,
                      struct u_gralloc_buffer_handle *hnd,
                      struct u_gralloc_buffer_color_info *out)
{
   struct qcom_gralloc *gr = (struct qcom_gralloc *)gralloc;
   if (!gr->get_colorspace || !hnd || !is_qti_private_handle(hnd->handle))
      return -ENOTSUP;

   int cs = QTI_CS_ITU_R_601;
   gr->get_colorspace(hnd->handle, &cs);

   switch (cs) {
   case QTI_CS_ITU_R_709:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC709;
      out->sample_range = __DRI_YUV_NARROW_RANGE;
      break;
   case QTI_CS_ITU_R_2020:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC2020;
      out->sample_range = __DRI_YUV_NARROW_RANGE;
      break;
   case QTI_CS_ITU_R_2020_FR:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC2020;
      out->sample_range = __DRI_YUV_FULL_RANGE;
      break;
   case QTI_CS_ITU_R_601_FR:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC601;
      out->sample_range = __DRI_YUV_FULL_RANGE;
      break;
   case QTI_CS_ITU_R_601:
   default:
      out->yuv_color_space = __DRI_YUV_COLOR_SPACE_ITU_REC601;
      out->sample_range = __DRI_YUV_NARROW_RANGE;
      break;
   }

   out->horizontal_siting = __DRI_YUV_CHROMA_SITING_0_5;
   out->vertical_siting = __DRI_YUV_CHROMA_SITING_0_5;
   return 0;
}
#endif

static int
get_buffer_info(struct u_gralloc *gralloc,
                struct u_gralloc_buffer_handle *hnd,
                struct u_gralloc_buffer_basic_info *out)
{
   struct qcom_gralloc *gr = (struct qcom_gralloc *)gralloc;

#ifdef HAS_FREEDRENO
   int utils_ret = qcom_get_buffer_info_utils(gr, hnd, out);
   if (utils_ret != -ENOTSUP)
      return utils_ret;
#endif

   if (!gr->perform) {
      simple_mtx_lock(&gr->fallback_mtx);
      if (!gr->fallback_init_done) {
         gr->fallback_gralloc = u_gralloc_fallback_create();
         gr->fallback_init_done = true;
      }
      struct u_gralloc *fallback = gr->fallback_gralloc;
      simple_mtx_unlock(&gr->fallback_mtx);
      if (fallback)
         return fallback->ops.get_buffer_basic_info(fallback, hnd, out);
      return -EINVAL;
   }

   int drm_fourcc = 0;
   int stride = 0;
   int out_flag = 0;
   int err;

   err = gr->perform(gr->perform_handle, GRALLOC_MODULE_PERFORM_GET_UBWC_FLAG,
                     hnd->handle, &out_flag);
   /* This may fail since some earlier MSM  grallocs do not support this
    * perform call
    */
   if (!err && out_flag)
      out->modifier = DRM_FORMAT_MOD_QCOM_COMPRESSED;
   else
      out->modifier = DRM_FORMAT_MOD_LINEAR;

   if (is_hal_format_yuv(hnd->hal_format)) {
      int ret = fallback_gralloc_get_yuv_info(gralloc, hnd, out);
      /*
       * HACK: https://issuetracker.google.com/32077885
       * There is no API available to properly query the
       * IMPLEMENTATION_DEFINED format. As a workaround we rely here on
       * gralloc allocating either an arbitrary YCbCr 4:2:0 or RGBX_8888, with
       * the latter being recognized by lock_ycbcr failing.
       */
      if (ret != -EAGAIN)
         return ret;
   }

   drm_fourcc = get_fourcc_from_hal_format(hnd->hal_format);
   if (drm_fourcc == -1) {
      mesa_loge("Failed to get drm_fourcc");
      return -EINVAL;
   }

   stride = hnd->pixel_stride * get_hal_format_bpp(hnd->hal_format);
   if (stride == 0) {
      mesa_loge("Failed to calcuulate stride");
      return -EINVAL;
   }

   out->drm_fourcc = drm_fourcc;
   out->num_planes = 1;
   out->fds[0] = hnd->handle->data[0];
   out->strides[0] = stride;

   return 0;
}

static int
get_modifier_usage(UNUSED struct u_gralloc *gralloc,
                   uint64_t modifier,
                   uint64_t *out_usage)
{
   assert(out_usage);
   if (modifier == DRM_FORMAT_MOD_QCOM_COMPRESSED) {
      /* Qualcomm GRALLOC_USAGE_PRIVATE_ALLOC_UBWC. */
      *out_usage = GRALLOC_USAGE_PRIVATE_0;
      return 0;
   }

   return -ENOTSUP;
}

static int
destroy(struct u_gralloc *gralloc)
{
   struct qcom_gralloc *gr = (struct qcom_gralloc *)gralloc;
   if (gr->gralloc1_device)
      gralloc1_close(gr->gralloc1_device);

   if (gr->gralloc_module)
      dlclose(gr->gralloc_module->dso);

   if (gr->fallback_gralloc)
      gr->fallback_gralloc->ops.destroy(gr->fallback_gralloc);

   simple_mtx_destroy(&gr->fallback_mtx);
   FREE(gr);

   return 0;
}

struct u_gralloc *
u_gralloc_qcom_create()
{
   struct qcom_gralloc *gr = CALLOC_STRUCT(qcom_gralloc);
   int err = 0;

   simple_mtx_init(&gr->fallback_mtx, mtx_plain);

   err = hw_get_module(GRALLOC_HARDWARE_MODULE_ID,
                       (const hw_module_t **)&gr->gralloc_module);
   if (err)
      gr->gralloc_module = NULL;

#ifdef HAS_FREEDRENO
   util_call_once(&qcom_utils_once, load_qcom_grallocutils_once);
   gr->get_buffer_layout = cached_get_buffer_layout;
   gr->get_drm_format = cached_get_drm_format;
   gr->get_colorspace = cached_get_colorspace;
   gr->get_metadata = cached_get_metadata;
   gr->get_yuv_plane_info = cached_get_yuv_plane_info;
   gr->get_yuv_plane_layout = cached_get_yuv_plane_layout;
   if (gr->get_colorspace)
      gr->base.ops.get_buffer_color_info = get_buffer_color_info;

   if (gr->get_buffer_layout && gr->get_drm_format) {
      gr->base.ops.get_buffer_basic_info = get_buffer_info;
      gr->base.ops.get_modifier_usage = get_modifier_usage;
      gr->base.ops.destroy = destroy;
      return &gr->base;
   }
#endif

   if (!gr->gralloc_module)
      goto fail;

   bool match = false;

   if (strcmp(gr->gralloc_module->name, qcom_gralloc_name) == 0 &&
       strcmp(gr->gralloc_module->author, qcom_gralloc_author) == 0) {
      match = true;
   }

   if (strcmp(gr->gralloc_module->name, caf_gralloc_name) == 0 &&
       strcmp(gr->gralloc_module->author, caf_gralloc_author) == 0) {
      match = true;
   }

   if (!match)
      goto fail;

   if (gr->gralloc_module->module_api_version <= GRALLOC_MODULE_API_VERSION_0_3) {
      gralloc_module_t *gralloc_module =
         (gralloc_module_t *)gr->gralloc_module;
      gr->perform = (int (*)(void *, int, ...))gralloc_module->perform;
      gr->perform_handle = gr->gralloc_module;
   } else {
      err = gralloc1_open(gr->gralloc_module, &gr->gralloc1_device);
      if (err)
         goto fail;

      gr->perform = (int (*)(void *, int, ...))gr->gralloc1_device->
         getFunction(gr->gralloc1_device, GRALLOC1_FUNCTION_PERFORM);

      gr->perform_handle = gr->gralloc1_device;
   }

   if (!gr->perform)
      goto fail;

   /* Check if the gralloc module supports the required perform call */
   int out_stride = 0;
   err = gr->perform(gr->perform_handle,
                     GRALLOC_MODULE_PERFORM_GET_STRIDE,
                     QCOM_GRALLOC_PROBE_WIDTH,
                     QCOM_GRALLOC_PROBE_FORMAT,
                     &out_stride);
   if (err)
      goto fail;

   if (out_stride == 0)
      goto fail;

   gr->base.ops.get_buffer_basic_info = get_buffer_info;
   gr->base.ops.get_modifier_usage = get_modifier_usage;
   gr->base.ops.destroy = destroy;

   mesa_logi("Using QCOM gralloc (aosp/hardware/qcom/display/*/libgralloc). ");
   mesa_logw("QCOM Gralloc API is old. Consider using Gralloc4 API instead.");

   gr->fallback_gralloc = u_gralloc_fallback_create();

   return &gr->base;

fail:
   destroy(&gr->base);

   return NULL;
}
