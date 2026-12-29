/*
 * Mesa 3-D graphics library
 *
 * SPDX-License-Identifier: MIT
 *
 * Runtime-loaded Android AIMapper v5 (stable-C) backend for u_gralloc.
 * Loads the vendor mapper HAL via libvndksupport/dlopen and decodes standard
 * gralloc metadata without linking against libui or AIDL C++ stubs.
 */

#include "u_gralloc_internal.h"

#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/system_properties.h>

#include <hardware/gralloc.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_memory.h"

/* AIDL android.hardware.graphics.common.StandardMetadataType values. */
enum aimapper_std_meta_type {
   AIMAPPER_META_LAYER_COUNT = 5,
   AIMAPPER_META_PIXEL_FORMAT_FOURCC = 7,
   AIMAPPER_META_PIXEL_FORMAT_MODIFIER = 8,
   AIMAPPER_META_ALLOCATION_SIZE = 10,
   AIMAPPER_META_COMPRESSION = 12,
   AIMAPPER_META_CHROMA_SITING = 14,
   AIMAPPER_META_PLANE_LAYOUTS = 15,
   AIMAPPER_META_DATASPACE = 17,
};

/* AIDL android.hardware.graphics.common.PlaneLayoutComponentType bits. */
#define COMP_Y  (1u << 0)
#define COMP_CB (1u << 1)
#define COMP_CR (1u << 2)
#define COMP_R  (1u << 10)
#define COMP_G  (1u << 11)
#define COMP_B  (1u << 12)
#define COMP_A  (1u << 30)

/* AIDL BufferUsage::FRONT_BUFFER (API 33+). */
#define BUFFER_USAGE_FRONT_BUFFER BITFIELD64_BIT(32)

#ifdef HAS_FREEDRENO
/* Qualcomm snapalloc tags UBWC metadata planes with INT32_MIN. */
#define COMP_QTI_META 0x80000000u
/* Qualcomm compression extension value and downstream modifier flag bits. */
#define QTI_COMPRESSION_UBWC     10
#define QCOM_MOD_FLAG_COMPRESSED 0x1ULL
#define QCOM_MOD_FLAG_DX         0x2ULL
#define QCOM_MOD_FLAG_TIGHT      0x4ULL
#endif

#define AIMAPPER_MAX_PLANES     4
#define AIMAPPER_MAX_RAW_PLANES 8
#define AIMAPPER_MAX_COMPONENTS 16
#define AIMAPPER_STACK_BUF_SIZE 2048
#define AIMAPPER_MAX_META_SIZE  (64 * 1024)

static const char STD_META_TYPE_NAME[] =
   "android.hardware.graphics.common.StandardMetadataType";
static const char STD_COMP_TYPE_NAME[] =
   "android.hardware.graphics.common.PlaneLayoutComponentType";
static const char STD_CHROMA_SITING_NAME[] =
   "android.hardware.graphics.common.ChromaSiting";

/* Stable-C AIMapper v5 ABI definitions matching AOSP
 * android/hardware/graphics/mapper/IMapper.h.  Function pointers use int32_t
 * for AIMapper_Error (backed by int32_t in IMapper.h) and void (*)(void) for
 * unused vtable slots.
 */
#define AIMAPPER_VERSION_5 5u

enum aimapper_error {
   AIMAPPER_ERROR_NONE = 0,
   AIMAPPER_ERROR_BAD_DESCRIPTOR = 1,
   AIMAPPER_ERROR_BAD_BUFFER = 2,
   AIMAPPER_ERROR_BAD_VALUE = 3,
   AIMAPPER_ERROR_NO_RESOURCES = 5,
   AIMAPPER_ERROR_UNSUPPORTED = 7,
};

struct aimapper_metadata_type {
   const char *name;
   int64_t value;
};

struct aimapper_metadata_type_desc {
   struct aimapper_metadata_type metadata_type;
   const char *description;
   bool is_gettable;
   bool is_settable;
   uint8_t reserved[32];
};

struct aimapper_v5 {
   int32_t (*import_buffer)(const native_handle_t *handle,
                            buffer_handle_t *out_handle);
   int32_t (*free_buffer)(buffer_handle_t buffer);
   void (*get_transport_size)(void);
   void (*lock)(void);
   void (*unlock)(void);
   void (*flush_locked_buffer)(void);
   void (*reread_locked_buffer)(void);
   void (*get_metadata)(void);
   int32_t (*get_standard_metadata)(buffer_handle_t buffer,
                                    int64_t standard_metadata_type,
                                    void *dest_buffer,
                                    size_t dest_buffer_size);
   void (*set_metadata)(void);
   void (*set_standard_metadata)(void);
   int32_t (*list_supported_metadata_types)(
      const struct aimapper_metadata_type_desc **out_list,
      size_t *out_count);
   void (*dump_buffer)(void);
   void (*dump_all_buffers)(void);
   void (*get_reserved_region)(void);
};

struct aimapper {
   alignas(max_align_t) uint32_t version;
   struct aimapper_v5 v5;
};

static_assert(sizeof(bool) == 1, "AIMapper ABI expects 1-byte bool");
static_assert(offsetof(struct aimapper_metadata_type_desc, reserved) ==
                 sizeof(struct aimapper_metadata_type) +
                 sizeof(const char *) + 2,
              "AIMapper_MetadataTypeDescription layout mismatch");
static_assert(offsetof(struct aimapper, version) == 0,
              "AIMapper::version offset mismatch");
static_assert(offsetof(struct aimapper, v5) == sizeof(void (*)(void)),
              "AIMapper::v5 offset mismatch");
static_assert(offsetof(struct aimapper_v5, get_standard_metadata) ==
                 8 * sizeof(void (*)(void)),
              "AIMapperV5::getStandardMetadata slot mismatch");
static_assert(offsetof(struct aimapper_v5, list_supported_metadata_types) ==
                 11 * sizeof(void (*)(void)),
              "AIMapperV5::listSupportedMetadataTypes slot mismatch");
static_assert(sizeof(struct aimapper_v5) == 15 * sizeof(void (*)(void)),
              "AIMapperV5 size mismatch");

typedef int32_t (*aimapper_load_fn)(struct aimapper **out_mapper);
typedef void *(*sphal_load_fn)(const char *filename, int flag);

struct aimapper5_gralloc {
   struct u_gralloc base;
   const struct aimapper *mapper;
#ifdef HAS_FREEDRENO
   bool is_qti;
#endif
   simple_mtx_t fallback_mtx;
   struct u_gralloc *fallback;
};

/* Unaligned byte-stream reader for libgralloctypes (Gralloc4.cpp) payloads.
 * util/blob.h integer readers cannot be used here because they align offsets,
 * whereas libgralloctypes packs integers immediately after string bytes.
 */
struct meta_cursor {
   const uint8_t *data;
   size_t size;
   size_t pos;
};

struct comp_bits {
   int64_t offset;
   int64_t size;
};

struct parsed_plane {
   uint32_t comp_mask;
   bool is_meta;
   struct comp_bits y;
   struct comp_bits cb;
   struct comp_bits cr;
   struct comp_bits r;
   struct comp_bits g;
   struct comp_bits b;
   struct comp_bits a;
   int64_t offset_bytes;
   int64_t sample_inc_bits;
   int64_t stride_bytes;
   int64_t horiz_sub;
   int64_t vert_sub;
};

static bool
slice_eq(const char *str, size_t len, const char *lit, size_t lit_len)
{
   return len == lit_len && memcmp(str, lit, lit_len) == 0;
}

static bool
cursor_read_bytes(struct meta_cursor *cur, void *dst, size_t len)
{
   if (len > cur->size - cur->pos)
      return false;
   memcpy(dst, cur->data + cur->pos, len);
   cur->pos += len;
   return true;
}

static bool
cursor_read_u32(struct meta_cursor *cur, uint32_t *out)
{
   return cursor_read_bytes(cur, out, sizeof(*out));
}

static bool
cursor_read_i64(struct meta_cursor *cur, int64_t *out)
{
   return cursor_read_bytes(cur, out, sizeof(*out));
}

static bool
cursor_read_u64(struct meta_cursor *cur, uint64_t *out)
{
   return cursor_read_bytes(cur, out, sizeof(*out));
}

static bool
cursor_read_string(struct meta_cursor *cur, const char **out_str,
                   size_t *out_len)
{
   int64_t len = 0;
   if (!cursor_read_i64(cur, &len) || len < 0)
      return false;
   if ((uint64_t)len > cur->size - cur->pos)
      return false;
   *out_str = (const char *)(cur->data + cur->pos);
   *out_len = (size_t)len;
   cur->pos += (size_t)len;
   return true;
}

static bool
cursor_read_extendable(struct meta_cursor *cur, const char **out_name,
                       size_t *out_name_len, int64_t *out_value)
{
   return cursor_read_string(cur, out_name, out_name_len) &&
          cursor_read_i64(cur, out_value);
}

/* libgralloctypes prefixes encoded standard metadata with an ExtendableType
 * header identifying StandardMetadataType and the requested enum value.  Skip
 * it when present and rewind only when that header name is absent so both
 * prefixed and raw encodings decode cleanly.
 */
static bool
cursor_skip_optional_header(struct meta_cursor *cur, int64_t expected_type)
{
   size_t saved_pos = cur->pos;
   const char *name = NULL;
   size_t name_len = 0;
   int64_t hdr_type = 0;

   if (!cursor_read_string(cur, &name, &name_len) ||
       !slice_eq(name, name_len, STD_META_TYPE_NAME,
                 sizeof(STD_META_TYPE_NAME) - 1)) {
      cur->pos = saved_pos;
      return true;
   }

   return cursor_read_i64(cur, &hdr_type) && hdr_type == expected_type;
}

/* Convert a negative -AIMapper_Error return value from getStandardMetadata
 * into a negative errno.  -EBADF is reserved exclusively for
 * AIMAPPER_ERROR_BAD_BUFFER so callers can retry with importBuffer only for
 * unimported handles.
 */
static int
aimapper_status_to_errno(int32_t neg_err)
{
   switch (neg_err) {
   case -AIMAPPER_ERROR_BAD_BUFFER:
      return -EBADF;
   case -AIMAPPER_ERROR_BAD_DESCRIPTOR:
   case -AIMAPPER_ERROR_BAD_VALUE:
      return -EINVAL;
   case -AIMAPPER_ERROR_NO_RESOURCES:
      return -ENOMEM;
   case -AIMAPPER_ERROR_UNSUPPORTED:
      return -ENOTSUP;
   default:
      return -EIO;
   }
}

/* Query one standard metadata item into stack_buf, growing onto the heap (up
 * to AIMAPPER_MAX_META_SIZE) if needed.  Returns 0 on success with *out_cur
 * positioned at the payload, -ENODATA on an empty payload, or a negative
 * errno.  On failure *out_heap is freed and left NULL.
 */
static int
query_std_meta(const struct aimapper *mapper, buffer_handle_t handle,
               int64_t type, uint8_t *stack_buf, size_t stack_cap,
               uint8_t **out_heap, struct meta_cursor *out_cur)
{
   *out_heap = NULL;
   int32_t res = mapper->v5.get_standard_metadata(handle, type, stack_buf,
                                                  stack_cap);
   if (res < 0)
      return aimapper_status_to_errno(res);
   if (res == 0)
      return -ENODATA;

   const uint8_t *buf = stack_buf;
   uint8_t *heap = NULL;
   size_t len = (size_t)res;
   if (len > AIMAPPER_MAX_META_SIZE)
      return -EINVAL;

   if (len > stack_cap) {
      heap = malloc(len);
      if (!heap)
         return -ENOMEM;

      int32_t retry = mapper->v5.get_standard_metadata(handle, type, heap,
                                                       len);
      if (retry < 0) {
         free(heap);
         return aimapper_status_to_errno(retry);
      }
      if (retry == 0 || (size_t)retry > len) {
         free(heap);
         return retry == 0 ? -ENODATA : -EINVAL;
      }
      buf = heap;
      len = (size_t)retry;
   }

   out_cur->data = buf;
   out_cur->size = len;
   out_cur->pos = 0;
   if (!cursor_skip_optional_header(out_cur, type)) {
      free(heap);
      return -EINVAL;
   }
   if (out_cur->pos >= out_cur->size) {
      free(heap);
      return -ENODATA;
   }

   *out_heap = heap;
   return 0;
}

/* Already-imported AHBs accept direct queries; retry once via importBuffer
 * when the mapper returns AIMAPPER_ERROR_BAD_BUFFER (-EBADF) for a raw handle
 * that has not been registered with the mapper yet.  Callers must release a
 * non-NULL *inout_imported with mapper->v5.free_buffer.
 */
static int
query_std_meta_with_import(const struct aimapper *mapper,
                           buffer_handle_t raw_handle,
                           buffer_handle_t *inout_handle,
                           buffer_handle_t *inout_imported,
                           int64_t type, uint8_t *stack_buf, size_t stack_cap,
                           uint8_t **out_heap, struct meta_cursor *out_cur)
{
   int ret = query_std_meta(mapper, *inout_handle, type, stack_buf, stack_cap,
                            out_heap, out_cur);
   if (ret != -EBADF || *inout_imported != NULL ||
       !mapper->v5.import_buffer || !mapper->v5.free_buffer) {
      return ret;
   }

   buffer_handle_t imported = NULL;
   if (mapper->v5.import_buffer(raw_handle, &imported) !=
          AIMAPPER_ERROR_NONE || !imported) {
      return ret;
   }

   *inout_imported = imported;
   *inout_handle = imported;
   return query_std_meta(mapper, *inout_handle, type, stack_buf, stack_cap,
                         out_heap, out_cur);
}

static int
query_std_u32(const struct aimapper *mapper, buffer_handle_t handle,
              int64_t type, uint32_t *out)
{
   uint8_t stack_buf[128];
   uint8_t *heap = NULL;
   struct meta_cursor cur;
   int ret = query_std_meta(mapper, handle, type, stack_buf,
                            sizeof(stack_buf), &heap, &cur);
   if (ret != 0)
      return ret;

   uint32_t val = 0;
   bool ok = cursor_read_u32(&cur, &val) && cur.pos == cur.size;
   free(heap);
   if (!ok)
      return -EINVAL;

   *out = val;
   return 0;
}

static int
query_std_u64(const struct aimapper *mapper, buffer_handle_t handle,
              int64_t type, uint64_t *out)
{
   uint8_t stack_buf[128];
   uint8_t *heap = NULL;
   struct meta_cursor cur;
   int ret = query_std_meta(mapper, handle, type, stack_buf,
                            sizeof(stack_buf), &heap, &cur);
   if (ret != 0)
      return ret;

   uint64_t val = 0;
   bool ok = cursor_read_u64(&cur, &val) && cur.pos == cur.size;
   free(heap);
   if (!ok)
      return -EINVAL;

   *out = val;
   return 0;
}

#ifdef HAS_FREEDRENO
static bool
query_is_qti_ubwc_compression(const struct aimapper *mapper,
                              buffer_handle_t handle)
{
   uint8_t stack_buf[256];
   uint8_t *heap = NULL;
   struct meta_cursor cur;
   int ret = query_std_meta(mapper, handle, AIMAPPER_META_COMPRESSION,
                            stack_buf, sizeof(stack_buf), &heap, &cur);
   if (ret != 0)
      return false;

   const char *name = NULL;
   size_t name_len = 0;
   int64_t value = 0;
   bool is_ubwc = cursor_read_extendable(&cur, &name, &name_len, &value) &&
                  cur.pos == cur.size &&
                  slice_eq(name, name_len, "QTI", 3) &&
                  value == QTI_COMPRESSION_UBWC;
   free(heap);
   return is_ubwc;
}

/* Normalize Qualcomm snapalloc modifier encodings to standard DRM modifiers.
 * Downstream snapalloc reports DRM_FORMAT_MOD_QCOM_DX (fourcc_mod_code(QCOM,
 * 0x2), which collides with upstream DRM_FORMAT_MOD_QCOM_TILED2) on linear
 * P010, omits the vendor prefix on P010 UBWC (0x3) and TP10 UBWC (0x7), and
 * leaves the modifier as 0 on RGBA8/RGBA16F UBWC.  DRM_FORMAT_MOD_INVALID is
 * excluded because it sets all low 56 bits under DRM_FORMAT_MOD_VENDOR_NONE.
 */
static int
normalize_qti_modifier(uint64_t *modifier, bool qti_ubwc, bool has_meta,
                       int hal_format, bool *out_is_ubwc)
{
   uint64_t mod = *modifier;
   bool is_bare = mod != DRM_FORMAT_MOD_INVALID &&
                  fourcc_mod_is_vendor(mod, NONE);
   bool is_qcom = fourcc_mod_is_vendor(mod, QCOM);
   bool is_qti_mod = is_bare || is_qcom;
   uint64_t code = mod & BITFIELD64_MASK(56);

   /* Reject packed 10-bit (TP10) buffers instead of reporting as NV12. */
   if (is_qti_mod && (code & QCOM_MOD_FLAG_TIGHT)) {
      mesa_logw_once("AIMapper5: rejecting unsupported tight 10-bit buffer "
                     "(hal_format=0x%x, mod=0x%" PRIx64 ")",
                     hal_format, mod);
      return -EINVAL;
   }

   bool mod_compressed =
      is_qti_mod && (code == QCOM_MOD_FLAG_COMPRESSED ||
                     code == (QCOM_MOD_FLAG_COMPRESSED | QCOM_MOD_FLAG_DX));
   bool is_ubwc = mod_compressed || qti_ubwc || has_meta;
   if (is_ubwc)
      mod = DRM_FORMAT_MOD_QCOM_COMPRESSED;
   else if (is_qti_mod && code == QCOM_MOD_FLAG_DX)
      mod = DRM_FORMAT_MOD_LINEAR;

   *modifier = mod;
   *out_is_ubwc = is_ubwc;
   return 0;
}

/* Return the index of the unused UBWC metadata plane matching a data plane's
 * component mask, falling back to positional index when masks do not match.
 */
static int
find_matching_meta_plane(const struct parsed_plane *meta_planes, int num_meta,
                         const bool *meta_used, uint32_t comp_mask,
                         int data_idx)
{
   for (int meta_idx = 0; meta_idx < num_meta; meta_idx++) {
      if (!meta_used[meta_idx] && comp_mask != 0 &&
          meta_planes[meta_idx].comp_mask == comp_mask) {
         return meta_idx;
      }
   }
   if (data_idx < num_meta && !meta_used[data_idx])
      return data_idx;
   return -1;
}
#endif /* HAS_FREEDRENO */

static void
record_component(struct parsed_plane *plane, int64_t raw_type,
                 int64_t offset_bits, int64_t size_bits)
{
   struct comp_bits bits = { .offset = offset_bits, .size = size_bits };
   switch (raw_type) {
   case COMP_Y:
      plane->comp_mask |= COMP_Y;
      plane->y = bits;
      break;
   case COMP_CB:
      plane->comp_mask |= COMP_CB;
      plane->cb = bits;
      break;
   case COMP_CR:
      plane->comp_mask |= COMP_CR;
      plane->cr = bits;
      break;
   case COMP_R:
      plane->comp_mask |= COMP_R;
      plane->r = bits;
      break;
   case COMP_G:
      plane->comp_mask |= COMP_G;
      plane->g = bits;
      break;
   case COMP_B:
      plane->comp_mask |= COMP_B;
      plane->b = bits;
      break;
   case COMP_A:
      plane->comp_mask |= COMP_A;
      plane->a = bits;
      break;
   default:
      break;
   }
}

static bool
parse_one_plane(struct meta_cursor *cur, UNUSED bool is_qti,
                struct parsed_plane *plane)
{
   memset(plane, 0, sizeof(*plane));

   int64_t num_comp = 0;
   if (!cursor_read_i64(cur, &num_comp) || num_comp < 0 ||
       num_comp > AIMAPPER_MAX_COMPONENTS) {
      return false;
   }

#ifdef HAS_FREEDRENO
   bool has_meta_marker = false;
   bool all_zero_size = (num_comp > 0);
#endif
   for (int64_t idx = 0; idx < num_comp; idx++) {
      const char *name = NULL;
      size_t name_len = 0;
      int64_t comp_type = 0;
      int64_t offset_bits = 0;
      int64_t size_bits = 0;
      if (!cursor_read_extendable(cur, &name, &name_len, &comp_type) ||
          !cursor_read_i64(cur, &offset_bits) ||
          !cursor_read_i64(cur, &size_bits)) {
         return false;
      }
#ifdef HAS_FREEDRENO
      if (size_bits != 0)
         all_zero_size = false;
      /* COMP_QTI_META does not collide with any standard component bit;
       * accept it regardless of the vendor namespace string on QTI mappers.
       */
      if (is_qti &&
          (comp_type == INT32_MIN || (uint64_t)comp_type == COMP_QTI_META)) {
         has_meta_marker = true;
         continue;
      }
#endif
      if (slice_eq(name, name_len, STD_COMP_TYPE_NAME,
                   sizeof(STD_COMP_TYPE_NAME) - 1)) {
         record_component(plane, comp_type, offset_bits, size_bits);
      }
   }

   int64_t width_samples = 0;
   int64_t height_samples = 0;
   int64_t total_size = 0;
   if (!cursor_read_i64(cur, &plane->offset_bytes) ||
       !cursor_read_i64(cur, &plane->sample_inc_bits) ||
       !cursor_read_i64(cur, &plane->stride_bytes) ||
       !cursor_read_i64(cur, &width_samples) ||
       !cursor_read_i64(cur, &height_samples) ||
       !cursor_read_i64(cur, &total_size) ||
       !cursor_read_i64(cur, &plane->horiz_sub) ||
       !cursor_read_i64(cur, &plane->vert_sub)) {
      return false;
   }

#ifdef HAS_FREEDRENO
   plane->is_meta =
      is_qti &&
      (has_meta_marker || (plane->sample_inc_bits == 0 && all_zero_size));
#endif
   return true;
}

static int
parse_plane_layouts(struct meta_cursor *cur, bool is_qti,
                    struct parsed_plane data_planes[AIMAPPER_MAX_PLANES],
                    int *out_num_data,
                    struct parsed_plane meta_planes[AIMAPPER_MAX_PLANES],
                    int *out_num_meta)
{
   int64_t num_planes = 0;
   if (!cursor_read_i64(cur, &num_planes) || num_planes < 0 ||
       num_planes > AIMAPPER_MAX_RAW_PLANES) {
      return -EINVAL;
   }

   int num_data = 0;
   int num_meta = 0;
   for (int64_t idx = 0; idx < num_planes; idx++) {
      struct parsed_plane plane;
      if (!parse_one_plane(cur, is_qti, &plane))
         return -EINVAL;

      if (plane.is_meta) {
         if (num_meta >= AIMAPPER_MAX_PLANES)
            return -EINVAL;
         meta_planes[num_meta++] = plane;
      } else {
         if (num_data >= AIMAPPER_MAX_PLANES)
            return -EINVAL;
         data_planes[num_data++] = plane;
      }
   }

   *out_num_data = num_data;
   *out_num_meta = num_meta;
   return 0;
}

static bool
comp_eq(struct comp_bits comp, int64_t offset, int64_t size)
{
   return comp.offset == offset && comp.size == size;
}

static int
infer_two_plane_yuv_fourcc(const struct parsed_plane *luma,
                           const struct parsed_plane *chroma,
                           uint32_t *out_fourcc)
{
   if (luma->comp_mask != COMP_Y || chroma->comp_mask != (COMP_CB | COMP_CR))
      return -ENOENT;

   if (luma->y.size == 10) {
      bool is_p010_packing =
         luma->sample_inc_bits == 16 && comp_eq(luma->y, 6, 10) &&
         chroma->sample_inc_bits == 32 && comp_eq(chroma->cb, 6, 10) &&
         comp_eq(chroma->cr, 22, 10) && chroma->horiz_sub == 2;
      if (is_p010_packing && chroma->vert_sub == 2) {
         *out_fourcc = DRM_FORMAT_P010;
         return 0;
      }
      if (is_p010_packing && chroma->vert_sub == 1) {
         *out_fourcc = DRM_FORMAT_P210;
         return 0;
      }
      return -ENOTSUP;
   }

   bool is_nv_420 =
      luma->sample_inc_bits == 8 && comp_eq(luma->y, 0, 8) &&
      chroma->sample_inc_bits == 16 && chroma->horiz_sub == 2 &&
      chroma->vert_sub == 2;
   if (!is_nv_420)
      return -ENOENT;

   if (comp_eq(chroma->cb, 0, 8) && comp_eq(chroma->cr, 8, 8)) {
      *out_fourcc = DRM_FORMAT_NV12;
      return 0;
   }
   if (comp_eq(chroma->cr, 0, 8) && comp_eq(chroma->cb, 8, 8)) {
      *out_fourcc = DRM_FORMAT_NV21;
      return 0;
   }
   return -ENOENT;
}

/* Infer multi-plane YUV fourcc from component layouts.  Returns 0 on match,
 * -ENOTSUP for unsupported 10-bit layouts (such as packed TP10), or -ENOENT
 * if not matched.
 */
static int
infer_yuv_fourcc(const struct parsed_plane *planes, int num_planes,
                 uint32_t *out_fourcc)
{
   if (num_planes == 2)
      return infer_two_plane_yuv_fourcc(&planes[0], &planes[1], out_fourcc);

   if (num_planes != 3)
      return -ENOENT;

   bool is_planar_420 =
      planes[0].comp_mask == COMP_Y && planes[0].sample_inc_bits == 8 &&
      comp_eq(planes[0].y, 0, 8) && planes[1].sample_inc_bits == 8 &&
      planes[2].sample_inc_bits == 8 && planes[1].horiz_sub == 2 &&
      planes[1].vert_sub == 2 && planes[2].horiz_sub == 2 &&
      planes[2].vert_sub == 2;
   if (!is_planar_420)
      return -ENOENT;

   if (planes[1].comp_mask == COMP_CR && planes[2].comp_mask == COMP_CB &&
       comp_eq(planes[1].cr, 0, 8) && comp_eq(planes[2].cb, 0, 8)) {
      *out_fourcc = DRM_FORMAT_YVU420;
      return 0;
   }
   if (planes[1].comp_mask == COMP_CB && planes[2].comp_mask == COMP_CR &&
       comp_eq(planes[1].cb, 0, 8) && comp_eq(planes[2].cr, 0, 8)) {
      *out_fourcc = DRM_FORMAT_YUV420;
      return 0;
   }
   return -ENOENT;
}

/* Infer single-plane RGB fourcc from component layout when the mapper leaves
 * PIXEL_FORMAT_FOURCC as 0 and the HAL format is opaque or unmapped.
 */
static uint32_t
infer_rgb_fourcc(const struct parsed_plane *plane)
{
   const uint32_t mask = plane->comp_mask;
   const int64_t inc = plane->sample_inc_bits;

   if (inc == 32 && mask == (COMP_R | COMP_G | COMP_B | COMP_A)) {
      if (comp_eq(plane->r, 0, 8) && comp_eq(plane->g, 8, 8) &&
          comp_eq(plane->b, 16, 8) && comp_eq(plane->a, 24, 8))
         return DRM_FORMAT_ABGR8888;
      if (comp_eq(plane->b, 0, 8) && comp_eq(plane->g, 8, 8) &&
          comp_eq(plane->r, 16, 8) && comp_eq(plane->a, 24, 8))
         return DRM_FORMAT_ARGB8888;
      if (comp_eq(plane->r, 0, 10) && comp_eq(plane->g, 10, 10) &&
          comp_eq(plane->b, 20, 10) && comp_eq(plane->a, 30, 2))
         return DRM_FORMAT_ABGR2101010;
   }

   if (inc == 32 && mask == (COMP_R | COMP_G | COMP_B)) {
      if (comp_eq(plane->r, 0, 8) && comp_eq(plane->g, 8, 8) &&
          comp_eq(plane->b, 16, 8))
         return DRM_FORMAT_XBGR8888;
      if (comp_eq(plane->b, 0, 8) && comp_eq(plane->g, 8, 8) &&
          comp_eq(plane->r, 16, 8))
         return DRM_FORMAT_XRGB8888;
      if (comp_eq(plane->r, 0, 10) && comp_eq(plane->g, 10, 10) &&
          comp_eq(plane->b, 20, 10))
         return DRM_FORMAT_XBGR2101010;
   }

   if (inc == 64 && mask == (COMP_R | COMP_G | COMP_B | COMP_A) &&
       comp_eq(plane->r, 0, 16) && comp_eq(plane->g, 16, 16) &&
       comp_eq(plane->b, 32, 16) && comp_eq(plane->a, 48, 16)) {
      return DRM_FORMAT_ABGR16161616F;
   }

   if (inc == 16 && mask == (COMP_R | COMP_G | COMP_B) &&
       comp_eq(plane->g, 5, 6)) {
      if (comp_eq(plane->b, 0, 5) && comp_eq(plane->r, 11, 5))
         return DRM_FORMAT_RGB565;
      if (comp_eq(plane->r, 0, 5) && comp_eq(plane->b, 11, 5))
         return DRM_FORMAT_BGR565;
   }

   if (inc == 8 && mask == COMP_R && comp_eq(plane->r, 0, 8))
      return DRM_FORMAT_R8;
   if (inc == 16 && mask == COMP_R && comp_eq(plane->r, 0, 16))
      return DRM_FORMAT_R16;
   if (inc == 16 && mask == (COMP_R | COMP_G) &&
       comp_eq(plane->r, 0, 8) && comp_eq(plane->g, 8, 8))
      return DRM_FORMAT_GR88;
   if (inc == 32 && mask == (COMP_R | COMP_G) &&
       comp_eq(plane->r, 0, 16) && comp_eq(plane->g, 16, 16))
      return DRM_FORMAT_GR1616;

   return 0;
}

/* Resolve the DRM fourcc, overriding a reported NV12 only on QTI mappers
 * (snapalloc reports NV12 for P010 and TP10_UBWC, and 0 for NV21 and several
 * RGB formats).  For single-plane buffers with fourcc 0, prefer the explicit
 * HAL format mapping before inferring from component offsets.
 */
static int
resolve_fourcc(uint32_t reported_fourcc, int hal_format, bool is_qti,
               const struct parsed_plane *data_planes, int num_data,
               uint32_t *out_fourcc)
{
   uint32_t fourcc = reported_fourcc;

   if (num_data >= 2 && (fourcc == 0 ||
                         (is_qti && fourcc == DRM_FORMAT_NV12))) {
      uint32_t inferred = 0;
      int yuv_ret = infer_yuv_fourcc(data_planes, num_data, &inferred);
      if (yuv_ret == -ENOTSUP) {
         mesa_logw_once("AIMapper5: rejecting unsupported 10-bit YUV layout "
                        "(hal_format=0x%x)", hal_format);
         return -EINVAL;
      }
      if (yuv_ret == 0)
         fourcc = inferred;
   }
   if (num_data >= 2) {
      if (fourcc == 0)
         return -EINVAL;
      *out_fourcc = fourcc;
      return 0;
   }

   if (fourcc == 0 &&
       hal_format != HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED &&
       !is_hal_format_yuv(hal_format)) {
      int hal_fourcc = get_fourcc_from_hal_format(hal_format);
      if (hal_fourcc >= 0)
         fourcc = (uint32_t)hal_fourcc;
   }

   if (fourcc == 0)
      fourcc = infer_rgb_fourcc(&data_planes[0]);

   if (fourcc == 0 &&
       hal_format == HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED) {
      int hal_fourcc = get_fourcc_from_hal_format(hal_format);
      if (hal_fourcc >= 0)
         fourcc = (uint32_t)hal_fourcc;
   }

   if (fourcc == 0)
      return -EINVAL;

   *out_fourcc = fourcc;
   return 0;
}

/* Delegate non-YUV buffers whose mapper does not provide PLANE_LAYOUTS (for
 * example depth/stencil) to the fallback backend, then populate the modifier
 * via AIMapper so compression is still detected.
 */
static int
delegate_fallback(struct aimapper5_gralloc *gr,
                  buffer_handle_t query_handle,
                  struct u_gralloc_buffer_handle *hnd,
                  struct u_gralloc_buffer_basic_info *out)
{
   if (is_hal_format_yuv(hnd->hal_format))
      return -EINVAL;

   simple_mtx_lock(&gr->fallback_mtx);
   if (!gr->fallback)
      gr->fallback = u_gralloc_fallback_create();
   struct u_gralloc *fallback = gr->fallback;
   simple_mtx_unlock(&gr->fallback_mtx);

   if (!fallback)
      return -EINVAL;

   int ret = fallback->ops.get_buffer_basic_info(fallback, hnd, out);
   if (ret != 0)
      return ret;

   uint64_t modifier = out->modifier;
   if (query_std_u64(gr->mapper, query_handle,
                     AIMAPPER_META_PIXEL_FORMAT_MODIFIER, &modifier) == 0) {
      out->modifier = modifier;
   }

#ifdef HAS_FREEDRENO
   if (gr->is_qti) {
      bool qti_ubwc = query_is_qti_ubwc_compression(gr->mapper, query_handle);
      bool is_ubwc = false;
      ret = normalize_qti_modifier(&out->modifier, qti_ubwc, false,
                                   hnd->hal_format, &is_ubwc);
      if (ret != 0)
         return ret;
   }
#endif

   return 0;
}

static int
aimapper5_get_buffer_basic_info(struct u_gralloc *gralloc,
                                struct u_gralloc_buffer_handle *hnd,
                                struct u_gralloc_buffer_basic_info *out)
{
   STATIC_ASSERT(AIMAPPER_MAX_PLANES == ARRAY_SIZE(out->fds));
   STATIC_ASSERT(AIMAPPER_MAX_PLANES == ARRAY_SIZE(out->offsets));
   STATIC_ASSERT(AIMAPPER_MAX_PLANES == ARRAY_SIZE(out->strides));

   struct aimapper5_gralloc *gr = (struct aimapper5_gralloc *)gralloc;
   const struct aimapper *mapper = gr->mapper;
#ifdef HAS_FREEDRENO
   const bool is_qti = gr->is_qti;
#else
   const bool is_qti = false;
#endif

   if (!hnd || !hnd->handle || hnd->handle->numFds <= 0)
      return -EINVAL;

   buffer_handle_t query_handle = hnd->handle;
   buffer_handle_t imported = NULL;
   uint8_t stack_buf[AIMAPPER_STACK_BUF_SIZE];
   uint8_t *heap = NULL;
   struct meta_cursor cur;

   int ret = query_std_meta_with_import(mapper, hnd->handle, &query_handle,
                                        &imported,
                                        AIMAPPER_META_PLANE_LAYOUTS,
                                        stack_buf, sizeof(stack_buf), &heap,
                                        &cur);

   struct parsed_plane data_planes[AIMAPPER_MAX_PLANES];
   struct parsed_plane meta_planes[AIMAPPER_MAX_PLANES];
   int num_data = 0;
   int num_meta = 0;
   if (ret == 0) {
      ret = parse_plane_layouts(&cur, is_qti, data_planes, &num_data,
                                meta_planes, &num_meta);
      free(heap);
      if (ret == 0 && num_data == 0)
         ret = (num_meta == 0) ? -ENODATA : -EINVAL;
   }

   if (ret != 0) {
      if (ret == -ENODATA || ret == -ENOTSUP)
         ret = delegate_fallback(gr, query_handle, hnd, out);
      if (imported)
         mapper->v5.free_buffer(imported);
      return ret;
   }

   uint64_t modifier = DRM_FORMAT_MOD_LINEAR;
   int mod_ret = query_std_u64(mapper, query_handle,
                               AIMAPPER_META_PIXEL_FORMAT_MODIFIER,
                               &modifier);
   if (mod_ret != 0 &&
       !(is_qti && (mod_ret == -ENODATA || mod_ret == -ENOTSUP))) {
      if (imported)
         mapper->v5.free_buffer(imported);
      return mod_ret;
   }

   uint32_t fourcc = 0;
   int fourcc_ret = query_std_u32(mapper, query_handle,
                                  AIMAPPER_META_PIXEL_FORMAT_FOURCC,
                                  &fourcc);
   if (fourcc_ret != 0 && fourcc_ret != -ENODATA && fourcc_ret != -ENOTSUP) {
      if (imported)
         mapper->v5.free_buffer(imported);
      return fourcc_ret;
   }

   uint64_t alloc_size = 0;
   uint64_t layer_count = 1;
   query_std_u64(mapper, query_handle, AIMAPPER_META_ALLOCATION_SIZE,
                 &alloc_size);
   if (query_std_u64(mapper, query_handle, AIMAPPER_META_LAYER_COUNT,
                     &layer_count) != 0 || layer_count == 0) {
      layer_count = 1;
   }

#ifdef HAS_FREEDRENO
   bool qti_ubwc = is_qti &&
                   query_is_qti_ubwc_compression(mapper, query_handle);
#endif

   if (imported)
      mapper->v5.free_buffer(imported);

   bool is_ubwc = false;
#ifdef HAS_FREEDRENO
   if (is_qti) {
      ret = normalize_qti_modifier(&modifier, qti_ubwc, num_meta > 0,
                                   hnd->hal_format, &is_ubwc);
      if (ret != 0)
         return ret;
   }
#endif

   ret = resolve_fourcc(fourcc, hnd->hal_format, is_qti, data_planes,
                        num_data, &fourcc);
   if (ret != 0)
      return ret;

   if (num_meta > 0 && num_meta != num_data)
      return -EINVAL;

   /* Fold separate UBWC metadata planes into their matching data plane so
    * each plane offset points at the start of the combined meta+data region.
    */
#ifdef HAS_FREEDRENO
   bool meta_used[AIMAPPER_MAX_PLANES] = { false };
#endif
   int fd_index = 0;
   for (int idx = 0; idx < num_data; idx++) {
      int64_t plane_offset = data_planes[idx].offset_bytes;
      int64_t plane_stride = data_planes[idx].stride_bytes;

#ifdef HAS_FREEDRENO
      if (num_meta > 0) {
         int match = find_matching_meta_plane(meta_planes, num_meta,
                                              meta_used,
                                              data_planes[idx].comp_mask,
                                              idx);
         if (match < 0 ||
             meta_planes[match].offset_bytes >
                data_planes[idx].offset_bytes) {
            return -EINVAL;
         }
         plane_offset = meta_planes[match].offset_bytes;
         meta_used[match] = true;
      }
#endif

      if (plane_offset < 0 || plane_offset > INT_MAX ||
          plane_stride <= 0 || plane_stride > INT_MAX) {
         return -EINVAL;
      }

      /* offset == 0 on a subsequent plane indicates a separate dma-buf.  On
       * Qualcomm snapalloc, data[1] is the metadata fd rather than a second
       * pixel dma-buf, so do not advance into it.
       */
      if (idx > 0 && plane_offset == 0 && !is_ubwc) {
         if (is_qti)
            return -EINVAL;
         fd_index++;
      }

      if (fd_index >= hnd->handle->numFds)
         return -EINVAL;

      out->offsets[idx] = (int)plane_offset;
      out->strides[idx] = (int)plane_stride;
      out->fds[idx] = hnd->handle->data[fd_index];
   }

   out->drm_fourcc = fourcc;
   out->modifier = modifier;
   out->num_planes = num_data;
   out->alloc_size = alloc_size;
   out->layer_count = layer_count;
   return 0;
}

static int
aimapper5_get_buffer_color_info(struct u_gralloc *gralloc,
                                struct u_gralloc_buffer_handle *hnd,
                                struct u_gralloc_buffer_color_info *out)
{
   struct aimapper5_gralloc *gr = (struct aimapper5_gralloc *)gralloc;
   const struct aimapper *mapper = gr->mapper;

   if (!hnd || !hnd->handle)
      return -EINVAL;

   buffer_handle_t query_handle = hnd->handle;
   buffer_handle_t imported = NULL;
   uint8_t stack_buf[256];
   uint8_t *heap = NULL;
   struct meta_cursor cur;

   uint32_t dataspace = 0;
   int ret = query_std_meta_with_import(mapper, hnd->handle, &query_handle,
                                        &imported, AIMAPPER_META_DATASPACE,
                                        stack_buf, sizeof(stack_buf), &heap,
                                        &cur);
   if (ret == 0) {
      uint32_t val = 0;
      if (cursor_read_u32(&cur, &val) && cur.pos == cur.size)
         dataspace = val;
      free(heap);
   }

   int64_t chroma_siting = 0;
   ret = query_std_meta_with_import(mapper, hnd->handle, &query_handle,
                                    &imported, AIMAPPER_META_CHROMA_SITING,
                                    stack_buf, sizeof(stack_buf), &heap,
                                    &cur);
   if (ret == 0) {
      const char *siting_name = NULL;
      size_t siting_name_len = 0;
      int64_t val = 0;
      if (cursor_read_extendable(&cur, &siting_name, &siting_name_len,
                                 &val) &&
          cur.pos == cur.size &&
          slice_eq(siting_name, siting_name_len, STD_CHROMA_SITING_NAME,
                   sizeof(STD_CHROMA_SITING_NAME) - 1)) {
         chroma_siting = val;
      }
      free(heap);
   }

   if (imported)
      mapper->v5.free_buffer(imported);

   u_gralloc_fill_color_info(dataspace, chroma_siting, out);
   return 0;
}

static int
aimapper5_get_front_rendering_usage(UNUSED struct u_gralloc *gralloc,
                                    uint64_t *out_usage)
{
   assert(out_usage);
#if ANDROID_API_LEVEL >= 33
   *out_usage = BUFFER_USAGE_FRONT_BUFFER;
   return 0;
#else
   return -ENOTSUP;
#endif
}

#ifdef HAS_FREEDRENO
static int
aimapper5_get_modifier_usage(struct u_gralloc *gralloc,
                             uint64_t modifier,
                             uint64_t *out_usage)
{
   struct aimapper5_gralloc *gr = (struct aimapper5_gralloc *)gralloc;
   assert(out_usage);

   if (gr->is_qti && modifier == DRM_FORMAT_MOD_QCOM_COMPRESSED) {
      /* Qualcomm GRALLOC_USAGE_PRIVATE_ALLOC_UBWC. */
      *out_usage = GRALLOC_USAGE_PRIVATE_0;
      return 0;
   }

   return -ENOTSUP;
}
#endif

static int
aimapper5_destroy(struct u_gralloc *gralloc)
{
   struct aimapper5_gralloc *gr = (struct aimapper5_gralloc *)gralloc;
   if (gr->fallback)
      gr->fallback->ops.destroy(gr->fallback);
   simple_mtx_destroy(&gr->fallback_mtx);
   /* Keep the mapper library loaded; it owns a process-wide singleton. */
   FREE(gr);
   return 0;
}

#ifdef HAS_FREEDRENO
static bool
detect_qti_mapper(const struct aimapper *mapper, const char *loaded_name)
{
   if (strstr(loaded_name, "qti") != NULL)
      return true;

   if (!mapper->v5.list_supported_metadata_types)
      return false;

   /* The returned description array is static for the process lifetime. */
   const struct aimapper_metadata_type_desc *descs = NULL;
   size_t count = 0;
   if (mapper->v5.list_supported_metadata_types(&descs, &count) !=
          AIMAPPER_ERROR_NONE || !descs) {
      return false;
   }

   for (size_t idx = 0; idx < count; idx++) {
      const char *name = descs[idx].metadata_type.name;
      if (!name)
         continue;
      if (strcmp(name, "QTI") == 0 ||
          strncmp(name, "QTI.", 4) == 0 ||
          strncmp(name, "QTI_", 4) == 0 ||
          strncmp(name, "vendor.qti.", 11) == 0) {
         return true;
      }
   }

   return false;
}
#endif

static void *
open_mapper_candidate(sphal_load_fn sphal_load, const char *name)
{
   void *lib = NULL;
   if (sphal_load)
      lib = sphal_load(name, RTLD_NOW | RTLD_LOCAL);
   if (!lib)
      lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
   if (lib)
      return lib;

#if defined(__LP64__)
   static const char *const hw_dirs[] = {
      "/odm/lib64/hw",
      "/vendor/lib64/hw",
   };
#else
   static const char *const hw_dirs[] = { "/odm/lib/hw", "/vendor/lib/hw" };
#endif
   for (size_t idx = 0; idx < ARRAY_SIZE(hw_dirs); idx++) {
      char path[256];
      int len = snprintf(path, sizeof(path), "%s/%s", hw_dirs[idx], name);
      if (len < 0 || len >= (int)sizeof(path))
         continue;
      lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (lib)
         return lib;
   }

   return NULL;
}

static util_once_flag aimapper5_load_once_flag = UTIL_ONCE_FLAG_INIT;
static const struct aimapper *cached_mapper = NULL;
static char cached_mapper_name[PROP_VALUE_MAX + 16];
#ifdef HAS_FREEDRENO
static bool cached_is_qti = false;
#endif

static void
load_aimapper5_once(void)
{
   sphal_load_fn sphal_load = NULL;
   void *vndk = dlopen("libvndksupport.so", RTLD_NOW | RTLD_LOCAL);
   if (vndk)
      sphal_load = (sphal_load_fn)dlsym(vndk, "android_load_sphal_library");

   char candidates[3][PROP_VALUE_MAX + 16];
   int num_candidates = 0;

   char prop[PROP_VALUE_MAX];
   if (__system_property_get("ro.hardware.gralloc", prop) > 0) {
      snprintf(candidates[num_candidates++], sizeof(candidates[0]),
               "mapper.%s.so", prop);
   }
   if (__system_property_get("ro.hardware", prop) > 0) {
      snprintf(candidates[num_candidates++], sizeof(candidates[0]),
               "mapper.%s.so", prop);
   }
#ifdef HAS_FREEDRENO
   snprintf(candidates[num_candidates++], sizeof(candidates[0]),
            "mapper.qti.so");
#endif

   for (int idx = 0; idx < num_candidates; idx++) {
      bool duplicate = false;
      for (int prev = 0; prev < idx; prev++) {
         if (strcmp(candidates[prev], candidates[idx]) == 0) {
            duplicate = true;
            break;
         }
      }
      if (duplicate)
         continue;

      void *lib = open_mapper_candidate(sphal_load, candidates[idx]);
      if (!lib)
         continue;

      aimapper_load_fn load_fn =
         (aimapper_load_fn)dlsym(lib, "AIMapper_loadIMapper");
      struct aimapper *mapper = NULL;
      if (load_fn && load_fn(&mapper) == AIMAPPER_ERROR_NONE && mapper &&
          mapper->version >= AIMAPPER_VERSION_5 &&
          mapper->v5.get_standard_metadata) {
         cached_mapper = mapper;
         snprintf(cached_mapper_name, sizeof(cached_mapper_name), "%s",
                  candidates[idx]);
#ifdef HAS_FREEDRENO
         cached_is_qti = detect_qti_mapper(mapper, cached_mapper_name);
#endif
         break;
      }

      dlclose(lib);
   }

   if (vndk)
      dlclose(vndk);
}

struct u_gralloc *
u_gralloc_imapper_api_create(void)
{
   util_call_once(&aimapper5_load_once_flag, load_aimapper5_once);
   if (!cached_mapper)
      return NULL;

   struct aimapper5_gralloc *gr = CALLOC_STRUCT(aimapper5_gralloc);
   if (!gr)
      return NULL;

   gr->mapper = cached_mapper;
   simple_mtx_init(&gr->fallback_mtx, mtx_plain);
   gr->base.ops.get_buffer_basic_info = aimapper5_get_buffer_basic_info;
   gr->base.ops.get_buffer_color_info = aimapper5_get_buffer_color_info;
   gr->base.ops.get_front_rendering_usage =
      aimapper5_get_front_rendering_usage;
#ifdef HAS_FREEDRENO
   gr->is_qti = cached_is_qti;
   if (gr->is_qti)
      gr->base.ops.get_modifier_usage = aimapper5_get_modifier_usage;
#endif
   gr->base.ops.destroy = aimapper5_destroy;

   mesa_logi("Using AIMapper v%u API (%s)", cached_mapper->version,
             cached_mapper_name);
   return &gr->base;
}
