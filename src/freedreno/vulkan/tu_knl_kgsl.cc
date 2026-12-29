/*
 * Copyright © 2020 Google, Inc.
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <poll.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#define __user
#include "ion/ion.h"
#include "ion/ion_4.19.h"
#include "msm_kgsl.h"

#include "common/freedreno_pm4.h"
#include "util/cache_ops.h"
#include "util/libsync.h"
#include "util/os_file.h"
#include "util/stack_array.h"
#include "util/timespec.h"
#include "util/u_debug.h"
#include "util/u_thread.h"
#include "util/u_vector.h"
#include "vk_util.h"

#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"
#include "tu_dynamic_rendering.h"
#include "tu_knl.h"
#include "tu_queue.h"
#include "tu_rmv.h"

/* ION_HEAP(ION_SYSTEM_HEAP_ID) */
#define KGSL_ION_SYSTEM_HEAP_MASK (1u << 25)


static int
safe_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;

   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   return ret;
}

static int
kgsl_queue_init_pending_wait(struct tu_device *dev, struct tu_queue *queue);
static void
kgsl_queue_finish_pending_wait(struct tu_device *dev, struct tu_queue *queue);
static struct kgsl_submit_coalescer *
kgsl_coalescer_create(struct tu_device *dev);
static void
kgsl_coalescer_set_context(struct kgsl_submit_coalescer *coalescer,
                           uint32_t context_id);
static void
kgsl_coalescer_stop(struct kgsl_submit_coalescer *coalescer);
static void
kgsl_coalescer_destroy(struct tu_device *dev,
                       struct kgsl_submit_coalescer *coalescer);

static int
kgsl_submitqueue_new(struct tu_device *dev, struct tu_queue *queue)
{
   int ret = kgsl_queue_init_pending_wait(dev, queue);
   if (ret)
      return ret;

   const uint32_t fault_flag =
      dev->vk.enabled_features.deviceFaultEXT ? KGSL_CONTEXT_FAULT_INFO : 0;
   const uint32_t base_flags =
      KGSL_CONTEXT_SAVE_GMEM |
      KGSL_CONTEXT_NO_GMEM_ALLOC |
      KGSL_CONTEXT_PREAMBLE |
      fault_flag |
      (KGSL_CONTEXT_TYPE_VK << KGSL_CONTEXT_TYPE_SHIFT);

   /* Enable burst coalescing on non-BV A7xx+ graphics queues where the
    * inter-submit barrier IB uses seqno-free CP_EVENT_WRITE7 packets.
    * Allocate the coalescer before requesting user-generated timestamps so
    * every submission on such a context always has a timestamp allocator.
    */
   struct kgsl_submit_coalescer *coalescer = NULL;
   const struct fd_dev_info *info = dev->physical_device->info;
   if (queue->type == TU_QUEUE_GFX && info->chip >= A6XX &&
       !info->props.has_bv) {
      coalescer = kgsl_coalescer_create(dev);
   }

   struct kgsl_drawctxt_create req = {
      .flags = base_flags,
   };

   if (coalescer) {
      req.flags |= KGSL_CONTEXT_PER_CONTEXT_TS |
                   KGSL_CONTEXT_USER_GENERATED_TS;
      ret = safe_ioctl(dev->physical_device->local_fd,
                       IOCTL_KGSL_DRAWCTXT_CREATE, &req);
      if (ret) {
         kgsl_coalescer_destroy(dev, coalescer);
         coalescer = NULL;
         req = { .flags = base_flags };
      }
   }

   if (!coalescer) {
      ret = safe_ioctl(dev->physical_device->local_fd,
                       IOCTL_KGSL_DRAWCTXT_CREATE, &req);
      if (ret && fault_flag) {
         req = { .flags = base_flags & ~fault_flag };
         ret = safe_ioctl(dev->physical_device->local_fd,
                          IOCTL_KGSL_DRAWCTXT_CREATE, &req);
      }
      if (ret) {
         kgsl_queue_finish_pending_wait(dev, queue);
         return ret;
      }
   }

   queue->msm_queue_id = req.drawctxt_id;
   if (coalescer) {
      kgsl_coalescer_set_context(coalescer, req.drawctxt_id);
      queue->kgsl_coalescer = coalescer;
   }

   return 0;
}

static void
kgsl_submitqueue_close(struct tu_device *dev, struct tu_queue *queue)
{
   struct kgsl_submit_coalescer *coalescer = queue->kgsl_coalescer;
   if (coalescer)
      kgsl_coalescer_stop(coalescer);

   kgsl_queue_finish_pending_wait(dev, queue);

   struct kgsl_drawctxt_destroy req = {
      .drawctxt_id = queue->msm_queue_id,
   };

   safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &req);

   if (coalescer) {
      queue->kgsl_coalescer = NULL;
      kgsl_coalescer_destroy(dev, coalescer);
   }
}

static void kgsl_bo_finish(struct tu_device *dev, struct tu_bo *bo);

static VkResult
bo_init_new_dmaheap(struct tu_device *dev, struct tu_bo **out_bo, uint64_t size,
                uint64_t align, enum tu_bo_alloc_flags flags)
{
   struct dma_heap_allocation_data alloc = {
      .len = size,
      .fd_flags = O_RDWR | O_CLOEXEC,
   };

   int ret;
   ret = safe_ioctl(dev->physical_device->kgsl_dma_fd, DMA_HEAP_IOCTL_ALLOC,
                    &alloc);

   if (ret) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "DMA_HEAP_IOCTL_ALLOC failed (%s)", strerror(errno));
   }

   /* tu_bo_init_dmabuf() only borrows the fd: it keeps a dup of its own in
    * bo->shared_fd, which is what kgsl_bo_finish() closes. That is correct for
    * an imported dma-buf, whose fd belongs to the caller, but here the fd is
    * ours and nobody else will ever drop it. Leaking it keeps the dma-buf
    * alive after the BO is destroyed, so the memory is never reclaimed.
    */
   VkResult result =
      tu_bo_init_dmabuf(dev, out_bo, -1, align, TU_BO_ALLOC_NO_FLAGS, alloc.fd);
   close(alloc.fd);

   return result;
}

static VkResult
bo_init_new_ion(struct tu_device *dev, struct tu_bo **out_bo, uint64_t size,
                uint64_t align, enum tu_bo_alloc_flags flags)
{
   struct ion_new_allocation_data alloc = {
      .len = size,
      .heap_id_mask = KGSL_ION_SYSTEM_HEAP_MASK,
      .flags = 0,
      .fd = -1,
   };

   int ret;
   ret = safe_ioctl(dev->physical_device->kgsl_dma_fd, ION_IOC_NEW_ALLOC, &alloc);
   if (ret) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "ION_IOC_NEW_ALLOC failed (%s)", strerror(errno));
   }

   /* See bo_init_new_dmaheap(): the fd is ours to close. */
   VkResult result =
      tu_bo_init_dmabuf(dev, out_bo, -1, align, TU_BO_ALLOC_NO_FLAGS, alloc.fd);
   close(alloc.fd);

   return result;
}

static VkResult
bo_init_new_ion_legacy(struct tu_device *dev, struct tu_bo **out_bo, uint64_t size,
                       uint64_t align, enum tu_bo_alloc_flags flags)
{
   struct ion_allocation_data alloc = {
      .len = size,
      .align = 4096,
      .heap_id_mask = KGSL_ION_SYSTEM_HEAP_MASK,
      .flags = 0,
      .handle = -1,
   };

   int ret;
   ret = safe_ioctl(dev->physical_device->kgsl_dma_fd, ION_IOC_ALLOC, &alloc);
   if (ret) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "ION_IOC_ALLOC failed (%s)", strerror(errno));
   }

   struct ion_fd_data share = {
      .handle = alloc.handle,
      .fd = -1,
   };

   ret = safe_ioctl(dev->physical_device->kgsl_dma_fd, ION_IOC_SHARE, &share);
   if (ret) {
      struct ion_handle_data free = {
         .handle = alloc.handle,
      };
      safe_ioctl(dev->physical_device->kgsl_dma_fd, ION_IOC_FREE, &free);

      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "ION_IOC_SHARE failed (%s)", strerror(errno));
   }

   struct ion_handle_data free = {
      .handle = alloc.handle,
   };
   ret = safe_ioctl(dev->physical_device->kgsl_dma_fd, ION_IOC_FREE, &free);
   if (ret) {
      close(share.fd);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "ION_IOC_FREE failed (%s)", strerror(errno));
   }

   /* See bo_init_new_dmaheap(): the fd is ours to close. */
   VkResult result =
      tu_bo_init_dmabuf(dev, out_bo, -1, align, TU_BO_ALLOC_NO_FLAGS, share.fd);
   close(share.fd);

   return result;
}

static VkResult
kgsl_bo_user_map(struct tu_device *dev, struct tu_bo *bo, uint64_t client_iova)
{
   uint64_t offset = static_cast<uint64_t>(bo->gem_handle) << 12;
   /* KGSL may free the GPU VA of a destroyed BO asynchronously, and without MAP_FIXED_NOREPLACE,
    * it then silently places the BO elsewhere. With MAP_FIXED_NOREPLACE, KGSL flushes pending frees
    * and retries instead. Kernels older than 4.17 ignore the flag and treat client_iova as a hint.
    */
   int flags = MAP_SHARED | (client_iova ? MAP_FIXED_NOREPLACE : 0);
   void *map = mmap(reinterpret_cast<void *>(client_iova), bo->size, PROT_READ | PROT_WRITE,
                    flags, dev->physical_device->local_fd, offset);
   if (map == MAP_FAILED) {
      int err = errno;

      if (client_iova && err == EEXIST) {
         return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                          "mmap could not map the given address");
      }

      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "mmap failed (%s)", strerror(err));
   }

   if (client_iova && reinterpret_cast<uint64_t>(map) != client_iova) {
      munmap(map, bo->size);

      return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                       "mmap could not map the given address");
   }

   bo->map = map;
   bo->iova = reinterpret_cast<uint64_t>(map);

   /* Because we're using SVM, the CPU mapping and GPU mapping are the same
    * and the CPU mapping must stay fixed for the lifetime of the BO.
    */
   bo->never_unmap = true;

   return VK_SUCCESS;
}

static VkResult
kgsl_sparse_vma_map(struct tu_device *dev,
                    struct tu_sparse_vma *vma,
                    struct tu_bo *bo, uint64_t bo_offset)
{
   struct kgsl_gpumem_bind_range range = {
      .child_offset = bo_offset,
      .target_offset = 0,
      .length = vma->kgsl.virtual_bo->size,
      .child_id = bo->gem_handle,
      .op = KGSL_GPUMEM_RANGE_OP_BIND,
   };

   struct kgsl_gpumem_bind_ranges req = {
      .ranges = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&range)),
      .ranges_nents = 1,
      .ranges_size = sizeof(range),
      .id = vma->kgsl.virtual_bo->gem_handle,
      .flags = 0,
   };

   int ret;

   ret = safe_ioctl(dev->physical_device->local_fd,
                    IOCTL_KGSL_GPUMEM_BIND_RANGES, &req);
   if (ret) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "GPUMEM_BIND_RANGES failed (%s)", strerror(errno));
   }

   return VK_SUCCESS;
}

static uint32_t
kgsl_align_flag(uint64_t align)
{
   if (align > os_page_size) {
      /* kgsl treats the alignment as a hint and will round it down, but
       * at least with current behavior, a 64K alignment and 1 MB alignment
       * are respected.
       */
      if (align <= (1 << 16)) { /* 64K */
         return 16 << KGSL_MEMALIGN_SHIFT;
      } else {
         assert(align <= (1 << 20)); /* 1 MB */
         return 20 << KGSL_MEMALIGN_SHIFT;
      }
   }

   return 0;
}

static VkResult
kgsl_bo_init(struct tu_device *dev,
             struct vk_object_base *base,
             struct tu_bo **out_bo,
             uint64_t size,
             uint64_t align,
             uint64_t client_iova,
             VkMemoryPropertyFlags mem_property,
             enum tu_bo_alloc_flags flags,
             struct tu_sparse_vma *lazy_vma,
             const char *name)
{
   if (flags & TU_BO_ALLOC_SHAREABLE) {
      /* The Vulkan spec doesn't forbid allocating exportable memory with a
       * fixed address, only imported memory, but on kgsl we can't sensibly
       * implement it so just always reject it.
       */
      if (client_iova) {
         return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                          "cannot allocate an exportable BO with a fixed address");
      }

      switch(dev->physical_device->kgsl_dma_type) {
      case TU_KGSL_DMA_TYPE_DMAHEAP:
         return bo_init_new_dmaheap(dev, out_bo, size, align, flags);
      case TU_KGSL_DMA_TYPE_ION:
         return bo_init_new_ion(dev, out_bo, size, align, flags);
      case TU_KGSL_DMA_TYPE_ION_LEGACY:
         return bo_init_new_ion_legacy(dev, out_bo, size, align, flags);
      }
   }

   uint64_t kgsl_flags = 0;

   if (mem_property & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
      if (mem_property & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
         kgsl_flags |= KGSL_MEMFLAGS_IOCOHERENT;
      }

      kgsl_flags |= KGSL_CACHEMODE_WRITEBACK << KGSL_CACHEMODE_SHIFT;
   } else {
      kgsl_flags |= KGSL_CACHEMODE_WRITECOMBINE << KGSL_CACHEMODE_SHIFT;
   }

   if (flags & TU_BO_ALLOC_GPU_READ_ONLY)
      kgsl_flags |= KGSL_MEMFLAGS_GPUREADONLY;

   if (flags & TU_BO_ALLOC_REPLAYABLE)
      kgsl_flags |= KGSL_MEMFLAGS_USE_CPU_MAP;

   /* Align large 64-bit GPU VA allocations to KGSL's 64 KiB and 1 MiB SMMU
    * alignment tiers without inflating physical backing size. Skip replayable
    * (CPU-mapped), 32-bit-restricted, and lazy-VMA-backed allocations to keep
    * those address spaces compact.
    */
   if (!(flags & (TU_BO_ALLOC_REPLAYABLE | TU_BO_ALLOC_NO_32B_ROLLOVER)) &&
       !lazy_vma) {
      if (size >= (1u << 20))
         align = MAX2(align, UINT64_C(1) << 20);
      else if (size >= (1u << 16))
         align = MAX2(align, UINT64_C(1) << 16);
   }

   kgsl_flags |= kgsl_align_flag(align);

   /* Forcing everything in the first 4GB is overkill, but we don't have many
    * other options here since we don't control iova addresses and kgsl
    * doesn't have a flag to avoid 32B rollover.
    */
   if (flags & TU_BO_ALLOC_NO_32B_ROLLOVER)
      kgsl_flags |= KGSL_MEMFLAGS_FORCE_32BIT;

   uint32_t id;
   uint64_t mmapsize, gpuaddr;
   int ret;

   if (kgsl_flags >> 32) {
      /* kgsl_gpumem_alloc_id only has a 32-bit flags field, which would
       * silently drop flags such as KGSL_MEMFLAGS_FORCE_32BIT.
       */
      struct kgsl_gpuobj_alloc req = {
         .size = size,
         .flags = kgsl_flags,
      };

      ret = safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUOBJ_ALLOC, &req);
      if (ret) {
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "GPUOBJ_ALLOC failed (%s)", strerror(errno));
      }

      struct kgsl_gpuobj_info info_req = {
         .id = req.id,
      };

      ret = safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUOBJ_INFO, &info_req);
      if (ret) {
         const int error = errno;
         struct kgsl_gpumem_free_id free_req = {
            .id = req.id,
         };
         safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);

         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "GPUOBJ_INFO failed (%s)", strerror(error));
      }

      id = req.id;
      mmapsize = req.mmapsize;
      gpuaddr = info_req.gpuaddr;
   } else {
      struct kgsl_gpumem_alloc_id req = {
         .flags = (unsigned int) kgsl_flags,
         .size = size,
      };

      ret = safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req);
      if (ret) {
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "GPUMEM_ALLOC_ID failed (%s)", strerror(errno));
      }

      id = req.id;
      mmapsize = req.mmapsize;
      gpuaddr = req.gpuaddr;
   }

   struct tu_bo* bo = tu_device_lookup_bo(dev, id);
   assert(bo && bo->gem_handle == 0);

   *bo = (struct tu_bo) {
      .gem_handle = id,
      .size = mmapsize,
      .iova = gpuaddr,
      .name = tu_debug_bos_add(dev, mmapsize, name),
      .refcnt = 1,
      .shared_fd = -1,
      .cached_non_coherent =
         (mem_property & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
         !(mem_property & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
      .base = base,
   };

   tu_dump_bo_init(dev, bo);

   VkResult result = VK_SUCCESS;

   if (lazy_vma) {
      result = kgsl_sparse_vma_map(dev, lazy_vma, bo, 0);
   } else if (flags & TU_BO_ALLOC_REPLAYABLE) {
      result = kgsl_bo_user_map(dev, bo, client_iova);
      if (result != VK_SUCCESS)
         kgsl_bo_finish(dev, bo);
   }

   if (result != VK_SUCCESS)
      return result;

   *out_bo = bo;

   TU_RMV(bo_allocate, dev, bo);
   if (flags & TU_BO_ALLOC_INTERNAL_RESOURCE) {
      TU_RMV(internal_resource_create, dev, bo);
      TU_RMV(resource_name, dev, bo, name);
   }

   return VK_SUCCESS;
}

static VkResult
kgsl_bo_init_dmabuf(struct tu_device *dev,
                    struct tu_bo **out_bo,
                    uint64_t size,
                    uint64_t align,
                    enum tu_bo_alloc_flags flags,
                    int fd)
{
   struct kgsl_gpuobj_import_dma_buf import_dmabuf = {
      .fd = fd,
   };
   struct kgsl_gpuobj_import req = {
      .priv = reinterpret_cast<uintptr_t>(&import_dmabuf),
      .priv_len = sizeof(import_dmabuf),
      .flags = 0,
      .type = KGSL_USER_MEM_TYPE_DMABUF,
   };
   int ret;

   req.flags |= kgsl_align_flag(align);

   ret = safe_ioctl(dev->physical_device->local_fd,
                    IOCTL_KGSL_GPUOBJ_IMPORT, &req);
   if (ret)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to import dma-buf (%s)\n", strerror(errno));

   struct kgsl_gpuobj_info info_req = {
      .id = req.id,
   };

   ret = safe_ioctl(dev->physical_device->local_fd,
                    IOCTL_KGSL_GPUOBJ_INFO, &info_req);
   if (ret) {
      struct kgsl_gpumem_free_id free_req = {
         .id = req.id,
      };
      safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUMEM_FREE_ID,
                 &free_req);

      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to get dma-buf info (%s)\n", strerror(errno));
   }

   struct tu_bo* bo = tu_device_lookup_bo(dev, req.id);
   assert(bo && bo->gem_handle == 0);

   *bo = (struct tu_bo) {
      .gem_handle = req.id,
      .size = info_req.size,
      .iova = info_req.gpuaddr,
      .name = tu_debug_bos_add(dev, info_req.size, "dmabuf"),
      .refcnt = 1,
      .shared_fd = os_dupfd_cloexec(fd),
   };

   struct stat st;
   if (fstat(fd, &st) == 0)
      /* Use the inode number as the unique ID, but set the MSB to avoid
       * collisions with 32-bit KGSL handles (which are used for native BOs).
       */
      bo->unique_id = st.st_ino | (1ULL << 63);

   tu_dump_bo_init(dev, bo);

   *out_bo = bo;

   return VK_SUCCESS;
}

static int
kgsl_bo_export_dmabuf(struct tu_device *dev, struct tu_bo *bo)
{
   assert(bo->shared_fd != -1);
   return os_dupfd_cloexec(bo->shared_fd);
}

static VkResult
kgsl_bo_map(struct tu_device *dev, struct tu_bo *bo, void *placed_addr)
{
   void *map = MAP_FAILED;
   if (bo->shared_fd == -1) {
      uint64_t offset = static_cast<uint64_t>(bo->gem_handle) << 12;
      map = mmap(placed_addr, bo->size, PROT_READ | PROT_WRITE,
                 MAP_SHARED | (placed_addr != NULL ? MAP_FIXED : 0),
                 dev->physical_device->local_fd, offset);
   } else {
      map = mmap(placed_addr, bo->size, PROT_READ | PROT_WRITE,
                 MAP_SHARED | (placed_addr != NULL ? MAP_FIXED : 0),
                 bo->shared_fd, 0);
   }

   if (map == MAP_FAILED)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   bo->map = map;
   TU_RMV(bo_map, dev, bo);

   return VK_SUCCESS;
}

static void
kgsl_bo_sync_cache(struct tu_device *dev,
                   struct tu_bo *bo,
                   VkDeviceSize offset,
                   VkDeviceSize size,
                   enum tu_mem_sync_op op)
{
   VkDeviceSize sync_size = size == VK_WHOLE_SIZE ? (bo->size - offset) : size;
   if (!sync_size)
      return;

   struct kgsl_gpumem_sync_cache req = {
      .gpuaddr = bo->iova,
      .id = bo->gem_handle,
      .op = KGSL_GPUMEM_CACHE_RANGE |
            (op == TU_MEM_SYNC_CACHE_TO_GPU ? KGSL_GPUMEM_CACHE_TO_GPU
                                            : KGSL_GPUMEM_CACHE_FROM_GPU),
      .offset = offset,
      .length = sync_size,
   };

   if (safe_ioctl(dev->physical_device->local_fd,
                  IOCTL_KGSL_GPUMEM_SYNC_CACHE, &req) == 0) {
      return;
   }

   if (!bo->map)
      return;

   char *start = static_cast<char *>(bo->map) + offset;
   if (op == TU_MEM_SYNC_CACHE_TO_GPU) {
      util_flush_range(start, sync_size);
   } else {
      util_flush_inval_range(start, sync_size);
   }
}

static void
kgsl_bo_allow_dump(struct tu_device *dev, struct tu_bo *bo)
{
}

static void
kgsl_bo_finish(struct tu_device *dev, struct tu_bo *bo)
{
   assert(bo->gem_handle);

   if (!p_atomic_dec_zero(&bo->refcnt))
      return;

   tu_debug_bos_del(dev, bo);
   tu_dump_bo_del(dev, bo);

   if (bo->map) {
      TU_RMV(bo_unmap, dev, bo);
      munmap(bo->map, bo->size);
   }

   if (bo->shared_fd != -1)
      close(bo->shared_fd);

   TU_RMV(bo_destroy, dev, bo);

   struct kgsl_gpumem_free_id req = {
      .id = bo->gem_handle
   };

   /* Tell sparse array that entry is free */
   memset(bo, 0, sizeof(*bo));

   safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req);
}

static void
kgsl_free_virtual_bo(struct tu_device *dev, struct tu_bo *bo)
{
   struct kgsl_gpuobj_free req = {
      .id = bo->gem_handle,
   };

   if (bo->map)
      munmap(bo->map, bo->size);

   /* Tell sparse array that entry is free */
   memset(bo, 0, sizeof(*bo));

   safe_ioctl(dev->physical_device->local_fd, IOCTL_KGSL_GPUOBJ_FREE, &req);
}

static VkResult
kgsl_sparse_vma_init(struct tu_device *dev,
                     struct vk_object_base *base,
                     struct tu_sparse_vma *out_vma,
                     uint64_t *out_iova,
                     enum tu_sparse_vma_flags flags,
                     uint64_t size, uint64_t align, uint64_t client_iova)
{
   /* Note: we cannot use kgsl_gpumem_alloc_id because it only has a 32-bit
    * flags value. kgsl_gpuobj_alloc seems to be the only ioctl we can use.
    */
   struct kgsl_gpuobj_alloc req = {
      .size = size,
      .flags = KGSL_MEMFLAGS_VBO,
      .va_len = 0, /* seems to be unused? */
   };

   if (flags & TU_SPARSE_VMA_REPLAYABLE)
      req.flags |= KGSL_MEMFLAGS_USE_CPU_MAP;

   if (!(flags & TU_SPARSE_VMA_MAP_ZERO))
      req.flags |= KGSL_MEMFLAGS_VBO_NO_MAP_ZERO;

   req.flags |= kgsl_align_flag(align);

   int ret;

   ret = safe_ioctl(dev->physical_device->local_fd,
                    IOCTL_KGSL_GPUOBJ_ALLOC, &req);
   if (ret) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "GPUOBJ_ALLOC failed (%s)", strerror(errno));
   }

   struct tu_bo *bo = tu_device_lookup_bo(dev, req.id);
   assert(bo && bo->gem_handle == 0);

   *bo = (struct tu_bo) {
      .gem_handle = req.id,
      .size = req.mmapsize,
      .name = NULL,
      .refcnt = 1,
      .shared_fd = -1,
      .base = base,
   };

   if (flags & TU_SPARSE_VMA_REPLAYABLE) {
      VkResult result = kgsl_bo_user_map(dev, bo, client_iova);
      if (result != VK_SUCCESS) {
         kgsl_free_virtual_bo(dev, bo);
         return result;
      }
   } else {
      /* For some cursed reason, the ioctl doesn't return the GPU address so
       * we have to query it.
       */
      struct kgsl_gpumem_get_info info = {
         .id = req.id,
      };

      ret = safe_ioctl(dev->physical_device->local_fd,
                       IOCTL_KGSL_GPUMEM_GET_INFO, &info);
      if (ret) {
         int err = errno;
         kgsl_free_virtual_bo(dev, bo);
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "GPUMEM_GET_INFO failed (%s)", strerror(err));
      }

      bo->iova = info.gpuaddr;
   }

   out_vma->kgsl.virtual_bo = bo;
   *out_iova = bo->iova;
   return VK_SUCCESS;
}

static void
kgsl_sparse_vma_finish(struct tu_device *dev,
                       struct tu_sparse_vma *vma)
{
   kgsl_free_virtual_bo(dev, vma->kgsl.virtual_bo);
}

static VkResult
get_kgsl_prop(int fd, unsigned int type, void *value, size_t size)
{
   struct kgsl_device_getproperty getprop = {
      .type = type,
      .value = value,
      .sizebytes = size,
   };

   return safe_ioctl(fd, IOCTL_KGSL_DEVICE_GETPROPERTY, &getprop)
             ? VK_ERROR_UNKNOWN
             : VK_SUCCESS;
}

static bool
kgsl_is_memory_type_supported(int fd, uint32_t flags)
{
   struct kgsl_gpumem_alloc_id req_alloc = {
      .flags = flags,
      .size = 0x1000,
   };

   int ret = safe_ioctl(fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req_alloc);
   if (ret) {
      return false;
   }

   /* The kernel echoes back the *actual* flags it used. Some KGSL
    * versions silently strip unsupported flags (e.g. IOCOHERENT on
    * GPUs that lack IO-coherence) instead of failing the ioctl.
    * Detect this by checking the requested bits are still present.
    */
   bool supported = (req_alloc.flags & flags) == flags;

   struct kgsl_gpumem_free_id req_free = { .id = req_alloc.id };

   safe_ioctl(fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req_free);

   return supported;
}

static bool
kgsl_is_virtual_bo_supported(int fd)
{
   bool supported = false;
   struct kgsl_gpuobj_alloc req_alloc_parent = {
      .size = 0x2000,
      .flags = KGSL_MEMFLAGS_VBO,
   };
   struct kgsl_gpumem_alloc_id req_alloc_child = {
      .size = 0x1000,
   };
   struct kgsl_gpumem_bind_range req_range = {};
   struct kgsl_gpumem_bind_ranges req_ranges = {};
   struct kgsl_gpumem_free_id req_free_child = {};
   struct kgsl_gpuobj_free req_free_parent = {};

   int ret = safe_ioctl(fd, IOCTL_KGSL_GPUOBJ_ALLOC, &req_alloc_parent);
   if (ret) {
      return false;
   }

   ret = safe_ioctl(fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req_alloc_child);
   if (ret) {
      goto free_parent;
   }

   req_range = {
      .child_offset = 0,
      .target_offset = 0,
      .length = 0x1000,
      .child_id = req_alloc_child.id,
      .op = KGSL_GPUMEM_RANGE_OP_BIND,
   };

   req_ranges = {
      .ranges = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&req_range)),
      .ranges_nents = 1,
      .ranges_size = sizeof(req_range),
      .id = req_alloc_parent.id,
      .flags = 0,
   };

   ret = safe_ioctl(fd, IOCTL_KGSL_GPUMEM_BIND_RANGES, &req_ranges);
   if (ret) {
      goto free_child;
   }

   supported = true;

free_child:
   req_free_child = { .id = req_alloc_child.id };
   safe_ioctl(fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req_free_child);

free_parent:
   req_free_parent = { .id = req_alloc_parent.id };
   safe_ioctl(fd, IOCTL_KGSL_GPUOBJ_FREE, &req_free_parent);

   return supported;
}

static bool
kgsl_is_virtual_bo_cpu_map_supported(int fd)
{
   const uint64_t flags = KGSL_MEMFLAGS_VBO | KGSL_MEMFLAGS_USE_CPU_MAP;
   struct kgsl_gpuobj_alloc req = {
      .size = 0x2000,
      .flags = flags,
   };

   int ret = safe_ioctl(fd, IOCTL_KGSL_GPUOBJ_ALLOC, &req);
   if (ret)
      return false;

   bool supported = (req.flags & flags) == flags;

   struct kgsl_gpuobj_free req_free = { .id = req.id };
   safe_ioctl(fd, IOCTL_KGSL_GPUOBJ_FREE, &req_free);

   return supported;
}

enum kgsl_syncobj_state {
   KGSL_SYNCOBJ_STATE_UNSIGNALED,
   KGSL_SYNCOBJ_STATE_SIGNALED,
   KGSL_SYNCOBJ_STATE_TS,
   KGSL_SYNCOBJ_STATE_FD,
};

struct kgsl_syncobj
{
   struct vk_object_base base;
   enum kgsl_syncobj_state state;

   struct tu_queue *queue;
   uint32_t timestamp;

   int fd;
};

static void
kgsl_syncobj_init(struct kgsl_syncobj *s, bool signaled)
{
   s->state =
      signaled ? KGSL_SYNCOBJ_STATE_SIGNALED : KGSL_SYNCOBJ_STATE_UNSIGNALED;

   s->timestamp = UINT32_MAX;
   s->fd = -1;
}

static void
kgsl_syncobj_reset(struct kgsl_syncobj *s)
{
   if (s->state == KGSL_SYNCOBJ_STATE_FD && s->fd >= 0) {
      ASSERTED int ret = close(s->fd);
      assert(ret == 0);
   }

   s->state = KGSL_SYNCOBJ_STATE_UNSIGNALED;
   s->timestamp = UINT32_MAX;
   s->fd = -1;
}

static void
kgsl_syncobj_destroy(struct kgsl_syncobj *s)
{
   kgsl_syncobj_reset(s);
}

static void
kgsl_syncobj_set_signaled(struct kgsl_syncobj *s)
{
   kgsl_syncobj_reset(s);
   s->state = KGSL_SYNCOBJ_STATE_SIGNALED;
}

static int
kgsl_queue_init_pending_wait(struct tu_device *dev, struct tu_queue *queue)
{
   struct kgsl_syncobj *pending = static_cast<struct kgsl_syncobj *>(
      vk_zalloc(&dev->vk.alloc, sizeof(*pending), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!pending)
      return -ENOMEM;

   kgsl_syncobj_init(pending, true);
   queue->kgsl_pending_wait = pending;
   queue->kgsl_last_bind_ts = 0;
   queue->kgsl_has_bind_ts = false;
   queue->kgsl_submit_has_timeline_signal = false;
   queue->kgsl_coalescer = NULL;
   return 0;
}

static void
kgsl_queue_finish_pending_wait(struct tu_device *dev, struct tu_queue *queue)
{
   struct kgsl_syncobj *pending = queue->kgsl_pending_wait;
   if (!pending)
      return;

   kgsl_syncobj_destroy(pending);
   vk_free(&dev->vk.alloc, pending);
   queue->kgsl_pending_wait = NULL;
}

static VkResult
kgsl_sync_error(struct tu_device *device, const char *operation, int error)
{
   VkResult result = VK_ERROR_UNKNOWN;
   if (error == ENOMEM)
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
   else if (error == EMFILE || error == ENFILE)
      result = VK_ERROR_TOO_MANY_OBJECTS;

   return vk_errorf(device, result, "KGSL %s failed: %s", operation, strerror(error));
}

static VkResult
kgsl_syncobj_dup(struct tu_device *device, const struct kgsl_syncobj *s, struct kgsl_syncobj *out)
{
   struct kgsl_syncobj copy = *s;
   if (s->state == KGSL_SYNCOBJ_STATE_FD) {
      copy.fd = os_dupfd_cloexec(s->fd);
      if (copy.fd < 0)
         return kgsl_sync_error(device, "sync FD duplication", errno);
   }
   *out = copy;
   return VK_SUCCESS;
}

/* return true if timestamp a is greater (more recent) then b
 * this relies on timestamps never having a difference > (1<<31)
 */
static inline bool
timestamp_cmp(uint32_t a, uint32_t b)
{
   return static_cast<int32_t>(a - b) >= 0;
}

/* Cap merged command objects well below KGSL's large-cmdlist limit, and stay
 * synchronous until a queue accumulates a burst of unretired timestamps.
 */
constexpr uint32_t KGSL_COALESCE_MAX_CMDS = 128;
constexpr uint32_t KGSL_COALESCE_MAX_SIGNALS = 16;
constexpr uint32_t KGSL_COALESCE_BURST_THRESHOLD = 8;

/* Per-queue burst-coalescing submitter.
 *
 * Each IOCTL_KGSL_GPU_COMMAND incurs per-batch kernel dispatcher overhead,
 * while passing multiple IBs in one ioctl amortizes it. Submissions remain
 * synchronous (and no worker thread is spawned) while fewer than
 * KGSL_COALESCE_BURST_THRESHOLD timestamps are unretired. During a burst, a
 * lazily spawned worker drains pending_cmds immediately with no timer delay so
 * forward progress holds even without a fence wait.
 *
 * Lock ordering: device->submit_mutex -> coalescer->lock. The worker never
 * acquires device->submit_mutex or another queue's coalescer lock.
 */
struct kgsl_submit_coalescer
{
   struct tu_device *device;
   int fd;
   uint32_t context_id;

   uint32_t barrier_bo_id;
   struct kgsl_command_object barrier_cmd;

   mtx_t lock;
   cnd_t work_cond;
   cnd_t done_cond;
   thrd_t thread;
   bool thread_started;
   bool stop;
   bool submitting;

   /* Atomic mirror of pending_count > 0 for lock-free empty-submit checks. */
   bool has_pending;
   bool pending_sealed;

   uint32_t next_ts;
   uint32_t last_assigned_ts;
   uint32_t last_submitted_ts;
   uint32_t last_retired_ts;
   VkResult error;

   uint32_t pending_ts;
   uint32_t pending_count;
   struct kgsl_command_object pending_cmds[KGSL_COALESCE_MAX_CMDS];

   uint32_t pending_signal_count;
   struct vk_sync *pending_signals[KGSL_COALESCE_MAX_SIGNALS];
};

static void
kgsl_coalescer_note_retired_raw(struct kgsl_submit_coalescer *coalescer,
                                uint32_t timestamp)
{
   uint32_t cur =
      __atomic_load_n(&coalescer->last_retired_ts, __ATOMIC_RELAXED);
   while (tu_fence_before(cur, timestamp)) {
      if (__atomic_compare_exchange_n(&coalescer->last_retired_ts, &cur,
                                      timestamp, true,
                                      __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
         break;
      }
   }
}

static void
kgsl_coalescer_note_retired(struct tu_queue *queue, uint32_t timestamp)
{
   if (queue->kgsl_coalescer)
      kgsl_coalescer_note_retired_raw(queue->kgsl_coalescer, timestamp);
}

static void
kgsl_coalescer_refresh_retired(struct kgsl_submit_coalescer *coalescer)
{
   struct kgsl_cmdstream_readtimestamp_ctxtid read = {
      .context_id = coalescer->context_id,
      .type = KGSL_TIMESTAMP_RETIRED,
   };

   if (safe_ioctl(coalescer->fd, IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID,
                  &read) == 0) {
      kgsl_coalescer_note_retired_raw(coalescer, read.timestamp);
   }
}

static void
kgsl_coalescer_clear_pending_locked(struct kgsl_submit_coalescer *coalescer)
{
   coalescer->pending_count = 0;
   coalescer->pending_signal_count = 0;
   coalescer->pending_sealed = false;
   __atomic_store_n(&coalescer->has_pending, false, __ATOMIC_RELEASE);
}

static void
kgsl_coalescer_submit_pending_locked(struct kgsl_submit_coalescer *coalescer)
{
   assert(!coalescer->submitting && coalescer->pending_count > 0);

   if (coalescer->error != VK_SUCCESS) {
      kgsl_coalescer_clear_pending_locked(coalescer);
      cnd_broadcast(&coalescer->done_cond);
      return;
   }

   struct kgsl_command_object cmds[KGSL_COALESCE_MAX_CMDS];
   const uint32_t count = coalescer->pending_count;
   const uint32_t batch_ts = coalescer->pending_ts;
   memcpy(cmds, coalescer->pending_cmds, count * sizeof(cmds[0]));
   kgsl_coalescer_clear_pending_locked(coalescer);
   coalescer->submitting = true;

   mtx_unlock(&coalescer->lock);

   struct kgsl_gpu_command req = {
      .flags = KGSL_CMDBATCH_SUBMIT_IB_LIST,
      .cmdlist = reinterpret_cast<uintptr_t>(cmds),
      .cmdsize = sizeof(cmds[0]),
      .numcmds = count,
      .context_id = coalescer->context_id,
      .timestamp = batch_ts,
   };

   int ret = safe_ioctl(coalescer->fd, IOCTL_KGSL_GPU_COMMAND, &req);
   VkResult lost_result = VK_SUCCESS;
   if (ret) {
      const int error = errno;
      lost_result = vk_device_set_lost(&coalescer->device->vk,
                                       "submit failed: %s\n", strerror(error));
   }

   mtx_lock(&coalescer->lock);
   coalescer->submitting = false;
   if (ret == 0) {
      __atomic_store_n(&coalescer->last_submitted_ts, batch_ts,
                       __ATOMIC_RELEASE);
   } else {
      if (coalescer->error == VK_SUCCESS)
         __atomic_store_n(&coalescer->error, lost_result, __ATOMIC_RELEASE);
      kgsl_coalescer_clear_pending_locked(coalescer);
   }

   cnd_broadcast(&coalescer->done_cond);
   if (coalescer->pending_count > 0 && !coalescer->stop)
      cnd_signal(&coalescer->work_cond);
}

static int
kgsl_coalescer_worker(void *arg)
{
   struct kgsl_submit_coalescer *coalescer =
      static_cast<struct kgsl_submit_coalescer *>(arg);

   u_thread_setname("tu:kgsl_submit");

   mtx_lock(&coalescer->lock);
   while (true) {
      while (!coalescer->stop &&
             (coalescer->pending_count == 0 || coalescer->submitting)) {
         cnd_wait(&coalescer->work_cond, &coalescer->lock);
      }
      if (coalescer->stop)
         break;
      kgsl_coalescer_submit_pending_locked(coalescer);
   }
   mtx_unlock(&coalescer->lock);
   return 0;
}

static struct kgsl_submit_coalescer *
kgsl_coalescer_create(struct tu_device *dev)
{
   const int fd = dev->physical_device->local_fd;
   struct kgsl_submit_coalescer *coalescer =
      static_cast<struct kgsl_submit_coalescer *>(
         vk_zalloc(&dev->vk.alloc, sizeof(*coalescer), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE));
   if (!coalescer)
      return NULL;

   /* Allocate a standalone barrier IB directly through KGSL so its lifetime is
    * independent of device BO teardown order in tu_DestroyDevice. On A6XX,
    * CACHE_FLUSH_TS writes a dummy sequence dword into the same page past the
    * IB payload, so keep the BO GPU-writable there.
    */
   const bool is_a7xx_plus = dev->physical_device->info->chip >= A7XX;
   struct kgsl_gpumem_alloc_id alloc_req = {
      .flags = static_cast<unsigned int>(
         (KGSL_CACHEMODE_WRITECOMBINE << KGSL_CACHEMODE_SHIFT) |
         (is_a7xx_plus ? KGSL_MEMFLAGS_GPUREADONLY : 0u)),
      .size = os_page_size,
   };
   if (safe_ioctl(fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &alloc_req)) {
      vk_free(&dev->vk.alloc, coalescer);
      return NULL;
   }

   uint64_t mmap_offset = static_cast<uint64_t>(alloc_req.id) << 12;
   void *mapped = mmap(NULL, alloc_req.mmapsize, PROT_READ | PROT_WRITE,
                       MAP_SHARED, fd, mmap_offset);
   if (mapped == MAP_FAILED) {
      struct kgsl_gpumem_free_id free_req = { .id = alloc_req.id };
      safe_ioctl(fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
      vk_free(&dev->vk.alloc, coalescer);
      return NULL;
   }

   /* Replace the kernel's inter-batch ringbuffer CACHE_FLUSH_TS between
    * merged submits. Primary command buffers already clean CCU color and
    * depth in tu_EndCommandBuffer and invalidate CCU, LRZ, and UCHE with WFI
    * in tu_init_hw; match tu6_emit_flushes ordering for UCHE, blit cache, CP
    * memory writes, idle, and ME synchronization.
    */
   uint32_t *dwords = static_cast<uint32_t *>(mapped);
   uint32_t count = 0;
   if (is_a7xx_plus) {
      dwords[count++] = pm4_pkt7_hdr(CP_EVENT_WRITE7, 1);
      dwords[count++] = CP_EVENT_WRITE7_0(.event = CACHE_CLEAN,
                                          .write_src = EV_WRITE_USER_32B,
                                          .write_dst = EV_DST_RAM,
                                          .write_enabled = false).value;
      dwords[count++] = pm4_pkt7_hdr(CP_EVENT_WRITE7, 1);
      dwords[count++] = CP_EVENT_WRITE7_0(.event = CCU_RESOLVE_CLEAN,
                                          .write_src = EV_WRITE_USER_32B,
                                          .write_dst = EV_DST_RAM,
                                          .write_enabled = false).value;
   } else {
      /* A6XX maps FD_CACHE_CLEAN to CACHE_FLUSH_TS with a dummy seqno write. */
      const uint64_t seqno_iova = alloc_req.gpuaddr + 256;
      dwords[count++] = pm4_pkt7_hdr(CP_EVENT_WRITE, 4);
      dwords[count++] = CP_EVENT_WRITE_0_EVENT(CACHE_FLUSH_TS);
      dwords[count++] = static_cast<uint32_t>(seqno_iova);
      dwords[count++] = static_cast<uint32_t>(seqno_iova >> 32);
      dwords[count++] = 0;
      dwords[count++] = pm4_pkt7_hdr(CP_EVENT_WRITE, 1);
      dwords[count++] = CP_EVENT_WRITE_0_EVENT(CACHE_INVALIDATE);
   }
   dwords[count++] = pm4_pkt7_hdr(CP_WAIT_MEM_WRITES, 0);
   dwords[count++] = pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0);
   dwords[count++] = pm4_pkt7_hdr(CP_WAIT_FOR_ME, 0);
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   munmap(mapped, alloc_req.mmapsize);

   if (mtx_init(&coalescer->lock, mtx_plain) != thrd_success)
      goto fail_bo;
   if (cnd_init(&coalescer->work_cond) != thrd_success)
      goto fail_lock;
   if (cnd_init(&coalescer->done_cond) != thrd_success)
      goto fail_work_cond;

   coalescer->device = dev;
   coalescer->fd = fd;
   coalescer->barrier_bo_id = alloc_req.id;
   coalescer->barrier_cmd = (struct kgsl_command_object) {
      .gpuaddr = alloc_req.gpuaddr,
      .size = count * sizeof(uint32_t),
      .flags = KGSL_CMDLIST_IB,
      .id = alloc_req.id,
   };
   coalescer->next_ts = 1;
   coalescer->error = VK_SUCCESS;
   return coalescer;

fail_work_cond:
   cnd_destroy(&coalescer->work_cond);
fail_lock:
   mtx_destroy(&coalescer->lock);
fail_bo: {
      struct kgsl_gpumem_free_id free_req = { .id = alloc_req.id };
      safe_ioctl(fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
      vk_free(&dev->vk.alloc, coalescer);
      return NULL;
   }
}

static void
kgsl_coalescer_set_context(struct kgsl_submit_coalescer *coalescer,
                           uint32_t context_id)
{
   coalescer->context_id = context_id;
}

static void
kgsl_coalescer_stop(struct kgsl_submit_coalescer *coalescer)
{
   /* tu_queue_finish runs after device BOs are freed in tu_DestroyDevice, so
    * discard any unflushed batch (only possible if the caller destroyed a
    * non-idle device) instead of submitting references to freed BOs.
    */
   mtx_lock(&coalescer->lock);
   coalescer->stop = true;
   kgsl_coalescer_clear_pending_locked(coalescer);
   cnd_signal(&coalescer->work_cond);
   const bool join_thread = coalescer->thread_started;
   mtx_unlock(&coalescer->lock);

   if (join_thread) {
      thrd_join(coalescer->thread, NULL);
      coalescer->thread_started = false;
   }
}

static void
kgsl_coalescer_destroy(struct tu_device *dev,
                       struct kgsl_submit_coalescer *coalescer)
{
   assert(!coalescer->thread_started);

   struct kgsl_gpumem_free_id free_req = { .id = coalescer->barrier_bo_id };
   safe_ioctl(coalescer->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);

   cnd_destroy(&coalescer->done_cond);
   cnd_destroy(&coalescer->work_cond);
   mtx_destroy(&coalescer->lock);
   vk_free(&dev->vk.alloc, coalescer);
}

static VkResult
kgsl_queue_flush_to(struct tu_queue *queue, uint32_t timestamp)
{
   struct kgsl_submit_coalescer *coalescer = queue->kgsl_coalescer;
   if (!coalescer)
      return VK_SUCCESS;

   uint32_t submitted =
      __atomic_load_n(&coalescer->last_submitted_ts, __ATOMIC_ACQUIRE);
   if (timestamp_cmp(submitted, timestamp))
      return __atomic_load_n(&coalescer->error, __ATOMIC_ACQUIRE);

   mtx_lock(&coalescer->lock);
   while (coalescer->error == VK_SUCCESS &&
          !timestamp_cmp(coalescer->last_submitted_ts, timestamp)) {
      if (coalescer->submitting) {
         cnd_wait(&coalescer->done_cond, &coalescer->lock);
      } else if (coalescer->pending_count > 0) {
         kgsl_coalescer_submit_pending_locked(coalescer);
      } else {
         break;
      }
   }
   VkResult result = coalescer->error;
   mtx_unlock(&coalescer->lock);
   return result;
}

/* Prevent later submissions from merging into a currently buffered batch once
 * an empty submission has handed out its timestamp to a new signal.
 */
static void
kgsl_coalescer_seal_pending(struct tu_queue *queue)
{
   struct kgsl_submit_coalescer *coalescer = queue->kgsl_coalescer;
   if (!coalescer || !__atomic_load_n(&coalescer->has_pending, __ATOMIC_ACQUIRE))
      return;

   mtx_lock(&coalescer->lock);
   if (coalescer->pending_count > 0)
      coalescer->pending_sealed = true;
   mtx_unlock(&coalescer->lock);
}

static bool
kgsl_coalescer_signals_consumed(const struct kgsl_submit_coalescer *coalescer,
                                const struct vk_sync_wait *waits,
                                uint32_t wait_count)
{
   if (coalescer->pending_sealed)
      return false;

   /* Merging B into A's batch is deadlock-free only when no host wait, export,
    * or other queue can observe A before B finishes. Fences never appear in
    * waits, timeline signals set pending_sealed, and a binary semaphore can be
    * waited on only once, so checking that every signal from A appears in B's
    * waits proves A's completion is solely consumed by B.
    */
   for (uint32_t sig_idx = 0; sig_idx < coalescer->pending_signal_count;
        sig_idx++) {
      const struct vk_sync *target = coalescer->pending_signals[sig_idx];
      bool found = false;
      for (uint32_t wait_idx = 0; wait_idx < wait_count; wait_idx++) {
         if (waits[wait_idx].sync == target) {
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }

   return true;
}

static void
kgsl_coalescer_record_signals(struct kgsl_submit_coalescer *coalescer,
                              const struct vk_sync_signal *signals,
                              uint32_t signal_count,
                              bool has_timeline_signal)
{
   if (has_timeline_signal || signal_count > KGSL_COALESCE_MAX_SIGNALS) {
      coalescer->pending_signal_count = 0;
      coalescer->pending_sealed = true;
      return;
   }

   for (uint32_t idx = 0; idx < signal_count; idx++)
      coalescer->pending_signals[idx] = signals[idx].sync;
   coalescer->pending_signal_count = signal_count;
   coalescer->pending_sealed = false;
}

enum kgsl_enqueue_status {
   KGSL_ENQUEUE_BUFFERED,
   KGSL_ENQUEUE_SYNC,
   KGSL_ENQUEUE_ERROR,
};

static enum kgsl_enqueue_status
kgsl_coalescer_try_enqueue(struct kgsl_submit_coalescer *coalescer,
                           const struct kgsl_command_object *cmds,
                           uint32_t num_cmds,
                           const struct vk_sync_wait *waits,
                           uint32_t wait_count,
                           const struct vk_sync_signal *signals,
                           uint32_t signal_count,
                           bool has_timeline_signal,
                           uint32_t *out_ts,
                           VkResult *out_error)
{
   assert(num_cmds > 0 && num_cmds < KGSL_COALESCE_MAX_CMDS);

   mtx_lock(&coalescer->lock);
   if (coalescer->error != VK_SUCCESS) {
      *out_error = coalescer->error;
      mtx_unlock(&coalescer->lock);
      return KGSL_ENQUEUE_ERROR;
   }

   bool drained_full = false;
   if (coalescer->pending_count > 0) {
      const bool consumed =
         kgsl_coalescer_signals_consumed(coalescer, waits, wait_count);
      const bool fits =
         (coalescer->pending_count + 1 + num_cmds) <= KGSL_COALESCE_MAX_CMDS;
      if (consumed && fits) {
         coalescer->pending_cmds[coalescer->pending_count++] =
            coalescer->barrier_cmd;
         memcpy(&coalescer->pending_cmds[coalescer->pending_count], cmds,
                num_cmds * sizeof(*cmds));
         coalescer->pending_count += num_cmds;
         kgsl_coalescer_record_signals(coalescer, signals, signal_count,
                                       has_timeline_signal);
         *out_ts = coalescer->pending_ts;
         mtx_unlock(&coalescer->lock);
         return KGSL_ENQUEUE_BUFFERED;
      }

      drained_full = consumed && !fits;
      while (coalescer->pending_count > 0 && coalescer->error == VK_SUCCESS) {
         if (coalescer->submitting)
            cnd_wait(&coalescer->done_cond, &coalescer->lock);
         else
            kgsl_coalescer_submit_pending_locked(coalescer);
      }
      if (coalescer->error != VK_SUCCESS) {
         *out_error = coalescer->error;
         mtx_unlock(&coalescer->lock);
         return KGSL_ENQUEUE_ERROR;
      }
   }

   bool want_buffer = coalescer->submitting || drained_full;
   if (!want_buffer) {
      uint32_t retired =
         __atomic_load_n(&coalescer->last_retired_ts, __ATOMIC_ACQUIRE);
      if (tu_fence_before(retired, coalescer->last_assigned_ts) &&
          (coalescer->last_assigned_ts - retired) >=
             KGSL_COALESCE_BURST_THRESHOLD) {
         kgsl_coalescer_refresh_retired(coalescer);
         retired =
            __atomic_load_n(&coalescer->last_retired_ts, __ATOMIC_RELAXED);
         want_buffer =
            tu_fence_before(retired, coalescer->last_assigned_ts) &&
            (coalescer->last_assigned_ts - retired) >=
               KGSL_COALESCE_BURST_THRESHOLD;
      }
   }

   if (want_buffer && !coalescer->thread_started) {
      if (thrd_create(&coalescer->thread, kgsl_coalescer_worker, coalescer) ==
          thrd_success) {
         coalescer->thread_started = true;
      } else {
         want_buffer = false;
      }
   }

   if (want_buffer) {
      const uint32_t batch_ts = coalescer->next_ts++;
      coalescer->last_assigned_ts = batch_ts;
      coalescer->pending_ts = batch_ts;
      memcpy(coalescer->pending_cmds, cmds, num_cmds * sizeof(*cmds));
      coalescer->pending_count = num_cmds;
      __atomic_store_n(&coalescer->has_pending, true, __ATOMIC_RELEASE);
      kgsl_coalescer_record_signals(coalescer, signals, signal_count,
                                    has_timeline_signal);
      if (!coalescer->submitting)
         cnd_signal(&coalescer->work_cond);
      *out_ts = batch_ts;
      mtx_unlock(&coalescer->lock);
      return KGSL_ENQUEUE_BUFFERED;
   }

   while (coalescer->submitting && coalescer->error == VK_SUCCESS)
      cnd_wait(&coalescer->done_cond, &coalescer->lock);
   if (coalescer->error != VK_SUCCESS) {
      *out_error = coalescer->error;
      mtx_unlock(&coalescer->lock);
      return KGSL_ENQUEUE_ERROR;
   }

   coalescer->submitting = true;
   const uint32_t sync_ts = coalescer->next_ts++;
   coalescer->last_assigned_ts = sync_ts;
   *out_ts = sync_ts;
   mtx_unlock(&coalescer->lock);
   return KGSL_ENQUEUE_SYNC;
}

static VkResult
kgsl_coalescer_begin_sync(struct kgsl_submit_coalescer *coalescer,
                          uint32_t *out_ts)
{
   mtx_lock(&coalescer->lock);
   while (coalescer->error == VK_SUCCESS &&
          (coalescer->submitting || coalescer->pending_count > 0)) {
      if (coalescer->submitting)
         cnd_wait(&coalescer->done_cond, &coalescer->lock);
      else
         kgsl_coalescer_submit_pending_locked(coalescer);
   }
   if (coalescer->error != VK_SUCCESS) {
      VkResult result = coalescer->error;
      mtx_unlock(&coalescer->lock);
      return result;
   }

   coalescer->submitting = true;
   const uint32_t sync_ts = coalescer->next_ts++;
   coalescer->last_assigned_ts = sync_ts;
   *out_ts = sync_ts;
   mtx_unlock(&coalescer->lock);
   return VK_SUCCESS;
}

static void
kgsl_coalescer_end_sync(struct kgsl_submit_coalescer *coalescer,
                        uint32_t timestamp,
                        VkResult result)
{
   mtx_lock(&coalescer->lock);
   coalescer->submitting = false;
   if (result == VK_SUCCESS) {
      __atomic_store_n(&coalescer->last_submitted_ts, timestamp,
                       __ATOMIC_RELEASE);
   } else if (coalescer->error == VK_SUCCESS) {
      __atomic_store_n(&coalescer->error, result, __ATOMIC_RELEASE);
      kgsl_coalescer_clear_pending_locked(coalescer);
   }
   cnd_broadcast(&coalescer->done_cond);
   if (coalescer->pending_count > 0 && !coalescer->stop)
      cnd_signal(&coalescer->work_cond);
   mtx_unlock(&coalescer->lock);
}

static int
timestamp_to_fd(struct tu_queue *queue, uint32_t timestamp)
{
   if (kgsl_queue_flush_to(queue, timestamp) != VK_SUCCESS) {
      errno = EPROTO;
      return -1;
   }

   int fd;
   struct kgsl_timestamp_event event = {
      .type = KGSL_TIMESTAMP_EVENT_FENCE,
      .timestamp = timestamp,
      .context_id = queue->msm_queue_id,
      .priv = &fd,
      .len = sizeof(fd),
   };

   int ret = safe_ioctl(queue->device->fd, IOCTL_KGSL_TIMESTAMP_EVENT, &event);
   if (ret)
      return -1;

   return fd;
}

static int
kgsl_syncobj_ts_to_fd(const struct kgsl_syncobj *syncobj)
{
   assert(syncobj->state == KGSL_SYNCOBJ_STATE_TS);
   return timestamp_to_fd(syncobj->queue, syncobj->timestamp);
}

static uint32_t
max_ts(uint32_t a, uint32_t b)
{
   return timestamp_cmp(a, b) ? a : b;
}

static uint32_t
min_ts(uint32_t a, uint32_t b)
{
   return timestamp_cmp(a, b) ? b : a;
}

static int
get_relative_ms(uint64_t abs_timeout_ns)
{
   if (abs_timeout_ns >= INT64_MAX)
      /* We can assume that a wait with a value this high is a forever wait
       * and return -1 here as it's the infinite timeout for ppoll() while
       * being the highest unsigned integer value for the wait KGSL IOCTL
       */
      return -1;

   uint64_t cur_time_ns = os_time_get_nano();
   if (abs_timeout_ns <= cur_time_ns)
      return 0;

   uint64_t relative_ns = abs_timeout_ns - cur_time_ns;
   uint64_t relative_ms = relative_ns / 1000000 + (relative_ns % 1000000 != 0);
   return relative_ms > INT_MAX ? -1 : relative_ms;
}

static VkResult
kgsl_timestamp_error(
   struct tu_device *device, unsigned int context_id, unsigned int timestamp, const char *operation, int error)
{
   if (error == ETIMEDOUT)
      return VK_TIMEOUT;

   /* - EPROTO - Device faulted since the last check;
    * - ENOENT - Context has been detached.
    */
   if (error == EDEADLK || error == EPROTO || error == ENOENT)
      return vk_device_set_lost(&device->vk, "KGSL timestamp %s failed: context %u, timestamp %u, errno %d (%s)",
                                operation, context_id, timestamp, error, strerror(error));

   return vk_errorf(device, VK_ERROR_UNKNOWN, "KGSL timestamp %s failed: context %u, timestamp %u, errno %d (%s)",
                    operation, context_id, timestamp, error, strerror(error));
}

static VkResult
kgsl_poll_timestamp(struct tu_queue *queue, unsigned int timestamp)
{
   struct tu_device *device = queue->device;
   const unsigned int context_id = queue->msm_queue_id;
   struct kgsl_cmdstream_readtimestamp_ctxtid read = {
      .context_id = context_id,
      .type = KGSL_TIMESTAMP_RETIRED,
   };

   if (safe_ioctl(device->fd, IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID, &read))
      return vk_errorf(device, VK_ERROR_UNKNOWN, "KGSL timestamp read failed: context %u, timestamp %u, errno %d (%s)",
                       context_id, timestamp, errno, strerror(errno));

   kgsl_coalescer_note_retired(queue, read.timestamp);
   return timestamp_cmp(read.timestamp, timestamp) ? VK_SUCCESS : VK_TIMEOUT;
}

/* safe_ioctl is not enough as restarted waits would not adjust the timeout
 * which could lead to waiting substantially longer than requested
 */
static VkResult
wait_timestamp_safe(struct tu_queue *queue, unsigned int timestamp, uint64_t abs_timeout_ns)
{
   VkResult flush_result = kgsl_queue_flush_to(queue, timestamp);
   if (flush_result != VK_SUCCESS)
      return flush_result;

   struct tu_device *device = queue->device;
   const unsigned int context_id = queue->msm_queue_id;
   struct kgsl_device_waittimestamp_ctxtid wait = {
      .context_id = context_id,
      .timestamp = timestamp,
   };

   while (true) {
      int timeout_ms = get_relative_ms(abs_timeout_ns);
      if (timeout_ms == 0)
         return kgsl_poll_timestamp(queue, timestamp);

      wait.timeout = timeout_ms;
      int ret = ioctl(device->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait);
      if (ret == 0) {
         kgsl_coalescer_note_retired(queue, timestamp);
         return VK_SUCCESS;
      }

      const int error = errno;
      if (error != EINTR && error != EAGAIN)
         return kgsl_timestamp_error(device, context_id, timestamp, "wait", error);
   }
}

static VkResult
kgsl_queue_wait_fence(struct tu_queue *queue, uint32_t fence,
                      uint64_t timeout_ns)
{
   uint64_t abs_timeout_ns = os_time_get_absolute_timeout(timeout_ns);

   return wait_timestamp_safe(queue, fence, abs_timeout_ns);
}

static VkResult
kgsl_syncobj_wait(struct tu_device *device,
                  struct kgsl_syncobj *s,
                  uint64_t abs_timeout_ns)
{
   if (s->state == KGSL_SYNCOBJ_STATE_UNSIGNALED) {
      /* If this syncobj is unsignaled we need to wait for it to resolve to a
       * valid syncobj prior to letting the rest of the wait continue, this
       * avoids needing kernel support for wait-before-signal semantics.
       */

      if (abs_timeout_ns == 0)
         return VK_TIMEOUT; // If this is a simple poll then we can return early

      mtx_lock(&device->submit_mutex);
      struct timespec abstime;
      timespec_from_nsec(&abstime, abs_timeout_ns);

      while (s->state == KGSL_SYNCOBJ_STATE_UNSIGNALED) {
         int ret;
         if (abs_timeout_ns == UINT64_MAX) {
            ret = u_cnd_monotonic_wait(&device->timeline_cond,
                                       &device->submit_mutex);
         } else {
            ret = u_cnd_monotonic_timedwait(&device->timeline_cond,
                                            &device->submit_mutex, &abstime);
         }
         if (ret != thrd_success) {
            mtx_unlock(&device->submit_mutex);
            if (ret == thrd_timedout)
               return VK_TIMEOUT;

            return vk_errorf(device, VK_ERROR_UNKNOWN, "KGSL pending sync wait failed: %d", ret);
         }
      }

      mtx_unlock(&device->submit_mutex);
   }

   switch (s->state) {
   case KGSL_SYNCOBJ_STATE_SIGNALED:
      return VK_SUCCESS;

   case KGSL_SYNCOBJ_STATE_UNSIGNALED:
      return VK_TIMEOUT;

   case KGSL_SYNCOBJ_STATE_TS: {
      return wait_timestamp_safe(s->queue, s->timestamp, abs_timeout_ns);
   }

   case KGSL_SYNCOBJ_STATE_FD: {
      int ret = sync_wait(s->fd, get_relative_ms(abs_timeout_ns));
      if (ret) {
         const int error = errno;
         if (error == ETIME)
            return VK_TIMEOUT;

         return vk_errorf(device, VK_ERROR_UNKNOWN, "KGSL sync FD wait failed: fd %d, errno %d (%s)", s->fd, error,
                          strerror(error));
      } else {
         return VK_SUCCESS;
      }
   }

   default:
      UNREACHABLE("invalid syncobj state");
   }
}

#define kgsl_syncobj_foreach_state(syncobjs, filter)                                                                   \
   for (uint32_t i = 0; i < count && (sync = syncobjs[i]); i++)                                                        \
      if (sync->state == filter)

static VkResult
kgsl_syncobj_wait_any(struct tu_device* device, struct kgsl_syncobj **syncobjs, uint32_t count, uint64_t abs_timeout_ns)
{
   if (count == 0)
      return VK_TIMEOUT;
   else if (count == 1)
      return kgsl_syncobj_wait(device, syncobjs[0], abs_timeout_ns);

   uint32_t num_fds = 0;
   struct tu_queue *queue = NULL;
   struct kgsl_syncobj *sync = NULL;

   /* Simple case, we already have a signal one */
   kgsl_syncobj_foreach_state(syncobjs, KGSL_SYNCOBJ_STATE_SIGNALED)
      return VK_SUCCESS;

   kgsl_syncobj_foreach_state(syncobjs, KGSL_SYNCOBJ_STATE_FD)
      num_fds++;

   /* If we have TS from different queues we cannot compare them and would
    * have to convert them into FDs
    */
   bool convert_ts_to_fd = false;
   kgsl_syncobj_foreach_state(syncobjs, KGSL_SYNCOBJ_STATE_TS) {
      if (queue != NULL && sync->queue != queue) {
         convert_ts_to_fd = true;
         break;
      }
      queue = sync->queue;
   }

   /* If we have no FD nor TS syncobjs then we can return immediately */
   if (num_fds == 0 && queue == NULL)
      return VK_TIMEOUT;

   VkResult result = VK_TIMEOUT;

   struct u_vector poll_fds = { 0 };
   uint32_t lowest_timestamp = 0;

   const bool use_poll = convert_ts_to_fd || num_fds > 0;
   if (use_poll)
      u_vector_init(&poll_fds, 4, sizeof(struct pollfd));

   uint32_t owned_fds = 0;

   if (convert_ts_to_fd) {
      kgsl_syncobj_foreach_state(syncobjs, KGSL_SYNCOBJ_STATE_TS) {
         struct pollfd *poll_fd = static_cast<struct pollfd *>(u_vector_add(&poll_fds));
         poll_fd->fd = timestamp_to_fd(sync->queue, sync->timestamp);
         if (poll_fd->fd < 0) {
            result = kgsl_sync_error(device, "timestamp fence creation", errno);
            goto finish;
         }
         owned_fds++;
         poll_fd->events = POLLIN;
      }
   } else {
      /* TSs could be merged by finding the one with the lowest timestamp */
      bool first_ts = true;
      kgsl_syncobj_foreach_state(syncobjs, KGSL_SYNCOBJ_STATE_TS) {
         if (first_ts || timestamp_cmp(lowest_timestamp, sync->timestamp)) {
            first_ts = false;
            lowest_timestamp = sync->timestamp;
         }
      }

      if (num_fds && queue) {
         struct pollfd *poll_fd = static_cast<struct pollfd *>(u_vector_add(&poll_fds));
         poll_fd->fd = timestamp_to_fd(queue, lowest_timestamp);
         if (poll_fd->fd < 0) {
            result = kgsl_sync_error(device, "timestamp fence creation", errno);
            goto finish;
         }
         owned_fds++;
         poll_fd->events = POLLIN;
      }
   }

   if (num_fds) {
      kgsl_syncobj_foreach_state(syncobjs, KGSL_SYNCOBJ_STATE_FD) {
         struct pollfd *poll_fd = static_cast<struct pollfd *>(u_vector_add(&poll_fds));
         poll_fd->fd = sync->fd;
         poll_fd->events = POLLIN;
      }
   }

   if (!use_poll) {
      result = wait_timestamp_safe(queue, lowest_timestamp, MIN2(abs_timeout_ns, INT64_MAX));
   } else {
      int ret, i;

      struct pollfd *fds = static_cast<struct pollfd *>(poll_fds.data);
      uint32_t fds_count = u_vector_length(&poll_fds);
      do {
         ret = poll(fds, fds_count, get_relative_ms(abs_timeout_ns));
         if (ret > 0) {
            for (i = 0; i < fds_count; i++) {
               if (fds[i].revents & (POLLERR | POLLNVAL)) {
                  errno = EINVAL;
                  ret = -1;
                  break;
               }
            }
            break;
         } else if (ret == 0) {
            errno = ETIME;
            break;
         }
      } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

      const int error = errno;
      if (ret > 0) {
         result = VK_SUCCESS;
      } else if (ret == 0) {
         result = VK_TIMEOUT;
      } else {
         result =
            vk_errorf(device, VK_ERROR_UNKNOWN, "KGSL sync FD poll failed: errno %d (%s)", error, strerror(error));
      }
   }

finish:
   for (uint32_t i = 0; i < owned_fds; i++)
      close(((struct pollfd *) poll_fds.data)[i].fd);
   u_vector_finish(&poll_fds);
   return result;
}

static VkResult
kgsl_syncobj_export(struct tu_device *device, struct kgsl_syncobj *s, int *pFd)
{
   if (!pFd)
      return VK_SUCCESS;

   switch (s->state) {
   case KGSL_SYNCOBJ_STATE_SIGNALED:
   case KGSL_SYNCOBJ_STATE_UNSIGNALED:
      /* Getting a sync FD from an unsignaled syncobj is UB in Vulkan */
      *pFd = -1;
      return VK_SUCCESS;

   case KGSL_SYNCOBJ_STATE_FD: {
      int fd = os_dupfd_cloexec(s->fd);
      if (fd < 0)
         return kgsl_sync_error(device, "sync FD export", errno);
      *pFd = fd;
      return VK_SUCCESS;
   }

   case KGSL_SYNCOBJ_STATE_TS: {
      int fd = kgsl_syncobj_ts_to_fd(s);
      if (fd < 0)
         return kgsl_sync_error(device, "timestamp fence export", errno);
      *pFd = fd;
      return VK_SUCCESS;
   }

   default:
      UNREACHABLE("Invalid syncobj state");
   }
}

static VkResult
kgsl_syncobj_import(struct kgsl_syncobj *s, int fd)
{
   kgsl_syncobj_reset(s);
   if (fd >= 0) {
      s->state = KGSL_SYNCOBJ_STATE_FD;
      s->fd = fd;
   } else {
      s->state = KGSL_SYNCOBJ_STATE_SIGNALED;
   }

   return VK_SUCCESS;
}

/* Merges multiple kgsl_syncobjs into a single one which is only signalled
 * after all submitted syncobjs are signalled
 */
static VkResult
kgsl_syncobj_merge(struct tu_device *device,
                   const struct kgsl_syncobj **syncobjs,
                   uint32_t count,
                   struct kgsl_syncobj *out)
{
   struct kgsl_syncobj ret;
   kgsl_syncobj_init(&ret, true);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < count; ++i) {
      const struct kgsl_syncobj *sync = syncobjs[i];
      if (sync->state == KGSL_SYNCOBJ_STATE_SIGNALED)
         continue;
      if (sync->state == KGSL_SYNCOBJ_STATE_UNSIGNALED) {
         kgsl_syncobj_reset(&ret);
         *out = ret;
         return VK_SUCCESS;
      }

      if (ret.state == KGSL_SYNCOBJ_STATE_SIGNALED) {
         /* If `ret` wasn't assigned before - just dup the `sync` into it. */
         result = kgsl_syncobj_dup(device, sync, &ret);
         if (result != VK_SUCCESS)
            goto fail;
         continue;
      }

      if (ret.state == KGSL_SYNCOBJ_STATE_TS && sync->state == KGSL_SYNCOBJ_STATE_TS && ret.queue == sync->queue) {
         /* On the same queue we can pick the highest TS, since we wait for all. */
         ret.timestamp = max_ts(ret.timestamp, sync->timestamp);
         continue;
      }

      if (ret.state == KGSL_SYNCOBJ_STATE_TS) {
         /* Queues don't match or sync is an FD - convert aggregate `ret` to FD. */
         int fd = kgsl_syncobj_ts_to_fd(&ret);
         if (fd < 0) {
            result = kgsl_sync_error(device, "timestamp fence creation", errno);
            goto fail;
         }
         ret.fd = fd;
         ret.state = KGSL_SYNCOBJ_STATE_FD;
      }

      int sync_fd = sync->fd;
      if (sync->state == KGSL_SYNCOBJ_STATE_TS) {
         sync_fd = kgsl_syncobj_ts_to_fd(sync);
         if (sync_fd < 0) {
            result = kgsl_sync_error(device, "timestamp fence creation", errno);
            goto fail;
         }
      }

      int fd = sync_merge("tu_sync", ret.fd, sync_fd);
      const int error = errno;
      if (sync->state == KGSL_SYNCOBJ_STATE_TS)
         close(sync_fd);
      if (fd < 0) {
         result = kgsl_sync_error(device, "sync FD merge", error);
         goto fail;
      }
      close(ret.fd);
      ret.fd = fd;
   }

   *out = ret;
   return VK_SUCCESS;

fail:
   kgsl_syncobj_destroy(&ret);
   return result;
}

struct vk_kgsl_syncobj
{
   struct vk_sync vk;
   struct kgsl_syncobj syncobj;
};

static VkResult
vk_kgsl_sync_init(struct vk_device *device,
                  struct vk_sync *sync,
                  uint64_t initial_value)
{
   struct vk_kgsl_syncobj *s = container_of(sync, struct vk_kgsl_syncobj, vk);
   kgsl_syncobj_init(&s->syncobj, initial_value != 0);
   return VK_SUCCESS;
}

static void
vk_kgsl_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct vk_kgsl_syncobj *s = container_of(sync, struct vk_kgsl_syncobj, vk);
   kgsl_syncobj_destroy(&s->syncobj);
}

static VkResult
vk_kgsl_sync_reset(struct vk_device *device, struct vk_sync *sync)
{
   struct vk_kgsl_syncobj *s = container_of(sync, struct vk_kgsl_syncobj, vk);
   kgsl_syncobj_reset(&s->syncobj);
   return VK_SUCCESS;
}

static VkResult
vk_kgsl_sync_move(struct vk_device *device,
                  struct vk_sync *dst,
                  struct vk_sync *src)
{
   struct vk_kgsl_syncobj *d = container_of(dst, struct vk_kgsl_syncobj, vk);
   struct vk_kgsl_syncobj *s = container_of(src, struct vk_kgsl_syncobj, vk);
   kgsl_syncobj_reset(&d->syncobj);
   d->syncobj = s->syncobj;
   kgsl_syncobj_init(&s->syncobj, false);
   return VK_SUCCESS;
}

static VkResult
vk_kgsl_sync_wait(struct vk_device *_device,
                  struct vk_sync *sync,
                  uint64_t wait_value,
                  enum vk_sync_wait_flags wait_flags,
                  uint64_t abs_timeout_ns)
{
   struct tu_device *device = container_of(_device, struct tu_device, vk);
   struct vk_kgsl_syncobj *s = container_of(sync, struct vk_kgsl_syncobj, vk);

   if (wait_flags & VK_SYNC_WAIT_PENDING)
      return VK_SUCCESS;

   return kgsl_syncobj_wait(device, &s->syncobj, abs_timeout_ns);
}

static VkResult
vk_kgsl_sync_wait_many(struct vk_device *_device,
                       uint32_t wait_count,
                       const struct vk_sync_wait *waits,
                       enum vk_sync_wait_flags wait_flags,
                       uint64_t abs_timeout_ns)
{
   struct tu_device *device = container_of(_device, struct tu_device, vk);

   if (wait_flags & VK_SYNC_WAIT_PENDING)
      return VK_SUCCESS;

   if (wait_flags & VK_SYNC_WAIT_ANY) {
      struct kgsl_syncobj *syncobjs[wait_count];
      for (uint32_t i = 0; i < wait_count; i++) {
         syncobjs[i] =
            &container_of(waits[i].sync, struct vk_kgsl_syncobj, vk)->syncobj;
      }

      return kgsl_syncobj_wait_any(device, syncobjs, wait_count,
                                   abs_timeout_ns);
   } else {
      for (uint32_t i = 0; i < wait_count; i++) {
         struct vk_kgsl_syncobj *s =
            container_of(waits[i].sync, struct vk_kgsl_syncobj, vk);

         VkResult result =
            kgsl_syncobj_wait(device, &s->syncobj, abs_timeout_ns);
         if (result != VK_SUCCESS)
            return result;
      }
      return VK_SUCCESS;
   }
}

static VkResult
vk_kgsl_sync_import_sync_file(struct vk_device *device,
                              struct vk_sync *sync,
                              int fd)
{
   struct vk_kgsl_syncobj *s = container_of(sync, struct vk_kgsl_syncobj, vk);
   if (fd >= 0) {
      fd = os_dupfd_cloexec(fd);
      if (fd < 0) {
         mesa_loge("vk_kgsl_sync_import_sync_file: dup failed: %s",
                   strerror(errno));
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   return kgsl_syncobj_import(&s->syncobj, fd);
}

static VkResult
vk_kgsl_sync_export_sync_file(struct vk_device *device,
                              struct vk_sync *sync,
                              int *pFd)
{
   struct vk_kgsl_syncobj *s = container_of(sync, struct vk_kgsl_syncobj, vk);
   return kgsl_syncobj_export(container_of(device, struct tu_device, vk), &s->syncobj, pFd);
}

const struct vk_sync_type vk_kgsl_sync_type = {
   .size = sizeof(struct vk_kgsl_syncobj),
   .features = static_cast<enum vk_sync_features>(
               VK_SYNC_FEATURE_BINARY |
                VK_SYNC_FEATURE_GPU_WAIT |
                VK_SYNC_FEATURE_GPU_MULTI_WAIT |
                VK_SYNC_FEATURE_CPU_WAIT |
                VK_SYNC_FEATURE_CPU_RESET |
                VK_SYNC_FEATURE_WAIT_ANY |
                VK_SYNC_FEATURE_WAIT_PENDING),
   .init = vk_kgsl_sync_init,
   .finish = vk_kgsl_sync_finish,
   .reset = vk_kgsl_sync_reset,
   .move = vk_kgsl_sync_move,
   .wait = vk_kgsl_sync_wait,
   .wait_many = vk_kgsl_sync_wait_many,
   .import_sync_file = vk_kgsl_sync_import_sync_file,
   .export_sync_file = vk_kgsl_sync_export_sync_file,
};

struct tu_kgsl_queue_submit {
   struct util_dynarray commands;
   struct util_dynarray ranges;
   struct util_dynarray bind_cmds;
   struct tu_sparse_vma *cur_vma;
   unsigned cur_vma_range_start;
};

static void
kgsl_submit_free(struct tu_device *device, struct tu_kgsl_queue_submit *submit)
{
   util_dynarray_fini(&submit->commands);
   util_dynarray_fini(&submit->ranges);
   util_dynarray_fini(&submit->bind_cmds);
   vk_free(&device->vk.alloc, submit);
}

static void *
kgsl_submit_create(struct tu_device *device)
{
   struct tu_kgsl_queue_submit *submit =
      p_atomic_xchg(&device->kgsl_cached_submit,
                    static_cast<struct tu_kgsl_queue_submit *>(NULL));
   if (submit) {
      util_dynarray_clear(&submit->commands);
      util_dynarray_clear(&submit->ranges);
      util_dynarray_clear(&submit->bind_cmds);
      submit->cur_vma = NULL;
      submit->cur_vma_range_start = 0;
      return submit;
   }

   return vk_zalloc(&device->vk.alloc, sizeof(struct tu_kgsl_queue_submit), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
}

static void
kgsl_submit_finish(struct tu_device *device,
                   void *_submit)
{
   struct tu_kgsl_queue_submit *submit =
      static_cast<struct tu_kgsl_queue_submit *>(_submit);

   /* Avoid retaining unusually large one-off submit arrays across calls. */
   constexpr unsigned max_cached_bytes = 64 * 1024;
   if (submit->commands.capacity > max_cached_bytes || submit->ranges.capacity > max_cached_bytes ||
       submit->bind_cmds.capacity > max_cached_bytes) {
      kgsl_submit_free(device, submit);
      return;
   }

   /* tu_submit_finish may run after submit_mutex is unlocked, so swap
    * atomically and free any displaced instance.
    */
   struct tu_kgsl_queue_submit *prev =
      p_atomic_xchg(&device->kgsl_cached_submit, submit);
   if (prev)
      kgsl_submit_free(device, prev);
}

static void
kgsl_submit_add_entries(struct tu_device *device, void *_submit,
                        struct tu_cs_entry *entries, unsigned num_entries)
{
   if (num_entries == 0)
      return;

   struct tu_kgsl_queue_submit *submit =
      static_cast<struct tu_kgsl_queue_submit *>(_submit);

   struct kgsl_command_object *cmds = static_cast<struct kgsl_command_object *>(
      util_dynarray_grow(&submit->commands, struct kgsl_command_object,
                      num_entries));

   for (unsigned i = 0; i < num_entries; i++) {
      cmds[i] = (struct kgsl_command_object) {
         .gpuaddr = entries[i].bo->iova + entries[i].offset,
         .size = entries[i].size,
         .flags = KGSL_CMDLIST_IB,
         .id = entries[i].bo->gem_handle,
      };
   }
}

static void
kgsl_submit_add_bind(struct tu_device *device,
                     void *_submit,
                     struct tu_sparse_vma *vma, uint64_t vma_offset,
                     struct tu_bo *bo, uint64_t bo_offset,
                     uint64_t size)
{
   struct tu_kgsl_queue_submit *submit =
      static_cast<struct tu_kgsl_queue_submit *>(_submit);

   if (vma != submit->cur_vma) {
      unsigned range_count =
         util_dynarray_num_elements(&submit->ranges,
                                    struct kgsl_gpumem_bind_range);
      if (submit->cur_vma) {
         struct kgsl_gpu_aux_command_bind *last_bind =
            util_dynarray_top_ptr(&submit->bind_cmds,
                                  struct kgsl_gpu_aux_command_bind);
         last_bind->numranges = range_count - submit->cur_vma_range_start;
      }

      struct kgsl_gpu_aux_command_bind bind = {
         .rangeslist = submit->ranges.size,
         .numranges = 0,
         .rangesize = sizeof(struct kgsl_gpumem_bind_range),
         .target = vma->kgsl.virtual_bo->gem_handle,
      };


      util_dynarray_append(&submit->bind_cmds, bind);

      submit->cur_vma = vma;
      submit->cur_vma_range_start = range_count;
   }

   struct kgsl_gpumem_bind_range range = {
      .child_offset = bo_offset,
      .target_offset = vma_offset,
      .length = size,
      .child_id = bo ? bo->gem_handle : 0,
      .op = bo ? KGSL_GPUMEM_RANGE_OP_BIND : KGSL_GPUMEM_RANGE_OP_UNBIND,
   };

   util_dynarray_append(&submit->ranges, range);
}

/* We don't know the actual CPU pointers until we've finished adding all the
 * bind commands, so we put the offset from the base instead. We need to write
 * the actual pointer after all the ranges are added. We also need to fill out
 * of the size of the last command.
 */
static void
kgsl_bind_finalize(struct tu_kgsl_queue_submit *submit)
{
   unsigned range_count =
      util_dynarray_num_elements(&submit->ranges,
                                 struct kgsl_gpumem_bind_range);
   struct kgsl_gpu_aux_command_bind *last_bind =
      util_dynarray_top_ptr(&submit->bind_cmds,
                            struct kgsl_gpu_aux_command_bind);
   last_bind->numranges = range_count - submit->cur_vma_range_start;

   util_dynarray_foreach (&submit->bind_cmds,
                          struct kgsl_gpu_aux_command_bind, bind) {
      bind->rangeslist += static_cast<uint64_t>(reinterpret_cast<uintptr_t>(submit->ranges.data));
   }
}

union kgsl_syncpoint_data {
   struct kgsl_cmd_syncpoint_timestamp ts;
   struct kgsl_cmd_syncpoint_fence fn;
};

static void
kgsl_fill_syncpoint(const struct kgsl_syncobj *sync,
                    union kgsl_syncpoint_data *data,
                    struct kgsl_command_syncpoint *out)
{
   if (sync->state == KGSL_SYNCOBJ_STATE_TS) {
      data->ts.context_id = sync->queue->msm_queue_id;
      data->ts.timestamp = sync->timestamp;
      *out = {
         .priv = reinterpret_cast<uintptr_t>(&data->ts),
         .size = sizeof(data->ts),
         .type = KGSL_CMD_SYNCPOINT_TYPE_TIMESTAMP,
      };
   } else if (sync->state == KGSL_SYNCOBJ_STATE_FD) {
      data->fn.fd = sync->fd;
      *out = {
         .priv = reinterpret_cast<uintptr_t>(&data->fn),
         .size = sizeof(data->fn),
         .type = KGSL_CMD_SYNCPOINT_TYPE_FENCE,
      };
   } else {
      UNREACHABLE("invalid syncobj state");
   }
}

/* Handle a submission with no GPU commands or sparse binds without calling
 * IOCTL_KGSL_GPU_COMMAND. Submitting with no commands does not advance the
 * KGSL GPU timeline (and older kernels return an incremented timestamp that
 * never signals).
 *
 * External waits (sync_file FDs and cross-queue timestamps) are merged into
 * queue->kgsl_pending_wait in addition to any outgoing signals, so later
 * submissions and signals on the same queue (including vkQueueWaitIdle) stay
 * ordered behind them even when signal_count is zero or only a fence is
 * signaled.
 */
static VkResult
kgsl_queue_submit_empty(struct tu_queue *queue,
                        struct vk_sync_wait *waits,
                        uint32_t wait_count,
                        struct vk_sync_signal *signals,
                        uint32_t signal_count)
{
   struct kgsl_syncobj *pending = queue->kgsl_pending_wait;
   assert(pending != NULL);

   /* Drop a previously carried fence FD once it has signaled to avoid holding
    * stale FDs or issuing needless sync_merge ioctls on repeated empty submits.
    */
   if (pending->state == KGSL_SYNCOBJ_STATE_FD && sync_wait(pending->fd, 0) == 0) {
      kgsl_syncobj_set_signaled(pending);
   }

   struct kgsl_syncobj last_submit_sync;
   if (queue->fence >= 0) {
      last_submit_sync = (struct kgsl_syncobj) {
         .state = KGSL_SYNCOBJ_STATE_TS,
         .queue = queue,
         .timestamp = static_cast<uint32_t>(queue->fence),
         .fd = -1,
      };
   } else {
      kgsl_syncobj_init(&last_submit_sync, true);
   }

   STACK_ARRAY(const struct kgsl_syncobj *, ext_waits, wait_count + 1);
   if (!ext_waits)
      return vk_error(queue->device, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t ext_count = 0;
   if (pending->state != KGSL_SYNCOBJ_STATE_SIGNALED)
      ext_waits[ext_count++] = pending;

   bool has_new_ext_wait = false;
   for (uint32_t i = 0; i < wait_count; i++) {
      const struct kgsl_syncobj *sync = &container_of(waits[i].sync, struct vk_kgsl_syncobj, vk)->syncobj;
      assert(sync->state != KGSL_SYNCOBJ_STATE_UNSIGNALED);

      if (sync->state == KGSL_SYNCOBJ_STATE_SIGNALED)
         continue;

      if (sync->state == KGSL_SYNCOBJ_STATE_TS && sync->queue == queue) {
         if (last_submit_sync.state == KGSL_SYNCOBJ_STATE_SIGNALED)
            last_submit_sync = *sync;
         else
            last_submit_sync.timestamp = max_ts(last_submit_sync.timestamp, sync->timestamp);
         continue;
      }

      ext_waits[ext_count++] = sync;
      has_new_ext_wait = true;
   }

   struct kgsl_syncobj new_pending;
   kgsl_syncobj_init(&new_pending, true);
   const struct kgsl_syncobj *eff_pending = pending;
   if (has_new_ext_wait) {
      VkResult result = kgsl_syncobj_merge(queue->device, ext_waits, ext_count, &new_pending);
      if (result != VK_SUCCESS) {
         STACK_ARRAY_FINISH(ext_waits);
         return result;
      }
      assert(new_pending.state != KGSL_SYNCOBJ_STATE_UNSIGNALED);
      eff_pending = &new_pending;
   }
   STACK_ARRAY_FINISH(ext_waits);

   if (signal_count == 0) {
      if (has_new_ext_wait) {
         kgsl_syncobj_destroy(pending);
         *pending = new_pending;
      }
      return VK_SUCCESS;
   }

   const struct kgsl_syncobj *sig_waits[2] = {
      eff_pending,
      &last_submit_sync,
   };
   struct kgsl_syncobj wait_sync;
   VkResult result = kgsl_syncobj_merge(queue->device, sig_waits, 2, &wait_sync);
   if (result != VK_SUCCESS) {
      kgsl_syncobj_destroy(&new_pending);
      return result;
   }
   assert(wait_sync.state != KGSL_SYNCOBJ_STATE_UNSIGNALED);

   if (signal_count == 1) {
      /* Move instead of duplicating the syncobj, as we do not need to keep
       * the original one around.
       */
      struct kgsl_syncobj *signal_sync = &container_of(signals[0].sync, struct vk_kgsl_syncobj, vk)->syncobj;
      kgsl_syncobj_reset(signal_sync);
      *signal_sync = wait_sync;
   } else {
      STACK_ARRAY(struct kgsl_syncobj, copies, signal_count);
      if (!copies) {
         kgsl_syncobj_destroy(&wait_sync);
         kgsl_syncobj_destroy(&new_pending);
         return vk_error(queue->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      for (uint32_t i = 0; i < signal_count; i++) {
         result = kgsl_syncobj_dup(queue->device, &wait_sync, &copies[i]);
         if (result != VK_SUCCESS) {
            for (uint32_t j = 0; j < i; j++)
               kgsl_syncobj_destroy(&copies[j]);
            STACK_ARRAY_FINISH(copies);
            kgsl_syncobj_destroy(&wait_sync);
            kgsl_syncobj_destroy(&new_pending);
            return result;
         }
      }
      for (uint32_t i = 0; i < signal_count; i++) {
         struct kgsl_syncobj *signal_sync = &container_of(signals[i].sync, struct vk_kgsl_syncobj, vk)->syncobj;
         kgsl_syncobj_reset(signal_sync);
         *signal_sync = copies[i];
      }
      STACK_ARRAY_FINISH(copies);
      kgsl_syncobj_destroy(&wait_sync);
   }

   if (has_new_ext_wait) {
      kgsl_syncobj_destroy(pending);
      *pending = new_pending;
   }

   kgsl_coalescer_seal_pending(queue);

   return VK_SUCCESS;
}

static VkResult
kgsl_queue_submit(struct tu_queue *queue, void *_submit,
                  struct vk_sync_wait *waits, uint32_t wait_count,
                  struct vk_sync_signal *signals, uint32_t signal_count,
                  struct tu_u_trace_submission_data *u_trace_submission_data)
{
   struct tu_kgsl_queue_submit *submit =
      static_cast<struct tu_kgsl_queue_submit *>(_submit);

#if HAVE_PERFETTO
   uint64_t start_ts = tu_perfetto_begin_submit();
#endif

   if (submit->commands.size == 0 && submit->bind_cmds.size == 0) {
      return kgsl_queue_submit_empty(queue, waits, wait_count, signals, signal_count);
   }

   struct kgsl_syncobj *pending = queue->kgsl_pending_wait;
   assert(pending != NULL);
   const bool has_pending_wait = pending->state != KGSL_SYNCOBJ_STATE_SIGNALED;
   const uint32_t total_wait_count = wait_count + (has_pending_wait ? 1 : 0);

   VkResult result = VK_SUCCESS;
   bool profiling_submitted = false;

   if (submit->bind_cmds.size != 0)
      kgsl_bind_finalize(submit);

   /* Pass syncpoints directly to KGSL to avoid duplicating a single fence FD
    * or issuing timestamp-to-FD and sync_merge ioctls for multiple waits.
    * 32 matches KGSL's internal KGSL_MAX_SYNCPOINTS limit (not exported in
    * msm_kgsl.h); fall back to kgsl_syncobj_merge past that limit.
    */
   constexpr uint32_t max_direct_syncs = 32;
   union kgsl_syncpoint_data sync_data[max_direct_syncs];
   struct kgsl_command_syncpoint syncs[max_direct_syncs];
   uint32_t num_syncs = 0;
   bool need_merge = false;
   bool waited_on_last_bind = false;
   struct kgsl_syncobj merged_sync;
   kgsl_syncobj_init(&merged_sync, true);

   auto get_wait_sync = [&](uint32_t idx) -> const struct kgsl_syncobj * {
      if (idx < wait_count)
         return &container_of(waits[idx].sync, struct vk_kgsl_syncobj, vk)->syncobj;
      return pending;
   };

   for (uint32_t i = 0; i < total_wait_count; i++) {
      const struct kgsl_syncobj *sync = get_wait_sync(i);
      if (sync->state == KGSL_SYNCOBJ_STATE_SIGNALED)
         continue;
      /* KGSL executes GPU command batches on a single drawctxt strictly in
       * timestamp order with a ringbuffer CACHE_FLUSH_TS between batches, while
       * a self-context timestamp syncpoint holds the batch in the kernel until
       * the prior timestamp retires. Primary command buffers also clean CCU in
       * tu_EndCommandBuffer and invalidate UCHE with WFI in tu_init_hw (plus
       * CCU and LRZ on A7XX+), so skip same-queue timestamp waits between
       * command batches. Keep explicit waits for sparse bind submits and while
       * a prior sparse bind on this queue has not yet been explicitly waited
       * on, clearing kgsl_has_bind_ts once a command batch waits on a
       * timestamp at or after kgsl_last_bind_ts.
       */
      if (submit->bind_cmds.size == 0 && sync->state == KGSL_SYNCOBJ_STATE_TS && sync->queue == queue) {
         if (!queue->kgsl_has_bind_ts)
            continue;
         if (!tu_fence_before(sync->timestamp, queue->kgsl_last_bind_ts))
            waited_on_last_bind = true;
      }

      assert(sync->state != KGSL_SYNCOBJ_STATE_UNSIGNALED);

      if (sync->state == KGSL_SYNCOBJ_STATE_TS) {
         result = kgsl_queue_flush_to(sync->queue, sync->timestamp);
         if (result != VK_SUCCESS)
            return result;

         bool coalesced = false;
         for (uint32_t j = 0; j < num_syncs; j++) {
            if (syncs[j].type == KGSL_CMD_SYNCPOINT_TYPE_TIMESTAMP &&
                sync_data[j].ts.context_id == sync->queue->msm_queue_id) {
               sync_data[j].ts.timestamp = max_ts(sync_data[j].ts.timestamp, sync->timestamp);
               coalesced = true;
               break;
            }
         }
         if (coalesced)
            continue;
      }

      if (num_syncs == max_direct_syncs) {
         need_merge = true;
         break;
      }

      kgsl_fill_syncpoint(sync, &sync_data[num_syncs], &syncs[num_syncs]);
      num_syncs++;
   }

   if (unlikely(need_merge)) {
      STACK_ARRAY(const struct kgsl_syncobj *, wait_semaphores, total_wait_count);
      if (!wait_semaphores)
         return vk_error(queue->device, VK_ERROR_OUT_OF_HOST_MEMORY);

      uint32_t eff_wait_count = 0;
      for (uint32_t i = 0; i < total_wait_count; i++) {
         const struct kgsl_syncobj *sync = get_wait_sync(i);
         if (submit->bind_cmds.size == 0 && sync->state == KGSL_SYNCOBJ_STATE_TS && sync->queue == queue) {
            if (!queue->kgsl_has_bind_ts)
               continue;
            if (!tu_fence_before(sync->timestamp, queue->kgsl_last_bind_ts))
               waited_on_last_bind = true;
         }
         wait_semaphores[eff_wait_count++] = sync;
      }
      result = kgsl_syncobj_merge(queue->device, wait_semaphores, eff_wait_count, &merged_sync);
      STACK_ARRAY_FINISH(wait_semaphores);
      if (result != VK_SUCCESS)
         return result;
      assert(merged_sync.state != KGSL_SYNCOBJ_STATE_UNSIGNALED);
      num_syncs = 0;
      if (merged_sync.state != KGSL_SYNCOBJ_STATE_SIGNALED) {
         if (merged_sync.state == KGSL_SYNCOBJ_STATE_TS) {
            result = kgsl_queue_flush_to(merged_sync.queue,
                                         merged_sync.timestamp);
            if (result != VK_SUCCESS) {
               kgsl_syncobj_destroy(&merged_sync);
               return result;
            }
         }
         kgsl_fill_syncpoint(&merged_sync, &sync_data[0], &syncs[0]);
         num_syncs = 1;
      }
   }

   if (u_trace_submission_data) {
      mtx_lock(&queue->device->kgsl_profiling_mutex);
      result =
         tu_suballoc_bo_alloc(&u_trace_submission_data->kgsl.timestamp_bo, &queue->device->kgsl_profiling_suballoc,
                              sizeof(struct kgsl_cmdbatch_profiling_buffer), 4);
      mtx_unlock(&queue->device->kgsl_profiling_mutex);
      if (result != VK_SUCCESS) {
         kgsl_syncobj_destroy(&merged_sync);
         return result;
      }
   }

   struct kgsl_command_object profile_obj = { 0 };

   struct kgsl_cmdbatch_profiling_buffer *profiling_buffer = NULL;
   if (u_trace_submission_data) {
      struct tu_suballoc_bo *bo = &u_trace_submission_data->kgsl.timestamp_bo;

      profile_obj = (struct kgsl_command_object) {
         .offset = bo->iova - bo->bo->iova,
         .gpuaddr = bo->bo->iova,
         .size = sizeof(struct kgsl_cmdbatch_profiling_buffer),
         .flags = KGSL_OBJLIST_MEMOBJ | KGSL_OBJLIST_PROFILE,
         .id = bo->bo->gem_handle,
      };
      profiling_buffer =
         static_cast<struct kgsl_cmdbatch_profiling_buffer *>(tu_suballoc_bo_map(bo));
      memset(profiling_buffer, 0, sizeof(*profiling_buffer));
   }

   int ret;
   uint32_t timestamp = 0;

   if (u_trace_submission_data) {
      struct timespec realtime = {};
      clock_gettime(CLOCK_REALTIME, &realtime);

      struct timespec boottime = {};
      clock_gettime(CLOCK_BOOTTIME, &boottime);

      u_trace_submission_data->kgsl.submit = {
         .realtime_ns = timespec_to_nsec(&realtime),
         .boottime_ns = timespec_to_nsec(&boottime),
      };
   }

   struct kgsl_submit_coalescer *coalescer = queue->kgsl_coalescer;

   if (submit->bind_cmds.size == 0) {
      const uint32_t num_cmds =
         util_dynarray_num_elements(&submit->commands,
                                    struct kgsl_command_object);
      const struct kgsl_command_object *cmds =
         static_cast<const struct kgsl_command_object *>(submit->commands.data);
      bool buffered = false;
      uint32_t sync_ts = 0;

      if (coalescer) {
         const bool can_coalesce =
            num_syncs == 0 && !has_pending_wait &&
            !u_trace_submission_data && !queue->kgsl_has_bind_ts &&
            !FD_RD_DUMP(ENABLE) && num_cmds < KGSL_COALESCE_MAX_CMDS;
         if (can_coalesce) {
            enum kgsl_enqueue_status status = kgsl_coalescer_try_enqueue(
               coalescer, cmds, num_cmds, waits, wait_count,
               signals, signal_count, queue->kgsl_submit_has_timeline_signal,
               &sync_ts, &result);
            if (status == KGSL_ENQUEUE_ERROR) {
               kgsl_syncobj_destroy(&merged_sync);
               goto fail_submit;
            }
            buffered = (status == KGSL_ENQUEUE_BUFFERED);
         } else {
            result = kgsl_coalescer_begin_sync(coalescer, &sync_ts);
            if (result != VK_SUCCESS) {
               kgsl_syncobj_destroy(&merged_sync);
               goto fail_submit;
            }
         }
      }

      if (buffered) {
         timestamp = sync_ts;
      } else {
         struct kgsl_gpu_command req = {
            .flags = KGSL_CMDBATCH_SUBMIT_IB_LIST,
            .cmdlist = reinterpret_cast<uintptr_t>(submit->commands.data),
            .cmdsize = sizeof(struct kgsl_command_object),
            .numcmds = num_cmds,
            .synclist = num_syncs ? reinterpret_cast<uintptr_t>(syncs) : 0,
            .syncsize = sizeof(syncs[0]),
            .numsyncs = num_syncs,
            .context_id = queue->msm_queue_id,
            .timestamp = sync_ts,
         };

         if (profiling_buffer) {
            req.flags |= KGSL_CMDBATCH_PROFILING;
            req.objlist = reinterpret_cast<uintptr_t>(&profile_obj);
            req.objsize = sizeof(profile_obj);
            req.numobjs = 1;
         }

         ret = safe_ioctl(queue->device->physical_device->local_fd,
                          IOCTL_KGSL_GPU_COMMAND, &req);

         const int error = errno;
         /* EPROTO - Device faulted since the last check. */
         profiling_submitted = profiling_buffer && (ret == 0 || error == EPROTO);
         if (ret) {
            result = vk_device_set_lost(&queue->device->vk, "submit failed: %s\n", strerror(error));
            if (coalescer)
               kgsl_coalescer_end_sync(coalescer, sync_ts, result);
            kgsl_syncobj_destroy(&merged_sync);
            goto fail_submit;
         }
         if (coalescer)
            kgsl_coalescer_end_sync(coalescer, sync_ts, VK_SUCCESS);
         timestamp = req.timestamp;
         if (waited_on_last_bind)
            queue->kgsl_has_bind_ts = false;
      }
   } else {
      /* kgsl doesn't support multiple bind commands at once */
      uint32_t i = 0;
      util_dynarray_foreach(&submit->bind_cmds,
                            struct kgsl_gpu_aux_command_bind, bind) {
         bool do_sync = num_syncs > 0 && i == 0;
         uint32_t sync_ts = 0;
         if (coalescer) {
            result = kgsl_coalescer_begin_sync(coalescer, &sync_ts);
            if (result != VK_SUCCESS) {
               kgsl_syncobj_destroy(&merged_sync);
               goto fail_submit;
            }
         }

         struct kgsl_gpu_aux_command_generic aux = {
            .priv = reinterpret_cast<uintptr_t>(bind),
            .size = sizeof(*bind),
            .type = KGSL_GPU_AUX_COMMAND_BIND,
         };

         uint32_t flags = KGSL_GPU_AUX_COMMAND_BIND;
         if (do_sync)
            flags |= KGSL_GPU_AUX_COMMAND_SYNC;

         struct kgsl_gpu_aux_command req = {
            .flags = flags,
            .cmdlist = reinterpret_cast<uintptr_t>(&aux),
            .cmdsize = sizeof(aux),
            .numcmds = 1,
            .synclist = do_sync ? reinterpret_cast<uintptr_t>(syncs) : 0,
            .syncsize = sizeof(syncs[0]),
            .numsyncs = do_sync ? num_syncs : 0,
            .context_id = queue->msm_queue_id,
            .timestamp = sync_ts,
         };
         ret = safe_ioctl(queue->device->physical_device->local_fd,
                          IOCTL_KGSL_GPU_AUX_COMMAND, &req);

         if (ret) {
            const int error = errno;
            result = vk_device_set_lost(&queue->device->vk, "bind submit failed: %s\n", strerror(error));
            if (coalescer)
               kgsl_coalescer_end_sync(coalescer, sync_ts, result);
            kgsl_syncobj_destroy(&merged_sync);
            goto fail_submit;
         }

         if (coalescer)
            kgsl_coalescer_end_sync(coalescer, sync_ts, VK_SUCCESS);
         timestamp = req.timestamp;
         queue->kgsl_last_bind_ts = timestamp;
         queue->kgsl_has_bind_ts = true;
         i++;
      }
   }

#if HAVE_PERFETTO
   if (profiling_buffer) {
      struct tu_perfetto_clocks clocks = { 0 };
      tu_perfetto_end_submit(queue, queue->device->submit_count,
                             start_ts, &clocks);
   }
#endif

   kgsl_syncobj_destroy(&merged_sync);

   /* The kernel now holds the carried external wait ahead of this batch and
    * every subsequent batch on the draw context.
    */
   if (has_pending_wait)
      kgsl_syncobj_set_signaled(pending);

   p_atomic_set(&queue->fence, timestamp);

   for (uint32_t i = 0; i < signal_count; i++) {
      struct kgsl_syncobj *signal_sync =
         &container_of(signals[i].sync, struct vk_kgsl_syncobj, vk)
             ->syncobj;

      kgsl_syncobj_reset(signal_sync);
      signal_sync->state = KGSL_SYNCOBJ_STATE_TS;
      signal_sync->queue = queue;
      signal_sync->timestamp = timestamp;
   }

fail_submit:
   if (result != VK_SUCCESS && u_trace_submission_data && !profiling_submitted) {
      mtx_lock(&queue->device->kgsl_profiling_mutex);
      tu_suballoc_bo_free(&queue->device->kgsl_profiling_suballoc,
                          &u_trace_submission_data->kgsl.timestamp_bo);
      u_trace_submission_data->kgsl.timestamp_bo = {};
      mtx_unlock(&queue->device->kgsl_profiling_mutex);
   }

   return result;
}

static int
kgsl_read_calibrated_ts(int fd, uint64_t *ts)
{
   uint32_t source = KGSL_CALIBRATED_TIME_DOMAIN_DEVICE;
   struct kgsl_read_calibrated_timestamps req = {
      .sources = (uint64_t) (uintptr_t) &source,
      .ts = (uint64_t) (uintptr_t) ts,
      .count = 1,
   };

   if (safe_ioctl(fd, IOCTL_KGSL_READ_CALIBRATED_TIMESTAMPS, &req))
      return -errno;

   return 0;
}

static bool
kgsl_time_domain(VkTimeDomainKHR domain, uint32_t *source)
{
   switch (domain) {
   case VK_TIME_DOMAIN_DEVICE_KHR:
      *source = KGSL_CALIBRATED_TIME_DOMAIN_DEVICE;
      return true;
   case VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR:
      *source = KGSL_CALIBRATED_TIME_DOMAIN_MONOTONIC;
      return true;
   case VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR:
      *source = KGSL_CALIBRATED_TIME_DOMAIN_MONOTONIC_RAW;
      return true;
   default:
      return false;
   }
}

/* KGSL samples all of the requested domains together in the kernel. */
static VkResult
kgsl_device_get_calibrated_timestamps(struct tu_device *dev,
                                      uint32_t count,
                                      const VkCalibratedTimestampInfoKHR *infos,
                                      uint64_t *ts,
                                      uint64_t *max_deviation)
{
   uint32_t sources[KGSL_CALIBRATED_TIME_DOMAIN_MAX];
   uint64_t source_ts[KGSL_CALIBRATED_TIME_DOMAIN_MAX];
   uint32_t source_idx[KGSL_CALIBRATED_TIME_DOMAIN_MAX];
   uint32_t source_count = 0;

   for (uint32_t i = 0; i < KGSL_CALIBRATED_TIME_DOMAIN_MAX; i++)
      source_idx[i] = UINT32_MAX;

   /* Sample each domain only once even if it is requested multiple times. */
   for (uint32_t i = 0; i < count; i++) {
      uint32_t source;
      if (!kgsl_time_domain(infos[i].timeDomain, &source))
         return VK_ERROR_FEATURE_NOT_PRESENT;

      if (source_idx[source] == UINT32_MAX) {
         source_idx[source] = source_count;
         sources[source_count++] = source;
      }
   }

   struct kgsl_read_calibrated_timestamps req = {
      .sources = (uint64_t) (uintptr_t) sources,
      .ts = (uint64_t) (uintptr_t) source_ts,
      .count = source_count,
   };

   /* This may fail after system suspend until the GPU is woken up and KGSL reseeds the CX timer.
    * It's rather awkward since Vulkan doesn't expect the call to fail for such reason,
    * so while misleading, we return the only allowed error.
    */
   if (safe_ioctl(dev->fd, IOCTL_KGSL_READ_CALIBRATED_TIMESTAMPS, &req))
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   for (uint32_t i = 0; i < count; i++) {
      uint32_t source;
      kgsl_time_domain(infos[i].timeDomain, &source);
      ts[i] = source_ts[source_idx[source]];
   }

   /* See vk_time_max_deviation(). */
   uint64_t max_clock_period =
      source_idx[KGSL_CALIBRATED_TIME_DOMAIN_DEVICE] != UINT32_MAX ? dev->vk.device_time_domain_period : 1;
   *max_deviation = req.deviation + max_clock_period;

   return VK_SUCCESS;
}

static VkResult
kgsl_device_init(struct tu_device *dev)
{
   dev->fd = dev->physical_device->local_fd;
   return VK_SUCCESS;
}

static void
kgsl_device_finish(struct tu_device *dev)
{
   struct tu_kgsl_queue_submit *cached =
      p_atomic_xchg(&dev->kgsl_cached_submit,
                    static_cast<struct tu_kgsl_queue_submit *>(NULL));
   if (cached)
      kgsl_submit_free(dev, cached);
}

static int
kgsl_device_get_gpu_timestamp(struct tu_device *dev, uint64_t *ts)
{
   return kgsl_read_calibrated_ts(dev->fd, ts);
}

static int
kgsl_device_get_suspend_count(struct tu_device *dev, uint64_t *suspend_count)
{
   /* kgsl doesn't have a way to get it */
   *suspend_count = 0;
   return 0;
}

static VkResult
kgsl_device_check_status(struct tu_device *device)
{
   for (unsigned i = 0; i < TU_MAX_QUEUE_FAMILIES; i++) {
      for (unsigned q = 0; q < device->queue_count[i]; q++) {
         /* Emulated queues share the real queue's context and have no
          * kernel submitqueue of their own, so skip them.
          */
         if (vk_queue_is_emulated(&device->queues[i][q].vk))
            continue;

         /* KGSL's KGSL_PROP_GPU_RESET_STAT takes the u32 msm_queue_id and returns a
         * KGSL_CTX_STAT_* for the worst reset that happened since the last time it
         * was queried on that queue.
         */
         uint32_t value = device->queues[i][q].msm_queue_id;
         VkResult status = get_kgsl_prop(device->fd, KGSL_PROP_GPU_RESET_STAT,
                                       &value, sizeof(value));
         if (status != VK_SUCCESS)
            return vk_device_set_lost(&device->vk, "Failed to get GPU reset status");

         if (value != KGSL_CTX_STAT_NO_ERROR &&
            value != KGSL_CTX_STAT_INNOCENT_CONTEXT_RESET_EXT) {
            return vk_device_set_lost(&device->vk, "GPU faulted or hung");
         }
      }
   }

   return VK_SUCCESS;
}

static VkDeviceFaultAddressTypeEXT
kgsl_pagefault_address_type(uint32_t fault_type)
{
   if (fault_type & KGSL_PAGEFAULT_TYPE_WRITE)
      return VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT;
   if (fault_type & KGSL_PAGEFAULT_TYPE_READ)
      return VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT;
   return VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT;
}

static void
kgsl_collect_context_faults(int fd, uint32_t context_id,
                            VkDeviceFaultAddressInfoEXT *out_addrs,
                            uint32_t max_addrs, uint32_t *written,
                            uint32_t *total, bool *found_pagefault)
{
   /* KGSL returns EINVAL when the context has not faulted or lacks
    * KGSL_CONTEXT_FAULT_INFO, so treat a failed count query as no faults.
    */
   struct kgsl_fault_report report = {
      .context_id = context_id,
   };
   if (safe_ioctl(fd, IOCTL_KGSL_GET_FAULT_REPORT, &report) || !report.faultnents)
      return;

   const uint32_t nents = MIN2(report.faultnents, 16u);
   struct kgsl_fault faults[16] = {};
   report.faultlist = reinterpret_cast<uintptr_t>(faults);
   report.faultnents = nents;
   report.faultsize = sizeof(faults[0]);
   if (safe_ioctl(fd, IOCTL_KGSL_GET_FAULT_REPORT, &report))
      return;

   uint32_t ctx_pagefaults = 0;
   for (uint32_t idx = 0; idx < nents; idx++) {
      if (faults[idx].type == KGSL_FAULT_TYPE_PAGEFAULT && faults[idx].count > 0)
         ctx_pagefaults += MIN2(faults[idx].count, 1024u);
   }
   if (!ctx_pagefaults)
      return;

   *found_pagefault = true;
   *total += ctx_pagefaults;

   /* Skip fetching the fault payload during count-only or already-full queries. */
   if (!out_addrs || *written >= max_addrs)
      return;

   struct kgsl_pagefault_report *pf_bufs[16] = {};
   uint32_t alloc_counts[16] = {};
   for (uint32_t idx = 0; idx < nents; idx++) {
      if (faults[idx].type != KGSL_FAULT_TYPE_PAGEFAULT || !faults[idx].count)
         continue;
      const uint32_t count = MIN2(faults[idx].count, 1024u);
      pf_bufs[idx] = static_cast<struct kgsl_pagefault_report *>(
         calloc(count, sizeof(struct kgsl_pagefault_report)));
      if (!pf_bufs[idx])
         continue;
      alloc_counts[idx] = count;
      faults[idx].fault = reinterpret_cast<uintptr_t>(pf_bufs[idx]);
      faults[idx].count = count;
      faults[idx].size = sizeof(struct kgsl_pagefault_report);
   }

   if (safe_ioctl(fd, IOCTL_KGSL_GET_FAULT_REPORT, &report) == 0) {
      for (uint32_t idx = 0; idx < nents && *written < max_addrs; idx++) {
         if (!pf_bufs[idx])
            continue;
         const uint32_t count = MIN2(faults[idx].count, alloc_counts[idx]);
         for (uint32_t entry = 0; entry < count && *written < max_addrs; entry++) {
            const struct kgsl_pagefault_report *pf = &pf_bufs[idx][entry];
            out_addrs[(*written)++] = (VkDeviceFaultAddressInfoEXT) {
               .addressType = kgsl_pagefault_address_type(pf->fault_type),
               .reportedAddress = pf->fault_addr,
               .addressPrecision = 1,
            };
         }
      }
   }

   for (uint32_t idx = 0; idx < nents; idx++)
      free(pf_bufs[idx]);
}

static VkResult
kgsl_device_get_fault_info(struct tu_device *device,
                           VkDeviceFaultCountsEXT *counts,
                           VkDeviceFaultInfoEXT *info)
{
   VkDeviceFaultAddressInfoEXT *out_addrs = info ? info->pAddressInfos : NULL;
   const uint32_t max_addrs = out_addrs ? counts->addressInfoCount : 0;
   uint32_t written = 0;
   uint32_t total = 0;
   bool found_pagefault = false;

   counts->vendorInfoCount = 0;
   counts->vendorBinarySize = 0;

   for (unsigned family = 0; family < TU_MAX_QUEUE_FAMILIES; family++) {
      for (int queue_idx = 0; queue_idx < device->queue_count[family]; queue_idx++) {
         if (vk_queue_is_emulated(&device->queues[family][queue_idx].vk))
            continue;
         kgsl_collect_context_faults(device->fd,
                                     device->queues[family][queue_idx].msm_queue_id,
                                     out_addrs, max_addrs, &written, &total,
                                     &found_pagefault);
      }
   }

   if (!info) {
      counts->addressInfoCount = total;
      return VK_SUCCESS;
   }

   counts->addressInfoCount = written;
   if (found_pagefault) {
      snprintf(info->description, sizeof(info->description),
               "GPU page fault detected");
   } else if (vk_device_is_lost(&device->vk)) {
      snprintf(info->description, sizeof(info->description),
               "GPU device lost");
   } else {
      info->description[0] = '\0';
   }

   return written < total ? VK_INCOMPLETE : VK_SUCCESS;
}

static bool
kgsl_is_fault_report_supported(int fd)
{
   /* Kernels implementing IOCTL_KGSL_GET_FAULT_REPORT reject context_id 0 with
    * EINVAL, whereas kernels without the ioctl return ENOTTY.
    */
   struct kgsl_fault_report report = {};
   int ret = safe_ioctl(fd, IOCTL_KGSL_GET_FAULT_REPORT, &report);
   return ret == 0 || errno != ENOTTY;
}

static void
kgsl_device_trace_submission_complete(struct tu_device *device,
                                      struct tu_u_trace_submission_data *u_trace_submission_data)
{
#if HAVE_PERFETTO
   struct tu_suballoc_bo *bo = &u_trace_submission_data->kgsl.timestamp_bo;
   struct kgsl_cmdbatch_profiling_buffer *profiling_buffer =
      static_cast<struct kgsl_cmdbatch_profiling_buffer *>(tu_suballoc_bo_map(bo));

   /* Initially use the current GPU timestamp offset, in case we bail early. */
   u_trace_submission_data->gpu_ts_offset = device->perfetto.kgsl_clocks.gpu_ts_offset;

   /* Bail if somehow no gpu tick data was set. */
   if (!profiling_buffer->gpu_ticks_queued)
      return;

   /* We have submit-time samples of realtime and boottime clocks. We do another
    * sampling here, calculate the drift, and bail if it's larger than 100us.
    */
   struct timespec realtime = {};
   clock_gettime(CLOCK_REALTIME, &realtime);

   struct timespec boottime = {};
   clock_gettime(CLOCK_BOOTTIME, &boottime);

   int64_t drift_ns = ((int64_t) timespec_to_nsec(&realtime) - (int64_t) timespec_to_nsec(&boottime)) -
      ((int64_t) u_trace_submission_data->kgsl.submit.realtime_ns - (int64_t) u_trace_submission_data->kgsl.submit.boottime_ns);
   if (std::abs(drift_ns) > 100000)
      return;

   /* The profiling buffer will contain wall-time of when the submit was queued onto
    * the ring buffer. This value should slot between the wall-times taken just before
    * the submission and after its completion above. Bail if it's outside of that range.
    */
   uint64_t queued_walltime_ns = profiling_buffer->wall_clock_s * NSEC_PER_SEC +
      profiling_buffer->wall_clock_ns;
   if (queued_walltime_ns < u_trace_submission_data->kgsl.submit.realtime_ns ||
       queued_walltime_ns > timespec_to_nsec(&realtime))
      return;

   uint64_t cpu_ns = u_trace_submission_data->kgsl.submit.boottime_ns +
      (queued_walltime_ns - u_trace_submission_data->kgsl.submit.realtime_ns);
   if (cpu_ns > device->perfetto.kgsl_clocks.cpu) {
      struct tu_perfetto_clocks clocks = {
         .cpu = cpu_ns,
         .gpu_ts = tu_device_ticks_to_ns(device, profiling_buffer->gpu_ticks_queued),
         .gpu_ts_offset = device->perfetto.kgsl_clocks.gpu_ts_offset,
      };

      /* Throttle clock syncs by default. But also always emit if a GPU reset
       * requires an updated timestamp offset.
       */
      bool emit_clock_sync = clocks.cpu >= device->perfetto.next_clock_sync_ns;

      /* If the GPU timestamp went backwards, let's set up a timestamp offset that
       * will project the current and all future GPU timestamps to where we would expect
       * them to be given the boot-time delta.
       */
      if (clocks.gpu_ts < device->perfetto.kgsl_clocks.gpu_ts) {
         clocks.gpu_ts_offset = device->perfetto.kgsl_clocks.gpu_ts_offset + device->perfetto.kgsl_clocks.gpu_ts +
            (clocks.cpu - device->perfetto.kgsl_clocks.cpu) - clocks.gpu_ts;
         emit_clock_sync = true;
      }

      device->perfetto.kgsl_clocks = clocks;
      u_trace_submission_data->gpu_ts_offset = clocks.gpu_ts_offset;

      if (emit_clock_sync) {
         tu_perfetto_emit_clock_sync(&clocks);
         device->perfetto.next_clock_sync_ns = clocks.cpu + 30000000;
      }
   }

   /* TODO: The profiling buffer has useful timestamps that we can use to display
    * timespans of when the submission was pending and then executing on the
    * ring buffer.
    */
#endif
}

static const struct tu_knl kgsl_knl_funcs = {
      .name = "kgsl",

      .device_init = kgsl_device_init,
      .device_finish = kgsl_device_finish,
      .device_get_gpu_timestamp = kgsl_device_get_gpu_timestamp,
      .device_get_calibrated_timestamps = kgsl_device_get_calibrated_timestamps,
      .device_get_suspend_count = kgsl_device_get_suspend_count,
      .device_check_status = kgsl_device_check_status,
      .device_get_fault_info = kgsl_device_get_fault_info,
      .device_trace_submission_complete = kgsl_device_trace_submission_complete,
      .submitqueue_new = kgsl_submitqueue_new,
      .submitqueue_close = kgsl_submitqueue_close,
      .bo_init = kgsl_bo_init,
      .bo_init_dmabuf = kgsl_bo_init_dmabuf,
      .bo_export_dmabuf = kgsl_bo_export_dmabuf,
      .bo_map = kgsl_bo_map,
      .bo_sync_cache = kgsl_bo_sync_cache,
      .bo_allow_dump = kgsl_bo_allow_dump,
      .bo_finish = kgsl_bo_finish,
      .submit_create = kgsl_submit_create,
      .submit_finish = kgsl_submit_finish,
      .submit_add_entries = kgsl_submit_add_entries,
      .submit_add_bind = kgsl_submit_add_bind,
      .queue_submit = kgsl_queue_submit,
      .queue_wait_fence = kgsl_queue_wait_fence,
      .sparse_vma_init = kgsl_sparse_vma_init,
      .sparse_vma_finish = kgsl_sparse_vma_finish,
};

static bool
tu_kgsl_get_raytracing(int fd)
{
   uint32_t value;
   int ret = get_kgsl_prop(fd, KGSL_PROP_IS_RAYTRACING_ENABLED, &value, sizeof(value));
   if (ret)
      return false;

   return value;
}

VkResult
tu_knl_kgsl_load(struct tu_instance *instance, int fd)
{
   if (instance->vk.enabled_extensions.KHR_display) {
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "I can't KHR_display");
   }

   struct tu_physical_device *device = static_cast<struct tu_physical_device *>(
      vk_zalloc(&instance->vk.alloc, sizeof(*device), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE));
   if (!device)
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);

   static const char dma_heap_path[] = "/dev/dma_heap/system";
   static const char ion_path[] = "/dev/ion";
   int dma_fd;

   dma_fd = open(dma_heap_path, O_RDONLY | O_CLOEXEC);
   if (dma_fd >= 0) {
      device->kgsl_dma_type = TU_KGSL_DMA_TYPE_DMAHEAP;
   } else {
      dma_fd = open(ion_path, O_RDONLY | O_CLOEXEC);
      if (dma_fd >= 0) {
         /* ION_IOC_FREE available only for legacy ION */
         struct ion_handle_data free = { .handle = 0 };
         if (safe_ioctl(dma_fd, ION_IOC_FREE, &free) >= 0 || errno != ENOTTY)
            device->kgsl_dma_type = TU_KGSL_DMA_TYPE_ION_LEGACY;
         else
            device->kgsl_dma_type = TU_KGSL_DMA_TYPE_ION;
      } else {
         mesa_logw(
            "Unable to open neither %s nor %s, VK_KHR_external_memory_fd would be "
            "unavailable: %s",
            dma_heap_path, ion_path, strerror(errno));
      }
   }

   VkResult result = VK_ERROR_INITIALIZATION_FAILED;

   struct kgsl_devinfo info;
   if (get_kgsl_prop(fd, KGSL_PROP_DEVICE_INFO, &info, sizeof(info)))
      goto fail;

   uint64_t gmem_iova;
   if (get_kgsl_prop(fd, KGSL_PROP_UCHE_GMEM_VADDR, &gmem_iova, sizeof(gmem_iova)))
      goto fail;

   uint32_t highest_bank_bit;
   if (get_kgsl_prop(fd, KGSL_PROP_HIGHEST_BANK_BIT, &highest_bank_bit,
                     sizeof(highest_bank_bit)))
      goto fail;

   uint32_t ubwc_version;
   if (get_kgsl_prop(fd, KGSL_PROP_UBWC_MODE, &ubwc_version,
                     sizeof(ubwc_version)))
      goto fail;

   if (get_kgsl_prop(fd, KGSL_PROP_UCHE_TRAP_BASE, &device->uche_trap_base,
                     sizeof(device->uche_trap_base))) {
      /* It is known to be hardcoded to */
      device->uche_trap_base = 0x1fffffffff000ull;
   }

   /* kgsl version check? */

   device->instance = instance;
   device->master_fd = -1;
   device->local_fd = fd;
   device->kgsl_dma_fd = dma_fd;

   device->dev_id.gpu_id =
      ((info.chip_id >> 24) & 0xff) * 100 +
      ((info.chip_id >> 16) & 0xff) * 10 +
      ((info.chip_id >>  8) & 0xff);
   device->dev_id.chip_id = info.chip_id;
   fd_dev_check_gmem_size(&device->dev_id, info.gmem_sizebytes);
   device->gmem_size = debug_get_num_option("TU_GMEM", info.gmem_sizebytes);
   device->gmem_base = gmem_iova;

   device->has_raytracing = tu_kgsl_get_raytracing(fd);

   uint64_t ts;
   device->has_gpu_timestamp = kgsl_read_calibrated_ts(fd, &ts) == 0;
   device->has_device_fault = kgsl_is_fault_report_supported(fd);

   device->submitqueue_priority_count = 1;
   
   device->timeline_type = vk_sync_timeline_get_type(&vk_kgsl_sync_type);

   device->sync_types[0] = &vk_kgsl_sync_type;
   device->sync_types[1] = &device->timeline_type.sync;
   device->sync_types[2] = NULL;

   device->heap.size = tu_get_system_heap_size(device);
   device->heap.flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

   device->has_iova_align = true;

   /* Even if kernel is new enough, the GPU itself may not support it. */
   device->has_cached_coherent_memory = kgsl_is_memory_type_supported(
      fd, KGSL_MEMFLAGS_IOCOHERENT |
             (KGSL_CACHEMODE_WRITEBACK << KGSL_CACHEMODE_SHIFT));

   device->has_sparse = kgsl_is_virtual_bo_supported(fd);
   device->has_sparse_prr = device->has_sparse;
   device->has_lazy_bos = device->has_sparse;

   /* Capture-replay features also apply to sparse buffers and images, so
    * kernels that reject KGSL_MEMFLAGS_USE_CPU_MAP on virtual BOs cannot
    * advertise them alongside sparseBinding.
    */
   device->has_set_iova =
      kgsl_is_memory_type_supported(fd, KGSL_MEMFLAGS_USE_CPU_MAP) &&
      (!device->has_sparse || kgsl_is_virtual_bo_cpu_map_supported(fd));
   if (get_kgsl_prop(fd, KGSL_PROP_GPU_VA64_SIZE, &device->va_size, sizeof(device->va_size)) != VK_SUCCESS &&
       device->has_sparse) {
      /* Kernels with virtual BOs but without KGSL_PROP_GPU_VA64_SIZE (e.g.
       * 5.10 on A725) place virtual BOs in the same 256 GiB region
       * (0x4000000000-0x8000000000) that newer kernels report. Leaving
       * va_size at 0 would advertise sparseAddressSpaceSize = 0.
       */
      device->va_size = 0x4000000000ull;
   }
   /* We don't actually use the VMA, but set a fake offset so that it doesn't
    * think we're trying to allocate 0 and assert.
    */
   device->va_start = 0x100000000;


   /* preemption is always supported on kgsl */
   device->has_preemption = true;

   /* KGSL doesn't allow writing the perf counter selector as the expectation is to use the uAPI provided for this. */
   device->is_perf_cntr_selectable = false;

   device->ubwc_config.highest_bank_bit = highest_bank_bit;

   /* The other config values can be partially inferred from the UBWC version,
    * but kgsl also hardcodes overrides for specific a6xx versions that we
    * have to follow here. Yuck.
    */
   switch (ubwc_version) {
   case KGSL_UBWC_1_0:
      device->ubwc_config.bank_swizzle_levels = 0x7;
      device->ubwc_config.macrotile_mode = FDL_MACROTILE_4_CHANNEL;
      break;
   case KGSL_UBWC_2_0:
      device->ubwc_config.bank_swizzle_levels = 0x6;
      device->ubwc_config.macrotile_mode = FDL_MACROTILE_4_CHANNEL;
      break;
   case KGSL_UBWC_3_0:
      device->ubwc_config.bank_swizzle_levels = 0x6;
      device->ubwc_config.macrotile_mode = FDL_MACROTILE_4_CHANNEL;
      break;
   case KGSL_UBWC_4_0:
   case KGSL_UBWC_5_0:
   case KGSL_UBWC_6_0:
      device->ubwc_config.bank_swizzle_levels = 0x6;
      device->ubwc_config.macrotile_mode = FDL_MACROTILE_8_CHANNEL;
      break;
   default:
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED, "unknown UBWC version 0x%x", ubwc_version);
      goto fail;
   }

   /* kgsl unfortunately hardcodes some settings for certain GPUs and doesn't
    * expose them in the uAPI so hardcode them here to match.
    */
   if (device->dev_id.gpu_id == 610) {
      /* A610 disables level 1 bank swizzling and XORs macrotile x1 into bit 12. */
      device->ubwc_config.bank_swizzle_levels = 0x6;
      device->ubwc_config.macrotile_mode = FDL_MACROTILE_A610;
   }
   if (device->dev_id.gpu_id == 635 || device->dev_id.gpu_id == 663 || device->dev_id.gpu_id == 680) {
      device->ubwc_config.macrotile_mode = FDL_MACROTILE_8_CHANNEL;
   }
   if (device->dev_id.gpu_id == 663) {
      /* level2_swizzling_dis = 1 */
      device->ubwc_config.bank_swizzle_levels = 0x4;
   }

   instance->knl = &kgsl_knl_funcs;

   result = tu_physical_device_init(device, instance);
   if (result != VK_SUCCESS)
      goto fail;

   list_addtail(&device->vk.link, &instance->vk.physical_devices.list);

   return VK_SUCCESS;

fail:
   vk_free(&instance->vk.alloc, device);
   if (dma_fd >= 0)
      close(dma_fd);
   return result;
}
