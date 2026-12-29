/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#ifndef TU_QUEUE_H
#define TU_QUEUE_H

#include "tu_common.h"

enum tu_queue_type
{
   TU_QUEUE_GFX,
   TU_QUEUE_SPARSE,
};

struct kgsl_syncobj;
struct kgsl_submit_coalescer;

struct tu_queue
{
   struct vk_queue vk;

   struct tu_device *device;

   enum tu_queue_type type;
   uint32_t msm_queue_id;
   uint32_t priority;

   uint32_t sparse_queue_id;

   uint32_t sparse_syncobj, gfx_syncobj;
   uint64_t sparse_timepoint, gfx_timepoint;

   unsigned render_pass_idx;

   int fence;           /* timestamp/fence of the last queue submission */

   /* KGSL-only: external wait (sync_file FD or cross-queue timestamp) carried
    * forward from empty submissions so later submissions and signals on this
    * queue remain ordered behind it. Protected by device->submit_mutex.
    */
   struct kgsl_syncobj *kgsl_pending_wait;

   /* KGSL-only: timestamp of the most recent sparse bind submitted on this
    * queue that has not yet been explicitly waited on by a subsequent GPU
    * command submission. Protected by device->submit_mutex.
    */
   uint32_t kgsl_last_bind_ts;
   bool kgsl_has_bind_ts;

   /* KGSL-only: true when the in-progress queue_submit signals at least one
    * timeline semaphore point, so a coalesced batch must not merge subsequent
    * submissions behind it. Protected by device->submit_mutex.
    */
   bool kgsl_submit_has_timeline_signal;

   /* KGSL-only: optional burst-coalescing submit state when the draw context
    * is created with user-generated timestamps.
    */
   struct kgsl_submit_coalescer *kgsl_coalescer;
};
VK_DEFINE_HANDLE_CASTS(tu_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

VkResult
tu_queue_init(struct tu_device *device,
              struct tu_queue *queue,
              enum tu_queue_type type,
              const VkQueueGlobalPriorityKHR global_priority,
              int idx,
              const VkDeviceQueueCreateInfo *create_info,
              struct tu_queue *shared_queue);

void
tu_queue_finish(struct tu_queue *queue);

#endif
