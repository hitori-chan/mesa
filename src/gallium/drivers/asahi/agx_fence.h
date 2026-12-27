/*
 * Copyright 2022 Amazon.com, Inc. or its affiliates.
 * Copyright 2018-2019 Alyssa Rosenzweig
 * Copyright 2018-2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "pipe/p_state.h"
#include "util/simple_mtx.h"

struct agx_context;
struct agx_device;

/* What the queue of a compute-only context has lost (agx_loss_state). Its
 * fences ask, and may outlive the queue. */
struct agx_loss {
   struct pipe_reference reference;
   simple_mtx_t lock;
   uint32_t queue_id;

   /* DRM_ASAHI_QUEUE_LOST_*, final once the queue is gone */
   uint32_t lost;
   bool gone;
};

struct agx_loss *agx_loss_create(uint32_t queue_id);

uint32_t agx_loss_state(struct agx_device *dev, struct agx_loss *loss);

/* The context's end, its work done and its queue about to go */
void agx_loss_finish(struct agx_device *dev, struct agx_loss *loss);

struct pipe_fence_handle {
   struct pipe_reference reference;
   enum pipe_fd_type type;
   uint32_t syncobj;
   bool signaled;

   /* Of a compute-only context's flush, else NULL */
   struct agx_loss *loss;
};

void agx_fence_reference(struct pipe_screen *pscreen,
                         struct pipe_fence_handle **ptr,
                         struct pipe_fence_handle *fence);

bool agx_fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
                      struct pipe_fence_handle *fence, uint64_t timeout);

int agx_fence_get_fd(struct pipe_screen *screen, struct pipe_fence_handle *f);

struct pipe_fence_handle *agx_fence_from_fd(struct agx_context *ctx, int fd,
                                            enum pipe_fd_type type);

struct pipe_fence_handle *agx_fence_create(struct agx_context *ctx);

void agx_create_fence_fd(struct pipe_context *pctx,
                         struct pipe_fence_handle **pfence, int fd,
                         enum pipe_fd_type type);

void agx_fence_server_sync(struct pipe_context *pctx,
                           struct pipe_fence_handle *f, uint64_t value);

void agx_fence_server_signal(struct pipe_context *pctx,
                             struct pipe_fence_handle *f, uint64_t value);

struct pipe_fence_handle *agx_semaphore_create(struct pipe_screen *pscreen);
