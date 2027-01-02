/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_device_memory.h"
#include "hk_private.h"

#include "util/rb_tree.h"
#include "agx_abi.h"
#include "vk_buffer.h"

struct hk_device_memory;
struct hk_physical_device;

struct hk_buffer {
   struct vk_buffer vk;

   /* The memory bound and where, for the CPU's reads (a video decode's
    * bitstream); NULL for a sparse buffer */
   struct hk_device_memory *mem;
   uint64_t mem_offset;

   /** Reserved VA for sparse buffers, NULL otherwise. */
   struct agx_va *va;

   /**
    * G15: a sparse residency texel buffer's bitmap of its 16 KiB pages, a set
    * bit unbound, which its views' fetches read for their residency code.
    * NULL otherwise.
    */
   struct agx_bo *residency;

   /**
    * G15 with soft faults: an unbound page of this sparse residency buffer
    * leaves its read-write alias unmapped, so a shader's load there reads 0
    * and its store is dropped, as residencyNonResidentStrict wants. So do the
    * fixed-function units that reach this alias: a storage texel buffer's PBE,
    * the CDM's fetch of an indirect dispatch's group counts and the VDM's of a
    * generated command's indices. Its read-only alias maps the zero page, as
    * any sparse buffer's.
    *
    * Left: a load in the dispatch that stored to the page can read what was
    * stored. Direct3D's tier 2 allows it, Vulkan only to the same invocation.
    */
   bool unbound_unmapped;

   /** A sparse buffer's node in hk_device::sparse_buffers, by address */
   struct rb_node sparse_node;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)

uint64_t hk_buffer_address(const struct hk_buffer *buffer, uint64_t offset,
                           bool read_only);

static inline uint64_t
hk_buffer_address_rw(const struct hk_buffer *buffer, uint64_t offset)
{
   return hk_buffer_address(buffer, offset, false);
}

static inline uint64_t
hk_buffer_address_ro(const struct hk_buffer *buffer, uint64_t offset)
{
   return hk_buffer_address(buffer, offset, true);
}

static inline struct hk_addr_range
hk_buffer_addr_range(const struct hk_buffer *buffer, uint64_t offset,
                     uint64_t range, bool read_only)
{
   /* If range == 0, return a pointer to the zero page. That allows
    * eliding robustness2 bounds checks for index = 0, even without soft fault.
    */
   if (buffer == NULL || range == 0) {
      return (struct hk_addr_range){.addr = AGX_ZERO_PAGE_ADDRESS, .range = 0};
   }

   return (struct hk_addr_range){
      .addr = hk_buffer_address(buffer, offset, read_only),
      .range = vk_buffer_range(&buffer->vk, offset, range),
   };
}

/* What a descriptor made from a device address alone needs of the buffer
 * there, if that buffer is sparse */
struct hk_sparse_range {
   /* The address the shader reads: the read-only alias of a sparse buffer's,
    * whose unbound pages read zero (hk_buffer_address), else the address */
   uint64_t ro_addr;

   /* The residency bitmap (hk_buffer::residency), or 0, and the address's
    * offset in the buffer */
   uint64_t residency, offset_B;
};

struct hk_sparse_range hk_find_sparse_range(struct hk_device *dev,
                                            uint64_t addr);

bool hk_unbound_unmapped(struct hk_device *dev);

VkResult hk_bind_unbound(struct hk_device *dev, struct agx_va *va,
                         size_t size_B);

VkResult hk_bind_scratch(struct hk_device *dev, struct agx_va *va,
                         unsigned offs_B, size_t size_B, bool is_sparse);
