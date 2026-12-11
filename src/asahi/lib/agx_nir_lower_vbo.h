/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "util/format/u_formats.h"
#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Vertex attribute slots and buffer bindings: Direct3D's 32 input slots. A
 * vertex prolog hands its first AGX_ABI_VIN_REG_SLOTS slots over in registers
 * and the rest through the stack, which only G15's main program allocates
 * before the prolog runs: G13 exposes AGX_ABI_VIN_REG_SLOTS attributes.
 */
#define AGX_MAX_ATTRIBS (32)
#define AGX_MAX_VBUFS   (32)

enum agx_robustness_level {
   /* No robustness */
   AGX_ROBUSTNESS_DISABLED,

   /* Invalid load/store must not fault, but undefined value/effect */
   AGX_ROBUSTNESS_GLES,

   /* Invalid load/store access something from the array (or 0) */
   AGX_ROBUSTNESS_GL,

   /* Invalid loads return 0 and invalid stores are dropped */
   AGX_ROBUSTNESS_D3D,
};

struct agx_robustness {
   enum agx_robustness_level level;

   /* Whether hardware "soft fault" is enabled. */
   bool soft_fault;
};

struct agx_velem_key;

bool agx_nir_lower_vbo(nir_shader *shader, const struct agx_velem_key *attribs,
                       struct agx_robustness rs, bool dynamic_strides);

enum pipe_format agx_vbo_internal_format(enum pipe_format format);

bool agx_vbo_supports_format(enum pipe_format format);

#ifdef __cplusplus
} /* extern C */
#endif
