/*
 * Copyright 2026 hitori-chan
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "util/format/u_formats.h"

/* [tr] AGX_TR_APPLE, a comma list: opaquemask (Apple's pass type for a masked
 * store that reads nothing, and its written mask), word0 (with opaquemask, the
 * written mask left 0).
 */
static inline bool
agx_tr_apple(const char *arm)
{
   const char *e = getenv("AGX_TR_APPLE");
   size_t n = strlen(arm);
   static bool seen = false;

   /* That the setting reached the driver, for the game's runs */
   if (e && !seen) {
      FILE *f = fopen("/tmp/agx-tr-apple-seen", "a");

      seen = true;
      if (f) {
         fprintf(f, "%d %s\n", (int)getpid(), e);
         fclose(f);
      }
   }

   for (const char *p = e; p && (p = strstr(p, arm)); p += n) {
      if ((p == e || p[-1] == ',') && (p[n] == ',' || p[n] == '\0'))
         return true;
   }

   return false;
}

/* The arm covers what its probe has checked: one sample, and targets of four
 * 8-bit unorm channels. A pass with anything else keeps Mesa's state.
 */
static inline bool
agx_tr_opaque_ok(const enum pipe_format *formats, unsigned n,
                 unsigned nr_samples)
{
   if (!agx_tr_apple("opaquemask") || nr_samples > 1)
      return false;

   for (unsigned i = 0; i < n; ++i) {
      if (formats[i] != PIPE_FORMAT_NONE &&
          formats[i] != PIPE_FORMAT_B8G8R8A8_UNORM &&
          formats[i] != PIPE_FORMAT_R8G8B8A8_UNORM)
         return false;
   }

   return true;
}

/* agxsGetShaderPassInfo keeps a draw translucent when green and blue, which
 * share a bit of its written mask, are written apart.
 */
static inline bool
agx_tr_opaque_mask(const enum pipe_format *formats, unsigned n,
                   unsigned nr_samples, unsigned write_mask)
{
   return agx_tr_opaque_ok(formats, n, nr_samples) &&
          !(((write_mask >> 1) ^ (write_mask >> 2)) & 1);
}
