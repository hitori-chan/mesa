/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

/*
 * Whether a render of an image that shaders write stores compressed, and the
 * work that keeps the image's marks right.
 *
 * A compressed image has a mark for each block of 16x16 pixels: compressed, or
 * plain texels. A render stores compressed and marks what it stores, right over
 * any mark, or stores plain texels and touches no mark. A shader's image write
 * is of the second kind. An image layout in which shaders may write is a raw
 * one, the others are optimal. So
 *
 *    while an image is in a raw layout, and whenever a render stores plain
 *    texels, every mark says plain.
 *
 * Images laid over one another alike share their marks (struct agx_marks).
 *
 * The calls are made in the order the GPU runs what they stand for: as a
 * submission is made, not as a command buffer is recorded. The caller holds one
 * lock for all calls of a submission.
 */
struct agx_marks {
   /* Some mark may say compressed */
   bool dirty;

   /* The contents were discarded, and nothing was stored since */
   bool undefined;

   /* Images in a raw layout */
   uint32_t raw;
};

/* An image compresses with at most one return in so many renders. A return
 * rewrites every block, a render gains a part of its store and of its reads.
 */
#define AGX_MARKS_RENDERS_A_RETURN 8

/* Renders between two looks at the returns */
#define AGX_MARKS_WINDOW 64

struct agx_marks_image {
   /* It is in a raw layout, or where a barrier let shaders write it */
   bool raw;

   /* Its renders store compressed where they may */
   bool compresses;

   /* It does so whatever it returns to (a debug switch) */
   bool always;

   /* It was stored since it was last in a raw layout */
   bool stored;

   /* Since the last look: its renders, and how often what they stored was kept
    * in a raw layout */
   uint8_t renders, returns;
};

enum agx_marks_work {
   AGX_MARKS_NOTHING,

   /* Mark every block plain, whatever it holds */
   AGX_MARKS_FILL,

   /* Write the compressed blocks as plain texels and mark them so */
   AGX_MARKS_DECOMPRESS,
};

enum agx_marks_contents {
   AGX_MARKS_KEPT,
   AGX_MARKS_DISCARDED,

   /* They are the memory's own bytes from now on, as plain texels */
   AGX_MARKS_MEMORY,
};

/* The work ahead of a command that writes plain texels in any layout, and of
 * an image's arrival in a raw one */
static inline enum agx_marks_work
agx_marks_make_plain(struct agx_marks *m, enum agx_marks_contents contents)
{
   const bool kept = contents == AGX_MARKS_KEPT && !m->undefined;
   const bool dirty = m->dirty;

   m->dirty = m->undefined = false;

   return !dirty ? AGX_MARKS_NOTHING
                 : (kept ? AGX_MARKS_DECOMPRESS : AGX_MARKS_FILL);
}

/* The image goes from one layout to another, or shaders are to write it where
 * it is, which is as good as a raw one. Other barriers are no transition. */
static inline enum agx_marks_work
agx_marks_transition(struct agx_marks *m, struct agx_marks_image *i,
                     bool to_raw, enum agx_marks_contents contents)
{
   if (to_raw && contents == AGX_MARKS_KEPT && i->stored)
      i->returns++;

   if (to_raw || contents == AGX_MARKS_DISCARDED)
      i->stored = false;

   if (i->raw && !to_raw)
      m->raw--;
   else if (!i->raw && to_raw)
      m->raw++;

   i->raw = to_raw;

   if (to_raw || contents == AGX_MARKS_MEMORY)
      return agx_marks_make_plain(m, contents);

   m->undefined |= contents == AGX_MARKS_DISCARDED;
   return AGX_MARKS_NOTHING;
}

/* A render command stores the image. True if it must store plain texels. Of a
 * render in parts, suspended and resumed, one part counts. */
static inline bool
agx_marks_render(struct agx_marks *m, struct agx_marks_image *i, bool counts)
{
   assert(!(m->raw && m->dirty));

   const bool plain = !m->dirty && (m->raw || !i->compresses);

   m->dirty = !plain;
   m->undefined = false;
   i->stored = true;

   if (counts && ++i->renders == AGX_MARKS_WINDOW) {
      i->compresses =
         i->always || i->returns * AGX_MARKS_RENDERS_A_RETURN <= i->renders;
      i->renders = i->returns = 0;
   }

   return plain;
}

/* The image goes */
static inline void
agx_marks_leave(struct agx_marks *m, struct agx_marks_image *i)
{
   if (i->raw)
      m->raw--;

   i->raw = false;
}
