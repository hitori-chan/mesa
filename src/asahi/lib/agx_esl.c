/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "agx_esl.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "compiler/agx_compile.h"
#include "compiler/agx_debug.h"
#include "util/bitset.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "agx_pack.h"
#include "agx_tilebuffer.h"

/* The imageblock of a render stage: the tile's shape, the samples and their
 * stride, from the pass's tilebuffer layout */
struct esl_tile {
   unsigned width_log2, height_log2, samples_log2, stride_8B;
};

static inline struct esl_tile
esl_tile(const struct agx_tilebuffer_layout *tib)
{
   /* demo15's: 32x32, one sample of 8 bytes */
   if (!tib || !tib->nr_samples)
      return (struct esl_tile){5, 5, 0, 1};

   return (struct esl_tile){
      .width_log2 = tib->tile_size >= 32 * 16 ? 5 : 4,
      .height_log2 = tib->tile_size >= 32 * 32 ? 5 : 4,
      .samples_log2 = util_logbase2(tib->nr_samples),
      .stride_8B = tib->sample_size_B / 8,
   };
}

/* The entry program's registers: r0:r1 the buffer address, r2 up the loads */
#define ESL_BASE 0
#define ESL_DATA 2
#define ESL_SLOT 0

/* The highest register it writes: an entry program that wrote r95 hung the
 * GPU, one that stopped at r94 ran (compute-program.md, Registers) */
#define ESL_LAST_REG 93

#define ESL_MAX_RANGES 32

/* The entry program cannot read back the uniforms it writes: a preamble's
 * load from a pushed pointer read a stale one in about half the SIMD groups of
 * a fragment program, the same pointer loaded from memory into a register
 * worked (boots #318, #319). So each pushed word N within reach is loaded into
 * register N + AGX_G15_PUSH_REG, moved to uN from there, and left there for
 * the preamble, which reads it from the register (agx_compile.c). */
#define ESL_PUSH_REGS AGX_G15_PUSH_WORDS

struct esl_range {
   unsigned start_halfs, size_halfs;
   uint64_t buffer;

   /* The USC word's offset in the list (esl_rec) */
   unsigned usc_off;
};

/* What a template needs to know of a build (agx_esl_tmpl): each pair of mov_imm
 * that puts a range's buffer address in registers, to be written with the
 * address of a later draw. A range makes at most two, one for the words out of
 * the push registers' reach (esl_uniforms) and one within it. */
struct esl_patch {
   /* The first 8 bytes of the pair's two instructions, their immediates 0 */
   uint64_t lo_word, hi_word;

   /* The range's USC word, and the two instructions, as byte offsets in the
    * USC words and in the program */
   uint16_t usc_off, lo, hi;

   /* The pair's address less the range's buffer */
   uint16_t addend;
};

struct esl_rec {
   unsigned nr, usc_size;
   struct esl_patch p[2 * ESL_MAX_RANGES];
};

static inline uint64_t
esl_load64(const uint8_t *p)
{
   uint64_t w;
   memcpy(&w, p, sizeof(w));
   return w;
}

/* A range's buffer address, plus addend, into the register pair at base */
static void
esl_addr(struct util_dynarray *out, struct esl_rec *rec,
         const struct esl_range *r, unsigned base, unsigned addend)
{
   uint64_t buffer = r->buffer + addend;

   if (rec) {
      assert(rec->nr < ARRAY_SIZE(rec->p));
      struct esl_patch *p = &rec->p[rec->nr++];

      p->usc_off = r->usc_off;
      p->addend = addend;
      p->lo = out->size;
      agx3_emit_mov_imm(out, base, buffer);
      p->hi = out->size;
      agx3_emit_mov_imm(out, base + 1, buffer >> 32);

      p->lo_word = esl_load64((uint8_t *)out->data + p->lo) ^
                   agx3_mov_imm_bits(buffer);
      p->hi_word = esl_load64((uint8_t *)out->data + p->hi) ^
                   agx3_mov_imm_bits(buffer >> 32);
      return;
   }

   agx3_emit_mov_imm(out, base, buffer);
   agx3_emit_mov_imm(out, base + 1, buffer >> 32);
}

/* Load a range's 16-bit uniforms from its buffer into the uniforms from
 * start_halfs on, the words out of reach of the push registers: through r2
 * up, free until the push registers are loaded, a batch's loads out before
 * one wait. The uniform file is filled in 32-bit words; an odd count rounds
 * up (the extra half belongs to the buffer's padding). */
static void
esl_uniforms(struct util_dynarray *out, struct esl_rec *rec,
             const struct esl_range *r)
{
   assert((r->start_halfs & 1) == 0 && "uniform ranges start 32-bit aligned");
   unsigned first = r->start_halfs / 2;
   unsigned end = first + DIV_ROUND_UP(r->size_halfs, 2);
   unsigned from = MAX2(first, ESL_PUSH_REGS);

   if (from >= end)
      return;

   esl_addr(out, rec, r, ESL_BASE, 4 * (from - first));

   for (unsigned batch = from; batch < end; batch += ESL_PUSH_REGS) {
      unsigned to = MIN2(end, batch + ESL_PUSH_REGS);

      for (unsigned u = batch; u < to; u += 4) {
         agx3_emit_load(out, ESL_SLOT, ESL_DATA + (u - batch), ESL_BASE,
                        (u - from) / 4, MIN2(4, to - u));
      }

      agx3_emit_wait(out, ESL_SLOT);

      for (unsigned u = batch; u < to; u++)
         agx3_emit_uniform_store(out, u, ESL_DATA + (u - batch));
   }
}

/* Whether a stub provides uniform word u (agx_esl_shared) */
static bool
esl_provided(const uint64_t *provided, unsigned u)
{
   return provided && u < 128 && ((provided[u / 64] >> (u % 64)) & 1);
}

/* The words within reach, from every range, each into its push register: all
 * the loads go out before one wait. Each range's buffer address takes a
 * register pair of its own, r0:r1 or a pair no pushed word lands in, so that
 * no load's address is overwritten while it is in flight; a range left
 * without one waits for the loads before it and takes r0:r1. A range a stub
 * provides (provided, NULL for none) is in its registers already: it is only
 * stored. */
static void
esl_uniforms_reach(struct util_dynarray *out, struct esl_rec *rec,
                   const struct esl_range *ranges, unsigned nr_ranges,
                   const uint64_t *provided)
{
   BITSET_DECLARE(used, ESL_LAST_REG + 1) = {0};
   unsigned from[ESL_MAX_RANGES], to[ESL_MAX_RANGES];
   bool any = false, stores = false;

   for (unsigned i = 0; i < nr_ranges; i++) {
      assert((ranges[i].start_halfs & 1) == 0 &&
             "uniform ranges start 32-bit aligned");
      from[i] = ranges[i].start_halfs / 2;
      to[i] =
         MIN2(from[i] + DIV_ROUND_UP(ranges[i].size_halfs, 2), ESL_PUSH_REGS);

      for (unsigned u = from[i]; u < to[i]; u++)
         BITSET_SET(used, u + AGX_G15_PUSH_REG);
   }

   for (unsigned i = 0, next = ESL_BASE; i < nr_ranges; i++) {
      if (from[i] >= to[i])
         continue;

      stores = true;
      if (esl_provided(provided, from[i]))
         continue;

      unsigned base = ESL_BASE;
      while (next + 1 <= ESL_LAST_REG &&
             (BITSET_TEST(used, next) || BITSET_TEST(used, next + 1)))
         next += 2;

      if (next + 1 <= ESL_LAST_REG) {
         base = next;
         next += 2;
      } else if (any) {
         agx3_emit_wait(out, ESL_SLOT);
      }

      esl_addr(out, rec, &ranges[i], base, 0);

      for (unsigned u = from[i]; u < to[i]; u += 4) {
         agx3_emit_load(out, ESL_SLOT, u + AGX_G15_PUSH_REG, base,
                        (u - from[i]) / 4, MIN2(4, to[i] - u));
      }

      any = true;
   }

   if (!stores)
      return;

   if (any)
      agx3_emit_wait(out, ESL_SLOT);

   for (unsigned i = 0; i < nr_ranges; i++) {
      for (unsigned u = from[i]; u < to[i]; u++)
         agx3_emit_uniform_store(out, u, u + AGX_G15_PUSH_REG);
   }
}

/* ldshdr: the shader, 64 B aligned; the size class from its size */
static void
esl_ldshdr(struct util_dynarray *out, uint64_t va, unsigned size)
{
   static const uint8_t size_class[4] = {2, 0, 1, 3};

   agx3_emit_ldshdr(out, va, size_class[MIN2(size >> 7, 3)]);
}

/* specTPR: the per-thread memory (metal-compute.md, from Apple's kernels and
 * render programs): the coordinate registers the shader writes (the highest
 * plus one, 8 B each), and the private (st) stack in words in both stack
 * fields: the shader's stack plus 4 words, as Apple's kernels have it.
 * Without these the texture instructions read no coordinates and get_stack is
 * never written. */
static void
esl_spectpr(struct util_dynarray *out, unsigned stack_bytes, unsigned crs)
{
   assert(stack_bytes <= AGX_ESL_MAX_STACK_B);
   unsigned words = stack_bytes ? DIV_ROUND_UP(stack_bytes, 4) + 4 : 0;
   assert(words < (1 << 12));

   agx3_emit_spectpr(out, crs, words);
}

/* specLM: the threadgroup memory in 64 B units, and for the render stages
 * (demo15's programs: 0x4B432A0077) the imageblock of the pass's tilebuffer
 * layout. Apple's encoder (libLLVM 32023) takes, besides the imageblock
 * flag (bit 38), the tile's shape as a pair (f19, f20) of which exactly the
 * pairs with f19 + f20 <= 10 are legal (a tile of at most 1024 threads: the
 * log2 of its width and height; Apple's driver passes the tile width as
 * f19), the sample count as its log2 (f21, bits 23:24, 0-2) and the sample
 * stride in bytes (f22, bits 25:29 in 8-byte units). The shape goes to bits
 * 30:37 through this table (f19 rows, f20 columns, from the encoder). */
static const uint8_t speclm_shape[11][11] = {
   {0x01, 0x47, 0x67, 0xa6, 0x26, 0x66, 0x87, 0x07, 0x46, 0x86, 0x06},
   {0x2a, 0x4a, 0x6a, 0x8b, 0x0b, 0x4b, 0x8a, 0x0a, 0x2b, 0x6b, 0},
   {0x2e, 0x4e, 0x6e, 0x8e, 0x0f, 0x4f, 0x6f, 0x0e, 0x2f, 0, 0},
   {0x34, 0x35, 0x55, 0x75, 0x15, 0x54, 0x74, 0x14, 0, 0, 0},
   {0x05, 0x24, 0x44, 0x64, 0x04, 0x25, 0x45, 0, 0, 0, 0},
   {0x0d, 0x2c, 0x4c, 0x4d, 0x0c, 0x2d, 0, 0, 0, 0, 0},
   {0x13, 0x32, 0x33, 0x52, 0x12, 0, 0, 0, 0, 0, 0},
   {0x02, 0x03, 0x22, 0x23, 0, 0, 0, 0, 0, 0, 0},
   {0x08, 0x09, 0x28, 0, 0, 0, 0, 0, 0, 0, 0},
   {0x10, 0x11, 0, 0, 0, 0, 0, 0, 0, 0, 0},
   {0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};

/* f21's code for each sample count's log2 */
static const uint8_t speclm_samples[3] = {2, 0, 1};

/* A compute program's: no imageblock, a 1x1 tile of one sample */
static void
esl_speclm(struct util_dynarray *out, unsigned bytes)
{
   agx3_emit_speclm(out, speclm_samples[0], 0, speclm_shape[0][0], false,
                    DIV_ROUND_UP(bytes, 64));
}

static void
esl_speclm_imageblock(struct util_dynarray *out, const struct esl_tile *tile)
{
   unsigned samples_log2 = tile->samples_log2;
   unsigned stride = MIN2(tile->stride_8B, 31);
   unsigned w = tile->width_log2, h = tile->height_log2;

   assert(w <= 10 && h <= 10 && w + h <= 10 && samples_log2 <= 2);
   agx3_emit_speclm(out, speclm_samples[samples_log2], stride,
                    speclm_shape[w][h], true, 0);
}

/* G15's pixel fences: demo15's fragment shader waits on 0x200 and then 0xC
 * and signals both at its end, and its entry program releases 0x2F3. Every
 * fence is released once, the shader's by the shader, the others by the entry
 * program, except 0x200, which both release: the universe is 0x2FF (a guess
 * from that one pair; fence 0x100 is in neither). */
#define ESL_PIX_ALL  0x2FF
#define ESL_PIX_BOTH 0x200

/* pixrel: the fragment entry releases the fences its program does not wait on */
static void
esl_pixrel(struct util_dynarray *out, unsigned waited)
{
   unsigned mask = ESL_PIX_ALL & ~(waited & ~ESL_PIX_BOTH);

   if (mask)
      agx3_emit_signal_pix(out, mask);
}

/* Metal copies a constant-calculation program (the preamble) of 0x100 B or
 * less into the entry program and branches to a longer one, whose own stop
 * ends the entry (AGXMetalG15X_M1_272 0x24bf26ff0) */
#define ESL_PREAMBLE_COPY_MAX 0x100

/* The preamble (Apple's constant-calculation program) at the entry program's
 * end, after ldshdr as Metal runs it: copied in up to its stop, or reached by
 * a branch. Returns whether the entry still needs its stop. */
static int
esl_preamble(struct util_dynarray *out, const struct agx_esl_code *code,
             uint64_t va)
{
   if (!code || va < code->va || va >= code->va + code->size)
      return -1;

   uint64_t off = va - code->va;
   int size = off == code->preamble_offset && code->preamble_size
                 ? code->preamble_size
                 : agx3_stop_offset(code->cpu + off, code->size - off);
   if (size < 0)
      return -1;

   if (size > ESL_PREAMBLE_COPY_MAX) {
      agx3_emit_branch_abs(out, va);
      return 0;
   }

   memcpy(util_dynarray_grow_bytes(out, 1, size), code->cpu + off, size);
   return 1;
}

/* Read once: the entry program is built for every draw */
DEBUG_GET_ONCE_BOOL_OPTION(esl_fs_notpr, "AGX_G15_FS_NOTPR", false)

/* A stub can provide the words: every range within reach (out of it, the
 * loads go through r2 up, which hold the stub's values), each range wholly
 * provided or not at all, each provided word in a range */
static bool
esl_shared_ok(const struct esl_range *ranges, unsigned nr_ranges,
              const uint64_t *provided)
{
   uint64_t covered[2] = {0};

   for (unsigned i = 0; i < nr_ranges; i++) {
      unsigned from = ranges[i].start_halfs / 2;
      unsigned end = from + DIV_ROUND_UP(ranges[i].size_halfs, 2);

      if (end > ESL_PUSH_REGS)
         return false;

      for (unsigned u = from; u < end; u++) {
         if (esl_provided(provided, u) != esl_provided(provided, from))
            return false;

         if (esl_provided(provided, u))
            covered[u / 64] |= 1ull << (u % 64);
      }
   }

   return covered[0] == provided[0] && covered[1] == provided[1];
}

/* rec, if not NULL, gets what a template of the program needs (esl_rec) */
static bool
esl_build(struct util_dynarray *out, const uint8_t *usc, uint64_t shader_base,
          const struct agx_esl_code *code, enum agx_esl_stage stage,
          const struct agx_esl_shared *shared, struct esl_rec *rec)
{
   const uint8_t *usc_start = usc;
   uint64_t main_va = 0, preamble_va = 0;
   struct esl_range ranges[ESL_MAX_RANGES];
   unsigned nr_ranges = 0;
   unsigned shared_bytes = 0;
   struct esl_tile tile = esl_tile(code ? code->tib : NULL);

   for (bool done = false; !done;) {
      switch (usc[0]) {
      case AGX_USC_CONTROL_UNIFORM:
      case AGX_USC_CONTROL_UNIFORM_HIGH: {
         agx_unpack(NULL, usc, USC_UNIFORM, u);
         unsigned high = usc[0] == AGX_USC_CONTROL_UNIFORM_HIGH ? 256 : 0;
         if (nr_ranges == ARRAY_SIZE(ranges)) {
            fprintf(stderr, "G15: too many uniform ranges\n");
            return false;
         }
         ranges[nr_ranges++] = (struct esl_range){
            .start_halfs = u.start_halfs + high,
            .size_halfs = u.size_halfs,
            .buffer = u.buffer,
            .usc_off = usc - usc_start,
         };
         usc += AGX_USC_UNIFORM_LENGTH;
         break;
      }

      case AGX_USC_CONTROL_SHARED: {
         agx_unpack(NULL, usc, USC_SHARED, s);
         if (s.uses_shared_memory)
            shared_bytes = s.bytes_per_threadgroup;

         usc += AGX_USC_SHARED_LENGTH;
         break;
      }

      case AGX_USC_CONTROL_SHADER: {
         agx_unpack(NULL, usc, USC_SHADER, s);
         main_va = shader_base + s.code;
         usc += AGX_USC_SHADER_LENGTH;
         break;
      }

      case AGX_USC_CONTROL_REGISTERS: {
         agx_unpack(NULL, usc, USC_REGISTERS, r);
         if (r.spill_size) {
            fprintf(stderr, "G15: spilling shaders are not supported yet\n");
            return false;
         }
         usc += AGX_USC_REGISTERS_LENGTH;
         break;
      }

      case AGX_USC_CONTROL_FRAGMENT_PROPERTIES:
         usc += AGX_USC_FRAGMENT_PROPERTIES_LENGTH;
         break;

      case AGX_USC_CONTROL_PRESHADER: {
         agx_unpack(NULL, usc, USC_PRESHADER, p);
         preamble_va = shader_base + p.code;
         usc += AGX_USC_PRESHADER_LENGTH;
         done = true;
         break;
      }

      case AGX_USC_CONTROL_NO_PRESHADER:
         usc += AGX_USC_NO_PRESHADER_LENGTH;
         done = true;
         break;

      default:
         fprintf(stderr, "G15: USC word 0x%02x is not supported yet\n", usc[0]);
         return false;
      }
   }

   if (!main_va)
      return false;

   if (rec)
      rec->usc_size = usc - usc_start;

   const uint64_t *provided = shared ? shared->provided : NULL;
   if (shared &&
       (stage != AGX_ESL_VERTEX || !esl_shared_ok(ranges, nr_ranges, provided)))
      return false;

   /* The words out of reach go through r2-r5 first, before the push
    * registers hold anything */
   for (unsigned i = 0; i < nr_ranges; i++)
      esl_uniforms(out, rec, &ranges[i]);

   esl_uniforms_reach(out, rec, ranges, nr_ranges, provided);

   switch (stage) {
   case AGX_ESL_COMPUTE:
      esl_speclm(out, shared_bytes);
      esl_ldshdr(out, main_va, code ? code->main_size : 0);
      esl_spectpr(out, code ? code->stack_size : 0, code ? code->cr_count : 0);
      break;

   case AGX_ESL_VERTEX: {
      /* Apple's vertex programs (the 2026-10-16 triangle) have specLM,
       * ldshdr and specTPR. demo15's has a 0x6F7-family word with every
       * field set after ldshdr: after the specTPR it loses the stack, so a
       * spilling vertex program reads its spills back wrong. A stub may run
       * the two itself (agx_esl_shared). */
      struct util_dynarray *tail = shared && shared->tail ? shared->tail : out;
      esl_ldshdr(tail, main_va, code ? code->main_size : 0);
      esl_spectpr(tail, code ? code->stack_size : 0, code ? code->cr_count : 0);
      break;
   }

   case AGX_ESL_FRAGMENT:
      /* Apple's fragment programs have a specTPR after ldshdr */
      esl_speclm_imageblock(out, &tile);
      esl_ldshdr(out, main_va, code ? code->main_size : 0);
      if (!debug_get_option_esl_fs_notpr())
         esl_spectpr(out, code ? code->stack_size : 0,
                     code ? code->cr_count : 0);
      esl_pixrel(out, code ? code->pix_wait_mask : 0);
      break;

   case AGX_ESL_BACKGROUND:
      esl_speclm_imageblock(out, &tile);
      esl_ldshdr(out, main_va, code ? code->main_size : 0);

      /* Apple's background entry releases fence 0x200, as every fragment
       * entry here does (esl_pixrel): a draw's fragments wait on it before
       * they sample, so they need not wait for the whole background (its
       * load). The program keeps its waits and its release of 0xC at its
       * thread's end. */
      agx3_emit_signal_pix(out, ESL_PIX_BOTH);

      /* a program that loads render targets has its coordinates in cr (a
       * clearing one has none, demo15's) */
      if (code && (code->cr_count || code->stack_size))
         esl_spectpr(out, code->stack_size, code->cr_count);
      break;

   case AGX_ESL_END_OF_TILE:
      /* demo15's: the block write's coordinates in cr0 and cr1; a layered
       * write's packs in cr2 and cr3 too (agx3_cr_count) */
      esl_speclm_imageblock(out, &tile);
      esl_ldshdr(out, main_va, code ? code->main_size : 0);
      esl_spectpr(out, code ? code->stack_size : 0,
                  MAX2(2, code ? code->cr_count : 0));
      break;
   }

   int stop = 1;
   if (preamble_va && (stop = esl_preamble(out, code, preamble_va)) < 0)
      goto no_preamble;

   if (stop)
      agx3_emit_stop(out);

   return true;

no_preamble:
   fprintf(stderr, "G15: the preamble is not in the shader's code\n");
   return false;
}

/*
 * Templates. The drivers build an entry program for each draw whose uniform
 * buffers change, and of two draws with one shader only those addresses differ:
 * the words, the tail and the preamble are the same (Metal copies the variant's
 * entry program and patches its addresses, AGXMetalG15X_M1_272
 * emitUscStateLoad, metal-compute.md). A shader's cache holds the programs
 * built for it, each with the USC words it was built from, their buffers aside
 * (the shape), and the byte offsets of its address loads. A draw whose words
 * have a program's shape and whose code is the same gets a copy with the
 * addresses of its own: the loads and stores, the tail and the preamble are
 * not built again.
 *
 * A program is immutable once it is in the list, so readers take no lock; it is
 * freed with its shader (agx_esl_cache_fini).
 */

/* What else the program is built from, as agx_esl_from_usc's arguments (bytes
 * zero where unused: it is compared whole) */
struct esl_key {
   uint64_t shader_base, va;
   const uint8_t *cpu;
   uint32_t size, preamble_offset, preamble_size, main_size, stack_size;
   uint32_t cr_count;
   uint16_t pix_wait_mask;
   uint8_t stage;
   struct esl_tile tile;
};

struct agx_esl_tmpl {
   struct agx_esl_tmpl *next;
   struct esl_key key;
   uint16_t usc_size, code_size, nr_patches;

   /* Then the patches (esl_patch), the shape (usc_size B), the mask of the
    * bits it holds the words to (usc_size B) and the code */
};

/* The variants a shader's cache keeps: a shader draws with a few tile layouts
 * and per-draw words, a dispatcher kernel's stack changes with every launch */
#define ESL_CACHE_MAX 16

enum esl_mode {
   /* AGX_G15_ESL=off: build every entry program */
   ESL_MODE_OFF = BITFIELD_BIT(0),

   /* check: build every program that a template gave too and compare the two,
    * abort on a difference */
   ESL_MODE_CHECK = BITFIELD_BIT(1),

   /* stats: count at exit (a client's last line is then the count) */
   ESL_MODE_STATS = BITFIELD_BIT(2),
};

static const struct debug_named_value esl_modes[] = {
   {"off", ESL_MODE_OFF, "build every entry program, as before templates"},
   {"check", ESL_MODE_CHECK, "compare each template's program with a build"},
   {"stats", ESL_MODE_STATS, "count the templates' use at exit"},
   DEBUG_NAMED_VALUE_END,
};

AGX_G15_SWITCHES(esl_mode, "AGX_G15_ESL", esl_modes, 0)

/* The option, by a plain load: every draw reads it, and the acquiring one of
 * the option's own once-flag waits, after a lock's release, for the writes
 * before that to land, the ones to write-combined memory too. */
static uint64_t
esl_mode(void)
{
   static uint32_t mode_plus_1;
   uint32_t m = p_atomic_read_relaxed(&mode_plus_1);

   if (unlikely(!m)) {
      m = debug_get_option_esl_mode() + 1;
      p_atomic_set(&mode_plus_1, m);
   }

   return m - 1;
}

static struct {
   int hits, built, bypassed, checked;
} esl_stats;

static void
esl_stats_print(void)
{
   fprintf(stderr,
           "G15 entry programs: %d from templates, %d built for one, %d built "
           "without, %d compared\n",
           esl_stats.hits, esl_stats.built, esl_stats.bypassed,
           esl_stats.checked);
}

/* The first count says which arm this is (the proof that a run took it); with
 * stats a line every 2^20 counts, and one at exit */
static void
esl_count(int *counter)
{
   static int registered;
   uint64_t mode = esl_mode();

   if (p_atomic_cmpxchg(&registered, 0, 1) == 0) {
      fprintf(stderr, "G15 entry programs: %s\n",
              (mode & ESL_MODE_OFF)     ? "built every time (AGX_G15_ESL=off)"
              : (mode & ESL_MODE_CHECK) ? "from templates, each compared"
                                        : "from templates");

      if (mode & ESL_MODE_STATS)
         atexit(esl_stats_print);
   }

   if (!(p_atomic_inc_return(counter) & BITFIELD_MASK(20)) &&
       (mode & ESL_MODE_STATS))
      esl_stats_print();
}

static struct esl_patch *
esl_tmpl_patches(const struct agx_esl_tmpl *t)
{
   return (struct esl_patch *)(t + 1);
}

static uint8_t *
esl_tmpl_shape(const struct agx_esl_tmpl *t)
{
   return (uint8_t *)(esl_tmpl_patches(t) + t->nr_patches);
}

static uint8_t *
esl_tmpl_mask(const struct agx_esl_tmpl *t)
{
   return esl_tmpl_shape(t) + t->usc_size;
}

static uint8_t *
esl_tmpl_code(const struct agx_esl_tmpl *t)
{
   return esl_tmpl_mask(t) + t->usc_size;
}

/* A uniform word's own bits: its tag, range and size, not its buffer (G13's
 * USC words, cmdbuf.xml) */
#define ESL_USC_UNIFORM_SHAPE BITFIELD64_MASK(26)

static inline uint64_t
esl_usc_buffer(const uint8_t *p)
{
   return (esl_load64(p) >> 26) << 2;
}

/* The length of the USC word at p, 0 for one esl_build does not take */
static unsigned
esl_usc_length(const uint8_t *p)
{
   switch (p[0]) {
   case AGX_USC_CONTROL_UNIFORM:
   case AGX_USC_CONTROL_UNIFORM_HIGH:
      return AGX_USC_UNIFORM_LENGTH;
   case AGX_USC_CONTROL_SHARED:
      return AGX_USC_SHARED_LENGTH;
   case AGX_USC_CONTROL_SHADER:
      return AGX_USC_SHADER_LENGTH;
   case AGX_USC_CONTROL_REGISTERS:
      return AGX_USC_REGISTERS_LENGTH;
   case AGX_USC_CONTROL_FRAGMENT_PROPERTIES:
      return AGX_USC_FRAGMENT_PROPERTIES_LENGTH;
   case AGX_USC_CONTROL_PRESHADER:
      return AGX_USC_PRESHADER_LENGTH;
   case AGX_USC_CONTROL_NO_PRESHADER:
      return AGX_USC_NO_PRESHADER_LENGTH;
   default:
      return 0;
   }
}

static bool
esl_usc_is_uniform(uint8_t tag)
{
   return tag == AGX_USC_CONTROL_UNIFORM || tag == AGX_USC_CONTROL_UNIFORM_HIGH;
}

/* Whether the words at usc have the template's shape: every word the same, the
 * uniform ones in their tag, range and size. A word's tag gives its length, so
 * where all the bytes before one agree it starts at the same place in both, and
 * the template's last word is the one that ends a list: its size of bytes
 * agrees with no list that ends elsewhere. They are read 8 at a time, the last
 * 8 over the ones before. */
static bool
esl_shape_matches(const struct agx_esl_tmpl *t, const uint8_t *usc)
{
   const uint8_t *shape = esl_tmpl_shape(t), *mask = esl_tmpl_mask(t);
   unsigned last = t->usc_size - 8;
   uint64_t diff = (esl_load64(usc + last) ^ esl_load64(shape + last)) &
                   esl_load64(mask + last);

   for (unsigned off = 0; off < last; off += 8) {
      diff |= (esl_load64(usc + off) ^ esl_load64(shape + off)) &
              esl_load64(mask + off);
   }

   return !diff;
}

static void
esl_key_init(struct esl_key *key, uint64_t shader_base,
             const struct agx_esl_code *code, enum agx_esl_stage stage)
{
   memset(key, 0, sizeof(*key));

   key->shader_base = shader_base;
   key->va = code->va;
   key->cpu = code->cpu;
   key->size = code->size;
   key->preamble_offset = code->preamble_offset;
   key->preamble_size = code->preamble_size;
   key->main_size = code->main_size;
   key->stack_size = code->stack_size;
   key->cr_count = code->cr_count;
   key->pix_wait_mask = code->pix_wait_mask;
   key->stage = stage;
   key->tile = esl_tile(code->tib);
}

/* Whether a template was built for these arguments: what esl_key_init takes of
 * them, field by field */
static bool
esl_key_matches(const struct esl_key *key, uint64_t shader_base,
                const struct agx_esl_code *code, enum agx_esl_stage stage,
                const struct esl_tile *tile)
{
   /* The pointer is shorter in a 32-bit build */
   static_assert(sizeof(struct esl_key) == 72 || sizeof(void *) == 4,
                 "a new field is compared too");

   return ((key->shader_base ^ shader_base) | (key->va ^ code->va) |
           ((uintptr_t)key->cpu ^ (uintptr_t)code->cpu) |
           (key->size ^ code->size) |
           (key->preamble_offset ^ code->preamble_offset) |
           (key->preamble_size ^ code->preamble_size) |
           (key->main_size ^ code->main_size) |
           (key->stack_size ^ code->stack_size) |
           (key->cr_count ^ code->cr_count) |
           (key->pix_wait_mask ^ code->pix_wait_mask) |
           (key->stage ^ (unsigned)stage) |
           (key->tile.width_log2 ^ tile->width_log2) |
           (key->tile.height_log2 ^ tile->height_log2) |
           (key->tile.samples_log2 ^ tile->samples_log2) |
           (key->tile.stride_8B ^ tile->stride_8B)) == 0;
}

static const struct agx_esl_tmpl *
esl_lookup(const struct agx_esl_cache *cache, const uint8_t *usc,
           uint64_t shader_base, const struct agx_esl_code *code,
           enum agx_esl_stage stage)
{
   struct esl_tile tile = esl_tile(code->tib);

   /* A template is read through this pointer alone, which orders the reads
    * after its load: no acquire (esl_mode) */
   for (const struct agx_esl_tmpl *t = p_atomic_read_relaxed(&cache->head); t;
        t = t->next) {
      if (esl_key_matches(&t->key, shader_base, code, stage, &tile) &&
          esl_shape_matches(t, usc))
         return t;
   }

   return NULL;
}

const struct agx_esl_tmpl *
agx_esl_find(const uint8_t *usc, uint64_t shader_base,
             const struct agx_esl_code *code, enum agx_esl_stage stage)
{
   if (!code->cache || unlikely(esl_mode()))
      return NULL;

   return esl_lookup(code->cache, usc, shader_base, code, stage);
}

unsigned
agx_esl_size(const struct agx_esl_tmpl *t)
{
   return t->code_size;
}

void
agx_esl_write(const struct agx_esl_tmpl *t, const uint8_t *usc, void *dst)
{
   const struct esl_patch *patches = esl_tmpl_patches(t);
   uint8_t *program = dst;

   memcpy(program, esl_tmpl_code(t), t->code_size);

   for (unsigned i = 0; i < t->nr_patches; i++) {
      const struct esl_patch *p = &patches[i];
      uint64_t buffer = esl_usc_buffer(usc + p->usc_off) + p->addend;
      uint64_t lo = p->lo_word | agx3_mov_imm_bits(buffer);
      uint64_t hi = p->hi_word | agx3_mov_imm_bits(buffer >> 32);

      memcpy(program + p->lo, &lo, sizeof(lo));
      memcpy(program + p->hi, &hi, sizeof(hi));
   }
}

/* Keep the program just built (rec) as a template, if it fits: the list's
 * head takes it, as one thread's pushes are another's reads */
static void
esl_publish(struct agx_esl_cache *cache, const struct esl_key *key,
            const struct esl_rec *rec, const uint8_t *usc,
            const struct util_dynarray *program)
{
   if (program->size > UINT16_MAX || rec->usc_size > AGX_ESL_USC_MAX ||
       rec->usc_size < 8)
      return;

   size_t size = sizeof(struct agx_esl_tmpl) +
                 rec->nr * sizeof(struct esl_patch) + 2 * rec->usc_size +
                 program->size;
   struct agx_esl_tmpl *t = malloc(size);
   if (!t)
      return;

   memcpy(&t->key, key, sizeof(*key));
   t->usc_size = rec->usc_size;
   t->code_size = program->size;
   t->nr_patches = rec->nr;

   memcpy(esl_tmpl_patches(t), rec->p, rec->nr * sizeof(struct esl_patch));
   memcpy(esl_tmpl_code(t), program->data, program->size);

   /* The shape is the words, the mask all of them but the uniforms' buffers */
   uint8_t *mask = esl_tmpl_mask(t);
   memcpy(esl_tmpl_shape(t), usc, rec->usc_size);
   memset(mask, 0xff, rec->usc_size);

   for (unsigned off = 0; off < rec->usc_size;) {
      unsigned length = esl_usc_length(usc + off);
      assert(length && "esl_build took the word");

      if (esl_usc_is_uniform(usc[off])) {
         uint64_t w = ESL_USC_UNIFORM_SHAPE;
         memcpy(mask + off, &w, sizeof(w));
      }

      off += length;
   }

   do {
      t->next = p_atomic_read(&cache->head);
   } while (p_atomic_cmpxchg_ptr(&cache->head, t->next, t) != t->next);

   p_atomic_inc(&cache->count);
}

/* AGX_G15_ESL=check: the program a template gave, at out + at, against a build
 * of the words */
static void
esl_check(const struct util_dynarray *out, size_t at, const uint8_t *usc,
          uint64_t shader_base, const struct agx_esl_code *code,
          enum agx_esl_stage stage)
{
   uint8_t stack[1024];
   struct util_dynarray built;
   util_dynarray_init_from_stack(&built, stack, sizeof(stack));

   bool ok = esl_build(&built, usc, shader_base, code, stage, NULL, NULL);
   const uint8_t *got = (const uint8_t *)out->data + at;
   size_t got_size = out->size - at;

   if (ok && built.size == got_size && !memcmp(built.data, got, got_size)) {
      esl_count(&esl_stats.checked);
      util_dynarray_fini(&built);
      return;
   }

   size_t i = 0;
   while (ok && i < MIN2(built.size, got_size) &&
          ((uint8_t *)built.data)[i] == got[i])
      i++;

   fprintf(stderr,
           "G15 entry program: a template's program differs from the build "
           "(%zu B against %zu B, first difference at byte %zu, stage %d, "
           "shader 0x%" PRIx64 ")\n",
           got_size, (size_t)(ok ? built.size : 0), i, (int)stage, code->va);

   for (unsigned off = 0; off < AGX_ESL_USC_MAX;) {
      unsigned length = esl_usc_length(usc + off);
      if (!length)
         break;

      fprintf(stderr, "  USC word at %u:", off);
      for (unsigned b = 0; b < length; b++)
         fprintf(stderr, " %02x", usc[off + b]);
      fprintf(stderr, "\n");

      if (usc[off] == AGX_USC_CONTROL_PRESHADER ||
          usc[off] == AGX_USC_CONTROL_NO_PRESHADER)
         break;

      off += length;
   }

   abort();
}

bool
agx_esl_from_usc(struct util_dynarray *out, const uint8_t *usc,
                 uint64_t shader_base, const struct agx_esl_code *code,
                 enum agx_esl_stage stage)
{
   struct agx_esl_cache *cache = code ? code->cache : NULL;
   uint64_t mode = esl_mode();

   if (!cache || (mode & ESL_MODE_OFF)) {
      if (unlikely(mode & (ESL_MODE_STATS | ESL_MODE_CHECK)))
         esl_count(&esl_stats.bypassed);

      return esl_build(out, usc, shader_base, code, stage, NULL, NULL);
   }

   const struct agx_esl_tmpl *t =
      esl_lookup(cache, usc, shader_base, code, stage);

   if (t) {
      size_t at = out->size;
      agx_esl_write(t, usc, util_dynarray_grow_bytes(out, 1, t->code_size));

      if (unlikely(mode & (ESL_MODE_STATS | ESL_MODE_CHECK)))
         esl_count(&esl_stats.hits);

      if (unlikely(mode & ESL_MODE_CHECK))
         esl_check(out, at, usc, shader_base, code, stage);

      return true;
   }

   /* A full cache keeps its templates and takes no more */
   if (p_atomic_read(&cache->count) >= ESL_CACHE_MAX) {
      if (unlikely(mode & (ESL_MODE_STATS | ESL_MODE_CHECK)))
         esl_count(&esl_stats.bypassed);

      return esl_build(out, usc, shader_base, code, stage, NULL, NULL);
   }

   /* A new shape: build it for a template, then take the program from it */
   uint8_t stack[1024];
   struct util_dynarray program;
   util_dynarray_init_from_stack(&program, stack, sizeof(stack));

   struct esl_rec rec = {0};
   bool ok = esl_build(&program, usc, shader_base, code, stage, NULL, &rec);

   if (ok) {
      memcpy(util_dynarray_grow_bytes(out, 1, program.size), program.data,
             program.size);

      struct esl_key key;
      esl_key_init(&key, shader_base, code, stage);
      esl_publish(cache, &key, &rec, usc, &program);

      if (unlikely(mode & (ESL_MODE_STATS | ESL_MODE_CHECK)))
         esl_count(&esl_stats.built);
   }

   util_dynarray_fini(&program);
   return ok;
}

void
agx_esl_cache_fini(struct agx_esl_cache *cache)
{
   for (struct agx_esl_tmpl *t = cache->head, *next; t; t = next) {
      next = t->next;
      free(t);
   }

   cache->head = NULL;
   cache->count = 0;
}

bool
agx_esl_shared_from_usc(struct util_dynarray *out, const uint8_t *usc,
                        uint64_t shader_base, const struct agx_esl_code *code,
                        enum agx_esl_stage stage,
                        const struct agx_esl_shared *shared)
{
   return esl_build(out, usc, shader_base, code, stage, shared, NULL);
}

void
agx_esl_stub(struct util_dynarray *out, const unsigned *words,
             const uint32_t *values, unsigned count, const void *tail,
             size_t tail_size, uint64_t shared_va, unsigned *offsets)
{
   size_t start = out->size;

   for (unsigned i = 0; i < count; i++) {
      assert(words[i] < ESL_PUSH_REGS);

      if (offsets)
         offsets[i] = out->size - start;

      agx3_emit_mov_imm(out, words[i] + AGX_G15_PUSH_REG, values[i]);
   }

   if (tail_size)
      memcpy(util_dynarray_grow_bytes(out, 1, tail_size), tail, tail_size);

   agx3_emit_branch_abs(out, shared_va);
   assert(out->size - start <= AGX_ESL_STUB_MAX);
}
