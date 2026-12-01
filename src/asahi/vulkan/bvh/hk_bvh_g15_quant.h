/*
 * Copyright 2026 hitori1403
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* G15's child boxes as Metal's builder quantizes them (spec/agx-g15c/
 * bvh.md, tools/re/riaenc.py): the encoder's (encode_g15.comp) and the
 * refit's (refit_g15.comp). GLSL only.
 */

#ifndef HK_BVH_G15_QUANT_H
#define HK_BVH_G15_QUANT_H

/* The float's top 16 bits, rounded toward -infinity */
float
bf16_down(float x)
{
   uint32_t b = floatBitsToUint(x) & 0xffff0000u;
   float lo = uintBitsToFloat(b);
   if (lo > x)
      lo = uintBitsToFloat(b + 0x10000u);
   return lo;
}

float
scale(uint32_t e)
{
   return exp2(float(int(e) - 127));
}

/* The smallest exponent whose grid spans origin to hi, 1 for a flat axis */
uint32_t
exponent(float origin, float hi)
{
   float span = hi - origin;
   if (!(span > 0.0))
      return 1;

   int e = max(1, int(ceil(log2(span / 127.0))) + 127);
   while (e < 254 && origin + 127.0 * scale(e) < hi)
      e++;
   while (e > 1 && origin + 127.0 * scale(e - 1) >= hi)
      e--;
   return e;
}

uint32_t
lo_code(float v, float origin, float sc)
{
   int c = clamp(int(floor((v - origin) / sc)), 0, 127);
   while (c > 0 && origin + float(c) * sc > v)
      c--;
   return c;
}

uint32_t
hi_code(float v, float origin, float sc)
{
   int c = clamp(int(ceil((v - origin) / sc)), 0, 127);
   while (c < 127 && origin + float(c) * sc < v)
      c++;
   return c;
}

/* A child's box in its word's bits 63-22: low x, y, z, then high x, y, z */
uint64_t
box_word(vk_aabb b, vec3 origin, vec3 sc)
{
   uint64_t w = 0;
   w |= uint64_t(lo_code(b.min.x, origin.x, sc.x)) << 57;
   w |= uint64_t(lo_code(b.min.y, origin.y, sc.y)) << 50;
   w |= uint64_t(lo_code(b.min.z, origin.z, sc.z)) << 43;
   w |= uint64_t(hi_code(b.max.x, origin.x, sc.x)) << 36;
   w |= uint64_t(hi_code(b.max.y, origin.y, sc.y)) << 29;
   w |= uint64_t(hi_code(b.max.z, origin.z, sc.z)) << 22;
   return w;
}

/* A child that cannot be hit: low codes 127, high codes 0 */
#define HK_G15_NO_BOX                                                         \
   ((uint64_t(127) << 57) | (uint64_t(127) << 50) | (uint64_t(127) << 43))

#endif
