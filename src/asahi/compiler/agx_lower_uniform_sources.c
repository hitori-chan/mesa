/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"

/*
 * Not all instructions can take uniforms. Memory instructions can take
 * uniforms, but only for their base (first) source and, before G15, only in
 * the low half of the uniform file (G15: agx_g15_base_reach).
 *
 * This pass lowers invalid uniforms.
 */
bool
agx_instr_accepts_uniform(enum agx_opcode op, unsigned src_index,
                          unsigned value, enum agx_size size)
{
   /* Some instructions only seem able to access uniforms in the low half */
   bool high = value >= 256;

   /* ALU cannot access 64-bit uniforms */
   bool is_64 = size == AGX_SIZE_64;

   switch (op) {
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
      /* Unknown if this works, but the driver will never hit this. */
      assert(!(src_index == 2 && high) && "texture heap always low");
      return !high && (src_index == 1 || src_index == 2 || src_index == 6);

   case AGX_OPCODE_TEX_STATE_STORE:
   case AGX_OPCODE_SAMPLER_STATE_STORE:
      assert(!high && "texture heap always low");
      return !high && src_index == 0;

   case AGX_OPCODE_DEVICE_LOAD:
      return src_index == 0 && !high;
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_ATOMIC:
      return src_index == 1 && !high;
   case AGX_OPCODE_LOCAL_LOAD:
      return src_index == 0;
   case AGX_OPCODE_LOCAL_STORE:
      return src_index == 1;
   case AGX_OPCODE_IMAGE_WRITE:
      return src_index == 3;
   case AGX_OPCODE_BLOCK_IMAGE_STORE:
   case AGX_OPCODE_ZS_EMIT:
   case AGX_OPCODE_ST_TILE:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_UNIFORM_STORE:
   case AGX_OPCODE_ST_VARY:
   case AGX_OPCODE_ST_CHILD_COUNT:
   case AGX_OPCODE_ALLOCATE_UVB:
   case AGX_OPCODE_UVB_STORE:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_SAMPLE_MASK:
   case AGX_OPCODE_ITER:
   case AGX_OPCODE_ITERPROJ:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
   case AGX_OPCODE_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
   /* G15: a uniform's size bits select another case of the destination
    * (agx_pack3.c) */
   case AGX_OPCODE_PACK_UNORM:
   case AGX_OPCODE_UNPACK_UNORM:
   case AGX_OPCODE_PACK_FLOAT:
   case AGX_OPCODE_UNPACK_FLOAT:
   /* G15's ray instructions: registers only in the packer (a3_mov_cr's
    * control-register values among them), though the hardware takes uniforms
    * in some (spec agx-g15c/ray-tracing.md) */
   case AGX_OPCODE_SCS_LOAD:
   case AGX_OPCODE_SCS_STORE:
   case AGX_OPCODE_SCS_RELEASE:
   case AGX_OPCODE_INTERSECT_RAY:
   case AGX_OPCODE_CONTINUE_RAY:
   case AGX_OPCODE_UPDATE_BVH:
      return false;
   case AGX_OPCODE_EXPORT:
   case AGX_OPCODE_PHI:
      /* We would fail validation otherwise */
      return true;
   default:
      return !is_64;
   }
}

/* The base of a load, a store or an atomic */
static bool
agx_memory_base(const agx_instr *I, unsigned s)
{
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
      return s == 0;
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_ATOMIC:
      return s == 1;
   default:
      return false;
   }
}

/* G15: the base of a memory instruction in a main program */
static bool
agx_g15_memory_base(agx_context *ctx, agx_instr *I, unsigned s)
{
   return ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
          agx_memory_base(I, s);
}

/*
 * G15: the main program reads a uniform that its preamble wrote from its first
 * instruction on, as a base too. Without AGX_G15_PRE=ubase such a base goes
 * through a register; a pushed one (below reserved_preamble) never did.
 *
 * The field for a uniform base counts 64-bit words, so a base that begins in
 * the middle of one cannot be named and goes through a register wherever it
 * comes from: two 32-bit moves read any half. A vertex shader's prolog had its
 * index buffer's parameters at such a uniform with an odd number of vertex
 * buffers (AGX_ABI_VUNI_VERTEX_PARAMS, since on a word); named in place, the
 * packer once cut it to the word before, and the geometry shader's dispatches
 * behind it stored to wrong addresses. A preamble's base too: it has a pushed
 * address as a uniform where the entry program hands it none in a register
 * (past AGX_G15_PUSH_WORDS). So no uniform base off a word comes to the
 * packer, whose refusal is an assert.
 */
static bool
agx_g15_copied_base(agx_context *ctx, agx_instr *I, unsigned s)
{
   if (ctx->key->dev.gpu_generation < 15 || !agx_memory_base(I, s) ||
       I->src[s].type != AGX_INDEX_UNIFORM)
      return false;

   if (I->src[s].value & 3)
      return true;

   return !ctx->is_preamble && !(agx_g15_pre() & AGX_G15_PRE_UBASE) &&
          I->src[s].value >= ctx->key->reserved_preamble;
}

/*
 * G15: the block write's and the image write's base are the same field of
 * 64-bit words. The driver has theirs on a word (a root table's or a set's
 * address); one that is not goes through a register as a load's does, so that
 * no layout to come meets the packer's refusal.
 */
static bool
agx_g15_image_base_off_word(agx_context *ctx, agx_instr *I, unsigned s)
{
   if (ctx->key->dev.gpu_generation < 15 ||
       I->src[s].type != AGX_INDEX_UNIFORM ||
       I->src[s].size != AGX_SIZE_64 || !(I->src[s].value & 3))
      return false;

   return (I->op == AGX_OPCODE_BLOCK_IMAGE_STORE && s == 0) ||
          (I->op == AGX_OPCODE_IMAGE_WRITE && s == 3);
}

/* G15: a main program's base that went to a register serves its block */
static bool
agx_g15_shared_base(agx_context *ctx, agx_instr *I, unsigned s)
{
   return agx_g15_memory_base(ctx, I, s) &&
          ((agx_g15_pre() & AGX_G15_PRE_UBASE) ||
           I->src[s].value >= ctx->key->reserved_preamble);
}

/*
 * G15: the half that a base's uniform must begin below to be named in place.
 * The field has seven bits of 64-bit words, half 508 the last, in Apple's
 * encoder and in ours: it can name no base off a word, whatever the bytes.
 * The pass goes as far as Apple's main programs are seen to: in D3DMetal's
 * cache of Cyberpunk 2077 (macOS 27.2.1; 3,023 programs, each _agc.main up to
 * its first stop) 2,101 loads name a uniform base, 459 of them from half 256
 * on and the highest at half 504; 450 stores, 4 from half 256 on, the highest
 * at 276; 31 atomics, none past half 72. Below half 256 all three are named
 * as before G15. With AGX_G15_PRE=-ubase that older limit stands, for a
 * pushed base too.
 */
static unsigned
agx_g15_base_reach(enum agx_opcode op)
{
   if (!(agx_g15_pre() & AGX_G15_PRE_UBASE))
      return 256;

   switch (op) {
   case AGX_OPCODE_DEVICE_LOAD:
      return 504 + 4;
   case AGX_OPCODE_DEVICE_STORE:
      return 276 + 4;
   default:
      return 256;
   }
}

/*
 * G15's shuffles read their value from a register only, and its reductions
 * are given one (AGX_G15_LAT=sred: the trees take a uniform, which Apple's
 * code never gives them and no run has tried). rcp, rsqrt, log2 and exp2 read
 * a uniform in the main program; an entry program cannot read back what it
 * wrote, so the preamble's take a register. Apple's code gives sin, the
 * reciprocal root's step, dfdx and dfdy registers only.
 */
static bool
agx_g15_register_only(agx_context *ctx, agx_instr *I, unsigned s)
{
   if (ctx->key->dev.gpu_generation < 15)
      return false;

   switch (I->op) {
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_QUAD_PREFIX:
      return s == 0;
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
      return ctx->is_preamble || !(agx_g15_pre() & AGX_G15_PRE_USFU);
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_SIN_PT_2:
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY:
      return true;
   default:
      return false;
   }
}

/*
 * G15: a texture's or a sampler's index from a uniform goes to a register,
 * which its field needs, once a block: each sample of a parallax loop moved it
 * again (30 moves a pixel in Grim Dawn's G-buffer shaders), where one half
 * kept for the block holds it. Memory bases out of a base's reach and
 * special-function operands that move share a block's copy the same way: Grim
 * Dawn's skinned vertex shader moved its three bone-matrix bases 96 times a
 * vertex (gbuf-vs-1120, e4cap 2026-11-20).
 */
static bool
agx_g15_tex_index(agx_context *ctx, agx_instr *I, unsigned s)
{
   /* a preamble writes uniforms: not there */
   return ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
          (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD) &&
          (s == 3 || s == 4);
}

/*
 * G15: a pack's channels from uniforms (an epilog storing a uniform colour the
 * main shader left in its uniform register) share a block's copy: one colour
 * in two channels moved twice.
 */
static bool
agx_g15_pack_source(agx_context *ctx, agx_instr *I)
{
   return ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
          I->op == AGX_OPCODE_PACK_UNORM;
}

void
agx_lower_uniform_sources(agx_context *ctx)
{
   unsigned in_place = 0;

   agx_foreach_block(ctx, block) {
      agx_index moved[8], from[8];
      unsigned nr_moved = 0;

      agx_foreach_instr_in_block_safe(block, I) {
         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));

         agx_foreach_src(I, s) {
            /* G15: a texture's table base pair the instruction cannot name
             * moves to its reserved pair after RA (agx_lower_g15_tex_base) */
            if (ctx->key->dev.gpu_generation >= 15 && ctx->g15_tex_base &&
                !ctx->is_preamble &&
                (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                 I->op == AGX_OPCODE_TEXTURE_LOAD ||
                 I->op == AGX_OPCODE_IMAGE_LOAD) &&
                (s == 2 || s == 6) && I->src[s].type == AGX_INDEX_UNIFORM &&
                I->src[s].size == AGX_SIZE_64)
               continue;

            /* G15, AGX_G15_TEXOPS=uidx: a texture or sampler index in a
             * 64-bit preamble slot below u64, which the instruction reads in
             * place (agx_translate_bindless_index) */
            if (ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
                (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                 I->op == AGX_OPCODE_TEXTURE_LOAD ||
                 I->op == AGX_OPCODE_IMAGE_LOAD) &&
                (s == 3 || s == 4) && I->src[s].type == AGX_INDEX_UNIFORM &&
                I->src[s].size == AGX_SIZE_64 && !(I->src[s].value & 3) &&
                I->src[s].value + 4 <= 128)
               continue;

            /* G15: a q5.6 level or bias in F42 names a uniform up to its
             * reach (agx_g15_q56_reach), past the 256 other operands take */
            if (ctx->key->dev.gpu_generation >= 15 && !ctx->is_preamble &&
                (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                 I->op == AGX_OPCODE_TEXTURE_LOAD) &&
                s == 1 && I->g15_bias_q56 &&
                I->src[s].type == AGX_INDEX_UNIFORM &&
                I->src[s].size == AGX_SIZE_16 &&
                I->src[s].value < agx_g15_q56_reach(I->g15_layer0))
               continue;

            /* G15's block write takes its descriptor's address in a uniform
             * pair (a memory base's field, which reaches the whole file:
             * Apple's programs have it at u0:u1 alone, the driver below 256) */
            if (I->op == AGX_OPCODE_BLOCK_IMAGE_STORE && s == 0 &&
                ctx->key->dev.gpu_generation >= 15 &&
                I->src[s].type == AGX_INDEX_UNIFORM &&
                I->src[s].size == AGX_SIZE_64 && I->src[s].value < 256 &&
                !(I->src[s].value & 3))
               continue;

            /* G15: a memory base's field has the whole uniform file in 64-bit
             * words, past the 256 other operands take */
            if (agx_g15_memory_base(ctx, I, s) &&
                I->src[s].type == AGX_INDEX_UNIFORM &&
                !agx_g15_copied_base(ctx, I, s) &&
                I->src[s].value < agx_g15_base_reach(I->op)) {
               in_place += I->src[s].value >= ctx->key->reserved_preamble;
               continue;
            }

            if (I->src[s].type == AGX_INDEX_UNIFORM &&
                (!agx_instr_accepts_uniform(I->op, s, I->src[s].value,
                                            I->src[s].size) ||
                 agx_g15_copied_base(ctx, I, s) ||
                 agx_g15_image_base_off_word(ctx, I, s) ||
                 agx_g15_register_only(ctx, I, s))) {

               agx_index idx = I->src[s];
               idx.abs = idx.neg = false;

               /* One copy a block serves every later read of the same
                * uniform: a uniform holds one value through the program.
                * Without AGX_G15_PRE=ubase a preamble's base alone, as
                * before the switch. */
               bool keep = agx_g15_tex_index(ctx, I, s) ||
                           agx_g15_shared_base(ctx, I, s) ||
                           agx_g15_register_only(ctx, I, s) ||
                           agx_g15_pack_source(ctx, I);
               agx_index reg = agx_null();

               for (unsigned i = 0; keep && i < nr_moved; ++i) {
                  if (agx_is_equiv(from[i], idx) && from[i].size == idx.size)
                     reg = moved[i];
               }

               if (agx_is_null(reg)) {
                  reg = agx_mov(&b, idx);

                  if (keep && nr_moved < ARRAY_SIZE(moved)) {
                     from[nr_moved] = idx;
                     moved[nr_moved++] = reg;
                  }
               }

               agx_replace_src(I, s, reg);
            }
         }
      }
   }

   /* What the driver says of the program (hk_shader.c) */
   if (ctx->out && in_place)
      ctx->out->bases_in_place = MIN2(ctx->out->bases_in_place + in_place, 255);
}
