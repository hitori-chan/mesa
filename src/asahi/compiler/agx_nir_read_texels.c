/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

/*
 * A march through a small depth image takes scattered nearest samples of one
 * channel. G15's texture unit answers those slower than its memory pipe loads
 * the same texels by their address, and the arithmetic of the address runs
 * beside the reads. So a compute loop's sample
 *
 *    loop { x = sample(image, p); ... }
 *
 * becomes
 *
 *    if (plain) loop { x = texels[order(p)]; ... }
 *    else       loop { x = sample(image, p); ... }
 *
 * once agx_nir_unswitch_loops has split the loop. plain is what the whole
 * dispatch knows of the descriptors: a single level of an uncompressed r16
 * unorm image in rows, and a sampler that takes the nearest texel and clamps to
 * the edge or repeats. Which of the two splits the first loop again.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"

/* How much of a loop its handles may be: a Direct3D 12 sampler that the image's
 * own descriptor chooses takes about 30 */
#define MAX_AHEAD 96

/* How many instructions a pass of the loop may have for each read of the image.
 * Cyberpunk 2077's marches have 100, the light loops that look into a shadow
 * table 480 to 1,400.
 */
#define MAX_A_READ 256

/* The descriptor ("Texture G15" in cmdbuf.xml), its first word: 2D or an array
 * of them, laid out in rows, R16, unorm, red from red. hk_image_init puts such
 * images in rows for these reads: in the GPU's tiles a texel's place takes 16
 * operations, the bits of x and y in turn, and here 4.
 */
#define TEX0_MASK  0x0007FFFE
#define TEX0_PLAIN ((2 << 0) | (0x09 << 6))

/* Its second above the height: samples, levels, compression, sparse */
#define TEX1_MASK 0xFF000000

/* Its fourth: whether the word of levels and compression is read */
#define TEX3_EXTENDED 0x80000000

/* The sampler's anisotropy and filters, 0 each for one nearest texel; pixel
 * coordinates, compare
 */
#define SAMPLER0_MASK 0x07F00000
#define SAMPLER1_MASK 0x00000440

/* Its wraps along x and y, 0 each to clamp to the edge, 1 to repeat */
#define WRAPS_REPEAT 011

/* 2^23 and one as a float and its bits. A float from there to 2^24 is a whole
 * number, and its low 23 bits that number less 2^23. So one float op that ends
 * there rounds and converts, and the bits index texels. The unit's converts
 * cost four times an ffma or an iadd.
 */
#define TEXEL_0   0x4B000001
#define TEXEL_0_F 0x1.000002p23f

/* What turns a position along one axis into its texel's number, more than zero,
 * a power of two not under the size: a float with the texel's fraction in the
 * bits that whole drops
 */
struct axis {
   nir_def *size, *zero, *whole;

   /* What the first texel's edge comes to, and the most that is the last one's */
   nir_def *first, *last;
};

struct image {
   nir_def *texture, *sampler;

   nir_def *plain, *repeat, *base;
   struct axis x, y;
   nir_def *row, *row_0;
};

static nir_loop *
outermost_loop(nir_instr *instr)
{
   nir_loop *loop = NULL;

   for (nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         loop = nir_cf_node_as_loop(n);
   }

   return loop;
}

static bool
is_in(nir_def *def, nir_loop *loop)
{
   for (nir_cf_node *n = nir_def_block(def)->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }

   return false;
}

struct ahead {
   nir_loop *loop;

   /* Instructions a copy may still have, one used twice counted twice */
   unsigned left;
};

static bool can_go_ahead(nir_def *def, struct ahead *a);

static bool
src_can_go_ahead(nir_src *src, void *data)
{
   return can_go_ahead(src->ssa, data);
}

/* Whether the loop makes the value from nothing it changes, by what may run
 * where the loop would not have got to it
 */
static bool
can_go_ahead(nir_def *def, struct ahead *a)
{
   if (!is_in(def, a->loop))
      return true;

   nir_instr *instr = nir_def_instr(def);
   if (a->left == 0)
      return false;

   a->left--;

   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_alu:
      break;
   case nir_instr_type_intrinsic:
      /* A load may read past its buffer there: the caller says it can */
      if (!nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr)))
         return false;
      break;
   default:
      return false;
   }

   return nir_foreach_src(instr, src_can_go_ahead, a);
}

static nir_def *copy_ahead(nir_builder *b, nir_def *def, nir_loop *loop);

struct copy {
   nir_builder *b;
   nir_loop *loop;
};

static bool
copy_src_ahead(nir_src *src, void *data)
{
   struct copy *c = data;
   nir_src_rewrite(src, copy_ahead(c->b, src->ssa, c->loop));
   return true;
}

static nir_def *
copy_ahead(nir_builder *b, nir_def *def, nir_loop *loop)
{
   if (!is_in(def, loop))
      return def;

   nir_instr *instr = nir_instr_clone(b->shader, nir_def_instr(def));
   nir_cursor before = b->cursor;

   nir_builder_instr_insert(b, instr);
   b->cursor = nir_before_instr(instr);
   nir_foreach_src(instr, copy_src_ahead, &(struct copy){b, loop});
   b->cursor =
      before.option == nir_cursor_after_instr ? nir_after_instr(instr) : before;
   return nir_instr_def(instr);
}

/* The address of the sampler a handle names: its entry is in a table like the
 * textures'
 */
static nir_def *
sampler_address(nir_builder *b, nir_def *handle)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(handle);

   if (intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      handle = nir_bindless_image_agx(b, nir_u2u32(b, intr->src[1].ssa),
                                      .desc_set = nir_intrinsic_desc_set(intr));
   }

   return nir_load_from_texture_handle_agx(b, handle);
}

static bool
is_handle(nir_def *def)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);

   return intr && (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                   intr->intrinsic == nir_intrinsic_bindless_image_base_agx ||
                   intr->intrinsic == nir_intrinsic_bindless_sampler_agx);
}

/* last: the size less one, under 2^14. The fraction's step is 2^-13 of a texel
 * for a size over 512 and up to 1,024, and 2^-9 at the most. Where a sum of
 * whole numbers will round the texel's number, it starts half a texel lower,
 * less a step so that the edge itself goes up.
 */
static struct axis
make_axis(nir_builder *b, nir_def *last, bool rounded)
{
   nir_def *log2 = nir_iadd_imm(b, nir_ufind_msb(b, last), 1);
   nir_def *zero = nir_ishl_imm(b, nir_iadd_imm(b, log2, 127), 23);

   struct axis a = {
      .size = nir_u2f32(b, nir_iadd_imm(b, last, 1)),
      .zero = zero,
      .whole = nir_ishl(b, nir_imm_int(b, -1), nir_isub_imm(b, 23, log2)),
      .first = zero,
      .last = nir_fadd(b, zero, nir_u2f32(b, last)),
   };

   if (rounded) {
      nir_def *step = nir_iadd_imm(b, zero, -(23 << 23));
      nir_def *half = nir_fadd_imm(b, nir_fneg(b, step), 0.5);

      a.first = nir_fadd(b, a.first, nir_fneg(b, half));
      a.last = nir_fadd(b, a.last, half);
   }

   return a;
}

/* What the samples of the image in the loop share, made before it */
static void
read_descriptors(nir_builder *b, struct image *im, nir_loop *loop)
{
   b->cursor = nir_before_cf_node(&loop->cf_node);
   nir_def *texture = copy_ahead(b, im->texture, loop);
   b->cursor = nir_before_cf_node(&loop->cf_node);
   nir_def *sampler = copy_ahead(b, im->sampler, loop);
   b->cursor = nir_before_cf_node(&loop->cf_node);

   nir_def *t = nir_load_global_constant(
      b, 4, 32, nir_load_from_texture_handle_agx(b, texture), .align_mul = 32);
   nir_def *s = nir_load_global_constant(b, 2, 32, sampler_address(b, sampler), .align_mul = 32);

   nir_def *t0 = nir_channel(b, t, 0), *t1 = nir_channel(b, t, 1);
   nir_def *t2 = nir_channel(b, t, 2), *t3 = nir_channel(b, t, 3);

   nir_def *last_x = nir_ior(b, nir_ushr_imm(b, t0, 28),
                             nir_ishl_imm(b, nir_iand_imm(b, t1, 0x3FF), 4));
   nir_def *last_y = nir_ubitfield_extract_imm(b, t1, 10, 14);

   nir_def *odd = nir_iand_imm(b, t1, TEX1_MASK);
   odd = nir_ior(b, odd, nir_iand_imm(b, t3, TEX3_EXTENDED));
   odd = nir_ior(b, odd, nir_iand_imm(b, nir_channel(b, s, 0), SAMPLER0_MASK));
   odd = nir_ior(b, odd, nir_iand_imm(b, nir_channel(b, s, 1), SAMPLER1_MASK));
   odd = nir_ior(b, odd,
                 nir_ixor(b, nir_iand_imm(b, t0, TEX0_MASK), nir_imm_int(b, TEX0_PLAIN)));

   nir_def *wraps =
      nir_ior(b, nir_ushr_imm(b, nir_channel(b, s, 0), 29),
              nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, s, 1), 7), 3));
   im->repeat = nir_ieq_imm(b, wraps, WRAPS_REPEAT);

   im->plain = nir_iand(b, nir_ieq_imm(b, odd, 0),
                        nir_ior(b, nir_ieq_imm(b, wraps, 0), im->repeat));

   /* Texels from one row to the next: the stride is in 16 bytes, less one */
   im->row = nir_ishl_imm(
      b, nir_iadd_imm(b, nir_ubitfield_extract_imm(b, t3, 14, 16), 1), 3);

   /* What the texel's bytes are made of: under 2^23 of them, by a stride whose
    * product with the height is under 2^32, and an address that TEXEL_0's bits
    * can be taken off
    */
   im->plain = nir_iand(
      b, im->plain,
      nir_ine_imm(b,
                  nir_ior(b, nir_iand_imm(b, t3, 0xFFF),
                          nir_ushr_imm(b, t2, 28)),
                  0));
   nir_def *texels = nir_imul(b, im->row, nir_iadd_imm(b, last_y, 1));
   im->plain = nir_iand(b, im->plain, nir_ule_imm(b, im->row, 1u << 14));
   im->plain = nir_iand(b, im->plain, nir_ule_imm(b, texels, 1u << 22));

   im->base = nir_iadd_imm(
      b,
      nir_ishl_imm(b, nir_pack_64_2x32_split(b, t2, nir_iand_imm(b, t3, 0xFFF)),
                   4),
      -2 * (int64_t)TEXEL_0);

   /* Exact: whole numbers under 2^24, but for the x axis' halves */
   unsigned fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   im->x = make_axis(b, last_x, true);
   im->y = make_axis(b, last_y, false);

   /* What takes both zeros out of the texel's number and puts TEXEL_0 in: y's
    * zero is under twice the height
    */
   im->row = nir_u2f32(b, im->row);
   im->row_0 =
      nir_fadd(b, nir_imm_float(b, TEXEL_0_F),
               nir_fneg(b, nir_ffma(b, im->y.zero, im->row, im->x.zero)));
   b->fp_math_ctrl = fp_math_ctrl;
}

/* The texel a position names along one axis and the part of it, more than the
 * axis' first. One rounding makes it of the position: from a texel's edge on it
 * is that texel, as the unit has it, and right under the edge that one or the
 * one before, where the unit has the one before: up to half a step under it,
 * and one and a half where the sum rounds it too. That is 2^-12.4 of a texel at
 * a size of 1,024, about what a position there is rounded to itself, and 2^-8.4
 * at the most, for the 2^-8 that Direct3D asks of a sampler and Vulkan's 2^-4.
 *
 * Clamped, positions below 0 are under the first or negative. A sampler that
 * repeats takes the fraction of p, exact from 0 on, which is none of these;
 * below 0 it may be 1, or as near to it as rounds to the size: the last texel,
 * as what is no number is.
 */
static nir_def *
read_axis(nir_builder *b, nir_def *p, nir_def *repeat, const struct axis *a)
{
   nir_def *fract = nir_fadd(b, p, nir_fneg(b, nir_ffloor(b, p)));
   p = nir_bcsel(b, repeat, fract, p);

   nir_def *at = nir_ffma(b, p, a->size, a->first);
   at = nir_bcsel(b, repeat, at, nir_imax(b, at, a->first));
   return nir_umin(b, at, a->last);
}

static nir_def *
read_texel(nir_builder *b, const struct image *im, nir_def *coord)
{
   unsigned fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;

   nir_def *x = read_axis(b, nir_channel(b, coord, 0), im->repeat, &im->x);
   nir_def *y = read_axis(b, nir_channel(b, coord, 1), im->repeat, &im->y);

   /* The row is exact, and the sum rounds x to a whole texel */
   y = nir_iand(b, y, im->y.whole);
   nir_def *at = nir_fadd(b, nir_ffma(b, y, im->row, im->row_0), x);

   /* Not a constant's load, which passes may move over a store to the image or
    * into the preamble, ahead of the dispatch's own
    */
   nir_def *texel =
      nir_load_agx(b, 1, 16, im->base, at, .base = AGX_MEM_BYTE_SHIFT | 1,
                   .format = PIPE_FORMAT_R16_UINT);

   /* The hardware's unpack rounds as the texture unit does, n / 65535 to the
    * nearest; a multiply by 1 / 65535 as a float is one bit off for 512 of the
    * 65,536. The other half is not read.
    */
   nir_def *value =
      nir_channel(b,
                  nir_unpack_unorm_2x16(
                     b, nir_pack_32_2x16_split(b, texel, nir_undef(b, 1, 16))),
                  0);

   b->fp_math_ctrl = fp_math_ctrl;
   return value;
}

static bool
is_candidate(nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txl || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_shadow || tex->is_sparse || tex->def.bit_size != 32 ||
       tex->dest_type != nir_type_float32 || tex->def.num_components < 2 ||
       (nir_def_components_read(&tex->def) & ~1))
      return false;

   /* What the lowering made of the sources: the position, a level (the one
    * there is), both handles. No layer but 0, no offset
    */
   bool texture = false, sampler = false, coord = false;

   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      nir_src *src = &tex->src[i].src;

      switch (tex->src[i].src_type) {
      case nir_tex_src_backend1:
         coord = src->ssa->num_components == 2 && src->ssa->bit_size == 32;
         break;
      case nir_tex_src_texture_handle:
         texture = is_handle(src->ssa) && !nir_src_is_divergent(src);
         break;
      case nir_tex_src_sampler_handle:
         sampler = is_handle(src->ssa) && !nir_src_is_divergent(src);
         break;
      case nir_tex_src_lod:
      case nir_tex_src_min_lod:
         break;
      default:
         return false;
      }
   }

   return texture && sampler && coord &&
          (!tex->is_array || (tex->backend_flags & AGX_TEXTURE_FLAG_LAYER_IMM));
}

static nir_def *
src_of(nir_tex_instr *tex, nir_tex_src_type type)
{
   return tex->src[nir_tex_instr_src_index(tex, type)].src.ssa;
}

static bool
read_in_loop(nir_builder *b, nir_tex_instr *tex, nir_loop *loop,
             struct util_dynarray *images)
{
   nir_def *texture = src_of(tex, nir_tex_src_texture_handle);
   nir_def *sampler = src_of(tex, nir_tex_src_sampler_handle);
   struct image *im = NULL;

   util_dynarray_foreach(images, struct image, it) {
      if (it->texture == texture && it->sampler == sampler)
         im = it;
   }

   if (!im) {
      struct ahead a = {loop, MAX_AHEAD};
      if (!can_go_ahead(texture, &a) || !can_go_ahead(sampler, &a))
         return false;

      struct image made = {.texture = texture, .sampler = sampler};
      read_descriptors(b, &made, loop);
      util_dynarray_append(images, made);
      im = util_dynarray_top_ptr(images, struct image);
   }

   b->cursor = nir_before_instr(&tex->instr);
   nir_if *nif = nir_push_if(b, im->plain);
   nir_def *texel = read_texel(b, im, src_of(tex, nir_tex_src_backend1));
   nir_push_else(b, nif);
   nir_instr_remove(&tex->instr);
   nir_builder_instr_insert(b, &tex->instr);
   nir_def *sample = nir_channel(b, &tex->def, 0);
   nir_pop_if(b, nif);

   nir_def *value = nir_if_phi(b, texel, sample);
   nir_def *zero = nir_imm_float(b, 0.0);
   nir_def *whole[4] = {value, zero, zero, zero};
   nir_def *vec = nir_vec(b, whole, tex->def.num_components);

   nir_foreach_use_including_if_safe(use, &tex->def) {
      if (nir_src_use_instr(use) != nir_def_instr(sample))
         nir_src_rewrite(use, vec);
   }

   return true;
}

static nir_loop *
innermost_loop(nir_tex_instr *tex)
{
   nir_cf_node *n = tex->instr.block->cf_node.parent;

   while (n->type != nir_cf_node_loop)
      n = n->parent;

   return nir_cf_node_as_loop(n);
}

/* Whether the loop is there for its reads of this one's image, not one that
 * looks a value up among much else: the loop is there twice then, for little.
 */
static bool
is_march(const struct util_dynarray *texs, nir_tex_instr *tex)
{
   nir_loop *loop = innermost_loop(tex);
   unsigned reads = 0, instrs = 0;

   util_dynarray_foreach(texs, nir_tex_instr *, it) {
      reads += innermost_loop(*it) == loop &&
               src_of(*it, nir_tex_src_texture_handle) ==
                  src_of(tex, nir_tex_src_texture_handle) &&
               src_of(*it, nir_tex_src_sampler_handle) ==
                  src_of(tex, nir_tex_src_sampler_handle);
   }

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block)
         instrs += instr->type != nir_instr_type_load_const;
   }

   return instrs <= reads * MAX_A_READ;
}

/* The descriptors are read ahead of the loop, which may have no pass: only
 * where a load that faults reads as 0 (soft_fault)
 */
bool
agx_nir_read_texels(nir_shader *s, bool soft_fault)
{
   if (!soft_fault || s->info.stage != MESA_SHADER_COMPUTE || s->info.internal)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_metadata_require(impl, nir_metadata_divergence);

   struct util_dynarray texs, images;
   util_dynarray_init(&texs, NULL);
   util_dynarray_init(&images, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex && outermost_loop(instr) &&
             is_candidate(nir_instr_as_tex(instr)))
            util_dynarray_append(&texs, nir_instr_as_tex(instr));
      }
   }

   nir_builder b = nir_builder_create(impl);
   nir_loop *last = NULL;
   bool progress = false;

   /* Asked of the loops as they came: a read that is rewritten makes its own
    * longer
    */
   struct util_dynarray marches;
   util_dynarray_init(&marches, NULL);

   util_dynarray_foreach(&texs, nir_tex_instr *, tex) {
      if (is_march(&texs, *tex))
         util_dynarray_append(&marches, *tex);
   }

   util_dynarray_foreach(&marches, nir_tex_instr *, tex) {
      nir_loop *loop = outermost_loop(&(*tex)->instr);

      if (loop != last)
         util_dynarray_clear(&images);

      last = loop;
      progress |= read_in_loop(&b, *tex, loop, &images);
   }

   util_dynarray_fini(&marches);
   util_dynarray_fini(&texs);
   util_dynarray_fini(&images);
   return nir_progress(progress, impl, nir_metadata_none);
}

/* A texel's conversion as read_texel makes it: an unpack of two halves, the
 * second nothing, that is read for the first alone
 */
static nir_alu_instr *
as_half_unpack(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_unpack_unorm_2x16 ||
       nir_def_components_read(&alu->def) != 1)
      return NULL;

   nir_alu_instr *pack = nir_src_as_alu(alu->src[0].src);
   if (!pack || pack->op != nir_op_pack_32_2x16_split ||
       !nir_src_is_undef(pack->src[1].src))
      return NULL;

   return alu;
}

static bool
is_not(nir_src *src, void *def)
{
   return src->ssa != def;
}

/* The unpack is one a cycle where an ffma is four and converts two halves, so
 * two texels of a block share one, made where the second is there. Not if the
 * first is read before that: the second may hang on it.
 */
bool
agx_nir_pair_unpacks(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_alu_instr *first = NULL;

      nir_foreach_instr_safe(instr, block) {
         if (first && !nir_foreach_src(instr, is_not, &first->def))
            first = NULL;

         nir_alu_instr *second = as_half_unpack(instr);
         if (!second)
            continue;

         if (!first) {
            first = second;
            continue;
         }

         b.cursor = nir_before_instr(instr);
         nir_def *x =
            nir_ssa_for_alu_src(&b, nir_src_as_alu(first->src[0].src), 0);
         nir_def *y =
            nir_ssa_for_alu_src(&b, nir_src_as_alu(second->src[0].src), 0);
         nir_def *both =
            nir_unpack_unorm_2x16(&b, nir_pack_32_2x16_split(&b, x, y));
         nir_def *other = nir_channel(&b, both, 1);

         nir_def_replace(&first->def, both);
         nir_def_replace(&second->def, nir_vec2(&b, other, other));
         first = NULL;
         progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
