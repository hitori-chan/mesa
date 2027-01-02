/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "asahi/compiler/agx_compile.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
}

#include <gtest/gtest.h>

/* An input that no attribute describes: every channel reads zero, whatever
 * its type, as hk reports it (defaultVertexAttributeValue) */
class VertexInput : public testing::Test {
 protected:
   VertexInput()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &agx_nir_options,
                                          "vertex input");
      b = &_b;
   }

   ~VertexInput()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void reads_zeros(nir_alu_type type, unsigned comp, unsigned count)
   {
      nir_intrinsic_instr *load =
         nir_def_as_intrinsic(nir_load_input(b, count, 32, nir_imm_int(b, 0)));
      nir_intrinsic_set_base(load, 5);
      nir_intrinsic_set_component(load, comp);
      nir_intrinsic_set_dest_type(load, type);
      nir_intrinsic_instr *use =
         nir_store_global(b, &load->def, nir_imm_int64(b, 0));

      struct agx_velem_key none[AGX_MAX_ATTRIBS] = {};
      struct agx_robustness rs = {};
      ASSERT_TRUE(agx_nir_lower_vbo(b->shader, none, rs, false));

      for (unsigned c = 0; c < count; ++c) {
         nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(use->src[0].ssa, c));
         ASSERT_TRUE(nir_scalar_is_const(s));
         EXPECT_EQ(nir_scalar_as_uint(s), 0) << "channel " << c;
      }
   }

   /* The offset from the attribute's base of the last vertex 32 bits number, in
    * bytes, as the load adds it up: its product wraps, its shift does not */
   uint64_t reaches(enum pipe_format format, unsigned stride)
   {
      nir_intrinsic_instr *load =
         nir_def_as_intrinsic(nir_load_input(b, 4, 32, nir_imm_int(b, 0)));
      nir_intrinsic_set_dest_type(load, nir_type_float32);
      nir_store_global(b, &load->def, nir_imm_int64(b, 0));

      struct agx_velem_key key[AGX_MAX_ATTRIBS] = {};
      key[0].format = format;
      key[0].stride = stride;
      struct agx_robustness rs = {};
      rs.soft_fault = true;
      EXPECT_TRUE(agx_nir_lower_vbo(b->shader, key, rs, false));

      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_constant_agx)
               continue;

            unsigned el_B =
               util_format_get_blocksize(nir_intrinsic_format(intr));
            unsigned shift = nir_intrinsic_base(intr);
            nir_scalar mul = nir_get_scalar(intr->src[1].ssa, 0);
            EXPECT_EQ(nir_scalar_alu_op(mul), nir_op_imul);
            unsigned by = nir_scalar_as_uint(nir_scalar_chase_alu_src(mul, 1));

            EXPECT_LE(shift, 2);
            EXPECT_EQ((by << shift) * el_B, stride);
            return ((uint64_t)UINT32_MAX / by * by << shift) * el_B;
         }
      }

      ADD_FAILURE() << "no load";
      return 0;
   }

   nir_builder _b, *b;
};

/* A colour of bytes in an interleaved vertex wrapped at 4 GiB */
TEST_F(VertexInput, ReachOfBytes)
{
   EXPECT_GT(reaches(PIPE_FORMAT_R8G8B8A8_UNORM, 32), 15ull << 30);
}

TEST_F(VertexInput, ReachOfHalves)
{
   EXPECT_GT(reaches(PIPE_FORMAT_R16G16_FLOAT, 24), 31ull << 30);
}

TEST_F(VertexInput, ReachOfWords)
{
   EXPECT_GT(reaches(PIPE_FORMAT_R32_FLOAT, 48), 63ull << 30);
}

TEST_F(VertexInput, Float)
{
   reads_zeros(nir_type_float32, 0, 4);
}

TEST_F(VertexInput, Integer)
{
   reads_zeros(nir_type_uint32, 0, 4);
}

/* As a prolog loads it for a shader object or a pipeline with dynamic input */
TEST_F(VertexInput, OfNoType)
{
   reads_zeros(nir_type_invalid, 0, 4);
}

/* Half of a double's or a 64-bit integer's words */
TEST_F(VertexInput, LastWords)
{
   reads_zeros(nir_type_uint32, 2, 2);
}
