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

   nir_builder _b, *b;
};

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
