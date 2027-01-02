/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "agx_tilebuffer.h"
}

#include <gtest/gtest.h>

/* G15: which stores to a layer read the image's descriptor to check it */
class SpilledTargets : public testing::Test {
 protected:
   SpilledTargets()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                          &agx_nir_options, "spilled targets");
      b = &_b;
   }

   ~SpilledTargets()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   /* The stores, and those whose x is the check's choice */
   void lower(unsigned *stores, unsigned *checked)
   {
      agx_nir_lower_texture_gen(b->shader, true);
      *stores = *checked = 0;

      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_store)
               continue;

            nir_scalar x = nir_scalar_resolved(intr->src[1].ssa, 0);
            ++*stores;
            *checked +=
               nir_scalar_is_alu(x) && nir_scalar_alu_op(x) == nir_op_bcsel;
         }
      }
   }

   nir_builder _b, *b;
};

/* The layer is the tile's: the driver's own coordinates */
TEST_F(SpilledTargets, StoreWithoutACheck)
{
   enum pipe_format format = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&format, 1, 1, false, true);
   tib.spilled[0] = true;

   nir_intrinsic_instr *store =
      nir_store_output(b, nir_imm_vec4(b, 1, 2, 3, 4), nir_imm_int(b, 0));
   struct nir_io_semantics sem = {};
   sem.location = FRAG_RESULT_DATA0;
   sem.num_slots = 1;
   nir_intrinsic_set_io_semantics(store, sem);
   nir_intrinsic_set_write_mask(store, 0xf);

   unsigned base = 0, stores, checked;
   bool translucent = false;
   ASSERT_TRUE(agx_nir_lower_tilebuffer(b->shader, &tib, NULL, &base, NULL,
                                        &translucent));
   lower(&stores, &checked);
   EXPECT_EQ(stores, 1u);
   EXPECT_EQ(checked, 0u);
}

TEST_F(SpilledTargets, AnApplicationsStoreIsChecked)
{
   nir_def *coord = nir_u2u32(b, nir_load_pixel_coord(b));
   coord = nir_vector_insert_imm(b, nir_pad_vec4(b, coord),
                                 nir_load_layer_id(b), 2);
   nir_intrinsic_instr *store = nir_bindless_image_store(
      b, nir_load_texture_handle_agx(b, nir_imm_int(b, 1)), coord,
      nir_imm_int(b, 0), nir_imm_vec4(b, 1, 2, 3, 4), nir_imm_int(b, 0));
   nir_intrinsic_set_image_dim(store, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(store, true);
   nir_intrinsic_set_format(store, PIPE_FORMAT_R8G8B8A8_UNORM);

   unsigned stores, checked;
   lower(&stores, &checked);
   EXPECT_EQ(stores, 1u);
   EXPECT_EQ(checked, 1u);
}
