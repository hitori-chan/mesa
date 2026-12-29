/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include <gtest/gtest.h>

static void
as_images(nir_def *def, unsigned *size, unsigned *align,
          nir_preamble_class *cls)
{
   *size = *align = 1;
   *cls = nir_preamble_class_image;
}

static float
products_cost(nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu ? 10.0f : 0.0f;
}

static float
no_cost(nir_def *def, const void *data)
{
   return 0.0f;
}

static bool
all_but_products(const nir_instr *instr, const void *data)
{
   return instr->type != nir_instr_type_alu;
}

/* One value on both sides of an if, which one store of the preamble serves,
 * and other ones, more than the room for their class: each load reads the class
 * and the place of a store */
TEST(OptPreamble, ASharedStoreThatFellBack)
{
   static const nir_shader_compiler_options compiler = {};
   glsl_type_singleton_init_or_ref();

   for (unsigned images = 0; images < 4; ++images) {
      nir_builder _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      &compiler, "preamble");
      nir_builder *b = &_b;
      nir_def *in = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
                                           .base = 0, .range = 4);
      nir_def *lane = nir_load_local_invocation_index(b);

      nir_if *nif = nir_push_if(b, nir_ieq_imm(b, lane, 0));
      for (unsigned side = 0; side < 2; ++side) {
         if (side)
            nir_push_else(b, nif);

         for (unsigned i = 0; i < 3; ++i) {
            nir_def *v = nir_imul(b, in, nir_imm_int(b, 3 + i));
            nir_store_global(b, v, nir_imm_int64(b, 64 * side + 4 * i));
         }
      }
      nir_pop_if(b, nif);

      nir_opt_preamble_options options = {};
      options.def_size = as_images;
      options.preamble_storage_size[nir_preamble_class_general] = 16;
      options.preamble_storage_size[nir_preamble_class_image] = images;
      options.instr_cost_cb = products_cost;
      options.rewrite_cost_cb = no_cost;
      options.avoid_instr_cb = all_but_products;

      unsigned sizes[nir_preamble_num_classes] = {0};
      ASSERT_TRUE(nir_opt_preamble(b->shader, &options, sizes));
      nir_validate_shader(b->shader, "after nir_opt_preamble");

      unsigned stores[2] = {0}, loads[2] = {0};
      nir_foreach_function_impl(impl, b->shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               bool store = intr->intrinsic == nir_intrinsic_store_preamble;
               if (!store && intr->intrinsic != nir_intrinsic_load_preamble)
                  continue;

               bool image = nir_intrinsic_preamble_class(intr) ==
                            nir_preamble_class_image;
               ++(store ? stores : loads)[image];
            }
         }
      }

      unsigned in_images = MIN2(images, 3);
      EXPECT_EQ(stores[true], in_images);
      EXPECT_EQ(stores[false], 3 - in_images);
      EXPECT_EQ(loads[true], 2 * in_images);
      EXPECT_EQ(loads[false], 2 * (3 - in_images));
      ralloc_free(b->shader);
   }

   glsl_type_singleton_decref();
}
