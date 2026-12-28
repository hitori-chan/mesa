/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"

extern "C" {
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* agx_nir_lower_group_ids: the workgroup's position, the local one and its
 * index as the pass makes them from an invocation's place in the grid, against
 * their definitions; and the shaders it must leave alone. */
class GroupIds : public testing::Test {
 protected:
   GroupIds()
   {
      glsl_type_singleton_init_or_ref();
      _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "groupids");
      b = &_b;
      b->shader->info.internal = false;
      size(8, 8, 1);
   }

   ~GroupIds()
   {
      ralloc_free(b->shader);
      glsl_type_singleton_decref();
   }

   void size(unsigned x, unsigned y, unsigned z)
   {
      b->shader->info.workgroup_size[0] = x;
      b->shader->info.workgroup_size[1] = y;
      b->shader->info.workgroup_size[2] = z;
   }

   /* What the pass asks for: a read of a texture */
   void read()
   {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_1D;
      tex->coord_components = 1;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_int(b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);
   }

   void out(nir_def *def)
   {
      nir_unit_test_output(b, nir_u2u32(b, def));
   }

   void ids(unsigned bits)
   {
      nir_def *group = nir_load_workgroup_id(b);
      nir_def *local = nir_load_local_invocation_id(b);

      for (unsigned i = 0; i < 3; ++i)
         out(nir_channel(b, group, i));
      for (unsigned i = 0; i < 3; ++i)
         out(nir_u2uN(b, nir_channel(b, local, i), bits));
      out(nir_load_local_invocation_index(b));
   }

   static bool place(nir_builder *b, nir_intrinsic_instr *intr, void *data)
   {
      const uint32_t *id = (const uint32_t *)data;

      if (intr->intrinsic != nir_intrinsic_load_global_invocation_id)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_imm_ivec3(b, id[0], id[1], id[2]));
      return true;
   }

   /* The seven outputs of ids() for the invocation at a place in the grid */
   void check(const uint32_t at[3])
   {
      const uint16_t *s = b->shader->info.workgroup_size;
      nir_shader *run = nir_shader_clone(NULL, b->shader);
      bool progress;

      nir_shader_intrinsics_pass(run, place, nir_metadata_control_flow,
                                 (void *)at);
      do {
         progress = nir_opt_constant_folding(run);
         progress |= nir_opt_copy_prop(run);
         progress |= nir_opt_algebraic(run);
      } while (progress);

      const uint32_t local[3] = {at[0] % s[0], at[1] % s[1], at[2] % s[2]};
      const uint32_t want[7] = {
         at[0] / s[0], at[1] / s[1], at[2] / s[2], local[0], local[1], local[2],
         (local[2] * s[1] + local[1]) * s[0] + local[0]};
      unsigned n = 0;

      nir_foreach_block(block, nir_shader_get_entrypoint(run)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_unit_test_output)
               continue;

            nir_src src = nir_instr_as_intrinsic(instr)->src[0];
            ASSERT_TRUE(nir_src_is_const(src)) << "output " << n;
            ASSERT_LT(n, 7u);
            EXPECT_EQ(nir_src_as_uint(src), want[n])
               << "output " << n << " at " << at[0] << " " << at[1] << " "
               << at[2] << ", " << s[0] << "x" << s[1] << "x" << s[2];
            ++n;
         }
      }

      EXPECT_EQ(n, 7u);
      ralloc_free(run);
   }

   nir_builder _b, *b;
};

TEST_F(GroupIds, Positions)
{
   const unsigned sizes[][3] = {{8, 8, 1},   {1, 1, 1},  {4, 4, 4},
                                {16, 1, 2},  {1, 32, 1}, {64, 16, 1},
                                {1024, 1, 1}};
   const uint32_t at[][3] = {{0, 0, 0},     {7, 9, 0},       {8, 31, 1},
                             {1023, 64, 5}, {4096, 1889, 0}, {0xffffffff, 65535, 63},
                             {3023, 33, 7}};

   read();
   ids(32);

   for (auto s : sizes) {
      nir_shader *saved = b->shader;
      size(s[0], s[1], s[2]);
      b->shader = nir_shader_clone(NULL, saved);
      EXPECT_TRUE(agx_nir_lower_group_ids(b->shader));
      nir_validate_shader(b->shader, "after the pass");
      for (auto &a : at)
         check(a);
      ralloc_free(b->shader);
      b->shader = saved;
   }
}

TEST_F(GroupIds, NoTexture)
{
   ids(32);
   EXPECT_FALSE(agx_nir_lower_group_ids(b->shader));
}

TEST_F(GroupIds, NothingAsked)
{
   read();
   out(nir_channel(b, nir_load_global_invocation_id(b, 32), 0));
   EXPECT_FALSE(agx_nir_lower_group_ids(b->shader));
}

TEST_F(GroupIds, OddSize)
{
   size(8, 6, 1);
   read();
   ids(32);
   EXPECT_FALSE(agx_nir_lower_group_ids(b->shader));
}

TEST_F(GroupIds, SharedMemory)
{
   b->shader->info.shared_size = 16;
   read();
   ids(32);
   EXPECT_FALSE(agx_nir_lower_group_ids(b->shader));
}

TEST_F(GroupIds, AsksItsSubgroup)
{
   read();
   ids(32);
   out(nir_load_subgroup_id(b));
   EXPECT_FALSE(agx_nir_lower_group_ids(b->shader));
}

TEST_F(GroupIds, Barrier)
{
   read();
   ids(32);
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);
   EXPECT_FALSE(agx_nir_lower_group_ids(b->shader));
}
