/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include <functional>
#include <string>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
bool agx_nir_lower_frag_sidefx(nir_shader *s);
}

#include <gtest/gtest.h>

/* Where the depth and stencil tests of a shader that discards run. A quad that
 * fails them ends there, so they may not come between a read of other lanes
 * and a later one. The order is told by a letter each: r reads other lanes, q
 * the quad's, k kills without testing, t tests (and may kill), brackets hold a
 * branch and braces a loop. */
class LateTests : public testing::Test {
 protected:
   LateTests()
   {
      glsl_type_singleton_init_or_ref();
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                         &agx_nir_options, "late tests");
      b.shader->info.fs.uses_discard = true;
   }

   ~LateTests()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   void read()
   {
      nir_ballot(&b, 1, 32, nir_imm_true(&b));
   }

   void kill()
   {
      nir_demote_samples(&b, nir_load_sample_mask(&b));
   }

   void branch(std::function<void()> body)
   {
      nir_push_if(&b, nir_load_front_face(&b, 1));
      body();
      nir_pop_if(&b, NULL);
   }

   void loop(std::function<void()> body)
   {
      nir_push_loop(&b);
      body();
      nir_break_if(&b, nir_load_front_face(&b, 1));
      nir_pop_loop(&b, NULL);
   }

   std::string letters(struct exec_list *list)
   {
      std::string s;

      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            std::string in = letters(&nif->then_list) + letters(&nif->else_list);
            s += in.empty() ? "" : "(" + in + ")";
         } else if (node->type == nir_cf_node_loop) {
            s += "{" + letters(&nir_cf_node_as_loop(node)->body) + "}";
         } else {
            nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_ballot:
               case nir_intrinsic_load_active_subgroup_count_agx:
                  s += "r";
                  break;
               case nir_intrinsic_quad_swap_horizontal:
                  s += "q";
                  break;
               case nir_intrinsic_demote_samples:
                  s += "?";
                  break;
               case nir_intrinsic_sample_mask_agx:
                  s += nir_src_is_const(intr->src[1]) &&
                             nir_src_as_uint(intr->src[1]) == 0
                          ? "k"
                          : "t";
                  break;
               default:
                  break;
               }
            }
         }
      }

      return s;
   }

   std::string lowered()
   {
      agx_nir_lower_sample_mask(b.shader);
      nir_validate_shader(b.shader, "after agx_nir_lower_sample_mask");
      return letters(&b.impl->body);
   }

   nir_builder b;
};

TEST_F(LateTests, NoReads)
{
   kill();
   kill();
   EXPECT_EQ(lowered(), "kt");
}

TEST_F(LateTests, ReadsBefore)
{
   read();
   kill();
   EXPECT_EQ(lowered(), "rt");
}

TEST_F(LateTests, ReadsAfter)
{
   kill();
   read();
   read();
   EXPECT_EQ(lowered(), "trr");
}

TEST_F(LateTests, ReadsBetweenDiscards)
{
   read();
   kill();
   read();
   kill();
   EXPECT_EQ(lowered(), "rkrt");
}

TEST_F(LateTests, ReadsOnBothSides)
{
   read();
   kill();
   read();
   read();
   EXPECT_EQ(lowered(), "rkrrt");
}

TEST_F(LateTests, CountOfLanes)
{
   nir_load_active_subgroup_count_agx(&b, 32);
   kill();
   nir_load_active_subgroup_count_agx(&b, 32);
   EXPECT_EQ(lowered(), "rkrt");
}

TEST_F(LateTests, QuadAfter)
{
   read();
   kill();
   nir_quad_swap_horizontal(&b, nir_imm_int(&b, 7));
   EXPECT_EQ(lowered(), "rtq");
}

TEST_F(LateTests, ReadInBranchAfter)
{
   read();
   kill();
   branch([&] { read(); });
   EXPECT_EQ(lowered(), "rk(r)t");
}

TEST_F(LateTests, ReadInLoopAfter)
{
   read();
   kill();
   loop([&] { branch([&] { read(); }); });
   EXPECT_EQ(lowered(), "rk{(r)}t");
}

TEST_F(LateTests, DiscardAndReadInBranch)
{
   branch([&] {
      kill();
      read();
   });
   EXPECT_EQ(lowered(), "(kr)t");
}

TEST_F(LateTests, DiscardAndReadInBranchThenRead)
{
   branch([&] {
      kill();
      read();
   });
   read();
   EXPECT_EQ(lowered(), "(kr)rt");
}

TEST_F(LateTests, DiscardAndReadInLoopThenReadInBranch)
{
   loop([&] {
      kill();
      read();
   });
   branch([&] { read(); });
   EXPECT_EQ(lowered(), "{kr}(r)t");
}

TEST_F(LateTests, DiscardInBranchReadsAfter)
{
   branch([&] { kill(); });
   read();
   EXPECT_EQ(lowered(), "(k)tr");
}

/* The tests come first, or with the depth in the epilog */
TEST_F(LateTests, EarlyTests)
{
   b.shader->info.fs.early_fragment_tests = true;
   read();
   kill();
   read();
   EXPECT_EQ(lowered(), "trkr");
}

TEST_F(LateTests, WritesDepth)
{
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   read();
   kill();
   read();
   EXPECT_EQ(lowered(), "rkr");
}

/* A shader with side effects writes its depth, by whether the draw's depth
 * test is NEVER. The divergence analysis, which passes run before the value
 * becomes a load of the root table, aborts on an intrinsic it does not know. */
TEST_F(LateTests, TheDrawsDepthTestIsUniform)
{
   nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x1000));
   b.shader->info.writes_memory = true;

   /* What was known of the shader does not cover the new instructions */
   nir_metadata_require(b.impl, nir_metadata_divergence);
   ASSERT_TRUE(agx_nir_lower_frag_sidefx(b.shader));
   EXPECT_FALSE(b.impl->valid_metadata & nir_metadata_divergence);
   nir_validate_shader(b.shader, "after");

   nir_divergence_analysis(b.shader);

   unsigned found = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (intr->intrinsic == nir_intrinsic_load_depth_never_agx) {
               EXPECT_FALSE(intr->def.divergent);
               ++found;
            }
         }
      }
   }

   EXPECT_EQ(found, 1u);
}
