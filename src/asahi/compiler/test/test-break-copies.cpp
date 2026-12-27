/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "agx_test.h"

#include <gtest/gtest.h>

/* A loop's conditional break whose side copies the loop's results, on code
 * after register allocation: agx_opt_break_copies makes the copies before the
 * if, so that agx_opt_break_if fuses it with the break
 *
 *    F: if r0 == r1; T: copies, break; E: else, pop_exec
 *    A: the loop goes on, to A2 or by a second exit, T2 and E2
 *    A2: writes r2 and r3, then back to F
 *    X: past the loop, reads r2 and r3
 */
class BreakCopies : public testing::Test {
 protected:
   BreakCopies()
   {
      mem_ctx = ralloc_context(NULL);
      memset(&key, 0, sizeof(key));

      b = agx_test_builder(mem_ctx);
      ctx = b->shader;
      ctx->key = &key;

      for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
         r[i] = agx_register(2 * i, AGX_SIZE_32);

      F = agx_start_block(ctx);
      T = agx_test_block(ctx);
      E = agx_test_block(ctx);
      A = agx_test_block(ctx);
      T2 = agx_test_block(ctx);
      E2 = agx_test_block(ctx);
      A2 = agx_test_block(ctx);
      X = agx_test_block(ctx);

      agx_block_add_successor(F, T);
      agx_block_add_successor(F, E);
      agx_block_add_successor(T, X);
      agx_block_add_successor(E, A);
      agx_block_add_successor(A2, F);

      at(F);
      agx_mov_imm_to(b, r[4], 7);
      if_ = agx_if_icmp(b, r[0], r[1], 1, AGX_ICOND_UEQ, false, E);

      at(E);
      agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, A);
      agx_pop_exec(b, 1);

      at(A2);
      agx_mov_to(b, r[2], r[0]);
      agx_mov_to(b, r[3], r[1]);

      at(X);
      agx_unit_test(b, r[2]);
      agx_unit_test(b, r[3]);
   }

   ~BreakCopies()
   {
      ralloc_free(mem_ctx);
   }

   void at(agx_block *block)
   {
      b->cursor = agx_after_block(block);
   }

   /* A second exit behind the first; T2 is left open for its copies */
   void second()
   {
      agx_block_add_successor(A, T2);
      agx_block_add_successor(A, E2);
      agx_block_add_successor(T2, X);
      agx_block_add_successor(E2, A2);

      at(A);
      agx_if_icmp(b, r[0], r[4], 1, AGX_ICOND_UEQ, false, E2);

      at(E2);
      agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, A2);
      agx_pop_exec(b, 1);
   }

   /* The sides' ends, then the passes; whether the if is one with its break */
   bool fused()
   {
      at(T);
      agx_break(b, 1, X);

      if (agx_num_successors(A)) {
         at(T2);
         agx_break(b, 1, X);
      } else {
         agx_block_add_successor(A, A2);
      }

      agx_opt_break_copies(ctx);
      agx_opt_empty_else(ctx);
      agx_opt_break_if(ctx);

      return starts_with_break(A);
   }

   static bool starts_with_break(agx_block *block)
   {
      agx_instr *I = agx_first_instr(block);

      return I && I->op == AGX_OPCODE_BREAK_IF_ICMP;
   }

   void *mem_ctx;
   agx_shader_key key;
   agx_builder *b;
   agx_context *ctx;
   agx_block *F, *T, *E, *A, *T2, *E2, *A2, *X;
   agx_instr *if_;
   agx_index r[8];
};

/* A constant and a register: both before the break, in their order */
TEST_F(BreakCopies, Fused)
{
   at(T);
   agx_instr *I = agx_mov_imm_to(b, r[2], 1);
   agx_instr *J = agx_mov_to(b, r[3], r[4]);

   EXPECT_TRUE(fused());
   EXPECT_EQ(agx_last_instr(F), J);
   EXPECT_EQ(agx_prev_op(J), I);
   EXPECT_TRUE(list_is_empty(&T->instructions));
   EXPECT_TRUE(list_is_empty(&E->instructions));
}

/* As many as may move */
TEST_F(BreakCopies, Three)
{
   at(T);
   agx_mov_imm_to(b, r[2], 1);
   agx_mov_imm_to(b, r[3], 2);
   agx_mov_imm_to(b, r[5], 3);

   EXPECT_TRUE(fused());
}

/* The next trip reads the register before anything writes it: only the back
 * edge says so */
TEST_F(BreakCopies, ReadByTheNextTrip)
{
   agx_remove_instruction(agx_first_instr(A2));
   b->cursor = agx_before_block(F);
   agx_unit_test(b, r[2]);
   at(T);
   agx_instr *I = agx_mov_imm_to(b, r[2], 1);

   EXPECT_FALSE(fused());
   EXPECT_EQ(agx_first_instr(T), I);
}

/* The same loop with nothing of it read in the next trip */
TEST_F(BreakCopies, NotReadByTheNextTrip)
{
   agx_remove_instruction(agx_first_instr(A2));
   at(T);
   agx_mov_imm_to(b, r[2], 1);

   EXPECT_TRUE(fused());
}

/* Two exits, each with its own value: a lane that takes the second has not left
 * at the first, so it may lose the first's */
TEST_F(BreakCopies, TwoExits)
{
   second();
   at(T);
   agx_instr *I = agx_mov_imm_to(b, r[2], 1);
   at(T2);
   agx_instr *J = agx_mov_imm_to(b, r[2], 2);

   EXPECT_TRUE(fused());
   EXPECT_TRUE(starts_with_break(A2));
   EXPECT_EQ(agx_last_instr(F), I);

   /* The first exit's lanes have left before the second's copy */
   EXPECT_EQ(agx_last_instr(A), J);
   EXPECT_EQ(agx_prev_op(J), agx_first_instr(A));
}

/* The second exit's value is in the register already, with no copy: the first
 * must not write it for the lanes that stay */
TEST_F(BreakCopies, SecondExitKeepsTheRegister)
{
   second();
   at(T);
   agx_instr *I = agx_mov_imm_to(b, r[2], 1);

   EXPECT_FALSE(fused());
   EXPECT_EQ(agx_first_instr(T), I);
   EXPECT_TRUE(starts_with_break(A2));
}

/* The lanes that stay read the register */
TEST_F(BreakCopies, ReadInTheLoop)
{
   at(T);
   agx_instr *I = agx_mov_imm_to(b, r[2], 1);
   b->cursor = agx_before_block(A);
   agx_unit_test(b, r[2]);

   EXPECT_FALSE(fused());
   EXPECT_EQ(agx_first_instr(T), I);
}

/* One half of it is enough */
TEST_F(BreakCopies, HalfReadInTheLoop)
{
   at(T);
   agx_mov_imm_to(b, r[2], 1);
   b->cursor = agx_before_block(A);
   agx_unit_test(b, agx_register(5, AGX_SIZE_16));

   EXPECT_FALSE(fused());
}

/* The if compares it */
TEST_F(BreakCopies, ReadByTheIf)
{
   if_->src[1] = r[3];
   b->cursor = agx_before_block(A);
   agx_mov_to(b, r[1], r[0]);
   at(T);
   agx_mov_imm_to(b, r[3], 1);

   EXPECT_FALSE(fused());
}

/* One copy writes what the next reads */
TEST_F(BreakCopies, ReadByTheNextCopy)
{
   at(T);
   agx_mov_imm_to(b, r[4], 1);
   agx_mov_to(b, r[2], r[4]);

   EXPECT_FALSE(fused());
}

/* A value no instruction of the if's block makes may still be loading */
TEST_F(BreakCopies, SourceFromBefore)
{
   at(T);
   agx_mov_to(b, r[2], r[5]);

   EXPECT_FALSE(fused());
}

/* Nor one a load of the if's block makes */
TEST_F(BreakCopies, SourceFromALoad)
{
   b->cursor = agx_before_instr(if_);
   agx_device_load_to(b, r[5], agx_register(12, AGX_SIZE_64), agx_zero(),
                      AGX_FORMAT_I32, 1, 0, false);
   at(T);
   agx_mov_to(b, r[2], r[5]);

   EXPECT_FALSE(fused());
}

/* More than a jmp_exec_none would pass over */
TEST_F(BreakCopies, Four)
{
   at(T);
   for (unsigned i = 2; i < 6; ++i)
      agx_mov_imm_to(b, r[i], i);

   EXPECT_FALSE(fused());
}

TEST_F(BreakCopies, Arithmetic)
{
   at(T);
   agx_bitop_to(b, r[2], r[4], r[4], 0xA);

   EXPECT_FALSE(fused());
}

/* The other side does something: the if stays, and so do the copies */
TEST_F(BreakCopies, OtherSide)
{
   at(T);
   agx_instr *I = agx_mov_imm_to(b, r[2], 1);
   b->cursor = agx_after_instr(agx_first_instr(E));
   agx_mov_imm_to(b, r[5], 1);

   EXPECT_FALSE(fused());
   EXPECT_EQ(agx_first_instr(T), I);
}
