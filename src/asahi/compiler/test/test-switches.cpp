/*
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "agx_test.h"

#include <gtest/gtest.h>
#include "agx_debug.h"

/* The lists of AGX_G15_CF and its like (agx_g15_parse_switches) */
class Switches : public testing::Test {
 protected:
   uint64_t parse(const char *str)
   {
      static const struct debug_named_value names[] = {
         {"one", 1, ""}, {"two", 2, ""}, {"twofold", 4, ""}, {"both", 3, ""},
         DEBUG_NAMED_VALUE_END,
      };

      testing::internal::CaptureStderr();
      uint64_t value = agx_g15_parse_switches("AGX_G15_X", str, names, 5);
      told = testing::internal::GetCapturedStderr();
      return value;
   }

   std::string told;
};

TEST_F(Switches, AListReplacesTheDefault)
{
   EXPECT_EQ(parse(NULL), 5u);
   EXPECT_EQ(parse(""), 0u);
   EXPECT_EQ(parse("none"), 0u);
   EXPECT_EQ(parse("two"), 2u);
   EXPECT_EQ(parse("two,twofold"), 6u);
   EXPECT_EQ(parse("all"), 7u);
   EXPECT_EQ(told, "");
}

TEST_F(Switches, NamesEndAsInMesasLists)
{
   for (const char *str : {"one;twofold", "one|twofold", "one:twofold",
                           "one\ttwofold", " one twofold\n", ",one,,twofold,"}) {
      EXPECT_EQ(parse(str), 5u) << str;
      EXPECT_EQ(told, "") << str;
   }

   EXPECT_EQ(parse("-one;+two"), 6u);
   EXPECT_EQ(told, "");
}

TEST_F(Switches, SignsChangeTheDefault)
{
   EXPECT_EQ(parse("+two"), 7u);
   EXPECT_EQ(parse("-one"), 4u);
   EXPECT_EQ(parse("+two,-twofold"), 3u);
   EXPECT_EQ(parse("-one, +two"), 6u);
   EXPECT_EQ(parse("-both"), 4u);
   EXPECT_EQ(parse("-all,+two"), 2u);
   EXPECT_EQ(told, "");
}

TEST_F(Switches, AMixedListIsTold)
{
   EXPECT_EQ(parse("-one,two"), 6u);
   EXPECT_EQ(told, "AGX_G15_X=-one,two: names with signs and without, taken as "
                   "a change of the default\n");
   EXPECT_EQ(parse("two,-one"), 2u);
   EXPECT_EQ(told, "AGX_G15_X=two,-one: names with signs and without, taken as "
                   "a list of its own\n");
   EXPECT_EQ(parse("two-one"), 2u);
   EXPECT_NE(told, "");
   EXPECT_EQ(parse("- one"), 5u);
   EXPECT_NE(told, "");
}

TEST_F(Switches, AnUnknownNameIsTold)
{
   EXPECT_EQ(parse("two,tw"), 2u);
   EXPECT_EQ(told, "AGX_G15_X: no switch \"tw\"\n");
   EXPECT_EQ(parse("-twof"), 5u);
   EXPECT_EQ(told, "AGX_G15_X: no switch \"twof\"\n");
}
