// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "control.h"

#include "gtest/gtest.h"

namespace berberis::aot {
namespace {

TEST(AotControlTest, PackageNames) {
  for (const char* good : {"com.example", "com.example.app_2", "a.b", "android", "A_b.C9"})
    EXPECT_TRUE(ValidPackageName(good)) << good;
  for (const char* bad : {"",
                          "example",
                          "com..example",
                          ".com",
                          "com.",
                          "com.9app",
                          "com-x.y",
                          "com.example/../x",
                          "com.exa mple",
                          "uid:1000"})
    EXPECT_FALSE(ValidPackageName(bad)) << bad;
  EXPECT_FALSE(ValidPackageName(std::string(256, 'a')));
}

TEST(AotControlTest, PolicyRoundTripsAndRejectsUnknownText) {
  AotPolicy policy;
  policy.mode = AotMode::kSelected;
  policy.paused = true;
  policy.workers = 3;
  policy.apps = {{"com.miHoYo.ys", true}, {"com.example.big", false}};
  const std::string text = FormatAotPolicy(policy);
  EXPECT_EQ(text,
            "BERBERIS-AOT-POLICY-1\nmode selected\npaused yes\nworkers 3\n"
            "app com.example.big off\napp com.miHoYo.ys on\n");
  AotPolicy parsed;
  ASSERT_TRUE(ParseAotPolicy(text, &parsed));
  EXPECT_EQ(parsed.mode, AotMode::kSelected);
  EXPECT_TRUE(parsed.paused);
  EXPECT_EQ(parsed.workers, 3u);
  EXPECT_EQ(parsed.apps, policy.apps);
  // Policies written before the worker count existed keep one compiler.
  ASSERT_TRUE(ParseAotPolicy("BERBERIS-AOT-POLICY-1\nmode all\npaused no\n", &parsed));
  EXPECT_EQ(parsed.workers, 1u);
  ASSERT_TRUE(ParseAotPolicy("BERBERIS-AOT-POLICY-1\n", &parsed));
  EXPECT_EQ(parsed.mode, AotMode::kAll);
  EXPECT_FALSE(parsed.paused);
  EXPECT_EQ(parsed.workers, 1u);
  EXPECT_TRUE(parsed.apps.empty());
  for (const char* bad : {"",
                          "mode all\n",
                          "BERBERIS-AOT-POLICY-1\nmode some\n",
                          "BERBERIS-AOT-POLICY-1\napp bad on\n",
                          "BERBERIS-AOT-POLICY-1\napp com.a.b maybe\n",
                          "BERBERIS-AOT-POLICY-1\napp com.a.b on\napp com.a.b off\n",
                          "BERBERIS-AOT-POLICY-1\nmode all",
                          "BERBERIS-AOT-POLICY-1\nquota 5\n",
                          "BERBERIS-AOT-POLICY-1\nworkers 0\n",
                          "BERBERIS-AOT-POLICY-1\nworkers 5\n",
                          "BERBERIS-AOT-POLICY-1\nworkers two\n"})
    EXPECT_FALSE(ParseAotPolicy(bad, &parsed)) << bad;
  unsigned workers = 0;
  EXPECT_TRUE(ParseWorkers("4", &workers));
  EXPECT_EQ(workers, 4u);
  for (const char* bad : {"", "0", "5", "-1", "2x", "18446744073709551617"})
    EXPECT_FALSE(ParseWorkers(bad, &workers)) << bad;
}

TEST(AotControlTest, PolicySystemLibraries) {
  AotPolicy policy;
  EXPECT_TRUE(policy.system);
  // On, the default, is not written, so older libraries still read the policy.
  EXPECT_EQ(FormatAotPolicy(policy), "BERBERIS-AOT-POLICY-1\nmode all\npaused no\nworkers 1\n");
  policy.system = false;
  const std::string text = FormatAotPolicy(policy);
  EXPECT_EQ(text, "BERBERIS-AOT-POLICY-1\nmode all\npaused no\nworkers 1\nsystem off\n");
  AotPolicy parsed;
  ASSERT_TRUE(ParseAotPolicy(text, &parsed));
  EXPECT_FALSE(parsed.system);
  ASSERT_TRUE(ParseAotPolicy("BERBERIS-AOT-POLICY-1\nsystem on\n", &parsed));
  EXPECT_TRUE(parsed.system);
  for (const char* bad : {"BERBERIS-AOT-POLICY-1\nsystem maybe\n",
                          "BERBERIS-AOT-POLICY-1\nsystem off\nsystem on\n",
                          "BERBERIS-AOT-POLICY-1\nsystem\n"})
    EXPECT_FALSE(ParseAotPolicy(bad, &parsed)) << bad;
  ControlCommand command;
  ASSERT_TRUE(ParseControlCommand("system off", &command));
  EXPECT_EQ(command.verb, "system");
  EXPECT_EQ(command.args, std::vector<std::string>{"off"});
  ASSERT_TRUE(ParseControlCommand("rebuild system", &command));
  EXPECT_EQ(command.args, std::vector<std::string>{"system"});
}

TEST(AotControlTest, PackagesListMapsAppIds) {
  const auto map = ParsePackagesList(
      "com.example.one 10123 0 /data/user/0/com.example.one default:targetSdkVersion=34 3003\n"
      "com.example.two 10124 1 /data/user/0/com.example.two default 3003\n"
      "android 1000 0 /data/system platform:privapp:targetSdkVersion=36 none\n"
      "com.android.settings 1000 0 /data/user_de/0/com.android.settings platform none\n"
      "broken\n"
      "bad/name 10125 0 /x default none\n"
      "com.example.nouid x 0 /x default none");
  ASSERT_EQ(map.size(), 3u);
  EXPECT_EQ(map.at(10123), std::vector<std::string>{"com.example.one"});
  EXPECT_EQ(map.at(1000), (std::vector<std::string>{"android", "com.android.settings"}));
}

TEST(AotControlTest, DecisionsFollowModeAndOverrides) {
  AotPolicy all;
  all.apps = {{"com.on.app", true}, {"com.off.app", false}};
  EXPECT_EQ(DecideCompile(all, {"com.other.app"}), AotDecision::kQueue);
  EXPECT_EQ(DecideCompile(all, {"com.on.app"}), AotDecision::kPriority);
  EXPECT_EQ(DecideCompile(all, {"com.off.app"}), AotDecision::kSkip);
  EXPECT_EQ(DecideCompile(all, {}), AotDecision::kQueue);
  // A shared source follows its most permissive package.
  EXPECT_EQ(DecideCompile(all, {"com.off.app", "com.other.app"}), AotDecision::kQueue);
  EXPECT_EQ(DecideCompile(all, {"com.off.app", "com.on.app"}), AotDecision::kPriority);

  AotPolicy selected = all;
  selected.mode = AotMode::kSelected;
  EXPECT_EQ(DecideCompile(selected, {"com.other.app"}), AotDecision::kSkip);
  EXPECT_EQ(DecideCompile(selected, {}), AotDecision::kSkip);
  EXPECT_EQ(DecideCompile(selected, {"com.on.app"}), AotDecision::kPriority);
  EXPECT_EQ(DecideCompile(selected, {"com.other.app", "com.on.app"}), AotDecision::kPriority);

  EXPECT_STREQ(AppPolicyName(all, "com.on.app"), "on");
  EXPECT_STREQ(AppPolicyName(all, "com.off.app"), "off");
  EXPECT_STREQ(AppPolicyName(all, "com.other.app"), "default");
}

TEST(AotControlTest, ControlCommands) {
  ControlCommand command;
  ASSERT_TRUE(ParseControlCommand("app com.example.one on\n", &command));
  EXPECT_EQ(command.verb, "app");
  EXPECT_EQ(command.args, (std::vector<std::string>{"com.example.one", "on"}));
  ASSERT_TRUE(ParseControlCommand("status", &command));
  EXPECT_TRUE(command.args.empty());
  ASSERT_TRUE(ParseControlCommand("workers 3", &command));
  EXPECT_EQ(command.args, std::vector<std::string>{"3"});
  for (const char* bad : {"",
                          "\n",
                          "Status",
                          "app com.example.one on\nrebuild x.y\n",
                          "clear /data/app",
                          "clear com.example.one;rm",
                          "app ../x on"})
    EXPECT_FALSE(ParseControlCommand(bad, &command)) << bad;
  EXPECT_FALSE(ParseControlCommand(std::string(2000, 'a'), &command));
}

TEST(AotControlTest, JsonStrings) {
  EXPECT_EQ(JsonString("plain/path.so"), "\"plain/path.so\"");
  EXPECT_EQ(JsonString("q\"b\\"), "\"q\\\"b\\\\\"");
  EXPECT_EQ(JsonString(std::string("n\nx\x01\xff", 5)), "\"n\\u000ax\\u0001\\u00ff\"");
}

}  // namespace
}  // namespace berberis::aot
