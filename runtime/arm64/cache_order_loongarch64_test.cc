// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "persistent_cache_order.h"

#include <openssl/sha.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>

#include "gtest/gtest.h"

namespace berberis {
namespace {
constexpr size_t kLimit = 16384;
uint64_t OrderClock() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

template <typename Rank>
void LegacyOrder(std::vector<size_t>& order, size_t limit, Rank rank) {
  std::stable_sort(
      order.begin(), order.end(), [&](size_t a, size_t b) { return rank(a) < rank(b); });
  if (order.size() > limit) order.resize(limit);
}

TEST(PersistentCacheOrderTest, MatchesStableOrderingWithTiesAndTruncation) {
  std::mt19937_64 random(0x527361);
  for (size_t count : {0u, 1u, 31u, 1024u, 16384u, 32769u}) {
    std::vector<size_t> input(count);
    std::iota(input.begin(), input.end(), 0);
    std::shuffle(input.begin(), input.end(), random);
    std::vector<uint64_t> ranks(count);
    for (auto& rank : ranks) rank = random() % 7;  // Many ties, non-file input order.
    for (size_t limit : {size_t{0}, size_t{1}, count / 2, count, kLimit}) {
      auto expected = input, actual = input;
      size_t calls = 0;
      LegacyOrder(expected, limit, [&](size_t i) { return ranks[i]; });
      OrderPersistentCacheEntries(actual, limit, [&](size_t i) {
        ++calls;
        return ranks[i];
      });
      EXPECT_EQ(actual, expected);
      EXPECT_EQ(calls, limit ? count : 0);
    }
    auto same = input;
    OrderPersistentCacheEntries(same, kLimit, [](size_t) { return kLimit; });
    input.resize(std::min(input.size(), kLimit));
    EXPECT_EQ(same, input);  // Unknown-history entries retain their input order.
  }
}

TEST(PersistentCacheOrderTest, IndependentBenchmark) {
  if (!getenv("BERBERIS_CACHE_ORDER_BENCH")) GTEST_SKIP() << "Opt-in scheduling benchmark";
  std::mt19937_64 random(0x913729);
  for (size_t count : {32u, 1024u, 16384u, 65536u, 131072u}) {
    std::vector<std::string> keys;
    std::vector<size_t> input(count);
    std::iota(input.begin(), input.end(), 0);
    for (size_t i = 0; i < count; ++i) {
      unsigned char digest[SHA256_DIGEST_LENGTH];
      SHA256(reinterpret_cast<const unsigned char*>(&i), sizeof(i), digest);
      keys.emplace_back(reinterpret_cast<const char*>(digest), sizeof(digest));
    }
    auto sequence = input;
    std::shuffle(sequence.begin(), sequence.end(), random);
    for (bool history : {false, true}) {
      std::unordered_map<std::string, uint64_t> ranks;
      if (history)
        for (size_t i = 0; i < std::min(kLimit, count / 2); ++i)
          ranks.emplace(keys[sequence[i]], i);
      auto rank = [&](size_t i) {
        auto found = ranks.find(keys[i]);
        return found == ranks.end() ? uint64_t{kLimit} : found->second;
      };
      auto expected = input;
      size_t old_lookups = 0;
      LegacyOrder(expected, kLimit, [&](size_t i) {
        ++old_lookups;
        return rank(i);
      });
      size_t iterations = std::max(size_t{2}, size_t{200000} / count);
      for (unsigned round = 0; round < 7; ++round) {
        for (unsigned order = 0; order < 2; ++order) {
          bool optimized = (round + order) % 2;
          uint64_t total = 0;
          for (size_t iteration = 0; iteration < iterations + 1; ++iteration) {
            auto actual = input;  // Common input copy and assertions outside timing.
            auto before = OrderClock();
            if (!optimized) {
              LegacyOrder(actual, kLimit, rank);
            } else if (ranks.empty()) {
              if (actual.size() > kLimit) actual.resize(kLimit);
            } else {
              OrderPersistentCacheEntries(actual, kLimit, rank);
            }
            auto elapsed = OrderClock() - before;
            ASSERT_EQ(actual, expected);
            if (iteration) total += elapsed;
          }
          printf(
              "CACHE_ORDER {\"entries\":%zu,\"history\":%s,\"optimized\":%s,"
              "\"round\":%u,\"iterations\":%zu,\"cpu_ns\":%llu,\"rank_lookups\":%zu}\n",
              count,
              history ? "true" : "false",
              optimized ? "true" : "false",
              round,
              iterations,
              (unsigned long long)total,
              optimized ? (history ? count : 0) : old_lookups);
        }
      }
    }
  }
}
}  // namespace
}  // namespace berberis
