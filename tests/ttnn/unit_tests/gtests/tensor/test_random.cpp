// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ttnn/operations/functions.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::random::test {

template <typename T>
void expect_zeros_and_ones(tt::tt_metal::DataType dtype) {
    seed(0);
    const std::vector<T> values = random(ttnn::Shape({32, 32}), dtype).to_vector<T>();
    EXPECT_TRUE(std::ranges::all_of(values, [](T v) { return v <= 1; }));
    // A uniform draw from {0, 1}: each value should take roughly half the elements.
    const auto min_count = static_cast<std::ptrdiff_t>(values.size()) * 2 / 5;
    EXPECT_GT(std::ranges::count(values, T{0}), min_count);
    EXPECT_GT(std::ranges::count(values, T{1}), min_count);
}

// Regression: random() returned all zeros for uint8/uint16.
TEST(RandomTest, Uint8DrawsValuesInRange) { expect_zeros_and_ones<uint8_t>(tt::tt_metal::DataType::UINT8); }

TEST(RandomTest, Uint16DrawsValuesInRange) { expect_zeros_and_ones<uint16_t>(tt::tt_metal::DataType::UINT16); }

// Two draws of 32 values must continue one sequence, i.e. match a single draw of 64.
template <typename T>
void expect_draws_continue_sequence(T low, T high) {
    seed(0);
    auto draws = uniform(low, high, ttnn::Shape({1, 32})).template to_vector<T>();
    const auto next = uniform(low, high, ttnn::Shape({1, 32})).template to_vector<T>();
    draws.insert(draws.end(), next.begin(), next.end());

    seed(0);
    const auto single = uniform(low, high, ttnn::Shape({1, 64})).template to_vector<T>();
    EXPECT_EQ(draws, single);
    seed(0);
}

// Regression: each call drew from a copy of the generator, so every call repeated the same tensor.
TEST(RandomTest, SuccessiveDrawsAdvanceTheGenerator) {
    expect_draws_continue_sequence(0.0f, 1.0f);
    expect_draws_continue_sequence(0u, 100000u);
    expect_draws_continue_sequence(::bfloat16(0.0f), ::bfloat16(1.0f));
    expect_draws_continue_sequence(uint8_t{0}, uint8_t{255});
    expect_draws_continue_sequence(uint16_t{0}, uint16_t{65535});
}

// seed(k) must make random() reproducible.
template <typename T>
void expect_seed_reproducible(tt::tt_metal::DataType dtype) {
    seed(7);
    const auto first = random(ttnn::Shape({1, 32}), dtype).to_vector<T>();
    seed(7);
    const auto second = random(ttnn::Shape({1, 32}), dtype).to_vector<T>();
    EXPECT_EQ(first, second);
}

TEST(RandomTest, Uint8Uint16SeedIsReproducible) {
    expect_seed_reproducible<uint8_t>(tt::tt_metal::DataType::UINT8);
    expect_seed_reproducible<uint16_t>(tt::tt_metal::DataType::UINT16);
    seed(0);
}

}  // namespace ttnn::random::test
