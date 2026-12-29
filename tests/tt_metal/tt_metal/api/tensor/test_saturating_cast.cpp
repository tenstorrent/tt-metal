// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/experimental/tensor_apis_with_pad_values.hpp>

namespace tt::tt_metal {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(SaturatingCast, SignedIntegerSaturatesAndNaNGivesZero) {
    EXPECT_EQ(saturating_cast<int32_t>(2.9f), 2);
    EXPECT_EQ(saturating_cast<int32_t>(-2.9f), -2);
    EXPECT_EQ(saturating_cast<int32_t>(kNaN), 0);
    EXPECT_EQ(saturating_cast<int32_t>(3.0e9f), std::numeric_limits<int32_t>::max());
    EXPECT_EQ(saturating_cast<int32_t>(-3.0e9f), std::numeric_limits<int32_t>::min());
    EXPECT_EQ(saturating_cast<int32_t>(kInf), std::numeric_limits<int32_t>::max());
    EXPECT_EQ(saturating_cast<int32_t>(-kInf), std::numeric_limits<int32_t>::min());
    EXPECT_EQ(saturating_cast<int8_t>(-300.0f), std::numeric_limits<int8_t>::min());
}

TEST(SaturatingCast, UnsignedIntegerSaturates) {
    EXPECT_EQ(saturating_cast<uint32_t>(-1.0f), 0u);
    EXPECT_EQ(saturating_cast<uint32_t>(5.0e9f), std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(saturating_cast<uint16_t>(-1.0f), 0);
    EXPECT_EQ(saturating_cast<uint16_t>(70000.0f), std::numeric_limits<uint16_t>::max());
    EXPECT_EQ(saturating_cast<uint8_t>(300.0f), std::numeric_limits<uint8_t>::max());
}

TEST(SaturatingCast, FloatingPointIsPlainCast) {
    EXPECT_EQ(saturating_cast<float>(-1.5f), -1.5f);
    EXPECT_TRUE(std::isnan(saturating_cast<float>(kNaN)));
    EXPECT_EQ(static_cast<float>(saturating_cast<bfloat16>(2.0f)), 2.0f);
}

}  // namespace
}  // namespace tt::tt_metal
