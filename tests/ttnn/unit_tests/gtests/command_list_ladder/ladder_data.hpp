// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-only data helpers of the command-list ladder: the bytes written to and read from device tensors.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace command_list_ladder {

// The packed contents of a device tensor, exactly as the device stores them.
using Bytes = std::vector<std::byte>;

// What an output slot holds before a replay. An expected output of the abs rungs has its sign bits clear, so no
// bfloat16 made of this byte matches one. Other rungs (add, bfloat8_b, row-major outputs) have no such guarantee, so
// both replay_case() helpers and replay_T2() assert that the expected output is not the sentinel. replay_M1 (abs)
// rests on the sign bits, and replay_M4_unlisted compares its output with the sentinel directly.
inline constexpr std::byte kSentinel{0xA5};

// num_bytes of bfloat16 values in [-8, 8), about half of them negative. A different seed gives different data.
inline Bytes random_bfloat16_bytes(size_t num_bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    Bytes bytes(num_bytes);
    for (size_t i = 0; i + sizeof(uint16_t) <= num_bytes; i += sizeof(uint16_t)) {
        const float value = dist(rng);
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        // A bfloat16 is the top half of the float32.
        const uint16_t word = static_cast<uint16_t>(bits >> 16);
        std::memcpy(&bytes[i], &word, sizeof(word));
    }
    return bytes;
}

// Bit-exact comparison. Use as EXPECT_TRUE(bit_exact(expected, actual)) << "which replay".
inline ::testing::AssertionResult bit_exact(const Bytes& expected, const Bytes& actual) {
    if (expected.size() != actual.size()) {
        return ::testing::AssertionFailure() << "got " << actual.size() << " bytes, expected " << expected.size();
    }
    size_t num_different = 0;
    size_t first = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual[i]) {
            if (num_different == 0) {
                first = i;
            }
            ++num_different;
        }
    }
    if (num_different == 0) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << num_different << " of " << expected.size()
                                         << " bytes differ, the first at offset " << first << ": expected "
                                         << std::to_integer<int>(expected[first]) << ", got "
                                         << std::to_integer<int>(actual[first]) << " (decimal)";
}

}  // namespace command_list_ladder
