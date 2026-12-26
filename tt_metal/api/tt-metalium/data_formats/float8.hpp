// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

/**
 * FP8 E4M3FN with one sign bit, four exponent bits (bias 7), and three mantissa bits.
 * NaNs use 0x7F or 0xFF, and encoding an FP32 NaN produces 0x7F.
 * Conversion from float rounds to nearest, ties to even. Overflow and infinities saturate to +/-448.
 * The smallest normal is 2^-6. Both smaller magnitudes and FP8 subnormals flush to signed zero,
 * unlike OCP E4M3, which supports subnormals. Conversions to and from float are implicit.
 */
class float8_e4m3 {
private:
    uint8_t uint8_data{};

public:
    constexpr float8_e4m3() = default;

    float8_e4m3(float v) noexcept : uint8_data(from_float(v)) {}

    operator float() const;

    // Return the stored byte without conversion.
    uint8_t to_bits() const { return uint8_data; }

    // Construct from the stored byte without conversion.
    static float8_e4m3 from_bits(uint8_t bits) {
        float8_e4m3 f;
        f.uint8_data = bits;
        return f;
    }

private:
    static uint8_t from_float(float v);
};

static_assert(sizeof(float8_e4m3) == 1);
static_assert(std::is_trivially_copyable_v<float8_e4m3>);

// Pack four bytes, with a in the least significant byte.
uint32_t pack_four_float8_e4m3_into_uint32(float8_e4m3 a, float8_e4m3 b, float8_e4m3 c, float8_e4m3 d);

// Unpack each word from least to most significant byte.
std::vector<float8_e4m3> unpack_uint32_vec_into_float8_e4m3_vec(const std::vector<uint32_t>& data);

// Generates num_bytes fp8_e4m3 values from a uniform distribution U(0, rand_max_float) + offset, packed 4 per uint32.
std::vector<uint32_t> create_random_vector_of_float8_e4m3(
    size_t num_bytes, int rand_max_float, int seed, float offset = 0.0f);
