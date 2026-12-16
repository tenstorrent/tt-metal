// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "command_queue_fixture.hpp"
#include "single_node_dfb_program.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/test_utils/packing.hpp"

namespace tt::tt_metal {

using namespace tt::test_utils;

namespace unit_tests::compute::stochastic_rounding {

struct StochasticRoundingConfig {
    size_t num_tiles = 0;
    uint32_t seed = 0;
    float base_value = 0.0f;
    float fraction = 0.5f;  // Position between base and next BF16 value (0.0 = base, 1.0 = next)
};

struct StochasticRoundingResult {
    size_t count_rounded_up = 0;
    size_t count_rounded_down = 0;
    size_t total = 0;
};

/// @brief Get the next representable BF16 value away from zero (1 ULP)
float bf16_next(float value) {
    bfloat16 bf = bfloat16(value);
    uint16_t bits = std::bit_cast<uint16_t>(bf);
    bits += 1;
    bfloat16 result = std::bit_cast<bfloat16>(bits);
    return static_cast<float>(result);
}

/// @brief The two BF16 values a test input can round to, and the Float32 input between them.
struct RoundingBounds {
    float base_bf16 = 0.0f;
    float upper_bf16 = 0.0f;
    float test_value = 0.0f;
};

RoundingBounds rounding_bounds(const StochasticRoundingConfig& test_config) {
    const float base_bf16_float = static_cast<float>(bfloat16(test_config.base_value));
    const float upper_bf16 = bf16_next(base_bf16_float);
    // Test value: at 'fraction' position between base and upper BF16
    // This is a float32 value that cannot be exactly represented in BF16
    const float test_value = base_bf16_float + ((upper_bf16 - base_bf16_float) * test_config.fraction);
    return {.base_bf16 = base_bf16_float, .upper_bf16 = upper_bf16, .test_value = test_value};
}

/// @brief Count how many BFloat16 results rounded the input up and how many rounded it down.
StochasticRoundingResult count_rounding(
    const std::vector<uint32_t>& dest_buffer_data,
    const StochasticRoundingConfig& test_config,
    const RoundingBounds& bounds) {
    auto output = unpack_vector<bfloat16, uint32_t>(dest_buffer_data);

    size_t count_rounded_up = 0;
    size_t count_rounded_down = 0;

    for (const auto& val : output) {
        float val_float = static_cast<float>(val);
        if (val_float == bounds.base_bf16) {
            count_rounded_down++;
        } else if (val_float == bounds.upper_bf16) {
            count_rounded_up++;
        } else {
            log_error(
                tt::LogTest,
                "Unexpected output value: {} (expected {} or {})",
                val_float,
                bounds.base_bf16,
                bounds.upper_bf16);
        }
    }

    const size_t num_elements = test_config.num_tiles * tt::constants::TILE_HW;
    log_info(
        tt::LogTest,
        "Stochastic rounding: input={}, base={}, upper={}, fraction={}, seed={}, up={}, down={}, total={}",
        bounds.test_value,
        bounds.base_bf16,
        bounds.upper_bf16,
        test_config.fraction,
        test_config.seed,
        count_rounded_up,
        count_rounded_down,
        num_elements);

    return StochasticRoundingResult{
        .count_rounded_up = count_rounded_up,
        .count_rounded_down = count_rounded_down,
        .total = num_elements,
    };
}

/// @brief Float32 input -> SFPU stochastic round -> BFloat16 output, on node {0,0}.
StochasticRoundingResult run_stochastic_rounding(
    distributed::MeshDevice& mesh_device, const StochasticRoundingConfig& test_config) {
    const RoundingBounds bounds = rounding_bounds(test_config);
    const auto num_tiles = static_cast<uint32_t>(test_config.num_tiles);
    const std::vector<uint32_t> packed_input(
        num_tiles * tt::constants::TILE_HW, std::bit_cast<uint32_t>(bounds.test_value));

    namespace sn = unit_tests::llk::single_node_dfb;
    const std::vector<uint32_t> dest_buffer_data = sn::run(
        mesh_device,
        {.name = "stochastic_rounding",
         .inputs =
             {{.data = packed_input,
               .format = tt::DataFormat::Float32,
               .num_tiles = num_tiles,
               .accessor = "in",
               .num_entries = 2}},
         .output = {.format = tt::DataFormat::Float16_b, .num_tiles = num_tiles, .accessor = "out", .num_entries = 2},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/stochastic_rounding_sfpu_2_0.cpp",
         .compile_time_args = {{"num_tiles", num_tiles}, {"seed", test_config.seed}},
         // Unpack the Float32 input to a 32-bit Dest, so the SFPU rounds the full-precision value.
         .hw_config = ComputeHardwareConfig{
             .enable_32_bit_dest = true, .unpack_modes = {{sn::input_dfb_name(0), UnpackMode::UnpackToDest}}}});

    return count_rounding(dest_buffer_data, test_config, bounds);
}

}  // namespace unit_tests::compute::stochastic_rounding

using namespace unit_tests::compute::stochastic_rounding;

class StochasticRoundingSingleCardFixture : public UnitMeshCQFixture,
                                            public testing::WithParamInterface<StochasticRoundingConfig> {};

TEST_P(StochasticRoundingSingleCardFixture, TensixStochasticRoundingCorrectness) {
    StochasticRoundingConfig test_config = GetParam();

    log_info(
        tt::LogTest,
        "Testing stochastic rounding: num_tiles={}, seed={}, base_value={}",
        test_config.num_tiles,
        test_config.seed,
        test_config.base_value);

    auto result = run_stochastic_rounding(*devices_.at(0), test_config);
    EXPECT_EQ(result.count_rounded_down + result.count_rounded_up, result.total);
}

INSTANTIATE_TEST_SUITE_P(
    StochasticRoundingCompute,
    StochasticRoundingSingleCardFixture,
    ::testing::Values(
        // Test with different seeds and base values
        // 128 tiles * 32 * 32 = 131072 elements
        StochasticRoundingConfig{
            .num_tiles = 128U, .seed = 111U, .base_value = 0.0f},  // Note: subnormals get flushed to zero
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 222U, .base_value = 1.0f},
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 444U, .base_value = 0.5f},
        StochasticRoundingConfig{
            .num_tiles = 128U, .seed = 55555U, .base_value = 256.0f},  // Next representable value in BF16 is 258.0
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 555U, .base_value = -0.5f}));

class StochasticRoundingDistributionFixture : public UnitMeshCQFixture,
                                              public testing::WithParamInterface<StochasticRoundingConfig> {};

TEST_P(StochasticRoundingDistributionFixture, TensixStochasticRoundingDistribution) {
    StochasticRoundingConfig test_config = GetParam();
    constexpr float tolerance = 0.05f;

    log_info(
        tt::LogTest,
        "Testing stochastic rounding distribution: num_tiles={}, seed={}, base_value={}, fraction={}",
        test_config.num_tiles,
        test_config.seed,
        test_config.base_value,
        test_config.fraction);

    auto result = run_stochastic_rounding(*devices_.at(0), test_config);

    float actual_ratio = static_cast<float>(result.count_rounded_up) / static_cast<float>(result.total);
    float expected_ratio = test_config.fraction;
    float deviation = std::abs(actual_ratio - expected_ratio);

    log_info(
        tt::LogTest,
        "Distribution check: expected_ratio={}, actual_ratio={}, deviation={}, tolerance={}",
        expected_ratio,
        actual_ratio,
        deviation,
        tolerance);

    EXPECT_LE(deviation, tolerance) << "Stochastic rounding distribution mismatch: expected " << expected_ratio
                                    << " (+/- " << tolerance << "), got " << actual_ratio;
}

INSTANTIATE_TEST_SUITE_P(
    StochasticRoundingDistribution,
    StochasticRoundingDistributionFixture,
    ::testing::Values(
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 12345U, .base_value = 1.0f, .fraction = 0.5f},
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 23456U, .base_value = 1.0f, .fraction = 0.25f},
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 34567U, .base_value = 1.0f, .fraction = 0.75f},
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 45678U, .base_value = 1.0f, .fraction = 0.1f},
        StochasticRoundingConfig{.num_tiles = 128U, .seed = 56789U, .base_value = 1.0f, .fraction = 0.9f}));

}  // namespace tt::tt_metal
