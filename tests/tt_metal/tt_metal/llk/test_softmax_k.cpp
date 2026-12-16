// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <tt-metalium/data_formats/bfloat16.hpp>

#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"

namespace tt::tt_metal::unit_tests::compute::softmax_k {
namespace {

constexpr std::uint32_t tile_dim = 32;
constexpr std::uint32_t face_dim = 16;
constexpr std::uint32_t tile_elements = tile_dim * tile_dim;

std::uint32_t tile_index(std::uint32_t r, std::uint32_t c) {
    const std::uint32_t face = (r / face_dim) * 2 + (c / face_dim);
    return face * (face_dim * face_dim) + (r % face_dim) * face_dim + (c % face_dim);
}

std::vector<float> run_softmax_k(
    distributed::MeshDevice& mesh,
    std::uint32_t num_rows,
    std::uint32_t k,
    bool fp32_dest,
    const std::vector<float>& input_row_major) {
    const auto data_fmt = fp32_dest ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;

    std::vector<float> tilized(tile_elements);
    for (std::uint32_t r = 0; r < tile_dim; ++r) {
        for (std::uint32_t c = 0; c < tile_dim; ++c) {
            tilized[tile_index(r, c)] = input_row_major[r * tile_dim + c];
        }
    }
    std::vector<std::uint32_t> encoded;
    if (fp32_dest) {
        encoded.resize(tile_elements);
        for (std::size_t i = 0; i < tile_elements; ++i) {
            encoded[i] = std::bit_cast<std::uint32_t>(tilized[i]);
        }
    } else {
        std::vector<bfloat16> bf16(tile_elements);
        for (std::size_t i = 0; i < tile_elements; ++i) {
            bf16[i] = bfloat16(tilized[i]);
        }
        encoded = pack_bfloat16_vec_into_uint32_vec(bf16);
    }

    namespace sn = unit_tests::llk::single_node_dfb;
    ComputeHardwareConfig hw_config{.enable_32_bit_dest = fp32_dest};
    if (fp32_dest) {
        hw_config.unpack_modes = {{sn::input_dfb_name(0), UnpackMode::UnpackToDest}};
    }
    const std::vector<std::uint32_t> packed = sn::run(
        mesh,
        {.name = "softmax_k",
         .inputs = {{.data = encoded, .format = data_fmt, .num_tiles = 1, .accessor = "in", .num_entries = 1}},
         .output = {.format = data_fmt, .num_tiles = 1, .accessor = "out", .num_entries = 1},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/softmax_k.cpp",
         .compile_time_args = {{"num_rows", num_rows}, {"k", k}},
         .hw_config = hw_config});

    std::vector<float> out_tilized;
    out_tilized.reserve(tile_elements);
    for (const auto word : packed) {
        if (fp32_dest) {
            out_tilized.push_back(std::bit_cast<float>(word));
        } else {
            out_tilized.push_back(static_cast<float>(std::bit_cast<bfloat16>(static_cast<std::uint16_t>(word))));
            out_tilized.push_back(static_cast<float>(std::bit_cast<bfloat16>(static_cast<std::uint16_t>(word >> 16))));
        }
    }
    std::vector<float> row_major(tile_elements);
    for (std::uint32_t r = 0; r < tile_dim; ++r) {
        for (std::uint32_t c = 0; c < tile_dim; ++c) {
            row_major[r * tile_dim + c] = out_tilized[tile_index(r, c)];
        }
    }
    return row_major;
}

}  // namespace

TEST_F(LLKBlackholeSingleCardFixture, SoftmaxKTileComputeApi) {
    auto& mesh = *devices_.at(0);
    for (const bool fp32_dest : {false, true}) {
        for (const std::uint32_t num_rows : {1u, 4u, 8u}) {
            for (const std::uint32_t k : {1u, 7u, 16u}) {
                SCOPED_TRACE(
                    ::testing::Message() << "fp32_dest=" << fp32_dest << ", num_rows=" << num_rows << ", k=" << k);
                std::mt19937 rng(100 + num_rows * 31 + k);
                std::normal_distribution<float> dist(0.0f, 2.0f);
                std::vector<float> input(tile_elements, 0.0f);
                for (std::uint32_t r = 0; r < num_rows; ++r) {
                    for (std::uint32_t c = 0; c < k; ++c) {
                        float val = (r == 0 && c == 0 && k >= 2) ? 0.0f : dist(rng);
                        if (!fp32_dest) {
                            val = static_cast<float>(bfloat16(val));
                        }
                        input[r * tile_dim + c] = val;
                    }
                    for (std::uint32_t c = k; c < face_dim; ++c) {
                        input[r * tile_dim + c] = 100.0f;
                    }
                }

                const auto output = run_softmax_k(mesh, num_rows, k, fp32_dest, input);
                const double tol = fp32_dest ? 1e-4 : 1e-2;
                for (std::uint32_t r = 0; r < num_rows; ++r) {
                    double max_v = -std::numeric_limits<double>::infinity();
                    for (std::uint32_t c = 0; c < k; ++c) {
                        max_v = std::max(max_v, static_cast<double>(input[r * tile_dim + c]));
                    }
                    double sum = 0.0;
                    std::vector<double> exps(k);
                    for (std::uint32_t c = 0; c < k; ++c) {
                        exps[c] = std::exp(static_cast<double>(input[r * tile_dim + c]) - max_v);
                        sum += exps[c];
                    }
                    for (std::uint32_t c = 0; c < k; ++c) {
                        EXPECT_NEAR(output[r * tile_dim + c], exps[c] / sum, tol);
                    }
                    for (std::uint32_t c = k; c < face_dim; ++c) {
                        EXPECT_EQ(output[r * tile_dim + c], 0.0f);
                    }
                }
            }
        }
    }
}

TEST_F(LLKBlackholeSingleCardFixture, SoftmaxKTileFp32MinFiniteSingleton) {
    auto& mesh = *devices_.at(0);
    std::vector<float> input(tile_elements, 0.0f);
    input[0] = -std::numeric_limits<float>::max();
    for (std::uint32_t c = 1; c < face_dim; ++c) {
        input[c] = 100.0f;
    }
    const auto output = run_softmax_k(mesh, 1u, 1u, true, input);
    EXPECT_NEAR(output[0], 1.0f, 1e-4f);
    for (std::uint32_t c = 1; c < face_dim; ++c) {
        EXPECT_EQ(output[c], 0.0f);
    }
}

}  // namespace tt::tt_metal::unit_tests::compute::softmax_k
