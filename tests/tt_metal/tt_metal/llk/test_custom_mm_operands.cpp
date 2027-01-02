// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "llk_device_fixture.hpp"

namespace tt::tt_metal {
namespace {

void run_custom_mm_operands(
    distributed::MeshDevice& mesh,
    std::uint32_t rows,
    bool mixed,
    std::uint32_t mode,
    bool full_sync,
    bool f32_weights = false) {
    constexpr std::uint32_t blocks = 3;
    const std::uint32_t input_block_tiles = mode == 1 ? 3 : 5;
    const std::uint32_t input_tiles = blocks * input_block_tiles;
    // Plain matmul also produces [2I; I] into a second Dense tile and packs both.
    const std::uint32_t output_block_tiles = mode == 0 ? 2 : 1;
    const std::uint32_t output_tiles = blocks * output_block_tiles;
    const Tile tiny({rows, 32});
    const Tile full;
    const auto activation_format = tt::DataFormat::Float16_b;
    // f32_weights: Float32 weights at a 32-bit Dest (plain mode only).
    auto weight_format = mode == 1 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    if (f32_weights) {
        weight_format = tt::DataFormat::Float32;
    }
    const auto a_bytes = tiny.get_tile_size(activation_format);
    const auto b_bytes = full.get_tile_size(weight_format);
    const CoreCoord core{0, 0};
    Program program = CreateProgram(mesh);
    auto buffer = [&](std::uint32_t bytes) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            {.page_size = bytes, .buffer_type = BufferType::DRAM},
            &mesh);
    };
    auto a_buffer = buffer(input_tiles * a_bytes);
    auto b_buffer = buffer(input_tiles * b_bytes);
    auto result_buffer = buffer(output_tiles * a_bytes);
    auto make_cb = [&](tt::CBIndex index, tt::DataFormat format, const Tile& tile, std::uint32_t depth) {
        const auto bytes = tile.get_tile_size(format);
        CreateCircularBuffer(
            program,
            core,
            CircularBufferConfig(depth * bytes, {{index, format}})
                .set_page_size(index, bytes)
                .set_tile_dims(index, tile));
    };
    // Two blocks of capacity force successive executions to use different L1
    // bases, then wrap the CB. Static input metadata stays unchanged.
    make_cb(tt::CBIndex::c_0, activation_format, tiny, 2 * input_block_tiles);
    make_cb(tt::CBIndex::c_1, weight_format, full, 2 * input_block_tiles);
    make_cb(tt::CBIndex::c_16, activation_format, tiny, 2 * output_block_tiles);
    auto reader = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/custom_mm_operands.cpp",
        core,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = f32_weights,
            .dst_full_sync_en = full_sync,
            .math_approx_mode = false,
            .compile_args = {
                blocks, rows, static_cast<std::uint32_t>(mixed), mode, static_cast<std::uint32_t>(f32_weights)}});

    std::vector<bfloat16> activations(input_tiles * rows * 32);
    std::vector<bfloat16> weights(input_tiles * 1024, bfloat16(0.0f));
    std::vector<bfloat16> golden(output_tiles * rows * 32);
    for (std::uint32_t block = 0; block < blocks; ++block) {
        for (std::uint32_t tile = 0; tile < input_block_tiles; ++tile) {
            for (std::uint32_t row = 0; row < rows; ++row) {
                for (std::uint32_t col = 0; col < 32; ++col) {
                    const auto index =
                        (block * input_block_tiles + tile) * rows * 32 + (col / 16) * rows * 16 + row * 16 + col % 16;
                    const float value =
                        tile == 1 || tile == 2 ? static_cast<float>(block + row + col % 7 + tile) / 8.0f : 64.0f;
                    activations[index] = bfloat16(value);
                }
            }
            for (std::uint32_t d = 0; d < 32; ++d) {
                const auto index = (block * input_block_tiles + tile) * 1024 + (d / 16) * 3 * 256 + (d % 16) * 17;
                // The two-column producer uses [I, 2I; 2I, I]. The reuse
                // consumer reads weight tiles 2 and 4, exercising a K stride of 2.
                float weight = 2.0f;
                if (tile == 0) {
                    weight = 32.0f;
                } else if (tile == 1 || tile == 4) {
                    weight = 1.0f;
                }
                weights[index] = bfloat16(weight);
            }
        }
        for (std::uint32_t i = 0; i < rows * 32; ++i) {
            const auto a0 = static_cast<float>(activations[(block * input_block_tiles + 1) * rows * 32 + i]);
            const auto a1 = static_cast<float>(activations[(block * input_block_tiles + 2) * rows * 32 + i]);
            // Reuse consumes both populated DEST tiles:
            // 2 * (a0 + 2*a1) + (2*a0 + a1) = 4*a0 + 5*a1.
            golden[block * output_block_tiles * rows * 32 + i] =
                bfloat16(mode == 2 ? 4.0f * a0 + 5.0f * a1 : a0 + 2.0f * a1);
            if (mode == 0) {
                golden[(block * output_block_tiles + 1) * rows * 32 + i] = bfloat16(2.0f * a0 + a1);
            }
        }
    }
    auto& cq = mesh.mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, a_buffer, pack_bfloat16_vec_into_uint32_vec(activations), true);
    auto packed_weights =
        mode == 1 ? pack_as_bfp8_tiles<bfloat16>(weights, false, false) : pack_bfloat16_vec_into_uint32_vec(weights);
    if (f32_weights) {
        packed_weights.resize(weights.size());
        std::transform(weights.begin(), weights.end(), packed_weights.begin(), [](bfloat16 w) {
            return std::bit_cast<std::uint32_t>(static_cast<float>(w));
        });
    }
    distributed::EnqueueWriteMeshBuffer(cq, b_buffer, packed_weights, true);
    SetRuntimeArgs(program, reader, core, {a_buffer->address(), 0, b_buffer->address(), 0, input_tiles});
    SetRuntimeArgs(program, writer, core, {result_buffer->address(), 0, output_tiles});
    distributed::MeshWorkload workload;
    const distributed::MeshCoordinate zero(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero, zero), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
    std::vector<std::uint32_t> result;
    distributed::EnqueueReadMeshBuffer(cq, result, result_buffer, true);
    EXPECT_EQ(result, pack_bfloat16_vec_into_uint32_vec(golden));
}

// compressed_custom_mm_block over 256 k-tiles through one of its wrappers: 0 both operands typed, 1 CB activations
// with a typed weight, 2 the legacy CB call. Above 255 k-tiles the unpack issues several SrcB face walks and
// places each after the first with the activation stride the wrapper derives.
void run_compressed_custom_mm_long_k(distributed::MeshDevice& mesh, std::uint32_t rows, std::uint32_t wrapper) {
    constexpr std::uint32_t blocks = 3;
    // Eight k-tiles reach each output element and each adds its own bit, so the sum is exact in bfloat16.
    constexpr std::uint32_t kt_dim = 256;
    constexpr std::uint32_t input_block_tiles = kt_dim + 1;  // Input tile zero is poisoned.
    constexpr std::uint32_t input_tiles = blocks * input_block_tiles;
    const Tile tiny({rows, 32});
    const Tile full;
    const auto activation_format = tt::DataFormat::Float16_b;
    const auto weight_format = tt::DataFormat::Bfp8_b;
    const auto a_bytes = tiny.get_tile_size(activation_format);
    const auto b_bytes = full.get_tile_size(weight_format);
    const CoreCoord core{0, 0};
    Program program = CreateProgram(mesh);
    auto buffer = [&](std::uint32_t bytes) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            {.page_size = bytes, .buffer_type = BufferType::DRAM},
            &mesh);
    };
    auto a_buffer = buffer(input_tiles * a_bytes);
    auto b_buffer = buffer(input_tiles * b_bytes);
    auto result_buffer = buffer(blocks * a_bytes);
    auto make_cb = [&](tt::CBIndex index, tt::DataFormat format, const Tile& tile, std::uint32_t depth) {
        const auto bytes = tile.get_tile_size(format);
        CreateCircularBuffer(
            program,
            core,
            CircularBufferConfig(depth * bytes, {{index, format}})
                .set_page_size(index, bytes)
                .set_tile_dims(index, tile));
    };
    // Two blocks of capacity, so successive blocks start at different L1 bases and the CB wraps.
    make_cb(tt::CBIndex::c_0, activation_format, tiny, 2 * input_block_tiles);
    make_cb(tt::CBIndex::c_1, weight_format, full, 2 * input_block_tiles);
    make_cb(tt::CBIndex::c_16, activation_format, tiny, 2);
    auto reader = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/compressed_custom_mm_long_k.cpp",
        core,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
            .compile_args = {blocks, rows, wrapper, kt_dim}});

    std::vector<bfloat16> activations(input_tiles * rows * 32, bfloat16(0.0f));
    std::vector<bfloat16> weights(input_tiles * 1024, bfloat16(0.0f));
    std::vector<bfloat16> golden(blocks * rows * 32);
    auto element = [rows](std::uint32_t tile, std::uint32_t row, std::uint32_t col) {
        return tile * rows * 32 + (col / 16) * rows * 16 + row * 16 + col % 16;
    };
    auto set_weight = [&](std::uint32_t tile, float scale) {
        for (std::uint32_t d = 0; d < 32; ++d) {
            weights[tile * 1024 + (d / 16) * 3 * 256 + (d % 16) * 17] = bfloat16(scale);
        }
    };
    for (std::uint32_t block = 0; block < blocks; ++block) {
        const auto first_tile = block * input_block_tiles;
        std::vector<float> sum(rows * 32, 0.0f);
        for (std::uint32_t col = 0; col < rows * 32; ++col) {
            activations[first_tile * rows * 32 + col] = bfloat16(64.0f);
        }
        set_weight(first_tile, 32.0f);
        for (std::uint32_t k = 0; k < kt_dim; ++k) {
            // The weight is scale * I. The scale alternates over k, in opposite phase in the second walk, so a
            // weight tile read from the wrong place moves the k-tile's bit onto its neighbour's.
            const float scale = ((k ^ (k >> 7)) & 1) != 0 ? 2.0f : 1.0f;
            set_weight(first_tile + 1 + k, scale);
            // One k-tile in five is all zero, so the golden differs from element to element.
            if (k % 5 == block) {
                continue;
            }
            // Each row holds the k-tile's bit in one column, which steps with k: bit k / 32 of that output element.
            const float bit = static_cast<float>(1u << (k / 32 + block)) / 8.0f;
            for (std::uint32_t row = 0; row < rows; ++row) {
                const auto col = (k + row) % 32;
                activations[element(first_tile + 1 + k, row, col)] = bfloat16(bit / scale);
                sum[element(0, row, col)] += bit;
            }
        }
        for (std::uint32_t i = 0; i < rows * 32; ++i) {
            golden[block * rows * 32 + i] = bfloat16(sum[i]);
        }
    }
    auto& cq = mesh.mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, a_buffer, pack_bfloat16_vec_into_uint32_vec(activations), true);
    distributed::EnqueueWriteMeshBuffer(cq, b_buffer, pack_as_bfp8_tiles<bfloat16>(weights, false, false), true);
    SetRuntimeArgs(program, reader, core, {a_buffer->address(), 0, b_buffer->address(), 0, input_tiles});
    SetRuntimeArgs(program, writer, core, {result_buffer->address(), 0, blocks});
    distributed::MeshWorkload workload;
    const distributed::MeshCoordinate zero(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero, zero), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);
    std::vector<std::uint32_t> result;
    distributed::EnqueueReadMeshBuffer(cq, result, result_buffer, true);
    EXPECT_EQ(result, pack_bfloat16_vec_into_uint32_vec(golden));
}

}  // namespace

TEST_F(LLKBlackholeSingleCardFixture, CustomMatmulOperandOverloads) {
    for (const auto rows : {1u, 2u, 4u, 8u}) {
        for (const bool mixed : {false, true}) {
            for (const auto mode : {0u, 1u, 2u}) {
                for (const bool full_sync : {false, true}) {
                    SCOPED_TRACE(
                        ::testing::Message()
                        << "rows=" << rows << ", mixed=" << mixed << ", mode=" << mode << ", full_sync=" << full_sync);
                    run_custom_mm_operands(*devices_.at(0), rows, mixed, mode, full_sync);
                }
            }
            SCOPED_TRACE(::testing::Message() << "rows=" << rows << ", mixed=" << mixed << ", Float32 weights");
            run_custom_mm_operands(*devices_.at(0), rows, mixed, 0, false, true);
        }
    }
}

TEST_F(LLKBlackholeSingleCardFixture, CompressedCustomMatmulLongKWrappers) {
    for (const auto rows : {1u, 2u, 4u, 8u}) {
        for (const auto wrapper : {0u, 1u, 2u}) {
            SCOPED_TRACE(::testing::Message() << "rows=" << rows << ", wrapper=" << wrapper);
            run_compressed_custom_mm_long_k(*devices_.at(0), rows, wrapper);
        }
    }
}

}  // namespace tt::tt_metal
