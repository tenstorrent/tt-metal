// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "llk_device_fixture.hpp"

namespace tt::tt_metal {

namespace {

// Compile argument 3 of test_kernels/compute/block_max8.cpp.
enum class BlockMax8Variant : uint32_t { Sfpu = 0, Fpu = 1, FpuOutOfPlace = 2 };

/**
 * @brief Validate the public block-max API, row packing, and neighboring DST slots.
 *
 * Keep the golden and device cases in one host-owned table. Compile arguments
 * describe the tile/packing geometry and the SFPU or FPU variant; runtime arguments
 * contain a DST index and valid-score count per acquisition. Dispatch twice to
 * exercise program reuse. The out-of-place variant pools all scores of slot dst
 * into slot dst + 1, and slot dst must not change. With full_sync, the kernel is
 * compiled for SyncFull DST; it still uses the first eight slots.
 */
void run_block_max8(distributed::MeshDevice& mesh, BlockMax8Variant variant, bool full_sync = false) {
    const bool out_of_place = variant == BlockMax8Variant::FpuOutOfPlace;
    constexpr uint32_t slots = 8;
    constexpr uint32_t block_size = 8;
    constexpr uint32_t result_rows = 8;
    constexpr std::array<uint32_t, 13> valid_counts{0, 1, 7, 8, 9, 15, 16, 17, 511, 512, 513, 1023, 1024};
    // The out-of-place variant writes slot dst + 1, so its source slot stops at 6.
    const std::array<uint32_t, 3> dst_indices =
        out_of_place ? std::array<uint32_t, 3>{0, 3, 6} : std::array<uint32_t, 3>{0, 3, 7};
    constexpr uint32_t batches = valid_counts.size();
    constexpr uint32_t dst_index_count = dst_indices.size();
    constexpr uint32_t bf16_per_word = sizeof(uint32_t) / sizeof(bfloat16);
    constexpr uint32_t tile_size = tt::constants::TILE_HW;
    constexpr uint32_t tile_width = tt::constants::TILE_WIDTH;
    constexpr uint32_t face_width = tt::constants::FACE_WIDTH;
    constexpr uint32_t face_size = face_width * face_width;
    constexpr uint32_t tiles = batches * slots;
    std::vector<bfloat16> input(tiles * tile_size);
    auto expected = input;
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint32_t batch = tile / slots;
        const uint32_t dst = dst_indices[batch % dst_index_count];
        const uint32_t valid = out_of_place ? tile_size : valid_counts[batch];
        float maximum = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < tile_size; ++i) {
            const uint32_t row = i / tile_width;
            const uint32_t col = i % tile_width;
            const uint32_t physical = ((row / face_width) * 2 + col / face_width) * face_width * face_width +
                                      row % face_width * face_width + col % face_width;
            const float value = tile % slots == dst && i >= valid
                                    ? 2048.0f
                                    : static_cast<float>(static_cast<int>((i * 17 + tile * 11) % 127) - 127) / 8.0f;
            input[tile * tile_size + physical] = bfloat16(value);
            if (out_of_place || tile % slots != dst) {
                expected[tile * tile_size + physical] = bfloat16(value);
            } else {
                if (i < valid) {
                    maximum = std::max(maximum, value);
                }
                if (i % block_size == block_size - 1) {
                    expected[tile * tile_size + i / block_size] = bfloat16(maximum);
                    maximum = -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
    // Out of place, block h of physical face row i in face g lands at element 256g + 64h + i of slot dst + 1.
    constexpr uint32_t blocks_per_face_row = face_width / block_size;
    constexpr uint32_t out_of_place_row_stride = 4 * face_width;
    if (out_of_place) {
        for (uint32_t batch = 0; batch < batches; ++batch) {
            const uint32_t source = (batch * slots + dst_indices[batch % dst_index_count]) * tile_size;
            const uint32_t pooled = source + tile_size;
            for (uint32_t g = 0; g < tt::constants::TILE_HW / face_size; ++g) {
                for (uint32_t h = 0; h < blocks_per_face_row; ++h) {
                    for (uint32_t i = 0; i < face_width; ++i) {
                        float maximum = -std::numeric_limits<float>::infinity();
                        for (uint32_t k = 0; k < block_size; ++k) {
                            maximum = std::max(
                                maximum,
                                static_cast<float>(
                                    input[source + g * face_size + i * face_width + h * block_size + k]));
                        }
                        expected[pooled + g * face_size + h * out_of_place_row_stride + i] = bfloat16(maximum);
                    }
                }
            }
        }
    }
    const auto packed = pack_bfloat16_vec_into_uint32_vec(input);
    const auto golden = pack_bfloat16_vec_into_uint32_vec(expected);
    auto& cq = mesh.mesh_command_queue(0);
    const CoreCoord core{0, 0};
    Program program = CreateProgram(mesh);
    const uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t buffer_bytes = tiles * tile_bytes;
    auto src_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = buffer_bytes},
        {.page_size = buffer_bytes, .buffer_type = BufferType::DRAM},
        &mesh);
    auto dst_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = buffer_bytes},
        {.page_size = buffer_bytes, .buffer_type = BufferType::DRAM},
        &mesh);
    for (const auto index : {tt::CBIndex::c_0, tt::CBIndex::c_16}) {
        CreateCircularBuffer(
            program,
            core,
            CircularBufferConfig(slots * tile_bytes, {{index, tt::DataFormat::Float16_b}})
                .set_page_size(index, tile_bytes));
    }
    const auto reader = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    const auto writer = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    const auto compute = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/block_max8.cpp",
        core,
        ComputeConfig{
            .fp32_dest_acc_en = false,
            .dst_full_sync_en = full_sync,
            .compile_args = {tiles, slots, result_rows, static_cast<uint32_t>(variant)}});
    std::vector<uint32_t> cases;
    for (uint32_t batch = 0; batch < batches; ++batch) {
        cases.push_back(dst_indices[batch % dst_index_count]);
        cases.push_back(out_of_place ? tile_size : valid_counts[batch]);
    }
    SetRuntimeArgs(program, compute, core, cases);
    SetRuntimeArgs(program, reader, core, {static_cast<uint32_t>(src_buffer->address()), 0, tiles});
    SetRuntimeArgs(program, writer, core, {static_cast<uint32_t>(dst_buffer->address()), 0, tiles});
    distributed::MeshWorkload workload;
    const distributed::MeshCoordinate zero(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero, zero), std::move(program));
    for (uint32_t repeat = 0; repeat < 2; ++repeat) {
        distributed::EnqueueWriteMeshBuffer(cq, src_buffer, packed, true);
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        std::vector<uint32_t> actual;
        distributed::EnqueueReadMeshBuffer(cq, actual, dst_buffer, true);
        ASSERT_EQ(actual.size(), golden.size());
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const auto dst = dst_indices[(tile / slots) % dst_index_count];
            for (uint32_t word = 0; word < tile_size / bf16_per_word; ++word) {
                const uint32_t element = word * bf16_per_word;
                bool checked = true;
                if (out_of_place && tile % slots == dst + 1) {
                    // Only the eight pooled rows hold maxima; the other rows are scratch.
                    checked = element % out_of_place_row_stride < face_width &&
                              element % face_size / out_of_place_row_stride < blocks_per_face_row;
                } else if (!out_of_place && tile % slots == dst) {
                    checked = element < tile_size / block_size;
                }
                if (!checked) {
                    continue;
                }
                const auto offset = tile * tile_size / bf16_per_word + word;
                EXPECT_EQ(actual[offset], golden[offset])
                    << "repeat=" << repeat << " tile=" << tile << " word=" << word;
            }
        }
    }
}

}  // namespace

TEST_F(LLKMeshDeviceSingleCardFixture, BlockMax8CompactRowsAndNeighborPreservation) {
    if (devices_.at(0)->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "block_max8 is not available on Quasar";
    }
    run_block_max8(*devices_.at(0), BlockMax8Variant::Sfpu);
}

TEST_F(LLKMeshDeviceSingleCardFixture, BlockMax8FpuCompactRowsAndNeighborPreservation) {
    if (devices_.at(0)->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "block_max8 is not available on Quasar";
    }
    run_block_max8(*devices_.at(0), BlockMax8Variant::Fpu);
}

TEST_F(LLKMeshDeviceSingleCardFixture, BlockMax8FpuOutOfPlaceKeepsSource) {
    if (devices_.at(0)->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "block_max8 is not available on Quasar";
    }
    run_block_max8(*devices_.at(0), BlockMax8Variant::FpuOutOfPlace);
}

TEST_F(LLKMeshDeviceSingleCardFixture, BlockMax8FullSync) {
    if (devices_.at(0)->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "block_max8 is not available on Quasar";
    }
    run_block_max8(*devices_.at(0), BlockMax8Variant::Sfpu, true /*full_sync*/);
}

TEST_F(LLKMeshDeviceSingleCardFixture, BlockMax8FpuFullSync) {
    if (devices_.at(0)->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "block_max8 is not available on Quasar";
    }
    run_block_max8(*devices_.at(0), BlockMax8Variant::Fpu, true /*full_sync*/);
}

TEST_F(LLKMeshDeviceSingleCardFixture, BlockMax8FpuOutOfPlaceFullSync) {
    if (devices_.at(0)->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "block_max8 is not available on Quasar";
    }
    run_block_max8(*devices_.at(0), BlockMax8Variant::FpuOutOfPlace, true /*full_sync*/);
}

}  // namespace tt::tt_metal
