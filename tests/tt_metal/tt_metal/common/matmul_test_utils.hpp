// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/common_values.hpp"

namespace tt::tt_metal {

inline std::vector<bfloat16> select_columns(std::vector<bfloat16> data, int M, int K, int N) {
    if (N == K) {
        return data;
    }
    std::vector<bfloat16> result;
    if (N > K) {
        for (int i = 0; i < M * 32; i++) {
            for (int j = 0; j < K * 32; j++) {
                int offset = i * K * 32;
                result.push_back(data.at(offset + j));
            }
            for (int j = 0; j < (N - K) * 32; j++) {
                result.push_back((float)0);
            }
        }
    } else {
        for (int i = 0; i < M * 32; i++) {
            for (int j = 0; j < N * 32; j++) {
                int offset = i * K * 32;
                result.push_back(data.at(offset + j));
            }
        }
    }

    return result;
}

inline std::vector<bfloat16> get_row_slice(
    std::vector<bfloat16> data, int total_row_slices, int row_slice_index, int rows, int cols) {
    std::vector<bfloat16> result;
    int rows_per_slice = rows / total_row_slices;
    for (int i = rows_per_slice * row_slice_index * cols; i < rows_per_slice * (row_slice_index + 1) * cols; i++) {
        result.push_back(data.at(i));
    }
    return result;
}

inline std::vector<bfloat16> get_col_slice(
    std::vector<bfloat16> data, int total_col_slices, int col_slice_index, int rows, int cols) {
    std::vector<bfloat16> result;
    int cols_per_slice = cols / total_col_slices;
    for (int r = 0; r < rows; r++) {
        for (int c = cols_per_slice * col_slice_index; c < cols_per_slice * (col_slice_index + 1); c++) {
            result.push_back(data.at((r * cols) + c));
        }
    }
    return result;
}

inline void print_faces(std::vector<bfloat16> data, const std::string& name) {
    std::cout << name << ": " << std::endl;

    int tile_index = 0;
    int face_index = 0;
    for (int i = 0; i < data.size(); i++) {
        if (i % 256 == 0) {
            std::cout << "Tile " << tile_index / 4 << std::endl;
            std::cout << "Face = " << face_index << std::endl;
            face_index++;
            tile_index++;
            if (face_index == 4) {
                face_index = 0;
            }
        }
        std::cout << static_cast<float>(data.at(i)) << ", ";
        if ((i + 1) % 16 == 0) {
            std::cout << std::endl;
        }
    }
    std::cout << std::endl;
}

// Transpose 2D matrix of tiles so that its column major of tiles instead of row major.
// this is usually used for activation so that blocks data is contiguous in memory
// until we have a more generalized read kernel that can read tiles from different
// location in memory to make up a block in the activations CB
inline std::vector<std::uint32_t> transpose_tiles(
    std::vector<std::uint32_t> data, int row_tiles, int col_tiles, int in0_block_w) {
    std::vector<std::uint32_t> result;
    int tile_size = 512;
    for (int c = 0; c < col_tiles; c += in0_block_w) {
        for (int r = 0; r < row_tiles; r++) {
            for (int k = 0; k < in0_block_w; k++) {
                int offset = (tile_size * col_tiles * r) + (c * tile_size) + (k * tile_size);
                for (int i = 0; i < tile_size; i++) {
                    result.push_back(data.at(offset + i));
                }
            }
        }
    }
    return result;
}

inline bool move_tiles_to_dram(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    std::vector<uint32_t> tensor,
    int tiles_r,
    int tiles_c,
    const std::shared_ptr<distributed::MeshBuffer>& buffer) {
    bool pass = true;
    int tile_size = 512;  // 32*32 packed into uint32_t
    int start_index = 0;
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    std::vector<uint32_t> tile;
    std::vector<uint32_t> tiles;
    for (int i = 0; i < tiles_r; i++) {
        for (int j = 0; j < tiles_c; j++) {
            tile.clear();
            tile.insert(tile.end(), tensor.begin() + start_index, tensor.begin() + start_index + tile_size);

            tiles.insert(tiles.end(), tile.begin(), tile.end());
            start_index += tile_size;
        }
    }

    distributed::WriteShard(cq, buffer, tiles, distributed::MeshCoordinate(0, 0));
    return pass;
}

// Shared by every matmul integration test.
namespace matmul_test {

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and runs the DFBs with explicit
// sync (the kernels do their own reserve/push/wait/pop).
inline DataMovementHardwareConfig make_dm_config(tt::ARCH arch, DataMovementProcessor processor, NOC noc) {
    if (arch == tt::ARCH::QUASAR) {
        return DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    }
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = processor,
                .noc = noc,
            },
    };
}

}  // namespace matmul_test

// Shared pieces of the multi-core matmul tests (test_matmul_multi_core_X_dram.cpp and the two multicast files): every
// core runs matmul_large_block_zm_2_0.cpp on a per_core_M x K x per_core_N slice of one big matmul.
namespace matmul_multi_core {

inline const DFBSpecName IN0_DFB{"in0_dfb"};
inline const DFBSpecName IN1_DFB{"in1_dfb"};
inline const DFBSpecName OUT_DFB{"out_dfb"};
inline const DFBSpecName INTERM_DFB{"interm_dfb"};
inline const KernelSpecName COMPUTE{"compute"};
inline const TensorParamName IN0_TENSOR{"in0_tensor"};
inline const TensorParamName IN1_TENSOR{"in1_tensor"};
inline const TensorParamName OUT_TENSOR{"out_tensor"};

inline constexpr uint32_t SINGLE_TILE_SIZE = 2 * 1024;  // one Float16_b tile

using NamedArgs = std::vector<std::pair<std::string, uint32_t>>;

using matmul_test::make_dm_config;

// The per-core problem, in tiles.
struct PerCoreMatmul {
    int per_core_M;
    int per_core_N;
    int K;
    int in0_block_w;
    int out_subblock_h;
    int out_subblock_w;
};

// in0 / in1 (double buffered blocks), out and the partial-result buffer. On Wormhole/Blackhole out and interm share
// one L1 allocation, as the single two-index CircularBuffer of the Gen 1 tests did. On Quasar they are separate
// allocations (interm is an intra-Tensix packer -> unpacker DFB there).
inline std::vector<DataflowBufferSpec> make_dfb_specs(tt::ARCH arch, const PerCoreMatmul& mm) {
    uint32_t in0_block_tiles = mm.per_core_M * mm.in0_block_w;
    uint32_t in0_dfb_size = in0_block_tiles * 2 * SINGLE_TILE_SIZE;  // double buffer
    uint32_t in1_block_tiles = mm.per_core_N * mm.in0_block_w;
    uint32_t in1_dfb_size = in1_block_tiles * 2 * SINGLE_TILE_SIZE;  // double buffer
    uint32_t out_dfb_tiles = mm.per_core_M * mm.per_core_N;
    uint32_t out_dfb_size = out_dfb_tiles * SINGLE_TILE_SIZE;
    TT_FATAL(in0_dfb_size <= 130 * 1024, "in0 DFB size {} too large", in0_dfb_size);
    TT_FATAL(in1_dfb_size <= 130 * 1024, "in1 DFB size {} too large", in1_dfb_size);
    TT_FATAL(out_dfb_size <= 540 * 1024, "out DFB size {} too large", out_dfb_size);

    auto make = [](const DFBSpecName& name, uint32_t num_entries) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = SINGLE_TILE_SIZE,
            .num_entries = num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };
    DataflowBufferSpec out_dfb_spec = make(OUT_DFB, out_dfb_tiles);
    DataflowBufferSpec interm_dfb_spec = make(INTERM_DFB, out_dfb_tiles);
    if (arch != tt::ARCH::QUASAR) {
        out_dfb_spec.advanced_options.alias_with = {INTERM_DFB};
        interm_dfb_spec.advanced_options.alias_with = {OUT_DFB};
    }
    return {make(IN0_DFB, in0_block_tiles * 2), make(IN1_DFB, in1_block_tiles * 2), out_dfb_spec, interm_dfb_spec};
}

// The compute kernel both fills and drains the interm buffer (a self-loop): it is bound as producer and as consumer,
// under distinct accessor names.
inline KernelSpec make_compute_spec(const PerCoreMatmul& mm) {
    int num_blocks = (mm.K / mm.in0_block_w);

    int in0_num_subblocks = (mm.per_core_M / mm.out_subblock_h);
    int in0_block_num_tiles = mm.out_subblock_h * mm.in0_block_w * in0_num_subblocks;
    int in0_subblock_num_tiles = mm.out_subblock_h * mm.in0_block_w;

    int in1_num_subblocks = (mm.per_core_N / mm.out_subblock_w);
    int in1_block_num_tiles = mm.out_subblock_w * mm.in0_block_w * in1_num_subblocks;
    int in1_per_core_w = mm.out_subblock_w * in1_num_subblocks;

    int out_subblock_num_tiles = mm.out_subblock_h * mm.out_subblock_w;

    return KernelSpec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_large_block_zm_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {ConsumerOf(IN0_DFB, "in0"),
             ConsumerOf(IN1_DFB, "in1"),
             ProducerOf(OUT_DFB, "out"),
             ProducerOf(INTERM_DFB, "interm"),
             ConsumerOf(INTERM_DFB, "interm_in")},
        .compile_time_args =
            {{"in0_block_w", uint32_t(mm.in0_block_w)},
             {"in0_num_subblocks", uint32_t(in0_num_subblocks)},
             {"in0_block_num_tiles", uint32_t(in0_block_num_tiles)},
             {"in0_subblock_num_tiles", uint32_t(in0_subblock_num_tiles)},

             {"in1_num_subblocks", uint32_t(in1_num_subblocks)},
             {"in1_block_num_tiles", uint32_t(in1_block_num_tiles)},
             {"in1_per_core_w", uint32_t(in1_per_core_w)},

             {"num_blocks", uint32_t(num_blocks)},

             {"out_subblock_h", uint32_t(mm.out_subblock_h)},
             {"out_subblock_w", uint32_t(mm.out_subblock_w)},
             {"out_subblock_num_tiles", uint32_t(out_subblock_num_tiles)}},
        .hw_config = ComputeHardwareConfig{},
    };
}

inline std::vector<std::string> arg_names(const NamedArgs& args) {
    std::vector<std::string> names;
    names.reserve(args.size());
    for (const auto& [name, value] : args) {
        names.push_back(name);
    }
    return names;
}

inline void set_args_for_node(KernelRunArgs& kernel_run_args, const NodeCoord& node, const NamedArgs& args) {
    for (const auto& [name, value] : args) {
        kernel_run_args.runtime_arg_values[name][node] = value;
    }
}

// Runtime args of the tile-layout readers (reader_matmul_tile_layout*.cpp) for the core at grid index
// (core_idx_x, core_idx_y). N is the width of the whole in1 / out tensor in tiles.
inline NamedArgs tile_layout_reader_args(const PerCoreMatmul& mm, int N, int core_idx_x, int core_idx_y) {
    return {
        {"in0_tensor_start_tile_id", (uint32_t)mm.K * mm.per_core_M * core_idx_y},
        {"in0_tensor_stride_w", 1u},
        {"in0_tensor_stride_h", (uint32_t)mm.K},
        {"in0_tensor_next_block_stride", (uint32_t)mm.in0_block_w},

        {"in0_block_w", (uint32_t)mm.in0_block_w},
        {"in0_block_h", (uint32_t)mm.per_core_M},
        {"in0_block_num_tiles", (uint32_t)mm.in0_block_w * mm.per_core_M},

        {"in1_tensor_start_tile_id", (uint32_t)mm.per_core_N * core_idx_x},
        {"in1_tensor_stride_w", 1u},
        {"in1_tensor_stride_h", (uint32_t)N},
        {"in1_tensor_next_block_stride", (uint32_t)mm.in0_block_w * N},

        {"in1_block_w", (uint32_t)mm.per_core_N},
        {"in1_block_h", (uint32_t)mm.in0_block_w},
        {"in1_block_num_tiles", (uint32_t)mm.per_core_N * mm.in0_block_w},

        {"num_blocks", (uint32_t)mm.K / mm.in0_block_w},
    };
}

// Runtime args of writer_matmul_tile_layout.cpp for the core at grid index (core_idx_x, core_idx_y).
inline NamedArgs tile_layout_writer_args(const PerCoreMatmul& mm, int N, int core_idx_x, int core_idx_y) {
    return {
        {"out_tensor_start_tile_id", ((uint32_t)core_idx_x * mm.per_core_N) + (core_idx_y * mm.per_core_M * N)},
        {"out_tensor_stride_w", 1u},
        {"out_tensor_stride_h", (uint32_t)N},
        {"out_tensor_next_subblock_stride_w", (uint32_t)mm.out_subblock_w},
        {"out_tensor_next_subblock_stride_h", (uint32_t)mm.out_subblock_h * N},

        {"out_subblock_w", (uint32_t)mm.out_subblock_w},
        {"out_subblock_h", (uint32_t)mm.out_subblock_h},
        {"out_subblock_tile_count", (uint32_t)(mm.out_subblock_w * mm.out_subblock_h)},
        {"out_num_subblocks_w", (uint32_t)(mm.per_core_N / mm.out_subblock_w)},
        {"out_num_subblocks_h", (uint32_t)(mm.per_core_M / mm.out_subblock_h)},
    };
}

// A tensor of Float16_b tiles in DRAM, one tile per page, interleaved over the DRAM banks: tile i sits in bank
// i % num_banks. The kernels reach it through a tensor binding, which needs a MeshTensor, so the MeshTensor owns the
// allocation. `io` is a non-owning MeshBuffer over the same memory, for the test to write and read it.
struct TileTensor {
    MeshTensor tensor;
    std::shared_ptr<distributed::MeshBuffer> io;
};

inline TileTensor make_tile_tensor(const std::shared_ptr<distributed::MeshDevice>& mesh_device, uint32_t num_tiles) {
    distributed::DeviceLocalBufferConfig local_buffer_config = {
        .page_size = SINGLE_TILE_SIZE, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config = {.size = uint64_t(num_tiles) * SINGLE_TILE_SIZE};
    auto buffer = distributed::MeshBuffer::create(buffer_config, local_buffer_config, mesh_device.get());

    // Flat 2D UINT32 page layout: one page (tile) per row. The element type is UINT32 only so the buffer is seen as
    // raw page storage; the kernels move whole tiles and never interpret the elements.
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, tt_metal::BufferType::DRAM};
    auto tensor_layout = TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config);
    MeshTensor tensor = MeshTensor::from_buffer(
        std::move(*buffer),
        TensorSpec(Shape{num_tiles, static_cast<uint32_t>(SINGLE_TILE_SIZE / sizeof(uint32_t))}, tensor_layout));

    auto io = distributed::MeshBuffer::create(
        buffer_config, local_buffer_config, mesh_device.get(), tensor.mesh_buffer().address());
    return TileTensor{.tensor = std::move(tensor), .io = std::move(io)};
}

// Compares an M x N tile output tensor, read back tile by tile in row-major tile order, with the golden matrix.
inline bool tile_layout_output_matches_golden(
    const std::vector<uint32_t>& result, const std::vector<bfloat16>& golden, int M, int N) {
    bool pass = true;
    const std::size_t tile_size = 512;  // 32*32 packed into uint32_t
    TT_FATAL(result.size() == tile_size * M * N, "Unexpected result size {}", result.size());
    auto result_iter = result.begin();
    for (int i = 0; i < M; i++) {
        auto row = get_row_slice(golden, M, i, M * 32, N * 32);
        for (int j = 0; j < N; j++) {
            auto golden_tile = get_col_slice(row, N, j, 32, N * 32);
            std::vector<uint32_t> result_vec(result_iter, result_iter + tile_size);
            result_iter += tile_size;
            auto result_bfp16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
            auto result_flat_layout = convert_layout_tile_nfaces_to_tile_swizzled(ttsl::make_const_span(result_bfp16));
            pass &= (golden_tile == result_flat_layout);
        }
    }
    return pass;
}

// The corners of a multicast rectangle, in the order the reader kernel hands them to the NOC.
// On Wormhole/Blackhole this is the order the NOC API received before the port: far corner first on NOC 1, near
// corner first on NOC 0. The Gen 1 host passed the far corner first to every reader, and the readers running on
// NOC 0 (in0_sender_in1_sender, in0_sender_in1_receiver) swapped the corners in the kernel; that swap now happens
// here and the kernels use the corners as given. On Quasar the corners stay in increasing order for every reader.
struct McastRect {
    CoreCoord start;
    CoreCoord end;
};

inline McastRect make_mcast_rect(tt::ARCH arch, NOC noc, const CoreCoord& near_corner, const CoreCoord& far_corner) {
    if (arch != tt::ARCH::QUASAR && noc == NOC::NOC_1) {
        return {.start = far_corner, .end = near_corner};
    }
    return {.start = near_corner, .end = far_corner};
}

}  // namespace matmul_multi_core

}  // namespace tt::tt_metal
