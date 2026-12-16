// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <bit>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/program/program_impl.hpp"
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/print_helpers.hpp"
#include <tt-umd/types/arch.hpp>
#include "tt_metal/test_utils/bfloat_utils.hpp"
#include "tt_metal/test_utils/mx_utils.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "single_core_compute_runners.hpp"

namespace tt::tt_metal {

using std::vector;
using namespace tt;
using namespace tt::test_utils;

namespace unit_tests::compute::reconfig {

struct ReconfigConfig {
    size_t num_tiles = 0;
    // Number of tiles finished with single LLK API call:
    size_t ublock_size_tiles = 0;
    // Reconfig LLK API calls can either explicitly or implicitly take previous
    // CB indices; which version of the call is used is defined by this flag:
    bool explicit_reconfig = false;
    // Some reconfig calls are joined for SrcA/B; whether split or joined calls
    // are used is defined with this flag:
    bool split_src_reconfig = false;
    // This flag defines whether regular packing to L1 is used, or the one
    // where the result is accumulated with the previous value:
    bool l1_acc = false;
    // Whether or not we want the result to be stored in DST in FP32 and/or
    // accumulated with previous DST value is controlled with this flag:
    bool fp32_dest_acc_en = false;
    // Whether to test with copy_tile or copy_block is controlled with this
    // flag:
    bool block_copy = true;
    // Whether or not to sync full/half DST between MATH and PACK:
    bool dst_full_sync_en = false;
};

bool single_core_unpack_reconfig_quasar(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    // Three matmul_tiles ops with unpack reconfig between pairs; see reconfig_unpack_quasar.cpp.
    constexpr std::uint32_t kNumOps = 3;
    const std::uint32_t f16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    const std::uint32_t f32_tile_size = tt::tile_size(tt::DataFormat::Float32);
    const std::uint32_t out_bytes = kNumOps * f16_tile_size;

    const CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    const NodeCoord node{static_cast<std::uint32_t>(core.x), static_cast<std::uint32_t>(core.y)};

    distributed::DeviceLocalBufferConfig f16_dram_cfg{
        .page_size = f16_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::DeviceLocalBufferConfig f32_dram_cfg{
        .page_size = f32_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig f16_buf_cfg{.size = f16_tile_size};
    distributed::ReplicatedBufferConfig f32_buf_cfg{.size = f32_tile_size};
    distributed::ReplicatedBufferConfig out_buf_cfg{.size = out_bytes};
    // One page for the whole output, so it sits in one DRAM bank: the writer writes bank_id 0
    // linearly, and a page per tile would interleave the tiles across the banks.
    distributed::DeviceLocalBufferConfig out_dram_cfg{
        .page_size = out_bytes, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false};

    auto inp0_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto inp1_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto inp2_dram = distributed::MeshBuffer::create(f32_buf_cfg, f32_dram_cfg, mesh_device.get());
    auto inp3_dram = distributed::MeshBuffer::create(f32_buf_cfg, f32_dram_cfg, mesh_device.get());
    auto inp4_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto inp5_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto out_dram = distributed::MeshBuffer::create(out_buf_cfg, out_dram_cfg, mesh_device.get());

    const DFBSpecName INP0_DFB{"in0"};
    const DFBSpecName INP1_DFB{"in1"};
    const DFBSpecName INP2_DFB{"in2"};
    const DFBSpecName INP3_DFB{"in3"};
    const DFBSpecName INP4_DFB{"in4"};
    const DFBSpecName INP5_DFB{"in5"};
    const DFBSpecName OUT_DFB{"out"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_f16_input_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = f16_tile_size,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };
    auto make_f32_input_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = f32_tile_size,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::Float32,
        };
    };
    DataflowBufferSpec inp0_dfb_spec = make_f16_input_dfb(INP0_DFB);
    DataflowBufferSpec inp1_dfb_spec = make_f16_input_dfb(INP1_DFB);
    DataflowBufferSpec inp2_dfb_spec = make_f32_input_dfb(INP2_DFB);
    DataflowBufferSpec inp3_dfb_spec = make_f32_input_dfb(INP3_DFB);
    DataflowBufferSpec inp4_dfb_spec = make_f16_input_dfb(INP4_DFB);
    DataflowBufferSpec inp5_dfb_spec = make_f16_input_dfb(INP5_DFB);
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = f16_tile_size,
        .num_entries = kNumOps,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    using DFBEndpoint = DFBEndpointType;
    using DFBAccess = DFBAccessPattern;
    auto dfb_binding = [](const DFBSpecName& name, DFBEndpoint endpoint) {
        return DFBBinding{
            .dfb_spec_name = name,
            .accessor_name = name.get(),
            .endpoint_type = endpoint,
            .access_pattern = DFBAccess::STRIDED,
        };
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_six_input.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {dfb_binding(INP0_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP1_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP2_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP3_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP4_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP5_DFB, DFBEndpoint::PRODUCER)},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr",
                  "src0_bank_id",
                  "src1_addr",
                  "src1_bank_id",
                  "src2_addr",
                  "src2_bank_id",
                  "src3_addr",
                  "src3_bank_id",
                  "src4_addr",
                  "src4_bank_id",
                  "src5_addr",
                  "src5_bank_id",
                  "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for_all = true,
                    },
            },
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpoint::CONSUMER,
            .access_pattern = DFBAccess::STRIDED,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for_all = true,
                    },
            },
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/reconfig_unpack_quasar.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {dfb_binding(INP0_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP1_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP2_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP3_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP4_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP5_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(OUT_DFB, DFBEndpoint::PRODUCER)},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .enable_32_bit_dest = true,
                .unpack_modes =
                    {{INP2_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
                     {INP3_DFB, tt::tt_metal::UnpackMode::UnpackToSrc}},
            },
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "reconfig_quasar",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers =
            {inp0_dfb_spec, inp1_dfb_spec, inp2_dfb_spec, inp3_dfb_spec, inp4_dfb_spec, inp5_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    Program program(*mesh_device, spec);

    // Random stimulus: U(0, 1) per element (keep magnitudes small so matmul output
    // stays in a sensible bfloat16 range; each output element is sum of 32 products).
    // d0/d1, d4/d5 are bfloat16 (Float16_b tile); d2/d3 are float32 (Float32 tile).
    constexpr int kRandMax = 1;
    constexpr std::uint32_t elems_per_tile = tt::constants::TILE_HW;
    auto src0 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x1001);
    auto src1 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x1002);
    auto gen_random_f32 = [&](std::uint32_t seed) {
        std::vector<std::uint32_t> packed(elems_per_tile);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(0.0f, static_cast<float>(kRandMax));
        for (std::uint32_t i = 0; i < elems_per_tile; ++i) {
            packed[i] = std::bit_cast<std::uint32_t>(dist(rng));
        }
        return packed;
    };
    auto src2 = gen_random_f32(/*seed=*/0x1003);
    auto src3 = gen_random_f32(/*seed=*/0x1004);
    auto src4 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x1005);
    auto src5 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x1006);

    distributed::WriteShard(cq, inp0_dram, src0, zero_coord, false);
    distributed::WriteShard(cq, inp1_dram, src1, zero_coord, false);
    distributed::WriteShard(cq, inp2_dram, src2, zero_coord, false);
    distributed::WriteShard(cq, inp3_dram, src3, zero_coord, false);
    distributed::WriteShard(cq, inp4_dram, src4, zero_coord, false);
    distributed::WriteShard(cq, inp5_dram, src5, zero_coord, false);

    auto in0 = unpack_uint32_vec_into_bfloat16_vec(src0);
    auto in1 = unpack_uint32_vec_into_bfloat16_vec(src1);
    auto unpack_f32 = [](const std::vector<std::uint32_t>& packed) {
        std::vector<float> out(packed.size());
        for (size_t i = 0; i < packed.size(); ++i) {
            out[i] = std::bit_cast<float>(packed[i]);
        }
        return out;
    };
    auto in2 = unpack_f32(src2);
    auto in3 = unpack_f32(src3);
    auto in4 = unpack_uint32_vec_into_bfloat16_vec(src4);
    auto in5 = unpack_uint32_vec_into_bfloat16_vec(src5);

    // Face-aware index for a 32x32 tile laid out as 4 faces of 16x16 (face-row-major,
    // then row-major within face). Matches how the device sees a tile in DRAM/L1.
    auto face_idx = [](std::uint32_t row, std::uint32_t col) -> std::uint32_t {
        const std::uint32_t face = (row / tt::constants::FACE_HEIGHT) * 2 + (col / tt::constants::FACE_WIDTH);
        const std::uint32_t r = row % tt::constants::FACE_HEIGHT;
        const std::uint32_t c = col % tt::constants::FACE_WIDTH;
        return face * tt::constants::FACE_HW + r * tt::constants::FACE_WIDTH + c;
    };

    // Matmul of two face-layout tiles. Inputs are converted to float for the
    // sum; output is bfloat16-truncated (pack format is Float16_b).
    auto matmul_face = [&](auto& A, auto& B) -> std::vector<bfloat16> {
        std::vector<bfloat16> C(elems_per_tile);
        for (std::uint32_t i = 0; i < tt::constants::TILE_HEIGHT; ++i) {
            for (std::uint32_t j = 0; j < tt::constants::TILE_WIDTH; ++j) {
                float sum = 0.0f;
                for (std::uint32_t k = 0; k < tt::constants::TILE_WIDTH; ++k) {
                    sum += static_cast<float>(A[face_idx(i, k)]) * static_cast<float>(B[face_idx(k, j)]);
                }
                C[face_idx(i, j)] = bfloat16(sum);
            }
        }
        return C;
    };

    auto golden_op0 = matmul_face(in0, in1);
    auto golden_op1 = matmul_face(in2, in3);
    auto golden_op2 = matmul_face(in4, in5);
    std::vector<bfloat16> golden(kNumOps * elems_per_tile);
    for (std::uint32_t e = 0; e < elems_per_tile; ++e) {
        golden[0 * elems_per_tile + e] = golden_op0[e];
        golden[1 * elems_per_tile + e] = golden_op1[e];
        golden[2 * elems_per_tile + e] = golden_op2[e];
    }
    auto packed_golden = pack_vector<std::uint32_t, bfloat16>(golden);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<std::uint32_t>(inp0_dram->address())},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<std::uint32_t>(inp1_dram->address())},
                 {"src1_bank_id", 0u},
                 {"src2_addr", static_cast<std::uint32_t>(inp2_dram->address())},
                 {"src2_bank_id", 0u},
                 {"src3_addr", static_cast<std::uint32_t>(inp3_dram->address())},
                 {"src3_bank_id", 0u},
                 {"src4_addr", static_cast<std::uint32_t>(inp4_dram->address())},
                 {"src4_bank_id", 0u},
                 {"src5_addr", static_cast<std::uint32_t>(inp5_dram->address())},
                 {"src5_bank_id", 0u},
                 {"num_tiles", 1u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out_dram->address())},
                 {"bank_id", 0u},
                 {"num_tiles", kNumOps}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program.set_program_run_args(params);

    LaunchProgram(*mesh_device, std::move(program));

    std::vector<std::uint32_t> dest_buffer_data;
    distributed::ReadShard(cq, dest_buffer_data, out_dram, zero_coord, false);
    // The read above is non-blocking, so completion is not guaranteed when ReadShard returns.
    // Wait for the queue before consuming the destination vector.
    distributed::Finish(cq);

    auto device_unpacked = unpack_vector<bfloat16, std::uint32_t>(dest_buffer_data);
    auto golden_unpacked = unpack_vector<bfloat16, std::uint32_t>(packed_golden);

    bool pass = true;
    for (std::uint32_t t = 0; t < kNumOps; ++t) {
        std::uint32_t mismatches = 0;
        int first_mismatch_local = -1;
        float worst_absdiff = 0.0f;
        for (std::uint32_t e = 0; e < elems_per_tile; ++e) {
            const bfloat16 a = device_unpacked[t * elems_per_tile + e];
            const bfloat16 b = golden_unpacked[t * elems_per_tile + e];
            if (!is_close(a, b, 0.0155f, 0.001f)) {
                if (first_mismatch_local < 0) {
                    first_mismatch_local = static_cast<int>(e);
                }
                ++mismatches;
                const float absdiff = std::fabs(static_cast<float>(a) - static_cast<float>(b));
                worst_absdiff = std::fmax(worst_absdiff, absdiff);
            }
        }
        if (mismatches == 0) {
            log_info(tt::LogTest, "OP[{}]: PASS", t);
        } else {
            pass = false;
            log_error(
                tt::LogTest,
                "OP[{}]: FAIL ({}/{} mismatches; first idx {} (global {}); worst absdiff={:.4f})",
                t,
                mismatches,
                elems_per_tile,
                first_mismatch_local,
                t * elems_per_tile + first_mismatch_local,
                worst_absdiff);
        }
    }

    return pass;
}

bool single_core_pack_reconfig_quasar(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    // Same 3×2 matmul flow as unpack reconfig; pack reconfig+init per output at pack time; see
    // reconfig_pack_quasar.cpp.
    const std::uint32_t f16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    const std::uint32_t f32_tile_size = tt::tile_size(tt::DataFormat::Float32);

    const CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    const NodeCoord node{static_cast<std::uint32_t>(core.x), static_cast<std::uint32_t>(core.y)};

    distributed::DeviceLocalBufferConfig f16_dram_cfg{
        .page_size = f16_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::DeviceLocalBufferConfig f32_dram_cfg{
        .page_size = f32_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig f16_buf_cfg{.size = f16_tile_size};
    distributed::ReplicatedBufferConfig f32_buf_cfg{.size = f32_tile_size};

    auto inp0_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto inp1_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto inp2_dram = distributed::MeshBuffer::create(f32_buf_cfg, f32_dram_cfg, mesh_device.get());
    auto inp3_dram = distributed::MeshBuffer::create(f32_buf_cfg, f32_dram_cfg, mesh_device.get());
    auto inp4_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto inp5_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto out0_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());
    auto out1_dram = distributed::MeshBuffer::create(f32_buf_cfg, f32_dram_cfg, mesh_device.get());
    auto out2_dram = distributed::MeshBuffer::create(f16_buf_cfg, f16_dram_cfg, mesh_device.get());

    const DFBSpecName INP0_DFB{"in0"};
    const DFBSpecName INP1_DFB{"in1"};
    const DFBSpecName INP2_DFB{"in2"};
    const DFBSpecName INP3_DFB{"in3"};
    const DFBSpecName INP4_DFB{"in4"};
    const DFBSpecName INP5_DFB{"in5"};
    const DFBSpecName OUT0_DFB{"out0"};
    const DFBSpecName OUT1_DFB{"out1"};
    const DFBSpecName OUT2_DFB{"out2"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER0{"writer0"};
    const KernelSpecName WRITER1{"writer1"};
    const KernelSpecName WRITER2{"writer2"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_f16_input_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = f16_tile_size,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };
    auto make_f32_input_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = f32_tile_size,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::Float32,
        };
    };
    DataflowBufferSpec inp0_dfb_spec = make_f16_input_dfb(INP0_DFB);
    DataflowBufferSpec inp1_dfb_spec = make_f16_input_dfb(INP1_DFB);
    DataflowBufferSpec inp2_dfb_spec = make_f32_input_dfb(INP2_DFB);
    DataflowBufferSpec inp3_dfb_spec = make_f32_input_dfb(INP3_DFB);
    DataflowBufferSpec inp4_dfb_spec = make_f16_input_dfb(INP4_DFB);
    DataflowBufferSpec inp5_dfb_spec = make_f16_input_dfb(INP5_DFB);
    DataflowBufferSpec out0_dfb_spec{
        .unique_id = OUT0_DFB,
        .entry_size = f16_tile_size,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec out1_dfb_spec{
        .unique_id = OUT1_DFB,
        .entry_size = f32_tile_size,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float32,
    };
    DataflowBufferSpec out2_dfb_spec{
        .unique_id = OUT2_DFB,
        .entry_size = f16_tile_size,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    using DFBEndpoint = DFBEndpointType;
    using DFBAccess = DFBAccessPattern;
    auto dfb_binding = [](const DFBSpecName& name, DFBEndpoint endpoint) {
        return DFBBinding{
            .dfb_spec_name = name,
            .accessor_name = name.get(),
            .endpoint_type = endpoint,
            .access_pattern = DFBAccess::STRIDED,
        };
    };
    auto make_writer_spec = [&](const KernelSpecName& writer_id, const DFBSpecName& out_dfb) {
        return KernelSpec{
            .unique_id = writer_id,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
            .num_threads = 1,
            .dfb_bindings = {ConsumerOf(out_dfb, "in")},
            .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_2xx =
                        DataMovementHardwareConfig::DataMovement2XXConfig{
                            .disable_dfb_implicit_sync_for_all = true,
                        },
                },
        };
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_six_input.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {dfb_binding(INP0_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP1_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP2_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP3_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP4_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(INP5_DFB, DFBEndpoint::PRODUCER)},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr",
                  "src0_bank_id",
                  "src1_addr",
                  "src1_bank_id",
                  "src2_addr",
                  "src2_bank_id",
                  "src3_addr",
                  "src3_bank_id",
                  "src4_addr",
                  "src4_bank_id",
                  "src5_addr",
                  "src5_bank_id",
                  "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for_all = true,
                    },
            },
    };

    KernelSpec writer0_spec = make_writer_spec(WRITER0, OUT0_DFB);
    KernelSpec writer1_spec = make_writer_spec(WRITER1, OUT1_DFB);
    KernelSpec writer2_spec = make_writer_spec(WRITER2, OUT2_DFB);

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/reconfig_pack_quasar.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {dfb_binding(INP0_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP1_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP2_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP3_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP4_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(INP5_DFB, DFBEndpoint::CONSUMER),
             dfb_binding(OUT0_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(OUT1_DFB, DFBEndpoint::PRODUCER),
             dfb_binding(OUT2_DFB, DFBEndpoint::PRODUCER)},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .enable_32_bit_dest = true,
                .unpack_modes =
                    {{INP2_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
                     {INP3_DFB, tt::tt_metal::UnpackMode::UnpackToSrc}},
            },
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER0, WRITER1, WRITER2, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "reconfig_pack_quasar",
        .kernels = {reader_spec, writer0_spec, writer1_spec, writer2_spec, compute_spec},
        .dataflow_buffers =
            {inp0_dfb_spec,
             inp1_dfb_spec,
             inp2_dfb_spec,
             inp3_dfb_spec,
             inp4_dfb_spec,
             inp5_dfb_spec,
             out0_dfb_spec,
             out1_dfb_spec,
             out2_dfb_spec},
        .work_units = {wu},
    };

    Program program(*mesh_device, spec);

    constexpr int kRandMax = 1;
    constexpr std::uint32_t elems_per_tile = tt::constants::TILE_HW;
    auto src0 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x2001);
    auto src1 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x2002);
    auto gen_random_f32 = [&](std::uint32_t seed) {
        std::vector<std::uint32_t> packed(elems_per_tile);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(0.0f, static_cast<float>(kRandMax));
        for (std::uint32_t i = 0; i < elems_per_tile; ++i) {
            packed[i] = std::bit_cast<std::uint32_t>(dist(rng));
        }
        return packed;
    };
    auto src2 = gen_random_f32(/*seed=*/0x2003);
    auto src3 = gen_random_f32(/*seed=*/0x2004);
    auto src4 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x2005);
    auto src5 = create_random_vector_of_bfloat16(f16_tile_size, kRandMax, /*seed=*/0x2006);

    distributed::WriteShard(cq, inp0_dram, src0, zero_coord, false);
    distributed::WriteShard(cq, inp1_dram, src1, zero_coord, false);
    distributed::WriteShard(cq, inp2_dram, src2, zero_coord, false);
    distributed::WriteShard(cq, inp3_dram, src3, zero_coord, false);
    distributed::WriteShard(cq, inp4_dram, src4, zero_coord, false);
    distributed::WriteShard(cq, inp5_dram, src5, zero_coord, false);

    auto in0 = unpack_uint32_vec_into_bfloat16_vec(src0);
    auto in1 = unpack_uint32_vec_into_bfloat16_vec(src1);
    auto unpack_f32 = [](const std::vector<std::uint32_t>& packed) {
        std::vector<float> out(packed.size());
        for (size_t i = 0; i < packed.size(); ++i) {
            out[i] = std::bit_cast<float>(packed[i]);
        }
        return out;
    };
    auto in2 = unpack_f32(src2);
    auto in3 = unpack_f32(src3);
    auto in4 = unpack_uint32_vec_into_bfloat16_vec(src4);
    auto in5 = unpack_uint32_vec_into_bfloat16_vec(src5);

    auto face_idx = [](std::uint32_t row, std::uint32_t col) -> std::uint32_t {
        const std::uint32_t face = (row / tt::constants::FACE_HEIGHT) * 2 + (col / tt::constants::FACE_WIDTH);
        const std::uint32_t r = row % tt::constants::FACE_HEIGHT;
        const std::uint32_t c = col % tt::constants::FACE_WIDTH;
        return face * tt::constants::FACE_HW + r * tt::constants::FACE_WIDTH + c;
    };

    auto matmul_face = [&](auto& A, auto& B) -> std::vector<bfloat16> {
        std::vector<bfloat16> C(elems_per_tile);
        for (std::uint32_t i = 0; i < tt::constants::TILE_HEIGHT; ++i) {
            for (std::uint32_t j = 0; j < tt::constants::TILE_WIDTH; ++j) {
                float sum = 0.0f;
                for (std::uint32_t k = 0; k < tt::constants::TILE_WIDTH; ++k) {
                    sum += static_cast<float>(A[face_idx(i, k)]) * static_cast<float>(B[face_idx(k, j)]);
                }
                C[face_idx(i, j)] = bfloat16(sum);
            }
        }
        return C;
    };

    auto matmul_face_f32 = [&](const std::vector<float>& A, const std::vector<float>& B) -> std::vector<float> {
        std::vector<float> C(elems_per_tile);
        for (std::uint32_t i = 0; i < tt::constants::TILE_HEIGHT; ++i) {
            for (std::uint32_t j = 0; j < tt::constants::TILE_WIDTH; ++j) {
                float sum = 0.0f;
                for (std::uint32_t k = 0; k < tt::constants::TILE_WIDTH; ++k) {
                    sum += A[face_idx(i, k)] * B[face_idx(k, j)];
                }
                C[face_idx(i, j)] = sum;
            }
        }
        return C;
    };

    auto golden_op0 = matmul_face(in0, in1);
    auto golden_op1_f32 = matmul_face_f32(in2, in3);
    auto golden_op2 = matmul_face(in4, in5);
    auto packed_golden_op0 = pack_vector<std::uint32_t, bfloat16>(golden_op0);
    auto packed_golden_op2 = pack_vector<std::uint32_t, bfloat16>(golden_op2);
    std::vector<std::uint32_t> packed_golden_op1(elems_per_tile);
    for (std::uint32_t e = 0; e < elems_per_tile; ++e) {
        packed_golden_op1[e] = std::bit_cast<std::uint32_t>(golden_op1_f32[e]);
    }

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<std::uint32_t>(inp0_dram->address())},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<std::uint32_t>(inp1_dram->address())},
                 {"src1_bank_id", 0u},
                 {"src2_addr", static_cast<std::uint32_t>(inp2_dram->address())},
                 {"src2_bank_id", 0u},
                 {"src3_addr", static_cast<std::uint32_t>(inp3_dram->address())},
                 {"src3_bank_id", 0u},
                 {"src4_addr", static_cast<std::uint32_t>(inp4_dram->address())},
                 {"src4_bank_id", 0u},
                 {"src5_addr", static_cast<std::uint32_t>(inp5_dram->address())},
                 {"src5_bank_id", 0u},
                 {"num_tiles", 1u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER0,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out0_dram->address())}, {"bank_id", 0u}, {"num_tiles", 1u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER1,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out1_dram->address())}, {"bank_id", 0u}, {"num_tiles", 1u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER2,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out2_dram->address())}, {"bank_id", 0u}, {"num_tiles", 1u}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program.set_program_run_args(params);

    LaunchProgram(*mesh_device, std::move(program));

    std::vector<std::uint32_t> out0_data;
    std::vector<std::uint32_t> out1_data;
    std::vector<std::uint32_t> out2_data;
    distributed::ReadShard(cq, out0_data, out0_dram, zero_coord, false);
    distributed::ReadShard(cq, out1_data, out1_dram, zero_coord, false);
    distributed::ReadShard(cq, out2_data, out2_dram, zero_coord, false);
    // The three reads above are non-blocking, so completion is not guaranteed when ReadShard returns.
    // Wait for the queue before consuming the destination vectors.
    distributed::Finish(cq);

    bool pass = true;

    auto check_bf16_tile = [&](const std::vector<std::uint32_t>& device_data,
                               const std::vector<std::uint32_t>& golden_packed,
                               std::uint32_t op_idx) {
        auto device_unpacked = unpack_vector<bfloat16, std::uint32_t>(device_data);
        auto golden_unpacked = unpack_vector<bfloat16, std::uint32_t>(golden_packed);
        std::uint32_t mismatches = 0;
        int first_mismatch_local = -1;
        float worst_absdiff = 0.0f;
        for (std::uint32_t e = 0; e < elems_per_tile; ++e) {
            const bfloat16 a = device_unpacked[e];
            const bfloat16 b = golden_unpacked[e];
            if (!is_close(a, b, 0.0155f, 0.001f)) {
                if (first_mismatch_local < 0) {
                    first_mismatch_local = static_cast<int>(e);
                }
                ++mismatches;
                const float absdiff = std::fabs(static_cast<float>(a) - static_cast<float>(b));
                worst_absdiff = std::fmax(worst_absdiff, absdiff);
            }
        }
        if (mismatches == 0) {
            log_info(tt::LogTest, "OP[{}]: PASS", op_idx);
        } else {
            pass = false;
            log_error(
                tt::LogTest,
                "OP[{}]: FAIL ({}/{} mismatches; first idx {}; worst absdiff={:.4f})",
                op_idx,
                mismatches,
                elems_per_tile,
                first_mismatch_local,
                worst_absdiff);
        }
    };

    auto check_f32_tile = [&](const std::vector<std::uint32_t>& device_data,
                              const std::vector<std::uint32_t>& golden_packed,
                              std::uint32_t op_idx) {
        std::uint32_t mismatches = 0;
        int first_mismatch_local = -1;
        float worst_absdiff = 0.0f;
        for (std::uint32_t e = 0; e < elems_per_tile; ++e) {
            const float a = std::bit_cast<float>(device_data[e]);
            const float b = std::bit_cast<float>(golden_packed[e]);
            if (!is_close(a, b, 0.001f, 0.0001f)) {
                if (first_mismatch_local < 0) {
                    first_mismatch_local = static_cast<int>(e);
                }
                ++mismatches;
                const float absdiff = std::fabs(a - b);
                worst_absdiff = std::fmax(worst_absdiff, absdiff);
            }
        }
        if (mismatches == 0) {
            log_info(tt::LogTest, "OP[{}]: PASS", op_idx);
        } else {
            pass = false;
            log_error(
                tt::LogTest,
                "OP[{}]: FAIL ({}/{} mismatches; first idx {}; worst absdiff={:.4f})",
                op_idx,
                mismatches,
                elems_per_tile,
                first_mismatch_local,
                worst_absdiff);
        }
    };

    check_bf16_tile(out0_data, packed_golden_op0, 0);
    check_f32_tile(out1_data, packed_golden_op1, 1);
    check_bf16_tile(out2_data, packed_golden_op2, 2);

    return pass;
}

/// Dramx3 --> Reader --> DFB --> Add with acc --> DFB --> Writers --> Dram, over the 2.0 host API
/// (reconfig_2_0.cpp). in0 and out1 use a block format that unpacks to Float16_b, so SrcA/SrcB differ in L1 format:
/// Bfp8_b on Wormhole/Blackhole, MxFp8P on Quasar (which has no Bfp8_b).
bool single_core_reconfig(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const ReconfigConfig& test_config) {
    const bool is_quasar = mesh_device->arch() == tt::ARCH::QUASAR;
    const tt::DataFormat mx_format = is_quasar ? tt::DataFormat::MxFp8P : tt::DataFormat::Bfp8_b;
    auto pack_block_tiles = [&](const std::vector<float>& values) {
        return is_quasar
                   ? tt::test_utils::pack_as_mx_tiles(mx_format, ttsl::make_const_span(values), /*row_major_input=*/false)
                   : pack_as_bfp8_tiles(ttsl::make_const_span(values), /*row_major_input=*/false, /*is_exp_a=*/false);
    };
    auto unpack_block_tiles = [&](const std::vector<std::uint32_t>& packed) {
        return is_quasar ? tt::test_utils::mx_to_floats(mx_format, packed, /*row_major_output=*/false)
                         : unpack_bfp8_tiles_into_float_vec(packed, /*row_major_output=*/false, /*is_exp_a=*/false);
    };
    const tt::DataFormat out0_format =
        test_config.fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const std::uint32_t num_tiles = static_cast<std::uint32_t>(test_config.num_tiles);
    const std::uint32_t bf16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    const std::uint32_t mx_tile_size = tt::tile_size(mx_format);
    const std::uint32_t out0_tile_size = tt::tile_size(out0_format);
    const std::uint32_t num_elems = num_tiles * tt::constants::TILE_HW;

    const CoreCoord core = {0, 0};
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    const NodeCoord node{static_cast<std::uint32_t>(core.x), static_cast<std::uint32_t>(core.y)};

    auto make_dram_buffer = [&](std::uint32_t tile_size) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = num_tiles * tile_size},
            distributed::DeviceLocalBufferConfig{
                .page_size = tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false},
            mesh_device.get());
    };
    auto in0_dram = make_dram_buffer(mx_tile_size);
    auto in1_dram = make_dram_buffer(bf16_tile_size);
    auto in2_dram = make_dram_buffer(bf16_tile_size);
    auto out0_dram = make_dram_buffer(out0_tile_size);
    auto out1_dram = make_dram_buffer(mx_tile_size);

    const DFBSpecName IN0_DFB{"in0"};
    const DFBSpecName IN1_DFB{"in1"};
    const DFBSpecName IN2_DFB{"in2"};
    const DFBSpecName OUT0_DFB{"out0"};
    const DFBSpecName OUT1_DFB{"out1"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};  // Gen1: one writer drains both outputs
    const KernelSpecName WRITER0{"writer0"};
    const KernelSpecName WRITER1{"writer1"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_dfb = [&](const DFBSpecName& name, std::uint32_t tile_size, tt::DataFormat format) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_size,
            .num_entries = num_tiles,
            .data_format_metadata = format,
        };
    };
    auto dfb_binding = [](const DFBSpecName& name, DFBEndpointType endpoint) {
        return DFBBinding{
            .dfb_spec_name = name,
            .accessor_name = name.get(),
            .endpoint_type = endpoint,
            .access_pattern = DFBAccessPattern::STRIDED,
        };
    };
    const DataMovementHardwareConfig dm_hw_config{
        .config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{
                .disable_dfb_implicit_sync_for_all = true,
            },
    };
    // Quasar: one writer per output.
    auto make_writer_spec = [&](const KernelSpecName& writer_id, const DFBSpecName& out_dfb) {
        return KernelSpec{
            .unique_id = writer_id,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
            .num_threads = 1,
            .dfb_bindings = {ConsumerOf(out_dfb, "in")},
            .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
            .hw_config = dm_hw_config,
        };
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = {{"LOAD_BUF2_DATA", "1"}}},
        .dfb_bindings =
            {dfb_binding(IN0_DFB, DFBEndpointType::PRODUCER),
             dfb_binding(IN1_DFB, DFBEndpointType::PRODUCER),
             dfb_binding(IN2_DFB, DFBEndpointType::PRODUCER)},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles", "src2_addr", "src2_bank_id"}},
        .hw_config = is_quasar ? dm_hw_config : CreateReaderDataMovementConfig(),
    };
    // Gen1 has only two DM processors: the reader and one writer for both outputs.
    const KernelSpec gen1_writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_binary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT0_DFB, "in0"), ConsumerOf(OUT1_DFB, "in1")},
        .runtime_arg_schema =
            {.runtime_arg_names = {"dst0_addr", "dst0_bank_id", "dst1_addr", "dst1_bank_id", "num_tiles"}},
        .hw_config = CreateWriterDataMovementConfig(),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/reconfig_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {dfb_binding(IN0_DFB, DFBEndpointType::CONSUMER),
             dfb_binding(IN1_DFB, DFBEndpointType::CONSUMER),
             dfb_binding(IN2_DFB, DFBEndpointType::CONSUMER),
             dfb_binding(OUT0_DFB, DFBEndpointType::PRODUCER),
             dfb_binding(OUT1_DFB, DFBEndpointType::PRODUCER)},
        .compile_time_args =
            {{"num_tiles", num_tiles},
             {"ublock_size_tiles", static_cast<std::uint32_t>(test_config.ublock_size_tiles)},
             {"explicit_reconfig", static_cast<std::uint32_t>(test_config.explicit_reconfig)},
             {"split_src_reconfig", static_cast<std::uint32_t>(test_config.split_src_reconfig)},
             {"block_copy", static_cast<std::uint32_t>(test_config.block_copy)},
             {"l1_acc", static_cast<std::uint32_t>(test_config.l1_acc)}},
        .hw_config =
            ComputeHardwareConfig{
                .enable_32_bit_dest = test_config.fp32_dest_acc_en,
                .double_buffer_dest = !test_config.dst_full_sync_en,
            },
    };

    Group<KernelSpec> kernels = {reader_spec, compute_spec};
    Group<KernelSpecName> kernel_names = {READER, COMPUTE};
    if (is_quasar) {
        kernels.push_back(make_writer_spec(WRITER0, OUT0_DFB));
        kernels.push_back(make_writer_spec(WRITER1, OUT1_DFB));
        kernel_names.insert(kernel_names.end(), {WRITER0, WRITER1});
    } else {
        kernels.push_back(gen1_writer_spec);
        kernel_names.push_back(WRITER);
    }
    ProgramSpec spec{
        .name = "tile_copy_reconfig",
        .kernels = kernels,
        .dataflow_buffers =
            {make_dfb(IN0_DFB, mx_tile_size, mx_format),
             make_dfb(IN1_DFB, bf16_tile_size, tt::DataFormat::Float16_b),
             make_dfb(IN2_DFB, bf16_tile_size, tt::DataFormat::Float16_b),
             make_dfb(OUT0_DFB, out0_tile_size, out0_format),
             make_dfb(OUT1_DFB, mx_tile_size, mx_format)},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = kernel_names,
            .target_nodes = node,
        }},
    };
    Program program(*mesh_device, spec);

    // Positive inputs keep the sum away from cancellation, so a relative tolerance is meaningful. in0 is
    // round-tripped through MxFp8P so the golden uses the values the device actually unpacks.
    std::mt19937 rng(0x3001);
    std::uniform_real_distribution<float> in0_dist(0.0f, 2.0f);
    std::vector<float> in0_floats(num_elems);
    for (auto& v : in0_floats) {
        v = in0_dist(rng);
    }
    auto src0 = pack_block_tiles(in0_floats);
    auto src1 = create_random_vector_of_bfloat16(num_tiles * bf16_tile_size, 4, /*seed=*/0x3002);
    auto src2 = create_random_vector_of_bfloat16(num_tiles * bf16_tile_size, 1, /*seed=*/0x3003);
    const auto in0 = unpack_block_tiles(src0);
    const auto in1 = unpack_uint32_vec_into_bfloat16_vec(src1);
    const auto in2 = unpack_uint32_vec_into_bfloat16_vec(src2);

    distributed::WriteShard(cq, in0_dram, src0, zero_coord, false);
    distributed::WriteShard(cq, in1_dram, src1, zero_coord, false);
    distributed::WriteShard(cq, in2_dram, src2, zero_coord, false);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<std::uint32_t>(in0_dram->address())},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<std::uint32_t>(in1_dram->address())},
                 {"src1_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"src2_addr", static_cast<std::uint32_t>(in2_dram->address())},
                 {"src2_bank_id", 0u}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    if (is_quasar) {
        for (const auto& [writer, out_dram] : {std::pair{WRITER0, out0_dram}, std::pair{WRITER1, out1_dram}}) {
            params.kernel_run_args.push_back({
                .kernel = writer,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"dst_addr", static_cast<std::uint32_t>(out_dram->address())},
                     {"bank_id", 0u},
                     {"num_tiles", num_tiles}}),
            });
        }
    } else {
        params.kernel_run_args.push_back({
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst0_addr", static_cast<std::uint32_t>(out0_dram->address())},
                 {"dst0_bank_id", 0u},
                 {"dst1_addr", static_cast<std::uint32_t>(out1_dram->address())},
                 {"dst1_bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        });
    }
    program.set_program_run_args(params);

    LaunchProgram(*mesh_device, std::move(program));

    std::vector<std::uint32_t> out0_data;
    std::vector<std::uint32_t> out1_data;
    distributed::ReadShard(cq, out0_data, out0_dram, zero_coord, false);
    distributed::ReadShard(cq, out1_data, out1_dram, zero_coord, false);
    distributed::Finish(cq);

    std::vector<float> out0;
    if (test_config.fp32_dest_acc_en) {
        out0.resize(out0_data.size());
        std::transform(
            out0_data.begin(), out0_data.end(), out0.begin(), [](std::uint32_t u) { return std::bit_cast<float>(u); });
    } else {
        for (const bfloat16 v : unpack_vector<bfloat16, std::uint32_t>(out0_data)) {
            out0.push_back(static_cast<float>(v));
        }
    }
    const auto out1 = unpack_block_tiles(out1_data);

    // out0: Float32, or Float16_b rounding (one rounding per add). L1 accumulation doubles the Float16_b result.
    // out1: one E4M3 step (2^-3 relative) covers rounding into MxFp8P from either DEST width.
    const float out0_rtol = test_config.fp32_dest_acc_en ? 0.001f : 0.0155f;
    constexpr float out1_rtol = 0.125f;
    bool pass = true;
    auto check = [&](const char* name, const std::vector<float>& device, auto golden_at, float rtol) {
        std::uint32_t mismatches = 0;
        for (std::uint32_t i = 0; i < num_elems; ++i) {
            const float golden = golden_at(i);
            if (!std::isfinite(device[i]) || !is_close(device[i], golden, rtol, 0.01f)) {
                if (mismatches < 8) {
                    log_error(tt::LogTest, "{}[{}]: device {} vs golden {}", name, i, device[i], golden);
                }
                ++mismatches;
            }
        }
        if (mismatches != 0) {
            log_error(tt::LogTest, "{}: {}/{} mismatches", name, mismatches, num_elems);
            pass = false;
        }
    };
    auto result_at = [&](std::uint32_t i) { return static_cast<float>(in1[i]) + in0[i] + static_cast<float>(in2[i]); };
    TT_FATAL(out0.size() == num_elems && out1.size() == num_elems, "Unexpected output size");
    check(
        "out0",
        out0,
        [&](std::uint32_t i) {
            if (!test_config.l1_acc) {
                return result_at(i);
            }
            const float packed =
                test_config.fp32_dest_acc_en ? result_at(i) : static_cast<float>(bfloat16(result_at(i)));
            return packed + packed;
        },
        out0_rtol);
    check("out1", out1, result_at, out1_rtol);
    return pass;
}
}  // namespace unit_tests::compute::reconfig

////////////////////////////////////////////////////////////////////////////
//                             Test Description
// ------------------------------------------------------------------------
// These tests aim to cover usage of these API calls:
// - copy_init
// - reconfig_data_format_srca (replaces the removed copy_tile_to_dst_init_short_with_dt: reconfig + copy_init)
// - reconfig_data_format
// - unpack_reconfig_data_format
// - unpack_reconfig_data_format_srca
// - unpack_reconfig_data_format_srcb
// - pack_reconfig_data_format (Quasar DFB)
// - pack_reconfig_l1_acc
////////////////////////////////////////////////////////////////////////////

TEST_F(LLKMeshDeviceFixture, TensixTileCopyReconfigExplicitSplitDstAcc) {
    for (bool explicit_reconfig : {true, false}) {
        for (bool split_src_reconfig : {true, false}) {
            for (bool fp32_dest_acc_en : {true, false}) {
                for (bool block_copy : {true, false}) {
                    for (bool dst_full_sync_en : {true, false}) {
                        log_info(
                            LogTest,
                            "Block Copy = {}, "
                            "Explicit = {}, "
                            "Split = {}, "
                            "FP32DestAcc = {}"
                            "DstSyncFull = {}.",
                            block_copy,
                            explicit_reconfig,
                            split_src_reconfig,
                            fp32_dest_acc_en,
                            dst_full_sync_en);
                        unit_tests::compute::reconfig::ReconfigConfig test_config = {
                            .num_tiles = 1,
                            .ublock_size_tiles = 1,
                            .explicit_reconfig = explicit_reconfig,
                            .split_src_reconfig = split_src_reconfig,
                            .fp32_dest_acc_en = fp32_dest_acc_en,
                            .block_copy = block_copy,
                            .dst_full_sync_en = dst_full_sync_en};
                        for (auto& device : this->devices_) {
                            ASSERT_TRUE(unit_tests::compute::reconfig::single_core_reconfig(device, test_config));
                        }
                    }
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceFixture, TensixTileCopyReconfigL1Acc) {
    for (bool l1_acc : {true, false}) {
        for (bool dst_full_sync_en : {true, false}) {
            log_info(LogTest, "L1 accumulation is {}, DstSyncFull = {}", l1_acc ? "on." : "off.", dst_full_sync_en);
            // The kernel seeds the output entry itself before accumulating, so the golden is self-contained.
            unit_tests::compute::reconfig::ReconfigConfig test_config = {
                .num_tiles = 1, .ublock_size_tiles = 1, .l1_acc = l1_acc, .dst_full_sync_en = dst_full_sync_en};
            for (auto& device : this->devices_) {
                ASSERT_TRUE(unit_tests::compute::reconfig::single_core_reconfig(device, test_config));
            }
        }
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixUnpackReconfigQuasarDfb) {
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::reconfig::single_core_unpack_reconfig_quasar(device));
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixPackReconfigQuasarDfb) {
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::reconfig::single_core_pack_reconfig_quasar(device));
    }
}

// ============================================================================
// Id-free (2.0) reconfig_data_format_srca (matched-format): the kernel reprograms SrcA to c_0's OWN format
// then copies c_0 -> DST -> c_16 (Float16_b -> Float16_b), so a correct reconfig leaves the data untouched and
// the host golden is the identity (device output == input, bit-for-bit). Runs on Blackhole (BH-only API).
// ============================================================================
TEST_F(LLKBlackholeSingleCardFixture, TensixReconfigSrcaIdFreeIdentity) {
    constexpr std::uint32_t num_tiles = 64;
    auto src_vec = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto result = unit_tests::llk::single_core::run_unary(
        *this->devices_.at(0),
        tt::DataFormat::Float16_b,
        tt::DataFormat::Float16_b,
        src_vec,
        num_tiles,
        /*fp32_dest_acc_en=*/false,
        "tests/tt_metal/tt_metal/test_kernels/compute/reconfig_srca_2_0.cpp");
    EXPECT_EQ(src_vec, result);
}

}  // namespace tt::tt_metal
