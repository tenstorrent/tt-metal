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
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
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

using VariantVectorType = std::variant<std::vector<float>, std::vector<bfloat16>>;

/// @brief Does Dramx3 --> Reader --> CB --> Add with acc --> CB --> Writer --> Dram
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool single_core_reconfig(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const ReconfigConfig& test_config) {
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    bool pass = true;
    std::uint32_t in0_id = 0;
    std::uint32_t in1_id = 1;
    std::uint32_t in2_id = 2;
    std::uint32_t out0_id = 16;
    std::uint32_t out1_id = 17;
    static float out0_result_old = 0;
    // Since golden is not perfect, some corner cases for these values will
    // make the tests fail. However, this is a representative example since
    // it utilizes the full BFP16 precision and range:
    float in0_val = 1.0;
    float in1_val = 127.0;
    float in2_val = 0.0078125;
    std::uint32_t single_tile_size_fp32 = 4 * tt::constants::TILE_HW;
    std::uint32_t single_tile_size_bfp16b = 2 * tt::constants::TILE_HW;
    std::uint32_t single_tile_size_bfp8b = tt::tile_size(tt::DataFormat::Bfp8_b);
    std::uint32_t single_tile_size_out0 =
        test_config.fp32_dest_acc_en ? single_tile_size_fp32 : single_tile_size_bfp16b;
    const size_t dram_buffer_size_bfp16b = test_config.num_tiles * single_tile_size_bfp16b;
    const size_t dram_buffer_size_bfp8b = test_config.num_tiles * single_tile_size_bfp8b;
    const size_t dram_buffer_size_out0 = test_config.num_tiles * single_tile_size_out0;

    CoreCoord core = {0, 0};

    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    distributed::DeviceLocalBufferConfig dram_config_bfp16b{
        .page_size = dram_buffer_size_bfp16b, .buffer_type = tt::tt_metal::BufferType::DRAM};
    distributed::DeviceLocalBufferConfig dram_config_bfp8b{
        .page_size = dram_buffer_size_bfp8b, .buffer_type = tt::tt_metal::BufferType::DRAM};

    // This will be srcB in Bfp8_b
    auto input0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = dram_buffer_size_bfp8b}, dram_config_bfp8b, mesh_device.get());
    std::uint32_t input0_dram_byte_address = input0_dram_buffer->address();

    // This will be srcA in Float16_b
    auto input1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = dram_buffer_size_bfp16b}, dram_config_bfp16b, mesh_device.get());
    std::uint32_t input1_dram_byte_address = input1_dram_buffer->address();

    // This will be DEST in Float16_b
    auto input2_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = dram_buffer_size_bfp16b}, dram_config_bfp16b, mesh_device.get());
    std::uint32_t input2_dram_byte_address = input2_dram_buffer->address();

    // This will be Output0 in Float32 or Float16_b depending on fp32_dest_acc_en
    auto output0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = dram_buffer_size_out0},
        {.page_size = dram_buffer_size_out0, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    std::uint32_t output0_dram_byte_address = output0_dram_buffer->address();

    // This will be Output1 in Bfp8_b
    auto output1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = dram_buffer_size_bfp8b}, dram_config_bfp8b, mesh_device.get());
    std::uint32_t output1_dram_byte_address = output1_dram_buffer->address();

    tt_metal::CircularBufferConfig l1_input0_cb_config =
        tt_metal::CircularBufferConfig(dram_buffer_size_bfp8b, {{in0_id, tt::DataFormat::Bfp8_b}})
            .set_page_size(in0_id, single_tile_size_bfp8b);
    tt_metal::CreateCircularBuffer(program_, core, l1_input0_cb_config);

    tt_metal::CircularBufferConfig l1_input1_cb_config =
        tt_metal::CircularBufferConfig(dram_buffer_size_bfp16b, {{in1_id, tt::DataFormat::Float16_b}})
            .set_page_size(in1_id, single_tile_size_bfp16b);
    tt_metal::CreateCircularBuffer(program_, core, l1_input1_cb_config);

    tt_metal::CircularBufferConfig l1_input2_cb_config =
        tt_metal::CircularBufferConfig(dram_buffer_size_bfp16b, {{in2_id, tt::DataFormat::Float16_b}})
            .set_page_size(in2_id, single_tile_size_bfp16b);
    tt_metal::CreateCircularBuffer(program_, core, l1_input2_cb_config);

    tt_metal::CircularBufferConfig l1_output0_cb_config =
        tt_metal::CircularBufferConfig(
            dram_buffer_size_out0,
            {{out0_id, (test_config.fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b)}})
            .set_page_size(out0_id, single_tile_size_out0);
    tt_metal::CreateCircularBuffer(program_, core, l1_output0_cb_config);

    tt_metal::CircularBufferConfig l1_output1_cb_config =
        tt_metal::CircularBufferConfig(dram_buffer_size_bfp8b, {{out1_id, tt::DataFormat::Bfp8_b}})
            .set_page_size(out1_id, single_tile_size_bfp8b);
    tt_metal::CreateCircularBuffer(program_, core, l1_output1_cb_config);

    vector<std::uint32_t> compute_kernel_args = {};
    std::map<std::string, std::string> defines;

    defines["LOAD_BUF2_DATA"] = "1";  // Needed always in order for reader kernel to load data from CB2
    defines["EXPLICIT_RECONFIG"] = test_config.explicit_reconfig ? "1" : "0";
    defines["SPLIT_SRC_RECONFIG"] = test_config.split_src_reconfig ? "1" : "0";
    defines["BLOCK_COPY"] = test_config.block_copy ? "1" : "0";
    defines["L1_ACC"] = test_config.l1_acc ? "1" : "0";

    auto reader_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt_metal::NOC::RISCV_1_default,
            .defines = defines});

    auto writer_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_binary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});

    auto compute_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/reconfig.cpp",
        core,
        tt_metal::ComputeConfig{
            .fp32_dest_acc_en = test_config.fp32_dest_acc_en,
            .dst_full_sync_en = test_config.dst_full_sync_en,
            .compile_args = compute_kernel_args,
            .defines = defines});

    SetRuntimeArgs(
        program_,
        compute_kernel,
        core,
        {
            std::uint32_t(test_config.num_tiles),
            std::uint32_t(test_config.ublock_size_tiles),
        });

    ////////////////////////////////////////////////////////////////////////////
    //                      Stimulus Generation
    ////////////////////////////////////////////////////////////////////////////
    // Since we're testing compute threads' reconfiguration, it's not necessary
    // for input tensors to be filled with random values, only that one src reg
    // is in different format than the other. If thread reconfiguration is done
    // incorrectly or underlying API/LLK is broken, this will be shown in either
    // difference in output sizes or values.
    std::vector<std::uint32_t> src0_vec = create_constant_vector_of_bfp8(dram_buffer_size_bfp8b, in0_val, false);
    std::vector<std::uint32_t> src1_vec = create_constant_vector_of_bfloat16(dram_buffer_size_bfp16b, in1_val);
    std::vector<std::uint32_t> src2_vec = create_constant_vector_of_bfloat16(dram_buffer_size_bfp16b, in2_val);

    ////////////////////////////////////////////////////////////////////////////
    //                      Golden Generation
    ////////////////////////////////////////////////////////////////////////////
    auto input0 = unpack_bfp8_tiles_into_float_vec(src0_vec, true, false);
    auto input1 = unpack_uint32_vec_into_bfloat16_vec(src1_vec);
    auto input2 = unpack_uint32_vec_into_bfloat16_vec(src2_vec);

    // Intermediate result stored in temp_golden should be represented in
    // 19 bits since that's the width of srcA/B/FPU. This is why it's
    // float32 in golden. As for golden1, it should be Bfp8_b in the end,
    // but since there's no available conversion from Float16_b to Bfp8_b,
    // it remains in float and is then converted to Bfp8_b.
    std::vector<float> temp_golden(input1.size());

    // It's tricky to make a variable-type vector, so create two for each case
    // of fp32_dest_acc_en, fp32 when true, fp16 when false
    std::vector<float> golden0_fp32(input1.size());
    std::vector<bfloat16> golden0_bfp16(input1.size());
    // This vector will hold unpacked Bfp8 result:
    std::vector<float> golden1(input1.size());
    // This vector will hold packed fp16_b/fp32 result:
    std::vector<std::uint32_t> packed_golden0(input1.size());
    for (auto i = 0; i < temp_golden.size(); i++) {
        // Do temp = SrcA + SrcB:
        temp_golden[i] = static_cast<float>(input1[i]) + static_cast<float>(bfloat16(input0[i]));
        // Do temp + DST, store in out0 vector depending on fp32_dest_acc_en:
        if (test_config.fp32_dest_acc_en) {
            golden0_fp32[i] = temp_golden[i] + static_cast<float>(input2[i]);
        } else {
            golden0_bfp16[i] = bfloat16(temp_golden[i] + static_cast<float>(input2[i]));
        }
        // Do out1 = temp + DST:
        golden1[i] = static_cast<float>(bfloat16(temp_golden[i] + static_cast<float>(input2[i])));
        // Do out0[bfp16] = temp + L1, this makes sense only if not fp32_dest_acc_en:
        if (test_config.l1_acc && !test_config.fp32_dest_acc_en) {
            golden0_bfp16[i] = bfloat16(static_cast<float>(golden0_bfp16[i]) + out0_result_old);
        } else {
            out0_result_old = static_cast<float>(golden0_bfp16[i]);
        }
        // Cast float32 to "packed "uint32 out0 vector if fp32_dest_acc_en:
        if (test_config.fp32_dest_acc_en) {
            packed_golden0[i] = std::bit_cast<std::uint32_t>(golden0_fp32[i]);
        }
    }
    // Pack out0 vector if not fp32_dest_acc_en:
    if (!test_config.fp32_dest_acc_en) {
        packed_golden0 = pack_vector<std::uint32_t, bfloat16>(golden0_bfp16);
    }
    // Pack out1 vector:
    std::vector<std::uint32_t> packed_golden1 = pack_as_bfp8_tiles(ttsl::make_const_span(golden1), true, false);

    // ////////////////////////////////////////////////////////////////////////////
    // //                      Compile and Execute Application
    // ////////////////////////////////////////////////////////////////////////////
    distributed::EnqueueWriteMeshBuffer(cq, input0_dram_buffer, src0_vec, /*blocking=*/true);
    distributed::EnqueueWriteMeshBuffer(cq, input1_dram_buffer, src1_vec, /*blocking=*/true);
    distributed::EnqueueWriteMeshBuffer(cq, input2_dram_buffer, src2_vec, /*blocking=*/true);

    static constexpr std::uint32_t k_input0_dram_bank_id = 0;
    static constexpr std::uint32_t k_input1_dram_bank_id = 0;
    static constexpr std::uint32_t k_input2_dram_bank_id = 0;
    static constexpr std::uint32_t k_output0_dram_bank_id = 0;
    static constexpr std::uint32_t k_output1_dram_bank_id = 0;

    tt_metal::SetRuntimeArgs(
        program_,
        reader_kernel,
        core,
        {
            (std::uint32_t)input0_dram_byte_address,
            k_input0_dram_bank_id,  // dram bank id
            (std::uint32_t)input1_dram_byte_address,
            k_input1_dram_bank_id,
            (std::uint32_t)test_config.num_tiles,
            (std::uint32_t)input2_dram_byte_address,
            k_input2_dram_bank_id,
        });
    tt_metal::SetRuntimeArgs(
        program_,
        writer_kernel,
        core,
        {
            (std::uint32_t)output0_dram_byte_address,
            k_output0_dram_bank_id,
            (std::uint32_t)out0_id,
            (std::uint32_t)output1_dram_byte_address,
            k_output1_dram_bank_id,
            (std::uint32_t)out1_id,
            (std::uint32_t)test_config.num_tiles,
            (std::uint32_t)test_config.ublock_size_tiles,
        });

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    // ////////////////////////////////////////////////////////////////////////////
    // //                      Comparison Checking
    // ////////////////////////////////////////////////////////////////////////////
    std::vector<std::uint32_t> dest0_buffer_data(src1_vec.size());
    std::vector<std::uint32_t> dest1_buffer_data(src0_vec.size());
    distributed::EnqueueReadMeshBuffer(cq, dest0_buffer_data, output0_dram_buffer, /*blocking=*/true);
    distributed::EnqueueReadMeshBuffer(cq, dest1_buffer_data, output1_dram_buffer, /*blocking=*/true);

    pass &= is_close_packed_vectors<bfloat16, std::uint32_t>(
        dest0_buffer_data, packed_golden0, [&](const bfloat16& a, const bfloat16& b) {
            return is_close(a, b, 0.0155f);
        });
    pass &= is_close_packed_vectors<bfloat16, std::uint32_t>(
        dest1_buffer_data, packed_golden1, [&](const bfloat16& a, const bfloat16& b) {
            return is_close(a, b, 0.0155);
        });

    return pass;
}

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

/// Quasar version of single_core_reconfig over the 2.0 host API (reconfig_2_0.cpp). Quasar has no Bfp8_b, so in0
/// and out1 use MxFp8P instead; like Bfp8_b it unpacks to Float16_b, so SrcA/SrcB still differ in L1 format.
bool single_core_reconfig_quasar(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const ReconfigConfig& test_config) {
    constexpr tt::DataFormat mx_format = tt::DataFormat::MxFp8P;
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
        .hw_config = dm_hw_config,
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

    ProgramSpec spec{
        .name = "tile_copy_reconfig_quasar",
        .kernels =
            {reader_spec, make_writer_spec(WRITER0, OUT0_DFB), make_writer_spec(WRITER1, OUT1_DFB), compute_spec},
        .dataflow_buffers =
            {make_dfb(IN0_DFB, mx_tile_size, mx_format),
             make_dfb(IN1_DFB, bf16_tile_size, tt::DataFormat::Float16_b),
             make_dfb(IN2_DFB, bf16_tile_size, tt::DataFormat::Float16_b),
             make_dfb(OUT0_DFB, out0_tile_size, out0_format),
             make_dfb(OUT1_DFB, mx_tile_size, mx_format)},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {READER, WRITER0, WRITER1, COMPUTE},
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
    auto src0 =
        tt::test_utils::pack_as_mx_tiles(mx_format, ttsl::make_const_span(in0_floats), /*row_major_input=*/false);
    auto src1 = create_random_vector_of_bfloat16(num_tiles * bf16_tile_size, 4, /*seed=*/0x3002);
    auto src2 = create_random_vector_of_bfloat16(num_tiles * bf16_tile_size, 1, /*seed=*/0x3003);
    const auto in0 = tt::test_utils::mx_to_floats(mx_format, src0, /*row_major_output=*/false);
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
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER0,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out0_dram->address())},
                 {"bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER1,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out1_dram->address())},
                 {"bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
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
    const auto out1 = tt::test_utils::mx_to_floats(mx_format, out1_data, /*row_major_output=*/false);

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
                            if (this->arch_ == ARCH::QUASAR) {
                                ASSERT_TRUE(
                                    unit_tests::compute::reconfig::single_core_reconfig_quasar(device, test_config));
                            } else {
                                ASSERT_TRUE(unit_tests::compute::reconfig::single_core_reconfig(device, test_config));
                            }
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
            unit_tests::compute::reconfig::ReconfigConfig test_config = {
                .num_tiles = 1, .ublock_size_tiles = 1, .dst_full_sync_en = dst_full_sync_en};
            for (auto& device : this->devices_) {
                if (this->arch_ == ARCH::QUASAR) {
                    // The WH/BH runner's L1-acc golden depends on L1 left over from a previous run, so l1_acc is
                    // only set for the Quasar runner, which seeds the output entry itself.
                    test_config.l1_acc = l1_acc;
                    ASSERT_TRUE(unit_tests::compute::reconfig::single_core_reconfig_quasar(device, test_config));
                } else {
                    ASSERT_TRUE(unit_tests::compute::reconfig::single_core_reconfig(device, test_config));
                }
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
// Conditional reconfig_data_format_srca/srcb(old, new) where old and new differ in BOTH data format and tile
// geometry: the unpacker is configured for a Float16_b 32x32 CB (c_2), switched to a Float32 tiny-tile CB, and the
// payload is passed through to c_16 (a copy of c_0 for srcA; zeros in c_0 plus the payload in c_1 for srcB, so the
// reconfigured operand is the one carrying data). The reconfig must reprogram the face geometry as well as the
// format, so the output equals the input. Inputs are bf16-representable so the Tf32 source path carries them exactly.
// ============================================================================
namespace unit_tests::compute::reconfig {

enum class ReconfiguredSrc : std::uint8_t { A, B };

// The CB the unpacker starts configured for (c_2, never pushed) and the CB that carries the payload. A null tile
// is the full 32x32 tile.
struct ReconfigOperands {
    tt::DataFormat startup_format;
    const Tile* startup_tile;
    tt::DataFormat payload_format;
    const Tile* payload_tile;
};

// One-page CB of `fmt` on `core`; a null tile is the full 32x32 tile.
void add_single_page_cb(
    Program& program,
    CoreCoord core,
    tt::CBIndex cb,
    tt::DataFormat fmt,
    std::uint32_t page_size,
    const Tile* cb_tile) {
    CircularBufferConfig config = CircularBufferConfig(page_size, {{cb, fmt}}).set_page_size(cb, page_size);
    if (cb_tile != nullptr) {
        config.set_tile_dims(cb, *cb_tile);
    }
    CreateCircularBuffer(program, core, config);
}

std::vector<std::uint32_t> run_reconfig_format_and_geometry(
    distributed::MeshDevice& mesh_device,
    ReconfiguredSrc src,
    const ReconfigOperands& ops,
    const std::vector<std::uint32_t>& src_vec,
    std::uint32_t num_tiles) {
    static constexpr std::uint32_t k_dram_bank_id = 0;
    Program program = CreateProgram(mesh_device);
    CoreCoord core = {0, 0};

    auto tile_bytes = [](tt::DataFormat fmt, const Tile* t) {
        return t != nullptr ? t->get_tile_size(fmt) : tt::tile_size(fmt);
    };
    const std::uint32_t payload_tile_size = tile_bytes(ops.payload_format, ops.payload_tile);
    const std::uint32_t startup_tile_size = tile_bytes(ops.startup_format, ops.startup_tile);
    const std::uint32_t buffer_size = num_tiles * payload_tile_size;

    auto make_dram_buffer = [&]() {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = buffer_size},
            {.page_size = buffer_size, .buffer_type = BufferType::DRAM},
            &mesh_device);
    };
    auto add_cb = [&](tt::CBIndex cb, tt::DataFormat fmt, std::uint32_t page_size, const Tile* cb_tile) {
        add_single_page_cb(program, core, cb, fmt, page_size, cb_tile);
    };

    const bool srcb = src == ReconfiguredSrc::B;
    auto src_buffer = make_dram_buffer();
    auto dst_buffer = make_dram_buffer();
    std::shared_ptr<distributed::MeshBuffer> zeros_buffer;

    add_cb(tt::CBIndex::c_0, ops.payload_format, payload_tile_size, ops.payload_tile);
    if (srcb) {
        zeros_buffer = make_dram_buffer();
        add_cb(tt::CBIndex::c_1, ops.payload_format, payload_tile_size, ops.payload_tile);
    }
    // Only configures the unpacker before the reconfig; never pushed.
    add_cb(tt::CBIndex::c_2, ops.startup_format, startup_tile_size, ops.startup_tile);
    add_cb(tt::CBIndex::c_16, ops.payload_format, payload_tile_size, ops.payload_tile);

    auto reader = CreateKernel(
        program,
        srcb ? "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp"
             : "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::map<std::string, std::string> defines;
    if (srcb) {
        defines["RECONFIG_SRCB"] = "1";
    }
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/reconfig_format_and_geometry.cpp",
        core,
        ComputeConfig{.fp32_dest_acc_en = true, .compile_args = {num_tiles}, .defines = defines});

    auto& cq = mesh_device.mesh_command_queue(0);
    distributed::EnqueueWriteMeshBuffer(cq, src_buffer, src_vec, /*blocking=*/true);
    if (srcb) {
        distributed::EnqueueWriteMeshBuffer(
            cq, zeros_buffer, std::vector<std::uint32_t>(src_vec.size(), 0), /*blocking=*/true);
        SetRuntimeArgs(
            program,
            reader,
            core,
            {zeros_buffer->address(), k_dram_bank_id, src_buffer->address(), k_dram_bank_id, num_tiles});
    } else {
        SetRuntimeArgs(program, reader, core, {src_buffer->address(), k_dram_bank_id, num_tiles});
    }
    SetRuntimeArgs(program, writer, core, {dst_buffer->address(), k_dram_bank_id, num_tiles});
    LaunchProgram(mesh_device, std::move(program));

    std::vector<std::uint32_t> result_vec;
    distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_buffer, /*blocking=*/true);
    return result_vec;
}

}  // namespace unit_tests::compute::reconfig

TEST_F(LLKMeshDeviceFixture, TensixReconfigFormatAndGeometry) {
    using unit_tests::compute::reconfig::ReconfigOperands;
    using unit_tests::compute::reconfig::ReconfiguredSrc;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "the Quasar binary unpack init supports full 32x32 tiles only, so the srcB variant cannot run";
    }
    constexpr std::uint32_t num_tiles = 4;
    constexpr std::uint32_t seed = 42;
    constexpr float value_range = 10.0f;
    constexpr std::uint32_t k_bf16_representable_mask = 0xFFFF0000u;
    auto run_both = [&](const ReconfigOperands& ops, const std::vector<std::uint32_t>& src_vec, const char* label) {
        for (const auto src : {ReconfiguredSrc::A, ReconfiguredSrc::B}) {
            for (auto& device : this->devices_) {
                auto result = unit_tests::compute::reconfig::run_reconfig_format_and_geometry(
                    *device, src, ops, src_vec, num_tiles);
                EXPECT_EQ(src_vec, result) << "src" << (src == ReconfiguredSrc::A ? "A" : "B") << ", " << label;
            }
        }
    };
    // Full Float16_b 32x32 -> tiny Float32. 8x32 changes the face size: without the geometry reprogramming both
    // 8x32 cases come out wrong, since the payload rides on the reconfigured operand, and an LLK-assert build stops
    // at the unpack-config check. 16x32 changes only the face count and passes either way; both 16x32 cases are
    // controls.
    for (const auto& shape : {std::array<std::uint32_t, 2>{16, 32}, std::array<std::uint32_t, 2>{8, 32}}) {
        const Tile tile(shape);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-value_range, value_range);
        std::vector<std::uint32_t> src_vec(num_tiles * tile.get_tile_hw());
        for (auto& word : src_vec) {
            word = std::bit_cast<std::uint32_t>(dist(rng)) & k_bf16_representable_mask;
        }
        const std::string label = "full -> tiny " + std::to_string(shape[0]) + "x" + std::to_string(shape[1]);
        run_both({tt::DataFormat::Float16_b, nullptr, tt::DataFormat::Float32, &tile}, src_vec, label.c_str());
    }
    // Tiny Float32 8x32 -> full Float16_b 32x32: the direction a matmul reload takes when it switches srcA from
    // a tiny partials CB back to a full-tile input. Two bf16 datums per word.
    {
        const Tile tiny({8, 32});
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-value_range, value_range);
        std::vector<std::uint32_t> src_vec(num_tiles * tt::constants::TILE_HW / 2);
        for (auto& word : src_vec) {
            const std::uint32_t lo = std::bit_cast<std::uint32_t>(dist(rng)) >> 16;
            const std::uint32_t hi = std::bit_cast<std::uint32_t>(dist(rng)) >> 16;
            word = (hi << 16) | lo;
        }
        run_both({tt::DataFormat::Float32, &tiny, tt::DataFormat::Float16_b, nullptr}, src_vec, "tiny 8x32 -> full");
    }
}

// ============================================================================
// Pack-side reconfig onto a Bfp8_b output CB whose tile is not the full 32x32 tile. The payload is copied
// c_0 -> DST -> c_16 and c_16 is decoded on the host. The inputs are non-zero integers in [-127, 127] with one
// |value| in [64, 127] per 16-datum row, so a Bfp8_b row (shared exponent, 7-bit mantissa) holds every datum
// exactly and the decoded output must equal the input bit-for-bit. A wrong exponent-section size moves the
// mantissa stream inside every tile, so the decode fails on the first tile.
// ============================================================================
namespace unit_tests::compute::reconfig {

enum class PackReconfigMode : std::uint8_t { OneArg, TwoArg, TwoArgPackInit, HwStartupOnly };

// Tiled-order payload: one anchor datum per 16-datum row keeps the shared exponent at 2^6.
std::vector<float> make_bfp8_exact_payload(std::uint32_t num_datums, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> small(1, 63);
    std::uniform_int_distribution<int> anchor(64, 127);
    std::uniform_int_distribution<int> sign(0, 1);
    std::vector<float> payload(num_datums);
    for (std::uint32_t i = 0; i < num_datums; ++i) {
        const int magnitude = (i % 16 == 0) ? anchor(rng) : small(rng);
        payload[i] = static_cast<float>(sign(rng) ? -magnitude : magnitude);
    }
    return payload;
}

// Copies num_tiles tiles of `payload` (Float16_b, out_tile shape) through DST into an `out_format` CB
// (Bfp8_b or Float16_b) of the same tile shape. OneArg: the packer is configured for the output CB and
// pack_reconfig_data_format(c_16) runs before the first pack. TwoArg: the packer is configured for an
// `out_format` startup CB of `startup_tile` (c_2, never written; a null tile is the full 32x32 tile) and
// pack_reconfig_data_format<true>(c_2, c_16) switches it. TwoArgPackInit: the same switch through the
// default <false> pack_reconfig_data_format(c_2, c_16) followed by an explicit pack_init(c_16). HwStartupOnly: the hw
// startup alone configures the packer for c_16 (control). Returns c_16 decoded to floats in tiled order.
std::vector<float> run_pack_reconfig_geometry(
    distributed::MeshDevice& mesh_device,
    PackReconfigMode mode,
    tt::DataFormat out_format,
    const Tile& out_tile,
    const std::vector<float>& payload,
    std::uint32_t num_tiles,
    const Tile* startup_tile = nullptr) {
    static constexpr std::uint32_t k_dram_bank_id = 0;
    Program program = CreateProgram();
    CoreCoord core = {0, 0};

    const std::uint32_t in_tile_size = out_tile.get_tile_size(tt::DataFormat::Float16_b);
    const std::uint32_t out_tile_size = out_tile.get_tile_size(out_format);
    if (payload.size() != num_tiles * out_tile.get_tile_hw()) {
        throw std::invalid_argument("payload must hold num_tiles tiles");
    }

    auto src_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_tiles * in_tile_size},
        {.page_size = num_tiles * in_tile_size, .buffer_type = BufferType::DRAM},
        &mesh_device);
    auto dst_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_tiles * out_tile_size},
        {.page_size = num_tiles * out_tile_size, .buffer_type = BufferType::DRAM},
        &mesh_device);

    auto add_cb = [&](tt::CBIndex cb, tt::DataFormat fmt, std::uint32_t page_size, const Tile* cb_tile) {
        add_single_page_cb(program, core, cb, fmt, page_size, cb_tile);
    };
    add_cb(tt::CBIndex::c_0, tt::DataFormat::Float16_b, in_tile_size, &out_tile);
    std::map<std::string, std::string> defines;
    if (mode == PackReconfigMode::TwoArg || mode == PackReconfigMode::TwoArgPackInit) {
        // Startup output: only ever configured, never packed to.
        const std::uint32_t startup_tile_size =
            startup_tile != nullptr ? startup_tile->get_tile_size(out_format) : tt::tile_size(out_format);
        add_cb(tt::CBIndex::c_2, out_format, startup_tile_size, startup_tile);
        defines[mode == PackReconfigMode::TwoArg ? "PACK_RECONFIG_TWO_ARG" : "PACK_RECONFIG_TWO_ARG_PACK_INIT"] = "1";
    } else if (mode == PackReconfigMode::HwStartupOnly) {
        defines["PACK_HW_STARTUP_ONLY"] = "1";
    }
    add_cb(tt::CBIndex::c_16, out_format, out_tile_size, &out_tile);

    auto reader = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/reconfig_pack_bfp_geometry.cpp",
        core,
        ComputeConfig{.compile_args = {num_tiles}, .defines = defines});

    // Two bf16 datums per word, tiled order; every payload value is bf16-exact.
    const std::vector<std::uint32_t> src_vec =
        pack_vector<std::uint32_t, bfloat16>(std::vector<bfloat16>(payload.begin(), payload.end()));

    auto& cq = mesh_device.mesh_command_queue();
    distributed::EnqueueWriteMeshBuffer(cq, src_buffer, src_vec, /*blocking=*/true);
    SetRuntimeArgs(program, reader, core, {src_buffer->address(), k_dram_bank_id, num_tiles});
    SetRuntimeArgs(program, writer, core, {dst_buffer->address(), k_dram_bank_id, num_tiles});
    LaunchProgram(mesh_device, std::move(program));

    std::vector<std::uint32_t> result_vec;
    distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_buffer, /*blocking=*/true);
    if (out_format == tt::DataFormat::Float16_b) {
        const auto datums = unpack_vector<bfloat16, std::uint32_t>(result_vec);
        return std::vector<float>(datums.begin(), datums.end());
    }
    return unpack_bfp8_tiles_into_float_vec(result_vec, /*row_major_output=*/false, /*is_exp_a=*/false, out_tile);
}

}  // namespace unit_tests::compute::reconfig

// Unconditional pack_reconfig_data_format(c_16) onto a Bfp8_b CB of two faces whose height is below the
// full tile: the exponent section is one 16-byte chunk when the faces are shorter than 16 rows (8x32:
// 16 exponent bytes) and one chunk per face when they are full height (16x32: 32 exponent bytes), so the
// flag that selects the single chunk must follow the face height, not the tile height.
TEST_F(LLKMeshDeviceFixture, TensixPackReconfigBfpPartialFace) {
    using unit_tests::compute::reconfig::PackReconfigMode;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar programs the packer geometry from buffer descriptors at op init";
    }
    constexpr std::uint32_t num_tiles = 4;
    for (const auto& shape : {std::array<std::uint32_t, 2>{8, 32}, std::array<std::uint32_t, 2>{16, 32}}) {
        const Tile out_tile(shape);
        const auto payload = unit_tests::compute::reconfig::make_bfp8_exact_payload(
            num_tiles * out_tile.get_tile_hw() /*num_datums*/, /*seed=*/42);
        for (auto& device : this->devices_) {
            const auto result = unit_tests::compute::reconfig::run_pack_reconfig_geometry(
                *device, PackReconfigMode::OneArg, tt::DataFormat::Bfp8_b, out_tile, payload, num_tiles);
            EXPECT_EQ(payload, result) << shape[0] << "x" << shape[1];
        }
    }
}

// Conditional pack_reconfig_data_format<true>(c_2, c_16) from a Bfp8_b 32x32 CB (four faces) to a Bfp8_b
// 16x32 CB (two full-height faces): same format, face height and tile width, so only the face-count term
// of the geometry compare fires; the exponent section must shrink from four chunks to two.
TEST_F(LLKMeshDeviceFixture, TensixPackReconfigBfpFaceCount) {
    using unit_tests::compute::reconfig::PackReconfigMode;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar programs the packer geometry from buffer descriptors at op init";
    }
    constexpr std::uint32_t num_tiles = 4;
    const Tile out_tile({16, 32});
    const auto payload = unit_tests::compute::reconfig::make_bfp8_exact_payload(
        num_tiles * out_tile.get_tile_hw() /*num_datums*/, /*seed=*/43);
    for (auto& device : this->devices_) {
        const auto result = unit_tests::compute::reconfig::run_pack_reconfig_geometry(
            *device, PackReconfigMode::TwoArg, tt::DataFormat::Bfp8_b, out_tile, payload, num_tiles);
        EXPECT_EQ(payload, result);
    }
}

// Same-format Float16_b geometry switches through the conditional reconfig, 32x32 -> 8x32 (face height and
// count) and 32x32 -> 32x16 (face count and tile width), with is_tile_dim_reconfig_en and with the default
// <false> reconfig followed by an explicit pack_init. A non-block-float output has no exponent section, so the
// reconfig the geometry change now triggers must leave the packer correct for the new tile.
TEST_F(LLKMeshDeviceFixture, TensixPackReconfigFloat16bGeometry) {
    using unit_tests::compute::reconfig::PackReconfigMode;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar programs the packer geometry from buffer descriptors at op init";
    }
    constexpr std::uint32_t num_tiles = 4;
    for (const auto& shape : {std::array<std::uint32_t, 2>{8, 32}, std::array<std::uint32_t, 2>{32, 16}}) {
        const Tile out_tile(shape);
        const auto payload = unit_tests::compute::reconfig::make_bfp8_exact_payload(
            num_tiles * out_tile.get_tile_hw() /*num_datums*/, /*seed=*/47);
        for (const auto mode : {PackReconfigMode::TwoArg, PackReconfigMode::TwoArgPackInit}) {
            for (auto& device : this->devices_) {
                const auto result = unit_tests::compute::reconfig::run_pack_reconfig_geometry(
                    *device, mode, tt::DataFormat::Float16_b, out_tile, payload, num_tiles);
                EXPECT_EQ(payload, result)
                    << "32x32 -> " << shape[0] << "x" << shape[1]
                    << (mode == PackReconfigMode::TwoArg ? " <true>" : " default <false> + explicit pack_init");
            }
        }
    }
}

// Conditional pack_reconfig_data_format<true>(c_2, c_16) from a Bfp8_b 8x32 CB to a Bfp8_b 16x32 CB: same
// format, same face count (two) and tile width, different face height, so only the face-height term of the
// geometry compare fires; the exponent section must grow from the one chunk of the 8-row faces to two.
TEST_F(LLKMeshDeviceFixture, TensixPackReconfigBfpFaceHeight) {
    using unit_tests::compute::reconfig::PackReconfigMode;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar programs the packer geometry from buffer descriptors at op init";
    }
    constexpr std::uint32_t num_tiles = 4;
    const Tile startup_tile({8, 32});
    const Tile out_tile({16, 32});
    const auto payload = unit_tests::compute::reconfig::make_bfp8_exact_payload(
        num_tiles * out_tile.get_tile_hw() /*num_datums*/, /*seed=*/45);
    for (auto& device : this->devices_) {
        const auto result = unit_tests::compute::reconfig::run_pack_reconfig_geometry(
            *device, PackReconfigMode::TwoArg, tt::DataFormat::Bfp8_b, out_tile, payload, num_tiles, &startup_tile);
        EXPECT_EQ(payload, result);
    }
}

// Conditional pack_reconfig_data_format<true>(c_2, c_16) from a Bfp8_b 16x32 CB to a Bfp8_b 32x16 CB: same
// format, same face height (16) and face count (two); only the tile width / narrow-tile flag differs. Both
// tiles use two exponent chunks after hw startup. With the sanitizer enabled, this checks that the
// reconfiguration updates its tile-shape state before the new output's pack init and execution.
TEST_F(LLKMeshDeviceFixture, TensixPackReconfigBfpNarrowTile) {
    using unit_tests::compute::reconfig::PackReconfigMode;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar programs the packer geometry from buffer descriptors at op init";
    }
    constexpr std::uint32_t num_tiles = 4;
    const Tile startup_tile({16, 32});
    const Tile out_tile({32, 16});
    const auto payload = unit_tests::compute::reconfig::make_bfp8_exact_payload(
        num_tiles * out_tile.get_tile_hw() /*num_datums*/, /*seed=*/46);
    for (auto& device : this->devices_) {
        const auto result = unit_tests::compute::reconfig::run_pack_reconfig_geometry(
            *device, PackReconfigMode::TwoArg, tt::DataFormat::Bfp8_b, out_tile, payload, num_tiles, &startup_tile);
        EXPECT_EQ(payload, result);
    }
}

// The hw startup alone, no reconfig: 8x32 (one exponent chunk for two 8-row faces), 16x32 (one chunk per
// full-height face: hw_configure must follow the face height, not the CB's tile-height partial_face flag)
// and 32x16 (one chunk per full-height face).
TEST_F(LLKMeshDeviceFixture, TensixPackHwStartupBfp) {
    using unit_tests::compute::reconfig::PackReconfigMode;
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar programs the packer geometry from buffer descriptors at op init";
    }
    constexpr std::uint32_t num_tiles = 4;
    for (const auto& shape :
         {std::array<std::uint32_t, 2>{8, 32},
          std::array<std::uint32_t, 2>{16, 32},
          std::array<std::uint32_t, 2>{32, 16}}) {
        const Tile out_tile(shape);
        const auto payload = unit_tests::compute::reconfig::make_bfp8_exact_payload(
            num_tiles * out_tile.get_tile_hw() /*num_datums*/, /*seed=*/44);
        for (auto& device : this->devices_) {
            const auto result = unit_tests::compute::reconfig::run_pack_reconfig_geometry(
                *device, PackReconfigMode::HwStartupOnly, tt::DataFormat::Bfp8_b, out_tile, payload, num_tiles);
            EXPECT_EQ(payload, result) << shape[0] << "x" << shape[1];
        }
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
