// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <functional>
#include <random>
#include <map>
#include <memory>
#include <ostream>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/float8_utils.hpp"
#include "tt_metal/test_utils/int8.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/print_helpers.hpp"
#include "tt_metal/test_utils/stimulus.hpp"

namespace tt::tt_metal {

using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;

namespace unit_tests::compute::matmul {

std::vector<int8_t> generate_uniform_int8(size_t num_elements, int8_t min, int8_t max, uint32_t seed = 0) {
    std::vector<int8_t> random_array(num_elements);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<int16_t> distrib(min, max);

    for (size_t i = 0; i < num_elements; i++) {
        random_array[i] = static_cast<int8_t>(distrib(gen));
    }

    return random_array;
}

void convert_to_sign_mag(std::vector<int8_t>& vec) {
    for (signed char & i : vec) {
        int8_t temp = i;
        if (temp < 0) {
            if (temp == -128) {
                temp = -127;
            }
            temp = (~temp) + 1;
            temp = temp | 0x80;
            i = temp;
        }
    }
}

// in0 x in1 for one 32x32 int8 tile in face-major order, unclamped.
std::vector<int32_t> golden_single_tile_matmul_int8(
    const std::vector<int8_t>& input_0, const std::vector<int8_t>& input_1) {
    std::vector<int32_t> golden(32 * 32, 0);
    for (int x = 0; x < 32; x++) {
        for (int y = 0; y < 32; y++) {
            for (int z = 0; z < 32; z++) {
                golden[byte_tile_face_major_index(x, y)] += (int32_t)input_0[byte_tile_face_major_index(z, y)] *
                                                            (int32_t)input_1[byte_tile_face_major_index(x, z)];
            }
        }
    }
    return golden;
}

bool single_tile_matmul_int8(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    bool pass = true;

    CoreCoord core(0, 0);
    const uint32_t in0_cb_index = 0;
    const uint32_t in1_cb_index = 1;
    const uint32_t out_cb_index = 16;
    const size_t tile_size = 1 * 1 * 32 * 32;
    const size_t byte_size = 1 * tile_size;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    auto local_buffer_config =
        distributed::DeviceLocalBufferConfig{.page_size = tile_size, .buffer_type = BufferType::DRAM, .bottom_up = false};
    auto distributed_buffer_config = distributed::ShardedBufferConfig{
        .global_size = tile_size,
        .global_buffer_shape = {32, 32},
        .shard_shape = {32, 32},
        .shard_orientation = ShardOrientation::ROW_MAJOR};

    workload.add_program(device_range, tt_metal::CreateProgram(*mesh_device));
    auto& program = workload.get_programs().at(device_range);

    auto input0_dram_buffer =
        distributed::MeshBuffer::create(distributed_buffer_config, local_buffer_config, mesh_device.get());
    const uint32_t in0_dram_addr = input0_dram_buffer->address();
    auto input1_dram_buffer =
        distributed::MeshBuffer::create(distributed_buffer_config, local_buffer_config, mesh_device.get());
    const uint32_t in1_dram_addr = input1_dram_buffer->address();
    auto output_dram_buffer =
        distributed::MeshBuffer::create(distributed_buffer_config, local_buffer_config, mesh_device.get());
    const uint32_t out_dram_addr = output_dram_buffer->address();

    tt_metal::CircularBufferConfig l1_input0_cb_config =
        tt_metal::CircularBufferConfig(byte_size, {{in0_cb_index, tt::DataFormat::Int8}})
            .set_page_size(in0_cb_index, byte_size);
    tt_metal::CreateCircularBuffer(program, core, l1_input0_cb_config);

    tt_metal::CircularBufferConfig l1_input1_cb_config =
        tt_metal::CircularBufferConfig(byte_size, {{in1_cb_index, tt::DataFormat::Int8}})
            .set_page_size(in1_cb_index, byte_size);
    tt_metal::CreateCircularBuffer(program, core, l1_input1_cb_config);

    tt_metal::CircularBufferConfig l1_output_cb_config =
        tt_metal::CircularBufferConfig(byte_size, {{out_cb_index, tt::DataFormat::Int8}})
            .set_page_size(out_cb_index, byte_size);
    tt_metal::CreateCircularBuffer(program, core, l1_output_cb_config);

    auto reader_kernel = tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/reader_binary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt_metal::NOC::RISCV_1_default,
            .compile_args = {in0_cb_index, in1_cb_index}});

    auto writer_kernel = tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/writer_unary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .compile_args = {out_cb_index}});

    tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/single_tile_compute.cpp",
        core,
        tt_metal::ComputeConfig{.fp32_dest_acc_en = true, .compile_args = {in0_cb_index, in1_cb_index, out_cb_index}});

    ////////////////////////////////////////////////////////////////////////////
    //                      Stimulus Generation
    ////////////////////////////////////////////////////////////////////////////
    int8_t min = -5, max = 5;
    std::vector<int8_t> input_0 = generate_uniform_int8(tile_size, min, max, 0 /*seed*/);
    std::vector<int8_t> input_1 = generate_uniform_int8(tile_size, min, max, 1 /*different seed*/);

    ////////////////////////////////////////////////////////////////////////////
    //                      Golden Generation
    ////////////////////////////////////////////////////////////////////////////
    std::vector<int32_t> golden_output_int32 = golden_single_tile_matmul_int8(input_0, input_1);
    std::vector<int8_t> golden_output(tile_size, 0);
    // clamping to int8
    for (int i = 0; i < 1024; i++) {
        if (golden_output_int32[i] > 127) {
            golden_output_int32[i] = 127;
        } else if (golden_output_int32[i] < -127) {
            golden_output_int32[i] = -127;
        }
        golden_output[i] = static_cast<int8_t>(golden_output_int32[i]);
    }
    convert_to_sign_mag(golden_output);

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////

    convert_to_sign_mag(input_0);
    distributed::EnqueueWriteMeshBuffer(cq, input0_dram_buffer, input_0);
    convert_to_sign_mag(input_1);
    distributed::EnqueueWriteMeshBuffer(cq, input1_dram_buffer, input_1);

    tt_metal::SetRuntimeArgs(
        program,
        reader_kernel,
        core,
        {
            (uint32_t)in0_dram_addr,
            (uint32_t)0,  // in_0 dram bank id
            (uint32_t)in1_dram_addr,
            (uint32_t)0,
            (uint32_t)1,  // num_tiles
        });
    tt_metal::SetRuntimeArgs(
        program,
        writer_kernel,
        core,
        {
            (uint32_t)out_dram_addr,
            (uint32_t)0,
            (uint32_t)1,  // num_tiles
        });

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    ////////////////////////////////////////////////////////////////////////////
    //                      Comparison Checking
    ////////////////////////////////////////////////////////////////////////////
    std::vector<int8_t> dest_buffer_data;
    distributed::EnqueueReadMeshBuffer(cq, dest_buffer_data, output_dram_buffer);
    pass = dest_buffer_data == golden_output;

    for (int i = 0; i < 1024; i++) {
        if (dest_buffer_data[i] != golden_output[i]) {
            std::cout << "element " << i << ": " << (uint32_t)dest_buffer_data[i] << " vs. "
                      << (uint32_t)golden_output[i] << " \n";
        }
    }

    return pass;
}

// Quasar port of single_tile_matmul_int8 on the Quasar kernel API, with an Int32 output as tt-llk's Quasar int8 matmul
// tests use. Each fidelity phase multiplies int8 operands in full, so the LLK must program LoFi for them whatever
// fidelity the kernel asks for.
bool single_tile_matmul_int8_quasar(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, MathFidelity fidelity) {
    constexpr uint32_t tile_size = 32 * 32;  // one byte per Int8 datum
    int8_t min = -5, max = 5;
    std::vector<int8_t> input_0 = generate_uniform_int8(tile_size, min, max, 0 /*seed*/);
    std::vector<int8_t> input_1 = generate_uniform_int8(tile_size, min, max, 1 /*different seed*/);
    std::vector<int32_t> golden_int32 = golden_single_tile_matmul_int8(input_0, input_1);
    std::vector<uint32_t> golden_output(golden_int32.size());
    std::transform(golden_int32.begin(), golden_int32.end(), golden_output.begin(), int32_to_sign_mag_word);
    convert_to_sign_mag(input_0);
    convert_to_sign_mag(input_1);

    auto input = [](const std::vector<int8_t>& data, const char* accessor) {
        return llk::single_node_dfb::Input{
            .data = pack_vector<uint32_t>(data),
            .format = tt::DataFormat::Int8,
            .num_tiles = 1,
            .accessor = accessor,
            .num_entries = 1};
    };
    std::vector<uint32_t> dest_buffer_data = llk::single_node_dfb::run(
        *mesh_device,
        {.name = "matmul_int8",
         .inputs = {input(input_0, "in0"), input(input_1, "in1")},
         .output = {.format = tt::DataFormat::Int32, .num_tiles = 1, .accessor = "out", .num_entries = 1},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_single_tile_quasar.cpp",
         .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = fidelity, .enable_32_bit_dest = true}});

    size_t mismatches = 0;
    for (size_t i = 0; i < tile_size; i++) {
        if (dest_buffer_data[i] != golden_output[i] && mismatches++ < 8) {
            log_info(tt::LogTest, "element {}: {} vs. golden {}", i, dest_buffer_data[i], golden_output[i]);
        }
    }
    return mismatches == 0;
}

// in0 + in1 for one 32x32 int8 tile, element by element (the inputs and the output share the face-major order).
std::vector<int32_t> golden_single_tile_add_int8(
    const std::vector<int8_t>& input_0, const std::vector<int8_t>& input_1) {
    std::vector<int32_t> golden(input_0.size());
    std::transform(input_0.begin(), input_0.end(), input_1.begin(), golden.begin(), [](int8_t a, int8_t b) {
        return static_cast<int32_t>(a) + static_cast<int32_t>(b);
    });
    return golden;
}

// Quasar, 32-bit Dest, in a kernel that unpacks to Dest: an Int8 FPU op (matmul or eltwise add), a Float16_b copy on
// the SrcA route, then the same op again (see the kernels). The copy init sets unpacker 1 to Float16_b, so the second
// op's init must give unpacker 1 the format of the Int8 operand it feeds to SrcB. Expected: both results are exact.
bool single_tile_int8_op_around_bf16_copy_quasar(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const char* name,
    const char* compute_kernel,
    const std::function<std::vector<int32_t>(const std::vector<int8_t>&, const std::vector<int8_t>&)>& golden_op) {
    constexpr uint32_t tile_size = 32 * 32;
    int8_t min = -5, max = 5;
    std::vector<int8_t> input_0 = generate_uniform_int8(tile_size, min, max, 0 /*seed*/);
    std::vector<int8_t> input_1 = generate_uniform_int8(tile_size, min, max, 1 /*different seed*/);
    std::vector<int32_t> golden_int32 = golden_op(input_0, input_1);
    std::vector<uint32_t> golden_one(golden_int32.size());
    std::transform(golden_int32.begin(), golden_int32.end(), golden_one.begin(), int32_to_sign_mag_word);
    std::vector<uint32_t> golden_output = golden_one;  // DST[0], then DST[2]
    golden_output.insert(golden_output.end(), golden_one.begin(), golden_one.end());
    convert_to_sign_mag(input_0);
    convert_to_sign_mag(input_1);

    // The copied tile is not packed; any Float16_b values do.
    std::vector<uint32_t> bf16_tile(tile_size / 2, pack_two_bfloat16_into_uint32({bfloat16(1.5f), bfloat16(-2.0f)}));

    auto int8_input = [](const std::vector<int8_t>& data, const char* accessor) {
        return llk::single_node_dfb::Input{
            .data = pack_vector<uint32_t>(data),
            .format = tt::DataFormat::Int8,
            .num_tiles = 1,
            .accessor = accessor,
            .num_entries = 1};
    };
    // The harness names the DFB of input i "in<i>_dfb". The Float16_b input (in2) is in the to-Dest mode, so the
    // kernel unpacks to Dest (UnpackToDestEn); on a 32-bit Dest it still takes the SrcA route.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes = {
        {DFBSpecName{"in2_dfb"}, tt::tt_metal::UnpackMode::UnpackToDest}};
    std::vector<uint32_t> dest_buffer_data = llk::single_node_dfb::run(
        *mesh_device,
        {.name = name,
         .inputs =
             {int8_input(input_0, "in0"),
              int8_input(input_1, "in1"),
              {.data = bf16_tile,
               .format = tt::DataFormat::Float16_b,
               .num_tiles = 1,
               .accessor = "bf16_in",
               .num_entries = 1}},
         .output = {.format = tt::DataFormat::Int32, .num_tiles = 2, .accessor = "out", .num_entries = 2},
         .compute_kernel = compute_kernel,
         .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = true, .unpack_modes = unpack_modes}});

    if (dest_buffer_data.size() != golden_output.size()) {
        log_error(tt::LogTest, "size mismatch: device {} vs. golden {}", dest_buffer_data.size(), golden_output.size());
        return false;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < golden_output.size(); i++) {
        if (dest_buffer_data[i] != golden_output[i] && mismatches++ < 8) {
            log_info(
                tt::LogTest,
                "DST[{}] element {}: {} vs. golden {}",
                i < tile_size ? 0 : 2,
                i % tile_size,
                dest_buffer_data[i],
                golden_output[i]);
        }
    }
    if (mismatches != 0) {
        log_error(tt::LogTest, "Total mismatches: {}/{}", mismatches, golden_output.size());
    }
    return mismatches == 0;
}

}  // namespace unit_tests::compute::matmul

TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreSingleTileComputeMatmulInt8) {
    if (this->arch_ == ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar runs QuasarMatmulInt8/LLKQuasarMatmulInt8Fixture instead";
    }
    ASSERT_TRUE(unit_tests::compute::matmul::single_tile_matmul_int8(this->devices_.at(0)));
}

class LLKQuasarMatmulInt8Fixture : public LLKQuasarMeshDeviceSingleCardFixture,
                                   public testing::WithParamInterface<MathFidelity> {};

TEST_P(LLKQuasarMatmulInt8Fixture, TensixTestSingleCoreSingleTileComputeMatmulInt8) {
    ASSERT_TRUE(unit_tests::compute::matmul::single_tile_matmul_int8_quasar(this->devices_.at(0), GetParam()));
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixTestMatmulInt8AroundBf16CopyOn32BitDest) {
    ASSERT_TRUE(unit_tests::compute::matmul::single_tile_int8_op_around_bf16_copy_quasar(
        this->devices_.at(0),
        "matmul_int8_around_bf16_copy",
        "tests/tt_metal/tt_metal/test_kernels/compute/matmul_int8_around_bf16_copy_quasar.cpp",
        unit_tests::compute::matmul::golden_single_tile_matmul_int8));
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixTestEltwiseAddInt8AroundBf16CopyOn32BitDest) {
    ASSERT_TRUE(unit_tests::compute::matmul::single_tile_int8_op_around_bf16_copy_quasar(
        this->devices_.at(0),
        "eltwise_add_int8_around_bf16_copy",
        "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_add_int8_around_bf16_copy_quasar.cpp",
        unit_tests::compute::matmul::golden_single_tile_add_int8));
}

INSTANTIATE_TEST_SUITE_P(
    QuasarMatmulInt8,
    LLKQuasarMatmulInt8Fixture,
    testing::Values(MathFidelity::LoFi, MathFidelity::HiFi4),
    [](const testing::TestParamInfo<MathFidelity>& info) {
        return info.param == MathFidelity::LoFi ? "LoFi" : "HiFi4";
    });

}  // namespace tt::tt_metal
