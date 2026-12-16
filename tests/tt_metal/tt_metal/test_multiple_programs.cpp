// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_metal/test_utils/deprecated/tensor.hpp"

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_multiple_programs_ns {

struct BinaryOpType {
    enum Enum { ADD = 0, SUB = 1, MUL = 2 };
};

std::map<std::string, std::string> get_defines(BinaryOpType::Enum op_type) {
    std::map<std::string, std::string> defines;
    std::string op_name, op_binary_type;
    switch (op_type) {
        case BinaryOpType::ADD:
            op_name = "add_tiles";
            op_binary_type = "EltwiseBinaryType::ELWADD";
            break;
        case BinaryOpType::SUB:
            op_name = "sub_tiles";
            op_binary_type = "EltwiseBinaryType::ELWSUB";
            break;
        case BinaryOpType::MUL:
            op_name = "mul_tiles";
            op_binary_type = "EltwiseBinaryType::ELWMUL";
            break;
        default: TT_THROW("Undefined op type");
    }
    defines["ELTWISE_OP"] = op_name;
    defines["ELTWISE_OP_TYPE"] = op_binary_type;
    return defines;
}

const DFBSpecName IN0_DFB{"in0_dfb"};
const DFBSpecName IN1_DFB{"in1_dfb"};
const DFBSpecName IN2_DFB{"in2_dfb"};
const DFBSpecName OUT_DFB{"out_dfb"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and only needs
// the DFB implicit sync off because the kernels use explicit reserve/push/wait/pop.
DataMovementHardwareConfig make_dm_config(tt::ARCH arch, DataMovementProcessor processor, NOC noc) {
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

DataflowBufferSpec make_dfb_spec(const DFBSpecName& name, uint32_t num_entries, uint32_t single_tile_size) {
    return DataflowBufferSpec{
        .unique_id = name,
        .entry_size = single_tile_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
}

KernelSpec::DFBBinding make_dfb_binding(const DFBSpecName& name, const char* accessor, DFBEndpointType endpoint) {
    return KernelSpec::DFBBinding{
        .dfb_spec_name = name,
        .accessor_name = accessor,
        .endpoint_type = endpoint,
        .access_pattern = DFBAccessPattern::STRIDED,
    };
}

// Program one: eltwise binary add. Reader -> compute -> writer.
Program setup_program_one(distributed::MeshDevice& mesh_device, const NodeCoord& node, uint32_t single_tile_size) {
    const auto arch = mesh_device.arch();
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;

    // The eltwise binary kernel always declares an in2 accessor, so in2 is bound (unused) on both ends.
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {make_dfb_binding(IN0_DFB, "in0", PRODUCER),
             make_dfb_binding(IN1_DFB, "in1", PRODUCER),
             make_dfb_binding(IN2_DFB, "in2", PRODUCER)},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec::CompilerOptions::Defines binary_defines;
    for (const auto& [name, value] : get_defines(BinaryOpType::ADD)) {
        binary_defines.emplace(name, value);
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = binary_defines},
        .dfb_bindings =
            {make_dfb_binding(IN0_DFB, "in0", CONSUMER),
             make_dfb_binding(IN1_DFB, "in1", CONSUMER),
             make_dfb_binding(IN2_DFB, "in2", CONSUMER),
             make_dfb_binding(OUT_DFB, "out", PRODUCER)},
        .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt", "per_core_block_size", "acc_to_dst"}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "multiple_programs_eltwise_binary",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers =
            {make_dfb_spec(IN0_DFB, 2, single_tile_size),
             make_dfb_spec(IN1_DFB, 2, single_tile_size),
             make_dfb_spec(IN2_DFB, 2, single_tile_size),
             make_dfb_spec(OUT_DFB, 2, single_tile_size)},
        .work_units = {wu},
    };
    return Program(mesh_device, spec);
}

// Program two: matmul. Reader -> compute -> writer.
Program setup_program_two(distributed::MeshDevice& mesh_device, const NodeCoord& node, uint32_t single_tile_size) {
    const auto arch = mesh_device.arch();
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_small_block.cpp",
        .num_threads = 1,
        .dfb_bindings = {make_dfb_binding(IN0_DFB, "in0", PRODUCER), make_dfb_binding(IN1_DFB, "in1", PRODUCER)},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_dfb_named_args.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {make_dfb_binding(IN0_DFB, "in0", CONSUMER),
             make_dfb_binding(IN1_DFB, "in1", CONSUMER),
             make_dfb_binding(OUT_DFB, "out", PRODUCER)},
        .compile_time_args =
            {{"block_tile_dim", 1u},
             {"dst_tile_rows", 1u},
             {"dst_tile_cols", 1u},
             {"block_cnt", 1u},
             {"in0_block_tile_cnt", 1u},
             {"in1_block_tile_cnt", 1u},
             {"out_block_tile_cnt", 1u}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "multiple_programs_matmul",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers =
            {make_dfb_spec(IN0_DFB, 2, single_tile_size),
             make_dfb_spec(IN1_DFB, 2, single_tile_size),
             make_dfb_spec(OUT_DFB, 2, single_tile_size)},
        .work_units = {wu},
    };
    return Program(mesh_device, spec);
}

void write_program_runtime_args_to_device(
    Program& program,
    const NodeCoord& node,
    uint32_t num_tiles,
    distributed::MeshBuffer& src0_dram_buffer,
    distributed::MeshBuffer& src1_dram_buffer,
    distributed::MeshBuffer& dst_dram_buffer,
    bool is_eltwise_binary) {
    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<uint32_t>(src0_dram_buffer.address())},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<uint32_t>(src1_dram_buffer.address())},
                 {"src1_bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<uint32_t>(dst_dram_buffer.address())},
                 {"bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        },
    };
    if (is_eltwise_binary) {
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"per_core_block_cnt", 1u}, {"per_core_block_size", 1u}, {"acc_to_dst", 0u}}),
        });
    } else {
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE});
    }
    program.set_program_run_args(params);
}

//////////////////////////////////////////////////////////////////////////////////////////
// 1. First program runs eltwise binary on logical core {0, 0}
// 2. Host read the results from eltwise binary
// 3. Second program runs matmul, using results from step 2 as input activation
//////////////////////////////////////////////////////////////////////////////////////////
TEST_F(UnitMeshFixture, MultiplePrograms) {
    const NodeCoord node{0, 0};
    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 1;

    uint32_t dram_buffer_size = single_tile_size * num_tiles;
    distributed::DeviceLocalBufferConfig dram_config{.page_size = dram_buffer_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto src0_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto src1_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &this->device());

    Program program1 = setup_program_one(this->device(), node, single_tile_size);
    Program program2 = setup_program_two(this->device(), node, single_tile_size);

    // Execute Program One
    SHAPE shape = {1, 1, 32, 32};
    tt::deprecated::Tensor<bfloat16> src0_tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto src0_activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(src0_tensor.get_values()));
    auto src0_activations = pack_bfloat16_vec_into_uint32_vec(src0_activations_tile_layout);
    slow_dispatch::WriteToBuffer(*src0_dram_buffer, src0_activations);

    tt::deprecated::Tensor<bfloat16> src1_tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::ZEROS, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto src1_activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(src1_tensor.get_values()));
    auto src1_activations = pack_bfloat16_vec_into_uint32_vec(src1_activations_tile_layout);
    slow_dispatch::WriteToBuffer(*src1_dram_buffer, src1_activations);

    write_program_runtime_args_to_device(
        program1, node, num_tiles, *src0_dram_buffer, *src1_dram_buffer, *dst_dram_buffer, /*is_eltwise_binary=*/true);

    LaunchProgram(this->device(), std::move(program1));

    std::vector<uint32_t> intermediate_result_vec;
    slow_dispatch::ReadFromBuffer(*dst_dram_buffer, intermediate_result_vec);

    // Validate Intermediate Result
    EXPECT_EQ(src0_activations, intermediate_result_vec) << "Eltwise binary did not produce expected result";

    // Execute Program Two - matmul with identity
    auto identity = create_identity_matrix(32, 32, 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    slow_dispatch::WriteToBuffer(*src1_dram_buffer, weights);

    write_program_runtime_args_to_device(
        program2, node, num_tiles, *src0_dram_buffer, *src1_dram_buffer, *dst_dram_buffer, /*is_eltwise_binary=*/false);

    LaunchProgram(this->device(), std::move(program2));

    std::vector<uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(*dst_dram_buffer, result_vec);

    // Validate - matmul with identity should give same result
    EXPECT_EQ(intermediate_result_vec, result_vec);
}

}  // namespace test_multiple_programs_ns
