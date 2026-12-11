// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/command_queue_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>
#include <tt-logger/tt-logger.hpp>
#include "test_gold_impls.hpp"

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_eltwise_binary_ns {

const char* op_id_to_op_define[] = {"add_tiles", "sub_tiles", "mul_tiles"};
const char* op_id_to_op_type_define[] = {
    "EltwiseBinaryType::ELWADD", "EltwiseBinaryType::ELWSUB", "EltwiseBinaryType::ELWMUL"};
const char* op_id_to_op_name[] = {"ADD", "SUB", "MUL"};

const DFBSpecName IN0_DFB{"in0_dfb"};
const DFBSpecName IN1_DFB{"in1_dfb"};
const DFBSpecName IN2_DFB{"in2_dfb"};
const DFBSpecName OUT_DFB{"out_dfb"};
const TensorParamName SRC0_TENSOR{"src0_tensor"};
const TensorParamName SRC1_TENSOR{"src1_tensor"};
const TensorParamName DST_TENSOR{"dst_tensor"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};

// Flat 2D UINT32 page layout: one DRAM page per tile (the multibank layout of the Gen 1 test, whose buffers had
// page_size == single_tile_size). The element type is UINT32 only so DRAM exposes raw tile-paged storage; the
// kernels still operate on bfloat16 tiles.
TensorSpec make_flat_dram_tensor_spec(uint32_t entry_size, uint32_t total_entries) {
    const uint32_t entry_size_words = entry_size / sizeof(uint32_t);
    auto page_config = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto tensor_layout = TensorLayout(DataType::UINT32, page_config, memory_config);
    return TensorSpec(Shape{total_entries, entry_size_words}, tensor_layout);
}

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

void run_eltwise_binary_test(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, distributed::MeshCommandQueue& cq, int eltwise_op) {
    log_info(LogTest, "====================================================================");
    log_info(LogTest, "======= Running eltwise_binary test for op={}", op_id_to_op_name[eltwise_op]);

    const auto arch = mesh_device->arch();
    const NodeCoord node{0, 0};
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 2048;
    uint32_t dram_buffer_size = single_tile_size * num_tiles;

    // Multibank: the DRAM tensors are interleaved with one page per tile and are accessed through TensorAccessors
    // (reader_dual_8bank / writer_unary_8bank in the Gen 1 test).
    auto src0_tensor =
        MeshTensor::allocate_on_device(*mesh_device, make_flat_dram_tensor_spec(single_tile_size, num_tiles));
    auto src1_tensor =
        MeshTensor::allocate_on_device(*mesh_device, make_flat_dram_tensor_spec(single_tile_size, num_tiles));
    auto dst_tensor =
        MeshTensor::allocate_on_device(*mesh_device, make_flat_dram_tensor_spec(single_tile_size, num_tiles));

    uint32_t num_input_tiles = 2;
    uint32_t num_output_tiles = 2;

    // The eltwise binary kernel always declares an in2 accessor, so in2 is bound (unused) on both ends.
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_dual_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {make_dfb_binding(IN0_DFB, "in0", PRODUCER),
             make_dfb_binding(IN1_DFB, "in1", PRODUCER),
             make_dfb_binding(IN2_DFB, "in2", PRODUCER)},
        .tensor_bindings =
            {{.tensor_parameter_name = SRC0_TENSOR, .accessor_name = "src0_tensor"},
             {.tensor_parameter_name = SRC1_TENSOR, .accessor_name = "src1_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"src0_num_tiles", "src1_num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec::CompilerOptions::Defines binary_defines;
    binary_defines.emplace("ELTWISE_OP", op_id_to_op_define[eltwise_op]);
    binary_defines.emplace("ELTWISE_OP_TYPE", op_id_to_op_type_define[eltwise_op]);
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
        .name = "eltwise_binary",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers =
            {make_dfb_spec(IN0_DFB, num_input_tiles, single_tile_size),
             make_dfb_spec(IN1_DFB, num_input_tiles, single_tile_size),
             make_dfb_spec(IN2_DFB, num_input_tiles, single_tile_size),
             make_dfb_spec(OUT_DFB, num_output_tiles, single_tile_size)},
        .tensor_parameters =
            {
                {.unique_id = SRC0_TENSOR, .spec = src0_tensor.tensor_spec()},
                {.unique_id = SRC1_TENSOR, .spec = src1_tensor.tensor_spec()},
                {.unique_id = DST_TENSOR, .spec = dst_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    // The workload binds the tensors by reference; they stay alive until the end of this function.
    distributed::MeshWorkload mesh_workload(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"src0_num_tiles", num_tiles}, {"src1_num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"per_core_block_cnt", 2048u}, {"per_core_block_size", 1u}, {"acc_to_dst", 0u}}),
        },
    };
    params.tensor_args = {
        {SRC0_TENSOR, ProgramRunArgs::TensorArgument{src0_tensor}},
        {SRC1_TENSOR, ProgramRunArgs::TensorArgument{src1_tensor}},
        {DST_TENSOR, ProgramRunArgs::TensorArgument{dst_tensor}},
    };
    mesh_workload.get_programs().begin()->second.set_program_run_args(params);

    // Execute
    std::vector<uint32_t> src0_vec = create_random_vector_of_bfloat16(
        dram_buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());
    cq.enqueue_write_tensor(HostTensor::from_vector(src0_vec, src0_tensor.tensor_spec()), src0_tensor);

    std::vector<uint32_t> src1_vec;
    if (eltwise_op == static_cast<int>(EltwiseOp::MUL)) {
        src1_vec = create_constant_vector_of_bfloat16(dram_buffer_size, 1.0f);
    } else {
        src1_vec = create_constant_vector_of_bfloat16(dram_buffer_size, 0.0f);
    }
    cq.enqueue_write_tensor(HostTensor::from_vector(src1_vec, src1_tensor.tensor_spec()), src1_tensor);

    distributed::EnqueueMeshWorkload(cq, mesh_workload, false);
    std::vector<uint32_t> result_vec = cq.enqueue_read_tensor(dst_tensor).to_vector<uint32_t>();

    // Validation
    EXPECT_EQ(src0_vec, result_vec);
}

TEST_F(UnitMeshCQSingleCardSharedFixture, EltwiseBinaryAdd) {
    run_eltwise_binary_test(devices_[0], devices_[0]->mesh_command_queue(0), static_cast<int>(EltwiseOp::ADD));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, EltwiseBinarySub) {
    run_eltwise_binary_test(devices_[0], devices_[0]->mesh_command_queue(0), static_cast<int>(EltwiseOp::SUB));
}

TEST_F(UnitMeshCQSingleCardSharedFixture, EltwiseBinaryMul) {
    run_eltwise_binary_test(devices_[0], devices_[0]->mesh_command_queue(0), static_cast<int>(EltwiseOp::MUL));
}

}  // namespace test_eltwise_binary_ns
