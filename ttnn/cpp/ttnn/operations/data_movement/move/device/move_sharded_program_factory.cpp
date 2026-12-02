// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_sharded_program_factory.hpp"
#include "ttnn/operations/data_movement/move/device/move_device_operation.hpp"

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;

ttnn::device_operation::ProgramArtifacts MoveShardedProgramFactory::create_program_artifacts(
    const MoveOperationAttributes& /*operation_attributes*/,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input_tensor;
    Tensor& output = tensor_return_value;

    const auto shard_spec = input.shard_spec().value();
    const auto shard_shape = shard_spec.shape;
    const auto shard_grid = shard_spec.grid;
    const auto& input_shape = input.logical_shape();
    const DataType input_dtype = input.dtype();
    const Layout input_layout = input.layout();
    TT_FATAL(
        input_layout == output.layout() && input_dtype == output.dtype() &&
            shard_shape == output.shard_spec().value().shape && input_shape == output.logical_shape(),
        "Error");

    const uint32_t total_size_bytes = input.mesh_buffer().aligned_size_per_bank();

    Buffer* src_buffer = input.buffer();
    Buffer* dst_buffer = output.buffer();

    // Checked here for the first run only: on a cache hit the factory is not re-run, so the kernel derives
    // the chunk size from the bound shard addresses itself.
    const uint32_t move_chunk_size_bytes = dst_buffer->address() - src_buffer->address();
    TT_FATAL(
        src_buffer->alignment() == dst_buffer->alignment(),
        "Expected input buffer alignment ({} B) and output buffer alignment ({} B) to be equal",
        src_buffer->alignment(),
        dst_buffer->alignment());
    TT_FATAL(
        move_chunk_size_bytes % src_buffer->alignment() == 0,
        "Expected chunk size bytes to move to be {} byte aligned.",
        src_buffer->alignment());

    const m2::KernelSpecName READER{"reader"};
    const m2::TensorParamName INPUT{"input"};
    const m2::TensorParamName OUTPUT{"output"};

    m2::ProgramSpec spec;
    spec.name = "move_sharded";
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    m2::KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/move/device/kernels/dataflow/"
            "reader_unary_local_l1_copy_backwards.cpp",
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
                m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
            },
        .hw_config =
            m2::DataMovementHardwareConfig{
                .config_1xx =
                    m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1},
            },
    };
    reader.runtime_arg_schema.runtime_arg_names = {"total_size_bytes"};
    spec.kernels.push_back(std::move(reader));

    spec.work_units.push_back(m2::WorkUnitSpec{.name = "main", .kernels = {READER}, .target_nodes = shard_grid});

    m2::KernelRunArgs reader_run_args{.kernel = READER};
    for (const auto& core : corerange_to_cores(shard_grid, std::nullopt, true)) {
        reader_run_args.runtime_arg_values["total_size_bytes"][core] = total_size_bytes;
    }

    m2::ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
    run_args.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
