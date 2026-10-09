// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/nlp_concat_heads_program_factory.hpp"

#include <algorithm>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_run_args.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>
#include <cstdint>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim::qsr {

using namespace tt::constants;
using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

namespace {

const KernelSpecName NCH_READER{"nch_reader"};
const KernelSpecName NCH_WRITER{"nch_writer"};
const DFBSpecName NCH_IN_DFB{"nch_in"};
const TensorParamName NCH_INPUT{"nch_input"};
const TensorParamName NCH_OUTPUT{"nch_output"};

constexpr std::uint8_t num_reader_threads = 4;
constexpr std::uint8_t num_writer_threads = 2;
constexpr std::uint32_t dfb_num_entries = 16;

}  // namespace

ttnn::device_operation::ProgramArtifacts NlpConcatHeadsProgramFactory::create_program_artifacts(
    const NlpConcatHeadsParams& /*operation_attributes*/, const Tensor& input, Tensor& output) {
    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    const auto& padded_shape = input.padded_shape();
    const std::uint32_t num_heads = padded_shape[1];
    const std::uint32_t seq_tiles = padded_shape[2] / TILE_HEIGHT;
    const std::uint32_t head_dim = padded_shape[3];

    const tt::DataFormat data_format = datatype_to_dataformat_converter(input.dtype());

    const KernelSpec::CompileTimeArgs shape_args = {
        {"num_heads", num_heads},
        {"head_dim", head_dim},
        {"seq_tiles", seq_tiles},
    };

    KernelSpec reader_spec{
        .unique_id = NCH_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/kernels/dataflow/"
            "reader_nlp_concat_heads.cpp",
        .num_threads = num_reader_threads,
        .dfb_bindings = {ProducerOf(NCH_IN_DFB, "in")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = NCH_INPUT, .accessor_name = "in"}},
        .compile_time_args = shape_args,
        .runtime_arg_schema = {.runtime_arg_names = {"start_seq_tile", "num_seq_tiles"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    KernelSpec writer_spec{
        .unique_id = NCH_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/kernels/dataflow/"
            "writer_nlp_concat_heads.cpp",
        .num_threads = num_writer_threads,
        .dfb_bindings = {StridedConsumerOf(NCH_IN_DFB, "in")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = NCH_OUTPUT, .accessor_name = "out"}},
        .compile_time_args = shape_args,
        .runtime_arg_schema = {.runtime_arg_names = {"start_seq_tile", "num_seq_tiles"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    const CoreCoord grid = input.device()->compute_with_storage_grid_size();
    const std::uint32_t num_nodes = std::min<std::uint32_t>(grid.x * grid.y, seq_tiles);
    const std::uint32_t rows_per_node = seq_tiles / num_nodes;
    const std::uint32_t extra_rows = seq_tiles % num_nodes;

    KernelRunArgs reader_run_args{.kernel = NCH_READER};
    KernelRunArgs writer_run_args{.kernel = NCH_WRITER};
    NodeRangeSet target_nodes;
    for (std::uint32_t i = 0, start_row = 0; i < num_nodes; ++i) {
        const NodeCoord node{i % grid.x, i / grid.x};
        const std::uint32_t rows = rows_per_node + (i < extra_rows ? 1 : 0);
        target_nodes = target_nodes.merge(NodeRangeSet(NodeRange(node, node)));
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, node, {{"start_seq_tile", start_row}, {"num_seq_tiles", rows}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, node, {{"start_seq_tile", start_row}, {"num_seq_tiles", rows}});
        start_row += rows;
    }

    ProgramSpec spec{
        .name = "qsr_nlp_concat_heads",
        .kernels = {std::move(reader_spec), std::move(writer_spec)},
        .dataflow_buffers = {DataflowBufferSpec{
            .unique_id = NCH_IN_DFB,
            .entry_size = tt::tile_size(data_format),
            .num_entries = dfb_num_entries,
            .data_format_metadata = data_format,
        }},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = NCH_INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = NCH_OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {NCH_READER, NCH_WRITER},
            .target_nodes = target_nodes,
        }},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {NCH_INPUT, TensorArgument{input_mesh_tensor}},
        {NCH_OUTPUT, TensorArgument{output_mesh_tensor}},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
