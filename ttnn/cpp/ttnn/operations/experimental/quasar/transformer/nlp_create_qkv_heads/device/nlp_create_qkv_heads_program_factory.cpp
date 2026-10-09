// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_program_factory.hpp"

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

const KernelSpecName CQH_READER{"cqh_reader"};
const KernelSpecName CQH_WRITER{"cqh_writer"};
const DFBSpecName CQH_IN_DFB{"cqh_in"};
const TensorParamName CQH_INPUT{"cqh_input"};
const TensorParamName CQH_Q{"cqh_q"};
const TensorParamName CQH_K{"cqh_k"};
const TensorParamName CQH_V{"cqh_v"};

constexpr std::uint8_t num_reader_threads = 4;
constexpr std::uint8_t num_writer_threads = 2;
constexpr std::uint32_t dfb_num_entries = 16;

}  // namespace

ttnn::device_operation::ProgramArtifacts NlpCreateQkvHeadsProgramFactory::create_program_artifacts(
    const NlpCreateQkvHeadsParams& operation_attributes,
    const Tensor& input,
    std::tuple<Tensor, Tensor, Tensor>& output) {
    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& q_mesh_tensor = std::get<0>(output).mesh_tensor();
    const auto& k_mesh_tensor = std::get<1>(output).mesh_tensor();
    const auto& v_mesh_tensor = std::get<2>(output).mesh_tensor();
    const bool q_only = operation_attributes.num_kv_heads == 0;

    const auto& padded_shape = input.padded_shape();
    const std::uint32_t num_q_heads = operation_attributes.num_q_heads;
    const std::uint32_t num_kv_heads = operation_attributes.num_kv_heads;
    const std::uint32_t head_dim = operation_attributes.head_dim;
    const std::uint32_t seq_tiles = padded_shape[padded_shape.rank() - 2] / TILE_HEIGHT;

    const tt::DataFormat data_format = datatype_to_dataformat_converter(input.dtype());

    const KernelSpec::CompileTimeArgs shape_args = {
        {"num_q_heads", num_q_heads},
        {"num_kv_heads", num_kv_heads},
        {"head_dim", head_dim},
        {"seq_tiles", seq_tiles},
    };

    KernelSpec reader_spec{
        .unique_id = CQH_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/kernels/dataflow/"
            "reader_nlp_create_qkv_heads.cpp",
        .num_threads = num_reader_threads,
        .dfb_bindings = {ProducerOf(CQH_IN_DFB, "in")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = CQH_INPUT, .accessor_name = "in"}},
        .compile_time_args = shape_args,
        .runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    KernelSpec writer_spec{
        .unique_id = CQH_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/kernels/dataflow/"
            "writer_nlp_create_qkv_heads.cpp",
        .num_threads = num_writer_threads,
        .dfb_bindings = {StridedConsumerOf(CQH_IN_DFB, "in")},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = CQH_Q, .accessor_name = "q"},
                TensorBinding{.tensor_parameter_name = CQH_K, .accessor_name = "k"},
                TensorBinding{.tensor_parameter_name = CQH_V, .accessor_name = "v"},
            },
        .compile_time_args = shape_args,
        .runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    const std::uint32_t unit_tiles = (q_only ? 1 : 3) * (head_dim / TILE_WIDTH);
    const std::uint32_t num_units = seq_tiles * num_q_heads;
    // Every reader thread needs at least one tile, otherwise DataflowBuffer::finish() deadlocks.
    const std::uint32_t min_units_per_node = (num_reader_threads + unit_tiles - 1) / unit_tiles;
    TT_FATAL(
        num_units >= min_units_per_node,
        "quasar nlp_create_qkv_heads: {} tiles is fewer than the {} reader threads",
        num_units * unit_tiles,
        num_reader_threads);

    const CoreCoord grid = input.device()->compute_with_storage_grid_size();
    const std::uint32_t num_nodes = std::min<std::uint32_t>(grid.x * grid.y, num_units / min_units_per_node);
    const std::uint32_t units_per_node = num_units / num_nodes;
    const std::uint32_t extra_units = num_units % num_nodes;

    KernelRunArgs reader_run_args{.kernel = CQH_READER};
    KernelRunArgs writer_run_args{.kernel = CQH_WRITER};
    NodeRangeSet target_nodes;
    for (std::uint32_t i = 0, start_unit = 0; i < num_nodes; ++i) {
        const NodeCoord node{i % grid.x, i / grid.x};
        const std::uint32_t units = units_per_node + (i < extra_units ? 1 : 0);
        target_nodes = target_nodes.merge(NodeRangeSet(NodeRange(node, node)));
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, node, {{"start_unit", start_unit}, {"num_units", units}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, node, {{"start_unit", start_unit}, {"num_units", units}});
        start_unit += units;
    }

    ProgramSpec spec{
        .name = "qsr_nlp_create_qkv_heads",
        .kernels = {std::move(reader_spec), std::move(writer_spec)},
        .dataflow_buffers = {DataflowBufferSpec{
            .unique_id = CQH_IN_DFB,
            .entry_size = tt::tile_size(data_format),
            .num_entries = dfb_num_entries,
            .data_format_metadata = data_format,
        }},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = CQH_INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = CQH_Q, .spec = q_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = CQH_K, .spec = k_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = CQH_V, .spec = v_mesh_tensor.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {CQH_READER, CQH_WRITER},
            .target_nodes = target_nodes,
        }},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {CQH_INPUT, TensorArgument{input_mesh_tensor}},
        {CQH_Q, TensorArgument{q_mesh_tensor}},
        {CQH_K, TensorArgument{k_mesh_tensor}},
        {CQH_V, TensorArgument{v_mesh_tensor}},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
