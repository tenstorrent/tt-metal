// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "value_proj_decode_program.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek::value_proj_decode {

using namespace tt::tt_metal;
using tt::constants::TILE_WIDTH;

namespace {

void check_l1_width_sharded(const Tensor& x, const char* name) {
    TT_FATAL(
        x.storage_type() == StorageType::DEVICE && x.layout() == Layout::TILE &&
            x.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
            x.memory_config().buffer_type() == BufferType::L1 && x.memory_config().shard_spec().has_value() &&
            x.memory_config().shard_spec()->orientation == ShardOrientation::ROW_MAJOR,
        "value_proj_decode: {} must be TILE, WIDTH_SHARDED in L1 (row-major shards), got {}",
        name,
        x.memory_config());
}

}  // namespace

void validate_weights(
    const operation_attributes_t& args,
    const Tensor& w_uv,
    const Tensor& w_o,
    uint32_t heads,
    uint32_t kv_lora,
    uint32_t a_rows) {
    check_l1_width_sharded(w_uv, "w_uv");
    check_l1_width_sharded(w_o, "w_o");
    for (const Tensor* w : {&w_uv, &w_o}) {
        TT_FATAL(
            w->tensor_spec().tile().get_height() == 32 && w->tensor_spec().tile().get_width() == 32,
            "value_proj_decode: the weights must be in 32x32 tiles");
    }
    const auto& uv_shard = *w_uv.memory_config().shard_spec();
    const auto& o_shard = *w_o.memory_config().shard_spec();
    const auto& grid = o_shard.grid;
    TT_FATAL(
        uv_shard.grid == grid && grid.bounding_box().size() == grid.num_cores(),
        "value_proj_decode: w_uv ({}) and w_o ({}) must be on the same rectangle of cores",
        uv_shard.grid.str(),
        grid.str());
    const uint32_t cores = grid.num_cores();
    TT_FATAL(
        cores % heads == 0 && uv_shard.shape[0] == kv_lora && o_shard.shape[0] == cores * uv_shard.shape[1],
        "value_proj_decode: input [{} heads, {}] x w_uv [{}, {} x {}] x w_o [{}, {} x {}] do not chain",
        heads,
        kv_lora,
        uv_shard.shape[0],
        cores,
        uv_shard.shape[1],
        o_shard.shape[0],
        cores,
        o_shard.shape[1]);
    constexpr uint32_t max_dst = 4;  // 32-bit
    TT_FATAL(
        a_rows * uv_shard.shape[1] / TILE_WIDTH <= max_dst && o_shard.shape[1] / TILE_WIDTH <= max_dst,
        "value_proj_decode: at most {} output tiles a core, got {} x {} and {}",
        max_dst,
        a_rows,
        uv_shard.shape[1] / TILE_WIDTH,
        o_shard.shape[1] / TILE_WIDTH);
    TT_FATAL(
        args.ring_size > 1 && args.ring_size % 2 == 0 && args.num_links > 0,
        "value_proj_decode: needs an even number of chips along cluster_axis, got {}",
        args.ring_size);
}

void ValueProjDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& t) {
    check_l1_width_sharded(t.input, "input");
    const auto& in_tile = t.input.tensor_spec().tile();
    const auto& in_shard = *t.input.memory_config().shard_spec();
    TT_FATAL(
        t.input.dtype() == DataType::BFLOAT16 && in_tile.get_width() == TILE_WIDTH && in_tile.get_height() <= 16 &&
            in_shard.shape[1] % TILE_WIDTH == 0 && in_shard.shape[0] % in_tile.get_height() == 0,
        "value_proj_decode: input must be bfloat16 in [T, 32] tiles, T <= 16, got {} in {}x{} tiles",
        t.input.dtype(),
        in_tile.get_height(),
        in_tile.get_width());
    validate_weights(
        args,
        t.w_uv,
        t.w_o,
        in_shard.shape[0] / in_tile.get_height(),
        in_shard.shape[1] * in_shard.grid.num_cores(),
        /*a_rows=*/1);
}

ValueProjDecodeDeviceOperation::spec_return_value_t ValueProjDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return output_spec(t.w_o, t.input.tensor_spec().tile().get_height());
}

ValueProjDecodeDeviceOperation::topology_return_value_t ValueProjDecodeDeviceOperation::compute_output_topologies(
    const operation_attributes_t& args, const tensor_args_t& t) {
    return {output_topology(t.input, args.cluster_axis)};
}

ValueProjDecodeDeviceOperation::tensor_return_value_t ValueProjDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(args, t), t.input.device());
}

}  // namespace ttnn::operations::experimental::deepseek::value_proj_decode

namespace ttnn::prim {

ttnn::Tensor value_proj_decode(
    const ttnn::Tensor& input,
    const ttnn::Tensor& w_uv,
    const ttnn::Tensor& w_o,
    uint32_t cluster_axis,
    uint32_t num_links,
    uint32_t max_packet_bytes,
    tt::tt_fabric::Topology topology,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    using OperationType = ttnn::operations::experimental::deepseek::value_proj_decode::ValueProjDecodeDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .cluster_axis = cluster_axis,
            .ring_size = static_cast<uint32_t>(::ttnn::ccl::get_topological_dimension(input, cluster_axis)),
            .num_links = num_links,
            .max_packet_bytes = max_packet_bytes,
            .topology = topology,
            .compute_kernel_config = init_device_compute_kernel_config(
                input.device()->arch(),
                compute_kernel_config,
                tt::tt_metal::MathFidelity::HiFi3,
                /*default_approx_mode=*/false,
                /*default_fp32_acc=*/true,
                /*default_l1_acc=*/false),
        },
        OperationType::tensor_args_t{.input = input, .w_uv = w_uv, .w_o = w_o});
}

}  // namespace ttnn::prim
