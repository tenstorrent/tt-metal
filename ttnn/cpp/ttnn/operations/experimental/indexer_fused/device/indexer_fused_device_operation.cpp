// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_device_operation.hpp"

#include <array>
#include <functional>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::indexer_fused {

using namespace tt::tt_metal;

namespace {

// A caller error: reaches Python as ValueError.
template <typename... Args>
void require(bool ok, fmt::format_string<Args...> message, Args&&... args) {
    if (!ok) {
        throw std::invalid_argument(fmt::format(message, std::forward<Args>(args)...));
    }
}

// A given output must be exactly the tensor the op would allocate.
void check_given_output(
    const std::optional<Tensor>& given, const TensorSpec& spec, const Tensor& hidden_states, std::string_view name) {
    if (!given.has_value()) {
        return;
    }
    require(
        given->device() == hidden_states.device(),
        "indexer_fused: output_tensor ({}) must be on the mesh of hidden_states",
        name);
    const TensorSpec& g = given->tensor_spec();
    require(
        g.logical_shape() == spec.logical_shape(),
        "indexer_fused: output_tensor ({}) shape {} does not match {}",
        name,
        g.logical_shape(),
        spec.logical_shape());
    require(
        g.data_type() == spec.data_type(),
        "indexer_fused: output_tensor ({}) dtype {} does not match {}",
        name,
        g.data_type(),
        spec.data_type());
    require(
        g.layout() == spec.layout(),
        "indexer_fused: output_tensor ({}) layout {} does not match {}",
        name,
        g.layout(),
        spec.layout());
    require(
        g.tensor_layout() == spec.tensor_layout(),
        "indexer_fused: output_tensor ({}) tile does not match the op's",
        name);
    require(
        g.memory_config() == spec.memory_config(),
        "indexer_fused: output_tensor ({}) memory_config {} does not match {}",
        name,
        g.memory_config(),
        spec.memory_config());
}

// An alias_view has its own buffer at the owner's address. Compare the address ranges on each bank.
bool shares_memory(const Tensor& a, const Tensor& b) {
    const auto& x = a.mesh_buffer();
    const auto& y = b.mesh_buffer();
    return x.device_local_config().buffer_type == y.device_local_config().buffer_type &&
           x.address() < y.address() + y.aligned_size_per_bank() &&
           y.address() < x.address() + x.aligned_size_per_bank();
}

// In place is refused: the A cells read the cache/positions and the Q cores read qr / wq_b while other cores
// already write q and weights, so an output sharing an input's buffer would be overwritten before it is read.
void refuse_in_place(const IndexerFusedInputs& t, const std::optional<Tensor>& given, std::string_view name) {
    if (!given.has_value()) {
        return;
    }
    const std::array<const Tensor*, 8> inputs{
        &t.hidden_states, &t.qr, &t.wk, &t.k_norm_weight, &t.k_norm_bias, &t.wq_b, &t.weights_proj, &t.index_kv_cache};
    for (const Tensor* in : inputs) {
        require(
            !shares_memory(*in, *given),
            "indexer_fused: output_tensor ({}) must not share a buffer with an input",
            name);
    }
    for (const auto* opt :
         {&t.slot_idx,
          &t.kv_actual_global,
          &t.valid_global,
          &t.cos_matrix,
          &t.sin_matrix,
          &t.trans_matrix,
          &t.rotation,
          &t.query_rotation,
          &t.projected_q}) {
        require(
            !opt->has_value() || !shares_memory(**opt, *given),
            "indexer_fused: output_tensor ({}) must not share a buffer with an input",
            name);
    }
}

// On the mesh of hidden_states and stored on every device of it: the programs launch on the coordinates the tensors
// occupy, and every chip waits on its TP neighbours. Checked on every call, hits included.
void check_on_full_mesh(const IndexerFusedInputs& t) {
    const auto* mesh = t.hidden_states.device();
    auto check = [mesh](const Tensor& x, std::string_view name) {
        require(x.device() == mesh, "indexer_fused: {} must be on the mesh of hidden_states", name);
        require(
            x.device_storage().get_coords().size() == mesh->num_devices(),
            "indexer_fused: {} must be stored on every device of the mesh ({} of {})",
            name,
            x.device_storage().get_coords().size(),
            mesh->num_devices());
    };
    for (const auto& [name, x] : std::initializer_list<std::pair<std::string_view, const Tensor*>>{
             {"hidden_states", &t.hidden_states},
             {"qr", &t.qr},
             {"wk", &t.wk},
             {"k_norm_weight", &t.k_norm_weight},
             {"k_norm_bias", &t.k_norm_bias},
             {"wq_b", &t.wq_b},
             {"weights_proj", &t.weights_proj},
             {"index_kv_cache", &t.index_kv_cache}}) {
        check(*x, name);
    }
    for (const auto& [name, opt] : std::initializer_list<std::pair<std::string_view, const std::optional<Tensor>*>>{
             {"slot_idx", &t.slot_idx},
             {"kv_actual_global", &t.kv_actual_global},
             {"valid_global", &t.valid_global},
             {"cos_matrix", &t.cos_matrix},
             {"sin_matrix", &t.sin_matrix},
             {"trans_matrix", &t.trans_matrix},
             {"rotation", &t.rotation},
             {"query_rotation", &t.query_rotation},
             {"projected_q", &t.projected_q},
             {"output_tensor (q)", &t.q_output},
             {"output_tensor (weights)", &t.weights_output}}) {
        if (opt->has_value()) {
            check(**opt, name);
        }
    }
}

void validate_outputs(const IndexerFusedParams& attrs, const IndexerFusedInputs& t) {
    // Aliasing first: an output sharing a buffer is refused as such, whatever its spec.
    refuse_in_place(t, t.q_output, "q");
    refuse_in_place(t, t.weights_output, "weights");
    require(
        !t.q_output.has_value() || !t.weights_output.has_value() || !shares_memory(*t.q_output, *t.weights_output),
        "indexer_fused: output_tensor q and weights must not share a buffer");
    const auto specs = IndexerFusedDeviceOperation::compute_output_specs(attrs, t);
    check_given_output(t.q_output, specs[0], t.hidden_states, "q");
    check_given_output(t.weights_output, specs[1], t.hidden_states, "weights");
}

uint32_t tp_size(const IndexerFusedParams& attrs) { return attrs.tp_axis == 0 ? attrs.mesh_rows : attrs.mesh_cols; }

}  // namespace

planner::PlanInputs plan_inputs_of(
    const IndexerFusedParams& attrs,
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& k_norm_weight,
    const Tensor& index_kv_cache) {
    auto* mesh = hidden_states.device();
    const CoreCoord grid = mesh->compute_with_storage_grid_size();
    const auto& hs = hidden_states.logical_shape();
    const auto& wqb = wq_b.logical_shape();
    return planner::PlanInputs{
        .mesh_rows = attrs.mesh_rows,
        .mesh_cols = attrs.mesh_cols,
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .dram_banks = static_cast<uint32_t>(mesh->allocator()->get_num_banks(BufferType::DRAM)),
        .S = hs[2],
        .Hs = hs[3],
        .Q = attrs.ssmax ? tt::constants::TILE_WIDTH : wqb[-2],
        .H = wqb[-1] / planner::kHeadDim,
        .sp_axis = attrs.sp_axis,
        .ring = attrs.ring,
        .num_links = attrs.num_links,
        .dtypes =
            planner::CallDtypes{
                .act = hidden_states.dtype(),
                .qr = qr.dtype(),
                .weight = wk.dtype(),
                .wp = weights_proj.dtype(),
                .affine = k_norm_weight.dtype(),
                .cache = index_kv_cache.dtype()},
        .rope = attrs.rope,
        .ssmax = attrs.ssmax,
    };
}

std::shared_ptr<const planner::Plan> plan_of(const IndexerFusedParams& attrs, const IndexerFusedInputs& tensors) {
    return planner::plan_for(
        plan_inputs_of(
            attrs,
            tensors.hidden_states,
            tensors.qr,
            tensors.wk,
            tensors.wq_b,
            tensors.weights_proj,
            tensors.k_norm_weight,
            tensors.index_kv_cache),
        planner::Blocking{
            .kb_q = attrs.kb_q,
            .rope_rows = attrs.rope_rows,
            .depth_wp = attrs.depth_wp,
            .row_blocks = attrs.row_blocks});
}

IndexerFusedDeviceOperation::program_factory_t IndexerFusedDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return IndexerFusedMeshWorkloadFactory{};
}

void IndexerFusedDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_on_full_mesh(t);
    validate_outputs(attrs, t);
}

void IndexerFusedDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_on_full_mesh(t);
    validate_outputs(attrs, t);
}

ttsl::hash::hash_t IndexerFusedDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // layer_idx, num_layers and the position values are left out: the factory's override_runtime_arguments re-applies
    // them (a_writer_common::LAYER_IDX / NUM_LAYERS, the position slots) on every hit. Every other attribute is
    // structural and hashed, pos_scalar included.
    auto hash = tt::tt_metal::operation::hash_operation<IndexerFusedDeviceOperation>(
        attrs.sp_axis,
        attrs.tp_axis,
        attrs.epsilon,
        attrs.key_limit,
        attrs.pos_scalar,
        attrs.rope,
        attrs.ring,
        attrs.num_links,
        attrs.math_fidelity,
        attrs.fp32_dest_acc_en,
        attrs.mesh_rows,
        attrs.mesh_cols,
        attrs.kb_q,
        attrs.rope_rows,
        attrs.depth_wp,
        attrs.row_blocks,
        attrs.ready_addr,
        t.hidden_states.tensor_spec(),
        t.qr.tensor_spec(),
        t.wk.tensor_spec(),
        t.k_norm_weight.tensor_spec(),
        t.k_norm_bias.tensor_spec(),
        t.wq_b.tensor_spec(),
        t.weights_proj.tensor_spec(),
        t.index_kv_cache.tensor_spec());
    // Tensor mode: the position tensors' specs (their page size is a compile-time arg). Scalar mode: nothing more.
    for (const auto* opt :
         {&t.slot_idx,
          &t.kv_actual_global,
          &t.valid_global,
          &t.cos_matrix,
          &t.sin_matrix,
          &t.trans_matrix,
          &t.rotation,
          &t.query_rotation,
          &t.projected_q}) {
        hash = ttsl::hash::hash_objects(hash, opt->has_value());
        if (opt->has_value()) {
            hash = ttsl::hash::hash_objects(hash, (*opt)->tensor_spec());
        }
    }
    return hash;
}

IndexerFusedDeviceOperation::spec_return_value_t IndexerFusedDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const uint32_t S = t.hidden_states.logical_shape()[2];
    const uint32_t H = t.wq_b.logical_shape()[-1] / planner::kHeadDim;
    const uint32_t rows = S / tp_size(attrs);
    return {
        TensorSpec(
            ttnn::Shape({1, H, rows, planner::kHeadDim}),
            TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
        TensorSpec(
            ttnn::Shape({1, 1, rows, H}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)),
    };
}

std::vector<TensorTopology> IndexerFusedDeviceOperation::compute_output_topologies(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    namespace common = ttnn::operations::ccl::common;
    const TensorTopology& qr_topology = t.qr.tensor_topology();
    TensorTopology q_topology =
        t.projected_q ? t.projected_q->tensor_topology()
                      : common::union_topology(
                            {std::cref(qr_topology), std::cref(t.wq_b.tensor_topology())}, qr_topology.mesh_coords());
    const TensorTopology& hidden_topology = t.hidden_states.tensor_topology();
    TensorTopology partial = common::union_topology(
        {std::cref(hidden_topology), std::cref(t.weights_proj.tensor_topology())}, hidden_topology.mesh_coords());
    std::optional<TensorTopology> weights_topology = common::reduce_scatter_output_topology(
        partial,
        attrs.tp_axis,
        t.hidden_states.device()->shape(),
        static_cast<uint32_t>(t.hidden_states.logical_shape().rank()),
        2);
    return {std::move(q_topology), std::move(weights_topology).value_or(std::move(partial))};
}

IndexerFusedDeviceOperation::tensor_return_value_t IndexerFusedDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    auto* device = t.hidden_states.device();
    return {
        t.q_output.has_value() ? *t.q_output : create_device_tensor(specs[0], device),
        t.weights_output.has_value() ? *t.weights_output : create_device_tensor(specs[1], device),
    };
}

}  // namespace ttnn::operations::experimental::indexer_fused

namespace ttnn::prim {

ttnn::operations::experimental::indexer_fused::IndexerFusedOutputs indexer_fused(
    const ttnn::operations::experimental::indexer_fused::IndexerFusedParams& params,
    const ttnn::operations::experimental::indexer_fused::IndexerFusedInputs& tensors) {
    using OperationType = ttnn::operations::experimental::indexer_fused::IndexerFusedDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(params, tensors);
}

}  // namespace ttnn::prim
