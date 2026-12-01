// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused_device_operation.hpp"

#include <array>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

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

// In place is refused: the A cells read the cache/positions and the Q cores read qr / wq_b while other cores
// already write q and weights, so an output sharing an input's buffer would be overwritten before it is read.
void refuse_in_place(const IndexerFusedInputs& t, const std::optional<Tensor>& given, std::string_view name) {
    if (!given.has_value()) {
        return;
    }
    const Buffer* out = given->buffer();
    const std::array<const Tensor*, 13> inputs{
        &t.hidden_states,
        &t.qr,
        &t.wk,
        &t.k_norm_weight,
        &t.k_norm_bias,
        &t.wq_b,
        &t.weights_proj,
        &t.index_kv_cache,
        &t.slot_idx,
        &t.kv_actual_global,
        &t.valid_global,
        &t.scratch,
        &t.mailbox};
    for (const Tensor* in : inputs) {
        require(in->buffer() != out, "indexer_fused: output_tensor ({}) must not share a buffer with an input", name);
    }
    for (const auto* opt : {&t.cos_matrix, &t.sin_matrix, &t.trans_matrix, &t.rotation}) {
        require(
            !opt->has_value() || (*opt)->buffer() != out,
            "indexer_fused: output_tensor ({}) must not share a buffer with an input",
            name);
    }
}

// The exchange scratch is the call's own memory: on the call's mesh and sharing no memory (buffer type and per-bank
// address range) with an input or an output. Checked on every call, hits included: the key holds its spec only.
void refuse_shared_scratch(const IndexerFusedInputs& t) {
    require(
        t.scratch.device() == t.hidden_states.device(),
        "indexer_fused: scratch_tensor must be on the mesh of hidden_states");
    const Buffer* scratch = t.scratch.buffer();
    auto overlaps = [scratch](const Tensor& other) {
        const Buffer* b = other.buffer();
        if (b == scratch) {
            return true;
        }
        if (b->buffer_type() != scratch->buffer_type()) {
            return false;
        }
        const uint64_t s0 = scratch->address();  // smuggled-rta-ok: overlap check only, never a kernel argument
        const uint64_t b0 = b->address();        // smuggled-rta-ok: overlap check only, never a kernel argument
        return s0 < b0 + b->aligned_size_per_bank() && b0 < s0 + scratch->aligned_size_per_bank();
    };
    for (const Tensor* in :
         {&t.hidden_states,
          &t.qr,
          &t.wk,
          &t.k_norm_weight,
          &t.k_norm_bias,
          &t.wq_b,
          &t.weights_proj,
          &t.index_kv_cache,
          &t.slot_idx,
          &t.kv_actual_global,
          &t.valid_global,
          &t.mailbox}) {
        require(!overlaps(*in), "indexer_fused: scratch_tensor must not share memory with an input");
    }
    for (const auto* opt :
         {&t.cos_matrix, &t.sin_matrix, &t.trans_matrix, &t.rotation, &t.q_output, &t.weights_output}) {
        require(
            !opt->has_value() || !overlaps(**opt),
            "indexer_fused: scratch_tensor must not share memory with an input or an output");
    }
}

void validate_outputs(const IndexerFusedParams& attrs, const IndexerFusedInputs& t) {
    const auto specs = IndexerFusedDeviceOperation::compute_output_specs(attrs, t);
    check_given_output(t.q_output, specs[0], t.hidden_states, "q");
    check_given_output(t.weights_output, specs[1], t.hidden_states, "weights");
    refuse_in_place(t, t.q_output, "q");
    refuse_in_place(t, t.weights_output, "weights");
    require(
        !t.q_output.has_value() || !t.weights_output.has_value() || t.q_output->buffer() != t.weights_output->buffer(),
        "indexer_fused: output_tensor q and weights must not share a buffer");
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
    const Tensor& k_norm_weight) {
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
        .Q = wqb[-2],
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
                .affine = k_norm_weight.dtype()},
        .rope = attrs.rope,
    };
}

const planner::Plan& plan_of(const IndexerFusedParams& attrs, const IndexerFusedInputs& tensors) {
    return planner::plan_for(
        plan_inputs_of(
            attrs,
            tensors.hidden_states,
            tensors.qr,
            tensors.wk,
            tensors.wq_b,
            tensors.weights_proj,
            tensors.k_norm_weight),
        planner::Blocking{.kb_q = attrs.kb_q, .rope_rows = attrs.rope_rows, .depth_wp = attrs.depth_wp});
}

IndexerFusedDeviceOperation::program_factory_t IndexerFusedDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return IndexerFusedMeshWorkloadFactory{};
}

void IndexerFusedDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_outputs(attrs, t);
    refuse_shared_scratch(t);
    const TensorSpec scratch_spec = planner::exchange_scratch_spec(plan_of(attrs, t));
    require(
        t.scratch.tensor_spec() == scratch_spec,
        "indexer_fused: scratch_tensor spec {} does not match the plan's {}",
        t.scratch.tensor_spec(),
        scratch_spec);
}

void IndexerFusedDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_outputs(attrs, t);
    refuse_shared_scratch(t);
}

ttsl::hash::hash_t IndexerFusedDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // layer_idx and num_layers are left out: the factory's override_runtime_arguments re-applies them
    // (a_writer_common::LAYER_IDX / NUM_LAYERS) on every hit. Every other attribute is structural and hashed.
    auto hash = tt::tt_metal::operation::hash_operation<IndexerFusedDeviceOperation>(
        attrs.sp_axis,
        attrs.tp_axis,
        attrs.epsilon,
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
        attrs.arrive_k_fwd_addr,
        attrs.arrive_k_bwd_addr,
        attrs.arrive_w_fwd_addr,
        attrs.arrive_w_bwd_addr,
        attrs.ready_addr,
        attrs.mailbox_addr,
        t.mailbox.tensor_spec(),
        t.hidden_states.tensor_spec(),
        t.qr.tensor_spec(),
        t.wk.tensor_spec(),
        t.k_norm_weight.tensor_spec(),
        t.k_norm_bias.tensor_spec(),
        t.wq_b.tensor_spec(),
        t.weights_proj.tensor_spec(),
        t.index_kv_cache.tensor_spec(),
        t.slot_idx.tensor_spec(),
        t.kv_actual_global.tensor_spec(),
        t.valid_global.tensor_spec(),
        t.scratch.tensor_spec());
    for (const auto* opt : {&t.cos_matrix, &t.sin_matrix, &t.trans_matrix, &t.rotation}) {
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
