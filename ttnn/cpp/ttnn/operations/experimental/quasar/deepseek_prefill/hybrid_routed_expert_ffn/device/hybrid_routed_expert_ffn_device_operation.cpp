// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "hybrid_routed_expert_ffn_device_operation.hpp"

#include <algorithm>

#include "hybrid_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {

HybridRoutedExpertFfnDeviceOperation::program_factory_t HybridRoutedExpertFfnDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return HybridSoloProgramFactory{};
}

void HybridRoutedExpertFfnDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_arguments(op, t);
}

void HybridRoutedExpertFfnDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t& t) {
    TT_FATAL(
        op.hybrid_token_threshold == 0 || op.l1_arena != nullptr,
        "hybrid routed expert: the fused pass needs the L1 arena");
    // A hit has the specs and attributes the miss validated, since they make up the cache key, and the device's
    // arch, grid and allocator base are the same device's. What a hit can still change is which buffers it is handed:
    // re-check only that, not the full validation, whose cost is host time on every eager call.
    const auto* device = t.x.device();
    const auto check = [&](const Tensor& tensor, const char* name) {
        TT_FATAL(
            tensor.is_allocated() && tensor.device() == device,
            "hybrid routed expert: {} must be allocated on dispatched_buffer's device",
            name);
    };
    const auto check_optional = [&](const std::optional<Tensor>& tensor, const char* name) {
        if (tensor.has_value()) {
            check(*tensor, name);
        }
    };
    const auto check_all = [&](const std::vector<Tensor>& tensors, const char* name) {
        for (const auto& tensor : tensors) {
            check(tensor, name);
        }
    };
    TT_FATAL(t.x.is_allocated(), "hybrid routed expert: dispatched_buffer must be allocated");
    check_all(t.gate_projs, "gate_projs");
    check_all(t.up_projs, "up_projs");
    check_all(t.down_projs, "down_projs");
    check(t.counts, "counts");
    check(t.global_expert_idx_table, "global_expert_idx_table");
    check(t.output, "output");
    check_optional(t.expert_region_offsets, "expert_region_offsets");
    check_all(t.gate_biases, "gate_biases");
    check_all(t.up_biases, "up_biases");
    check_all(t.down_biases, "down_biases");
}

namespace {

// A per-expert list -- the projections or biases of one kind -- normally holds one spec once per expert. When every
// tensor in it is a device tensor of its first one's spec, that spec and the list's length are what hashing each
// tensor would determine (a tensor hashes as its storage kind and spec), found with a comparison per expert rather
// than a hash. Any other list is hashed whole.
ttsl::hash::hash_t hash_expert_list(const std::vector<Tensor>& list) {
    const bool uniform = !list.empty() && std::all_of(list.begin(), list.end(), [&](const Tensor& tensor) {
        return tensor.storage_type() == StorageType::DEVICE && tensor.tensor_spec() == list.front().tensor_spec();
    });
    if (uniform) {
        return ttsl::hash::hash_objects_with_default_seed(true, list.size(), list.front());
    }
    return ttsl::hash::hash_objects_with_default_seed(false, list);
}

}  // namespace

// The key the framework would derive, with no collision-check companion: that one is a string re-encoding every
// attribute and the specs of some thirty tensors, rebuilt on every call, and a 64-bit hash that collides with this
// op's few cache entries is not the risk it is worth paying for. Every input is hashed, the per-expert lists as
// hash_expert_list keys them.
ttsl::hash::hash_t HybridRoutedExpertFfnDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    // Binding every field is what keeps this list complete: an input added to HybridRoutedExpertFfnInputs no
    // longer compiles here until it is hashed too.
    const auto& [x, gate_projs, up_projs, down_projs, counts, global_expert_idx_table, output, expert_region_offsets, gate_biases, up_biases, down_biases] =
        t;
    return ttsl::hash::hash_objects_with_default_seed(
        op,
        x,
        hash_expert_list(gate_projs),
        hash_expert_list(up_projs),
        hash_expert_list(down_projs),
        counts,
        global_expert_idx_table,
        output,
        expert_region_offsets,
        hash_expert_list(gate_biases),
        hash_expert_list(up_biases),
        hash_expert_list(down_biases));
}

HybridRoutedExpertFfnDeviceOperation::spec_return_value_t HybridRoutedExpertFfnDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.output.tensor_spec();
}

HybridRoutedExpertFfnDeviceOperation::tensor_return_value_t HybridRoutedExpertFfnDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.output;
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn
