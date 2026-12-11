// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "hybrid_routed_expert_ffn.hpp"

#include "device/hybrid_routed_expert_ffn_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {

ttnn::Tensor hybrid_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gate_projs,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    uint32_t max_dispatched_tokens_per_expert,
    uint32_t hybrid_token_threshold,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<std::vector<ttnn::Tensor>>& gate_biases,
    const std::optional<std::vector<ttnn::Tensor>>& up_biases,
    const std::optional<std::vector<ttnn::Tensor>>& down_biases) {
    TT_FATAL(
        gate_projs.size() == up_projs.size() && gate_projs.size() == down_projs.size(),
        "gate/up/down projection lists must have the same length (got {}, {}, {})",
        gate_projs.size(),
        up_projs.size(),
        down_projs.size());
    const uint32_t experts_per_chip = static_cast<uint32_t>(gate_projs.size());
    TT_FATAL(experts_per_chip > 0, "Need at least one expert per chip");

    const int bias_lists = static_cast<int>(gate_biases.has_value()) + static_cast<int>(up_biases.has_value()) +
                           static_cast<int>(down_biases.has_value());
    TT_FATAL(
        bias_lists == 0 || bias_lists == 3,
        "gate/up/down bias lists must all be provided together or all omitted (got {} of 3)",
        bias_lists);
    const bool has_bias = bias_lists == 3;
    if (has_bias) {
        TT_FATAL(
            gate_biases->size() == experts_per_chip && up_biases->size() == experts_per_chip &&
                down_biases->size() == experts_per_chip,
            "bias lists must have one entry per local expert ({}), got ({}, {}, {})",
            experts_per_chip,
            gate_biases->size(),
            up_biases->size(),
            down_biases->size());
    }

    // A count can never exceed the expert's own region, so a threshold at or above the allocated
    // rows would leave the unified half an empty band -- the op would read the counts and
    // skip every expert. Reject it rather than silently compute nothing.
    TT_FATAL(
        hybrid_token_threshold < max_dispatched_tokens_per_expert,
        "hybrid_token_threshold ({}) must be below max_dispatched_tokens_per_expert ({}), otherwise no expert "
        "reaches the unified half",
        hybrid_token_threshold,
        max_dispatched_tokens_per_expert);

    const uint32_t m_tiles = (max_dispatched_tokens_per_expert + 31) / 32;

    // x and the output are separate accessors, so the TILE path writes back into x and the ROW_MAJOR path into
    // a bfloat8_b TILE buffer, without seeding the output with a copy of x -- a second dispatch. The fused pass
    // refuses to write into its own activations -- its readers can overlap the output writeback -- so whenever it
    // runs, the TILE path takes a distinct output too and both passes read the pristine x.
    const bool x_is_row_major = dispatched_buffer.layout() == tt::tt_metal::Layout::ROW_MAJOR;
    const bool fused_pass_runs = hybrid_token_threshold > 0;
    ttnn::Tensor output = dispatched_buffer;
    if (x_is_row_major) {
        output = ttnn::empty(
            dispatched_buffer.logical_shape(),
            tt::tt_metal::DataType::BFLOAT8_B,
            tt::tt_metal::Layout::TILE,
            dispatched_buffer.device(),
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    } else if (fused_pass_runs) {
        output = ttnn::empty(
            dispatched_buffer.logical_shape(),
            dispatched_buffer.dtype(),
            dispatched_buffer.layout(),
            dispatched_buffer.device(),
            dispatched_buffer.memory_config());
    }

    // The L1 both passes' DFBs are laid over when the fused pass runs, reserved on every worker core for this call
    // and released when it returns, after the program is enqueued.
    std::optional<tt::tt_metal::experimental::SRAMArena> l1_arena;
    if (fused_pass_runs) {
        l1_arena.emplace(tt::tt_metal::experimental::SRAMArena::allocate(
            *dispatched_buffer.device(),
            tt::tt_metal::experimental::LockstepSRAMArenaProperties{
                .per_bank_size = hybrid_l1_arena_bytes(*dispatched_buffer.device())}));
    }

    using OperationType = HybridRoutedExpertFfnDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .m_tiles = m_tiles,
            .experts_per_chip = experts_per_chip,
            .x_is_row_major = x_is_row_major,
            .activation = activation,
            .fuse_bias = has_bias,
            .compute_kernel_config = compute_kernel_config.has_value()
                                         ? std::optional<ttnn::DeviceComputeKernelConfig>(*compute_kernel_config)
                                         : std::nullopt,
            .hybrid_token_threshold = hybrid_token_threshold,
            .l1_arena = l1_arena.has_value() ? &*l1_arena : nullptr},
        OperationType::tensor_args_t{
            .x = dispatched_buffer,
            .gate_projs = gate_projs,
            .up_projs = up_projs,
            .down_projs = down_projs,
            .counts = expert_token_counts,
            .global_expert_idx_table = global_expert_idx_table,
            .output = output,
            .expert_region_offsets = expert_region_offsets,
            .gate_biases = has_bias ? *gate_biases : std::vector<ttnn::Tensor>{},
            .up_biases = has_bias ? *up_biases : std::vector<ttnn::Tensor>{},
            .down_biases = has_bias ? *down_biases : std::vector<ttnn::Tensor>{}});
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn
