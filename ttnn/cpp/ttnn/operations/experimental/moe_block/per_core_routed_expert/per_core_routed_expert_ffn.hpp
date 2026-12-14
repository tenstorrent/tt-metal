// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "device/per_core_routed_expert_ffn_types.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// Routed-expert MoE FFN for many small experts (Blackhole): every core runs whole experts on its own, dealt on device
// from the token counts (no host sync): y_e = act(x_e @ gate_proj[e], x_e @ up_proj[e]) @ down_proj[e], bf16 x and
// hidden activations, fp32 accumulation.
// Weights: gate_proj / up_proj [E, d, H] or blocked [E, H / B, d, B] (B a multiple of 64; spreads a block's reads over
// all DRAM banks), down_proj [E, H, d]; TILE bf16 / bf8_b / bf4_b, DRAM or sharded L1.
// x: ROW_MAJOR [rows, d] bf16, or moe_pack_rows's TILE tensor. Local expert e is global expert
// g = global_expert_idx_table[e]; its rows r < min(expert_token_counts[g], max_dispatched_tokens_per_expert) are output
// rows expert_region_offsets[g] + r, read from x row x_row_index[output row]. An x_row_index entry past x's last row is
// not read (its output row is garbage). Other output rows are not written.
// compute_kernel_config: fp32_dest_acc_en must not be false. dispatched_buffer_tail: x rows past dispatched_buffer's.
// hidden_offset / hidden_size: run only hidden columns [offset, offset + size) (multiples of 64; size 0: to the end);
// the slices' outputs sum to the full output.
ttnn::Tensor per_core_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    uint32_t max_dispatched_tokens_per_expert,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    RoutedExpertActivation activation = RoutedExpertActivation::Silu,
    const std::optional<ttnn::Tensor>& x_row_index = std::nullopt,
    const std::optional<ttnn::Tensor>& output = std::nullopt,
    uint32_t hidden_offset = 0,
    uint32_t hidden_size = 0,
    const std::optional<ttnn::Tensor>& dispatched_buffer_tail = std::nullopt);

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn {
using operations::experimental::moe_block::per_core_routed_expert::per_core_routed_expert_moe;
}  // namespace ttnn
