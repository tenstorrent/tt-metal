// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <limits>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "device/unified_routed_expert_ffn_types.hpp"  // RoutedExpertActivation

namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn {

// Single-op fused routed-expert MoE FFN for DeepSeek V3 prefill on Blackhole.
//
// Takes the whole dispatched buffer + ALL local experts' weights and runs, in
// ONE device program (one row in tt-perf-report), the full SwiGLU FFN for every
// local expert:
//   gate = matmul(x_e, gate_proj_e)
//   up   = matmul(x_e, up_proj_e)
//   y_e  = matmul(silu(gate) * up, down_proj_e)
//
// The device program's reader/compute/writer kernels loop over the
// experts_per_chip local experts. For each expert `e` they resolve its global
// id (global_expert_idx_table[e]), token count (expert_token_counts[global_id])
// and region offset (expert_region_offsets[global_id]) device-side, read that
// expert's slice of the shared dispatched buffer at the region offset and write
// its output straight into the shared output buffer at the same offset.
//
// Args:
//   dispatched_buffer: (max_dispatch, emb). Blackhole fast path: ROW_MAJOR
//     BFLOAT16 (tilized + bf8-packed in-op, fresh TILE bf8 output). A TILE bf8
//     dispatch buffer is instead written in place.
//   expert_region_offsets: UINT32 per-global-expert region start offsets.
//   expert_token_counts: UINT32 per-global-expert token counts.
//   global_expert_idx_table: UINT32 local-slot -> global-expert-id map.
//   gate_projs/up_projs/down_projs: one (emb, hidden)/(emb, hidden)/(hidden,
//     emb) weight tensor per local expert (all identical shape/dtype).
//   max_dispatched_tokens_per_expert: per-expert M the program is sized for.
//
// Keyword args:
//   compute_kernel_config: optional matmul math fidelity / accumulator config.
//   activation: Silu (default, DeepSeek), SwiGluOai (clamped, MiniMax-M3 /
//     gpt-oss), SituGlu (Kimi K3) or ClampedSiluGlu (DeepSeek V4).
//   gate_biases/up_biases/down_biases: optional per-local-expert biases
//     (gpt-oss), all three lists together or none, one entry per local expert.
//   weight_pages / gate_up_weight_source / down_weight_source (all three or none): table-addressed weights. The
//     weight lists are then empty and every weight tile is read through weight_pages (see
//     UnifiedRoutedExpertFfnInputs::weight_pages for the layout); the shapes come from weights_n_gate_up /
//     weights_n_down / weights_k_gate_up / weights_k_down, the tile format from weights_dtype (and weights_tile: a
//     transposed tile, default the normal 32x32 one), and tile k of a column sits gate_up_k_stride / down_k_stride
//     bytes after tile k - 1. Without weight_pages the weight tensors' own tiles say whether they are transposed.
//   up_weight_source (optional, with weight_pages only): up's tiles in their own allocation. The table's up entries
//     are then relative to its buffer address (and bounded by its allocation per bank) instead of
//     gate_up_weight_source's; gate entries stay relative to gate_up_weight_source. Up uses gate_up_k_stride.
//
// Returns:
//   ttnn::Tensor: expert outputs, same shape as dispatched_buffer.
ttnn::Tensor unified_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gate_projs,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    uint32_t max_dispatched_tokens_per_expert,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    RoutedExpertActivation activation = RoutedExpertActivation::Silu,
    const std::optional<std::vector<ttnn::Tensor>>& gate_biases = std::nullopt,
    const std::optional<std::vector<ttnn::Tensor>>& up_biases = std::nullopt,
    const std::optional<std::vector<ttnn::Tensor>>& down_biases = std::nullopt,
    // Active-token band this op owns: an expert whose count falls outside [min, max] is
    // dropped like a zero count. Wide open by default; a hybrid dispatch narrows it so this
    // op and moe_fused_swiglu split the experts by load over ONE shared counts vector.
    uint32_t min_active_tokens = 0,
    uint32_t max_active_tokens = std::numeric_limits<uint32_t>::max(),
    uint32_t l1_end = 0,
    const std::optional<ttnn::Tensor>& x_row_index = std::nullopt,
    // ROW_MAJOR bf16 output instead of TILE bf8 (row-major dispatched_buffer only), and one of its rows zeroed.
    bool output_row_major = false,
    uint32_t zero_output_row = std::numeric_limits<uint32_t>::max(),
    const std::optional<ttnn::Tensor>& weight_pages = std::nullopt,
    const std::optional<ttnn::Tensor>& gate_up_weight_source = std::nullopt,
    const std::optional<ttnn::Tensor>& down_weight_source = std::nullopt,
    const std::optional<ttnn::Tensor>& up_weight_source = std::nullopt,
    uint32_t gate_up_k_stride = 0,
    uint32_t down_k_stride = 0,
    uint32_t weights_n_gate_up = 0,
    uint32_t weights_n_down = 0,
    uint32_t weights_k_gate_up = 0,
    uint32_t weights_k_down = 0,
    const std::optional<tt::tt_metal::DataType>& weights_dtype = std::nullopt,
    const std::optional<tt::tt_metal::Tile>& weights_tile = std::nullopt);

}  // namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn

namespace ttnn {
using operations::experimental::deepseek_prefill::unified_routed_expert_ffn::RoutedExpertActivation;
using operations::experimental::deepseek_prefill::unified_routed_expert_ffn::unified_routed_expert_moe;
}  // namespace ttnn
