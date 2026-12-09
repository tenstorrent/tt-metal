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

// Routed-expert MoE FFN for many small experts (Blackhole): every core runs whole experts (or large slices of one) on
// its own, instead of all cores working on one expert at a time as unified_routed_expert_moe does. The row tiles of
// all local experts are dealt over the cores on device from the token counts (no host sync); each core streams its
// experts' weights once per unit of up to 12 row tiles:
//   y_e = act(x_e @ gate_proj[e], x_e @ up_proj[e]) @ down_proj[e]
// with bf16 x and hidden activations and fp32 accumulation (fp32 dest, fp32 partials over the hidden blocks).
//
// Same arguments as unified_routed_expert_moe where they mean the same, except the weights: one stacked tensor per
// projection (gate_proj / up_proj [E, d, H], down_proj [E, H, d], TILE, bf16 / bf8_b / bf4_b), read through a
// TensorAccessor, so they may live in DRAM or (sharded) in L1. gate_proj / up_proj may also be blocked,
// [E, H / B, d, B] (B a multiple of 64, e.g. 128: permute(reshape(w, [E, d, H / B, B]), (0, 2, 1, 3))): each hidden
// block of an expert is then one contiguous run of pages, which spreads its reads over all DRAM banks (in [E, d, H]
// a block's rows can fall on a few banks) and is the unit a caller can keep resident per core.
//
// x: bf16 rows, ROW_MAJOR [rows, d], or moe_pack_rows's TILE tensor (2 KB pages of 1024 / d rows, row-major; e.g. after
// a tile all-gather of it), which needs no untilize after the transport.
// The op does not move tokens between devices: x holds the rows as the caller's transport left them, and the expert
// outputs go to the output rows the region offsets name. Local expert e is global expert
// g = global_expert_idx_table[e]; its rows r < min(expert_token_counts[g], max_dispatched_tokens_per_expert) are
// output rows expert_region_offsets[g] + r, read from x row x_row_index[that output row] (or that output row of x
// without x_row_index). An x_row_index entry past x's last row is not read (its output row is garbage). Other output
// rows are not written.
//
// output (optional): ROW_MAJOR bf16 [out_rows, d] to write into; default a new [x_row_index length (or x rows), d]
// DRAM tensor.
// compute_kernel_config: its math_fidelity is used (default HiFi2); fp32_dest_acc_en must not be false.
// activation: Silu or SwiGluOai.
// dispatched_buffer_tail: more rows of x, after dispatched_buffer's (same layout; e.g. a second part of x moved by
// a separate transport): x row r >= R (R = dispatched_buffer's rows) is row r - R of the tail.
// hidden_offset / hidden_size: run only hidden columns [offset, offset + size) of every expert (multiples of 64; size
// 0: to the end). Each routed row is then a partial row; the slices' outputs sum to the full output.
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
