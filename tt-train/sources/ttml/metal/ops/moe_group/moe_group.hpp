// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <tuple>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// Groups dispatched MoE tokens by local expert.
// After all_to_all_dispatch, each device holds a dense [D, B, S, H] token
// tensor + a [D, B, S, K] top-K expert-id tensor. This op gathers, for each
// local expert, every token whose top-K mentions it and packs those rows
// into a contiguous tiled tensor so a batched per-expert matmul can run.
//
// Return type: (grouped, grouped_scores, k_slot, counts, offsets, plan)
//   grouped        : [1, 1, T_cap, H]   TILE      bf16   DRAM — active rows
//                                                                packed per expert
//   grouped_scores : [1, 1, 1, T_cap]   ROW_MAJOR bf16   DRAM — scores[t, k_slot]
//                                                                per active row
//                                                                (0 in pad slots)
//   k_slot         : [1, 1, 1, T_cap]   ROW_MAJOR uint16 DRAM — k-slot in
//                                                                metadata[t,:K]
//                                                                per active row
//                                                                (0xFFFF in pad)
//   counts         : [E_local]          ROW_MAJOR uint32 DRAM — real active
//                                                                count per expert
//   offsets        : [E_local + 1]      ROW_MAJOR uint32 DRAM — per-expert row
//                                                                prefix-sum (each
//                                                                expert rounded
//                                                                up to a 32-row
//                                                                tile boundary)
//   plan           : [T_cap]            ROW_MAJOR uint32 DRAM — per-grouped-row
//                                                                source index in
//                                                                dispatched
//                                                                (SENTINEL =
//                                                                0xFFFFFFFF for
//                                                                pad slots)
//
// Layout: expert e's rows are packed from row offsets[e] in token order, and its slot ends at offsets[e + 1], the
// next multiple of 32 rows. Pad rows are the rest of each slot and every row past the last slot. In grouped a
// slot's pad rows are zero, and the rows past the last slot are not written.
//
// T_cap is the number of rows the buffers hold. The host allocates for the worst case, because the routing is only
// known on the device:
//
//   T_cap = round_up_32(min(E_local, K) · T_total + E_local · 32)
//
//   T_total = D · B · S  (total dispatched tokens)
//
// - Each of the T_total tokens picks K experts, and at most min(E_local, K) of them are local.
// - Up to one tile per expert, because a slot ends at a multiple of 32 rows.
// The local expert ids must all be different. The same id twice counts its tokens twice, and the rows may then not
// fit: the kernel asserts that under the watcher, and without it writes past the buffers.
using MoeGroupResult = std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor>;

MoeGroupResult moe_group(
    const ttnn::Tensor& dispatched,        // [D, B, S, H]  ROW_MAJOR bf16
    const ttnn::Tensor& metadata,          // [D, B, S, K]  ROW_MAJOR uint16
    const ttnn::Tensor& scores,            // [D, B, S, K]  ROW_MAJOR bf16
    const ttnn::Tensor& local_expert_ids,  // [E_local]     ROW_MAJOR uint16
    uint32_t e_local,
    uint32_t k);

}  // namespace ttml::metal
