// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "per_core_routed_expert_ffn.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_per_core_routed_expert_ffn(::nanobind::module_& mod) {
    namespace nb = ::nanobind;
    ttnn::bind_function<"per_core_routed_expert_moe", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
        Routed-expert MoE FFN for many small experts (Blackhole). The per-core path of the
        unified_routed_expert_moe family: every core runs whole experts (or large slices of one) on its own,
        instead of all cores working on one expert at a time. The row tiles of all local experts are dealt over
        the cores on device from the token counts (no host sync), balancing row tiles against weight reads.

            y_e = act(x_e @ gate_proj[e], x_e @ up_proj[e]) @ down_proj[e]

        bf16 x and hidden activations, fp32 accumulation.

        Local expert e is global expert g = global_expert_idx_table[e]; its rows
        r < min(expert_token_counts[g], max_dispatched_tokens_per_expert) are output rows
        expert_region_offsets[g] + r, read from x row x_row_index[output row] (or from that row of
        dispatched_buffer without x_row_index). Other output rows are not written. The op does no transport:
        x is whatever the caller's transport (all-gather, a ring hop, an all-to-all) delivered.

        Args:
            dispatched_buffer (ttnn.Tensor): ROW_MAJOR bf16 (rows, d).
            expert_region_offsets (ttnn.Tensor): UINT32 ROW_MAJOR, one row: per global expert, its first output row.
            expert_token_counts (ttnn.Tensor): UINT32 ROW_MAJOR, one row: per global expert, its rows.
            global_expert_idx_table (ttnn.Tensor): UINT32 ROW_MAJOR, one row: local expert -> global expert.
            gate_proj (ttnn.Tensor): TILE (experts, d, hidden), bf16 / bf8_b / bf4_b, any memory config; or blocked
                (experts, hidden / B, d, B), B a multiple of 64: each B-column hidden block contiguous, which
                spreads a block's reads over all DRAM banks (faster).
            up_proj (ttnn.Tensor): TILE (experts, d, hidden), as gate_proj.
            down_proj (ttnn.Tensor): TILE (experts, hidden, d), as gate_proj.
            max_dispatched_tokens_per_expert (int): rows of one expert read at most.

        Keyword Args:
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): math fidelity (default HiFi2);
                fp32_dest_acc_en must be True.
            activation (ttnn.RoutedExpertActivation, optional): Silu (default) or SwiGluOai.
            x_row_index (ttnn.Tensor, optional): UINT32 ROW_MAJOR, one row with an entry per output row.
            output (ttnn.Tensor, optional): ROW_MAJOR bf16 (out_rows, d) to write into.
            hidden_offset, hidden_size (int, optional): run only hidden columns [offset, offset + size) (multiples
                of 64; size 0: to the end). The output rows are then partial rows that sum over the slices to the
                full output (combine them with the pair's routing weight).

        Returns:
            ttnn.Tensor: the output, ROW_MAJOR bf16 (x_row_index length or dispatched_buffer rows, d) unless given.
        )doc",
        &per_core_routed_expert_ffn::per_core_routed_expert_moe,
        nb::arg("dispatched_buffer").noconvert(),
        nb::arg("expert_region_offsets").noconvert(),
        nb::arg("expert_token_counts").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("gate_proj").noconvert(),
        nb::arg("up_proj").noconvert(),
        nb::arg("down_proj").noconvert(),
        nb::arg("max_dispatched_tokens_per_expert"),
        nb::kw_only(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("activation") = per_core_routed_expert_ffn::RoutedExpertActivation::Silu,
        nb::arg("x_row_index") = nb::none(),
        nb::arg("output") = nb::none(),
        nb::arg("hidden_offset") = 0,
        nb::arg("hidden_size") = 0);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
