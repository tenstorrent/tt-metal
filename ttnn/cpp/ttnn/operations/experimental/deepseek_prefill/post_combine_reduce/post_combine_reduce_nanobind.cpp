// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "post_combine_reduce_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "post_combine_reduce.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce::detail {

void bind_post_combine_reduce(nb::module_& mod) {
    ttnn::bind_function<"post_combine_reduce", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            Fused post-combine reduce operation for DeepSeek / GPT-OSS MoE.

            Replaces the inefficient sequence of:
            1. ttnn.to_layout() - ROW_MAJOR -> TILE_LAYOUT with fillpad (8->32 experts)
            2. ttnn.mul() - broadcast weights across embedding dimension
            3. ttnn.sum() - reduce over expert dimension

            With a single fused kernel that eliminates 300% padding overhead.

            Two expert-skip strategies are supported, selected by whether the
            optional ``indices`` and ``expert_dispatch_table`` tensors are
            supplied:

            * Both provided — DeepSeek path. The kernel skips experts whose
              dispatch_table entry is -1 (non-local). Required when upstream
              combine does not zero non-local expert outputs.
            * Both omitted — GPT-OSS path. The kernel skips experts whose
              routing weight is exactly zero. Requires upstream to have
              zeroed non-local routing weights.
            * Supplying only one raises an error.

            Args:
                combine_output (ttnn.Tensor): MoE combine output in ROW_MAJOR layout.
                    Shape: [batch, dispatch_group_size, seq_len, num_experts_per_tok, emb_dim]
                    Example: [1, 1, 3200, 8, 7168]

                weights (ttnn.Tensor): Gate weights for broadcast multiply, ROW_MAJOR bfloat16.
                    Shape: [batch, dispatch_group_size, seq_len, num_experts_per_tok, 1] (one weight per
                    page), or [batch, dispatch_group_size, seq_len, num_experts_per_tok] (one token's
                    weights per page, read once per token).
                    Example: [1, 1, 3200, 8]

                indices (ttnn.Tensor, optional): Global expert IDs per token/slot, INT32.
                    Shape: [batch, dispatch_group_size, seq_len, num_experts_per_tok].
                    Required together with expert_dispatch_table for the DeepSeek path.

                expert_dispatch_table (ttnn.Tensor, optional): Dispatch table mapping
                    expert ID to chip ID within dispatch group, INT32. -1 means non-local.
                    Shape: [num_routed_experts] (sharded per dispatch group).
                    Required together with indices for the DeepSeek path.

                expert_dim (int, keyword-only): Dimension to reduce over. Defaults to 3.

                output_memory_config (ttnn.MemoryConfig, optional): Output memory configuration.
                    Defaults to L1_MEMORY_CONFIG.

                combine_row_index (ttnn.Tensor, optional): UINT32 ROW_MAJOR
                    [batch, dispatch_group_size, seq_len, num_experts_per_tok]. With it, combine_output is a
                    [rows, emb_dim] ROW_MAJOR table and slot j of token t reads row combine_row_index[t, j]
                    (no gathered copy of the rows).

                skip_row (int, optional): with combine_row_index, a row the kernel never reads. Slots
                    pointing at it must be ones the expert skip drops: weight 0 (no expert_dispatch_table) or a
                    non-local expert in expert_dispatch_table (their L1 slot keeps finite stale data). A row
                    index past the table's last row is not read either.

            Returns:
                ttnn.Tensor: Reduced output in TILE_LAYOUT ready for reduce_scatter.
                    Shape: [batch, dispatch_group_size, seq_len, emb_dim]
                    Example: [1, 1, 3200, 7168]
        )doc",
        &ttnn::operations::experimental::deepseek_prefill::post_combine_reduce::post_combine_reduce,
        nb::arg("combine_output").noconvert(),
        nb::arg("weights").noconvert(),
        nb::arg("indices") = nb::none(),
        nb::arg("expert_dispatch_table") = nb::none(),
        nb::kw_only(),
        nb::arg("expert_dim") = 3,
        nb::arg("output_memory_config") = nb::none(),
        nb::arg("combine_row_index") = nb::none(),
        nb::arg("skip_row") = std::numeric_limits<uint32_t>::max());

    ttnn::bind_function<"post_combine_reduce_scatter", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
            post_combine_reduce followed by a ring reduce_scatter of its output along the embedding dim, fused into
            one program so the two overlap.

            The reduce writes its rows in ``num_row_batches`` batches, in order, on the cores the reduce-scatter
            does not use, and the reduce-scatter sends each batch across the ring as soon as it is written. The
            result is bit-identical to ``post_combine_reduce`` followed by
            ``ttnn.reduce_scatter(dim=-1, cluster_axis=cluster_axis)``.

            Args:
                combine_output (ttnn.Tensor): as in post_combine_reduce.
                weights (ttnn.Tensor): as in post_combine_reduce.
                indices (ttnn.Tensor, optional): as in post_combine_reduce.
                expert_dispatch_table (ttnn.Tensor, optional): as in post_combine_reduce.

                cluster_axis (int, keyword-only): mesh axis of the reduce-scatter ring.
                expert_dim (int, keyword-only): dimension to reduce over. Defaults to 3.
                num_links (int, optional): links per direction; defaults as in reduce_scatter.
                topology (ttnn.Topology, optional): must resolve to Ring; defaults as in reduce_scatter.
                num_row_batches (int, keyword-only): row batches the reduce-scatter streams. Defaults to 2.
                memory_config (ttnn.MemoryConfig, optional): output memory config. Defaults to DRAM.

            Returns:
                ttnn.Tensor: TILE_LAYOUT [batch, dispatch_group_size, seq_len, emb_dim / ring_size].
        )doc",
        &ttnn::operations::experimental::deepseek_prefill::post_combine_reduce::post_combine_reduce_scatter,
        nb::arg("combine_output").noconvert(),
        nb::arg("weights").noconvert(),
        nb::arg("indices") = nb::none(),
        nb::arg("expert_dispatch_table") = nb::none(),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("expert_dim") = 3,
        nb::arg("num_links") = nb::none(),
        nb::arg("topology").noconvert() = nb::none(),
        nb::arg("num_row_batches") = 2,
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce::detail

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_post_combine_reduce(::nanobind::module_& mod) { post_combine_reduce::detail::bind_post_combine_reduce(mod); }

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
