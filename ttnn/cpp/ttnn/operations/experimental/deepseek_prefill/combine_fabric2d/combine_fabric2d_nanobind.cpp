// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "combine_fabric2d_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "combine_fabric2d.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::combine_fabric2d::detail {
void bind_experimental_combine_fabric2d_operation(nb::module_& mod) {
    ttnn::bind_function<"combine_fabric2d", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
        MoE prefill combine over an explicitly-forwarded FABRIC_2D: expert-processed tokens go back to
        the chips they came from, chip-local DRAM -> eth -> destination chip's DRAM.

        Called exactly like `ttnn.experimental.deepseek_prefill.combine`, plus `expert_offsets`.

            dispatched_buffer     the tokens: BFLOAT16 ROW_MAJOR, BFLOAT16 TILE or BFLOAT8_B TILE. A
                                  chip's token range for one expert holds that expert's tokens grouped
                                  by the chip they ORIGINATED on.
            dispatched_metadata   3 int32 per token: (linearized_coord, token_idx, topk_idx). The
                                  token's destination slot is page token_idx * num_experts_per_tok +
                                  topk_idx of the origin chip's output.
            expert_token_counts   tokens per expert over all origin chips; closes the last run.
            expert_region_offsets where each expert's region starts in dispatched_buffer.
            expert_offsets        where each ORIGIN chip's run starts inside each expert's region.
                                  Must be REPLICATED along the dispatch-group axis, since every chip
                                  needs every origin chip's boundaries for the experts it hosts.
            fwd_reduction         how much smaller than the dense forwarding region to make this op's,
                                  as a divisor on what the dense region would have cost for this model.
                                  No value can deadlock the ring -- the region is split by movement
                                  class -- so this trades DRAM against throughput and nothing else.
                                  Where that curve bends differs per model, so it comes from the model
                                  config (COMBINE_FWD_REDUCTION) rather than being fixed here.
            forwarding_buffer     optional DRAM buffer the op relays tokens through, from
                                  combine_fabric2d_buffers. Left to the op, every cached program (one per
                                  seq_len_per_chip) allocates its own at cache miss and keeps it until the
                                  program cache is cleared. A buffer sized for a larger seq_len_per_chip
                                  serves a smaller one; it must be its own allocation.

        dispatched_buffer and dispatched_metadata are 1 in every dim before the last two, as dispatch
        leaves them, so their second-to-last dim is dispatch's max_dispatch_buffer_token_size. A token
        dispatch dropped for want of room, one whose page falls past it, is skipped. Its output slot,
        like that of a pick routed to another dispatch group, is not written and keeps whatever the
        output buffer held: unlike `combine`, the output is never zeroed, so mask those picks before
        reducing over top-k.

        Returns the combined output, (1, 1, seq_len_per_chip, num_experts_per_tok, emb_dim) BFLOAT16
        ROW_MAJOR per device.

        The output is BFLOAT16 whatever the input: a BFLOAT8_B buffer is dequantised by the untilize,
        exactly, since every BFLOAT8_B value is representable in BFLOAT16. There is no BFLOAT8_B
        ROW_MAJOR input (BFLOAT8_B only exists tiled). Unlike `combine`, there is no FP8_E4M3 output
        (`use_fp8_combine`): that conversion happens in the packer, and the untilize here runs on cores
        that do not write the output.
        )doc",
        &combine_fabric2d,
        nb::arg("dispatched_buffer"),
        nb::arg("dispatched_metadata"),
        nb::arg("expert_token_counts"),
        nb::arg("expert_region_offsets"),
        nb::arg("expert_offsets"),
        nb::arg("experts_per_chip"),
        nb::arg("num_experts_per_tok"),
        nb::arg("seq_len_per_chip"),
        nb::arg("cluster_axis"),
        nb::arg("num_links"),
        nb::arg("fwd_reduction"),
        nb::arg("topology"),
        nb::arg("memory_config"),
        nb::arg("forwarding_buffer") = nb::none());

    ttnn::bind_function<"combine_fabric2d_buffers", "ttnn.experimental.deepseek_prefill.">(
        mod,
        R"doc(
        Allocate the forwarding_buffer for combine_fabric2d.

        Create it once per mesh, before the first forward, and pass it on every call. The arguments are
        the ones those calls pass; emb_dim is the token width. A buffer sized for the largest
        seq_len_per_chip serves every smaller one.
        )doc",
        &combine_fabric2d_buffers,
        nb::arg("mesh_device"),
        nb::kw_only(),
        nb::arg("emb_dim"),
        nb::arg("seq_len_per_chip"),
        nb::arg("experts_per_chip"),
        nb::arg("num_experts_per_tok"),
        nb::arg("cluster_axis") = 0,
        nb::arg("num_links") = 2,
        nb::arg("fwd_reduction") = 16);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::combine_fabric2d::detail
