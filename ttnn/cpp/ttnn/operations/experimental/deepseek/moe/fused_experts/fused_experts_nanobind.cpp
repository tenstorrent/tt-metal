// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_experts_nanobind.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/deepseek/moe/fused_experts/fused_experts.hpp"
#include "ttnn/operations/experimental/deepseek/moe/fused_experts/persistent_moe_request.hpp"
#include "ttnn/operations/experimental/deepseek/moe/fused_experts/route_decode.hpp"

namespace ttnn::operations::experimental::deepseek::moe::fused_experts::detail {

void bind_fused_experts(nb::module_& mod) {
    ttnn::bind_function<"fused_experts", "ttnn.experimental.deepseek.moe.">(
        mod,
        R"doc(
        Experimental fused routed-expert FFN for DeepSeek V4-Flash, for a batch of B <= 32 tokens.

        Fuses the per-expert matmul -> SwiGLU -> matmul -> weighted-accumulate loop
        into a single device operation. The expert selection is derived on-device (no host-side
        expert-id list). It comes from one of three mutually exclusive inputs:

        * ``router_weight`` + ``router_bias`` -- the learned router, run inside the op (see below);
        * ``routing_indices`` -- the router's own top-k output (each token's selected expert ids),
          passed through unmodified; and
        * ``ranking_scores`` -- the E-wide score row the router would have ranked (typically a
          bias-corrected copy of ``routing_scores``), with ``top_k`` given explicitly. The op then
          finds each token's top-k largest entries itself, inside the leader kernel that already
          reads the whole score row, so no separate ``ttnn.topk`` launch and no DRAM round-trip of
          its id output is needed.

        Either way the per-token weights are the *unbiased* ``routing_scores`` at the selected
        experts, gathered on device, renormalized to sum to 1 and scaled by ``routed_scaling_factor``
        -- so a caller never has to widen the selection into an E-wide weight row, a temporary built
        by a scatter + normalize + relayout chain purely for this op to scan it straight back down
        to k values.

        Returns a [1, B, H] BFLOAT16 tensor in the input's layout (TILE or ROW_MAJOR):
        act = silu(clamp(gate, max=limit)) * clamp(up, -limit, limit), [gate, up] = x @ gate_up_w[hit_ids[i]],
        and output[b] = sum_i w[b, hit_ids[i]] * (act[b] @ down_w[hit_ids[i]]); hit_ids are the
        routing-selected experts in ascending order and w the normalized weights above. The gate_up
        weights must be DRAM ND-sharded so each shard is one core's [H, 128] slice (gate/up columns
        interleaved at tile granularity), and the down weights DRAM ND-sharded so each shard is one
        core's [I, H/64] slice — both read in a single NoC read. The SwiGLU activation is gathered
        onto, and broadcast from, two hubs (the compute rectangle's opposite corners; core {0,0} is
        always one of them) so the down matmul can read it on every core.

        Batching: the B tokens are the rows of dim -2 and share one 32-row tile, so a [1, B, S, H]
        activation must be folded into [1, 1, B*S, H] first. The expert ids are the deduplicated
        *union* of the tokens' selections, so an expert several tokens picked is fetched from DRAM
        once and its matmuls run once for the whole batch; weight traffic — the op's bottleneck —
        scales with the number of distinct experts, not with the token count.

        Expert blocking: ``num_experts`` is not bounded by L1. ``experts_block_size`` sets how many
        experts' activations are gathered and held at once, and the experts run in blocks of that
        size, which is what makes a batch of tokens selecting *disjoint* experts feasible (32 tokens
        at top_k 6 select up to 192 distinct experts, far more activation than fits in L1 at once).
        Blocking changes no arithmetic and no DRAM traffic — each expert is still fetched exactly
        once — at the cost of one gather/broadcast synchronization per block.

        Args:
            input_tensor: Activations, [1, 1, B, H] with B <= 32 token rows. TILE, ROW_MAJOR
                bfloat16 (one row is loaded as 1x32 compute tiles with no tilize; several rows,
                e.g. the 5-row DSpark block, are restriped on device into one bit_ceil(B)-row tile
                row), or ROW_MAJOR HEIGHT_SHARDED L1 replicated over the compute grid -- the shard
                is the full ``[B, H]`` block, i.e. the tensor ``all_gather_for_matmul`` produces and
                ``matmul_decode`` consumes in place. A replicated row is already on every core, so
                the op neither reads it from DRAM nor broadcasts it, and its token count is the
                shard height (dim -2 carries ``B * num_cores``). The output uses the input's layout
                and, for a replicated input, defaults to DRAM interleaved.
            routing_scores: Unbiased per-expert scores, [1, 1, B, E] bfloat16 -- TILE, or ROW_MAJOR
                (decode; one LinearDecode stick per token, no tilize). The tensor the selection
                indexes into. If the selection ranked by a bias-corrected copy, pass the uncorrected
                scores here -- those are the ones that become weights. Required with
                ``routing_indices`` / ``ranking_scores``; omitted with ``router_weight``.
            gate_up_weights: List of [H, 2I] weight tensors, one per expert (all experts provided),
                with gate/up columns interleaved at tile (32-col) granularity.
            down_weights: List of [I, H] weight tensors, one per expert.
            num_experts: Number of routing-selected ("hit") experts to run: the size of the union of
                the tokens' selections. May be an upper bound, at the cost of one redundant weight
                fetch per unused slot.
            intermediate_size: SwiGLU intermediate size I.
            swiglu_limit: Clamp limit used by the SwiGLU activation.
            top_k: Experts selected per token row, at most 16 with ``routing_indices`` (the ids must
                fit one 16-wide tile face) and at most 32 with ``ranking_scores`` (the leader's
                running top-k lives on the RISC-V stack). 0 (the default) reads it from
                ``routing_indices``; it is required (and non-zero) with ``ranking_scores``.
            routed_scaling_factor: Scale applied after the per-token renormalize.
            routing_eps: Added to each token's score sum before dividing.
            experts_block_size: Experts to hold in L1 at once. 0 (the default) means all
                ``num_experts``, reproducing the single-block pipeline exactly. Because blocking
                double-buffers the activation block so consecutive blocks pipeline, the largest
                usable block is about half the largest usable single block.
            two_hub_gather: Split the per-block activation gather + broadcast across two hubs, the
                two opposite corners of the compute rectangle, each multicasting half the SwiGLU I
                dim on its own NoC. Halves the gather ingress and the broadcast egress per hub; set
                False for the original single-hub pipeline (one gather target, one multicast
                sender). Defaults to True.
            memory_config: Optional output memory config.
            routing_indices: Selected expert ids, [1, 1, B, top_k] TILE. Either uint16 (the index
                output of ``ttnn.topk``, passed through unmodified) or bfloat16 (a ``ttnn.embedding``
                gather from a frozen id table -- the only dtype that op gathers, and exact for
                E <= 256). Mutually exclusive with ``ranking_scores``.
            ranking_scores: Scores to rank on, [1, 1, B, E] bfloat16 -- TILE or ROW_MAJOR
                (decode). Same shape and dtype rules as ``routing_scores``. When supplied the
                op selects each token's ``top_k`` largest entries on device and they become the hit
                ids; the weights still come from ``routing_scores`` at those ids, so "rank on the
                biased row, weight with the uncorrected one" is a single op. Mutually exclusive with
                ``routing_indices``; pass the very same tensor as ``routing_scores`` when ranking and
                weighting use one row (the op then reads it once). Ties are broken toward the lower
                expert id.
            shared_gate_up_weights: Optional always-active shared expert's gate_up, [H, 2*Is] with
                gate/up interleaved per I-tile and DRAM ND-sharded [H, 64]. Given together with
                ``shared_down_weights``, the shared expert is added to the output with weight 1 for
                every token. Its I and dtype are independent of the routed experts'. Requires the
                6-expert path.
            shared_down_weights: The shared expert's down, [Is, H], DRAM ND-sharded [32, 64].
            shared_swiglu_limit: Clamp limit for the shared expert's SwiGLU. Defaults to
                ``swiglu_limit``; ``float("inf")`` leaves it unclamped.
            router_weight: The learned router's [H, E] gate, TILE, ND-sharded [H, 32] (one 32-expert
                tile column per shard): in L1 ROW_MAJOR, ROUND_ROBIN_1D over exactly the router
                cores, or in DRAM, which those cores stream. Given (with ``router_bias``) instead of any routing
                tensor, the op runs the router itself on those cores -- the first
                min(12, E / 32) cores of the first grid row below the expert grid, core c holding
                tile columns c, c + 12, ...: each computes sqrt(softplus(x @ gate)) for its experts
                (a LoFi matmul in bf16, as matmul_decode's), adds the bias and hands its ``top_k``
                best to {0,0}, which merges them and weights the winners by their scores. Needs the 6-expert path and the one-row
                L1 replica, and the replica must cover the router cores too.
            router_bias: The [1, 1, 1, E] bfloat16 ROW_MAJOR ranking bias, DRAM interleaved.
            all_reduce_cluster_axes: All-reduce the per-chip partial over these mesh axes inside the
                op; requires the one-row 6-expert path and the L1 WIDTH_SHARDED ``[1, H/16]`` output
                on (0,0)-(1,7). Both axes of a 2D mesh (e.g. ``(1, 0)``) reduce over every chip in one
                pass, which needs a 2D fabric. The result has the same spec, replicated over the axes.
                None (the default) returns the per-chip partial.
            all_reduce_num_links: Fabric links the all-reduce uses. Defaults to 1.
            all_reduce_topology: Fabric topology of the all-reduce (``ttnn.Topology``). Defaults to
                ``ttnn.Topology.Linear``.
            persistent_layer_table: Run the op persistently (launched once, looping on device) over
                the layers of this [num_layers, 16 + 2E] uint32 ROW_MAJOR DRAM table, one row per
                layer: [layer id, shared gate_up, shared down, router gate, router bias, 0 x 11,
                E gate_up, E down] buffer addresses. Every chip receives [64-byte header (layer id in
                word 0) | bf16 token row] pages on each requester's input socket, taken round robin
                through the op's pipeline, and each chip sends its partial MoE output into that
                requester's partials buffer on every requester chip, where persistent_moe_request sums
                them. A layer id >= num_layers
                (0xFFFFFFFF) closes a requester's input; once all are closed the kernels stop. Needs
                the whole-mesh all-reduce, the router with a DRAM gate, the shared expert and the
                one-row replica; the returned tensor is the op's scratch, and results arrive only in
                the partials buffers.
            persistent_socket_core: Logical core every socket endpoint on this mesh lives on,
                outside the worker grid.
            persistent_input_sockets: Per requester (at most 8), the receiving end of a D2D socket
                with a page-sized FIFO, received at ``persistent_socket_core`` on every chip.
            persistent_partials: Per requester, paired with its input, its partials buffer on its
                own mesh: an L1 HEIGHT_SHARDED tensor with one shard per all-reduce link, on that
                part's sum core, of the op's chips' slots of the part (2H / num_links bytes each) then a
                flag word per chip, zeroed. Every chip sends its partial row there; the requester's
                ``persistent_moe_request`` sums them.
        )doc",
        &ttnn::experimental::deepseek::moe::fused_experts,
        nb::arg("input_tensor"),
        nb::kw_only(),
        nb::arg("gate_up_weights"),
        nb::arg("down_weights"),
        nb::arg("num_experts"),
        nb::arg("intermediate_size"),
        nb::arg("swiglu_limit"),
        nb::arg("top_k") = 0,
        nb::arg("routed_scaling_factor") = 1.0F,
        nb::arg("routing_eps") = 0.0F,
        nb::arg("experts_block_size") = 0,
        nb::arg("two_hub_gather") = true,
        nb::arg("memory_config") = std::nullopt,
        nb::arg("routing_scores") = std::nullopt,
        nb::arg("routing_indices") = std::nullopt,
        nb::arg("ranking_scores") = std::nullopt,
        nb::arg("shared_gate_up_weights") = std::nullopt,
        nb::arg("shared_down_weights") = std::nullopt,
        nb::arg("shared_swiglu_limit") = std::nullopt,
        nb::arg("router_weight") = std::nullopt,
        nb::arg("router_bias") = std::nullopt,
        nb::arg("all_reduce_cluster_axes") = std::nullopt,
        nb::arg("all_reduce_num_links") = 1,
        nb::arg("all_reduce_topology") = tt::tt_fabric::Topology::Linear,
        nb::arg("persistent_layer_table") = std::nullopt,
        nb::arg("persistent_socket_core") = std::nullopt,
        nb::arg("persistent_input_sockets") = std::nullopt,
        nb::arg("persistent_partials") = std::nullopt);

    ttnn::bind_function<"persistent_moe_request", "ttnn.experimental.deepseek.moe.">(
        mod,
        R"doc(
        One request to a persistent ``fused_experts`` op, from every chip of the input's mesh that
        sends on ``request_socket``.

        Each such chip multicasts one page -- a 64-byte header with ``layer`` in word 0, then the input
        row -- to its request receivers (which must share one core), and then, unless ``layer`` is the
        stop id 0xFFFFFFFF, waits for every chip of the op to send its partial row into ``partials`` and
        returns their sum, summed in chip order on each part's sum core. The persistent op does not ack
        request pages; it takes a requester's next page only after this one's partials, so this op
        credits the request socket itself.

        Args:
            input_tensor: The token row, [1, 1, 1, H] bfloat16 ROW_MAJOR, interleaved.
            layer: The layer to run, a row index of the persistent op's layer table, or 0xFFFFFFFF to
                stop it (no result then).
            request_socket: The sending end of the persistent op's input socket; its FIFO holds one
                page, 64 + 2H bytes.
            partials: The partials buffer this requester gave the persistent op (its
                ``persistent_partials`` entry), on the input's mesh.
            streams: Optional; with ``post`` and ``comb``, fuses the hyper-connection post step: the result
                is then the new streams ``post[h] * row + sum_g comb[g, h] * streams[g]``. [1, 1, hc, H]
                bfloat16 ROW_MAJOR, L1 WIDTH_SHARDED on the partials' cores in their order (hc <= 4).
            post: [1, 1, hc, 1] bfloat16 TILE, interleaved.
            comb: [1, 1, hc, hc] bfloat16 TILE, interleaved.
            routing: Optional; the row's routing, computed by the requester: one interleaved ROW_MAJOR page
                whose first 24 bytes are the top-k (<= 6) expert ids as uint16, best first, each with bit 15
                set, then their bfloat16 router scores (unbiased: they become the weights). The persistent op
                then takes these instead of running its own router on the row. One-row ops only.
            route_gate_next: Optional, with ``route_gate_cache``: the next layer's router gate ([D, E] TILE in
                DRAM), which the request copies into ``route_gate_cache`` -- route_decode's L1 gate -- on that
                cache's cores while it waits for the MoE, so the next layer's route_decode finds it in place.
            route_gate_cache: The L1 gate cache (route_decode's L1 gate layout).
            route_gate: Optional, with ``route_bias`` and ``route_top_k``: the router fused into the request --
                the sending chip routes the row itself (route_decode's math, on its spare cores, with this L1
                gate in route_decode's L1 layout) while it reads the row, and puts the routing in the page
                header. Exclusive with ``routing``.
            route_bias: The ranking bias, [1, 1, 1, E] bfloat16 ROW_MAJOR, one interleaved page.
            route_top_k: Experts per row (at most 6).

        Returns:
            ttnn.Tensor: the reduced row, in the input's spec, or with ``streams`` the new streams, in the
            streams' spec (unwritten after a stop).
        )doc",
        &ttnn::experimental::deepseek::moe::persistent_moe_request,
        nb::arg("input_tensor"),
        nb::kw_only(),
        nb::arg("layer"),
        nb::arg("request_socket"),
        nb::arg("partials"),
        nb::arg("streams") = std::nullopt,
        nb::arg("post") = std::nullopt,
        nb::arg("comb") = std::nullopt,
        nb::arg("routing") = std::nullopt,
        nb::arg("route_gate_next") = std::nullopt,
        nb::arg("route_gate_cache") = std::nullopt,
        nb::arg("route_gate") = std::nullopt,
        nb::arg("route_bias") = std::nullopt,
        nb::arg("route_top_k") = 0);

    ttnn::bind_function<"route_decode", "ttnn.experimental.deepseek.moe.">(
        mod,
        R"doc(
        The persistent MoE's router for one decode row, on the requester's chips.

        The top ``top_k`` experts of the row by ``sqrt(softplus(input @ gate)) + bias``, best first, with their
        unbiased scores -- the persistent ``fused_experts`` op's own router math and precision (a LoFi matmul in
        bf16, the scores in bf16) -- as the routing page ``persistent_moe_request(routing=...)`` carries: a
        [1, 1, 1, 16] uint16 ROW_MAJOR tensor, the ids with bit 15 set, then the scores' bfloat16 bits.

        Args:
            input: The row, [1, 1, 1, D] bfloat16 ROW_MAJOR, one interleaved page.
            gate: The router weight, [D, E] TILE (any memory layout): 8 K-parts of every 32-expert column run on
                their own cores (an E / 32 x 10 grid).
            bias: The ranking bias, [1, 1, 1, E] bfloat16 ROW_MAJOR, one interleaved page.
            top_k: Experts per row, at most 6.
            output: Optional preallocated output (traces reuse its page).

        Returns:
            ttnn.Tensor: the routing page.
        )doc",
        &ttnn::experimental::deepseek::moe::route_decode,
        nb::arg("input"),
        nb::kw_only(),
        nb::arg("gate"),
        nb::arg("bias"),
        nb::arg("top_k"),
        nb::arg("output") = std::nullopt);
}

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts::detail

namespace ttnn::operations::experimental::deepseek::moe::detail {

void bind_fused_experts(::nanobind::module_& mod) { fused_experts::detail::bind_fused_experts(mod); }

}  // namespace ttnn::operations::experimental::deepseek::moe::detail
