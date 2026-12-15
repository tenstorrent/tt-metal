// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "moe_routing.hpp"
#include "per_core_routed_expert_ffn.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

// The ops, their Python names under NS (ttnn.experimental.moe_block. and, for their earlier callers,
// ttnn.experimental.deepseek_prefill.).
template <ttnn::unique_string NS>
void bind_ops(::nanobind::module_& mod) {
    namespace nb = ::nanobind;
    ttnn::bind_function<"per_core_routed_expert_moe", NS>(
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
            dispatched_buffer (ttnn.Tensor): BFLOAT16 rows: ROW_MAJOR (rows, d), or moe_pack_rows's TILE tensor
                (or a tile transport of it): its 2 KB pages hold 1024 / d rows each, row-major.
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
            dispatched_buffer_tail (ttnn.Tensor, optional): more rows of x after dispatched_buffer's, same layout
                (e.g. the second part of x, moved by a separate transport): x row r >= R (dispatched_buffer's
                rows) is row r - R of the tail.

        Returns:
            ttnn.Tensor: the output, ROW_MAJOR bf16 (x_row_index length or dispatched_buffer rows, d) unless given.
        )doc",
        &per_core_routed_expert_moe,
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
        nb::arg("activation") = RoutedExpertActivation::Silu,
        nb::arg("x_row_index") = nb::none(),
        nb::arg("output") = nb::none(),
        nb::arg("hidden_offset") = 0,
        nb::arg("hidden_size") = 0,
        nb::arg("dispatched_buffer_tail") = nb::none());

    ttnn::bind_function<"moe_experts_all_gather", NS>(
        mod,
        R"doc(
        per_core_routed_expert_moe with its dispatched_buffer_tail all-gathered in the same program (Blackhole):
        all_gather_async's minimal default (plain ring) on the last grid row(s), the experts on the rows above. The
        units are dealt in batches (the global experts in equal ranges, e.g. heads, the batch whose rows are in
        dispatched_buffer first), and a core reads gathered rows only once every all-gather worker has signalled, so
        the first batch's experts run while the rest of x travels.

        Args:
            dispatched_buffer, expert_region_offsets, expert_token_counts, global_expert_idx_table, gate_proj, up_proj,
                down_proj, max_dispatched_tokens_per_expert: as per_core_routed_expert_moe.
            x_row_index (ttnn.Tensor): as per_core_routed_expert_moe (required).
            dispatched_buffer_rest (ttnn.Tensor): this device's part of the rows past dispatched_buffer's.
            dim, cluster_axis, multi_device_global_semaphore: as all_gather_async.
            batches (int): the batches the units are dealt in.

        Keyword Args:
            barrier_semaphore, num_links, topology, chunks_per_sync, num_workers_per_link, num_buffers_per_channel:
                as all_gather_async.
            compute_kernel_config, activation: as per_core_routed_expert_moe.

        Returns:
            Tuple: the experts' output, the gathered rest (per_core_routed_expert_moe's dispatched_buffer_tail).
        )doc",
        &moe_experts_all_gather,
        nb::arg("dispatched_buffer").noconvert(),
        nb::arg("expert_region_offsets").noconvert(),
        nb::arg("expert_token_counts").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("gate_proj").noconvert(),
        nb::arg("up_proj").noconvert(),
        nb::arg("down_proj").noconvert(),
        nb::arg("max_dispatched_tokens_per_expert"),
        nb::arg("x_row_index").noconvert(),
        nb::arg("dispatched_buffer_rest").noconvert(),
        nb::arg("dim"),
        nb::arg("cluster_axis"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("batches"),
        nb::kw_only(),
        nb::arg("barrier_semaphore") = nb::none(),
        nb::arg("num_links") = 1,
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("chunks_per_sync") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("num_buffers_per_channel") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("activation") = RoutedExpertActivation::Silu);

    ttnn::bind_function<"moe_pack_rows", NS>(
        mod,
        R"doc(
        Packs x's rows row-major into 2 KB tile pages (Blackhole), for a tile transport that
        per_core_routed_expert_moe reads directly (no untilize of the transported rows). Pure data movement.

        Args:
            x (ttnn.Tensor): TILE BFLOAT16 (..., rows, d): rows a multiple of 32, d a multiple of 32 dividing 1024.

        Returns:
            ttnn.Tensor: TILE BFLOAT16 (..., rows * d / 32, 32): page i holds rows i * P ... i * P + P - 1 of x,
            row-major (P = 1024 / d). A tile all-gather along dim -2 of it gives the gathered rows in device order.

        Keyword Args:
            first_heads (int): > 0: only x's heads [0, first_heads) (x as for moe_pack_rows_split): its first part.
                Defaults to 0 (all of x).
        )doc",
        &moe_pack_rows,
        nb::arg("x").noconvert(),
        nb::kw_only(),
        nb::arg("first_heads") = 0);

    ttnn::bind_function<"moe_pack_rows_split", NS>(
        mod,
        R"doc(
        moe_pack_rows of x's heads [0, split_heads) and [split_heads, H) into two tensors, in one program
        (Blackhole), e.g. for two transports: per_core_routed_expert_moe reads the gathered parts as
        dispatched_buffer and dispatched_buffer_tail.

        Args:
            x (ttnn.Tensor): TILE BFLOAT16 (..., H, rows, d), the dims before H 1; rows and d as moe_pack_rows.
            split_heads (int): heads in the first part, 0 < split_heads < H.

        Keyword Args:
            column_heads (int): > 0: x is (..., rows, H * d) with H = column_heads heads side by side in its columns
                (no nlp_create_qkv_heads before), split as (1, H, rows, d) would be. Defaults to 0.

        Returns:
            Tuple[ttnn.Tensor, ttnn.Tensor]: moe_pack_rows of x[..., :split_heads, :, :] and of the rest.
        )doc",
        &moe_pack_rows_split,
        nb::arg("x").noconvert(),
        nb::arg("split_heads"),
        nb::kw_only(),
        nb::arg("column_heads") = 0);

    ttnn::bind_function<"prepare_moe_router_gate", NS>(
        mod,
        R"doc(
        Splits a router gate into the bf16 pieces moe_router reads (once per gate, on the host).

        Args:
            gate (ttnn.Tensor): host FLOAT32 (d, experts) or (heads, d, experts).

        Returns:
            ttnn.Tensor: host TILE BFLOAT16 (heads, 7 * d, experts), to move to the device (or shard like the gate).
        )doc",
        &prepare_moe_router_gate,
        nb::arg("gate"));

    ttnn::bind_function<"moe_router", NS>(
        mod,
        R"doc(
        MoE router (Blackhole): exact fp32 routing logits on the matrix unit, scores, top-k and routing weights in
        one call.

        Per head h and token t: logits = x[h, t] @ gate[h] in fp32 (x and the gate in bf16 pieces whose products
        the matrix unit sums exactly, fp32 accumulation: only the order of the fp32 adds differs from an fp32
        reference); scores = sigmoid(logits) ("sigmoid") or the logits ("softmax"); the top n_activated_experts
        experts by scores + bias (ttnn.topk, stable: ties go to the lower expert), in descending order; weights = route_scale * s_j / sum
        s_j over the selected unbiased scores (softmax: s_j = exp(logit_j - logit_0), the softmax over the
        selected experts).

        Args:
            x (ttnn.Tensor): TILE BFLOAT16 (tokens, d) or (heads, tokens, d).
            gate (ttnn.Tensor): prepare_moe_router_gate's pieces on the device, TILE BFLOAT16.
            bias (ttnn.Tensor): TILE FLOAT32 (1, experts) or (heads, 1, experts): added to the scores for the
                selection only.
            n_activated_experts (int): experts per token (at most 16).

        Keyword Args:
            route_scale (float, optional): scale of the normalized weights. Defaults to 1.
            score_func (str, optional): "sigmoid" (default) or "softmax".

        Returns:
            Tuple[ttnn.Tensor, ttnn.Tensor]: weights (FLOAT32) and expert ids (UINT32), ROW_MAJOR
            (tokens, n_activated_experts) or (heads, tokens, n_activated_experts). Head h's ids are
            h * experts + e.
        )doc",
        &moe_router,
        nb::arg("x").noconvert(),
        nb::arg("gate").noconvert(),
        nb::arg("bias").noconvert(),
        nb::arg("n_activated_experts"),
        nb::kw_only(),
        nb::arg("route_scale") = 1.0f,
        nb::arg("score_func") = "sigmoid");

    ttnn::bind_function<"moe_router_packed", NS>(
        mod,
        R"doc(
        moe_router with the routing packed for a tile transport (an all-gather of tiles moves it fast; a
        row-major one does not): the same selection and weights in one tensor.

        Args and keyword args: as moe_router.

        Returns:
            ttnn.Tensor: UINT16 TILE (tokens, 3 * n_activated_experts) or (heads, tokens, 3 * n_activated_experts):
            the expert ids (head h's are h * experts + e) in columns [0, k), the upper and lower halves of the
            weights' FLOAT32 bits in [k, 2 k) and [2 k, 3 k).
            moe_routing_index takes it as indices, moe_routed_combine as weights.
        )doc",
        &moe_router_packed,
        nb::arg("x").noconvert(),
        nb::arg("gate").noconvert(),
        nb::arg("bias").noconvert(),
        nb::arg("n_activated_experts"),
        nb::kw_only(),
        nb::arg("route_scale") = 1.0f,
        nb::arg("score_func") = "sigmoid");

    ttnn::bind_function<"moe_router_packed_all_gather", NS>(
        mod,
        R"doc(
        moe_router_packed and an all-gather of rows in one program for the router scores (Blackhole): the
        all-gather (all_gather_async's minimal default, on its worker and mux cores in the last rows of the grid)
        moves the rows (e.g. a part of the packed x, from moe_pack_rows_split) while the router scores run on the
        other cores. The routing is moe_router_packed's exactly.

        Args:
            x, gate, bias, n_activated_experts: as moe_router_packed.
            rows (ttnn.Tensor): the rows to gather, interleaved.
            dim (int): the gather dim.
            cluster_axis (int): the mesh axis to gather over.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): as all_gather_async.

        Keyword Args:
            barrier_semaphore, num_links, topology, chunks_per_sync, num_workers_per_link, num_buffers_per_channel:
                as all_gather_async.
            route_scale, score_func: as moe_router_packed.
            gather_routing (bool): the router's top-k in the same program and the routing all-gathered by the same
                workers after the rows (dim 2: [1, H, ring * T, 3 k]). Defaults to False.
            pack_rest_from (int): > 0: the router's reader also packs x's heads [pack_rest_from, H) as
                moe_pack_rows_split's rest (returned last; the fused top-k). Defaults to 0.
            index_ranks (bool): with gather_routing, each pair's rank among its device's pairs of its expert in the
                routing's padding columns and every device's pairs per expert, gathered (returned after the gathered
                routing) for moe_routing_index_all_gather(counts_all=...). Defaults to False.

        Returns:
            List[ttnn.Tensor]: moe_router_packed's routing, the gathered rows (and the gathered routing).
        )doc",
        &moe_router_packed_all_gather,
        nb::arg("x").noconvert(),
        nb::arg("gate").noconvert(),
        nb::arg("bias").noconvert(),
        nb::arg("n_activated_experts"),
        nb::arg("rows").noconvert(),
        nb::arg("dim"),
        nb::arg("cluster_axis"),
        nb::arg("multi_device_global_semaphore"),
        nb::kw_only(),
        nb::arg("barrier_semaphore") = nb::none(),
        nb::arg("num_links") = 1,
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("route_scale") = 1.0f,
        nb::arg("score_func") = "sigmoid",
        nb::arg("chunks_per_sync") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("num_buffers_per_channel") = nb::none(),
        nb::arg("gather_routing") = false,
        nb::arg("pack_rest_from") = 0,
        nb::arg("index_ranks") = false);

    ttnn::bind_function<"moe_routing_index", NS>(
        mod,
        R"doc(
        MoE routing index (Blackhole): from every token's top-k expert ids to per_core_routed_expert_moe's inputs
        and the combine's row index, on device (no host sync).

        Args:
            indices (ttnn.Tensor): UINT32 ROW_MAJOR (..., k): row r is token row r of the experts' x. An id >=
                num_experts is not routed. Or moe_router_packed's routing, UINT16 TILE (..., 3 k).
            global_expert_idx_table (ttnn.Tensor): UINT32 ROW_MAJOR, one row: local expert -> global expert.
            num_experts (int): global experts.

        Keyword Args:
            ring_size (int, optional): > 1 balances the experts around a ring of that many devices. Global
                expert g belongs to device (g // experts_per_device) % ring_size; each device's table lists its
                own experts, then its ring predecessor's (whose weights it also holds), and indices hold every
                row's routing. Per call the largest whole experts of an overloaded device move to its successor
                (the same plan on every device). Defaults to 1 (off).
            experts_per_device (int, optional): with ring_size > 1.

        Returns:
            Tuple of UINT32 ROW_MAJOR tensors: expert_token_counts (1, num_experts) and expert_region_offsets
            (1, num_experts) (the rows each local expert computes here, its first output row; 16-row aligned
            regions), x_row_index (1, entries) (per output row its token row), combine_row_index (..., k) (per
            pair its output row, 0xFFFFFFFF if it is not computed here).
        )doc",
        &moe_routing_index,
        nb::arg("indices").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("num_experts"),
        nb::kw_only(),
        nb::arg("ring_size") = 1,
        nb::arg("experts_per_device") = 0);

    ttnn::bind_function<"moe_routing_index_all_gather", NS>(
        mod,
        R"doc(
        moe_routing_index and an all-gather of x in one program (Blackhole): the all-gather (all_gather_async's
        minimal default, on its worker and mux cores in the last rows of the grid) moves x while the routing
        index runs on the other cores, so the index is hidden behind the transfer (or the other way round).

        Args:
            indices, global_expert_idx_table, num_experts: as moe_routing_index.
            x (ttnn.Tensor): the rows to gather (e.g. moe_pack_rows's packed rows), interleaved.
            dim (int): the gather dim.
            cluster_axis (int): the mesh axis to gather over.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): as all_gather_async.

        Keyword Args:
            barrier_semaphore, num_links, topology, chunks_per_sync, num_workers_per_link, num_buffers_per_channel:
                as all_gather_async.
            ring_size, experts_per_device: as moe_routing_index.
            counts_all (ttnn.Tensor, optional): moe_router_packed_all_gather's gathered counts (index_ranks; the
                indices then carry each pair's rank): the same outputs merged from the senders' ranks, no scan.
            combine_pairs (ttnn.Tensor, optional): moe_combine_pairs_buffer(indices): the per-tile pair lists for
                the combine ops are written into it too.

        Returns:
            Tuple: moe_routing_index's four tensors, then the gathered x.
        )doc",
        &moe_routing_index_all_gather,
        nb::arg("indices").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("num_experts"),
        nb::arg("x").noconvert(),
        nb::arg("dim"),
        nb::arg("cluster_axis"),
        nb::arg("multi_device_global_semaphore"),
        nb::kw_only(),
        nb::arg("barrier_semaphore") = nb::none(),
        nb::arg("num_links") = 1,
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("ring_size") = 1,
        nb::arg("experts_per_device") = 0,
        nb::arg("chunks_per_sync") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("num_buffers_per_channel") = nb::none(),
        nb::arg("counts_all") = nb::none(),
        nb::arg("combine_pairs") = nb::none());

    ttnn::bind_function<"moe_combine_pairs_buffer", NS>(
        mod,
        R"doc(
        An empty tensor for the routing index's per-tile pair lists (moe_routing_index_all_gather(combine_pairs=)),
        which the combine ops take (combine_pairs=) in place of scanning combine_row_index and the weights.

        Args:
            indices (ttnn.Tensor): moe_router_packed's routing as the index takes it (whole tiles per head).

        Returns:
            ttnn.Tensor: UINT32 ROW_MAJOR, one row per 32 rows of the indices.
        )doc",
        &moe_combine_pairs_buffer,
        nb::arg("indices").noconvert());

    ttnn::bind_function<"moe_routed_combine", NS>(
        mod,
        R"doc(
        MoE combine (Blackhole): per token row r, sum_j weights[r, j] * sum_s expert_outputs[s][combine_row_index[r, j]]
        over the pairs whose row index lies inside the expert outputs (others are not read). Reads the routed
        rows only; on the matrix unit (W @ Y per 32 rows; the weights as tf32, fp32 accumulation).

        Args:
            expert_outputs (List[ttnn.Tensor]): BFLOAT16 ROW_MAJOR (rows, d): one expert output, or the partial
                outputs of hidden slices of the experts (same rows); each pair's partial rows get its weight.
            combine_row_index (ttnn.Tensor): UINT32 ROW_MAJOR (..., k), as moe_routing_index returns it.
            weights (ttnn.Tensor): FLOAT32 ROW_MAJOR (..., k), or moe_router_packed's routing (its weights).

        Keyword Args:
            dtype (ttnn.DataType, optional): BFLOAT16 (default) or FLOAT32.
            memory_config (ttnn.MemoryConfig, optional): defaults to DRAM interleaved.
            combine_pairs (ttnn.Tensor, optional): the routing index's pair lists (moe_combine_pairs_buffer), read in
                place of scanning combine_row_index and the weights (same output).

        Returns:
            ttnn.Tensor: TILE (rows of combine_row_index, d).
        )doc",
        &moe_routed_combine,
        nb::arg("expert_outputs"),
        nb::arg("combine_row_index").noconvert(),
        nb::arg("weights").noconvert(),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("combine_pairs") = nb::none());

    ttnn::bind_function<"moe_routed_combine_reduce_scatter", NS>(
        mod,
        R"doc(
        moe_routed_combine and a reduce-scatter of its output in one program (Blackhole), the way
        matmul_reduce_scatter_async pairs a matmul with it: the combine's rows are num_batches equal batches
        ([B, 1, T, d], T = rows / B, whole tiles per ring position), written batch after batch, and
        reduce_scatter_minimal_async's ring kernels (on their own cores in the last rows of the grid) reduce-scatter
        each batch along T over cluster_axis while the next one is combined. Bit-identical to moe_routed_combine,
        then ttnn.reduce_scatter of the (1, B, T, d) result along dim 2.

        Semaphores: multi_device_global_semaphore (3) and barrier_semaphore belong to this op alone. Create them
        once, e.g. ``[ttnn.create_global_semaphore(mesh, cores, 0) for _ in range(3)]`` and one more for the barrier,
        with ``cores`` the whole compute grid, and pass the same ones to every call of this op and to no other op
        (not CCLManager's shared ones). The ring kernels count on them being 0 when a call
        starts (the start barrier keeps a neighbour from writing into this device's intermediate while it still
        runs the previous op); every call leaves them at 0, another op's counts would not.

        Args:
            expert_outputs, combine_row_index, weights: as moe_routed_combine.
            cluster_axis (int): the mesh axis of the ring.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): 3 semaphores, dedicated to this op.
            barrier_semaphore (ttnn.GlobalSemaphore): dedicated to this op.

        Keyword Args:
            num_links, topology, chunks_per_sync, num_buffers_per_channel: as reduce_scatter_minimal_async.
            num_workers_per_link (int, optional): reduce-scatter workers per direction and link (default: as
                ttnn.reduce_scatter picks for the size); they take whole grid rows from the combine.
            num_batches (int, optional): batches of rows (default 1: the reduce-scatter starts after the combine).
            dtype (ttnn.DataType, optional): BFLOAT16 (default) or FLOAT32.
            combine_pairs (ttnn.Tensor, optional): as moe_routed_combine.

        Returns:
            ttnn.Tensor: TILE (num_batches, 1, T / ring, d), this device's part of the reduced rows.
        )doc",
        &moe_routed_combine_reduce_scatter,
        nb::arg("expert_outputs"),
        nb::arg("combine_row_index").noconvert(),
        nb::arg("weights").noconvert(),
        nb::arg("cluster_axis"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("barrier_semaphore"),
        nb::kw_only(),
        nb::arg("num_links") = 1,
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("num_batches") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("chunks_per_sync") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("num_buffers_per_channel") = nb::none(),
        nb::arg("combine_pairs") = nb::none());

    ttnn::bind_function<"moe_experts_combine_reduce_scatter", NS>(
        mod,
        R"doc(
        per_core_routed_expert_moe and moe_routed_combine_reduce_scatter of its output in one program (Blackhole):
        the experts on grid rows [0, expert_rows), the combine on the rows below, the reduce-scatter on the last
        rows, so the combine and the reduce-scatter run beside the experts. Bit-identical to the two ops.

        Args:
            dispatched_buffer ... max_dispatched_tokens_per_expert: as per_core_routed_expert_moe.
            combine_row_index, weights, cluster_axis, multi_device_global_semaphore, barrier_semaphore: as
                moe_routed_combine_reduce_scatter (the expert output is its only expert output).

        Keyword Args:
            compute_kernel_config, activation, x_row_index, dispatched_buffer_tail: as per_core_routed_expert_moe.
            num_links, topology, num_batches, dtype: as moe_routed_combine_reduce_scatter.
            num_workers_per_link (int, optional): reduce-scatter workers per direction and link (default 2).
            expert_rows (int, optional): grid rows of the experts (default 0: all but the last two).
            expert_wait (int, optional): 1 (default): the combine starts once every expert core is done; 2: per
                group of rows the experts report finished.
            combine_pairs (ttnn.Tensor, optional): as moe_routed_combine.

        Returns:
            ttnn.Tensor: as moe_routed_combine_reduce_scatter.
        )doc",
        &moe_experts_combine_reduce_scatter,
        nb::arg("dispatched_buffer").noconvert(),
        nb::arg("expert_region_offsets").noconvert(),
        nb::arg("expert_token_counts").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("gate_proj").noconvert(),
        nb::arg("up_proj").noconvert(),
        nb::arg("down_proj").noconvert(),
        nb::arg("max_dispatched_tokens_per_expert"),
        nb::arg("combine_row_index").noconvert(),
        nb::arg("weights").noconvert(),
        nb::arg("cluster_axis"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("barrier_semaphore"),
        nb::kw_only(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("activation") = RoutedExpertActivation::Silu,
        nb::arg("x_row_index") = nb::none(),
        nb::arg("dispatched_buffer_tail") = nb::none(),
        nb::arg("num_links") = 1,
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("num_batches") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("expert_rows") = 0,
        nb::arg("expert_wait") = 1,
        nb::arg("combine_pairs") = nb::none());
}

}  // namespace

void bind_per_core_routed_expert(::nanobind::module_& mod) { bind_ops<"ttnn.experimental.moe_block.">(mod); }

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::operations::experimental::deepseek_prefill::detail {

void bind_per_core_routed_expert_ffn(::nanobind::module_& mod) {
    moe_block::per_core_routed_expert::bind_ops<"ttnn.experimental.deepseek_prefill.">(mod);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
