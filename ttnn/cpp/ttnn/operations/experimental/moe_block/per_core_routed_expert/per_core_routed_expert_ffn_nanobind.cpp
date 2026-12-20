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

void bind_per_core_routed_expert(::nanobind::module_& mod) {
    namespace nb = ::nanobind;
    ttnn::bind_function<"per_core_routed_expert_moe", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        Routed-expert MoE FFN for many small experts (Blackhole). The per-core path of the
        unified_routed_expert_moe family: every core runs whole experts on its own, instead of all cores
        working on one expert at a time. The row tiles of all local experts are dealt over
        the cores on device from the token counts (no host sync), balancing row tiles against weight reads.

            y_e = act(x_e @ gate_proj[e], x_e @ up_proj[e]) @ down_proj[e]

        bf16 x and hidden activations, fp32 accumulation.

        Local expert e is global expert g = global_expert_idx_table[e]; its rows
        r < min(expert_token_counts[g], max_dispatched_tokens_per_expert) are output rows
        expert_region_offsets[g] + r, read from x row x_row_index[output row]. Other output rows are not written.
        The op does no transport: x is whatever the caller's transport (all-gather, a ring hop, an all-to-all)
        delivered.

        Args:
            dispatched_buffer (ttnn.Tensor): moe_pack_rows's BFLOAT16 TILE tensor (or a tile transport of it): its
                2 KB pages hold 1024 / d rows each, row-major.
            expert_region_offsets (ttnn.Tensor): UINT32 ROW_MAJOR, one row: per global expert, its first output row.
            expert_token_counts (ttnn.Tensor): UINT32 ROW_MAJOR, one row: per global expert, its rows.
            global_expert_idx_table (ttnn.Tensor): UINT32 ROW_MAJOR, one row: local expert -> global expert.
            gate_proj (ttnn.Tensor): blocked TILE (experts, hidden / B, d, B), B a multiple of 64, bf16 / bf8_b /
                bf4_b, any memory config: each B-column hidden block contiguous, which spreads a block's reads over
                all DRAM banks. From (experts, d, hidden): ttnn.permute(ttnn.reshape(w, (experts, d, hidden // B,
                B)), (0, 2, 1, 3)).
            up_proj (ttnn.Tensor): as gate_proj.
            down_proj (ttnn.Tensor): TILE (experts, hidden, d), gate_proj's dtype.
            max_dispatched_tokens_per_expert (int): rows of one expert read at most.

        Keyword Args:
            x_row_index (ttnn.Tensor): UINT32 ROW_MAJOR, one row with an entry per output row.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): math fidelity (default HiFi2);
                fp32_dest_acc_en must be True.
            activation (ttnn.RoutedExpertActivation, optional): Silu (default), SwiGluOai, SituGlu or
                ClampedSiluGlu, with RoutedExpertActivation's constants.
            dispatched_buffer_tail (ttnn.Tensor, optional): more rows of x after dispatched_buffer's, same layout
                (e.g. the second part of x, moved by a separate transport): x row r >= R (dispatched_buffer's
                rows) is row r - R of the tail.
            l1_budget (int, optional): L1 bytes per core its circular buffers may take (0: the pinned budget, the L1
                above the allocator's base less a reserve; at most that). It sets the program; a launch where they do
                not fit below the live L1 buffers fails. A caller keeping L1 tensors across the call passes less.

        Returns:
            ttnn.Tensor: ROW_MAJOR bf16 (x_row_index entries, d).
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
        nb::arg("x_row_index").noconvert(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("activation") = RoutedExpertActivation::Silu,
        nb::arg("dispatched_buffer_tail") = nb::none(),
        nb::arg("l1_budget") = 0);

    ttnn::bind_function<"moe_pack_rows", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        Packs x's rows row-major into 2 KB tile pages (Blackhole), for a tile transport that
        per_core_routed_expert_moe reads directly (no untilize of the transported rows). Pure data movement.

        Args:
            x (ttnn.Tensor): TILE BFLOAT16 (..., rows, d): rows a multiple of 32, d a multiple of 32 dividing 1024.

        Returns:
            ttnn.Tensor: TILE BFLOAT16 (..., rows * d / 32, 32): page i holds rows i * P ... i * P + P - 1 of x,
            row-major (P = 1024 / d). A tile all-gather along dim -2 of it gives the gathered rows in device order.
        )doc",
        &moe_pack_rows,
        nb::arg("x").noconvert());

    ttnn::bind_function<"moe_pack_rows_split", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        moe_pack_rows of x's heads [0, split_heads) and [split_heads, H) into two tensors, in one program
        (Blackhole), e.g. for two transports: per_core_routed_expert_moe reads the gathered parts as
        dispatched_buffer and dispatched_buffer_tail.

        Args:
            x (ttnn.Tensor): TILE BFLOAT16 (..., H, rows, d), the dims before H 1; rows and d as moe_pack_rows.
            split_heads (int): heads in the first part, 0 < split_heads < H.

        Returns:
            Tuple[ttnn.Tensor, ttnn.Tensor]: moe_pack_rows of x[..., :split_heads, :, :] and of the rest.
        )doc",
        &moe_pack_rows_split,
        nb::arg("x").noconvert(),
        nb::arg("split_heads"));

    ttnn::bind_function<"prepare_moe_router_gate", "ttnn.experimental.moe_block.">(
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

    ttnn::bind_function<"moe_router", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        MoE router (Blackhole): exact fp32 routing logits on the matrix unit, scores, top-k and routing weights in
        one call, packed for a tile transport (an all-gather of tiles moves it fast).

        Per head h and token t: logits = x[h, t] @ gate[h] in fp32 (x and the gate in bf16 pieces whose products
        the matrix unit sums exactly, fp32 accumulation: only the order of the fp32 adds differs from an fp32
        reference); scores = sigmoid(logits) ("sigmoid") or the logits ("softmax"); the top n_activated_experts
        experts by scores + bias (ttnn.topk, stable: ties go to the lower expert), in descending order; weights =
        route_scale * s_j / sum s_j over the selected unbiased scores (softmax: s_j = exp(logit_j - logit_0), the
        softmax over the selected experts). Sigmoid routing runs in one program where the shape fits in L1 (the
        scores stay in L1), with the same result.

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
            ttnn.Tensor: the routing, UINT16 TILE (tokens, 3 * n_activated_experts) or (heads, tokens,
            3 * n_activated_experts): the expert ids (head h's are h * experts + e) in columns [0, k), the upper and
            lower halves of the weights' FLOAT32 bits in [k, 2 k) and [2 k, 3 k). moe_routing_index takes it as
            indices, moe_routed_combine as weights.
        )doc",
        &moe_router,
        nb::arg("x").noconvert(),
        nb::arg("gate").noconvert(),
        nb::arg("bias").noconvert(),
        nb::arg("n_activated_experts"),
        nb::kw_only(),
        nb::arg("route_scale") = 1.0f,
        nb::arg("score_func") = "sigmoid");

    ttnn::bind_function<"moe_router_all_gather", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        moe_router and an all-gather of rows in one program for the router scores (Blackhole): the all-gather
        (all_gather_async's minimal default, on its worker and mux cores in the last rows of the grid) moves the
        rows (e.g. a part of the packed x, from moe_pack_rows_split) while the router scores run on the other
        cores. The routing is moe_router's exactly.

        Args:
            x, gate, bias, n_activated_experts: as moe_router.
            rows (ttnn.Tensor): the rows to gather, interleaved.
            dim (int): the gather dim.
            cluster_axis (int): the mesh axis to gather over.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): as all_gather_async.

        Keyword Args:
            barrier_semaphore, num_links, topology, chunks_per_sync, num_workers_per_link, num_buffers_per_channel:
                as all_gather_async.
            route_scale, score_func: as moe_router.

        Returns:
            Tuple[ttnn.Tensor, ttnn.Tensor]: moe_router's routing, the gathered rows.
        )doc",
        &moe_router_all_gather,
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
        nb::arg("num_buffers_per_channel") = nb::none());

    ttnn::bind_function<"moe_routing_index", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        MoE routing index (Blackhole): from every token's top-k expert ids to per_core_routed_expert_moe's inputs
        and the combine's row index, on device (no host sync).

        Args:
            indices (ttnn.Tensor): moe_router's routing, UINT16 TILE (..., T, 3 k): row r is token row r of the
                experts' x. An id >= num_experts is not routed.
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
            Tuple of UINT32 tensors: expert_token_counts (1, num_experts) and expert_region_offsets (1, num_experts)
            (ROW_MAJOR: the rows each local expert computes here, its first output row; 16-row aligned regions),
            x_row_index (1, entries) (ROW_MAJOR: per output row its token row), combine_row_index (..., T, k)
            (TILE: per pair its output row, 0xFFFFFFFF if it is not computed here).
        )doc",
        &moe_routing_index,
        nb::arg("indices").noconvert(),
        nb::arg("global_expert_idx_table").noconvert(),
        nb::arg("num_experts"),
        nb::kw_only(),
        nb::arg("ring_size") = 1,
        nb::arg("experts_per_device") = 0);

    ttnn::bind_function<"moe_routing_index_all_gather", "ttnn.experimental.moe_block.">(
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
        nb::arg("num_buffers_per_channel") = nb::none());

    ttnn::bind_function<"moe_routed_combine", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        MoE combine (Blackhole): per token row r, sum_j weights[r, j] * expert_output[combine_row_index[r, j]] over
        the pairs whose row index lies inside expert_output (others are not read). Reads the routed rows only; on
        the matrix unit (W @ Y per 32 rows; the weights as tf32, fp32 accumulation).

        Args:
            expert_output (ttnn.Tensor): BFLOAT16 ROW_MAJOR (rows, d), e.g. per_core_routed_expert_moe's output.
            combine_row_index (ttnn.Tensor): moe_routing_index's (UINT32 TILE (..., T, k)).
            weights (ttnn.Tensor): moe_router's routing (its weights).

        Keyword Args:
            dtype (ttnn.DataType, optional): BFLOAT16 (default) or FLOAT32.
            pair_lists (bool, optional): combine_row_index is moe_routing_index's output, which carries each tile's
                pairs as a list in the tile's face 1; read the lists instead of scanning the index rows (default
                False; same result).
            grid_rows (int, optional): grid rows to run on (default 0: the whole compute grid).

        Returns:
            ttnn.Tensor: TILE DRAM (rows of combine_row_index, d).
        )doc",
        &moe_routed_combine,
        nb::arg("expert_output").noconvert(),
        nb::arg("combine_row_index").noconvert(),
        nb::arg("weights").noconvert(),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("pair_lists") = false,
        nb::arg("grid_rows") = 0);

    ttnn::bind_function<"moe_routed_combine_reduce_scatter", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        moe_routed_combine and a reduce-scatter of its output in one program (Blackhole), the way
        matmul_reduce_scatter_async pairs a matmul with it: the combine's rows are num_batches equal batches
        ([B, 1, T, d], T = rows / B, whole tiles per ring position), and reduce_scatter_minimal_async's ring kernels
        (on their own cores in the last rows of the grid) reduce-scatter them along T over cluster_axis. The combine
        writes the rows in the order the ring reads them (per ring step, per batch) and releases each (step, batch)
        group as it lands, so the reduce-scatter runs beside the combine. Bit-identical to moe_routed_combine, then
        ttnn.reduce_scatter of the (1, B, T, d) result along dim 2.

        Semaphores: multi_device_global_semaphore (3) and barrier_semaphore belong to this op alone. Create them
        once, e.g. ``[ttnn.create_global_semaphore(mesh, cores, 0) for _ in range(3)]`` and one more for the barrier,
        with ``cores`` the whole compute grid, and pass the same ones to every call of this op and to no other op
        (not CCLManager's shared ones). The ring kernels count on them being 0 when a call
        starts (the start barrier keeps a neighbour from writing into this device's intermediate while it still
        runs the previous op); every call leaves them at 0, another op's counts would not.

        Args:
            expert_output, combine_row_index, weights: as moe_routed_combine.
            cluster_axis (int): the mesh axis of the ring.
            multi_device_global_semaphore (List[ttnn.GlobalSemaphore]): 3 semaphores, dedicated to this op.
            barrier_semaphore (ttnn.GlobalSemaphore): dedicated to this op.

        Keyword Args:
            num_links, topology: as reduce_scatter_minimal_async (its workers per link: as ttnn.reduce_scatter picks
                them for the size; they take whole grid rows from the combine).
            num_batches (int, optional): batches of rows (default 1).
            dtype (ttnn.DataType, optional): BFLOAT16 (default) or FLOAT32.
            l1_handover (bool, optional): the combine hands its rows to the reduce-scatter through an L1 staging
                buffer (default True; about 2 / (ring_size * num_batches) of the combined rows' bytes spread over the
                cores' L1 during the call) instead of through the combined tensor in DRAM. Same result.
            pair_lists (bool, optional): combine_row_index is moe_routing_index's (or moe_routing_index_all_gather's)
                output, which carries each tile's pairs as a list in the tile's face 1; the combine reads the lists
                instead of scanning the index rows (default False; same result).

        Returns:
            ttnn.Tensor: TILE (num_batches, 1, T / ring, d), this device's part of the reduced rows.
        )doc",
        &moe_routed_combine_reduce_scatter,
        nb::arg("expert_output").noconvert(),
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
        nb::arg("l1_handover") = true,
        nb::arg("pair_lists") = false);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
