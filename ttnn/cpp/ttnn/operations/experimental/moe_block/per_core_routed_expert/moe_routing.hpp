// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "device/per_core_routed_expert_ffn_types.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/tensor/tensor.hpp"

// The routing around per_core_routed_expert_moe, all on device (no host sync). The caller moves rows between devices.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// Row packing (Blackhole): x [..., rows, d] bf16 TILE (rows a multiple of 32, d a multiple of 32 dividing 1024) ->
// [..., rows * d / 32, 32] bf16 TILE whose 2 KB pages hold x's rows row-major, 1024 / d per page, in order. A tile
// CCL moves pages unchanged (an all-gather along dim -2 gives the gathered rows in device order), and
// per_core_routed_expert_moe reads rows from such a tensor directly: no untilize of the transported rows.
ttnn::Tensor moe_pack_rows(const ttnn::Tensor& x, uint32_t first_heads = 0);

// moe_pack_rows of x [..., H, rows, d] (dims before the heads 1) into two tensors in one program: heads
// [0, split_heads) and [split_heads, H) (0 < split_heads < H), e.g. to move them by separate transports.
// per_core_routed_expert_moe reads the two (gathered) parts as dispatched_buffer and dispatched_buffer_tail.
// column_heads > 0: x is [..., rows, H * d] (leading dims 1) with the H heads side by side in its columns (no
// nlp_create_qkv_heads before), split as [1, H, rows, d] would be.
std::tuple<ttnn::Tensor, ttnn::Tensor> moe_pack_rows_split(
    const ttnn::Tensor& x, uint32_t split_heads, uint32_t column_heads = 0);

// The gate [d, E] or [H, d, E] (host, FLOAT32) split into bf16 pieces for moe_router: a host TILE BFLOAT16 tensor
// [H, kGatePieces * d, E] (kGatePieces = 7) to move to the device (or shard like the gate). Once per gate.
ttnn::Tensor prepare_moe_router_gate(const ttnn::Tensor& gate);

// Router (Blackhole): x [T, d] or [H, T, d] bf16 TILE, gate from prepare_moe_router_gate, bias [1, E] or [H, 1, E]
// fp32 TILE (the score correction bias: selection only). Per head h, row t:
//   logits = x[h, t] @ gate[h] exactly in fp32 (bf16 pieces on the matrix unit with fp32 accumulation; only the
//   order of the fp32 adds differs from an fp32 reference), scores = sigmoid(logits) (score_func "sigmoid") or the
//   logits ("softmax"); the top n_activated_experts experts by scores + bias (ttnn.topk, stable: ties go to the lower
//   expert), in descending order; weights = route_scale * s_j / sum_j s_j of their unbiased scores (softmax: s_j =
//   exp(logit_j - logit_0), the softmax over the selected experts).
// Returns (weights fp32, indices uint32), ROW_MAJOR [T, k] or [H, T, k]; head h's ids are h * E + e (global over the
// heads, as moe_routing_index takes them).
std::tuple<ttnn::Tensor, ttnn::Tensor> moe_router(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale = 1.0f,
    const std::string& score_func = "sigmoid");

// moe_router with the routing packed for a tile transport: one UINT16 TILE tensor [T, 3 k] or [H, T, 3 k] (2 KB per
// 32 rows for k <= 10), the ids in columns [0, k) (heads x experts < 65535; 0xFFFF: no row), the weights' upper fp32
// halves in [k, 2 k) and lower halves in [2 k, 3 k) (the weights exactly). moe_routing_index takes it as its indices
// and moe_routed_combine as its weights.
ttnn::Tensor moe_router_packed(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    float route_scale = 1.0f,
    const std::string& score_func = "sigmoid");

// moe_router_packed and an all-gather of `rows` (e.g. a part of the packed x) in one program for the router scores
// (Blackhole): the all-gather (all_gather_async's minimal default, on its worker and mux cores in the last rows of the
// grid) moves the rows while the router scores run on the other cores; the top-k and the weights follow as in
// moe_router_packed. The routing is moe_router_packed's exactly. The all-gather takes all_gather_async's arguments.
// Returns (routing, gathered rows); gather_routing (the fused top-k): (routing, gathered rows, the routing
// all-gathered on dim 2 as [1, H, ring * T, 3 k]), the routing's all-gather a second phase of the same workers.
// index_ranks (with gather_routing): each pair's rank among its device's pairs of its expert in the routing's padding
// columns [3 k, 4 k), and every device's pairs per expert gathered (returned after the routing all-gather), for
// moe_routing_index_all_gather(counts_all=...).
// pack_rest_from > 0 (the fused top-k): last, x's heads [pack_rest_from, H) packed as moe_pack_rows_split's rest.
std::vector<ttnn::Tensor> moe_router_packed_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    uint32_t n_activated_experts,
    const ttnn::Tensor& rows,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore = std::nullopt,
    uint32_t num_links = 1,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring,
    float route_scale = 1.0f,
    const std::string& score_func = "sigmoid",
    std::optional<uint32_t> chunks_per_sync = std::nullopt,
    std::optional<uint32_t> num_workers_per_link = std::nullopt,
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt,
    bool gather_routing = false,
    uint32_t pack_rest_from = 0,
    bool index_ranks = false);

// Routing index (Blackhole): indices [..., k] uint32 ROW_MAJOR (row r = token row r of the expert input x; an id >=
// num_experts is not routed), global_expert_idx_table [L] (local expert -> global expert, as for
// per_core_routed_expert_moe). Returns, uint32 ROW_MAJOR:
//   expert_token_counts [1, num_experts], expert_region_offsets [1, num_experts]: the rows each local expert computes
//     here and its first output row (regions packed, 16-row aligned; 0 for the other experts),
//   x_row_index [1, entries]: per output row, the token row it reads (rows of an expert in token order),
//   combine_row_index [..., k]: per (row, choice) its output row, or 0xFFFFFFFF if it is not computed here (UINT32
//     TILE when the indices are moe_router_packed's tiled routing).
// ring_size > 1: ring balancing. Global expert g belongs to device (g / experts_per_device) % ring_size; each device's
// table lists its own experts first, then its ring predecessor's (whose weights it also holds), and indices hold every
// row's routing (the same on all devices). Per call a ring flow over the devices' loads moves the largest whole
// experts of an overloaded device to its successor; every device computes the same plan.
std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size = 1,
    uint32_t experts_per_device = 0);

// moe_routing_index and an all-gather of x in one program (Blackhole): the all-gather (all_gather_async's minimal
// default, on its worker and mux cores in the last rows of the grid) moves x while the routing index runs on the
// other cores; neither waits for the other. The same arguments as moe_routing_index, then x and the all-gather's
// (dim, cluster_axis, semaphores, link and worker settings, as all_gather_async takes them). Returns the routing
// index's four tensors and the gathered x. counts_all (moe_router_packed_all_gather with index_ranks, its indices
// carrying the ranks): the index merged from the senders' ranks and counts, the same outputs without the scan.
std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index_all_gather(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    const ttnn::Tensor& x,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore = std::nullopt,
    uint32_t num_links = 1,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring,
    uint32_t ring_size = 1,
    uint32_t experts_per_device = 0,
    std::optional<uint32_t> chunks_per_sync = std::nullopt,
    std::optional<uint32_t> num_workers_per_link = std::nullopt,
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt,
    const std::optional<ttnn::Tensor>& counts_all = std::nullopt,
    const std::optional<ttnn::Tensor>& combine_pairs = std::nullopt);

// An (empty) tensor for the pair lists the routing index writes for the combine when given it (combine_pairs=): per
// 32 rows of the indices (moe_router_packed's routing, whole tiles per head) their routed pairs and weights. The
// combine ops take it (combine_pairs=) in place of scanning combine_row_index and the weights; same output.
ttnn::Tensor moe_combine_pairs_buffer(const ttnn::Tensor& indices);

// Combine (Blackhole): out[r] = sum_j weights[r, j] * sum_s expert_outputs[s][combine_row_index[r, j]] over the pairs
// whose row index is inside the expert outputs (rows past them are not read). expert_outputs: bf16 ROW_MAJOR
// [rows, d] partial outputs with the same rows (hidden slices of the experts: each pair's partial rows get its
// weight), or one full output. combine_row_index / weights [..., k] uint32 / fp32 ROW_MAJOR (or moe_routing_index's
// tiled combine_row_index, moe_router_packed's routing as the weights). On the matrix unit: per 32 rows W @ Y over
// their routed rows (the weights to the source register's 10 mantissa bits, as tf32), fp32 accumulation. Returns
// [N, d] TILE (N = rows of combine_row_index), bf16 or fp32.
ttnn::Tensor moe_routed_combine(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    const std::optional<tt::tt_metal::DataType>& dtype = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<ttnn::Tensor>& combine_pairs = std::nullopt);

// moe_routed_combine and a reduce-scatter of its output in one program (Blackhole): the combine writes num_batches
// batches ([B, 1, T, d]) and the reduce-scatter reduces each along T while the next is combined. Returns
// [B, 1, T / ring, d], bit-identical to moe_routed_combine then ttnn.reduce_scatter.
// The semaphores must be dedicated to this op (created once over the whole compute grid, initial value 0): the ring
// kernels count on them being 0 when a call starts, which another op's counts on the same addresses would break.
ttnn::Tensor moe_routed_combine_reduce_scatter(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    uint32_t num_links = 1,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring,
    uint32_t num_batches = 1,
    const std::optional<tt::tt_metal::DataType>& dtype = std::nullopt,
    std::optional<uint32_t> chunks_per_sync = std::nullopt,
    std::optional<uint32_t> num_workers_per_link = std::nullopt,
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt,
    const std::optional<ttnn::Tensor>& combine_pairs = std::nullopt);

// per_core_routed_expert_moe and moe_routed_combine_reduce_scatter of its output in one program (Blackhole): the
// experts on grid rows [0, expert_rows) (0: all but the last two), the combine on the rows below, the reduce-scatter
// (num_workers_per_link workers, default 2) on the last rows. expert_wait 1: the combine starts when every expert
// core has written its rows; 2: per group the experts finish (kernels/combine_order.hpp, first num_batches - 1 heads
// whole). Bit-identical to the two ops.
ttnn::Tensor moe_experts_combine_reduce_scatter(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    uint32_t max_dispatched_tokens_per_expert,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<ttnn::Tensor>& x_row_index,
    const std::optional<ttnn::Tensor>& dispatched_buffer_tail,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    uint32_t num_batches,
    const std::optional<tt::tt_metal::DataType>& dtype,
    std::optional<uint32_t> num_workers_per_link,
    uint32_t expert_rows,
    uint32_t expert_wait,
    const std::optional<ttnn::Tensor>& combine_pairs = std::nullopt);

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn {
using operations::experimental::moe_block::per_core_routed_expert::moe_pack_rows;
using operations::experimental::moe_block::per_core_routed_expert::moe_pack_rows_split;
using operations::experimental::moe_block::per_core_routed_expert::moe_routed_combine;
using operations::experimental::moe_block::per_core_routed_expert::moe_experts_combine_reduce_scatter;
using operations::experimental::moe_block::per_core_routed_expert::moe_routed_combine_reduce_scatter;
using operations::experimental::moe_block::per_core_routed_expert::moe_router;
using operations::experimental::moe_block::per_core_routed_expert::moe_router_packed;
using operations::experimental::moe_block::per_core_routed_expert::moe_router_packed_all_gather;
using operations::experimental::moe_block::per_core_routed_expert::moe_routing_index;
using operations::experimental::moe_block::per_core_routed_expert::moe_routing_index_all_gather;
using operations::experimental::moe_block::per_core_routed_expert::prepare_moe_router_gate;
}  // namespace ttnn
