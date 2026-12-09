// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/tensor/tensor.hpp"

// The routing around per_core_routed_expert_moe, all on device (no host sync), transport kept out:
//   moe_pack_rows      x -> its rows row-major in 2 KB tile pages, for a tile transport the expert op reads directly
//   moe_router         x -> top-k expert ids and routing weights (exact fp32 logits)
//   moe_routing_index  ids -> the expert op's counts, region offsets and x_row_index, and each pair's output row
//   per_core_routed_expert_moe
//   moe_routed_combine expert output rows -> per token sum of weight * row
// The caller moves rows between devices (e.g. all-gather x and the ids before the index, reduce-scatter after the
// combine). With ring balancing each device also holds its ring predecessor's experts and the index moves whole
// overloaded experts to the successor per call.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// Row packing (Blackhole): x [..., rows, d] bf16 TILE (rows a multiple of 32, d a multiple of 32 dividing 1024) ->
// [..., rows * d / 32, 32] bf16 TILE whose 2 KB pages hold x's rows row-major, 1024 / d per page, in order. A tile
// CCL moves pages unchanged (an all-gather along dim -2 gives the gathered rows in device order), and
// per_core_routed_expert_moe reads rows from such a tensor directly: no untilize of the transported rows.
ttnn::Tensor moe_pack_rows(const ttnn::Tensor& x);

// moe_pack_rows of x [..., H, rows, d] (dims before the heads 1) into two tensors in one program: heads
// [0, split_heads) and [split_heads, H) (0 < split_heads < H), e.g. to move them by separate transports.
// per_core_routed_expert_moe reads the two (gathered) parts as dispatched_buffer and dispatched_buffer_tail.
std::tuple<ttnn::Tensor, ttnn::Tensor> moe_pack_rows_split(const ttnn::Tensor& x, uint32_t split_heads);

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
// Returns (routing, gathered rows).
std::tuple<ttnn::Tensor, ttnn::Tensor> moe_router_packed_all_gather(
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
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt);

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
// index's four tensors and the gathered x.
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
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt);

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
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt);

// moe_routed_combine and a reduce-scatter of its output in one program (Blackhole), the way
// matmul_reduce_scatter_async pairs a matmul with it: the combine's rows are num_batches equal batches ([B, 1, T, d],
// T = rows / B, whole tiles per ring position), written batch after batch, and reduce_scatter_minimal_async's ring
// kernels (on their own cores in the last grid rows) reduce-scatter each batch along T over cluster_axis while the next
// is combined. Returns the reduce-scatter's output [B, 1, T / ring, d]; bit-identical to moe_routed_combine, then
// ttnn.reduce_scatter of [1, B, T, d] along dim 2 (same ring kernels and reduction order).
//
// Semaphores (the caller's): multi_device_global_semaphore (3) and barrier_semaphore must be dedicated to this op:
// created once (ttnn.create_global_semaphore on cores covering the whole compute grid, initial value 0) and passed to
// every call of it, never to another op. The ring kernels count on them being 0 when a call starts (the start barrier
// is what keeps a neighbour from writing into this device's intermediate while this device still runs the op before);
// every call leaves them at 0, but another op's counts on the same addresses would not be.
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
    std::optional<uint32_t> num_buffers_per_channel = std::nullopt);

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn {
using operations::experimental::moe_block::per_core_routed_expert::moe_pack_rows;
using operations::experimental::moe_block::per_core_routed_expert::moe_pack_rows_split;
using operations::experimental::moe_block::per_core_routed_expert::moe_routed_combine;
using operations::experimental::moe_block::per_core_routed_expert::moe_routed_combine_reduce_scatter;
using operations::experimental::moe_block::per_core_routed_expert::moe_router;
using operations::experimental::moe_block::per_core_routed_expert::moe_router_packed;
using operations::experimental::moe_block::per_core_routed_expert::moe_router_packed_all_gather;
using operations::experimental::moe_block::per_core_routed_expert::moe_routing_index;
using operations::experimental::moe_block::per_core_routed_expert::moe_routing_index_all_gather;
using operations::experimental::moe_block::per_core_routed_expert::prepare_moe_router_gate;
}  // namespace ttnn
