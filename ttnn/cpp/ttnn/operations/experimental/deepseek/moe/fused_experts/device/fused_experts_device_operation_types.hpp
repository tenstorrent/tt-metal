// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::experimental::deepseek::moe::fused_experts {

// The TP all-reduce fused onto the end of the op: each chip's [1, H] partial is summed over
// `cluster_axis` of the mesh, or over every chip of a 2D mesh when it is unset, and every chip
// reduced over ends with the same sum.
//
// Plain aggregate, reflected member by member like operation_attributes_t. Declaring
// attribute_names / attribute_values() as well makes ttsl's to_json_t ambiguous for it.
struct FusedAllReduceParams {
    std::optional<uint32_t> cluster_axis;
    // Chips reduced over, resolved from the input's mesh in `invoke`.
    uint32_t ring_size{};
    uint32_t num_links = 1;
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear;
};

// The persistent op: launched once, it serves requesters, each a request D2D socket and a partials buffer.
// Every chip receives on each request socket; a page is one token row -- a 64-byte header whose first word is
// the layer id, then the [1, H] bf16 row -- and the pages of all the requests, taken round robin as they
// arrive, go through the op's pipeline one after another. There is no cross-chip reduce: every chip sends its
// partial [1, H] row, in num_links parts, straight to every chip of the row's requester, into that chip's slot
// of the requester's partials buffer, and the requester sums the chips' partials (persistent_moe_request). A
// page whose layer id is not below num_layers (0xFFFFFFFF by convention) closes its requester; once every
// requester is closed, every kernel stops.
//
// The socket and buffer objects are the caller's; the op only takes their addresses (they are allocated in
// lockstep, so one address serves every chip) and the routes to them.
// Kernel array bounds: requesters, and sends per requester.
constexpr uint32_t kMaxPersistentRequesters = 8;
constexpr uint32_t kMaxPersistentRoutes = 16;
// A sender's fabric connections: one per direction its partials leave in.
constexpr uint32_t kMaxPersistentConnections = 4;

struct FusedPersistentParams {
    uint32_t num_layers{};
    // The control core (logical), outside the worker grid, where every request socket's endpoint lives.
    tt::tt_metal::CoreCoord socket_core;
    // One row's bytes, and the op's chips: the slots of a partials buffer.
    uint32_t row_bytes{};
    uint32_t num_chips{};
    // Per requester.
    std::vector<uint32_t> input_socket_config_addresses;
    std::vector<uint32_t> partials_addresses;
    // Sum cores per link: a link's part of a row splits evenly over them (each its own packet).
    uint32_t sub_parts{};
    // Per requester, per sum core (in the row's order): its NoC coordinates.
    std::vector<std::vector<uint32_t>> sum_core_noc_xs;
    std::vector<std::vector<uint32_t>> sum_core_noc_ys;
    // Per chip of the op (its linear index, its slot), per requester: the sends to that requester's chips (see
    // d2d_routes), as the kernel reads them.
    std::vector<std::vector<std::vector<uint32_t>>> partials_route_args;
    // Per chip of the op: its senders' fabric connections, one per direction its sends leave in (a requester's
    // all leave in one), by the neighbour each is opened toward; and per requester, the one its sends take.
    std::vector<std::vector<uint32_t>> partials_connection_mesh_ids;
    std::vector<std::vector<uint32_t>> partials_connection_chip_ids;
    std::vector<std::vector<uint32_t>> partials_connection_index;
};

// Non-tensor parameters of the fused routed-expert FFN.
struct operation_attributes_t {
    // Number of routing-selected experts to actually run: the size of the union of the token rows'
    // selections. Must be in [1, gate_up_weights.size()]. Every selected expert is evaluated for
    // every token row, its down output scaled by that row's routing weight (zero where the row did
    // not select it), and summed into the [1, B, H] output.
    uint32_t num_experts{};

    // SwiGLU intermediate size (I). gate_up weights are [H, 2I], down weights are [I, H].
    uint32_t intermediate_size{};

    // Clamp limit applied inside the SwiGLU activation: silu(clamp(gate, max=limit)) * clamp(up, -limit, limit).
    float swiglu_limit{};

    // The same clamp for the fused shared expert (unused without one). +inf leaves it unclamped.
    float shared_swiglu_limit{};

    // How many experts' SwiGLU activations are resident in L1 at once, i.e. the size of the expert
    // blocks the op processes in sequence. 0 means "all `num_experts` in one block".
    //
    // This is the knob that decouples `num_experts` from L1. The gathered activation block is the
    // dominant L1 consumer -- it lives on EVERY core -- and it is sized by this value, not by
    // `num_experts`, so a batch whose tokens select disjoint experts (up to 32 * top_k of them) runs
    // by streaming the experts through in blocks. Each expert is still fetched from DRAM exactly
    // once; the cost of a smaller block is one extra gather/broadcast synchronization per block.
    // Blocking also double-buffers that activation block so the blocks can pipeline, so the largest
    // usable value is about half what a single block allows.
    uint32_t experts_block_size{};

    // Router top-k width: how many expert ids each token row of `routing_indices` carries, or, when
    // `ranking_scores` is used, how many experts the on-device ranking selects per token. The op
    // reads/selects exactly this many ids per token and normalizes over exactly this many scores,
    // so it is the router's k, not a bound. It must be given explicitly (non-zero) whenever the
    // selection comes from `ranking_scores`, since there is no id tensor to infer it from.
    uint32_t top_k{};

    // The per-token routing weights are the selected scores renormalized to sum to 1 and scaled:
    //   w[b, i] = routed_scaling_factor * s[b, i] / (sum_j s[b, j] + routing_eps),
    // matching the reference's normalize-then-scale tail.
    float routed_scaling_factor{};
    float routing_eps{};
    // The in-op router's score function: sqrt(softplus(logit)) (DeepSeek V4) by default, sigmoid(logit) (DeepSeek V3 /
    // GLM) when set. The ranking is score + router_bias either way.
    bool router_sigmoid{false};

    // Split the per-block activation gather + broadcast across two hubs (the multicast rectangle's
    // two opposite corners), each multicasting half the I dim on its own NoC. This halves the
    // gather ingress and the broadcast egress per hub and gives the two directions a NoC each, at
    // the cost of two completion increments per block. False keeps the original single-hub pipeline
    // (one gather target, one multicast sender). Both shapes run the same kernel code; the flag only
    // selects how many hubs the host registers.
    bool two_hub_gather = true;

    tt::tt_metal::MemoryConfig output_memory_config{};

    // Set when the op all-reduces its output over a mesh axis itself (MultiCoreAllReduce).
    std::optional<FusedAllReduceParams> all_reduce;

    // Set for the persistent op (MultiCoreAllReduce over the whole mesh, with `layer_table`).
    std::optional<FusedPersistentParams> persistent;
};

// All tensors flowing in/out of the operation. This op is the concrete example of an op that takes
// an *array* of tensors: one gate_up / down weight tensor per expert.
//
// B token rows are computed together, with B <= 32 so they occupy a single tile row: activations are
// [1, 1, B, H].
//
// Expert selection/scaling is fully on-device (no host-side `expert_ids` / "hit" list). The
// selection itself reaches the op in one of three forms, and exactly one of them is provided:
//
//   * `router_weight` (+ `router_bias`) -- the learned router itself. The op runs the gate matmul,
//     sqrt(softplus), the bias add and the top-k on cores of its own, next to the expert grid, and
//     weights the winners by their scores. No routing tensor exists outside the op.
//
//   * `routing_indices` -- the router's own top-k output: each token row carries its k selected
//     expert ids (a `ttnn.topk` index output, or an `ttnn.embedding` gather from a frozen table).
//     The op reads and dedups them. This is the original form.
//   * `ranking_scores` -- the E-wide score row the router would have ranked (possibly a
//     bias-corrected copy). The op finds each token's top-k itself, inside the leader kernel, and
//     that becomes the selection. This removes the separate `ttnn.topk` launch and the DRAM
//     round-trip of its id output, and it is the only form that can rank on scores that never
//     leave the op.
//
// With ids or a ranking row the per-token weights come from `routing_scores` at the selected experts,
// normalized and scaled by the op itself -- so nothing has to scatter k values out to E columns that
// would then be scanned straight back down to k.
struct tensor_args_t {
    // Activations, [1, 1, B, H] with B <= 32 token rows. TILE, or ROW_MAJOR (decode: one row is
    // loaded as 1x32 compute tiles with no tilize, several are restriped into bit_ceil(B)-row tiles).
    const Tensor& input_tensor;

    // Selected expert ids, [1, 1, B, top_k] TILE, in their native tile layout: either UINT16 (the
    // index output of `ttnn.topk`, consumed unmodified) or BFLOAT16 (a `ttnn.embedding` gather from
    // a frozen id table, which is the only dtype that op gathers; exact for E <= 256). Empty when
    // `ranking_scores` drives the selection instead.
    std::optional<Tensor> routing_indices;

    // Per-expert scores, [1, 1, B, E] bfloat16 -- the UNBIASED router scores. TILE, or ROW_MAJOR
    // (one decode stick per token). The op gathers s[b, selected_ids[b, j]] from these, so it
    // must be the score tensor the selection was derived from (the ranking may have used a
    // bias-corrected copy of it). Required with `routing_indices` / `ranking_scores`, absent with
    // `router_weight`.
    std::optional<Tensor> routing_scores;

    // Scores to RANK on, [1, 1, B, E] bfloat16 -- TILE or ROW_MAJOR. Same shape and
    // dtype rules as `routing_scores`. When present the op selects each token's `top_k` largest
    // entries itself (inside the leader kernel, which already reads the whole score row) instead
    // of reading `routing_indices`; the weights still come from `routing_scores` at those ids, so
    // "rank on the biased row, weight with the unbiased one" is one op with no host-side topk.
    // Pass the same tensor as `routing_scores` when the two coincide (the op reads it once).
    std::optional<Tensor> ranking_scores;

    // One gate_up weight tensor per expert, each [H, 2I] (matmul-ready / transposed).
    std::vector<Tensor> gate_up_weights;

    // One down weight tensor per expert, each [I, H] (matmul-ready / transposed).
    std::vector<Tensor> down_weights;

    // The always-active shared expert, computed alongside the routed ones with weight 1 for every
    // token; both or neither are given. gate_up is [H, 2*Is] with gate/up interleaved per I-tile
    // (DRAM ND-sharded [H, 64], one [gate_32 | up_32] shard per I-tile); down is [Is, H] DRAM
    // ND-sharded [32, 64], so shard (t, h) is I-tile t of H-slice h. Is need not equal the routed I,
    // and the dtype may differ from the routed weights'.
    std::optional<Tensor> shared_gate_up_weights;
    std::optional<Tensor> shared_down_weights;

    // The learned router, run inside the op (6-expert path, one replicated token row): scores =
    // sqrt(softplus(x @ router_weight)), ranked on scores + router_bias. `router_weight` is [H, E]
    // TILE, ND-sharded [H, 32] so each shard is one 32-expert tile column: in L1, round-robin over the
    // router cores, or in DRAM, which they stream; `router_bias` is
    // the [1, 1, 1, E] bfloat16 ROW_MAJOR bias row, DRAM interleaved. Both or neither are given.
    std::optional<Tensor> router_weight;
    std::optional<Tensor> router_bias;

    // Persistent op only: [num_layers, 16 + 2E] uint32 ROW_MAJOR, DRAM interleaved, one row per layer:
    // [layer id, shared gate_up, shared down, router gate, router bias, 0 x 11, E gate_up, E down] buffer
    // addresses. Every layer's weights share the layouts of the tensors above (which are any one layer's)
    // and stay resident while the op runs; mesh buffers sit at one address on every chip, so one table
    // serves the whole mesh.
    std::optional<Tensor> layer_table;
};

using spec_return_value_t = tt::tt_metal::TensorSpec;

using tensor_return_value_t = Tensor;

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts
