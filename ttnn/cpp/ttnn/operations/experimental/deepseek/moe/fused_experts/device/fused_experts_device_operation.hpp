// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <optional>
#include <variant>

#include "ttnn/core.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/distributed/types.hpp"
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "fused_experts_device_operation_types.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/tile.hpp>

namespace ttnn::operations::experimental::deepseek::moe::fused_experts {

// DRAM weight layout: one shard per core of the serial grid, which is kGridY rows tall and
// num_weight_shards / kGridY columns wide (8x8 at H == 4096, 10x8 at H == 5120).
inline constexpr uint32_t kGridY = 8;

// Serial path on a grid narrower than num_weight_shards / kGridY (Wormhole's 8 columns at H == 6144): each core
// takes `S` ADJACENT 64-column down shards -- a contiguous 2S-tile run of the output row -- so the grid is
// num_weight_shards / (S * kGridY) columns wide. The DRAM layout is unchanged (the reader fetches the S shards back to
// back into one slot). 1 whenever the one-shard grid fits, so wide grids behave exactly as before. S is capped at
// kMaxSerialShardsPerCore: the down block's 2S tiles share one fp32 DEST (4 tiles in half-sync).
inline constexpr uint32_t kMaxSerialShardsPerCore = 2;
inline uint32_t fused_experts_serial_shards_per_core(uint32_t num_weight_shards, uint32_t grid_x) {
    for (uint32_t s = 1; s <= kMaxSerialShardsPerCore; ++s) {
        if (num_weight_shards % (s * kGridY) == 0u && num_weight_shards / (s * kGridY) <= grid_x) {
            return s;
        }
    }
    return 1u;  // does not fit: the program factory reports the grid it needed
}

// 6-expert path: one 2-column group per expert on a 12-wide grid. gate_up splits I over the group's
// first `num_producers` cores -- the largest divisor of I/32 that fits the group, so all 2x8 = 16 at
// I/32 == 16 or 64, and 6 of them at TP12's I/32 == 6 -- on 2x9 = 18 cores (12x9 grid) when I/32
// divides by 18 but not 16. Down always runs on the group's bottom 2x8 = 16 cores, which keeps the H
// split at H/64/16 shards per core.
inline constexpr uint32_t kParallelExperts = 6;
inline constexpr uint32_t kDownCoresPerExpert = 2 * kGridY;
// The persistent op's several-row requests: the union of the rows' selections, up to rows * top_k experts, goes
// over the 6 groups round robin -- hit h to group h % 6, as its (h / 6)-th expert -- so a group runs up to this
// many experts in a row, every one's gate_up before one gather, then every one's down chained in DEST. 16: 8 rows of
// top-8 over Wormhole's 4 groups.
inline constexpr uint32_t kMaxGroupExperts = 16;

// Bytes of one chip's router candidate slot (persistent op): each row's top_k (key, id, score) words in turn and one
// more word, the slot's completion flag (FE_CAND_FLAG), 64-byte aligned.
inline uint32_t fused_experts_cand_slot_bytes(uint32_t rows, uint32_t top_k) {
    return ((rows * top_k * 3u + 1u) * 4u + 63u) & ~63u;
}

// The parallel path's group count on a grid `grid_x` wide: kParallelExperts 2-column groups when they fit (Blackhole's
// 12 of 13 columns), else as many as do (Wormhole's 8 columns: 4).
inline uint32_t fused_experts_parallel_groups(uint32_t grid_x) {
    return grid_x >= 2u * kParallelExperts ? kParallelExperts : grid_x / 2u;
}

// Several-row requests fold each down slot's H-slice s on group s % groups: the most slices one folder takes.
inline uint32_t fused_experts_fold_slices(uint32_t shards_per_core, uint32_t groups) {
    return (shards_per_core + groups - 1u) / groups;
}

// ROW_MAJOR + L1 + HEIGHT_SHARDED with a shard spec: the replicated activation row that
// `all_gather_for_matmul` multicasts onto every matmul core and that `matmul_decode` consumes in
// place as its "replicated-A" input. Each core of the shard grid holds a full [rows, H] row, so the
// op reads it locally and neither reads it from DRAM nor broadcasts it.
inline bool fused_experts_input_is_replicated(const Tensor& x) {
    if (x.layout() != tt::tt_metal::Layout::ROW_MAJOR) {
        return false;
    }
    const auto& mem = x.memory_config();
    return mem.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
           mem.buffer_type() == tt::tt_metal::BufferType::L1 && mem.shard_spec().has_value();
}

// Token rows carried by the input. A replicated row has `num_cores * rows` in dim -2 (that is what
// all_gather_for_matmul's output spec reports, so the framework's volume accounting stays honest),
// so the row count has to come from the shard height -- the same derivation matmul_decode makes in
// `m_from_replicated_shard`.
inline uint32_t fused_experts_input_rows(const Tensor& x) {
    if (fused_experts_input_is_replicated(x)) {
        return static_cast<uint32_t>(x.memory_config().shard_spec()->shape[0]);
    }
    return static_cast<uint32_t>(x.logical_shape()[-2]);
}

// A ROW_MAJOR input of several token rows (the DSpark block, or a batched decode step). A row-major
// [B, H] buffer is not a run of tiles once B > 1, so every core's writer restripes it into
// (fused_experts_compute_tile) tiles in cb_input before compute starts; see write_gate_up.cpp.
inline bool fused_experts_rm_rows(const Tensor& x) {
    return x.layout() == tt::tt_metal::Layout::ROW_MAJOR && fused_experts_input_rows(x) > 1;
}

// The persistent op's several-row request (DSpark's verify block): the requester sends its `rows` token rows
// already laid out as (rows x 32) tiles -- k_tiles of them, each its rows' 32 columns in face order -- so the
// op's ROW_MAJOR [rows, H] replica shard holds the run of compute tiles itself and cb_input is aliased over it
// like the one-row case's 1x32 faces. No core restripes anything. rows is a custom_mm in0 height.
inline bool fused_experts_persistent_rows_ok(uint32_t rows) { return rows == 1 || rows == 2 || rows == 4 || rows == 8; }

// One ROW_MAJOR row [1, H] is physically a sequence of 1x32 faces (same packing as rms_norm /
// matmul_decode), so compute uses that tile with no tilize. Several rows share one tile row of the
// smallest tile height that holds them (8x32 for 5 rows), exactly like a TILE input of that tile.
inline tt::tt_metal::Tile fused_experts_compute_tile(const Tensor& x) {
    if (x.layout() == tt::tt_metal::Layout::ROW_MAJOR) {
        return tt::tt_metal::Tile({std::bit_ceil(fused_experts_input_rows(x)), tt::constants::TILE_WIDTH});
    }
    return x.tensor_spec().tile();
}

// Fuses the per-expert routed-FFN loop
//   gate_up = matmul(x, gate_up_w[e]); act = swiglu(gate_up);
//   down = matmul(act, down_w[e]); acc += down * w[:, e]
// for all selected experts into a single device operation, where the selection comes either from the
// router's precomputed ids or from a top-k the leader kernel computes over an E-wide score row, and
// the per-token weights w are always derived on device (see tensor_args_t).
//
// Uses the descriptor-based program factory API (returns a ProgramDescriptor); the framework
// handles program construction, caching and runtime-arg patching -- no shared_variables_t or
// override_runtime_arguments required.
struct FusedExpertsDeviceOperation {
    using operation_attributes_t = fused_experts::operation_attributes_t;
    using tensor_args_t = fused_experts::tensor_args_t;
    using spec_return_value_t = fused_experts::spec_return_value_t;
    using tensor_return_value_t = fused_experts::tensor_return_value_t;

    // Distributes output tiles across the compute grid.
    struct MultiCore {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    // MultiCore plus the all-reduce epilogue: a workload factory, since the scratch and the semaphore
    // the chips exchange partials through are shared by every program of the workload.
    struct MultiCoreAllReduce {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    using program_factory_t = std::variant<MultiCore, MultiCoreAllReduce>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    // The per-expert weight DRAM addresses are baked into the kernels as compile-time args, so the
    // default (spec-only) program hash would reuse a stale program when only the weight tensors
    // change. Fold the weight addresses into the hash so different weights miss the program cache.
    static tt::tt_metal::operation::Hash compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    static std::tuple<operation_attributes_t, tensor_args_t> invoke(
        const Tensor& input_tensor,
        const std::vector<Tensor>& gate_up_weights,
        const std::vector<Tensor>& down_weights,
        uint32_t num_experts,
        uint32_t intermediate_size,
        float swiglu_limit,
        uint32_t top_k,
        float routed_scaling_factor,
        float routing_eps,
        uint32_t experts_block_size,
        bool two_hub_gather,
        const std::optional<MemoryConfig>& memory_config,
        const std::optional<Tensor>& routing_scores,
        const std::optional<Tensor>& routing_indices,
        const std::optional<Tensor>& ranking_scores,
        const std::optional<Tensor>& shared_gate_up_weights,
        const std::optional<Tensor>& shared_down_weights,
        std::optional<float> shared_swiglu_limit,
        const std::optional<Tensor>& router_weight,
        const std::optional<Tensor>& router_bias,
        const std::optional<std::vector<uint32_t>>& all_reduce_cluster_axes,
        uint32_t all_reduce_num_links,
        tt::tt_fabric::Topology all_reduce_topology,
        const std::optional<Tensor>& persistent_layer_table,
        const std::optional<tt::tt_metal::CoreCoord>& persistent_socket_core,
        const std::optional<std::vector<tt::tt_metal::distributed::MeshSocket>>& persistent_input_sockets,
        const std::optional<std::vector<Tensor>>& persistent_partials,
        bool router_sigmoid);
};

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts

namespace ttnn::prim {
ttnn::operations::experimental::deepseek::moe::fused_experts::FusedExpertsDeviceOperation::tensor_return_value_t
fused_experts(
    const Tensor& input_tensor,
    const std::vector<Tensor>& gate_up_weights,
    const std::vector<Tensor>& down_weights,
    uint32_t num_experts,
    uint32_t intermediate_size,
    float swiglu_limit,
    uint32_t top_k = 0,
    float routed_scaling_factor = 1.0F,
    float routing_eps = 0.0F,
    uint32_t experts_block_size = 0,
    bool two_hub_gather = true,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& routing_scores = std::nullopt,
    const std::optional<Tensor>& routing_indices = std::nullopt,
    const std::optional<Tensor>& ranking_scores = std::nullopt,
    const std::optional<Tensor>& shared_gate_up_weights = std::nullopt,
    const std::optional<Tensor>& shared_down_weights = std::nullopt,
    std::optional<float> shared_swiglu_limit = std::nullopt,
    const std::optional<Tensor>& router_weight = std::nullopt,
    const std::optional<Tensor>& router_bias = std::nullopt,
    const std::optional<std::vector<uint32_t>>& all_reduce_cluster_axes = std::nullopt,
    uint32_t all_reduce_num_links = 1,
    tt::tt_fabric::Topology all_reduce_topology = tt::tt_fabric::Topology::Linear,
    const std::optional<Tensor>& persistent_layer_table = std::nullopt,
    const std::optional<tt::tt_metal::CoreCoord>& persistent_socket_core = std::nullopt,
    const std::optional<std::vector<tt::tt_metal::distributed::MeshSocket>>& persistent_input_sockets = std::nullopt,
    const std::optional<std::vector<Tensor>>& persistent_partials = std::nullopt,
    bool router_sigmoid = false);
}  // namespace ttnn::prim
