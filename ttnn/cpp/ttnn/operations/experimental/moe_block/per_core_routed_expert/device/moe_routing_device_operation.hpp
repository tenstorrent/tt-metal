// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/program_descriptor_patching.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

// The routing ops around per_core_routed_expert_moe (moe_routing.hpp): router scores and top-k, routing index,
// combine, and the row packing of x for its transport. One program each on the whole compute grid; buffer addresses are
// common runtime args bound to their buffers, so a cache hit only patches addresses.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// x [H, T, d] bf16 TILE, gate pieces [H, kGatePieces * d, E] bf16 TILE, bias [H, 1, E] fp32 TILE ->
// (scores, biased scores) [H, T, E] fp32 TILE; or with top_k > 0, the fused router (sigmoid scores; the top-k and
// weights in the same program, the scores kept in L1; router_topk_fused_supported): (routing, an unused tile), the
// routing as moe_router_topk's [H, T, 3 top_k] UINT16 TILE.
struct MoeRouterScoresDeviceOperation {
    struct operation_attributes_t {
        bool apply_sigmoid = true;
        uint32_t top_k = 0;
        float route_scale = 1.0f;

        static constexpr auto attribute_names = std::forward_as_tuple("apply_sigmoid", "top_k", "route_scale");
        auto attribute_values() const { return std::forward_as_tuple(apply_sigmoid, top_k, route_scale); }
    };
    struct tensor_args_t {
        Tensor x;
        Tensor gate;
        Tensor bias;
    };
    using spec_return_value_t = std::tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

// The router scores' program on the cores [0, grid_size.x) x [0, grid_size.y) (the rest stay free, e.g. for a CCL).
// The fused router's row words (common runtime args of its kernels): tile rows per head, rows per head (logical),
// work units (heads x tile rows). x [heads, rows, d].
std::array<uint32_t, 3> router_row_words(const Tensor& x);

tt::tt_metal::ProgramDescriptor router_scores_descriptor(
    const MoeRouterScoresDeviceOperation::operation_attributes_t& op,
    const MoeRouterScoresDeviceOperation::tensor_args_t& t,
    MoeRouterScoresDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size);

// Whether the fused router (MoeRouterScoresDeviceOperation with top_k > 0) runs this shape on grid_size's cores.
bool router_topk_fused_supported(
    const Tensor& x, const Tensor& gate, uint32_t top_k, bool apply_sigmoid, CoreCoord grid_size);

// (scores [H, T, E] fp32 TILE, selected / selected_values: ttnn.topk's ids / values of the biased scores
// [H, T, top_k + 1] UINT32 / fp32 TILE (not stable: ties are resolved here), biased scores [H, T, E] fp32 TILE) ->
// routing [H, rows_per_head, 3 top_k] UINT16 TILE: the ids, then the weights' upper and lower fp32 halves.
struct MoeRouterTopkDeviceOperation {
    struct operation_attributes_t {
        uint32_t top_k = 0;
        uint32_t rows_per_head = 0;
        float route_scale = 1.0f;
        bool softmax = false;

        static constexpr auto attribute_names =
            std::forward_as_tuple("top_k", "rows_per_head", "route_scale", "softmax");
        auto attribute_values() const { return std::forward_as_tuple(top_k, rows_per_head, route_scale, softmax); }
    };
    struct tensor_args_t {
        Tensor scores;
        Tensor selected;
        Tensor selected_values;
        Tensor biased_scores;
    };
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

// indices: the router's routing [..., T, 3 top_k] UINT16 TILE, global_expert_idx_table [L] -> (expert_token_counts
// [1, G], expert_region_offsets [1, G], x_row_index [1, entries]: uint32 ROW_MAJOR; combine_row_index [..., T, top_k]
// uint32 TILE).
struct MoeRoutingIndexDeviceOperation {
    struct operation_attributes_t {
        uint32_t num_experts = 0;
        uint32_t ring_size = 1;
        uint32_t experts_per_device = 1;
        // > 0: the most token rows a call takes; the scan's L1 layout is sized for it and the rows are runtime words,
        // so one program serves every row count up to it (moe_routing_index_all_gather leaves the rows out of its
        // hash). 0: sized for the call's rows.
        uint32_t row_capacity = 0;
        // > 0: x_row_index (and so the expert output) holds at most this many entries (a multiple of 16) instead of
        // every route's; the rows past it are not written (the expert op and the combine skip them). counts and
        // offsets then have 16 more entries: counts[num_experts] = the entries the call needed (> entries_capacity:
        // an overflow, the caller runs the call again without the capacity).
        uint32_t entries_capacity = 0;

        static constexpr auto attribute_names = std::forward_as_tuple(
            "num_experts", "ring_size", "experts_per_device", "row_capacity", "entries_capacity");
        auto attribute_values() const {
            return std::forward_as_tuple(num_experts, ring_size, experts_per_device, row_capacity, entries_capacity);
        }
    };
    struct tensor_args_t {
        Tensor indices;
        Tensor global_expert_idx_table;
    };
    using spec_return_value_t = std::
        tuple<tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec, tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::tuple<Tensor, Tensor, Tensor, Tensor>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

// The routing index's row words (common runtime args at routing_index_rows_arg(grid_size) of both kernels): token
// rows, rows per chunk, chunks, rows of a head in indices, x_row_index entries.
std::array<uint32_t, 5> routing_index_row_words(
    const MoeRoutingIndexDeviceOperation::operation_attributes_t& op,
    const MoeRoutingIndexDeviceOperation::tensor_args_t& t,
    CoreCoord grid_size);
// The counts / offsets width: num_experts, plus 16 with entries_capacity (counts[num_experts]: the entries needed).
uint32_t routing_index_counts_width(const MoeRoutingIndexDeviceOperation::operation_attributes_t& op);
uint32_t routing_index_rows_arg(CoreCoord grid_size);

// The routing index's program on the cores [0, grid_size.x) x [0, grid_size.y) (the rest stay free, e.g. for a CCL).
tt::tt_metal::ProgramDescriptor routing_index_descriptor(
    const MoeRoutingIndexDeviceOperation::operation_attributes_t& op,
    const MoeRoutingIndexDeviceOperation::tensor_args_t& t,
    MoeRoutingIndexDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size);

// expert_output [rows, d] bf16 ROW_MAJOR, combine_row_index (the routing index's), weights (the router's routing) ->
// [N, d] TILE (bf16 or fp32), DRAM.
struct MoeRoutedCombineDeviceOperation {
    struct operation_attributes_t {
        tt::tt_metal::DataType output_dtype = tt::tt_metal::DataType::BFLOAT16;

        static constexpr auto attribute_names = std::forward_as_tuple("output_dtype");
        auto attribute_values() const { return std::forward_as_tuple(output_dtype); }
    };
    struct tensor_args_t {
        Tensor expert_output;
        Tensor combine_row_index;
        Tensor weights;
    };
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

// x [..., rows, d] bf16 TILE -> [..., rows * d / 32, 32] bf16 TILE whose 2 KB pages hold x's rows row-major.
// split_heads > 0 (x [..., H, rows, d] with leading dims 1): two outputs, heads [0, split_heads) and
// [split_heads, H) ([..., split_heads, rows * d / 32, 32] and [..., H - split_heads, ...]), in one program.
struct MoePackRowsDeviceOperation {
    struct operation_attributes_t {
        uint32_t split_heads = 0;
        static constexpr auto attribute_names = std::forward_as_tuple("split_heads");
        auto attribute_values() const { return std::forward_as_tuple(split_heads); }
    };
    struct tensor_args_t {
        Tensor x;
    };
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    // One program for every row count: the hash leaves x's rows out, and the row-derived words (the tile-rows and
    // the first output's) are common runtime args, rewritten on each cache hit.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static std::vector<tt::tt_metal::DynamicRuntimeArg> get_dynamic_runtime_args(
        const operation_attributes_t&,
        const tensor_args_t&,
        const tensor_return_value_t&,
        const std::optional<ttnn::MeshCoordinate>& = std::nullopt);
};

// A ring reduce-scatter of ring_size positions (ring position ring_index) consuming the combine's output in the same
// program: the rows are written in the order it reads them (per ring step, per batch: kernels/combine_order.hpp), and
// the semaphore `semaphore` (a program semaphore id) on each of `cores` (NoC coordinates) is incremented once per
// (step, batch) group, once every combine core's writes of the group have landed.
struct CombineSignal {
    std::vector<CoreCoord> cores;
    uint32_t semaphore = 0;
    uint32_t ring_size = 0;
    uint32_t ring_index = 0;
};

// The combine's program on the cores [0, grid_size.x) x [0, grid_size.y), its rows in num_batches equal batches of
// whole tiles (written batch after batch), or in the signal's order with a signal per group. num_batches = 1 and no
// signal: the plain combine.
tt::tt_metal::ProgramDescriptor routed_combine_descriptor(
    const MoeRoutedCombineDeviceOperation::operation_attributes_t& op,
    const MoeRoutedCombineDeviceOperation::tensor_args_t& t,
    Tensor& out,
    CoreCoord grid_size,
    uint32_t num_batches = 1,
    const std::optional<CombineSignal>& signal = std::nullopt);

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

std::tuple<ttnn::Tensor, ttnn::Tensor> moe_router_scores(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    bool apply_sigmoid,
    uint32_t top_k = 0,
    float route_scale = 1.0f);

ttnn::Tensor moe_router_topk(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& selected,
    const ttnn::Tensor& selected_values,
    const ttnn::Tensor& biased_scores,
    uint32_t top_k,
    uint32_t rows_per_head,
    float route_scale,
    bool softmax);

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size,
    uint32_t experts_per_device);

ttnn::Tensor moe_routed_combine(
    const ttnn::Tensor& expert_output,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    tt::tt_metal::DataType output_dtype);

std::vector<ttnn::Tensor> moe_pack_rows(const ttnn::Tensor& x, uint32_t split_heads = 0);

}  // namespace ttnn::prim
