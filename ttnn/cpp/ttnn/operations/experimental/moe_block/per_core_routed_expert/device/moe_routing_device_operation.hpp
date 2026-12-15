// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

// The routing ops around per_core_routed_expert_moe (moe_routing.hpp): router scores and top-k, routing index,
// combine, and the row packing of x for its transport. One program each on the whole compute grid; buffer addresses are
// common runtime args bound to their buffers, so a cache hit only patches addresses.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// x [H, T, d] bf16 TILE, gate pieces [H, kGatePieces * d, E] bf16 TILE, bias [H, 1, E] fp32 TILE ->
// (scores, biased scores) [H, T, E] fp32 TILE.
struct MoeRouterScoresDeviceOperation {
    struct operation_attributes_t {
        bool apply_sigmoid = true;

        static constexpr auto attribute_names = std::forward_as_tuple("apply_sigmoid");
        auto attribute_values() const { return std::forward_as_tuple(apply_sigmoid); }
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
tt::tt_metal::ProgramDescriptor router_scores_descriptor(
    const MoeRouterScoresDeviceOperation::operation_attributes_t& op,
    const MoeRouterScoresDeviceOperation::tensor_args_t& t,
    MoeRouterScoresDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size);

// (scores [H, T, E] fp32 TILE, selected / selected_values: ttnn.topk's ids / values of the biased scores
// [H, T, top_k + 1] UINT32 / fp32 TILE (not stable: ties are resolved here), biased scores [H, T, E] fp32 TILE) ->
// (weights fp32, indices uint32) [H, rows_per_head, top_k] ROW_MAJOR, or packed: (routing) [H, rows_per_head,
// 3 top_k] UINT16 TILE, the ids, then the weights' upper and lower fp32 halves.
struct MoeRouterTopkDeviceOperation {
    struct operation_attributes_t {
        uint32_t top_k = 0;
        uint32_t rows_per_head = 0;
        float route_scale = 1.0f;
        bool softmax = false;
        bool packed = false;

        static constexpr auto attribute_names =
            std::forward_as_tuple("top_k", "rows_per_head", "route_scale", "softmax", "packed");
        auto attribute_values() const {
            return std::forward_as_tuple(top_k, rows_per_head, route_scale, softmax, packed);
        }
    };
    struct tensor_args_t {
        Tensor scores;
        Tensor selected;
        Tensor selected_values;
        Tensor biased_scores;
    };
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

// indices [..., top_k] uint32 ROW_MAJOR, global_expert_idx_table [L] -> (expert_token_counts [1, G],
// expert_region_offsets [1, G], x_row_index [1, entries], combine_row_index [..., top_k]), uint32 ROW_MAJOR.
struct MoeRoutingIndexDeviceOperation {
    struct operation_attributes_t {
        uint32_t num_experts = 0;
        uint32_t ring_size = 1;
        uint32_t experts_per_device = 1;

        static constexpr auto attribute_names = std::forward_as_tuple("num_experts", "ring_size", "experts_per_device");
        auto attribute_values() const { return std::forward_as_tuple(num_experts, ring_size, experts_per_device); }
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

// The routing index's program on the cores [0, grid_size.x) x [0, grid_size.y) (the rest stay free, e.g. for a CCL).
tt::tt_metal::ProgramDescriptor routing_index_descriptor(
    const MoeRoutingIndexDeviceOperation::operation_attributes_t& op,
    const MoeRoutingIndexDeviceOperation::tensor_args_t& t,
    MoeRoutingIndexDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size);

// expert_outputs: S partial outputs [rows, d] bf16 ROW_MAJOR (same shape and memory config), combine_row_index /
// weights [..., top_k] uint32 / fp32 ROW_MAJOR -> [N, d] TILE (bf16 or fp32).
struct MoeRoutedCombineDeviceOperation {
    struct operation_attributes_t {
        tt::tt_metal::DataType output_dtype = tt::tt_metal::DataType::BFLOAT16;
        tt::tt_metal::MemoryConfig output_memory_config;
        // the reader reads the next token tile's routing while this one's rows are read (MOE_COMBINE_PIPE=1)
        bool pipelined = false;

        static constexpr auto attribute_names =
            std::forward_as_tuple("output_dtype", "output_memory_config", "pipelined");
        auto attribute_values() const { return std::forward_as_tuple(output_dtype, output_memory_config, pipelined); }
    };
    struct tensor_args_t {
        std::vector<Tensor> expert_outputs;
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
};

// A consumer of the combine's output in the same program (e.g. a reduce-scatter): after each batch of rows is written
// (and its writes have landed), the semaphore `semaphore` (a program semaphore id) on each of `cores` (NoC
// coordinates) is incremented once.
// MOE_COMBINE_PIPE=1 (read when the op is launched; an attribute, so in the program hash): the combine's reader reads
// the next token tile's routing while this tile's rows are read.
bool combine_pipelined_enabled();

// step_order: instead, the rows are written in the order a ring reduce-scatter of ring_size positions on ring position
// ring_index consumes them (per ring step, per batch: kernels/combine_order.hpp), and the semaphore is incremented
// once per (step, batch) group, as each lands.
struct CombineSignal {
    std::vector<CoreCoord> cores;
    uint32_t semaphore = 0;
    bool step_order = false;
    uint32_t ring_size = 0;
    uint32_t ring_index = 0;
    bool skip_combine = false;  // diagnostic (wrong output): step order with no rows combined
    // step order: the first whole_batches batches are a group each (kernels/combine_order.hpp)
    uint32_t whole_batches = 0;
    // the combine's cores are logical rows [grid_y0, grid_y0 + grid_size.y)
    uint32_t grid_y0 = 0;
    // the expert outputs are produced in the same program: 1 = the combine waits for expert_target increments of its
    // semaphore before its first rows; 2 = before group k's rows, for k + 1 (one per finished group, in order)
    uint32_t expert_wait = 0;
    uint32_t expert_target = 0;
};

// The combine's program on the cores [0, grid_size.x) x [0, grid_size.y), its rows in num_batches equal batches of
// whole tiles (written batch after batch), with an optional signal per batch. num_batches = 1 and no signal: the plain
// combine.
tt::tt_metal::ProgramDescriptor routed_combine_descriptor(
    const MoeRoutedCombineDeviceOperation::operation_attributes_t& op,
    const MoeRoutedCombineDeviceOperation::tensor_args_t& t,
    Tensor& out,
    CoreCoord grid_size,
    uint32_t num_batches = 1,
    const std::optional<CombineSignal>& signal = std::nullopt,
    uint32_t* expert_semaphore = nullptr);  // with signal->expert_wait: the semaphore id the producer increments

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

std::tuple<ttnn::Tensor, ttnn::Tensor> moe_router_scores(
    const ttnn::Tensor& x, const ttnn::Tensor& gate, const ttnn::Tensor& bias, bool apply_sigmoid);

std::vector<ttnn::Tensor> moe_router_topk(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& selected,
    const ttnn::Tensor& selected_values,
    const ttnn::Tensor& biased_scores,
    uint32_t top_k,
    uint32_t rows_per_head,
    float route_scale,
    bool softmax,
    bool packed);

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size,
    uint32_t experts_per_device);

ttnn::Tensor moe_routed_combine(
    const std::vector<ttnn::Tensor>& expert_outputs,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    tt::tt_metal::DataType output_dtype,
    const tt::tt_metal::MemoryConfig& output_memory_config);

std::vector<ttnn::Tensor> moe_pack_rows(const ttnn::Tensor& x, uint32_t split_heads = 0);

}  // namespace ttnn::prim
