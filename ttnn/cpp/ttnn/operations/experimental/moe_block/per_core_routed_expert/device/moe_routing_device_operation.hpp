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
// top_k > 0 (sigmoid scores only; router_topk_fused_supported): the top-k and the weights in the same program, the
// scores never leave L1: (routing, an unused tile), the packed routing [H, T, 3 top_k] UINT16 TILE of moe_router_topk.
struct MoeRouterScoresDeviceOperation {
    struct operation_attributes_t {
        bool apply_sigmoid = true;
        uint32_t top_k = 0;
        float route_scale = 1.0f;
        // with top_k > 0: each pair's rank among the device's pairs of its expert (token order) in the routing's
        // columns [3 top_k, 4 top_k) and the device's pairs per global expert in the second output (u32 words in
        // 2 KB pages of a UINT16 TILE [1, 32, 32 * pages]): moe_routing_index_all_gather merges these
        bool index_ranks = false;
        // with top_k > 0: both data-movement RISCs select (rows 0-15 / 16-31 of each unit); MOE_ROUTER_SPLIT_SELECT=1
        bool split_select = false;
        // with top_k > 0, MOE_ROUTER_SELECT_OPTS bits: 1 the selection's scan with the L0 data cache on, 2 the scan
        // narrowed by the SFPU's group maxima (router_select_opts_requested)
        uint32_t select_opts = 0;

        static constexpr auto attribute_names = std::forward_as_tuple(
            "apply_sigmoid", "top_k", "route_scale", "index_ranks", "split_select", "select_opts");
        auto attribute_values() const {
            return std::forward_as_tuple(apply_sigmoid, top_k, route_scale, index_ranks, split_select, select_opts);
        }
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
    CoreCoord grid_size,
    const std::optional<Tensor>& pack_rest = std::nullopt,
    uint32_t pack_rest_units = 0);

// MOE_ROUTER_SPLIT_SELECT=1 (read per call; an op attribute, in the hash): the fused router's selection on both
// data-movement RISCs.
bool router_split_select_requested();

// MOE_ROUTER_SELECT_OPTS (read per call; an op attribute, in the hash; default 0): bit 0 the fused router's selection
// scans with the data-movement RISC's L0 data cache on, bit 1 it scans only the groups at or above the SFPU's group
// maxima threshold (bit-identical selection).
uint32_t router_select_opts_requested();

// MOE_INDEX_OPTS (read per call; an op attribute, in the hash; default 0): bit 0 moe_routing_index's per-pair passes
// with the slot map, counts and running positions in the data-movement RISC's local data RAM and its L0 data cache on
// while it reads the ids (same outputs).
uint32_t routing_index_opts_requested();

// Whether the fused router (scores + top-k + weights in one program) runs this shape on grid_size's cores: sigmoid
// scores, top_k <= 16, its CBs (the whole head's gate pieces resident) within L1.
bool router_topk_fused_supported(
    const Tensor& x, const Tensor& gate, uint32_t top_k, bool apply_sigmoid, CoreCoord grid_size);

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
        // MOE_INDEX_OPTS (routing_index_opts_requested): bit 0 the per-pair passes with their tables in the RISC's
        // local data RAM and the L0 data cache on (same outputs)
        uint32_t index_opts = 0;

        static constexpr auto attribute_names =
            std::forward_as_tuple("num_experts", "ring_size", "experts_per_device", "index_opts");
        auto attribute_values() const {
            return std::forward_as_tuple(num_experts, ring_size, experts_per_device, index_opts);
        }
    };
    struct tensor_args_t {
        Tensor indices;
        Tensor global_expert_idx_table;
        // the senders' pairs per expert (moe_router_packed_all_gather with index_ranks; the indices then carry each
        // pair's rank): the outputs are merged from these instead of scanned (moe_routing_index_merge.cpp)
        std::optional<Tensor> counts_all = std::nullopt;
        // written as well when given (combine_pairs_spec): per 32-row tile of the indices, its routed pairs
        std::optional<Tensor> combine_pairs = std::nullopt;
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
        // MOE_COMBINE_OPTS (combine_options(); read when the op is launched, so in the program hash). With
        // combine_pairs: bit 1 = the weight matrices built on the writer RISC (the reader only reads rows).
        uint32_t opts = 0;

        static constexpr auto attribute_names =
            std::forward_as_tuple("output_dtype", "output_memory_config", "pipelined", "opts");
        auto attribute_values() const {
            return std::forward_as_tuple(output_dtype, output_memory_config, pipelined, opts);
        }
    };
    struct tensor_args_t {
        std::vector<Tensor> expert_outputs;
        Tensor combine_row_index;
        Tensor weights;
        // moe_routing_index's pair lists (combine_pairs_spec), written with combine_row_index: the combine takes each
        // token tile's routed pairs and weights from them instead of scanning combine_row_index and the weights
        std::optional<Tensor> combine_pairs = std::nullopt;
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
        bool first_only = false;  // with split_heads: only the first part (heads [0, split_heads))
        bool noc_copy = false;    // the tile -> row reorder as 32-byte NoC writes within the core (MOE_PACK_NOC=1)
        // > 0: x is [..., rows, H * d] (leading dims 1) with H = column_heads heads side by side in its columns (no
        // nlp_create_qkv_heads before), packed as [1, H, rows, d] would be
        uint32_t column_heads = 0;
        static constexpr auto attribute_names =
            std::forward_as_tuple("split_heads", "first_only", "noc_copy", "column_heads");
        auto attribute_values() const { return std::forward_as_tuple(split_heads, first_only, noc_copy, column_heads); }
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

// MOE_COMBINE_OPTS (a bit mask, 0 when unset): see MoeRoutedCombineDeviceOperation::operation_attributes_t::opts.
uint32_t combine_options();
constexpr uint32_t COMBINE_OPT_WRITER_W = 2;

// The pair lists moe_routing_index writes for the combine (combine_pairs): per 32-row tile of the indices [..., T, k]
// (T a multiple of 32, rows flattened) one page of combine_pairs_page_words(k) u32: word 0 the tile's routed pairs n,
// then from word 4 n entries of two words in token order, then choice order (the order of the combine's sum):
// (row in the expert outputs | token in the tile << 24, the pair's fp32 weight). Rows < 2^24.
uint32_t combine_pairs_page_words(uint32_t top_k);
tt::tt_metal::TensorSpec combine_pairs_spec(const Tensor& indices);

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
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    bool apply_sigmoid,
    uint32_t top_k = 0,
    float route_scale = 1.0f);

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
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const std::optional<ttnn::Tensor>& combine_pairs = std::nullopt);

std::vector<ttnn::Tensor> moe_pack_rows(
    const ttnn::Tensor& x, uint32_t split_heads = 0, bool first_only = false, uint32_t column_heads = 0);

}  // namespace ttnn::prim
