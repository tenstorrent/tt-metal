// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "unified_routed_expert_ffn.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>

#include "device/unified_routed_expert_ffn_device_operation.hpp"
#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/creation/creation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn {

ttnn::Tensor unified_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gate_projs,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    uint32_t max_dispatched_tokens_per_expert,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<std::vector<ttnn::Tensor>>& gate_biases,
    const std::optional<std::vector<ttnn::Tensor>>& up_biases,
    const std::optional<std::vector<ttnn::Tensor>>& down_biases,
    uint32_t min_active_tokens,
    uint32_t max_active_tokens,
    uint32_t l1_end,
    const std::optional<ttnn::Tensor>& x_row_index,
    bool output_row_major,
    uint32_t zero_output_row,
    const std::optional<ttnn::Tensor>& weight_pages,
    const std::optional<ttnn::Tensor>& gate_up_weight_source,
    const std::optional<ttnn::Tensor>& down_weight_source,
    const std::optional<ttnn::Tensor>& up_weight_source,
    uint32_t gate_up_k_stride,
    uint32_t down_k_stride,
    uint32_t weights_n_gate_up,
    uint32_t weights_n_down,
    uint32_t weights_k_gate_up,
    uint32_t weights_k_down,
    const std::optional<tt::tt_metal::DataType>& weights_dtype,
    const std::optional<tt::tt_metal::Tile>& weights_tile) {
    // Single fused device op across ALL local experts. This builds ONE program
    // whose reader/compute/writer kernels iterate over every local expert.
    TT_FATAL(
        gate_projs.size() == up_projs.size() && gate_projs.size() == down_projs.size(),
        "gate/up/down projection lists must have the same length (got {}, {}, {})",
        gate_projs.size(),
        up_projs.size(),
        down_projs.size());

    // Table-addressed weights: weight_pages and both sources together, and no weight lists.
    const int page_args = static_cast<int>(weight_pages.has_value()) +
                          static_cast<int>(gate_up_weight_source.has_value()) +
                          static_cast<int>(down_weight_source.has_value());
    TT_FATAL(
        page_args == 0 || page_args == 3,
        "weight_pages, gate_up_weight_source and down_weight_source must be given together or all omitted (got {} "
        "of 3)",
        page_args);
    const bool from_pages = page_args == 3;
    // up_weight_source is the optional fourth: up's tiles in their own allocation (table mode only).
    TT_FATAL(
        from_pages || !up_weight_source.has_value(),
        "up_weight_source needs weight_pages, gate_up_weight_source and down_weight_source");
    uint32_t experts_per_chip = static_cast<uint32_t>(gate_projs.size());
    if (from_pages) {
        TT_FATAL(
            gate_projs.empty(),
            "with weight_pages the gate/up/down projection lists must be empty (got {} entries)",
            gate_projs.size());
        TT_FATAL(weights_dtype.has_value(), "weight_pages needs weights_dtype (the weight tiles' data format)");
        TT_FATAL(
            weights_n_gate_up > 0 && weights_n_down > 0 && weights_k_gate_up > 0 && weights_k_down > 0,
            "weight_pages needs weights_n_gate_up, weights_n_down, weights_k_gate_up and weights_k_down > 0 (got {}, "
            "{}, {}, {})",
            weights_n_gate_up,
            weights_n_down,
            weights_k_gate_up,
            weights_k_down);
        // One table row per local expert: 2 words per entry, n_gu gate + n_gu up + n_d down entries.
        const uint64_t row_words = 2ull * (2ull * weights_n_gate_up + weights_n_down);
        const auto& pshape = weight_pages->logical_shape();
        TT_FATAL(
            pshape.rank() >= 2 && static_cast<uint64_t>(pshape[-1]) == row_words,
            "weight_pages must be [experts, {}] (2 * (2 * weights_n_gate_up + weights_n_down) uint32 per expert), "
            "got shape {}",
            row_words,
            pshape);
        experts_per_chip = static_cast<uint32_t>(pshape.volume() / row_words);
        // The sources are byte buffers (only their addresses are used), so weights_tile describes the tiles: the
        // normal 32x32 tile or the same tile transposed (faces and within them, as ttnn.matmul reads one).
        if (weights_tile.has_value()) {
            TT_FATAL(
                weights_tile->get_height() == tt::constants::TILE_HEIGHT &&
                    weights_tile->get_width() == tt::constants::TILE_WIDTH &&
                    weights_tile->get_transpose_within_face() == weights_tile->get_transpose_of_faces(),
                "weights_tile must be a 32x32 tile, transposed or not, got {}",
                *weights_tile);
        }
    } else {
        TT_FATAL(
            gate_up_k_stride == 0 && down_k_stride == 0 && weights_n_gate_up == 0 && weights_n_down == 0 &&
                weights_k_gate_up == 0 && weights_k_down == 0 && !weights_dtype.has_value() &&
                !weights_tile.has_value(),
            "gate_up_k_stride / down_k_stride / weights_n_* / weights_k_* / weights_dtype / weights_tile apply only "
            "with weight_pages (the weight tensors carry their own dtype and tile)");
    }
    TT_FATAL(experts_per_chip > 0, "Need at least one expert per chip");

    // Optional per-expert biases (gpt-oss): all three lists together or none,
    // each the same length as the weight lists (one bias per local expert).
    const int bias_lists = static_cast<int>(gate_biases.has_value()) + static_cast<int>(up_biases.has_value()) +
                           static_cast<int>(down_biases.has_value());
    TT_FATAL(
        bias_lists == 0 || bias_lists == 3,
        "gate/up/down bias lists must all be provided together or all omitted (got {} of 3)",
        bias_lists);
    const bool has_bias = bias_lists == 3;
    if (has_bias) {
        TT_FATAL(
            gate_biases->size() == experts_per_chip && up_biases->size() == experts_per_chip &&
                down_biases->size() == experts_per_chip,
            "bias lists must have one entry per local expert ({}), got ({}, {}, {})",
            experts_per_chip,
            gate_biases->size(),
            up_biases->size(),
            down_biases->size());
    }
    const std::vector<ttnn::Tensor> gate_biases_v = has_bias ? *gate_biases : std::vector<ttnn::Tensor>{};
    const std::vector<ttnn::Tensor> up_biases_v = has_bias ? *up_biases : std::vector<ttnn::Tensor>{};
    const std::vector<ttnn::Tensor> down_biases_v = has_bias ? *down_biases : std::vector<ttnn::Tensor>{};

    // Per-expert M in tiles: every local expert is sized to the same
    // max_dispatched_tokens_per_expert. The program config (including the M-axis
    // chunk size) is built once from this M by the program factory and reused for
    // every expert.
    const uint32_t m_tiles = (max_dispatched_tokens_per_expert + 31) / 32;

    // The input layout selects the output strategy (unchanged from the retired
    // per-expert composite):
    //   * TILE bf8 buffer -> write IN PLACE (output == dispatched_buffer). The
    //     reader reads x before the writer drains cb_out for the same rows, so a
    //     row's write is ordered after its read via the CB chain; chunks cover
    //     disjoint rows and experts touch disjoint regions, so no expert can
    //     disturb another. No allocation, no up-front fill.
    //   * ROW_MAJOR bf16 buffer -> the op tilizes x and packs bf8 internally, so
    //     input and output differ in layout and dtype and cannot alias. One
    //     shared TILE bf8 output is allocated for all experts; each writes its
    //     own region. Left uninitialized (downstream combine reads only written
    //     rows, bounded per expert).
    const bool x_is_row_major = dispatched_buffer.layout() == tt::tt_metal::Layout::ROW_MAJOR;
    // x_row_index: dispatched_buffer is the token-ordered input and the output has one row per index entry.
    ttnn::Shape out_shape = dispatched_buffer.logical_shape();
    if (x_row_index.has_value()) {
        TT_FATAL(x_is_row_major, "x_row_index needs a ROW_MAJOR dispatched_buffer");
        out_shape[-2] = x_row_index->logical_shape()[-1];
    }
    //   * output_row_major (row-major input only): the shared output is ROW_MAJOR bf16 instead, for a consumer
    //     that gathers rows (no untilize of the whole buffer).
    TT_FATAL(!output_row_major || x_is_row_major, "output_row_major needs a ROW_MAJOR dispatched_buffer");
    const ttnn::Tensor output =
        x_is_row_major ? ttnn::empty(
                             out_shape,
                             output_row_major ? tt::tt_metal::DataType::BFLOAT16 : tt::tt_metal::DataType::BFLOAT8_B,
                             output_row_major ? tt::tt_metal::Layout::ROW_MAJOR : tt::tt_metal::Layout::TILE,
                             dispatched_buffer.device(),
                             tt::tt_metal::MemoryConfig{
                                 tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM})
                       : dispatched_buffer;

    return ttnn::prim::unified_routed_expert_moe(
        dispatched_buffer,
        gate_projs,
        up_projs,
        down_projs,
        expert_token_counts,
        global_expert_idx_table,
        expert_region_offsets,
        output,
        m_tiles,
        experts_per_chip,
        x_is_row_major,
        compute_kernel_config.has_value() ? std::optional<ttnn::DeviceComputeKernelConfig>(*compute_kernel_config)
                                          : std::nullopt,
        activation,
        gate_biases_v,
        up_biases_v,
        down_biases_v,
        min_active_tokens,
        max_active_tokens,
        l1_end,
        x_row_index,
        zero_output_row,
        weight_pages,
        gate_up_weight_source,
        down_weight_source,
        up_weight_source,
        gate_up_k_stride,
        down_k_stride,
        weights_n_gate_up,
        weights_n_down,
        weights_k_gate_up,
        weights_k_down,
        weights_dtype.value_or(tt::tt_metal::DataType::BFLOAT8_B),
        weights_tile);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn
