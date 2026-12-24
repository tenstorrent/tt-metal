// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/value_proj_decode_device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek::flash_mqa_decode {

// The SDPA custom matmul works on (8, 32) Q tiles: one tile row of 8 heads per core.
inline constexpr uint32_t kHeadsPerCore = 8;
// Words before the keys in a row of fused_lightning_select_kv's picks: {count, 3 unused}.
inline constexpr uint32_t kPicksHeaderWords = 4;

struct FlashMqaDecodeDeviceOperation {
    struct operation_attributes_t {
        float scale = 1.0f;
        uint32_t k_chunk_size = 64;
        uint32_t num_s_blocks = 8;
        // Row of selected_kv that selected row 0 sits in.
        uint32_t selected_row_offset = 0;
        // Most ring rows attended; 0 for all of kv's rows.
        uint32_t ring_rows = 0;
        // Most selected rows attended; 0 for all of selected_kv's rows past selected_row_offset.
        uint32_t selected_rows = 0;
        // Query rows per head (a DSpark verify block); 1 is the one-token path. Without new_kv, num_rows > 1 is the
        // token-rows mode: num_rows independent one-token attentions (a speculative verify step's tokens), token j on
        // its own rows of cores over its own block of kv rows (see token_rows below).
        uint32_t num_rows = 1;
        // num_rows > 1: true when every row attends a prefix of one shared selected_kv (per-row counts), false
        // when row j attends its own block of selected_kv rows.
        bool dense_selected = false;
        // num_rows > 1: groups of cores the rows are split over (group rg attends rows rg, rg + row_groups, ...).
        uint32_t row_groups = 1;
        // V's width: the first head_dim_v columns of each K row (0: head_dim, K == V).
        uint32_t head_dim_v = 0;
        MemoryConfig output_mem_config;
        ttnn::DeviceComputeKernelConfig compute_kernel_config;
        // Token rows with w_uv / w_o: value_proj_decode runs behind the attention in the same program.
        std::optional<value_proj_decode::operation_attributes_t> value_proj;
    };

    struct tensor_args_t {
        const Tensor& q;
        const Tensor& kv;
        const Tensor& lengths;
        std::optional<Tensor> selected_kv;
        std::optional<Tensor> attention_sink;
        std::optional<Tensor> cos;
        std::optional<Tensor> sin;
        // num_rows > 1: the block's new kv rows (TILE [1, 1, 32, head_dim], row j = block row j).
        std::optional<Tensor> new_kv;
        // Token rows: fused_lightning_select_kv's picks_output and the cache's page table; kv is then the paged
        // ROW_MAJOR cache [blocks, 1, block_size, head_dim] and token j attends the rows of its first n_j picks.
        std::optional<Tensor> picks;
        std::optional<Tensor> page_table;
        // With picks: the picked rows, fetched ahead (mla.qkv_decode's mqa_rows); its cores run the op.
        std::optional<Tensor> kv_rows;
        // value_proj: value_proj_decode's weights; the output is then its output.
        std::optional<Tensor> w_uv;
        std::optional<Tensor> w_o;
    };

    // Token-rows mode: num_rows > 1 and no new_kv. q is [1, 1, num_rows * heads, head_dim] with token j's heads at rows
    // [j * heads, (j + 1) * heads) (row-major, or 32x32 TILE); token j attends kv rows [j * cap, j * cap + n_j) with
    // cap = ring_rows (or kv's rows / num_rows) and lengths [n_0, 0, n_1, 0, ...] (a [ring_valid, selected_valid] pair
    // per token, ring only); the output is row-major [1, 1, num_rows * heads, head_dim_v] (same row order), or with a
    // TILE q, TILE [1, heads, num_rows, head_dim_v] in (num_rows, 32) tiles (head h's tokens in one tile row). Runs the
    // one-token kernels on every architecture; no sink, no RoPE, no selected_kv.
    static bool token_rows(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
        return args.num_rows > 1 && !tensor_args.new_kv.has_value();
    }

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ProgramFactory {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
        static tt::tt_metal::ProgramDescriptor create_rows_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    // value_proj: one program per chip (its all-reduce talks to the chip's fabric neighbours).
    struct ValueProjFactory {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    using program_factory_t = std::variant<ProgramFactory, ValueProjFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::flash_mqa_decode

namespace ttnn::prim {

ttnn::Tensor flash_mqa_decode(
    const ttnn::Tensor& q,
    const ttnn::Tensor& kv,
    const ttnn::Tensor& lengths,
    const std::optional<ttnn::Tensor>& selected_kv,
    uint32_t selected_row_offset,
    uint32_t ring_rows,
    uint32_t selected_rows,
    const std::optional<ttnn::Tensor>& attention_sink,
    std::optional<float> scale,
    uint32_t k_chunk_size,
    uint32_t num_s_blocks,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::Tensor>& cos,
    const std::optional<ttnn::Tensor>& sin,
    const std::optional<ttnn::Tensor>& new_kv = std::nullopt,
    uint32_t num_rows = 1,
    bool dense_selected = false,
    uint32_t row_groups = 0,
    uint32_t head_dim_v = 0,
    const std::optional<ttnn::Tensor>& picks = std::nullopt,
    const std::optional<ttnn::Tensor>& page_table = std::nullopt,
    const std::optional<ttnn::Tensor>& kv_rows = std::nullopt,
    const std::optional<ttnn::Tensor>& w_uv = std::nullopt,
    const std::optional<ttnn::Tensor>& w_o = std::nullopt,
    uint32_t cluster_axis = 0,
    uint32_t num_links = 1,
    uint32_t max_packet_bytes = 2048);

}  // namespace ttnn::prim
