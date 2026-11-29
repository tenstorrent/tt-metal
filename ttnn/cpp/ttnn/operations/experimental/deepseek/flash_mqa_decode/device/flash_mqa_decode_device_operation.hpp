// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek::flash_mqa_decode {

// The SDPA custom matmul works on (8, 32) Q tiles: one tile row of 8 heads per core.
inline constexpr uint32_t kHeadsPerCore = 8;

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
        // Query rows per head (a DSpark verify block); 1 is the one-token path.
        uint32_t num_rows = 1;
        // num_rows > 1: true when every row attends a prefix of one shared selected_kv (per-row counts), false
        // when row j attends its own block of selected_kv rows.
        bool dense_selected = false;
        // num_rows > 1: groups of cores the rows are split over (group rg attends rows rg, rg + row_groups, ...).
        uint32_t row_groups = 1;
        // num_rows > 1: the rows are tokens of independent sessions (a B=4 batch step), each with its own position,
        // ring, dense rows and new kv row; row_groups == num_rows.
        bool independent_rows = false;
        // num_rows > 1: every row attends the ring's W newest slots and all R new rows (a DFly2 draft block).
        bool bidirectional_rows = false;
        MemoryConfig output_mem_config;
        ttnn::DeviceComputeKernelConfig compute_kernel_config;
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
        // Written in place when given (its spec must be the op's output spec), e.g. a buffer the caller keeps at a
        // fixed L1 address.
        std::optional<Tensor> output_tensor;
    };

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

    using program_factory_t = std::variant<ProgramFactory>;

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
    bool independent_rows = false,
    bool bidirectional_rows = false,
    const std::optional<ttnn::Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn::prim
