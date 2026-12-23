// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_fusion.hpp"

namespace ttnn::prim {

struct SolSDPAParams {
    std::optional<float> scale;
    std::size_t logical_n = 0;
    uint32_t ring_size = 1;
    tt::tt_metal::MemoryConfig output_memory_config;
    ttnn::operations::transformer::SDPAProgramConfig program_config;
    DeviceComputeKernelConfig compute_kernel_config;
    int32_t band = -1;
    // Flattened half-open [start, stop) token ranges: [start0, stop0, start1, stop1, ...].
    std::vector<uint32_t> sink_ranges_flat;
    bool dense_prefix_queries = false;
    uint32_t block_size = 64;
    CoreCoord ccl_core_grid_offset = CoreCoord(0, 0);
    std::optional<experimental::prim::RingAttentionAllGatherAsyncParams> all_gather_operation_attributes;
    std::optional<experimental::prim::RingAttentionAllGatherAsyncInputs> all_gather_tensor_args;

    SolSDPAParams(
        std::optional<float> scale,
        std::size_t logical_n,
        uint32_t ring_size,
        tt::tt_metal::MemoryConfig output_memory_config,
        ttnn::operations::transformer::SDPAProgramConfig program_config,
        DeviceComputeKernelConfig compute_kernel_config,
        int32_t band,
        std::vector<uint32_t> sink_ranges_flat,
        bool dense_prefix_queries,
        uint32_t block_size,
        CoreCoord ccl_core_grid_offset,
        std::optional<experimental::prim::RingAttentionAllGatherAsyncParams> all_gather_operation_attributes,
        std::optional<experimental::prim::RingAttentionAllGatherAsyncInputs> all_gather_tensor_args) :
        scale(scale),
        logical_n(logical_n),
        ring_size(ring_size),
        output_memory_config(std::move(output_memory_config)),
        program_config(std::move(program_config)),
        compute_kernel_config(compute_kernel_config),
        band(band),
        sink_ranges_flat(std::move(sink_ranges_flat)),
        dense_prefix_queries(dense_prefix_queries),
        block_size(block_size),
        ccl_core_grid_offset(ccl_core_grid_offset),
        all_gather_operation_attributes(std::move(all_gather_operation_attributes)),
        all_gather_tensor_args(std::move(all_gather_tensor_args)) {}

    uint32_t block_tiles() const { return block_size / tt::constants::TILE_HEIGHT; }
    uint32_t num_sinks() const { return static_cast<uint32_t>(sink_ranges_flat.size() / 2); }

    static constexpr auto attribute_names = std::forward_as_tuple(
        "scale",
        "logical_n",
        "ring_size",
        "output_memory_config",
        "program_config",
        "compute_kernel_config",
        "band",
        "sink_ranges_flat",
        "dense_prefix_queries",
        "block_size",
        "ccl_core_grid_offset",
        "all_gather_operation_attributes",
        "all_gather_tensor_args");

    auto attribute_values() const {
        return std::make_tuple(
            std::cref(scale),
            std::cref(logical_n),
            std::cref(ring_size),
            std::cref(output_memory_config),
            std::cref(program_config),
            std::cref(compute_kernel_config),
            std::cref(band),
            std::cref(sink_ranges_flat),
            std::cref(dense_prefix_queries),
            std::cref(block_size),
            std::cref(ccl_core_grid_offset),
            std::cref(all_gather_operation_attributes),
            std::cref(all_gather_tensor_args));
    }
};

struct SolSDPAInputs {
    Tensor input_q;
    Tensor input_k;
    Tensor input_v;
    Tensor pooled_k;
    std::optional<Tensor> pooled_v;
    Tensor thresholds;
    std::optional<Tensor> gathered_k;
    std::optional<Tensor> gathered_v;
    std::optional<Tensor> exact_block_mask;
    std::optional<Tensor> logical_n_tensor;
    std::optional<Tensor> density_stats;

    uint32_t local_kv_seq_len() const { return static_cast<uint32_t>(input_k.logical_shape()[2]); }
};

constexpr size_t SOL_SDPA_OUTPUT_IDX = 0;
using SolSDPAResult = Tensors;
using SolSDPAResultSpec = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttnn::prim
