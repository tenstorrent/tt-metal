// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt_stl/small_vector.hpp>

#include "ttnn/operations/experimental/fused_msda/fused_msda.hpp"
#include "ttnn/operations/experimental/fused_msda/device/kernels/msda_value_layout.hpp"

namespace ttnn::operations::experimental::fused_msda {

using fused_msda_value_layout::ValueLayout;
using ttnn::experimental::MSDAReferenceMode;
using ttnn::experimental::MSDAValueLayout;

// Problem geometry, derived once from the tensor shapes + spatial_shapes and
// shared by validation, the output spec and the program factory. Keeping the
// derivation in one place is what stops the three from drifting.
struct MSDAShapes {
    uint32_t batch = 0;                   // B
    uint32_t num_keys = 0;                // S = sum_l H_l * W_l
    uint32_t num_heads = 0;               // H
    uint32_t head_dim = 0;                // D
    uint32_t num_queries = 0;             // Q
    uint32_t num_levels = 0;              // L
    uint32_t num_points = 0;              // P
    uint32_t num_refs = 0;                // R (V2 only; 0 for V1)
    bool locations_packed = false;        // sampling_locations/offsets given as (B, Q, H, L*P*2) or (B, Q, H*L*P*2)
    bool locations_heads_packed = false;  // sampling_locations/offsets given as (B, Q, H*L*P*2)
    bool weights_packed = false;          // attention_weights given as (B, Q, H, L*P)
    ValueLayout value_layout = ValueLayout::Canonical;
};

// One DFB, or with `scratch` one kernel-private L1 arena (scratchpad), of the
// program; `name` is its spec name.
struct MSDACircularBufferSpec {
    std::string_view name;
    bool scratch = false;
    uint32_t total_size = 0;
    uint32_t page_size = 0;
    tt::DataFormat data_format = tt::DataFormat::Invalid;
};

using MSDACircularBufferPlan = ttsl::SmallVector<MSDACircularBufferSpec>;

struct FusedMSDAOperation {
    // Batches the valid_counts common arg covers. The reader, compute and writer each take it, and they share the
    // kernel config buffer (about 70 KB on WH/BH) with the kernel binaries: 1024 batches take 12 KB of it. Past it a
    // host num_valid_queries list is rejected, and without counts the kernels take no counts arg and every query is
    // valid.
    static constexpr uint32_t max_host_valid_counts = 1024;

    struct operation_attributes_t {
        MemoryConfig output_memory_config;
        // (H_0, W_0, H_1, W_1, ...) — flattened so the attribute hashes with the
        // framework's default reflection-based hasher.
        ttsl::SmallVector<uint32_t> spatial_shapes_hw;
        bool align_corners = false;
        bool locations_in_grid_space = false;
        bool from_offsets = false;
        MSDAReferenceMode reference_mode = MSDAReferenceMode::Level;
        // HeadMajor is caller-declared (see MSDAValueLayout); Auto resolves to
        // canonical or packed by value's rank.
        MSDAValueLayout value_layout = MSDAValueLayout::Auto;

        // Per-batch count of queries to compute; empty means all of them unless
        // device_valid_counts.
        ttsl::SmallVector<uint32_t> num_valid_queries;
        // The counts come from tensor_args_t::num_valid_queries_tensor, read on
        // device, instead of the host list above.
        bool device_valid_counts = false;

        // Program-cache key and the attributes op reports print. List every field
        // that changes compile-time args, circular buffers, or the kernel, in both
        // tuples. Omitting one is a silent cache hit on the wrong program.
        // num_valid_queries stays off this list: it only changes the valid_counts
        // common arg, which override_runtime_arguments re-applies on every hit.
        // Adding it here misses the cache for every distinct count.
        static constexpr auto attribute_names = std::forward_as_tuple(
            "output_memory_config",
            "spatial_shapes_hw",
            "align_corners",
            "locations_in_grid_space",
            "from_offsets",
            "reference_mode",
            "device_valid_counts",
            "value_layout");
        auto attribute_values() const {
            return std::forward_as_tuple(
                output_memory_config,
                spatial_shapes_hw,
                align_corners,
                locations_in_grid_space,
                from_offsets,
                reference_mode,
                device_valid_counts,
                value_layout);
        }
    };

    struct tensor_args_t {
        const Tensor& value;
        const Tensor& attention_weights;
        // V1 supplies sampling_locations; V2 supplies reference_points +
        // sampling_offsets. Exactly one of the two groups is engaged, selected
        // by operation_attributes_t::from_offsets.
        std::optional<Tensor> sampling_locations;
        std::optional<Tensor> reference_points;
        std::optional<Tensor> sampling_offsets;
        // (B,) uint32 per-batch valid query counts, engaged iff
        // operation_attributes_t::device_valid_counts.
        std::optional<Tensor> num_valid_queries_tensor;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& attrs, const tensor_args_t& tensor_args, tensor_return_value_t& output);

        // Re-applies on a cache hit the valid_counts common arg, which follows the
        // hash-excluded num_valid_queries, and rebinds the tensors. With
        // device_valid_counts only the tensors change.
        static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& attrs,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// Derives (and fully validates) the problem geometry. Throws with a descriptive
// TT_FATAL on any inconsistency. require_value_row_major is false only for the
// L1-fit query, which runs before value is converted to ROW_MAJOR.
MSDAShapes derive_shapes(
    const FusedMSDAOperation::operation_attributes_t& attrs,
    const FusedMSDAOperation::tensor_args_t& args,
    bool require_value_row_major = true);

// The program's DFBs and scratchpads. Shared by create_program_artifacts and the
// L1-fit check so both see the same set.
MSDACircularBufferPlan derive_circular_buffer_plan(
    const FusedMSDAOperation::operation_attributes_t& attrs,
    const FusedMSDAOperation::tensor_args_t& args,
    const MSDAShapes& shapes,
    tt::tt_metal::BufferType value_buffer_type,
    DataType output_dtype);

uint64_t circular_buffer_bytes_per_core(const MSDACircularBufferPlan& plan);

}  // namespace ttnn::operations::experimental::fused_msda

namespace ttnn::prim {

ttnn::Tensor fused_msda(
    const Tensor& value,
    const Tensor& sampling_locations,
    const Tensor& attention_weights,
    const std::vector<std::array<uint32_t, 2>>& spatial_shapes,
    bool align_corners,
    bool locations_in_grid_space,
    const std::optional<MemoryConfig>& memory_config,
    ttnn::experimental::MSDAValueLayout value_layout);

ttnn::Tensor fused_msda_from_offsets(
    const Tensor& value,
    const Tensor& reference_points,
    const Tensor& sampling_offsets,
    const Tensor& attention_weights,
    const std::vector<std::array<uint32_t, 2>>& spatial_shapes,
    ttnn::experimental::MSDAReferenceMode reference_mode,
    bool align_corners,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<uint32_t>>& num_valid_queries,
    const std::optional<Tensor>& num_valid_queries_tensor,
    ttnn::experimental::MSDAValueLayout value_layout);

bool can_use_fused_msda_from_offsets_l1_value(
    const Tensor& value,
    const Tensor& reference_points,
    const Tensor& sampling_offsets,
    const Tensor& attention_weights,
    const std::vector<std::array<uint32_t, 2>>& spatial_shapes,
    ttnn::experimental::MSDAReferenceMode reference_mode,
    bool align_corners,
    bool device_valid_counts = false,
    ttnn::experimental::MSDAValueLayout value_layout = ttnn::experimental::MSDAValueLayout::Auto);

}  // namespace ttnn::prim
