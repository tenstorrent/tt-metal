// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "tt_stl/reflection.hpp"

#include "welford_reduce_device_operation_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

struct WelfordReducePlan {
    std::uint32_t W = 0;
    std::uint32_t H = 0;
    std::uint32_t W_padded = 0;
    std::uint32_t H_padded = 0;
    std::uint32_t Wt = 0;
    std::uint32_t Ht = 0;
    std::uint32_t HtWt = 0;
    std::uint32_t NC = 0;
    std::uint32_t tile_height = 0;
    std::uint32_t tile_width = 0;
    std::uint32_t input_tile_size = 0;
    std::uint32_t output_tile_size = 0;
    std::uint32_t num_work_units = 0;
    std::uint32_t num_cores = 0;
    std::uint32_t work_group_1 = 0;
    std::uint32_t work_group_2 = 0;
    std::uint32_t reduce_batch_size = 0;
    std::uint32_t post_mul_scaler_bits = 0;
    tt::DataFormat input_format = tt::DataFormat::Float16_b;
    tt::DataFormat output_format = tt::DataFormat::Float16_b;
    tt::tt_metal::CoreRangeSet all_cores;
    tt::tt_metal::CoreRangeSet core_group_1;
    tt::tt_metal::CoreRangeSet core_group_2;
    bool reduce_w = false;
    bool reduce_h = false;
    bool reduce_hw = false;
    bool fp32_dest_acc_en = false;
    bool dst_full_sync_en = false;
    bool is_std = false;
    bool use_sfpu_leaf_combine = false;
    bool use_l1_replay = false;
    // WideLeaf only. plan.W / plan.Wt / plan.W_padded then describe one leaf (the row length the kernels see), so that
    // work unit u covers input tiles [u * leaf_tiles, (u + 1) * leaf_tiles).
    bool wide_leaf = false;
    std::uint32_t leaf_tiles = 0;
    std::uint32_t num_leaves = 0;
};

// The WideMerge half of the split-W path. It reads the leaf statistics tiles written by WideLeaf and merges them.
struct WelfordWideMergePlan {
    std::uint32_t Ht = 0;
    std::uint32_t NC = 0;
    std::uint32_t num_leaves = 0;
    std::uint32_t leaf_tiles = 0;
    std::uint32_t tile_width = 0;
    std::uint32_t W_total = 0;
    std::uint32_t num_work_units = 0;
    std::uint32_t num_cores = 0;
    std::uint32_t work_group_1 = 0;
    std::uint32_t work_group_2 = 0;
    std::uint32_t reader_batch = 0;
    std::uint32_t post_mul_scaler_bits = 0;
    std::uint32_t variance_scale_bits = 0;
    tt::DataFormat output_format = tt::DataFormat::Float16_b;
    tt::tt_metal::CoreRangeSet all_cores;
    tt::tt_metal::CoreRangeSet core_group_1;
    tt::tt_metal::CoreRangeSet core_group_2;
    bool fp32_dest_acc_en = false;
    bool is_std = false;
};

struct WelfordReduceDeviceOperation {
    using operation_attributes_t = WelfordReduceParams;
    using tensor_args_t = Tensor;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct WelfordReduceProgramFactory {
        static WelfordReducePlan select_plan(
            const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);

        // Cache-hit hook: re-applies the scalar that compute_program_hash excludes.
        static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    struct WelfordWideMergeProgramFactory {
        static WelfordWideMergePlan select_plan(
            const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);

        // Cache-hit hook: re-applies the scalar that compute_program_hash excludes.
        static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    using program_factory_t = std::variant<WelfordReduceProgramFactory, WelfordWideMergeProgramFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static ttsl::hash::hash_t compute_program_hash(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

// Tiles per leaf for the split-W (wide tensor) path, or 0 when the input should take the single program path.
// The choice depends only on the input shape, tile geometry and layout, never on the core grid, so the result of a
// reduction does not depend on how many cores run it.
std::uint32_t select_wide_leaf_tiles(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpDim reduce_dim,
    std::uint32_t reduce_batch_size,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config);

ttnn::Tensor welford_reduce(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpMath reduce_math,
    tt::tt_metal::ReduceOpDim reduce_dim,
    float scalar,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::DataType>& output_dtype,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    bool correction,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    uint32_t reduce_batch_size = 1);

}  // namespace ttnn::prim
