// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "ttnn/operations/experimental/modulated_deform_conv2d/modulated_deform_conv2d.hpp"

namespace ttnn::operations::experimental::modulated_deform_conv2d {

// The reader saturates offsets at this many pixels. Each input size plus its padding, and the
// kernel span, are validated to be at most this, so every sample coordinate stays exact in fp32 and
// a saturated offset lands where all four of its corners are outside the input.
constexpr uint32_t kOffsetClampPixels = 4096;

inline constexpr std::string_view kKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/kernels/";
// The widest margin, in input rows, a core's input band takes beyond the kernel's span on each side.
constexpr uint32_t kMaxBandMargin = 4;
// The program sizes its buffers from the L1 its CBs can reach at the call, rounded down to this. The
// budget is an attribute, so it keys the program cache: a cached program never assumes more L1
// than its call had, while small shifts in occupancy still find it.
constexpr uint32_t kL1BudgetGranule = 32 * 1024;
// The most input channels, in tiles, the conv samples and multiplies per pass. Wider inputs
// take several passes per kernel position, each with its own slice of the weight, so the corner
// blocks and the two weight slices stay within L1.
constexpr uint32_t kConvMaxChunkTiles = 8;

// Problem geometry, derived once from the tensor shapes and the conv attributes
// and shared by validation, the output spec and the program factory.
struct DeformConvShapes {
    uint32_t batch = 0;
    uint32_t in_h = 0;
    uint32_t in_w = 0;
    uint32_t channels = 0;
    uint32_t out_h = 0;
    uint32_t out_w = 0;
    uint32_t kernel_positions = 0;  // K_h * K_w
    uint32_t rows = 0;              // B * H_out * W_out
    uint32_t out_channels = 0;      // C_out
};

struct ModulatedDeformConv2dOperation {
    struct operation_attributes_t {
        MemoryConfig output_memory_config;
        std::array<uint32_t, 2> kernel_size;
        std::array<uint32_t, 2> stride;
        std::array<uint32_t, 2> padding;
        std::array<uint32_t, 2> dilation;
        // A ReLU on the conv's output, after the bias.
        bool relu = false;
        // Bytes of L1 per core the program's circular buffers may take, rounded down to
        // kL1BudgetGranule; part of the program-cache key.
        uint32_t l1_budget = 0;
    };

    struct tensor_args_t {
        const Tensor& input;
        const Tensor& offset_mask;
        const Tensor& weight;
        const std::optional<const Tensor> bias;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ModulatedDeformConv2dProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& attrs, const tensor_args_t& tensor_args, tensor_return_value_t& output);
    };
    using program_factory_t = std::variant<ModulatedDeformConv2dProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// Derives and validates the problem geometry; TT_FATAL on any inconsistency.
DeformConvShapes derive_shapes(
    const ModulatedDeformConv2dOperation::operation_attributes_t& attrs,
    const ModulatedDeformConv2dOperation::tensor_args_t& args);

}  // namespace ttnn::operations::experimental::modulated_deform_conv2d

namespace ttnn::prim {

ttnn::Tensor modulated_deform_conv2d(
    const Tensor& input,
    const Tensor& offset_mask,
    const Tensor& weight,
    const std::optional<const Tensor>& bias,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::array<uint32_t, 2> padding,
    std::array<uint32_t, 2> dilation,
    bool relu,
    const std::optional<MemoryConfig>& memory_config);

}  // namespace ttnn::prim
