// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/experimental/reduction/fast_reduce_nc/fast_reduce_nc.hpp"
#include "ttnn/operations/experimental/reduction/fast_reduce_nc/device/fast_reduce_nc_device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/reduction/reduction_common/reduction_common.hpp"

namespace ttnn::experimental::reduction {

ttnn::Tensor fast_reduce_nc(
    const ttnn::Tensor& input,
    ttsl::Span<const int32_t> dims,
    const std::optional<const Tensor>& output,
    const ttnn::MemoryConfig& memory_config,
    std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::DataType>& output_dtype,
    bool fp32_intermediate_stages,
    bool fast_and_approximate_mode,
    float post_mul_scaler) {
    TT_FATAL(
        input.storage_type() == StorageType::DEVICE,
        "Input tensor storage type must be DEVICE but got {}",
        input.storage_type());

    TT_FATAL(!dims.empty(), "fast_reduce_nc dims should not be empty");

    // Whole padding tiles past the logical shape would be reduced as data and kept in the result's shape.
    if (const auto rebuilt = reduction_common::rebuild_nc_reduction_input(
            input, output.has_value() ? &output.value() : nullptr, sub_core_grids)) {
        return fast_reduce_nc(
            *rebuilt,
            dims,
            output,
            memory_config,
            compute_kernel_config,
            sub_core_grids,
            output_dtype,
            fp32_intermediate_stages,
            fast_and_approximate_mode,
            post_mul_scaler);
    }

    // The device op writes its pages in the order of the input's tile grid, so an output with whole padding tiles that
    // the input doesn't have takes a copy.
    namespace dm = operations::data_movement;
    if (output.has_value() && dm::has_non_default_tile_padding(*output)) {
        TT_FATAL(
            !sub_core_grids.has_value(),
            "fast_reduce_nc: sub_core_grids is not supported with an output that has whole padding tiles (shape {}, "
            "padded shape {}): the copy into it uses the whole grid",
            output->logical_shape(),
            output->padded_shape());
        const auto result = fast_reduce_nc(
            input,
            dims,
            reduction_common::allocate_with_default_padding(*output),
            memory_config,
            compute_kernel_config,
            sub_core_grids,
            output_dtype,
            fp32_intermediate_stages,
            fast_and_approximate_mode,
            post_mul_scaler);
        reduction_common::copy_into_padded_output(result, *output);
        return *output;
    }

    const auto arch = input.device()->arch();
    const auto kernel_config_val = init_device_compute_kernel_config(
        arch,
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/true,
        /*default_fp32_acc=*/true);

    ttsl::SmallVector<int32_t> sorted_dims(dims.begin(), dims.end());
    std::sort(sorted_dims.begin(), sorted_dims.end());

    // A BFLOAT8_B tile shares one exponent per 16 lanes, which would round away cancellation between partial sums.
    const bool bf16_intermediate_stages =
        !fp32_intermediate_stages && input.dtype() == tt::tt_metal::DataType::BFLOAT8_B;
    std::optional<tt::tt_metal::DataType> intermediate_dtype;
    if (fp32_intermediate_stages) {
        intermediate_dtype = tt::tt_metal::DataType::FLOAT32;
    } else if (bf16_intermediate_stages) {
        intermediate_dtype = tt::tt_metal::DataType::BFLOAT16;
    }
    const std::optional<tt::tt_metal::DataType> final_dtype =
        bf16_intermediate_stages ? output_dtype.value_or(input.dtype()) : output_dtype;
    // Accurate fp32 sums on the SFPU (the FPU truncates fp32 to tf32); falls back to the FPU like reduce_op.
    const auto use_sfpu_reduce = [&](const Tensor& stage_input) {
        return !fast_and_approximate_mode && stage_input.dtype() == tt::tt_metal::DataType::FLOAT32 &&
               arch != tt::ARCH::QUASAR && kernel_config_val.fp32_dest_acc_en;
    };
    auto temp_input = input;
    for (uint32_t i = dims.size() - 1; i > 0; i--) {
        auto temp_output = ttnn::prim::fast_reduce_nc(
            temp_input,
            sorted_dims[i],
            std::nullopt,
            memory_config,
            kernel_config_val,
            sub_core_grids,
            intermediate_dtype,
            use_sfpu_reduce(temp_input));
        temp_input = temp_output;
    }
    return ttnn::prim::fast_reduce_nc(
        temp_input,
        sorted_dims.front(),
        output,
        memory_config,
        kernel_config_val,
        sub_core_grids,
        final_dtype,
        use_sfpu_reduce(temp_input),
        post_mul_scaler);
}

std::tuple<Tensor, Tensor> fast_reduce_nc_split(
    const Tensor& input,
    int32_t dim,
    uint32_t split_output_width,
    const MemoryConfig& memory_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    TT_FATAL(input.storage_type() == StorageType::DEVICE, "Split reduction requires device input");
    auto config = init_device_compute_kernel_config(
        input.device()->arch(),
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/true,
        /*default_fp32_acc=*/true);
    auto outputs =
        ttnn::prim::fast_reduce_nc_split(input, dim, split_output_width, memory_config, config, sub_core_grids);
    return {outputs.at(0), outputs.at(1)};
}

}  // namespace ttnn::experimental::reduction
