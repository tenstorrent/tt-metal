// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rmsnorm.hpp"

#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/normalization/layernorm/device/layernorm_device_operation.hpp"
#include "ttnn/operations/normalization/layernorm/device/layernorm_common.hpp"
#include "ttnn/operations/normalization/layernorm/layernorm.hpp"
#include "ttnn/device.hpp"
#include "ttnn/operations/normalization/whole_padding_tiles.hpp"

namespace ttnn {

DeviceComputeKernelConfig rmsnorm_default_compute_config(tt::ARCH arch) {
    return layernorm_default_compute_config(arch);
}

Tensor rms_norm(
    const Tensor& input_tensor_arg,
    float epsilon,
    const std::optional<const Tensor>& weight_arg,
    const std::optional<const Tensor>& bias_arg,
    const std::optional<const Tensor>& residual_input_tensor_arg,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<const prim::LayerNormProgramConfig>& program_config,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config) {
    using operations::normalization::detail::on_default_tile_grid;
    const Tensor input_tensor = on_default_tile_grid(input_tensor_arg);
    const auto on_grid = [&](const std::optional<const Tensor>& t) -> std::optional<const Tensor> {
        return t.has_value() ? std::optional<const Tensor>(operations::normalization::detail::operand_on_input_grid(
                                   *t, input_tensor_arg, input_tensor))
                             : t;
    };
    const auto weight = on_grid(weight_arg);
    const auto bias = on_grid(bias_arg);
    const auto residual_input_tensor =
        residual_input_tensor_arg.has_value()
            ? std::optional<const Tensor>(operations::normalization::detail::same_shape_operand_on_input_grid(
                  *residual_input_tensor_arg, input_tensor_arg, input_tensor))
            : residual_input_tensor_arg;

    auto output_memory_config = memory_config.value_or(input_tensor.memory_config());
    auto rank = input_tensor.logical_shape().size();

    TT_FATAL(
        input_tensor.layout() != Layout::ROW_MAJOR,
        "ttnn::rms_norm does not support ROW_MAJOR input tensors. Use TILE layout.");

    // For 0V tensors
    if (input_tensor.logical_volume() == 0) [[unlikely]] {
        return ttnn::clone(input_tensor, /*dtype=*/std::nullopt, output_memory_config, compute_kernel_config);
    }

    // For 0D tensors
    if (rank == 0) [[unlikely]] {
        auto result = ttnn::multiply(
            input_tensor,
            ttnn::rsqrt(
                ttnn::add(
                    ttnn::square(input_tensor, output_memory_config),
                    epsilon,
                    /*output_dtype=*/std::nullopt,
                    output_memory_config),
                /*fast_and_approximate_mode=*/false,
                output_memory_config),
            /*output_dtype=*/std::nullopt,
            output_memory_config);

        if (weight.has_value()) {
            result = ttnn::multiply(result, weight.value(), /*output_dtype=*/std::nullopt, output_memory_config);
        }
        if (bias.has_value()) {
            result = ttnn::add(result, bias.value(), /*output_dtype=*/std::nullopt, output_memory_config);
        }
        return result;
    }

    auto arch = input_tensor.storage_type() == StorageType::DEVICE ? input_tensor.device()->arch()
                                                                   : ttnn::GetDefaultDevice()->arch();
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);
    // fp32 accumulation can overflow L1 with a ROW_MAJOR weight or bias, and DEST with subblock_w > 4. Those cases
    // use HiFi4, math_approx_mode=true, fp32_dest_acc_en=false, the default of rms_norm_pre/post_all_gather.
    const bool row_major_affine = (weight.has_value() && weight->layout() == Layout::ROW_MAJOR) ||
                                  (bias.has_value() && bias->layout() == Layout::ROW_MAJOR);
    const auto* sharded_config = program_config.has_value()
                                     ? std::get_if<prim::LayerNormShardedMultiCoreProgramConfig>(&*program_config)
                                     : nullptr;
    const auto default_config = rmsnorm_default_compute_config(arch);
    const bool wide_subblock =
        sharded_config != nullptr && sharded_config->subblock_w > ttnn::get_dest_reg_count(default_config);
    auto kernel_config_val = compute_kernel_config.value_or(
        row_major_affine || wide_subblock
            ? init_device_compute_kernel_config(arch, std::nullopt, tt::tt_metal::MathFidelity::HiFi4, true, false)
            : default_config);
    return ttnn::prim::layer_norm(
        input_tensor,
        epsilon,
        weight,
        bias,
        residual_input_tensor,
        output_memory_config,
        program_config.value_or(ttnn::prim::create_layernorm_program_config(
            input_tensor.shard_spec(),
            input_tensor.tensor_spec().tile().get_height(),
            input_tensor.tensor_spec().tile().get_width())),
        kernel_config_val,
        std::nullopt,  // dtype
        prim::LayerNormType::RMSNORM);
}

}  // namespace ttnn
