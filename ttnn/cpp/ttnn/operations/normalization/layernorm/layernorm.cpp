// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "layernorm.hpp"
#include <optional>

#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "device/layernorm_device_operation.hpp"
#include "device/layernorm_common.hpp"
#include "ttnn/device.hpp"
#include "ttnn/operations/normalization/whole_padding_tiles.hpp"

namespace ttnn {

DeviceComputeKernelConfig layernorm_default_compute_config(tt::ARCH arch) {
    const bool approx_mode = false;
    const bool fp32_acc = true;
    // Due to hardware bug (#38306), HiFi4 + fp32_dest_acc_en can sometime produce incorrect results on Wormhole.
    // fp32_dest_acc_en is always on here, so use HiFi3 on Wormhole (less likely to give bad results).
    const auto math_fidelity =
        arch == tt::ARCH::WORMHOLE_B0 ? tt::tt_metal::MathFidelity::HiFi3 : tt::tt_metal::MathFidelity::HiFi4;
    return init_device_compute_kernel_config(arch, std::nullopt, math_fidelity, approx_mode, fp32_acc);
}

Tensor layer_norm(
    const Tensor& input_tensor_arg,
    float epsilon,
    const std::optional<const Tensor>& weight_arg,
    const std::optional<const Tensor>& bias_arg,
    const std::optional<const Tensor>& residual_input_tensor_arg,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<const prim::LayerNormProgramConfig>& program_config,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const Tensor>& recip_tensor,
    const std::optional<const DataType>& dtype) {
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
    auto rank = input_tensor.logical_shape().rank();

    // For 0D tensors
    TT_FATAL(rank > 0, "LayerNorm operation not supported for 0D tensors. (rank={})", rank);

    // For 0V tensors
    if (input_tensor.logical_volume() == 0) [[unlikely]] {
        return ttnn::clone(input_tensor, dtype, output_memory_config, compute_kernel_config);
    }

    auto arch = input_tensor.storage_type() == StorageType::DEVICE ? input_tensor.device()->arch()
                                                                   : ttnn::GetDefaultDevice()->arch();
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);
    auto kernel_config_val = compute_kernel_config.value_or(layernorm_default_compute_config(arch));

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
        dtype,
        prim::LayerNormType::LAYERNORM,                    // norm_type
        prim::DistributedLayerNormStage::NOT_DISTRIBUTED,  // distributed_norm_stage
        std::nullopt,                                      // stats
        recip_tensor);
}

}  // namespace ttnn
