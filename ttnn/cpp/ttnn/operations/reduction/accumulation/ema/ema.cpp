// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ema.hpp"

#include "device/ema_device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn {

Tensor ema(
    const Tensor& input_tensor,
    const float& alpha,
    std::optional<Tensor> optional_out,
    std::optional<CoreGrid> core_grid,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config) {
    // device() is dereferenced below, before the device op validates.
    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "ema: input tensor must be on device, got storage type: {}",
        input_tensor.storage_type());
    TT_FATAL(input_tensor.is_allocated(), "ema: input tensor is not allocated");
    auto grid_size = core_grid.value_or(CoreGrid(0, 0)).to_CoreCoord();
    auto output_mem_config = memory_config.value_or(input_tensor.memory_config());
    auto kernel_config = init_device_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        /*default_fidelity=*/tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true);

    return ttnn::prim::ema_device(
        input_tensor, alpha, grid_size, output_mem_config, kernel_config, std::move(optional_out));
}

}  // namespace ttnn
