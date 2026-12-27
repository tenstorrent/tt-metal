// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax.hpp"

#include <cstdlib>
#include <optional>
#include <string>

#include "ttnn/device.hpp"
#include "ttnn/operations/experimental/quasar/softmax/device/softmax_device_operation.hpp"

namespace ttnn::operations::experimental::quasar {

namespace {
// The compute config of a call that passes none, resolved exactly as ttnn.softmax resolves it. The rule lives in
// softmax_init_compute_kernel_config (ttnn/cpp/ttnn/operations/normalization/softmax/device/
// softmax_device_operation.cpp), which is file-local there; keep the two in step:
//   - fp32_dest_acc_en on (the row-sum accumulator loses increments in a 16-bit DEST);
//   - math_approx_mode on unless the input is FLOAT32 (the hardware exp table);
//   - HiFi4, or HiFi3 on Wormhole B0 with fp32 accumulation (hw bug #38306);
//   - packer L1 accumulation off.
// A config the caller passes is used as it is.
DeviceComputeKernelConfig softmax_resolve_compute_config(
    tt::ARCH arch,
    const std::optional<const DeviceComputeKernelConfig>& compute_kernel_config,
    const Tensor& input_tensor) {
    const bool is_fp32_input = input_tensor.dtype() == DataType::FLOAT32;
    constexpr bool default_fp32_acc = true;
    const auto default_fidelity = (arch == tt::ARCH::WORMHOLE_B0 && default_fp32_acc)
                                      ? tt::tt_metal::MathFidelity::HiFi3
                                      : tt::tt_metal::MathFidelity::HiFi4;
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);
    return init_device_compute_kernel_config(
        arch,
        compute_kernel_config,
        default_fidelity,
        /*default_approx_mode=*/!is_fp32_input,
        /*default_fp32_acc=*/default_fp32_acc,
        /*default_l1_acc=*/false);
}

// The "auto" / "none" / "exps" / "row" override in TTNN_QSR_SOFTMAX_RESIDENT (experiments only).
ttnn::prim::qsr::SoftmaxResident softmax_resident_from_env() {
    using ttnn::prim::qsr::SoftmaxResident;
    const char* env = std::getenv("TTNN_QSR_SOFTMAX_RESIDENT");
    const std::string mode = env != nullptr ? env : "auto";
    if (mode == "auto") {
        return SoftmaxResident::Auto;
    }
    if (mode == "none") {
        return SoftmaxResident::None;
    }
    if (mode == "exps") {
        return SoftmaxResident::Exps;
    }
    TT_FATAL(mode == "row", "TTNN_QSR_SOFTMAX_RESIDENT must be auto, none, exps or row, got '{}'", mode);
    return SoftmaxResident::Row;
}
}  // namespace

Tensor softmax(
    const Tensor& input_tensor,
    int dim,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    const auto output_memory_config = memory_config.value_or(input_tensor.memory_config());
    const int rank = static_cast<int>(input_tensor.logical_shape().rank());
    TT_FATAL(rank > 0, "softmax: 0D tensors are not supported");
    const int dim_calculated = dim < 0 ? rank + dim : dim;
    TT_FATAL(
        dim_calculated >= 0 && dim_calculated < rank,
        "softmax: dimension out of range (expected [{}, {}], got {})",
        -rank,
        rank - 1,
        dim);
    TT_FATAL(
        dim_calculated == rank - 1 || dim_calculated == rank - 2,
        "Quasar softmax only implements the last two dimensions (dim={} of rank {}); transpose first.",
        dim,
        rank);
    const bool dim_h = dim_calculated == rank - 2;

    const auto arch = input_tensor.storage_type() == StorageType::DEVICE ? input_tensor.device()->arch()
                                                                         : ttnn::GetDefaultDevice()->arch();
    const auto kernel_config_val = softmax_resolve_compute_config(arch, compute_kernel_config, input_tensor);

    const auto threads = ttnn::prim::qsr::thread_plan_from_env("TTNN_QSR_SOFTMAX_THREADS", "softmax");
    return ttnn::prim::qsr::softmax(
        input_tensor,
        output_memory_config,
        kernel_config_val,
        numeric_stable,
        fast_and_approximate_mode,
        threads,
        dim_h,
        /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
        softmax_resident_from_env());
}

}  // namespace ttnn::operations::experimental::quasar
