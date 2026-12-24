// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rmsnorm_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "rmsnorm.hpp"

namespace ttnn::operations::normalization::detail {

void bind_normalization_rms_norm(nb::module_& mod) {
    // Bind rmsnorm_default_compute_config function
    mod.def(
        "rmsnorm_default_compute_config",
        &ttnn::rmsnorm_default_compute_config,
        nb::arg("arch"),
        R"doc(
        Returns the default compute kernel config for rmsnorm.

        Args:
            arch (tt.ARCH): The device architecture.

        Returns:
            ttnn.DeviceComputeKernelConfig: The default compute config for RMS norm, the same as
                :func:`ttnn.layernorm_default_compute_config` (approx_mode=False, fp32_dest_acc_en=True; HiFi3 on
                Wormhole, HiFi4 elsewhere).
                :func:`ttnn.rms_norm` without a compute_kernel_config uses approx_mode=True, fp32_dest_acc_en=False with a
                ROW_MAJOR weight or bias, and with a sharded program_config whose subblock_w is above 4.
        )doc");

    const auto* doc = R"doc(
            Computes RMS norm over :attr:`input_tensor`.
            See `Root Mean Square Layer Normalization <https://arxiv.org/pdf/1910.07467>`_ for more details.

            .. math::
              \text{RMS_norm}(x, \gamma, \beta, \epsilon) = \frac{x}{\sqrt{\epsilon+\frac{1}{N}\sum_{i=1}^{N}x^{2}}} \cdot \gamma + \beta

            Where:
                - :math:`\gamma` and :math:`\beta` are optional scale and shift parameters
                - :math:`\epsilon` is a small constant

        Args:
            input_tensor (ttnn.Tensor): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            epsilon (float): 1e-12.
            dtype (ttnn.DataType, optional): output data type. Defaults to the input dtype.
            weight (ttnn.Tensor, optional): Defaults to `None`.
            bias (ttnn.Tensor, optional): Defaults to `None`.
            residual_input_tensor (ttnn.Tensor, optional): Defaults to `None`.
            program_config (ttnn.ProgramConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`, which uses
                :func:`ttnn.rmsnorm_default_compute_config` (math_approx_mode=False, fp32_dest_acc_en=True; HiFi3 on
                Wormhole, HiFi4 elsewhere). It uses HiFi4, math_approx_mode=True, fp32_dest_acc_en=False in two cases:
                with a ROW_MAJOR weight or bias, and with a sharded program_config whose subblock_w is above 4. A TILE
                weight or bias keeps fp32 accumulation.
                :func:`ttnn.rms_norm_pre_all_gather` and :func:`ttnn.rms_norm_post_all_gather` default to
                math_approx_mode=True, fp32_dest_acc_en=False; pass the same config to all three for matching results.
                Fields that trade accuracy for speed:

                - fp32_dest_acc_en: True accumulates in FP32 (more accurate, can be slower). False accumulates in
                  BFLOAT16, which loses accuracy as the row gets wider.
                - math_fidelity: HiFi4 is the most accurate, LoFi the least, except on Wormhole with
                  fp32_dest_acc_en=True, where a hardware bug can make HiFi4 less accurate than HiFi3.
                  :func:`ttnn.init_device_compute_kernel_config` defaults it to LoFi.
                - math_approx_mode: True uses an approximate rsqrt.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported data types and layouts by tensor:

            .. list-table:: input_tensor
               :header-rows: 1

               * - dtype
                 - layout
               * - BFLOAT16, FLOAT32, BFLOAT8_B
                 - TILE

            .. list-table:: residual_input_tensor
               :header-rows: 1

               * - dtype
                 - layout
               * - BFLOAT16, FLOAT32, BFLOAT8_B
                 - TILE

            .. list-table:: weight (gamma) and bias (beta)
               :header-rows: 1

               * - dtype
                 - layout
               * - BFLOAT16, FLOAT32
                 - TILE, ROW_MAJOR

            .. list-table:: output_tensor
               :header-rows: 1

               * - dtype
                 - layout
               * - BFLOAT16, FLOAT32, BFLOAT8_B (defaults to input dtype)
                 - TILE

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded (L1): Width and Block sharded

        Limitations:
            - All input tensors must be on-device and have a rank >= 1.
            - Unsharded tensors must be interleaved, sharded inputs cannot be height-sharded.
            - If `residual_input_tensor` is provided, it must match the :attr:`input_tensor`'s padded shape.
            - If the `weight`/`bias` tensors are TILE layout: last padded dim must match :attr:`input_tensor`'s last padded dim.
            - If the `weight`/`bias` tensors are ROW_MAJOR layout: last padded dim must be TILE_WIDTH.
            - If the :attr:`input_tensor` is sharded, the :attr:`output` must also be sharded. In that case, the
              :attr:`output` memory layout and buffer type must match the :attr:`input_tensor`'s memory configuration.
        )doc";

    ttnn::bind_function<"rms_norm">(
        mod,
        doc,
        &ttnn::rms_norm,
        nb::arg("input_tensor"),
        nb::kw_only(),
        nb::arg("epsilon") = 1e-12,
        nb::arg("weight") = nb::none(),
        nb::arg("bias") = nb::none(),
        nb::arg("residual_input_tensor") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("dtype") = nb::none());
}

}  // namespace ttnn::operations::normalization::detail
