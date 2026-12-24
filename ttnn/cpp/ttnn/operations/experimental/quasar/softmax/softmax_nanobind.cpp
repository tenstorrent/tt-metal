// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "softmax.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::quasar::detail {

void bind_softmax(nb::module_& mod) {
    const auto* doc = R"doc(
        Softmax over the last or second-to-last dimension of :attr:`input_tensor` (Quasar / Metal 2.0).
        Same contract as :func:`ttnn.softmax` with ``dim=-1`` or ``dim=-2``; see that op for the full description.

        Args:
            input_tensor (ttnn.Tensor): the input tensor (TILE layout, interleaved, bfloat16 or an MX data type (any of ``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``)).

        Keyword args:
            dim (int): must resolve to the last or second-to-last dimension. Defaults to `-1`.
            memory_config (ttnn.MemoryConfig, optional): Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Defaults to `None`, which resolves to the config :func:`ttnn.softmax` uses for the same input: fp32 accumulation and, for a non-FLOAT32 input, the approximate (hardware table) exp.
            numeric_stable (bool): subtract the row max before the exponent. Defaults to `True`.
            fast_and_approximate_mode (bool): FLOAT32 only. `False` runs every step on the SFPU in full float32.
                `True` keeps the max subtraction on the SFPU and runs the row sum and the final multiply on the
                FPU, which truncates their operands to TF32: faster, with a fixed error floor that does not grow
                with the logit size. Either way FLOAT32 requires `fp32_dest_acc_en`. Defaults to `False`.

        Returns:
            ttnn.Tensor: the output tensor, in the input's data type.

        Note:
            MX inputs are expanded to Float16_b by the unpacker and the result is packed back to the input's MX
            format. The row sum and its reciprocal stay in Float16_b (Float32 with ``fp32_dest_acc_en``), so the
            output is quantized once. The exps are kept in Float16_b unless the caller passes a config with
            ``fp32_dest_acc_en``.
        )doc";

    ttnn::bind_function<"softmax", "ttnn.experimental.quasar.">(
        mod,
        doc,
        nb::overload_cast<
            const ttnn::Tensor&,
            int,
            const std::optional<ttnn::MemoryConfig>&,
            std::optional<const ttnn::DeviceComputeKernelConfig>,
            bool,
            bool>(&ttnn::operations::experimental::quasar::softmax),
        nb::arg("input_tensor"),
        nb::kw_only(),
        nb::arg("dim") = -1,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("numeric_stable") = true,
        nb::arg("fast_and_approximate_mode") = false);
}

}  // namespace ttnn::operations::experimental::quasar::detail
