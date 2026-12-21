// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "transpose_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"

#include "transpose.hpp"

namespace ttnn::operations::experimental::quasar::detail {

void bind_transpose(nb::module_& mod) {
    const auto* doc =
        R"doc(
            Returns a tensor that is transposed along dims dim1 and dim2

            Equivalent pytorch code:

            .. code-block:: python

                output_tensor = torch.transpose(input_tensor, 0, 1)

            Args:
                * :attr:`input_tensor`: Input Tensor.
                * :attr:`dim1`: First dim of transpose.
                * :attr:`dim2`: Second dim of transpose.
                * :attr:`pad_value` (float, optional): padding value for when tiles are broken in a transpose. Defaults to `0.0`.

            Keyword Args:
                * :attr:`memory_config`: Memory Config of the output tensor

            Note:
                MX tensors (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) move whole tiles only for the N<->C swap (dims 0 and 1
                of a rank-4 tensor). Every other transpose that moves data runs in bfloat16 and is packed back to MX,
                which re-quantizes the result; it supports interleaved input and output only.
        )doc";

    ttnn::bind_function<"transpose", "ttnn.experimental.quasar.">(
        mod,
        doc,

        // Overload 1: with memory_config
        ttnn::overload_t(
            nb::overload_cast<const ttnn::Tensor&, int64_t, int64_t, const std::optional<ttnn::MemoryConfig>&, float>(
                &ttnn::operations::experimental::quasar::transpose),
            nb::arg("input_tensor"),
            nb::arg("dim1"),
            nb::arg("dim2"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("pad_value") = 0.0f),

        // Overload 2: without memory_config
        ttnn::overload_t(
            nb::overload_cast<const ttnn::Tensor&, int64_t, int64_t, float>(
                &ttnn::operations::experimental::quasar::transpose),
            nb::arg("input_tensor"),
            nb::arg("dim1"),
            nb::arg("dim2"),
            nb::arg("pad_value") = 0.0f));
}
}  // namespace ttnn::operations::experimental::quasar::detail
