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

namespace ttnn::operations::data_movement::detail {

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
                * :attr:`sub_core_grids` (ttnn.CoreRangeSet, optional): cores to run on. Supported for interleaved tensors of rank 4 or less, when swapping the last two dims of a TILE tensor or when the transpose is a no-op. Defaults to `None`, which uses all cores.

            Note:
                MX tensors (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``; Quasar only) are TILE layout only. The N<->C swap
                moves whole tiles and runs natively, as does a transpose that moves no data. Every other transpose requires
                interleaved input and output (sharded MX tensors are rejected; convert with ``ttnn.to_memory_config``
                first); it is done in BFLOAT16 (staged in DRAM) and the result is converted back to the input's MX format.
        )doc";

    ttnn::bind_function<"transpose">(
        mod,
        doc,

        // Overload 1: with memory_config
        ttnn::overload_t(
            nb::overload_cast<
                const ttnn::Tensor&,
                int64_t,
                int64_t,
                const std::optional<ttnn::MemoryConfig>&,
                float,
                const std::optional<ttnn::CoreRangeSet>&>(&ttnn::transpose),
            nb::arg("input_tensor"),
            nb::arg("dim1"),
            nb::arg("dim2"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("pad_value") = 0.0f,
            nb::arg("sub_core_grids") = nb::none()),

        // Overload 2: without memory_config
        ttnn::overload_t(
            nb::overload_cast<const ttnn::Tensor&, int64_t, int64_t, float>(&ttnn::transpose),
            nb::arg("input_tensor"),
            nb::arg("dim1"),
            nb::arg("dim2"),
            nb::arg("pad_value") = 0.0f));
}
}  // namespace ttnn::operations::data_movement::detail
