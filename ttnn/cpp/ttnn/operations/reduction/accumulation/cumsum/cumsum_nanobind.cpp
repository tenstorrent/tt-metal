// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "cumsum_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/reduction/accumulation/cumsum/cumsum.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::reduction::accumulation::detail {
namespace nb = nanobind;

void bind_reduction_cumsum_operation(nb::module_& mod) {
    const auto* docstring =
        R"doc(
        Returns cumulative sum of :attr:`input` along dimension :attr:`dim`
        For a given :attr:`input` of size N, the :attr:`output` will also contain N elements and be such that:

        .. math::
            \mathrm{{output}}_i = \mathrm{{input}}_1 + \mathrm{{input}}_2 + \cdots + \mathrm{{input}}_i

        Args:
            input (ttnn.Tensor): input tensor. Must be on the device.
            dim (int): dimension along which to compute cumulative sum

        Keyword Args:
            dtype (ttnn.DataType, optional): desired output type. If specified then input tensor will be cast to `dtype` before processing.
            reverse_order (bool, optional, default False): whether to perform accumulation from the end to the beginning of accumulation axis.
            out (ttnn.Tensor, optional): preallocated output. If specified, `out` must have same shape as `input`, and must be on the same device.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the output tensor. Defaults to `None`.
            disable_compensated_sum (bool, optional, default False): Deprecated (temporary opt-out for internal CI bring-up, slated for removal). fp32 cumsum uses a compensated (Kahan) accumulation to keep the running sum accurate along the scan. Set True to fall back to the plain sequential sum instead. Intended for parity checks and debugging; it has no effect on integer inputs, which accumulate exactly regardless.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            If both :attr:`dtype` and :attr:`out` are specified then :attr:`out.dtype` must match :attr:`dtype`.

            Supported dtypes, layout, ranks and `dim` values:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
                 - Ranks
                 - dim
               * - BFLOAT16, FLOAT32
                 - TILE
                 - 1, 2, 3, 4, 5
                 - -rank <= dim < rank

        Memory Support:
            - Interleaved: DRAM and L1

        Limitations:
            - Preallocated output must have the same shape as the input
        )doc";

    ttnn::bind_function<"cumsum">(
        mod,
        docstring,
        &ttnn::cumsum,
        nb::arg("input").noconvert(),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("reverse_order") = false,
        nb::arg("out") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("disable_compensated_sum") = false);
}

}  // namespace ttnn::operations::reduction::accumulation::detail
