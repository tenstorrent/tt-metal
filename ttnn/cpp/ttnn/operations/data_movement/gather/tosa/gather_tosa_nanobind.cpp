// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "gather_tosa_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "gather_tosa.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_gather_tosa_operation(nb::module_& mod) {
    const auto* doc =
        R"doc(
        Gathers rows of `input` along its second dimension. For every batch ``n`` and index ``w``, the output row
        ``output[n, w, :]`` is the input row ``input[n, index[n, w], :]``.

        Args:
            input (ttnn.Tensor): the values, in ``[N, K, C]`` format, on device.
            index (ttnn.Tensor): the indices, in ``[N, W]`` format, on device, with the input's N, layout and memory configuration. Each index value must be in ``[0, K)``.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): Must be `None` or the input's memory configuration. Defaults to `None`.

        Returns:
            ttnn.Tensor: the gathered values, in ``[N, W, C]`` format, with the input's dtype, layout and memory configuration.

        Note:
            Supported dtypes and layouts for input tensor values:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - BFLOAT16, FLOAT32, INT32, UINT32, UINT16
                  - TILE, ROW_MAJOR
                * - UINT8
                  - ROW_MAJOR

            Supported dtypes and layouts for index tensor values:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - UINT16, UINT32
                  - TILE, ROW_MAJOR

            ``BFLOAT16`` input values in TILE layout must not be NaN, and ``-0.0`` can come out as ``0.0``. Input and index
            tensors in TILE layout must use 32x32 tiles. Not supported on Quasar.

        Memory Support:
            - Interleaved: DRAM and L1
    )doc";

    ttnn::bind_function<"tosa_gather">(
        mod,
        doc,
        &ttnn::tosa::gather,
        nb::arg("input").noconvert(),
        nb::arg("index"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}
}  // namespace ttnn::operations::data_movement::detail
