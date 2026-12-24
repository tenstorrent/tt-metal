// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tosa_scatter_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "tosa_scatter.hpp"
#include "ttnn/types.hpp"

#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_tosa_scatter(nb::module_& mod) {
    const auto* doc =
        R"doc(
            Writes the rows of `src` into a copy of `input` along its second dimension. For every batch ``n`` and index
            ``w``, the output row ``output[n, index[n, w], :]`` is the source row ``src[n, w, :]``; the other rows keep the
            input's values. If `input` or `index` has no elements, returns `input` itself, without copying it or applying
            `memory_config`.

            Args:
                input (ttnn.Tensor): the values to write into, in ``[N, K, C]`` format, on device.
                index (ttnn.Tensor): the output row each row of `src` goes to, in ``[N, W]`` format, on device, with the input's N. Each index value must be in ``[0, K)`` and appear at most once in each batch.
                src (ttnn.Tensor): the rows to write, in ``[N, W, C]`` format, on device, with the input's dtype, N and C.

            Keyword Args:
                memory_config (ttnn.MemoryConfig, optional): memory configuration for the output tensor. Defaults to `None`, which uses the input's memory configuration.

            Returns:
                ttnn.Tensor: the output, in ``[N, K, C]`` format, with the input's dtype and layout.

            Note:
                Supported dtypes and layouts for input and source tensor values:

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
                    * - INT32, UINT32, UINT16
                      - TILE, ROW_MAJOR
                    * - UINT8
                      - ROW_MAJOR

                ``BFLOAT16`` input and source values in TILE layout must not be NaN, and ``-0.0`` can come out as ``0.0``.
                Input and source tensors in TILE layout must use 32x32 tiles.

                On Quasar, input and source values can't be ``UINT32`` or ``UINT16``, and index values must be ``INT32``.

            Memory Support:
                - Interleaved: DRAM and L1
        )doc";

    ttnn::bind_function<"tosa_scatter">(
        mod,
        doc,
        &ttnn::tosa_scatter,
        nb::arg("input").noconvert(),
        nb::arg("index").noconvert(),
        nb::arg("src").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::data_movement::detail
