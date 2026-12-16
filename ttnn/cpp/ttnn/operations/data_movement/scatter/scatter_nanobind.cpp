// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "scatter_nanobind.hpp"

#include <cstdint>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "ttnn-nanobind/bind_function.hpp"

#include "scatter.hpp"
#include "scatter_enums.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_scatter(nb::module_& mod) {
    const auto* doc =
        R"doc(
        Scatters the values of `src` into a copy of `input` along dimension `dim`. Each value of `src` at a position
        that `index` covers goes to the same position of the output, except along `dim`, where the position is the value
        of `index` there. For a 3D tensor and `dim` 1, ``output[i][index[i][j][k]][k] = src[i][j][k]``.

        `input`, `index` and `src` must have the same rank. In every dimension, `index` must be no larger than `src`,
        and in every dimension other than `dim`, no larger than `input`. Each index value must be in
        ``[0, input.shape[dim])``. An ``INT32`` or ``UINT32`` tensor in TILE layout must have at most 256 elements along
        `dim`.

        Args:
            input (ttnn.Tensor): the input tensor to scatter values onto, on device.
            dim (int): the dimension to scatter along, in ``[-rank, rank)`` for the input's rank.
            index (ttnn.Tensor): the tensor specifying indices where values from the source tensor must go to, on device.
            src (ttnn.Tensor): the tensor containing the source values to be scattered onto input, on device, with the input's dtype.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the output tensor. Defaults to `None`, which uses the input's memory configuration.
            reduce (str, optional): reduction applied when several source values scatter to the same location; one of 'add' or 'multiply'. Defaults to `None` (overwrite).
            sub_core_grids (ttnn.CoreRangeSet, optional): specifies which cores scatter should run on. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor with scattered values, with the input's shape, dtype and layout.

        Note:
            Supported dtypes and layouts for input and source tensor values:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - BFLOAT16, INT32, UINT32, UINT16
                  - TILE, ROW_MAJOR
                * - FLOAT32, UINT8
                  - ROW_MAJOR

            Supported dtypes and layouts for index tensor values:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - INT32, UINT32, UINT16, UINT8
                  - TILE, ROW_MAJOR

            ``BFLOAT16`` input and source values in TILE layout must not be NaN, and ``-0.0`` can come out as ``0.0``.

        Memory Support:
            - Interleaved: DRAM and L1
        )doc";

    ttnn::bind_function<"scatter">(
        mod,
        doc,
        &ttnn::scatter,
        nb::arg("input").noconvert(),
        nb::arg("dim"),
        nb::arg("index").noconvert(),
        nb::arg("src").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("reduce") = nb::none(),
        nb::arg("sub_core_grids") = nb::none());
}

void bind_scatter_add(nb::module_& mod) {
    const auto* doc =
        R"doc(
        Scatters the source tensor's values along a given dimension according to the index tensor, adding source values associated with according repeated indices.

        Args:
            input (ttnn.Tensor): the input tensor to scatter values onto.
            dim (int): the dimension to scatter along.
            index (ttnn.Tensor): the tensor specifying indices where values from the source tensor must go to.
            src (ttnn.Tensor): the tensor containing the source values to be scattered onto input.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the output tensor. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): specifies which cores scatter should run on. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor with scattered values.

        Note:
            * Input tensors must be interleaved and on device.
        )doc";

    ttnn::bind_function<"scatter_add">(
        mod,
        doc,
        &ttnn::scatter_add,
        nb::arg("input").noconvert(),
        nb::arg("dim"),
        nb::arg("index").noconvert(),
        nb::arg("src").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none());
}

}  // namespace ttnn::operations::data_movement::detail
