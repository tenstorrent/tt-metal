// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "clone_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "clone.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::data_movement::clone {
void bind_clone_operation(nb::module_& mod) {
    const auto* doc = R"doc(
        Clones the input tensor into a newly allocated tensor, optionally converting its data type and moving it to another memory configuration. The layout does not change.

        Args:
            input (ttnn.Tensor): the input tensor, allocated on device. A TILE input must use 32x32 tiles.

        Keyword Args:
            dtype (ttnn.DataType, optional): the data type of the output tensor. Defaults to `None`, which keeps the input's data type.
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output tensor. Defaults to `None`, which uses the input tensor's memory configuration.
            compute_kernel_config (ttnn.ComputeKernelConfig, optional): the configuration for the compute kernel that converts the data type. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): cores to run on for interleaved tensors. Defaults to `None`, which uses all cores.

        Returns:
            ttnn.Tensor: a copy of the input, never a view. It has the input's logical and padded shape and layout, with the data type given by ``dtype`` and the memory configuration given by ``memory_config``.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, FLOAT32, INT32, UINT32, UINT16, UINT8
                 - TILE, ROW_MAJOR
               * - BFLOAT8_B, BFLOAT4_B
                 - TILE

            A clone that keeps the data type copies every value exactly, including ``NaN``, infinity and ``-0.0``.
            ``BFLOAT8_B`` and ``BFLOAT4_B`` cannot store ``-0.0``; it is already ``0.0`` in the input.

            Converting the data type needs a TILE input. A ``FLOAT32``, ``BFLOAT16``, ``BFLOAT8_B`` or ``BFLOAT4_B``
            input can give a ``FLOAT32``, ``BFLOAT16``, ``BFLOAT8_B`` or ``BFLOAT4_B`` output. An ``INT32`` input can
            give a ``UINT32`` output, a ``UINT32`` input an ``INT32`` output, and a ``UINT8`` input an ``INT32`` or
            ``UINT32`` output. Any other dtype change, such as between an integer and a float dtype or to or from
            ``UINT16``, is rejected; use ``ttnn.typecast`` for it. A conversion can change values:

            - Converting ``FLOAT32`` to ``BFLOAT16`` rounds to nearest, ties to even; narrowing to ``BFLOAT8_B`` /
              ``BFLOAT4_B`` rounds ties away from zero. Either flushes a result below the ``BFLOAT16`` min-normal to
              ``+0.0`` and turns ``NaN`` into infinity and ``-0.0`` into ``0.0`` on Wormhole (https://github.com/tenstorrent/tt-metal/issues/51557).
            - A conversion to ``BFLOAT8_B`` or ``BFLOAT4_B`` rounds each group of 16 values to a shared exponent, the
              exponent of the group's largest value, so small values next to a large one can become ``0.0``: ``1.0``
              does next to ``2**20``.
            - ``INT32`` and ``UINT32`` conversions keep the 32 bits of each value, so a value outside the output's
              range wraps modulo ``2**32``: ``INT32`` ``-1`` becomes ``UINT32`` ``4294967295``, and ``UINT32``
              ``2147483648`` becomes ``INT32`` ``-2147483648``.

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED, in DRAM or L1. The input and output must both be sharded, with the same memory layout and the same shard spec, including the core grid; only the buffer type can differ. The grid of a DRAM-sharded tensor names DRAM banks and that of an L1-sharded tensor names worker cores, so a clone between DRAM and L1 needs a grid that is valid as both, such as a few cores in the first row
            - A sharded input with an interleaved output, or the reverse, is not supported
            - ND-sharded inputs are not supported
    )doc";

    ttnn::bind_function<"clone">(
        mod,
        doc,
        &ttnn::clone,
        nb::arg("input"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none());
}
}  // namespace ttnn::operations::data_movement::clone
