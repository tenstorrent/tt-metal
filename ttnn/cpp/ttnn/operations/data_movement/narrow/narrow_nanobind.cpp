// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "narrow_nanobind.hpp"
#include "ttnn-nanobind/bind_function.hpp"

#include <nanobind/nanobind.h>

#include "narrow.hpp"

namespace ttnn::operations::data_movement {

void bind_narrow(nb::module_& mod) {
    const auto* doc = R"doc(
        Returns a narrowed view of the input tensor along dimension :attr:`dim`, starting at index :attr:`start`
        with the given :attr:`length`. Like `torch.narrow`, with the restrictions below.

        This is a zero-cost operation: the returned tensor shares the same data buffer as the input tensor.
        No data is copied or moved, so writes through either tensor are visible in the other.

        Args:
            input_tensor (ttnn.Tensor): the input tensor, on device. A TILE input must use 32x32 tiles. A multi-device tensor is narrowed the same way on every device: ``dim``, ``start`` and ``length`` refer to the shape of the tensor on each device.
            dim (int): the dimension to narrow, in ``[-r, r)`` for an input of rank ``r``. Negative values count from the last dimension.
            start (int): the starting index (inclusive), in ``[-shape[dim], shape[dim])``. Negative values count from the end of ``dim``.
            length (int): the length of the narrowed dimension. Must be greater than 0, with ``start + length <= shape[dim]`` after a negative ``start`` is converted to ``start + shape[dim]``.

        Returns:
            ttnn.Tensor: a view of the input tensor with ``shape[dim] == length``, and the input's dtype, layout, buffer type and memory layout. For a sharded input, the shard grid keeps only the cores whose shards hold the window, and when the window lies inside a shard along ``dim``, the shard shape shrinks to the window too. If the window covers all of ``dim``, the input tensor itself is returned.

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

            ``start`` and ``length`` are checked against the logical shape, not the tile-padded shape, so the window
            must lie within the logical size of ``dim``.

            For a TILE input narrowed on one of its last two dims, ``start`` and ``length`` must be multiples of 32.

            A DRAM interleaved input can be narrowed on a dimension only when every dimension before it, in the
            tile-padded shape, has size 1. ``start`` must also fall on a page held by the first DRAM bank, that is,
            the page index of ``start`` must be a multiple of the number of DRAM banks. The last dim cannot be
            narrowed: for TILE the second-to-last dim is padded to at least 32, and a ROW_MAJOR input with all leading
            dims 1, such as ``(1, W)``, fails with a low-level buffer error
            (https://github.com/tenstorrent/tt-metal/issues/68326). A TILE input can be narrowed on its second-to-last
            dim only when all leading dims are 1.

            An L1 sharded input can be narrowed only when the window consists of complete shards, or fits inside a
            shard along ``dim`` and spans shards at the same page offset. Narrowing the last dim inside a shard is
            supported only for TILE layout, with shards that are one tile (32 rows) tall; a ROW_MAJOR input can be
            narrowed on its last dim only in complete shards. In the current implementation, ``start`` for a ROW_MAJOR
            last-dim narrow must also be a multiple of the buffer's alignment in bytes (16 for L1) as an element
            index, not as a byte offset. So for a dtype wider than one byte, a window of complete shards whose byte
            offset is aligned can still be rejected: a ``BFLOAT16`` input with 8-element shards can be narrowed from
            element 16 but not from element 8 (https://github.com/tenstorrent/tt-metal/issues/68326).

        Memory Support:
            - Interleaved: DRAM; L1 interleaved inputs are not supported
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1; DRAM-sharded inputs are not supported
            - ND-sharded inputs are not supported

        Example:

            >>> tensor = ttnn.rand((32, 16, 16, 4), dtype=ttnn.bfloat16, device=device)
            >>> output = ttnn.narrow(tensor, 0, 0, 12)
            >>> print(output.shape)
            ttnn.Shape([12, 16, 16, 4])

        )doc";

    ttnn::bind_function<"narrow">(
        mod, doc, &ttnn::narrow, nb::arg("input_tensor"), nb::arg("dim"), nb::arg("start"), nb::arg("length"));
}
}  // namespace ttnn::operations::data_movement
