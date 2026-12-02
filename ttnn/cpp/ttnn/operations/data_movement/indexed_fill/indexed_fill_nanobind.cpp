// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "indexed_fill_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "indexed_fill.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_indexed_fill(nb::module_& mod) {
    const auto* doc =
        R"doc(
            Returns a copy of ``input_tensor_a`` in which slice ``batch_id[k]`` along :attr:`dim` is replaced by slice
            ``k`` of ``input_tensor_b``, for each ``k``. Slices of ``input_tensor_a`` that no index names are copied
            unchanged.

            Args:
                batch_id (ttnn.Tensor): the indices, as a ROW_MAJOR UINT32 or INT32 tensor on device, interleaved in DRAM or L1. The indices run along its last dimension, and every other dimension must have size 1.
                input_tensor_a (ttnn.Tensor): the tensor to fill, on device. Must have rank 4. A host tensor crashes the process instead of raising an error (https://github.com/tenstorrent/tt-metal/issues/67721).
                input_tensor_b (ttnn.Tensor): the replacement slices, on device, with the same rank, dtype and layout as ``input_tensor_a``. Its size along ``dim`` must equal the number of indices, and every other dimension must match ``input_tensor_a``. Dims 0 and 1 of a TILE input, and dims 0, 1 and 2 of a ROW_MAJOR input, are filled without a permute, and then every dimension other than ``dim`` must also match in the padded shape.

            Keyword Args:
                memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output tensor. Defaults to `None`, which uses the memory configuration of ``input_tensor_a``. A sharded memory configuration without a shard spec gets one derived from ``input_tensor_a``.
                dim (int, optional): the dimension to fill along, in ``[-4, 4)``. Negative values count from the last dimension. Defaults to `0`.

            Returns:
                ttnn.Tensor: a new tensor, never a view, with the logical shape, dtype and layout of ``input_tensor_a`` and the memory configuration given by ``memory_config``. Its padded shape is the one its layout and memory configuration give, so it can differ from ``input_tensor_a``'s: for example, a ROW_MAJOR sharded input with shards wider than the tensor gives an interleaved output without that extra width.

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

                An index outside ``[0, input_tensor_a.shape[dim])``, including a negative INT32 index, names no slice
                and is skipped. If an index appears more than once, the slice of ``input_tensor_b`` listed last wins.

                Filling along the last dim of a ROW_MAJOR input, or one of the last two dims of a TILE input, permutes
                both inputs so that ``dim`` comes first, and permutes the result back. On the last dim, this turns NaN
                into infinity and ``-0.0`` into ``0.0`` for ``BFLOAT16``
                (https://github.com/tenstorrent/tt-metal/issues/67719), and rounds ``BFLOAT8_B`` and ``BFLOAT4_B``
                values again into new blocks, so they can differ from the input's.

            Memory Support:
                - Interleaved: DRAM and L1. ``input_tensor_a``, ``input_tensor_b`` and the output can each use a different buffer type
                - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED, in DRAM or L1, and ND sharded. A sharded input can give an interleaved output, and the reverse
                - A sharded BFLOAT8_B or BFLOAT4_B ``input_tensor_a`` or ``input_tensor_b`` is not supported for dims 2 and 3; interleaved inputs can still give a sharded output (https://github.com/tenstorrent/tt-metal/issues/67720)
                - A ROW_MAJOR HEIGHT_SHARDED ``input_tensor_a`` whose shard rows are not a multiple of 32 bytes fails for ``dim`` 0 when ``batch_id`` is in L1 and the output is sharded the same way with one batch per core; ``batch_id`` in DRAM avoids it (https://github.com/tenstorrent/tt-metal/issues/67722)
                - A ROW_MAJOR WIDTH_SHARDED or BLOCK_SHARDED ``input_tensor_a``, ``input_tensor_b`` or output is supported for ``dim`` 0 and the last dim, but not for dims 1 and 2. For ``dim`` 0, ``input_tensor_a`` and the output must both be in L1 with the same memory layout, grid and shard shape, ROW_MAJOR shard orientation and even sharding, and ``input_tensor_b`` must be interleaved. With a WIDTH_SHARDED ``input_tensor_a``, ``input_tensor_b`` can also be WIDTH_SHARDED in L1 on the same grid, with the same shard width and ROW_MAJOR shard orientation. With a BLOCK_SHARDED ``input_tensor_a``, the grid must be rectangular, with ``input_tensor_a.shape[0]`` divisible by its number of rows
        )doc";

    ttnn::bind_function<"indexed_fill">(
        mod,
        doc,
        &ttnn::indexed_fill,
        nb::arg("batch_id").noconvert(),
        nb::arg("input_tensor_a").noconvert(),
        nb::arg("input_tensor_b").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dim") = 0);
}

}  // namespace ttnn::operations::data_movement::detail
