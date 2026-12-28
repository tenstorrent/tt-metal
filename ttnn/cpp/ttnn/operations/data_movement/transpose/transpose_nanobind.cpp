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
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_transpose(nb::module_& mod) {
    // The Quasar BFLOAT16 NaN and -0.0 rule in this docstring comes from tenstorrent/tt-metal#67719: #67889 made
    // Wormhole and Blackhole keep both, but Quasar's LLK has no UInt16 unpack.
    const auto* doc =
        R"doc(
            Returns a tensor with dimensions ``dim1`` and ``dim2`` of the input tensor swapped.

            Args:
                input_tensor (ttnn.Tensor): the input tensor.
                dim1 (int): the first dimension to swap. Negative values count from the last dimension.
                dim2 (int): the second dimension to swap. Negative values count from the last dimension.

            Keyword Args:
                memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`: an interleaved input keeps its memory configuration, and an L1 sharded input gives an L1 output, sharded or interleaved depending on the input's shard spec and on the dimensions swapped. A given ``memory_config`` sets the output's memory configuration.
                pad_value (float, optional): value that fills the tile padding that the transpose exposes on a ``BFLOAT16``, ``FLOAT32``, ``INT32`` or ``UINT32`` TILE output when exactly one of ``dim1`` and ``dim2`` is among the last two dimensions. Integer outputs truncate it toward zero and saturate. Must be `0.0` when ``dim1`` and ``dim2`` are both among the last two dimensions or both outside them. Defaults to `0.0`.

            Returns:
                ttnn.Tensor: the output tensor, with the same dtype and layout as the input.

            Note:
                Supported dtypes and layouts:

                .. list-table::
                   :header-rows: 1

                   * - Dtypes
                     - Layouts
                   * - BFLOAT16, FLOAT32, INT32, UINT32
                     - TILE, ROW_MAJOR
                   * - UINT8
                     - ROW_MAJOR
                   * - BFLOAT8_B, BFLOAT4_B
                     - TILE

                ``BFLOAT8_B`` and ``BFLOAT4_B`` are supported for interleaved tensors of rank 4 or less.

                TILE tensors must use 32x32 tiles, except in a transpose that keeps the input's memory configuration and
                whose ``dim1`` and ``dim2`` name the same dimension or two size-1 dimensions before the last two.

                On Quasar, input values can't be ``BFLOAT8_B``, ``BFLOAT4_B`` or ``UINT32``, except ``UINT32`` in a
                transpose that keeps the input's memory configuration and whose ``dim1`` and ``dim2`` name the same
                dimension or two size-1 dimensions before the last two.

                On Quasar, ``BFLOAT16`` input values must not be NaN when ``dim1`` or ``dim2`` is the last dimension, and
                ``-0.0`` can come out as ``0.0``.

                MX tensors (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``; Quasar only) are TILE layout only. The N<->C swap
                moves whole tiles and runs natively, as does a transpose that moves no data. Every other transpose requires
                interleaved input and output (sharded MX tensors are rejected; convert with ``ttnn.to_memory_config``
                first); it is done in BFLOAT16 (staged in DRAM) and the result is converted back to the input's MX format.

            Memory Support:
                - Interleaved: DRAM and L1
                - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED input and output in L1, for ``BFLOAT16`` and ``FLOAT32`` tensors
        )doc";

    ttnn::bind_function<"transpose">(
        mod,
        doc,

        // Overload 1: with memory_config
        ttnn::overload_t(
            +[](const ttnn::Tensor& input_tensor,
                int64_t dim1,
                int64_t dim2,
                const std::optional<ttnn::MemoryConfig>& memory_config,
                float pad_value) {
                return ttnn::transpose(
                    input_tensor,
                    dim1,
                    dim2,
                    memory_config,
                    ttnn::operations::data_movement::numeric_pad_value_to_op_pad_value(
                        input_tensor.dtype(), pad_value));
            },
            nb::arg("input_tensor"),
            nb::arg("dim1"),
            nb::arg("dim2"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("pad_value") = 0.0f),

        // Overload 2: without memory_config
        ttnn::overload_t(
            +[](const ttnn::Tensor& input_tensor, int64_t dim1, int64_t dim2, float pad_value) {
                return ttnn::transpose(
                    input_tensor,
                    dim1,
                    dim2,
                    ttnn::operations::data_movement::numeric_pad_value_to_op_pad_value(
                        input_tensor.dtype(), pad_value));
            },
            nb::arg("input_tensor"),
            nb::arg("dim1"),
            nb::arg("dim2"),
            nb::arg("pad_value") = 0.0f));
}
}  // namespace ttnn::operations::data_movement::detail
