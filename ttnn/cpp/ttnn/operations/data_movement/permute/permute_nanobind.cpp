// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "permute_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn-nanobind/bind_function.hpp"

#include "permute.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_permute(nb::module_& mod) {
    const auto* doc = R"doc(
        Permutes the dimensions of the input tensor according to the specified permutation.

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            dims (List[int]): the new order of the dimensions. Its length must equal the rank of the tensor; negative values count from the last dimension.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`: an interleaved input keeps its memory configuration, and for a sharded input the output's memory configuration is derived from the input's. A ROW_MAJOR WIDTH_SHARDED or BLOCK_SHARDED input whose last two dims are not both multiples of 32 gives an L1 interleaved output when ``dims`` moves any dimension.
            pad_value (float, optional): value used to fill the tile padding that a permute exposes on ``BFLOAT16``, ``FLOAT32``, ``INT32`` and ``UINT32`` TILE tensors. Integer tensors truncate it toward zero and saturate. Defaults to `0.0`.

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

            ``BFLOAT8_B`` and ``BFLOAT4_B`` are supported for interleaved and sharded tensors of rank 4 or less.

            TILE tensors must use 32x32 tiles, except in a permute that moves only dimensions of size 1 before the last
            two and keeps the input's memory configuration.

            On Quasar, the input can also be an MX tensor (one of ``ttnn.MX_DTYPES``) in TILE layout. MX tensors are
            supported for any rank. Swapping N and C of a rank-4 tensor, and the identity permutation, run natively.
            Every other permutation, including rank > 4, requires interleaved input and output (sharded MX tensors are
            rejected; convert with ``ttnn.to_memory_config`` first); it is done in BFLOAT16 (staged in DRAM) and the
            result is converted back to the input's MX format.

            On Quasar, ``BFLOAT16`` input values must not be NaN when ``dims`` moves the last dimension, and ``-0.0``
            can come out as ``0.0`` (https://github.com/tenstorrent/tt-metal/issues/67719).

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED input and output; DRAM-sharded input is also accepted
            - With an L1-sharded ``BFLOAT8_B`` or ``BFLOAT4_B`` input, a permute that keeps dim 0 runs as transposes, and the HC transpose converts to ``BFLOAT16`` and back on the sharded tensor. That conversion back fails when the tensor has a last dim that is not a multiple of 16 and more than one 2D slice, e.g. ``(0, 2, 1, 3)`` and ``(0, 2, 3, 1)`` on a ``[4, 1, 64, 50]`` input with the default output; ``(0, 2, 1, 3)`` works with an interleaved output
    )doc";

    ttnn::bind_function<"permute">(
        mod,
        doc,
        ttnn::overload_t(
            +[](const ttnn::Tensor& input_tensor,
                const ttsl::SmallVector<int64_t>& dims,
                const std::optional<ttnn::MemoryConfig>& memory_config,
                float pad_value) {
                return ttnn::permute(
                    input_tensor,
                    dims,
                    memory_config,
                    ttnn::operations::data_movement::numeric_pad_value_to_op_pad_value(
                        input_tensor.dtype(), pad_value));
            },
            nb::arg("input_tensor").noconvert(),
            nb::arg("dims"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("pad_value") = 0.0f),
        ttnn::overload_t(
            +[](const ttnn::Tensor& input_tensor, const ttsl::SmallVector<int64_t>& dims, float pad_value) {
                return ttnn::permute(
                    input_tensor,
                    dims,
                    ttnn::operations::data_movement::numeric_pad_value_to_op_pad_value(
                        input_tensor.dtype(), pad_value));
            },
            nb::arg("input_tensor").noconvert(),
            nb::arg("dims"),
            nb::arg("pad_value") = 0.0f));
}

}  // namespace ttnn::operations::data_movement::detail
