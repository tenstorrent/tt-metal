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

namespace ttnn::operations::data_movement::detail {

void bind_permute(nb::module_& mod) {
    const auto* doc = R"doc(
        Permutes the dimensions of the input tensor according to the specified permutation.

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            dims (List[int]): the new order of the dimensions. Its length must equal the rank of the tensor; negative values count from the last dimension.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`: an interleaved input keeps its memory configuration, and for a sharded input the output's memory configuration is derived from the input's. A ROW_MAJOR WIDTH_SHARDED or BLOCK_SHARDED input whose last two dims are not both multiples of 32 gives an L1 interleaved output when ``dims`` moves any dimension.
            pad_value (float, optional): value used to fill the tile padding that a permute exposes on ``BFLOAT16``, ``FLOAT32`` and ``UINT32`` TILE tensors. Defaults to `0.0`.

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

            ``BFLOAT8_B`` and ``BFLOAT4_B`` support interleaved and sharded tensors with standard 32x32 tiles
            and ``pad_value=0.0``. When the last dimension changes, values are regrouped under new shared exponents
            and may be rounded again. For sharded inputs, preserving the last dimension preserves the logical input values.

            On Quasar, the input can also be an MX tensor (one of ``ttnn.MX_DTYPES``) in TILE layout. MX tensors are
            supported for any rank. Swapping N and C of a rank-4 tensor, and the identity permutation, run natively.
            Every other permutation, including rank > 4, requires interleaved input and output (sharded MX tensors are
            rejected; convert with ``ttnn.to_memory_config`` first); it is done in BFLOAT16 (staged in DRAM) and the
            result is converted back to the input's MX format.

            ``BFLOAT16`` input values must not be NaN when ``dims`` moves the last dimension.

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED input and output; DRAM-sharded input is also accepted
            - A sharded ROW_MAJOR output, including one whose shard spec the op derives, must have a shard width, in bytes, that is a multiple of the L1 alignment
    )doc";

    ttnn::bind_function<"permute">(
        mod,
        doc,
        ttnn::overload_t(
            nb::overload_cast<
                const ttnn::Tensor&,
                const ttsl::SmallVector<int64_t>&,
                const std::optional<ttnn::MemoryConfig>&,
                float>(&ttnn::permute),
            nb::arg("input_tensor").noconvert(),
            nb::arg("dims"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("pad_value") = 0.0f),
        ttnn::overload_t(
            nb::overload_cast<const ttnn::Tensor&, const ttsl::SmallVector<int64_t>&, float>(&ttnn::permute),
            nb::arg("input_tensor").noconvert(),
            nb::arg("dims"),
            nb::arg("pad_value") = 0.0f));
}

}  // namespace ttnn::operations::data_movement::detail
