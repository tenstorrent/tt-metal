// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dropout_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"

#include "ttnn/operations/experimental/dropout/dropout.hpp"

namespace ttnn::operations::experimental::dropout::detail {

void bind_experimental_dropout_operation(nb::module_& mod) {
    const auto* doc =
        R"doc(
        Applies dropout to :attr:`input_tensor` element-wise.

        .. math::
            \verb|dropout|(\mathrm{{input\_tensor}}_i)

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            probability (float): Dropout probability. In average total_elems * probability elements will be zeroed out.
            scale (float): Scales output tensor. In general scale = 1.0/(1.0-probability).
            seed (uint32_t): seed used for RNG. The mask is a function of the seed (offset by the device ID when
                `use_per_device_seed` is true) and each element's position, so the same seed rebuilds the same mask
                whatever the core grid and whatever ran before.

        Keyword Args:
            use_per_device_seed (bool, optional): offset the seed by the device ID on each device of a mesh. Defaults to `True`.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes, layouts, and ranks:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
                 - Ranks
               * - BFLOAT16
                 - TILE
                 - 2, 3, 4

        Example:
            >>> tensor = ttnn.from_torch(torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
            >>> seed = 124
            >>> prob = 0.2
            >>> output = ttnn.experimental.dropout(tensor,  probability=prob, scale= 1.0/(1.0 - prob), seed=seed)
        )doc";

    ttnn::bind_function<"dropout", "ttnn.experimental.">(
        mod,
        doc,
        &ttnn::experimental::dropout,
        nb::arg("input_tensor"),
        nb::arg("probability"),
        nb::arg("scale"),
        nb::arg("seed"),
        nb::kw_only(),
        nb::arg("use_per_device_seed") = true,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}
}  // namespace ttnn::operations::experimental::dropout::detail
