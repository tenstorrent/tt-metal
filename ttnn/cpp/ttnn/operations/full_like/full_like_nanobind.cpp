// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "full_like_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>  // bound function takes a variant

#include "full_like.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/full_like/full_like.hpp"

namespace ttnn::operations::full_like {

void bind_full_like_operation(nb::module_& mod) {
    const auto* doc =
        R"doc(full_like(tensor: Tensor, fill_value: float or value, dtype: DataType, layout: Layout, memory_config: MemoryConfig, *, sub_core_grids: CoreRangeSet) -> Tensor

    Create a tensor with the same shape of the given tensor and filled with given fill_value, with the specified `memory_config` and converting its data type to `dtype`.
    This operation only supports TILE_LAYOUT for now.

    On a mesh device the output keeps the input's tensor topology (mesh placements and distribution shape) whenever the
    input is distributed over the whole mesh, so a full_like of a sharded tensor is itself sharded. An input distributed
    over only part of the mesh yields a fully replicated output, as with :func:`ttnn.empty_like`.

    Args:
        * :attr:`input`: The tensor has shape which will be based on to make the output tensor
        * :attr:`fill_value`: The value which will be used to fill the output tensor
        * :attr:`dtype`: The target data type of the output tensor.
        * :attr:`layout`: The target layout of the output tensor.
        * :attr:`memory_config`: The memory configuration for the output tensor.
        * :attr:`sub_core_grids`: The cores to run the operation on. It needs an interleaved `memory_config`. Defaults to `None`, which uses the whole compute grid.
    )doc";

    ttnn::bind_function<"moreh_full_like">(
        mod,
        doc,
        &ttnn::moreh_full_like,
        nb::arg("input"),
        nb::arg("fill_value"),
        nb::arg("dtype") = nb::none(),
        nb::arg("layout") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::kw_only(),
        nb::arg("sub_core_grids") = nb::none());
}

}  // namespace ttnn::operations::full_like
