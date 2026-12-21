// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isunique_nanobind.hpp"

#include "isunique.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::isunique::detail {
void bind_isunique_operation(nb::module_& mod) {
    const auto* doc =
        R"doc(
            Checks whether the values along ``dim`` of ``input`` are all distinct.

            Returns a ROW_MAJOR uint32 tensor holding 0xFFFFFFFF where every value of the checked slice is unique and
            0 where it has a duplicate. Its shape is ``input``'s shape with ``dim`` removed, or kept as 1 with
            ``keepdim``. With ``dim=None`` the whole tensor is one slice and the output has rank 0 (all-ones shape
            with ``keepdim``).

            Floats compare by value: +0.0 equals -0.0, and NaN equals nothing. An empty slice counts as unique.

            Args:
                input (ttnn.Tensor): bfloat16, float32, int32, uint32, uint16 or uint8 tensor on device, interleaved
                    or height, width, block or ND sharded, in L1 or DRAM, of at most 2**31 values. TILE inputs must use
                    32x32 tiles and are converted to ROW_MAJOR first.
                dim (int, optional): dimension to check. Defaults to None (whole tensor).

            Keyword Args:
                keepdim (bool): keep ``dim`` as size 1 in the output. Defaults to False.
                memory_config (ttnn.MemoryConfig, optional): output memory config, interleaved or sharded. Must match
                    the memory config of ``out`` when both are given. Defaults to the memory config of ``out`` if given,
                    else of an interleaved ``input``, else interleaved in ``input``'s buffer type.
                out (ttnn.Tensor, optional): preallocated ROW_MAJOR uint32 output of the output shape, interleaved or
                    sharded.

            Note:
                Each slice is compared pairwise on one core, so the cost grows with the square of its length.

            Example:
                >>> index = ttnn.from_torch(torch.tensor([[0, 2, 1], [3, 3, 0]], dtype=torch.int32),
                ...                         layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
                >>> ttnn.experimental.isunique(index, dim=1)  # [0xFFFFFFFF, 0]
        )doc";

    ttnn::bind_function<"isunique", "ttnn.experimental.">(
        mod,
        doc,
        &ttnn::experimental::isunique,
        nb::arg("input").noconvert(),
        nb::arg("dim") = nb::none(),
        nb::kw_only(),
        nb::arg("keepdim") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("out") = nb::none());
}

}  // namespace ttnn::operations::experimental::isunique::detail
