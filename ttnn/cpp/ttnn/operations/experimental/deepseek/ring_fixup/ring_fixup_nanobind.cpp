// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_fixup_nanobind.hpp"

#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/deepseek/ring_fixup/ring_fixup.hpp"

namespace ttnn::operations::experimental::deepseek::detail {

void bind_ring_fixup(::nanobind::module_& mod) {
    namespace nb = nanobind;
    ttnn::bind_function<"spec_ring_fixup", "ttnn.experimental.deepseek.">(
        mod,
        R"doc(
        A speculative-decode round's ring fixup over many layers' sliding rings, in one program, in place.

        Args:
            rings (List[ttnn.Tensor]): ``[1, 1, R, D]`` BFLOAT16 TILE DRAM interleaved, one per layer.
            shadows (List[ttnn.Tensor]): ``[1, 1, S, D]`` (``S <= R``), one per ring.
            info (ttnn.Tensor): ``[1, 1, 1, W]`` INT32 ROW_MAJOR DRAM: the span's first row and rows (multiples of
                32), then the rejected ring rows (``-1`` for none). In the span a rejected row is restored from the
                shadow and every other row is snapshot into it.
        )doc",
        &ttnn::experimental::deepseek::spec_ring_fixup,
        nb::arg("rings"),
        nb::arg("shadows"),
        nb::arg("info"));
}

}  // namespace ttnn::operations::experimental::deepseek::detail
