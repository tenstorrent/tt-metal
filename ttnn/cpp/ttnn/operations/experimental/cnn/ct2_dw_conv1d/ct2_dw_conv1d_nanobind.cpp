// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_dw_conv1d_nanobind.hpp"

#include <optional>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ct2_dw_conv1d.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::cnn::detail {

void bind_ct2_dw_conv1d(nb::module_& mod) {
    const auto* const doc = R"doc(
    Fused depthwise 1D convolution + optional SiLU on tiled [1, 1, B*T, D] BF16 tensors.
    weight_packed has shape [1, 1, (K+1)*32, D] in TILE_LAYOUT (K broadcast weight tile rows + 1 bias tile row).
    )doc";

    ttnn::bind_function<"ct2_dw_conv1d", "ttnn.experimental.">(
        mod,
        doc,
        &ttnn::experimental::ct2_dw_conv1d,
        nb::arg("input"),
        nb::arg("weight_packed"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("seq_len"),
        nb::arg("kernel_size") = 9,
        nb::arg("apply_silu") = true,
        nb::arg("out_bfp8") = false,
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::cnn::detail
