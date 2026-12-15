// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_sub_conv0_dw0_nanobind.hpp"

#include <optional>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ct2_sub_conv0_dw0.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::cnn::detail {

void bind_ct2_sub_conv0_dw0(nb::module_& mod) {
    const auto* const doc = R"doc(
    Fused Cohere Transcribe 2 subsampler conv0 (3x3 s=2 1->256 + SiLU + m0) + dw0 (3x3 s=2 depthwise 256 + m1)
    avoiding the 235 MB intermediate DRAM spill.
    )doc";

    ttnn::bind_function<"ct2_sub_conv0_dw0", "ttnn.experimental.">(
        mod,
        doc,
        &ttnn::experimental::ct2_sub_conv0_dw0,
        nb::arg("input"),
        nb::arg("lengths"),
        nb::arg("w0_mat"),
        nb::arg("w1_packed"),
        nb::arg("e_sel"),
        nb::arg("pw0_w"),
        nb::arg("pw0_b"),
        nb::kw_only(),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width") = 128,
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::cnn::detail
