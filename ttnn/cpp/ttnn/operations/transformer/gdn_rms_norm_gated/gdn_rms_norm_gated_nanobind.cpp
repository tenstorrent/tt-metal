// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_rms_norm_gated_nanobind.hpp"
#include "gdn_rms_norm_gated.hpp"

#include "ttnn-nanobind/bind_function.hpp"

#include <nanobind/stl/optional.h>

namespace ttnn::operations::transformer {

void bind_gdn_rms_norm_gated(nb::module_& mod) {
    const auto* doc =
        R"doc(
        The GDN decode output: the gated RMS norm of the recurrence output, per head, in one op (the rms_norm,
        reshapes, sigmoid and multiply between the recurrence and the output projection):

            out[b, j * V + c] = o[b, j, c] / sqrt(mean_c(o[b, j, :]^2) + eps) * weight[c] * sigmoid(z[b, j * V + c])

        Args:
            o (ttnn.Tensor):       [B, 1, H, V], FLOAT32, the recurrence output (gdn_decode / gdn_decode_qkv).
            z (ttnn.Tensor):       [1, B, H * V], BFLOAT16, the gate input.
            weight (ttnn.Tensor):  [1, 32, V], FLOAT32, the norm weight in every row (made once, at load), the same
                for every head.

        All inputs are TILE layout, interleaved; B <= 32.

        Keyword Args:
            eps (float): RMS norm epsilon.
            memory_config (ttnn.MemoryConfig, optional): memory config of the output. Defaults to z's.

        Returns:
            ttnn.Tensor: out [1, B, H * V], FLOAT32.
        )doc";

    ttnn::bind_function<"gdn_rms_norm_gated", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::gdn_rms_norm_gated,
        nb::arg("o").noconvert(),
        nb::arg("z").noconvert(),
        nb::arg("weight").noconvert(),
        nb::kw_only(),
        nb::arg("eps"),
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::transformer
