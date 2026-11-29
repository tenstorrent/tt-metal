// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_conv_decode_nanobind.hpp"
#include "gdn_conv_decode.hpp"

#include "ttnn-nanobind/bind_function.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

namespace ttnn::operations::transformer {

void bind_gdn_conv_decode(nb::module_& mod) {
    const auto* doc =
        R"doc(
        One decode step of the GDN causal conv: the window shift, the depthwise conv over the K taps and the SiLU
        in one op. The window holds the last K conv inputs of every user (tap K-1 the newest); the step shifts it in
        place and convolves the shifted window:

            tap j <- tap j + 1 (j < K-1),  tap K-1 <- x
            out   = silu(sum_j weights[j] * tap j)

        Args:
            x (ttnn.Tensor):              [1, B, C], the step's conv input (the qkv projection).
            window (List[ttnn.Tensor]):   K taps [1, B, C], tap K-1 the newest; updated in place.
            weights (List[ttnn.Tensor]):  K taps [1, 1, C], the depthwise conv weight of each tap.

        All inputs are BFLOAT16, TILE layout, interleaved; B <= 32.

        Keyword Args:
            mask (ttnn.Tensor, optional): [1, B, 1], BFLOAT16. 0 leaves user b's window unwritten (a user that does
                not take the step; its output is still written). Defaults to every user's window shifted.
            memory_config (ttnn.MemoryConfig, optional): memory config of the output. Defaults to x's.

        Returns:
            ttnn.Tensor: silu(conv) [1, B, C], BFLOAT16.
        )doc";

    ttnn::bind_function<"gdn_conv_decode", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::gdn_conv_decode,
        nb::arg("x").noconvert(),
        nb::arg("window"),
        nb::arg("weights"),
        nb::kw_only(),
        nb::arg("mask") = nb::none(),
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::transformer
