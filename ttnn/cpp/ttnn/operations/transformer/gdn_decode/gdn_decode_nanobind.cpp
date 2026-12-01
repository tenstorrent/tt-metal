// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gdn_decode_nanobind.hpp"
#include "gdn_decode.hpp"

#include "ttnn-nanobind/bind_function.hpp"

#include <nanobind/stl/optional.h>

namespace ttnn::operations::transformer {

void bind_gdn_decode(nb::module_& mod) {
    const auto* doc =
        R"doc(
        One fused T=1 gated delta rule decode step. Updates the state in place and returns o.
        q and k arrive raw: the op l2-normalizes both (|x| = sqrt(x . x + eps)) and multiplies q by scale.

            delta = v - exp(g) * (k @ h)
            o     = exp(g) * (q @ h) + beta * (q . k) * delta
            h     = exp(g) * h + k^T (beta * delta)

        Args:
            q (ttnn.Tensor):     [B, 1, H, K], raw; the op l2-normalizes it and multiplies by scale.
            k (ttnn.Tensor):     [B, 1, H, K], raw; the op l2-normalizes it.
            v (ttnn.Tensor):     [B, 1, H, V]
            beta (ttnn.Tensor):  [B, 1, H]
            g (ttnn.Tensor):     [B, 1, H], log-space decay.
            state (ttnn.Tensor): [B, H, K, V], updated in place.

        All inputs are FLOAT32, TILE layout, interleaved.

        Keyword Args:
            scale (float): multiplies q after its l2 norm, usually K ** -0.5.
            eps (float): l2 norm epsilon, usually L2_NORM_EPS from ttnn_delta_rule_ops (as in l2_norm_ttnn).
            memory_config (ttnn.MemoryConfig, optional): memory config of o. Defaults to v's.
            mask (ttnn.Tensor, optional): [B, 1, 1], FLOAT32. 0 leaves user b's state unwritten (a user that does
                not take the step; its o is still written). Defaults to every user's state written.

        Returns:
            ttnn.Tensor: o [B, 1, H, V], FLOAT32.
        )doc";

    ttnn::bind_function<"gdn_decode", "ttnn.transformer.">(
        mod,
        doc,
        &ttnn::transformer::gdn_decode,
        nb::arg("q").noconvert(),
        nb::arg("k").noconvert(),
        nb::arg("v").noconvert(),
        nb::arg("beta").noconvert(),
        nb::arg("g").noconvert(),
        nb::arg("state").noconvert(),
        nb::kw_only(),
        nb::arg("scale"),
        nb::arg("eps"),
        nb::arg("memory_config") = nb::none(),
        nb::arg("mask") = nb::none());

    const auto* qkv_doc =
        R"doc(
        gdn_decode with q, k and v read straight from the decode conv output (ttnn.transformer.gdn_conv_decode), so
        no slices, head repeats, reshapes or typecasts run before the op. Updates the state in place and returns o.

        Args:
            qkv (ttnn.Tensor):   [1, B, C], BFLOAT16: q (Nk * K channels) | k (Nk * K) | v (H * V). Value head j
                                 uses key head j / (H / Nk); Nk follows from C, H, K and V.
            beta (ttnn.Tensor):  [B, 1, H], FLOAT32.
            g (ttnn.Tensor):     [B, 1, H], FLOAT32, log-space decay.
            state (ttnn.Tensor): [B, H, K, V], FLOAT32, updated in place.

        All inputs are TILE layout, interleaved; B <= 32.

        Keyword Args:
            scale (float): multiplies q after its l2 norm, usually K ** -0.5.
            eps (float): l2 norm epsilon, as gdn_decode.
            memory_config (ttnn.MemoryConfig, optional): memory config of o. Defaults to qkv's.
            mask (ttnn.Tensor, optional): [B, 1, 1], FLOAT32, as gdn_decode.
            dt_bias (ttnn.Tensor, optional): [1, 1, H], FLOAT32. With neg_exp_A: beta and g are the raw input
                projections b and a, [1, B, H] BFLOAT16 (user b in row b), and the op makes the gates itself,
                beta = sigmoid(b) and g = neg_exp_A * softplus(a + dt_bias).
            neg_exp_A (ttnn.Tensor, optional): [1, 1, H], FLOAT32, -exp(A_log); given together with dt_bias.

        Returns:
            ttnn.Tensor: o [B, 1, H, V], FLOAT32.
        )doc";

    ttnn::bind_function<"gdn_decode_qkv", "ttnn.transformer.">(
        mod,
        qkv_doc,
        &ttnn::transformer::gdn_decode_qkv,
        nb::arg("qkv").noconvert(),
        nb::arg("beta").noconvert(),
        nb::arg("g").noconvert(),
        nb::arg("state").noconvert(),
        nb::kw_only(),
        nb::arg("scale"),
        nb::arg("eps"),
        nb::arg("memory_config") = nb::none(),
        nb::arg("mask") = nb::none(),
        nb::arg("dt_bias") = nb::none(),
        nb::arg("neg_exp_A") = nb::none());
}

}  // namespace ttnn::operations::transformer
