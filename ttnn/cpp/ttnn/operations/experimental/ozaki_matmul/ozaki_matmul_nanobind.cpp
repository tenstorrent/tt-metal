// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_nanobind.hpp"

#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "device/ozaki_common.hpp"
#include "ozaki_matmul.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::ozaki_matmul::detail {

void bind_ozaki_matmul(nb::module_& mod) {
    ttnn::bind_function<"ozaki_slice_weight", "ttnn.experimental.">(
        mod,
        R"doc(
        ozaki_slice_weight(weight_tensor, *, num_slices_b=6, transpose_b=False, memory_config=None, sub_core_grids=None)

        Slices a FLOAT32 TILE matrix B on Blackhole into an exact-FP32 Ozaki distinct-slice
        5-bit BFLOAT16 TILE stack of shape [..., num_slices_b * ceil32(K), N] with exact power-of-two
        per-column scales folded into every slice.

        When ``transpose_b=True``, ``weight_tensor`` has shape [..., N, K] and is transposed on-the-fly
        into [..., num_slices_b * ceil32(K), N].

        Call once on static weights before passing the result to ``ttnn.experimental.ozaki_matmul``.
        )doc",
        &ttnn::experimental::ozaki_slice_weight,
        nb::arg("weight_tensor"),
        nb::kw_only(),
        nb::arg("num_slices_b") = kDefaultNumSlicesB,
        nb::arg("transpose_b") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none());

    ttnn::bind_function<"ozaki_matmul", "ttnn.experimental.">(
        mod,
        R"doc(
        ozaki_matmul(input_tensor, weight_tensor, *, bias_tensor=None, residual_tensor=None, activation=None, num_slices_a=4, num_slices_b=6, max_bit_sum=28, b_is_presliced=None, transpose_a=False, transpose_b=False, memory_config=None, sub_core_grids=None)

        Blackhole-optimized exact-FP32 Ozaki-scheme matrix multiplication / linear layer:
            Y = act(op(A) @ op(B) [+ bias]) [+ residual]

        Uses LoFi lane-exact bfp8_b (7-bit packer-sliced A, DEST-resident residual) x bf16 (5-bit
        fixed-point B with exact power-of-two column scales) pair products accumulated smallest-first
        in FP32 DEST, achieving ~5e-8 relative L2 vs FP64 (exceeding CPU FP32 GEMM accuracy).

        Parameters
        ----------
        input_tensor : ttnn.Tensor
            FLOAT32 TILE tensor of shape [..., M, K] (or [..., K, M] when ``transpose_a=True``) on Blackhole.
        weight_tensor : ttnn.Tensor
            Either a pre-sliced BFLOAT16 TILE stack from ``ozaki_slice_weight`` of shape
            [..., num_slices_b * ceil32(K), N] (fastest path for static weights), or a dynamic
            FLOAT32 TILE tensor of shape [..., K, N] (or [..., N, K] when ``transpose_b=True``),
            sliced on-device automatically.
        bias_tensor : Optional[ttnn.Tensor]
            Optional FLOAT32 TILE bias of shape [N], [1, N], [..., 1, N], or [..., 32, N].
            The 32-row form is a pre-broadcast row bias whose 32 rows must be identical
            (reused across every M tile without on-device row broadcasting).
        residual_tensor : Optional[ttnn.Tensor]
            Optional FLOAT32 TILE residual tensor matching the output shape, added after activation.
        activation : Optional[str]
            Optional fused activation: ``None`` / ``"none"`` or ``"gelu"`` (exact-FP32 3-row 2-phase SFPU GELU).
        num_slices_a : int, default: 4
            Number of 7-bit bfp8_b slices for A (1..6).
        num_slices_b : int, default: 6
            Number of 5-bit bf16 slices for B (1..6).
        max_bit_sum : int, default: 28
            Keep pairs (i, j) with 7*i + 5*j <= max_bit_sum. Default (4, 6, 28) = 16 pairs (~5e-8 vs FP64);
            (4, 5, 23) = 12 pairs (~1.5e-7 vs FP64, ~CPU FP32).
        b_is_presliced : Optional[bool], default: None
            Auto-detected from weight_tensor dtype when None (BFLOAT16 -> True, FLOAT32 -> False).
        transpose_a : bool, default: False
            If True, fuse exact-FP32 transpose of ``input_tensor`` (input shape [..., K, M] -> logical [..., M, K]).
        transpose_b : bool, default: False
            If True, fuse exact-FP32 transpose of unsliced FLOAT32 ``weight_tensor`` (input shape [..., N, K] -> logical [..., K, N]).
        memory_config : Optional[ttnn.MemoryConfig], default: None
            Output memory config (defaults to input_tensor memory config).
        sub_core_grids : Optional[ttnn.CoreRangeSet], default: None
            Optional core grid restriction.
        )doc",
        &ttnn::experimental::ozaki_matmul,
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::kw_only(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("residual_tensor") = nb::none(),
        nb::arg("activation") = nb::none(),
        nb::arg("num_slices_a") = kDefaultNumSlicesA,
        nb::arg("num_slices_b") = kDefaultNumSlicesB,
        nb::arg("max_bit_sum") = kDefaultMaxBitSum,
        nb::arg("b_is_presliced") = nb::none(),
        nb::arg("transpose_a") = false,
        nb::arg("transpose_b") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none());
}

}  // namespace ttnn::operations::experimental::ozaki_matmul::detail
