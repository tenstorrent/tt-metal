// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_mm_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "device/aten_mm_device_operation_types.hpp"
#include "aten_mm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_mm {

namespace {

// A support refusal reaches Python as the ttnn.operations._op_contract exception of the same name, the
// NotImplementedError subclasses the eval harness recognizes as a deliberate refusal. Any other exception
// falls through to the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

}  // namespace

void bind_aten_mm_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_mm">(
        mod,
        R"doc(
        PyTorch's mm / bmm / matmul / F.linear: C = op(A) @ op(B) (+ bias, a row vector added to every row).

        A is logical (..., M, K) (stored (..., K, M) with transpose_a); B is logical (K, N) or (..., K, N)
        (stored (N, K) / (..., N, K) with transpose_b). The output is (broadcast leading dims..., M, N), A's
        dtype, TILE layout, DRAM interleaved; with a height-sharded A, height-sharded like A (shard shape [S, N]).

        Args:
            a (ttnn.Tensor): bfloat16 or float32, TILE, DRAM interleaved; or (the sharded mode) bfloat16,
                HEIGHT_SHARDED in L1 with shard shape [S, K], its rows (leading dims folded) exactly cores x S, S, M, K
                and N multiples of 32: every operand stays in place, B (unbatched) and the bias stay in DRAM, no
                transpose_a, activation none or relu.
            b (ttnn.Tensor): same dtype and layout as a, DRAM interleaved; or bfloat8_b / bfloat4_b (a weight
                held in block float) against a bfloat16 a, not transposed, K a multiple of 32.

        Keyword Args:
            transpose_a (bool): a is stored with its last two dims swapped. Defaults to False.
            transpose_b (bool): b is stored with its last two dims swapped. Defaults to False.
            bias (ttnn.Tensor, optional): (N,) or (1, N) row bias of a's dtype and layout, DRAM interleaved.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): default HiFi4, exact math,
                fp32 DEST accumulation (required), half-sync DEST.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.
            activation (str, optional): the output's activation, applied to the product (+ bias) before its single
                rounding: "gelu" (torch's erf form), "gelu_tanh" (approximate='tanh'), "silu", "relu"; None or
                "none": no activation. bfloat16 only.
            residual (ttnn.Tensor, optional): a tensor of the output's shape (a's dtype, TILE, DRAM interleaved;
                with a height-sharded A, HEIGHT_SHARDED in L1 on A's grid and orientation with shard shape [S, N])
                added to the product (+ bias) before the activation (the epilogue). bfloat16 only.

        Returns:
            ttnn.Tensor: the product.

        Raises:
            ValueError: the operands do not fit together (rank, dtype / layout mismatch, K, empty, placement,
                fp32_dest_acc_en=False, bias).
            UnsupportedAxisValue: dtype or layout outside the support contract (a block-float b: transposed, or
                K not a multiple of 32).
        )doc",
        &ttnn::aten_mm,
        nb::arg("a"),
        nb::arg("b"),
        nb::kw_only(),
        nb::arg("transpose_a") = false,
        nb::arg("transpose_b") = false,
        nb::arg("bias") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activation") = nb::none(),
        nb::arg("residual") = nb::none());
}

}  // namespace ttnn::operations::aten_mm
