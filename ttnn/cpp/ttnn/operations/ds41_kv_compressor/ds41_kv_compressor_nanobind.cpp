// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds41_kv_compressor_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/ds41_kv_compressor_device_operation_types.hpp"
#include "ds41_kv_compressor.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::ds41_kv_compressor {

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

void bind_ds41_kv_compressor_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"ds41_kv_compressor">(
        mod,
        R"doc(
        DeepSeek-V4.1-Flash fused KV compressor (one chip, prefill).

        p (fp32 projection output) -> [pair pool, ratio 2] -> bf16 (RNE) -> RMSNorm -> bf16 latent (output 1)
        -> RoPE on the last 64 values -> bf16 -> rows >= valid zeroed -> 320-byte bfloat4_b row records (output 2).
        The ratio follows p's width: 1024 -> 2 ([kv | gate]), 512 -> 1.

        Args:
            p (ttnn.Tensor): [1, 1, rows, 1024 | 512] float32, TILE, DRAM interleaved; rows in {256, 512, 640, 1024}.
            norm_weight (ttnn.Tensor): [1, 1, 1, 512] bfloat16, ROW_MAJOR, DRAM interleaved.
            cos (ttnn.Tensor): [1, 1, n, 64] bfloat16, TILE, DRAM interleaved (n = rows / ratio).
            sin (ttnn.Tensor): [1, 1, n, 64] bfloat16, TILE, DRAM interleaved.

        Keyword Args:
            valid (int): complete groups, 0 <= valid <= n; rows >= valid get zero records.
            eps (float): RMSNorm epsilon, > 0.
            bf16_rounding (str): "rne" (the only value). Defaults to "rne".
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): defaults to HiFi2, fp32 DEST,
                math_approx_mode False.
            output_tensors (List[Optional[ttnn.Tensor]], optional): preallocated (latent, records); each must
                match the spec the op would allocate.

        Returns:
            Tuple[ttnn.Tensor, ttnn.Tensor]: latent [1, 1, n, 512] bfloat16 TILE DRAM, records [1, 1, n, 320]
            uint8 ROW_MAJOR DRAM (one record per page).

        Raises:
            UnsupportedAxisValue: p's dtype, layout, memory layout, buffer type, width or row count,
                fp32_dest_acc_en or bf16_rounding outside the supported set.
            ValueError: the other contract violations (shapes, dtypes, layouts of the other inputs, valid, eps,
                math_approx_mode).
        )doc",
        &ttnn::ds41_kv_compressor,
        nb::arg("p"),
        nb::arg("norm_weight"),
        nb::arg("cos"),
        nb::arg("sin"),
        nb::kw_only(),
        // noconvert: a Python bool (an int subclass) is refused, as the Python op refused it.
        nb::arg("valid").noconvert(),
        nb::arg("eps"),
        nb::arg("bf16_rounding") = "rne",
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::ds41_kv_compressor
