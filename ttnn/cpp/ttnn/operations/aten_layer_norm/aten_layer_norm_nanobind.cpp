// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_layer_norm_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/aten_layer_norm_device_operation_types.hpp"
#include "aten_layer_norm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_layer_norm {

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

void bind_aten_layer_norm_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_layer_norm">(
        mod,
        R"doc(
        torch.native_layer_norm(x, normalized_shape, weight, bias, eps) on device tensors, with ATen's (GPU) semantics.

        k = len(normalized_shape), N = prod(normalized_shape); per group of the last k dims of x:
        mean = sum(x) / N, var = sum((x - mean)^2) / N (biased), rstd = 1 / sqrt(var + eps),
        out = (x - mean) * rstd * weight + bias.

        Args:
            x (ttnn.Tensor): bfloat16 or float32, TILE, interleaved (DRAM or L1), on a device.
            normalized_shape (List[int]): the last k dims of x.
            weight (ttnn.Tensor, optional): shape normalized_shape, x's dtype and layout. Defaults to None.
            bias (ttnn.Tensor, optional): shape normalized_shape, x's dtype and layout. Defaults to None.
            eps (float): added to the variance. Defaults to 1e-5.

        Keyword Args:
            stats (bool): True: native_layer_norm (out, mean, rstd); False: layer_norm (out, None, None).
                Defaults to True.
            memory_config (ttnn.MemoryConfig, optional): interleaved placement of every output. Defaults to DRAM.
            output_tensors (List[Optional[ttnn.Tensor]], optional): preallocated (out, mean, rstd), each matching
                the spec the op would allocate. Defaults to None.

        Returns:
            Tuple[ttnn.Tensor, Optional[ttnn.Tensor], Optional[ttnn.Tensor]]: out (x's shape and dtype, TILE),
            mean and rstd (shape x.shape[:-k] + [1] * k, float32, TILE), or None with stats=False.

        Raises:
            ValueError: a malformed call.
            UnsupportedAxisValue: a dtype or layout outside SUPPORTED, or a call no exact-statistics plan takes.
        )doc",
        &ttnn::aten_layer_norm,
        nb::arg("x"),
        nb::arg("normalized_shape"),
        nb::arg("weight") = nb::none(),
        nb::arg("bias") = nb::none(),
        nb::arg("eps") = 1e-5,
        nb::kw_only(),
        nb::arg("stats") = true,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_layer_norm
