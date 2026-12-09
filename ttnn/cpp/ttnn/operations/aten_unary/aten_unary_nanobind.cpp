// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_unary_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include "device/aten_unary_device_operation_types.hpp"
#include "aten_unary.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_unary {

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

void bind_aten_unary_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_unary">(
        mod,
        R"doc(
        torch's elementwise unary `op` on x: y = f_op(x) per element with torch's results (float32 math, one
        round-to-nearest-even into bfloat16), x's shape and dtype, TILE layout, zeros in the output's tile padding.

        Args:
            x (ttnn.Tensor): interleaved device tensor, bfloat16, float32 or int32, TILE layout with 32x32 tiles
                and the default tile padding.

        Keyword Args:
            op (str): one of neg, abs, relu, square, rsqrt, sqrt, reciprocal, exp, log, sigmoid, silu, tanh,
                gelu, gelu_tanh, erf, cos, sin (int32 only with neg, abs, relu, square).
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement; default DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: f_op(x).

        Raises:
            ValueError: an unknown op, an unsupported dtype, int32 with a float-only op, a sharded x or
                memory_config, or a TILE x with another tile shape or padding.
            UnsupportedAxisValue: a non-TILE x.
        )doc",
        &ttnn::aten_unary,
        nb::arg("x"),
        nb::kw_only(),
        nb::arg("op"),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_unary
