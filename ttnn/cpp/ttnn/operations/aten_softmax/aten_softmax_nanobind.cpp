// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_softmax_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "device/aten_softmax_device_operation_types.hpp"
#include "aten_softmax.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_softmax {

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

void bind_aten_softmax_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_softmax">(
        mod,
        R"doc(
        torch's `_softmax(x, dim, False)` / `_safe_softmax(x, dim)` / `_log_softmax(x, dim, False)` on device.

        Args:
            x (ttnn.Tensor): bfloat16 or float32, TILE layout, interleaved (DRAM or L1), rank >= 1.
            dim (int): the reduced dimension, -rank <= dim < rank.

        Keyword Args:
            mode (str): "softmax", "safe_softmax" or "log_softmax". Defaults to "softmax".
            half_to_float (bool): must be False. Defaults to False.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: x's shape and dtype, TILE layout, at memory_config.

        Raises:
            ValueError: invalid mode, half_to_float, rank 0, dim out of range, or a sharded x / memory_config.
            ttnn.operations._op_contract.UnsupportedAxisValue: a dtype or layout outside SUPPORTED.
        )doc",
        &ttnn::aten_softmax,
        nb::arg("x"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("mode") = "softmax",
        nb::arg("half_to_float") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_softmax
