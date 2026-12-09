// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_binary_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "device/aten_binary_device_operation_types.hpp"
#include "aten_binary.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_binary {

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

void bind_aten_binary_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_binary">(
        mod,
        R"doc(
        torch.add / sub / mul / div on device with torch's CPU results.

            out = a + alpha * b   (add)        out = a * b   (mul)
            out = a - alpha * b   (sub)        out = a / b   (div)

        One device program (reader + compute + writer); a broadcast b is never expanded in DRAM.

        Args:
            a (ttnn.Tensor): tiled (32x32), interleaved; float32, bfloat16 or int32.
            b (ttnn.Tensor or number): a tensor of a's dtype and layout, right-aligned broadcastable to a's
                shape, or a Python number.

        Keyword Args:
            op (str): "add", "sub", "mul" or "div" (int32 div is refused).
            alpha (int or float): b's multiplier for add / sub; must be 1 for mul / div. Defaults to 1.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op allocates.

        Returns:
            ttnn.Tensor: a's shape and dtype, TILE layout.

        Raises:
            ValueError: calls torch would reject (bad op, dtype / layout mismatch, non-broadcastable b,
                alpha out of range or with mul / div, int32 div).
            UnsupportedAxisValue: inputs outside the support contract (ttnn.operations._op_contract).
        )doc",
        &ttnn::aten_binary,
        nb::arg("a"),
        nb::arg("b"),
        nb::kw_only(),
        nb::arg("op"),
        nb::arg("alpha") = 1,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_binary
