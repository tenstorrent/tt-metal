// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_typecast_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include "device/aten_typecast_device_operation_types.hpp"
#include "aten_typecast.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_typecast {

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

void bind_aten_typecast_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_typecast">(
        mod,
        R"doc(
        torch's ``x.to(dst)`` (ATen ``_to_copy`` / ``copy_`` between dtypes) as one fused program.

        x holds src's values in src's holder (torch-tt on ttnn's convention); the output holds ``x.to(dst)``'s
        values in dst's holder. ``src == dst`` is a copy into a freshly allocated buffer.

        Args:
            x (ttnn.Tensor): TILE-layout device tensor in src's holder dtype.

        Keyword Args:
            src (str): torch dtype name of x's values: float32, bfloat16, float8_e4m3fn, bool, int64, int32,
                int16, int8 or uint8.
            dst (str): torch dtype name of the result, one of the same nine.
            memory_config (ttnn.MemoryConfig, optional): output placement; DRAM interleaved by default.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: a TILE tensor in dst's holder dtype, x's shape.

        Raises:
            ValueError: src or dst is not one of the nine names, or x.dtype is not src's holder.
            UnsupportedAxisValue: x is not in TILE layout.
        )doc",
        &ttnn::aten_typecast,
        nb::arg("x"),
        nb::kw_only(),
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_typecast
