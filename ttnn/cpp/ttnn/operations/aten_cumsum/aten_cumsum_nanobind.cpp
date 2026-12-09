// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cumsum_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "device/aten_cumsum_device_operation_types.hpp"
#include "aten_cumsum.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_cumsum {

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

void bind_aten_cumsum_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_cumsum">(
        mod,
        R"doc(
        Inclusive scan of x along dim: torch.cumsum (op="sum") or torch.cumprod (op="prod"), with torch's dtype=
        semantics. One native program per call (reader + compute + writer).

        Args:
            x (ttnn.Tensor): TILE layout, interleaved (DRAM or L1), held in float32, bfloat16 or int32.
            dim (int): the scan dim, -rank <= dim < rank.

        Keyword Args:
            op (str): "sum" or "prod". Defaults to "sum".
            src (str, optional): x's torch dtype name (float32, bfloat16, bool, int64, int32, int16, int8, uint8);
                None: named by x's holder dtype.
            dtype (str, optional): the result's torch dtype name (float32, bfloat16, int64, int32, int16, int8,
                uint8); None: torch's default (src for floats, int64 otherwise).
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: x's shape in the result dtype's holder (float32 / bfloat16 / int32), TILE layout.

        Raises:
            ValueError: a contract violation (op, src, dtype, rank 0, a zero dim, dim out of range, sharding).
            UnsupportedAxisValue: x's layout is not TILE.
        )doc",
        &ttnn::aten_cumsum,
        nb::arg("x"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("op") = "sum",
        nb::arg("src") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_cumsum
