// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_scatter_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "device/aten_scatter_device_operation_types.hpp"
#include "aten_scatter.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_scatter {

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

void bind_aten_scatter_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_scatter">(
        mod,
        R"doc(
        PyTorch's index-driven in-place writes (index_copy_ / scatter_ and their reduce forms) on device: writes src
        into x in place at the positions the index names along dim and returns x itself. An empty index dispatches
        nothing.

        Args:
            x (ttnn.Tensor): bfloat16, float32 or int32, TILE, interleaved, on device; written in place.
            dim (int): the indexed dim of x, negative counts from the end.
            index (ttnn.Tensor): int32 positions (1-D for index_copy, x's rank for scatter); clamped to the dim.
            src (ttnn.Tensor or bool / int / float): values of x's dtype, or a Python number.

        Keyword Args:
            mode (str): "index_copy" or "scatter".
            reduce (str, optional): None, "sum", "prod", "mean", "amax" or "amin". Defaults to None.
            include_self (bool): whether x's own value is a term of the reduce. Defaults to True.
            memory_config (ttnn.MemoryConfig, optional): None or x's own. Defaults to None.
            output_tensor (ttnn.Tensor, optional): preallocated output; must be x itself. Defaults to None.

        Returns:
            ttnn.Tensor: x.

        Raises:
            ValueError: an argument outside the op's contract.
            UnsupportedAxisValue: a layout other than TILE.
        )doc",
        &ttnn::aten_scatter,
        nb::arg("x"),
        nb::arg("dim"),
        nb::arg("index"),
        nb::arg("src"),
        nb::kw_only(),
        nb::arg("mode"),
        nb::arg("reduce") = nb::none(),
        nb::arg("include_self") = true,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_scatter
