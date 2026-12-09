// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_reduce_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "device/aten_reduce_device_operation_types.hpp"
#include "aten_reduce.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_reduce {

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

void bind_aten_reduce_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_reduce">(
        mod,
        R"doc(
        torch's reduction `op` over `dims` of x, as one fused program per call.

        Args:
            x (ttnn.Tensor): the input, TILE layout, interleaved; float32, bfloat16 or int32 (the holder of `src`).
            dims (int, List[int] or None): the reduced dims (-rank <= d < rank, each once); an int d is [d];
                None reduces every dim.

        Keyword Args:
            op (str): one of sum, mean, prod, amax, amin, max, min, argmax, argmin, all, any.
            keepdim (bool): keep the reduced dims as size 1. Defaults to False.
            src (str, optional): x's torch dtype name (float32, bfloat16, bool, int64, int32, int16, int8, uint8);
                defaults to x's holder dtype.
            memory_config (ttnn.MemoryConfig, optional): the outputs' placement (interleaved); defaults to DRAM.
            output_tensor (ttnn.Tensor, optional): the preallocated output of an op returning one tensor.
            output_tensors (List[Optional[ttnn.Tensor]], optional): preallocated outputs in return order.

        Returns:
            ttnn.Tensor, or (values, indices) for max / min. Indices are int32 (torch's int64 in its holder).

        Raises:
            ValueError: an input outside the op's contract (op, src, dtype, rank, dims, placement).
            ttnn.operations._op_contract.UnsupportedAxisValue: a layout other than TILE.
        )doc",
        &ttnn::aten_reduce,
        nb::arg("x"),
        nb::arg("dims").none(),
        nb::kw_only(),
        nb::arg("op"),
        nb::arg("keepdim") = false,
        nb::arg("src") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_reduce
