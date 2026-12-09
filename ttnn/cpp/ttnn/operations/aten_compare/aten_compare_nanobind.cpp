// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "device/aten_compare_device_operation_types.hpp"
#include "aten_compare.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_compare {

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

void bind_aten_compare_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_compare">(
        mod,
        R"doc(
        torch.<op>(a, b) as torch.bool held in BFLOAT16 (1.0 / 0.0), in the broadcast shape, TILE layout.

        The comparison is done on the operands' bit patterns (subnormals stay numbers, +0 == -0, NaN unordered),
        in torch's promoted dtype (bfloat16, float32 or int32), in one device program per call.

        Args:
            a (ttnn.Tensor): device tensor, BFLOAT16 / FLOAT32 / INT32, TILE, interleaved, rank 1..5.
            b (ttnn.Tensor | bool | int | float): a tensor broadcastable with a, or a Python number.

        Keyword Args:
            op (str): one of eq, ne, lt, le, gt, ge, logical_and, logical_or, logical_xor.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement; default DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: BFLOAT16, TILE, the broadcast shape, on a's device.

        Raises:
            ValueError: a malformed call (unknown op, wrong operand type or dtype, host tensor, rank, shapes that
                do not broadcast, an int outside int64, sharded operands or output).
            UnsupportedAxisValue: an input outside SUPPORTED (a non-TILE operand).
        )doc",
        &ttnn::aten_compare,
        nb::arg("a"),
        nb::arg("b"),
        nb::kw_only(),
        nb::arg("op"),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_compare
