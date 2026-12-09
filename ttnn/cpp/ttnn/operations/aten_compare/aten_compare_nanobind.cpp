// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare_nanobind.hpp"

#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "device/aten_compare_device_operation.hpp"
#include "device/aten_compare_device_operation_types.hpp"
#include "aten_compare.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_compare {

namespace {

// type(obj).__name__ (the GIL held).
std::string short_type_name(nb::handle obj) { return nb::str(nb::getattr(obj.type(), "__name__")).c_str(); }

// b as a Python number or tensor (the GIL held): aten_compare.py _check_contract's check 3 (a ttnn.Tensor or a bool /
// int / float, else ValueError) and its int64 range of an int b, which an int past it has no C++ value to defer.
AtenCompareOperand operand_from_python(nb::handle b) {
    if (nb::isinstance<Tensor>(b)) {
        return AtenCompareOperand(std::in_place_type<Tensor>, nb::cast<Tensor>(b));
    }
    if (PyBool_Check(b.ptr())) {
        return AtenCompareOperand(std::in_place_type<bool>, PyObject_IsTrue(b.ptr()) == 1);
    }
    if (PyLong_Check(b.ptr())) {
        int overflow = 0;
        const auto value = PyLong_AsLongLongAndOverflow(b.ptr(), &overflow);
        if (overflow != 0) {
            const std::string message =
                fmt::format("aten_compare: int number {} outside int64's range", nb::str(b).c_str());
            throw std::invalid_argument(message);
        }
        return AtenCompareOperand(std::in_place_type<int64_t>, static_cast<int64_t>(value));
    }
    if (PyFloat_Check(b.ptr())) {
        return AtenCompareOperand(std::in_place_type<double>, PyFloat_AsDouble(b.ptr()));
    }
    const std::string message =
        fmt::format("aten_compare: b must be a ttnn.Tensor or a bool / int / float, got {}", short_type_name(b));
    throw std::invalid_argument(message);
}

// The call's operands, converted from Python.
struct PythonOperands {
    std::string op;
    Tensor a;
    AtenCompareOperand b;
};

// The Python entry: the checks of aten_compare.py _check_contract on the Python types, which typed parameters'
// casters would turn into TypeError (a non-str op, an `a` that is no ttnn.Tensor, a `b` that is neither a tensor nor
// a bool / int / float) or let through (an int past int64 converted to a float), then the C++ op. A refusal is the
// source's ValueError, in the source's order (1. the op, 2. a, 3. b); every later check is ttnn::aten_compare's.
Tensor aten_compare_from_python(
    nb::handle a,
    nb::handle b,
    nb::handle op,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    const PythonOperands operands = [&] {
        const nb::gil_scoped_acquire acquire;  // bind_function releases the GIL around the call
        const bool op_is_str = PyUnicode_Check(op.ptr()) != 0;
        std::string op_name = op_is_str ? nb::cast<std::string>(op) : std::string();
        if (!op_is_str || !find_op_code(op_name).has_value()) {
            refuse_op(nb::repr(op).c_str());
        }
        if (!nb::isinstance<Tensor>(a)) {
            const std::string message =
                fmt::format("aten_compare: a must be a ttnn.Tensor, got {}", short_type_name(a));
            throw std::invalid_argument(message);
        }
        return PythonOperands{.op = std::move(op_name), .a = nb::cast<Tensor>(a), .b = operand_from_python(b)};
    }();
    return ttnn::aten_compare(operands.a, operands.b, operands.op, memory_config, output_tensor);
}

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
        &aten_compare_from_python,
        nb::arg("a"),
        nb::arg("b"),
        nb::kw_only(),
        nb::arg("op"),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_compare
