// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where_nanobind.hpp"

#include <cstdint>
#include <exception>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "device/aten_where_device_operation_types.hpp"
#include "aten_where.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_where {

namespace {

// repr(o) as text, for an error message; a repr that raises (an int past Python's digit limit) gives a placeholder.
std::string repr_text(nb::handle o) noexcept {
    try {
        return nb::repr(o).c_str();
    } catch (const std::exception&) {
        return "<object without a repr>";
    }
}

}  // namespace

}  // namespace ttnn::operations::aten_where

// The contract's argument types are exact Python types (the Python's _is_number: type(v) in (bool, int, float)), and
// an argument of any other type is a ValueError, not a TypeError. Each argument variant lists the exact types first
// (nanobind's variant caster tries every alternative without implicit conversion before any with it) and
// ForeignArgument last, which takes any object: so a numpy scalar, None or a torch tensor reaches the entry as a
// ForeignArgument instead of being converted or failing the call.
namespace nanobind::detail {

// An exact Python int that the int64 and uint64 alternatives before it did not hold.
template <>
struct type_caster<ttnn::operations::aten_where::OutOfRangeInt> {
    NB_TYPE_CASTER(ttnn::operations::aten_where::OutOfRangeInt, const_name("int"))

    bool from_python(handle src, uint8_t /*flags*/, cleanup_list* /*cleanup*/) noexcept {
        if (!src.type().is(nanobind::int_(0).type())) {  // type(v) is int: no subclass, as _is_number
            return false;
        }
        value.repr = ttnn::operations::aten_where::repr_text(src);
        return true;
    }

    // An argument-only type: never returned to Python.
    static handle from_cpp(const Value& /*src*/, rv_policy /*policy*/, cleanup_list* /*cleanup*/) noexcept {
        return none().release();
    }
};

// Any Python object, described for the contract's ValueError.
template <>
struct type_caster<ttnn::operations::aten_where::ForeignArgument> {
    NB_TYPE_CASTER(ttnn::operations::aten_where::ForeignArgument, const_name("object"))

    bool from_python(handle src, uint8_t /*flags*/, cleanup_list* /*cleanup*/) noexcept {
        value.type_name = ttnn::operations::aten_where::repr_text(src.type());
        value.repr = ttnn::operations::aten_where::repr_text(src);
        return true;
    }

    // An argument-only type: never returned to Python.
    static handle from_cpp(const Value& /*src*/, rv_policy /*policy*/, cleanup_list* /*cleanup*/) noexcept {
        return none().release();
    }
};

}  // namespace nanobind::detail

namespace ttnn::operations::aten_where {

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

void bind_aten_where_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_where">(
        mod,
        R"doc(
        torch.where(cond != 0, a, b) over the torch broadcast shape, bit-exact, as one device program.

        Args:
            cond (ttnn.Tensor): the condition; bfloat16, float32 or int32, TILE layout, interleaved.
            a (ttnn.Tensor or bool/int/float): the value where cond is nonzero.
            b (ttnn.Tensor or bool/int/float): the value where cond is zero.

        Keyword Args:
            dtype (str, optional): result dtype, one of "float32", "bfloat16", "int32", "bool" (bool is held in
                bfloat16 as 1.0 / 0.0). Required when a and b are both numbers; default: the tensor operand's.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Default DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: the result, TILE layout, of the broadcast shape.

        Raises:
            ValueError: inputs that do not fit the contract (argument types: numbers are exact Python bool / int /
                float; dtypes, devices, shapes, numbers, sharding).
            UnsupportedAxisValue: inputs outside SUPPORTED (a non-TILE layout, an output larger than every operand).
        )doc",
        &ttnn::aten_where,
        // .none(): nanobind's dispatch refuses None for an argument without it (TypeError) before any caster runs;
        // the Python contract refuses a None cond, a or b with ValueError, so None must reach ForeignArgument.
        nb::arg("cond").none(),
        nb::arg("a").none(),
        nb::arg("b").none(),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_where
