// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_pool_nanobind.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "device/aten_pool_device_operation_types.hpp"
#include "aten_pool.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_pool {

namespace {

// kernel_size, stride, padding, dilation and output_size as the call gave them: a sequence of ints, or None.
// The Python op's _int_seq took only entries _is_int accepts (is_python_int), while nanobind's int64 caster takes
// anything its converting pass reads through PyNumber_Index (a bool, a 0-d integer tensor); this type's caster refuses
// what _is_int refused.
struct IntListArg {
    std::optional<std::vector<int64_t>> ints;
};

// divisor_override as the call gave it: an int, or None; refused as above when _is_int refused it.
struct IntArg {
    std::optional<int64_t> integer;
};

// The Python op's _is_int: an instance of numbers.Integral that is not a bool. numpy's integers are (numbers registers
// them); an object that only converts through __index__ (a 0-d torch or numpy integer tensor) is not. An exact int
// takes the first test, so the usual call never looks up numbers.Integral. Runs during argument conversion (GIL held).
bool is_python_int(PyObject* value) noexcept {
    if (PyLong_CheckExact(value)) {
        return true;
    }
    if (PyBool_Check(value)) {
        return false;
    }
    PyObject* numbers = PyImport_ImportModule("numbers");
    PyObject* integral = numbers != nullptr ? PyObject_GetAttrString(numbers, "Integral") : nullptr;
    const int is_integral = integral != nullptr ? PyObject_IsInstance(value, integral) : -1;
    Py_XDECREF(integral);
    Py_XDECREF(numbers);
    if (is_integral < 0) {
        PyErr_Clear();
    }
    return is_integral == 1;
}

}  // namespace

}  // namespace ttnn::operations::aten_pool

namespace nanobind::detail {

// nanobind's list caster (stl/detail/nb_list.h) with int64 entries, taking None as absent. Like the Python op's
// _int_seq, it takes a list or a tuple only (nanobind's caster takes any sequence: a range, an array) whose entries
// _is_int accepts (is_python_int). A refused value fails the overload, so a call with one raises TypeError, as nanobind
// does for a float entry.
template <>
struct type_caster<ttnn::operations::aten_pool::IntListArg> {
    NB_TYPE_CASTER(
        ttnn::operations::aten_pool::IntListArg,
        const_name("list[") + make_caster<int64_t>::Name + const_name("] | tuple[") + make_caster<int64_t>::Name +
            const_name(", ...]"))

    bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
        if (src.is_none()) {
            value.ints.reset();
            return true;
        }
        if (!isinstance<nanobind::list>(src) && !isinstance<nanobind::tuple>(src)) {
            return false;
        }
        size_t size = 0;
        PyObject* temp = nullptr;
        PyObject** items = seq_get(src.ptr(), &size, &temp);
        bool success = items != nullptr;
        std::vector<int64_t> ints;
        if (success) {
            ints.reserve(size);
            make_caster<int64_t> caster;
            const uint8_t entry_flags = flags_for_local_caster<int64_t>(flags);
            for (PyObject* item : std::span<PyObject* const>(items, size)) {
                if (!ttnn::operations::aten_pool::is_python_int(item) ||
                    !caster.from_python(handle(item), entry_flags, cleanup)) {
                    success = false;
                    break;
                }
                ints.push_back(caster.value);
            }
        }
        Py_XDECREF(temp);
        if (success) {
            value.ints = std::move(ints);
        }
        return success;
    }
};

// nanobind's int64 caster, taking None as absent and refusing what _is_int refused (is_python_int).
template <>
struct type_caster<ttnn::operations::aten_pool::IntArg> {
    NB_TYPE_CASTER(ttnn::operations::aten_pool::IntArg, make_caster<int64_t>::Name)

    bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
        if (src.is_none()) {
            value.integer.reset();
            return true;
        }
        if (!ttnn::operations::aten_pool::is_python_int(src.ptr())) {
            return false;
        }
        make_caster<int64_t> caster;
        if (!caster.from_python(src, flags_for_local_caster<int64_t>(flags), cleanup)) {
            return false;
        }
        value.integer = caster.value;
        return true;
    }
};

}  // namespace nanobind::detail

namespace ttnn::operations::aten_pool {

namespace {

// The public call: ttnn::aten_pool with the int arguments read through the bool-refusing casters above.
AtenPoolResult call_aten_pool(
    const Tensor& x,
    const std::string& mode,
    const IntListArg& kernel_size,
    const IntListArg& stride,
    const IntListArg& padding,
    const IntListArg& dilation,
    bool ceil_mode,
    bool count_include_pad,
    const IntArg& divisor_override,
    const IntListArg& output_size,
    bool return_indices,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    return ttnn::aten_pool(
        x,
        mode,
        kernel_size.ints,
        stride.ints,
        padding.ints,
        dilation.ints,
        ceil_mode,
        count_include_pad,
        divisor_override.integer,
        output_size.ints,
        return_indices,
        memory_config,
        output_tensor,
        output_tensors);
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
    } catch (const FootprintDoesNotFit& refusal) {
        // The Python planner's solve_blocks raised a plain NotImplementedError.
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

// Python's validate() refused an x that is not a ttnn.Tensor with a ValueError. The typed overload cannot take one,
// so nanobind tries this overload after it: it takes any other x (the rest typed alike, so a Tensor x never lands here)
// and raises that ValueError.
AtenPoolResult refuse_non_tensor_x(
    nb::handle x,
    const std::string& /*mode*/,
    const IntListArg& /*kernel_size*/,
    const IntListArg& /*stride*/,
    const IntListArg& /*padding*/,
    const IntListArg& /*dilation*/,
    bool /*ceil_mode*/,
    bool /*count_include_pad*/,
    const IntArg& /*divisor_override*/,
    const IntListArg& /*output_size*/,
    bool /*return_indices*/,
    const std::optional<MemoryConfig>& /*memory_config*/,
    const std::optional<Tensor>& /*output_tensor*/,
    const std::optional<std::vector<std::optional<Tensor>>>& /*output_tensors*/) {
    std::string type_name;
    {
        const nb::gil_scoped_acquire gil;  // the call runs with the GIL released
        type_name = nb::cast<std::string>(nb::getattr(x.type(), "__name__"));
    }
    throw std::invalid_argument(fmt::format("aten_pool: x must be a ttnn.Tensor, got {}", type_name));
}

}  // namespace

void bind_aten_pool_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_pool">(
        mod,
        R"doc(
        PyTorch's pooling over the last nd (2 or 3) dims of a channels-first TILE tensor: max_pool, avg_pool,
        adaptive_avg_pool and adaptive_max_pool, as torch computes them. One device program per call.

        Args:
            x (ttnn.Tensor): input, TILE layout, interleaved (DRAM or L1), bfloat16, float32 or int32 (max only),
                rank nd + 1 or nd + 2.

        Keyword Args:
            mode (str): "max", "avg", "adaptive_avg" or "adaptive_max".
            kernel_size (List[int], optional): max / avg window, one int per pooled dim (2 or 3).
            stride (List[int], optional): defaults to kernel_size.
            padding (List[int], optional): each in [0, kernel_size // 2]; defaults to 0.
            dilation (List[int], optional): max only; defaults to 1.
            ceil_mode (bool): torch's ceil_mode. Defaults to False.
            count_include_pad (bool): avg divisor counts the padding. Defaults to True.
            divisor_override (int, optional): avg only, non-zero.
            output_size (List[int], optional): adaptive modes, one int per pooled dim.
            return_indices (bool): max modes: also return torch's int32 flat indices. Defaults to False.
            memory_config (ttnn.MemoryConfig, optional): output placement, interleaved. Defaults to DRAM.
            output_tensor (ttnn.Tensor, optional): preallocated values output; it must match the spec the op would
                allocate, and must not share memory with x.
            output_tensors (List[Optional[ttnn.Tensor]], optional): preallocated outputs in return order
                (values, then indices), instead of output_tensor; each must match the spec the op would allocate.

        Returns:
            ttnn.Tensor, or (values, indices) when return_indices is True.

        Raises:
            ValueError: invalid arguments (x not a ttnn.Tensor, mode, dtype, geometry, sharded tensors).
            UnsupportedAxisValue: x not in TILE layout (ttnn.operations._op_contract).
            NotImplementedError: one output tile's input footprint does not fit L1.
        )doc",
        ttnn::overload_t(
            &call_aten_pool,
            nb::arg("x"),
            nb::kw_only(),
            nb::arg("mode"),
            nb::arg("kernel_size") = nb::none(),
            nb::arg("stride") = nb::none(),
            nb::arg("padding") = nb::none(),
            nb::arg("dilation") = nb::none(),
            nb::arg("ceil_mode") = false,
            nb::arg("count_include_pad") = true,
            nb::arg("divisor_override") = nb::none(),
            nb::arg("output_size") = nb::none(),
            nb::arg("return_indices") = false,
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("output_tensors") = nb::none()),
        ttnn::overload_t(
            &refuse_non_tensor_x,
            nb::arg("x"),
            nb::kw_only(),
            nb::arg("mode"),
            nb::arg("kernel_size") = nb::none(),
            nb::arg("stride") = nb::none(),
            nb::arg("padding") = nb::none(),
            nb::arg("dilation") = nb::none(),
            nb::arg("ceil_mode") = false,
            nb::arg("count_include_pad") = true,
            nb::arg("divisor_override") = nb::none(),
            nb::arg("output_size") = nb::none(),
            nb::arg("return_indices") = false,
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("output_tensors") = nb::none()));
}

}  // namespace ttnn::operations::aten_pool
