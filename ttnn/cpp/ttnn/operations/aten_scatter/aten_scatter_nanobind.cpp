// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_scatter_nanobind.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>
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

// The Python entry's type checks (contract checks 1-6 and 9, in its order) for a call the typed overload does not
// take: each raises ValueError with the Python entry's message, never nanobind's TypeError.
[[noreturn]] void type_fail(const std::string& what) { throw std::invalid_argument("aten_scatter: " + what); }

std::string py_type_name(nb::handle h) { return nb::cast<std::string>(h.type().attr("__name__")); }

std::string repr_of(nb::handle h) { return nb::repr(h).c_str(); }

bool is_name_in(nb::handle h, std::initializer_list<std::string_view> names) {
    if (!nb::isinstance<nb::str>(h)) {
        return false;
    }
    const auto name = nb::cast<std::string>(h);
    return std::find(names.begin(), names.end(), name) != names.end();
}

// Contract check 6 / 7 for a Python number src: bool, int or float (subclasses included). An int beyond int64 is
// decided here on x's dtype, the way the Python entry's float(v) / int32 range checks decide it; one outside
// [-2^63, 2^64), which torch takes no scalar for, also sets `beyond_scalar_range` (the entry refuses it where the
// Python op's conversion raised).
AtenScatterSource number_of(nb::handle v, DataType x_dtype, bool& beyond_scalar_range) {
    if (nb::isinstance<nb::bool_>(v)) {
        return AtenScatterSource{nb::cast<bool>(v)};
    }
    if (nb::isinstance<nb::float_>(v)) {
        return AtenScatterSource{PyFloat_AsDouble(v.ptr())};
    }
    int overflow = 0;
    const auto n = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
    if (overflow == 0) {
        return AtenScatterSource{static_cast<int64_t>(n)};
    }
    const std::string text = nb::str(v).c_str();
    if (x_dtype == DataType::INT32) {
        type_fail(fmt::format("{} is outside int32's range [-2^31, 2^31)", text));
    }
    const double f = PyFloat_AsDouble(v.ptr());
    if (PyErr_Occurred() != nullptr) {
        PyErr_Clear();
        type_fail(fmt::format("{} is too large for {}", text, x_dtype));
    }
    // torch takes an int scalar as an int64, or as a uint64 above that range, and rounds a uint64 to float directly:
    // hand on that float (exact in a double), never the double's own rounding of the int, which can differ by an ulp
    beyond_scalar_range = overflow < 0;
    if (!beyond_scalar_range) {
        const auto u = PyLong_AsUnsignedLongLong(v.ptr());
        beyond_scalar_range = PyErr_Occurred() != nullptr;
        PyErr_Clear();
        if (!beyond_scalar_range) {
            return AtenScatterSource{static_cast<double>(static_cast<float>(u))};
        }
    }
    return AtenScatterSource{f};
}

// One call's arguments in C++ form, converted under the GIL.
struct CheckedCall {
    Tensor x;
    int64_t dim = 0;
    Tensor index;
    AtenScatterSource src;
    std::string mode;
    std::optional<std::string> reduce;
    bool include_self = true;
    std::optional<MemoryConfig> memory_config;
    std::optional<Tensor> output_tensor;
    bool src_beyond_scalar_range = false;  // an int src outside [-2^63, 2^64) (number_of)
};

CheckedCall check_call(
    nb::handle x,
    nb::handle dim,
    nb::handle index,
    nb::handle src,
    nb::handle mode,
    nb::handle reduce,
    nb::handle include_self,
    nb::handle memory_config,
    nb::handle output_tensor) {
    // 1-3: arguments
    if (!is_name_in(mode, {"index_copy", "scatter"})) {
        type_fail(fmt::format("mode must be one of ('index_copy', 'scatter'), got {}", repr_of(mode)));
    }
    if (!reduce.is_none() && !is_name_in(reduce, {"sum", "prod", "mean", "amax", "amin"})) {
        type_fail(fmt::format(
            "reduce must be one of (None, 'sum', 'prod', 'mean', 'amax', 'amin'), got {}", repr_of(reduce)));
    }
    if (!nb::isinstance<nb::bool_>(include_self)) {
        type_fail(fmt::format("include_self must be a bool, got {}", py_type_name(include_self)));
    }
    // 4 / 5: x and index
    if (!nb::isinstance<Tensor>(x)) {
        type_fail(fmt::format("x must be a ttnn.Tensor, got {}", py_type_name(x)));
    }
    const auto& x_tensor = nb::cast<const Tensor&>(x);
    if (!nb::isinstance<Tensor>(index)) {
        type_fail(fmt::format("index must be a ttnn.Tensor, got {}", py_type_name(index)));
    }
    // 6 / 7: src kind (and a number beyond int64)
    // a Python bool is an int: nb::int_ covers both
    const bool src_is_number = nb::isinstance<nb::int_>(src) || nb::isinstance<nb::float_>(src);
    if (!nb::isinstance<Tensor>(src) && !src_is_number) {
        type_fail(fmt::format("src must be a ttnn.Tensor or a Python bool / int / float, got {}", py_type_name(src)));
    }
    bool src_beyond_scalar_range = false;
    AtenScatterSource source = src_is_number ? number_of(src, x_tensor.dtype(), src_beyond_scalar_range)
                                             : AtenScatterSource{nb::cast<const Tensor&>(src)};
    // 9: dim (an int, not a bool; an int beyond int64 is outside any rank)
    if (nb::isinstance<nb::bool_>(dim) || !nb::isinstance<nb::int_>(dim)) {
        type_fail(fmt::format("dim must be an int, got {}", py_type_name(dim)));
    }
    int overflow = 0;
    int64_t dim_value = PyLong_AsLongLongAndOverflow(dim.ptr(), &overflow);
    if (overflow != 0) {
        dim_value = overflow > 0 ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
    }
    // 13: memory_config (anything but None or a MemoryConfig is not x's own)
    std::optional<MemoryConfig> memory_config_value;
    if (!memory_config.is_none()) {
        if (!nb::isinstance<MemoryConfig>(memory_config)) {
            type_fail("memory_config must be None or x's own: the op writes x where it is");
        }
        memory_config_value = nb::cast<MemoryConfig>(memory_config);
    }
    std::optional<Tensor> output_value;
    if (!output_tensor.is_none()) {
        if (!nb::isinstance<Tensor>(output_tensor)) {
            type_fail(fmt::format("output_tensor must be None or a ttnn.Tensor, got {}", py_type_name(output_tensor)));
        }
        output_value = nb::cast<const Tensor&>(output_tensor);
    }
    return CheckedCall{
        .x = x_tensor,
        .dim = dim_value,
        .index = nb::cast<const Tensor&>(index),
        .src = std::move(source),
        .mode = nb::cast<std::string>(mode),
        .reduce = reduce.is_none() ? std::nullopt : std::optional<std::string>(nb::cast<std::string>(reduce)),
        .include_self = nb::cast<bool>(include_self),
        .memory_config = std::move(memory_config_value),
        .output_tensor = std::move(output_value),
        .src_beyond_scalar_range = src_beyond_scalar_range,
    };
}

// The overload nanobind falls back to when the typed one does not take the call: the Python entry's type checks,
// then the same op. bind_function releases the GIL across the call; the checks re-acquire it.
Tensor aten_scatter_checked(
    nb::handle x,
    nb::handle dim,
    nb::handle index,
    nb::handle src,
    nb::handle mode,
    nb::handle reduce,
    nb::handle include_self,
    nb::handle memory_config,
    nb::handle output_tensor) {
    std::optional<CheckedCall> call;
    {
        nb::gil_scoped_acquire gil;
        call.emplace(check_call(x, dim, index, src, mode, reduce, include_self, memory_config, output_tensor));
    }
    if (call->src_beyond_scalar_range) {
        return aten_scatter_int_beyond_scalar_range(
            call->x,
            call->dim,
            call->index,
            call->src,
            call->mode,
            call->reduce,
            call->include_self,
            call->memory_config,
            call->output_tensor);
    }
    return ttnn::aten_scatter(
        call->x,
        call->dim,
        call->index,
        call->src,
        call->mode,
        call->reduce,
        call->include_self,
        call->memory_config,
        call->output_tensor);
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
            output_tensor (ttnn.Tensor, optional): preallocated output of x's spec. x itself is written in place;
                another tensor receives x with the writes applied, and x is left as it was. Defaults to None.

        Returns:
            ttnn.Tensor: x, or output_tensor when one is given.

        Raises:
            ValueError: an argument outside the op's contract.
            UnsupportedAxisValue: a layout other than TILE.
        )doc",
        ttnn::overload_t(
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
            nb::arg("output_tensor") = nb::none()),
        // Any other call: the Python entry's type checks raise ValueError, as the Python op did.
        ttnn::overload_t(
            &aten_scatter_checked,
            nb::arg("x").none(),
            nb::arg("dim").none(),
            nb::arg("index").none(),
            nb::arg("src").none(),
            nb::kw_only(),
            nb::arg("mode").none(),
            nb::arg("reduce") = nb::none(),
            nb::arg("include_self") = true,
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none()));
}

}  // namespace ttnn::operations::aten_scatter
