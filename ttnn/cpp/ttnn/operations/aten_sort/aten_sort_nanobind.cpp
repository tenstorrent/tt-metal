// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_sort_nanobind.hpp"

#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/aten_sort_device_operation_types.hpp"
#include "aten_sort.hpp"
#include "aten_sort_contract.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_sort {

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

std::string repr_of(nb::handle value) { return nb::repr(value).c_str(); }

// aten_sort.py _is_int: a Python int that is not a bool.
bool is_python_int(nb::handle value) { return nb::isinstance<nb::int_>(value) && !nb::isinstance<nb::bool_>(value); }

// A bool argument's value; a value of another type is recorded in `wrong` (its repr) and stands in as `fallback`.
bool flag_value(nb::handle value, std::optional<std::string>& wrong, bool fallback) {
    if (nb::isinstance<nb::bool_>(value)) {
        return nb::cast<bool>(value);
    }
    wrong = repr_of(value);
    return fallback;
}

// Python's validate() refuses an argument of the wrong Python type with ValueError, at its own place in its check
// order, where typed parameters would have nanobind raise TypeError before the op runs. So x, mode, dim, k and the
// flags arrive as Python objects: a mode other than 'sort' / 'topk' and an x that is not a ttnn.Tensor are refused
// here (validate()'s first two checks), every other wrongly typed argument by check_call at its own step. A dim past
// int32 is out of every rank's range, refused with its repr like a dim of another type.
std::tuple<Tensor, Tensor> aten_sort_from_python(
    nb::handle x,
    nb::handle mode,
    nb::handle dim,
    nb::handle k,
    nb::handle descending,
    nb::handle largest,
    nb::handle sorted,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    const Tensor* input = nullptr;
    std::string mode_value;
    int32_t dim_value = 0;
    std::optional<int64_t> k_value;
    WrongTypeArguments wrong;
    bool descending_value = false;
    bool largest_value = true;
    bool sorted_value = true;
    {
        const nb::gil_scoped_acquire gil;  // __call__ runs with the GIL released; these are Python objects
        if (nb::isinstance<nb::str>(mode)) {
            mode_value = nb::cast<std::string>(mode);
        }
        if (mode_value != "sort" && mode_value != "topk") {
            throw std::invalid_argument(fmt::format("aten_sort: mode must be 'sort' or 'topk', got {}", repr_of(mode)));
        }
        if (!nb::isinstance<Tensor>(x)) {
            const nb::object type_name = x.type().attr("__name__");
            throw std::invalid_argument(
                fmt::format("aten_sort: x must be a ttnn.Tensor, got {}", nb::cast<std::string>(type_name)));
        }
        input = nb::inst_ptr<Tensor>(x);
        int64_t dim_int = 0;
        if (is_python_int(dim) && nb::try_cast<int64_t>(dim, dim_int) &&
            dim_int >= std::numeric_limits<int32_t>::min() && dim_int <= std::numeric_limits<int32_t>::max()) {
            dim_value = static_cast<int32_t>(dim_int);
        } else {
            wrong.dim = repr_of(dim);
        }
        descending_value = flag_value(descending, wrong.descending, false);
        largest_value = flag_value(largest, wrong.largest, true);
        sorted_value = flag_value(sorted, wrong.sorted, true);
        if (is_python_int(k)) {
            int64_t k_int = 0;
            // a k past int64 is out of every line's range, as int64's largest is
            k_value = nb::try_cast<int64_t>(k, k_int) ? k_int : std::numeric_limits<int64_t>::max();
        } else if (!k.is_none()) {
            wrong.k = repr_of(k);
        }
    }
    if (has_wrong_type(wrong)) {
        // refuses the call where validate() did: at its first wrongly typed argument, or at an earlier fault
        check_call(
            *input,
            mode_value,
            dim_value,
            k_value,
            descending_value,
            largest_value,
            sorted_value,
            memory_config,
            wrong);
        TT_THROW("aten_sort: an argument of the wrong type passed the contract checks");
    }
    return ttnn::aten_sort(
        *input,
        mode_value,
        dim_value,
        k_value,
        descending_value,
        largest_value,
        sorted_value,
        memory_config,
        output_tensors);
}

}  // namespace

void bind_aten_sort_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_sort">(
        mod,
        R"doc(
        (values, indices) = torch.sort(x, dim, descending, stable=True) for mode "sort",
        torch.topk(x, k, dim, largest, sorted) for mode "topk". One device program per call.

        Args:
            x (ttnn.Tensor): bfloat16, float32 or int32, TILE layout, interleaved, rank 1..8.

        Keyword Args:
            mode (str): "sort" or "topk".
            dim (int): the dimension to sort along. Defaults to -1.
            k (int, optional): topk's k, 1 <= k <= x.shape[dim]; None for "sort".
            descending (bool): sort order ("sort" only). Defaults to False.
            largest (bool): the k largest (True) or smallest ("topk" only). Defaults to True.
            sorted (bool): "topk" only; the result is always sorted. Defaults to True.
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM.
            output_tensors (list of optional ttnn.Tensor, optional): preallocated (values, indices), each
                matching the spec the op would allocate.

        Returns:
            (ttnn.Tensor, ttnn.Tensor): values (x's dtype, bit-exact copies of x's elements) and indices
            (int32), TILE, with zeros in their tile padding.

        Raises:
            ValueError: invalid arguments (mode, x not a ttnn.Tensor, dtype, rank, dim, the flags not bools, k,
                the other mode's arguments, sharding).
            UnsupportedAxisValue: x not in TILE layout.
        )doc",
        &aten_sort_from_python,
        // .none(): nanobind refuses None for an argument whose default is not None; validate() takes any object
        // for these and refuses a wrong one with ValueError (aten_sort_from_python).
        nb::arg("x").none(),
        nb::kw_only(),
        nb::arg("mode").none(),
        nb::arg("dim").none() = -1,
        nb::arg("k") = nb::none(),
        nb::arg("descending").none() = false,
        nb::arg("largest").none() = true,
        nb::arg("sorted").none() = true,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_sort
