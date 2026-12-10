// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_group_norm_nanobind.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <fmt/format.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/aten_group_norm_device_operation_types.hpp"
#include "aten_group_norm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_group_norm {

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

// aten_group_norm.py MEMORY_FORMATS, in its order (the refusal prints the tuple).
constexpr std::array<std::string_view, 2> kMemoryFormats{"contiguous", "channels_last"};

// The arguments of a call as the C++ entry takes them. x points into its Python object, which the call holds.
struct CallArguments {
    const Tensor* x = nullptr;
    std::optional<Tensor> weight;
    std::optional<Tensor> bias;
    int64_t num_samples = 0;
    int64_t channels = 0;
    int64_t hxw = 0;
    int64_t group = 0;
    double eps = 0.0;
    bool return_stats = true;
    std::string memory_format;
};

std::string repr_of(nb::handle value) { return nb::repr(value).c_str(); }

// isinstance(value, numbers.<abc>): only reached for a value that is not a builtin int / float.
bool is_number_instance(nb::handle value, const char* abc) {
    const nb::object abc_type = nb::module_::import_("numbers").attr(abc);
    return nb::isinstance(value, abc_type);
}

// _is_int of aten_group_norm.py: numbers.Integral and not bool.
bool is_int(nb::handle value) {
    if (nb::isinstance<nb::bool_>(value)) {
        return false;
    }
    return nb::isinstance<nb::int_>(value) || is_number_instance(value, "Integral");
}

// numbers.Real and not bool.
bool is_real(nb::handle value) {
    if (nb::isinstance<nb::bool_>(value)) {
        return false;
    }
    return nb::isinstance<nb::float_>(value) || nb::isinstance<nb::int_>(value) || is_number_instance(value, "Real");
}

int64_t int_argument(nb::handle value, const char* name) {
    if (!is_int(value)) {
        throw std::invalid_argument(fmt::format("aten_group_norm: {} must be an int, got {}", name, repr_of(value)));
    }
    // An int beyond int64 matches no shape, group count or sign check the Python makes: it refuses it with a
    // ValueError.
    int64_t result = 0;
    if (!nb::try_cast<int64_t>(value, result)) {
        throw std::invalid_argument(fmt::format("aten_group_norm: {}={} is out of range", name, repr_of(value)));
    }
    return result;
}

// weight / bias: None, or a ttnn.Tensor (whether it is allocated on x's device is the C++ entry's check).
std::optional<Tensor> optional_tensor_argument(nb::handle value, const char* name) {
    if (value.is_none()) {
        return std::nullopt;
    }
    if (!nb::isinstance<Tensor>(value)) {
        throw std::invalid_argument(
            fmt::format("aten_group_norm: {} must be None or an allocated tensor on x's device", name));
    }
    return nb::cast<Tensor&>(value);
}

// The type checks of _check_contract (aten_group_norm.py), in its order and with its ValueError: the options,
// N / C / HxW / group, eps, then x, weight and bias. The value checks between and after them are the C++ entry's
// (check_contract), so a call with several errors may name another one first; each is a ValueError.
CallArguments read_call_arguments(
    nb::handle x,
    nb::handle weight,
    nb::handle bias,
    nb::handle num_samples,
    nb::handle channels,
    nb::handle hxw,
    nb::handle group,
    nb::handle eps,
    nb::handle return_stats,
    nb::handle memory_format) {
    CallArguments call;
    if (nb::isinstance<nb::str>(memory_format)) {
        call.memory_format = nb::cast<std::string>(memory_format);
    }
    if (std::find(kMemoryFormats.begin(), kMemoryFormats.end(), call.memory_format) == kMemoryFormats.end()) {
        throw std::invalid_argument(fmt::format(
            "aten_group_norm: memory_format must be one of ('{}', '{}'), got {}",
            kMemoryFormats[0],
            kMemoryFormats[1],
            repr_of(memory_format)));
    }
    if (!nb::isinstance<nb::bool_>(return_stats)) {
        throw std::invalid_argument(
            fmt::format("aten_group_norm: return_stats must be a bool, got {}", repr_of(return_stats)));
    }
    call.return_stats = nb::cast<bool>(return_stats);
    call.num_samples = int_argument(num_samples, "N");
    call.channels = int_argument(channels, "C");
    call.hxw = int_argument(hxw, "HxW");
    call.group = int_argument(group, "group");
    if (!is_real(eps)) {
        throw std::invalid_argument(fmt::format("aten_group_norm: eps must be a real number, got {}", repr_of(eps)));
    }
    call.eps = nb::cast<double>(eps);
    if (!nb::isinstance<Tensor>(x)) {
        throw std::invalid_argument("aten_group_norm: x must be an allocated tensor on a device");
    }
    call.x = &nb::cast<Tensor&>(x);
    call.weight = optional_tensor_argument(weight, "weight");
    call.bias = optional_tensor_argument(bias, "bias");
    return call;
}

// The Python entry: the arguments the Python op checked itself arrive as Python objects, as it took them, so a value
// of the wrong type is its ValueError rather than nanobind's TypeError. __call__ runs with the GIL released; the
// objects are read with it held.
std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>> aten_group_norm_from_python(
    nb::handle x,
    nb::handle weight,
    nb::handle bias,
    nb::handle num_samples,
    nb::handle channels,
    nb::handle hxw,
    nb::handle group,
    nb::handle eps,
    nb::handle return_stats,
    nb::handle memory_format,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    CallArguments call;
    {
        const nb::gil_scoped_acquire gil;
        call =
            read_call_arguments(x, weight, bias, num_samples, channels, hxw, group, eps, return_stats, memory_format);
    }
    return ttnn::aten_group_norm(
        *call.x,
        call.weight,
        call.bias,
        call.num_samples,
        call.channels,
        call.hxw,
        call.group,
        call.eps,
        call.return_stats,
        call.memory_format,
        memory_config,
        output_tensors);
}

}  // namespace

void bind_aten_group_norm_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_group_norm">(
        mod,
        R"doc(
        torch's native_group_norm(x, weight, bias, N, C, HxW, group, eps) on device. For each sample n and group g of
        C / group consecutive channels: mean = E[x], rstd = 1 / sqrt(Var[x] + eps) (biased variance),
        out = (x - mean) * rstd * weight[c] + bias[c], computed in float32 and rounded once. One program per call.

        Args:
            x (ttnn.Tensor): bfloat16 or float32, TILE, interleaved DRAM or L1. memory_format="contiguous": the
                logical torch shape (N, C, *) of rank >= 2 with prod(*) = HxW; "channels_last": (N, 1, HxW, C).
            weight (ttnn.Tensor or None): a (C,) TILE tensor of x's dtype.
            bias (ttnn.Tensor or None): a (C,) TILE tensor of x's dtype.
            N (int): samples. C (int): channels. HxW (int): spatial elements per channel.
            group (int): number of groups, dividing C.
            eps (float): added to the variance (any real number).

        Keyword Args:
            return_stats (bool): True (default): native_group_norm, mean and rstd written; False: group_norm.
            memory_format (str): "contiguous" (default) or "channels_last".
            memory_config (ttnn.MemoryConfig, optional): where the outputs go (DRAM interleaved by default).
            output_tensors (list of ttnn.Tensor or None, optional): preallocated (out, mean, rstd), each matching
                the spec the op would allocate.

        Returns:
            (out, mean, rstd): out of x's shape and dtype; mean, rstd (N, group) TILE of x's dtype, or None when
            return_stats is False.

        Raises:
            ValueError: a malformed call (argument types, shapes, sharded tensors, devices, an L1 plan that fits
                nowhere).
            ttnn.operations._op_contract.UnsupportedAxisValue: a cell outside SUPPORTED (x dtype or layout, mixed
                weight / bias dtype).
        )doc",
        &aten_group_norm_from_python,
        nb::arg("x").none(),
        nb::arg("weight").none(),
        nb::arg("bias").none(),
        nb::arg("N").none(),
        nb::arg("C").none(),
        nb::arg("HxW").none(),
        nb::arg("group").none(),
        nb::arg("eps").none(),
        nb::kw_only(),
        nb::arg("return_stats").none() = true,
        nb::arg("memory_format").none() = "contiguous",
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_group_norm
