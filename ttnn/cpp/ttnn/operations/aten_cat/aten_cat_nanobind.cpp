// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_nanobind.hpp"

#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "device/aten_cat_device_operation.hpp"
#include "device/aten_cat_device_operation_types.hpp"
#include "aten_cat.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_cat {

namespace {

// type(obj).__name__ (the GIL held).
std::string short_type_name(nb::handle obj) { return nb::str(nb::getattr(obj.type(), "__name__")).c_str(); }

// The Python entry: the type checks of aten_cat.py _check_contract, which typed parameters' casters would turn into
// TypeError (or let through: any sequence would bind to the tensor list, True to the int dim), then the C++ op. A
// refusal is the source's ValueError, in the source's order (1. a list or tuple of ttnn.Tensor, 2. and 3., then 4. an
// int dim; its range and every later check are ttnn::aten_cat's). One function, so a valid call converts its arguments
// once and throws nothing.
Tensor aten_cat_from_python(
    nb::handle tensors,
    nb::handle dim,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    std::vector<Tensor> inputs;
    int64_t cat_dim = 0;
    {
        const nb::gil_scoped_acquire acquire;  // bind_function releases the GIL around the call
        if (!PyList_Check(tensors.ptr()) && !PyTuple_Check(tensors.ptr())) {
            const std::string message = fmt::format(
                "aten_cat: tensors must be a list or tuple of ttnn.Tensor, got {}", short_type_name(tensors));
            throw std::invalid_argument(message);
        }
        inputs.reserve(nb::len(tensors));
        for (const nb::handle t : tensors) {
            if (!nb::isinstance<Tensor>(t)) {
                const std::string message =
                    fmt::format("aten_cat: tensors[{}] is a {}, not a ttnn.Tensor", inputs.size(), short_type_name(t));
                throw std::invalid_argument(message);
            }
            inputs.push_back(nb::cast<Tensor>(t));
        }
        bool dim_fits = PyLong_Check(dim.ptr()) && !PyBool_Check(dim.ptr());
        if (dim_fits) {  // an int beyond int64 is outside every rank's range
            int overflow = 0;
            const auto value = PyLong_AsLongLongAndOverflow(dim.ptr(), &overflow);
            cat_dim = static_cast<int64_t>(value);
            dim_fits = overflow == 0;
        }
        if (!dim_fits) {
            const auto rank = static_cast<int64_t>(check_inputs_fit(inputs));
            const std::string message =
                fmt::format("aten_cat: dim={} outside [{}, {}) for rank {}", nb::repr(dim).c_str(), -rank, rank, rank);
            throw std::invalid_argument(message);
        }
    }
    return ttnn::aten_cat(inputs, cat_dim, memory_config, output_tensor);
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

void bind_aten_cat_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_cat">(
        mod,
        R"doc(
        ``torch.cat(tensors, dim)`` on device: one program, a new output buffer, zeros in its tile padding.

        Inputs with no elements are dropped (as torch does); the rest are TILE, interleaved device tensors of one
        dtype (bfloat16, float32 or int32) and one buffer type, equal in size outside ``dim``.

        Args:
            tensors (List[ttnn.Tensor]): the tensors to concatenate, in order (at most 64 with elements).
            dim (int): the dimension to concatenate along, in [-rank, rank).

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): interleaved output placement. Defaults to DRAM interleaved.
            output_tensor (ttnn.Tensor, optional): preallocated output; must match the spec the op would allocate.

        Returns:
            ttnn.Tensor: the concatenation.

        Raises:
            ValueError: the inputs do not fit together (dtype, rank, sizes outside dim, dim range, sharding).
            UnsupportedAxisValue: an input outside the support contract (dtype, layout, more than 64 inputs,
                different buffer types).
        )doc",
        &aten_cat_from_python,
        nb::arg("tensors"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace ttnn::operations::aten_cat
