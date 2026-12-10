// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_batch_norm_nanobind.hpp"

#include <array>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "device/aten_batch_norm_device_operation.hpp"
#include "device/aten_batch_norm_device_operation_types.hpp"
#include "aten_batch_norm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_batch_norm {

namespace {

// type(obj).__name__ (the GIL held).
std::string short_type_name(nb::handle obj) { return nb::str(nb::getattr(obj.type(), "__name__")).c_str(); }

// The call's tensors and training flag, converted from Python. bad_param: the first parameter that is neither None
// nor a ttnn.Tensor (the later ones are left unconverted), with its Python type's name.
struct PythonArgs {
    Tensor x;
    std::array<std::optional<Tensor>, 4> params;
    std::optional<size_t> bad_param;
    std::string bad_type;
    bool training = false;
};

// The Python entry: aten_batch_norm.py _check_contract refuses an x or a parameter (weight, bias, running_mean,
// running_var) that is no ttnn.Tensor with a ValueError, which typed parameters' casters would turn into TypeError.
// The refusal keeps the source's order: an x that is no tensor first; a parameter that is none after x's checks and
// those of the given parameters before it (refuse_param_type). Every other check is ttnn::aten_batch_norm's.
// training is read by truth value as the Python reads it (bool(training)), where the bool caster takes only
// True / False.
std::tuple<Tensor, Tensor, Tensor> aten_batch_norm_from_python(
    nb::handle x,
    nb::handle weight,
    nb::handle bias,
    nb::handle running_mean,
    nb::handle running_var,
    nb::handle training,
    double momentum,
    double eps,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    const PythonArgs converted_args = [&] {
        const nb::gil_scoped_acquire acquire;  // bind_function releases the GIL around the call
        if (!nb::isinstance<Tensor>(x)) {
            const std::string message =
                fmt::format("aten_batch_norm: x must be a ttnn.Tensor on device, got {}", short_type_name(x));
            throw std::invalid_argument(message);
        }
        const int truth = PyObject_IsTrue(training.ptr());
        if (truth < 0) {
            throw nb::python_error();
        }
        PythonArgs converted{
            .x = nb::cast<Tensor>(x),
            .params = {},
            .bad_param = std::nullopt,
            .bad_type = {},
            .training = truth == 1,
        };
        const std::array<nb::handle, 4> handles{weight, bias, running_mean, running_var};
        for (size_t p = 0; p < handles.size(); ++p) {
            if (handles[p].is_none()) {
                continue;
            }
            if (!nb::isinstance<Tensor>(handles[p])) {
                converted.bad_param = p;
                converted.bad_type = short_type_name(handles[p]);
                break;
            }
            converted.params[p] = nb::cast<Tensor>(handles[p]);
        }
        return converted;
    }();
    if (converted_args.bad_param.has_value()) {
        refuse_param_type(
            converted_args.x,
            memory_config,
            converted_args.params,
            *converted_args.bad_param,
            converted_args.bad_type);
    }
    const std::vector<std::optional<Tensor>> no_outputs;
    return ttnn::aten_batch_norm(
        converted_args.x,
        converted_args.params[0],
        converted_args.params[1],
        converted_args.params[2],
        converted_args.params[3],
        converted_args.training,
        momentum,
        eps,
        memory_config,
        output_tensors.has_value() ? *output_tensors : no_outputs);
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

void bind_aten_batch_norm_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"aten_batch_norm">(
        mod,
        R"doc(
        ATen native_batch_norm on device tensors in one device program per call.

        Args:
            x (ttnn.Tensor): input, TILE layout, bfloat16 or float32, rank >= 2 (channels at dim 1).
            weight (ttnn.Tensor, optional): (C,) scale, TILE.
            bias (ttnn.Tensor, optional): (C,) shift, TILE.
            running_mean (ttnn.Tensor, optional): (C,) running mean; updated in place when training.
            running_var (ttnn.Tensor, optional): (C,) running variance; updated in place when training.
            training (bool): batch statistics (True) or running statistics (False).
            momentum (float): running-stat update factor.
            eps (float): added to the variance.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): placement of the outputs (default DRAM interleaved).
            output_tensors (list of ttnn.Tensor or None, optional): preallocated (out, save_mean, save_invstd), each
                entry may be None; None (default) allocates all three.

        Returns:
            (out, save_mean, save_invstd): out in x's shape and dtype, the saves float32 (C,).

        Raises:
            ValueError: malformed calls (an x or a parameter that is no device ttnn.Tensor, dtypes, shapes, sharding,
                missing running stats).
            UnsupportedAxisValue: x not in TILE layout.
        )doc",
        &aten_batch_norm_from_python,
        nb::arg("x"),
        nb::arg("weight").none(),
        nb::arg("bias").none(),
        nb::arg("running_mean").none(),
        nb::arg("running_var").none(),
        nb::arg("training"),
        nb::arg("momentum"),
        nb::arg("eps"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensors") = nb::none());
}

}  // namespace ttnn::operations::aten_batch_norm
