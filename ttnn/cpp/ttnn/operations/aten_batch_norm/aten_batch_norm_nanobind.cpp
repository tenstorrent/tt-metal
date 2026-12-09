// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_batch_norm_nanobind.hpp"

#include <exception>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <vector>

#include "device/aten_batch_norm_device_operation_types.hpp"
#include "aten_batch_norm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::aten_batch_norm {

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
            output_tensors (list of ttnn.Tensor or None, optional): preallocated (out, save_mean, save_invstd).

        Returns:
            (out, save_mean, save_invstd): out in x's shape and dtype, the saves float32 (C,).

        Raises:
            ValueError: malformed calls (dtypes, shapes, sharding, missing running stats).
            UnsupportedAxisValue: x not in TILE layout.
        )doc",
        &ttnn::aten_batch_norm,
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
        nb::arg("output_tensors") = std::vector<std::optional<Tensor>>{std::nullopt, std::nullopt, std::nullopt});
}

}  // namespace ttnn::operations::aten_batch_norm
