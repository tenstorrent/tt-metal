// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "std_var_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn/operations/experimental/quasar/reduction/generic/generic_reductions.hpp"

namespace ttnn::operations::experimental::quasar::detail {

void bind_std_var(nb::module_& mod) {
    const auto* std_doc = R"doc(
        Standard deviation of :attr:`input_tensor` along :attr:`dim` (Quasar copy of ttnn.std, single-pass
        Welford). Same arguments as ttnn.std; the input must be on the device.
        )doc";
    ttnn::bind_function<"std", "ttnn.experimental.quasar.">(
        mod,
        std_doc,
        &ttnn::operations::experimental::quasar::std,
        nb::arg("input_tensor"),
        nb::arg("dim") = nb::none(),
        nb::arg("keepdim") = false,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("scalar") = 1.0f,
        nb::arg("correction") = true,
        nb::arg("sub_core_grids") = nb::none());

    const auto* var_doc = R"doc(
        Variance of :attr:`input_tensor` along :attr:`dim` (Quasar copy of ttnn.var, single-pass Welford).
        Same arguments as ttnn.var; the input must be on the device.
        )doc";
    ttnn::bind_function<"var", "ttnn.experimental.quasar.">(
        mod,
        var_doc,
        &ttnn::operations::experimental::quasar::var,
        nb::arg("input_tensor"),
        nb::arg("dim") = nb::none(),
        nb::arg("keepdim") = false,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("scalar") = 1.0f,
        nb::arg("correction") = true,
        nb::arg("sub_core_grids") = nb::none());
}

}  // namespace ttnn::operations::experimental::quasar::detail
