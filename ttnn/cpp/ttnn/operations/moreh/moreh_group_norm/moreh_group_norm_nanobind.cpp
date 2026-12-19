// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_group_norm_nanobind.hpp"

#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "moreh_group_norm.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::moreh::moreh_group_norm {
namespace {
// Warning stack level of the first frame outside the ttnn package. A fixed level would point at
// ttnn's dispatch wrappers, whose depth depends on the runtime mode, instead of the user's call.
int stacklevel_outside_ttnn() {
    const nb::module_ os_path = nb::module_::import_("os.path");
    const std::string ttnn_dir =
        nb::cast<std::string>(os_path.attr("dirname")(nb::module_::import_("ttnn").attr("__file__"))) + "/";
    int stacklevel = 1;
    for (nb::object frame = nb::module_::import_("sys").attr("_getframe")(0); !frame.is_none();
         frame = frame.attr("f_back")) {
        const auto filename = nb::cast<std::string>(frame.attr("f_code").attr("co_filename"));
        if (!filename.starts_with(ttnn_dir)) {
            break;
        }
        ++stacklevel;
    }
    return stacklevel;
}

std::vector<std::optional<Tensor>> moreh_group_norm_with_warning(
    const Tensor& input,
    uint32_t num_groups,
    float eps,
    const std::optional<const Tensor>& gamma,
    const std::optional<const Tensor>& beta,
    const std::vector<bool>& are_required_outputs,
    const std::optional<const Tensor>& output,
    const std::optional<const Tensor>& mean,
    const std::optional<const Tensor>& rstd,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<MemoryConfig>& mean_memory_config,
    const std::optional<MemoryConfig>& rstd_memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    {
        nb::gil_scoped_acquire gil;
        if (PyErr_WarnEx(
                PyExc_FutureWarning,
                "ttnn.moreh_group_norm is deprecated and will be removed after 2026-12-30. Use ttnn.group_norm "
                "instead.",
                stacklevel_outside_ttnn()) < 0) {
            throw nb::python_error();
        }
    }
    return ttnn::moreh_group_norm(
        input,
        num_groups,
        eps,
        gamma,
        beta,
        are_required_outputs,
        output,
        mean,
        rstd,
        memory_config,
        mean_memory_config,
        rstd_memory_config,
        compute_kernel_config);
}
}  // namespace

void bind_moreh_group_norm_operation(nb::module_& mod) {
    ttnn::bind_function<"moreh_group_norm">(
        mod,
        "Deprecated in favor of ttnn.group_norm. Will be removed after 2026-12-30. ttnn.group_norm takes "
        "channels-last [N, 1, H*W, C] input and does not return mean or rstd.",
        &moreh_group_norm_with_warning,
        nb::arg("input"),
        nb::arg("num_groups"),
        nb::arg("eps") = 1e-5f,
        nb::arg("gamma") = nb::none(),
        nb::arg("beta") = nb::none(),
        nb::kw_only(),
        nb::arg("are_required_outputs") = std::vector<bool>{true, false, false},
        nb::arg("output") = nb::none(),
        nb::arg("mean") = nb::none(),
        nb::arg("rstd") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("mean_memory_config") = nb::none(),
        nb::arg("rstd_memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}
}  // namespace ttnn::operations::moreh::moreh_group_norm
