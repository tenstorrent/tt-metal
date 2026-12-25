// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fast_reduce_nc_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <ttnn-nanobind/small_vector_caster.hpp>
#include "ttnn-nanobind/bind_function.hpp"

#include "ttnn/operations/experimental/reduction/fast_reduce_nc/fast_reduce_nc.hpp"

namespace ttnn::operations::experimental::reduction::detail {

namespace {

ttnn::Tensor fast_reduce_nc_wrapper(
    const ttnn::Tensor& input,
    const ttsl::SmallVector<int32_t>& dims,
    const std::optional<const ttnn::Tensor>& output,
    const ttnn::MemoryConfig& memory_config,
    std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    bool fast_and_approximate_mode) {
    return ttnn::experimental::reduction::fast_reduce_nc(
        input,
        ttsl::Span<const int32_t>(dims.data(), dims.size()),
        output,
        memory_config,
        compute_kernel_config,
        sub_core_grids,
        /*output_dtype=*/std::nullopt,
        /*fp32_intermediate_stages=*/false,
        fast_and_approximate_mode);
}

}  // namespace

void bind_fast_reduce_nc(nb::module_& mod) {
    ttnn::bind_function<"fast_reduce_nc_split", "ttnn.experimental.">(
        mod,
        "Reduce rank-4 interleaved TILE input along dim 0 or 1, writing two tile-aligned channel outputs in one "
        "dispatch. sub_core_grids: the cores the program may run on, e.g. one sub-device's (default: every worker "
        "core). Without compute_kernel_config, every input dtype accumulates in fp32 (fp32_dest_acc_en).",
        &ttnn::experimental::reduction::fast_reduce_nc_split,
        nb::arg("input").noconvert(),
        nb::kw_only(),
        nb::arg("dim").noconvert(),
        nb::arg("split_output_width").noconvert(),
        nb::arg("memory_config").noconvert() = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
        nb::arg("compute_kernel_config").noconvert() = nb::none(),
        nb::arg("sub_core_grids").noconvert() = nb::none());
    ttnn::bind_function<"fast_reduce_nc", "ttnn.experimental.">(
        mod,
        R"doc(
              Performs optimized reduction operation on dim 0, 1, or [0,1]. Returns an output tensor.
              Without compute_kernel_config, every input dtype accumulates in fp32 (fp32_dest_acc_en).
              FLOAT32 input sums at full precision when fp32_dest_acc_en is set; fast_and_approximate_mode=True
              uses the faster FPU path, which truncates FLOAT32 to tf32.
        )doc",
        fast_reduce_nc_wrapper,
        nb::arg("input").noconvert(),
        nb::kw_only(),
        nb::arg("dims").noconvert() = ttsl::SmallVector<int32_t>(),
        nb::arg("output").noconvert() = nb::none(),
        nb::arg("memory_config").noconvert() = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
        nb::arg("compute_kernel_config").noconvert() = nb::none(),
        nb::arg("sub_core_grids").noconvert() = nb::none(),
        nb::arg("fast_and_approximate_mode") = false);
}

}  // namespace ttnn::operations::experimental::reduction::detail
