// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "gather_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "gather.hpp"
#include "gather_force.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_gather_operation(nb::module_& mod) {
    const auto* doc = R"doc(
        The `gather` operation extracts values from the input tensor based on indices provided in the index tensor along a specified dimension.

        The input tensor and the index tensor must have the same number of dimensions.
        For all dimensions except the specified one (`dim`), the size of the index tensor must not exceed the size of the input tensor.
        The output tensor will have the same shape as the index tensor. Note that the input and index tensors do not broadcast against each other.

        Index values must lie in the range [0, input.shape[dim]). The value produced at any output position whose index falls outside that range is unspecified.

        Args:
            input (ttnn.Tensor): The source tensor from which values are gathered.
            dim (int): The dimension along which values are gathered.
            index (ttnn.Tensor): A tensor containing the indices of elements to gather, with the same number of dimensions as the input tensor.

        Keyword Args:
            sparse_grad (bool, optional): Deprecated, do not pass. Only `False` is accepted. Defaults to `False`.
            memory_config (ttnn.MemoryConfig, optional): Specifies the memory configuration for the output tensor. Defaults to `None`.
            out (ttnn.Tensor, optional): A preallocated tensor to store the gathered values. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): Custom core range set for operation execution. Allows specification of which cores should be used for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the gathered values, with the same shape as `index`.

        Note:

            Supported dtypes and layouts for input tensor values:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - BFLOAT16, FLOAT32
                  - TILE, ROW_MAJOR
                * - UINT16, UINT32, INT32
                  - TILE

            Supported dtypes and layouts for index tensor values:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - UINT16, UINT32
                  - TILE, ROW_MAJOR

            The input and index tensors must use the same layout.

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1; TILE input and index tensors can also be HEIGHT_SHARDED in DRAM
    )doc";

    // Bound to the deprecated overload so callers passing sparse_grad=False (e.g. tt-mlir's EmitPy output) keep
    // working. Remove sparse_grad here together with that overload, see
    // https://github.com/tenstorrent/tt-metal/issues/64304.
    using GatherWithSparseGradFn = Tensor (*)(
        const Tensor&,
        int8_t,
        const Tensor&,
        bool,
        const std::optional<tt::tt_metal::MemoryConfig>&,
        std::optional<Tensor>,
        const std::optional<CoreRangeSet>&);
    ttnn::bind_function<"gather">(
        mod,
        doc,
        static_cast<GatherWithSparseGradFn>(&ttnn::gather),
        nb::arg("input").noconvert(),
        nb::arg("dim"),
        nb::arg("index"),
        nb::kw_only(),
        nb::arg("sparse_grad") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("out") = nb::none(),
        nb::arg("sub_core_grids") = nb::none());

    // Bound with a plain def rather than ttnn::bind_function: the latter tags the callable for
    // auto_register_ttnn_cpp_operations, which would republish these as ttnn.* operations. They are
    // meant to stay reachable only via this private module. See gather_force.hpp.
    mod.def(
        "gather_force_native",
        &gather_force_native,
        nb::arg("input").noconvert(),
        nb::arg("dim"),
        nb::arg("index"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("out") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::call_guard<nb::gil_scoped_release>(),
        R"doc(
            Verification only: runs the native gather implementation unconditionally. Not part of the
            ttnn API; use ttnn.gather, which selects an implementation on its own.
        )doc");

    mod.def(
        "gather_force_codegen",
        &gather_force_codegen,
        nb::arg("input").noconvert(),
        nb::arg("dim"),
        nb::arg("index"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("out") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::call_guard<nb::gil_scoped_release>(),
        R"doc(
            Verification only: runs the codegen gather implementation unconditionally, raising for a
            case outside its support scope rather than falling back to native. Not part of the ttnn
            API; use ttnn.gather, which selects an implementation on its own.
        )doc");
}

}  // namespace ttnn::operations::data_movement::detail
