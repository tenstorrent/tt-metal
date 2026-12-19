// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "uniform_nanobind.hpp"

#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "uniform.hpp"

namespace ttnn::operations::uniform {
void bind_uniform_operation(nb::module_& mod) {
    std::string doc =
        R"doc(
        Update in-place the input tensor with values drawn from the continuous uniform distribution 1 / (`to` - `from`).

        Args:
            input (ttnn.Tensor): The tensor that provides the shape for the generated uniform tensor.
            from (float32): The lower bound of the uniform distribution. Defaults to 0.
            to (float32): The upper bound of the uniform distribution. Defaults to 1.
            seed (int, optional): Each value is a function of the seed and the element's position, so a seed reproduces
                the same tensor whatever the core grid. 0 draws a fresh random seed. Defaults to 0.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Configuration for the compute kernel. Defaults to `None`.
            seed (int, optional): Seed for the random number generator; `0` draws a random seed instead. Defaults to `0`.

        Returns:
            ttnn.Tensor: The `input` tensor with updated values drawn from the specified uniform distribution.

        Note:
            This operation supports tensors according to the following data types and layouts:

            .. list-table:: input tensor
                :header-rows: 1

                * - dtype
                    - layout
                * - BFLOAT16, FLOAT32
                    - TILE

            Memory Support:
                - Interleaved: DRAM and L1
                - Height, Width, Block, and ND Sharded: DRAM and L1

            Limitations:
                -  The input tensor must be on the device.
                -  The `from` parameter must be less than the `to` parameter.
        )doc";

    ttnn::bind_function<"uniform">(
        mod,
        doc.c_str(),
        &ttnn::uniform,
        nb::arg("input"),
        nb::arg("from") = 0,
        nb::arg("to") = 1,
        nb::arg("seed") = 0,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}
}  // namespace ttnn::operations::uniform
