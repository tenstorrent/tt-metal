// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "randn_nanobind.hpp"

#include <cstdint>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "randn.hpp"

namespace ttnn::operations::randn {
void bind_randn_operation(nb::module_& mod) {
    std::string doc =
        R"doc(
        Generates a tensor with the given shape, filled with random values from a standard normal distribution.
        Internally, this operation uses the Box-Muller transform to generate normally distributed random values.

        Args:
            shape (list[int]): a list of integers defining the shape of the output tensor.

        Keyword Args:
            device (ttnn.Device | ttnn.MeshDevice, optional): The device on which the tensor will be allocated. Defaults to `None`.
            dtype (ttnn.DataType, optional): The data type of the tensor. Defaults to `ttnn.bfloat16`.
            layout (ttnn.Layout, optional): The layout of the tensor. Defaults to `ttnn.TILE_LAYOUT`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `ttnn.DRAM_MEMORY_CONFIG`.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): Configuration for the compute kernel. Defaults to `None`.
            seed (int, optional): An optional seed to initialize the random number generator for reproducible results. Each value is a function of the seed and the element's position, so a seed reproduces the same tensor whatever the core grid. `None` draws a fresh random seed. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            The output tensor supports the following data types and layouts:

            .. list-table:: Output Tensor
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - ROW_MAJOR, TILE
                * - BFLOAT16
                  - ROW_MAJOR, TILE

        .. note::
            Memory layout support: interleaved DRAM and L1.
        )doc";

    ttnn::bind_function<"randn">(
        mod,
        doc.c_str(),
        &ttnn::randn,
        nb::arg("shape"),
        nb::arg("device"),
        nb::kw_only(),
        nb::arg("dtype") = nb::cast(DataType::BFLOAT16),
        nb::arg("layout") = nb::cast(Layout::TILE),
        nb::arg("memory_config") = nb::cast(ttnn::DRAM_MEMORY_CONFIG),
        nb::arg("compute_kernel_config") = nb::cast(std::nullopt),
        nb::arg("seed") = nb::cast(std::nullopt));
}
}  // namespace ttnn::operations::randn
