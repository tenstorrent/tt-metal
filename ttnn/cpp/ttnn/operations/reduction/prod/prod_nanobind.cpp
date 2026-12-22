// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "prod_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn/operations/reduction/prod/prod.hpp"

namespace ttnn::operations::reduction::detail {

void bind_reduction_prod_operation(nb::module_& mod) {
    auto doc = fmt::format(
        R"doc(
            Computes the product of all elements on specified :attr:`dim` of the :attr:`input_tensor` tensor.

            If no :attr:`dim` is provided (or :attr:`dim` is set to `None`), it will compute the full product of every element in the :attr:`input_tensor` tensor.

            If :attr:`keepdim` is `True`, the resulting tensor will have the same rank as the :attr:`input_tensor` tensor, but with the specified :attr:`dim` reduced to 1.
            Otherwise, the target :attr:`dim` will be squeezed, resulting in an output tensor with one less dimension than the :attr:`input_tensor` tensor.


            {0} is also overloaded with a niche NC version of this function, with the following definition:

            ``{1}(input_tensor: ttnn.Tensor, output_tensor: ttnn.Tensor, dims: List[int], memory_config: Optional[ttnn.MemoryConfig] = None, compute_kernel_config: Optional[ttnn.ComputeKernelConfig] = None, fast_and_approximate_mode: bool = False) -> ttnn.Tensor``

            This version allows for a list of :attr:`dims` to be specified instead of a :attr:`dim`, requires an :attr:`output_tensor` tensor, and does not support :attr:`keepdim`.
            It is only intended for use with the NC dimensions (0, 1).

            Args:
                input_tensor (ttnn.Tensor): the input tensor.

            Keyword Args:
                dim (int, optional): Dimension to perform prod. Defaults to `None`.
                dims (List[int], optional): Dimensions to perform prod. Defaults to `None`. Mutually exclusive with `dim`.
                keepdim (bool, optional): keep original dimension size. Defaults to `False`.
                memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
                compute_kernel_config (ttnn.ComputeKernelConfig, optional): Compute kernel configuration for the operation. Defaults to `None`, which enables `fp32_dest_acc_en`.
                fast_and_approximate_mode (bool, optional): `False` (default) multiplies on the SFPU, so the running product is rounded only to the DEST width (float32 with `fp32_dest_acc_en=True`, else bfloat16). `True` uses the faster FPU path, which truncates the running product to TF32 after every factor. FLOAT32 input with `False` requires `fp32_dest_acc_en=True`. On Quasar, `fp32_dest_acc_en=False` is supported only for non-FLOAT32 input with `True`. Defaults to `False`.

            Returns:
                List of ttnn.Tensor: the output tensor.

            Note:
                The :attr:`input_tensor` supports the following data type and layout:

                .. list-table:: input_tensor
                    :header-rows: 1

                    * - dtype
                      - layout
                    * - BFLOAT16, FLOAT32
                      - TILE, ROW_MAJOR
                    * - BFLOAT8_B, BFLOAT4_B
                      - TILE

                The :attr:`output_tensor` will be in the following data type and layout:

                .. list-table:: output_tensor
                    :header-rows: 1

                    * - dtype
                      - layout
                    * - BFLOAT16, FLOAT32
                      - TILE
                    * - BFLOAT8_B, BFLOAT4_B
                      - TILE

            Memory Support:
                - Interleaved: DRAM and L1

            Limitations:
                - All input tensors must be on-device.
                - When :attr:`dim` is not specified (i.e. full product), keepdim=True is not supported  (as this operation results in a scalar).
                - BFLOAT8_B and BFLOAT4_B inputs must be TILE layout.
                - Dim-based reductions do not support BFLOAT4_B.
                - Sharding is not supported for this operation
        )doc",
        "prod",
        "ttnn.prod");

    ttnn::bind_function<"prod">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                std::optional<int64_t>,
                bool,
                const std::optional<MemoryConfig>&,
                const std::optional<DeviceComputeKernelConfig>&,
                bool>(&ttnn::prod),
            nb::arg("input_tensor"),
            nb::arg("dim") = nb::none(),
            nb::arg("keepdim") = false,
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("fast_and_approximate_mode") = false),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                ttsl::SmallVector<int64_t>&,
                const std::optional<MemoryConfig>&,
                const std::optional<DeviceComputeKernelConfig>&,
                bool>(&ttnn::prod),
            nb::arg("input_tensor"),
            nb::arg("output_tensor"),
            nb::kw_only(),
            nb::arg("dims"),
            nb::arg("memory_config") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("fast_and_approximate_mode") = false));
}

}  // namespace ttnn::operations::reduction::detail
