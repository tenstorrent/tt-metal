// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "padded_slice_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "padded_slice.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::padded_slice {

namespace {

ttnn::Tensor padded_slice_wrapper(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<int>& begins,
    const ttsl::SmallVector<int>& ends,
    const std::optional<ttsl::SmallVector<int>>& step,
    const MemoryConfig& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    const std::optional<float>& pad_value,
    bool runtime_shape) {
    return ttnn::experimental::padded_slice(
        input_tensor,
        begins,
        ends,
        step.value_or(ttsl::SmallVector<int>(ends.size(), 1)),
        memory_config,
        output_tensor,
        pad_value,
        runtime_shape);
}

}  // namespace

void bind_padded_slice(nb::module_& mod) {
    const auto* doc =
        R"doc(
            Returns a padded_sliced tensor. If the input tensor is on host, the padded_slice will be performed on host, and if its on device it will be performed on device.

            Args:
                input_tensor: Input Tensor.
                padded_slice_start: Start indices of input tensor. Values along each dim must be < input_tensor_shape[i].
                padded_slice_end: End indices of input tensor. Values along each dim must be < input_tensor_shape[i].
                padded_slice_step: (Optional[List[int[tensor rank]]) Step size for each dim. Default is None, which works out be 1 for each dimension.
                memory_config: Memory Config of the output tensor. This must be either height or block sharded.
                runtime_shape: (bool) For a row-major interleaved input, use one program for
                    every start and input size with the same slice extent, and read zeros
                    where the H and W ends lie past the input, so it takes no pad_value
                    other than 0. Costs host time per call. Default is False.

            Returns:
                ttnn.Tensor: the output tensor.

            Example:
                >>> tensor = ttnn.padded_slice(ttnn.from_torch(torch.zeros((1, 1, 64, 32), dtype=torch.bfloat16), device=device), [0, 0, 0, 0], [1, 1, 64, 16], [1, 1, 2, 1])
                >>> print(tensor.shape)
                [1, 1, 32, 16]
                >>> input = ttnn.from_torch(torch.zeros((1, 1, 64, 32), dtype=torch.bfloat16), device=device)
                >>> output = ttnn.padded_slice(input, [0, 0, 0, 0], [1, 1, 32, 32])
                >>> print(output.shape)
                [1, 1, 32, 32]
                )doc";

    // TODO: implementing the array version and overloading the nanobind with all the possible array sizes is better
    // than a vector with a fixed size default value
    ttnn::bind_function<"padded_slice", "ttnn.experimental.">(
        mod,
        doc,
        padded_slice_wrapper,
        nb::arg("input_tensor"),
        nb::arg("padded_slice_start"),
        nb::arg("padded_slice_end"),
        nb::arg("padded_slice_step") = nb::none(),  // should consider a better default value
        nb::kw_only(),
        nb::arg("memory_config"),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("pad_value") = nb::none(),
        nb::arg("runtime_shape") = false);
}
}  // namespace ttnn::operations::experimental::padded_slice
