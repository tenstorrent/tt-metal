// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_nanobind.hpp"

#include <cstdint>

#include <nanobind/nanobind.h>

#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "slice_write.hpp"

namespace ttnn::operations::experimental::slice_write {
namespace nb = nanobind;

void bind_slice_write(nb::module_& mod) {
    const auto* doc =
        R"doc(
            Writes the input tensor to a slice of the output tensor.

            An in-place tiled interleaved path (mutating ``output_tensor`` directly without layout conversion)
            is used when all of the following hold:
                - Both ``input_tensor`` and ``output_tensor`` are interleaved ``TILE`` tensors with matching
                  ``dtype``, tile dimensions, and tile transpose flags.
                - Tensor rank is in ``[2, 8]`` and all ``step`` values are ``1``.
                - ``start[-2]`` and ``start[-1]`` are multiples of the tile height and tile width, respectively.
                - ``end[-2]`` is a multiple of the tile height or equals ``output_tensor.shape[-2]``, and
                  ``end[-1]`` is a multiple of the tile width or equals ``output_tensor.shape[-1]``.
                - ``input_tensor.padded_shape`` matches the tile-padded slice extent along every dimension.

            Any other interleaved call involving ``TILE`` tensors falls back to converting ``input_tensor`` and
            ``output_tensor`` to ``ROW_MAJOR``, running the row-major interleaved path, and converting
            ``output_tensor`` back to its original layout into a new output buffer.

            Constraints:
                - ``output_tensor`` must be interleaved (sharded output is not supported).
                - ``input_tensor`` can be interleaved, height sharded, width sharded (tiled), or block sharded.
                - Interleaved ``ROW_MAJOR`` supports ranks 1 to 8 and positive steps (mutates ``output_tensor`` in-place).
                - Sharded inputs require rank 4, all-ones ``step``, and ``start[-1] == 0``.

            Args:
                input_tensor: Input Tensor on device.
                output_tensor: Output Tensor on device.
                start: Start indices along each dimension.
                end: Exclusive end indices along each dimension.
                step: (List[int[tensor rank]]) Step size for each dimension (all values must be > 0).

            Returns:
                ttnn.Tensor: the output tensor after writing the input tensor to it.

            Example:
                >>> input_tensor = ttnn.from_torch(torch.rand(1, 4, 64, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                >>> output_tensor = ttnn.from_torch(torch.zeros(1, 8, 128, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                >>> ttnn.experimental.slice_write(input_tensor, output_tensor, [0, 0, 0, 0], [1, 4, 64, 64], [1, 1, 1, 1])
                )doc";

    // TODO: implementing the array version and overloading the nanobind with all the possible array sizes is better
    // than a vector with a fixed size default value
    ttnn::bind_function<"slice_write", "ttnn.experimental.">(
        mod,
        doc,
        &ttnn::experimental::slice_write,
        nb::arg("input_tensor"),
        nb::arg("output_tensor"),
        nb::arg("start"),
        nb::arg("end"),
        nb::arg("step"),
        nb::kw_only(),
        nb::arg("runtime_shapes") = false);
}
}  // namespace ttnn::operations::experimental::slice_write
