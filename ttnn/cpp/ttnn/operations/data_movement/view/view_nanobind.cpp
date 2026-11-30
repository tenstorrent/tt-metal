// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "view_nanobind.hpp"

#include <cstdint>

#include <nanobind/nanobind.h>

#include "ttnn-nanobind/small_vector_caster.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape_common.hpp"
#include "ttnn/operations/data_movement/view/view.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::data_movement {

namespace {

// A TILE input padded past the next tile multiple has padding rows between its slices, which no view that changes
// the second-to-last dim can skip, so such a view would read padding as values. The docstring leaves it out; reject
// it at the Python entry, without changing ttnn::view for the ops that call it internally.
void check_tile_padding(const ttnn::Tensor& tensor, const ttnn::Shape& shape) {
    const auto& logical = tensor.logical_shape();
    if (tensor.layout() != ttnn::TILE_LAYOUT || logical.rank() < 2 || shape.rank() < 2 || shape[-2] == logical[-2]) {
        return;
    }
    const auto& padded = tensor.padded_shape();
    const auto tile = tensor.tensor_spec().tile();
    const auto round_up = [](uint32_t value, uint32_t multiple) {
        return (value + multiple - 1) / multiple * multiple;
    };
    TT_FATAL(
        padded[-2] == round_up(logical[-2], tile.get_height()) && padded[-1] == round_up(logical[-1], tile.get_width()),
        "view can't change the second-to-last dimension of a TILE tensor padded past the next tile multiple, but "
        "shape {} padded to {} would become {}",
        logical,
        padded,
        shape);
}

ttnn::Tensor view_shape_wrapper(const ttnn::Tensor& input_tensor, const ttnn::Shape& shape) {
    check_tile_padding(input_tensor, shape);
    return ttnn::view(input_tensor, shape);
}

ttnn::Tensor view_shape_vector_wrapper(const ttnn::Tensor& input_tensor, const ttsl::SmallVector<int32_t>& shape) {
    const auto inferred = operations::data_movement::detail::infer_dims_for_reshape(input_tensor, shape);
    check_tile_padding(input_tensor, inferred);
    return ttnn::view(input_tensor, inferred);
}

}  // namespace

void bind_view(nb::module_& mod) {
    const auto* doc =
        R"doc(
        Returns a tensor with a new shape that shares the input tensor's device buffer, without copying or moving data.

        Args:
            input_tensor (ttnn.Tensor): the input tensor, on device, in ROW_MAJOR layout or in TILE layout with 32x32 tiles.
            shape (ttnn.Shape or List[int]): the new shape. It must have the input's number of elements and the input's last dimension. For a TILE input, its second-to-last dimension must be the input's, or a multiple of 32 in both the input and `shape`; it must be the input's when the input is padded past the next multiple of 32 in either of its last two dimensions, as ``ttnn.tilize_with_val_padding`` can give. As a list or tuple, one dimension may be `-1`; its size is inferred from the other dimensions.

        Returns:
            ttnn.Tensor: the output tensor, with the new shape, the input's dtype and layout, and the input's memory layout, buffer type and shard spec. It holds the input's values in the same row-major order, in the input's device buffer.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, FLOAT32, INT32, UINT32, UINT16, UINT8
                 - TILE, ROW_MAJOR
               * - BFLOAT8_B, BFLOAT4_B
                 - TILE

            On Blackhole, the input can also be an ``FP8_E4M3`` tensor in ROW_MAJOR layout.

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1; a sharded input needs a `shape` of rank 2 or more
        )doc";

    ttnn::bind_function<"view">(
        mod,
        doc,
        // Bind first overload: view(Tensor, ttsl::SmallVector<int32_t>)
        ttnn::overload_t(&view_shape_vector_wrapper, nb::arg("input_tensor"), nb::arg("shape")),
        // Bind second overload: view(Tensor, ttsl::SmallVector<int32_t>)
        ttnn::overload_t(&view_shape_wrapper, nb::arg("input_tensor"), nb::arg("shape")));
}
}  // namespace ttnn::operations::data_movement
