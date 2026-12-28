// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"

#include "move.hpp"

namespace ttnn::operations::data_movement::detail {

void bind_move(nb::module_& mod) {
    const auto* doc = R"doc(
            Moves `input_tensor` into a newly allocated tensor and deallocates `input_tensor`.

            `input_tensor` is deallocated before the output is allocated, so the output can take its place, or memory
            that tensors deallocated earlier left free. This can compact device memory. `input_tensor` stays
            deallocated if the move raises.
            An interleaved ROW_MAJOR `input_tensor` moved into shards narrower than its rows is resharded, so it is
            deallocated only after the output is written.

            Args:
                input_tensor (ttnn.Tensor): the tensor to move, on device. It is deallocated by the call and must not be used afterwards, unless another tensor, such as a view from ``ttnn.view``, shares its device buffer: an interleaved `input_tensor` is then returned unmoved, and a sharded one raises.

            Keyword Args:
                memory_config (ttnn.MemoryConfig, optional): Memory configuration of the output. Defaults to `None`, which uses the input tensor's memory configuration. It is documented for an interleaved input with an interleaved output, and for a sharded input with `None` or the input's memory configuration.

            Returns:
                ttnn.Tensor: the output tensor, with the shape, dtype, layout and values of the input.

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

                An interleaved output needs one page of free L1 on every core of the compute grid, between the
                allocator's base and the lowest L1 buffer: an L1 input, an L1 output or any other L1 tensor. A page is
                a tile for a TILE tensor and a row for a ROW_MAJOR one, rounded up to the L1 alignment and to the
                input's and output's buffer alignments.

            Memory Support:
                - Interleaved: DRAM and L1; the input and the output can be in different buffer types
                - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1, with the output in the input's memory configuration
        )doc";

    ttnn::bind_function<"move">(
        mod,
        doc,
        &ttnn::move,
        nb::arg("input_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

}  // namespace ttnn::operations::data_movement::detail
