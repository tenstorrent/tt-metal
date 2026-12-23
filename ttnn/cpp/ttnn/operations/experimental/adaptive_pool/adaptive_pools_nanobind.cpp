// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "adaptive_pools_nanobind.hpp"

#include <array>
#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/adaptive_pool/adaptive_pools.hpp"

namespace ttnn::operations::experimental::adaptive_pool {

void bind_adaptive_avg_pool2d_operation(nb::module_& mod) {
    ttnn::bind_function<"adaptive_avg_pool2d">(
        mod,
        R"doc(
        Applies 2D adaptive average pooling over an input in [N, H, W, C] order: each output element is the average of its
        window, for each channel, where the windows are chosen to give an output of `output_size`.

        Output position i along the height averages input rows floor(i * input_h / output_h) up to, but not including,
        ceil((i + 1) * input_h / output_h), and the width follows the same rule. These windows must be reproducible by one
        kernel size, stride and border padding, with padded positions left out of each average: that holds when an
        output size divides its input size, and for some other sizes, such as 7 to 3, 20 to 3 or 8 to 9.

        The input is on the device, in [N, H, W, C] or [1, 1, N * H * W, C] format. A TILE input is in
        [1, 1, N * H * W, C] format, and a sharded input has ROW_MAJOR shard orientation. The output is BFLOAT16 in
        ROW_MAJOR layout.

        An input in L1 is pooled in L1: the output is in [1, 1, N * output_h * output_w, C] format, sharded in L1. An
        input in DRAM is pooled in slices through DRAM: with more than one slice, the output is in
        [N, output_h, output_w, C] format, interleaved in DRAM; when one slice fits, the input is pooled in L1 as above.
        Pooling needs a device opened with an ``l1_small_size``.

        With an `output_size` of [1, 1] and no `applied_shard_scheme`, the input is averaged in one step instead, as long
        as its padded rows split evenly into the N images and a BFLOAT8_B input has input_h * input_w a multiple of 32:
        the output is in [1, 1, N, C] format, interleaved in the input's buffer type, or in `memory_config`'s buffer
        type.

        Args:
            input_tensor (ttnn.Tensor): the input.
            batch_size (int): the batch size N.
            input_h (int): the input height H.
            input_w (int): the input width W.
            channels (int): the number of channels C.
            output_size (tuple[int, int]): the output height and width, output_h and output_w.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output when the input is pooled in L1. Defaults to `None`, which keeps the output sharded in L1.
            dram_slice_config (ttnn.Op2DSliceConfig, optional): how an input in DRAM is sliced: `slice_type` ``ttnn.Op2DDRAMSliceHeight`` or ``ttnn.Op2DDRAMSliceWidth`` with `num_slices` slices, or `num_slices` 0 for the fewest slices that fit in L1. `slice_type` ``ttnn.Op2DL1Full``, or `num_slices` 1, pools the input in L1. Defaults to `None`, which picks the slices.
            applied_shard_scheme (ttnn.TensorMemoryLayout, optional): how an interleaved input is sharded in L1: HEIGHT_SHARDED, WIDTH_SHARDED or BLOCK_SHARDED. Must be `None` for a sharded input. Defaults to `None`, which picks one.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): the compute kernel configuration. Defaults to `None`, which picks one from the device and the pooling.
            deallocate_input (bool, optional): whether to free a sharded input once it is read, when the input is pooled in L1. Defaults to `False`.
            reallocate_output (bool, optional): whether to move the intermediate tensor the pooling reads, to reduce L1 fragmentation. Defaults to `True`.
            queue_id (int, optional): the command queue to run the operation on, selected by the Python wrapper. Defaults to the current command queue.

        Returns:
            ttnn.Tensor: the output.

        Note:
            Supported input dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - ROW_MAJOR, TILE
               * - BFLOAT8_B
                 - TILE

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED in L1
            - Output: L1 sharded when the input is pooled in L1, or `memory_config`; DRAM interleaved when it is pooled in more than one slice; interleaved when an `output_size` of [1, 1] is averaged in one step
        )doc",
        &ttnn::adaptive_avg_pool2d,
        nb::arg("input_tensor"),
        nb::arg("batch_size"),
        nb::arg("input_h"),
        nb::arg("input_w"),
        nb::arg("channels"),
        nb::arg("output_size"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("applied_shard_scheme") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("deallocate_input") = false,
        nb::arg("reallocate_output") = true);
}

void bind_adaptive_max_pool2d_operation(nb::module_& mod) {
    ttnn::bind_function<"adaptive_max_pool2d">(
        mod,
        R"doc(
        Applies experimental adaptive max pooling to the input tensor. Unlike regular pooling, adaptive pooling
        automatically calculates the kernel size and stride to produce the desired output size.
        The input tensor is expected to be in [NHW, C] format and should be on the device.

        Args:
            input_tensor (ttnn.Tensor): the tensor to be pooled.
            batch_size (int): the number of batches (N in a [N, C, H, W] shaped tensor).
            input_h (int): the height of the input tensor (H in a [N, C, H, W] shaped tensor).
            input_w (int): the width of the input tensor (W in a [N, C, H, W] shaped tensor).
            channels (int): the number of channels (C in a [N, C, H, W] shaped tensor).
            output_size (List of [int]): the target (h, w) size of the output tensor.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration for the output tensor. Defaults to `None`.
            applied_shard_scheme (ttnn.TensorMemoryLayout, optional): the sharding scheme to apply to a non-pre-sharded input tensor. Defaults to `None`.
            deallocate_input (bool, optional): whether to deallocate the input tensor. Defaults to `False`.
            reallocate_output (bool, optional): whether to reallocate the output tensor. Defaults to `True`.
            queue_id (int, optional): the command queue to run the operation on, selected by the Python wrapper. Defaults to the current command queue.

        Returns:
            ttnn.Tensor: the experimental adaptive max pooled output tensor.

        Example:
            >>> import ttnn
            >>> import torch
            >>> device = ttnn.open_device(device_id=0, l1_small_size=8192)
            >>> nchw_shape = (1, 256, 64, 64)
            >>> in_N, in_C, in_H, in_W = nchw_shape
            >>> input_shape = (1, 1, in_N * in_H * in_W, in_C)
            >>> input = torch.randn(nchw_shape, dtype=torch.bfloat16)
            >>> input_perm = torch.permute(input, (0, 2, 3, 1)) # this op expects a [N, H, W, C] format
            >>> input_reshape = input_perm.reshape(input_shape) # this op expects [1, 1, NHW, C]
            >>> tt_input = ttnn.from_torch(input_reshape, device=device)
            >>> tt_output = ttnn.adaptive_max_pool2d(
                            input_tensor=tt_input,
                            batch_size=in_N,
                            input_h=in_H,
                            input_w=in_W,
                            channels=in_C,
                            output_size=[7, 7],  # Classifier head size
                            memory_config=None,
                            applied_shard_scheme=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                        )
        )doc",
        &ttnn::adaptive_max_pool2d,
        nb::arg("input_tensor"),
        nb::arg("batch_size"),
        nb::arg("input_h"),
        nb::arg("input_w"),
        nb::arg("channels"),
        nb::arg("output_size"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("applied_shard_scheme") = nb::none(),
        nb::arg("deallocate_input") = false,
        nb::arg("reallocate_output") = true);
}

}  // namespace ttnn::operations::experimental::adaptive_pool
