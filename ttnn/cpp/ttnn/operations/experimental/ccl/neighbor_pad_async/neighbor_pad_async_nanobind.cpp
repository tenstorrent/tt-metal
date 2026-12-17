// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_async_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/ccl/neighbor_pad_async/neighbor_pad_async.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"

namespace ttnn::operations::experimental::ccl {

void bind_neighbor_pad_async(nb::module_& mod) {
    ttnn::bind_function<"neighbor_pad_async", "ttnn.experimental.">(
        mod,
        R"doc(

        Performs a halo-padding operation on multi-device input tensor, where the padding values come from the neighbor device's tensor when available, or as specified by padding mode when no neighbor device is present. Supports 1D padding (single dim) or fused 2D padding (two dims in one dispatch).

        Args:
            input_tensor (ttnn.Tensor): multi-device tensor.
            dim (List[int]): Dimensions to pad on. Length 1 for 1D, length 2 for fused 2D (e.g., [2] or [2, 3]).
            padding_left (List[uint]): How much to pad to the left, one per dim.
            padding_right (List[uint]): How much to pad to the right, one per dim.
            padding_mode (string): zeros, replicate.
            cluster_axis (List[int]): Cluster axes for each padding dim.
            neighbor_semaphore (List[GlobalSemaphore]): Neighbor semaphores, one per dim. Length 1 for 1D (H only), length 2 for fused 2D ([H, W]).
            barrier_semaphore (List[GlobalSemaphore]): Barrier semaphores (length 1).

        Keyword Args:
            num_links (List[int], optional): Number of links per dim. Defaults to `[1, ...]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `input tensor memory config`.
            topology (ttnn.Topology, optional): The topology configuration to run the operation in. Valid options are Ring and Linear. Defaults to `ttnn.Topology.Linear`.
            persistent_output_buffer (ttnn.Tensor, optional): Pre-allocated output buffer. When provided, skips the H writer startup barrier since the output buffer is guaranteed to exist on all devices. Defaults to `None`.
            logical_h (int, optional): Zeroes the interior rows at a global index of at least this value. Defaults to `0`, no masking.
            t_front_pad (int, optional): Number of zero frames prepended to dim - 1. Defaults to `0`.
            logical_w (int, optional): Zeroes the interior sticks of the second padded dim at a global index of at least this value, for 2D padding whose second dim comes right after the first and right before the last. Defaults to `0`, no masking.
            runtime_shape (bool, optional): One program for every size of the padded dims and the dims between them, for an interleaved output and a padded dim other than 0; a cache hit then rewrites the size-dependent runtime args, at more host time per call. Other calls keep one program per shape. A cache hit also updates logical_h and logical_w, so a caller whose logical_h or logical_w changes with the size, to 0 or from it included, shares the program. Defaults to `False`.

        Returns:
            ttnn.Tensor: the padded output tensor.
        )doc",
        &ttnn::experimental::neighbor_pad_async,
        nb::arg("input_tensor"),
        nb::arg("dim"),
        nb::arg("padding_left"),
        nb::arg("padding_right"),
        nb::arg("padding_mode"),
        nb::arg("cluster_axis"),
        nb::arg("neighbor_semaphore"),
        nb::arg("barrier_semaphore"),
        nb::kw_only(),
        nb::arg("num_links") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Linear),
        nb::arg("persistent_output_buffer") = nb::none(),
        nb::arg("logical_h") = 0,
        nb::arg("t_front_pad") = 0,
        nb::arg("logical_w") = 0,
        nb::arg("runtime_shape") = false);
}

}  // namespace ttnn::operations::experimental::ccl
