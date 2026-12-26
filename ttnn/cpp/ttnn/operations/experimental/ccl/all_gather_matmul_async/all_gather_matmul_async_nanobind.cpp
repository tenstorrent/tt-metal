// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_matmul_async_nanobind.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/variant.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_matmul_async/all_gather_matmul_async.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::ccl {

void bind_all_gather_matmul_async(nb::module_& mod) {
    ttnn::bind_function<"all_gather_matmul_async", "ttnn.experimental.">(
        mod,
        R"doc(
        Performs an all-gather operation on multi-device :attr:`input_tensor` across all devices.

        Args:
            * :attr:`input_tensor` (ttnn.Tensor): multi-device tensor
            * :attr:`weight_tensor` (ttnn.Tensor): multi-device tensor
            * :attr:`dim` (int)
            * :attr:`all_gather_core_grid_offset` (ttnn.CoreCoord): Core grid offset for the all-gather operation.

        Keyword Args:
            * :attr:`bias` (ttnn.Tensor): the bias tensor to be added. If specified, needs to be on the device. Defaults to `None`.
            * :attr:`num_links` (int): Number of links to use for the all-gather operation.
            * :attr:`topology` (ttnn.Topology): Communication topology for the all-gather. Defaults to `ttnn.Topology.Ring`.
            * :attr:`memory_config_ag` (Optional[ttnn.MemoryConfig]): Memory configuration for the All Gather operation.
            * :attr:`memory_config_mm` (Optional[ttnn.MemoryConfig]): Memory configuration for the Matmul operation.
            * :attr:`transpose_a` (bool)
            * :attr:`transpose_b` (bool)
            * :attr:`dtype` (Optional[DataType])
            * :attr:`program_config` (Optional[ttnn.MatmulProgramConfig])
            * :attr:`activation` (Optional[str])
            * :attr:`compute_kernel_config` (Optional[DeviceComputeKernelConfig])
            * :attr:`core_grid` (Optional[ttnn.CoreGrid])

        Example:

            Given an 8-device mesh, a tiled activation of global shape [1, 1, 32, 256]
            sharded evenly across its last dimension, and a replicated tiled weight of
            shape [1, 1, 256, 32], gather along dimension 3 before multiplying.

            >>> all_gathered_mm_in, mm_out = ttnn.experimental.all_gather_matmul_async(tensor, weight_tensor, persistent_output_buffer, dim=3, multi_device_global_semaphore=ccl_semaphore, all_gather_core_grid_offset=ttnn.CoreCoord(0, 0))

        )doc",
        &ttnn::experimental::all_gather_matmul_async,
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("persistent_output_buffer") = nb::none(),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("all_gather_core_grid_offset"),
        nb::kw_only(),
        nb::arg("bias") = nb::none(),
        nb::arg("num_links") = 1,
        nb::arg("memory_config_ag") = nb::none(),
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("barrier_semaphore") = nb::none(),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("memory_config_mm") = nb::none(),
        nb::arg("transpose_a") = false,
        nb::arg("transpose_b") = false,
        nb::arg("dtype") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("activation") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("core_grid") = nb::none(),
        nb::arg("chunks_per_sync") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("num_buffers_per_channel") = nb::none());
}

}  // namespace ttnn::operations::experimental::ccl
