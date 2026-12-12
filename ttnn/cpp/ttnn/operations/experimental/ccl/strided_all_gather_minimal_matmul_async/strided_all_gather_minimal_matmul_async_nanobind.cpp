// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "strided_all_gather_minimal_matmul_async_nanobind.hpp"

#include <cstdint>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/variant.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/ccl/strided_all_gather_minimal_matmul_async/strided_all_gather_minimal_matmul_async.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::ccl {

void bind_strided_all_gather_minimal_matmul_async(nb::module_& mod) {
    nb::enum_<ttnn::experimental::prim::MMSignalAggregatorMode>(mod, "MMSignalAggregatorMode")
        .value("Auto", ttnn::experimental::prim::MMSignalAggregatorMode::Auto)
        .value("On", ttnn::experimental::prim::MMSignalAggregatorMode::On)
        .value("Off", ttnn::experimental::prim::MMSignalAggregatorMode::Off);

    ttnn::bind_function<"strided_all_gather_minimal_matmul_async", "ttnn.experimental.">(
        mod,
        R"doc(strided_all_gather_minimal_matmul_async(input_tensor: ttnn.Tensor, weight_tensor: ttnn.Tensor, dim: int, *, num_links: int = 1, memory_config: Optional[ttnn.MemoryConfig] = None) -> (ttnn.Tensor, ttnn.Tensor)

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
            * :attr:`gather_in1` (bool): Gather in1 instead of in0. `input_tensor` is then the whole in0, [1, 1, M, K],
              and `weight_tensor` a shard of in1, [1, 1, K / n, N], sharded along K over `cluster_axis`. The op returns
              in0 @ gathered(in1), [1, 1, M, N]. `dim` is passed as 3, as without the flag. `persistent_output_buffer`
              is then the op's working buffer for the gather, [1, 1, N, K]; its contents are not a tensor to use
              afterwards. Not supported with a bias, addcmul, SwiGLU, an activation or chunks. `config` is then read
              with M and N exchanged: `M_block_size` and `subblock_h` count tiles of in1's N, `N_block_size` and
              `subblock_w` tiles of in0's rows M, and the core grid is laid out for an N x M product. It needs
              `read_local_slice_from_input=True`, `subblock_h >= subblock_w` or `subblock_h == 1`, a `K_block_size` of
              at most the K tiles per device and, with one M block per core, one N block per core.
            * :attr:`transpose_b` (bool): Only with `gather_in1`: `weight_tensor` holds the shard of in1 transposed,
              [1, 1, N, K / n], sharded along K. The result is the same in0 @ gathered(in1).
            * :attr:`dtype` (Optional[DataType])
            * :attr:`program_config` (Optional[ttnn.MatmulProgramConfig])
            * :attr:`fused_activation` (Optional[str])
            * :attr:`compute_kernel_config` (Optional[DeviceComputeKernelConfig])
            * :attr:`fused_ternary_input_a` (Optional[ttnn.Tensor]): addcmul residual/base tensor (added to the result).
            * :attr:`fused_ternary_input_b` (Optional[ttnn.Tensor]): addcmul multiplier/gate tensor; a single tile-row broadcasts across M.
            * :attr:`fused_ternary_scalar` (Optional[float]): addcmul scale; output = a + scalar * matmul_out * b. Requires both a and b.
            * :attr:`chunks` (int): split the matmul output into this many tensors along N (default 1). Returns [all_gather_output, matmul_chunk_0, ..., matmul_chunk_{chunks-1}]. N must be divisible by chunks.
            * :attr:`mm_signal_aggregator_mode` (ttnn.MMSignalAggregatorMode): whether the all-gather signals the matmul through per-direction aggregator cores. These cost one worker core per direction on top of `num_links * (num_workers_per_link + 1) * 2` mux/worker cores, all placed from `strided_all_gather_core_grid_offset`. `Auto` (default) uses them when they fit and otherwise falls back to reader-signaled matmul with a warning, `On` requires them, `Off` never uses them.
            * :attr:`fuse_swiglu` (bool): If True, applies SwiGLU fused into the matmul: the weight's N columns
              are interpreted as a tile-pair-interleaved [gate|up] layout — column tile 2p is the gate and 2p+1
              the up projection for each pair p (``models.tt_dit.utils.tensor.prepare_for_fused_swiglu`` produces
              this layout). The op computes silu(gate) * up, so the matmul output width is N/2. The bias (if
              provided) must use the same column layout. N must be divisible by 2*32, and by 2*32*chunks when
              chunking. Mutually exclusive with fused_activation and the fused ternary (addcmul) inputs.

        Example:

            Given an 8-device mesh, a tiled activation of global shape [1, 1, 32, 256]
            sharded evenly across its last dimension, and a replicated tiled weight of
            shape [1, 1, 256, 32], gather along dimension 3 before multiplying.

            >>> outputs = ttnn.experimental.strided_all_gather_minimal_matmul_async(tensor, weight_tensor, persistent_output_buffer, dim=3, multi_device_global_semaphore=ccl_semaphore, strided_all_gather_core_grid_offset=ttnn.CoreCoord(0, 0), config=matmul_config)

        )doc",
        &ttnn::experimental::strided_all_gather_minimal_matmul_async,
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("persistent_output_buffer"),
        nb::arg("dim"),
        nb::arg("multi_device_global_semaphore"),
        nb::arg("strided_all_gather_core_grid_offset"),
        nb::kw_only(),
        nb::arg("num_links") = 1,
        nb::arg("memory_config_ag") = nb::none(),
        nb::arg("topology") = nb::cast(ttnn::ccl::Topology::Ring),
        nb::arg("cluster_axis") = nb::none(),
        nb::arg("bias") = nb::none(),
        nb::arg("fused_activation") = nb::none(),
        nb::arg("config") = nb::none(),
        nb::arg("memory_config_mm") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("num_workers_per_link") = nb::none(),
        nb::arg("num_buffers_per_channel") = nb::none(),
        nb::arg("read_local_slice_from_input") = nb::none(),
        nb::arg("fused_ternary_input_a") = nb::none(),
        nb::arg("fused_ternary_input_b") = nb::none(),
        nb::arg("fused_ternary_scalar") = nb::none(),
        nb::arg("chunks") = 1,
        nb::arg("mm_signal_aggregator_mode") = nb::cast(ttnn::experimental::prim::MMSignalAggregatorMode::Auto),
        nb::arg("fuse_swiglu") = false,
        nb::arg("gather_in1") = false,
        nb::arg("transpose_b") = false);
}

}  // namespace ttnn::operations::experimental::ccl
