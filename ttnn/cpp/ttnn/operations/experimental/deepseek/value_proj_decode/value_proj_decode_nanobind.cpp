// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "value_proj_decode_nanobind.hpp"

#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/deepseek/value_proj_decode/value_proj_decode.hpp"

namespace ttnn::operations::experimental::deepseek::detail {

void bind_value_proj_decode(::nanobind::module_& mod) {
    namespace nb = nanobind;
    ttnn::bind_function<"value_proj_decode", "ttnn.experimental.deepseek.">(
        mod,
        R"doc(
        MLA's value projection of a decode step in one program: ``matmul_decode(input, w_uv)`` per head, its heads side
        by side times ``w_o``, and ``width_sharded_all_reduce`` of the chips' partials along ``cluster_axis``.

        With T tokens (one ``[T, 32]`` tile row), H heads on this chip, C weight cores (H x C / H of them, a rectangle):

        Args:
            input (ttnn.Tensor): bfloat16 TILE in ``[T, 32]`` tiles, ``[H * T, kv_lora]`` WIDTH_SHARDED in L1 (what
                ``flash_mqa_decode`` writes for token rows).
            w_uv (ttnn.Tensor): ``[1, 1, kv_lora, H * value_dim]``, the heads' weights side by side, WIDTH_SHARDED in L1
                on the C cores.
            w_o (ttnn.Tensor): ``[1, 1, H * value_dim, dim]`` WIDTH_SHARDED in L1 on the same C cores.

        Keyword Args:
            cluster_axis (int): the mesh axis to sum over.
            num_links (int): fabric links, each driven by one core outside the weight cores' rectangle.
            max_packet_bytes (int): largest payload of one fabric packet.
            topology (Optional[ttnn.Topology]): defaults to what the fabric offers along the axis.
            compute_kernel_config (Optional[ttnn.DeviceComputeKernelConfig]): its math fidelity (default
                HiFi3); the sums are always in 32-bit DST.

        Returns:
            ttnn.Tensor: ``[1, 1, T, dim]`` bfloat16 in ``[T, 32]`` tiles, WIDTH_SHARDED in L1 on the C cores.
        )doc",
        &ttnn::experimental::deepseek::value_proj_decode,
        nb::arg("input"),
        nb::arg("w_uv"),
        nb::arg("w_o"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("num_links") = 1,
        nb::arg("max_packet_bytes") = 2048,
        nb::arg("topology") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::deepseek::detail
