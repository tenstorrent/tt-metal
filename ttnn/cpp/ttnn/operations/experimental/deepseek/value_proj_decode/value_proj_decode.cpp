// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "value_proj_decode.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "device/value_proj_decode_device_operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"

namespace ttnn::experimental::deepseek {

ttnn::Tensor value_proj_decode(
    const ttnn::Tensor& input,
    const ttnn::Tensor& w_uv,
    const ttnn::Tensor& w_o,
    uint32_t cluster_axis,
    uint32_t num_links,
    uint32_t max_packet_bytes,
    std::optional<tt::tt_fabric::Topology> topology,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    TT_FATAL(input.device() != nullptr, "value_proj_decode: input must be on device");
    const auto topology_1d = ::ttnn::ccl::convert_2d_to_1d_topology(topology.value_or(
        ::ttnn::ccl::get_usable_topology(input, tt::tt_fabric::get_fabric_topology(*input.device()), cluster_axis)));
    return ttnn::prim::value_proj_decode(
        input, w_uv, w_o, cluster_axis, num_links, max_packet_bytes, topology_1d, compute_kernel_config);
}

}  // namespace ttnn::experimental::deepseek
