// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_combine_nanobind.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "all_to_all_combine.hpp"
#include "all_to_all_combine_untilize.hpp"
#include <tt-metalium/sub_device_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

namespace ttnn::operations::ccl {
namespace {

ttnn::Tensor all_to_all_combine_impl(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& expert_metadata_tensor,
    const ttnn::Tensor& expert_mapping_tensor,
    const bool local_reduce,
    const std::optional<uint32_t> output_shard_dim,
    const std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    const std::optional<uint32_t> num_links,
    const std::optional<tt::tt_fabric::Topology> topology,
    const bool fast_metadata_scan) {
    return ttnn::all_to_all_combine(
        input_tensor,
        expert_mapping_tensor,
        expert_metadata_tensor,
        local_reduce,
        num_links,
        topology,
        memory_config,
        cluster_axis,
        output_shard_dim,
        subdevice_id,
        output_tensor,
        fast_metadata_scan);
}

ttnn::Tensor all_to_all_combine_untilize_impl(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& expert_metadata_tensor,
    const ttnn::Tensor& expert_mapping_tensor,
    const std::optional<uint32_t> num_width_chunks,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id) {
    return ttnn::all_to_all_combine_untilize(
        input_tensor, expert_mapping_tensor, expert_metadata_tensor, num_width_chunks, memory_config, subdevice_id);
}

}  // namespace

void bind_all_to_all_combine(nb::module_& mod) {
    const auto* doc =
        R"doc(
        All to all combine operation for combining the output tokens from the experts, based on the expert metadata and expert mapping tensors. If cluster axis is specified then we combine the tokens only on that axis. This operation is the inverse of the all-to-all dispatch operation, used for returning the results of the experts back to the input tokens' originating devices.
        B = batch size
        S = sequence length
        H = hidden size
        K = selected experts per token
        D = total number of devices
        A = cluster axis to combine along
        D[A] = number of devices along the cluster axis, just D if cluster axis is not specified.
        E = number of experts
        T = total number of tokens = B * S

        Args:
            input_tensor (ttnn.Tensor): the input tensor containing the tokens to combine. The tensor is expected to be [B, S, 1, H] ([B/D[A], S, 1, H] per device) where each row is a token. The tensor is expected to be in Row Major, Interleaved format. It is duplicated on the non-cluster axis.
            expert_metadata_tensor (ttnn.Tensor): the expert metadata tensor containing the ranking of the experts for each token. The tensor is expected to be [B, S, 1, K] ([B/D[A], S, 1, K] per device) where each value in the row is the expert index inside the mapping table. The tensor is expected to be in Row Major, Interleaved format. It is duplicated on the non-cluster axis.
            expert_mapping_tensor (ttnn.Tensor): the one-hot encoded expert to device mapping tensor containing the location of the experts among each device and each mesh. The tensor is expected to be [D, 1, E, D] ([1, 1, E, D] per device) where each value in the row is 1 if the expert is on the device, 0 otherwise. The tensor is expected to be in Row Major, Interleaved format. This tensor is expected to be the same across all devices.

        Keyword Args:
            local_reduce (bool, optional): whether or not the tokens are locally reduce prior to combining. The expectation is that the expert output tokens corresponding to the dispatched token are already reduced. Defaults to `False`.
            num_links (number, optional): the number of cross-device links to use for combining the tokens. Defaults to `None`, for which the number of links is determined automatically.
            topology (ttnn.Topology, optional): the topology to use when combining the tokens. Defaults to `None`, for which the topology is determined automatically.
            memory_config (ttnn.MemoryConfig, optional): Output memory configuration for the output tensors. Defaults to `None`.
            cluster_axis (int, optional): the cluster axis to combine along. Defaults to `None`, though we assert out when it is not specified.
            subdevice_id (ttnn.SubDeviceId, optional): the subdevice id for the subdevice on which we allocate the worker cores. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): the optional output tensor to use for the combined tokens. Defaults to `None`.
            output_shard_dim (int, optional): the dimension to shard the output tokens along. Defaults to `1`, which is the batch dimension.
            fast_metadata_scan (bool, optional): use the reader / writer pair that fetches metadata pages in batches, matches experts through a lookup table and scans the metadata once, in the reader. Validated on Blackhole only. Defaults to `False`.

        Returns:
            ttnn.Tensor: The combined tokens tensor. The tensor is expected to be [K, B, S, H] sharded along the output_shard_dim dimension across the number of devices along the cluster axis if it was set, or all devices if it was not set, (e.g. [K, B/D[A], S, H] per device if output_shard_dim is 1 or [K, B, S/D[A], H] per device if output_shard_dim is 2). The tensor is expected to be in Row Major, Interleaved format. The rows are sparsely populated such that each row is either a token if that token was dispatched to that device, or a placeholder row if that token was not dispatched to that device.

        Supported dtypes and layouts:

            .. list-table::
                :header-rows: 1

                * - Tensor
                  - Dtypes
                  - Layouts
                * - input_tensor
                  - BFLOAT16
                  - ROW_MAJOR
                * - expert_metadata_tensor
                  - UINT16
                  - ROW_MAJOR
                * - expert_mapping_tensor
                  - UINT16
                  - ROW_MAJOR

            All input tensors must be rank 4 and ``cluster_axis`` is required. ``expert_mapping_tensor`` must be fully replicated across the mesh. Additional input-spec constraints enforced by the op:

            - The number of experts must be evenly divisible by the number of devices.
            - Unless ``local_reduce`` is set, ``input_tensor``'s leading (expert) dimension must equal ``experts / num_devices``.
            - ``output_shard_dim`` must be 1 or 2. When it is 1, the metadata batch dimension must be divisible by the cluster-axis device count; when it is 2, the metadata sequence dimension must be divisible by the cluster-axis device count.

            The output preserves the input dtype (BFLOAT16) and is ROW_MAJOR.

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: not supported (output memory config must not be sharded)
        )doc";

    ttnn::bind_function<"all_to_all_combine">(
        mod,
        doc,
        all_to_all_combine_impl,
        nb::arg("input_tensor").noconvert(),
        nb::arg("expert_metadata_tensor").noconvert(),
        nb::arg("expert_mapping_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("local_reduce") = false,
        nb::arg("output_shard_dim") = 1,
        nb::arg("cluster_axis") = nb::none(),
        nb::arg("subdevice_id") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("num_links") = nb::none(),
        nb::arg("topology").noconvert() = nb::none(),
        nb::arg("fast_metadata_scan") = false);
}

void bind_all_to_all_combine_untilize(nb::module_& mod) {
    const auto* doc =
        R"doc(
        Untilizes the parts of a TILE expert output that :func:`ttnn.all_to_all_combine` (without ``local_reduce``) will
        read, in place of a full untilize before the combine. A 32-row tile block is untilized if at least one of its
        rows is a (token, local expert) pair that some top-k slot of the token selected; all other rows of the output
        are left unwritten and must not be read by anything but the combine.

        A few planner cores per device each read the expert mapping and a slice of the tokens' metadata, find the hit
        blocks of that slice and multicast them to the other worker cores; the hit blocks (split into ``num_width_chunks`` chunks of the hidden dim) are dealt to the
        cores round-robin.

        Args:
            input_tensor (ttnn.Tensor): expert outputs, [E/D, B, S, H] per device, BFLOAT16, TILE, interleaved. Row
                ``e * B * S + token`` is local expert ``e``'s output for dispatched token ``token``, as all_to_all_combine
                reads it. S must be a multiple of 32 unless B is 1.
            expert_metadata_tensor (ttnn.Tensor): the metadata from :func:`ttnn.all_to_all_dispatch`, [1, B, S, K] per
                device, UINT16, ROW_MAJOR.
            expert_mapping_tensor (ttnn.Tensor): the expert to device mapping, [1, 1, E, D] per device, UINT16,
                ROW_MAJOR.

        Keyword Args:
            num_width_chunks (int, optional): pieces each block row is split into for work distribution; must divide
                H / 32. Defaults to about two blocks per core before the hit filter.
            memory_config (ttnn.MemoryConfig, optional): output memory configuration (interleaved). Defaults to the
                input's.
            subdevice_id (ttnn.SubDeviceId, optional): sub-device whose worker cores (one rectangle) run the op.

        Returns:
            ttnn.Tensor: [E/D, B, S, H] per device, BFLOAT16, ROW_MAJOR; only the rows of hit blocks are written.
        )doc";

    ttnn::bind_function<"all_to_all_combine_untilize">(
        mod,
        doc,
        all_to_all_combine_untilize_impl,
        nb::arg("input_tensor").noconvert(),
        nb::arg("expert_metadata_tensor").noconvert(),
        nb::arg("expert_mapping_tensor").noconvert(),
        nb::kw_only(),
        nb::arg("num_width_chunks") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("subdevice_id") = nb::none());
}

}  // namespace ttnn::operations::ccl
