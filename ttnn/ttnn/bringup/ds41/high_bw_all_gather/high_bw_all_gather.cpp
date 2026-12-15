// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "high_bw_all_gather.hpp"

#include "device/high_bw_all_gather_device_operation.hpp"

namespace ttnn::operations::bringup::ds41::high_bw_all_gather {

Tensor high_bw_all_gather(
    const Tensor& input_tensor,
    int32_t dim,
    const Tensor& output_tensor,
    std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id,
    const std::optional<CoreRangeSet>& sub_core_grid,
    std::optional<uint32_t> num_links,
    std::optional<uint32_t> input_batch_index,
    std::optional<uint32_t> gathered_dim_size,
    const std::optional<Tensor>& input_batch_index_tensor,
    uint32_t batch_slot_num_layers,
    uint32_t batch_slot_layer_idx,
    const std::optional<Tensor>& gathered_prefix_tensor,
    uint32_t gathered_slab_global,
    uint32_t gathered_active_below,
    const std::optional<GlobalSemaphore>& ready_semaphore,
    const std::optional<GlobalSemaphore>& data_valid_semaphore,
    uint32_t full_mesh_outer_axis,
    uint32_t send_noc,
    std::optional<uint32_t> output_rank_stride) {
    return ttnn::prim::bringup::ds41::high_bw_all_gather(
        input_tensor,
        output_tensor,
        dim,
        cluster_axis,
        subdevice_id,
        sub_core_grid,
        num_links,
        input_batch_index,
        gathered_dim_size,
        input_batch_index_tensor,
        batch_slot_num_layers,
        batch_slot_layer_idx,
        gathered_prefix_tensor,
        gathered_slab_global,
        gathered_active_below,
        ready_semaphore,
        data_valid_semaphore,
        full_mesh_outer_axis,
        send_noc,
        output_rank_stride);
}

}  // namespace ttnn::operations::bringup::ds41::high_bw_all_gather
