// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_combine_untilize.hpp"
#include "device/all_to_all_combine_untilize_device_operation.hpp"
#include <tt-metalium/constants.hpp>
#include <tt-metalium/sub_device.hpp>

namespace ttnn {

namespace {

// Default number of width chunks per block: enough units that every core gets one even when only part of the blocks
// are hit. Task 34 measured 30-44% of the (32-token block, expert) blocks hit on the busiest chip, so twice as many
// blocks as cores leaves about one hit-block unit per core. The count is rounded down to a divisor of the row tiles.
uint32_t default_num_width_chunks(uint32_t num_blocks, uint32_t num_cores, uint32_t tiles_per_row) {
    constexpr uint32_t blocks_per_core_before_hits = 2;
    uint32_t chunks = std::max(1u, tt::div_up(blocks_per_core_before_hits * num_cores, num_blocks));
    chunks = std::min(chunks, tiles_per_row);
    while (tiles_per_row % chunks != 0) {
        --chunks;
    }
    return chunks;
}

}  // namespace

ttnn::Tensor all_to_all_combine_untilize(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& expert_mapping_tensor,
    const ttnn::Tensor& expert_metadata_tensor,
    std::optional<uint32_t> num_width_chunks,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    auto* mesh_device = input_tensor.device();
    auto sd_id = subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    auto worker_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);
    // The hit-block list is multicast to one rectangle of cores.
    const CoreRangeSet core_grid(worker_cores.bounding_box());
    TT_FATAL(
        core_grid.num_cores() == worker_cores.num_cores(),
        "Worker cores {} of the sub-device must form one rectangle",
        worker_cores);

    const auto& input_shape = input_tensor.logical_shape();
    const uint32_t num_blocks = input_shape[0] * tt::div_up(input_shape[1] * input_shape[2], TILE_HEIGHT);
    const uint32_t tiles_per_row = input_shape[-1] / TILE_WIDTH;
    const uint32_t chunks =
        num_width_chunks.value_or(default_num_width_chunks(num_blocks, core_grid.num_cores(), tiles_per_row));

    return ttnn::prim::all_to_all_combine_untilize(
        input_tensor,
        expert_mapping_tensor,
        expert_metadata_tensor,
        memory_config.value_or(input_tensor.memory_config()),
        chunks,
        core_grid);
}

}  // namespace ttnn
