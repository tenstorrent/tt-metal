// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "embedding_program_factory_common.hpp"

#include <tt-metalium/utils/math.hpp>

namespace ttnn::prim {

uint32_t weight_cache_row_bytes(tt::tt_metal::distributed::MeshDevice* device, const uint32_t weight_page_size) {
    return tt::round_up(weight_page_size, device->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM));
}

CoreSplitResult split_work_to_cores_aligned(
    const CoreCoord grid_size, const uint32_t units_to_divide, const uint32_t alignment) {
    ZoneScoped;

    uint32_t num_cores_x = grid_size.x, num_cores_y = grid_size.y;
    uint32_t total_cores = num_cores_x * num_cores_y;

    // Initialize units_per_core and required_cores
    uint32_t units_per_core = alignment;
    uint32_t required_cores = (units_to_divide + units_per_core - 1) / units_per_core;

    // find units per core and required cores
    if (required_cores > total_cores) {
        units_per_core = ((units_to_divide + total_cores - 1) / total_cores + alignment - 1) / alignment * alignment;
        required_cores = (units_to_divide + units_per_core - 1) / units_per_core;
    }

    // Core set for all active cores
    CoreRangeSet all_cores = tt::tt_metal::num_cores_to_corerangeset(required_cores, grid_size, false);

    // Calculate remaining units for the last core
    uint32_t evenly_distributed_units = (required_cores - 1) * units_per_core;
    uint32_t remaining_units = units_to_divide - evenly_distributed_units;

    // Create core groups
    CoreRangeSet core_group_1 = all_cores;
    CoreRangeSet core_group_2;

    // Handle the last core if remaining units are less than units_per_core
    if (remaining_units > 0 && remaining_units < units_per_core) {
        uint32_t last_core_x = (required_cores - 1) % num_cores_x;
        uint32_t last_core_y = (required_cores - 1) / num_cores_x;

        core_group_2 =
            CoreRangeSet(CoreRange(CoreCoord(last_core_x, last_core_y), CoreCoord(last_core_x, last_core_y)));
        core_group_1 = tt::tt_metal::num_cores_to_corerangeset(required_cores - 1, grid_size, false);
    }

    // Adjust the units per core for each group
    uint32_t units_per_core_group_1 = units_per_core;
    uint32_t units_per_core_group_2 = remaining_units < units_per_core ? remaining_units : 0;

    return CoreSplitResult{
        required_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2};
}

CoreSplitResult split_work_to_cores_aligned(
    const CoreRangeSet& cores, const uint32_t units_to_divide, const uint32_t alignment) {
    const uint32_t total_cores = cores.num_cores();
    TT_FATAL(total_cores > 0, "Cannot split work over an empty core set");
    if (units_to_divide == 0) {
        return {};
    }

    uint32_t units_per_core = alignment;
    uint32_t required_cores = tt::div_up(units_to_divide, units_per_core);
    if (required_cores > total_cores) {
        units_per_core = tt::round_up(tt::div_up(units_to_divide, total_cores), alignment);
        required_cores = tt::div_up(units_to_divide, units_per_core);
    }
    const uint32_t remaining_units = units_to_divide - (required_cores - 1) * units_per_core;

    // Every core but the last takes units_per_core; the last takes what remains.
    const auto walk = tt::tt_metal::corerange_to_cores(cores, required_cores, /*row_wise=*/false);
    CoreSplitResult result{
        .required_cores = required_cores,
        .all_cores = CoreRangeSet(ttsl::Span<const CoreCoord>(walk)),
        .core_group_1 = CoreRangeSet(ttsl::Span<const CoreCoord>(walk)),
        .units_per_core_group_1 = units_per_core,
    };
    if (remaining_units < units_per_core) {
        result.core_group_1 = CoreRangeSet(ttsl::Span<const CoreCoord>(walk.data(), walk.size() - 1));
        result.core_group_2 = CoreRangeSet(CoreRange(walk.back()));
        result.units_per_core_group_2 = remaining_units;
    }
    return result;
}
}  // namespace ttnn::prim
