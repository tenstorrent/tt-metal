// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/att_program_types.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_aether_2x3_att_config.h"

/**
 * @file
 * @brief Compact bring-up ATT program for the aether 2x3 map, mirroring
 * aether_utils.h. The endpoint rows come from the configuration's table; the
 * image test checks them against the tiles.
 */
namespace quasar_aether_2x3_att_program {

namespace config = quasar_aether_2x3_att_config;

inline constexpr noc_att::MaskEntry MASKS[] = {
    {.slot = 0, .window = config::LOCAL_WINDOW, .bar = 0},
    {.slot = 1, .window = config::REMOTE_WINDOW, .bar = 0},
};

// Rows 1..6 for the remote window: both Tensix tiles, both DRAM tiles, and the
// dispatch and NOC2AXI tiles of the 2x3_DISPATCH RTL. Row 0 is set to the
// issuing tile, for the local window, by noc_att::program_for_test().
inline constexpr noc_att::EndpointRun ENDPOINT_RUNS[] = {
    noc_att::endpoint_run(config::REMOTE_WINDOW, config::ATT_FULL_TILE_ENDPOINT_WORDS),
};

inline constexpr noc_att::Program PROGRAM_IMAGE{
    .masks = MASKS,
    .mask_count = sizeof(MASKS) / sizeof(MASKS[0]),
    .endpoint_runs = ENDPOINT_RUNS,
    .endpoint_run_count = sizeof(ENDPOINT_RUNS) / sizeof(ENDPOINT_RUNS[0]),
    .local_endpoint_index = config::LOCAL_WINDOW.endpoint_table_offset,
};

}  // namespace quasar_aether_2x3_att_program
