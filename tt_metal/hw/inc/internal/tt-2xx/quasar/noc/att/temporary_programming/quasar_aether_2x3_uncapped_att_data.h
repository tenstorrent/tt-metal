// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/att_program_types.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_aether_2x3_uncapped_att_config.h"

/**
 * @file
 * @brief The ATT tables the firmware writes at boot on the 2x3 emulator for the
 * uncapped map. The base map's tables plus a DRAM window in mask slot 2 and
 * its two endpoint rows.
 */
namespace quasar_aether_2x3_uncapped_att_program {

namespace config = quasar_aether_2x3_uncapped_att_config;

inline constexpr noc_att::MaskEntry MASKS[] = {
    {.slot = 0, .window = config::LOCAL_WINDOW, .bar = 0},
    {.slot = 1, .window = config::REMOTE_WINDOW, .bar = 0},
    {.slot = 2, .window = config::DRAM_WINDOW, .bar = 0},
};

// Rows 1..6 for the remote window, the base map's (its two DRAM rows are the
// 64 MiB alias), and rows 7..8 for the DRAM window, banks 0 and 1. Row 0 is set
// to the issuing tile, for the local window, by noc_att::program_for_test().
inline constexpr noc_att::EndpointRun ENDPOINT_RUNS[] = {
    noc_att::endpoint_run(config::REMOTE_WINDOW, config::base::ATT_FULL_TILE_ENDPOINT_WORDS),
    noc_att::endpoint_run(config::DRAM_WINDOW, config::ATT_DRAM_ENDPOINT_WORDS),
};

inline constexpr noc_att::Program PROGRAM_IMAGE{
    .masks = MASKS,
    .mask_count = sizeof(MASKS) / sizeof(MASKS[0]),
    .endpoint_runs = ENDPOINT_RUNS,
    .endpoint_run_count = sizeof(ENDPOINT_RUNS) / sizeof(ENDPOINT_RUNS[0]),
    .local_endpoint_index = config::LOCAL_WINDOW.endpoint_table_offset,
};

}  // namespace quasar_aether_2x3_uncapped_att_program
