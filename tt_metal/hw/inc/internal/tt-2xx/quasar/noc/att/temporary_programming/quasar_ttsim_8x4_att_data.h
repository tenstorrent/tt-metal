// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/att_program_types.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_ttsim_8x4_att_config.h"

/**
 * @file
 * @brief The ATT tables the firmware writes at boot on ttsim's Quasar model,
 * which has no boot firmware to program them: the four mask slots of the QSR1
 * boot image that tt-metal uses, in the image's slots, and their endpoint
 * rows, in the image's rows. The rows come from the configuration's tables,
 * the only statement of where each tile is.
 *
 * tt-metal addresses nothing through the image's other mask slots, which are
 * left parked.
 */
namespace quasar_ttsim_8x4_att_program {

namespace config = quasar_ttsim_8x4_att_config;

inline constexpr noc_att::MaskEntry MASKS[] = {
    {.slot = 4, .window = config::WORKER_WINDOW, .bar = 0},
    {.slot = 5, .window = config::DRAM_WINDOW, .bar = 0},
    {.slot = 13, .window = config::LOOPBACK_SCRATCH_WINDOW, .bar = 0},
    {.slot = 14, .window = config::TILE_WINDOW, .bar = 0},
};

// Rows 96..127 for the DRAM window, 128..159 for the worker window and 256..315
// for the full-tile window, from the configuration's tables. Row 256 is then
// set to the issuing tile, for the local window, by noc_att::program_for_test().
inline constexpr noc_att::EndpointRun ENDPOINT_RUNS[] = {
    noc_att::endpoint_run(config::DRAM_WINDOW, config::ATT_DRAM_ENDPOINT_WORDS),
    noc_att::endpoint_run(config::WORKER_WINDOW, config::ATT_WORKER_ENDPOINT_WORDS),
    noc_att::endpoint_run(config::TILE_WINDOW, config::ATT_FULL_TILE_ENDPOINT_WORDS),
};

inline constexpr noc_att::Program PROGRAM_IMAGE{
    .masks = MASKS,
    .mask_count = sizeof(MASKS) / sizeof(MASKS[0]),
    .endpoint_runs = ENDPOINT_RUNS,
    .endpoint_run_count = sizeof(ENDPOINT_RUNS) / sizeof(ENDPOINT_RUNS[0]),
    .local_endpoint_index = config::LOCAL_WINDOW.endpoint_table_offset,
};

}  // namespace quasar_ttsim_8x4_att_program
