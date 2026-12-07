// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include "internal/tt-2xx/quasar/noc/att/temporary_programming/att_program_types.h"
#include "internal/tt-2xx/quasar/noc/att/configs/quasar_ttsim_8x4_att_config.h"

/**
 * @file
 * @brief The ATT tables the firmware writes at boot on ttsim's Quasar model,
 * which has no boot firmware to program them. The endpoint rows are built from
 * the configuration's tables, the only statement of where each tile is.
 */
namespace quasar_ttsim_8x4_att_program {

namespace config = quasar_ttsim_8x4_att_config;

inline constexpr noc_att::MaskEntry MASKS[] = {
    {.slot = 0, .window = config::LOCAL_WINDOW, .bar = 0},
    {.slot = 1, .window = config::REMOTE_WINDOW, .bar = 0},
    {.slot = 2, .window = config::DRAM_WINDOW, .bar = 0},
};

inline constexpr std::size_t REMOTE_ROW_COUNT = sizeof(config::ATT_FULL_TILE_ENDPOINT_WORDS) / sizeof(std::uint16_t);
inline constexpr std::size_t DRAM_ROW_COUNT = sizeof(config::ATT_DRAM_ENDPOINT_WORDS) / sizeof(std::uint16_t);

constexpr noc_att::EndpointEntry endpoint_row(std::size_t index, std::uint16_t word) {
    return {
        static_cast<std::uint16_t>(index),
        static_cast<std::uint8_t>(word & 0x3f),
        static_cast<std::uint8_t>(word >> 6)};
}

// Rows 1..35 for the remote window, 36..37 for the DRAM window. Row 0 is
// patched to the issuing tile for the local window by noc_att::program_for_test().
constexpr std::array<noc_att::EndpointEntry, REMOTE_ROW_COUNT + DRAM_ROW_COUNT> make_endpoints() {
    std::array<noc_att::EndpointEntry, REMOTE_ROW_COUNT + DRAM_ROW_COUNT> rows{};
    for (std::size_t selector = 0; selector < REMOTE_ROW_COUNT; ++selector) {
        rows[selector] = endpoint_row(
            config::REMOTE_WINDOW.endpoint_table_offset + selector, config::ATT_FULL_TILE_ENDPOINT_WORDS[selector]);
    }
    for (std::size_t selector = 0; selector < DRAM_ROW_COUNT; ++selector) {
        rows[REMOTE_ROW_COUNT + selector] = endpoint_row(
            config::DRAM_WINDOW.endpoint_table_offset + selector, config::ATT_DRAM_ENDPOINT_WORDS[selector]);
    }
    return rows;
}

inline constexpr std::array<noc_att::EndpointEntry, REMOTE_ROW_COUNT + DRAM_ROW_COUNT> ENDPOINTS = make_endpoints();

inline constexpr noc_att::Program PROGRAM_IMAGE{
    .masks = MASKS,
    .mask_count = sizeof(MASKS) / sizeof(MASKS[0]),
    .endpoints = ENDPOINTS.data(),
    .endpoint_count = static_cast<std::uint32_t>(ENDPOINTS.size()),
    .local_endpoint_index = 0,
};

}  // namespace quasar_ttsim_8x4_att_program
