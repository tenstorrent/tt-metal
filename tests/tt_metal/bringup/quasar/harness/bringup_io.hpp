// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/types/core_coordinates.hpp>

namespace quasar_bringup {

// Host word I/O: 4-byte aligned, at most 4 KiB per tt-umd call, no multicast.
inline constexpr uint64_t MAX_TRANSFER_BYTES = 4096;

// Writes nothing, and fails the test, if the write would change code that a core released earlier ran: that core
// may still hold the old code in a cache.
void write_words(
    tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, std::span<const uint32_t> words);
void read_words(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, std::span<uint32_t> words);
void write32(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, uint32_t value);
uint32_t read32(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr);

// One 8-byte read of the tile reset register (a 4-byte access there stops ttsim): ttsim, and log lines on qsr.s1.
uint64_t read64_ttsim_tile_reset(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core);

}  // namespace quasar_bringup
