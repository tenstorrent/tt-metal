// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tt-metalium/utils/math.hpp>

// How many query heads a dQ work item covers and how many K/V rows a dK/dV work item covers, for causal SDPA
// backward with light/heavy pairing. Both kernels stream one operand per item from DRAM and reuse the other:
//   dQ:    an item is one Q row of heads_per_item heads of one K/V group; each causal K/V row is read once and
//          used by all of them, so K/V traffic drops heads_per_item times.
//   dK/dV: an item is kv_rows_per_item consecutive K/V rows; the causal Q / dO / lse / u suffix of all the group's
//          heads is read once and used by all of them, so that traffic drops kv_rows_per_item times.
// Fatter items mean fewer items, and each one does more compute per row it reads. Each pick takes the candidate
// with the least of max(DRAM time of all items, busiest core's compute), the busiest core holding
// ceil(pairs / cores) light/heavy pairs, a pair stepping over about St rows. Candidates must fit their circular
// buffers in L1 (`fits`, from the program factory's CB plan); 1 is main's layout.
//
// Constants fitted on Blackhole p300c (QuietBox 2, one chip, 110 cores) from sdpa_bw_benchmark sweeps at
// Hq/Hkv/D = 6/1/256, S = 2k..16k, and 8/2/128, 8/1/128 at 8k: DRAM streams at about 360 GB/s; a row step costs a
// little per tile read plus about 2-3 us per head (dQ) or per K/V row (dK/dV), nearly independent of the head dim.
namespace ttml::metal::sdpa_bw_grouping {

constexpr double kDramBytesPerUs = 360.0e3;
constexpr double kBf16TileBytes = 2048.0;
constexpr double kFp32TileBytes = 4096.0;

inline double busiest_core_pairs(uint64_t pairs, uint32_t num_cores) {
    return static_cast<double>(tt::div_up(pairs, num_cores));
}

/**
 * dQ: an item step reads one K row and one V row and runs the dP / dS / dQ chain for each of its heads.
 *
 * @param heads_per_group  Q heads per K/V head; candidates are its divisors.
 * @param group_pairs      light/heavy pairs when a whole group is one item: batch * kv_heads * (St / 2).
 */
template <typename Fits>
uint32_t pick_heads_per_item(
    uint32_t heads_per_group,
    uint64_t group_pairs,
    uint32_t St,
    uint32_t kWt,
    uint32_t vWt,
    uint32_t num_cores,
    Fits&& fits) {
    constexpr double kUsPerTileRead = 0.37;
    constexpr double kUsPerHead = 2.15;
    const double kv_tiles = static_cast<double>(kWt + vWt);
    uint32_t best = 1U;
    double best_cost = std::numeric_limits<double>::max();
    for (uint32_t d = 1U; d <= heads_per_group; ++d) {
        if (heads_per_group % d != 0U || (d > 1U && !fits(d))) {
            continue;
        }
        const uint64_t pairs = group_pairs * (heads_per_group / d);
        const double dram_us = static_cast<double>(pairs) * St * kv_tiles * kBf16TileBytes / kDramBytesPerUs;
        const double compute_us =
            busiest_core_pairs(pairs, num_cores) * St * (kUsPerTileRead * kv_tiles + d * kUsPerHead);
        const double cost = std::max(dram_us, compute_us);
        if (cost < best_cost) {
            best_cost = cost;
            best = d;
        }
    }
    return best;
}

// A K/V row count the dK/dV pairing can use: it divides St and leaves an even number of items per sequence.
constexpr bool valid_kv_rows_per_item(uint32_t rows, uint32_t St) {
    return rows >= 1U && St % rows == 0U && (St / rows) % 2U == 0U;
}

/**
 * dK/dV: an item step reads one Q / dO / lse / u row of one head and runs P, dP, dS, dV and dK for each of its K/V
 * rows. Candidates are powers of two up to 8.
 *
 * @param row_pairs  light/heavy pairs with one K/V row per item: batch * kv_heads * (St / 2).
 */
template <typename Fits>
uint32_t pick_kv_rows_per_item(
    uint32_t St,
    uint64_t row_pairs,
    uint32_t heads_per_group,
    uint32_t qWt,
    uint32_t vWt,
    uint32_t num_cores,
    Fits&& fits) {
    constexpr uint32_t kMaxRows = 8U;
    constexpr double kUsPerTileRead = 0.22;
    constexpr double kUsPerRowBase = 2.25;
    constexpr double kUsPerRowPerTile = 0.044;
    const double q_tiles = static_cast<double>(qWt + vWt);
    const double step_bytes = q_tiles * kBf16TileBytes + 2.0 * kFp32TileBytes;  // Q, dO, lse, u
    const double steps_per_pair = static_cast<double>(heads_per_group) * St;
    uint32_t best = 1U;
    double best_cost = std::numeric_limits<double>::max();
    for (uint32_t r = 1U; r <= kMaxRows; r *= 2U) {
        if (!valid_kv_rows_per_item(r, St) || (r > 1U && !fits(r))) {
            continue;
        }
        const uint64_t pairs = row_pairs / r;
        const double dram_us = static_cast<double>(pairs) * steps_per_pair * step_bytes / kDramBytesPerUs;
        const double compute_us = busiest_core_pairs(pairs, num_cores) * steps_per_pair *
                                  (kUsPerTileRead * q_tiles + r * (kUsPerRowBase + kUsPerRowPerTile * q_tiles));
        const double cost = std::max(dram_us, compute_us);
        if (cost < best_cost) {
            best_cost = cost;
            best = r;
        }
    }
    return best;
}

}  // namespace ttml::metal::sdpa_bw_grouping
