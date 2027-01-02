// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace indexer_ring_schedule {

// Column ports leave a rectangular scoring grid. For ports on the top row,
// turn the outer query groups sideways and keep the two middle columns
// upright. Both placements fit 110 scorers on a 12x10 worker grid.
struct Worker {
    uint32_t x;
    uint32_t y;
};

constexpr Worker worker(bool folded, uint32_t group_rows, uint32_t col, uint32_t row) {
    if (!folded) {
        return {col, row};
    }
    const uint32_t sideways_cols = 2 * group_rows - 1;
    if (col < sideways_cols) {
        return {row < group_rows ? row : row + 2, col + 1};
    }
    return {group_rows + col - sideways_cols, row};
}

// Split DRAM writes across the two NoCs by physical column. For either port
// placement, give the right side of each group to NoC0. Its reader must use
// NoC1 to keep linked multicasts separate from writes on the same worker.
constexpr bool reverse_nocs(bool folded, uint32_t group_rows, uint32_t col, uint32_t row) {
    const uint32_t x = worker(folded, group_rows, col, row).x;
    const uint32_t width = 2 * group_rows + 2;
    const uint32_t group_end = x < group_rows + 2 ? group_rows + 2 : width;
    return group_end - x <= width / 4;
}

// Pure host/device iterator over one lane's K units, in arrival order (wave, then unit, then shard of the
// wave). The shard order is shared by every core; only lane = block + column * num_blocks is per-core.
// A live prefix can reduce units_per_shard at replay time. Physical tile strides stay fixed.
struct Geometry {
    uint32_t ring_size;
    uint32_t units_per_shard;
    uint32_t tiles_per_shard;
    uint32_t tiles_per_unit;
    uint32_t num_blocks;
    uint32_t cols;
};

// Block maxima: each lane core of a q-group row assembles the maxima of one slice of the k-tiles (entries) of that
// row's queries, sent by every lane of the row, and writes it to DRAM in long runs. Slice l is entries
// [l * slice, (l + 1) * slice); a whole number of 16-byte NoC write-alignment words of bf16 entries, so a slice row
// starts at the same offset in that word in L1 and in its DRAM page.
// A slice holds the rows of at most two group phases: the slice core writes phase p out at the end of phase p + 1,
// and a lane waits for that before sending phase p + 2 into the same rows.
constexpr uint32_t block_max_slice_phases(uint32_t group_phases) { return group_phases < 2 ? group_phases : 2; }

// Compute pools a q-row's block maxima into block_max_pooled_tiles(k_tiles) tiles (block_maxima_pool.hpp): k-tile c
// takes rows_per_k_tile DEST rows, row 8c holding the maxima of query rows 0-15 and row 8c + 4 those of rows 16-31,
// so query row r's maximum of k-tile c is datum block_max_datum(c, r) of the q-row's tiles.
constexpr uint32_t block_max_rows_per_k_tile = 8;
constexpr uint32_t block_max_k_tiles_per_tile = 64 / block_max_rows_per_k_tile;
constexpr uint32_t block_max_pooled_tiles(uint32_t k_tiles) {
    return (k_tiles + block_max_k_tiles_per_tile - 1) / block_max_k_tiles_per_tile;
}
constexpr uint32_t block_max_datum(uint32_t k_tile, uint32_t row) {
    return (k_tile * block_max_rows_per_k_tile + (row / 16) * 4) * 16 + row % 16;
}

constexpr uint32_t block_max_slice_entries(uint32_t k_tiles, uint32_t lanes) {
    constexpr uint32_t entries_per_word = 16 / sizeof(uint16_t);
    const uint32_t per_lane = (k_tiles + lanes - 1) / lanes;
    return (per_lane + entries_per_word - 1) / entries_per_word * entries_per_word;
}

// Global round-robin over arrival order: every (wave, unit, shard-of-wave) item gets one running index and
// lane l takes the items whose index is l mod lane_count. Each wave starts where the previous one stopped, so
// the lanes share the remainders of all waves and the busiest lane carries ceil(items / lanes) units. Restarting
// at lane 0 every wave instead piled each wave's remainder onto the same lanes.
// Wave 0 is the local shard; wave w > 0 is the pair of shards 2w-1 and 2w, or only 2w-1 when it is the last shard.
struct WaveShape {
    uint32_t first_shard;
    uint32_t shards;
};

constexpr WaveShape wave_shape(const Geometry& g, uint32_t wave) {
    const uint32_t first_shard = wave == 0 ? 0 : 2 * wave - 1;
    return {first_shard, wave == 0 || first_shard + 1 == g.ring_size ? 1u : 2u};
}

// The round robin continues across wave boundaries. Count the assignments once
// over the whole ring, including one extra band for the first remainder lanes.
constexpr uint32_t band_count(const Geometry& g, uint32_t lane) {
    const uint32_t lanes = g.num_blocks * g.cols;
    const uint32_t items = g.ring_size * g.units_per_shard;
    return items / lanes + (lane < items % lanes);
}

class Iterator {
public:
    constexpr Iterator(Geometry geometry, uint32_t lane) : geometry_(geometry), idx_(lane) {}

    constexpr uint32_t wave() const { return wave_; }
    constexpr uint32_t ring_direction() const { return ring_direction_; }

    // Returns false at exhaustion, including empty lanes. get_shard indexes the
    // ring-arrival order after mapping transport ranks to tensor ranks.
    template <uint32_t Rings = 1, typename GetShard>
    constexpr bool next(GetShard get_shard, uint32_t& physical_start) {
        const uint32_t wave_count = geometry_.ring_size / 2 + 1;
        const uint32_t lane_count = geometry_.num_blocks * geometry_.cols;
        while (wave_ < wave_count) {
            const WaveShape shape = wave_shape(geometry_, wave_);
            const uint32_t n = geometry_.units_per_shard * shape.shards;
            if (idx_ < n) {
                const uint32_t unit = idx_ / shape.shards;
                const uint32_t member = idx_ % shape.shards;
                // The consumer's K unit is the gather's band. Each byte of the arrival word
                // is the source rank in that cycle's order, shared by reader, compute and writer.
                const uint32_t order = get_shard(shape.first_shard + member);
                const uint32_t ring = unit % Rings;
                ring_direction_ = 2 * ring + member;
                const uint32_t shard = Rings == 1 ? order : (order >> (8 * ring)) & 0xff;
                physical_start = shard * geometry_.tiles_per_shard + unit * geometry_.tiles_per_unit;
                idx_ += lane_count;
                return true;
            }
            // Carry the distance to the next assigned item into the next wave.
            idx_ -= n;
            ++wave_;
        }
        return false;
    }

private:
    Geometry geometry_;
    uint32_t idx_;
    uint32_t wave_ = 0;
    uint32_t ring_direction_ = 0;
};

}  // namespace indexer_ring_schedule
