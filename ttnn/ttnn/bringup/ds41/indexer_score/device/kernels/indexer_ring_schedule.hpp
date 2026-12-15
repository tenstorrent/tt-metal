// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace indexer_ring_schedule {

// Pure host/device iterator over one lane's K units, in arrival order (wave, then unit, then shard of the
// wave). The shard order is shared by every core; only lane = block + column * num_blocks is per-core.
// Geometry is compile-time constant in kernels, without specializing on core/rank.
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

// The writer's maxima scratch: a sender stages up to a unit's k_tiles entries of 32 row maxima (64 bytes each), a slice
// core two stages of block_max_stage_rows row-major rows of its slice (the slot's entry-major rows, turned).
constexpr uint32_t block_max_stage_rows = 8;
constexpr uint32_t block_max_scratch_bytes(uint32_t k_tiles, uint32_t slice_entries) {
    const uint32_t staged = k_tiles * 32 * sizeof(uint16_t);
    const uint32_t stages = 2 * block_max_stage_rows * slice_entries * sizeof(uint16_t);
    return staged > stages ? staged : stages;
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

// Items (shard units) in one wave. band_count() and Iterator::next() both size waves with this, so the host's
// band count always matches what the kernels iterate.
constexpr uint32_t wave_items(const Geometry& g, uint32_t wave) {
    return g.units_per_shard * wave_shape(g, wave).shards;
}

constexpr uint32_t band_count(const Geometry& g, uint32_t lane) {
    const uint32_t wave_count = g.ring_size / 2 + 1;
    const uint32_t lane_count = g.num_blocks * g.cols;
    uint32_t count = 0, base = 0;
    for (uint32_t wave = 0; wave < wave_count; ++wave) {
        const uint32_t n = wave_items(g, wave);
        const uint32_t start = (lane + lane_count - base % lane_count) % lane_count;
        if (start < n) {
            count += 1 + (n - 1 - start) / lane_count;
        }
        base += n;
    }
    return count;
}

class Iterator {
public:
    constexpr Iterator(Geometry geometry, uint32_t lane) : geometry_(geometry), lane_(lane), idx_(lane) {}

    // Returns false at exhaustion, including empty lanes. get_shard indexes the
    // ring-arrival order after mapping transport ranks to tensor ranks.
    template <typename GetShard>
    constexpr bool next(GetShard get_shard, uint32_t& physical_start) {
        const uint32_t wave_count = geometry_.ring_size / 2 + 1;
        const uint32_t lane_count = geometry_.num_blocks * geometry_.cols;
        while (wave_ < wave_count) {
            const WaveShape shape = wave_shape(geometry_, wave_);
            const uint32_t n = wave_items(geometry_, wave_);
            if (idx_ < n) {
                const uint32_t unit = idx_ / shape.shards;
                const uint32_t member = idx_ % shape.shards;
                physical_start =
                    get_shard(shape.first_shard + member) * geometry_.tiles_per_shard + unit * geometry_.tiles_per_unit;
                idx_ += lane_count;
                return true;
            }
            base_ += n;
            ++wave_;
            idx_ = (lane_ + lane_count - base_ % lane_count) % lane_count;
        }
        return false;
    }

private:
    Geometry geometry_;
    uint32_t lane_;
    uint32_t idx_;
    uint32_t base_ = 0;
    uint32_t wave_ = 0;
};

template <uint32_t RingSize, uint32_t KTiles, uint32_t UnitTiles, uint32_t Blocks, uint32_t Cols>
constexpr Iterator for_lane(uint32_t lane) {
    constexpr uint32_t shard_tiles = KTiles / RingSize;
    return Iterator({RingSize, (shard_tiles + UnitTiles - 1) / UnitTiles, shard_tiles, UnitTiles, Blocks, Cols}, lane);
}

}  // namespace indexer_ring_schedule
