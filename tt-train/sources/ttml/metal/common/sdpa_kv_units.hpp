// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/sdpa_range_args.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal {

// dK/dV under tile ranges: the work of a key row is (its visited query tiles) x (query heads of its group). A unit is a
// block of consecutive key rows and a range of query heads. The blocks are single rows unless the rows outnumber the
// units the cores' runtime arguments hold (kv_row_blocks). A block holding more than a core's even share is split into
// 2 or 4 equal query head ranges while the unit budget allows, and the units go to cores longest first, each to the
// least loaded core (LPT). When any block is split, a unit writes its fp32 partial dK/dV to its slot (zeros to the
// slots of the pieces it covers beyond its first) and sdpa_bw sums the slots, so one key row's work does not bound the
// op's time.
inline constexpr uint32_t kMaxUnitsPerCore = 40U;
static_assert(
    sdpa_range_args::kKVReaderFixedArgs + sdpa_range_args::kKVReaderUnitArgs * kMaxUnitsPerCore <=
    tt::tt_metal::max_runtime_args);

struct KVUnit {
    uint32_t row;   // first key row (global: batch, KV head, key tile)
    uint32_t rows;  // consecutive key rows; they share the query tile ranges, the union of theirs
    uint32_t h0;    // query heads [h0, h1) of the rows' group
    uint32_t h1;
    std::array<uint32_t, 4> ranges;
    uint32_t q_tiles;
};

// The key rows and cores the units cover. The rows are num_rows / Kt sequences (batch and KV head) of Kt key tiles.
struct KVUnitShape {
    uint32_t num_rows;
    uint32_t Kt;
    uint32_t St;
    uint32_t heads_per_group;
    uint32_t num_cores;
};

// The most pieces a block may be split into: a power of two dividing heads_per_group, at most 4.
inline uint32_t max_kv_partial_slots(uint32_t heads_per_group) {
    uint32_t slots = 1U;
    while (slots < 4U && heads_per_group % (2U * slots) == 0U) {
        slots *= 2U;
    }
    return slots;
}

// Blocks of consecutive key rows, at most `capacity` of them: `rows_per_block` rows from the start of each
// `sequence_rows`-row sequence (the last block of a sequence may be shorter). Within a sequence when one block per
// sequence fits (a sequence is the Kt key rows of one batch and KV head), otherwise across sequences.
struct KVRowBlocks {
    uint32_t rows_per_block = 1U;
    uint32_t sequence_rows = 1U;
};

inline KVRowBlocks kv_row_blocks(uint32_t num_rows, uint32_t Kt, uint32_t capacity) {
    if (num_rows <= capacity) {
        return {1U, Kt};
    }
    const uint32_t num_sequences = num_rows / Kt;
    if (num_sequences > capacity) {
        return {tt::div_up(num_rows, capacity), num_rows};
    }
    uint32_t rows_per_block = tt::div_up(num_rows, capacity);
    while (num_sequences * tt::div_up(Kt, rows_per_block) > capacity) {
        ++rows_per_block;
    }
    return {rows_per_block, Kt};
}

// The row blocks (as units of all the group's query heads) and how many pieces each is split into.
struct KVBlocks {
    std::vector<KVUnit> blocks;
    std::vector<uint32_t> pieces;
};

inline KVBlocks split_kv_blocks(
    const std::vector<uint32_t>& query_tile_ranges, const KVUnitShape& shape, uint32_t max_slots) {
    const uint32_t heads = shape.heads_per_group;
    const uint32_t capacity = shape.num_cores * kMaxUnitsPerCore;
    const KVRowBlocks layout = kv_row_blocks(shape.num_rows, shape.Kt, capacity);
    KVBlocks out;
    uint64_t total = 0;
    for (uint32_t seq_start = 0; seq_start < shape.num_rows; seq_start += layout.sequence_rows) {
        for (uint32_t offset = 0; offset < layout.sequence_rows; offset += layout.rows_per_block) {
            const uint32_t row = seq_start + offset;
            const uint32_t rows = std::min(layout.rows_per_block, layout.sequence_rows - offset);
            const auto c = rows == 1U ? chunk_ranges(query_tile_ranges, row % shape.Kt, 1U)
                                      : union_chunk_ranges(query_tile_ranges, row, rows, shape.Kt, 1U, shape.St);
            const uint32_t q_tiles = range_length(c);
            out.blocks.push_back(KVUnit{row, rows, 0U, heads, c, q_tiles});
            total += (static_cast<uint64_t>(q_tiles) * heads + 1U) * rows;
        }
    }
    TT_FATAL(
        out.blocks.size() <= capacity, "SDPA backward KV: {} row blocks exceed {} units", out.blocks.size(), capacity);

    // Heaviest blocks first, within the units left over by the blocks.
    const uint64_t share = std::max<uint64_t>(1U, (total + shape.num_cores - 1U) / shape.num_cores);
    const auto work_of = [&](const KVUnit& b) { return static_cast<uint64_t>(b.q_tiles) * heads * b.rows; };
    std::vector<uint32_t> order(out.blocks.size());
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return work_of(out.blocks[a]) > work_of(out.blocks[b]);
    });
    out.pieces.assign(out.blocks.size(), 1U);
    uint64_t spare = capacity - out.blocks.size();
    for (const uint32_t b : order) {
        const uint64_t work = work_of(out.blocks[b]);
        while (out.pieces[b] < max_slots && work > share * out.pieces[b] && spare >= out.pieces[b]) {
            spare -= out.pieces[b];
            out.pieces[b] *= 2U;
        }
    }
    return out;
}

// The slots per KV head a call needs: the most pieces any block of any device is split into. With 1 the op writes the
// gradients directly.
inline uint32_t pick_kv_partial_slots(const DeviceTileRanges& query_tile_ranges, const KVUnitShape& shape) {
    const uint32_t max_slots = max_kv_partial_slots(shape.heads_per_group);
    uint32_t slots = 1U;
    for (const auto& ranges : query_tile_ranges) {
        const auto pieces = split_kv_blocks(ranges, shape, max_slots).pieces;
        slots = std::max(slots, *std::max_element(pieces.begin(), pieces.end()));
    }
    return slots;
}

// Each core's units.
inline std::vector<std::vector<KVUnit>> assign_kv_units(
    const std::vector<uint32_t>& query_tile_ranges, const KVUnitShape& shape, uint32_t slots) {
    const uint32_t heads = shape.heads_per_group;
    const auto [blocks, pieces] = split_kv_blocks(query_tile_ranges, shape, slots);
    std::vector<std::pair<uint64_t, KVUnit>> units;  // (work, unit)
    units.reserve(blocks.size());
    for (uint32_t b = 0; b < blocks.size(); ++b) {
        for (uint32_t i = 0; i < pieces[b]; ++i) {
            KVUnit u = blocks[b];
            u.h0 = i * heads / pieces[b];
            u.h1 = (i + 1U) * heads / pieces[b];
            units.emplace_back((static_cast<uint64_t>(u.q_tiles) * (u.h1 - u.h0) + 1U) * u.rows, u);
        }
    }
    std::stable_sort(units.begin(), units.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    // At most num_cores * kMaxUnitsPerCore units, so the least loaded core with room always exists.
    std::vector<std::vector<KVUnit>> per_core(shape.num_cores);
    std::vector<uint64_t> load(shape.num_cores, 0U);
    for (const auto& [work, u] : units) {
        uint32_t best = shape.num_cores;
        for (uint32_t c = 0; c < shape.num_cores; ++c) {
            if (per_core[c].size() < kMaxUnitsPerCore && (best == shape.num_cores || load[c] < load[best])) {
                best = c;
            }
        }
        TT_FATAL(
            best < shape.num_cores, "SDPA backward KV: {} units do not fit {} cores", units.size(), shape.num_cores);
        per_core[best].push_back(u);
        load[best] += work;
    }
    return per_core;
}

// Each core's unit arguments and unit counts (sdpa_range_args.hpp). Args is a vector on a program cache miss and the
// program's RuntimeArgsData on a hit; both hold kMaxUnitsPerCore units, so a hit can assign any number.
template <typename Args>
void write_kv_unit_args(const std::vector<KVUnit>& units, Args& reader, Args& compute, Args& writer) {
    using namespace sdpa_range_args;
    const auto count = static_cast<uint32_t>(units.size());
    reader[kKVReaderUnitCountIdx] = count;
    compute[kKVComputeUnitCountIdx] = count;
    writer[kKVWriterUnitCountIdx] = count;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& u = units[i];
        const uint32_t rb = kKVReaderFixedArgs + kKVReaderUnitArgs * i;
        reader[rb] = u.row;
        reader[rb + 1U] = u.rows;
        reader[rb + 2U] = u.h0;
        reader[rb + 3U] = u.h1;
        for (uint32_t k = 0; k < kValuesPerRow; ++k) {
            reader[rb + 4U + k] = u.ranges[k];
        }
        const uint32_t cb = kKVComputeFixedArgs + kKVComputeUnitArgs * i;
        compute[cb] = u.h0;
        compute[cb + 1U] = u.h1;
        compute[cb + 2U] = u.q_tiles;
        compute[cb + 3U] = u.rows;
        const uint32_t wb = kKVWriterFixedArgs + kKVWriterUnitArgs * i;
        writer[wb] = u.row;
        writer[wb + 1U] = u.rows;
        writer[wb + 2U] = u.h0;
        writer[wb + 3U] = u.h1;
    }
}

}  // namespace ttml::metal
