// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Marker emission shared by the tile-wide counter captures: each supplies its ids, its values and the reserved words.

#pragma once

#include "internal/profiler/ts_data_marker.hpp"

namespace kernel_profiler {

// One header marker and one marker per pair of values behind one room check and one timestamp; an odd last pair has 0
// in its high half. value(i) is read as its pair is written.
template <typename Value>
inline __attribute__((always_inline)) void emit_tile_counter_markers(
    uint32_t reserved_words,
    uint32_t header_id,
    uint32_t pair_id_base,
    uint32_t noc_count,
    uint32_t option,
    uint32_t total,
    Value value) {
    // Skip when the profiler marked this iteration done (invalid launch or already finished). Accumulate mode never
    // clears that mark after the first launch.
    if ((!DO_ACCUMULATE && get_profiler_zone_invalid()) || !bufferHasRoom(reserved_words - 1)) {
        return;
    }
    const TsDataStamp stamp = ts_data_stamp();
    uint32_t w = wIndex;
    put_ts_data(w, stamp, header_id, noc_count, option);
    for (uint32_t k = 0; k < (total + 1) / 2; k++) {
        const uint32_t lo = value(2 * k);
        const uint32_t hi = 2 * k + 1 < total ? value(2 * k + 1) : 0;
        put_ts_data(w, stamp, pair_id_base + k, hi, lo);
    }
    wIndex = w;
}

}  // namespace kernel_profiler
