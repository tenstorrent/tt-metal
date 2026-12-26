// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weights of a boundary program (gr_span with a projection), read by the program before it while that one leaves the
// DRAM banks idle: as many blocks as it finds time for, then their number behind the last block's place.  The boundary
// program's own readers read the others.  Two kinds of worker: the projection's, blocks in mm_reader.cpp's order
// (GDN_W_HELD); and gr_span's, a run of its tiles from each bank (GR_SPAN_HELD). Defines: WEIGHT_AHEAD_BANK (the
// projection weight's columns a bank), WEIGHT_AHEAD_CHUNKS x WEIGHT_AHEAD_NC (a worker's).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace weight_ahead {

constexpr uint32_t K_TILES = 80, KB = 8, TILE_BYTES = 1088;
constexpr uint32_t BANK = WEIGHT_AHEAD_BANK, CHUNKS = WEIGHT_AHEAD_CHUNKS, NC = WEIGHT_AHEAD_NC;
constexpr uint32_t K_BLOCKS = K_TILES / KB, BLOCKS = CHUNKS * K_BLOCKS, BLOCK_BYTES = KB * NC * TILE_BYTES;
constexpr uint32_t EVERY_BANK = 0xFF, BANKS = 8, RUN_BYTES = 11 * TILE_BYTES;  // gr_span.h BANK_RUN

// `from`: the worker's first column in `bank`, or with EVERY_BANK its run's address in each; `to`: the region.  No
// block is started once stop() holds.  No other read of this RISC may be under way.
template <typename Stop>
FORCE_INLINE void load(uint32_t bank, uint32_t from, uint32_t to, Stop&& stop) {
    uint32_t j = 0;
    if (bank == EVERY_BANK) {
        for (; j < BANKS && !stop(); ++j) {
            noc_async_read(get_noc_addr_from_bank_id<true>(j, from), to + j * RUN_BYTES, RUN_BYTES);
            noc_async_read_barrier();
        }
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to + BANKS * RUN_BYTES)[0] = j;
        return;
    }
    for (; j < BLOCKS && !stop(); ++j) {
        const uint32_t c = j / K_BLOCKS, k = j % K_BLOCKS * KB;
        for (uint32_t i = 0; i < KB; ++i) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, from + ((k + i) * BANK + c * NC) * TILE_BYTES),
                to + (j * KB + i) * NC * TILE_BYTES,
                NC * TILE_BYTES);
        }
        noc_async_read_barrier();
    }
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to + BLOCKS * BLOCK_BYTES)[0] = j;
}

}  // namespace weight_ahead
