// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weights of a boundary program (gr_span with a projection), read by the program before it while that one leaves the
// DRAM banks idle: as many blocks as it finds time for, then their number at WEIGHT_AHEAD_COUNT.  The boundary
// program's own readers read the others.  Two kinds of worker: the projection's, blocks in mm_reader.cpp's order
// (GDN_W_HELD); and gr_span's, a run of its tiles from each bank (GR_SPAN_HELD). Defines: WEIGHT_AHEAD_BANK (the
// projection weight's columns a bank), WEIGHT_AHEAD_CHUNKS x WEIGHT_AHEAD_NC (a worker's), WEIGHT_AHEAD_BLOCKS (those
// that the region has room for).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/bulk_read.h"

namespace weight_ahead {

constexpr uint32_t K_TILES = 80, KB = 8, TILE_BYTES = 1088;
constexpr uint32_t BANK = WEIGHT_AHEAD_BANK, NC = WEIGHT_AHEAD_NC;
constexpr uint32_t K_BLOCKS = K_TILES / KB, BLOCKS = WEIGHT_AHEAD_BLOCKS, BLOCK_BYTES = KB * NC * TILE_BYTES;
static_assert(BLOCKS <= WEIGHT_AHEAD_CHUNKS * K_BLOCKS);
constexpr uint32_t EVERY_BANK = 0xFF, BANKS = 8, RUN_BYTES = 11 * TILE_BYTES;  // gr_span.h BANK_RUN

// A worker's units, the blocks or gr_span's banks, come in order: the first ones by start(), as soon as the program
// begins and the DRAM banks have little to do, the others by load().
constexpr uint32_t TRID = 15;  // of the reads that start() leaves under way

// `blocks` blocks as units of this kind of worker.
constexpr uint32_t units(uint32_t bank, uint32_t blocks) {
    return blocks >= BLOCKS     ? (bank == EVERY_BANK ? BANKS : BLOCKS)
           : bank == EVERY_BANK ? blocks * BANKS / BLOCKS
                                : blocks;
}

// Asks for unit j.  `from`: the worker's first column in `bank`, or with EVERY_BANK its run's address in each; `to`:
// the region.
FORCE_INLINE void ask(uint32_t bank, uint32_t from, uint32_t to, uint32_t j) {
    if (bank == EVERY_BANK) {
        bulk_read(get_noc_addr_from_bank_id<true>(j, from), to + j * RUN_BYTES, RUN_BYTES);
        return;
    }
    const uint32_t c = j / K_BLOCKS, k = j % K_BLOCKS * KB;
    for (uint32_t i = 0; i < KB; ++i) {
        bulk_read(
            get_noc_addr_from_bank_id<true>(bank, from + ((k + i) * BANK + c * NC) * TILE_BYTES),
            to + (j * KB + i) * NC * TILE_BYTES,
            NC * TILE_BYTES);
    }
}

// The units of the first `blocks` blocks, not awaited.
FORCE_INLINE void start(uint32_t bank, uint32_t from, uint32_t to, uint32_t blocks) {
    noc_async_read_set_trid(TRID);
    for (uint32_t j = 0; j < units(bank, blocks); ++j) {
        ask(bank, from, to, j);
    }
    noc_async_read_set_trid(0);
}

// The units after those of `started` blocks, one after another; none is started once stop() holds.  No other read of
// this RISC may be under way but start()'s.
template <typename Stop>
FORCE_INLINE void load(uint32_t bank, uint32_t from, uint32_t to, uint32_t started, Stop&& stop) {
    uint32_t j = units(bank, started);
    for (; j < units(bank, BLOCKS) && !stop(); ++j) {
        ask(bank, from, to, j);
        noc_async_read_barrier();
    }
    noc_async_read_barrier_with_trid(TRID);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(WEIGHT_AHEAD_COUNT)[0] = j;
}

}  // namespace weight_ahead
