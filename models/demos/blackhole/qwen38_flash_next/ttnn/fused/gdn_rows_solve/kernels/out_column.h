// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The out-projection on the cores that made the gated rows (gdn_rows_solve.LaneOut): each of the first COLUMNS of them
// multiplies the ITEMS gated tiles, which the hub multicasts into the stage, by one column of the weight.  The weight
// must not queue ahead of what the rows wait for: every core tells the hub when its own reads are in, and the hub lets
// the columns go once all have. Runtime args, behind the including kernel's own: the reader's 0 weight address, 1
// column, 2-3 the hub's NoC (x, y), 4-5 its count of cores with their reads in and calls; the writer's 0 partial's
// address, 1 column, 2-3 the hub's landed count and calls.  The compute kernel is told whether it has a column.
#pragma once

#include <cstdint>

#if !defined(COMPILE_FOR_TRISC)
#include "../../kernels/started.h"
#endif
#include "solve.h"

namespace out_column {

constexpr uint32_t CB_IN = 40, CB_WEIGHT = 41, CB_OUT = 42;
constexpr uint32_t K_TILES = gdn_solve::ITEMS, COLUMNS = 80, BANK_COLUMNS = 10, NONE = 0xFFFF;
constexpr uint32_t TILE_BF8 = 1088, TRID = 7;

#if defined(COMPILE_FOR_TRISC)
ALWI void multiply() {
    cb_wait_front(CB_IN, K_TILES);
    cb_wait_front(CB_WEIGHT, K_TILES);
    reconfig_full_operand<SrcOrder::Reverse>(CB_IN, CB_WEIGHT);
    matmul_block_init(CB_IN, CB_WEIGHT, 0, 1, 1, 1);
    tile_regs_acquire();
    matmul_block_k(CB_IN, CB_WEIGHT, 0, 0, 0, 0, 1, 1, 1, K_TILES, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format<true>(CB_OUT);
    cb_reserve_back(CB_OUT, 1);
    pack_tile(0, CB_OUT);
    cb_push_back(CB_OUT, 1);
    tile_regs_release();
    cb_pop_front(CB_WEIGHT, K_TILES);
    cb_pop_front(CB_IN, K_TILES);
}
#else
// The reader's part, `arg(i)` its arguments above: this core's own reads are in.
template <typename Arg>
FORCE_INLINE void own_reads_done(Arg arg) {
    noc_semaphore_inc(get_noc_addr(arg(2), arg(3), arg(4)), 1);
}

template <typename Arg>
FORCE_INLINE void request(Arg arg) {
    const uint32_t weight = arg(0), column = arg(1);
    if (column == NONE) {
        return;
    }
    fused_started::Started{arg(4), arg(5)}.begin_and_wait(1);
    cb_reserve_back(CB_WEIGHT, K_TILES);
    const uint32_t to = get_write_ptr(CB_WEIGHT), bank = column / BANK_COLUMNS, at = column % BANK_COLUMNS;
    noc_async_read_set_trid(TRID);
    for (uint32_t k = 0; k < K_TILES; ++k) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, weight + (k * BANK_COLUMNS + at) * TILE_BF8),
            to + k * TILE_BF8,
            TILE_BF8);
    }
    noc_async_read_set_trid(0);
}

FORCE_INLINE void arrive(uint32_t column) {
    if (column != NONE) {
        noc_async_read_barrier_with_trid(TRID);
        cb_push_back(CB_WEIGHT, K_TILES);
    }
}

template <typename Packed>
FORCE_INLINE void write(const Packed& packed, uint32_t column, uint32_t landed, uint32_t calls) {
    constexpr uint32_t slice = COLUMNS / 4;  // a page of the partial is a chip's slice
    if (column == NONE) {
        return;
    }
    fused_started::Started{landed, calls}.begin_and_wait(1);
    cb_reserve_back(CB_IN, K_TILES);
    cb_push_back(CB_IN, K_TILES);
    cb_wait_front(CB_OUT, 1);
    noc_async_write(
        get_read_ptr(CB_OUT),
        packed.get_noc_addr(column / slice, column % slice * gdn_solve::STAGE16),
        gdn_solve::STAGE16);
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, 1);
}
#endif

}  // namespace out_column
