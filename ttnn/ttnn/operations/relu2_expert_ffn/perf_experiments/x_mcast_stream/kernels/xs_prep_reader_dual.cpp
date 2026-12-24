// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prep core reader (NCRISC / NoC0) for the DUAL variants: the op's row-major x reads (as xs_prep_reader.cpp)
// interleaved with multicasting the SECOND half of each owned tilized block on NoC0 (the writer sends the first
// half on NoC1 at the same time). Order: read 0, read 1, [send 0, read 2], [send 1, read 3], ...
// The writer owns cb_x_tilized (wait/pop); this kernel gets the block address through SEM_HALF_SRC.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "xs_common.hpp"
#include "xs_raw_common.hpp"

using namespace xs;
using namespace xsr;

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    Table table;
    table.load();
    const uint32_t q = get_arg_val<uint32_t>(0);
    const uint32_t rx0 = get_arg_val<uint32_t>(1), ry0 = get_arg_val<uint32_t>(2);
    const uint32_t rx1 = get_arg_val<uint32_t>(3), ry1 = get_arg_val<uint32_t>(4);
    const uint32_t sx = noc_index == 0 ? rx0 : rx1, sy = noc_index == 0 ? ry0 : ry1;
    const uint32_t ex = noc_index == 0 ? rx1 : rx0, ey = noc_index == 0 ? ry1 : ry0;
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), ROW_BYTES);
    CircularBuffer cb_x_rm(cb_x_rm_id);
    CircularBuffer cb_x(cb_x_id);
    const uint32_t x_landing_base = cb_x.get_write_ptr();
    const uint32_t xblk_bytes = XBLK * get_tile_size(cb_x_id);
    const uint32_t half = xblk_bytes / 2;
    volatile tt_l1_ptr uint32_t* half_go = sem_ptr(SEM_HALF_GO);
    volatile tt_l1_ptr uint32_t* half_done = sem_ptr(SEM_HALF_DONE);
    const uint32_t src_l1 = get_semaphore(SEM_SRC_R);
    volatile tt_l1_ptr uint32_t* src = sem_ptr(SEM_SRC_R);
    const uint32_t n_rounds = table.rounds();

    // owned rounds' (row0, m_t, b), in order
    uint32_t own_row0[64], own_mt[64], own_b[64], own_t[64];
    uint32_t n_own = 0, round = 0;
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        const uint32_t m_e = table.row_tiles(e);
        for (uint32_t c = 0; c < table.chunks(e); ++c) {
            const uint32_t m_left = m_e - c * M_BLK;
            for (uint32_t b = 0; b < NKB; ++b, ++round) {
                if (round % N_PREP == q) {
                    own_row0[n_own] = table.off[e] + c * M_BLK * TILE_ROWS;
                    own_mt[n_own] = m_left < M_BLK ? m_left : M_BLK;
                    own_b[n_own] = b;
                    own_t[n_own] = round;
                    ++n_own;
                }
            }
        }
    }
    auto read_block = [&](uint32_t i) {
        cb_x_rm.reserve_back(XBLK);
        const uint32_t l1 = cb_x_rm.get_write_ptr();
        for (uint32_t r = 0; r < own_mt[i] * TILE_ROWS; ++r) {
            noc_async_read(x_acc.get_noc_addr(own_row0[i] + r, own_b[i] * SEG_BYTES), l1 + r * SEG_BYTES, SEG_BYTES);
        }
        noc_async_read_barrier();
        cb_x_rm.push_back(XBLK);
    };
    auto send_half = [&](uint32_t k) {
        noc_semaphore_wait_min(half_go, k + 1);
        const uint32_t t = own_t[k];
        const uint32_t slot = t % X_DEPTH;
        // the writer has wait_front'ed this block (address in SEM_HALF_SRC) and does not pop it before SEM_HALF_DONE
        noc_async_write_multicast(
            *sem_ptr(SEM_HALF_SRC) + half,
            get_noc_multicast_addr(sx, sy, ex, ey, x_landing_base + slot * xblk_bytes + half),
            half,
            NDEST,
            /*linked=*/true);  // path held until the flag multicast below (as the helper's Flag mode)
        *src = t / X_DEPTH + 1;
        noc_semaphore_set_multicast(
            src_l1, get_noc_multicast_addr(sx, sy, ex, ey, get_semaphore(SEM_RDY0 + slot)), NDEST, false);
        noc_async_writes_flushed();
        *half_done = k + 1;
    };
    constexpr uint32_t AHEAD = 2;  // cb_x_rm depth
    for (uint32_t i = 0; i < n_own && i < AHEAD; ++i) {
        read_block(i);
    }
    for (uint32_t k = 0; k < n_own; ++k) {
        send_half(k);
        if (k + AHEAD < n_own) {
            read_block(k + AHEAD);
        }
    }
    noc_async_write_barrier();
}
