// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bank_run_order.hpp"

// r1_bank_run_writes: one group of a full-row block (one tile-row, or a pair when K = 8), packed in
// bank-run order (see the untilize compute), written as one NoC write per bank run.
//
// Stage position q of the group holds row R = 8m + j at q = 8K (m / K) + K j + (m % K), so for each run
// block `blk` (32 T / 8K of them) and bank offset j < 8 the stage rows [8K blk + K j, 8K blk + K j + K)
// are rows r0 + 8i (r0 = 8K blk + j, i < K): output pages r0 + 8i of the group, K consecutive slots of
// one DRAM bank. A stage row is exactly one aligned page (host: full-row
// blocks of a DRAM output, whose page alignment is 64 B), so the run is one contiguous write of
// K * aligned_page bytes, the slots' alignment gaps included (the output buffer's own memory).
// A partial last tile-row (live rows < 32, the last tile-row of an image with H % 32 != 0) writes only
// each run's live prefix: rows r0 + 8i < rows_live.
// Issue: a full group whose run fits one NoC packet goes through the row_issue bank cursor and the
// stateful write command (only the coordinate and addresses change per run, counters bumped once);
// anything else (wide rows, partial tile-rows) takes noc_async_write per run.

namespace g6_to_layout::bank_runs {

constexpr uint32_t BANKS = 8;
constexpr uint32_t TILE_ROWS = 32;

// T tile-rows of one group (T = 1, or 2 when K = 8), rows_live = 32 (T - 1) + the last tile-row's live
// rows, from stage address src.
template <uint32_t K, uint32_t T, typename Accessor>
FORCE_INLINE void write_group(
    const Accessor& out, uint32_t first_page, uint32_t rows_live, uint32_t src, uint32_t page_bytes, uint32_t rot) {
    static_assert((K == 2 || K == 4) ? T == 1 : (K == 8 && T == 2), "slots per run / tile-rows per group");
    static_assert(Accessor::is_dram && Accessor::DSpec::is_interleaved, "bank runs need an interleaved DRAM output");
    static_assert(NUM_DRAM_BANKS == BANKS, "bank-run order assumes 8 DRAM banks");
    constexpr uint32_t group_rows = BANKS * K;
    constexpr uint32_t blocks = T * TILE_ROWS / group_rows;
    const uint32_t run_bytes = K * page_bytes;
    const uint8_t noc = noc_index;
    // Runs leave in bank-offset order rot, rot + 1, ..., 7, 0, ..., rot - 1 (rot < 8: a per-core
    // rotation, so the grid's cores do not all open each run block on the same bank).
    if (rows_live == T * TILE_ROWS && run_bytes <= NOC_MAX_BURST_SIZE) {
        auto c = row_issue::cursor_at(out, first_page + rot, 0);
        noc_async_write_one_packet_set_state(c.noc_addr(noc), run_bytes, noc);
        for (uint32_t blk = 0; blk < blocks; ++blk) {
            const uint32_t blk_src = src + blk * group_rows * page_bytes;
            uint32_t j = rot;
            for (uint32_t n = 0; n < BANKS; ++n) {
                const uint32_t xy = c.xy(noc);
                const uint32_t dst = c.local();
                while (!noc_cmd_buf_ready(noc, write_cmd_buf));
                NOC_CMD_BUF_WRITE_REG(noc, write_cmd_buf, NOC_RET_ADDR_COORDINATE, xy);
                ncrisc_noc_write_with_state<noc_mode, false, row_issue::per_row_counter, true, true>(
                    noc, write_cmd_buf, blk_src + j * run_bytes, dst);
                c.step();
                if (++j == BANKS) {
                    // Page base + 8 -> page base: same bank, one slot back.
                    j = 0;
                    c.slot -= c.aligned_page;
                }
            }
            // Back at page base + rot; the next run block's base is 8K pages (K slots of each bank) on.
            c.slot += K * c.aligned_page;
        }
        if constexpr (!row_issue::per_row_counter) {
            noc_nonposted_writes_num_issued[noc] += blocks * BANKS;
            noc_nonposted_writes_acked[noc] += blocks * BANKS;
        }
        return;
    }
    for (uint32_t blk = 0; blk < blocks; ++blk) {
        uint32_t j = rot;
        for (uint32_t n = 0; n < BANKS; ++n) {
            const uint32_t r0 = group_rows * blk + j;
            if (r0 < rows_live) {
                const uint32_t slots = min_u32(K, (rows_live - r0 + BANKS - 1) / BANKS);
                noc_async_write(
                    src + (group_rows * blk + K * j) * page_bytes,
                    out.get_noc_addr(first_page + r0, 0),
                    slots * page_bytes);
            }
            j = (j + 1) & (BANKS - 1);
        }
    }
}

}  // namespace g6_to_layout::bank_runs
