// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dynamic NoC split of the core's LAST block's output drain (Perf 2 tournament, perf_experiments/final_drain).
//
// Replaces tail_split.hpp's static cut (the reader NoC0 TAIL_NC_PCT %, the writer NoC1 the rest of every row, in
// per-batch LOCKSTEP) wherever the output rows are contiguous (GM_OUT_STRIDE == 1; the R1b bank-local stride keeps
// the static split, which carries its own per-bank NoC choice). Measured on the focus (2304 x 6144 x 9216, 108 cores):
// during the chip-wide final burst one of a core's two NoCs is starved and the other free, by position (bottom-right
// cores: NoC1 busy 50 us for 66 tiles, NoC0 3.5 us for 30; top-left the reverse); the lockstep made the free NoC wait
// for the starved one every batch, so the corner cores ended ~30 us after the others.
//
// The writer (the output CB's only consumer) is a non-blocking dispatcher. The tail is cut into units (batch b,
// positions [p0, p1) of every row of the batch; TAIL_DYN_UNIT tiles per row). In release order each unit goes to the
// writer itself when its NoC1 is draining (at most one unit of its writes not yet sent), else to the reader's queue
// when it has room (TAIL_DYN_Q entries of two L1 words: the batch's L1 address and the unit). The writer issues its
// own unit ONE TILE PER LOOP and only while its write command buffer is ready, so a starved NoC1 never holds the
// dispatch. The reader keeps up to TAIL_DYN_Q units in flight, retiring them by the NIU's sent counter. Batches are
// popped in order once all their units left L1. A STOP entry ends the reader. Each tile is written exactly once, by
// one RISC, from the same L1 slot as before: the output bytes are identical.
//
// Measured (focus, with the eager last-block copy): 971.0 -> 960.9 us; per-core end times 937..971 -> 945..962 us;
// 4096 x 1536 x 5120 -3.3 %, VAE QKV bias -1.5 %, img 2048 -0.8 %; R1b shapes (static fallback) flat.
//
// RAW NoC state (no dataflow API offers it): the dispatcher must test "has this write left L1" and "can a write be
// issued now" WITHOUT blocking -- noc_async_writes_flushed() blocks, which would stall the dispatcher on a starved
// NoC. It reads noc_cmd_buf_ready(write_cmd_buf), the NIU's NIU_MST_NONPOSTED_WR_REQ_SENT counter and the software
// noc_nonposted_writes_num_issued count (the same pair noc_async_writes_flushed compares). Assumes dedicated NoCs
// (NOC_MODE 0, each RISC on its own NoC), as this op's kernels are built.
//
// Contract: queue words are program semaphores (zero-initialized), ids TAIL_SEM_Q0 .. TAIL_SEM_Q0 + 2 * Q - 1, plus
// tail_split's POST / DONE words; the writer calls writer_tail for the last block, the reader reader_tail after its
// walk.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#if TAIL_SPLIT_MODE != 0 && defined(TAIL_SEM_Q0)
#ifndef TAIL_DYN_UNIT
#error "TAIL_DYN_UNIT comes from the host with TAIL_SEM_Q0"
#endif
#ifndef TAIL_DYN_Q
#error "TAIL_DYN_Q comes from the host with TAIL_SEM_Q0"
#endif
namespace tail_dyn {
constexpr uint32_t STOP = 0xFFFFFFFFu;
constexpr uint32_t UNIT = TAIL_DYN_UNIT;
constexpr uint32_t Q = TAIL_DYN_Q;

FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE uint32_t rd(uint32_t addr) {
    invalidate_l1_cache();
    return *word(addr);
}
FORCE_INLINE uint32_t entry_addr(uint32_t e) { return get_semaphore(TAIL_SEM_Q0 + 2 * e); }
FORCE_INLINE uint32_t entry_desc(uint32_t e) { return get_semaphore(TAIL_SEM_Q0 + 2 * e + 1); }

FORCE_INLINE uint32_t nonposted_sent() { return NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT); }

// Writer side. IssueTile(row_l1, blk_row, position) writes one tile (its command buffer is ready).
template <uint32_t NB, uint32_t BATCH_TILES, uint32_t BATCH_ROWS, uint32_t BLOCK_N, typename IssueTile>
FORCE_INLINE void writer_tail(
    uint32_t cb,
    IssueTile issue_tile,
    uint32_t blk_rows,
    uint32_t blk_cols,
    uint32_t tile_bytes,
    uint32_t post_addr,
    uint32_t done_addr) {
    const uint32_t upb = (blk_cols + UNIT - 1) / UNIT;  // units per batch
    const uint32_t n_units = NB * upb;
    const uint32_t wout = UNIT * BATCH_ROWS;  // the writer's not-yet-sent writes before it takes another unit
    const uint32_t lim = get_local_cb_interface(cb).fifo_limit;
    const uint32_t fsz = get_local_cb_interface(cb).fifo_size;
    const uint32_t base = get_read_ptr(cb);
    auto batch_l1 = [&](uint32_t b) {
        uint32_t a = base + b * BATCH_TILES * tile_bytes;
        while (a >= lim) {
            a -= fsz;
        }
        return a;
    };
    uint32_t r_seq[NB];   // the reader's last unit of batch b (its post seq), 0 = none
    uint32_t w_mark[NB];  // the writer's issued count after its last unit of batch b
    bool w_has[NB];
    for (uint32_t b = 0; b < NB; ++b) {
        r_seq[b] = 0;
        w_mark[b] = 0;
        w_has[b] = false;
    }
    uint32_t avail = 0, nu = 0, posted = 0, popped = 0;
    bool wbusy = false;
    uint32_t wb = 0, wp0 = 0, wp1 = 0, wr = 0, wp = 0, wl1 = 0;
    while (popped < NB) {
        while (avail < NB && cb_pages_available_at_front(cb, (avail - popped + 1) * BATCH_TILES)) {
            ++avail;
        }
        const bool ready = nu < n_units && nu / upb < avail;
        const uint32_t rdone = rd(done_addr);
        const bool r_room = posted - rdone < Q;
        const bool w_free = !wbusy && (noc_nonposted_writes_num_issued[noc_index] - nonposted_sent()) <= wout;
        if (ready && r_room && !w_free) {  // the writer's NoC first, the reader takes the overflow
            const uint32_t b = nu / upb, p0 = (nu % upb) * UNIT;
            const uint32_t p1 = p0 + UNIT < blk_cols ? p0 + UNIT : blk_cols;
            const uint32_t e = posted % Q;
            *word(entry_addr(e)) = batch_l1(b);
            *word(entry_desc(e)) = (b << 16) | (p0 << 8) | p1;
            ++posted;
            *word(post_addr) = posted;
            r_seq[b] = posted;
            ++nu;
        } else if (ready && w_free) {
            wb = nu / upb;
            wp0 = (nu % upb) * UNIT;
            wp1 = wp0 + UNIT < blk_cols ? wp0 + UNIT : blk_cols;
            wr = 0;
            wp = wp0;
            wl1 = batch_l1(wb);
            wbusy = true;
            w_has[wb] = true;
            ++nu;
        }
        // issue the writer's unit while its command buffer keeps accepting (never blocks on a starved NoC1)
        while (wbusy && noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            const uint32_t blk_row = wb * BATCH_ROWS + wr;
            if (blk_row < blk_rows) {
                issue_tile(wl1 + wr * BLOCK_N * tile_bytes, blk_row, wp);
            }
            if (++wp == wp1 || blk_row >= blk_rows) {
                wp = wp0;
                if (++wr == BATCH_ROWS || blk_row >= blk_rows) {
                    wbusy = false;
                    w_mark[wb] = noc_nonposted_writes_num_issued[noc_index];
                }
            }
        }
        // in-order pops: every unit of batch `popped` assigned and left L1
        while (popped < avail && nu >= (popped + 1) * upb && !(wbusy && wb == popped)) {
            const bool w_ok = !w_has[popped] || static_cast<int32_t>(nonposted_sent() - w_mark[popped]) >= 0;
            const bool r_ok = r_seq[popped] == 0 || rd(done_addr) >= r_seq[popped];
            if (!(w_ok && r_ok)) {
                break;
            }
            cb_pop_front(cb, BATCH_TILES);
            ++popped;
        }
    }
    // STOP the reader
    while (posted - rd(done_addr) >= Q) {
    }
    *word(entry_desc(posted % Q)) = STOP;
    ++posted;
    *word(post_addr) = posted;
}

// Reader side. WriteUnit(batch_l1, b, p0, p1) writes positions [p0, p1) of every valid row of batch b. Up to Q units
// in flight; `done` advances as the NIU's sent counter passes each unit's mark, so NoC0 never idles on a flush.
template <typename WriteUnit>
FORCE_INLINE void reader_tail(WriteUnit write_unit, uint32_t post_addr, uint32_t done_addr) {
    uint32_t marks[Q];
    uint32_t issued = 0, done = 0;
    bool stop = false;
    while (!stop || done < issued) {
        if (!stop && issued - done < Q && rd(post_addr) >= issued + 1) {
            const uint32_t e = issued % Q;
            const uint32_t desc = rd(entry_desc(e));
            if (desc == STOP) {
                stop = true;
            } else {
                const uint32_t l1 = rd(entry_addr(e));
                write_unit(l1, desc >> 16, (desc >> 8) & 0xFF, desc & 0xFF);
                marks[e] = noc_nonposted_writes_num_issued[noc_index];
                ++issued;
            }
        }
        while (done < issued && static_cast<int32_t>(nonposted_sent() - marks[done % Q]) >= 0) {
            ++done;
            *word(done_addr) = done;
        }
    }
}
}  // namespace tail_dyn
#endif
