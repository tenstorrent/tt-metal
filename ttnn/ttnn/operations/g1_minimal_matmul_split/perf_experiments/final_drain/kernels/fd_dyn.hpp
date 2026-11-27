// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/final_drain, FD_DYN: a dynamic NoC split of the core's LAST block's output drain.
//
// Baseline (tail_split.hpp, TAIL_SPLIT_MODE 1): a static cut (reader NoC0 TAIL_NC_PCT %, writer NoC1 the rest of
// every row) in per-batch LOCKSTEP -- the writer posts batch g, issues + flushes its share, waits for the reader's
// share, pops, and only then posts g + 1. Measured on the focus (2304 x 6144 x 9216, 108 cores): during the
// chip-wide final burst one of a core's two NoCs is starved and the other is free, by position (bottom-right cores:
// NoC1 busy 50 us for 66 tiles, NoC0 3.5 us for 30; top-left the reverse). The lockstep makes the free NoC wait
// for the starved one every batch, so the starved corner cores end ~30 us after the others.
//
// FD_DYN: the writer (the output CB's only consumer) is a non-blocking dispatcher. The tail is cut into units
// (batch b, positions [p0, p1) of every row of the batch; FD_UNIT tiles per row). In release order, each unit goes to
// the reader's queue when it has room (FD_Q entries, two L1 words each: the batch's L1 address and the unit), else
// to the writer itself when its NoC1 is draining (at most FD_WOUT of its writes not yet sent). The writer issues its
// own unit ONE TILE PER LOOP and only when its write command buffer is ready, so a starved NoC1 never holds the
// dispatch. The faster NoC therefore takes more units -- per core, at run time. Batches are popped in order once all
// their units left L1 (writer: the NIU sent counter passed the unit's mark; reader: its done count), so an output
// CB smaller than the block still streams. A STOP entry ends the reader. Each tile is written exactly once, by one
// RISC, from the same L1 slot as before: the output bytes are identical.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/final_drain/kernels/out_chunks.hpp"

#ifndef FD_UNIT
#define FD_UNIT 4
#endif
#ifndef FD_Q
#define FD_Q 2
#endif
#ifndef FD_WOUT
#define FD_WOUT 0  // 0: one unit's tiles
#endif

#ifdef FD_DYN
namespace fd_dyn {
constexpr uint32_t STOP = 0xFFFFFFFFu;

FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE uint32_t rd(uint32_t addr) {
    invalidate_l1_cache();
    return *word(addr);
}
FORCE_INLINE uint32_t entry_addr(uint32_t e) { return get_semaphore(FD_SEM_Q0 + 2 * e); }
FORCE_INLINE uint32_t entry_desc(uint32_t e) { return get_semaphore(FD_SEM_Q0 + 2 * e + 1); }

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
    constexpr uint32_t UNIT = FD_UNIT;
    constexpr uint32_t Q = FD_Q;
    const uint32_t upb = (blk_cols + UNIT - 1) / UNIT;  // units per batch
    const uint32_t n_units = NB * upb;
    const uint32_t wout = FD_WOUT != 0 ? FD_WOUT : UNIT * BATCH_ROWS;
    const uint32_t lim = get_local_cb_interface(cb).fifo_limit;
    const uint32_t fsz = get_local_cb_interface(cb).fifo_size;
    const uint32_t base = get_read_ptr(cb);
    constexpr uint32_t batch_bytes_mult = BATCH_TILES;
    auto batch_l1 = [&](uint32_t b) {
        uint32_t a = base + b * batch_bytes_mult * tile_bytes;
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
    // FD_FINE (one-row batches): a unit is ready once its own columns are pushed (compute's FD_SUB streams the last
    // block per subblock), not only once its whole batch is.
    const uint32_t rot = out_chunks::row_rotation(blk_cols);
    auto unit_need = [&](uint32_t p0, uint32_t p1) {  // tiles of the batch that must be fronted
        if (p0 + rot >= blk_cols) {
            return p1 + rot - blk_cols;
        }
        return p1 + rot <= blk_cols ? p1 + rot : blk_cols;
    };
    bool wbusy = false;
    uint32_t wb = 0, wp0 = 0, wp1 = 0, wr = 0, wp = 0, wl1 = 0;
    while (popped < NB) {
        while (avail < NB && cb_pages_available_at_front(cb, (avail - popped + 1) * BATCH_TILES)) {
            ++avail;
        }
        bool ready = nu < n_units && nu / upb < avail;
#ifdef FD_FINE
        if constexpr (BATCH_ROWS == 1) {
            if (!ready && nu < n_units && nu / upb == avail) {
                const uint32_t p0 = (nu % upb) * UNIT;
                const uint32_t p1 = p0 + UNIT < blk_cols ? p0 + UNIT : blk_cols;
                ready = cb_pages_available_at_front(cb, (avail - popped) * BATCH_TILES + unit_need(p0, p1));
            }
        }
#endif
        const uint32_t rdone = rd(done_addr);
        const bool r_room = posted - rdone < Q;
        const bool w_free = !wbusy && (noc_nonposted_writes_num_issued[noc_index] - nonposted_sent()) <= wout;
#ifdef FD_WFIRST
        const bool to_reader = ready && r_room && !w_free;  // the writer's NoC first, the reader takes the overflow
#else
        const bool to_reader = ready && r_room;  // the reader's queue first, the writer takes the overflow
#endif
        if (to_reader) {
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

// Reader side. WriteUnit(batch_l1, b, p0, p1) writes positions [p0, p1) of every valid row of batch b.
template <typename WriteUnit>
FORCE_INLINE void reader_tail(WriteUnit write_unit, uint32_t post_addr, uint32_t done_addr) {
    constexpr uint32_t Q = FD_Q;
#ifdef FD_RPIPE
    // Pipelined: a unit is issued as soon as it is posted (up to Q in flight); `done` advances as the NIU's sent
    // counter passes each unit's mark, so NoC0 never idles on a per-unit flush.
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
#else
    uint32_t served = 0;
    while (true) {
        while (rd(post_addr) < served + 1) {
        }
        const uint32_t e = served % Q;
        const uint32_t desc = rd(entry_desc(e));
        if (desc == STOP) {
            break;
        }
        const uint32_t l1 = rd(entry_addr(e));
        write_unit(l1, desc >> 16, (desc >> 8) & 0xFF, desc & 0xFF);
        noc_async_writes_flushed();
        ++served;
        *word(done_addr) = served;
    }
#endif
}
}  // namespace fd_dyn
#endif  // FD_DYN
