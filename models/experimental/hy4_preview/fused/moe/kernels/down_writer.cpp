// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Down core control and output of the Hy4 decode MoE program (BRISC, NOC1) (fused/moe/program.py).
//
// 1. Wait (bounded) for the hub's release. U goes to the weight streamer (control word + local semaphore) and to the
//    compute threads (mailboxes).
// 2. Union slot i's activation is complete when the delivery counter of its finisher (i % NF) in the meta page
//    reached (i / NF + 1) * P (the finishers multicast their slots' tiles into the activation buffer in order, then
//    increment it); the slot is then handed to compute.
// 3. This core's `cols` output tiles ([ROWS, 32] BF16 of the chip's partial sum) go to tiles col0 .. of the output
//    buffer in the hub's L1; then the hub's semaphore SEM_OUT is incremented. With an empty union the tiles are
//    zeros.
//
// With HY4_DOWN_SHARED (layout.py order "shared") the core's columns are every 8th one, bank + 8 * (index * cols + c):
// its tiles go out one by one.
//
// The core's bank and index are its sync words (moe_common.hpp CFG_*).
// compile-time args: [cb_meta, cb_ctl, cb_act, cb_out, P, cols, hub_x, hub_y, NF, out_addr, status_addr, cols_per_bank]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "moe_dm.hpp"

// HY4_OUT_ROWS (program.py out_rows; the half-height program set): the output buffer of this core and of the hub hold
// [HY4_OUT_ROWS, 32] row tiles: the compute kernel's packer took the first HY4_OUT_ROWS rows of the tiles it summed.
#ifdef HY4_OUT_ROWS
constexpr uint32_t OUT_TILE_BYTES = 64 * HY4_OUT_ROWS;
static_assert(HY4_OUT_ROWS <= ROWS, "the output rows are the first rows of the pass's");
#else
constexpr uint32_t OUT_TILE_BYTES = hy4moe::ROW_TILE_BYTES;
#endif

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    constexpr uint32_t out_addr = get_compile_time_arg_val(9);
    constexpr uint32_t status_addr = get_compile_time_arg_val(10);
    [[maybe_unused]] constexpr uint32_t cols_per_bank = get_compile_time_arg_val(11);
    invalidate_l1_cache();
    // this core's first output tile: its bank's columns, then its index among the bank's down cores
#ifdef HY4_DOWN_SHARED
    constexpr uint32_t col_step = 8;  // DRAM banks: the bank's columns are bank, bank + 8, ..
    const uint32_t col0 =
        hy4moe::cfg(hy4moe::CFG_BANK) + col_step * hy4moe::cfg(hy4moe::CFG_INDEX) * get_compile_time_arg_val(5);
#else
    const uint32_t col0 =
        hy4moe::cfg(hy4moe::CFG_BANK) * cols_per_bank + hy4moe::cfg(hy4moe::CFG_INDEX) * get_compile_time_arg_val(5);
#endif
    const bool idle = hy4moe::cfg(hy4moe::CFG_INDEX) == hy4moe::CFG_IDLE;  // no columns: nothing to do

    constexpr uint32_t cb_meta = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_act = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t P = get_compile_time_arg_val(4);
    constexpr uint32_t cols = get_compile_time_arg_val(5);
    constexpr uint32_t hub_x = get_compile_time_arg_val(6);
    constexpr uint32_t hub_y = get_compile_time_arg_val(7);
    constexpr uint32_t NF = get_compile_time_arg_val(8);

    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
    volatile tt_l1_ptr uint32_t* ctr_fin =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4moe::META_CTR_ACT);

    uint32_t U = 0;
    HY4_MARK(3, get_write_ptr(cb_act));  // (program.py role_buffers: every role's large buffer starts at one address)
    HY4_MARK(0, 0xE001);                 // waiting for the release
    const bool released = hy4moe::wait_release();
    HY4_MARK(0, 0xE002 | (static_cast<uint32_t>(released) << 16));
    if (released) {
        U = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1)[0];
        if (U > hy4moe::MAX_SLOTS || idle) {
            U = 0;
        }
    }
    const uint32_t n_plain =
        released ? reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1)[hy4moe::META_N_PLAIN / 2] : 0;
#ifdef HY4_PLAIN_EARLY
    const uint32_t first_plain = n_plain;  // (the plain slots are the first ones: HY4_IS_PLAIN)
#else
    const uint32_t first_plain = U > n_plain ? U - n_plain : 0;
#endif
#if defined(HY4_PLAIN_EARLY) && HY4_PRE_SLOTS > HY4_PLAIN_EARLY
    // (program.py pre_slots) the early slots that are guesses no row picked: the streamer reads nothing for them
    // (ctl[2]) and compute does not multiply (the mask rides in the second mailbox word); their zero activation
    // tiles are still counted in below. A union of such slots only is an empty union to this core: it writes zeros.
    uint32_t dead =
        released ? reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1)[hy4moe::META_DEAD / 2] : 0;
    {
        uint32_t live = 0;
        for (uint32_t i = 0; i < U; ++i) {
            live += !(i < HY4_PRE_SLOTS && ((dead >> i) & 1));
        }
        if (live == 0) {
            U = 0;
            dead = 0;
        }
    }
    ctl[2] = dead;
    const uint32_t word2 = first_plain | (dead << 16);
#else
    const uint32_t word2 = first_plain;
#endif
    ctl[0] = U;
    ctl[1] = first_plain;
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_LOCAL)), 1);
    for (const auto thread :
         {ckernel::ThreadId::UnpackThreadId, ckernel::ThreadId::MathThreadId, ckernel::ThreadId::PackThreadId}) {
        ckernel::mailbox_write(thread, U);
        ckernel::mailbox_write(thread, word2);
    }

    bool timed_out = !released;
#ifdef HY4_TIMING
    const uint32_t t0 = hy4moe::now();
    uint32_t t_first = t0;
#endif
#if defined(HY4_EVENTS) && defined(HY4_TIMING)
    // Measurement only (probe "events"): what this core reads in the finishers' delivery counters. Words 80.. of its
    // probe words, kept over the launches (the host clears them): [80] times a counter was seen lower than before
    // within a launch, [81] times a counter did not end at its expected total (its finisher's slots x P),
    // [82] launches, [83] counters checked at the end, [84 + f] the counters as last seen.
    volatile tt_l1_ptr uint32_t* ev_ctr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_EVENTS + 4 * 80);
    uint32_t ev_seen[NF];
    for (uint32_t f = 0; f < NF; ++f) {
        ev_seen[f] = 0;
    }
    uint32_t ev_back = 0;
#endif
    for (uint32_t i = 0; i < U; ++i) {
        if (!timed_out) {  // after one timeout nothing is waited for any more: the program only has to end
#if defined(HY4_EVENTS) && defined(HY4_TIMING)
            // (the wait of wait_ge, with every value read on the way compared against the one before)
            bool arrived = false;
            for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT && !arrived; ++spin) {
                invalidate_l1_cache();
                const uint32_t v = ctr_fin[i % NF];
                ev_back += v < ev_seen[i % NF];
                ev_seen[i % NF] = v;
                arrived = v >= (i / NF + 1) * P;
            }
            timed_out = !arrived;
#else
            timed_out = !hy4moe::wait_ge(&ctr_fin[i % NF], (i / NF + 1) * P);
#endif
        }
        cb_push_back(cb_act, P);
        HY4_MARK(1, i + 1);  // slots whose activation tiles were handed to compute
#ifdef HY4_TIMING
        if (i == 0) {
            t_first = hy4moe::now();
        }
#endif
    }

#if defined(HY4_EVENTS) && defined(HY4_TIMING)
    if (U > 0) {
        invalidate_l1_cache();
        uint32_t ev_wrong = 0;
        for (uint32_t f = 0; f < NF; ++f) {
            const uint32_t v = ctr_fin[f];
            ev_back += v < ev_seen[f];
            ev_wrong += v != (U > f ? (U - f + NF - 1) / NF : 0) * P;
            ev_ctr[4 + f] = v;
        }
        ev_ctr[0] = ev_ctr[0] + ev_back;
        ev_ctr[1] = ev_ctr[1] + ev_wrong;
        ev_ctr[2] = ev_ctr[2] + 1;
        ev_ctr[3] = ev_ctr[3] + NF;
    }
#endif
    if (idle) {
        if (timed_out) {
            hy4moe::report(hub_x, hub_y, status_addr, hy4moe::ST_DOWN, 1, meta_l1 + hy4moe::META_SCRATCH);
        }
        return;
    }
    const uint64_t out_noc = get_noc_addr(hub_x, hub_y, out_addr + col0 * OUT_TILE_BYTES);
    uint32_t src = get_write_ptr(cb_out);
    HY4_MARK(0, 0xE003);  // waiting for the output tiles
    if (U > 0) {
        cb_wait_front(cb_out, cols);
        src = get_read_ptr(cb_out);
    } else {
        volatile tt_l1_ptr uint32_t* zw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        for (uint32_t i = 0; i < cols * OUT_TILE_BYTES / 4; ++i) {
            zw[i] = 0;
        }
    }
    // (bounded NOC waits: a core that cannot send reports it and ends)
#if defined(HY4_OUT_SPLIT)
    // (program.py rows=16 with out_split) The output buffer holds the 16 rows as TWO 8-row payloads, rows 0..7 and
    // behind them rows 8..15, each as [8, 32] row tiles (what the 8-row program leaves for its 8 rows: the layer's
    // two sites then each take their own rows as they do at 8 rows). A [16, 32] tile is two faces of 16 rows: each
    // face's two halves go to their payload by a write of their own (4 writes of 4 ROWS bytes a tile in place of one
    // of the core's tiles).
    static_assert(ROWS == 16, "out_split: 16 token rows");
#ifdef HY4_OUT_ROWS
#error "HY4_OUT_ROWS: not with HY4_OUT_SPLIT"
#endif
    constexpr uint32_t half = hy4moe::ROW_TILE_BYTES / 4;  // 8 rows x 16 columns of BF16
    constexpr uint32_t block_bytes = 192 * 2 * half;       // an 8-row payload: 192 tiles of [8, 32]
#ifdef HY4_DOWN_SHARED
    constexpr uint32_t split_step = col_step;
#else
    constexpr uint32_t split_step = 1;
#endif
    bool send_failed = false;
    for (uint32_t c = 0; c < cols && !send_failed; ++c) {
        const uint32_t tile = src + c * hy4moe::ROW_TILE_BYTES;
        const uint32_t column = col0 + c * split_step;
        for (uint32_t piece = 0; piece < 4 && !send_failed; ++piece) {  // piece = 2 face + block
            const uint32_t face = piece >> 1;
            const uint32_t block = piece & 1;
            send_failed = !hy4moe::write_buf_free();
            if (!send_failed) {
                noc_async_write(
                    tile + piece * half,
                    get_noc_addr(hub_x, hub_y, out_addr + block * block_bytes + column * 2 * half + face * half),
                    half);
            }
        }
    }
    (void)out_noc;
    if (!send_failed) {
        send_failed = !hy4moe::writes_flushed() || !hy4moe::atomic_buf_free();
    }
#elif defined(HY4_DOWN_SHARED)
    bool send_failed = false;
    for (uint32_t c = 0; c < cols && !send_failed; ++c) {  // tile c is output column col0 + 8 c
        send_failed = !hy4moe::write_buf_free();
        if (!send_failed) {
            noc_async_write(src + c * OUT_TILE_BYTES, out_noc + c * col_step * OUT_TILE_BYTES, OUT_TILE_BYTES);
        }
    }
    if (!send_failed) {
        send_failed = !hy4moe::writes_flushed() || !hy4moe::atomic_buf_free();
    }
#else
    bool send_failed = !hy4moe::write_buf_free();
    if (!send_failed) {
        noc_async_write(src, out_noc, cols * OUT_TILE_BYTES);
        send_failed = !hy4moe::writes_flushed() || !hy4moe::atomic_buf_free();
    }
#endif
    if (U > 0) {
        cb_pop_front(cb_out, cols);
    }
    // the consumer of the output buffer (the cross-chip reduce's sender) counts the down cores here
    if (!send_failed) {
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, hy4moe::sem(hy4moe::SEM_OUT)), 1);
        send_failed = !hy4moe::atomics_flushed();
    }
    timed_out = timed_out || send_failed;
#ifdef HY4_TIMING
    hy4moe::report_timing(hub_x, hub_y, status_addr, t_first - t0, hy4moe::now() - t0, meta_l1 + hy4moe::META_SCRATCH);
#endif
    if (timed_out) {
        hy4moe::report(
            hub_x,
            hub_y,
            status_addr,
            hy4moe::ST_DOWN,
            send_failed ? 3 : (released ? 2 : 1),
            meta_l1 + hy4moe::META_SCRATCH);
    }
    HY4_MARK(0, 0xE0FF);  // ended
}
