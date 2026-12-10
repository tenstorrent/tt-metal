// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime broadcast_resident_operand: the walk's FULL operands read the stream's way (walk_stream_reader).
//
// A FULL operand's ring (cb_a_tiles, and cb_b_tiles where b is FULL and not held) is filled with explicit sync: the
// hart's entries go out in groups of G (the NEOs' handshake quantum) of one ring counter, in the walk's page order
// (add_broadcast::for_each_block: block, tile-row, column), each group on user transaction id trid0 + k % T, at most WG
// groups in flight, and each posted on its counter by this hart as soon as its id has flushed, in issue order. A group
// is issued only where its counter's free space covers the groups issued and not yet posted plus the group, so nothing
// blocks on one NEO while another's group has landed; the reads are the stream's lean stateful reads
// (add_stream_dm.hpp: the command buffer's VCs and length written once, the id once per group). The host lists the ring
// in the reader's disable_dfb_implicit_sync_for.
//
// The walk deals a row of chunk_tiles (wc) tiles over C NEOs (NEO t takes columns t, t + C, ...), and every NEO gets
// the same number of tiles (wc / C a row), so hart r of R serves the counters of NEOs r, r + R, ... (TCS = C / R),
// group k goes to counter k % TCS and every group is whole (G divides wc / C). A round of the hart (one group per
// counter) covers G * C consecutive tiles of one row.
//
// Raw NoC and DFB counter calls, as add_stream_dm.hpp: Noc::async_read has no stateful form, and
// DataflowBuffer's producer side has no polled post of a group whose trid has flushed.
#pragma once

#include <cstdint>

#include "add_stream_dm.hpp"

namespace add_walk {

template <uint32_t TCS, uint32_t G, uint32_t WG, uint32_t T, uint32_t FREE0, bool both, class AccA, class AccB>
struct PolledReader {
    static_assert(WG >= 1 && WG <= 32, "read_window");
    static_assert(T >= 1 && T <= 8, "read_trids: the user transaction ids are 0 .. 7");
    static_assert(WG <= T, "polled reads: one transaction id per group in flight");

    const AccA& acc_a;
    const AccB& acc_b;
    uint8_t noc;
    uint32_t trid0;
    uint32_t stride = 0;
    uint32_t issued = 0;
    uint32_t posted = 0;
    uint32_t unposted[TCS] = {};
    add_stream::Counter ca[TCS];
    add_stream::Counter cb[both ? TCS : 1];

    PolledReader(uint8_t noc_, uint32_t ring_a, uint32_t ring_b, const AccA& a, const AccB& b, uint32_t trid0_) :
        acc_a(a), acc_b(b), noc(noc_), trid0(trid0_) {
        const LocalDFBInterface& ia = g_dfb_interface[ring_a];
        add_stream::read_state(ia.entry_size << cb_addr_shift);
        stride = ia.stride_size << cb_addr_shift;
        for (uint32_t m = 0; m < TCS; ++m) {
            ca[m].load(ia, m);
            if constexpr (both) {
                cb[m].load(g_dfb_interface[ring_b], m);
            }
        }
    }

    // post every group whose id has flushed, in issue order (group k is counter k % TCS's)
    void poll() {
        while (posted < issued && ncrisc_noc_read_with_transaction_id_flushed(noc, trid0 + posted % T)) {
            const uint32_t m = posted % TCS;
            ca[m].post(G);
            if constexpr (both) {
                cb[m].post(G);
            }
            unposted[m] -= G;
            ++posted;
        }
    }

    // group of counter m: entry e is page page_a(e) of a (and page_b(e) of b). The first FREE0 groups go out without a
    // look at the window or the free space: the rings are empty at the kernel's start (the firmware sets up the tile
    // counters of each program) and FREE0 <= WG and FREE0 <= what the counters hold.
    template <class PA, class PB>
    inline __attribute__((always_inline)) void group(uint32_t m, PA&& page_a, PB&& page_b) {
        if (issued >= FREE0) {
            while (true) {
                poll();
                if (issued - posted < WG) {
                    uint32_t room = ca[m].free_space();
                    if constexpr (both) {
                        // the NEO may release a's entry before b's: a slot is reused only where both have room
                        const uint32_t room_b = cb[m].free_space();
                        room = room_b < room ? room_b : room;
                    }
                    if (room >= unposted[m] + G) {
                        break;
                    }
                }
            }
        }
        noc_async_read_set_trid(trid0 + issued % T, noc);
        for (uint32_t e = 0; e < G; ++e) {
            add_stream::read_page(noc, acc_a, page_a(e), ca[m].next(stride));
            if constexpr (both) {
                add_stream::read_page(noc, acc_b, page_b(e), cb[m].next(stride));
            }
        }
        while (!noc_cmd_buf_ready(noc, read_cmd_buf)) {
        }  // as add_stream::stream_read (compiles to nothing on Quasar)
        unposted[m] += G;
        ++issued;
    }

    // every group issued is posted before the kernel returns
    void finish() {
        while (posted < issued) {
            poll();
        }
    }
};

}  // namespace add_walk
