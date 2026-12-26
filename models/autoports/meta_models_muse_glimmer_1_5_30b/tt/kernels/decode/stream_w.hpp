// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Weight stream of one stream core (BRISC, NoC0; DESIGN.md "Weight streams"). Reads the core's tiles of every weight
// tensor of the step, back to back, into the ring. The ring counts 64-B units; a group (24 tiles) never straddles its
// end: the rest is skipped (pushed as filler, popped the same way by the consumer, ring.hpp). Waits for ring space only.
#pragma once
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace ws {
constexpr uint32_t UNIT = 64, BURST = 16384;

struct Stream {
    uint32_t cb, base, size, window;  // ring CB, base address, bytes, reads in flight
    uint32_t tid0 = 1;                // first transaction id
    uint32_t pos = 0;                 // ring byte the next chunk goes to
    uint32_t issued = 0;              // units issued (monotonic, filler included)
    uint32_t n_issued = 0, n_done = 0;
    uint32_t units[16];  // per transaction id: units to push when it lands
    uint32_t pend_skip = 0;
    uint64_t noc[8];   // DRAM endpoints (1, the 4 banks of streams 24 / 25, or all 8 for KV blocks)
    uint64_t noc1[8];  // the same on the other NoC, whose read command buffer the core's other RISC must leave alone
    uint32_t vc, cur_len[2] = {0, 0}, cur_ep[2] = {0xFF, 0xFF};
    uint32_t on[16];  // per transaction id: the NoC of the read
    uint32_t idle = 0;  // STALL: cycles with nothing in flight, waiting for ring space

    void init(uint32_t cb_, uint32_t window_, uint32_t vc_) {
        cb = cb_;
        window = window_;
        vc = vc_;
        LocalCBInterface& i = get_local_cb_interface(cb);
        size = i.fifo_size;
        base = i.fifo_limit - i.fifo_size;
        issued = *get_cb_tiles_received_ptr(cb);
    }
    // A read counts as outstanding only once the NIU has taken it from the command buffer; before that the id looks landed (see
    // noc_async_read_barrier_with_trid). On a busy NoC that takes a while.
    FORCE_INLINE bool landed(uint32_t t) {
        return noc_cmd_buf_ready(on[t], read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(on[t], t);
    }
    FORCE_INLINE bool retire() {
        const uint32_t t = tid0 + (n_done % window);
        if (n_done == n_issued || !landed(t)) {
            return false;
        }
        *get_cb_tiles_received_ptr(cb) += units[t];  // the CB's own write pointer is not used (pos is)
        ++n_done;
        return true;
    }
    FORCE_INLINE bool room(uint32_t need) {
        invalidate_l1_cache();
        const uint32_t used = (issued - *get_cb_tiles_acked_ptr(cb)) & 0xFFFF;
        return used + need <= size / UNIT;
    }
    // the NoC with fewer packets still in flight: what lands first is asked for again first, so each NoC carries what it can
    FORCE_INLINE uint32_t freer() {
        uint32_t f[2] = {0, 0};
        for (uint32_t k = n_done; k != n_issued; ++k) {
            const uint32_t t = tid0 + k % window;
            f[on[t]] += !landed(t);
        }
        return f[noc_index ^ 1] < f[noc_index];
    }
    // one packet: endpoint e, bank address src, len bytes (a multiple of 64); other: over the other NoC, FREER: over freer()'s
    static constexpr uint32_t FREER = 2;
    void chunk(uint32_t e, uint32_t src, uint32_t len, uint32_t other = 0) {
        const uint32_t n = len / UNIT + pend_skip;
        while (n_issued - n_done == window || !room(n)) {
            retire();
#if defined(STALL)
            if (n_issued == n_done) {
                const uint32_t t0 = static_cast<uint32_t>(get_timestamp());
                while (!room(n)) {
                }
                idle += static_cast<uint32_t>(get_timestamp()) - t0;
            }
#endif
        }
        if (other == FREER) {
            other = freer();
        }
        const uint32_t t = tid0 + (n_issued % window);
        const uint64_t from = other ? noc1[e] : noc[e];
        const uint32_t x = noc_index ^ other;
        if (e != cur_ep[other] || len != cur_len[other]) {
            noc_async_read_one_packet_set_state<true>(from, len, vc, x);
            cur_ep[other] = e;
            cur_len[other] = len;
        }
        noc_async_read_set_trid(t, x);
        noc_async_read_one_packet_with_state_with_trid<false, false>(from, src, base + pos, t, x);
        on[t] = x;
        units[t] = n;
        issued += n;
        pend_skip = 0;
        pos += len;
        ++n_issued;
        while (retire()) {
        }
    }
    // before `bytes` that must be contiguous: skip the ring's end if they do not fit
    FORCE_INLINE void contiguous(uint32_t bytes) {
        if (pos + bytes > size) {
            pend_skip = (size - pos) / UNIT;
            pos = 0;
        } else if (pos == size) {
            pos = 0;
        }
    }
    // `groups` groups of gb bytes, contiguous in one bank from src
    void run(uint32_t src, uint32_t groups, uint32_t gb) {
        while (groups) {
            contiguous(gb);
            uint32_t fit = (size - pos) / gb;
            fit = fit < groups ? fit : groups;
            groups -= fit;
            for (uint32_t left = fit * gb; left;) {
                const uint32_t len = left < BURST ? left : BURST;
                chunk(0, src, len);
                src += len;
                left -= len;
            }
        }
    }
    // streams 24 / 25: group g in bank endpoint g % 4 at row g / 4; groups g0 .. g0 + groups - 1
    void run4(uint32_t src, uint32_t g0, uint32_t groups, uint32_t gb) {
        for (uint32_t g = g0; g < g0 + groups; ++g) {
            contiguous(gb);
            uint32_t a = src + (g / 4) * gb;
            for (uint32_t left = gb; left;) {
                const uint32_t len = left < BURST ? left : BURST;
                chunk(g % 4, a, len);
                a += len;
                left -= len;
            }
        }
    }
    // one KV block (the ring holds a whole number of them)
    void block(uint32_t bank, uint32_t src, uint32_t bytes, uint32_t other) {
        contiguous(bytes);
        for (uint32_t left = bytes; left;) {
            const uint32_t len = left < BURST ? left : BURST;
            chunk(bank, src, len, other);
            src += len;
            left -= len;
        }
    }
    // lands everything in flight; another stream may use the command buffer after it
    void drain() {
        while (n_done != n_issued) {
            retire();
        }
        cur_ep[0] = cur_ep[1] = 0xFF;
    }
    void finish(bool both = false) {
        drain();
        if (both) {
            noc_async_read_set_trid(0, noc_index ^ 1);
            noc_async_read_one_packet_set_state<true>(noc1[0], 64, 1, noc_index ^ 1);
        }
        noc_async_read_set_trid(0);
        noc_async_read_one_packet_set_state<true>(noc[0], 64, 1);  // firmware's VC
    }
};
}  // namespace ws
