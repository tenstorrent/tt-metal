// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// P2E2 b_dual_noc_reads, the BRISC-share form (host B_DUAL_NOC = 11): the R1a split B line's DRAM reads go over BOTH
// NoCs without DM_DYNAMIC_NOC. The writer RISC (BRISC, owner of NoC1) issues a K-row share of every B turn of its
// core -- rows k of the K-block with k % GM_BSH_DEN < GM_BSH_NUM -- on NoC1 under trid GM_BSH_TRID, into the reader's
// staging buffer; the reader (NCRISC, NoC0) issues the other rows. Both pace a turn with the line stream's own rule
// (line_stream.hpp: K-row chunks over the WINDOW rounds before the turn), so the two halves go out together.
// (DM_DYNAMIC_NOC -- NCRISC issuing on NoC1 itself -- wedged NoC1 at the A-line injectors: BRISC's row multicast and
// NCRISC's reads interleaved on one NIU. One issuing RISC per NoC keeps today's single-owner discipline.)
//
// Handshake (five zero-initialized local semaphores, GM_BSH_SEM0 + i):
//   0 STAGE  the reader's staging buffer address   (reader -> writer, posted once at start)
//   1 BADDR  B's buffer address                    (reader -> writer, once)
//   2 PHASE  the reader's first B turn + 1, and    (reader -> writer, once; nonzero = 0..2 valid)
//   3 ISSUED turns whose NoC1 share is fully issued (writer -> reader): the reader's send of its j-th turn waits
//            ISSUED >= j + 1, then for NoC1's trid GM_BSH_TRID to drain (a status-register read: no NoC1 command)
//   4 SENT   turns multicast (reader -> writer): the writer's first chunk of turn j >= 1 waits SENT >= j (staging free)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef GM_BSH
#define GM_BSH 0
#endif
#ifndef GM_BSH_NUM
#define GM_BSH_NUM 1
#endif
#ifndef GM_BSH_DEN
#define GM_BSH_DEN 2
#endif
// The writer's issue window (rounds ahead of the turn over which its share is spread); default the line's.
#ifndef GM_BSH_WINDOW
#define GM_BSH_WINDOW GM_LINE_WINDOW
#endif
#ifndef GM_BSH_TRID
#define GM_BSH_TRID 10
#endif

namespace gm_bsh {
constexpr bool on = GM_BSH != 0;
constexpr uint32_t trid = GM_BSH_TRID;

// B K row k (absolute K tile index) is the writer's (NoC1) share.
FORCE_INLINE bool writer_row(uint32_t k) { return (k % GM_BSH_DEN) < GM_BSH_NUM; }

FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE uint32_t read(uint32_t addr) {
    invalidate_l1_cache();
    return *word(addr);
}
FORCE_INLINE void wait_at_least(uint32_t addr, uint32_t v) {
    while (read(addr) < v) {
    }
}
FORCE_INLINE void wait_nonzero(uint32_t addr) {
    while (read(addr) == 0) {
    }
}

#if GM_BSH != 0
FORCE_INLINE uint32_t sem(uint32_t i) { return get_semaphore(GM_BSH_SEM0 + i); }
#else
FORCE_INLINE uint32_t sem(uint32_t) { return 0; }
#endif

// Reader side, at its send of turn `ord` (0-based count of this core's turns): the writer's share has landed.
FORCE_INLINE void reader_wait_share(uint32_t ord, uint8_t other_noc) {
    wait_at_least(sem(3), ord + 1);
    while (NOC_STATUS_READ_REG(other_noc, NIU_MST_REQS_OUTSTANDING_ID(trid)) != 0) {
    }
}

// Writer side: the issue half of gm_line::Stream for this core's B turns (the same pacing, the writer's rows only).
template <uint32_t K_ROWS, uint32_t WINDOW, uint32_t STARTUP_SHARE = 1>
class Issuer {
public:
    // Waits for the reader's mailbox (posted at its kernel start).
    FORCE_INLINE void init(uint32_t total) {
        wait_nonzero(sem(2));
        stage_ = read(sem(0));
        b_addr_ = read(sem(1));
        const uint32_t phase_span = read(sem(2));
        span_ = phase_span >> 16;
        const uint32_t phase = (phase_span & 0xFFFF) - 1;
        total_ = total;
        pending_ = phase < span_ ? phase : total;
    }
    FORCE_INLINE uint32_t b_addr() const { return b_addr_; }

    // Round r (called in order 0, 1, ..): issue this round's share of the pending turn. `read(r, l1, k_lo, k_hi)`
    // issues the writer's rows of K rows [k_lo, k_hi) of round r's B K-block into the staging buffer `l1`.
    template <typename ReadFn>
    FORCE_INLINE void round(ReadFn& read_fn) {
        const uint32_t r = seq_++;
        if (pending_ < total_ && done_ < K_ROWS && pending_ - r <= WINDOW) {
            const uint32_t rounds_left = pending_ == r ? 1 : pending_ - r + (r == 0 ? STARTUP_SHARE : 0);
            const uint32_t k_hi = done_ + (K_ROWS - done_ + rounds_left - 1) / rounds_left;
            if (done_ == 0 && ord_ != 0) {
                wait_at_least(sem(4), ord_);  // the reader multicast our previous turn: staging is free
            }
            noc_async_read_set_trid(trid, noc_index);
            read_fn(pending_, stage_, done_, k_hi);
            noc_async_read_set_trid(0, noc_index);
            done_ = k_hi;
            if (done_ == K_ROWS) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                *word(sem(3)) = ++ord_;  // the turn's NoC1 share is all on the wire
                pending_ += span_;
                done_ = 0;
            }
        }
    }

private:
    uint32_t stage_ = 0;
    uint32_t b_addr_ = 0;
    uint32_t span_ = 1;
    uint32_t total_ = 0;
    uint32_t seq_ = 0;
    uint32_t pending_ = 0;
    uint32_t done_ = 0;
    uint32_t ord_ = 0;
};

}  // namespace gm_bsh
