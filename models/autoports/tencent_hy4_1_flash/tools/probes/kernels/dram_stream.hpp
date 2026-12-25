// SPDX-License-Identifier: Apache-2.0
//
// Streams a contiguous byte range of ONE DRAM bank into an L1 ring, one NoC transaction id per burst (<= 16 KB), up to
// `slots` bursts in flight; the bursts complete (and are handed over) in order.
//   DramStream<BURST, SLOTS> s;                      // SLOTS <= 14; the ring = SLOTS * BURST bytes at `ring`
//   s.begin(bank, bank_addr, ring, vc);              // bank_addr 64-B aligned; BURST a multiple of 64
//   s.issue();                                       // issue the next burst into the next slot (the caller owns the slot)
//   s.land();                                        // wait until the oldest burst has landed
// With a consumer: issue() only after the slot was freed (cb_reserve_back), land() then cb_push_back (see run()).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <uint32_t BURST, uint32_t SLOTS>
struct DramStream {
    static_assert(BURST <= NOC_MAX_BURST_SIZE && SLOTS <= 14);
    uint32_t base, src, ring, wr = 0, head = 1, tail = 1;  // head / tail: trids 1..SLOTS
    uint32_t len = BURST;

    FORCE_INLINE void begin_at(uint64_t noc_addr, uint32_t ring_addr, uint32_t vc = 0) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_one_packet_set_state<true>(noc_addr, BURST, vc);
        base = (uint32_t)noc_addr;  // the low address word; the coordinate stays in the command buffer
        src = 0;
        ring = ring_addr;
    }
    FORCE_INLINE void begin(uint32_t bank, uint32_t bank_addr, uint32_t ring_addr, uint32_t vc = 0) {
        begin_at(get_noc_addr_from_bank_id<true>(bank, bank_addr), ring_addr, vc);
    }
    FORCE_INLINE void issue() {
        noc_async_read_set_trid(head);
        noc_async_read_one_packet_with_state_with_trid(base, src, ring + wr, head);
        src += BURST;
        wr = wr + BURST == SLOTS * BURST ? 0 : wr + BURST;
        head = head == SLOTS ? 1 : head + 1;
    }
    FORCE_INLINE void land() {
        noc_async_read_barrier_with_trid(tail);
        tail = tail == SLOTS ? 1 : tail + 1;
    }
    // n bursts through a CB of SLOTS * k pages (BURST = k pages): the usual producer
    template <uint32_t WINDOW = SLOTS - 1>
    void run(uint32_t cb, uint32_t pages_per_burst, uint32_t n) {
        uint32_t fly = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (fly == WINDOW) {
                land();
                cb_push_back(cb, pages_per_burst);
                fly--;
            }
            cb_reserve_back(cb, pages_per_burst * (fly + 1));  // the slots in flight are not pushed yet
            issue();
            fly++;
        }
        for (; fly; fly--) {
            land();
            cb_push_back(cb, pages_per_burst);
        }
    }
    FORCE_INLINE void end() { noc_async_read_set_trid(0); }
};
