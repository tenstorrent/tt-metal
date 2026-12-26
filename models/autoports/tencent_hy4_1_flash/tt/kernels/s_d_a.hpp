// K core of the sparse layers, data movement A (NoC 0), a batch of rows (s_d_map.h): the page table, the pooled keys of its KV blocks, its
// half of the units
#pragma once
#include "s_d_dm.h"
namespace dsa {
static uint32_t a_ring = 0;  // ring page, from 0 in every launch like its CB
inline void start() { reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index); }
inline void finish() {}
void item(const Batch& J) {
    constexpr uint32_t FLY = 8;
    const uint32_t me = get_arg_val<uint32_t>(0), B = arg(A_B), chip = arg(A_CHIP);
    const uint32_t pos = J.pos[J.n - 1], own = pos >> 2, n = groups_of(own, chip), key = arg(A_KEY) + J.sub * arg(A_KEYS);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PT);
    // the slot's part of the page table: read for every item, the row is 2 B per 256 tokens
    noc_async_read(get_noc_addr_from_bank_id<true>(J.slot & 7, arg(A_PT) + (J.slot >> 3) * PTPAGE), B + PT, ((pos >> 8) * 2 + 2 + 63) & ~63u);
    noc_async_read_barrier();
    invalidate_l1_cache();
    *W(B + C_PT) = J.seq;
#ifndef DFLY
    if (own > PRIOR) {
        const uint32_t nb = (n + 15) >> 4, mine = nb > me ? (nb - me + K - 1) / K : 0;
        const uint32_t late = late_block(J, chip), t0 = get_timestamp_32b();  // late: its last key is made in this batch
        uint32_t q = 0, fly = 0, head = 1, tail = 1;
        while (q < mine || fly) {
            if (q < mine && fly < FLY && cb_pages_reservable_at_back(KR, fly + 1) && (me + q * K != late || (invalidate_l1_cache(), reached(B + C_KD, J.seq)) || gave_up(t0, B + C_KD, J.seq))) {
                const uint32_t p = pt[me + q * K];
                noc_async_read_set_trid(head);
                noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(p & 7, key + (p >> 3) * KEYPAGE), B + KRINGS + a_ring * KEYPAGE, KEYPAGE);
                a_ring = (a_ring + 1) % RINGP;
                head = head == FLY ? 1 : head + 1;
                ++fly;
                ++q;
            } else if (fly && ncrisc_noc_read_with_transaction_id_flushed(noc_index, tail)) {
                tail = tail == FLY ? 1 : tail + 1;
                --fly;
                cb_push_back(KR, 1);
            }
        }
        noc_async_read_set_trid(0);
        for (; q & 3; ++q) {  // the scores are computed for 4 blocks at a time
            cb_reserve_back(KR, 1);
            cb_push_back(KR, 1);
            a_ring = (a_ring + 1) % RINGP;
        }
    }
#endif
    uint32_t own_at[NB];
    for (uint32_t i = 0; i < J.n; ++i) own_at[i] = own_group(J, i, chip, pt);
    Units u{B, me, 0, DONE_A, arg(A_LAT) + pool_of(J.sub) * arg(A_LATS), J};
    u.run(own_at);
    noc_async_writes_flushed();
}
}  // namespace dsa
