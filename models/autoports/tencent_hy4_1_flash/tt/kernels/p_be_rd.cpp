// Prefill, two exchanges between the chips with the layer boundary beside them, first data movement core of every core. The boundary of
// a tile row starts when its four parts are here (counted per core: ARR), and its outputs leave for all chips as soon as they are made,
// behind the first exchange's packets. Tables: tt/prefill/shuffle.py both().
//  - lane cores (LANE; none of them has a boundary): the runs of both exchanges into the ring, those of the second when their source core
//    has raised its flag here. p_s_tx.cpp sends them.
//  - the others: what stays on the chip for the first exchange; the boundary's start (H_IN); images of the next stages; when the boundary
//    is through (H_FIN), the flags at the lanes, then its outputs to the cores of this chip, each of which gets one count (ARR2).
// Everything both exchanges and the boundary read or write lies apart in L1 (frame.py Edge): a faster chip's packets of the second exchange
// may land while this chip is still in the first. No multicasts here (the rule: p_mc.hpp).
#include "p_load.hpp"
#include "p_s.hpp"
// Why a lane never takes an old flag for a new one: FLAG holds counts, among the control words, where no prefill program puts data; when
// decode has used the block, all of them are zeroed on all chips, SEQ too, with nothing running (arena.py load). Every core that is not a lane adds one to its word at each lane in every such program, with a boundary
// or without (which cores have one depends on the chunk's size), and stays until the additions are acknowledged. So before a program
// starts, every word equals SEQ as the last program left it; the lane adds one to SEQ, and only this program's flag brings the word there.
#ifndef LANE
constexpr uint32_t H_IN = 14, H_FIN = 15;  // as in p_b.hpp
inline void flags(uint32_t at) {
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t l = get_common_arg_val<uint32_t>(LANES_AT + i);
        noc_semaphore_inc(get_noc_addr(l & 0xff, l >> 8, at), 1);
    }
}
#endif
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), C = B + get_common_arg_val<uint32_t>(1), S = B + get_common_arg_val<uint32_t>(2);
    const uint32_t table = get_common_arg_val<uint32_t>(3), pages = get_common_arg_val<uint32_t>(4), core = get_arg_val<uint32_t>(0);
    constexpr uint32_t PAGE = 16384;
    volatile uint32_t *st = W32(C + S_STAMP), *cnt = W32(C + S_CNT);
    st[0] = get_timestamp_32b();
    const uint32_t first = get_arg_val<uint32_t>(1), off = get_arg_val<uint32_t>(2), bytes = get_arg_val<uint32_t>(3);
    for (uint32_t p = 0; p * PAGE < bytes; ++p) {
        const uint32_t i = first + p, n = bytes - p * PAGE;
        noc_async_read(get_noc_addr_from_bank_id<true>(i & 7, table + (i >> 3) * PAGE + off), S + p * PAGE, n < PAGE ? n : PAGE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile uint32_t* h = W32(S);
    const uint32_t nl = h[0], pulls = h[1] & 0xffff, pushes = h[1] >> 16, had2 = W32(C + S_EXP2)[0], want = W32(C + S_EXP)[0] + h[2], want2 = had2 + h[3];
    W32(C + S_EXP)[0] = want;
    W32(C + S_EXP2)[0] = want2;
    volatile uint32_t* e = h + 4;
#ifdef LANE
    const uint32_t ring = S + pages * PAGE, seq = ++W32(C + S_SEQ)[0];
    W32(C + S_TABLE)[0] = S;
    W32(C + S_HEAD)[0] = 0;
    W32(C + S_TAIL)[0] = 0;
    W32(C + S_TABLE)[1] = 1;  // the sender may start
    uint32_t asked = 0, landed = 0, packet = 0, fill = 0, whole = 0, mine = 0;  // as in p_s_rd.cpp; packets of the first exchange
    bool waited = false;
    while (landed < nl) {
        invalidate_l1_cache();
        if (asked < nl && asked - landed < 8 && packet - W32(C + S_TAIL)[0] < S_SLOTS) {
            volatile uint32_t* w = e + 4 * asked;
            const uint32_t from = w[3];  // second exchange: its source core + 1
            if (from && (int32_t)(W32(C + S_FLAG)[from - 1] - seq) < 0) {
                waited = true;
            } else {
                if (from) {
                    ++cnt[waited];
                    if ((int32_t)(W32(C + S_TAIL)[0] - mine) < 0) ++cnt[2];
                    waited = false;
                }
                noc_async_read_set_trid(1 + asked % 8);
                noc_async_read(get_noc_addr(w[0] & 0xff, w[0] >> 8 & 0xff, B + (w[1] & 0xffff) * 64), ring + packet % S_SLOTS * S_PKT + fill, w[2] & 0xffff);
                ++asked;
                if (w[2] & S_MORE) fill += w[2] & 0xffff;
                else fill = 0, ++packet;
                if (!from) mine = packet;
            }
        }
        if (landed < asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % 8))
            if (!(e[4 * landed++ + 2] & S_MORE)) W32(C + S_HEAD)[0] = ++whole;
    }
    noc_async_read_set_trid(0);
#endif
    e += 4 * nl;
    for (uint32_t i = 0; i < pulls; ++i, e += 4) noc_async_read(get_noc_addr(e[0] & 0xff, e[0] >> 8 & 0xff, B + (e[1] & 0xffff) * 64), B + (e[1] >> 16) * 64, e[2]);
    noc_async_read_barrier();
    wait_ge(C + S_ARR, want);
    st[1] = get_timestamp_32b();
#ifndef LANE
    const bool boundary = get_arg_val<uint32_t>(4);
    if (boundary) {
        invalidate_l1_cache();
        if ((int32_t)(W32(C + S_ARR2)[0] - had2) > 0) ++cnt[3];
        cb_reserve_back(H_IN, 1);
        cb_push_back(H_IN, 1);
    }
#endif
    load_images(B, core, 5);
#ifndef LANE
    if (boundary) {
        cb_wait_front(H_FIN, 1);
        cb_pop_front(H_FIN, 1);
        st[3] = get_timestamp_32b();
        flags(C + S_FLAG + core * 4);
        for (uint32_t i = 0; i < pushes; ++i) noc_async_write(B + (e[4 * i + 1] & 0xffff) * 64, get_noc_addr(e[4 * i] >> 16 & 0xff, e[4 * i] >> 24, B + (e[4 * i + 1] >> 16) * 64), e[4 * i + 2] & 0xffff);
        noc_async_write_barrier();  // a count may overtake the data written before it
        for (uint32_t i = 0; i < pushes; ++i)
            if (e[4 * i + 2] >> 24 & 1) noc_semaphore_inc(get_noc_addr(e[4 * i] >> 16 & 0xff, e[4 * i] >> 24, C + S_ARR2), 1);
    } else {
        flags(C + S_FLAG + core * 4);  // keeps the count; nobody waits for it
    }
    noc_async_atomic_barrier();
#endif
    wait_ge(C + S_ARR2, want2);
    st[2] = get_timestamp_32b();
}
