// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch TX(d, l)'s choice on the TX core's TRISC: a queue of commands in L1 for the reader (NCRISC,
// kvd3_txr.cpp), which only moves data. The UNPACK TRISC runs it; MATH and PACK exit. Every decision reads small L1
// words only (published counts, done counts, landing credits):
//   - take a published staging slot (producers 0..P-1 class 0, my workers W(f, l, k) the rest), deepest class first,
//     whose class has a free landing slot on one of the neighbour's K workers; its landing slot is reserved here, in
//     command order, which is the order the reader hands the buffers to the writer;
//   - close class c (an END(c) for each neighbour worker) once every producer is done with c and every slot it
//     published is taken; classes close in order;
//   - done once every class is closed and every packet has been credited back by the neighbour.
// Queue (kvd3_common.hpp kRq*): header word 0 produced (here), word 16 consumed (the reader); kRqN commands of 8 words:
// type (0 read, 1 END, 2 done), producer, class, worker, staging offset, landing address, sequence stamp.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "kvd3_common.hpp"
#include "kvd_stats.hpp"

using namespace kvd;
using namespace kvd3;

void kernel_main() {
#ifdef TRISC_UNPACK
    constexpr uint32_t L = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t B = get_compile_time_arg_val(4);
    constexpr uint32_t pool = get_compile_time_arg_val(5);
    constexpr uint32_t stage = get_compile_time_arg_val(6);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(8);
    constexpr uint32_t cb_pool = get_compile_time_arg_val(9);
    constexpr uint32_t cb_rq = get_compile_time_arg_val(10);
    constexpr uint32_t pstage = get_compile_time_arg_val(11);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(12);
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
    if (get_arg_val<uint32_t>(0) == 0) {
        return;  // (another chip's TX core)
    }
    const uint32_t d = get_arg_val<uint32_t>(1);
    const uint32_t l = get_arg_val<uint32_t>(2);
    const uint32_t n_workers = get_arg_val<uint32_t>(3 + 2 * 4 * K);

    cb_wait_front(cb_rq, 1);  // the reader's release: after the chip barrier, the queue zeroed
    const uint32_t rq = align64(get_tile_l1_byte_address(get_operand_id(cb_rq), 0));
    const uint32_t ctrl = get_tile_l1_byte_address(get_operand_id(cb_ctrl), 0);
    const uint32_t pool_base = align64(get_tile_l1_byte_address(get_operand_id(cb_pool), 0));
    auto* cw = reinterpret_cast<volatile uint32_t*>(ctrl);
    auto* rqh = reinterpret_cast<volatile uint32_t*>(rq);

    // (in an L1 CB, not the TRISC's 4 KB local memory, which the stack shares: kvd3_common.hpp txr_scratch_words)
    auto* scr = reinterpret_cast<uint32_t*>(get_tile_l1_byte_address(get_operand_id(cb_scr), 0));
    auto(*sent)[G] = reinterpret_cast<uint32_t(*)[G]>(scr);
    auto(*pulled)[G] = reinterpret_cast<uint32_t(*)[G]>(scr + K * G);
    uint32_t* cls_pulled = scr + (K + P + 4 * K) * G;
    uint32_t* rr = cls_pulled + G;
    uint32_t* cursor = rr + G;
    for (uint32_t c = 0; c < G; ++c) {
        cls_pulled[c] = 0;
        rr[c] = 0;
        cursor[c] = 0;
        for (uint32_t k = 0; k < K; ++k) {
            sent[k][c] = 0;
        }
        for (uint32_t p = 0; p < P + 4 * K; ++p) {
            pulled[p][c] = 0;
        }
    }
    uint32_t prod = 0, total_pulled = 0;
    auto room = [&]() { return prod - rqh[kRqConsumed] < kRqN; };
    auto emit = [&](uint32_t type, uint32_t p, uint32_t c, uint32_t k, uint32_t off) {
        auto* e = rqh + kRqHdrWords + (prod % kRqN) * kRqWords;
        e[0] = type;
        e[1] = p;
        e[2] = c;
        e[3] = k;
        e[4] = off;
        e[5] = pool_base + pool_offset(c, sent[k][c] % pool, pool, sbytes);
        ++sent[k][c];
        e[6] = kSeqMagic | sent[k][c];
        asm volatile("fence" ::: "memory");
        rqh[kRqProduced] = ++prod;
    };
    auto pick_worker = [&](uint32_t c) -> int32_t {
        uint32_t k = rr[c];
        for (uint32_t n = 0; n < K; ++n) {
            if (sent[k][c] - cw[tx_credit(k, c)] < pool) {
                rr[c] = k + 1 == K ? 0 : k + 1;
                return static_cast<int32_t>(k);
            }
            k = k + 1 == K ? 0 : k + 1;
        }
        return -1;
    };
#ifdef KVD_STATS
    uint32_t tprev = 0, st_state = 0, st_send = 0, st_cred = 0, st_room = 0, st_idle = 0;
    const uint32_t t_start = KVD_NOW();
    bool cred_block = false;
    // the timeline (25 us bins: idle and credit-blocked time) and, per class, the first and last pull and the
    // idle time that class's arrival ended (the rest of the idle time is the tail: END, credits back)
    uint32_t* ibin = cursor + G;
    uint32_t* cbin = ibin + kTxrBins;
    uint32_t* c_first = cbin + kTxrBins;
    uint32_t* c_last = c_first + G;
    uint32_t* c_wait = c_last + G;
    uint32_t* c_done = c_wait + G;   // every producer done with class c (relative, cycles)
    uint32_t* c_close = c_done + G;  // this TX sent its END(c)s
    for (uint32_t i = 0; i < kTxrBins; ++i) {
        ibin[i] = 0;
        cbin[i] = 0;
    }
    for (uint32_t c = 0; c < G; ++c) {
        c_first[c] = 0;
        c_last[c] = 0;
        c_wait[c] = 0;
        c_done[c] = 0;
        c_close[c] = 0;
    }
    uint32_t pend_idle = 0;
    int32_t first_c = -1;
#endif
    auto try_class = [&](uint32_t c) -> bool {
        if (cw[tx_cls_pub(c)] == cls_pulled[c]) {
            return false;
        }
        const uint32_t lo = c == 0 ? 0 : P, count = c == 0 ? P : 4 * K;
        uint32_t j = cursor[c];
        for (uint32_t n = 0; n < count; ++n) {
            const uint32_t p = lo + j;
            if (cw[tx_pub(p, c)] != pulled[p][c]) {
                const int32_t k = pick_worker(c);
#ifdef KVD_STATS
                if (k < 0) {
                    cred_block = true;
                }
#endif
                if (k < 0) {
                    return false;
                }
                const uint32_t off = c == 0
                                         ? origin_slot_off(d * L + l, pulled[p][c] % pstage, G, stage, pstage, sbytes)
                                         : stage_offset(d, c, pulled[p][c] % stage_depth(c, stage), G, stage, sbytes);
                ++pulled[p][c];
                ++cls_pulled[c];
#ifdef KVD_STATS
                {
                    const uint32_t tp = KVD_NOW() - t_start;
                    if (c_first[c] == 0) {
                        c_first[c] = tp;
                    }
                    c_last[c] = tp;
                    if (first_c < 0) {
                        first_c = static_cast<int32_t>(c);
                    }
                }
#endif
                ++total_pulled;
                cursor[c] = cw[tx_pub(p, c)] != pulled[p][c] ? j : (j + 1 == count ? 0 : j + 1);
                emit(0, p, c, static_cast<uint32_t>(k), off);
                return true;
            }
            j = j + 1 == count ? 0 : j + 1;
        }
        return false;
    };
    uint32_t last_c = G - 1;
    auto choose = [&]() -> bool {
        if (cw[kTxPubTotal] == total_pulled) {
            return false;
        }
        if (try_class(last_c)) {
            return true;
        }
        for (uint32_t ci = 0; ci < G; ++ci) {
            const uint32_t c = G - 1 - ci;  // deepest first
            if (try_class(c)) {
                last_c = c;
                return true;
            }
        }
        return false;
    };
    uint32_t closed = 0, end_sent = 0;
    while (true) {
        bool moved = false;
#ifdef KVD_STATS
        const uint32_t tn = KVD_NOW();
        if (tprev) {  // the last round's time: sending, blocked on the neighbour's credits, no room, or nothing
                      // published
            (st_state == 1 ? st_send : st_state == 2 ? st_cred : st_state == 3 ? st_room : st_idle) += tn - tprev;
            uint32_t b = (tprev - t_start) / (25 * 1350);
            b = b > kTxrBins - 1 ? kTxrBins - 1 : b;
            if (st_state == 0) {
                ibin[b] += tn - tprev;
                pend_idle += tn - tprev;
            } else if (st_state == 2) {
                cbin[b] += tn - tprev;
            }
        }
        tprev = tn;
        for (uint32_t c = 0; c < G; ++c) {
            if (c_done[c] == 0 && cw[tx_done(c)] >= (c == 0 ? P : n_workers)) {
                c_done[c] = tn - t_start;
            }
        }
        cred_block = false;
        first_c = -1;
        const bool had_room = room();
#endif
        while (room() && choose()) {
            moved = true;
        }
#ifdef KVD_STATS
        st_state = moved ? 1 : cred_block ? 2 : !had_room ? 3 : 0;
        if (moved && first_c >= 0) {
            c_wait[first_c] += pend_idle;
            pend_idle = 0;
        }
#endif
        if (moved) {
            continue;
        }
#ifdef KVD_COUNT_END
        // no END: done once the global stop is in, every published slot is taken and every packet credited back
        if (cw[kStop] != 0 && room() && cw[kTxPubTotal] == total_pulled) {
            bool all_back = true;
            for (uint32_t k = 0; k < K && all_back; ++k) {
                for (uint32_t c = 0; c < G; ++c) {
                    if (cw[tx_credit(k, c)] != sent[k][c]) {
                        all_back = false;
                        break;
                    }
                }
            }
            if (all_back) {
                auto* e = rqh + kRqHdrWords + (prod % kRqN) * kRqWords;
                e[0] = 2;
                asm volatile("fence" ::: "memory");
                rqh[kRqProduced] = ++prod;
                break;
            }
        }
        continue;
#endif
        // close classes in order (END commands go behind every class-c read)
        while (closed < KVD_GEFF_V) {
            const uint32_t c = closed;
            const uint32_t producers = c == 0 ? P : n_workers;
            if (cw[tx_done(c)] < producers || cw[tx_cls_pub(c)] != cls_pulled[c]) {
                break;
            }
            while (end_sent < K && room() && sent[end_sent][c] - cw[tx_credit(end_sent, c)] < pool) {
                emit(1, 0, c, end_sent, 0);
                ++end_sent;
            }
            if (end_sent < K) {
                break;
            }
            end_sent = 0;
#ifdef KVD_STATS
            c_close[closed] = KVD_NOW() - t_start;
#endif
            ++closed;
        }
        if (closed == KVD_GEFF_V && room()) {
            bool all_back = true;
            for (uint32_t k = 0; k < K && all_back; ++k) {
                for (uint32_t c = 0; c < G; ++c) {
                    if (cw[tx_credit(k, c)] != sent[k][c]) {
                        all_back = false;
                        break;
                    }
                }
            }
            if (all_back) {
                auto* e = rqh + kRqHdrWords + (prod % kRqN) * kRqWords;
                e[0] = 2;
                asm volatile("fence" ::: "memory");
                rqh[kRqProduced] = ++prod;
                break;
            }
        }
    }
#ifdef KVD_STATS
    DPRINT("KVR {} {} {} {} {} {} {} {}\n", d, l, KVD_NOW() - t_start, st_send, st_cred, st_room, st_idle, pend_idle);
    for (uint32_t r = 0; r < kTxrBins; r += 8) {
        DPRINT(
            "KVI {} {} {} {} {} {} {} {} {} {} {}\n",
            d,
            l,
            r,
            ibin[r],
            ibin[r + 1],
            ibin[r + 2],
            ibin[r + 3],
            ibin[r + 4],
            ibin[r + 5],
            ibin[r + 6],
            ibin[r + 7]);
    }
    for (uint32_t r = 0; r < kTxrBins; r += 8) {
        DPRINT(
            "KVQ {} {} {} {} {} {} {} {} {} {} {}\n",
            d,
            l,
            r,
            cbin[r],
            cbin[r + 1],
            cbin[r + 2],
            cbin[r + 3],
            cbin[r + 4],
            cbin[r + 5],
            cbin[r + 6],
            cbin[r + 7]);
    }
    for (uint32_t c = 0; c < G; ++c) {
        DPRINT(
            "KVS {} {} {} {} {} {} {} {} {}\n",
            d,
            l,
            c,
            cls_pulled[c],
            c_first[c],
            c_last[c],
            c_wait[c],
            c_done[c],
            c_close[c]);
    }
#endif
#endif
}
