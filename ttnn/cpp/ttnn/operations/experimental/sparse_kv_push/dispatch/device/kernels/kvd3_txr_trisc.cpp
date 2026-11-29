// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch v3 TX reader's choice on a TX core's TRISC (KVD3=RTRISC=1, LANES=1): kvd3_txr.cpp's choose and
// class close, as a queue of commands in L1 for the reader (NCRISC), which only moves data (NoC reads of the chosen
// staging slots, frees, stamps, hand-over to the writer). The UNPACK TRISC runs it; MATH and PACK exit. Every
// decision reads small L1 words only (published counts, done counts, landing credits); the landing slot of each
// command is reserved here, in command order, which is the order the reader hands the buffers to the writer.
// Queue (kvd3_common.hpp kRq*): header word 0 produced (here), word 16 consumed (the reader); kRqN commands of 8 words:
// type (0 read, 1 END, 2 done), producer, class, worker, staging offset, landing address, sequence stamp.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "kvd3_common.hpp"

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
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
    constexpr uint32_t lane = 0, kb = 0, ke = K;  // (LANES=1)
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

    uint32_t sent[K][G], pulled[P + 4 * K][G], cls_pulled[G], rr[G], cursor[G];
    for (uint32_t c = 0; c < G; ++c) {
        cls_pulled[c] = 0;
        rr[c] = kb;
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
        e[5] = pool_base + pool_offset(c, sent[k][c] % pool_depth(c, pool), pool, sbytes);
        ++sent[k][c];
        e[6] = kSeqMagic | sent[k][c];
        asm volatile("fence" ::: "memory");
        rqh[kRqProduced] = ++prod;
    };
    auto pick_worker = [&](uint32_t c) -> int32_t {
        uint32_t k = rr[c];
        for (uint32_t n = kb; n < ke; ++n) {
            if (sent[k][c] - cw[tx_credit(k, c)] < pool_depth(c, pool)) {
                rr[c] = k + 1 == ke ? kb : k + 1;
                return static_cast<int32_t>(k);
            }
            k = k + 1 == ke ? kb : k + 1;
        }
        return -1;
    };
    auto try_class = [&](uint32_t c) -> bool {
        if (cw[tx_cls_pub(lane, c)] == cls_pulled[c]) {
            return false;
        }
        const uint32_t lo = c == 0 ? 0 : P, hi = c == 0 ? P : P + 4 * K;
        const uint32_t count = hi - lo;
        uint32_t j = cursor[c];
        for (uint32_t n = 0; n < count; ++n) {
            const uint32_t p = lo + j;
            if (cw[tx_pub(p, c)] != pulled[p][c]) {
                const int32_t k = pick_worker(c);
                if (k < 0) {
                    return false;
                }
                const uint32_t off = c == 0
                                         ? planner_slot_off(p, d * L + l, pulled[p][c] % pstage, pstage, sbytes)
                                         : stage_offset(d, c, pulled[p][c] % stage_depth(c, stage), G, stage, sbytes);
                ++pulled[p][c];
                ++cls_pulled[c];
                ++total_pulled;
                cursor[c] = cw[tx_pub(p, c)] != pulled[p][c] ? j : (j + 1 == count ? 0 : j + 1);
                emit(0, p, c, static_cast<uint32_t>(k), off);
                return true;
            }
            j = j + 1 == count ? 0 : j + 1;
        }
        return false;
    };
#ifdef KVD3_LEAF
    // leaf slots (pseudo-classes G + r): first, no landing credit (kvd3_txr.cpp try_leaf)
    uint32_t lpulled[P + 4 * K][kLeafWs], lcls[kLeafWs], lcur = 0;
    for (uint32_t r = 0; r < kLeafWs; ++r) {
        lcls[r] = 0;
        for (uint32_t p = 0; p < P + 4 * K; ++p) {
            lpulled[p][r] = 0;
        }
    }
    auto try_leaf = [&]() -> bool {
        for (uint32_t r = 0; r < kLeafWs; ++r) {
            const uint32_t c = G + r;
            if (cw[tx_cls_pub(lane, c)] == lcls[r]) {
                continue;
            }
            for (uint32_t n = 0; n < 4 * K; ++n) {
                const uint32_t p = P + (lcur + n) % (4 * K);
                if (cw[tx_pub(p, c)] != lpulled[p][r]) {
                    auto* e = rqh + kRqHdrWords + (prod % kRqN) * kRqWords;
                    e[0] = 0;
                    e[1] = p;
                    e[2] = c;
                    e[3] = 0;
                    e[4] = leaf_slot_off(d, r, lpulled[p][r] % kLeafStage, G, stage, sbytes, row_bytes);
                    e[5] = 0;
                    e[6] = 0;
                    asm volatile("fence" ::: "memory");
                    rqh[kRqProduced] = ++prod;
                    ++lpulled[p][r];
                    ++lcls[r];
                    ++total_pulled;
                    lcur = (lcur + n + 1) % (4 * K);
                    return true;
                }
            }
        }
        return false;
    };
    auto leaf_done = [&]() {
        for (uint32_t r = 0; r < kLeafWs; ++r) {
            if (cw[tx_done(lane, G + r)] < n_workers || cw[tx_cls_pub(lane, G + r)] != lcls[r]) {
                return false;
            }
        }
        return true;
    };
#endif
    uint32_t last_c = G - 1;
    auto choose = [&]() -> bool {
        if (cw[tx_pub_total(lane)] == total_pulled) {
            return false;
        }
#ifdef KVD3_LEAF
        if (try_leaf()) {
            return true;
        }
#endif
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
    uint32_t closed = 0, end_sent = kb;
    while (true) {
        bool moved = false;
        while (room() && choose()) {
            moved = true;
        }
        if (moved) {
            continue;
        }
        // close classes in order (END commands go behind every class-c read of this lane)
        while (closed < G) {
            const uint32_t c = closed;
            const uint32_t producers = c == 0 ? P : n_workers;
            if (cw[tx_done(lane, c)] < producers || cw[tx_cls_pub(lane, c)] != cls_pulled[c]) {
                break;
            }
            while (end_sent < ke && room() && sent[end_sent][c] - cw[tx_credit(end_sent, c)] < pool_depth(c, pool)) {
                emit(1, 0, c, end_sent, 0);
                ++end_sent;
            }
            if (end_sent < ke) {
                break;
            }
            end_sent = kb;
            ++closed;
        }
#ifdef KVD3_LEAF
        if (closed == G && room() && leaf_done()) {
#else
        if (closed == G && room()) {
#endif
            bool all_back = true;
            for (uint32_t k = kb; k < ke && all_back; ++k) {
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
#endif
}
