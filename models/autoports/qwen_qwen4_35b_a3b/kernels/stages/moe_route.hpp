// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qmk MoE router selection (host side tt/mk/moe_stage.py RouterSelect; math in stages/moe_math.hpp).
// The router matvec (x @ [W_gate^T | w_sg^T], fp32, 9 [TR, 32] tiles: logits in columns 0-255, the shared-gate logit
// z in column 256) lands in LBUF on every router core (OutL1, semaphore LG_SEM). Each (core, RISC) worker takes rows
// row0, row0 + STEP, ... < BATCH: top-8 ids + renormalised weights + sg = sigmoid(z), written into its own copy of the
// top-k buffer TBUF (u32 [544]: ids [B][8] at word 0, weights fp32 [B][8] at word 256, sg fp32 [B] at word 512) and
// copied to the same offsets of the leader's TBUF; then the leader's DONE_SEM += 1 (the top-k broadcast waits for
// every worker). Identical on every chip: replicated x and weights, integer math.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
namespace qmk_moe {
FORCE_INLINE uint32_t
f32_word(uint32_t r, uint32_t c, uint32_t tr) {  // word of element (r, c) of an fp32 [tr, 32] tile
    const uint32_t fr = tr < 16 ? tr : 16;
    return ((r / fr) * 2 + (c >> 4)) * fr * 16 + (r % fr) * 16 + (c & 15);
}
}  // namespace qmk_moe

// C: LG_SEM, LG_TARGET, TR, LTB (fp32 [TR, 32] tile bytes), BATCH, STEP, P, OWN_SEM, DONE_SEM, DBG (marks 20-24).
// runtime args at RT: LBUF address, TBUF address, row, leader noc (x, y), part, row owner noc (x, y), owner PART sem.
//   P == 1: rows row, row + STEP, ... (whole rows per worker).
//   P > 1:  one task per worker: (row, part) scans logits [256 part / P, 256 (part + 1) / P); parts > 0 send their
//           sorted top-8 (keys | ids, 64 B at word 1024 + 16 (row P + part) of TBUF) to the row owner (part 0) and
//           increment its OWN_SEM; the last part also computes sg; the owner merges the P lists and finalises.
template <class C>
FORCE_INLINE void moe_route() {
    const uint32_t lbuf = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t tbuf = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t row0 = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t lx = get_arg_val<uint32_t>(C::RT + 3), ly = get_arg_val<uint32_t>(C::RT + 4);
    const uint32_t part = get_arg_val<uint32_t>(C::RT + 5);
    const uint32_t ox = get_arg_val<uint32_t>(C::RT + 6), oy = get_arg_val<uint32_t>(C::RT + 7);
    const uint32_t osem = get_arg_val<uint32_t>(C::RT + 8);
    qmk::sem_wait_ge(C::LG_SEM, C::LG_TARGET);
    invalidate_l1_cache();
    if constexpr (C::DBG) {
        qmk::mark(20);  // logits landed
    }
    volatile tt_l1_ptr uint32_t* tb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbuf);
    constexpr uint32_t TW = C::LTB / 4;
    const uint32_t* lg = reinterpret_cast<const uint32_t*>(lbuf);
    auto put = [&](uint32_t w, uint32_t bytes) {  // TBUF words [w, w + bytes / 4) -> the leader's
        noc_async_write(tbuf + 4 * w, get_noc_addr(lx, ly, tbuf + 4 * w), bytes);
    };
    auto finish = [&](uint32_t r, const qmk_moe::Top8& t) {  // ids + weights of row r -> the leader
        if constexpr (C::DBG) {
            qmk::mark(24);  // the row's top-8 known (P > 1: merged), before the weights
        }
        uint32_t wts[qmk_moe::TOPK];
        t.weights(wts);
        for (uint32_t k = 0; k < qmk_moe::TOPK; ++k) {
            tb[r * qmk_moe::TOPK + k] = t.id[k];
            tb[256 + r * qmk_moe::TOPK + k] = wts[k];
        }
        if constexpr (C::DBG) {
            qmk::mark(21);  // top-8 + weights of the row
        }
        put(r * qmk_moe::TOPK, 32);
        put(256 + r * qmk_moe::TOPK, 32);
    };
    auto sigmoid = [&](uint32_t r) {
        tb[512 + r] = qmk_moe::sigmoid_bits(lg[8 * TW + qmk_moe::f32_word(r, 0, C::TR)]);
        if constexpr (C::DBG) {
            qmk::mark(22);  // sigmoid
        }
        put(512 + r, 4);
    };
    auto seg_of = [&](uint32_t r) {
        const uint32_t o0 = qmk_moe::f32_word(r, 0, C::TR), o1 = qmk_moe::f32_word(r, 16, C::TR);
        return [=](uint32_t sg) { return lg + (sg >> 1) * TW + ((sg & 1) ? o1 : o0); };
    };
    bool signal = true;
    if constexpr (C::P == 1) {
        for (uint32_t r = row0; r < C::BATCH; r += C::STEP) {
            qmk_moe::Top8 t;
            t.scan(seg_of(r), 0, 16);
            if constexpr (C::DBG) {
                qmk::mark(23);  // the scan
            }
            finish(r, t);
            sigmoid(r);
        }
    } else {
        constexpr uint32_t SP = 16 / C::P;
        const uint32_t r = row0;
        qmk_moe::Top8 t;
        t.scan(seg_of(r), part * SP, part * SP + SP);
        if constexpr (C::DBG) {
            qmk::mark(23);  // the scan
        }
        const uint32_t cw = 1024 + 16 * r * C::P;  // the row's candidate lists in TBUF (words)
        if (part > 0) {
            for (uint32_t j = 0; j < qmk_moe::TOPK; ++j) {
                tb[cw + 16 * part + j] = t.key[j];
                tb[cw + 16 * part + 8 + j] = t.id[j];
            }
            const uint32_t a = tbuf + 4 * (cw + 16 * part);
            noc_async_write(a, get_noc_addr(ox, oy, a), 64);
            noc_async_write_barrier();
            qmk::sem_inc(ox, oy, osem);
            if (part == C::P - 1) {
                sigmoid(r);
            } else {
                signal = false;
            }
        } else {
            qmk::sem_wait_ge(C::OWN_SEM, C::P - 1);
            invalidate_l1_cache();
            qmk_moe::Top8 m;
            qmk_moe::merge8(
                C::P,
                [&](uint32_t p, uint32_t j) { return p == 0 ? t.key[j] : tb[cw + 16 * p + j]; },
                [&](uint32_t p, uint32_t j) { return p == 0 ? t.id[j] : tb[cw + 16 * p + 8 + j]; },
                m);
            finish(r, m);
        }
    }
    noc_async_write_barrier();
    if (signal) {
        qmk::sem_inc(lx, ly, C::DONE_SEM);
    }
    qmk::mark(C::MARK);
}
#endif
