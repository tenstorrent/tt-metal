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

// C: LG_SEM, LG_TARGET, TR, LTB (fp32 [TR, 32] tile bytes), BATCH, STEP, DONE_SEM, DBG (probe marks 20-23).
// runtime args at RT: LBUF address, TBUF address, first row, leader noc x, leader noc y
template <class C>
FORCE_INLINE void moe_route() {
    const uint32_t lbuf = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t tbuf = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t row0 = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t lx = get_arg_val<uint32_t>(C::RT + 3), ly = get_arg_val<uint32_t>(C::RT + 4);
    qmk::sem_wait_ge(C::LG_SEM, C::LG_TARGET);
    invalidate_l1_cache();
    if constexpr (C::DBG) {
        qmk::mark(20);  // logits landed
    }
    volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lbuf);
    volatile tt_l1_ptr uint32_t* tb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbuf);
    constexpr uint32_t TW = C::LTB / 4;
    for (uint32_t r = row0; r < C::BATCH; r += C::STEP) {
        uint32_t ids[qmk_moe::TOPK], wts[qmk_moe::TOPK];
        const uint32_t o0 = qmk_moe::f32_word(r, 0, C::TR), o1 = qmk_moe::f32_word(r, 16, C::TR);
        const uint32_t o[2] = {o0, o1};
        qmk_moe::topk8(
            [&](uint32_t sg) { return reinterpret_cast<const uint32_t*>(lbuf) + (sg >> 1) * TW + o[sg & 1]; },
            16,
            ids,
            wts,
            [&](uint32_t) {
                if constexpr (C::DBG) {
                    qmk::mark(23);  // the scan
                }
            });
        if constexpr (C::DBG) {
            qmk::mark(21);  // top-8 + weights of the row
        }
        for (uint32_t k = 0; k < qmk_moe::TOPK; ++k) {
            tb[r * qmk_moe::TOPK + k] = ids[k];
            tb[256 + r * qmk_moe::TOPK + k] = wts[k];
        }
        tb[512 + r] = qmk_moe::sigmoid_bits(lg[8 * TW + o0]);
        if constexpr (C::DBG) {
            qmk::mark(22);  // sigmoid
        }
        noc_async_write(tbuf + 32 * r, get_noc_addr(lx, ly, tbuf + 32 * r), 32);
        noc_async_write(tbuf + 1024 + 32 * r, get_noc_addr(lx, ly, tbuf + 1024 + 32 * r), 32);
        noc_async_write(tbuf + 2048 + 4 * r, get_noc_addr(lx, ly, tbuf + 2048 + 4 * r), 4);
    }
    noc_async_write_barrier();
    qmk::sem_inc(lx, ly, C::DONE_SEM);
    qmk::mark(C::MARK);
}
#endif
