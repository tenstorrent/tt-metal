// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Context of the DFlash drafter for the chunk the layers have just run (reference/DRAFTER.md, "One step" 1-3), on the
// same 104 cores. c = fc(taps): chip q computes column pair q of each core's 8 columns, so an all-gather completes c.
// Then rms norm (hidden_norm's gain is folded into the weights behind it) and one matmul for k and v of the 5 drafter
// layers: streams 0..19 hold one KV head's k (even) or v (odd) each.
#include "compute.hpp"

// [R, 208] x [208, ct] over the ring, groups of 8 or 4 K-tiles by gc columns of which ct are real, added up in P
template <ckernel::MathFidelity F>
void mm_ctx(uint32_t ct, uint32_t gc, bool first) {
    const uint32_t kg = 24 / gc, gb = 8 / kg;
    mm_init<F>(CB_IN, CB_W, 0, ct, 1, 8);
    out_fmt(CB_A32);
    pack_reconfig_l1_acc(first ? 0 : 1);
    for (uint32_t b = 0; b < 26; ++b) {
        cb_wait_front(CB_IN, 8 * R);
        w_wait(gb);
        const uint32_t left = groups_left(CB_W, 24);
        for (uint32_t i = 0; i < R; ++i) {
            tile_regs_acquire();
            for (uint32_t g = 0; g < gb; ++g) mm<F>(CB_IN, CB_W, i * 8 + g * kg, at_group(g, left), 0, ct, 1, 8, kg, gc);
            to_pack();
            for (uint32_t t = 0; t < ct; ++t) put(t, CB_A32, P + i * ct + t);
            tile_regs_release();
        }
        if (b == 0) pack_reconfig_l1_acc(1);
        w_pop(gb);
        cb_pop_front(CB_IN, 8 * R);
    }
    pack_reconfig_l1_acc(0);
}
// n fp32 tiles -> bf16 or bfp8, `per` to a DEST section
void copy_tiles(uint32_t from, uint32_t cb_out, uint32_t out, uint32_t n, uint32_t per) {
    copy_fmt();
    out_fmt(cb_out);
    for (uint32_t t = 0; t < n; t += per) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < per; ++d) copy_tile(CB_D32, from + t + d, d);
        to_pack();
        for (uint32_t d = 0; d < per; ++d) put(d, cb_out, out + t + d);
        tile_regs_release();
    }
}

void kernel_main() {
    s = get_arg_val<uint32_t>(0);
    team = get_arg_val<uint32_t>(1);
    me = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN, CB_W, CB_A32);
    for (uint32_t k = 0; k < 5; ++k) {
        td_wait();  // the tap in X
        copy_tiles(X, CB_A16, XN, 8 * R, 4);
        tc_push();
        mm_ctx<CTX_FID>(2, 3, k == 0);
    }
    packed();
    copy_tiles(P, CB_A16, AGR + me * 2 * R, 2 * R, 2);
    packed();
    tc_push();
    td_wait();  // all-gather complete
    token_sums(AGR, 0);
    norm_scale(EPS5);
    bin_fmt(CB_A32, CB_A16);
    mul_init(CB_A32, CB_A16, true);
    out_fmt(CB_A16);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < 8; c += 4) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) mul_tiles(CB_A32, CB_A16, BC + i, AGR + qi(i, c + t), t);
            to_pack();
            for (uint32_t t = 0; t < 4; ++t) put(t, CB_A16, XN + i * 8 + c + t);
            tile_regs_release();
        }
    }
    tc_push();
    if (s >= 20) {
        for (uint32_t b = 0; b < 26; ++b) { cb_wait_front(CB_IN, 8 * R); cb_pop_front(CB_IN, 8 * R); }
        return;
    }
    mm_ctx<CTX_FID>(4, 6, true);
    packed();
    if (s & 1) {
        copy_tiles(P, CB_KO, 0, 4 * R, 4);
    } else {
        qk_norm<0x3c000000 /* 1 / 128 */, EPS5>(true, CB_KO, 0);
    }
    tc_push();
}
