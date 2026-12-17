// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// spec2 Stage B verify (DSV41_SPEC2_SAMPLED, trace S of a sampled round), one core per user u of this mesh row. The
// user's rows are r0 .. r0 + nr - 1 (par words P_ROW0 / P_NROW: u n and n for a uniform block, any span of a ragged
// per-row-k block; nr <= NMAX). Writes the row tokens a_in[r0 + j] that the stock accept step reads:
//   mode 0 (greedy row): the exact argmax tokens `base` (bit for bit what the stock sampler trace writes);
//   mode 1 (match): a_j = a draw from the target law P_j (top-32 candidates, 1/T, top-p; tt/spec2_stageb.law) with the
//   uniform v_j; mode 2 (rule): token / block verification of the g drafts X_1..X_g against the drafter laws Q_j kept
//   in `store` by the previous
//          round's draft steps: a_j = X_{j+1} (j < tau), a_tau = Y, a_j = draw(P_j, v_j) (j > tau). Falls back to mode
//          1 when a draft is not the store's drawn token or has zero drafter weight.
// Inputs: cv / ci the all-gathered top-32 candidates of the verify logits (bf16 / uint16|uint32 TILE [R,256]), base
// uint32 RM [T,1], ctrl int32 RM [T, W] (token in column 0), par uint32 RM [U', 64] (row u), store uint32 RM [5 U', 80]
// (row 5 u + j). Outputs: a_in uint32 RM [T,1], dbg uint32 RM [U', 16] (row u: mode used, tau, Y, g, |r_tau|, w_g,
// fallback reason). Arithmetic: s2_common.hpp == tt/spec2_stageb.py.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "s2_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t NMAX = get_compile_time_arg_val(1);  // the most rows of one user
    constexpr uint32_t IB = get_compile_time_arg_val(2);    // bytes per candidate id
    constexpr uint32_t BSLOT = get_compile_time_arg_val(3);
    constexpr uint32_t CSLOT = get_compile_time_arg_val(4);
    constexpr uint32_t PSLOT = get_compile_time_arg_val(5);
    constexpr uint32_t SSLOT = get_compile_time_arg_val(6);
    constexpr uint32_t DSLOT = get_compile_time_arg_val(7);
    constexpr auto cv_args = TensorAccessorArgs<8>();
    constexpr auto ci_args = TensorAccessorArgs<cv_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<ci_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t CI_TILE = 1024 * IB;
    static_assert(NMAX >= 2 && NMAX <= 6);

    const uint32_t u = get_arg_val<uint32_t>(0);
    const auto cv_acc = TensorAccessor(cv_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto ci_acc = TensorAccessor(ci_args, get_common_arg_val<uint32_t>(1), CI_TILE);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(3));
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(4));
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(5));
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(6));
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(7));

    cb_reserve_back(cb_id, 1);
    // L1: cv tiles | ci tiles | base slots | ctrl slots | par | store rows | out slots | dbg | P laws (N) | residual
    // scratch
    const uint32_t CV = get_write_ptr(cb_id);
    const uint32_t CI = CV + s2::NCOL * 2048;
    const uint32_t BS = CI + s2::NCOL * CI_TILE;
    const uint32_t CS = BS + NMAX * BSLOT;
    const uint32_t PS = CS + NMAX * CSLOT;
    const uint32_t SS = PS + PSLOT;
    const uint32_t OS = SS + 5 * SSLOT;
    const uint32_t DS = OS + NMAX * 64;
    const uint32_t LS = DS + DSLOT;
    const uint32_t RS = LS + NMAX * sizeof(s2::Law);

    uint32_t* par = reinterpret_cast<uint32_t*>(PS);
    noc_async_read(p_acc.get_noc_addr(u), PS, p_acc.get_aligned_page_size());
    noc_async_read_barrier();
    const uint32_t r0 = par[s2::P_ROW0];
    const uint32_t nr = par[s2::P_NROW] < 1 ? 1 : (par[s2::P_NROW] > NMAX ? NMAX : par[s2::P_NROW]);
    const uint32_t mode = par[s2::P_MODE];
    for (uint32_t j = 0; j < nr; ++j) {
        noc_async_read(b_acc.get_noc_addr(r0 + j), BS + j * BSLOT, b_acc.get_aligned_page_size());
        noc_async_read(c_acc.get_noc_addr(r0 + j), CS + j * CSLOT, c_acc.get_aligned_page_size());
    }
    if (mode != 0) {
        for (uint32_t t = 0; t < s2::NCOL; ++t) {
            noc_async_read(cv_acc.get_noc_addr(t), CV + t * 2048, 2048);
            noc_async_read(ci_acc.get_noc_addr(t), CI + t * CI_TILE, CI_TILE);
        }
    }
    if (mode == 2) {
        const uint32_t g = par[s2::P_G] < 1 ? 1 : (par[s2::P_G] > 5 ? 5 : par[s2::P_G]);
        for (uint32_t j = 0; j < g && j + 1 < nr; ++j) {
            noc_async_read(s_acc.get_noc_addr(u * 5 + j), SS + j * SSLOT, s_acc.get_aligned_page_size());
        }
    }
    noc_async_read_barrier();
    uint32_t xt[NMAX] = {}, bs[NMAX] = {};
    const uint32_t* st[5];
    for (uint32_t j = 0; j < nr; ++j) {
        xt[j] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CS + j * CSLOT)[0];
        bs[j] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(BS + j * BSLOT)[0];
    }
    for (uint32_t j = 0; j < 5; ++j) {
        st[j] = reinterpret_cast<const uint32_t*>(SS + j * SSLOT);
    }
    s2::verify_user<IB>(
        par,
        reinterpret_cast<const uint16_t*>(CV),
        reinterpret_cast<const uint8_t*>(CI),
        r0,
        nr,
        xt,
        bs,
        st,
        reinterpret_cast<s2::Law*>(LS),
        reinterpret_cast<uint32_t*>(RS),
        reinterpret_cast<uint32_t*>(OS),
        reinterpret_cast<uint32_t*>(DS));
    for (uint32_t j = 0; j < nr; ++j) {
        noc_async_write(OS + 64 * j, a_acc.get_noc_addr(r0 + j), 4);
    }
    noc_async_write(DS, d_acc.get_noc_addr(u), s2::DBG_W * 4);
    noc_async_write_barrier();
}
