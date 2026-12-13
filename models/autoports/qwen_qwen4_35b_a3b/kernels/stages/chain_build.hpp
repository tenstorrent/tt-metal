// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// chain_build (tt/mk/chain_stage.py ChainBuild; M4b, chained speculative verify, doc/SPEC_DESIGN.md): the next verify's
// rows built on device from the unread verify's result. One BRISC, a few KB of DRAM traffic.
//
// Chain stack rows: user s owns rows s CH .. s CH + CH - 1 (CH = K + 1). After a verify the head's state update left
// row i with TOK = its draw, POS = its position + 1, CTX0 / CTX1 = the tokens at its position - 1 / position (CTX1 =
// the row's input token: the committed token in row 0, draft i in row i); idle rows keep POS = 0xFFFFFFFF.
//
// MODE 0 (A, after the verify's MTP pass 1, before MTP pass 2):
//   c = 1 + the leading drafts equal to the previous row's draw (row i active and CTX1_i == TOK_{i-1}): the committed
//   count (the plugin's argmax_ids walk). snap row u <- (TOK_u, d1_u = mdec TOK_u, c at the user's row 0, 0, POS_u,
//   CTX1_u). MTP pass 2 drafts from row r = s CH + c - 1: mdec row s CH gets POS = POS_r (its position p0 + c), every
//   other mdec row POS = idle; the fusion's chain index (MtpFuseDev.isc_chain) moves fused row r to row s CH:
//   isc[k] = scb[k] < B 512 ? perm[scb[k] / 512] 512 + scb[k] % 512 : scb[k], perm = identity but perm[s CH] = r.
// MODE 1 (B, after MTP pass 2, whose head left d2 in mdec row s CH):
//   rows s CH + i <- row r with: i = 0 unchanged; i = 1: TOK d1_r, POS + 1, CTX (CTX1_r, TOK_r); i = 2: TOK d2, POS +
//   2, CTX (TOK_r, d1_r); rows past NV drafts idle. Selector: row s CH reads the accepted row's write slot (sel[r] >>
//   16), rows i >= 1 read slot 0 (their read is unused: chain mode); write slots as SpecGen.verify: row 0 the user's
//   home slot s, row i the draft slot GB + s K + i - 1 (GB = the generator's batch). tok[u] = the new TOK (0 for idle
//   rows): the input embedding's index. snap row s CH word 3 <- d2. mdec rows s CH + i get the new rows' POS
//   again (mode A idled them for pass 2; the verify's pass 1 drafts every active row).
// Users whose row 0 is idle (no live request in the chain) keep their rows (c = 0 in the snapshot).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC)
namespace cb_ {
constexpr uint32_t S_TOK = 0, S_POS = 1, S_CTX0 = 2, S_CTX1 = 3;
constexpr uint32_t IDLE = 0xFFFFFFFFu;
}  // namespace cb_

// C: B, CH, GB (generator batch: the draft GDN slots' base), NV (drafts per chained row, <= CH - 1), ROW_B (DecodeState
// row bytes, 64), MODE, NSC (chain index entries), SCR (scratch CB). CT: accessor args of dec, mdec, sel, snap, tok,
// isc, scb. RT: their addresses, same order
template <class C>
FORCE_INLINE void chain_build() {
    using namespace cb_;
    constexpr uint32_t W = C::ROW_B / 4;
    constexpr auto a0 = TensorAccessorArgs<C::CT>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
    const auto dec = TensorAccessor(a0, get_arg_val<uint32_t>(C::RT + 0), C::ROW_B);
    const auto mdec = TensorAccessor(a1, get_arg_val<uint32_t>(C::RT + 1), C::ROW_B);
    const auto sel = TensorAccessor(a2, get_arg_val<uint32_t>(C::RT + 2), 128);
    const auto snap = TensorAccessor(a3, get_arg_val<uint32_t>(C::RT + 3), C::ROW_B);
    const auto tok = TensorAccessor(a4, get_arg_val<uint32_t>(C::RT + 4), 128);
    const auto isc = TensorAccessor(a5, get_arg_val<uint32_t>(C::RT + 5), 4 * C::NSC);
    const auto scb = TensorAccessor(a6, get_arg_val<uint32_t>(C::RT + 6), 4 * C::NSC);
    // scratch (64-B aligned): dec rows | mdec rows | snap rows | sel | tok | isc / scb
    const uint32_t base = (get_write_ptr(C::SCR) + 63) & ~63u;
    const uint32_t bD = base, bM = bD + 32 * C::ROW_B, bS = bM + 32 * C::ROW_B, bSel = bS + 32 * C::ROW_B;
    const uint32_t bTok = bSel + 128, bIdx = bTok + 128;
    volatile tt_l1_ptr uint32_t* D = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bD);
    volatile tt_l1_ptr uint32_t* M = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bM);
    volatile tt_l1_ptr uint32_t* S = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bS);
    volatile tt_l1_ptr uint32_t* SL = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bSel);
    volatile tt_l1_ptr uint32_t* T = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bTok);
    volatile tt_l1_ptr uint32_t* X = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bIdx);
    for (uint32_t u = 0; u < C::B; ++u) {
        noc_async_read_page(u, dec, bD + u * C::ROW_B);
        noc_async_read_page(u, mdec, bM + u * C::ROW_B);
        if constexpr (C::MODE == 1) {
            noc_async_read_page(u, snap, bS + u * C::ROW_B);
        }
    }
    if constexpr (C::MODE == 0) {
        noc_async_read_page(0, scb, bIdx);
    } else {
        noc_async_read_page(0, sel, bSel);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    constexpr uint32_t NU = C::B / C::CH;
    if constexpr (C::MODE == 0) {
        for (uint32_t u = 0; u < C::B; ++u) {
            volatile tt_l1_ptr uint32_t* s = S + u * W;
            for (uint32_t w = 0; w < W; ++w) {
                s[w] = 0;
            }
            s[0] = D[u * W + S_TOK];
            s[1] = M[u * W + S_TOK];
            s[4] = D[u * W + S_POS];
            s[5] = D[u * W + S_CTX1];
        }
        uint32_t perm[32];
        for (uint32_t u = 0; u < 32; ++u) {
            perm[u] = u;
        }
        for (uint32_t s = 0; s < NU; ++s) {
            const uint32_t r0 = s * C::CH;
            for (uint32_t i = 0; i < C::CH; ++i) {
                M[(r0 + i) * W + S_POS] = IDLE;
            }
            if (D[r0 * W + S_POS] == IDLE) {
                continue;
            }
            uint32_t c = 1;
            for (uint32_t i = 1; i < C::CH; ++i) {
                const uint32_t ri = r0 + i;
                if (D[ri * W + S_POS] != IDLE && D[ri * W + S_CTX1] == D[(ri - 1) * W + S_TOK]) {
                    ++c;
                } else {
                    break;
                }
            }
            const uint32_t r = r0 + c - 1;
            S[r0 * W + 2] = c;
            perm[r0] = r;
            M[r0 * W + S_POS] = D[r * W + S_POS];
        }
        for (uint32_t k = 0; k < C::NSC; ++k) {
            const uint32_t v = X[k];
            X[k] = v < C::B * 512 ? perm[v / 512] * 512 + v % 512 : v;
        }
        for (uint32_t u = 0; u < C::B; ++u) {
            noc_async_write_page(u, snap, bS + u * C::ROW_B);
            noc_async_write_page(u, mdec, bM + u * C::ROW_B);
        }
        noc_async_write_page(0, isc, bIdx);
    } else {
        for (uint32_t s = 0; s < NU; ++s) {
            const uint32_t r0 = s * C::CH;
            const uint32_t c = S[r0 * W + 2];
            if (c == 0) {
                continue;
            }
            const uint32_t r = r0 + c - 1;
            uint32_t b[16];
            for (uint32_t w = 0; w < W; ++w) {
                b[w] = D[r * W + w];
            }
            const uint32_t d1 = S[r * W + 1], d2 = M[r0 * W + S_TOK];
            const uint32_t rd = static_cast<uint32_t>(SL[r]) >> 16;
            for (uint32_t i = 0; i < C::CH; ++i) {
                volatile tt_l1_ptr uint32_t* o = D + (r0 + i) * W;
                for (uint32_t w = 0; w < W; ++w) {
                    o[w] = b[w];
                }
                if (i == 1) {
                    o[S_TOK] = d1;
                    o[S_POS] = b[S_POS] + 1;
                    o[S_CTX0] = b[S_CTX1];
                    o[S_CTX1] = b[S_TOK];
                } else if (i == 2) {
                    o[S_TOK] = d2;
                    o[S_POS] = b[S_POS] + 2;
                    o[S_CTX0] = b[S_TOK];
                    o[S_CTX1] = d1;
                }
                if (i > C::NV) {
                    o[S_POS] = IDLE;
                }
                const uint32_t ws = i == 0 ? s : C::GB + s * (C::CH - 1) + i - 1;  // SpecGen.verify's write slots
                SL[r0 + i] = (ws << 16) | (i == 0 ? rd : 0u);
            }
            S[r0 * W + 3] = d2;
            // the MTP head of the verify's pass 1 drafts only rows whose mdec POS is active: mode A idled every row
            // but s CH for pass 2, so re-activate the chain's rows (their new positions; idle rows stay idle). Without
            // this pass 1 left d1 stale in rows s CH + 1.. (served first-draft acceptance 0.43 vs 0.85 unchained)
            for (uint32_t i = 0; i < C::CH; ++i) {
                M[(r0 + i) * W + S_POS] = D[(r0 + i) * W + S_POS];
            }
        }
        for (uint32_t u = 0; u < 32; ++u) {
            T[u] = (u < C::B && D[u * W + S_POS] != IDLE) ? D[u * W + S_TOK] : 0u;
        }
        for (uint32_t u = 0; u < C::B; ++u) {
            noc_async_write_page(u, dec, bD + u * C::ROW_B);
            noc_async_write_page(u, snap, bS + u * C::ROW_B);
            noc_async_write_page(u, mdec, bM + u * C::ROW_B);
        }
        noc_async_write_page(0, sel, bSel);
        noc_async_write_page(0, tok, bTok);
    }
    noc_async_write_barrier();
}
#endif
