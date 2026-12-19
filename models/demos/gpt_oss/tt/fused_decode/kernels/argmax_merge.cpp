// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// On-device merge of the multi-row LM head's argmax lists (LinearStream out_mode 6), one core (BRISC), one program per
// device; dflash/argmax.py.
//   1. this device's n_lists core lists ([key, index] per row, signed order keys) -> its best [key, global vocab id]
//      per row (vocab offset + index; ties to the lower id) -> its payload in L1;
//   2. the sender kernel (boundary_sender.cpp, same core) writes the payload into slot `dev` of every device (this one
//      by a NOC copy) and bumps their receive semaphore; the best over the ARGMAX_RING slots per row;
//   3. kind 0: out = [last, best[1] .. best[rows - 1]] (last = tokens_src[0]): the drafter's 7 drafts as the verify
//      block; kind 1: out = [tokens_src[0 .. rows - 1], best[0 .. rows - 1]] (the host's one read per round).
//
// ACCEPT (kind 1, dflash/verify.py FusedVerify accept): also the round's acceptance on device: k = the matching
// drafts (block[1 + i] == best[i]), start = the verify position tensor's first entry; writes the next round's inputs:
// drafter tokens [best[k], mask ..], positions / RoPE rows / attention bound from start' = start + k + 1, the verify
// positions start' .. start' + rows - 1 and the drafter's context rows start .. start + k (the accepted block rows).
//
// runtime args: [lists_addr, out_addr, tokens_src_addr, vocab offset, payload, slots, receive semaphore]
//   (+ ACCEPT: [vpos, t_toks, t_pos, t_rot, t_bound, t_cpos, t_crot addresses])

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#ifdef B1_PEN
// B1_PEN (B1_PEN, dflash/argmax.py pen; the batch-1 verify merge with SAMPLE and ACCEPT, greedy rows):
// presence / frequency / repetition penalties (non-negative presence / frequency, repetition >= 1: they only lower a
// score) on the device's candidates. The penalty slot is word 4 of the SAMPLE parameters (slot + 1; 0: off, every
// step below skipped, the merge exactly as without B1_PEN), so one trace serves penalised and plain rounds.
//   step 1 (this device, before the payload): REWIND the slot's ring to the block's anchor position a (undo what a
//     dropped round queued ahead committed past a; commit the anchor block[0] at a), then each candidate t of verify
//     row r (history: the committed output + the drafts block[1 .. r], m = their copies of t) with count n = int(CNT):
//     if seen (CNT > 0 or m > 0): x / rep (x > 0) or x rep; minus pres ((n + m) > 0) + freq (n + m); rounded to BF16
//     and re-keyed (the other candidates keep their keys bit for bit). The payload carries the row's stage-1
//     threshold key thr (lm_rescore_reader.cpp RS_SELECT RS_THR: every column outside the device's candidates
//     scores at most about thr)
//     and the device's unpenalised best key ub, a byte each in bits 24 .. 31 of the first four entries' ids.
//   step 3: COMMIT the accepted drafts and the target's next token (as kernels/pen_ring.cpp), and flag the result:
//     the first row r <= k whose penalised winner scores below max_d ub_d (it was lowered) and below
//     max_d thr_d + PEN_EPS_Q8 (a column outside the candidates, which the merge never saw, may beat it) is written
//     into the result's word 0 as block[0] | 1 << 31 | r << 20: the host re-runs the step on the penalised lanes.
//   sampled rows (top_k > 1): the draws (plain, LEV_VERIFY, TREE_VERIFY) use the penalised keys: the penalised
//     distribution restricted to the candidates (Leviathan's min(1, p / q) is exact for any proposal q). Flagged
//     (any row, committed or not) when fewer than top_k allowed candidates score above max_d thr_d + PEN_EPS_Q8 (or
//     at least max_d ub_d): a column outside the candidates may then belong to the row's top-k set. A tree block's
//     row 3 (t0 b) counts b alone in-block.
#ifndef SAMPLE
#error "B1_PEN: the SAMPLE verify merge (the penalty slot is a SAMPLE parameter word)"
#endif
#include "pen_state.hpp"
#endif
#ifdef B1_MASK
// B1_MASK (B1_MASK, dflash/argmax.py attach_mask; with B1_PEN, an 8-row batch-1 verify without a tree): a token
// mask (structured output) on the candidates. Mask word = word 5 of the SAMPLE parameters (0: off, the merge exactly as
// without B1_MASK). The mask tensor (runtime arg PEN_ARG + 6) holds one row per verify row r (the mask after block[0 ..
// r]), each device the words of its own columns (bit t % 32 of word t / 32 allows local column t; MASK_PAGE bytes a
// row). Step 1, after the penalties: a candidate the mask forbids leaves its device's run (id: pad, sorted last), so
// every draw and argmax is over the allowed candidates (top-k / top-p among them). The thresholds go out as with the
// penalties; a pad's id travels as 0x00FFFFFF (its high byte carries them) and becomes a pad again on arrival.
// Step 3 (greedy rows, top_k 1): the first committed row whose winner was lowered (the unmasked best was forbidden or
// penalised) and lies below max thr + PEN_EPS (an allowed column outside the candidates may beat it), or that has no
// allowed candidate, is flagged as with B1_PEN (bit 31, row in bits 20 .. 22). Sampled rows draw from the allowed
// candidates (the masked distribution restricted to them) and are flagged, as with B1_PEN, when a row (any row) has
// fewer than top_k allowed candidates above the bound of the allowed columns outside them.
#ifndef B1_PEN
#error "B1_MASK: with B1_PEN (the RS_SELECT merge's thresholds and the penalty tables' runtime args)"
#endif
#ifdef TREE_VERIFY
#error "B1_MASK: not with the tree verify (its row 3 follows another prefix)"
#endif
#endif
#if defined(B1_PREMASK) && !defined(B1_MASK)
#error "B1_PREMASK: with B1_MASK"
#endif
// B1_PREMASK (with B1_MASK): the select merge chose the candidates under the mask (kernels/lm_rescore_reader.cpp
// RS_SELECT RS_MASK): with the mask on, entry 1's column word carries the best stage-1 key in its high half when that
// column is forbidden (else -32768); it joins the row's unpenalised best (a winner below it was lowered by the mask),
// and the threshold bounds the allowed columns outside the candidates. The flag test is unchanged.

#ifdef SAMPLE
// SAMPLE (dflash/argmax.py sample=True, DFLASH_SAMPLE): temperature / top-k / top-p sampling instead of the argmax.
// The drafts are deterministic (one-hot proposals), so exact speculative sampling is: draw y_r from the target's
// distribution at every verify row and accept while y_r equals the next draft; y at the first mismatch is the
// committed token. Each device sends all n_lists candidates [key, global id] of every row (not just its best); after
// the exchange each row's ARGMAX_RING * n_lists candidates give its top min(top_k, 32) by key (ties to the lower id,
// as the argmax merge), their weights 2^((v_j - v_0) / T * log2 e) in Q24 (v = key_q32, the BF16 logit in Q32; 2^-x by
// a 257-entry table), the smallest prefix holding top_p of the mass, and the token whose cumulative weight passes
// u * total, u = hash(row seed, row position) (each position commits once and draws after the first rejection are
// unused, so a per-position counter-based draw is exact). top_k 1 is the argmax. The draw overwrites best_id[]: the
// result and the device acceptance below are unchanged.
// Parameters: runtime arg SAMPLE_ARG = the L1 address (this core) of [seed, inv_temp Q16, top_k, top_p Q16] per user
// (two users with ACCEPT_USERS 2: user u's at word 4 u).
#define SAMPLE_KEY_Q8 1
#endif

// LEV (DFLASH_SAMPLE_LEV, dflash/argmax.py lev): Leviathan speculative sampling with drafter-sampled drafts.
// LEV_DRAFT (kind 0, the drafter merge): each device sends its top LEV_N [key, global id] per row; after the exchange
// each draft row r (1 .. ARGMAX_OUT_ROWS - 1) draws its draft from q = the row's weights over the gathered candidates
// (the user's temperature / top-k / top-p, seed ^ LEV_DRAFT_SALT, keyed by the drafter row's position) and writes q
// (keep, total, draft, the kept ids and weights) with a tag (the drafter row 0's position) into the user's stash
// record in DRAM (user = out_off / ARGMAX_OUT_ROWS).
// LEV_VERIFY (kind 1 with SAMPLE): a user's stash is used when its tag equals the verify block's first position and
// every stashed draft equals the block's draft; then verify row i (< R - 1) accepts draft i + 1 with probability
// min(1, p / q), else draws from the residual max(0, p - q) (sample_row.hpp lev_row); otherwise (a lookup round, a
// host-written block) the one-hot rule. The verify invalidates the stash tags it read.
#ifdef LEV_DRAFT
#define SAMPLE_KEY_Q8 1
#endif
#define LEV_HDR 16u          // stash user record: [tag, count, 0, 0], then count draft records
#define LEV_REC 272u         // draft record: [keep, total, draft, 0, ids x 32, weights x 32]
#define LEV_USER_BYTES 2048u

#ifdef SAMPLE_KEY_Q8
// signed order key (16-bit BF16 order key) -> the value in Q8 fixed point (integer only)
inline int32_t key_q8(int32_t key) {
    const uint32_t b = static_cast<uint32_t>(key < 0 ? (key ^ 0x7FFF) : key) & 0xFFFF;
    const int32_t e = (b >> 7) & 0xFF;
    if (e == 0) {
        return 0;
    }
    const int32_t m = (b & 0x7F) | 0x80;
    const int32_t sh = e - 126;
    const int32_t v = sh >= 0 ? (m << (sh > 22 ? 22 : sh)) : (sh < -8 ? 0 : (m >> -sh));
    return (b & 0x8000) ? -v : v;
}
#endif

#if defined(SAMPLE) || defined(LEV_DRAFT)
#include "sample_row.hpp"
// SAMPLE_RUNS (dflash/argmax.py, DFLASH_SAMPLE_RUNS, default on): each device sends its candidates per row sorted by
// (key desc, id asc), so the merge takes a row's top K by a G-way merge of the ARGMAX_RING runs (sample_row.hpp
// row_weights_runs) instead of an insertion over all of them; the same top K, so the same draws
#ifdef SAMPLE_RUNS
#define RW_(cand_, nc_, l_, ...) row_weights_runs<ARGMAX_RING>(cand_, l_, __VA_ARGS__)
#else
#define RW_(cand_, nc_, l_, ...) row_weights(cand_, nc_, __VA_ARGS__)
#endif
#endif

#ifdef TREE_DRAFT
#ifndef TREE_B_SALT
#define TREE_B_SALT 0x68e31da4u  // (the second depth-1 candidate's draw)
#endif
#endif
#if defined(TREE_DRAFT) || defined(TREE_VERIFY)
#define TREE_BIT 0x40000000u     // verify position word flag: row 3 is the tree's second depth-1 candidate
#define TREE_VPOS_BYTES 32u      // the (8-row) verify position tensor
#endif
#ifdef TREE_VERIFY
constexpr uint32_t TREE_ACC2_SALT = 0x27d4eb2fu;  // (the second candidate's accept test)
// (DFLASH_TREE) depth-1 recursive rejection over two drafter candidates: a ~ q, b ~ q2 = q without a (both from the
// stash). p = (tid, tw, keep, total) (row_weights of the target). Accept a iff u1 < p(a) / q(a); else the residual
// r = max(0, p - q) (as lev_row); accept b iff u2 < r(b) / q2(b); else draw from max(0, r - q2) (over p's kept tokens).
// oc: 1 a accepted, 2 b accepted, 3 both rejected. Overwrites tw. keep >= 2.
inline uint32_t tree_rrs2(volatile tt_l1_ptr uint32_t* tid, volatile tt_l1_ptr uint32_t* tw, uint32_t keep,
                          uint32_t total, volatile tt_l1_ptr uint32_t* qid, volatile tt_l1_ptr uint32_t* qw, uint32_t qk,
                          uint32_t qtot, uint32_t a, volatile tt_l1_ptr uint32_t* q2id, volatile tt_l1_ptr uint32_t* q2w,
                          uint32_t q2k, uint32_t q2tot, uint32_t b, uint32_t seed, int32_t pos, tt_l1_ptr uint32_t* QH,
                          uint32_t& oc) {
    qh_build(QH, qid, qw, qk);
    const uint32_t wq = qh_find(QH, a), wp = find_w(tid, tw, keep, a);
    if (wq == 0 || qtot == 0 || q2tot == 0) {  // (not reached: a and b come from q)
        oc = 3;
        return pick(tid, tw, keep, total, draw_u(seed, pos));
    }
    const uint32_t u1 = draw_u(seed ^ LEV_ACC_SALT, pos);
    if (accept_below(u1, wq, total, static_cast<uint64_t>(wp) * qtot)) {
        oc = 1;
        return a;
    }
    // r_j = max(p_j qtot - q_j total, 0) >> 22 (< 2^32; a total of <= 32 below 2^37), r(b)
    uint64_t rtot = 0;
    uint32_t rb = 0;
    for (uint32_t j = 0; j < keep; ++j) {
        const uint64_t x = static_cast<uint64_t>(tw[j]) * qtot;
        const uint64_t y = static_cast<uint64_t>(qh_find(QH, tid[j])) * total;
        const uint32_t rj = x > y ? static_cast<uint32_t>((x - y) >> 22) : 0u;
        tw[j] = rj;
        rtot += rj;
        rb = tid[j] == b ? rj : rb;
    }
    oc = 3;
    if (rtot == 0) {
        return tid[keep - 1];  // (rounding only: as lev_row)
    }
    // accept b iff u2 < r(b) / q2(b) = (r_b q2tot) / (w2b rtot), exactly
    const uint32_t w2b = find_w(q2id, q2w, q2k, b);
    const uint32_t u2 = draw_u(seed ^ TREE_ACC2_SALT, pos);
    if (w2b > 0 && accept_below(u2, w2b, rtot, static_cast<uint64_t>(rb) * q2tot)) {
        oc = 2;
        return b;
    }
    // r'_j = max(r_j q2tot - q2_j rtot, 0) >> 29 (< 2^32)
    qh_build(QH, q2id, q2w, q2k);
    uint64_t r2 = 0;
    for (uint32_t j = 0; j < keep; ++j) {
        const uint64_t x = static_cast<uint64_t>(tw[j]) * q2tot;
        const uint64_t y = static_cast<uint64_t>(qh_find(QH, tid[j])) * rtot;
        const uint32_t rj = x > y ? static_cast<uint32_t>((x - y) >> 29) : 0u;
        tw[j] = rj;
        r2 += rj;
    }
    const uint32_t uu = draw_u(seed, pos);
    uint32_t tok = tid[keep - 1];
    if (r2 > 0) {
        const uint64_t t = (r2 >> 32) * uu + ((static_cast<uint64_t>(r2 & 0xFFFFFFFFu) * uu) >> 32);
        uint64_t cum = 0;
        for (uint32_t j = 0; j < keep; ++j) {
            cum += tw[j];
            if (cum > t && tw[j] > 0) {
                tok = tid[j];
                break;
            }
        }
    }
    return tok;
}
#endif

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t n_lists = get_compile_time_arg_val(1);
    constexpr uint32_t kind = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t in_page = get_compile_time_arg_val(4);
    constexpr uint32_t out_page = get_compile_time_arg_val(5);
    constexpr uint32_t src_page = get_compile_time_arg_val(6);
    constexpr auto in_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto src_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    static_assert(2 * rows <= 16, "a 64-byte slot holds [key, id] for 8 rows");
#ifdef SAMPLE
    static_assert(kind == 1, "SAMPLE: the verify merge");
    static_assert(n_lists * ARGMAX_RING <= 128, "SAMPLE: at most 128 candidates per row");
#endif

    const auto s_in = TensorAccessor(in_args, get_arg_val<uint32_t>(0), in_page);
    const auto s_out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), out_page);
    const auto s_src = TensorAccessor(src_args, get_arg_val<uint32_t>(2), src_page);
    const uint32_t voff = get_arg_val<uint32_t>(3);
    const uint32_t payload = get_arg_val<uint32_t>(4), slots = get_arg_val<uint32_t>(5);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    int32_t best_key[rows];
    uint32_t best_id[rows];
    for (uint32_t r = 0; r < rows; ++r) {
        best_key[r] = INT32_MIN;
        best_id[r] = 0xFFFFFFFFu;
    }
#ifdef TREE_VERIFY
    // (DFLASH_TREE) tr_bit: row 3's verify position carries TREE_BIT; tr_on: the stash's tree draft is valid;
    // tr_oc: 1 a accepted, 2 b accepted, 3 both rejected
    bool tr_bit = false, tr_on = false, tr_a2 = false;
    uint32_t tr_oc = 0;
#endif
    auto take = [&](uint32_t r, int32_t key, uint32_t id) {
        if (key > best_key[r] || (key == best_key[r] && id < best_id[r])) {
            best_key[r] = key;
            best_id[r] = id;
        }
    };

    // 1. this device's best per row
    const uint32_t tok = scr + in_page;
    noc_async_read(s_in.get_noc_addr(0), scr, in_page);
    noc_async_read(s_src.get_noc_addr(0), tok, src_page);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
#ifdef B1_PEN
    static_assert(kind == 1 && rows <= 8 && n_lists >= 4, "B1_PEN: the batch-1 verify merge");
    constexpr auto pvp_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();  // (ACCEPT: vpos)
    constexpr auto pc_args = TensorAccessorArgs<PEN_CT>();
    constexpr auto pa_args = TensorAccessorArgs<pc_args.next_compile_time_args_offset()>();
    constexpr auto pp_args = TensorAccessorArgs<pa_args.next_compile_time_args_offset()>();
    constexpr auto pn_args = TensorAccessorArgs<pp_args.next_compile_time_args_offset()>();
    constexpr auto pr_args = TensorAccessorArgs<pn_args.next_compile_time_args_offset()>();
    constexpr auto pm_args = TensorAccessorArgs<pr_args.next_compile_time_args_offset()>();
    const auto p_cnt = TensorAccessor(pc_args, get_arg_val<uint32_t>(PEN_ARG), PEN_W * 4);
    const auto p_a = TensorAccessor(pa_args, get_arg_val<uint32_t>(PEN_ARG + 1), PEN_W * 2);
    const auto p_sp = TensorAccessor(pp_args, get_arg_val<uint32_t>(PEN_ARG + 2), PEN_W * 2);
    const auto p_sn = TensorAccessor(pn_args, get_arg_val<uint32_t>(PEN_ARG + 3), PEN_W * 2);
    const auto p_ring = TensorAccessor(pr_args, get_arg_val<uint32_t>(PEN_ARG + 4), PEN_RING * 8);
    const auto p_prm = TensorAccessor(pm_args, get_arg_val<uint32_t>(PEN_ARG + 5), 64);
    // L1 (64-byte aligned: DRAM reads into 32 mod 64 do not land): [0, 64) vpos, [64, 128) prm row, [128, 384) the
    // count update's chunks, [384, 384 + RING * 8) the ring row, then a CNT chunk per candidate of two rows
    const uint32_t pb = (scr + PEN_SCR + 63) & ~63u;
    const uint32_t pb_vp = pb, pb_prm = pb + 64, pb_t = pb + 128, pb_ring = pb + 384, pb_ch = pb_ring + PEN_RING * 8;
    volatile tt_l1_ptr int32_t* pring = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pb_ring);
    volatile tt_l1_ptr uint32_t* pblk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok);
    // the RS_SELECT merge's threshold key (RS_THR: the high half of the column words, the same in every entry of a
    // row) and the unpenalised best key per row
    int32_t pthr[rows], pub[rows];
#ifdef B1_PREMASK
    int32_t pu1[rows];  // (B1_PREMASK: entry 1's high half, the forbidden best stage-1 key when the mask is on)
#endif
    for (uint32_t r = 0; r < rows; ++r) {
        pthr[r] = static_cast<int32_t>(static_cast<int16_t>(l[r * 2 + 1] >> 16));
#ifdef B1_PREMASK
        pu1[r] = static_cast<int32_t>(static_cast<int16_t>(l[(rows + r) * 2 + 1] >> 16));
#endif
        pub[r] = -32768;
        for (uint32_t c = 0; c < n_lists; ++c) {
            l[(c * rows + r) * 2 + 1] &= 0xFFFFu;
            const int32_t key = static_cast<int32_t>(l[(c * rows + r) * 2]);
            pub[r] = key > pub[r] ? key : pub[r];
        }
    }
    const uint32_t pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(SAMPLE_ARG))[4];
    const bool pon = pw != 0;
#ifdef B1_MASK
    const bool mon = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(SAMPLE_ARG))[5] != 0;
#else
    constexpr bool mon = false;
#endif
    const bool pmon = pon || mon;  // (the thresholds travel and the flag / statistics are computed)
#ifdef B1_PREMASK
    // (B1_PREMASK, kernels/lm_rescore_reader.cpp RS_MASK: the candidates are the allowed ones; a winner below the
    // forbidden best stage-1 key counts as lowered, the threshold bounds the allowed columns outside the candidates)
    if (mon) {
        for (uint32_t r = 0; r < rows; ++r) {
            pub[r] = pu1[r] > pub[r] ? pu1[r] : pub[r];
        }
    }
#endif
    const uint32_t ps = pw - 1;
    int32_t pa = 0;
    float ppres = 0.0f, pfreq = 0.0f, prep = 1.0f, pinv = 1.0f;
    auto pupd = [&](uint32_t t, int32_t delta) {
        pen::upd(p_cnt, p_a, p_sp, p_sn, ps, voff, PEN_W, ppres, pfreq, prep, pinv, pb_t, t, delta);
    };
    if (pon) {
        noc_async_read(TensorAccessor(pvp_args, get_arg_val<uint32_t>(7), rows * 4).get_noc_addr(0), pb_vp, rows * 4);
        noc_async_read(p_prm.get_noc_addr(ps), pb_prm, 64);
        noc_async_read(p_ring.get_noc_addr(ps), pb_ring, PEN_RING * 8);
        noc_async_read_barrier();
        invalidate_l1_cache();
        pa = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pb_vp)[0];
        volatile tt_l1_ptr float* pf = reinterpret_cast<volatile tt_l1_ptr float*>(pb_prm);
        ppres = pf[0];
        pfreq = pf[1];
        prep = pf[2];
        pinv = pf[3];
        // REWIND to the anchor (and the anchor itself: a dropped round may have committed another token there)
        pen::clear_past(pring, PEN_RING, pa, pupd);
        pen::commit(pring, PEN_RING, pa, pblk[0], pupd);
        // (DFLASH_TREE) a tree block [t0, a, a2, b]: row 3 follows t0 b, so its in-block history is b alone
        uint32_t pj3 = 1;
#ifdef TREE_VERIFY
        if (rows == 4 && (static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr int32_t*>(pb_vp)[3]) & TREE_BIT)) {
            pj3 = 3;
        }
#endif
        // the penalties on the candidates, two rows' CNT chunks per batch of reads
        for (uint32_t r0 = 0; r0 < rows; r0 += 2) {
            const uint32_t nr = rows - r0 < 2 ? rows - r0 : 2;
            for (uint32_t rr = 0; rr < nr; ++rr) {
                for (uint32_t c = 0; c < n_lists; ++c) {
                    const uint32_t tl = l[(c * rows + r0 + rr) * 2 + 1];
                    noc_async_read(p_cnt.get_noc_addr(ps, (tl * 4) & ~63u), pb_ch + (rr * n_lists + c) * 64, 64);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t rr = 0; rr < nr; ++rr) {
                const uint32_t r = r0 + rr;
                for (uint32_t c = 0; c < n_lists; ++c) {
                    const uint32_t tl = l[(c * rows + r) * 2 + 1];
                    const uint32_t t = voff + tl;
                    const float cv = pen::u2f(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pb_ch + (rr * n_lists + c) * 64)[tl & 15]);
                    uint32_t m = 0;
                    for (uint32_t j = r == 3 ? pj3 : 1; j <= r; ++j) {
                        m += pblk[j] == t ? 1 : 0;
                    }
                    if (!(cv > 0.0f || m > 0)) {
                        continue;
                    }
                    const int32_t key = static_cast<int32_t>(l[(c * rows + r) * 2]);
                    const float x = pen::bf2f(static_cast<uint16_t>(static_cast<uint32_t>(key < 0 ? (key ^ 0x7FFF) : key)));
                    const float n = static_cast<float>(static_cast<int32_t>(cv)) + static_cast<float>(m);
                    float y = x > 0.0f ? x / prep : x * prep;
                    y -= ppres * (n > 0.0f ? 1.0f : 0.0f) + pfreq * n;
                    const int32_t s16 = static_cast<int32_t>(static_cast<int16_t>(pen::f2bf(y)));
                    l[(c * rows + r) * 2] = static_cast<uint32_t>(s16 ^ ((s16 >> 31) & 0x7FFF));
                }
            }
        }
    }
#ifdef B1_MASK
    // the mask on the candidates (after the penalties): a forbidden one's id becomes 0xFFFFFFFF (a pad: the payload
    // sorts it last and the draws never see it)
    uint32_t mrm[rows];  // (forbidden candidates per row: their local columns are recorded as pads below)
    for (uint32_t r = 0; r < rows; ++r) {
        mrm[r] = 0;
    }
    if (mon) {
        static_assert(rows == 8, "B1_MASK: the 8-row batch-1 verify");
        constexpr auto mk_args = TensorAccessorArgs<pm_args.next_compile_time_args_offset()>();
        const auto p_mk = TensorAccessor(mk_args, get_arg_val<uint32_t>(PEN_ARG + 6), MASK_PAGE);
        for (uint32_t r0 = 0; r0 < rows; r0 += 2) {
            for (uint32_t rr = 0; rr < 2; ++rr) {
                for (uint32_t c = 0; c < n_lists; ++c) {
                    const uint32_t tl = l[(c * rows + r0 + rr) * 2 + 1];
                    noc_async_read(p_mk.get_noc_addr(r0 + rr, ((tl >> 5) * 4) & ~63u), pb_ch + (rr * n_lists + c) * 64, 64);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t rr = 0; rr < 2; ++rr) {
                for (uint32_t c = 0; c < n_lists; ++c) {
                    const uint32_t tl = l[(c * rows + r0 + rr) * 2 + 1];
                    const uint32_t w =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pb_ch + (rr * n_lists + c) * 64)[(tl >> 5) & 15];
                    if (!((w >> (tl & 31)) & 1u)) {
                        mrm[r0 + rr] |= 1u << c;
                    }
                }
            }
        }
    }
#endif
#endif
    for (uint32_t c = 0; c < n_lists; ++c) {
        for (uint32_t r = 0; r < rows; ++r) {
            take(r, static_cast<int32_t>(l[(c * rows + r) * 2]), voff + l[(c * rows + r) * 2 + 1]);
        }
    }
#if defined(SAMPLE)
    constexpr uint32_t slot_bytes = rows * n_lists * 8;  // [key, global id] x n_lists per row
    volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n_lists; ++c) {
            pl[(r * n_lists + c) * 2] = l[(c * rows + r) * 2];
            pl[(r * n_lists + c) * 2 + 1] = voff + l[(c * rows + r) * 2 + 1];
#ifdef B1_MASK
            if ((mrm[r] >> c) & 1u) {
                pl[(r * n_lists + c) * 2] = 0x80000000u;
                pl[(r * n_lists + c) * 2 + 1] = 0xFFFFFFFFu;
            }
#endif
        }
#ifdef B1_MASK
        static_assert(n_lists <= 32, "B1_MASK: a 32-bit candidate mask per row");
#ifndef SAMPLE_RUNS
#error "B1_MASK: SAMPLE_RUNS (sorted runs: the pads sort last)"
#endif
#endif
#ifdef SAMPLE_RUNS
        static_assert(n_lists <= 32, "SAMPLE_RUNS: at most 32 candidates per device");
        sort_run(pl + r * n_lists * 2, n_lists);
#endif
    }
#ifdef B1_PEN
    if (pmon) {  // (thr and ub, a byte each in the first four entries' id words: global ids are < 2^24)
        for (uint32_t r = 0; r < rows; ++r) {
            volatile tt_l1_ptr uint32_t* q = pl + r * n_lists * 2;
            for (uint32_t c = 0; c < 4; ++c) {
                q[2 * c + 1] &= 0x00FFFFFFu;  // (B1_MASK: a pad travels as 0x00FFFFFF)
            }
            const uint32_t th = static_cast<uint32_t>(pthr[r]) & 0xFFFFu, ub = static_cast<uint32_t>(pub[r]) & 0xFFFFu;
            q[1] |= (th & 0xFFu) << 24;
            q[3] |= (th >> 8) << 24;
            q[5] |= (ub & 0xFFu) << 24;
            q[7] |= (ub >> 8) << 24;
        }
    }
#endif
#elif defined(LEV_DRAFT)
    static_assert(kind == 0 && LEV_N * ARGMAX_RING <= 64, "LEV_DRAFT: the drafter merge, <= 64 candidates per row");
    constexpr uint32_t slot_bytes = rows * LEV_N * 8;  // this device's top LEV_N [key, global id] per row
    volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload);
    for (uint32_t r = 0; r < rows; ++r) {
        volatile tt_l1_ptr uint32_t* q = pl + r * LEV_N * 2;
        uint32_t m = 0;
        for (uint32_t c = 0; c < n_lists; ++c) {
            const int32_t key = static_cast<int32_t>(l[(c * rows + r) * 2]);
            const uint32_t id = voff + l[(c * rows + r) * 2 + 1];
            if (m == LEV_N) {
                const int32_t lk = static_cast<int32_t>(q[2 * (LEV_N - 1)]);
                if (!(key > lk || (key == lk && id < q[2 * (LEV_N - 1) + 1]))) {
                    continue;
                }
            }
            uint32_t j = m < LEV_N ? m++ : LEV_N - 1;
            while (j > 0) {
                const int32_t pk = static_cast<int32_t>(q[2 * (j - 1)]);
                if (!(key > pk || (key == pk && id < q[2 * (j - 1) + 1]))) {
                    break;
                }
                q[2 * j] = q[2 * (j - 1)];
                q[2 * j + 1] = q[2 * (j - 1) + 1];
                --j;
            }
            q[2 * j] = static_cast<uint32_t>(key);
            q[2 * j + 1] = id;
        }
        for (; m < LEV_N; ++m) {
            q[2 * m] = 0x80000000u;
            q[2 * m + 1] = 0xFFFFFFFFu;  // (row_weights skips it)
        }
    }
#else
    constexpr uint32_t slot_bytes = 64;
    volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload);
    for (uint32_t r = 0; r < rows; ++r) {
        pl[2 * r] = static_cast<uint32_t>(best_key[r]);
        pl[2 * r + 1] = best_id[r];
    }
#endif

    // 2. exchange: the sender (local mode) copies the payload into this device's own slot too, so every device's
    // slot arrives with one increment of the receive semaphore
    noc_semaphore_inc(get_noc_addr(get_semaphore(ARGMAX_SEND_SEM)), 1);  // the sender may go
    noc_async_atomic_barrier();
    volatile tt_l1_ptr uint32_t* recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(6));
    noc_semaphore_wait(recv, ARGMAX_RING);
    noc_semaphore_set(recv, 0);
    invalidate_l1_cache();
#ifdef B1_PEN
    // every device's thr / ub per row out of the id words (the ids as without B1_PEN after)
    int32_t gthr[rows], gub[rows];
    if (pmon) {
        for (uint32_t r = 0; r < rows; ++r) {
            gthr[r] = INT32_MIN;
            gub[r] = INT32_MIN;
        }
        for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
            for (uint32_t r = 0; r < rows; ++r) {
                volatile tt_l1_ptr uint32_t* q =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes) + r * n_lists * 2;
                const int32_t th = static_cast<int16_t>(((q[1] >> 24) & 0xFFu) | (((q[3] >> 24) & 0xFFu) << 8));
                const int32_t ub = static_cast<int16_t>(((q[5] >> 24) & 0xFFu) | (((q[7] >> 24) & 0xFFu) << 8));
                gthr[r] = th > gthr[r] ? th : gthr[r];
                gub[r] = ub > gub[r] ? ub : gub[r];
                for (uint32_t c = 0; c < n_lists; ++c) {
                    q[2 * c + 1] &= 0x00FFFFFFu;
                    if (q[2 * c + 1] == 0x00FFFFFFu) {
                        q[2 * c + 1] = 0xFFFFFFFFu;  // (B1_MASK: a pad again)
                    }
                }
            }
        }
    }
#endif
#if defined(SAMPLE)
    {
        // gather each row's ARGMAX_RING * n_lists candidates, read its position, draw
        constexpr uint32_t NC = ARGMAX_RING * n_lists;
        // (64-byte aligned: a DRAM read into an L1 address that is 32 mod 64 does not land there; the verify positions
        // read back as zeros and every row drew at position 0)
        const uint32_t sb = (scr + SAMPLE_SCR + 63) & ~63u;
        volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb);
        volatile tt_l1_ptr int32_t* tkey = reinterpret_cast<volatile tt_l1_ptr int32_t*>(sb + NC * 8);
        volatile tt_l1_ptr uint32_t* tid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb + NC * 8 + 128);
        volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb + NC * 8 + 256);
        const uint32_t vpb = sb + NC * 8 + 384;
#ifdef LEV_VERIFY
        tt_l1_ptr uint64_t* pk = reinterpret_cast<tt_l1_ptr uint64_t*>(vpb + 128 + 2 * LEV_USER_BYTES);
        tt_l1_ptr uint32_t* qh = reinterpret_cast<tt_l1_ptr uint32_t*>(vpb + 128 + 2 * LEV_USER_BYTES + 256);  // (lev_row QH)
#else
        tt_l1_ptr uint64_t* pk = reinterpret_cast<tt_l1_ptr uint64_t*>(vpb + 128);  // (sample_row.hpp row_weights P)
#endif
        constexpr auto vp0_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
        noc_async_read(TensorAccessor(vp0_args, get_arg_val<uint32_t>(7), rows * 4).get_noc_addr(0), vpb, rows * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr int32_t* vpos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(vpb);
#ifdef TREE_VERIFY
        static_assert(rows == 4, "tree verify: the 4-row batch-1 verify");
        tr_bit = (static_cast<uint32_t>(vpos[3]) & TREE_BIT) != 0;
        if (tr_bit) {
            vpos[3] = vpos[0] + 1;  // (row 3 is at position p + 1: its draw key)
        }
#endif
        volatile tt_l1_ptr uint32_t* prm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(SAMPLE_ARG));
#if defined(ACCEPT_USERS) && ACCEPT_USERS == 2
        constexpr uint32_t NU = 2;
#else
        constexpr uint32_t NU = 1;
#endif
        constexpr uint32_t RU = rows / NU;  // each user's verify rows
#ifdef LEV_VERIFY
        // each user's stash record (valid: its tag is this block's first position and its drafts are this block's)
        // (after the 7 ACCEPT tensors' accessors: verify pos, t_toks, t_pos, t_rot, t_bound, t_cpos, t_crot)
        constexpr auto a1_ = TensorAccessorArgs<vp0_args.next_compile_time_args_offset()>();
        constexpr auto a2_ = TensorAccessorArgs<a1_.next_compile_time_args_offset()>();
        constexpr auto a3_ = TensorAccessorArgs<a2_.next_compile_time_args_offset()>();
        constexpr auto a4_ = TensorAccessorArgs<a3_.next_compile_time_args_offset()>();
        constexpr auto a5_ = TensorAccessorArgs<a4_.next_compile_time_args_offset()>();
        constexpr auto a6_ = TensorAccessorArgs<a5_.next_compile_time_args_offset()>();
        constexpr auto st_args = TensorAccessorArgs<a6_.next_compile_time_args_offset()>();
        const auto s_st = TensorAccessor(st_args, get_arg_val<uint32_t>(SAMPLE_ARG + 1), 2 * LEV_USER_BYTES);
        const uint32_t stb = vpb + 128;
        constexpr uint32_t ST_BYTES = LEV_HDR + (RU - 1) * LEV_REC;
        for (uint32_t u = 0; u < NU; ++u) {
            noc_async_read(s_st.get_noc_addr(0) + u * LEV_USER_BYTES, stb + u * LEV_USER_BYTES, ST_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* blk_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok);
        bool lev_ok[NU];
        for (uint32_t u = 0; u < NU; ++u) {
            volatile tt_l1_ptr uint32_t* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb + u * LEV_USER_BYTES);
            bool ok = static_cast<int32_t>(h[0]) == vpos[u * RU] && h[1] >= RU - 1;
            for (uint32_t i = 0; ok && i + 1 < RU; ++i) {
                ok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb + u * LEV_USER_BYTES + LEV_HDR + i * LEV_REC)[2] ==
                     blk_[u * RU + 1 + i];
            }
            lev_ok[u] = ok;
            h[0] = 0xFFFFFFFFu;  // (invalidate: written back below)
        }
        for (uint32_t u = 0; u < NU; ++u) {
            noc_async_write(stb + u * LEV_USER_BYTES, s_st.get_noc_addr(0) + u * LEV_USER_BYTES, 16);
        }
#ifdef TREE_VERIFY
        tr_on = tr_bit && lev_ok[0] && reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb)[2] == 1;
#endif
#endif
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
                volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes);
                for (uint32_t c = 0; c < n_lists; ++c) {
                    cand[(g * n_lists + c) * 2] = t[(r * n_lists + c) * 2];
                    cand[(g * n_lists + c) * 2 + 1] = t[(r * n_lists + c) * 2 + 1];
                }
            }
#if defined(ACCEPT_USERS) && ACCEPT_USERS == 2
            const uint32_t pu = 4 * (r / (rows / 2));
#else
            constexpr uint32_t pu = 0;
#endif
#ifdef TREE_VERIFY
            if (tr_on) {
                // rows [t0, a, a2, b]: row 0 tries a then b; row 1 (a accepted) Leviathan on a2 (below); row 2 the
                // bonus after a2; row 3 the bonus after b
                if (r == 0) {
                    uint32_t total = 0;
                    const uint32_t keep = RW_(cand, NC, n_lists, prm[pu + 1], prm[pu + 2], prm[pu + 3], tkey, tid, tw, total, pk);
                    volatile tt_l1_ptr uint32_t* q1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb + LEV_HDR);
                    volatile tt_l1_ptr uint32_t* q3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb + LEV_HDR + 2 * LEV_REC);
                    if (keep <= 1) {
                        best_id[0] = keep == 1 ? tid[0] : 0xFFFFFFFFu;
                        tr_oc = 3;
                    } else {
                        best_id[0] = tree_rrs2(tid, tw, keep, total, q1 + 4, q1 + 36, q1[0], q1[1], q1[2], q3 + 4, q3 + 36,
                                               q3[0], q3[1], q3[2], prm[pu], vpos[0], qh, tr_oc);
                    }
                    continue;
                }
                if (r == 1 && tr_oc != 1) {
                    best_id[1] = 0xFFFFFFFFu;  // (unused row: the same value on every device)
                    continue;
                }
                if (r >= 2) {
                    if (r == 2) {
                        tr_a2 = tr_oc == 1 && best_id[1] == blk_[2];
                    }
                    best_id[r] = 0xFFFFFFFFu;
                    if ((r == 2 && tr_a2) || (r == 3 && tr_oc == 2)) {
                        uint32_t total = 0;
                        const uint32_t keep = RW_(cand, NC, n_lists, prm[pu + 1], prm[pu + 2], prm[pu + 3], tkey, tid, tw, total, pk);
                        best_id[r] = keep <= 1 ? (keep == 1 ? tid[0] : 0xFFFFFFFFu)
                                               : pick(tid, tw, keep, total, draw_u(prm[pu], vpos[r]));
                    }
                    continue;
                }
            }
#endif
#ifdef LEV_VERIFY
            const uint32_t uu_ = r / RU, i_ = r % RU;
            if (lev_ok[uu_] && i_ + 1 < RU) {
                uint32_t total = 0;
                const uint32_t keep = RW_(cand, NC, n_lists, prm[pu + 1], prm[pu + 2], prm[pu + 3], tkey, tid, tw, total, pk);
                volatile tt_l1_ptr uint32_t* q =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stb + uu_ * LEV_USER_BYTES + LEV_HDR + i_ * LEV_REC);
                if (keep <= 1) {
                    best_id[r] = keep == 1 ? tid[0] : 0xFFFFFFFFu;
                } else {
                    best_id[r] = lev_row(tid, tw, keep, total, q + 4, q + 36, q[0], q[1], q[2], prm[pu], vpos[r], qh);
                }
                continue;
            }
#endif
#ifdef SAMPLE_RUNS
            {
                uint32_t total = 0;
                const uint32_t keep = RW_(cand, NC, n_lists, prm[pu + 1], prm[pu + 2], prm[pu + 3], tkey, tid, tw, total, pk);
                best_id[r] = keep <= 1 ? (keep == 1 ? tid[0] : 0xFFFFFFFFu)
                                       : pick(tid, tw, keep, total, draw_u(prm[pu], vpos[r]));
            }
#else
            best_id[r] = sample_row(cand, NC, prm[pu], prm[pu + 1], prm[pu + 2], prm[pu + 3], vpos[r], tkey, tid, tw, pk);
#endif
        }
    }
#elif defined(LEV_DRAFT)
    {
#if defined(ARGMAX_JOINT2)
        // (DFLASH_B2_JOINT) one 8-row drafter pass for two users: user u's block is rows 4 u .. 4 u + 3 ([last,
        // 3 drafts]); each user's drafts, q records and stash record exactly as its own 4-row pass (OUT_ROWS 4)
        static_assert(rows == 8, "joint LEV draft: two users of 4 rows");
        constexpr uint32_t OR_ = 4, NU_ = 2;
#elif defined(ARGMAX_OUT_ROWS)
        constexpr uint32_t OR_ = ARGMAX_OUT_ROWS, NU_ = 1;
        const uint32_t user0_ = get_arg_val<uint32_t>(7) / OR_;
#else
        constexpr uint32_t OR_ = rows, NU_ = 1;
        constexpr uint32_t user0_ = 0;
#endif
        constexpr uint32_t NC = ARGMAX_RING * LEV_N;
        const uint32_t sb = (scr + SAMPLE_SCR + 63) & ~63u;  // (64-byte aligned DRAM reads / writes)
        volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sb);
        volatile tt_l1_ptr int32_t* tkey = reinterpret_cast<volatile tt_l1_ptr int32_t*>(sb + NC * 8);
        const uint32_t posb = sb + NC * 8 + 128;  // the drafter positions (32 words)
        const uint32_t rec = posb + 128;          // the stash user record (LEV_USER_BYTES)
        tt_l1_ptr uint64_t* pk = reinterpret_cast<tt_l1_ptr uint64_t*>(rec + LEV_USER_BYTES);  // (row_weights P)
        constexpr auto tp_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
        constexpr auto st_args = TensorAccessorArgs<tp_args.next_compile_time_args_offset()>();
        const auto s_tp = TensorAccessor(tp_args, get_arg_val<uint32_t>(LEV_ARG), 128);
        const auto s_st = TensorAccessor(st_args, get_arg_val<uint32_t>(LEV_ARG + 1), 2 * LEV_USER_BYTES);
        noc_async_read(s_tp.get_noc_addr(0), posb, 128);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec);
        for (uint32_t uu = 0; uu < NU_; ++uu) {
#if defined(ARGMAX_JOINT2)
        const uint32_t user = uu, r0 = 4 * uu;  // (this user's drafter rows r0 .. r0 + 3)
        if (uu > 0) {
            noc_async_write_barrier();  // (the previous user's record left the staging buffer)
        }
#else
        const uint32_t user = user0_, r0 = 0;
#endif
        volatile tt_l1_ptr uint32_t* prm =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(LEV_ARG + 2)) + 4 * user;
        volatile tt_l1_ptr int32_t* dpos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(posb) + r0;
        const uint32_t seed = prm[0] ^ LEV_DRAFT_SALT;
        for (uint32_t r = 1; r < OR_; ++r) {
            for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
                volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes);
                for (uint32_t c = 0; c < LEV_N; ++c) {
                    cand[(g * LEV_N + c) * 2] = t[((r0 + r) * LEV_N + c) * 2];
                    cand[(g * LEV_N + c) * 2 + 1] = t[((r0 + r) * LEV_N + c) * 2 + 1];
                }
            }
            volatile tt_l1_ptr uint32_t* rr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + LEV_HDR + (r - 1) * LEV_REC);
            uint32_t total = 0;
            const uint32_t keep = RW_(cand, NC, LEV_N, prm[1], prm[2], prm[3], tkey, rr + 4, rr + 36, total, pk);
            uint32_t d = keep == 0 ? 0u : rr[4];
            if (keep > 1) {
                d = pick(rr + 4, rr + 36, keep, total, draw_u(seed, dpos[r]));
            }
            rr[0] = keep;
            rr[1] = total;
            rr[2] = d;
            rr[3] = 0;
            best_id[r0 + r] = d;
        }
        hdr[2] = 0;
#ifdef TREE_DRAFT
        // (DFLASH_TREE, the 4-row batch-1 round only) gated 2-candidate tree: when q1's top weight is below 0.9 of
        // its kept total (a drafter-only signal: the choice keeps the output distribution exact) and the block's
        // rows p+1 .. p+3 share one 32-position chunk ((p + 3) % 32 >= 2: masks and the K / V move stay in one tile),
        // draft row 3 becomes b ~ q1 without a (record 2 = q1 with a's weight zeroed), the stash header's word 2 is 1
        // and the verify position of row 3 gets TREE_BIT (row 3: K / V slot p + 3, RoPE / window position p + 1, its
        // attention skips slots p + 1, p + 2; argmax_merge LEV_VERIFY TREE_VERIFY does the 2-candidate rejection).
        static_assert(OR_ >= 4 && NU_ == 1, "tree draft: one user, >= 4 drafter rows");
        {
            volatile tt_l1_ptr uint32_t* q1r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + LEV_HDR);
            volatile tt_l1_ptr uint32_t* q3r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + LEV_HDR + 2 * LEV_REC);
            const uint32_t k1 = q1r[0], t1 = q1r[1];
            const int32_t p_ = dpos[0];
            const bool tree = k1 >= 2 && t1 > 0 && static_cast<uint64_t>(10) * q1r[36] < static_cast<uint64_t>(9) * t1 &&
                              ((p_ + 3) & 31) >= 2;
            if (tree) {
                const uint32_t a_ = q1r[2];
                uint32_t t3 = 0;
                for (uint32_t j = 0; j < k1; ++j) {
                    q3r[4 + j] = q1r[4 + j];
                    const uint32_t w = q1r[4 + j] == a_ ? 0u : q1r[36 + j];
                    q3r[36 + j] = w;
                    t3 += w;
                }
                uint32_t b_ = 0xFFFFFFFFu;
                if (t3 > 0) {
                    b_ = pick(q3r + 4, q3r + 36, k1, t3, draw_u(seed ^ TREE_B_SALT, dpos[1]));
                }
                if (b_ != 0xFFFFFFFFu && b_ != a_) {
                    q3r[0] = k1;
                    q3r[1] = t3;
                    q3r[2] = b_;
                    q3r[3] = 0;
                    best_id[r0 + 3] = b_;
                    hdr[2] = 1;
                    // the verify positions (64-byte aligned staging): row 3's entry gets TREE_BIT
                    constexpr auto vq_args = TensorAccessorArgs<st_args.next_compile_time_args_offset()>();
                    const auto s_vq = TensorAccessor(vq_args, get_arg_val<uint32_t>(LEV_ARG + 3), TREE_VPOS_BYTES);
                    const uint32_t vb = (rec + LEV_USER_BYTES + 64 * 8 + 63) & ~63u;  // (after row_weights' P)
                    noc_async_read(s_vq.get_noc_addr(0), vb, TREE_VPOS_BYTES);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    volatile tt_l1_ptr int32_t* vq = reinterpret_cast<volatile tt_l1_ptr int32_t*>(vb);
                    vq[3] = (p_ + 3) | static_cast<int32_t>(TREE_BIT);
                    noc_async_write(vb, s_vq.get_noc_addr(0), TREE_VPOS_BYTES);
                }
            }
        }
#endif
        hdr[0] = static_cast<uint32_t>(dpos[0]);
        hdr[1] = OR_ - 1;
        hdr[3] = 0;
        noc_async_write(rec, s_st.get_noc_addr(0) + user * LEV_USER_BYTES, LEV_HDR + (OR_ - 1) * LEV_REC);
        }
    }
#else
    for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes);
        for (uint32_t r = 0; r < rows; ++r) {
            take(r, static_cast<int32_t>(t[2 * r]), t[2 * r + 1]);
        }
    }
#endif

    // 3. the result
    volatile tt_l1_ptr uint32_t* src_tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);  // reuse
#ifdef ARGMAX_OUT_ROWS
    const uint32_t out_off = get_arg_val<uint32_t>(7);  // (a runtime arg: the two users' programs are one program)
#else
#define ARGMAX_OUT_ROWS rows
    constexpr uint32_t out_off = 0;
#endif
    if constexpr (kind == 0) {
        // ARGMAX_OUT_ROWS (two-user verify): [last, best[1] .. best[OUT_ROWS - 1]] into entries out_off (runtime
        // arg 7) .. of the verify token input (one user's block rows)
        o[0] = src_tok[0];
        for (uint32_t r = 1; r < ARGMAX_OUT_ROWS; ++r) {
            o[r] = best_id[r];
        }
#ifdef ARGMAX_JOINT2
        static_assert(rows == 8, "joint draft: two users of 4 rows");
        o[4] = src_tok[4];  // (DFLASH_B2_JOINT: rows 4 .. 7 are user 1's block [last, 3 drafts])
#endif
    } else {
        uint32_t blk[rows];
        for (uint32_t r = 0; r < rows; ++r) {
            blk[r] = src_tok[r];
        }
        for (uint32_t r = 0; r < rows; ++r) {
            o[r] = blk[r];
            o[rows + r] = best_id[r];
        }
#ifdef TREE_VERIFY
        // (DFLASH_TREE) the tree's outcome as a chain (block tokens that the walk below and the host's accepted()
        // read): a path [t0, a, a2, -]; b accepted [t0, b, -, -] with targets [b, bonus after b]; both rejected
        // [t0, -, -, -]. A tree position word without a valid tree stash: rows 0 .. 2 are a chain, row 3 is cut.
        if (tr_on) {
            o[3] = 0xFFFFFFFFu;
            if (tr_oc == 2) {
                o[1] = best_id[0];
                o[2] = 0xFFFFFFFFu;
                best_id[1] = best_id[3];
                o[rows + 1] = best_id[3];
            } else if (tr_oc == 3) {
                o[1] = 0xFFFFFFFFu;
                o[2] = 0xFFFFFFFFu;
            }
        } else if (tr_bit) {
            o[3] = 0xFFFFFFFFu;
        }
#endif
#ifdef B1_PEN
        if (pmon) {
            uint32_t k = 0;  // (the acceptance below)
            while (k + 1 < rows && o[1 + k] == best_id[k]) {
                ++k;
            }
            // greedy rows (top_k 1): the first committed row whose winner may not be the penalised argmax over the
            // whole vocabulary (flag: the host re-runs the step on the penalised lanes). Sampled rows: the first row
            // whose top-k set may miss a column outside the candidates (below).
            const uint32_t ptk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(SAMPLE_ARG))[2];
            const bool pgr = ptk == 1;
            uint32_t f = rows;
#ifdef B1_MASK
            for (uint32_t r = 0; r <= k && f == rows && mon; ++r) {
                if (best_id[r] == 0xFFFFFFFFu) {
                    f = r;  // (no allowed candidate: any row)
                }
            }
#endif
            for (uint32_t r = 0; r <= k && f == rows && pgr; ++r) {
                int32_t wk = INT32_MIN;
                for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
                    volatile tt_l1_ptr uint32_t* q =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes) + r * n_lists * 2;
                    for (uint32_t c = 0; c < n_lists; ++c) {
                        if (q[2 * c + 1] == best_id[r]) {
                            wk = static_cast<int32_t>(q[2 * c]);
                        }
                    }
                }
                if (wk < gub[r] && key_q8(wk) < key_q8(gthr[r]) + PEN_EPS_Q8) {
                    f = r;
                }
            }
            // sampled rows: a row draws from its top_k (ptk) candidates, which are its top_k over the whole vocabulary
            // only when at least ptk allowed candidates outrank every column outside the candidates (each of those
            // scores at most about max_d thr_d, and below max_d ub_d). Every row is checked, not only the committed
            // ones, so the flag depends on the drafts and the state but not on the draws: re-running a flagged step
            // on the penalised lanes keeps every committed token an exact draw.
            for (uint32_t r = 0; r < rows && f == rows && !pgr; ++r) {
                uint32_t n = 0;
                for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
                    volatile tt_l1_ptr uint32_t* q =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes) + r * n_lists * 2;
                    for (uint32_t c = 0; c < n_lists; ++c) {
                        const int32_t key = static_cast<int32_t>(q[2 * c]);
                        if (q[2 * c + 1] != 0xFFFFFFFFu &&
                            (key >= gub[r] || key_q8(key) >= key_q8(gthr[r]) + PEN_EPS_Q8)) {
                            ++n;
                        }
                    }
                }
                if (n < ptk) {
                    f = r;
                }
            }
            // COMMIT: the accepted drafts at a + 1 .. a + k, the target's token at a + k + 1
            if (pon) {
                for (uint32_t j = 1; j <= k; ++j) {
                    pen::commit(pring, PEN_RING, pa + static_cast<int32_t>(j), o[j], pupd);
                }
                pen::commit(pring, PEN_RING, pa + static_cast<int32_t>(k) + 1, best_id[k], pupd);
                pen::clear_past(pring, PEN_RING, pa + static_cast<int32_t>(k) + 1, pupd);
                noc_async_write(pb_ring, p_ring.get_noc_addr(ps), PEN_RING * 8);
            }
            if (f < rows) {
                o[0] = o[0] | 0x80000000u | (f << 20);
            }
        }
#endif
    }
    if constexpr (kind == 0) {
        noc_async_write(scr, s_out.get_noc_addr(0) + out_off * 4, ARGMAX_OUT_ROWS * 4);
    } else {
        noc_async_write(scr, s_out.get_noc_addr(0), out_page);
    }
#ifdef ACCEPT
    if constexpr (kind == 1) {
        constexpr uint32_t ROWS_D = 32;  // drafter input rows
        constexpr auto vp_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
        constexpr auto tk_args = TensorAccessorArgs<vp_args.next_compile_time_args_offset()>();
        constexpr auto tp_args = TensorAccessorArgs<tk_args.next_compile_time_args_offset()>();
        constexpr auto tr_args = TensorAccessorArgs<tp_args.next_compile_time_args_offset()>();
        constexpr auto tb_args = TensorAccessorArgs<tr_args.next_compile_time_args_offset()>();
        constexpr auto cp_args = TensorAccessorArgs<tb_args.next_compile_time_args_offset()>();
        constexpr auto cr_args = TensorAccessorArgs<cp_args.next_compile_time_args_offset()>();
        constexpr uint32_t ab = 7;  // the ACCEPT tensors' runtime args
        const auto s_vp = TensorAccessor(vp_args, get_arg_val<uint32_t>(ab), rows * 4);
        const auto s_tk = TensorAccessor(tk_args, get_arg_val<uint32_t>(ab + 1), ROWS_D * 4);
        const auto s_tp = TensorAccessor(tp_args, get_arg_val<uint32_t>(ab + 2), ROWS_D * 4);
        const auto s_tr = TensorAccessor(tr_args, get_arg_val<uint32_t>(ab + 3), ROWS_D * 4);
        const auto s_tb = TensorAccessor(tb_args, get_arg_val<uint32_t>(ab + 4), ROWS_D * 4);
        const auto s_cp = TensorAccessor(cp_args, get_arg_val<uint32_t>(ab + 5), ROWS_D * 4);
        const auto s_cr = TensorAccessor(cr_args, get_arg_val<uint32_t>(ab + 6), ROWS_D * 4);
#if defined(ACCEPT_USERS) && ACCEPT_USERS == 2
        // two users (dflash/verify.py users=2): user u's block is rows 4 u .. 4 u + 3 ([last, 3 drafts]); its
        // acceptance k_u, its verify rows' next positions, and its drafter inputs (ACCEPT_DRAFT_ROWS drafter block
        // rows) into its own tensors (user 1's: runtime args ab + 7 .., laid out like user 0's); its context rows
        // are the verify rows 4 u .. 4 u + k_u (the others -1)
        constexpr uint32_t R = rows / 2, D = ACCEPT_DRAFT_ROWS;
        const uint32_t a = scr + 256;
        noc_async_read(s_vp.get_noc_addr(0), a, rows * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        int32_t start[2];
        start[0] = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a)[0];
        start[1] = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a)[R];
        volatile tt_l1_ptr int32_t* vp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a);
        int32_t s2u[2];
        uint32_t tok0[2];
        for (uint32_t u = 0; u < 2; ++u) {
            uint32_t k = 0;
            while (k + 1 < R && o[u * R + 1 + k] == best_id[u * R + k]) {
                ++k;
            }
            const int32_t s2 = start[u] + static_cast<int32_t>(k) + 1;
            s2u[u] = s2;
            tok0[u] = best_id[u * R + k];
            const uint32_t b = a + 128 + u * 768;  // 6 x 128 B per user
            volatile tt_l1_ptr int32_t* tk = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b);
            volatile tt_l1_ptr int32_t* tp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b + 128);
            volatile tt_l1_ptr int32_t* tr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b + 256);
            volatile tt_l1_ptr int32_t* tb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b + 384);
            volatile tt_l1_ptr int32_t* cp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b + 512);
            volatile tt_l1_ptr int32_t* cr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b + 640);
            for (uint32_t i = 0; i < R; ++i) {
                vp[u * R + i] = s2 + static_cast<int32_t>(i);
            }
            for (uint32_t i = 0; i < ROWS_D; ++i) {
                const bool blk = i < D;
                tk[i] = i == 0 ? static_cast<int32_t>(best_id[u * R + k]) : static_cast<int32_t>(ACCEPT_MASK_ID);
                tp[i] = blk ? s2 + static_cast<int32_t>(i) : -1;
                tr[i] = blk ? s2 + static_cast<int32_t>(i) : 0;
                tb[i] = blk ? s2 + static_cast<int32_t>(D) - 1 : -1;
                const bool ctx = i >= u * R && i <= u * R + k;
                cp[i] = ctx ? start[u] + static_cast<int32_t>(i - u * R) : -1;
                cr[i] = ctx ? start[u] + static_cast<int32_t>(i - u * R) : 0;
            }
            const uint32_t ua = ab + 1 + u * 6;
            noc_async_write(b, TensorAccessor(tk_args, get_arg_val<uint32_t>(ua), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(b + 128, TensorAccessor(tp_args, get_arg_val<uint32_t>(ua + 1), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(b + 256, TensorAccessor(tr_args, get_arg_val<uint32_t>(ua + 2), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(b + 384, TensorAccessor(tb_args, get_arg_val<uint32_t>(ua + 3), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(b + 512, TensorAccessor(cp_args, get_arg_val<uint32_t>(ua + 4), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(b + 640, TensorAccessor(cr_args, get_arg_val<uint32_t>(ua + 5), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
        }
#ifdef ACCEPT_JOINT
        // (DFLASH_B2_JOINT) the joint draft pass's inputs (runtime args ab + 13 ..: t_toks, t_pos, t_rot, t_bound):
        // rows 4 u .. 4 u + 3 = user u's 4-row block (attention bound at its 4th position), rows 8 .. unused;
        // staged where user 0's rows were (after their writes land)
        noc_async_write_barrier();
        {
            const uint32_t jb = a + 128;
            volatile tt_l1_ptr int32_t* jk = reinterpret_cast<volatile tt_l1_ptr int32_t*>(jb);
            volatile tt_l1_ptr int32_t* jp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(jb + 128);
            volatile tt_l1_ptr int32_t* jr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(jb + 256);
            volatile tt_l1_ptr int32_t* jt = reinterpret_cast<volatile tt_l1_ptr int32_t*>(jb + 384);
            for (uint32_t i = 0; i < ROWS_D; ++i) {
                const bool in = i < 8;
                const uint32_t u = in ? i / 4 : 0, j = i % 4;
                jk[i] = in && j == 0 ? static_cast<int32_t>(tok0[u]) : static_cast<int32_t>(ACCEPT_MASK_ID);
                jp[i] = in ? s2u[u] + static_cast<int32_t>(j) : -1;
                jr[i] = in ? s2u[u] + static_cast<int32_t>(j) : 0;
                jt[i] = in ? s2u[u] + 3 : -1;
            }
            noc_async_write(jb, TensorAccessor(tk_args, get_arg_val<uint32_t>(ab + 13), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(jb + 128, TensorAccessor(tp_args, get_arg_val<uint32_t>(ab + 14), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(jb + 256, TensorAccessor(tr_args, get_arg_val<uint32_t>(ab + 15), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
            noc_async_write(jb + 384, TensorAccessor(tb_args, get_arg_val<uint32_t>(ab + 16), ROWS_D * 4).get_noc_addr(0), ROWS_D * 4);
        }
#endif
        noc_async_write(a, s_vp.get_noc_addr(0), rows * 4);
#else
#ifdef ACCEPT_DRAFT_ROWS
        // (img_b1k DFLASH_B1_V4) a 4-row verify of an 8-row drafter block: the drafter rows and the (shared, 8-row)
        // verify positions span D rows
        constexpr uint32_t D = ACCEPT_DRAFT_ROWS;
#else
        constexpr uint32_t D = rows;
#endif
        const uint32_t a = scr + 256;  // 7 x 128 B staging after the result
        noc_async_read(s_vp.get_noc_addr(0), a, rows * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const int32_t start = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a)[0];
        uint32_t k = 0;
        while (k + 1 < rows && o[1 + k] == best_id[k]) {
            ++k;
        }
        const int32_t s2 = start + static_cast<int32_t>(k) + 1;
        volatile tt_l1_ptr int32_t* vp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a);
        volatile tt_l1_ptr int32_t* tk = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 128);
        volatile tt_l1_ptr int32_t* tp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 256);
        volatile tt_l1_ptr int32_t* tr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 384);
        volatile tt_l1_ptr int32_t* tb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 512);
        volatile tt_l1_ptr int32_t* cp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 640);
        volatile tt_l1_ptr int32_t* cr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 768);
        for (uint32_t i = 0; i < ROWS_D; ++i) {
            const bool blk = i < D;
            if (blk) {
                vp[i] = s2 + static_cast<int32_t>(i);
            }
            tk[i] = i == 0 ? static_cast<int32_t>(best_id[k]) : static_cast<int32_t>(ACCEPT_MASK_ID);
            tp[i] = blk ? s2 + static_cast<int32_t>(i) : -1;
            tr[i] = blk ? s2 + static_cast<int32_t>(i) : 0;
            tb[i] = blk ? s2 + static_cast<int32_t>(D) - 1 : -1;
            cp[i] = i <= k ? start + static_cast<int32_t>(i) : -1;
            cr[i] = i <= k ? start + static_cast<int32_t>(i) : 0;
        }
#ifdef TREE_VERIFY
        // b accepted: the drafter context of position p + 1 is verify row 3's (row 1 is a's); the target K / V row
        // of b moves from slot p + 3 to p + 1 (kernels/kv_move.cpp, the next program)
        if (tr_on && tr_oc == 2) {
            cp[1] = -1;
            cr[1] = 0;
            cp[3] = start + 1;
            cr[3] = start + 1;
        }
        {
            // (after the stash's accessor, which follows the 7 ACCEPT tensors' in LEV_VERIFY)
            constexpr auto st2_ = TensorAccessorArgs<cr_args.next_compile_time_args_offset()>();
            constexpr auto mv_args = TensorAccessorArgs<st2_.next_compile_time_args_offset()>();
            const auto s_mv = TensorAccessor(mv_args, get_arg_val<uint32_t>(TREE_MV_ARG), 64);
            volatile tt_l1_ptr int32_t* mv = reinterpret_cast<volatile tt_l1_ptr int32_t*>(a + 896);
            const bool move = tr_on && tr_oc == 2;
            mv[0] = move ? 1 : 0;
            mv[1] = start + 3;
            mv[2] = start + 1;
            for (uint32_t i = 3; i < 16; ++i) {
                mv[i] = 0;
            }
            noc_async_write(a + 896, s_mv.get_noc_addr(0), 64);
        }
#endif
        noc_async_write(a, s_vp.get_noc_addr(0), D * 4);
        noc_async_write(a + 128, s_tk.get_noc_addr(0), ROWS_D * 4);
        noc_async_write(a + 256, s_tp.get_noc_addr(0), ROWS_D * 4);
        noc_async_write(a + 384, s_tr.get_noc_addr(0), ROWS_D * 4);
        noc_async_write(a + 512, s_tb.get_noc_addr(0), ROWS_D * 4);
        noc_async_write(a + 640, s_cp.get_noc_addr(0), ROWS_D * 4);
        noc_async_write(a + 768, s_cr.get_noc_addr(0), ROWS_D * 4);
#endif
    }
#endif
    noc_async_write_barrier();
}
