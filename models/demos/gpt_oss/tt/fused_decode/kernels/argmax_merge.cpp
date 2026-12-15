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

#ifdef SAMPLE
// SAMPLE (dflash/argmax.py sample=True, DFLASH_SAMPLE): temperature / top-k / top-p sampling instead of the argmax.
// The drafts are deterministic (one-hot proposals), so exact speculative sampling is: draw y_r from the target's
// distribution at every verify row and accept while y_r equals the next draft; y at the first mismatch is the
// committed token. Each device sends all n_lists candidates [key, global id] of every row (not just its best); after
// the exchange each row's ARGMAX_RING * n_lists candidates give its top min(top_k, 32) by key (ties to the lower id,
// as the argmax merge), their weights 2^((v_j - v_0) / T * log2 e) in Q24 (v = key_q8, the BF16 logit in Q8; 2^-x by
// a 257-entry table), the smallest prefix holding top_p of the mass, and the token whose cumulative weight passes
// u * total, u = hash(row seed, row position) (each position commits once and draws after the first rejection are
// unused, so a per-position counter-based draw is exact). top_k 1 is the argmax. The draw overwrites best_id[]: the
// result and the device acceptance below are unchanged.
// Parameters: runtime arg SAMPLE_ARG = the L1 address (this core) of [seed, inv_temp Q16, top_k, top_p Q16] per user
// (two users with ACCEPT_USERS 2: user u's at word 4 u).
#ifndef CUT_T
#define SAMPLE_KEY_Q8 1
#endif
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

#if defined(CUT_T) || defined(SAMPLE_KEY_Q8)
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
#ifdef ARGMAX_ROWS16
    // DFLASH_B1_LOOK16: 16 rows, a 128-byte slot ([key, id] per row); no CUT, no device acceptance
    static_assert(rows == 16, "ARGMAX_ROWS16: 16 rows");
#else
    static_assert(2 * rows <= 16, "a 64-byte slot holds [key, id] for 8 rows");
#endif
#ifdef SAMPLE
    static_assert(kind == 1, "SAMPLE: the verify merge");
    static_assert(n_lists * ARGMAX_RING <= 64, "SAMPLE: at most 64 candidates per row");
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
    for (uint32_t c = 0; c < n_lists; ++c) {
        for (uint32_t r = 0; r < rows; ++r) {
            take(r, static_cast<int32_t>(l[(c * rows + r) * 2]), voff + l[(c * rows + r) * 2 + 1]);
        }
    }
#ifdef CUT_T
    constexpr uint32_t slot_bytes = 128;  // [key, id, second key, 0] per row
    volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload);
    for (uint32_t r = 0; r < rows; ++r) {
        int32_t sec = INT32_MIN;
        for (uint32_t c = 0; c < n_lists; ++c) {
            const int32_t key = static_cast<int32_t>(l[(c * rows + r) * 2]);
            if (voff + l[(c * rows + r) * 2 + 1] != best_id[r] && key > sec) {
                sec = key;
            }
        }
        pl[4 * r] = static_cast<uint32_t>(best_key[r]);
        pl[4 * r + 1] = best_id[r];
        pl[4 * r + 2] = static_cast<uint32_t>(sec);
        pl[4 * r + 3] = 0;
    }
#elif defined(SAMPLE)
    constexpr uint32_t slot_bytes = rows * n_lists * 8;  // [key, global id] x n_lists per row
    volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n_lists; ++c) {
            pl[(r * n_lists + c) * 2] = l[(c * rows + r) * 2];
            pl[(r * n_lists + c) * 2 + 1] = voff + l[(c * rows + r) * 2 + 1];
        }
#ifdef SAMPLE_RUNS
        static_assert(n_lists <= 16, "SAMPLE_RUNS: at most 16 lists");
        sort_run(pl + r * n_lists * 2, n_lists);
#endif
    }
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
#ifdef ARGMAX_ROWS16
    constexpr uint32_t slot_bytes = 128;
#else
    constexpr uint32_t slot_bytes = 64;
#endif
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
#ifdef CUT_T
    for (uint32_t r = 0; r < rows; ++r) {
        best_key[r] = INT32_MIN;
        best_id[r] = 0xFFFFFFFFu;
    }
    for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes);
        for (uint32_t r = 0; r < rows; ++r) {
            take(r, static_cast<int32_t>(t[4 * r]), t[4 * r + 1]);
        }
    }
    uint32_t cut = rows;
    for (uint32_t r = 1; r < rows && cut == rows; ++r) {
        int32_t sec = INT32_MIN;
        for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes);
            const int32_t v = static_cast<int32_t>(t[4 * r + 1] == best_id[r] ? t[4 * r + 2] : t[4 * r]);
            sec = v > sec ? v : sec;
        }
        if (sec != INT32_MIN && key_q8(best_key[r]) - key_q8(sec) < CUT_T) {
            cut = r;
        }
    }
#ifdef CUT_FIX
    cut = CUT_FIX;  // (DFLASH_CUT_FIX: a fixed cut: rows >= CUT_FIX leave the MoE union, acceptance stops at CUT_FIX - 1 drafts)
#endif
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(CUT_ARG))[0] = cut;
#elif defined(SAMPLE)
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
            const uint32_t keep = RW_(cand, NC, LEV_N, LEVQ_INV(prm[1]), prm[2], prm[3], tkey, rr + 4, rr + 36, total, pk);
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
        hdr[0] = static_cast<uint32_t>(dpos[0]);
        hdr[1] = OR_ - 1;
        hdr[2] = 0;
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
#ifdef REMAP
        {
            // pruned drafter head: best_id = the kept-column (virtual) id; the table maps it to the token id
            constexpr auto map_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
            const auto s_map = TensorAccessor(map_args, get_arg_val<uint32_t>(7), 64);
            const uint32_t mbuf = (tok + src_page + 127) & ~63u;
            for (uint32_t r = 1; r < rows; ++r) {
                noc_async_read(s_map.get_noc_addr(best_id[r] >> 4), mbuf + 64 * r, 64);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 1; r < rows; ++r) {
                best_id[r] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mbuf + 64 * r)[best_id[r] & 15];
            }
        }
#endif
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
#ifdef DRAFT_KEEP
        for (uint32_t r = DRAFT_KEEP + 1; r < rows; ++r) {
            o[r] = o[DRAFT_KEEP];  // (repeat the last kept draft: fewer distinct tokens, fewer experts in the verify)
        }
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
#ifdef CUT_K1
        {
            // the drafter's cut: rows >= c ran on row 0's experts; acceptance (device and host) stops at c - 1 drafts
            volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(CUT_ARG));
            invalidate_l1_cache();
            const uint32_t c = cp[0];
            if (c >= 1 && c < rows) {
                o[c] = 0xFFFFFFFFu;
            }
            cp[0] = rows;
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
