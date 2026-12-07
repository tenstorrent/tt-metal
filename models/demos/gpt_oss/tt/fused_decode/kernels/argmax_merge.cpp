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
    constexpr uint32_t slot_bytes = 64;
    volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload);
    for (uint32_t r = 0; r < rows; ++r) {
        pl[2 * r] = static_cast<uint32_t>(best_key[r]);
        pl[2 * r + 1] = best_id[r];
    }

    // 2. exchange: the sender (local mode) copies the payload into this device's own slot too, so every device's
    // slot arrives with one increment of the receive semaphore
    noc_semaphore_inc(get_noc_addr(get_semaphore(ARGMAX_SEND_SEM)), 1);  // the sender may go
    noc_async_atomic_barrier();
    volatile tt_l1_ptr uint32_t* recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(6));
    noc_semaphore_wait(recv, ARGMAX_RING);
    noc_semaphore_set(recv, 0);
    invalidate_l1_cache();
    for (uint32_t g = 0; g < ARGMAX_RING; ++g) {
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + g * slot_bytes);
        for (uint32_t r = 0; r < rows; ++r) {
            take(r, static_cast<int32_t>(t[2 * r]), t[2 * r + 1]);
        }
    }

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
    } else {
        uint32_t blk[rows];
        for (uint32_t r = 0; r < rows; ++r) {
            blk[r] = src_tok[r];
        }
        for (uint32_t r = 0; r < rows; ++r) {
            o[r] = blk[r];
            o[rows + r] = best_id[r];
        }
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
        for (uint32_t u = 0; u < 2; ++u) {
            uint32_t k = 0;
            while (k + 1 < R && o[u * R + 1 + k] == best_id[u * R + k]) {
                ++k;
            }
            const int32_t s2 = start[u] + static_cast<int32_t>(k) + 1;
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
        noc_async_write(a, s_vp.get_noc_addr(0), rows * 4);
#else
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
            const bool blk = i < rows;
            if (blk) {
                vp[i] = s2 + static_cast<int32_t>(i);
            }
            tk[i] = i == 0 ? static_cast<int32_t>(best_id[k]) : static_cast<int32_t>(ACCEPT_MASK_ID);
            tp[i] = blk ? s2 + static_cast<int32_t>(i) : -1;
            tr[i] = blk ? s2 + static_cast<int32_t>(i) : 0;
            tb[i] = blk ? s2 + static_cast<int32_t>(rows) - 1 : -1;
            cp[i] = i <= k ? start + static_cast<int32_t>(i) : -1;
            cr[i] = i <= k ? start + static_cast<int32_t>(i) : 0;
        }
        noc_async_write(a, s_vp.get_noc_addr(0), rows * 4);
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
