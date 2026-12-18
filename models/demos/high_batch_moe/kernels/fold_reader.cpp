// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Fold, end core reader (NCRISC on NOC0: the DRAM reads, the shared rows' local copies, and the ring slots' credits to
// the shared expert's cores, so nothing enters a cluster's NOC1 multicast rectangle from outside). Host side:
// fold.build_fold(). End core e of cluster c owns the cluster's row tiles i = e, e + NE, .. (global row tile
// c + NCL i), in the order the cluster produces them. The cluster's GC cores
// (shared_reader.cpp) write the shared expert's rows of this core's k-th row tile half by half into this core's ring:
// half h (tokens 16 h .. 16 h + 15) is the core's half m = 2 k + h and lands in ring slot h, each writer its columns
// of the 16 rows and then its flag word (h GC + j) = m + 1.
// Per token t of half m, once all GC flags of the slot read m + 1:
// - its K routed rows (pages t K + j of the row-major routed rows) into CB rows, row j at tile slots 4 j .. 4 j + 3 (a
//   row of H elements read contiguously into four 1024-element tile slots);
// - the shared row from the ring slot into row K (a NoC read of this core's own L1);
// - its K gate weights (fp32, page t of w, into the scratch), then converted to bf16 at element 0 of K scalar tiles
//   of CB w, followed by 1.0 for the shared row (fold_compute.cpp sums the S = K + 1 weighted rows).
// Up to NBUF tokens are in flight, each on its own transaction id. Once a half's last token has landed (its shared rows
// are copied out, so the slot is free for half m + 2), m + 1 goes into word e of every writer's FCRED (inline
// writes).
// Zeroed once: a row of H = 3840 elements fills 3.75 of its 4 tile slots, so the rest of each row's 4th slot stays
// zero, as do the scalar tiles' other elements.
// Start: this core's flags are zeroed, then + 1 on the start barrier master's semaphore 2 (the master: end core 0 of
// cluster 0); the master waits for every member (the shared expert's cores, its hubs, the end cores), then sets
// semaphore 3 on each; all wait for it (no flag or credit lands before its word is cleared).
// Arguments: kernel_args.FOLD_READER_CT / FOLD_READER_RT.
// CT: CT_K K (routed rows a token), CT_ROW_BYTES row bytes (H * 2), CT_W_SCRATCH the weight scratch (L1, 64 B aligned,
//     NBUF pages of 64 B), CT_NBUF NBUF, CT_W_CB_BYTES CB w bytes, CT_NE NE (end cores a cluster), CT_NCL NCL
//     (clusters), CT_R R (row tiles), CT_T T (tokens), CT_END_RING the end ring, CT_END_FLAGS its flags (L1 addresses;
//     flags 16 B apart), CT_GC GC (cores a cluster), CT_WRITER_CREDITS FCRED (the writers' L1), CT_ROWS_CB CB rows,
//     CT_W_CB CB w, CT_ACCESSORS: TensorAccessorArgs(routed rows), TensorAccessorArgs(w).
// RT: RT_ROWS routed rows address, RT_W w address, RT_C c, RT_E e, RT_STAMPS stamps (3: cycles waiting on the reads,
//     4: for CB space, 7: for the slots' flags), RT_WRITERS + j: writer j's NoC x | y << 8 (GC of them), then
//     (RT_WRITERS + GC) the master's, then (the master only) the barrier's member count and every member's
//     NoC x | y << 8.
#include "api/dataflow/dataflow_api.h"
#include "read_vc.hpp"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

FORCE_INLINE uint16_t bf16_rne(uint32_t f) { return static_cast<uint16_t>((f + 0x7FFF + ((f >> 16) & 1)) >> 16); }

FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(CT_K);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(CT_ROW_BYTES);
    constexpr uint32_t w_scratch = get_compile_time_arg_val(CT_W_SCRATCH);
    constexpr uint32_t NBUF = get_compile_time_arg_val(CT_NBUF);
    constexpr uint32_t w_cb_bytes = get_compile_time_arg_val(CT_W_CB_BYTES);
    constexpr uint32_t NE = get_compile_time_arg_val(CT_NE);
    constexpr uint32_t NCL = get_compile_time_arg_val(CT_NCL);
    constexpr uint32_t R = get_compile_time_arg_val(CT_R);
    constexpr uint32_t T = get_compile_time_arg_val(CT_T);
    constexpr uint32_t end_ring = get_compile_time_arg_val(CT_END_RING);
    constexpr uint32_t end_flags = get_compile_time_arg_val(CT_END_FLAGS);
    constexpr uint32_t GC = get_compile_time_arg_val(CT_GC);
    constexpr uint32_t writer_credits = get_compile_time_arg_val(CT_WRITER_CREDITS);
    constexpr uint32_t rows_cb = get_compile_time_arg_val(CT_ROWS_CB);
    constexpr uint32_t w_cb = get_compile_time_arg_val(CT_W_CB);
    constexpr auto rows_args = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto w_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    // S rows a token (K routed + the shared), TPR tile slots a row
    constexpr uint32_t S = K + 1, TPR = 4, tile_bytes = 2048, tok_pages = S * TPR, tok_bytes = tok_pages * tile_bytes;
    static_assert(row_bytes <= TPR * tile_bytes && NBUF >= 1 && NBUF < 16);

    const uint32_t c = get_arg_val<uint32_t>(RT_C), e = get_arg_val<uint32_t>(RT_E);
    const auto routed_rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(RT_ROWS), row_bytes);
    const auto gate_weights = TensorAccessor(w_args, get_arg_val<uint32_t>(RT_W), 64);
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(RT_STAMPS));
    auto state_word = [](uint32_t base, uint32_t i) -> volatile tt_l1_ptr uint32_t& {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16);
    };
    // this core's tokens: q -> its row tile k = q / 32 (global c + NCL (e + NE k)), token 32 (that row tile) + q % 32
    auto row_tile_of = [&](uint32_t k) { return c + NCL * (e + NE * k); };
    uint32_t n_tokens = 0;
    for (uint32_t k = 0; row_tile_of(k) < R; ++k) {
        const uint32_t t0 = row_tile_of(k) * 32;
        n_tokens += T - t0 < 32 ? (T > t0 ? T - t0 : 0) : 32;
    }
    auto token_of = [&](uint32_t q) { return row_tile_of(q / 32) * 32 + q % 32; };
    auto ends_half = [&](uint32_t q) { return q % 16 == 15 || q + 1 == n_tokens; };

    const uint32_t rows_base = get_write_ptr(rows_cb);
    for (uint32_t j = 0; j < NBUF * S; ++j) {
        zero_l1(rows_base + j * TPR * tile_bytes + row_bytes, TPR * tile_bytes - row_bytes);
    }
    zero_l1(get_write_ptr(w_cb), w_cb_bytes);
    const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    {  // the start barrier
        for (uint32_t j = 0; j < 2 * GC; ++j) {
            state_word(end_flags, j) = 0;
        }
        const uint32_t master_xy = get_arg_val<uint32_t>(RT_WRITERS + GC);
        const uint32_t count_sem = get_semaphore(2), go_sem = get_semaphore(3);
        noc_semaphore_inc(get_noc_addr(master_xy & 0xFF, master_xy >> 8, count_sem), 1);
        noc_async_atomic_barrier();
        if (c == 0 && e == 0) {
            const uint32_t n = get_arg_val<uint32_t>(6 + GC);  // (RT_WRITERS + GC + 1)
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_sem), n);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t member_xy = get_arg_val<uint32_t>(7 + GC + j);  // (RT_WRITERS + GC + 2 + j)
                noc_inline_dw_write(get_noc_addr(member_xy & 0xFF, member_xy >> 8, go_sem), 1);
            }
            noc_async_write_barrier();
        }
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_sem), 1);
    }
    uint32_t t_read_wait = 0, t_space_wait = 0, t_flag_wait = 0;
    uint32_t issued = 0, landed = 0;  // tokens whose reads were issued / have landed
#ifndef FOLD_PW
#define FOLD_PW 0  // (routed-row pages in flight, over the tokens' transaction ids; 0: unbounded - a token's K at once)
#endif
    auto inflight = [&]() {
        uint32_t n = 0;
        for (uint32_t b = 0; b < NBUF; ++b) {
            n += NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, 1 + b);
        }
        return n;
    };
    uint32_t ip = 0, dst = 0;  // (the token being issued: its next routed row, its buffer)
    bool waiting = false;
    uint32_t w0 = 0;
    while (landed < n_tokens) {
        while (issued < n_tokens && issued - landed < NBUF) {
            const uint32_t i = issued % 32, h = i / 16, m = 2 * (issued / 32) + h, t = token_of(issued);
            const uint32_t buf = issued % NBUF;
            if (ip == 0) {
                if (i % 16 == 0) {  // (the slot's rows all in: every writer's flag)
                    const uint32_t a = wall();
                    for (uint32_t j = 0; j < GC; ++j) {
                        do {
                            invalidate_l1_cache();
                        } while (state_word(end_flags, h * GC + j) < m + 1);
                    }
                    t_flag_wait += wall() - a;
                }
                const uint32_t a = wall();
                cb_reserve_back(rows_cb, (issued - landed + 1) * tok_pages);
                t_space_wait += wall() - a;
                dst = rows_base + buf * tok_bytes;
            }
            noc_async_read_set_trid(1 + buf);
            while (ip < K && (FOLD_PW == 0 || inflight() < FOLD_PW)) {
                ws_rvc::before(t * K + ip);
                noc_async_read_page(t * K + ip, routed_rows, dst + ip * TPR * tile_bytes);
                ++ip;
            }
            if (ip < K) {
                noc_async_read_set_trid(0);
                break;
            }
            noc_async_read(self | (end_ring + (h * 16 + i % 16) * row_bytes), dst + K * TPR * tile_bytes, row_bytes);
            noc_async_read_page(t, gate_weights, w_scratch + buf * 64);
            noc_async_read_set_trid(0);
            ip = 0;
            ++issued;
        }
        if (landed == issued) {
            continue;  // (the window holds only the current token's rows)
        }
        const uint32_t buf = landed % NBUF;
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + buf)) {
            if (!waiting) {
                waiting = true;
                w0 = wall();
            }
            continue;
        }
        if (waiting) {
            t_read_wait += wall() - w0;
            waiting = false;
        }
        cb_reserve_back(w_cb, S);
        const uint32_t w_tiles = get_write_ptr(w_cb);
        volatile tt_l1_ptr uint32_t* w_fp32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_scratch + buf * 64);
        for (uint32_t j = 0; j < K; ++j) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_tiles + j * tile_bytes) = bf16_rne(w_fp32[j]);
        }
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_tiles + K * tile_bytes) = 0x3F80;  // 1.0
        cb_push_back(w_cb, S);
        cb_push_back(rows_cb, tok_pages);
        if (ends_half(landed)) {  // (the slot's shared rows copied out: free for half m + 2)
            const uint32_t m = 2 * (landed / 32) + (landed % 32) / 16;
            for (uint32_t j = 0; j < GC; ++j) {
                const uint32_t writer_xy = get_arg_val<uint32_t>(RT_WRITERS + j);
                noc_inline_dw_write(get_noc_addr(writer_xy & 0xFF, writer_xy >> 8, writer_credits + e * 16), m + 1);
            }
        }
        ++landed;
    }
    noc_async_write_barrier();
    noc_async_read_barrier();
    ws_rvc::restore();
    stamps[3] = t_read_wait;
    stamps[4] = t_space_wait;
    stamps[7] = t_flag_wait;
}
