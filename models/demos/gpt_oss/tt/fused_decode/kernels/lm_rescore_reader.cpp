// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Two-stage DFlash LM head, stage 2 with column-tile de-duplication (NCRISC) (dflash/lm_rescore.py).
// Cores: a K x rows rectangle, entry e = r K + j (row r, candidate j) on (x0 + j, y0 + r).
// A. The row cores (j = 0): merge row r's stage-1 lists (one 8 K byte page per (stage-1 core, row)) into the row's K
//    best columns (ties: lower index), write them to entries r K .. r K + K - 1 of the hub's (entry 0's core) table
//    (cb_tab, 4 B per entry) and increment the hub's program semaphore 0.
// B. The hub waits for all rows, then multicasts the table and sets program semaphore 1 on every core.
//    The hub also reads x (all rows, [rows, 32] row-tile layout) once and multicasts it before the table (every core
//    reading it from the boundary helpers made them a hot spot).
// C. Every core: its entry's column tile n_e = c_e / 32; if an earlier entry has the same tile, nothing to do
//    (mailbox 0 to the writer / compute); else read tile n_e of the BF8 stream (kt tiles; round-robin layout of
//    dflash/lm_head.py: tile n on bank n % RS_RR, slot n / RS_RR) and run the [rows, 32] x tile matmul (the writer
//    fills in every entry of n_e).
//
// RS_SELECT (the sampled batch-1 / two-user verify, dflash/verify.py: stage 1 streams the BF8 head itself, so its keys
//    are the logits): only A, on one core per row, which writes the row's K best [key, column] straight into the merge's
//    lists (entry k of row r at byte 8 (rows k + r) of lists2); no table, no rescore.
//
// RS_THR (with RS_SELECT; B1_PEN, the sampled batch-1 verify): the row's K-th key (every column outside the row's K
//    best scores at most that: a list's K-th bounds its core's unlisted columns) in the high half of the K column words
//    (the columns are < 65536; kernels/argmax_merge.cpp B1_PEN: the bound of every column that is not a candidate).
// RS_MASK (with RS_SELECT and RS_THR; B1_PREMASK, with B1_MASK): the merge's token mask applies before the K are
//    chosen. The row core reads word 5 of the merge's SAMPLE parameters (the merge core's L1, runtime args 3 .. 5:
//    address, noc x, y); when it is set (a masked round, kernels/argmax_merge.cpp B1_MASK), also its row's mask page
//    (runtime arg 6: the merge's mask tensor; MASK_PAGE bytes a row, bit t % 32 of word t / 32 allows local column
//    t) and ranks every allowed entry above every forbidden one (a forbidden key lowered by 65536 for the ranking;
//    written back unlowered): a full scan, as lowered keys leave the lists unsorted. The K hold the row's K best
//    allowed columns (forbidden ones only after them, which the merge drops). The threshold then bounds the allowed
//    columns outside the K: max(the K-th when it is allowed, every list's K-th key); entry 1's high half carries the
//    best key when that column is forbidden (else -32768): the merge counts a winner below it as lowered.
//
// runtime args: [lists1_addr, x_addr, w_addr, r, j, rect noc x0, y0, x1, y1, hub noc x, y]; RS_SELECT: [lists1_addr,
// lists2_addr, r] (RS_MASK: + [params addr, params noc x, y, mask addr])

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// A: merge row r's n1 stage-1 lists (K [key, column] entries each, sorted by key desc, ties to the lower column;
// pads INT32_MIN / 0xFFFFFFFF last) into its K best (same order) in bk / bi. A list's scan stops at its first entry
// that does not beat the running K-th: the rest of that list ranks below it.
template <uint32_t K>
inline void merge_lists(volatile tt_l1_ptr int32_t* q, uint32_t n1, int32_t* bk, uint32_t* bi) {
    for (uint32_t k = 0; k < K; ++k) {
        bk[k] = INT32_MIN;
        bi[k] = 0xFFFFFFFFu;
    }
    for (uint32_t i = 0; i < n1; ++i) {
        for (uint32_t t = i * K; t < (i + 1) * K; ++t) {
            const int32_t key = q[2 * t];
            const uint32_t idx = static_cast<uint32_t>(q[2 * t + 1]);
            if (!(key > bk[K - 1] || (key == bk[K - 1] && idx < bi[K - 1]))) {
                break;
            }
            uint32_t p = K - 1;
            while (p > 0 && (key > bk[p - 1] || (key == bk[p - 1] && idx < bi[p - 1]))) {
                bk[p] = bk[p - 1];
                bi[p] = bi[p - 1];
                --p;
            }
            bk[p] = key;
            bi[p] = idx;
        }
    }
}

#ifdef RS_SELECT
void kernel_main() {
    const uint32_t lists_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t r = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t n1 = get_compile_time_arg_val(4);
    constexpr uint32_t K = get_compile_time_arg_val(5);
    constexpr uint32_t rows = get_compile_time_arg_val(6);
    constexpr auto l_args = TensorAccessorArgs<10>();
    constexpr auto o_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
#ifdef RS_MASK
#ifndef RS_THR
#error "RS_MASK: with RS_THR (the merge's thresholds)"
#endif
    constexpr auto mk_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
#endif
    const auto s_l = TensorAccessor(l_args, lists_addr, K * 8);
    const auto s_o = TensorAccessor(o_args, out_addr, K * rows * 8);
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    for (uint32_t i = 0; i < n1; ++i) {
        noc_async_read(s_l.get_noc_addr(i * rows + r), scr + i * K * 8, K * 8);
    }
#ifdef RS_MASK
    // (cb_scr: the lists, then 64-byte aligned the mask page; its first 32 bytes take the parameter words first)
    const uint32_t mk_l1 = (scr + n1 * K * 8 + 63) & ~63u;
    volatile tt_l1_ptr uint32_t* mkw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mk_l1);
    noc_async_read(
        get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(3)), mk_l1, 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const bool mon = mkw[5] != 0;
    if (mon) {
        const auto s_mk = TensorAccessor(mk_args, get_arg_val<uint32_t>(6), MASK_PAGE);
        noc_async_read(s_mk.get_noc_addr(r), mk_l1, MASK_PAGE);
    }
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* q = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr);
    int32_t bk[K];
    uint32_t bi[K];
#ifdef RS_MASK
    int32_t mlast = -32768, mbest = INT32_MIN;  // (mask on: every list's K-th key; the best entry)
    uint32_t mbi = 0;
    auto allowed = [&](uint32_t idx) { return (idx >> 5) < MASK_PAGE / 4 && ((mkw[idx >> 5] >> (idx & 31)) & 1u); };
    if (mon) {
        for (uint32_t k = 0; k < K; ++k) {
            bk[k] = INT32_MIN;
            bi[k] = 0xFFFFFFFFu;
        }
        for (uint32_t t = 0; t < n1 * K; ++t) {
            int32_t key = q[2 * t];
            const uint32_t idx = static_cast<uint32_t>(q[2 * t + 1]);
            if (key == INT32_MIN) {
                continue;  // (a pad)
            }
            if (t % K == K - 1 && key > mlast) {
                mlast = key;
            }
            if (key > mbest || (key == mbest && idx < mbi)) {
                mbest = key;
                mbi = idx;
            }
            if (!allowed(idx)) {
                key -= 65536;  // (forbidden: below every allowed key)
            }
            if (key > bk[K - 1] || (key == bk[K - 1] && idx < bi[K - 1])) {
                uint32_t p = K - 1;
                while (p > 0 && (key > bk[p - 1] || (key == bk[p - 1] && idx < bi[p - 1]))) {
                    bk[p] = bk[p - 1];
                    bi[p] = bi[p - 1];
                    --p;
                }
                bk[p] = key;
                bi[p] = idx;
            }
        }
    } else {
        merge_lists<K>(q, n1, bk, bi);
    }
#else
    merge_lists<K>(q, n1, bk, bi);
#endif
#ifdef RS_THR
    int32_t th_ = bk[K - 1];
#ifdef RS_MASK
    uint32_t o1 = 0;  // (mask on: entry 1's high half)
    if (mon) {
        // the bound of the allowed columns outside the K (bk[K - 1] >= -32768: the K-th is allowed)
        th_ = bk[K - 1] >= -32768 && bk[K - 1] > mlast ? bk[K - 1] : mlast;
        o1 = (static_cast<uint32_t>(mbest != INT32_MIN && !allowed(mbi) ? mbest : -32768) & 0xFFFFu) << 16;
        for (uint32_t k = 0; k < K; ++k) {
            if (bk[k] != INT32_MIN && bk[k] < -32768) {
                bk[k] += 65536;  // (a forbidden entry's own key)
            }
        }
    }
#endif
    const uint32_t thr = (static_cast<uint32_t>(th_ < -32768 ? -32768 : th_) & 0xFFFFu) << 16;
#else
    constexpr uint32_t thr = 0;
#endif
    const uint64_t l0 = s_o.get_noc_addr(0);
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t c = bi[k] | thr;
#ifdef RS_MASK
        if (mon && k == 1) {
            c = (bi[1] & 0xFFFFu) | o1;
        }
#endif
        noc_inline_dw_write(l0 + 8 * (rows * k + r), static_cast<uint32_t>(bk[k]));
        noc_inline_dw_write(l0 + 8 * (rows * k + r) + 4, c);
    }
    noc_async_write_barrier();
}
#else
void kernel_main() {
    const uint32_t lists_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t r = get_arg_val<uint32_t>(3);
    const uint32_t j = get_arg_val<uint32_t>(4);
    const uint32_t mx0 = get_arg_val<uint32_t>(5), my0 = get_arg_val<uint32_t>(6);
    const uint32_t mx1 = get_arg_val<uint32_t>(7), my1 = get_arg_val<uint32_t>(8);
    const uint32_t hx = get_arg_val<uint32_t>(9), hy = get_arg_val<uint32_t>(10);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tab = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t n1 = get_compile_time_arg_val(4);
    constexpr uint32_t K = get_compile_time_arg_val(5);
    constexpr uint32_t rows = get_compile_time_arg_val(6);
    constexpr uint32_t kx = get_compile_time_arg_val(7);
    constexpr uint32_t col_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t nbias = get_compile_time_arg_val(9);
    constexpr auto l_args = TensorAccessorArgs<10>();
    constexpr auto x_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr uint32_t row_tile = 64 * rows;  // one [rows, 32] BF16 tile
    constexpr uint32_t n_ent = rows * K;
    const auto s_l = TensorAccessor(l_args, lists_addr, K * 8);
    const auto s_x = TensorAccessor(x_args, x_addr, 2048);
    const uint32_t e = r * K + j;
    const uint32_t tab = get_write_ptr(cb_tab);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

    // x (all rows, [rows, 32] row-tile layout, 2 KB pages) + the bias tile: read once by the hub, multicast below
    cb_reserve_back(cb_x, kx + 1);
    const uint32_t xl = get_write_ptr(cb_x);
    constexpr uint32_t x_bytes = kx * row_tile;
    if (e == 0) {
        for (uint32_t p = 0; p * 2048 < x_bytes; ++p) {
            const uint32_t nb = x_bytes - p * 2048 < 2048 ? x_bytes - p * 2048 : 2048;
            noc_async_read(s_x.get_noc_addr(p), xl + p * 2048, nb);
        }
    }
    constexpr uint32_t l_rows = rows;
    constexpr uint32_t l_row0 = 0;
    volatile tt_l1_ptr uint16_t* ones = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(xl + kx * row_tile);
    for (uint32_t i = 0; i < 32 * rows; ++i) {
        ones[i] = (i < 16 * rows && i % 16 < nbias) ? 0x3F80 : 0;  // the bias rows (as the stream writers)
    }

    if (j == 0) {  // A
        cb_reserve_back(cb_scr, 1);
        const uint32_t scr = get_write_ptr(cb_scr);
        for (uint32_t i = 0; i < n1; ++i) {
            noc_async_read(s_l.get_noc_addr(i * l_rows + l_row0 + r), scr + i * K * 8, K * 8);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        int32_t bk[K];
        uint32_t bi[K];
        merge_lists<K>(reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr), n1, bk, bi);
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
        for (uint32_t k = 0; k < K; ++k) {
            o[k] = bi[k];
        }
        noc_async_write(scr, get_noc_addr(hx, hy, tab + 4 * r * K), 4 * K);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    }
    if (e == 0) {  // B: the hub (x and the table to every core)
        noc_async_read_barrier();
        noc_async_write_multicast(xl, get_noc_multicast_addr(mx0, my0, mx1, my1, xl), x_bytes, n_ent - 1);
        noc_semaphore_wait(sem0, rows);
        noc_async_write_multicast_loopback_src(tab, get_noc_multicast_addr(mx0, my0, mx1, my1, tab), 4 * n_ent, n_ent);
        noc_async_write_barrier();
        sem1[0] = 1;
        noc_semaphore_set_multicast_loopback_src(
            get_semaphore(1), get_noc_multicast_addr(mx0, my0, mx1, my1, get_semaphore(1)), n_ent);
        noc_async_write_barrier();
    }
    noc_semaphore_wait(sem1, 1);  // C
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* t_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    const uint32_t n = t_[e] / 32;
    bool owner = true;
    for (uint32_t i = 0; i < e; ++i) {
        owner &= (t_[i] / 32) != n;
    }
    if (owner) {
        // (x arrived with the table) the column tile (one read: reading only the needed 16-column half's faces, 3
        // small reads per K tile, measured slower)
        cb_reserve_back(cb_w, kx + 1);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(n % RS_RR, w_addr + (n / RS_RR) * col_bytes),
            get_write_ptr(cb_w),
            col_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_x, kx + 1);
        cb_push_back(cb_w, kx + 1);
    }
}
#endif
