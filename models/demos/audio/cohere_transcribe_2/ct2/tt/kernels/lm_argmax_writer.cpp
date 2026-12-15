// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused 110-Core Dual-NOC LM Head + Argmax Writer (BRISC, NOC1)
// Supports B=110 (Mt=4, 11 rows/root) through B=550 (Mt=18, 55 rows/root)!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t bf16_to_u16_key(uint32_t u) {
    return (u & 0x8000u) ? ((u == 0x8000u) ? 0x8000u : ((~u) & 0xFFFFu)) : (u ^ 0x8000u);
}

void kernel_main() {
    const uint32_t lm_addr   = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t cid       = get_arg_val<uint32_t>(2);
    const uint32_t col_start = get_arg_val<uint32_t>(3);
    const uint32_t n_cols    = get_arg_val<uint32_t>(4);
    const uint32_t root_xy5  = get_arg_val<uint32_t>(5);
    const uint32_t root_xy6  = get_arg_val<uint32_t>(6);
    const uint32_t root_xy7  = get_arg_val<uint32_t>(7);
    const uint32_t root_xy8  = get_arg_val<uint32_t>(8);
    const uint32_t root_xy9  = get_arg_val<uint32_t>(9);

    constexpr uint32_t B             = get_compile_time_arg_val(0); // 110..550
    constexpr uint32_t V             = get_compile_time_arg_val(1); // 16384
    constexpr uint32_t sem_reduce_id = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_B      = get_compile_time_arg_val(3); // 2048 or 1088
    constexpr uint32_t Mt            = get_compile_time_arg_val(4); // 4..18
    constexpr uint32_t ROWS_PER_ROOT = get_compile_time_arg_val(5); // 11..55
    constexpr uint32_t STRIDE_U32    = get_compile_time_arg_val(6); // 16..64
    constexpr auto lm_args  = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<lm_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_h      = 0;
    constexpr uint32_t cb_w1     = 2;
    constexpr uint32_t cb_logits = 4;
    constexpr uint32_t cb_rowmax = 5;
    constexpr uint32_t cb_part   = 6;
    constexpr uint32_t cb_gather = 7;

    constexpr uint32_t Kt = 32;
    constexpr uint32_t HKt = 16;
    constexpr uint32_t TILE_B = 2048;
    constexpr uint32_t STRIDE_B = STRIDE_U32 * 4u;
    constexpr uint32_t PAYLOAD_B = ROWS_PER_ROOT * 4u;

    const auto lm_acc  = TensorAccessor(lm_args, lm_addr);
    const auto out_acc = TensorAccessor(out_args, out_addr);
    const uint32_t sem_reduce_addr = get_semaphore(sem_reduce_id);

    // Stream k=16..31 of each column from DRAM on NOC1
    for (uint32_t c = 0; c < n_cols; ++c) {
        const uint32_t base_tid = (col_start + c) * Kt + HKt;
        cb_reserve_back(cb_w1, HKt);
        uint32_t w_dst = get_write_ptr(cb_w1);
        for (uint32_t k = 0; k < HKt; ++k) {
            noc_async_read_page(base_tid + k, lm_acc, w_dst);
            w_dst += W_TILE_B;
        }
        noc_async_read_barrier();
        cb_push_back(cb_w1, HKt);
    }

    // ---- Phase 2: Fast Argmax on second half of rows (5 roots cid 5..9 x ROWS_PER_ROOT each) ----
    cb_wait_front(cb_rowmax, 1);
    const uint32_t logits_base = get_read_ptr(cb_logits);
    const uint32_t rowmax_base = get_read_ptr(cb_h);
    invalidate_l1_cache();

    const uint32_t part_addr = get_write_ptr(cb_part);
    volatile tt_l1_ptr uint32_t* part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(part_addr);
    for (uint32_t grp = 0; grp < 5u; ++grp) {
        volatile tt_l1_ptr uint32_t* dst_p = part + (5u + grp) * STRIDE_U32;
        const uint32_t r_base = (5u + grp) * ROWS_PER_ROOT;
        for (uint32_t i = 0; i < ROWS_PER_ROOT; ++i) {
            const uint32_t r = r_base + i;
            const uint32_t m = r >> 5;
            const uint32_t lr = r & 31u;
            const uint32_t face_off = (lr < 16u) ? (lr * 32u) : (1024u + (lr - 16u) * 32u);

            uint32_t best_tm = 0u, best_t = 0u, best_u = 0u;
            uint32_t r_ptr = rowmax_base + m * TILE_B + face_off;
            for (uint32_t t = 0; t < n_cols; ++t) {
                uint32_t u = *reinterpret_cast<const uint16_t*>(r_ptr);
                r_ptr += Mt * TILE_B;
                uint32_t k = bf16_to_u16_key(u);
                if (k > best_tm) { best_tm = k; best_t = t; best_u = u; }
            }

            const uint32_t tile_ptr = logits_base + (best_t * Mt + m) * TILE_B;
            const uint32_t col_base = (col_start + best_t) * 32u;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(tile_ptr + face_off);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(tile_ptr + 512u + face_off);

            uint32_t best_idx = col_base;
            bool found = false;
            if ((best_u & 0x7FFFu) != 0u) {
                for (uint32_t c = 0; c < 8u; ++c) {
                    uint32_t v = p0[c];
                    if ((v & 0xFFFFu) == best_u) { best_idx = col_base + (c << 1); found = true; break; }
                    if ((v >> 16) == best_u)     { best_idx = col_base + (c << 1) + 1u; found = true; break; }
                }
                if (!found) {
                    for (uint32_t c = 0; c < 8u; ++c) {
                        uint32_t v = p1[c];
                        if ((v & 0xFFFFu) == best_u) { best_idx = col_base + 16u + (c << 1); found = true; break; }
                        if ((v >> 16) == best_u)     { best_idx = col_base + 16u + (c << 1) + 1u; found = true; break; }
                    }
                }
            }
            if (!found) {
                const uint16_t* q0 = reinterpret_cast<const uint16_t*>(p0);
                const uint16_t* q1 = reinterpret_cast<const uint16_t*>(p1);
                uint32_t best_k = 0u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    uint32_t k = bf16_to_u16_key(q0[c]);
                    if (k > best_k) { best_k = k; best_idx = col_base + c; }
                }
                for (uint32_t c = 0; c < 16u; ++c) {
                    uint32_t k = bf16_to_u16_key(q1[c]);
                    if (k > best_k) { best_k = k; best_idx = col_base + 16u + c; }
                }
            }
            dst_p[i] = (best_tm << 16) | (0xFFFFu - best_idx);
        }
    }

    const uint32_t roots[5] = {root_xy5, root_xy6, root_xy7, root_xy8, root_xy9};
    // Roots (cid 0..9) have n_cols=4, so logits_base + 4*Mt*TILE_B (Mt*TILE_B bytes) is 100% unused on all roots!
    const uint32_t gather_addr = logits_base + 4u * Mt * TILE_B;
    const uint32_t dst_off = gather_addr + cid * STRIDE_B;
    for (uint32_t grp = 0; grp < 5u; ++grp) {
        noc_async_write(part_addr + (5u + grp) * STRIDE_B, get_noc_addr(roots[grp] & 0xFFFFu, roots[grp] >> 16, dst_off), PAYLOAD_B);
    }
    noc_async_write_barrier();
    for (uint32_t grp = 0; grp < 5u; ++grp) {
        noc_semaphore_inc(get_noc_addr(roots[grp] & 0xFFFFu, roots[grp] >> 16, sem_reduce_addr), 1u);
    }
    noc_async_atomic_barrier();

    if (cid >= 5u && cid < 10u) {
        volatile tt_l1_ptr uint32_t* sem_red_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_reduce_addr);
        noc_semaphore_wait(sem_red_ptr, 110u);
        noc_semaphore_set(sem_red_ptr, 0u);
        invalidate_l1_cache();

        const uint32_t* gather = reinterpret_cast<const uint32_t*>(gather_addr);
        const uint32_t stage_base = logits_base;
        const uint32_t row_start = cid * ROWS_PER_ROOT;
        for (uint32_t i = 0; i < ROWS_PER_ROOT; ++i) {
            uint32_t best_p = 0u;
            const uint32_t* gp = gather + i;
            for (uint32_t g = 0; g < 110u; ++g) {
                uint32_t p = *gp;
                gp += STRIDE_U32;
                if (p > best_p) best_p = p;
            }
            const uint32_t pg_addr = stage_base + i * 64u;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pg_addr) = 0xFFFFu - (best_p & 0xFFFFu);
            noc_async_write_page(row_start + i, out_acc, pg_addr);
        }
        noc_async_write_barrier();
    }
}
