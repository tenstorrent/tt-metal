// SPDX-License-Identifier: Apache-2.0
// Prefill GDN causal depthwise conv (4 taps over time) + SiLU, one program (tt/prefill_conv.py).
//
// x [Tp, W] fp32 TILE (columns [0, C) are the conv channels), prev [32, C] fp32 TILE (rows 29..31 = the slot's
// previous 3 input rows, oldest first; zeros when fresh), taps [4*32, C] fp32 TILE (tile row k = tap k in all
// 32 rows), cst: 6 bf16 tiles S_1..S_3, P_1..P_3 (S_d @ X shifts rows down by d inside a tile, P_d @ X_prev brings
// the previous tile's last d rows to the top).
//   out[t] = silu(sum_k w_k * x[t - 3 + k])  ->  q | k | v bf16 TILE outputs (column tile c < NQ -> q, < 2 NQ -> k,
//   else v).
// Unit = (column tile c, rows r0 .. r1-1); each row reads X_r and X_{r-1} (the state tile for r = 0).
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_xp = NCT("cb_xp"), cb_tap = NCT("cb_tap"), cb_cst = NCT("cb_cst"),
                   cb_o = NCT("cb_o");
constexpr uint32_t WT = NCT("wt");  // tiles per row of x
constexpr uint32_t NQ = NCT("nq");  // column tiles of q (== of k)
constexpr uint32_t NV = NCT("nv");  // column tiles of v

void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_prev = get_common_arg_val<uint32_t>(1),
                   a_tap = get_common_arg_val<uint32_t>(2), a_cst = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t CT = 2 * NQ + NV;
    cb_reserve_back(cb_cst, 6);
    read_pages(a_cst, cb_cst, 0, 0, 6, 1);
    noc_async_read_barrier();
    cb_push_back(cb_cst, 6);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
        cb_reserve_back(cb_tap, 4);
        read_pages(a_tap, cb_tap, 0, c, 4, CT);
        noc_async_read_barrier();
        cb_push_back(cb_tap, 4);
        for (uint32_t r = r0; r < r1; r++) {
            cb_reserve_back(cb_xp, 1);
            if (r == 0) {
                read_pages(a_prev, cb_xp, 0, c, 1, 1);
            } else {
                read_pages(a_x, cb_xp, 0, (r - 1) * WT + c, 1, 1);
            }
            cb_reserve_back(cb_x, 1);
            read_pages(a_x, cb_x, 0, r * WT + c, 1, 1);
            noc_async_read_barrier();
            cb_push_back(cb_xp, 1);
            cb_push_back(cb_x, 1);
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_q = get_common_arg_val<uint32_t>(0), a_k = get_common_arg_val<uint32_t>(1),
                   a_v = get_common_arg_val<uint32_t>(2);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
        uint32_t base, cc, w;
        if (c < NQ) {
            base = a_q, cc = c, w = NQ;
        } else if (c < 2 * NQ) {
            base = a_k, cc = c - NQ, w = NQ;
        } else {
            base = a_v, cc = c - 2 * NQ, w = NV;
        }
        for (uint32_t r = r0; r < r1; r++) {
            cb_wait_front(cb_o, 1);
            write_pages(base, cb_o, 0, r * w + cc, 1, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_o, 1);
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_cst, cb_x, cb_o);
    cb_wait_front(cb_cst, 6);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t r0 = get_arg_val<uint32_t>(2 + 3 * u), r1 = get_arg_val<uint32_t>(3 + 3 * u);
        cb_wait_front(cb_tap, 4);
        for (uint32_t r = r0; r < r1; r++) {
            cb_wait_front(cb_xp, 1);
            cb_wait_front(cb_x, 1);
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            // A_d (d = 1..3) into DST 1..3: S_d @ X_r + P_d @ X_{r-1}
            cfg_mm(cb_cst, cb_x, cb_o);
            matmul_init(cb_cst, cb_x);
            for (uint32_t d = 1; d <= 3; d++) {
                matmul_tiles(cb_cst, cb_x, d - 1, 0, d);
            }
            cfg_mm(cb_cst, cb_xp, cb_o);
            matmul_init(cb_cst, cb_xp);
            for (uint32_t d = 1; d <= 3; d++) {
                matmul_tiles(cb_cst, cb_xp, 3 + d - 1, 0, d);
            }
            // DST0 = X_r, DST4..7 = taps 0..3 (exact fp32)
            cfg_un(cb_x, cb_o);
            copy_init(cb_x);
            copy_tile(cb_x, 0, 0);
            cfg_un(cb_tap, cb_o);
            copy_init(cb_tap);
            for (uint32_t k = 0; k < 4; k++) {
                copy_tile(cb_tap, k, 4 + k);
            }
            mul_binary_tile_init();
            mul_binary_tile(0, 7, 0);  // w3 * x[t]
            for (uint32_t d = 1; d <= 3; d++) {
                mul_binary_tile(d, 7 - d, d);  // w_{3-d} * x[t-d]
            }
            add_binary_tile_init();
            for (uint32_t d = 1; d <= 3; d++) {
                add_binary_tile(0, d, 0);
            }
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_o, 0);
            tile_regs_release();
            cb_push_back(cb_o, 1);
            cb_pop_front(cb_xp, 1);
            cb_pop_front(cb_x, 1);
        }
        cb_pop_front(cb_tap, 4);
    }
#endif
}
