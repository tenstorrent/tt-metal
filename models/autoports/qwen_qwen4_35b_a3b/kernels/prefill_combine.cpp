// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine (tt/prefill_combine.py): out[t] = sh[t] + sum_k w[t,k] * g[k, t]  exact fp32 on SFPU.
//   g   [K*Tp, 2048] bf16 TILE: each token's K expert rows gathered back, k-major (row k*Tp + t)
//   w   [Tp, 32] fp32 TILE: column k = routing weight of slot k (pad rows 0)
//   sh  [Tp, 2048] fp32 TILE: shared expert output;  out [Tp, 2048] fp32 TILE
// Unit = (row tile rt, group of CG column tiles). The reader expands w's column k into a tile with w[r,k] in every
// column of row r (cb_w, K tiles per row tile).
#include "common.hpp"

using namespace q4;

constexpr uint32_t K = NCT("k");
constexpr uint32_t CG = NCT("cg");
constexpr uint32_t NT = 64;
constexpr uint32_t NG = NT / CG;
constexpr uint32_t cb_g = NCT("cb_g"), cb_w = NCT("cb_w"), cb_wr = NCT("cb_wr"), cb_sh = NCT("cb_sh"),
                   cb_o = NCT("cb_o");

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0), u1 = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_g = get_common_arg_val<uint32_t>(0), a_w = get_common_arg_val<uint32_t>(1),
                   a_sh = get_common_arg_val<uint32_t>(2), RT = get_common_arg_val<uint32_t>(3);
    uint32_t prev = 0xffffffff;
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t rt = u / NG, c0 = (u % NG) * CG;
        if (rt != prev) {
            read_pages(a_w, cb_wr, 0, rt, 1, 1);
            noc_async_read_barrier();
            cb_reserve_back(cb_w, K);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wr));
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_w));
            for (uint32_t k = 0; k < K; k++) {
                for (uint32_t f = 0; f < 4; f++) {
                    for (uint32_t rr = 0; rr < 16; rr++) {
                        // element (r, k), k < 16: face 0 (r < 16) or face 2, row r % 16, column k
                        const uint32_t v = src[(f >> 1) * 512 + rr * 16 + k];
                        volatile tt_l1_ptr uint32_t* d = dst + k * 1024 + f * 256 + rr * 16;
                        for (uint32_t j = 0; j < 16; j++) {
                            d[j] = v;
                        }
                    }
                }
            }
            cb_push_back(cb_w, K);
            prev = rt;
        }
        for (uint32_t ci = 0; ci < CG; ci++) {
            const uint32_t c = c0 + (ci + rt) % CG;  // spread the cores over the DRAM banks
            cb_reserve_back(cb_g, K);
            read_pages(a_g, cb_g, 0, rt * NT + c, K, RT * NT);
            cb_reserve_back(cb_sh, 1);
            read_pages(a_sh, cb_sh, 0, rt * NT + c, 1, 1);
            noc_async_read_barrier();
            cb_push_back(cb_g, K);
            cb_push_back(cb_sh, 1);
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_o = get_common_arg_val<uint32_t>(0);
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t rt = u / NG, c0 = (u % NG) * CG;
        for (uint32_t ci = 0; ci < CG; ci++) {
            const uint32_t c = c0 + (ci + rt) % CG;  // spread the cores over the DRAM banks
            cb_wait_front(cb_o, 1);
            write_pages(a_o, cb_o, 0, rt * NT + c, 1, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_o, 1);
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_sh, cb_sh, cb_o);
    uint32_t prev = 0xffffffff;
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t rt = u / NG;
        if (rt != prev) {
            if (prev != 0xffffffff) {
                cb_pop_front(cb_w, K);
            }
            cb_wait_front(cb_w, K);
            prev = rt;
        }
        for (uint32_t c = 0; c < CG; c++) {
            cb_wait_front(cb_g, K);
            cb_wait_front(cb_sh, 1);
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            // same order as the ttnn loop it replaces: ((w0 g0 + w1 g1) + ...) + w7 g7, then + sh
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t d = k == 0 ? 0 : 1;
                cfg_un(cb_g, cb_o);
                copy_init(cb_g);
                copy_tile(cb_g, k, d);
                cfg_un(cb_w, cb_o);
                copy_init(cb_w);
                copy_tile(cb_w, k, 2);
                mul_binary_tile_init();
                mul_binary_tile(d, 2, d);
                if (k) {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            cfg_un(cb_sh, cb_o);
            copy_init(cb_sh);
            copy_tile(cb_sh, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_o, 0);
            tile_regs_release();
            cb_push_back(cb_o, 1);
            cb_pop_front(cb_g, K);
            cb_pop_front(cb_sh, 1);
        }
    }
    if (prev != 0xffffffff) {
        cb_pop_front(cb_w, K);
    }
#endif
}
