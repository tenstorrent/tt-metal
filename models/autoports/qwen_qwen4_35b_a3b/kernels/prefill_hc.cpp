// SPDX-License-Identifier: Apache-2.0
// Prefill hyper-connection elementwise programs (tt/prefill_hc.py). Hyper state h [Tp, 4*2048] fp32 TILE,
// stream-major columns (stream s = column tiles s*64 .. s*64+63).
//
// MODE 0 (norm, optionally fused with the previous block's combine): one unit = (row tile r, stream s), 64 tiles.
//   pass 1: h'_t = h_t (+ y_t * inj_s)          exact fp32 on SFPU (DEST)     -> h_out (fp32), L1 copy
//           sq_t = h'_t^2                        -> bf16 L1
//   ss = sum_t sq_t @ ONES (every column = row sum of squares), r = rsqrt(ss / 2048 + eps)
//   pass 2: xn_t = h'_t * r * nwf_t              (nwf = 1 + hc_norm weight, all 32 rows)  -> xn (bf16)
//   inj4 [Tp, 128] fp32: column tile s holds inj_s in every column.
// MODE 1 (prod): out[r, j] = 0.25 * sum_s g[r, s*64+j] * xn[r, s*64+j]   (g, xn bf16; out bf16 [Tp, 2048])
// MODE 2 (combine only): h_out = h + y * inj_s (exact fp32), no norm.
#include "common.hpp"
#if defined(TRISC)
#include "api/compute/eltwise_unary/sigmoid.h"
#endif

using namespace q4;

constexpr uint32_t MODE = NCT("mode");
constexpr uint32_t COMBINE = NCT("combine");
constexpr uint32_t CH = 8;   // tiles per chunk
constexpr uint32_t NT = 64;  // column tiles per stream
constexpr uint32_t NCH = NT / CH;

constexpr uint32_t cb_h = NCT("cb_h"), cb_y = NCT("cb_y"), cb_inj = NCT("cb_inj"), cb_nw = NCT("cb_nw"),
                   cb_one = NCT("cb_one"), cb_hp = NCT("cb_hp"), cb_ho = NCT("cb_ho"), cb_sq = NCT("cb_sq"),
                   cb_r = NCT("cb_r"), cb_xn = NCT("cb_xn");

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0), u1 = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_h = get_common_arg_val<uint32_t>(0), a_y = get_common_arg_val<uint32_t>(1),
                   a_inj = get_common_arg_val<uint32_t>(2), a_nw = get_common_arg_val<uint32_t>(3),
                   a_one = get_common_arg_val<uint32_t>(4);
    if constexpr (MODE == 1) {
        // a_h = g, a_y = xn ; unit = output tile o = r*64 + j
        for (uint32_t o = u0; o < u1; o++) {
            const uint32_t r = o / NT, j = o % NT;
            cb_reserve_back(cb_h, 4);
            read_pages(a_h, cb_h, 0, r * 4 * NT + j, 4, NT);
            cb_reserve_back(cb_y, 4);
            read_pages(a_y, cb_y, 0, r * 4 * NT + j, 4, NT);
            noc_async_read_barrier();
            cb_push_back(cb_h, 4);
            cb_push_back(cb_y, 4);
        }
        return;
    }
    if constexpr (MODE == 0) {
        cb_reserve_back(cb_one, 1);
        read_pages(a_one, cb_one, 0, 0, 1, 1);
        noc_async_read_barrier();
        cb_push_back(cb_one, 1);
    }
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u / 4, s = u % 4;
        if constexpr (COMBINE) {
            cb_reserve_back(cb_inj, 1);
            read_pages(a_inj, cb_inj, 0, r * 4 + s, 1, 1);
            noc_async_read_barrier();
            cb_push_back(cb_inj, 1);
        }
        for (uint32_t c = 0; c < NCH; c++) {
            cb_reserve_back(cb_h, CH);
            read_pages(a_h, cb_h, 0, r * 4 * NT + s * NT + c * CH, CH, 1);
            if constexpr (COMBINE) {
                cb_reserve_back(cb_y, CH);
                read_pages(a_y, cb_y, 0, r * NT + c * CH, CH, 1);
            }
            noc_async_read_barrier();
            cb_push_back(cb_h, CH);
            if constexpr (COMBINE) {
                cb_push_back(cb_y, CH);
            }
        }
        if constexpr (MODE == 0) {
            for (uint32_t c = 0; c < NCH; c++) {
                cb_reserve_back(cb_nw, CH);
                read_pages(a_nw, cb_nw, 0, s * NT + c * CH, CH, 1);
                noc_async_read_barrier();
                cb_push_back(cb_nw, CH);
            }
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_ho = get_common_arg_val<uint32_t>(0), a_xn = get_common_arg_val<uint32_t>(1);
    if constexpr (MODE == 1) {
        for (uint32_t o = u0; o < u1; o++) {
            cb_wait_front(cb_xn, 1);
            write_pages(a_xn, cb_xn, 0, o, 1, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_xn, 1);
        }
        return;
    }
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u / 4, s = u % 4;
        const uint32_t p0 = r * 4 * NT + s * NT;
        for (uint32_t c = 0; c < NCH; c++) {
            cb_wait_front(cb_ho, CH);
            write_pages(a_ho, cb_ho, 0, p0 + c * CH, CH, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_ho, CH);
        }
        if constexpr (MODE == 0) {
            for (uint32_t c = 0; c < NCH; c++) {
                cb_wait_front(cb_xn, CH);
                write_pages(a_xn, cb_xn, 0, p0 + c * CH, CH, 1);
                noc_async_write_barrier();
                cb_pop_front(cb_xn, CH);
            }
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0), mean_bits = get_common_arg_val<uint32_t>(1),
                   quarter_bits = get_common_arg_val<uint32_t>(2);
    if constexpr (MODE == 1) {
        compute_kernel_hw_startup(cb_h, cb_y, cb_xn);
        for (uint32_t o = u0; o < u1; o++) {
            cb_wait_front(cb_h, 4);
            cb_wait_front(cb_y, 4);
            cb_reserve_back(cb_xn, 1);
            tile_regs_acquire();
            for (uint32_t s = 0; s < 4; s++) {
                const uint32_t d = s == 0 ? 0 : 1;
                cfg_un(cb_h, cb_xn);
                copy_init(cb_h);
                copy_tile(cb_h, s, d);
                cfg_un(cb_y, cb_xn);
                copy_init(cb_y);
                copy_tile(cb_y, s, 2);
                mul_binary_tile_init();
                mul_binary_tile(d, 2, d);
                if (s) {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, quarter_bits);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_xn, 0);
            tile_regs_release();
            cb_push_back(cb_xn, 1);
            cb_pop_front(cb_h, 4);
            cb_pop_front(cb_y, 4);
        }
        return;
    }
    compute_kernel_hw_startup(cb_h, cb_h, cb_ho);
    if constexpr (MODE == 0) {
        cb_wait_front(cb_one, 1);
    }
    for (uint32_t u = u0; u < u1; u++) {
        if constexpr (COMBINE) {
            cb_wait_front(cb_inj, 1);
        }
        if constexpr (MODE == 0) {
            cb_reserve_back(cb_hp, NT);
            cb_reserve_back(cb_sq, NT);
        }
        // pass 1: combine (exact fp32), copies, squares
        for (uint32_t c = 0; c < NCH; c++) {
            cb_wait_front(cb_h, CH);
            if constexpr (COMBINE) {
                cb_wait_front(cb_y, CH);
            }
            cb_reserve_back(cb_ho, CH);
            for (uint32_t i = 0; i < CH; i++) {
                tile_regs_acquire();
                cfg_un(cb_h, cb_ho);
                copy_init(cb_h);
                copy_tile(cb_h, i, 0);
                if constexpr (COMBINE) {
                    cfg_un(cb_y, cb_ho);
                    copy_init(cb_y);
                    copy_tile(cb_y, i, 1);
                    cfg_un(cb_inj, cb_ho);
                    copy_init(cb_inj);
                    copy_tile(cb_inj, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
                if constexpr (MODE == 0) {
                    mul_binary_tile_init();
                    mul_binary_tile(0, 0, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_ho);
                pack_to(0, cb_ho, i);
                if constexpr (MODE == 0) {
                    pack_reconfig_data_format(cb_hp);
                    pack_to(0, cb_hp, c * CH + i);
                    pack_reconfig_data_format(cb_sq);
                    pack_to(1, cb_sq, c * CH + i);
                }
                tile_regs_release();
            }
            cb_push_back(cb_ho, CH);
            cb_pop_front(cb_h, CH);
            if constexpr (COMBINE) {
                cb_pop_front(cb_y, CH);
            }
        }
        if constexpr (COMBINE) {
            cb_pop_front(cb_inj, 1);
        }
        if constexpr (MODE == 0) {
            cb_push_back(cb_hp, NT);
            cb_push_back(cb_sq, NT);
            // r = rsqrt(mean(h'^2) + eps), every column
            cb_wait_front(cb_sq, NT);
            cb_reserve_back(cb_r, 1);
            cfg_mm(cb_sq, cb_one, cb_r);
            matmul_init(cb_sq, cb_one);
            tile_regs_acquire();
            for (uint32_t k = 0; k < NT; k++) {
                matmul_tiles(cb_sq, cb_one, k, 0, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, mean_bits);
            add_unary_tile(0, eps_bits);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_r);
            pack_to(0, cb_r, 0);
            tile_regs_release();
            cb_push_back(cb_r, 1);
            cb_pop_front(cb_sq, NT);
            // pass 2: xn = h' * r * nwf  -> bf16
            cb_wait_front(cb_hp, NT);
            cb_wait_front(cb_r, 1);
            for (uint32_t c = 0; c < NCH; c++) {
                cb_wait_front(cb_nw, CH);
                cb_reserve_back(cb_xn, CH);
                for (uint32_t i = 0; i < CH; i++) {
                    tile_regs_acquire();
                    cfg_un(cb_hp, cb_xn);
                    copy_init(cb_hp);
                    copy_tile(cb_hp, c * CH + i, 0);
                    cfg_un(cb_r, cb_xn);
                    copy_init(cb_r);
                    copy_tile(cb_r, 0, 1);
                    cfg_un(cb_nw, cb_xn);
                    copy_init(cb_nw);
                    copy_tile(cb_nw, i, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(0, 2, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_xn);
                    pack_to(0, cb_xn, i);
                    tile_regs_release();
                }
                cb_push_back(cb_xn, CH);
                cb_pop_front(cb_nw, CH);
            }
            cb_pop_front(cb_hp, NT);
            cb_pop_front(cb_r, 1);
        }
    }
#endif
}
