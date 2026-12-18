// SPDX-License-Identifier: Apache-2.0
// Prefill GDN prologue, one program (tt/prefill_gdnpro.py): from the projection y [Tp, 32 WT] fp32 TILE
//   conv units (c < CT): q | k | v = bf16(silu(conv(y[:, c]))), the causal 4-tap conv of prefill_convx.cpp (exact
//     fp32 SFPU products and sums in the ttnn order, shifted rows built by local L1 copies), then silu, packed bf16.
//   gate units (c == CT): from the b|a tile (column tile BA of y: b = columns 0..15, a = 16..31)
//     beta = sigmoid(b) * m,  g = (softplus(a + dt_bias, 1, 20) * neg_A) * m      fp32 [Tp, 16] TILE (cols 16..31 = 0)
//     m = the row mask (rowmask [Tp, 1] fp32 TILE, column 0) broadcast over columns 0..15, 0 elsewhere.
// The reader builds the a tile (faces 1, 3 -> 0, 2), the broadcast mask and the dt_bias / neg_A rows broadcast over
// 32 rows (row 0 of their [32, 16] fp32 tiles) with RISC copies in L1.
// prev [32, 32 CT] fp32 TILE: rows 29..31 = the slot's previous 3 input rows (zeros when fresh).
// Unit = (column tile c, rows r0 .. r1-1), per-core runtime args [n, (c, r0, r1) ...].
// INP_FLOAT32: the fp32 softplus (degree-8 fit on exp(-a)) that ttnn.softplus compiles for fp32 input. Without
// it softplus_tile takes its bf16 path (1.1e-4 relative error: g differed from the ttnn chain by 1.3e-4); of the
// SFPU ops here only softplus reads it.
#ifndef INP_FLOAT32
#define INP_FLOAT32 1
#endif
#include "common.hpp"
#if defined(TRISC)
#include "api/compute/eltwise_unary/typecast.h"
#endif

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_xp = NCT("cb_xp"), cb_tap = NCT("cb_tap"), cb_sh = NCT("cb_sh"),
                   cb_o = NCT("cb_o"), cb_b = NCT("cb_b"), cb_a = NCT("cb_a"), cb_m = NCT("cb_m"), cb_dt = NCT("cb_dt"),
                   cb_na = NCT("cb_na"), cb_og = NCT("cb_og");
constexpr uint32_t WT = NCT("wt");  // tiles per row of y
constexpr uint32_t CT = NCT("ct");  // conv channel column tiles (2 NQ + NV)
constexpr uint32_t NQ = NCT("nq");
constexpr uint32_t NV = NCT("nv");
constexpr uint32_t BA = NCT("ba");  // column tile of b | a in y

#if defined(COMPILE_FOR_NCRISC)
// fp32 tile element (row i, col j) word offset
FORCE_INLINE uint32_t eoff(uint32_t i, uint32_t j) {
    return ((i >> 4) * 2 + (j >> 4)) * 256 + (i & 15) * 16 + (j & 15);
}
FORCE_INLINE void bcast_row0(volatile tt_l1_ptr uint32_t* t) {  // all rows = row 0 (cols 0..15), cols 16..31 = 0
    for (uint32_t i = 0; i < 32; i++) {
        for (uint32_t j = 0; j < 16; j++) {
            t[eoff(i, j)] = t[j];
        }
        for (uint32_t j = 16; j < 32; j++) {
            t[eoff(i, j)] = 0;
        }
    }
}
#endif

void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_prev = get_common_arg_val<uint32_t>(1),
                   a_tap = get_common_arg_val<uint32_t>(2), a_m = get_common_arg_val<uint32_t>(3),
                   a_dt = get_common_arg_val<uint32_t>(4), a_na = get_common_arg_val<uint32_t>(5);
    const uint32_t xp = get_write_ptr(cb_xp);  // reader-only scratch: X_{r-1}
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
        if (c == CT) {  // gate unit
            cb_reserve_back(cb_dt, 1);
            cb_reserve_back(cb_na, 1);
            read_pages(a_dt, cb_dt, 0, 0, 1, 1);
            read_pages(a_na, cb_na, 0, 0, 1, 1);
            noc_async_read_barrier();
            bcast_row0(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_dt)));
            bcast_row0(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_na)));
            cb_push_back(cb_dt, 1);
            cb_push_back(cb_na, 1);
            for (uint32_t r = r0; r < r1; r++) {
                cb_reserve_back(cb_b, 1);
                cb_reserve_back(cb_a, 1);
                cb_reserve_back(cb_m, 1);
                read_pages(a_x, cb_b, 0, r * WT + BA, 1, 1);
                read_pages(a_m, cb_m, 0, r, 1, 1);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_b));
                volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_a));
                volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_m));
                for (uint32_t i = 0; i < 32; i++) {
                    const uint32_t mv = m[eoff(i, 0)];
                    for (uint32_t j = 0; j < 16; j++) {
                        a[eoff(i, j)] = b[eoff(i, 16 + j)];
                        a[eoff(i, 16 + j)] = 0;
                        b[eoff(i, 16 + j)] = 0;
                    }
                    for (uint32_t j = 0; j < 32; j++) {
                        m[eoff(i, j)] = j < 16 ? mv : 0;
                    }
                }
                cb_push_back(cb_b, 1);
                cb_push_back(cb_a, 1);
                cb_push_back(cb_m, 1);
            }
            continue;
        }
        cb_reserve_back(cb_tap, 4);
        read_pages(a_tap, cb_tap, 0, c, 4, CT);
        noc_async_read_barrier();
        cb_push_back(cb_tap, 4);
        for (uint32_t r = r0; r < r1; r++) {
            if (r == 0) {
                read_pages(a_prev, cb_xp, 0, c, 1, 1);
            } else {
                read_pages(a_x, cb_xp, 0, (r - 1) * WT + c, 1, 1);
            }
            cb_reserve_back(cb_x, 1);
            read_pages(a_x, cb_x, 0, r * WT + c, 1, 1);
            noc_async_read_barrier();
            const uint32_t x = get_write_ptr(cb_x);
            cb_reserve_back(cb_sh, 3);
            const uint32_t sh = get_write_ptr(cb_sh);
            for (uint32_t j = 0; j < 3; j++) {  // slot j = shift 3 - j (tap j)
                const uint32_t d = 3 - j;
                const uint32_t o = sh + j * 4096;
                for (uint32_t h = 0; h < 2; h++) {  // column half: faces h (rows 0..15), 2 + h (rows 16..31)
                    const uint32_t ft = h * 1024, fb = (2 + h) * 1024;
                    noc_async_read(get_noc_addr(x + ft), o + ft + d * 64, (16 - d) * 64);
                    noc_async_read(get_noc_addr(x + fb), o + fb + d * 64, (16 - d) * 64);
                    noc_async_read(get_noc_addr(x + ft + (16 - d) * 64), o + fb, d * 64);
                    noc_async_read(get_noc_addr(xp + fb + (16 - d) * 64), o + ft, d * 64);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 1);
            cb_push_back(cb_sh, 3);
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_q = get_common_arg_val<uint32_t>(0), a_k = get_common_arg_val<uint32_t>(1),
                   a_v = get_common_arg_val<uint32_t>(2), a_beta = get_common_arg_val<uint32_t>(3),
                   a_g = get_common_arg_val<uint32_t>(4);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
        if (c == CT) {
            for (uint32_t r = r0; r < r1; r++) {
                cb_wait_front(cb_og, 2);
                write_pages(a_beta, cb_og, 0, r, 1, 1);
                write_pages(a_g, cb_og, 1, r, 1, 1);
                noc_async_write_barrier();
                cb_pop_front(cb_og, 2);
            }
            continue;
        }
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
    const uint32_t one = get_common_arg_val<uint32_t>(0), thr = get_common_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_x, cb_o);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
        if (c == CT) {
            cb_wait_front(cb_dt, 1);
            cb_wait_front(cb_na, 1);
            for (uint32_t r = r0; r < r1; r++) {
                cb_wait_front(cb_b, 1);
                cb_wait_front(cb_a, 1);
                cb_wait_front(cb_m, 1);
                cb_reserve_back(cb_og, 2);
                tile_regs_acquire();
                // DST0 = b, DST1 = a, DST2 = m, DST3 = dt_bias, DST4 = neg_A
                cfg_un(cb_b, cb_og);
                copy_init(cb_b);
                copy_tile(cb_b, 0, 0);
                copy_init(cb_a);
                copy_tile(cb_a, 0, 1);
                copy_init(cb_m);
                copy_tile(cb_m, 0, 2);
                copy_init(cb_dt);
                copy_tile(cb_dt, 0, 3);
                copy_init(cb_na);
                copy_tile(cb_na, 0, 4);
                sigmoid_tile_init<false>();
                sigmoid_tile<VectorMode::RC, false>(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);  // beta = sigmoid(b) * m
                add_binary_tile_init();
                add_binary_tile(1, 3, 1);  // a + dt_bias
                softplus_tile_init();
                softplus_tile(1, one, one, thr);
                mul_binary_tile_init();
                mul_binary_tile(1, 4, 1);  // * neg_A
                mul_binary_tile(1, 2, 1);  // * m
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, cb_og, 0);
                pack_to(1, cb_og, 1);
                tile_regs_release();
                cb_push_back(cb_og, 2);
                cb_pop_front(cb_b, 1);
                cb_pop_front(cb_a, 1);
                cb_pop_front(cb_m, 1);
            }
            cb_pop_front(cb_dt, 1);
            cb_pop_front(cb_na, 1);
            continue;
        }
        cb_wait_front(cb_tap, 4);
        for (uint32_t r = r0; r < r1; r++) {
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_sh, 3);
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            // term k = x_shift(k) * w_k in DST (k ? 1 : 0), tap in DST 2; out = silu(((t0 + t1) + t2) + t3)
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t d = k == 0 ? 0 : 1;
                if (k < 3) {
                    cfg_un(cb_sh, cb_o);
                    copy_init(cb_sh);
                    copy_tile(cb_sh, k, d);
                } else {
                    cfg_un(cb_x, cb_o);
                    copy_init(cb_x);
                    copy_tile(cb_x, 0, d);
                }
                cfg_un(cb_tap, cb_o);
                copy_init(cb_tap);
                copy_tile(cb_tap, k, 2);
                mul_binary_tile_init();
                mul_binary_tile(d, 2, d);
                if (k) {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            silu_tile_init();
            silu_tile(0);
            // round to bf16 as ttnn.typecast does (SFPU round-to-nearest-even, kept in fp32 DEST): the packer's own
            // fp32 -> bf16 conversion rounds differently, and q/k/v then differed from the chain by 1 bf16 ulp
            typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
            typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_o, 0);
            tile_regs_release();
            cb_push_back(cb_o, 1);
            cb_pop_front(cb_sh, 3);
            cb_pop_front(cb_x, 1);
        }
        cb_pop_front(cb_tap, 4);
    }
#endif
}
