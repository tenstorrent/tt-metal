// SPDX-License-Identifier: Apache-2.0
// Prefill causal depthwise conv over time, 4 taps at dilation DIL (GDN: 1, PLE: 3), one program (tt/prefill_convx.py).
// Bit-identical to the ttnn sequence it replaces (tt/prefill.py tconv): fp32 SFPU products and sums in its order
//   out[t] = ((x[t-3D] w0 + x[t-2D] w1) + x[t-D] w2) + x[t] w3          (D = DIL; x[t<0] from the state rows)
// x [Tp, 32 WT] fp32 TILE (columns [0, 32 CT) are the channels), prev [32, 32 CT] fp32 TILE (rows 32-3D..31 = the
// slot's previous 3D input rows, oldest first; zeros when fresh), taps [4*32, 32 CT] fp32 TILE (tile row k = tap k in
// all 32 rows); out [Tp, 32 CT] fp32 TILE.
// The reader builds the row-shifted tiles X_{t-d} (d = D, 2D, 3D <= 15) exactly from X_r and X_{r-1} with local L1
// copies (fp32 tile: 4 faces of 16 rows x 64 B; a shift by d moves contiguous face-row ranges).
// Unit = (column tile c, rows r0 .. r1-1), per-core runtime args [n, (c, r0, r1) ...].
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_xp = NCT("cb_xp"), cb_tap = NCT("cb_tap"), cb_sh = NCT("cb_sh"),
                   cb_o = NCT("cb_o");
constexpr uint32_t WT = NCT("wt");  // tiles per row of x
constexpr uint32_t CT = NCT("ct");  // channel column tiles
constexpr uint32_t DIL = NCT("dil");

void kernel_main() {
    const uint32_t n_units = get_arg_val<uint32_t>(0);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_prev = get_common_arg_val<uint32_t>(1),
                   a_tap = get_common_arg_val<uint32_t>(2);
    const uint32_t xp = get_write_ptr(cb_xp);  // reader-only scratch: X_{r-1}
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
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
            for (uint32_t j = 0; j < 3; j++) {  // slot j = shift (3 - j) * DIL (tap j)
                const uint32_t d = (3 - j) * DIL;
                const uint32_t o = sh + j * 4096;
                for (uint32_t h = 0; h < 2; h++) {  // column half: faces h (rows 0..15), 2 + h (rows 16..31)
                    const uint32_t ft = h * 1024, fb = (2 + h) * 1024;
                    // rows d..15 <- rows 0..15-d (same face), rows 16+d..31 <- rows 16..31-d
                    noc_async_read(get_noc_addr(x + ft), o + ft + d * 64, (16 - d) * 64);
                    noc_async_read(get_noc_addr(x + fb), o + fb + d * 64, (16 - d) * 64);
                    // rows 16..15+d <- rows 16-d..15 ; rows 0..d-1 <- previous tile rows 32-d..31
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
    const uint32_t a_o = get_common_arg_val<uint32_t>(0);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t c = get_arg_val<uint32_t>(1 + 3 * u), r0 = get_arg_val<uint32_t>(2 + 3 * u),
                       r1 = get_arg_val<uint32_t>(3 + 3 * u);
        for (uint32_t r = r0; r < r1; r++) {
            cb_wait_front(cb_o, 1);
            write_pages(a_o, cb_o, 0, r * CT + c, 1, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_o, 1);
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_x, cb_x, cb_o);
    for (uint32_t u = 0; u < n_units; u++) {
        const uint32_t r0 = get_arg_val<uint32_t>(2 + 3 * u), r1 = get_arg_val<uint32_t>(3 + 3 * u);
        cb_wait_front(cb_tap, 4);
        for (uint32_t r = r0; r < r1; r++) {
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_sh, 3);
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            // term k = x_shift(k) * w_k in DST (k ? 1 : 0), tap in DST 2; out = ((t0 + t1) + t2) + t3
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
