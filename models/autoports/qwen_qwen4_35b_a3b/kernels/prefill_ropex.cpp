// SPDX-License-Identifier: Apache-2.0
// Prefill NeoX rotate-half RoPE on the first 64 dims, one program (tt/prefill_ropex.py), bit-identical to
// tt/prefill.py rope (3 slices, 4 multiplies, subtract, add, concat): fp32 SFPU in the same order
//   o1 = x1 cos - x2 sin,  o2 = x2 cos + x1 sin,  columns >= 64 copied.
// x [NH, R, 32 DT] fp32 TILE (heads outer), cos / sin [R, 32] fp32 TILE, out like x.
// Unit = (head h, row tile r); per-core runtime args [u0, u1).
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_cs = NCT("cb_cs"), cb_o = NCT("cb_o");
constexpr uint32_t DT = NCT("dt");  // column tiles per row
constexpr uint32_t RT = NCT("rt");  // row tiles

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0), u1 = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_cos = get_common_arg_val<uint32_t>(1),
                   a_sin = get_common_arg_val<uint32_t>(2);
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u % RT;
        cb_reserve_back(cb_cs, 2);
        read_pages(a_cos, cb_cs, 0, r, 1, 1);
        read_pages(a_sin, cb_cs, 1, r, 1, 1);
        cb_reserve_back(cb_x, DT);
        read_pages(a_x, cb_x, 0, u * DT, DT, 1);
        noc_async_read_barrier();
        cb_push_back(cb_cs, 2);
        cb_push_back(cb_x, DT);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_o = get_common_arg_val<uint32_t>(0);
    for (uint32_t u = u0; u < u1; u++) {
        for (uint32_t c = 0; c < DT; c++) {
            cb_wait_front(cb_o, 1);
            write_pages(a_o, cb_o, 0, u * DT + c, 1, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_o, 1);
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_x, cb_x, cb_o);
    for (uint32_t u = u0; u < u1; u++) {
        cb_wait_front(cb_cs, 2);
        cb_wait_front(cb_x, DT);
        for (uint32_t c = 0; c < DT; c++) {
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            if (c < 2) {
                // c = 0: (x1 * cos) - (x2 * sin);  c = 1: (x2 * cos) + (x1 * sin)
                const uint32_t xa = c, xb = 1 - c;
                cfg_un(cb_x, cb_o);
                copy_init(cb_x);
                copy_tile(cb_x, xa, 0);
                copy_tile(cb_x, xb, 1);
                cfg_un(cb_cs, cb_o);
                copy_init(cb_cs);
                copy_tile(cb_cs, 0, 2);
                copy_tile(cb_cs, 1, 3);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 3, 1);
                if (c == 0) {
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 0);
                } else {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            } else {
                cfg_un(cb_x, cb_o);
                copy_init(cb_x);
                copy_tile(cb_x, c, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_o, 0);
            tile_regs_release();
            cb_push_back(cb_o, 1);
        }
        cb_pop_front(cb_x, DT);
        cb_pop_front(cb_cs, 2);
    }
#endif
}
