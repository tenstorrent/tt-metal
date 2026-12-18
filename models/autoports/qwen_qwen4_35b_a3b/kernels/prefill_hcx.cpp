// SPDX-License-Identifier: Apache-2.0
// Prefill hyper-connection elementwise stages, exact fp32 on SFPU in the order of the ttnn chains they replace
// (tt/prefill_hcx.py), so the results are bit-identical:
//   MODE 0 (combine): out[:, s*H + c] = h[:, s*H + c] + y[:, c] * w[:, s]      (h, out [Tp, 4H]; y [Tp, H]; w [Tp, 32])
//   MODE 1 (prod):    out[:, c] = (((g0 x0 + g1 x1) + g2 x2) + g3 x3) * 0.25   with g_s x_s = g[:, sH + c] * x[:, sH +
//   c]
// All tensors fp32 TILE, H = 2048 (64 column tiles), 4 streams.
// Unit = (row tile rt, group of CG output column tiles). MODE 0: the reader expands w's column s into a tile with
// w[r, s] in every column of row r (cb_w, 4 tiles per row tile), as kernels/prefill_combine.cpp does.
#include "common.hpp"

using namespace q4;

constexpr uint32_t MODE = NCT("mode");
constexpr uint32_t CG = NCT("cg");
constexpr uint32_t NS = 4;
constexpr uint32_t NT = 64;                          // column tiles per stream
constexpr uint32_t NOUT = MODE == 0 ? NS * NT : NT;  // output column tiles
constexpr uint32_t NG = NOUT / CG;
constexpr uint32_t cb_a = NCT("cb_a"), cb_b = NCT("cb_b"), cb_w = NCT("cb_w"), cb_wr = NCT("cb_wr"), cb_o = NCT("cb_o");

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0), u1 = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    // MODE 0: a = h, b = y, w; MODE 1: a = g, b = x
    const uint32_t a_a = get_common_arg_val<uint32_t>(0), a_b = get_common_arg_val<uint32_t>(1),
                   a_w = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t WA = NS * NT;  // row width of a in tiles (both modes)
    uint32_t prev = 0xffffffff;
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t rt = u / NG, c0 = (u % NG) * CG;
        if constexpr (MODE == 0) {
            if (rt != prev) {
                read_pages(a_w, cb_wr, 0, rt, 1, 1);
                noc_async_read_barrier();
                cb_reserve_back(cb_w, NS);
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wr));
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_w));
                for (uint32_t k = 0; k < NS; k++) {
                    for (uint32_t f = 0; f < 4; f++) {
                        for (uint32_t rr = 0; rr < 16; rr++) {
                            const uint32_t v = src[(f >> 1) * 512 + rr * 16 + k];
                            volatile tt_l1_ptr uint32_t* d = dst + k * 1024 + f * 256 + rr * 16;
                            for (uint32_t j = 0; j < 16; j++) {
                                d[j] = v;
                            }
                        }
                    }
                }
                cb_push_back(cb_w, NS);
                prev = rt;
            }
        }
        for (uint32_t ci = 0; ci < CG; ci++) {
            const uint32_t c = c0 + (ci + rt) % CG;  // spread the cores over the DRAM banks
            if constexpr (MODE == 0) {
                cb_reserve_back(cb_a, 1);
                read_pages(a_a, cb_a, 0, rt * WA + c, 1, 1);
                cb_reserve_back(cb_b, 1);
                read_pages(a_b, cb_b, 0, rt * NT + c % NT, 1, 1);
                noc_async_read_barrier();
                cb_push_back(cb_a, 1);
                cb_push_back(cb_b, 1);
            } else {
                cb_reserve_back(cb_a, NS);
                read_pages(a_a, cb_a, 0, rt * WA + c, NS, NT);
                cb_reserve_back(cb_b, NS);
                read_pages(a_b, cb_b, 0, rt * WA + c, NS, NT);
                noc_async_read_barrier();
                cb_push_back(cb_a, NS);
                cb_push_back(cb_b, NS);
            }
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_o = get_common_arg_val<uint32_t>(0);
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t rt = u / NG, c0 = (u % NG) * CG;
        for (uint32_t ci = 0; ci < CG; ci++) {
            const uint32_t c = c0 + (ci + rt) % CG;
            cb_wait_front(cb_o, 1);
            write_pages(a_o, cb_o, 0, rt * NOUT + c, 1, 1);
            noc_async_write_barrier();
            cb_pop_front(cb_o, 1);
        }
    }
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_a, cb_a, cb_o);
    uint32_t prev = 0xffffffff;
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t rt = u / NG, c0 = (u % NG) * CG;
        if constexpr (MODE == 0) {
            if (rt != prev) {
                if (prev != 0xffffffff) {
                    cb_pop_front(cb_w, NS);
                }
                cb_wait_front(cb_w, NS);
                prev = rt;
            }
        }
        for (uint32_t ci = 0; ci < CG; ci++) {
            [[maybe_unused]] const uint32_t c = c0 + (ci + rt) % CG;
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            if constexpr (MODE == 0) {
                cb_wait_front(cb_a, 1);
                cb_wait_front(cb_b, 1);
                // ttnn: add(h_s, multiply(y, w_s))
                cfg_un(cb_b, cb_o);
                copy_init(cb_b);
                copy_tile(cb_b, 0, 0);
                cfg_un(cb_w, cb_o);
                copy_init(cb_w);
                copy_tile(cb_w, c / NT, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                cfg_un(cb_a, cb_o);
                copy_init(cb_a);
                copy_tile(cb_a, 0, 1);
                add_binary_tile_init();
                add_binary_tile(1, 0, 0);
                cb_pop_front(cb_a, 1);
                cb_pop_front(cb_b, 1);
            } else {
                cb_wait_front(cb_a, NS);
                cb_wait_front(cb_b, NS);
                // ttnn: prod = g * x; mixed = ((p0 + p1) + p2) + p3; mixed * 0.25
                for (uint32_t s = 0; s < NS; s++) {
                    const uint32_t d = s == 0 ? 0 : 1;
                    cfg_un(cb_a, cb_o);
                    copy_init(cb_a);
                    copy_tile(cb_a, s, d);
                    cfg_un(cb_b, cb_o);
                    copy_init(cb_b);
                    copy_tile(cb_b, s, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(d, 2, d);
                    if (s) {
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                }
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x3e800000u);  // 0.25 (exact)
                cb_pop_front(cb_a, NS);
                cb_pop_front(cb_b, NS);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_o, 0);
            tile_regs_release();
            cb_push_back(cb_o, 1);
        }
    }
    if constexpr (MODE == 0) {
        if (prev != 0xffffffff) {
            cb_pop_front(cb_w, NS);
        }
    }
#endif
}
