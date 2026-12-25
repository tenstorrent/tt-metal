// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// mlp_ring, compute: hidden = silu(x @ gate) * (x @ up) for this core's rows and hidden columns (the SwiGLU runs on the
// PACK thread, next to the matmul of the following subblock), then for every output piece of the ring
// piece += hidden @ w2, the packer accumulating in L1. Only the pack thread waits for the partial sums of the previous
// core, so the matmuls of a step overlap their transfer.
// The matmuls take their products in the order of zigzag.h, where a block has a pair of rows or columns.
// CTAs: Kt, pw, N2, GY, SL, runs per piece, DBG
// RTAs: nrows, panels, then for each of the GY steps the runs of its piece: (pair of output columns, first row, rows),
//       then the panels in the order they arrive

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/swiglu_sfpu.hpp"
#include "../../vision/kernels/zigzag.h"

#ifdef TRISC_PACK
inline void wait_tokens(uint32_t cb, uint32_t n) {
    volatile tt_reg_ptr uint32_t* received = get_cb_tiles_received_ptr(cb);
    volatile tt_reg_ptr uint32_t* acked = get_cb_tiles_acked_ptr(cb);
    while ((uint16_t)(reg_read((uint32_t)received) - reg_read((uint32_t)acked)) < n) {
    }
}
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t N2 = get_compile_time_arg_val(2);
    constexpr uint32_t GY = get_compile_time_arg_val(3);
    constexpr uint32_t SL = get_compile_time_arg_val(4);
    constexpr uint32_t NR = get_compile_time_arg_val(5);
    constexpr uint32_t DBG = get_compile_time_arg_val(6);
    constexpr uint32_t ORDER = 2 + 3 * GY * NR;
    constexpr uint32_t rt = 8 / pw, PT = Kt * pw, pwo = pw / 2;
    const uint32_t nr = get_arg_val<uint32_t>(0);
    const uint32_t np = get_arg_val<uint32_t>(1);
    const uint32_t hs = np * pwo;
    constexpr uint32_t x = 0, w1 = 1, w2 = 2, tok = 3, done = 4, hid = 24, part = 25;
    CircularBuffer cb_x(x), cb_w1(w1), cb_w2(w2), cb_done(done), cb_h(hid);

    // DEST tile of row i and column c of a block of h rows of a panel, see zigzag.h
    auto at = [](uint32_t h, uint32_t i, uint32_t c) -> uint32_t {
        return pw == 2 ? 2 * i + (c ^ (i & 1)) : (h == 2 ? 2 * c + (i ^ (c & 1)) : c);
    };
    compute_kernel_hw_startup<SrcOrder::Reverse>(x, w1, hid);
    PACK((minimal_matmul_swiglu_tile_init()));
    cb_h.reserve_back(nr * hs);
    uint32_t irt = 0;
    for (uint32_t p = 0; p < np; ++p) {
        const uint32_t col = get_arg_val<uint32_t>(ORDER + p) * pwo;
        cb_w1.wait_front(PT);
        for (uint32_t r = 0; r < nr; r += rt) {
            const uint32_t h = (nr - r) < rt ? (nr - r) : rt;
            if (p == 0) {
                cb_x.wait_front((r + h) * Kt);
            }
            const bool pairs = pw == 2 || h == 2;  // else one row of a wide panel, in the usual order
            if (h != irt && (irt == 0 || !pairs || pw != 2)) {
                if (irt != 0) {
                    zigzag_end();
                }
                if (pairs) {
                    zigzag_begin<(pw > 2)>(x, w1);
                } else {
                    matmul_block_init<true>(x, w1, false, pw, h, Kt);
                }
            }
            irt = h;
            tile_regs_acquire();
            if constexpr (!(DBG & 32)) {
                if constexpr (pw == 2) {
                    zigzag_columns(x, w1, r * Kt, Kt, 0, pw, h, Kt);
                } else if (pairs) {
                    zigzag_rows(x, w1, r * Kt, (r + 1) * Kt, 0, pw, pw, Kt);
                } else {
                    matmul_block_k<true>(x, w1, r * Kt, 0, 0, false, pw, h, Kt, Kt, pw);
                }
            }
            tile_regs_commit();
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            if constexpr (!(DBG & 16)) {
                for (uint32_t i = 0; i < h; ++i) {
                    for (uint32_t c = 0; c < pw; c += 2) {
                        const uint32_t gate = at(h, i, c);
                        PACK((minimal_matmul_swiglu_tile<true>(gate, at(h, i, c + 1), gate)));
                    }
                }
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t c = 0; c < pwo; ++c) {
                    pack_tile<true>(at(h, i, 2 * c), hid, (r + i) * hs + col + c);
                }
            }
            tile_regs_release();
        }
        cb_w1.pop_front(PT);
    }
    cb_x.pop_front(nr * Kt);
    cb_h.push_back(nr * hs);
    cb_h.wait_front(nr * hs);
    cb_done.reserve_back(1);
    cb_done.push_back(1);  // after the last pack, which is after the last read of x
    cb_w2.wait_front(hs * N2);

    zigzag_end();
    reconfig_data_format<SrcOrder::Reverse>(hid, w2);
    pack_reconfig_data_format(part);
    zigzag_begin<false>(hid, w2);
    for (uint32_t s = 0; s < GY; ++s) {
        uint32_t n = (s % 2) * SL;
        bool first = true;
        for (uint32_t q = 0; q < NR; ++q) {
            const uint32_t a = 2 + (s * NR + q) * 3;
            const uint32_t c0 = 2 * get_arg_val<uint32_t>(a), r0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t cnt = get_arg_val<uint32_t>(a + 2);
            for (uint32_t r = 0; r < cnt; r += 4) {
                const uint32_t h = (cnt - r) < 4 ? (cnt - r) : 4;
                tile_regs_acquire();
                if constexpr (!(DBG & 32)) {
                    zigzag_columns(hid, w2, (r0 + r) * hs, hs, c0, N2, h, hs);
                }
                tile_regs_commit();
                tile_regs_wait();
                if (first) {
                    if (s < 2) {
                        pack_reconfig_l1_acc(s);
                    }
                    PACK((wait_tokens(tok, s)));
                    first = false;
                }
                for (uint32_t t = 0; t < 2 * h; ++t) {
                    pack_tile<true>(t, part, n + t - t % 2 + zigzag_pair(t));
                }
                tile_regs_release();
                n += 2 * h;
            }
        }
        cb_done.reserve_back(1);
        cb_done.push_back(1);
    }
    pack_reconfig_l1_acc(0);
    zigzag_end();
    cb_h.pop_front(nr * hs);
    cb_w2.pop_front(hs * N2);
}
