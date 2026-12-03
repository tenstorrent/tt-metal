// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 2D column-group row-owning matmul (tt/mm_col.py), compute. For each of this core's np weight panels
// (Kt x pw, c_1) and each block of rt of its nrows resident x rows (c_0, Kt tiles per row): one full-K DST accumulation
// of rt x pw tiles (matmul_block_k, as tt/kernels/mm_row/compute.cpp), then either pack (plain) or silu(gate) * up on
// the PACK thread for every gate/up tile pair (swiglu, minimal_matmul's swiglu_sfpu.hpp) and pack the pw / 2 results.
// Row passes of R rows (the x CB holds R rows): all np panels per pass, then the pass's x rows are popped.
// CTAs: Kt, pw, swiglu, bfo (block-float output: the cheap sigmoid), rt, R, XMC (x multicast along grid rows).
// RTAs: nrows, np
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/swiglu_sfpu.hpp"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr bool swiglu = get_compile_time_arg_val(2) != 0;
    constexpr bool bfo = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t rt = get_compile_time_arg_val(4);
    constexpr uint32_t R = get_compile_time_arg_val(5);
    constexpr bool XMC = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t PT = Kt * pw;
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const uint32_t np = get_arg_val<uint32_t>(1);
    if (nrows == 0) {
        return;
    }
    if (np == 0) {
        // a panel-less column: with XMC its reader still receives the row's x pass by pass; free it
        if constexpr (XMC) {
            CircularBuffer cb_x0(tt::CBIndex::c_0);
            for (uint32_t rb = 0; rb < nrows; rb += R) {
                const uint32_t rq = (nrows - rb) < R ? (nrows - rb) : R;
                cb_x0.wait_front(rq * Kt);
                cb_x0.pop_front(rq * Kt);
            }
        }
        return;
    }
    constexpr uint32_t in0 = tt::CBIndex::c_0, in1 = tt::CBIndex::c_1, out = tt::CBIndex::c_16;
    CircularBuffer cb_x(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_y(out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    matmul_block_init<true>(in0, in1, false, pw, rt, Kt);
    if constexpr (swiglu) {
        PACK((minimal_matmul_swiglu_tile_init()));
    }
    auto do_rows = [&](uint32_t r, uint32_t h) {
        tile_regs_acquire();
        matmul_block_k<true>(in0, in1, r * Kt, 0, 0, false, pw, h, Kt, Kt, pw);
        tile_regs_commit();
        if constexpr (swiglu) {
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG,
                semaphore::t6_sem(semaphore::MATH_PACK),
                p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            for (uint32_t i = 0; i < h * pw; i += 2) {
                PACK((minimal_matmul_swiglu_tile<bfo>(i, i + 1, i)));
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t w = 0; w < pw; w += 2) {
                    cb_y.reserve_back(1);
                    pack_tile(i * pw + w, out);
                    cb_y.push_back(1);
                }
            }
        } else {
            tile_regs_wait();
            for (uint32_t i = 0; i < h * pw; ++i) {
                cb_y.reserve_back(1);
                pack_tile(i, out);
                cb_y.push_back(1);
            }
        }
        tile_regs_release();
    };
    for (uint32_t rb = 0; rb < nrows; rb += R) {
        const uint32_t rq = (nrows - rb) < R ? (nrows - rb) : R;
        for (uint32_t p = 0; p < np; ++p) {
            cb_w.wait_front(PT);
            for (uint32_t r = 0; r < rq; r += rt) {
                const uint32_t h = (rq - r) < rt ? (rq - r) : rt;
                if (p == 0) {
                    cb_x.wait_front((r + h) * Kt);  // x rows arrive one at a time; resident for the pass after panel 0
                }
                if (h != rt) {
                    matmul_block_init<true>(in0, in1, false, pw, h, Kt);
                }
                do_rows(r, h);
                if (h != rt) {
                    matmul_block_init<true>(in0, in1, false, pw, rt, Kt);
                }
            }
            cb_w.pop_front(PT);
        }
        cb_x.pop_front(rq * Kt);
    }
}
