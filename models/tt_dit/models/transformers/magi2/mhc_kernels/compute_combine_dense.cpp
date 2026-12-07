// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routed expert combine, dense (reader_combine_dense.cpp), compute. Per 32-token tile: KT K tiles of packed
// routed rows (row-major bf16) tilized, then out [32 tokens, d] = W [32, 32 KT] @ Y [32 KT, d]: fp32 weights (tf32 in
// the source register, as the broadcast products of compute_combine.cpp), HiFi4, fp32 dest; packed bf16.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "dest_zero.hpp"

namespace {
constexpr uint32_t cb_xrm = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = get_compile_time_arg_val(3);
constexpr uint32_t cb_out = get_compile_time_arg_val(4);
constexpr uint32_t DT = get_compile_time_arg_val(5);
constexpr uint32_t OUT_CT = 4;  // output tiles per acquire (fp32 half-sync dest)
constexpr uint32_t KTMAX = EX_SLOTS;
constexpr uint32_t X_PAGES = KTMAX * DT;
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_w, cb_x, cb_out);  // matmul: in0 (W) -> srcB, in1 (Y) -> srcA
    dest_zero_all();  // dest accumulates from the first acquire: no earlier kernel's values (dest_zero.hpp)
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbxrm(cb_xrm), cbw(cb_w), cbm(cb_meta), cbx(cb_x), cbo(cb_out);
    for (uint32_t t = 0; t < count; ++t) {
        cbm.wait_front(1);
        uint32_t kt = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");  // Blackhole L1 cache invalidate: the meta page was written by the reader (another RISC)
            kt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_meta).fifo_rd_ptr << 4)[0];
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, kt);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, kt);
        }));
        MATH(kt = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(kt = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        cbm.pop_front(1);

        // tilize the K tiles' rows
        reconfig_data_format_srca(cb_xrm);
        pack_reconfig_data_format(cb_x);
        tilize_init(cb_xrm, DT, cb_x);
        cbx.reserve_back(X_PAGES);  // constant blocks: the ring never splits one
        for (uint32_t k = 0; k < kt; ++k) {
            cbxrm.wait_front(DT);
#if !(CDIAG & 2)  // diagnostic: no tilize / matmul
            tilize_block(cb_xrm, DT, cb_x, 0, k * DT);
#endif
            cbxrm.pop_front(DT);
        }
        tilize_uninit(cb_xrm, cb_x);
        cbx.push_back(X_PAGES);

        cbx.wait_front(X_PAGES);
        cbw.wait_front(KTMAX);
        // matmul: in0 = W (srcB), in1 = Y tiles (srcA)
        reconfig_data_format(cb_x, cb_w);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_w, cb_x);
        cbo.reserve_back(DT);
        for (uint32_t o = 0; o < DT; o += OUT_CT) {
            tile_regs_acquire();
#if !(CDIAG & 2)
            for (uint32_t k = 0; k < kt; ++k) {
                for (uint32_t i = 0; i < OUT_CT; ++i) {
                    matmul_tiles(cb_w, cb_x, k, k * DT + o + i, i);
                }
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < OUT_CT; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
        }
        cbo.push_back(DT);
        cbx.pop_front(X_PAGES);
        cbw.pop_front(KTMAX);
    }
}
