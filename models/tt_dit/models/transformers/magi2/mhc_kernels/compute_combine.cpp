// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routed expert combine (expert_kernel.combine), compute. Per 32-token tile: S slots (from the reader's meta
// page); the slot blocks (row-major bf16) tilized, then per output tile out[o] = sum_s x_s[o] * bcast_col(w_s): FPU
// column-broadcast multiply-accumulate into the fp32 dest (HiFi4: exact bf16 x tf32 products), packed bf16.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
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
constexpr uint32_t X_PAGES = EX_SLOTS * DT;
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_x, cb_w, cb_out);
    dest_zero_all();  // dest accumulates from the first acquire: no earlier kernel's values (dest_zero.hpp)
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbxrm(cb_xrm), cbw(cb_w), cbm(cb_meta), cbx(cb_x), cbo(cb_out);
    for (uint32_t t = 0; t < count; ++t) {
        cbm.wait_front(1);
        uint32_t s_max = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");  // Blackhole L1 cache invalidate: the meta page was written by the reader (another RISC)
            s_max = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_meta).fifo_rd_ptr << 4)[0];
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, s_max);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, s_max);
        }));
        MATH(s_max = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(s_max = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        cbm.pop_front(1);

        // tilize the slot blocks
        reconfig_data_format_srca(cb_xrm);
        pack_reconfig_data_format(cb_x);
        tilize_init(cb_xrm, DT, cb_x);
        cbx.reserve_back(X_PAGES);  // constant blocks: the ring never splits one
        for (uint32_t s = 0; s < s_max; ++s) {
            cbxrm.wait_front(DT);
            tilize_block(cb_xrm, DT, cb_x, 0, s * DT);
            cbxrm.pop_front(DT);
        }
        tilize_uninit(cb_xrm, cb_x);
        cbx.push_back(X_PAGES);

        cbx.wait_front(X_PAGES);
        cbw.wait_front(EX_SLOTS);
        reconfig_data_format(cb_x, cb_w);
        pack_reconfig_data_format(cb_out);
        mul_bcast_cols_init(cb_x, cb_w, true);
        cbo.reserve_back(DT);
        for (uint32_t o = 0; o < DT; o += OUT_CT) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < s_max; ++s) {
                for (uint32_t i = 0; i < OUT_CT; ++i) {
                    mul_tiles_bcast_cols(cb_x, cb_w, s * DT + o + i, s, i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < OUT_CT; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
        }
        cbo.push_back(DT);
        cbx.pop_front(X_PAGES);
        cbw.pop_front(EX_SLOTS);
    }
}
