// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 ring combine (ring_experts.combine_ring), compute: compute_combine_dense.cpp per token tile (out = W @ Y,
// fp32 dest, HiFi4), with the previous device's partial sum (bf16 tiles, meta[1] = 1) copied into dest first, so the
// matmul accumulates onto it; packed bf16.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "dest_zero.hpp"
#include "ring_combine_sched.hpp"

namespace {
constexpr uint32_t cb_xrm = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = get_compile_time_arg_val(3);
constexpr uint32_t cb_out = get_compile_time_arg_val(4);
constexpr uint32_t DT = get_compile_time_arg_val(5);
constexpr uint32_t cb_sum = get_compile_time_arg_val(6);
constexpr uint32_t OUT_CT = 4;
constexpr uint32_t KTMAX = EX_SLOTS;
constexpr uint32_t X_PAGES = KTMAX * DT;
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_w, cb_x, cb_out);
    dest_zero_all();
    const uint32_t core_i = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y();
    CircularBuffer cbxrm(cb_xrm), cbw(cb_w), cbm(cb_meta), cbx(cb_x), cbo(cb_out), cbsum(cb_sum);
    // the number of token tiles of this core over all items (the same walk as the reader's; r does not matter)
    uint32_t count = 0;
    for (uint32_t i = 0; i < RC_S * 2 * RC_C; ++i) {
        const ring_combine::Item it = ring_combine::item<RC_S, RC_C, RC_TS, RC_HL>(0, i);
        uint32_t m0, m1;
        ring_combine::core_range(it.m, core_i, RC_NC, &m0, &m1);
        count += m1 - m0;
    }
    for (uint32_t t = 0; t < count; ++t) {
        cbm.wait_front(1);
        uint32_t kt = 0, has_sum = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");
            volatile tt_l1_ptr uint32_t* meta =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_meta).fifo_rd_ptr << 4);
            kt = meta[0];
            has_sum = meta[1];
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, kt);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, kt);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, has_sum);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, has_sum);
        }));
        MATH(kt = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(kt = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        MATH(has_sum = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(has_sum = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        cbm.pop_front(1);

        reconfig_data_format_srca(cb_xrm);
        pack_reconfig_data_format(cb_x);
        tilize_init(cb_xrm, DT, cb_x);
        cbx.reserve_back(X_PAGES);
        for (uint32_t k = 0; k < kt; ++k) {
            cbxrm.wait_front(DT);
            tilize_block(cb_xrm, DT, cb_x, 0, k * DT);
            cbxrm.pop_front(DT);
        }
        tilize_uninit(cb_xrm, cb_x);
        cbx.push_back(X_PAGES);

        cbx.wait_front(X_PAGES);
        cbw.wait_front(KTMAX);
        if (has_sum) {
            cbsum.wait_front(DT);
        }
        pack_reconfig_data_format(cb_out);
        cbo.reserve_back(DT);
        for (uint32_t o = 0; o < DT; o += OUT_CT) {
            tile_regs_acquire();
            if (has_sum) {
                reconfig_data_format_srca(cb_sum);
                copy_tile_to_dst_init_short(cb_sum);
                for (uint32_t i = 0; i < OUT_CT; ++i) {
                    copy_tile(cb_sum, o + i, i);
                }
            }
            reconfig_data_format(cb_x, cb_w);
            matmul_init(cb_w, cb_x);
            for (uint32_t k = 0; k < kt; ++k) {
                for (uint32_t i = 0; i < OUT_CT; ++i) {
                    matmul_tiles(cb_w, cb_x, k, k * DT + o + i, i);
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
        if (has_sum) {
            cbsum.pop_front(DT);
        }
        cbx.pop_front(X_PAGES);
        cbw.pop_front(KTMAX);
    }
}
