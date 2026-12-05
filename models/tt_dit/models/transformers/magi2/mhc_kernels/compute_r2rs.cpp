// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring2 combine + reduce-scatter (ring_rs.py), compute: compute_combine_dense.cpp per token tile (out = W @ Y,
// fp32 dest, HiFi4; the previous device's partial sum is one more K tile with W = identity, reader_r2rs.cpp), packed
// untilized (32 bf16 rows) for the writer: the ring buffer and the output are row-major.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"
#include "dest_zero.hpp"
#include "ring_rs_sched.hpp"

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
    dest_zero_all();
#ifndef RC_CBASE
#define RC_CBASE 0
#endif
#ifdef RC_CROWS  // a70 s24 (moe_ring): the combine cores are the grid rows below RC_CROWS, index column by column
    const uint32_t core_i = get_absolute_logical_x() * RC_CROWS + get_absolute_logical_y();
#else
    const uint32_t core_i = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y() - RC_CBASE;
#endif
    // this core's token tiles over all items (the reader's walk; the ring position does not change the counts)
    uint32_t count = 0;
    for (uint32_t i = 0; i < RC_S * 2 * RC_C; ++i) {
        const ring_rs::Item it = ring_rs::item<RC_S, RC_C, RC_TS, RC_HL>(0, i);
        uint32_t m0, m1;
        ring_rs::core_range(it.m, core_i, RC_ITEM_NC(it.k), &m0, &m1);
        count += m1 - m0;
#if defined(RC_PSPLIT) && RC_PSPLIT
        if (i >= 2 * RC_C) {  // (a70 s24 split combine: from hop 1 on a P and an A op per tile)
            count += m1 - m0;
        }
#endif
    }
    CircularBuffer cbxrm(cb_xrm), cbw(cb_w), cbm(cb_meta), cbx(cb_x), cbo(cb_out);
    for (uint32_t t = 0; t < count; ++t) {
        cbm.wait_front(1);
        uint32_t kt = 0, tile_out = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");
            volatile tt_l1_ptr uint32_t* meta =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_meta).fifo_rd_ptr << 4);
            kt = meta[0];
            tile_out = meta[1];
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, kt);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, kt);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tile_out);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, tile_out);
        }));
        MATH(kt = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(kt = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        MATH(tile_out = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(tile_out = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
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
        reconfig_data_format(cb_x, cb_w);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_w, cb_x);
        cbo.reserve_back(DT);
        if (tile_out) {  // the final sums of this device's own shard, as tiles
            for (uint32_t o = 0; o < DT; o += OUT_CT) {
                tile_regs_acquire();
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
        } else {
            pack_untilize_dest_init<OUT_CT, DT>(cb_out);
            for (uint32_t o = 0; o < DT; o += OUT_CT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < kt; ++k) {
                    for (uint32_t i = 0; i < OUT_CT; ++i) {
                        matmul_tiles(cb_w, cb_x, k, k * DT + o + i, i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<OUT_CT, DT>(cb_out, 1, o / OUT_CT);
                tile_regs_release();
            }
            pack_untilize_uninit(cb_out);
        }
        cbo.push_back(DT);
        cbx.pop_front(X_PAGES);
        cbw.pop_front(KTMAX);
    }
}
