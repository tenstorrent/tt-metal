// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert down projection for SHORT in0 tiles (TRISC): custom_mm (M = ROWS <= 8), the form of the gpt_oss
// union down kernel (stream_down_union_compute.cpp): out[:, cols] = sum over the active experts j of act_j (ROWS x I,
// already scaled by the routing weights by the gate|up kernel) . Wd_j[:, col], accumulated in DEST across ALL experts
// under ONE tile_regs_acquire; `cols` (<= 4) output tiles per core. DefaultSplitAcc: the split partials are merged by
// the finalize of the LAST expert's call for EVERY column (audit 1 F7/E8): j + 1 == A. One custom_mm_block_init at the
// start, no other matmul op in the file, one custom_mm_block_uninit at the end (E8).
//
// XD_SHARED (K2a-2): after the last expert's finalize the shared-expert rows are added IN DEST (stock eltwise
// dest-reuse add, after custom_mm_block_uninit): out[:, col] = routed + shared; the writer pushed `cols` short shared
// tiles (rows < ROWS of the shared partial) to cb_sh. compile args: [cb_act, cb_w, cb_meta, cb_out, kt (= I / 32),
// cols, cb_sh] (cb_sh only with XD_SHARED).
//
// NBLK > 1 (defines ROWS = 8, NBLK = 2: 16 live rows; XD_SHARED only, SyncFull DEST when NBLK * cols > 4): cb_act holds
// NBLK * kt short tiles per expert (block m at m * kt), the output tile of (block m, column c) sits in DEST tile m *
// cols + c and in cb_out / cb_sh at the same index; each weight column block is unpacked NBLK times (once per row
// block) before it is popped.
//
// compile args: [cb_act, cb_w, cb_meta, cb_out, kt (= I / 32), cols]; the expert count A comes from the reader through
// cb_meta.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"

#ifndef NBLK
#define NBLK 1
#endif
#if NBLK > 1 && !defined(XD_SHARED)
#error "NBLK > 1 needs XD_SHARED"
#endif

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t kt = get_compile_time_arg_val(4);
    constexpr uint32_t cols = get_compile_time_arg_val(5);
    static_assert(
        NBLK * cols <= 4 || DST_SYNC_MODE == DstSync::SyncFull,
        "the output tiles of a core stay in DEST (4 FP32 tiles in SyncHalf, 8 in SyncFull; DefaultSplitAcc)");
    static_assert(NBLK * cols <= 8, "DEST holds 8 FP32 tiles at most");

    constexpr bool kTranspose = false;
    constexpr auto kLayout = CustomMmDestLayout::DefaultSplitAcc;
    constexpr uint32_t kCt = 1;
    custom_mm_block_init<kTranspose, kLayout>(cb_act, cb_w, cb_out, kCt);

    cb_wait_front(cb_meta, 1);
    const uint32_t num_sel = read_tile_value(cb_meta, 0, 0);

    tile_regs_acquire();
    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_wait_front(cb_act, NBLK * kt);  // expert j's act: kt = I / 32 short tiles per row block
        for (uint32_t c = 0; c < cols; ++c) {
            cb_wait_front(cb_w, kt);
            for (uint32_t m = 0; m < NBLK; ++m) {
                if (j + 1 == num_sel) {
                    custom_mm_block<kLayout>(cb_act, cb_w, m * kt, 0, m * cols + c, kt);
                } else {
                    custom_mm_block<kLayout, false>(cb_act, cb_w, m * kt, 0, m * cols + c, kt);
                }
            }
            cb_pop_front(cb_w, kt);
        }
        cb_pop_front(cb_act, NBLK * kt);
    }
#ifdef XD_SHARED
    constexpr uint32_t cb_sh = get_compile_time_arg_val(6);
    custom_mm_block_uninit<kLayout>(cb_out);
    cb_wait_front(cb_sh, NBLK * cols);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sh);
    for (uint32_t i = 0; i < NBLK * cols; ++i) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sh, i, i);
    }
    cb_pop_front(cb_sh, NBLK * cols);
#endif
    tile_regs_commit();
    cb_reserve_back(cb_out, NBLK * cols);
    tile_regs_wait();
    for (uint32_t i = 0; i < NBLK * cols; ++i) {
        pack_tile(i, cb_out, i);
    }
    tile_regs_release();
    cb_push_back(cb_out, NBLK * cols);
#ifndef XD_SHARED
    custom_mm_block_uninit<kLayout>(cb_out);
#endif
}
