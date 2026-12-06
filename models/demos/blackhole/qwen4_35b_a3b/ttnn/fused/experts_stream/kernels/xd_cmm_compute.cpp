// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert down projection for SHORT in0 tiles (TRISC): custom_mm (M = ROWS <= 8), the form of the gpt_oss
// union down kernel (stream_down_union_compute.cpp): out[:, cols] = sum over the active experts j of act_j (ROWS x I,
// already scaled by the routing weights by the gate|up kernel) . Wd_j[:, col], accumulated in DEST across ALL experts
// under ONE tile_regs_acquire; `cols` (<= 4) output tiles per core. DefaultSplitAcc: the split partials are merged by
// the finalize of the LAST expert's call for EVERY column (audit 1 F7/E8): j + 1 == A. One custom_mm_block_init at the
// start, no other matmul op in the file, one custom_mm_block_uninit at the end (E8).
//
// compile args: [cb_act, cb_w, cb_meta, cb_out, kt (= I / 32), cols]; the expert count A comes from the reader through
// cb_meta.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t kt = get_compile_time_arg_val(4);
    constexpr uint32_t cols = get_compile_time_arg_val(5);
    static_assert(cols <= 4, "the output tiles of a core stay in DEST (4 FP32 tiles, DefaultSplitAcc)");

    constexpr bool kTranspose = false;
    constexpr auto kLayout = CustomMmDestLayout::DefaultSplitAcc;
    constexpr uint32_t kCt = 1;
    custom_mm_block_init<kTranspose, kLayout>(cb_act, cb_w, cb_out, kCt);

    cb_wait_front(cb_meta, 1);
    const uint32_t num_sel = read_tile_value(cb_meta, 0, 0);

    tile_regs_acquire();
    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_wait_front(cb_act, kt);  // expert j's act: kt = I / 32 short tiles
        for (uint32_t c = 0; c < cols; ++c) {
            cb_wait_front(cb_w, kt);
            if (j + 1 == num_sel) {
                custom_mm_block<kLayout>(cb_act, cb_w, 0, 0, c, kt);
            } else {
                custom_mm_block<kLayout, false>(cb_act, cb_w, 0, 0, c, kt);
            }
            cb_pop_front(cb_w, kt);
        }
        cb_pop_front(cb_act, kt);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out, cols);
    tile_regs_wait();
    for (uint32_t c = 0; c < cols; ++c) {
        pack_tile(c, cb_out, c);
    }
    tile_regs_release();
    cb_push_back(cb_out, cols);
    custom_mm_block_uninit<kLayout>(cb_out);
}
