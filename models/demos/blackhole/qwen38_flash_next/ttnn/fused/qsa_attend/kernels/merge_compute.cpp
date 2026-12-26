// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend merge compute (fp32 dest, landed tiles unpacked to dest as fp32): the live parts' tiles (CB_MLIST) summed
// on the SFPU in part order.  Merge 8 packs the sum (the softmax denominators) fp32; merges 0-7 divide by it, multiply
// by sigmoid(gate) and pack bf16. Compile-time args: 0 parts, 1-5 merge layout (x0, y0, width of merges 0-7, merge 8's
// x, y), 6 row SFPU.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "qsa_attend.h"

using namespace qsa_attend;

constexpr uint32_t parts = get_compile_time_arg_val(0);
constexpr uint32_t mx0 = get_compile_time_arg_val(1), my0 = get_compile_time_arg_val(2),
                   mw = get_compile_time_arg_val(3), m8x = get_compile_time_arg_val(4),
                   m8y = get_compile_time_arg_val(5);

// the SFPU ops on tile rows 0-7 only (faces 0-1, 4 iterations of 4 rows x 8 columns): rows 0-5 are the heads
constexpr bool row_sfpu = get_compile_time_arg_val(6) == 1;
constexpr int sfpu_iter = row_sfpu ? 4 : 8;
constexpr VectorMode sfpu_vm = row_sfpu ? VectorMode::R : VectorMode::RC;

void kernel_main() {
    const uint32_t j = merge_index(get_absolute_logical_x(), get_absolute_logical_y(), mx0, my0, mw, m8x, m8y);
    const uint32_t out_cb = j < V_TILES ? CB_MOUT : CB_ACC;
    compute_kernel_hw_startup(CB_LAND, CB_LAND, out_cb);
    cb_wait_front(CB_MLIST, 1);
    const uint32_t live = read_tile_value(CB_MLIST, 0, 0);  // >= 1: the current token is always selected
    cb_wait_front(CB_LAND, parts);
    cb_reserve_back(out_cb, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_LAND);
    copy_init(CB_LAND);
    copy_tile(CB_LAND, read_tile_value(CB_MLIST, 0, 1), 0);
    for (uint32_t k = 1; k < live; ++k) {
        copy_init(CB_LAND);
        copy_tile(CB_LAND, read_tile_value(CB_MLIST, 0, 1 + k), 1);
        add_binary_tile_init();
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, sfpu_iter, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            0,
            1,
            0,
            sfpu_vm)));
    }
    if (j < V_TILES) {
        cb_wait_front(CB_L, 1);
        reconfig_data_format_srca(CB_L);
        copy_init(CB_L);
        copy_tile(CB_L, 0, 1);
        div_binary_tile_init();
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_div,
            (APPROX, ckernel::BinaryOp::DIV, sfpu_iter, DST_ACCUM_MODE),
            0,
            1,
            0,
            sfpu_vm)));
        cb_wait_front(CB_GATE, 1);
        reconfig_data_format_srca(CB_GATE);
        copy_init(CB_GATE);
        copy_tile(CB_GATE, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile<sfpu_vm, false, DST_ACCUM_MODE, sfpu_iter>(1);
        mul_binary_tile_init();
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_mul,
            (APPROX, ckernel::BinaryOp::MUL, sfpu_iter, DST_ACCUM_MODE),
            0,
            1,
            0,
            sfpu_vm)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    pack_tile(0, out_cb);
    tile_regs_release();
    cb_push_back(out_cb, 1);
    cb_pop_front(CB_LAND, parts);
    cb_pop_front(CB_MLIST, 1);
    if (j < V_TILES) {
        cb_pop_front(CB_L, 1);
        cb_pop_front(CB_GATE, 1);
    }
}
