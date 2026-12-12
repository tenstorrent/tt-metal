// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_unary/eltwise_unary.h"

#include "api/compute/eltwise_unary/where.h"
#include "api/compute/eltwise_unary/fill.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_sfpu.hpp"
#include "api/compute/bcast.h"
#include "api/dataflow/dataflow_buffer.h"

template <typename ExpDfbColDFB, typename ExpDfbRowDFB, typename ExpDfbOutDFB>
ALWI void process_tile(
    ExpDfbColDFB& exp_dfb_col,
    ExpDfbRowDFB& exp_dfb_row,
    ExpDfbOutDFB& exp_dfb_out,
    tt::CBIndex cb_in0,
    tt::CBIndex cb_in1,
    tt::CBIndex cb_out,
    const uint32_t scalar_value,
    const float* scalar_val,
    uint32_t freq,
    uint32_t tile_start,
    uint32_t num_tiles_per_cycle) {
    using namespace ckernel;

    // DEST slots per tile (stride 3): [0] condition, [1] true, [2] false; the scalar fills the other.
#if WHERE_TTS
    constexpr uint32_t tensor_dst_offset = 1;
#else
    constexpr uint32_t tensor_dst_offset = 2;
#endif
#if BCAST_INPUT  // ROW_A_COL_B: condition (A) is row-broadcast, B is held across the column
#if HAS_ACTIVATIONS(LHS)
#error "LLK row broadcast of LHS does not support LHS activations"
#endif
#define CB_COL cb_in1
#define CB_ROW cb_in0
    constexpr uint32_t row_dst_offset = 0;
    constexpr uint32_t col_dst_offset = tensor_dst_offset;
#else  // ROW_B_COL_A: B is row-broadcast, condition (A) is held across the column
#if HAS_ACTIVATIONS(RHS)
#error "LLK row broadcast of RHS does not support RHS activations"
#endif
#define CB_COL cb_in0
#define CB_ROW cb_in1
    constexpr uint32_t row_dst_offset = tensor_dst_offset;
    constexpr uint32_t col_dst_offset = 0;
#endif

    // compute_kernel_hw_startup is hoisted to kernel_main (must be the first Compute API call and run
    // exactly once); process_tile is called per iteration, so it only re-inits the op here.
    copy_init(CB_COL);
    BINARY_SFPU_INIT

    exp_dfb_col.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        exp_dfb_row.wait_front(num_tiles_per_cycle);
        exp_dfb_out.reserve_back(num_tiles_per_cycle);

        tile_regs_acquire();
        reconfig_data_format_srca(cb_in0, CB_ROW);
        // where tests the condition's raw bits, so its -0.0 and subnormals must read as +0.0 (false).
        unary_bcast_init<
            BroadcastType::ROW,
            DST_ACCUM_MODE,
            false /*exact_col_bcast*/,
            row_dst_offset != 0 /*keep_zero_sign*/>(CB_ROW);
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            unary_bcast<BroadcastType::ROW>(CB_ROW, i, i * 3 + row_dst_offset);
        }
        reconfig_data_format_srca(CB_ROW, CB_COL);
        copy_init(CB_COL);
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(CB_COL, i, i * 3 + col_dst_offset);
            fill_tile_init();
// TTS: scalar is false value, goes to dst_reg 2
#if WHERE_TTS
#ifdef FILL_WITH_VALUE_FLOAT
            FILL_LLK(i * 3 + 2, *scalar_val);
#endif
#ifdef FILL_WITH_VALUE_INT
            FILL_LLK(i * 3 + 2, scalar_value);
#endif
#endif

// TST: scalar is true value, goes to dst_reg 1
#if WHERE_TST
#ifdef FILL_WITH_VALUE_FLOAT
            FILL_LLK(i * 3 + 1, *scalar_val);
#endif
#ifdef FILL_WITH_VALUE_INT
            FILL_LLK(i * 3 + 1, scalar_value);
#endif
#endif

            BINARY_SFPU_OP(i * 3, i * 3 + 1, i * 3 + 2, i * 3);
        }

        tile_regs_commit();
        reconfig_data_format_srca(CB_COL, cb_in0);

        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 3, cb_out);
        }
        tile_regs_release();

        exp_dfb_out.push_back(num_tiles_per_cycle);
        exp_dfb_row.pop_front(num_tiles_per_cycle);
    }
    exp_dfb_col.pop_front(num_tiles_per_cycle);
}

void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t tile_freq = get_arg_val<uint32_t>(1);
    uint32_t tile_start = get_arg_val<uint32_t>(2);
    const uint32_t scalar_value = get_arg_val<uint32_t>(3);
    const float* scalar_value_ptr = reinterpret_cast<const float*>(&scalar_value);

    constexpr uint32_t num_tiles_per_cycle = get_compile_time_arg_val(0);

    if (num_tiles == 0) {
        return;
    }

    constexpr auto cb_in0 = tt::CBIndex::c_0;
    constexpr auto cb_in1 = tt::CBIndex::c_1;
    constexpr auto cb_out = tt::CBIndex::c_2;

#if BCAST_INPUT
    DataflowBuffer exp_dfb_col(cb_in1);
    DataflowBuffer exp_dfb_row(cb_in0);
#else
    DataflowBuffer exp_dfb_col(cb_in0);
    DataflowBuffer exp_dfb_row(cb_in1);
#endif
    DataflowBuffer exp_dfb_out(cb_out);

    // One-time hardware startup: must be the first Compute API call and run exactly once.
    compute_kernel_hw_startup(cb_in0, cb_out);
    // SrcB stays on the row input; SrcA switches to it only for unary_bcast (Wormhole MOVB2D needs it).
#if !BCAST_INPUT
    reconfig_data_format_srcb(cb_in0, cb_in1);
#endif

    uint32_t complete_iterations = (num_tiles + tile_start) / tile_freq;
    uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;

    for (uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0) {
        process_tile(
            exp_dfb_col,
            exp_dfb_row,
            exp_dfb_out,
            cb_in0,
            cb_in1,
            cb_out,
            scalar_value,
            scalar_value_ptr,
            tile_freq,
            tile_start,
            num_tiles_per_cycle);
    }

    if (remaining_iterations > 0) {
        process_tile(
            exp_dfb_col,
            exp_dfb_row,
            exp_dfb_out,
            cb_in0,
            cb_in1,
            cb_out,
            scalar_value,
            scalar_value_ptr,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle);
    }
}
