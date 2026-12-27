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
#include "experimental/kernel_args.h"

// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar).
template <typename In0Dfb, typename In1Dfb, typename OutDfb>
ALWI void process_tile(
    In0Dfb& dfb_in0,
    In1Dfb& dfb_in1,
    OutDfb& dfb_out,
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
#define DFB_COL dfb_in1
#define DFB_ROW dfb_in0
    constexpr uint32_t row_dst_offset = 0;
    constexpr uint32_t col_dst_offset = tensor_dst_offset;
#else  // ROW_B_COL_A: B is row-broadcast, condition (A) is held across the column
#if HAS_ACTIVATIONS(RHS)
#error "LLK row broadcast of RHS does not support RHS activations"
#endif
#define DFB_COL dfb_in0
#define DFB_ROW dfb_in1
    constexpr uint32_t row_dst_offset = tensor_dst_offset;
    constexpr uint32_t col_dst_offset = 0;
#endif

    // compute_kernel_hw_startup is hoisted to kernel_main (must be the first Compute API call and run
    // exactly once); process_tile is called per iteration, so it only re-inits the op here.
    copy_init(DFB_COL.get_id());
    BINARY_SFPU_INIT

    DFB_COL.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        DFB_ROW.wait_front(num_tiles_per_cycle);
        dfb_out.reserve_back(num_tiles_per_cycle);

        tile_regs_acquire();
        reconfig_data_format_srca(dfb_in0.get_id(), DFB_ROW.get_id());
        // where tests the condition's raw bits, so its -0.0 and subnormals must read as +0.0 (false).
        unary_bcast_init<
            BroadcastType::ROW,
            DST_ACCUM_MODE,
            false /*exact_col_bcast*/,
            row_dst_offset != 0 /*keep_zero_sign*/>(DFB_ROW.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            unary_bcast<BroadcastType::ROW>(DFB_ROW.get_id(), i, i * 3 + row_dst_offset);
        }
        reconfig_data_format_srca(DFB_ROW.get_id(), DFB_COL.get_id());
        copy_init(DFB_COL.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(DFB_COL.get_id(), i, i * 3 + col_dst_offset);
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
        reconfig_data_format_srca(DFB_COL.get_id(), dfb_in0.get_id());

        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 3, dfb_out.get_id());
        }
        tile_regs_release();

        dfb_out.push_back(num_tiles_per_cycle);
        DFB_ROW.pop_front(num_tiles_per_cycle);
    }
    DFB_COL.pop_front(num_tiles_per_cycle);
}

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
    uint32_t tile_freq = get_arg(args::tile_freq);
    uint32_t tile_start = get_arg(args::tile_start);
    const uint32_t scalar_value = get_arg(args::scalar);
    const float* scalar_value_ptr = reinterpret_cast<const float*>(&scalar_value);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    if (num_tiles == 0) {
        return;
    }

    constexpr auto cb_in0 = dfb::in_a;
    constexpr auto cb_in1 = dfb::in_b;
    constexpr auto cb_out = dfb::out;

    DataflowBuffer dfb_in0(cb_in0);
    DataflowBuffer dfb_in1(cb_in1);
    DataflowBuffer dfb_out(cb_out);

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
            dfb_in0, dfb_in1, dfb_out, scalar_value, scalar_value_ptr, tile_freq, tile_start, num_tiles_per_cycle);
    }

    if (remaining_iterations > 0) {
        process_tile(
            dfb_in0,
            dfb_in1,
            dfb_out,
            scalar_value,
            scalar_value_ptr,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle);
    }
}
