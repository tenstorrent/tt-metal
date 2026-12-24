// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_bitwise_sfpu.h"
#include "api/compute/binary_shift.h"
#include "api/compute/add_int_sfpu.h"
#include "api/compute/sub_int_sfpu.h"
#include "api/compute/mul_int_sfpu.h"
#include "api/compute/div_int32_floor.h"
#include "api/compute/div_int32_sfpu.h"
#include "api/compute/binary_remainder.h"
#include "api/compute/binary_fmod.h"
#include "api/compute/quantization.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/gcd.h"
#include "api/compute/lcm.h"
#include "api/compute/xlogy.h"
#include "api/compute/atan2.h"
#include "api/compute/nextafter.h"
#include "api/compute/logaddexp.h"
#include "api/compute/logaddexp2.h"
#include "api/compute/hypot.h"
#include "api/compute/ldexp.h"
#include "api/compute/binary_comp.h"
#include "api/compute/isclose.h"
#include "api/compute/situ_glu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_sfpu.hpp"
#include "api/compute/bcast.h"

// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar).
template <typename PreLhsDfb, typename PostLhsDfb, typename PreRhsDfb, typename PostRhsDfb, typename OutDfb>
ALWI void process_tile(
    PreLhsDfb& dfb_pre_lhs,
    PostLhsDfb& dfb_post_lhs,
    PreRhsDfb& dfb_pre_rhs,
    PostRhsDfb& dfb_post_rhs,
    OutDfb& dfb_out,
    uint32_t freq,
    uint32_t tile_start,
    uint32_t num_tiles_per_cycle ISCLOSE_RT_ARG_PARAMS) {
    using namespace ckernel;

#if BCAST_INPUT  // ROW_A_COL_B
#if HAS_ACTIVATIONS(LHS)
#error "LLK row broadcast of LHS does not support LHS activations"
#endif
#define DFB_PRE_COL dfb_pre_rhs
#define DFB_POST_COL dfb_post_rhs
#define DFB_ROW dfb_pre_lhs
    constexpr uint32_t row_dst_offset = 0;
#else  // ROW_B_COL_A
#if HAS_ACTIVATIONS(RHS)
#error "LLK row broadcast of RHS does not support RHS activations"
#endif
#define DFB_PRE_COL dfb_pre_lhs
#define DFB_POST_COL dfb_post_lhs
#define DFB_ROW dfb_pre_rhs
    constexpr uint32_t row_dst_offset = 1;
#endif
    constexpr uint32_t col_dst_offset = 1 - row_dst_offset;
    constexpr auto cb_srca_home = BINARY_FPU_SRCA_FORMAT_CB;

    // BCAST_OP is the reader's broadcast input, which is the column-held operand here, not the row broadcast.
    PREPROCESS(BCAST_OP, DFB_PRE_COL, DFB_POST_COL, dfb_out, num_tiles_per_cycle);
    DFB_POST_COL.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        DFB_ROW.wait_front(num_tiles_per_cycle);
        dfb_out.reserve_back(num_tiles_per_cycle);
#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
        BINARY_SFPU_INIT
#endif
        tile_regs_acquire();
        reconfig_data_format_srca(cb_srca_home, DFB_ROW.get_id());
        unary_bcast_init<
            BroadcastType::ROW,
            DST_ACCUM_MODE,
            false /*exact_col_bcast*/,
            !BCAST_FLUSH_ZEROS /*keep_zero_sign*/>(DFB_ROW.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            unary_bcast<BroadcastType::ROW>(DFB_ROW.get_id(), i, i * 2 + row_dst_offset);
        }
        reconfig_data_format_srca(DFB_ROW.get_id(), DFB_POST_COL.get_id());
        copy_init(DFB_POST_COL.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(DFB_POST_COL.get_id(), i, i * 2 + col_dst_offset);

#if HAS_ACTIVATIONS(POST)
            BINARY_SFPU_INIT
#endif
#ifdef ISCLOSE_OP
            BINARY_SFPU_OP(i * 2, i * 2 + 1, i * 2, rtol_bits, atol_bits);
#else
            BINARY_SFPU_OP(i * 2, i * 2 + 1, i * 2);
#endif
            PROCESS_POST_ACTIVATIONS(i * 2);
        }
        tile_regs_commit();
        reconfig_data_format_srca(DFB_POST_COL.get_id(), cb_srca_home);

        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 2, dfb_out.get_id());
        }
        tile_regs_release();
        dfb_out.push_back(num_tiles_per_cycle);
        DFB_ROW.pop_front(num_tiles_per_cycle);
    }
    DFB_POST_COL.pop_front(num_tiles_per_cycle);
}

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
    uint32_t tile_freq = get_arg(args::tile_freq);
    uint32_t tile_start = get_arg(args::tile_start);
#ifdef ISCLOSE_OP
    const uint32_t rtol_bits = get_arg(args::rtol);
    const uint32_t atol_bits = get_arg(args::atol);
#endif

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    if (num_tiles == 0) {
        return;
    }

    constexpr auto cb_out = dfb::out;

    constexpr auto cb_pre_lhs = dfb::in_a;
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = dfb::in_a;
#endif
    constexpr auto cb_pre_rhs = dfb::in_b;
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs = dfb::rhs;
#else
    constexpr auto cb_post_rhs = dfb::in_b;
#endif

    DataflowBuffer dfb_pre_lhs(cb_pre_lhs);
    DataflowBuffer dfb_pre_rhs(cb_pre_rhs);
    DataflowBuffer dfb_out(cb_out);
#if HAS_ACTIVATIONS(LHS)
    DataflowBuffer dfb_post_lhs(cb_post_lhs);
#else
    auto& dfb_post_lhs = dfb_pre_lhs;
#endif
#if HAS_ACTIVATIONS(RHS)
    DataflowBuffer dfb_post_rhs(cb_post_rhs);
#else
    auto& dfb_post_rhs = dfb_pre_rhs;
#endif

    // One-time hardware startup: must be the first Compute API call and run exactly once.
    compute_kernel_hw_startup(cb_post_lhs, cb_out);
    // SrcB stays on the row operand; SrcA switches to it only for unary_bcast (Wormhole MOVB2D needs it).
    reconfig_data_format_srcb(cb_post_lhs, BCAST_INPUT ? cb_pre_lhs : cb_pre_rhs);

#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

#if not(HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
    BINARY_SFPU_INIT
#endif

    uint32_t complete_iterations = (num_tiles + tile_start) / tile_freq;
    uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;

    for (uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0) {
        process_tile(
            dfb_pre_lhs,
            dfb_post_lhs,
            dfb_pre_rhs,
            dfb_post_rhs,
            dfb_out,
            tile_freq,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }

    if (remaining_iterations > 0) {
        process_tile(
            dfb_pre_lhs,
            dfb_post_lhs,
            dfb_pre_rhs,
            dfb_post_rhs,
            dfb_out,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }
}
