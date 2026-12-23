// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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
#include "api/compute/binary_fmod.h"
#include "api/compute/binary_remainder.h"
#include "api/compute/quantization.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/gcd.h"
#include "api/compute/lcm.h"
#include "api/compute/xlogy.h"
#include "api/compute/atan2.h"
#include "api/compute/nextafter.h"
#include "api/compute/logaddexp.h"
#include "api/compute/logaddexp2.h"
#include "api/compute/binary_comp.h"
#include "api/compute/isclose.h"
#include "api/compute/situ_glu.h"
#include "api/compute/bcast.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar).
template <typename BcastDfb, typename PreOtherDfb, typename PostOtherDfb, typename OutDfb>
ALWI void process_tile(
    BcastDfb& dfb_bcast,
    PreOtherDfb& dfb_pre_other,
    PostOtherDfb& dfb_post_other,
    OutDfb& dfb_out,
    uint32_t freq,
    uint32_t tile_start,
    uint32_t num_tiles_per_cycle ISCLOSE_RT_ARG_PARAMS) {
    using namespace ckernel;

#if SRC_BCAST
    constexpr uint32_t bcast_dst_offset = 0;
    constexpr uint32_t other_dst_offset = 1;
#endif
#if SRC_BCAST_B
    constexpr uint32_t bcast_dst_offset = 1;
    constexpr uint32_t other_dst_offset = 0;
#endif
    constexpr auto cb_srca_home = BINARY_FPU_SRCA_FORMAT_CB;

    dfb_bcast.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        PREPROCESS(OTHER_OP, dfb_pre_other, dfb_post_other, dfb_out, num_tiles_per_cycle);
        dfb_post_other.wait_front(num_tiles_per_cycle);

        dfb_out.reserve_back(num_tiles_per_cycle);

#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
        BINARY_SFPU_INIT
#endif
        tile_regs_acquire();
        reconfig_data_format_srca(cb_srca_home, dfb_bcast.get_id());
        unary_bcast_init<
            BroadcastType::COL,
            DST_ACCUM_MODE,
            !BCAST_FLUSH_ZEROS /*exact_col_bcast*/,
            !BCAST_FLUSH_ZEROS /*keep_zero_sign*/>(dfb_bcast.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            unary_bcast<BroadcastType::COL>(dfb_bcast.get_id(), i, i * 2 + bcast_dst_offset);
        }
        reconfig_data_format_srca(dfb_bcast.get_id(), dfb_post_other.get_id());
        copy_init(dfb_post_other.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(dfb_post_other.get_id(), i, i * 2 + other_dst_offset);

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
        reconfig_data_format_srca(dfb_post_other.get_id(), cb_srca_home);

        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 2, dfb_out.get_id());
        }
        tile_regs_release();

        dfb_out.push_back(num_tiles_per_cycle);
        dfb_post_other.pop_front(num_tiles_per_cycle);
    }
    dfb_bcast.pop_front(num_tiles_per_cycle);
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

#if SRC_BCAST
#if HAS_ACTIVATIONS(LHS)
#error "LLK column broadcast of LHS does not support LHS activations"
#endif
    constexpr auto cb_bcast = dfb::in_a;
    constexpr auto cb_pre_other = dfb::in_b;
#if HAS_ACTIVATIONS(RHS)
    [[maybe_unused]]     constexpr auto cb_post_other = dfb::rhs;
#else
    [[maybe_unused]]     constexpr auto cb_post_other = dfb::in_b;
#endif
#endif
#if SRC_BCAST_B
#if HAS_ACTIVATIONS(RHS)
#error "LLK column broadcast of RHS does not support RHS activations"
#endif
    constexpr auto cb_bcast = dfb::in_b;
    constexpr auto cb_pre_other = dfb::in_a;
#if HAS_ACTIVATIONS(LHS)
    [[maybe_unused]]     constexpr auto cb_post_other = dfb::lhs;
#else
    [[maybe_unused]]     constexpr auto cb_post_other = dfb::in_a;
#endif
#endif
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = dfb::in_a;
#endif

    // One DataflowBuffer per DFB; with no activations on the other operand its pre and post names are one DFB.
    DataflowBuffer dfb_bcast(cb_bcast);
    DataflowBuffer dfb_pre_other(cb_pre_other);
    DataflowBuffer dfb_out(cb_out);
#if (SRC_BCAST && HAS_ACTIVATIONS(RHS)) || (SRC_BCAST_B && HAS_ACTIVATIONS(LHS))
    DataflowBuffer dfb_post_other(cb_post_other);
#else
    auto& dfb_post_other = dfb_pre_other;
#endif

    // SrcB stays on cb_bcast; SrcA switches to it only for unary_bcast (Wormhole MOVB2D needs it).
    compute_kernel_hw_startup(cb_post_lhs, cb_out);
    reconfig_data_format_srcb(cb_post_lhs, cb_bcast);
    copy_init(cb_post_lhs);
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
            dfb_bcast,
            dfb_pre_other,
            dfb_post_other,
            dfb_out,
            tile_freq,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }

    if (remaining_iterations > 0) {
        process_tile(
            dfb_bcast,
            dfb_pre_other,
            dfb_post_other,
            dfb_out,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }
}
