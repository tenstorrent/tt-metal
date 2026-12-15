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
#include "api/compute/ldexp.h"
#include "api/compute/binary_comp.h"
#include "api/compute/isclose.h"
#include "api/compute/situ_glu.h"
#include "api/compute/bcast.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils.hpp"
// DataflowBuffer for the op's own buffers; CircularBuffer (via eltwise_utils.hpp) is
// still used for the shared preprocess_*_impl helper call sites (see PREPROCESS below).
#include "api/dataflow/dataflow_buffer.h"

template <typename ExpDfbBcastDFB, typename ExpDfbPreOtherDFB, typename ExpDfbPostOtherDFB, typename ExpDfbOutDFB>
ALWI void process_tile(
    ExpDfbBcastDFB& exp_dfb_bcast,
    ExpDfbPreOtherDFB& exp_dfb_pre_other,
    ExpDfbPostOtherDFB& exp_dfb_post_other,
    ExpDfbOutDFB& exp_dfb_out,
    tt::CBIndex cb_bcast,
    tt::CBIndex cb_post_other,
    tt::CBIndex cb_out,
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

    exp_dfb_bcast.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        PREPROCESS(OTHER_OP, exp_dfb_pre_other, exp_dfb_post_other, exp_dfb_out, num_tiles_per_cycle);
        exp_dfb_post_other.wait_front(num_tiles_per_cycle);

        exp_dfb_out.reserve_back(num_tiles_per_cycle);

#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
        BINARY_SFPU_INIT
#endif
        tile_regs_acquire();
        reconfig_data_format_srca(cb_srca_home, cb_bcast);
        unary_bcast_init<
            BroadcastType::COL,
            DST_ACCUM_MODE,
            !BCAST_FLUSH_ZEROS /*exact_col_bcast*/,
            !BCAST_FLUSH_ZEROS /*keep_zero_sign*/>(cb_bcast);
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            unary_bcast<BroadcastType::COL>(cb_bcast, i, i * 2 + bcast_dst_offset);
        }
        reconfig_data_format_srca(cb_bcast, cb_post_other);
        copy_init(cb_post_other);
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(cb_post_other, i, i * 2 + other_dst_offset);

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
        reconfig_data_format_srca(cb_post_other, cb_srca_home);

        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 2, cb_out);
        }
        tile_regs_release();

        exp_dfb_out.push_back(num_tiles_per_cycle);
        exp_dfb_post_other.pop_front(num_tiles_per_cycle);
    }
    exp_dfb_bcast.pop_front(num_tiles_per_cycle);
}

void kernel_main() {
    uint32_t num_tiles = get_arg_val<uint32_t>(0);
    uint32_t tile_freq = get_arg_val<uint32_t>(1);
    uint32_t tile_start = get_arg_val<uint32_t>(2);
#ifdef ISCLOSE_OP
    const uint32_t rtol_bits = get_arg_val<uint32_t>(ISCLOSE_RTOL_RT_ARG_IDX);
    const uint32_t atol_bits = get_arg_val<uint32_t>(ISCLOSE_ATOL_RT_ARG_IDX);
#endif

    constexpr uint32_t num_tiles_per_cycle = get_compile_time_arg_val(0);

    if (num_tiles == 0) {
        return;
    }

    constexpr auto cb_out = tt::CBIndex::c_2;

#if SRC_BCAST
#if HAS_ACTIVATIONS(LHS)
#error "LLK column broadcast of LHS does not support LHS activations"
#endif
    constexpr auto cb_bcast = tt::CBIndex::c_0;
    constexpr auto cb_pre_other = tt::CBIndex::c_1;
    constexpr auto cb_post_other = HAS_ACTIVATIONS(RHS) ? tt::CBIndex::c_4 : tt::CBIndex::c_1;
#endif
#if SRC_BCAST_B
#if HAS_ACTIVATIONS(RHS)
#error "LLK column broadcast of RHS does not support RHS activations"
#endif
    constexpr auto cb_bcast = tt::CBIndex::c_1;
    constexpr auto cb_pre_other = tt::CBIndex::c_0;
    constexpr auto cb_post_other = HAS_ACTIVATIONS(LHS) ? tt::CBIndex::c_3 : tt::CBIndex::c_0;
#endif
    constexpr auto cb_post_lhs = HAS_ACTIVATIONS(LHS) ? tt::CBIndex::c_3 : tt::CBIndex::c_0;

    DataflowBuffer exp_dfb_bcast(cb_bcast);
    DataflowBuffer exp_dfb_pre_other(cb_pre_other);
#if (SRC_BCAST && HAS_ACTIVATIONS(RHS)) || (SRC_BCAST_B && HAS_ACTIVATIONS(LHS))
    DataflowBuffer exp_dfb_post_other(cb_post_other);
#else
    auto& exp_dfb_post_other = exp_dfb_pre_other;
#endif
    DataflowBuffer exp_dfb_out(cb_out);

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
            exp_dfb_bcast,
            exp_dfb_pre_other,
            exp_dfb_post_other,
            exp_dfb_out,
            cb_bcast,
            cb_post_other,
            cb_out,
            tile_freq,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }

    if (remaining_iterations > 0) {
        process_tile(
            exp_dfb_bcast,
            exp_dfb_pre_other,
            exp_dfb_post_other,
            exp_dfb_out,
            cb_bcast,
            cb_post_other,
            cb_out,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }
}
