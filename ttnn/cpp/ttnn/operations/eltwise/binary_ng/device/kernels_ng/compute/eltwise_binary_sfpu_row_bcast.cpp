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
#include "api/compute/binary_fmod.h"
#include "api/compute/binary_remainder.h"
#include "api/compute/quantization.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/gcd.h"
#include "api/compute/lcm.h"
#include "api/compute/xlogy.h"
#include "api/compute/binary_comp.h"
#include "api/compute/isclose.h"
#include "api/compute/situ_glu.h"
#include "api/compute/atan2.h"
#include "api/compute/nextafter.h"
#include "api/compute/logaddexp.h"
#include "api/compute/logaddexp2.h"
#include "api/compute/hypot.h"
#include "api/compute/ldexp.h"
#include "api/compute/bcast.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils.hpp"

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
#ifdef ISCLOSE_OP
    const uint32_t rtol_bits = get_arg(args::rtol);
    const uint32_t atol_bits = get_arg(args::atol);
#endif

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    constexpr auto cb_out = dfb::out;
    DataflowBuffer exp_cb_out(cb_out);

#if SRC_BCAST
#if HAS_ACTIVATIONS(LHS)
#error "LLK row broadcast of LHS does not support LHS activations"
#endif
    constexpr auto cb_bcast = dfb::in_a;
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_other = dfb::rhs;
#else
    constexpr auto cb_other = dfb::in_b;
#endif
    constexpr uint32_t bcast_dst_offset = 0;
    constexpr uint32_t other_dst_offset = 1;
#endif
#if SRC_BCAST_B
#if HAS_ACTIVATIONS(RHS)
#error "LLK row broadcast of RHS does not support RHS activations"
#endif
    constexpr auto cb_bcast = dfb::in_b;
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_other = dfb::lhs;
#else
    constexpr auto cb_other = dfb::in_a;
#endif
    constexpr uint32_t bcast_dst_offset = 1;
    constexpr uint32_t other_dst_offset = 0;
#endif
#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs = dfb::lhs;
#else
    constexpr auto cb_post_lhs = dfb::in_a;
#endif
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs = dfb::rhs;
#else
    constexpr auto cb_post_rhs = dfb::in_b;
#endif

    // One DataflowBuffer per DFB; the names that stand for the same DFB are references to it.
    DataflowBuffer exp_cb_in_a(dfb::in_a);
    DataflowBuffer exp_cb_in_b(dfb::in_b);
#if HAS_ACTIVATIONS(LHS)
    DataflowBuffer exp_cb_post_lhs(cb_post_lhs);
#else
    auto& exp_cb_post_lhs = exp_cb_in_a;
#endif
#if HAS_ACTIVATIONS(RHS)
    DataflowBuffer exp_cb_post_rhs(cb_post_rhs);
#else
    auto& exp_cb_post_rhs = exp_cb_in_b;
#endif
#if SRC_BCAST
    auto& exp_cb_bcast = exp_cb_in_a;
    auto& exp_cb_other = exp_cb_post_rhs;
#elif SRC_BCAST_B
    auto& exp_cb_bcast = exp_cb_in_b;
    auto& exp_cb_other = exp_cb_post_lhs;
#endif

    // SrcB stays on cb_bcast; SrcA switches to it only for unary_bcast (Wormhole MOVB2D needs it).
    constexpr auto cb_srca_home = BINARY_FPU_SRCA_FORMAT_CB;
    compute_kernel_hw_startup(cb_post_lhs, cb_out);
    reconfig_data_format_srcb(cb_post_lhs, cb_bcast);
    copy_init(cb_post_lhs);
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

#if not(HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
    BINARY_SFPU_INIT
#endif

    for (uint32_t tile_id = 0; tile_id < num_tiles; ++tile_id) {
        PREPROCESS(LHS, exp_cb_in_a, exp_cb_post_lhs, exp_cb_out, num_tiles_per_cycle);
        PREPROCESS(RHS, exp_cb_in_b, exp_cb_post_rhs, exp_cb_out, num_tiles_per_cycle);
        exp_cb_bcast.wait_front(num_tiles_per_cycle);
        exp_cb_other.wait_front(num_tiles_per_cycle);

        exp_cb_out.reserve_back(num_tiles_per_cycle);
#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
        BINARY_SFPU_INIT
#endif
        tile_regs_acquire();
        reconfig_data_format_srca(cb_srca_home, cb_bcast);
        unary_bcast_init<
            BroadcastType::ROW,
            DST_ACCUM_MODE,
            false /*exact_col_bcast*/,
            !BCAST_FLUSH_ZEROS /*keep_zero_sign*/>(cb_bcast);
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            unary_bcast<BroadcastType::ROW>(cb_bcast, i, i * 2 + bcast_dst_offset);
        }
        reconfig_data_format_srca(cb_bcast, cb_other);
        copy_init(cb_other);
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(cb_other, i, i * 2 + other_dst_offset);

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
        reconfig_data_format_srca(cb_other, cb_srca_home);

        tile_regs_wait();

        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 2, cb_out);
        }
        tile_regs_release();

        exp_cb_out.push_back(num_tiles_per_cycle);
        exp_cb_bcast.pop_front(num_tiles_per_cycle);
        exp_cb_other.pop_front(num_tiles_per_cycle);
    }
}
