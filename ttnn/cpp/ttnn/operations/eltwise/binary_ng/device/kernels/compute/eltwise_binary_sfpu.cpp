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
#include "eltwise_utils_common.hpp"
#include "eltwise_utils_sfpu.hpp"

// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar).
template <typename PreLhsDfb, typename PostLhsDfb, typename PreRhsDfb, typename PostRhsDfb, typename OutDfb>
ALWI void process_tile(
    PreLhsDfb& cb_pre_lhs,
    PostLhsDfb& cb_post_lhs,
    PreRhsDfb& cb_pre_rhs,
    PostRhsDfb& cb_post_rhs,
    OutDfb& cb_out,
    uint32_t freq,
    uint32_t tile_start,
    uint32_t num_tiles_per_cycle ISCLOSE_RT_ARG_PARAMS) {
    using namespace ckernel;

#if BCAST_INPUT
#define CB_PRE_BCAST cb_pre_rhs
#define CB_PRE_OTHER cb_pre_lhs
    auto& cb_post_bcast = cb_post_rhs;
    auto& cb_post_other = cb_post_lhs;
#else
#define CB_PRE_BCAST cb_pre_lhs
#define CB_PRE_OTHER cb_pre_rhs
    auto& cb_post_bcast = cb_post_lhs;
    auto& cb_post_other = cb_post_rhs;
#endif

    PREPROCESS(BCAST_OP, CB_PRE_BCAST, cb_post_bcast, cb_out, num_tiles_per_cycle);
    cb_post_bcast.wait_front(num_tiles_per_cycle);

    for (uint32_t j = tile_start; j < freq; ++j) {
        PREPROCESS(OTHER_OP, CB_PRE_OTHER, cb_post_other, cb_out, num_tiles_per_cycle);
        cb_post_other.wait_front(num_tiles_per_cycle);

        cb_out.reserve_back(num_tiles_per_cycle);

#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
        BINARY_SFPU_INIT
#endif
        tile_regs_acquire();
        // Startup and preprocessing preserve the LHS-format SrcA invariant.
        copy_init(cb_post_lhs.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(cb_post_lhs.get_id(), i, i * 2);
        }
        reconfig_data_format_srca(cb_post_lhs.get_id(), cb_post_rhs.get_id());
        copy_init(cb_post_rhs.get_id());
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            copy_tile(cb_post_rhs.get_id(), i, i * 2 + 1);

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
        reconfig_data_format_srca(cb_post_rhs.get_id(), cb_post_lhs.get_id());
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t i = 0; i < num_tiles_per_cycle; ++i) {
            pack_tile(i * 2, cb_out.get_id());
        }
        tile_regs_release();

        cb_out.push_back(num_tiles_per_cycle);
        cb_post_other.pop_front(num_tiles_per_cycle);
    }
    cb_post_bcast.pop_front(num_tiles_per_cycle);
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

    constexpr auto cb_pre_lhs_id = dfb::in_a;
    constexpr auto cb_pre_rhs_id = dfb::in_b;
    constexpr auto cb_out_id = dfb::out;

#if HAS_ACTIVATIONS(LHS)
    constexpr auto cb_post_lhs_id = dfb::lhs;
#else
    constexpr auto cb_post_lhs_id = cb_pre_lhs_id;
#endif
    static_assert(
        static_cast<uint32_t>(cb_post_lhs_id) == static_cast<uint32_t>(BINARY_PHYSICAL_LHS_FORMAT_CB),
        "binary_ng: SFPU SrcA startup operand disagrees with the preprocessing restore reference");
#if HAS_ACTIVATIONS(RHS)
    constexpr auto cb_post_rhs_id = dfb::rhs;
#else
    constexpr auto cb_post_rhs_id = cb_pre_rhs_id;
#endif

    DataflowBuffer cb_pre_lhs(cb_pre_lhs_id);
    DataflowBuffer cb_pre_rhs(cb_pre_rhs_id);
    DataflowBuffer cb_out(cb_out_id);
#if HAS_ACTIVATIONS(LHS)
    DataflowBuffer cb_post_lhs(cb_post_lhs_id);
#else
    auto& cb_post_lhs = cb_pre_lhs;
#endif
#if HAS_ACTIVATIONS(RHS)
    DataflowBuffer cb_post_rhs(cb_post_rhs_id);
#else
    auto& cb_post_rhs = cb_pre_rhs;
#endif

    compute_kernel_hw_startup(cb_post_lhs_id, cb_out_id);
    copy_init(cb_post_lhs_id);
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
            cb_pre_lhs,
            cb_post_lhs,
            cb_pre_rhs,
            cb_post_rhs,
            cb_out,
            tile_freq,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }

    if (remaining_iterations > 0) {
        process_tile(
            cb_pre_lhs,
            cb_post_lhs,
            cb_pre_rhs,
            cb_post_rhs,
            cb_out,
            remaining_iterations,
            tile_start,
            num_tiles_per_cycle ISCLOSE_RT_ARG_FWD);
    }
}
