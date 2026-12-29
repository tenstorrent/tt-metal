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
#include "api/compute/div_int32_sfpu.h"
#include "api/compute/div_int32_floor.h"
#include "api/compute/binary_remainder.h"
#include "api/compute/binary_fmod.h"
#include "api/compute/quantization.h"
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

// Process n LHS tiles against a scalar tile at index 0 in cb_post_rhs
// The DataflowBuffers are kernel_main's, by reference (each is its own type on Quasar).
template <typename PreLhsDfb, typename PostLhsDfb, typename PostRhsDfb, typename OutDfb>
FORCE_INLINE void process_sfpu_scalar_tiles(
    uint32_t n,
    PreLhsDfb& cb_pre_lhs,
    PostLhsDfb& cb_post_lhs,
    PostRhsDfb& cb_post_rhs,
    OutDfb& cb_out ISCLOSE_RT_ARG_PARAMS) {
    PREPROCESS(LHS, cb_pre_lhs, cb_post_lhs, cb_out, n);
    cb_post_lhs.wait_front(n);

    cb_out.reserve_back(n);

#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
    BINARY_SFPU_INIT;
#endif

    tile_regs_acquire();
    // Startup and preprocessing preserve the LHS-format SrcA invariant.
    copy_init(cb_post_lhs.get_id());
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_post_lhs.get_id(), i, i * 2);
    }
    reconfig_data_format_srca(cb_post_lhs.get_id(), cb_post_rhs.get_id());
    copy_init(cb_post_rhs.get_id());
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(cb_post_rhs.get_id(), 0, i * 2 + 1);  // Always use scalar at index 0
#if HAS_ACTIVATIONS(POST)
        BINARY_SFPU_INIT;
#endif
#ifdef ISCLOSE_OP
        BINARY_SFPU_OP(i * 2, i * 2 + 1, i * 2, rtol_bits, atol_bits);
#elif SCALAR_IS_LHS
        // Both operands are already loaded in DST, so the swap is purely a matter of
        // which slot the LLK reads as the left operand -- the scalar tile at i*2+1.
        BINARY_SFPU_OP(i * 2 + 1, i * 2, i * 2);
#else
        BINARY_SFPU_OP(i * 2, i * 2 + 1, i * 2);
#endif
        PROCESS_POST_ACTIVATIONS(i * 2);
    }
    reconfig_data_format_srca(cb_post_rhs.get_id(), cb_post_lhs.get_id());
    tile_regs_commit();

    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i * 2, cb_out.get_id());
    }
    tile_regs_release();

    cb_post_lhs.pop_front(n);
    cb_out.push_back(n);
}

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);
#ifdef ISCLOSE_OP
    const uint32_t rtol_bits = get_arg(args::rtol);
    const uint32_t atol_bits = get_arg(args::atol);
#endif

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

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

    PREPROCESS(RHS, cb_pre_rhs, cb_post_rhs, cb_out, 1);
    cb_post_rhs.wait_front(1);

    // Process full chunks
    uint32_t full_chunks = num_tiles / num_tiles_per_cycle;
    for (uint32_t chunk = 0; chunk < full_chunks; ++chunk) {
        process_sfpu_scalar_tiles(num_tiles_per_cycle, cb_pre_lhs, cb_post_lhs, cb_post_rhs, cb_out ISCLOSE_RT_ARG_FWD);
    }

    // Process remainder
    uint32_t remainder = num_tiles % num_tiles_per_cycle;
    if (remainder > 0) {
        process_sfpu_scalar_tiles(remainder, cb_pre_lhs, cb_post_lhs, cb_post_rhs, cb_out ISCLOSE_RT_ARG_FWD);
    }

    // Pop the scalar tile from the RHS DFB
    cb_post_rhs.pop_front(1);
}
