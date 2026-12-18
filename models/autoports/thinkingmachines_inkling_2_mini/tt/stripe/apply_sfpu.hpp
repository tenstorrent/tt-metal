// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "normalize_sfpu.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <unsigned Tile, unsigned Phase>
inline void controller_apply() {
    // In each phase DST3 supplies a single FP32 tile from CB11.
    constexpr unsigned delta = (3 - Tile) * 32;
#pragma GCC unroll 8
    for (unsigned j = 0; j < 8; ++j) {
        sfpi::vFloat x = sfpi::dst_reg[delta];
        if constexpr (Phase == 1) {
            // Keep the prior mixture underneath the activated gain.
            sfpi::dst_reg[16] = x;
        } else {
            sfpi::vFloat gate = sfpi::dst_reg[0];
            if constexpr (Phase == 0) {
                sfpi::dst_reg[0] = (1.f - gate) * x;
            } else {
                sfpi::vFloat prior = sfpi::dst_reg[16];
                sfpi::dst_reg[0] = gate * prior + x;
            }
        }
        sfpi::dst_reg++;
    }
}
template <unsigned N>
inline void controller_squares() {
#pragma GCC unroll 8
    for (unsigned j = 0; j < N; ++j) {
        sfpi::vFloat sum = 0.0f;
#pragma GCC unroll 6
        for (unsigned k = 0; k < 6; ++k) {
            sfpi::vFloat y = sfpi::dst_reg[k / 2 * 32 + k % 2 * 8];
            sum = y * y + sum;
        }
        sfpi::dst_reg[16] = sum;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <unsigned Tile, unsigned Phase>
inline void controller_apply_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, controller_apply, (Tile, Phase), Tile, VectorMode::R));
}
inline void controller_square_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, controller_squares, (8), 0, VectorMode::RC_custom));
}
}  // namespace ckernel

namespace ink::stripe {
template <unsigned Tile>
inline void apply_tile(unsigned base, unsigned page, bool second) {
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, ckernel::DEFAULT_TENSOR_SHAPE>;
    if (second) {
        const Operand prior(base + (Tile + 3) * page);
        ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(prior, 3);
        ckernel::controller_apply_tile<Tile, 1>();
    }
    // On the first half the reserved page still holds the current mixture.
    // On the second half this page contains the published carry instead.
    const Operand x(base + Tile * page);
    ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(x, 3);
    if (second) {
        ckernel::controller_apply_tile<Tile, 2>();
    } else {
        ckernel::controller_apply_tile<Tile, 0>();
    }
}
static __attribute__((noinline)) void apply_tiled(bool second) {
    using namespace ckernel;
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, DEFAULT_TENSOR_SHAPE>;
    const auto& cb = get_local_cb_interface(11);
    const auto base = cb.fifo_rd_ptr - 1;
    ckernel::experimental::reconfig_data_format_srca(Operand(base));
    ckernel::experimental::unary_bcast_init<BroadcastType::NONE>(Operand(base));
    binop_with_scalar_tile_init();
    apply_tile<0>(base, cb.fifo_page_size, second);
    apply_tile<1>(base, cb.fifo_page_size, second);
    apply_tile<2>(base, cb.fifo_page_size, second);
    if (second) {
        controller_square_tile();
    }
    reconfig_data_format_srca(11);
}
}  // namespace ink::stripe
