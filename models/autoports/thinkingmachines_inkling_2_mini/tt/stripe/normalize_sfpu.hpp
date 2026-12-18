// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/reconfig_data_format.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
sfpi_inline sfpi::vFloat controller_bf16(sfpi::vFloat value) {
    // Blackhole convert<..., Nearest> breaks ties away from zero.
    // Keep the same ties-to-even bias as the vector narrowing shift.
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(value);
    sfpi::vUInt odd = (bits >> 16) & 1u;
    sfpi::vUInt word = (bits + 0x7fffu + odd) & 0xffff0000u;
    return sfpi::as<sfpi::vFloat>(word);
}
template <unsigned Tile>
inline void controller_normalize() {
    constexpr unsigned scale = (2 - Tile) * 32 + 16;
#pragma GCC unroll 8
    for (unsigned j = 0; j < 8; ++j) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat inv = sfpi::dst_reg[scale];
        // Inverse RMS is positive. Materialize the FP32 product before
        // subtracting the rounded term, as in the vector decomposition.
        sfpi::vFloat y = sfpi::copysgn(x * inv, x);
        sfpi::vFloat high = controller_bf16(y);
        sfpi::vFloat low = controller_bf16(y - high);
        sfpi::dst_reg[0] = high;
        sfpi::dst_reg[16] = low;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <unsigned Tile>
inline void controller_normalize_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, controller_normalize, (Tile), Tile, VectorMode::R));
}
}  // namespace ckernel

namespace ink::stripe {
static __attribute__((noinline)) void normalize_tiled() {
    using namespace ckernel;
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, DEFAULT_TENSOR_SHAPE>;
    const auto& cb = get_local_cb_interface(11);
    const auto base = cb.fifo_rd_ptr - 1;
    pack_reconfig_data_format(13);
    // Load all 32 bits without changing CB11's format for the gate stage.
    ckernel::experimental::reconfig_data_format_srca(Operand(base));
    ckernel::experimental::unary_bcast_init<BroadcastType::NONE>(Operand(base));
    binop_with_scalar_tile_init();
    for (unsigned z = 0; z < 2; ++z) {
        tile_regs_acquire();
        for (unsigned t = 0; t < 3; ++t) {
            const Operand src(base + (3 * z + t) * cb.fifo_page_size);
            ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(src, t);
        }
        controller_normalize_tile<0>();
        controller_normalize_tile<1>();
        controller_normalize_tile<2>();
        tile_regs_commit();
        tile_regs_wait();
        for (unsigned t = 0; t < 3; ++t) {
            pack_tile(t, 13);
        }
        tile_regs_release();
    }
    reconfig_data_format_srca(11);
}
}  // namespace ink::stripe
