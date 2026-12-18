// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <unsigned Tile>
inline void ink_rescale_pv() {
#ifdef INK_TWIN_PV
    constexpr unsigned prior = (4 - Tile) * 32;
#else
    constexpr unsigned prior = (6 - Tile) * 32;
#endif
    constexpr unsigned gain = (7 - Tile) * 32;
#pragma GCC unroll 8
    for (unsigned i = 0; i < 8; ++i) {
        sfpi::vFloat p = sfpi::dst_reg[prior];
        sfpi::vFloat g = sfpi::dst_reg[gain];
        sfpi::vFloat value = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = p * g + value;
#ifdef INK_TWIN_PV
        sfpi::vFloat p1 = sfpi::dst_reg[prior + 32];
        sfpi::vFloat value1 = sfpi::dst_reg[32];
        sfpi::dst_reg[32] = p1 * g + value1;
#endif
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <unsigned Tile>
inline void ink_rescale_pv_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_rescale_pv, (Tile), Tile, VectorMode::RC));
}
}  // namespace ckernel

namespace ink::attn::wide {
// CB24 holds 32 tiled accumulators while pack owns its entire allocation.
// The previous visit to this stripe precedes 31 other PV writes.
template <unsigned Tile>
inline void update_stripe(unsigned start) {
#ifdef INK_TWIN_PV
    // The four new PV tiles occupy DST 0..3, with row factors in 7.
    // Stage two previous tiles per unary copy setup in DST 4..5.
    static_assert(Tile == 0 || Tile == 2);
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, ckernel::DEFAULT_TENSOR_SHAPE>;
    const auto& cb = get_local_cb_interface(24);
    const auto src = cb.fifo_rd_ptr - 1 + cb.fifo_page_size * (start + Tile);
    const Operand first(src);
    ckernel::experimental::reconfig_data_format_srca(first);
    ckernel::experimental::unary_bcast_init<BroadcastType::NONE>(first);
    ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(first, 4);
    ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(Operand(src + cb.fifo_page_size), 5);
    reconfig_data_format_srca(24);
#else
    sdpa_load_fp32(24, start + Tile, 6);
#endif
    binop_with_scalar_tile_init();
    ink_rescale_pv_tile<Tile>();
}
inline void ordered_pv(unsigned distance) {
    unsigned start = (distance % 32) * 4;
    DataflowBuffer value(values), prior(max_a);
#ifdef INK_WIDE_BLOCK_K
    matmul_block_init<true>(masks, values, false, 4, 1, 4);
#else
    matmul_block_init(masks, values, false, 4, 1, 4);
#endif
    half_inputs();
    pack_reconfig_data_format(24);
    value.wait_front(16);
    tile_regs_acquire();
#ifdef INK_WIDE_BLOCK_K
    matmul_block_k<true>(masks, values, 0, 0, 0, false, 4, 1, 4, 4, 4);
#else
    for (unsigned k = 0; k < 4; ++k) {
        matmul_block(masks, values, k, k * 4, 0, false, 4, 1, 4);
    }
#endif
    value.pop_front(16);
    bool stable = false;
    if (distance >= 32) {
        prior.wait_front(1);
#ifdef INK_STABLE_PV
        // The three TRISCs must take the same branch. A scale of 1 on
        // every row reduces the update to one FP32 add per element.
        stable = read_tile_value(max_a, 0, 2) == 0;
#endif
        if (!stable) {
            sdpa_load_fp32<BroadcastType::COL>(max_a, 0, 7);
        }
        prior.pop_front(1);
        if (!stable) {
            update_stripe<0>(start);
#ifndef INK_TWIN_PV
            update_stripe<1>(start);
#endif
            update_stripe<2>(start);
#ifndef INK_TWIN_PV
            update_stripe<3>(start);
#endif
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    if (stable) {
        pack_reconfig_l1_acc(1);
    }
    for (unsigned j = 0; j < 4; ++j) {
        pack_tile<true>(j, 24, start + j);
    }
    if (stable) {
        pack_reconfig_l1_acc(0);
    }
    tile_regs_release();
}
}  // namespace ink::attn::wide
