// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ordered_exp.hpp"
#ifdef INK_FUSED_EXP
#include "shift_exp.hpp"
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// On Blackhole a vector contains four rows of eight even (or odd)
// columns. Fold the eight faces and their two parities into one vector,
// then rotate inside each independent eight-element subvector. The
// maximum is now replicated at every column, including columns 0 and 1.
template <unsigned Bands>
inline void ink_row_peak() {
    using namespace sfpi;
#ifdef INK_ROW_SOFTMAX
#pragma GCC unroll 1
#else
#pragma GCC unroll 4
#endif
    for (unsigned band = 0; band < Bands; ++band) {
        vFloat a = dst_reg[0];
        vFloat b = dst_reg[1];
#pragma GCC unroll 8
        for (unsigned face = 1; face < 8; ++face) {
            unsigned delta = face / 2 * 32 + face % 2 * 8;
            a = max(a, vFloat(dst_reg[delta]));
            b = max(b, vFloat(dst_reg[delta + 1]));
        }
        vFloat peak = max(a, b);
#pragma GCC unroll 3
        for (unsigned n = 1; n <= 4; n *= 2) {
            vFloat r = peak;
#pragma GCC unroll 4
            for (unsigned j = 0; j < n; ++j) {
                r = subvec_shflror1(r);
            }
            peak = max(peak, r);
        }
#ifdef INK_FUSED_EXP
        peak = peak * (0.08838834764831845f / (1u << 18));
#endif
        peak = max(peak, vFloat(dst_reg[160]));
        // Tile 4's left face will hold the sums. Carry the new maxima
        // back to pack in its otherwise-unused adjacent face.
        dst_reg[136] = peak;
        dst_reg[137] = peak;
#ifdef INK_ROW_SOFTMAX
        // Hoist three constants into LRegs in the native conversion
        // path. Explicit RNE needs one of them for its low bit.
        auto scale = sfpi::abs(vFloat(-0.08838834764831845f / (1u << 18)));
        auto c2 = sfpi::abs(vFloat(-0.16666505f));
#ifdef INK_NATIVE_PACK
        auto c3 = sfpi::abs(vFloat(-0.49998869f));
#else
        constexpr float c3 = 0.49998869f;
#endif
        // One register holds eight even or odd columns for four rows.
        // The two parities fold independently in the same 16-lane order
        // as the original RVV denominator. Keep the peak and running sum
        // in SFPU registers until the last face.
#pragma GCC unroll 2
        for (unsigned parity = 0; parity < 2; ++parity) {
            vFloat mass = 0.f;
#pragma GCC unroll 8
            for (unsigned face = 0; face < 8; ++face) {
                unsigned delta = face / 2 * 32 + face % 2 * 8 + parity;
                vFloat qk = dst_reg[delta];
                vFloat p = ink_exp_probability(qk, peak, scale, c2, c3);
                mass = mass + p;
                dst_reg[delta] = ink_probability_word(p);
            }
            dst_reg[128 + parity] = mass;
        }
#else
        dst_reg[160] = peak;
        dst_reg[161] = peak;
        dst_reg[168] = peak;
        dst_reg[169] = peak;
#endif
        dst_reg++;
        dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
inline void ink_row_peak_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_row_peak, (4), 0, VectorMode::C));
}
}  // namespace ckernel

namespace ink::attn::wide {
// All 32 rows share a stripe, with at least one prior update. Keep the
// four QK tiles in destination registers until probabilities are encoded.
// Unpack broadcasts 32 prior peaks. Pack returns 32x16 subtotals plus
// one peak per row. RVV retains its original horizontal reduction order.
inline void resident_probability(unsigned stripe, [[maybe_unused]] unsigned state_address) {
    DataflowBuffer k(keys), peaks(max_a), pr(masks), totals(acc_b);
#ifdef INK_WIDE_BLOCK_K
    matmul_block_init<true>(query, keys, true, 4, 1, 4);
#else
    matmul_block_init(query, keys, true, 4, 1, 4);
#endif
    half_inputs();
    k.wait_front(16);
    tile_regs_acquire();
#ifdef INK_WIDE_BLOCK_K
    matmul_block_k<true>(query, keys, 0, 0, 0, true, 4, 1, 4, 4, 4);
#else
    for (unsigned j = 0; j < 4; ++j) {
        matmul_block(query, keys, j, j * 4, 0, true, 4, 1, 4);
    }
#endif
    k.pop_front(16);
    peaks.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& state = *reinterpret_cast<Ordered*>(state_address);
    auto column = reinterpret_cast<uint32_t*>(peaks.get_write_ptr() << 4);
    for (unsigned i = 0; i < 32; ++i) {
        auto prev = state.peak[i][stripe];
        state.prev[i] = prev;
        state.old_mass[i] = state.mass[i][stripe];
        column[tile_offset(i, 0)] = prev;
        column[tile_offset(i, 1)] = prev;
    }
#endif
    peaks.push_back(1);
    peaks.wait_front(1);
    sdpa_load_fp32<BroadcastType::COL>(max_a, 0, 5);
    peaks.pop_front(1);
#ifdef INK_ROW_SOFTMAX
    ink_scaled_exp_init();
    ink_row_peak_tile();
#else
    binop_with_scalar_tile_init();
#ifdef INK_FUSED_EXP
    ink_row_peak_tile();
    ink_scaled_exp_block();
#else
    for (unsigned j = 0; j < 4; ++j) {
        mul_unary_tile(j, __builtin_bit_cast(uint32_t, 0.08838834764831845f / (1u << 18)));
    }
    ink_row_peak_tile();
    sub_binary_tile_init();
    for (unsigned j = 0; j < 4; ++j) {
        sub_binary_tile(j, 5, j);
    }
    binop_with_scalar_tile_init();
    for (unsigned j = 0; j < 4; ++j) {
        ink_exp5_tile(j);
    }
#endif
    ink_accumulate_probability_tile<0>();
    ink_accumulate_probability_tile<1>();
    ink_accumulate_probability_tile<2>();
    ink_accumulate_probability_tile<3>();
#endif
    tile_regs_commit();
    pr.reserve_back(4);
    totals.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(masks);
    for (unsigned j = 0; j < 4; ++j) {
        pack_tile(j, masks);
    }
    pack_reconfig_data_format(acc_b);
    pack_tile(4, acc_b);
    tile_regs_release();
    pr.push_back(4);
    totals.push_back(1);
    totals.wait_front(1);
    auto address = totals.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto x = reinterpret_cast<const uint32_t*>(address);
    for (unsigned i = 0; i < 32; ++i) {
        auto peak = x[tile_offset(i, 1)];
        state.next[i] = peak;
        state.peak[i][stripe] = peak;
        state.new_mass[i] = scalar_bits(query_sum(read(reinterpret_cast<const float*>(x + tile_offset(i, 0)))));
    }
    rescale_dense(state, stripe);
#endif
    totals.pop_front(1);
}
}  // namespace ink::attn::wide
