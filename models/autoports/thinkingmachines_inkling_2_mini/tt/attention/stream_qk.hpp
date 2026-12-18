// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/experimental/2_0/bcast.h"
#include "ordered_exp.hpp"
#include "shift_exp.hpp"

#if !defined(INKLING_FIXED_SPLITS) || !defined(INKLING_FP16_KV) || !defined(INKLING_POLY_EXP) || \
    !defined(INKLING_PIPELINED_QK) || defined(INK_PAIRED_ATTN)
#error "Streamed global QK requires fixed unpaired half attention and polynomial probabilities"
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <unsigned Slot>
inline void ink_seed_peak() {
    sfpi::l_reg[sfpi::LRegs::LReg7] = sfpi::vFloat(sfpi::dst_reg[Slot]);
}

// A single KV owner needs just three rows of each score tile. The first
// vector pair covers four rows, with even and odd columns held separately.
// Unused rows 4..7 return denominator terms, and rows 8..11 return maxima.
template <bool Burst>
inline void ink_stream_probability() {
    using namespace sfpi;
    vFloat previous = l_reg[LRegs::LReg7];
    vFloat a = dst_reg[0], b = dst_reg[1];
#pragma GCC unroll 8
    for (unsigned f = 1; f < 8; ++f) {
        unsigned addr = f / 2 * 32 + f % 2 * 8;
        a = max(a, vFloat(dst_reg[addr]));
        b = max(b, vFloat(dst_reg[addr + 1]));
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
    peak = max(peak * (0.08838834764831845f / (1u << 18)), previous);
    dst_reg[4] = peak;
#pragma GCC unroll 2
    for (unsigned parity = 0; parity < 2; ++parity) {
        vFloat mass = 0.f;
#pragma GCC unroll 8
        for (unsigned f = 0; f < 8; ++f) {
            unsigned tile = Burst ? ink::attn::burst::score(f / 2) : f / 2;
            unsigned addr = tile * 32 + f % 2 * 8 + parity;
            vFloat p = ink_exp_probability(vFloat(dst_reg[addr]), peak);
            mass = mass + p;
            dst_reg[addr] = ink_probability_word(p);
        }
        dst_reg[2 + parity] = mass;
    }
    l_reg[LRegs::LReg7] = peak;
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
inline void ink_seed_tile() {
    ink_scaled_exp_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_seed_peak, (0), 0, VectorMode::RC_custom));
}
template <bool Burst>
inline void ink_stream_tile() {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_stream_probability, (Burst), 0, VectorMode::RC_custom));
}
}  // namespace ckernel

namespace ink::attn {
// Seed LReg7 exactly once from the newest page, which may have a causal
// mask and relative bias. Subsequent pages are at least 4096 tokens old.
// Only QK and PV matmuls intervene between uses of this register.
inline void seed_stream([[maybe_unused]] unsigned source) {
    DataflowBuffer scratch(27);
    scratch.reserve_back(4);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& state = *reinterpret_cast<PartialSet*>(source);
    auto dst = reinterpret_cast<float*>(scratch.get_write_ptr() << 4);
    for (unsigned h = 0; h < 3; ++h) {
        save(dst + tile_offset(h, 0), read(state.h[h].maximum));
    }
#endif
    scratch.push_back(4);
    scratch.wait_front(4);
    tile_regs_acquire();
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, ckernel::DEFAULT_TENSOR_SHAPE>;
    const Operand src(get_local_cb_interface(27).fifo_rd_ptr - 1);
    ckernel::experimental::reconfig_data_format_srca(src);
    ckernel::experimental::unary_bcast_init<BroadcastType::NONE>(src);
    ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(src, 0);
    reconfig_data_format_srca(27);
    ink_seed_tile();
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
    scratch.pop_front(4);
}
inline void stream_probability([[maybe_unused]] unsigned source) {
    DataflowBuffer k(21), probability(25), totals(27);
    constexpr bool burst_tiles = burst::keys(true);
    matmul_block_init<true>(18, 21, true, 4, 1, 4);
    half_inputs();
    k.wait_front(16);
    tile_regs_acquire();
    matmul_block_k<true>(18, 21, 0, 0, 0, true, 4, 1, 4, 4, 4);
    k.pop_front(16);
    clock_mark(4);
    ink_stream_tile<burst_tiles>();
    tile_regs_commit();
    probability.reserve_back(4);
    totals.reserve_back(4);
    tile_regs_wait();
    pack_reconfig_data_format(25);
    for (unsigned j = 0; j < 4; ++j) {
        pack_tile(burst_tiles ? burst::score(j) : j, 25);
    }
    pack_reconfig_data_format(27);
    pack_tile(0, 27);
    tile_regs_release();
    probability.push_back(4);
    totals.push_back(4);
    totals.wait_front(4);
    auto addr = totals.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& state = *reinterpret_cast<PartialSet*>(source);
    auto src = reinterpret_cast<const float*>(addr);
    for (unsigned h = 0; h < 3; ++h) {
        auto& row = state.h[h];
        auto peak = read(src + tile_offset(h + 8, 0));
        auto m = lane(peak, 0);
        auto factor = attention_exp(sub(read(row.maximum), m));
        auto mass = sum(read(src + tile_offset(h + 4, 0)));
        save(row.maximum, m);
        save(row.denominator, madd(read(row.denominator), factor, mass));
        save(state.rescale[h], factor);
    }
#endif
    totals.pop_front(4);
    clock_mark(5);
}
}  // namespace ink::attn
