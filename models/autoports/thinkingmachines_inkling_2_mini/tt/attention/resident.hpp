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
template <unsigned Bands, bool Fresh = false>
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
#if defined(INK_FUSED_EXP) || defined(INK_ROW_SCALE)
        if constexpr (!Fresh) {
            peak = peak * (0.08838834764831845f / (1u << 18));
        }
#endif
        if constexpr (!Fresh) {
            peak = max(peak, vFloat(dst_reg[160]));
        }
        // Tile 4's left face will hold the sums. Carry the new maxima
        // back to pack in its otherwise-unused adjacent face.
        dst_reg[136] = peak;
        dst_reg[137] = peak;
#ifdef INK_ROW_SOFTMAX
#ifndef INK_CONTROL_ROW
        // Hoist three constants into LRegs in the native conversion
        // path. Explicit RNE needs one of them for its low bit.
        auto scale = sfpi::abs(vFloat(Fresh ? -1.f : -0.08838834764831845f / (1u << 18)));
        auto c2 = sfpi::abs(vFloat(-0.16666505f));
#ifdef INK_NATIVE_PACK
        auto c3 = sfpi::abs(vFloat(-0.49998869f));
#else
        constexpr float c3 = 0.49998869f;
#endif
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
#ifdef INK_CONTROL_ROW
#ifdef INK_ROW_SCALE
                if constexpr (!Fresh) {
                    // Avoid FMA contraction. Restore the sign of the
                    // unscaled input after multiplying by a positive factor.
                    qk = copysgn(qk * (0.08838834764831845f / (1u << 18)), qk);
                }
#endif
                vFloat p = ink_exp_shifted(qk - peak);
#else
                vFloat p = ink_exp_probability(qk, peak, scale, c2, c3);
#endif
                mass = mass + p;
#ifdef INK_THREE_PV
                // This band's previous peak was consumed before this
                // loop. Keep its new peak and mass in DST4. Store the
                // first three high tiles in DST0..2 and low in DST5..7.
                vUInt pair = as<vUInt>(ink_probability_word(p));
                if (face < 6) {
                    dst_reg[delta + 160] = as<vFloat>(pair << 16);
                    dst_reg[delta] = as<vFloat>(pair & 0xffff0000u);
                } else {
#ifdef INK_EDGE4_PV
                    // Keep the packed tail strictly below half a BF16
                    // ulp, so the high probability also packs directly.
                    // 0x4000..0x4400 can occur only when the high term
                    // is large enough that 1..0x0401 are unused.
                    vUInt mag = pair & 0x7fffu;
                    vUInt code = (mag & 0x3fffu) + (mag >> 14);
                    vUInt sign = (pair >> 1) & 0x4000u;
                    dst_reg[delta] = as<vFloat>((pair & 0xffff0000u) | sign | code);
#else
                    dst_reg[delta] = as<vFloat>(pair);
#endif
                }
#else
                dst_reg[delta] = ink_probability_word(p);
#endif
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
template <bool Fresh = false>
inline void ink_row_peak_tile() {
#ifdef INK_CONST_EXP8
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::ink_init_exp8)));
#endif
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_row_peak, (4, Fresh), 0, VectorMode::C));
}
}  // namespace ckernel

namespace ink::attn::wide {
#ifdef INK_BIAS_TILES
// Stripe outputs 22..31 are still unused for the relative pages 0..8.
// Retile the reverse profile with one shift per query row. A 128-key
// guard on both sides implements the causal and sliding-window masks.
// At the left guard of a global visit the relative bias simply vanishes.
#if defined(TRISC_PACK) && defined(__riscv_vector)
__attribute__((noinline)) inline void bias_tiles(
    const Parameters& p, const QueryTask& t, Ordered& state, const float* projected) {
#ifdef INK_CROSS_PAGES
    // Straddled tiles need ten pages at most, including the leading page
    // on which all keys are in the future for the first one to 31 rows.
    constexpr unsigned guard = 160;
    constexpr unsigned first_slot = 22;
#else
    constexpr unsigned guard = 128;
    constexpr unsigned first_slot = 23;
#endif
    float* scratch = state.y[first_slot - 1];
    auto row = scratch + guard;
    for (unsigned j = 0; j < guard; j += lanes) {
        save(scratch + j, splat(p.full ? 0.f : -1.e30f));
        save(row + 1024 + j, splat(-1.e30f));
    }
    unsigned stop = t.last - t.first;
#ifdef INK_CROSS_PAGES
    unsigned pos = p.start + t.offset;
    unsigned last_bias = 8 + (t.last != pos / 128);
    if (stop > last_bias) {
        stop = last_bias;
    }
    for (unsigned i = 0; i < 32; ++i) {
        unsigned delta = 1023 + 128 * t.last - (pos + i);
#else
    if (stop > 8) {
        stop = 8;
    }
    unsigned offset0 = (p.start + t.offset) % 128;
    for (unsigned i = 0; i < 32; ++i) {
        unsigned delta = 1023 - (offset0 + i);
#endif
        unsigned first = delta < stop * 128 ? 0 : (delta - stop * 128) & ~15u;
        for (unsigned j = first; j < 1024; j += lanes) {
            save(row + j, read(projected + offset(i, j)));
        }
        for (unsigned s = 0; s <= stop; ++s) {
            auto source = row + delta - 128 * s;
            auto target = state.y[first_slot + s] + tile_offset(i, 0);
#pragma GCC unroll 8
            for (unsigned j = 0; j < 8; ++j) {
                save(target + face(j), read(source + j * lanes));
            }
        }
    }
}
#endif
#endif

#ifndef INK_TILE_FLOAT
// All 32 rows share a stripe. Keep four QK tiles in destination registers
// through the probability encoding. For later pages unpack broadcasts 32
// previous peaks. Pack returns 32x16 subtotals and one peak per row.
// RVV retains the original horizontal reduction order.
inline void resident_probability(
    unsigned stripe, [[maybe_unused]] unsigned state_address, [[maybe_unused]] bool fresh = false) {
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& state = *reinterpret_cast<Ordered*>(state_address);
#endif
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
#ifdef INK_FRESH_ATTN
    if (fresh) {
#ifdef INK_BIAS_TILES
        if (stripe < 9) {
            for (unsigned j = 0; j < 4; ++j) {
                sdpa_load_fp32(24, (23 + stripe) * 4 + j, j + 4);
            }
        }
#endif
        binop_with_scalar_tile_init();
        for (unsigned j = 0; j < 4; ++j) {
            mul_unary_tile(j, __builtin_bit_cast(uint32_t, 0.08838834764831845f / (1u << 18)));
        }
#ifdef INK_BIAS_TILES
        if (stripe < 9) {
            add_binary_tile_init();
            for (unsigned j = 0; j < 4; ++j) {
                add_binary_tile(j, j + 4, j);
            }
        }
#endif
        ink_scaled_exp_init();
        ink_row_peak_tile<true>();
    } else
#endif
    {
        peaks.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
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
    }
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
#ifdef INK_FRESH_ATTN
    if (fresh) {
        for (unsigned i = 0; i < 32; ++i) {
            state.mass[i][stripe] = state.new_mass[i];
        }
    } else
#endif
    {
        rescale_dense(state, stripe);
    }
#endif
    totals.pop_front(1);
}
#endif
}  // namespace ink::attn::wide
