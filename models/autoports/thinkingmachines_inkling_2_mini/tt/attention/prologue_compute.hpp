// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/residual.hpp"
#include "shape.hpp"
#if defined(INKLING_FP16_KV) && (!defined(INK_PAIRED_ATTN) || defined(INK_FLOAT_ATTN))
#include "half.hpp"
#endif

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
using namespace ink::rv;
#if !defined(INKLING_FP16_KV) || (defined(INK_PAIRED_ATTN) && !defined(INK_FLOAT_ATTN))
constexpr float qk_scale = 0.08838834764831845f;
#endif
// The ring carries only three raw projected rows. It never enters
// matmul directly. An E6M9 normal spans [2^-30, 2^33) before clipping.
// Ties round to even, tiny values become signed zero.
inline void store_history(HistoryElement* dst, Vec x) {
#ifdef INK_FLOAT_RING
    save(dst, x);
#elif defined(INK_PRECISE_HISTORY)
    constexpr unsigned bias = 96u << 23;
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(x);
    auto mag = __riscv_vand_vx_u32m4(bits, 0x7fffffff, lanes);
    auto tiny = __riscv_vmsltu_vx_u32m4_b8(mag, bias + (1u << 23), lanes);
    mag = __riscv_vmerge_vxm_u32m4(mag, bias, tiny, lanes);
    auto lsb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(mag, 14, lanes), 1, lanes);
    auto r = __riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(mag, 8191u - bias, lanes), lsb, lanes);
    r = __riscv_vminu_vx_u32m4(r, 0x7fffu << 14, lanes);
    auto sign = __riscv_vand_vx_u16m2(__riscv_vnsrl_wx_u16m2(bits, 16, lanes), 0x8000, lanes);
    __riscv_vse16_v_u16m2(dst, __riscv_vor_vv_u16m2(__riscv_vnsrl_wx_u16m2(r, 14, lanes), sign, lanes), lanes);
#else
    bf16_store(dst, x);
#endif
}
inline Vec load_history(const HistoryElement* src) {
#ifdef INK_FLOAT_RING
    return read(src);
#elif defined(INK_PRECISE_HISTORY)
    auto x = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(src, lanes), lanes);
    auto sign = __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(x, 0x8000, lanes), 16, lanes);
    auto mag = __riscv_vand_vx_u32m4(x, 0x7fff, lanes);
    auto y = __riscv_vadd_vx_u32m4(__riscv_vsll_vx_u32m4(mag, 14, lanes), 96u << 23, lanes);
    auto zero = __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes);
    y = __riscv_vmerge_vxm_u32m4(y, 0, zero, lanes);
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vv_u32m4(y, sign, lanes));
#else
    return bf16_load(src);
#endif
}
inline Vec context_inverse(Vec den) {
    auto inv = reciprocal(den);
#if defined(INKLING_FP16_KV) && (!defined(INK_PAIRED_ATTN) || defined(INK_FLOAT_ATTN))
    inv = mul(inv, splat(pv_scale));
#endif
    return inv;
}
#ifdef INK_PAIRED_ATTN
inline void store_pair(uint16_t* high, uint16_t* low, Vec x) {
    bf16_store(high, x);
    bf16_store(low, sub(x, bf16_load(high)));
}
#endif
inline void store_probability(uint16_t* dst, Vec p) {
#ifdef INK_FLOAT_ATTN
    store_half_pair<false, true>(dst, dst + 4 * head_elements, p);
#elif defined(INK_PAIRED_ATTN)
    store_pair(dst, dst + 4096, p);
#elif defined(INKLING_FP16_KV)
    half_store<false, true>(dst, p);
#else
    bf16_store(dst, p);
#endif
}
inline void store_page_probability(
    uint16_t* dst,
    Vec p,
    [[maybe_unused]] unsigned j,
    [[maybe_unused]] unsigned first,
    [[maybe_unused]] unsigned last) {
#ifdef INK_PAIRED_ATTN
    // The polynomial lower bound at exp(-80) is representable in BF16.
    // Explicitly zero the numerator outside the live key interval.
    if (j < first || j + lanes > last) {
        auto index = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(lanes), j, lanes);
        auto inside = __riscv_vmsltu_vx_u32m4_b8(__riscv_vsub_vx_u32m4(index, first, lanes), last - first, lanes);
        p = __riscv_vmerge_vvm_f32m4(splat(0), p, inside, lanes);
    }
#endif
    store_probability(dst, p);
}
inline void store_query(uint16_t* dst, Vec q) {
#ifdef INK_FLOAT_ATTN
    store_half_pair<false>(dst, dst + 4096, q);
#elif defined(INK_PAIRED_ATTN)
    store_pair(dst, dst + 4096, q);
#elif defined(INKLING_FP16_KV)
    half_store<false>(dst, q);
#else
    bf16_store(dst, q);
#endif
}

inline Vec attention_exp(Vec x) {
#ifdef INKLING_POLY_EXP
    // For x in [-80,0] the FP32 spacing around 1.5 * 2^23 is one.
    // RNE produces the nearest integral log2 exponent in the low bits.
    x = __riscv_vfmax_vv_f32m4(x, splat(-80.f), lanes);
    auto shift = splat(12582912.f);
    auto rounded = madd(x, splat(1.44269504089f), shift);
    auto r = madd(sub(rounded, shift), splat(-0.69314718056f), x);
    auto exponent = __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(rounded), 23, lanes);
#ifdef INK_FLOAT_ATTN
    // Correct the difference between ln(2) and its FP32 rounding.
    // The Taylor remainder on [-ln(2)/2,ln(2)/2] is below 3e-10.
    r = madd(sub(rounded, shift), splat(1.904654299957768e-9f), r);
    auto p = madd(r, splat(1.f / 40320), splat(1.f / 5040));
    p = madd(p, r, splat(1.f / 720));
    p = madd(p, r, splat(1.f / 120));
    p = madd(p, r, splat(1.f / 24));
    p = madd(p, r, splat(1.f / 6));
    p = madd(p, r, splat(0.5f));
#else
    // Degree-five Chebyshev interpolant on [-ln(2)/2,ln(2)/2], with
    // constant and linear terms fixed to one to make exp(0) exact.
    Vec p = madd(r, splat(0.00836915f), splat(0.04191751f));
    p = madd(p, r, splat(0.16666505f));
    p = madd(p, r, splat(0.49998869f));
#endif
    p = madd(p, r, splat(1.f));
    p = madd(p, r, splat(1.f));
    return __riscv_vreinterpret_v_u32m4_f32m4(
        __riscv_vadd_vv_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(p), exponent, lanes));
#else
    return exp_negative(x);
#endif
}

inline Vec gate(Vec x) {
    auto z = attention_exp(__riscv_vfneg_v_f32m4(__riscv_vfabs_v_f32m4(x, lanes), lanes));
    auto numerator = __riscv_vmerge_vvm_f32m4(splat(1), z, __riscv_vmflt_vv_f32m4_b8(x, splat(0), lanes), lanes);
    return mul(numerator, reciprocal(add(splat(1), z)));
}

inline void transform(Inputs& a, Output& result, unsigned i, unsigned worker, bool full, bool contiguous) {
    const bool relative = worker >= 6 && worker < 12;
    const unsigned width = relative ? 16 : 128;
    const unsigned pos = a.positions[i];
    result.positions[i] = pos;
    result.pages[i] = (worker >= 12 && worker < 16 && pos != UINT32_MAX) ? a.pages[i][(pos / 128) % 16] : 0;
    if (worker >= 16) {
        for (unsigned j = 0; j < width; j += lanes) {
            auto g = gate(read(a.x[i] + j));
#ifdef INK_FLOAT_ATTN
            // Carry the full gate bits over the two existing NoC reads.
            auto bits = __riscv_vreinterpret_v_f32m4_u32m4(g);
            __riscv_vse16_v_u16m2(result.y[i] + j, __riscv_vnsrl_wx_u16m2(bits, 16, lanes), lanes);
            __riscv_vse16_v_u16m2(result.gate_low[i] + j, __riscv_vnsrl_wx_u16m2(bits, 0, lanes), lanes);
#else
            bf16_store(result.y[i] + j, g);
#ifdef INKLING_LOW_GATE
            // Gate owners have no convolution history. Reuse that row for the low term.
            bf16_store(result.gate_low[i] + j, sub(g, bf16_load(result.y[i] + j)));
#endif
#endif
        }
        return;
    }
    Vec squares = splat(0);
    for (unsigned j = 0; j < width; j += lanes) {
        Vec x = read(a.x[i] + j);
        if (worker >= 12) {
            store_history(result.raw[i] + j, x);
#ifdef INK_PRECISE_HISTORY
            // Keep the identity term in FP32. The supplied static taps
            // contain only the actual learned convolution coefficients.
            Vec conv = x;
#else
            Vec conv = splat(0);
#endif
            // Keep one lag live at a time. Unrolling spills the vector norm accumulator to the pack stack.
#pragma GCC unroll 1
            for (unsigned lag = 0; lag < 4; ++lag) {
                Vec c = bf16_load(a.scale[lag] + j);
                if (full) {
                    c = add(c, lane(read(a.dynamic[i]), (worker % 2) * 4 + lag));
                }
                Vec h =
                    lag == 0
                        ? x
                        : load_history(contiguous && lag <= i ? result.raw[i - lag] + j : a.history[i][lag - 1] + j);
                conv = madd(h, c, conv);
            }
            x = mul(conv, full ? splat(1.f / 3) : splat(0.4472135955f));
        } else {
            x = mul(x, bf16_load(a.scale[0] + j));
        }
        squares = madd(x, x, squares);
        save(a.x[i] + j, x);
    }
    auto ss = sum(squares);
    Vec gain;
    if (worker >= 14) {
        gain = rinv(madd(ss, splat(1.f / 128), splat(1.e-6f)));
    } else {
        auto ratio = mul(ss, relative ? splat(1.f / 64) : splat(1.f / 512));
        gain = rinv(__riscv_vfmax_vv_f32m4(ratio, splat(1), lanes));
        if (full && worker < 12) {
            auto tau = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(a.tau[i], lanes));
            gain = mul(gain, tau);
        }
    }
    for (unsigned j = 0; j < width; j += lanes) {
        auto y = mul(read(a.x[i] + j), gain);
#ifdef INK_PAIRED_ATTN
        if (!relative) {
#ifdef INK_FLOAT_ATTN
            if (worker >= 12) {
#ifdef INK_WIDE_CACHE_ROWS
                // Group consecutive K or V positions by column.
                // Match the destination face offset for aligned DMA.
                const unsigned col = j / 16;
                const unsigned bank = 2 * col + pos % 16 / 8;
                auto high = result.y[bank] + pos % 8 * 16;
#ifdef INK_BYTE_KV
                auto low = result.low[col] + pos % 16 * 8;
#else
                auto low = result.low[bank] + pos % 8 * 16;
#endif
                store_half_pair<true>(high, low, y);
#else
                store_half_pair<true>(result.y[i] + j, result.low[i] + j, y);
#endif
            } else {
                store_half_pair<false>(result.y[i] + j, result.low[i] + j, y);
            }
#else
            store_pair(result.y[i] + j, result.low[i] + j, y);
#endif
            continue;
        }
#elif defined(INKLING_FP16_KV)
        if (worker >= 12) {
            half_store<true>(result.y[i] + j, y);
        } else if (!relative) {
            store_query(result.y[i] + j, y);
        } else
#endif
        {
            bf16_store(result.y[i] + j, y);
#ifdef INK_LOW_REL
            if (relative) {
                bf16_store(result.y[i] + 16, sub(y, bf16_load(result.y[i])));
            }
#endif
        }
    }
}
#endif

inline void prologue_compute(unsigned worker, unsigned batch, bool full, bool contiguous = false) {
    if (worker >= ProloguePlan::count) {
        return;
    }
    DataflowBuffer src(input_cb), dst(result_cb);
    src.wait_front(input_tiles);
    dst.reserve_back(result_tiles);
    uint32_t addr = src.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& a = *reinterpret_cast<Inputs*>(addr);
    auto& y = *reinterpret_cast<Output*>(dst.get_write_ptr() << 4);
    ProloguePlan plan(worker, batch, contiguous);
    for (unsigned u = plan.first; u < plan.last; ++u) {
        transform(a, y, u, plan.role, full, contiguous);
    }
#ifdef INKLING_PROLOGUE_GROUPS
    // Each reducer obtains its whole position vector from the first gate owner.
    if (worker >= 16 && worker < 22) {
        for (unsigned u = plan.last; u < batch; ++u) {
            y.positions[u] = a.positions[u];
        }
    }
#endif
#endif
    dst.push_back(result_tiles);
    src.pop_front(input_tiles);
}
}  // namespace ink::attn
