// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/residual.hpp"
#include "shape.hpp"
#ifdef INKLING_FP16_KV
#include "half.hpp"
#endif

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
using namespace ink::rv;
#ifndef INKLING_FP16_KV
constexpr float qk_scale = 0.08838834764831845f;
#endif
inline Vec context_inverse(Vec den) {
    auto inv = reciprocal(den);
#ifdef INKLING_FP16_KV
    inv = mul(inv, splat(pv_scale));
#endif
    return inv;
}
inline void store_probability(uint16_t* dst, Vec p) {
#ifdef INKLING_FP16_KV
    half_store<false, true>(dst, p);
#else
    bf16_store(dst, p);
#endif
}
inline void store_query(uint16_t* dst, Vec q) {
#ifdef INKLING_FP16_KV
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
    // Degree-five Chebyshev interpolant on [-ln(2)/2,ln(2)/2], with
    // constant and linear terms fixed to one to make exp(0) exact.
    Vec p = madd(r, splat(0.00836915f), splat(0.04191751f));
    p = madd(p, r, splat(0.16666505f));
    p = madd(p, r, splat(0.49998869f));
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
            bf16_store(result.y[i] + j, g);
#ifdef INKLING_LOW_GATE
            // Gate owners have no convolution history. Reuse that row for the low term.
            bf16_store(result.raw[i] + j, sub(g, bf16_load(result.y[i] + j)));
#endif
        }
        return;
    }
    Vec squares = splat(0);
    for (unsigned j = 0; j < width; j += lanes) {
        Vec x = read(a.x[i] + j);
        if (worker >= 12) {
            bf16_store(result.raw[i] + j, x);
            Vec conv = splat(0);
            // Keep one lag live at a time. Unrolling spills the vector norm accumulator to the pack stack.
#pragma GCC unroll 1
            for (unsigned lag = 0; lag < 4; ++lag) {
                Vec c = bf16_load(a.scale[lag] + j);
                if (full) {
                    c = add(c, lane(read(a.dynamic[i]), (worker % 2) * 4 + lag));
                }
                Vec h = lag == 0
                            ? x
                            : bf16_load(contiguous && lag <= i ? result.raw[i - lag] + j : a.history[i][lag - 1] + j);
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
#ifdef INKLING_FP16_KV
        if (worker >= 12) {
            half_store<true>(result.y[i] + j, y);
        } else if (!relative) {
            store_query(result.y[i] + j, y);
        } else
#endif
        {
            bf16_store(result.y[i] + j, y);
        }
    }
}
#endif

inline void prologue_compute(unsigned worker, unsigned batch, bool full, bool contiguous = false) {
    if (worker >= ProloguePlan::count) {
        return;
    }
    DataflowBuffer src(input_cb), dst(result_cb);
    src.wait_front(6);
    dst.reserve_back(5);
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
    dst.push_back(5);
    src.pop_front(6);
}
}  // namespace ink::attn
