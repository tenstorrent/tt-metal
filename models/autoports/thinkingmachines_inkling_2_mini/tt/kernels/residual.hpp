// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"

#if defined(TRISC_PACK) && defined(__riscv_vector)
#include <riscv_vector.h>

namespace ink::rv {
constexpr unsigned hidden = 2304;
// A Blackhole pack RISC has VLEN=128. Avoid scalar float operations on this ISA.
using Vec = vfloat32m4_t;
constexpr unsigned lanes = 16;

inline Vec splat(float c) {
    uint32_t bits = __builtin_bit_cast(uint32_t, c);
    asm volatile("" : "+r"(bits));
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(bits, lanes));
}
inline Vec mul(Vec a, Vec b) { return __riscv_vfmul_vv_f32m4(a, b, lanes); }
inline Vec add(Vec a, Vec b) { return __riscv_vfadd_vv_f32m4(a, b, lanes); }
inline Vec sub(Vec a, Vec b) { return __riscv_vfsub_vv_f32m4(a, b, lanes); }
inline Vec madd(Vec a, Vec b, Vec c) { return __riscv_vfmacc_vv_f32m4(c, a, b, lanes); }
inline Vec read(const float* a) { return __riscv_vle32_v_f32m4(a, lanes); }
inline void save(float* a, Vec v) { __riscv_vse32_v_f32m4(a, v, lanes); }
inline Vec bf16_load(const uint16_t* src) {
    auto data = __riscv_vle16_v_u16m2(src, lanes);
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(data, lanes), 16, lanes));
}
inline void bf16_store(uint16_t* dst, Vec v) {
    auto x = __riscv_vreinterpret_v_f32m4_u32m4(v);
    auto lsb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(x, 16, lanes), 1, lanes);
    auto rounded = __riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(x, 0x7fff, lanes), lsb, lanes);
    __riscv_vse16_v_u16m2(dst, __riscv_vnsrl_wx_u16m2(rounded, 16, lanes), lanes);
}
inline Vec lane(Vec v, unsigned i) { return __riscv_vrgather_vx_f32m4(v, i, lanes); }
inline Vec broadcast(vfloat32m1_t v) {
    auto bits = __riscv_vmv_x_s_u32m1_u32(__riscv_vreinterpret_v_f32m1_u32m1(v));
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vmv_v_x_u32m4(bits, lanes));
}
inline Vec sum(Vec v, unsigned n = lanes) {
    auto zero = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(0, 1));
    auto r = __riscv_vfredusum_vs_f32m4_f32m1(v, zero, n);
    return broadcast(r);
}
inline Vec rinv(Vec v) {
    const auto half = __riscv_vsrl_vx_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(v), 1, lanes);
    Vec r = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vrsub_vx_u32m4(half, 0x5f375a86, lanes));
    // Positive normal inputs only. Refine a bit-level inverse square root estimate.
    for (unsigned i = 0; i < 3; ++i) {
        r = mul(r, sub(splat(1.5f), mul(mul(splat(0.5f), v), mul(r, r))));
    }
    return r;
}
inline Vec reciprocal(Vec v) {
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(v);
    Vec r = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vrsub_vx_u32m4(bits, 0x7ef311c3, lanes));
    for (unsigned i = 0; i < 3; ++i) {
        r = mul(r, sub(splat(2.0f), mul(r, v)));
    }
    return r;
}
inline Vec rms_inv(Vec sums) { return rinv(madd(sums, splat(1.f / hidden), splat(1.e-6f))); }
inline Vec exp_negative(Vec x) {
    // Truncate the log2 argument, then approximate exp on [-ln 2,0].
    Vec x2 = mul(__riscv_vfmax_vv_f32m4(x, splat(-80.f), lanes), splat(1.44269504089f));
    auto k = __riscv_vfcvt_rtz_x_f_v_i32m4(x2, lanes);
    auto kf = __riscv_vfcvt_f_x_v_f32m4(k, lanes);
    Vec z = mul(sub(x2, kf), splat(0.69314718056f));
    auto scale =
        __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(k, 127, lanes), 23, lanes));
    Vec p = splat(1.f / 5040);
    p = madd(p, z, splat(1.f / 720));
    p = madd(p, z, splat(1.f / 120));
    p = madd(p, z, splat(1.f / 24));
    p = madd(p, z, splat(1.f / 6));
    p = madd(p, z, splat(0.5f));
    p = madd(p, z, splat(1.f));
    return mul(madd(p, z, splat(1.f)), scale);
}

inline Vec coefficients(Vec squares, Vec dots, unsigned blocks) {
    const auto inv = rms_inv(squares);
    auto scores = mul(mul(dots, inv), splat(1.f / 48));
    auto init = __riscv_vlmul_trunc_v_f32m4_f32m1(scores);
    auto m = __riscv_vfredmax_vs_f32m4_f32m1(scores, init, blocks);
    auto maxval = broadcast(m);
    auto weights = exp_negative(sub(scores, maxval));
    return mul(mul(weights, reciprocal(sum(weights, blocks))), inv);
}

// Inputs and output are one FP32 row. Each position is independent.
inline void mix(
    const float* states, const float* query, const float* gamma, float* y, unsigned blocks, bool normalize) {
    Vec squares = splat(0), dots = splat(0);
    for (unsigned b = 0; b < blocks; ++b) {
        Vec ss = splat(0), dq = splat(0);
        for (unsigned j = 0; j < hidden; j += lanes) {
            auto x = read(states + hidden * b + j);
            ss = madd(x, x, ss);
            dq = madd(x, read(query + j), dq);
        }
        squares = __riscv_vslideup_vx_f32m4(squares, sum(ss), b, b + 1);
        dots = __riscv_vslideup_vx_f32m4(dots, sum(dq), b, b + 1);
    }
    auto coeff = coefficients(squares, dots, blocks);
    Vec ss = splat(0);
    for (unsigned j = 0; j < hidden; j += lanes) {
        Vec acc = splat(0);
        for (unsigned b = 0; b < blocks; ++b) {
            acc = madd(read(states + b * hidden + j), lane(coeff, b), acc);
        }
        save(y + j, acc);
        ss = madd(acc, acc, ss);
    }
    if (normalize) {
        auto inv = rms_inv(sum(ss));
        for (unsigned j = 0; j < hidden; j += lanes) {
            save(y + j, mul(mul(read(y + j), inv), read(gamma + j)));
        }
    }
}
}  // namespace ink::rv
#endif
