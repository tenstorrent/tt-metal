// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/experimental/2_0/reconfig_data_format.h"

namespace ink::attn {
// The TTNN tensors carry opaque 16-bit storage. Both src registers must use
// the same exponent width. Matmul maps RHS to srcA and LHS to srcB.
template <bool Attention = true>
inline void half_inputs() {
    constexpr ckernel::TensorShape shape{16, 16, 2, 2};
    using Half = ckernel::experimental::LLKOperand<DataFormat::Float16, shape>;
    ckernel::experimental::reconfig_data_format_srca(Half(0));
#ifdef INK_TINY_HEADS
    // QKV and WO still use both pairs of 16-row faces, even in a
    // program with a single eight-row query and probability operand.
    if constexpr (Attention) {
        constexpr ckernel::TensorShape heads{8, 16, 1, 2};
        using Heads = ckernel::experimental::LLKOperand<DataFormat::Float16, heads>;
        ckernel::experimental::reconfig_data_format_srcb(Heads(0));
        return;
    }
#endif
    ckernel::experimental::reconfig_data_format_srcb(Half(0));
}
}  // namespace ink::attn

#if defined(TRISC_PACK) && defined(__riscv_vector)
#include "../kernels/residual.hpp"
namespace ink::attn {
using namespace ink::rv;

// Norm clipping and tau bound |Q| < 34, |K| < 23 and |V| < 12.
// Page probabilities are in [0, 1]. Absorb exact powers of two into
// the exponent conversion to keep the subnormal cutoff below 1.2e-7
// on Q/K/V and below 4e-9 on probabilities. FP16-A flushes subnormals.
constexpr unsigned qkv_shift = 9;
constexpr unsigned prob_shift = 14;
constexpr float qk_scale = 0.08838834764831845f / (1u << (2 * qkv_shift));
constexpr float pv_scale = 1.f / (1u << (prob_shift + qkv_shift));

// HiFi4 uses 10 fraction bits in SrcB (left input) and 9 in SrcA
// (right input). Round once directly from FP32 to each register's precision.
template <bool Right, bool Probability = false>
inline void half_store(uint16_t* dst, Vec v) {
    constexpr unsigned shift = Probability ? prob_shift : qkv_shift;
    constexpr unsigned bias = (127 - 15 - shift) << 23;
    constexpr unsigned cut = Right ? 14 : 13;
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(v);
    auto mag = Probability ? bits : __riscv_vand_vx_u32m4(bits, 0x7fffffff, lanes);
    auto tiny = __riscv_vmsltu_vx_u32m4_b8(mag, bias + (1u << 23), lanes);
    mag = __riscv_vmerge_vxm_u32m4(mag, bias, tiny, lanes);
#ifdef INK_HALF_RNE
    auto aligned = __riscv_vsub_vx_u32m4(mag, bias, lanes);
#ifdef INK_ALIGNED_HALF_RNE
    // Compare the native BF16 shift distance with the shorter 13- and
    // 14-bit shifts. All significant bits survive the left adjustment.
    aligned = __riscv_vsll_vx_u32m4(aligned, 16 - cut, lanes);
    auto half = __riscv_vnclipu_wx_u16m2(aligned, 16, __RISCV_VXRM_RNE, lanes);
#else
    auto half = __riscv_vnclipu_wx_u16m2(aligned, cut, __RISCV_VXRM_RNE, lanes);
#endif
    if constexpr (Right) {
        half = __riscv_vsll_vx_u16m2(half, 1, lanes);
    }
#else
    auto lsb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(mag, cut, lanes), 1, lanes);
    auto rounded = __riscv_vadd_vv_u32m4(__riscv_vadd_vx_u32m4(mag, (1u << (cut - 1)) - 1 - bias, lanes), lsb, lanes);
    auto half = __riscv_vnsrl_wx_u16m2(rounded, 13, lanes);
    if constexpr (Right) {
        half = __riscv_vand_vx_u16m2(half, 0xfffe, lanes);
    }
#endif
    if constexpr (!Probability) {
        auto sign = __riscv_vand_vx_u16m2(__riscv_vnsrl_wx_u16m2(bits, 16, lanes), 0x8000, lanes);
        half = __riscv_vor_vv_u16m2(half, sign, lanes);
    }
    __riscv_vse16_v_u16m2(dst, half, lanes);
}
#if defined(INK_BYTE_KV) || defined(INK_BYTE_REFERENCE)
}  // namespace ink::attn
#include "byte_kv.hpp"
namespace ink::attn {
#endif
#ifdef INK_FLOAT_ATTN
// Encode a signed residual at the same power-of-two scale. Rounding
// before the split gives E5M10 + E5M10 on the left and E5M9 + E5M9
// on the right. A masked probability stays zero in both halves.
template <bool Right, bool Probability = false>
inline void store_half_pair(uint16_t* high, uint16_t* low, Vec x) {
    if constexpr (Probability) {
        x = mul(x, splat(1u << (prob_shift - qkv_shift)));
    }
#ifdef INK_OFFSET_KV
    if constexpr (Right) {
        store_offset_pair(high, low, x);
        return;
    }
#endif
    half_store<Right>(high, x);
    auto words = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(high, lanes), lanes);
    auto mag = __riscv_vand_vx_u32m4(words, 0x7fff, lanes);
    auto bits = __riscv_vadd_vx_u32m4(__riscv_vsll_vx_u32m4(mag, 13, lanes), (127 - 15 - qkv_shift) << 23, lanes);
    bits = __riscv_vmerge_vxm_u32m4(bits, 0, __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes), lanes);
    auto sign = __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(words, 0x8000, lanes), 16, lanes);
    auto rounded = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vv_u32m4(bits, sign, lanes));
#if defined(INK_BYTE_KV) || defined(INK_BYTE_REFERENCE)
    if constexpr (Right) {
        store_byte_term(low, high, sub(x, rounded));
        return;
    }
#endif
    half_store<Right>(low, sub(x, rounded));
}
#endif
}  // namespace ink::attn
#endif
