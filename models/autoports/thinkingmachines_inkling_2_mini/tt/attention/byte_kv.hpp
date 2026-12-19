// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
// Convert signed error bytes to the ordinary scaled E5M9 low term. The
// byte's magnitude has at most eight significant bits, so this conversion
// is exact unless the destination falls below the FP16 normal range.
inline void expand_byte_group(const uint16_t* high, const int8_t* packed, uint16_t* low) {
    auto code = __riscv_vle8_v_i8m1(packed, lanes);
    auto full = __riscv_vsext_vf4_i32m4(code, lanes);
    auto f = __riscv_vfcvt_f_x_v_f32m4(full, lanes);
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(f);
    auto raw = __riscv_vnsrl_wx_u16m2(bits, 13, lanes);
    auto exp = __riscv_vand_vx_u16m2(__riscv_vle16_v_u16m2(high, lanes), 0x7c00, lanes);
    // raw loses the top two exponent bits. For nonzero signed bytes its
    // biased exponent is 127..134. Addition modulo 64 restores the desired
    // exponent e_high + floor(log2(|code|)) - 17.
    auto value = __riscv_vsub_vx_u16m2(__riscv_vadd_vv_u16m2(raw, exp, lanes), 16u << 10, lanes);
    auto under = __riscv_vmslt_vx_i16m2_b8(__riscv_vreinterpret_v_u16m2_i16m2(value), 1024, lanes);
    auto zero = __riscv_vmseq_vx_i8m1_b8(code, 0, lanes);
    auto sign = __riscv_vand_vx_u16m2(__riscv_vnsrl_wx_u16m2(bits, 16, lanes), 0x8000, lanes);
    value = __riscv_vor_vv_u16m2(value, sign, lanes);
    value = __riscv_vmerge_vxm_u16m2(value, 0, under, lanes);
    value = __riscv_vmerge_vxm_u16m2(value, 0, zero, lanes);
    __riscv_vse16_v_u16m2(low, value, lanes);
}
#ifdef INK_BYTE_KV
// One 1 KiB payload is staged at the start of each low tile. Expansion
// from the last group towards the first keeps the unread bytes intact.
__attribute__((noinline)) inline void expand_page(const uint16_t* high, uint16_t* low) {
    for (unsigned tile = 0; tile < 16; ++tile) {
        auto src = reinterpret_cast<const int8_t*>(low);
#pragma GCC unroll 2
        for (unsigned j = 1024; j; j -= lanes) {
            expand_byte_group(high + (j - lanes), src + (j - lanes), low + (j - lanes));
        }
        high += 1024;
        low += 1024;
    }
}
#endif

// The high word carries x*512. Its biased exponent e gives a correction
// unit of 2^(e-41) in unscaled coordinates. Add 1.5*2^23 for exact
// nearest-even rounding in [-128,128]. Positive 128 clips to 127.
inline void store_byte_term(uint16_t* low, const uint16_t* high, Vec residual) {
    auto words = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(high, lanes), lanes);
    auto mag = __riscv_vand_vx_u32m4(words, 0x7fff, lanes);
    auto e = __riscv_vsrl_vx_u32m4(mag, 10, lanes);
    auto step = __riscv_vsll_vx_u32m4(__riscv_vrsub_vx_u32m4(e, 127 + 41, lanes), 23, lanes);
    auto bits =
        __riscv_vreinterpret_v_f32m4_i32m4(madd(residual, __riscv_vreinterpret_v_u32m4_f32m4(step), splat(12582912.f)));
    auto code = __riscv_vmin_vx_i32m4(__riscv_vsub_vx_i32m4(bits, 0x4b400000, lanes), 127, lanes);
    code = __riscv_vmerge_vxm_i32m4(code, 0, __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes), lanes);
#ifndef INK_BYTE_REFERENCE
    auto short_code = __riscv_vnsra_wx_i16m2(code, 0, lanes);
    auto dst = reinterpret_cast<int8_t*>(low);
    __riscv_vse8_v_i8m1(dst, __riscv_vnsra_wx_i8m1(short_code, 0, lanes), lanes);
#else
    // The control stores ordinary half words, directly rounded from the
    // signed codes rather than calling the in-place cache expansion.
    auto inverse = __riscv_vsll_vx_u32m4(__riscv_vadd_vx_u32m4(e, 127 - 41, lanes), 23, lanes);
    auto decoded = mul(__riscv_vfcvt_f_x_v_f32m4(code, lanes), __riscv_vreinterpret_v_u32m4_f32m4(inverse));
    auto raw = __riscv_vreinterpret_v_f32m4_u32m4(decoded);
    auto tiny = __riscv_vmsltu_vx_u32m4_b8(__riscv_vand_vx_u32m4(raw, 0x7fffffffu, lanes), 104u << 23, lanes);
    raw = __riscv_vmerge_vxm_u32m4(raw, 0, tiny, lanes);
    half_store<true>(low, __riscv_vreinterpret_v_u32m4_f32m4(raw));
#endif
}
#endif
}  // namespace ink::attn
