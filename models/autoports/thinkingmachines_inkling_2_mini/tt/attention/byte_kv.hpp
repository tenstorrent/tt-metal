// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_NINTH_BIT
// Store the least significant bit of a signed 9-bit correction in bit
// zero of the high word, unused by the 9-bit mantissa of SrcA.
constexpr unsigned extra_bit = 1;
#else
constexpr unsigned extra_bit = 0;
#endif
// Convert signed error bytes to the ordinary scaled E5M9 low term. The
// byte's magnitude has at most eight significant bits, so this conversion
// is exact unless the destination falls below the FP16 normal range.
#ifdef INK_WIDE_BYTES
constexpr unsigned group_size = 32;
#else
constexpr unsigned group_size = lanes;
#endif
inline void expand_byte_group(const uint16_t* high, const int8_t* packed, uint16_t* low) {
#ifdef INK_WIDE_BYTES
    auto code = __riscv_vle8_v_i8m2(packed, group_size);
    auto full = __riscv_vsext_vf4_i32m8(code, group_size);
    auto h = __riscv_vle16_v_u16m4(high, group_size);
#ifdef INK_NINTH_BIT
    auto lsb = __riscv_vand_vx_u16m4(h, 1, group_size);
    auto bit = __riscv_vreinterpret_v_u32m8_i32m8(__riscv_vzext_vf2_u32m8(lsb, group_size));
    full = __riscv_vadd_vv_i32m8(__riscv_vsll_vx_i32m8(full, 1, group_size), bit, group_size);
#endif
    auto f = __riscv_vfcvt_f_x_v_f32m8(full, group_size);
    auto bits = __riscv_vreinterpret_v_f32m8_u32m8(f);
    auto raw = __riscv_vnsrl_wx_u16m4(bits, 13, group_size);
    auto exp = __riscv_vand_vx_u16m4(h, 0x7c00, group_size);
    // raw loses the top two exponent bits. For nonzero signed bytes its
    // biased exponent is 127..134. Addition modulo 64 restores the desired
    // exponent e_high + floor(log2(|code|)) - 17.
    auto value =
        __riscv_vsub_vx_u16m4(__riscv_vadd_vv_u16m4(raw, exp, group_size), (16u + extra_bit) << 10, group_size);
    auto under = __riscv_vmslt_vx_i16m4_b4(__riscv_vreinterpret_v_u16m4_i16m4(value), 1024, group_size);
#ifdef INK_NINTH_BIT
    auto zero = __riscv_vmseq_vx_i32m8_b4(full, 0, group_size);
#else
    auto zero = __riscv_vmseq_vx_i8m2_b4(code, 0, group_size);
#endif
    auto sign = __riscv_vand_vx_u16m4(__riscv_vnsrl_wx_u16m4(bits, 16, group_size), 0x8000, group_size);
    value = __riscv_vor_vv_u16m4(value, sign, group_size);
    value = __riscv_vmerge_vxm_u16m4(value, 0, __riscv_vmor_mm_b4(under, zero, group_size), group_size);
    __riscv_vse16_v_u16m4(low, value, group_size);
#else
    auto code = __riscv_vle8_v_i8m1(packed, lanes);
    auto full = __riscv_vsext_vf4_i32m4(code, lanes);
    auto h = __riscv_vle16_v_u16m2(high, lanes);
#ifdef INK_NINTH_BIT
    auto lsb = __riscv_vand_vx_u16m2(h, 1, lanes);
    auto bit = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf2_u32m4(lsb, lanes));
    full = __riscv_vadd_vv_i32m4(__riscv_vsll_vx_i32m4(full, 1, lanes), bit, lanes);
#endif
    auto f = __riscv_vfcvt_f_x_v_f32m4(full, lanes);
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(f);
    auto raw = __riscv_vnsrl_wx_u16m2(bits, 13, lanes);
    auto exp = __riscv_vand_vx_u16m2(h, 0x7c00, lanes);
    // raw loses the top two exponent bits. For nonzero signed bytes its
    // biased exponent is 127..134. Addition modulo 64 restores the desired
    // exponent e_high + floor(log2(|code|)) - 17.
    auto value = __riscv_vsub_vx_u16m2(__riscv_vadd_vv_u16m2(raw, exp, lanes), (16u + extra_bit) << 10, lanes);
    auto under = __riscv_vmslt_vx_i16m2_b8(__riscv_vreinterpret_v_u16m2_i16m2(value), 1024, lanes);
#ifdef INK_NINTH_BIT
    auto zero = __riscv_vmseq_vx_i32m4_b8(full, 0, lanes);
#else
    auto zero = __riscv_vmseq_vx_i8m1_b8(code, 0, lanes);
#endif
    auto sign = __riscv_vand_vx_u16m2(__riscv_vnsrl_wx_u16m2(bits, 16, lanes), 0x8000, lanes);
    value = __riscv_vor_vv_u16m2(value, sign, lanes);
    value = __riscv_vmerge_vxm_u16m2(value, 0, under, lanes);
    value = __riscv_vmerge_vxm_u16m2(value, 0, zero, lanes);
    __riscv_vse16_v_u16m2(low, value, lanes);
#endif
}
#ifdef INK_BYTE_KV
// One 1 KiB payload is staged at the start of each low tile. Expansion
// from the last group towards the first keeps the unread bytes intact.
template <unsigned Tiles = 16>
__attribute__((noinline)) inline void expand_page(const uint16_t* high, uint16_t* low) {
    for (unsigned tile = 0; tile < Tiles; ++tile) {
        auto src = reinterpret_cast<const int8_t*>(low);
#ifdef INK_WIDE_BYTES
#pragma GCC unroll 1
#else
#pragma GCC unroll 2
#endif
        for (unsigned j = 1024; j; j -= group_size) {
            expand_byte_group(high + (j - group_size), src + (j - group_size), low + (j - group_size));
        }
        high += 1024;
        low += 1024;
    }
}
#endif

// The high word carries x*512. Its biased exponent e gives a correction
// unit of 2^(e-41) in unscaled coordinates. Add 1.5*2^23 for exact
// nearest-even rounding in [-128,128]. Positive 128 clips to 127.
inline void store_byte_term(uint16_t* low, uint16_t* high, Vec residual) {
    auto words = __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(high, lanes), lanes);
    auto mag = __riscv_vand_vx_u32m4(words, 0x7fff, lanes);
    auto e = __riscv_vsrl_vx_u32m4(mag, 10, lanes);
    auto step = __riscv_vsll_vx_u32m4(__riscv_vrsub_vx_u32m4(e, 127 + 41 + extra_bit, lanes), 23, lanes);
    auto bits =
        __riscv_vreinterpret_v_f32m4_i32m4(madd(residual, __riscv_vreinterpret_v_u32m4_f32m4(step), splat(12582912.f)));
    auto code = __riscv_vmin_vx_i32m4(__riscv_vsub_vx_i32m4(bits, 0x4b400000, lanes), (128 << extra_bit) - 1, lanes);
    code = __riscv_vmerge_vxm_i32m4(code, 0, __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes), lanes);
#ifndef INK_BYTE_REFERENCE
    auto short_code = __riscv_vnsra_wx_i16m2(code, 0, lanes);
#ifdef INK_NINTH_BIT
    auto lsb = __riscv_vand_vx_u16m2(__riscv_vreinterpret_v_i16m2_u16m2(short_code), 1, lanes);
    auto word = __riscv_vnsrl_wx_u16m2(words, 0, lanes);
    __riscv_vse16_v_u16m2(high, __riscv_vor_vv_u16m2(word, lsb, lanes), lanes);
#endif
    auto dst = reinterpret_cast<int8_t*>(low);
    __riscv_vse8_v_i8m1(dst, __riscv_vnsra_wx_i8m1(short_code, extra_bit, lanes), lanes);
#else
    // The control stores ordinary half words, directly rounded from the
    // signed codes rather than calling the in-place cache expansion.
    auto inverse = __riscv_vsll_vx_u32m4(__riscv_vadd_vx_u32m4(e, 127 - 41 - extra_bit, lanes), 23, lanes);
    auto decoded = mul(__riscv_vfcvt_f_x_v_f32m4(code, lanes), __riscv_vreinterpret_v_u32m4_f32m4(inverse));
    auto raw = __riscv_vreinterpret_v_f32m4_u32m4(decoded);
    auto tiny = __riscv_vmsltu_vx_u32m4_b8(__riscv_vand_vx_u32m4(raw, 0x7fffffffu, lanes), 104u << 23, lanes);
    raw = __riscv_vmerge_vxm_u32m4(raw, 0, tiny, lanes);
    half_store<true>(low, __riscv_vreinterpret_v_u32m4_f32m4(raw));
#endif
}
#endif
}  // namespace ink::attn
