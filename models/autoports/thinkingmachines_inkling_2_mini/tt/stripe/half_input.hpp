// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in the stripe PACK namespace. Scale before rounding, flush
// values below the normal range, then encode the difference from the
// *stored* high term. A flushed high value survives in the low term.
template <unsigned Shift>
inline vuint16m2_t projection_half(Vec x) {
    constexpr unsigned bias = (127 - 15 - Shift) << 23;
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(x);
    auto mag = __riscv_vand_vx_u32m4(bits, 0x7fffffff, lanes);
    auto tiny = __riscv_vmsltu_vx_u32m4_b8(mag, bias + (1u << 23), lanes);
    auto scaled = __riscv_vsub_vx_u32m4(mag, bias, lanes);
    scaled = __riscv_vmerge_vxm_u32m4(scaled, 0, tiny, lanes);
#ifdef INK_SIX_QKV
    // Round directly to six fraction bits. Rounding to binary16 first
    // would misround values on either side of an exact midpoint.
    constexpr unsigned padding = Shift == 6 ? 4 : 0;
#else
    constexpr unsigned padding = 0;
#endif
    auto value = __riscv_vnclipu_wx_u16m2(scaled, 13 + padding, __RISCV_VXRM_RNE, lanes);
    if constexpr (padding > 0) {
        value = __riscv_vsll_vx_u16m2(value, padding, lanes);
    }
    auto sign = __riscv_vand_vx_u16m2(__riscv_vnsrl_wx_u16m2(bits, 16, lanes), 0x8000, lanes);
    return __riscv_vor_vv_u16m2(value, sign, lanes);
}

static __attribute__((noinline)) void save_projection(uint16_t* dst, Vec x, bool tile) {
    auto high = projection_half<6>(x);
    __riscv_vse16_v_u16m2(dst, high, lanes);
    auto bits = __riscv_vzext_vf2_u32m4(high, lanes);
    auto mag = __riscv_vand_vx_u32m4(bits, 0x7fff, lanes);
    auto y = __riscv_vadd_vx_u32m4(__riscv_vsll_vx_u32m4(mag, 13, lanes), (127 - 15 - 6) << 23, lanes);
    y = __riscv_vmerge_vxm_u32m4(y, 0, __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes), lanes);
    auto sign = __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(bits, 0x8000, lanes), 16, lanes);
    auto rounded = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vv_u32m4(y, sign, lanes));
#ifdef INK_SIX_QKV
    // The largest possible input is below 650. The maximum residual
    // before scaling is 4, leaving an exponent of headroom.
    auto low = projection_half<13>(sub(x, rounded));
#else
    auto low = projection_half<16>(sub(x, rounded));
#endif
    __riscv_vse16_v_u16m2(dst + (tile ? 512 : width), low, lanes);
}
