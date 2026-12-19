// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "residual.hpp"

#if defined(TRISC_PACK) && defined(__riscv_vector)
namespace ink::rv {
// Scale before rounding, flush only below the normal range and form
// the residual from the stored high term, including when that is zero.
template <unsigned Shift, unsigned Padding = 0>
inline vuint16m2_t projection_half(Vec x) {
    constexpr unsigned bias = (127 - 15 - Shift) << 23;
    auto bits = __riscv_vreinterpret_v_f32m4_u32m4(x);
    auto mag = __riscv_vand_vx_u32m4(bits, 0x7fffffff, lanes);
    auto tiny = __riscv_vmsltu_vx_u32m4_b8(mag, bias + (1u << 23), lanes);
    auto scaled = __riscv_vsub_vx_u32m4(mag, bias, lanes);
    scaled = __riscv_vmerge_vxm_u32m4(scaled, 0, tiny, lanes);
    // Blackhole preserves even ties for a 16-bit narrowing shift.
    // For a 17-bit cut, OR the discarded bit into the new sticky bit.
    static_assert(Padding == 0 || Padding == 4);
    if constexpr (Padding == 0) {
        scaled = __riscv_vsll_vx_u32m4(scaled, 3, lanes);
    } else {
        const auto sticky = __riscv_vand_vx_u32m4(scaled, 1, lanes);
        scaled = __riscv_vor_vv_u32m4(__riscv_vsrl_vx_u32m4(scaled, 1, lanes), sticky, lanes);
    }
    auto value = __riscv_vnclipu_wx_u16m2(scaled, 16, __RISCV_VXRM_RNE, lanes);
    if constexpr (Padding > 0) {
        value = __riscv_vsll_vx_u16m2(value, Padding, lanes);
    }
    auto sign = __riscv_vand_vx_u16m2(__riscv_vnsrl_wx_u16m2(bits, 16, lanes), 0x8000, lanes);
    return __riscv_vor_vv_u16m2(value, sign, lanes);
}

template <unsigned High, unsigned Low, unsigned Pad>
inline void store_pair(uint16_t* dst, Vec x, unsigned low_offset) {
    auto high = projection_half<High, Pad>(x);
    __riscv_vse16_v_u16m2(dst, high, lanes);
    auto bits = __riscv_vzext_vf2_u32m4(high, lanes);
    auto mag = __riscv_vand_vx_u32m4(bits, 0x7fff, lanes);
    auto y = __riscv_vadd_vx_u32m4(__riscv_vsll_vx_u32m4(mag, 13, lanes), (127 - 15 - High) << 23, lanes);
    y = __riscv_vmerge_vxm_u32m4(y, 0, __riscv_vmseq_vx_u32m4_b8(mag, 0, lanes), lanes);
    auto sign = __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(bits, 0x8000, lanes), 16, lanes);
    auto rounded = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vv_u32m4(y, sign, lanes));
    auto low = projection_half<Low>(sub(x, rounded));
    __riscv_vse16_v_u16m2(dst + low_offset, low, lanes);
}
}  // namespace ink::rv
#endif
