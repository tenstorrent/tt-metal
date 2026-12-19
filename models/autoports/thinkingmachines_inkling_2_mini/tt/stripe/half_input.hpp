// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in the stripe PACK namespace.
static __attribute__((noinline)) void save_projection(uint16_t* dst, Vec x, bool tile) {
#ifdef INK_ALTERNATE_X
    // Each fragment starts on a 16-column boundary. Negate odd
    // columns before splitting so both terms have the matching sign.
    auto sign = __riscv_vsll_vx_u32m4(__riscv_vid_v_u32m4(lanes), 31, lanes);
    x = __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vxor_vv_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(x), sign, lanes));
#endif
#ifdef INK_SIX_QKV
    rv::store_pair<6, 13, 4>(dst, x, tile ? 512 : width);
#else
    rv::store_pair<6, 16, 0>(dst, x, tile ? 512 : width);
#endif
}
