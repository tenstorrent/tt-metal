// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(INK_MOE_FOLD_TEAMS) || !defined(INK_MOE_FOLD_ISSUE)
#error "Adjacent W2 lanes require expanded down teams"
#endif

#if INK_MOE_FOLD_W2 == 2
#ifndef INK_MOE_FOLD_STREAM
#error "Paired W2 capture requires pipelined capture"
#endif
namespace ckernel {
// Each activation stripe supplies two adjacent triples. Its K stride
// is two pages, matching the weights' two adjacent output columns.
ALWI void paired_down(unsigned call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(48, 56, call_line);
    UNPACK(({
        for (unsigned k = 0; k < 9; ++k) {
            llk_unpack_AB_matmul(56, 48, 2 * k, 2 * k, 2, 2, 1);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(56, 48, 0, 0, 2, 2, 9)));
}
}  // namespace ckernel
#endif

namespace ink::moe::prefill::resident {
#ifdef TRISC_PACK
// Store K classes as 0,4,1,5,2,6,3,7. Adjacent vector halves then
// form the same two balanced sums for the lower and upper quartets.
inline vfloat32m4_t balanced(const float* p) {
    const auto a = __riscv_vle32_v_f32m8(p, 32);
    const auto b = __riscv_vle32_v_f32m8(p + 32, 32);
    const auto c = __riscv_vle32_v_f32m8(p + 64, 32);
    const auto d = __riscv_vle32_v_f32m8(p + 96, 32);
    const auto first = __riscv_vfadd_vv_f32m8(a, b, 32);
    const auto second = __riscv_vfadd_vv_f32m8(c, d, 32);
    const auto both = __riscv_vfadd_vv_f32m8(first, second, 32);
    return fold::add(__riscv_vget_v_f32m8_f32m4(both, 0), __riscv_vget_v_f32m8_f32m4(both, 1));
}
__attribute__((noinline)) void adjacent(
    const float* __restrict__ src, float* __restrict__ dest, unsigned offset, unsigned t) {
    const unsigned base = (t >> 1) * 512 + (t & 1) * 128;
    for (unsigned f = 0; f < 512; f += 256) {
        const auto high = balanced(src + base + f);
        const auto low = fold::load(src + 640 + f + 16 * t);
        auto* q = dest + offset + f;
        const auto acc = fold::add(fold::load(q), fold::add(high, low));
        __riscv_vse32_v_f32m4(q, acc, 16);
    }
}
#endif

#if INK_MOE_FOLD_W2 == 2
// Each product pair fills one complete two-tile ring. CB62 has
// retired its last gate operand. CB61 already has a reservation.
inline void paired_capture() {
    DataflowBuffer a(61), b(62);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 61);
    pack_tile(1, 61);
    pack_tile(2, 62);
    pack_tile(3, 62);
    tile_regs_release();
    a.push_back(2);
    b.push_back(2);
    a.wait_front(2);
    b.wait_front(2);
    a.pop_front(2);
    b.pop_front(2);
    a.reserve_back(2);
    b.reserve_back(2);
}
#endif
}  // namespace ink::moe::prefill::resident
