// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_PACK
#include <riscv_vector.h>
#endif

namespace ink::moe {
static_assert(INK_MOE_PLANES == 8);

#ifdef TRISC_PACK
#ifdef INK_MOE_FINE_A
// The lower activation half transports 15 lower FP32 bits. Each
// BF16 payload has a finite, normal exponent independent of its data.
// Decode two terms by exact subtraction near the truncated high value.
__attribute__((noinline)) void residual_terms(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    constexpr unsigned vl = 8;
    auto upper = [](vuint32m2_t x) { return __riscv_vand_vx_u32m2(x, 0xffff0000u, vl); };
    auto join = [&](vuint32m2_t even, vuint32m2_t odd) {
        return __riscv_vor_vv_u32m2(__riscv_vsrl_vx_u32m2(even, 16, vl), upper(odd), vl);
    };
    auto terms = [&](vuint32m2_t h, vuint32m2_t code, vuint32m2_t& first, vuint32m2_t& second) {
        const auto s = __riscv_vand_vx_u32m2(code, 0x8000u, vl);
        const auto m = __riscv_vand_vx_u32m2(__riscv_vsub_vx_u32m2(code, 0x2000u, vl), 0x3fff, vl);
        const auto tail = __riscv_vor_vv_u32m2(s, __riscv_vsll_vx_u32m2(m, 1, vl), vl);
        const auto x = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vor_vv_u32m2(h, tail, vl));
        const auto residual = __riscv_vfsub_vv_f32m2(x, __riscv_vreinterpret_v_u32m2_f32m2(h), vl);
        first = upper(__riscv_vreinterpret_v_f32m2_u32m2(residual));
        second = __riscv_vreinterpret_v_f32m2_u32m2(
            __riscv_vfsub_vv_f32m2(residual, __riscv_vreinterpret_v_u32m2_f32m2(first), vl));
    };
    for (unsigned i = 0; i < 256; i += vl) {
        const auto high = __riscv_vle32_v_u32m2(src + i, vl);
        const auto code = __riscv_vle32_v_u32m2(src + i + 256, vl);
        vuint32m2_t a, b, c, d;
        terms(__riscv_vsll_vx_u32m2(high, 16, vl), code, a, b);
        terms(upper(high), __riscv_vsrl_vx_u32m2(code, 16, vl), c, d);
        __riscv_vse32_v_u32m2(dst + i + 256, join(a, c), vl);
        __riscv_vse32_v_u32m2(dst + i + 768, join(b, d), vl);
    }
}
#endif
// One selected BF16 per group of eight K values prevents the
// within-group rounding of nonzero products. Low activations occupy
// faces 2 and 3, so carry all of them on the first pass only.
// Each uint32 lane holds an even and the following odd K column.
__attribute__((noinline)) void masked_input(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    constexpr unsigned vl = 8;
    const auto zeros = __riscv_vmv_v_x_u32m2(0, vl);
    const auto cols = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        const auto keep = __riscv_vmseq_vx_u32m2_b16(cols, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(zeros, p % 2 ? 0xffff0000u : 65535u, keep, vl);
    };
    const auto m0 = mask(0), m1 = mask(1), m2 = mask(2), m3 = mask(3);
    const auto m4 = mask(4), m5 = mask(5), m6 = mask(6), m7 = mask(7);
    for (unsigned i = 0; i < 256; i += vl) {
        const auto x = __riscv_vle32_v_u32m2(src + i, vl);
        auto write = [&](unsigned p, vuint32m2_t m) {
            __riscv_vse32_v_u32m2(dst + i + p * 512, __riscv_vand_vv_u32m2(x, m, vl), vl);
        };
        write(0, m0);
        write(1, m1);
        write(2, m2);
        write(3, m3);
        write(4, m4);
        write(5, m5);
        write(6, m6);
        write(7, m7);
    }
    constexpr unsigned wide = 16;
    const auto clear = __riscv_vmv_v_x_u32m4(0, wide);
    for (unsigned i = 256; i < 512; i += wide) {
        __riscv_vse32_v_u32m4(dst + i, __riscv_vle32_v_u32m4(src + i, wide), wide);
#pragma GCC unroll 7
        for (unsigned p = 1; p < 8; ++p) {
            __riscv_vse32_v_u32m4(dst + i + p * 512, clear, wide);
        }
    }
}
#endif

// UNPACK hands the source address to PACK only after all producer
// credits for this tile are visible. CB60 is private to this projection.
template <uint32_t X, uint32_t W, uint32_t Columns = 1>
inline void precise_product(uint32_t x, uint32_t w, uint32_t dst) {
    DataflowBuffer split(60);
    [[maybe_unused]] const auto addr = DataflowBuffer(X).get_tile_address(x);
    split.reserve_back(8);
#ifdef TRISC_PACK
    masked_input(reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4));
#ifdef INK_MOE_FINE_A
    if constexpr (X == 47 || X == 56) {
        residual_terms(
            reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4));
    }
#endif
#endif
    split.push_back(8);
    split.wait_front(8);
    matmul_block_k<true>(60, W, 0, w, dst, 0, Columns, 1, 8, 8, 0);
    split.pop_front(8);
}
}  // namespace ink::moe
