// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef INK_MOE_SUM
#include "api/compute/eltwise_unary/fill.h"
#endif
#ifdef TRISC_PACK
#include <riscv_vector.h>
#endif

namespace ink::moe {
static_assert(INK_MOE_PLANES == 8);

#ifdef INK_MOE_CACHE
template <uint32_t Pages>
inline void clear_masks() {
    static_assert(Pages % 8 == 0);
    DataflowBuffer split(60);
    split.reserve_back(Pages);
#ifdef TRISC_PACK
    auto* dst = reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4);
    const auto zero = __riscv_vmv_v_x_u32m4(0, 16);
    for (unsigned i = 0; i < Pages * 512; i += 16) {
        __riscv_vse32_v_u32m4(dst + i, zero, 16);
    }
#endif
    // Retire one full rotation. Unused lower faces are now zero
    // in every slot for the lifetime of this stage.
    split.push_back(Pages);
    split.wait_front(Pages);
    split.pop_front(Pages);
}
#endif
#ifdef TRISC_PACK
inline bool single_mask() {
#if defined(INK_MOE_CACHE) && defined(INK_MOE_SINGLE)
    // The decoder metadata occupies a one-page CB. Its producer
    // published the row count before the compute-side count wait.
    const auto* metadata = reinterpret_cast<const volatile uint32_t*>(DataflowBuffer(50).get_write_ptr() << 4);
    return metadata[34] == 1;
#else
    return false;
#endif
}
#ifdef INK_MOE_FINE_A
// The lower activation half transports 15 lower FP32 bits. Each
// BF16 payload has a finite, normal exponent independent of its data.
// Decode two terms by exact subtraction near the truncated high value.
__attribute__((noinline)) void residual_terms(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    const bool single = single_mask();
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
    for (unsigned i = 0; i < 256; i += single ? 128 : vl) {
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
    const bool single = single_mask();
    constexpr unsigned vl = 8;
    const auto zeros = __riscv_vmv_v_x_u32m2(0, vl);
    const auto cols = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        const auto keep = __riscv_vmseq_vx_u32m2_b16(cols, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(zeros, p % 2 ? 0xffff0000u : 65535u, keep, vl);
    };
    const auto m0 = mask(0), m1 = mask(1), m2 = mask(2), m3 = mask(3);
    const auto m4 = mask(4), m5 = mask(5), m6 = mask(6), m7 = mask(7);
    for (unsigned i = 0; i < 256; i += single ? 128 : vl) {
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
    [[maybe_unused]] const auto clear = __riscv_vmv_v_x_u32m4(0, wide);
    for (unsigned i = 256; i < 512; i += single ? 128 : wide) {
        __riscv_vse32_v_u32m4(dst + i, __riscv_vle32_v_u32m4(src + i, wide), wide);
#ifndef INK_MOE_CACHE
#pragma GCC unroll 7
        for (unsigned p = 1; p < 8; ++p) {
            __riscv_vse32_v_u32m4(dst + i + p * 512, clear, wide);
        }
#elif defined(INK_MOE_FINE_A)
        // The second pass may still contain the previous wave's W2 tail.
        __riscv_vse32_v_u32m4(dst + i + 512, clear, wide);
#endif
    }
}
#endif

// UNPACK hands the source address to PACK only after all producer
// credits for this tile are visible. CB60 is private to this projection.
template <uint32_t X, uint32_t W, uint32_t Columns = 1>
inline void precise_product(uint32_t x, uint32_t w, uint32_t dst) {
    DataflowBuffer split(60);
#ifdef INK_MOE_AHEAD
    // Gate/up inputs are published in multiples of eight tiles.
    // Down inputs are published by nine-tile expert stripe. Relay
    // the address once at the start of each contiguous group so PACK
    // can overlap the next mask with the current UNPACK.
    static_assert(X == 0 || X == 47 || X == 56);
    constexpr uint32_t group_size = X == 0 ? 8 : 9;
    static uint32_t group;
    const auto j = x % group_size;
    if (j == 0) {
        group = DataflowBuffer(X).get_tile_address(x);
    }
    [[maybe_unused]] const auto addr = group + j * 2048;
#else
    [[maybe_unused]] const auto addr = DataflowBuffer(X).get_tile_address(x);
#endif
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
#ifdef INK_MOE_SUM
    // Accumulate a short interval into tiles 2 and 3. Merge the FP32
    // high and low faces separately into tiles 0 and 1. Boundaries of W2
    // groups are relative to an expert, independent of batch composition.
    static_assert(INK_MOE_SUM >= 1 && INK_MOE_SUM <= 3);
    constexpr uint32_t gate = INK_MOE_SUM == 1 ? 8 : INK_MOE_SUM == 2 ? 4 : 1;
    constexpr uint32_t down = INK_MOE_SUM == 1 ? 9 : INK_MOE_SUM == 2 ? 3 : 1;
    constexpr uint32_t span = X == 0 ? gate : down;
    matmul_block_k<true>(60, W, 0, w, dst + 2, 0, Columns, 1, 8, 8, 0);
    split.pop_front(8);
    if ((x + 1) % span == 0) {
        add_binary_tile_init();
        for (unsigned c = 0; c < Columns; ++c) {
            add_binary_tile(dst + c, dst + 2 + c, dst + c);
        }
        fill_tile_init();
        for (unsigned c = 0; c < Columns; ++c) {
            fill_tile(dst + 2 + c, 0.0f);
        }
        matmul_block_init<true>(60, W, 0, Columns, 1, 8);
    }
#else
    matmul_block_k<true>(60, W, 0, w, dst, 0, Columns, 1, 8, 8, 0);
    split.pop_front(8);
#endif
}
}  // namespace ink::moe
