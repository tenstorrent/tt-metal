// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../decoder/fold.hpp"
#ifdef INK_HALF_WO
#include "../attention/half.hpp"
#endif

namespace ink::control {
#if defined(INK_MASK_FOLD_FEW) || defined(INK_MASK_FOLD_ROWS)
constexpr unsigned fold_rows = 4;
#else
constexpr unsigned fold_rows = 1;
#endif

constexpr bool use_folded([[maybe_unused]] unsigned rows) {
#if defined(INK_COMPACT_ROWS) && defined(INK_MASK_FOLD_ROWS)
    // Compact decoder stripes always carry exactly two or four rows.
    // Avoid emitting full-width mask builders and matmuls as a fallback.
    static_assert(INK_COMPACT_ROWS == 2 || INK_COMPACT_ROWS == 4);
    return true;
#else
    return rows <= fold_rows;
#endif
}
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_MASK_FOLD_GATHER
// Two destination rows in one vector. Select their K lanes, filling
// every other position from an out-of-range (zero) gather index.
template <unsigned First>
inline vuint16m4_t fold_indices() {
    auto id = __riscv_vid_v_u16m4(32);
    auto lane = __riscv_vand_vx_u16m4(id, 7, 32);
    auto row = __riscv_vadd_vx_u16m4(__riscv_vsrl_vx_u16m4(id, 4, 32), First, 32);
    return __riscv_vmerge_vxm_u16m4(
        __riscv_vand_vx_u16m4(id, 15, 32), 65535, __riscv_vmsne_vv_u16m4_b4(lane, row, 32), 32);
}
#endif
template <unsigned Tiles>
static __attribute__((noinline)) void fold_terms(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ masks, unsigned rows) {
#if defined(INK_MASK_FOLD_GATHER)
    const auto a = fold_indices<0>(), b = fold_indices<2>(), c = fold_indices<4>(), d = fold_indices<6>();
#elif defined(INK_MASK_FOLD_ROWS)
    const unsigned n = 16 * rows;
    const auto col = __riscv_vand_vx_u16m8(__riscv_vid_v_u16m8(n), 7, n);
#elif defined(INK_MASK_FOLD_BITS)
    const auto col = __riscv_vand_vx_u16m2(__riscv_vid_v_u16m2(16), 7, 16);
    const auto zero = __riscv_vmv_v_x_u16m2(0, 16);
    const auto mask = [&](unsigned i) {
        return __riscv_vmerge_vxm_u16m2(zero, 65535, __riscv_vmseq_vx_u16m2_b8(col, i, 16), 16);
    };
    const auto m0 = mask(0), m1 = mask(1), m2 = mask(2), m3 = mask(3);
    const auto m4 = mask(4), m5 = mask(5), m6 = mask(6), m7 = mask(7);
#else
    const auto col = __riscv_vand_vx_u16m2(__riscv_vid_v_u16m2(16), 7, 16);
#endif
    for (unsigned j = 0; j < Tiles; ++j) {
        // Faces 0 and 1 carry the leading term. Faces 2 and 3 carry
        // the correction. Each token occupies four rows of each face.
#if defined(INK_MASK_FOLD_ROWS) || defined(INK_MASK_FOLD_BITS)
#pragma GCC unroll 1
#endif
        for (unsigned face = 0; face < 4; ++face) {
#ifdef INK_MASK_FOLD_ROWS
            // Keep the active tokens together across each mask. A full
            // four-token group fits one 64-element vector per face.
            auto dst = masks + j * 2048 + face * 256;
            auto v = __riscv_vle16_v_u16m8(x + j * 1024 + face * 256, n);
#pragma GCC unroll 8
            for (unsigned lane = 0; lane < 8; ++lane) {
                auto skip = __riscv_vmsne_vx_u16m8_b2(col, lane, n);
                auto data = __riscv_vmerge_vxm_u16m8(v, 0, skip, n);
                __riscv_vse16_v_u16m8(dst + lane / 4 * 1024 + lane % 4 * n, data, n);
                // Keep one m8 result live at a time. Overlapping two
                // here spills a predicate and reloads it on every face.
                asm volatile("" ::: "memory");
            }
#else
            for (unsigned r = 0; r < rows; ++r) {
                auto src = x + j * 1024 + face * 256 + r * 16;
                auto dst = masks + j * 2048 + face * 256 + r * 64;
#ifdef INK_MASK_FOLD_GATHER
                auto v = __riscv_vle16_v_u16m4(src, 16);
                __riscv_vse16_v_u16m4(dst, __riscv_vrgather_vv_u16m4(v, a, 32), 32);
                __riscv_vse16_v_u16m4(dst + 32, __riscv_vrgather_vv_u16m4(v, b, 32), 32);
                __riscv_vse16_v_u16m4(dst + 1024, __riscv_vrgather_vv_u16m4(v, c, 32), 32);
                __riscv_vse16_v_u16m4(dst + 1056, __riscv_vrgather_vv_u16m4(v, d, 32), 32);
#elif defined(INK_MASK_FOLD_BITS)
                auto v = __riscv_vle16_v_u16m2(src, 16);
                __riscv_vse16_v_u16m2(dst, __riscv_vand_vv_u16m2(v, m0, 16), 16);
                __riscv_vse16_v_u16m2(dst + 16, __riscv_vand_vv_u16m2(v, m1, 16), 16);
                __riscv_vse16_v_u16m2(dst + 32, __riscv_vand_vv_u16m2(v, m2, 16), 16);
                __riscv_vse16_v_u16m2(dst + 48, __riscv_vand_vv_u16m2(v, m3, 16), 16);
                __riscv_vse16_v_u16m2(dst + 1024, __riscv_vand_vv_u16m2(v, m4, 16), 16);
                __riscv_vse16_v_u16m2(dst + 1040, __riscv_vand_vv_u16m2(v, m5, 16), 16);
                __riscv_vse16_v_u16m2(dst + 1056, __riscv_vand_vv_u16m2(v, m6, 16), 16);
                __riscv_vse16_v_u16m2(dst + 1072, __riscv_vand_vv_u16m2(v, m7, 16), 16);
#else
                local::split_row(dst, dst + 1024, __riscv_vle16_v_u16m2(src, 16), col);
#endif
            }
#endif
        }
    }
}
#endif

// One active row occupies four rows of each of two activation tiles.
// Keep the contraction order of the original four FP32 destinations.
// The two masks for each K tile visit lanes d and d+4 in that order.
// CB11 is idle before the up projection and throughout WO. Turn over
// its full six-page ring even though the final reduction uses one page.
template <unsigned X, unsigned W, unsigned S, unsigned Y, unsigned K>
inline void folded_projection(unsigned active) {
    [[maybe_unused]] const unsigned rows = fold_rows == 1 ? 1 : active;
    static_assert(K == 24 || K == 36);
    constexpr unsigned block = K == 24 ? 8 : 6;
    constexpr unsigned step = K == 24 ? 24 : 12;
    DataflowBuffer x(X), w(W), masks(S), tmp(11), y(Y);
    x.wait_front(K);
    [[maybe_unused]] const auto src = x.get_tile_address(0);
    reconfig_data_format<SrcOrder::Reverse>(S, W);
    pack_reconfig_data_format(11);
#ifdef INK_FOLD_RUN
    matmul_block_init<true>(S, W);
#else
    matmul_block_init(S, W);
#endif
#ifdef INK_HALF_WO
    if constexpr (K == 24) {
        attn::half_inputs<false>();
    }
#endif
    tile_regs_acquire();
    for (unsigned k = 0; k < K; k += block) {
        masks.reserve_back(step);
#ifdef TRISC_PACK
        fold_terms<block>(
            reinterpret_cast<const uint16_t*>(src + 2048 * k),
            reinterpret_cast<uint16_t*>(masks.get_write_ptr() << 4),
            rows);
#endif
        masks.push_back(step);
        masks.wait_front(step);
        w.wait_front(block);
#ifdef INK_FOLD_RUN
        ckernel::folded_run<S, S, W, block>(0);
#else
        for (unsigned j = 0; j < block; ++j) {
            matmul_block(S, W, 2 * j, j, 0, 0, 1, 1, 1);
            matmul_block(S, W, 2 * j + 1, j, 0, 0, 1, 1, 1);
        }
#endif
        w.pop_front(block);
        masks.pop_front(step);
    }
    tile_regs_commit();
    x.pop_front(K);
    tmp.reserve_back(6);
    tile_regs_wait();
    pack_tile(0, 11);
    tile_regs_release();
    tmp.push_back(6);
    tmp.wait_front(6);
    [[maybe_unused]] const auto partials = tmp.get_tile_address(0);
    y.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto out = reinterpret_cast<float*>(y.get_write_ptr() << 4);
    auto sums = reinterpret_cast<const float*>(partials);
    for (unsigned face = 0; face < 4; ++face) {
        for (unsigned r = 0; r < rows; ++r) {
#ifdef INK_MASK_FOLD_ROWS
            auto src = sums + face * 256 + r * 16;
            auto low = rv::add(rv::read(src), rv::read(src + rows * 16));
            auto high = rv::add(rv::read(src + rows * 32), rv::read(src + rows * 48));
            rv::save(out + face * 256 + r * 16, rv::add(low, high));
#else
            rv::save(out + face * 256 + r * 16, local::reduce_rows(sums + face * 256 + r * 64));
#endif
        }
    }
#endif
    y.push_back(1);
    tmp.pop_front(6);
}
}  // namespace ink::control
