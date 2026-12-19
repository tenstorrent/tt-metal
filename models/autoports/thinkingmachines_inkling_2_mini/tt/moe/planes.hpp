// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef INK_HALF_MLP
#include "../attention/half.hpp"
#endif

#ifdef TRISC_PACK
#include <riscv_vector.h>
#endif

#ifdef INK_MOE_DIRECT_LOW
#if !defined(INK_MOE_WEIGHT_MASK) || defined(INK_MOE_MASK_LOW) || defined(INK_MOE_SEPARATE_LOW) || defined(INK_MOE_SUM)
#error "Direct low products require sparse weights and all four destination tiles"
#endif
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Dense W contributes only the lower faces of the second pair
// of destinations. Keep the sparse W result in the upper faces.
template <unsigned Offset>
inline void ink_select_low() {
#pragma GCC unroll 8
    for (unsigned d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[16 + Offset];
        sfpi::dst_reg[16] = v;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
namespace ckernel {
__attribute__((noinline)) inline void ink_select_low_tile([[maybe_unused]] unsigned tile) {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_select_low, (64), tile, VectorMode::R));
}
}  // namespace ckernel
#endif
#if defined(INK_MOE_FIRST_LOW) && !defined(INK_MOE_SEPARATE_LOW)
#error "The first high lane needs unmasked low products"
#endif
#if defined(INK_MOE_SEPARATE_LOW) && !defined(INK_MOE_WEIGHT_MASK)
#error "Separate low terms require sparse weight masks"
#endif
#ifdef INK_MOE_ORDER_PAIR
#if !defined(INK_MOE_WEIGHT_MASK) || !defined(INK_MOE_FOLD_PAIR) || defined(INK_MOE_RESIDENT) || \
    defined(INK_MOE_MASK_BATCH) || defined(INK_MOE_FOLD) || defined(INK_MOE_W13)
#error "Ordered column pairs use the decoder interleaved stream and individual RHS masks"
#endif
#if !defined(INK_MOE_FIRST_LOW) && !defined(INK_MOE_DIRECT_LOW)
#error "Ordered column pairs require a 16-page mask slot"
#endif
#endif
#ifdef INK_MOE_MASK_BATCH
namespace ckernel {
// matmul_block_k keeps the RHS stationary. Here each group of
// eight consecutive RHS masks shares a stationary activation tile.
template <unsigned X, unsigned Cols>
ALWI void masked_block(unsigned input, unsigned dst, uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(60, X, call_line);
#ifdef INK_MOE_FIRST_LOW
    constexpr unsigned start = 1;
#else
    constexpr unsigned start = 0;
#endif
    UNPACK(({
        for (unsigned lane = start; lane < 8; ++lane) {
            llk_unpack_AB_matmul(X, 60, input, lane * Cols, Cols, 1, 1);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(X, 60, dst, 0, Cols, 1, 8 - start)));
}
}  // namespace ckernel
#endif

namespace ink::moe {
static_assert(INK_MOE_PLANES == 8);
#if defined(INK_MOE_CACHE_LINE) || defined(INK_MOE_CACHE_PAIR)
#if !defined(INK_MOE_SINGLE) || !defined(INK_MOE_CACHE) || !defined(INK_MOE_AHEAD) || defined(INK_MOE_MASK_LOW) || \
    defined(INK_MOE_WEIGHT_MASK) || defined(INK_MOE_FOLD) || defined(INK_MOE_SUM) || defined(INK_MOE_RESIDENT) ||  \
    defined(INK_MOE_FINE_A)
#error "Single-token ordered activation masks require cached high lanes only"
#endif
#endif

#ifdef INK_MOE_ORDER_PAIR
// Leave the local QKV and controller ring on CB60 at 24 pages.
// Ordered mask pairs instead use the retired 32 pages of CB22.
constexpr unsigned mask_cb = 56;
#else
constexpr unsigned mask_cb = 60;
#endif

#if defined(INK_MOE_CACHE) || defined(INK_MOE_FOLD_SPARSE)
template <uint32_t Pages>
inline void clear_masks() {
    static_assert(Pages % 8 == 0);
    DataflowBuffer split(mask_cb);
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
// within-group rounding of nonzero products. Each uint32 lane holds
// an even and the following odd K column.
#ifdef INK_MOE_MASK_LOW
template <bool Fine = false>
#elif defined(INK_MOE_CACHE_LINE)
template <bool Compact = false>
#endif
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
#ifdef INK_MOE_CACHE_LINE
        const auto x = __riscv_vle32_v_u32m2(src + (Compact ? i / 16 : i), vl);
#else
        const auto x = __riscv_vle32_v_u32m2(src + i, vl);
#endif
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
#ifdef INK_MOE_MASK_LOW
    // Mask the lower BF16 term as well. For packed activation tails,
    // split the reconstructed middle and tiny terms across disjoint
    // passes of each K lane. Read both words before reusing the slots.
    for (unsigned i = 256; i < 512; i += single ? 128 : vl) {
        auto middle = __riscv_vle32_v_u32m2((Fine ? dst : src) + i, vl);
        auto tiny = zeros;
        if constexpr (Fine) {
            tiny = __riscv_vle32_v_u32m2(dst + i + 512, vl);
        }
        auto write = [&](unsigned p, vuint32m2_t primary, vuint32m2_t other) {
            auto y = __riscv_vand_vv_u32m2(middle, primary, vl);
            if constexpr (Fine) {
                y = __riscv_vor_vv_u32m2(y, __riscv_vand_vv_u32m2(tiny, other, vl), vl);
            }
            __riscv_vse32_v_u32m2(dst + i + p * 512, y, vl);
        };
        write(0, m0, m4);
        write(1, m1, m5);
        write(2, m2, m6);
        write(3, m3, m7);
        write(4, m4, m0);
        write(5, m5, m1);
        write(6, m6, m2);
        write(7, m7, m3);
    }
#else
#ifdef INK_MOE_CACHE_LINE
    if constexpr (Compact) {
        // The low rows follow the two high rows within the same
        // 128-byte compact line. Restore only the two live rows.
        for (unsigned f = 0; f < 2; ++f) {
            __riscv_vse32_v_u32m2(dst + 256 + 128 * f, __riscv_vle32_v_u32m2(src + 16 + 8 * f, vl), vl);
        }
        return;
    }
#endif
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
#endif
}
#endif

#ifdef INK_MOE_WEIGHT_MASK
#if !defined(INK_MOE_CACHE) || !defined(INK_MOE_AHEAD) || defined(INK_MOE_FINE_A)
#error "Weight masks require cached, pipelined planes and ordinary low terms"
#endif
#if defined(INK_MOE_RESIDENT) && !defined(INK_MOE_W13_COLUMNS)
#error "The two-column ring layout is fixed through W13 and W2"
#endif
// The paired decoder uses the same 16-page layout through W13 and
// W2. For the single-column W2 only the even RHS pages are live.
template <unsigned Columns>
constexpr unsigned mask_stride =
#ifdef INK_MOE_ORDER_PAIR
    2;
#else
    Columns;
#endif

#ifdef TRISC_PACK
// The mask ring was cleared once. Its nonzero rows always follow the same
// pattern. Refresh exactly 2 KiB for each 16 KiB of sparse tiles.
template <unsigned Columns>
__attribute__((noinline)) void weight_masks(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    for (unsigned c = 0; c < Columns; ++c) {
        for (unsigned base = 0; base < 512; base += 64) {
#ifdef INK_MOE_WIDE_LOAD
            // Each vector contains four consecutive rows. Extract the
            // eight-register group in place as four two-register stores.
            auto lo = __riscv_vle32_v_u32m8(src + c * 512 + base, 32);
            auto hi = __riscv_vle32_v_u32m8(src + c * 512 + base + 32, 32);
            auto* p = dst + c * 512 + base;
            constexpr unsigned step = mask_stride<Columns> * 512 + 8;
#ifndef INK_MOE_FIRST_LOW
            __riscv_vse32_v_u32m2(p + 0 * step, __riscv_vget_v_u32m8_u32m2(lo, 0), 8);
#endif
            __riscv_vse32_v_u32m2(p + 1 * step, __riscv_vget_v_u32m8_u32m2(lo, 1), 8);
            __riscv_vse32_v_u32m2(p + 2 * step, __riscv_vget_v_u32m8_u32m2(lo, 2), 8);
            __riscv_vse32_v_u32m2(p + 3 * step, __riscv_vget_v_u32m8_u32m2(lo, 3), 8);
            __riscv_vse32_v_u32m2(p + 4 * step, __riscv_vget_v_u32m8_u32m2(hi, 0), 8);
            __riscv_vse32_v_u32m2(p + 5 * step, __riscv_vget_v_u32m8_u32m2(hi, 1), 8);
            __riscv_vse32_v_u32m2(p + 6 * step, __riscv_vget_v_u32m8_u32m2(hi, 2), 8);
            __riscv_vse32_v_u32m2(p + 7 * step, __riscv_vget_v_u32m8_u32m2(hi, 3), 8);
#else
#pragma GCC unroll 8
            for (unsigned k = 0; k < 8; ++k) {
#ifdef INK_MOE_FIRST_LOW
                if (k == 0) {
                    continue;
                }
#endif
                const unsigned row = base + 8 * k;
                auto v = __riscv_vle32_v_u32m2(src + c * 512 + row, 8);
                __riscv_vse32_v_u32m2(dst + (mask_stride<Columns> * k + c) * 512 + row, v, 8);
            }
#endif
        }
    }
}
#endif

// UNPACK waits for an entire contiguous weight burst before passing
// its first address. PACK can read the remainder while MATH runs.
template <uint32_t X, uint32_t W, uint32_t Columns>
inline void packed_weights(uint32_t x, uint32_t w, uint32_t dst) {
    DataflowBuffer split(mask_cb);
    constexpr unsigned slab = Columns * (X == 0 ? 8 : 9);
    const unsigned offset = w % slab;
    [[maybe_unused]] static uint32_t first;
    if (!offset) {
        first = DataflowBuffer(W).get_tile_address(w);
    }
#ifdef INK_MOE_SEPARATE_LOW
#ifdef INK_MOE_MASK_LOW
#error "Separate low terms require high-only masks"
#endif
    // Two weight columns free the first two slots for input faces.
#if defined(INK_MOE_FIRST_LOW)
    constexpr bool reuse = mask_stride<Columns> == 2;
#else
    constexpr bool reuse = false;
#endif
    constexpr unsigned high = reuse ? 0 : 8 * Columns;
    constexpr unsigned low = high + 1;
    // The original CB60 allocation has three groups of eight in
    // decode. Use two groups of twelve instead. Prefill uses two
    // groups of twenty or, with reuse, two groups of sixteen.
    // Each slot keeps its unused faces zero.
    constexpr unsigned pages = reuse ? 16 : high + 4;
    [[maybe_unused]] static uint32_t input;
    if (!offset) {
        input = DataflowBuffer(X).get_tile_address(x);
    }
#else
    constexpr unsigned pages = 8 * mask_stride<Columns>;
#endif
    split.reserve_back(pages);
#ifdef TRISC_PACK
    weight_masks<Columns>(
        reinterpret_cast<const uint32_t*>(first + 2048 * offset),
        reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4));
#ifdef INK_MOE_SEPARATE_LOW
    auto* faces = reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4);
    const auto* src = reinterpret_cast<const uint32_t*>(input + 2048 * (offset / Columns));
#ifdef INK_MOE_FIRST_LOW
    // One BF16 at each K multiple of eight. This mask lives only
    // on the upper half of the tile carrying the unmasked low term.
    auto every_four = __riscv_vand_vx_u32m8(__riscv_vid_v_u32m8(32), 3, 32);
    auto keep = __riscv_vmseq_vx_u32m8_b4(every_four, 0, 32);
    auto lane = __riscv_vmerge_vxm_u32m8(__riscv_vmv_v_x_u32m8(0, 32), 65535, keep, 32);
#endif
    for (unsigned i = 0; i < 256; i += 32) {
        auto a = __riscv_vle32_v_u32m8(src + i, 32);
#ifdef INK_MOE_FIRST_LOW
        __riscv_vse32_v_u32m8(faces + low * 512 + i, __riscv_vand_vv_u32m8(a, lane, 32), 32);
#endif
        auto b = __riscv_vle32_v_u32m8(src + 256 + i, 32);
        __riscv_vse32_v_u32m8(faces + high * 512 + i, a, 32);
        __riscv_vse32_v_u32m8(faces + low * 512 + 256 + i, b, 32);
    }
#endif
#endif
    split.push_back(pages);
    split.wait_front(pages);
#ifdef INK_MOE_DIRECT_LOW
    // The two RHS buffers have the same BF16 format. Preserve one
    // dense dot per step without copying either activation face.
#ifdef INK_MOE_W13_ROWS
    // Paired W13 uses both row halves. W2 keeps its normal input.
    constexpr uint32_t low_cb = X == 0 ? 57 : X;
    matmul_block<true>(low_cb, W, x, w, dst + 2, 0, Columns, 1, 1);
#else
    matmul_block<true>(X, W, x, w, dst + 2, 0, Columns, 1, 1);
#endif
#endif
#ifdef INK_MOE_SEPARATE_LOW
    // Preserve the original high-only order. One unmasked weight
    // contributes to the low faces. FIRST_LOW also includes the first
    // high lane here and skips it in the sparse products below.
    matmul_block<true>(mask_cb, W, low, w, dst, 0, Columns, 1, 1);
#ifdef INK_MOE_MASK_BATCH
    masked_block<mask_cb, Columns>(high, dst);
#else
#ifdef INK_MOE_FIRST_LOW
    constexpr unsigned start = 1;
#else
    constexpr unsigned start = 0;
#endif
    for (unsigned k = start; k < 8; ++k) {
        matmul_block<true>(mask_cb, mask_cb, high, k * mask_stride<Columns>, dst, 0, Columns, 1, 1);
    }
#endif
#elif defined(INK_MOE_MASK_BATCH)
    masked_block<X, Columns>(x, dst);
#else
    for (unsigned k = 0; k < 8; ++k) {
        matmul_block<true>(X, mask_cb, x, k * mask_stride<Columns>, dst, 0, Columns, 1, 1);
    }
#endif
    split.pop_front(pages);
}
#endif

template <uint32_t X, uint32_t W, uint32_t Columns = 1>
inline void init_precise() {
#ifdef INK_MOE_SEPARATE_LOW
    reconfig_data_format<SrcOrder::Reverse>(mask_cb, W);
    matmul_block_init<true>(mask_cb, W, 0, Columns, 1, 1);
#elif defined(INK_MOE_WEIGHT_MASK)
    reconfig_data_format<SrcOrder::Reverse>(X, mask_cb);
    matmul_block_init<true>(X, mask_cb, 0, Columns, 1, 1);
#else
    reconfig_data_format<SrcOrder::Reverse>(mask_cb, W);
    matmul_block_init<true>(mask_cb, W, 0, Columns, 1, 8);
#endif
#ifdef INK_HALF_MLP
    if constexpr (X == 0) {
        ink::attn::half_inputs();
    }
#endif
}

#ifdef INK_MOE_SUM
static_assert(INK_MOE_SUM >= 1 && INK_MOE_SUM <= 3);

// Every matmul in an acquired destination half precedes every SFPU
// operation. A new matmul after a sum always gets freshly acquired DEST.
template <uint32_t Id, uint32_t Tiles = 1>
inline void keep_sum() {
    DataflowBuffer scratch(Id);
    tile_regs_commit();
    scratch.reserve_back(Tiles);
    tile_regs_wait();
#ifdef INK_MOE_CAPTURE
    if constexpr (Id == 49) {
        // Capture both the running W2 sum and the current expert dot.
        DataflowBuffer snapshot(62);
        snapshot.reserve_back(2);
        pack_reconfig_data_format(62);
        pack_tile(0, 62);
        pack_tile(2, 62);
        snapshot.push_back(2);
    }
#endif
    pack_reconfig_data_format(Id);
    for (uint32_t i = 0; i < Tiles; ++i) {
        pack_tile(i, Id);
    }
    tile_regs_release();
    scratch.push_back(Tiles);
    tile_regs_acquire();
}

template <uint32_t Id, uint32_t Tiles = 1>
inline void restore_sum(uint32_t dst) {
    DataflowBuffer scratch(Id);
    scratch.wait_front(Tiles);
    reconfig_data_format_srca(Id);
    copy_init(Id);
    for (uint32_t i = 0; i < Tiles; ++i) {
        copy_tile(Id, i, dst + i);
    }
    scratch.pop_front(Tiles);
}

template <uint32_t X, uint32_t Columns>
inline uint32_t partial_dst(uint32_t x, uint32_t dst) {
    if constexpr (X == 0) {
        if constexpr (INK_MOE_SUM == 1) {
            return dst + 2 * (x / 36);
        }
        if constexpr (Columns == 1) {
            return x / 18;
        }
        return 2 * ((x / 18) % 2);
    }
    // With SUM=3 leave W2 on the original matrix accumulator.
    return INK_MOE_SUM == 3 ? dst : dst + 2;
}

// Alternate the sign of W13 quarters on the host. A single
// subtraction in each adjacent pair restores the original sign.
template <unsigned Left, unsigned Right>
inline void merge_quarter() {
#ifdef INK_MOE_SIGNED_W13
    static_assert(INK_MOE_SUM == 2 || INK_MOE_SUM == 3);
    sub_binary_tile_init();
    sub_binary_tile(Left, Right, Left);
#else
    add_binary_tile_init();
    add_binary_tile(Left, Right, Left);
#endif
}

template <uint32_t X, uint32_t W, uint32_t Columns>
inline void close_partial(uint32_t x, uint32_t dst) {
    if constexpr (X == 0) {
        if constexpr (INK_MOE_SUM == 1) {
            if (x == 71 && dst + Columns == 2) {
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
            }
        } else if constexpr (Columns == 1) {
            if (x == 71) {
                merge_quarter<0, 1>();
                merge_quarter<2, 3>();
                add_binary_tile_init();
                add_binary_tile(0, 2, dst);
                if (dst == 0) {
                    keep_sum<4>();
                    init_precise<X, W>();
                } else {
                    restore_sum<4>(0);
                }
            }
        } else if (x == 35 || x == 71) {
            merge_quarter<0, 2>();
            merge_quarter<1, 3>();
            if (x == 35) {
                keep_sum<4, 2>();
                init_precise<X, W, 2>();
            } else {
                restore_sum<4, 2>(2);
                add_binary_tile_init();
                add_binary_tile(2, 0, 0);
                add_binary_tile(3, 1, 1);
            }
        }
    } else if constexpr (INK_MOE_SUM != 3) {
        if (x % 9 == 8) {
            // The input visits experts in increasing ID order. Merge
            // exactly one expert per tile so absent routes add only zero.
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            if constexpr (Columns == 2) {
                add_binary_tile(1, 3, 1);
            }
        }
    }
}
#endif

// UNPACK hands the source address to PACK only after all producer
// credits for this tile are visible. CB60 is private to this projection.
template <uint32_t X, uint32_t W, uint32_t Columns = 1>
inline void precise_product(uint32_t x, uint32_t w, uint32_t dst) {
#if defined(INK_MOE_SUM) && INK_MOE_SUM != 3
    if constexpr (X == 47) {
        if (x && x % 9 == 0) {
            keep_sum<49>();
            restore_sum<49>(0);
            init_precise<X, W>();
        }
    }
#endif
#ifdef INK_MOE_WEIGHT_MASK
#ifdef INK_MOE_SUM
    packed_weights<X, W, Columns>(x, w, partial_dst<X, Columns>(x, dst));
    close_partial<X, W, Columns>(x, dst);
#else
    packed_weights<X, W, Columns>(x, w, dst);
#endif
#else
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
#if defined(INK_MOE_MASK_LOW) && defined(INK_MOE_FINE_A)
    const auto* src = reinterpret_cast<const uint32_t*>(addr);
    auto* staging = reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4);
    constexpr bool fine = (X == 47 || X == 56);
    if constexpr (fine) {
        residual_terms(src, staging);
    }
    masked_input<fine>(src, staging);
#elif defined(INK_MOE_CACHE_LINE)
    masked_input<X == 47>(
        reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4));
#else
    masked_input(reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4));
#ifdef INK_MOE_FINE_A
    if constexpr (X == 47 || X == 56) {
        residual_terms(
            reinterpret_cast<const uint32_t*>(addr), reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4));
    }
#endif
#endif
#endif
    split.push_back(8);
    split.wait_front(8);
#ifdef INK_MOE_SUM
    matmul_block_k<true>(60, W, 0, w, partial_dst<X, Columns>(x, dst), 0, Columns, 1, 8, 8, 0);
    split.pop_front(8);
    close_partial<X, W, Columns>(x, dst);
#else
    matmul_block_k<true>(60, W, 0, w, dst, 0, Columns, 1, 8, 8, 0);
    split.pop_front(8);
#endif
#endif
}
}  // namespace ink::moe
