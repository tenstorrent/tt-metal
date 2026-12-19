// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::attn {
#if defined(TRISC_PACK) && defined(__riscv_vector)
// Keep one nonzero in each aligned group of eight K channels. A plane
// contains the selected column and its copy eight columns later in
// every 16-channel face row. The high word encoding stays opaque here.
__attribute__((noinline)) inline void split_high(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
#ifdef INK_LANE4
    constexpr unsigned vl = 32;
    auto from = reinterpret_cast<const uint16_t*>(src);
    auto to = reinterpret_cast<uint16_t*>(dst);
#pragma GCC unroll 1
    for (unsigned i = 0; i < 1024; i += vl) {
        // Recompute the lane selector locally. Hoisting all eight
        // predicates across iterations requires a vector stack spill.
        unsigned bits = 7;
        asm volatile("" : "+r"(bits));
        const auto columns = __riscv_vand_vx_u16m4(__riscv_vid_v_u16m4(vl), bits, vl);
        auto x = __riscv_vle16_v_u16m4(from + i, vl);
        auto put = [&](unsigned p) {
            auto blank = __riscv_vmsne_vx_u16m4_b4(columns, p, vl);
            auto plane = __riscv_vmerge_vxm_u16m4(x, 0, blank, vl);
            __riscv_vse16_v_u16m4(to + i + p * 1024, plane, vl);
        };
        put(0);
        put(1);
        put(2);
        put(3);
        put(4);
        put(5);
        put(6);
        put(7);
    }
#elif defined(INK_MERGE64)
    constexpr unsigned vl = 32;
    const auto columns = __riscv_vand_vx_u32m8(__riscv_vid_v_u32m8(vl), 3, vl);
    auto mask = [&](unsigned p) { return __riscv_vmsne_vx_u32m8_b4(columns, p, vl); };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    for (unsigned i = 0; i < 512; i += vl) {
        auto x = __riscv_vle32_v_u32m8(src + i, vl);
        auto put = [&](unsigned p, vbool4_t use) {
            auto two = __riscv_vmerge_vxm_u32m8(x, 0, use, vl);
            __riscv_vse32_v_u32m8(dst + i + p * 512, __riscv_vand_vx_u32m8(two, 65535, vl), vl);
            __riscv_vse32_v_u32m8(dst + i + (p + 1) * 512, __riscv_vand_vx_u32m8(two, 0xffff0000, vl), vl);
        };
        put(0, a);
        put(2, b);
        put(4, c);
        put(6, d);
    }
#elif defined(INK_MERGE32)
    constexpr unsigned vl = 16;
    const auto columns = __riscv_vand_vx_u32m4(__riscv_vid_v_u32m4(vl), 3, vl);
    auto mask = [&](unsigned p) { return __riscv_vmsne_vx_u32m4_b8(columns, p, vl); };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    for (unsigned i = 0; i < 512; i += vl) {
        auto x = __riscv_vle32_v_u32m4(src + i, vl);
        auto put = [&](unsigned p, vbool8_t use) {
            auto two = __riscv_vmerge_vxm_u32m4(x, 0, use, vl);
            __riscv_vse32_v_u32m4(dst + i + p * 512, __riscv_vand_vx_u32m4(two, 65535, vl), vl);
            __riscv_vse32_v_u32m4(dst + i + (p + 1) * 512, __riscv_vand_vx_u32m4(two, 0xffff0000, vl), vl);
        };
        put(0, a);
        put(2, b);
        put(4, c);
        put(6, d);
    }
#else
    constexpr unsigned vl = 8;
    const auto columns = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        auto use = __riscv_vmseq_vx_u32m2_b16(columns, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), p % 2 ? 0xffff0000u : 65535u, use, vl);
    };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    const auto e = mask(4), f = mask(5), g = mask(6), h = mask(7);
    for (unsigned i = 0; i < 512; i += vl) {
        auto x = __riscv_vle32_v_u32m2(src + i, vl);
        auto put = [&](unsigned p, vuint32m2_t m) {
            __riscv_vse32_v_u32m2(dst + i + p * 512, __riscv_vand_vv_u32m2(x, m, vl), vl);
        };
        put(0, a);
        put(1, b);
        put(2, c);
        put(3, d);
        put(4, e);
        put(5, f);
        put(6, g);
        put(7, h);
    }
#endif
}
#ifdef INK_STRIDE_PV
#if !defined(INK_CACHE_PLANES) || !defined(INK_CACHE_REL) || !defined(INK_PREFETCH_PLANES)
#error "Strided masks need exclusive use of the two eight-tile slots during PV"
#endif
// Every group of eight K values belongs to a different sparse tile.
// Two neighboring live values are 1025 FP16 words apart. Reuse all
// other zero words in CB59 across each page and every query block.
__attribute__((noinline)) inline void strided_planes(
    const uint32_t* __restrict__ src, [[maybe_unused]] uint16_t* __restrict__ pair, uint16_t* __restrict__ dst) {
#pragma GCC unroll 4
    for (unsigned i = 0; i < 1024; i += 8) {
#ifdef INK_SPLIT_PV
        auto both = __riscv_vle32_v_u32m2(src + i, 8);
        auto high = __riscv_vnsrl_wx_u16m1(both, 16, 8);
        auto low = __riscv_vnsrl_wx_u16m1(both, 0, 8);
        __riscv_vse16_v_u16m1(pair + i, high, 8);
        __riscv_vse16_v_u16m1(pair + i + 4096, low, 8);
#else
        auto high = __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t*>(src) + i, 8);
#endif
        __riscv_vsse16_v_u16m1(dst + i, 2050, high, 8);
    }
}
#endif
#ifdef INK_SPLIT_PV
// Separate the two FP16 fields written by SFPU exactly once. Publish
// the independent high planes first, then the eight ordinary tiles for
// the remaining three products.
__attribute__((noinline)) inline void split_high_probability(
    const uint32_t* __restrict__ src, uint16_t* __restrict__ pair, uint32_t* __restrict__ dst) {
    constexpr unsigned vl = 8;
    const auto columns = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        auto use = __riscv_vmseq_vx_u32m2_b16(columns, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), p % 2 ? 0xffff0000u : 65535u, use, vl);
    };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    const auto e = mask(4), f = mask(5), g = mask(6), h = mask(7);
#pragma GCC unroll 1
    for (unsigned i = 0; i < 512; i += vl) {
        auto bits = __riscv_vle32_v_u32m4(src + 2 * i, 2 * vl);
        auto high = __riscv_vnsrl_wx_u16m2(bits, 16, 2 * vl);
        __riscv_vse16_v_u16m2(pair + 2 * i, high, 2 * vl);
        __riscv_vse16_v_u16m2(pair + 4096 + 2 * i, __riscv_vnsrl_wx_u16m2(bits, 0, 2 * vl), 2 * vl);
        auto x = __riscv_vreinterpret_v_u16m2_u32m2(high);
        auto put = [&](unsigned p, vuint32m2_t m) {
            __riscv_vse32_v_u32m2(dst + i + p * 512, __riscv_vand_vv_u32m2(x, m, vl), vl);
        };
        put(0, a);
        put(1, b);
        put(2, c);
        put(3, d);
        put(4, e);
        put(5, f);
        put(6, g);
        put(7, h);
    }
}
#endif
#ifdef INK_HEAD_PLANES
// Narrow QK, relative and PV each consume at most three live rows,
// in the top pair of faces. SDPA reads only those rows downstream.
// No output element depends on another row of a matrix product.
__attribute__((noinline)) inline void split_heads_input(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
#ifdef INK_HEAD_VECTOR
    constexpr unsigned vl = 24;
    const auto columns = __riscv_vand_vx_u32m8(__riscv_vid_v_u32m8(vl), 3, vl);
    auto mask = [&](unsigned p) { return __riscv_vmsne_vx_u32m8_b4(columns, p, vl); };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    unsigned end = head_face;
    asm volatile("" : "+r"(end));
#pragma GCC unroll 1
    for (unsigned i = 0; i < end; i += head_face / 2) {
        auto x = __riscv_vle32_v_u32m8(src + i, vl);
        auto put = [&](unsigned p, vbool4_t use) {
            auto two = __riscv_vmerge_vxm_u32m8(x, 0, use, vl);
            __riscv_vse32_v_u32m8(dst + i + p * (head_elements / 2), __riscv_vand_vx_u32m8(two, 65535, vl), vl);
            __riscv_vse32_v_u32m8(
                dst + i + (p + 1) * (head_elements / 2), __riscv_vand_vx_u32m8(two, 0xffff0000, vl), vl);
        };
        put(0, a);
        put(2, b);
        put(4, c);
        put(6, d);
    }
#else
    constexpr unsigned vl = 8;
    const auto columns = __riscv_vand_vx_u32m2(__riscv_vid_v_u32m2(vl), 3, vl);
    auto mask = [&](unsigned p) {
        auto use = __riscv_vmseq_vx_u32m2_b16(columns, p / 2, vl);
        return __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), p % 2 ? 0xffff0000u : 65535u, use, vl);
    };
    const auto a = mask(0), b = mask(1), c = mask(2), d = mask(3);
    const auto e = mask(4), f = mask(5), g = mask(6), h = mask(7);
    for (unsigned t = 0; t < 6; ++t) {
        unsigned i = t / 3 * (head_face / 2) + (t % 3) * 8;
        auto x = __riscv_vle32_v_u32m2(src + i, vl);
        auto put = [&](unsigned p, vuint32m2_t m) {
            __riscv_vse32_v_u32m2(dst + i + p * (head_elements / 2), __riscv_vand_vv_u32m2(x, m, vl), vl);
        };
        put(0, a);
        put(1, b);
        put(2, c);
        put(3, d);
        put(4, e);
        put(5, f);
        put(6, g);
        put(7, h);
    }
#endif
}
#endif

#endif

#ifdef INK_HEAD_CACHE
#ifndef INK_TINY_HEADS
#error "Narrow cached query masks require 8x32 operands"
#endif
// Twenty KiB per worker, including the relative operand. Keep the four
// query tiles and their relative tile packed until the last page retires.
constexpr unsigned head_cache_tiles = 5 * 8;
inline void cache_head_planes() {
    DataflowBuffer cached(58);
    cached.reserve_back(head_cache_tiles);
    [[maybe_unused]] auto address = DataflowBuffer(18).get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto src = reinterpret_cast<const uint32_t*>(address);
    auto dst = reinterpret_cast<uint32_t*>(cached.get_write_ptr() << 4);
    for (unsigned j = 0; j < 5; ++j) {
        unsigned tile = j < 4 ? j : vector_tiles;
        split_heads_input(src + tile * (head_elements / 2), dst + 8 * j * (head_elements / 2));
    }
#endif
    cached.push_back(head_cache_tiles);
    cached.wait_front(head_cache_tiles);
}
#endif

#ifdef INK_CACHE_PLANES
// Every visible page uses the same four query tiles. Expand their high
// terms once per query block before the first QK and retire them together.
#ifdef INK_AHEAD_KV
// CB58 shares the disused KV input storage. Its other four tiles
// serve as padding so each reservation wraps exactly once per block.
constexpr unsigned cache_tiles = 36;
#else
constexpr unsigned cache_tiles = 32;
#endif
template <unsigned Input = 4, unsigned Tiles = 4>
inline void cache_query_planes() {
    DataflowBuffer q(Input), cached(58);
    q.wait_front(Tiles);
    cached.reserve_back(cache_tiles);
    [[maybe_unused]] auto address = q.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto src = reinterpret_cast<const uint32_t*>(address);
    auto dst = reinterpret_cast<uint32_t*>(cached.get_write_ptr() << 4);
    for (unsigned j = 0; j < Tiles; ++j) {
        split_high(src + j * 512, dst + j * 4096);
    }
#endif
    cached.push_back(cache_tiles);
    cached.wait_front(cache_tiles);
}
#endif

#ifdef INK_TYPED_PLANES
constexpr bool plane_mop = true;
#else
constexpr bool plane_mop = false;
#endif
// The probability and query buffers have four contiguous high tiles.
// Get their base once per product, outside the loop that consumes planes.
// This lets PACK create the next group while UNPACK uses the current one.
template <unsigned A, unsigned B, bool Transpose>
struct PlaneInput {
#ifdef INK_SPLIT_PV
    static constexpr unsigned input = A == 8 && !Transpose ? 19 : A;
#else
    static constexpr unsigned input = A;
#endif
#ifdef INK_PREFETCH_PLANES
    static constexpr bool prefetch = A == 8 && !Transpose;
#elif defined(INK_PREFETCH_HEAD_PLANES)
#ifndef INK_TINY_HEADS
#error "Head-plane prefetch requires the tiny operand layout"
#endif
#ifdef INK_HEAD_CACHE
    static constexpr bool prefetch = A == 25;
#else
    static constexpr bool prefetch = A == 25 || (A == 18 && B == 21);
#endif
#else
    static constexpr bool prefetch = false;
#endif
    static unsigned base() {
        if constexpr (prefetch) {
            return DataflowBuffer(input).get_tile_address(0);
        }
        return 0;
    }
    static unsigned address(unsigned base_address, unsigned tile) {
        if constexpr (prefetch) {
            constexpr unsigned bytes = input == 19 ? 4096 : head_elements * 2;
            return base_address + tile * bytes;
        }
        return DataflowBuffer(input).get_tile_address(tile);
    }
};
template <unsigned A, unsigned B, bool Transpose, unsigned Columns = 4>
inline void high_product(unsigned activation, unsigned weights, unsigned base) {
#ifdef INK_HEAD_CACHE
    if constexpr (A == 18 && Transpose) {
        const unsigned index = B == 23 ? 4 : activation;
        matmul_block_k<plane_mop>(58, B, index * 8, weights, 0, Transpose, Columns, 1, 8, 8, 0);
        return;
    }
#endif
#ifdef INK_CACHE_PLANES
#ifdef INK_CACHE_REL
    if constexpr ((A == 4 || A == 5) && Transpose) {
#else
    if constexpr (A == 4 && Transpose) {
#endif
        matmul_block_k<plane_mop>(58, B, activation * 8, weights, 0, Transpose, Columns, 1, 8, 8, 0);
        return;
    }
#endif
#ifdef INK_EDGE_PV
    if constexpr (A == 8 && !Transpose) {
#ifdef INK_EDGE4_PV
        constexpr unsigned direct_tiles = 4;
#else
        constexpr unsigned direct_tiles = 3;
#endif
        if (activation < direct_tiles) {
            matmul_block_k<plane_mop>(27, B, activation * 8, weights, 0, Transpose, Columns, 1, 8, 8, 0);
            return;
        }
    }
#endif
    DataflowBuffer planes(59);
    [[maybe_unused]] auto source = PlaneInput<A, B, Transpose>::address(base, activation);
    planes.reserve_back(8);
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_STRIDE_PV
    if constexpr (A == 8 && !Transpose) {
        strided_planes(
            reinterpret_cast<const uint32_t*>(source),
            reinterpret_cast<uint16_t*>(DataflowBuffer(A).get_write_ptr() << 4) + activation * 1024,
            reinterpret_cast<uint16_t*>(planes.get_write_ptr() << 4));
    } else
#elif defined(INK_SPLIT_PV)
    if constexpr (A == 8 && !Transpose) {
        split_high_probability(
            reinterpret_cast<const uint32_t*>(source),
            reinterpret_cast<uint16_t*>(DataflowBuffer(A).get_write_ptr() << 4) + activation * 1024,
            reinterpret_cast<uint32_t*>(planes.get_write_ptr() << 4));
    } else
#endif
#ifdef INK_HEAD_PLANES
        if constexpr (A == 18 || A == 25) {
        split_heads_input(
            reinterpret_cast<const uint32_t*>(source), reinterpret_cast<uint32_t*>(planes.get_write_ptr() << 4));
    } else
#endif
    {
        split_high(reinterpret_cast<const uint32_t*>(source), reinterpret_cast<uint32_t*>(planes.get_write_ptr() << 4));
    }
#endif
    planes.push_back(8);
    planes.wait_front(8);
    matmul_block_k<plane_mop>(59, B, 0, weights, 0, Transpose, Columns, 1, 8, 8, 0);
    planes.pop_front(8);
}
}  // namespace ink::attn
