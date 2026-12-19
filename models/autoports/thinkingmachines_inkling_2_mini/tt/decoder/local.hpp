// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../kernels/gemm.hpp"
#ifdef INK_HALF_QKV
#include "../attention/half.hpp"
#endif
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_PACK
#include <riscv_vector.h>
#endif
namespace ink::local {
#ifdef TRISC_PACK

// All eight destinations have a permanent pattern of zeros. Reusing a
// slot requires only replacing its 64 nonzero rows, 32 bytes at a time.
template <bool Packed = false>
__attribute__((noinline)) void scatter(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, bool init) {
    if (init) {
        const auto zero = __riscv_vmv_v_x_u32m8(0, 32);
        for (unsigned i = 0; i < 4096; i += 32) {
            __riscv_vse32_v_u32m8(dst + i, zero, 32);
        }
    }
    // A tile contains four 16x16 faces. Each face starts at a
    // contraction index divisible by eight.
    for (unsigned base = 0; base < 512; base += 64) {
        if constexpr (Packed) {
#pragma GCC unroll 2
            for (unsigned lane = 0; lane < 8; lane += 4) {
                const auto rows = __riscv_vle32_v_u32m8(src + base + 8 * lane, 32);
                auto* slot = dst + base + 520 * lane;
                __riscv_vse32_v_u32m2(slot, __riscv_vget_v_u32m8_u32m2(rows, 0), 8);
                __riscv_vse32_v_u32m2(slot + 520, __riscv_vget_v_u32m8_u32m2(rows, 1), 8);
                __riscv_vse32_v_u32m2(slot + 1040, __riscv_vget_v_u32m8_u32m2(rows, 2), 8);
                __riscv_vse32_v_u32m2(slot + 1560, __riscv_vget_v_u32m8_u32m2(rows, 3), 8);
            }
        } else {
#pragma GCC unroll 8
            for (unsigned lane = 0; lane < 8; ++lane) {
                unsigned word = base + 8 * lane;
                auto row = __riscv_vle32_v_u32m2(src + word, 8);
                __riscv_vse32_v_u32m2(dst + word + 512 * lane, row, 8);
            }
        }
    }
}
#endif

// UNPACK passes the address of one contiguous region to PACK. The
// address stays valid until UNPACK retires every derivative tile.
// Two resident wide slots, three when sharing CB3 in the decoder.
template <bool Wide, bool Interleaved = false>
inline void product(uint32_t src, uint32_t k, bool init) {
    DataflowBuffer split(60);
    split.reserve_back(8);
#ifdef TRISC_PACK
#ifdef INK_QKV_LOAD
    constexpr bool packed = Interleaved;
#else
    constexpr bool packed = false;
#endif
    scatter<packed>(
        reinterpret_cast<const uint32_t*>(src), reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4), init);
#endif
    split.push_back(8);
    split.wait_front(8);
#ifdef INK_GROUP_QKV
#ifndef INK_LANE_QKV
#error Four-column products require lane partial sums
#endif
    // Low terms use the second row of DST, even for adjacent inputs.
    // Each destination receives lane l then l+4, as in the scalar loop.
    if constexpr (Wide) {
        for (unsigned lane = 0; lane < 8; lane += 4) {
            if constexpr (Interleaved) {
                matmul_block(0, 60, 2 * k, lane, 0, 0, 4, 2, 1);
            } else {
                matmul_block<true>(0, 60, k, lane, 0, 0, 4, 1, 1);
                matmul_block<true>(0, 60, k + 72, lane, 4, 0, 4, 1, 1);
            }
        }
        split.pop_front(8);
        return;
    }
#endif
    for (unsigned lane = 0; lane < 8; ++lane) {
        // The distributed pull reads high and low faces in adjacent
        // tiles. The replicated path uses two contiguous 72-tile banks.
        const unsigned high = Interleaved ? 2 * k : k;
#ifdef INK_LANE_QKV
        const unsigned group = lane % 4;
#else
        const unsigned group = k / 18;
#endif
#ifdef INK_QKV_PAIR
        if constexpr (Interleaved) {
            // One unpack of RHS for consecutive high and low activation tiles.
            matmul_block<true>(0, 60, high, lane, 2 * group, 0, 1, 2, 1);
            continue;
        }
#endif
        matmul_block(0, 60, high, lane, group, 0, 1, 1, 1);
        if constexpr (Wide) {
            matmul_block(0, 60, high + (Interleaved ? 1 : 72), lane, 4 + group, 0, 1, 1, 1);
        }
    }
    split.pop_front(8);
}

template <unsigned Stride = 1>
inline void finish(unsigned start, unsigned out) {
#ifdef INK_QKV_SIGNS
    sub_binary_tile_init();
    sub_binary_tile(start, start + Stride, start);
    sub_binary_tile(start + 2 * Stride, start + 3 * Stride, start + 2 * Stride);
    add_binary_tile_init();
#else
    add_binary_tile_init();
    add_binary_tile(start, start + Stride, start);
    add_binary_tile(start + 2 * Stride, start + 3 * Stride, start + 2 * Stride);
#endif
    add_binary_tile(start, start + 2 * Stride, out);
}

inline void streamed() {
    DataflowBuffer x(0), w(48);
    x.wait_front(72);
    reconfig_data_format<SrcOrder::Reverse>(0, 60);
    matmul_block_init(0, 60);
#ifdef INK_HALF_QKV
    attn::half_inputs<false>();
#endif
    tile_regs_acquire();
    for (unsigned k = 0; k < 72; k += 24) {
        w.wait_front(24);
        const auto address = w.get_tile_address(0);
        for (unsigned j = 0; j < 24; ++j) {
            product<false>(address + j * 2048, k + j, k + j < 3);
        }
        w.pop_front(24);
    }
    finish(0, 0);
    x.pop_front(72);
}

template <bool Interleaved = false>
inline void resident(unsigned slot, bool init) {
    const auto address = DataflowBuffer(1).get_tile_address(slot * 72);
    for (unsigned k = 0; k < 72; ++k) {
        product<true, Interleaved>(address + k * 2048, k, init && k < 2);
    }
#if defined(INK_QKV_PAIR) && !defined(INK_GROUP_QKV)
    if constexpr (Interleaved) {
        finish<2>(0, 0);
        finish<2>(1, 1);
        return;
    }
#endif
    finish(0, 0);
    finish(4, 1);
}
}  // namespace ink::local
