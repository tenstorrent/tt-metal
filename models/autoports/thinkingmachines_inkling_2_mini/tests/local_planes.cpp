// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../tt/kernels/gemm.hpp"
#ifdef INK_LOCAL_HALF
#include "../tt/attention/half.hpp"
#endif
#ifdef INK_STATIONARY
#include "../tt/decoder/stationary.hpp"
#endif
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_PACK
#include <riscv_vector.h>

// All eight destinations have a permanent pattern of zeros. Reusing a
// slot requires only replacing its 64 nonzero rows, 32 bytes at a time.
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
#pragma GCC unroll 8
        for (unsigned lane = 0; lane < 8; ++lane) {
            unsigned word = base + 8 * lane;
            auto row = __riscv_vle32_v_u32m2(src + word, 8);
            __riscv_vse32_v_u32m2(dst + word + 512 * lane, row, 8);
        }
    }
}
#endif

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    DataflowBuffer x(0), w(1), y(16), split(2);
#ifdef INK_STATIONARY
    matmul_block_init<true>(0, 2, 0, 1, 1, 8);
#else
    matmul_block_init(0, 2);
#endif
#ifdef INK_LOCAL_HALF
    ink::attn::half_inputs();
#endif
#ifdef INK_THREE_SLOTS
    constexpr unsigned step = 24;
    constexpr unsigned slots = 3;
#else
    constexpr unsigned step = 8;
    constexpr unsigned slots = 2;
#endif
    tile_regs_acquire();
    for (unsigned k = 0; k < 72; k += step) {
        x.wait_front(k + step);
#ifdef INK_LOCAL_PLANES
        w.wait_front(step);
        [[maybe_unused]] const auto src = w.get_tile_address(0);
#endif
        for (unsigned j = 0; j < step; ++j) {
#ifdef INK_LOCAL_PLANES
            split.reserve_back(8);
#ifdef TRISC_PACK
            scatter(
                reinterpret_cast<const uint32_t*>(src + 2048 * j),
                reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4),
                k + j < slots);
#endif
            split.push_back(8);
#endif
            split.wait_front(8);
#ifdef INK_SUM_EIGHTHS
            [[maybe_unused]] const unsigned dest = (k + j) / 9;
#elif defined(INK_SUM_QUARTERS)
            const unsigned dest = (k + j) / 18;
#else
            const unsigned dest = 0;
#endif
#ifdef INK_STATIONARY
            ckernel::stationary_product<2>(k + j, dest);
#else
            for (unsigned lane = 0; lane < 8; ++lane) {
#ifdef INK_SUM_LANES
                matmul_block(0, 2, k + j, lane, lane, 0, 1, 1, 1);
#else
                matmul_block(0, 2, k + j, lane, dest, 0, 1, 1, 1);
#endif
            }
#endif
            split.pop_front(8);
        }
#ifdef INK_LOCAL_PLANES
        w.pop_front(step);
#endif
    }
#if defined(INK_SUM_QUARTERS) || defined(INK_SUM_EIGHTHS)
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
#ifdef INK_SUM_EIGHTHS
    add_binary_tile(4, 5, 4);
    add_binary_tile(6, 7, 6);
    add_binary_tile(4, 6, 4);
    add_binary_tile(0, 4, 0);
#endif
#endif
    tile_regs_commit();
    x.pop_front(72);
    y.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    y.push_back(1);
}
#else
#include "../tt/kernels/stream.hpp"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto w = TensorAccessor(args, get_arg_val<uint32_t>(0));
    ink::stream<2, 576, 8>(w, get_arg_val<uint32_t>(1) * 576);
}
#endif
