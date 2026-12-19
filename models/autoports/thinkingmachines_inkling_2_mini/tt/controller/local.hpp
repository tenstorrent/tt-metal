// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/gemm.hpp"
#ifdef INK_HALF_WO
#include "../attention/half.hpp"
#endif
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_PACK
#include <riscv_vector.h>
namespace ink::control {
// Two groups of eight tiles alternate. Each 16x16 face row keeps
// its original offset and moves to the tile for its contraction lane.
template <bool Pair = false>
static __attribute__((noinline)) void scatter(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, bool init, unsigned first = 0) {
    if (init) {
        const auto zero = __riscv_vmv_v_x_u32m8(0, 32);
        for (unsigned i = 0; i < 4096; i += 32) {
            __riscv_vse32_v_u32m8(dst + i, zero, 32);
        }
    }
    for (unsigned base = 0; base < 512; base += 64) {
#pragma GCC unroll 8
        for (unsigned i = 0; i < (Pair ? 4 : 8); ++i) {
            const unsigned lane = Pair ? first + (i / 2) * 4 + i % 2 : i;
            unsigned word = base + 8 * lane;
            auto row = __riscv_vle32_v_u32m2(src + word, 8);
            __riscv_vse32_v_u32m2(dst + word + 512 * lane, row, 8);
        }
    }
}
}  // namespace ink::control
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <unsigned N>
inline void merge_dense() {
#pragma GCC unroll 8
    for (unsigned j = 0; j < N; ++j) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[32];
        sfpi::vFloat c = sfpi::dst_reg[64];
        sfpi::vFloat d = sfpi::dst_reg[96];
        sfpi::dst_reg[0] = (a + b) + (c + d);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
namespace ckernel {
#ifdef INK_CTRL_UP_BLOCK
// A single activation tile stays fixed through eight consecutive
// weight masks. Run the eight updates into the original destination
// without resetting the matrix engine between lane positions.
template <unsigned X, unsigned S, bool Input = false>
ALWI void controller_up_product(
    unsigned input, unsigned dst, unsigned weight = 0, uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(S, X, call_line);
    UNPACK(({
        for (unsigned lane = 0; lane < 8; ++lane) {
            llk_unpack_AB_matmul(X, S, Input ? input + lane : input, Input ? weight : lane, 1, 1, 1);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(X, S, dst, 0, 1, 1, 8)));
}
#endif
template <unsigned First = 0>
inline void merge_dense_tile() {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, merge_dense, (8), First, VectorMode::RC));
}
}  // namespace ckernel

namespace ink::control {
template <
    unsigned X,
    unsigned W,
    unsigned S,
    unsigned Y,
    unsigned K,
    unsigned Block,
    unsigned Rows,
    bool Local,
    bool Quad,
    unsigned Slots = 2,
    unsigned Step = 8,
    bool Pair = false>
inline void local_projection([[maybe_unused]] bool initialize = true, unsigned first = 0) {
    static_assert(!Pair || (Local && Quad && K == 36));
    static_assert(K % Block == 0 && (Rows == 1 || Rows == 4));
    static_assert(!Quad || Rows == 1);
    static_assert(Step >= 8 && K % Slots == 0);
    DataflowBuffer x(X), w(W), split(S), y(Y);
#ifdef INK_CTRL_BLOCK
    constexpr bool block_down = K == 36;
#else
    constexpr bool block_down = false;
#endif
#if defined(INK_WO_MASK_BLOCK) || defined(INK_WO_MASK_PAIR) || defined(INK_WO_MASK_WAVE)
    constexpr bool block_wo = K == 24;
#else
    constexpr bool block_wo = false;
#endif
    constexpr bool blocked = Quad && (block_down || block_wo);
    matmul_block_init<blocked || Pair>(X, S, 0, Pair ? 2 : blocked ? 4 : 1, 1, 1);
#ifdef INK_HALF_WO
    if constexpr (X == 3 && K == 24) {
        attn::half_inputs<false>();
    }
#endif
    tile_regs_acquire();
    for (unsigned k = 0; k < K; k += Block) {
        x.wait_front((k + Block) * Rows);
        [[maybe_unused]] unsigned src = 0;
        if constexpr (Local) {
            w.wait_front(Block);
            src = w.get_tile_address(0);
        }
        for (unsigned j = 0; j < Block; ++j) {
            if constexpr (Local) {
                split.reserve_back(Step);
#ifdef TRISC_PACK
                scatter<Pair>(
                    reinterpret_cast<const uint32_t*>(src + j * 2048),
                    reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4),
                    initialize && k + j < Slots,
                    first);
#endif
                split.push_back(Step);
            }
            split.wait_front(Step);
            if constexpr (Pair) {
                matmul_block<true>(X, S, k + j, first, 0, 0, 2, 1, 1);
                matmul_block<true>(X, S, k + j, first + 4, 0, 0, 2, 1, 1);
            } else if constexpr (blocked) {
                // Each destination receives lane d and then lane d+4, in
                // exactly the order used by the eight individual calls.
                matmul_block<true>(X, S, k + j, 0, 0, 0, 4, 1, 1);
                matmul_block<true>(X, S, k + j, 4, 0, 0, 4, 1, 1);
            } else {
                for (unsigned lane = 0; lane < 8; ++lane) {
                    for (unsigned r = 0; r < Rows; ++r) {
                        matmul_block(X, S, (k + j) * Rows + r, lane, Quad ? lane % 4 : r, 0, 1, 1, 1);
                    }
                }
            }
            split.pop_front(Step);
        }
        if constexpr (Local) {
            w.pop_front(Block);
        }
    }
    if constexpr (Pair) {
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    } else if constexpr (Quad) {
        ckernel::merge_dense_tile();
    }
    tile_regs_commit();
    x.pop_front(K * Rows);
    y.reserve_back(Rows);
    tile_regs_wait();
    for (unsigned r = 0; r < Rows; ++r) {
        pack_tile(r, Y);
    }
    tile_regs_release();
    y.push_back(Rows);
}

#ifdef INK_CTRL_UP_INPUT
#if defined(TRISC_PACK) && defined(__riscv_vector)
// Place eight masks for each activation tile just above the two raw
// tiles. Every mask is shared by all six output columns. Each face
// retains both its original lane order and its active row count.
static __attribute__((noinline)) void mask_up_input(unsigned src_address, unsigned dst_address, unsigned rows) {
    const auto src = reinterpret_cast<const uint16_t*>(src_address);
    auto dst = reinterpret_cast<uint16_t*>(dst_address) + 2048;
#ifdef INK_CTRL_UP_VECTOR
    const auto col = __riscv_vand_vx_u16m4(__riscv_vid_v_u16m4(32), 7, 32);
#else
    const auto col = __riscv_vand_vx_u16m2(__riscv_vid_v_u16m2(16), 7, 16);
    const auto zero = __riscv_vmv_v_x_u16m2(0, 16);
    const auto mask = [&](unsigned i) {
        return __riscv_vmerge_vxm_u16m2(zero, 65535, __riscv_vmseq_vx_u16m2_b8(col, i, 16), 16);
    };
    const auto m0 = mask(0), m1 = mask(1), m2 = mask(2), m3 = mask(3);
    const auto m4 = mask(4), m5 = mask(5), m6 = mask(6), m7 = mask(7);
#endif
    for (unsigned f = 0; f < 8; ++f) {
        auto x = src + f * 256;
        auto y = dst + f / 4 * 8192 + f % 4 * 256;
#ifdef INK_CTRL_UP_VECTOR
        for (unsigned i = 0; i < rows * 16; i += 32) {
            const unsigned n = __riscv_vsetvl_e16m4(rows * 16 - i < 32 ? rows * 16 - i : 32);
            auto v = __riscv_vle16_v_u16m4(x + i, n);
#pragma GCC unroll 8
            for (unsigned lane = 0; lane < 8; ++lane) {
                auto skip = __riscv_vmsne_vx_u16m4_b4(col, lane, n);
                __riscv_vse16_v_u16m4(y + i + 1024 * lane, __riscv_vmerge_vxm_u16m4(v, 0, skip, n), n);
            }
        }
#else
        for (unsigned i = 0; i < rows * 16; i += 16) {
            auto v = __riscv_vle16_v_u16m2(x + i, 16);
            __riscv_vse16_v_u16m2(y + i + 0 * 1024, __riscv_vand_vv_u16m2(v, m0, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 1 * 1024, __riscv_vand_vv_u16m2(v, m1, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 2 * 1024, __riscv_vand_vv_u16m2(v, m2, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 3 * 1024, __riscv_vand_vv_u16m2(v, m3, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 4 * 1024, __riscv_vand_vv_u16m2(v, m4, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 5 * 1024, __riscv_vand_vv_u16m2(v, m5, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 6 * 1024, __riscv_vand_vv_u16m2(v, m6, 16), 16);
            __riscv_vse16_v_u16m2(y + i + 7 * 1024, __riscv_vand_vv_u16m2(v, m7, 16), 16);
        }
#endif
    }
}
#endif

template <unsigned X, unsigned W>
inline void input_up_half(unsigned half) {
    for (unsigned j = 0; j < 6; ++j) {
        unsigned input = 2 + 8 * (j % 2);
        unsigned weight = half * 6 + j;
#ifdef INK_CTRL_UP_BLOCK
        ckernel::controller_up_product<X, W, true>(input, j / 2, weight);
#else
        for (unsigned lane = 0; lane < 8; ++lane) {
            matmul_block(X, W, input + lane, weight, j / 2, 0, 1, 1, 1);
        }
#endif
    }
}
#endif

// Each up half uses the same two low-rank activation tiles, with three
// pairs of weights. Leave DST0..2 live for the gate activation.
template <unsigned X, unsigned S, unsigned Slots>
inline void masked_up_half([[maybe_unused]] unsigned src, unsigned half, [[maybe_unused]] bool initialize = true) {
    static_assert(6 % Slots == 0);
    DataflowBuffer split(S);
    for (unsigned j = 0; j < 6; ++j) {
        split.reserve_back(8);
#ifdef TRISC_PACK
        scatter(
            reinterpret_cast<const uint32_t*>(src + j * 2048),
            reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4),
            initialize && half == 0 && j < Slots);
#endif
        split.push_back(8);
        split.wait_front(8);
#ifdef INK_CTRL_UP_BLOCK
        ckernel::controller_up_product<X, S>(j % 2, j / 2);
#else
        for (unsigned lane = 0; lane < 8; ++lane) {
            matmul_block(X, S, j % 2, lane, j / 2, 0, 1, 1, 1);
        }
#endif
        split.pop_front(8);
    }
}

// Three columns of the forget projection followed by three gain columns.
// Each pair of contraction tiles shares the same two activation tiles.
template <unsigned X, unsigned W, unsigned S, unsigned Y, bool Local, bool Single>
inline void local_up() {
    DataflowBuffer x(X), w(W), split(S), y(Y);
#ifdef INK_CTRL_UP_BLOCK
    if constexpr (Local) {
        matmul_block_init<true>(X, S, 0, 1, 1, 8);
    } else
#endif
    {
        matmul_block_init(X, Single ? W : S);
    }
    x.wait_front(2);
    for (unsigned half = 0; half < 2; ++half) {
        tile_regs_acquire();
        if constexpr (Local || Single) {
            w.wait_front(6);
        }
        if constexpr (Local) {
            masked_up_half<X, S, 2>(w.get_tile_address(0), half);
        } else {
            for (unsigned j = 0; j < 6; ++j) {
                if constexpr (Single) {
                    matmul_block(X, W, j % 2, j, j / 2, 0, 1, 1, 1);
                } else {
                    split.wait_front(8);
                    for (unsigned lane = 0; lane < 8; ++lane) {
                        matmul_block(X, S, j % 2, lane, j / 2, 0, 1, 1, 1);
                    }
                    split.pop_front(8);
                }
            }
        }
        if constexpr (Local || Single) {
            w.pop_front(6);
        }
        tile_regs_commit();
        y.reserve_back(3);
        tile_regs_wait();
        for (unsigned j = 0; j < 3; ++j) {
            pack_tile(j, Y);
        }
        tile_regs_release();
        y.push_back(3);
    }
    x.pop_front(2);
}
}  // namespace ink::control
