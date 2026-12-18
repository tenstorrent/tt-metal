// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/gemm.hpp"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_PACK
#include <riscv_vector.h>
namespace ink::control {
// Two groups of eight tiles alternate. Each 16x16 face row keeps
// its original offset and moves to the tile for its contraction lane.
static __attribute__((noinline)) void scatter(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, bool init) {
    if (init) {
        const auto zero = __riscv_vmv_v_x_u32m8(0, 32);
        for (unsigned i = 0; i < 4096; i += 32) {
            __riscv_vse32_v_u32m8(dst + i, zero, 32);
        }
    }
    for (unsigned base = 0; base < 512; base += 64) {
#pragma GCC unroll 8
        for (unsigned lane = 0; lane < 8; ++lane) {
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
inline void merge_dense_tile() {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, merge_dense, (8), 0, VectorMode::RC));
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
    bool Quad>
inline void local_projection() {
    static_assert(K % Block == 0 && (Rows == 1 || Rows == 4));
    static_assert(!Quad || Rows == 1);
    DataflowBuffer x(X), w(W), split(S), y(Y);
    matmul_block_init(X, S);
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
                split.reserve_back(8);
#ifdef TRISC_PACK
                scatter(
                    reinterpret_cast<const uint32_t*>(src + j * 2048),
                    reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4),
                    k + j < 2);
#endif
                split.push_back(8);
            }
            split.wait_front(8);
            for (unsigned lane = 0; lane < 8; ++lane) {
                for (unsigned r = 0; r < Rows; ++r) {
                    matmul_block(X, S, (k + j) * Rows + r, lane, Quad ? lane % 4 : r, 0, 1, 1, 1);
                }
            }
            split.pop_front(8);
        }
        if constexpr (Local) {
            w.pop_front(Block);
        }
    }
    if constexpr (Quad) {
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

// Three columns of the forget projection followed by three gain columns.
// Each pair of contraction tiles shares the same two activation tiles.
template <unsigned X, unsigned W, unsigned S, unsigned Y, bool Local, bool Single>
inline void local_up() {
    DataflowBuffer x(X), w(W), split(S), y(Y);
    matmul_block_init(X, Single ? W : S);
    x.wait_front(2);
    for (unsigned half = 0; half < 2; ++half) {
        tile_regs_acquire();
        if constexpr (Local || Single) {
            w.wait_front(6);
        }
        [[maybe_unused]] unsigned src = 0;
        if constexpr (Local) {
            src = w.get_tile_address(0);
        }
        for (unsigned j = 0; j < 6; ++j) {
            if constexpr (Single) {
                matmul_block(X, W, j % 2, j, j / 2, 0, 1, 1, 1);
            } else {
                if constexpr (Local) {
                    split.reserve_back(8);
#ifdef TRISC_PACK
                    scatter(
                        reinterpret_cast<const uint32_t*>(src + j * 2048),
                        reinterpret_cast<uint32_t*>(split.get_write_ptr() << 4),
                        half == 0 && j < 2);
#endif
                    split.push_back(8);
                }
                split.wait_front(8);
                for (unsigned lane = 0; lane < 8; ++lane) {
                    matmul_block(X, S, j % 2, lane, j / 2, 0, 1, 1, 1);
                }
                split.pop_front(8);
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
