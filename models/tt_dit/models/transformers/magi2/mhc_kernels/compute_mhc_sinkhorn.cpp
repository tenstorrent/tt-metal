// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn normalisations, the same tile sequence as ops_magi2.MHCSinkhorn's ttnn ops: per token-tile and
// per step k (2 * iters steps, column sums first),
//     s = m @ K_k            (FPU matmul, HiFi4, fp32 dest; K = 0/1 column-sum / row-sum matrix, as ttnn.matmul)
//     m = m / (s + eps)      (fp32 SFPU add and divide, m copied to dest exactly, as ttnn.add / ttnn.divide)
// m lives in two fp32 CBs written together: *_MM feeds the matmul, *_CP the unpack-to-dest copy (fp32 exact).
// The first step reads the reader's CBs (IN_*), the others this kernel's own (A_*); the last packs to OUT.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_IN_MM = get_compile_time_arg_val(0);
constexpr uint32_t CB_IN_CP = get_compile_time_arg_val(1);
constexpr uint32_t CB_K = get_compile_time_arg_val(2);
constexpr uint32_t CB_A_MM = get_compile_time_arg_val(3);
constexpr uint32_t CB_A_CP = get_compile_time_arg_val(4);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t STEPS = get_compile_time_arg_val(6);  // 2 * iterations
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(7);

constexpr uint32_t D_M = 0, D_S = 1;

FORCE_INLINE void step(uint32_t in_mm, uint32_t in_cp, uint32_t k_tile, uint32_t out_a, uint32_t out_b) {
    CircularBuffer cbmm(in_mm), cbcp(in_cp), cba(out_a), cbb(out_b);
    cbmm.wait_front(1);
    cbcp.wait_front(1);
    tile_regs_acquire();
    matmul_init(in_mm, CB_K);
    matmul_tiles(in_mm, CB_K, 0, k_tile, D_S);
    copy_init(in_cp);
    copy_tile(in_cp, 0, D_M);
    binop_with_scalar_tile_init();
    add_unary_tile(D_S, EPS_BITS);
    div_binary_tile_init();
    div_binary_tile(D_M, D_S, D_M);
    tile_regs_commit();
    cbmm.pop_front(1);
    cbcp.pop_front(1);
    tile_regs_wait();
    cba.reserve_back(1);
    pack_tile(D_M, out_a);
    cba.push_back(1);
    if (out_b != out_a) {
        cbb.reserve_back(1);
        pack_tile(D_M, out_b);
        cbb.push_back(1);
    }
    tile_regs_release();
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN_MM, CB_K, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbk(CB_K);
    cbk.wait_front(2);  // tile 0: column sums, tile 1: row sums
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t k = 0; k < STEPS; ++k) {
            const uint32_t in_mm = k == 0 ? CB_IN_MM : CB_A_MM;
            const uint32_t in_cp = k == 0 ? CB_IN_CP : CB_A_CP;
            if (k + 1 == STEPS) {
                step(in_mm, in_cp, k & 1, CB_OUT, CB_OUT);
            } else {
                step(in_mm, in_cp, k & 1, CB_A_MM, CB_A_CP);
            }
        }
    }
    cbk.pop_front(2);
}
