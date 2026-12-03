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
#if SK_LOGITS && SK_MXK
#include "api/compute/binary_max_min.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#endif
#if SK_LOGITS
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/reconfig_data_format.h"
#endif

namespace {
#if SK_LOGITS
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
#endif

constexpr uint32_t CB_IN_MM = get_compile_time_arg_val(0);
constexpr uint32_t CB_IN_CP = get_compile_time_arg_val(1);
constexpr uint32_t CB_K = get_compile_time_arg_val(2);
constexpr uint32_t CB_A_MM = get_compile_time_arg_val(3);
constexpr uint32_t CB_A_CP = get_compile_time_arg_val(4);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t STEPS = get_compile_time_arg_val(6);  // 2 * iterations
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(7);

constexpr uint32_t D_M = 0, D_S = 1;

#if SK_HALF
// a36 "skq": a work unit is half a token-tile (16 token rows; the reader puts them in face 0, the other faces stay
// zero), so the SFPU ops run on face 0 only (VectorMode::None) and twice the cores share the tiles. Rows are
// independent (each row is one n x n matrix; K is block diagonal with zeros between the real columns and the pad).
constexpr VectorMode SK_VM = VectorMode::None;
#else
constexpr VectorMode SK_VM = VectorMode::RC;
#endif

FORCE_INLINE void div_vm(uint32_t a, uint32_t b, uint32_t o) {
    // div_binary_tile's call with the vector mode as a parameter
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_div,
        (APPROX, ckernel::BinaryOp::DIV, 8, DST_ACCUM_MODE),
        a,
        b,
        o,
        SK_VM)));
}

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
    add_unary_tile(D_S, EPS_BITS, SK_VM);
    div_binary_tile_init();
#if SK_HALF
    div_vm(D_M, D_S, D_M);
#else
    div_binary_tile(D_M, D_S, D_M);
#endif
#if SK_LOGITS
    if (out_a == CB_OUT) {  // the last step: rounded to bf16 in dest (as ttnn.typecast), packed to the bf16 output
        typecast_tile_init<F32, BF16>();
        typecast_tile<F32, BF16>(D_M);
    }
#endif
    tile_regs_commit();
    cbmm.pop_front(1);
    cbcp.pop_front(1);
    tile_regs_wait();
    cba.reserve_back(1);
#if SK_LOGITS
    pack_reconfig_data_format(out_a);
#endif
    pack_tile(D_M, out_a);
    cba.push_back(1);
    if (out_b != out_a) {
        cbb.reserve_back(1);
        pack_tile(D_M, out_b);
        cbb.push_back(1);
    }
    tile_regs_release();
}

#if SK_LOGITS && SK_MXK
// a42 "skmx": the row maxima of the logits tile made here (ttnn.max(h, -1, keepdim=True)'s values: a max is exact in
// any order): h copied to dest, transposed (exact), its rows folded pairwise by SFPU max (as compute_sumsq.cpp's
// adds), transposed back (column 0 = each row's max over the 32 columns), packed to CB_IN_MM for logits_to_m.
FORCE_INLINE void max_scratch() {
    binary_max_tile_init();
    binary_max_tile(D_S, 2, D_S);
}
FORCE_INLINE void row_max_to_mm() {
    constexpr uint32_t D_T = 2;
    CircularBuffer cbh(CB_IN_CP), cbmx(CB_IN_MM);
    cbh.wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_IN_CP);
    copy_init(CB_IN_CP);
    copy_tile(CB_IN_CP, 0, D_S);
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(D_S);
    copy_dest_values_init();
    for (uint32_t band = 0; band < 4; ++band) {
        copy_dest_rows(D_T, band, D_S, band + 4);  // rows 16-31 -> 0-15
    }
    max_scratch();
    copy_dest_values_init();
    copy_dest_rows(D_T, 0, D_S, 2);  // rows 8-15 -> 0-7
    copy_dest_rows(D_T, 1, D_S, 3);
    max_scratch();
    copy_dest_values_init();
    copy_dest_rows(D_T, 0, D_S, 1);  // rows 4-7 -> 0-3
    max_scratch();
    copy_dest_values_init();
    copy_dest_row(D_T, 0, D_S, 2);  // rows 2-3 -> 0-1
    copy_dest_row(D_T, 1, D_S, 3);
    max_scratch();
    copy_dest_values_init();
    copy_dest_row(D_T, 0, D_S, 1);  // row 1 -> 0
    max_scratch();
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(D_S);
    tile_regs_commit();
    tile_regs_wait();
    cbmx.reserve_back(1);
    pack_reconfig_data_format(CB_IN_MM);
    pack_tile(D_S, CB_IN_MM);
    cbmx.push_back(1);
    tile_regs_release();
}
#endif

#if SK_LOGITS
// a36 "hsk" (MHCSinkhorn.from_affine's ttnn ops before the steps): m = exp(h - mx), h (CB_IN_CP) and the row maxima
// mx (CB_IN_MM, column 0, broadcast over the columns) unpacked to dest exactly, fp32 SFPU subtract and exp (as
// ttnn.subtract / ttnn.exp on fp32), packed to both A CBs for the first step.
FORCE_INLINE void logits_to_m() {
    CircularBuffer cbmx(CB_IN_MM), cbh(CB_IN_CP), cba(CB_A_MM), cbb(CB_A_CP);
    cbmx.wait_front(1);
    cbh.wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_IN_CP);
    copy_init(CB_IN_CP);
    copy_tile(CB_IN_CP, 0, D_M);
    reconfig_data_format_srca(CB_IN_MM);
    unary_bcast_init<BroadcastType::COL>(CB_IN_MM);
    unary_bcast<BroadcastType::COL>(CB_IN_MM, 0, D_S);
    unary_bcast_uninit<BroadcastType::COL>(CB_IN_MM);
    // back to the matmul operand's format (fp32 -> tf32 source registers): the unpack-to-dest CBs' reconfig set the
    // source format to fp32, which the steps' matmul does not reset
    reconfig_data_format_srca(CB_A_MM);
    sub_binary_tile_init();
    sub_binary_tile(D_M, D_S, D_M, SK_VM);
    exp_tile_init<0u>();
    exp_tile<0u>(D_M, SK_VM);
    tile_regs_commit();
    cbmx.pop_front(1);
    cbh.pop_front(1);
    tile_regs_wait();
    cba.reserve_back(1);
    cbb.reserve_back(1);
    pack_reconfig_data_format(CB_A_MM);
    pack_tile(D_M, CB_A_MM);
    pack_tile(D_M, CB_A_CP);
    cba.push_back(1);
    cbb.push_back(1);
    tile_regs_release();
}
#endif

}  // namespace

void kernel_main() {
    // the matmul operands' formats (CB_A_MM: as CB_IN_MM without SK_LOGITS; with it CB_IN_MM unpacks to dest)
    compute_kernel_hw_startup(CB_A_MM, CB_K, CB_OUT);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbk(CB_K);
    cbk.wait_front(2);  // tile 0: column sums, tile 1: row sums
    for (uint32_t t = 0; t < count; ++t) {
#if SK_LOGITS
#if SK_MXK
        row_max_to_mm();
#endif
        logits_to_m();
        constexpr bool from_reader = false;
#else
        constexpr bool from_reader = true;
#endif
        for (uint32_t k = 0; k < STEPS; ++k) {
            const uint32_t in_mm = k == 0 && from_reader ? CB_IN_MM : CB_A_MM;
            const uint32_t in_cp = k == 0 && from_reader ? CB_IN_CP : CB_A_CP;
            if (k + 1 == STEPS) {
                step(in_mm, in_cp, k & 1, CB_OUT, CB_OUT);
            } else {
                step(in_mm, in_cp, k & 1, CB_A_MM, CB_A_CP);
            }
        }
    }
    cbk.pop_front(2);
}
