// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2b: the combine accumulator's weighted accumulate with tt-blaze's RMS norm pieces (one core).
// One landed row = H 8192 = NT 8 flat 32x32 tiles (1024 of the row's values a tile), R rows streamed through cb_row,
// row r -> token r % MAXT, fp32 sums in cb_acc (packer L1 accumulation, as accumulator_compute.cpp).
// Needs tt-blaze on the include path (compiler_include_paths = [tt-blaze root]).
//
//   VARIANT 0 (A)   DEST = row x w (FPU bcast scalar from cb_w), as E2's A. Chunks of DCAP tiles.
//   VARIANT 1 (S)   blaze SFPU single pass: copy the 8 tiles to DEST, then one SFPU call (lab_rmsnorm_w, built from
//                   ckernel_sfpu_batched_row_norm.h's sum_squares / scale_add_rsqrt / scale_tiles with NUM_ROWS 1,
//                   TILE_H 32, NUM_TILES 8) computes rsqrt(sum(x^2)/H + eps) x w and scales the row in place.
//                   Needs the 8 tiles in one DEST section: bf16 DEST (half sync) or fp32 DEST with full sync.
//   VARIANT 2 (F)   blaze RMSNorm op's 32x32-tile path: FPU x^2 accumulated into DST[0] (accumulate_squares_partial),
//                   SFPU batched_row_reduce_scale_add_rsqrt (face 0, column 0 = 1/RMS), x w (lab SFPU on face 0),
//                   FPU bcast_col_dest_reuse: DST[0..8) = row x col0(DST[0]). 8 tiles in one section, as S.
//   VARIANT 3 (Fw)  F's wide path (fp32 DEST, half sync): the 1/RMS x w tile (all faces) packed to cb_s, then
//                   2 x 4 tiles of mul_tiles_bcast_cols(row, cb_s).
//   VARIANT 4 (T)   apply only: the row's scale given (batched elsewhere: cb_sc holds 32 rows' scales, row q's in
//                   column 0 of row q of an fp32 tile); read on the UNPACK thread, filled into DST[0] face 0 by
//                   the SFPU, then bcast_col_dest_reuse in chunks of DCAP tiles.
//   G 1: then DEST *= g[e] (mul_reuse_dest DEST_TO_SRCA, g tiles from an L1 table of E experts)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "blaze/kernels/bcast_fidelity.hpp"
#include "blaze/kernels/accumulate_squares_partial.hpp"
#include "blaze/kernels/kernel_includes/tt_metal/hw/inc/api/compute/experimental/batched_row_norm.h"
#include "blaze/kernels/kernel_includes/tt_metal/hw/inc/api/compute/experimental/bcast_col_dest_reuse.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// blaze's _calculate_batched_row_rmsnorm_<.., NUM_ROWS 1, TILE_H 32, NUM_TILES 8> with the route weight folded into
// the row's 1/RMS before the scale.
template <bool fp32, uint32_t NUM_TILES>
[[gnu::noinline]] void lab_rmsnorm_w(uint32_t inv_w_bits, uint32_t eps_bits, uint32_t w_bits) {
    sfpi::vFloat top, bot;
    batched_row_norm::sum_squares<1, 32, NUM_TILES>(top, bot);
    batched_row_norm::scale_add_rsqrt<1, false, false, true>(top, bot, inv_w_bits, eps_bits);
    top = top * Converter::as_float(w_bits);
    batched_row_norm::scale_tiles<1, 32, NUM_TILES, fp32>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}
// face vectors [0, NV) of DST[first] *= factor
template <bool fp32, int NV>
[[gnu::noinline]] void lab_scale_vecs(uint32_t factor_bits) {
    const sfpi::vFloat f = Converter::as_float(factor_bits);
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) {
        sfpi::vFloat x = sfpi::dst_reg[v];
        sfpi::dst_reg[v] = batched_row_common::round_for_dest<fp32>(x * f);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}
// face 0 of DST[first] := value (the 16-row column bcast_col_dest_reuse reads)
template <bool fp32>
[[gnu::noinline]] void lab_fill_face0(uint32_t value_bits) {
    const sfpi::vFloat f = Converter::as_float(value_bits);
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        sfpi::dst_reg[v] = batched_row_common::round_for_dest<fp32>(f);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}
}  // namespace ckernel::sfpu
#define LAB_SFPU(fn, dst, ...) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(fn, dst, VectorMode::RC_custom, __VA_ARGS__)))
#else
#define LAB_SFPU(fn, dst, ...)
#endif

void kernel_main() {
    constexpr uint32_t cb_row = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_s = get_compile_time_arg_val(3);
    constexpr uint32_t cb_g = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);
    constexpr uint32_t MAXT = get_compile_time_arg_val(6);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr uint32_t VARIANT = get_compile_time_arg_val(8);
    constexpr uint32_t E = get_compile_time_arg_val(9);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(11);
    constexpr uint32_t G = get_compile_time_arg_val(12);
    constexpr uint32_t DCAP = get_compile_time_arg_val(13);  // tiles a DEST section holds (4 fp32 half, 8 else)
    constexpr uint32_t cb_sc = get_compile_time_arg_val(14);
    constexpr uint32_t SC_ROWS = get_compile_time_arg_val(15);  // rows in cb_sc (cycled)
    constexpr bool TF32B = get_compile_time_arg_val(16) != 0;  // srcB in the fp32 CB's format for the DEST->srcB move
    constexpr bool FP32 = DST_ACCUM_MODE;
    constexpr auto FID = static_cast<MathFidelity>(get_compile_time_arg_val(17));  // (= the program fidelity, E2B_FID)
    constexpr uint32_t CH = NT < DCAP ? NT : DCAP;  // tiles a chunk

    compute_kernel_hw_startup(cb_row, cb_w, cb_acc);
    cb_reserve_back(cb_acc, MAXT * NT);
    if constexpr (G) {
        cb_wait_front(cb_g, E * NT);
    }
    if constexpr (VARIANT == 4) {
        cb_reserve_back(cb_sc, 1);  // (L1-backed: holds the scales already)
        cb_push_back(cb_sc, 1);
        cb_wait_front(cb_sc, 1);
    }

    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = r % MAXT;
        const uint32_t seen = r >= MAXT ? 1 : 0;
        const uint32_t gbase = (r % E) * NT;
        cb_wait_front(cb_row, NT);
        cb_wait_front(cb_w, 1);
        const uint32_t w_bits = read_tile_value(cb_w, 0, 0) << 16;  // (bf16 element 0)

        const auto g_mul = [&](uint32_t j0, uint32_t nj) __attribute__((always_inline)) {
            if constexpr (G) {
                reconfig_data_format_srcb(cb_g);
                if constexpr (TF32B) {
                    reconfig_data_format_srca(cb_acc);  // (srcA <- DEST: keep tf32, not the row CB's bf16)
                }
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
                for (uint32_t j = 0; j < nj; ++j) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, gbase + j0 + j, j);
                }
            }
        };
        const auto pack_acc = [&](uint32_t j0, uint32_t nj) __attribute__((always_inline)) {
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(seen);
            for (uint32_t j = 0; j < nj; ++j) {
                pack_tile<true>(j, cb_acc, t * NT + j0 + j);
            }
            tile_regs_release();
        };

        if constexpr (VARIANT == 0) {
            for (uint32_t j0 = 0; j0 < NT; j0 += CH) {
                if (G || j0 == 0) {
                    reconfig_data_format(cb_row, cb_w);
                    mul_bcast_scalar_init(cb_row, cb_w);
                }
                tile_regs_acquire();
                for (uint32_t j = 0; j < CH; ++j) {
                    mul_tiles_bcast_scalar(cb_row, cb_w, j0 + j, 0, j);
                }
                g_mul(j0, CH);
                pack_acc(j0, CH);
            }
        } else if constexpr (VARIANT == 1) {
            reconfig_data_format_srca(cb_row);
            copy_init(cb_row);
            batched_row_norm_init();
            tile_regs_acquire();
            for (uint32_t j = 0; j < NT; ++j) {
                copy_tile(cb_row, j, j);
            }
            LAB_SFPU((ckernel::sfpu::lab_rmsnorm_w<FP32, NT>), 0, INV_H_BITS, EPS_BITS, w_bits);
            g_mul(0, NT);
            pack_acc(0, NT);
        } else if constexpr (VARIANT == 2) {
            reconfig_data_format(cb_row, cb_row);
            batched_row_norm_init();
            tile_regs_acquire();
            blaze::rmsnorm_detail::accumulate_squares_partial<FID, 0, 1>(cb_row, NT);
            batched_row_reduce_scale_add_rsqrt<1, 32, 1, false, true, true /*face0_only*/, 32>(
                0, INV_H_BITS, EPS_BITS);
            LAB_SFPU((ckernel::sfpu::lab_scale_vecs<FP32, 8>), 0, w_bits);
            if constexpr (TF32B) {
                reconfig_data_format_srcb(cb_acc);
            }
            bcast_col_reuse_tiles_init_fidelity<EltwiseBinaryType::ELWMUL, NT, FID>(cb_row);
            bcast_col_reuse_tiles_fidelity<EltwiseBinaryType::ELWMUL, NT, FID, true /*clear_dest*/>(cb_row, 0, 0, 0);
            g_mul(0, NT);
            pack_acc(0, NT);
        } else if constexpr (VARIANT == 3) {
            reconfig_data_format(cb_row, cb_row);
            batched_row_norm_init();
            tile_regs_acquire();
            blaze::rmsnorm_detail::accumulate_squares_partial<FID, 0, 1>(cb_row, NT);
            batched_row_reduce_scale_add_rsqrt<1, 32, 1, false, true, false /*all faces*/, 32>(
                0, INV_H_BITS, EPS_BITS);
            LAB_SFPU((ckernel::sfpu::lab_scale_vecs<FP32, 32>), 0, w_bits);
            tile_regs_commit();
            cb_reserve_back(cb_s, 1);
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            pack_tile(0, cb_s);
            tile_regs_release();
            cb_push_back(cb_s, 1);
            cb_wait_front(cb_s, 1);
            for (uint32_t j0 = 0; j0 < NT; j0 += CH) {
                if (G || j0 == 0) {
                    reconfig_data_format(cb_row, cb_s);
                }
                mul_bcast_cols_init(cb_row, cb_s);
                tile_regs_acquire();
                for (uint32_t j = 0; j < CH; ++j) {
                    mul_tiles_bcast_cols(cb_row, cb_s, j0 + j, 0, j);
                }
                g_mul(j0, CH);
                pack_acc(j0, CH);
            }
            cb_pop_front(cb_s, 1);
        } else if constexpr (VARIANT == 4) {
            const uint32_t q = r % SC_ROWS;  // scale tile q / 32, row q % 32, column 0 (fp32 words)
            const uint32_t qr = q % 32;
            const uint32_t s_bits = read_tile_value(cb_sc, q / 32, (qr >= 16 ? 512 : 0) + (qr % 16) * 16);
            for (uint32_t j0 = 0; j0 < NT; j0 += CH) {
                if (G || j0 == 0) {
                    reconfig_data_format_srca(cb_row);
                }
                batched_row_norm_init();
                tile_regs_acquire();
                LAB_SFPU((ckernel::sfpu::lab_fill_face0<FP32>), 0, s_bits);
                if constexpr (TF32B) {
                    reconfig_data_format_srcb(cb_acc);
                }
                bcast_col_reuse_tiles_init_fidelity<EltwiseBinaryType::ELWMUL, CH, FID>(cb_row);
                bcast_col_reuse_tiles_fidelity<EltwiseBinaryType::ELWMUL, CH, FID, true>(cb_row, j0, 0, 0);
                g_mul(j0, CH);
                pack_acc(j0, CH);
            }
        }
        cb_pop_front(cb_row, NT);
        cb_pop_front(cb_w, 1);
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(cb_acc, MAXT * NT);
}
