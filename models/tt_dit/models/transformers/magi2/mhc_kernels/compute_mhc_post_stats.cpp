// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix + the new streams' statistics (mhc_stats.mhc_post_stats), per unit (row tile r, column chunk q):
//   1. per column c of the chunk and output stream o: out = sum_i h_res[o, i] * x_i + h_post[o] * y, rounded to bf16:
//      compute_mhc_mix.cpp mode 0 (fp32 SFPU multiplies and adds, bit-identical to mhc_mix); packed to CB_OUT (the
//      writer) and to CB_SN (index o * CC + cl, kept for step 2).
//   2. the unit's N * CC new tiles: partial sum of squares per lane and partial projection @ phi, as
//      compute_mhc_stats.cpp, packed fp32 to CB_PART (summed over the chunks by the finish kernel).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#if MHC_V2
#include "magi_post_v2_sfpu.hpp"
#endif
#if MHC_V3 || MHC_V3SS
#include "magi_post_v3_sfpu.hpp"
#endif
#ifndef MHC_DIAG
#define MHC_DIAG 0  // a42 timing diagnostics (wrong statistics): 1 no sum of squares, 2 no projection matmul
#endif

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
constexpr uint32_t CB_COL = get_compile_time_arg_val(2);
constexpr uint32_t CB_PHI = get_compile_time_arg_val(3);
constexpr uint32_t CB_SN = get_compile_time_arg_val(4);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t CB_PART = get_compile_time_arg_val(6);
constexpr uint32_t N = get_compile_time_arg_val(7);
constexpr uint32_t CC = get_compile_time_arg_val(8);
constexpr uint32_t WT = get_compile_time_arg_val(9);
constexpr uint32_t RT = get_compile_time_arg_val(10);
constexpr uint32_t J = get_compile_time_arg_val(11);
constexpr uint32_t CB_BCAST = get_compile_time_arg_val(12);
constexpr uint32_t N_COMB = N * N;
constexpr uint32_t N_COEF = N_COMB + N;
constexpr uint32_t KC = N * CC;
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1;
constexpr uint32_t D_COEF = 1, D_OPND = 2;
}  // namespace
// (file scope: inside kernel_main the anonymous-namespace F32 / BF16 names failed to parse as template arguments)
constexpr uint32_t TC_F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
namespace {
#if MHC_PAIR
static_assert(N == 4, "MHC_PAIR: 4 streams (8 dest slots)");
constexpr uint32_t P_X = 0, P_Y = 4, P_C = 5, P_ACC = 6;
#endif

#if MHC_FMA
// compute_mhc_mix.cpp mode 3, verbatim: mode 0 with each later term acc + c * x as one SFPU addcmul (c, x bf16: the
// product is exact in fp32, so acc + c * x is rounded once either way; bit-identical to mode 0)
FORCE_INLINE void output_o(uint32_t o) {
    copy_tile(CB_BCAST, o * N, D_COEF);
    copy_tile(CB_X, 0, D_OPND);
    mul_binary_tile_init();
    mul_binary_tile(D_COEF, D_OPND, D_ACC);
    for (uint32_t i = 1; i < N; ++i) {
        copy_tile(CB_BCAST, o * N + i, D_COEF);
        copy_tile(CB_X, i, D_OPND);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float32>(D_ACC, D_COEF, D_OPND, D_ACC, ONE);
    }
    copy_tile(CB_BCAST, N_COMB + o, D_COEF);
    copy_tile(CB_Y, 0, D_OPND);
    addcmul_tile_init();
    addcmul_tile<DataFormat::Float32>(D_ACC, D_COEF, D_OPND, D_ACC, ONE);
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#else
// compute_mhc_mix.cpp mode 0, verbatim (SFPU multiplies and adds of the broadcast coefficient tiles and the operands)
FORCE_INLINE void output_o(uint32_t o) {
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(CB_BCAST, o * N + i, D_COEF);
        copy_tile(CB_X, i, D_OPND);
        mul_binary_tile_init();
        if (i == 0) {
            mul_binary_tile(D_COEF, D_OPND, D_ACC);
        } else {
            mul_binary_tile(D_COEF, D_OPND, D_COEF);
            add_binary_tile_init();
            add_binary_tile(D_ACC, D_COEF, D_ACC);
        }
    }
    copy_tile(CB_BCAST, N_COMB + o, D_COEF);
    copy_tile(CB_Y, 0, D_OPND);
    mul_binary_tile_init();
    mul_binary_tile(D_COEF, D_OPND, D_COEF);
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_COEF, D_ACC);
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#endif

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_COL, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t j = core_i - (core_i / J) * J;

    CircularBuffer cbx(CB_X), cby(CB_Y), cbcol(CB_COL), cbphi(CB_PHI), cbsn(CB_SN), cbo(CB_OUT), cbp(CB_PART),
        cbb(CB_BCAST);
#if MHC_RMAJOR
    // a42 "postrm": units u = r * NQ + q dealt in order over the cores (consecutive chunks of a row on one core), the
    // row's coefficient broadcasts made once per row tile, each unit's phi chunk at its own slot of CB_PHI (s * KC *
    // WT). The same per-unit arithmetic (the same partials, bit-identical)
#if MHC_V3 || MHC_V2 || MHC_PAIR
#error "MHC_RMAJOR: the mode 0 / 3 mix only"
#endif
    constexpr uint32_t UBASE = MHC_TOTAL / MHC_NCORES, UREM = MHC_TOTAL % MHC_NCORES;
    const uint32_t ucount = UBASE + (core_i < UREM ? 1 : 0);
    const uint32_t ustart = core_i * UBASE + (core_i < UREM ? core_i : UREM);
    (void)j;
    cbphi.wait_front(ucount * KC * WT);
    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t s = 0; s < ucount; ++s) {
        const uint32_t r = (ustart + s) / MHC_NQ;
        const bool newrow = r != cur_r;
        const uint32_t phi_off = s * KC * WT;
#else
#if MHC_PHILATE
    bool phi_ready = false;  // a42 "postpl": phi waited for only before the first unit's statistics
#else
    cbphi.wait_front(KC * WT);
#endif
    for (uint32_t r = j; r < RT; r += J) {
        constexpr bool newrow = true;
        constexpr uint32_t phi_off = 0;
#endif
#if MHC_V3
        // a42 "postv3": CB_COL holds 6 compact coefficient tiles per row tile (h_res rows 0, 1, h_post 0 / 1, h_res rows
        // 2, 3, h_post 2 / 3; reader_mhc_post_stats.cpp); per column tile two SFPI passes of two outputs each
        // (magi_post_v3_sfpu.hpp), each rounded by mode 0's typecast
        static_assert(N == 4, "MHC_V3: 4 streams");
        cbcol.wait_front(6);
        cbsn.reserve_back(KC);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            cbx.wait_front(N);
            cby.wait_front(1);
            for (uint32_t h = 0; h < 2; ++h) {
                tile_regs_acquire();
#if MHC_X8
                // a72 (low precision): CB_X may be bfloat8_b, CB_Y / CB_COL bf16: srcA reconfigured between them
                reconfig_data_format_srca(CB_COL, CB_X);
#endif
                copy_init(CB_X);
                for (uint32_t i = 0; i < N; ++i) {
                    copy_tile(CB_X, i, i);
                }
#if MHC_X8
                reconfig_data_format_srca(CB_X, CB_Y);
#endif
                copy_tile(CB_Y, 0, N);
                for (uint32_t m = 0; m < 3; ++m) {
                    copy_tile(CB_COL, 3 * h + m, N + 1 + m);
                }
                MATH((SFPU_UNARY_INIT(unused)));
                MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    DST_SYNC_MODE, DST_ACCUM_MODE, magi_post_v3_pair, 0, VectorMode::RC_custom)));
                typecast_tile_init<TC_F32, TC_BF16>();
                typecast_tile<TC_F32, TC_BF16>(0);
                typecast_tile<TC_F32, TC_BF16>(1);
                tile_regs_commit();
                tile_regs_wait();
                cbo.reserve_back(2);
                pack_tile(0, CB_OUT);
                pack_tile(1, CB_OUT);
                cbo.push_back(2);
                pack_tile<true>(0, CB_SN, (2 * h) * CC + cl);
                pack_tile<true>(1, CB_SN, (2 * h + 1) * CC + cl);
                tile_regs_release();
            }
            cbx.pop_front(N);
            cby.pop_front(1);
        }
        cbsn.push_back(KC);
        cbcol.pop_front(6);
#elif MHC_V2
        // a36: the mix as one SFPI pass per column tile (magi_post_v2_sfpu.hpp); CB_COL holds one compact
        // coefficient tile per row tile
        cbcol.wait_front(1);
        cbsn.reserve_back(KC);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            cbx.wait_front(N);
            cby.wait_front(1);
            tile_regs_acquire();
            copy_init(CB_X);
            for (uint32_t i = 0; i < N; ++i) {
                copy_tile(CB_X, i, i);
            }
            copy_tile(CB_Y, 0, N);
            copy_tile(CB_COL, 0, N + 1);
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                DST_SYNC_MODE, DST_ACCUM_MODE, magi_post_v2_mix, 0, VectorMode::RC_custom)));
            typecast_tile_init<TC_F32, TC_BF16>();
            for (uint32_t o = 0; o < N; ++o) {
                typecast_tile<TC_F32, TC_BF16>(o);
            }
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(N);
            for (uint32_t o = 0; o < N; ++o) {
                pack_tile(o, CB_OUT);
            }
            cbo.push_back(N);
            for (uint32_t o = 0; o < N; ++o) {
                pack_tile<true>(o, CB_SN, o * CC + cl);
            }
            tile_regs_release();
            cbx.pop_front(N);
            cby.pop_front(1);
        }
        cbsn.push_back(KC);
        cbcol.pop_front(1);
#else
        // the coefficient column tiles broadcast across the columns (exact: bf16 values), as compute_mhc_mix.cpp
        // (a42 MHC_RMAJOR: once per row tile, kept while the core's units stay on that row)
#if MHC_FPU
        // a72 (low precision, "mode 1" of compute_mhc_mix.cpp): the products on the FPU straight from the column
        // tiles (column-broadcast multiply-accumulate into the fp32 dest), no broadcast tiles
#if MHC_RMAJOR || MHC_PAIR
#error "MHC_FPU: the plain unit loop only"
#endif
        (void)newrow;
        cbcol.wait_front(N_COEF);
        cbsn.reserve_back(KC);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            cbx.wait_front(N);
            cby.wait_front(1);
            for (uint32_t o = 0; o < N; ++o) {
                tile_regs_acquire();  // (dest released zeroed by the packer: the products accumulate from zero)
                reconfig_data_format_srca(CB_COL, CB_X);
                mul_bcast_cols_init(CB_X, CB_COL, true);
                for (uint32_t i = 0; i < N; ++i) {
                    mul_tiles_bcast_cols(CB_X, CB_COL, i, o * N + i, D_ACC);
                }
                reconfig_data_format_srca(CB_X, CB_Y);
                mul_bcast_cols_init(CB_Y, CB_COL, true);
                mul_tiles_bcast_cols(CB_Y, CB_COL, 0, N_COMB + o, D_ACC);
                typecast_tile_init<TC_F32, TC_BF16>();
                typecast_tile<TC_F32, TC_BF16>(D_ACC);
                tile_regs_commit();
                tile_regs_wait();
                cbo.reserve_back(1);
                pack_tile(D_ACC, CB_OUT);
                cbo.push_back(1);
                pack_tile<true>(D_ACC, CB_SN, o * CC + cl);
                tile_regs_release();
            }
            cbx.pop_front(N);
            cby.pop_front(1);
        }
        cbsn.push_back(KC);
        cbcol.pop_front(N_COEF);
#else
        if (newrow) {
#if MHC_RMAJOR
            if (cur_r != 0xFFFFFFFFu) {
                cbb.pop_front(N_COEF);
            }
            cur_r = r;
#endif
            cbcol.wait_front(N_COEF);
#if MHC_X8
            pack_reconfig_data_format(CB_OUT, CB_BCAST);  // a72: CB_OUT may be bfloat8_b, the broadcasts bf16
            reconfig_data_format(CB_COL, CB_COL);         // (srcA may hold CB_X's bf8 format from the startup)
#endif
            unary_bcast_init<BroadcastType::COL>(CB_COL);
            for (uint32_t k = 0; k < N_COEF; ++k) {
                tile_regs_acquire();
                unary_bcast<BroadcastType::COL>(CB_COL, k, D_ACC);
                tile_regs_commit();
                tile_regs_wait();
                cbb.reserve_back(1);
                pack_tile(D_ACC, CB_BCAST);
                cbb.push_back(1);
                tile_regs_release();
            }
            unary_bcast_uninit<BroadcastType::COL>(CB_COL);
#if MHC_X8
            pack_reconfig_data_format(CB_BCAST, CB_OUT);
#endif
            cbcol.pop_front(N_COEF);
            cbb.wait_front(N_COEF);
        }
        copy_init(CB_X);
        cbsn.reserve_back(KC);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            cbx.wait_front(N);
            cby.wait_front(1);
#if MHC_PAIR
            // a36: two output streams per dest acquire (full sync, 8 fp32 slots): the N stream tiles and y unpacked
            // once per pair instead of once per output; each output as mode 3 (bit-identical to mode 0)
            for (uint32_t o0 = 0; o0 < N; o0 += 2) {
                tile_regs_acquire();
#if MHC_X8
                // a72 (low precision): CB_X may be bfloat8_b, CB_Y / CB_BCAST bf16: srcA reconfigured between them
                reconfig_data_format_srca(CB_COL, CB_X);
#endif
                for (uint32_t i = 0; i < N; ++i) {
                    copy_tile(CB_X, i, P_X + i);
                }
#if MHC_X8
                reconfig_data_format_srca(CB_X, CB_Y);
#endif
                copy_tile(CB_Y, 0, P_Y);
                for (uint32_t oo = 0; oo < 2; ++oo) {
                    const uint32_t o = o0 + oo, acc = P_ACC + oo;
                    copy_tile(CB_BCAST, o * N, P_C);
                    mul_binary_tile_init();
                    mul_binary_tile(P_C, P_X, acc);
                    for (uint32_t i = 1; i < N; ++i) {
                        copy_tile(CB_BCAST, o * N + i, P_C);
                        addcmul_tile_init();
                        addcmul_tile<DataFormat::Float32>(acc, P_C, P_X + i, acc, ONE);
                    }
                    copy_tile(CB_BCAST, N_COMB + o, P_C);
                    addcmul_tile_init();
                    addcmul_tile<DataFormat::Float32>(acc, P_C, P_Y, acc, ONE);
                    typecast_tile_init<TC_F32, TC_BF16>();
                    typecast_tile<TC_F32, TC_BF16>(acc);
                }
                tile_regs_commit();
                tile_regs_wait();
                cbo.reserve_back(2);
                pack_tile(P_ACC, CB_OUT);
                pack_tile(P_ACC + 1, CB_OUT);
                cbo.push_back(2);
                pack_tile<true>(P_ACC, CB_SN, o0 * CC + cl);
                pack_tile<true>(P_ACC + 1, CB_SN, (o0 + 1) * CC + cl);
                tile_regs_release();
            }
#else
            for (uint32_t o = 0; o < N; ++o) {
                tile_regs_acquire();
                output_o(o);
                tile_regs_commit();
                tile_regs_wait();
                cbo.reserve_back(1);
                pack_tile(D_ACC, CB_OUT);
                cbo.push_back(1);
#if MHC_ROT
                // a42 "postrot": position cl of this unit is column (cl + q / 2) % CC (reader_mhc_post_stats.cpp)
                pack_tile<true>(D_ACC, CB_SN, o * CC + (cl + ((core_i / J) >> 1)) % CC);
#else
                pack_tile<true>(D_ACC, CB_SN, o * CC + cl);
#endif
                tile_regs_release();
            }
#endif
            cbx.pop_front(N);
            cby.pop_front(1);
        }
        cbsn.push_back(KC);
#if !MHC_RMAJOR
        cbb.pop_front(N_COEF);
#endif
#endif  // MHC_FPU
#endif

        // statistics of the unit's new tiles (compute_mhc_stats.cpp)
#if MHC_PHILATE && !MHC_RMAJOR
        if (!phi_ready) {
            cbphi.wait_front(KC * WT);
            phi_ready = true;
        }
#endif
        cbsn.wait_front(KC);
        cbp.reserve_back(1 + WT);
        pack_reconfig_data_format(CB_OUT, CB_PART);
#if MHC_X8
        reconfig_data_format_srca(CB_COL, CB_SN);  // (the mix's last copies were bf16 coefficient tiles)
#endif
        tile_regs_acquire();
#if MHC_V3SS
        // a42: the sum of squares as SFPI passes over 7 + 7 + 2 tiles in dest (same order and roundings)
        static_assert(KC == 16, "MHC_V3SS: 16 tiles per unit");
        copy_init(CB_SN);
        for (uint32_t k = 0; k < 7; ++k) {
            copy_tile(CB_SN, k, 1 + k);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, magi_ss_f7, 0, VectorMode::RC_custom)));
        copy_init(CB_SN);
        for (uint32_t k = 0; k < 7; ++k) {
            copy_tile(CB_SN, 7 + k, 1 + k);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, magi_ss_m7, 0, VectorMode::RC_custom)));
        copy_init(CB_SN);
        for (uint32_t k = 0; k < 2; ++k) {
            copy_tile(CB_SN, 14 + k, 1 + k);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, magi_ss_m2, 0, VectorMode::RC_custom)));
#else
        // (MHC_DIAG, timing only, wrong statistics: 1 no sum of squares, 2 no projection matmul)
        for (uint32_t k = 0; k < ((MHC_DIAG & 1) ? 0 : KC); ++k) {
            copy_init(CB_SN);
            copy_tile(CB_SN, k, D_X);
            if (k == 0) {
                mul_binary_tile_init();
                mul_binary_tile(D_X, D_X, D_ACC);
            } else {
                addcmul_tile_init();
                addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
            }
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(D_ACC, CB_PART, 0);
        tile_regs_release();
        reconfig_data_format_srca(CB_SN, CB_PHI);
#if MHC_X8
        reconfig_data_format_srcb(CB_COL, CB_SN);  // matmul in0 (srcB): the new stream tiles (out dtype)
#endif
        tile_regs_acquire();
        matmul_init(CB_SN, CB_PHI);
        for (uint32_t k = 0; k < ((MHC_DIAG & 2) ? 0 : KC); ++k) {
            for (uint32_t w = 0; w < WT; ++w) {
                matmul_tiles(CB_SN, CB_PHI, k, phi_off + k * WT + w, w);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < WT; ++w) {
            pack_tile<true>(w, CB_PART, 1 + w);
        }
        tile_regs_release();
#if MHC_X8
        reconfig_data_format_srcb(CB_SN, CB_COL);
        reconfig_data_format_srca(CB_PHI, CB_COL);  // (the next unit's mix starts with reconfig CB_COL -> CB_X)
#else
        reconfig_data_format_srca(CB_PHI, CB_X);
#endif
        pack_reconfig_data_format(CB_PART, CB_OUT);
        cbp.push_back(1 + WT);
        cbsn.pop_front(KC);
    }
#if MHC_RMAJOR
    if (cur_r != 0xFFFFFFFFu) {
        cbb.pop_front(N_COEF);
    }
    cbphi.pop_front(ucount * KC * WT);
#else
#if MHC_PHILATE
    if (!phi_ready) {
        cbphi.wait_front(KC * WT);
    }
#endif
    cbphi.pop_front(KC * WT);
#endif
}
