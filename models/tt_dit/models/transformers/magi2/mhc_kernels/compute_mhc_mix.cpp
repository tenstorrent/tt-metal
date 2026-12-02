// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC stream mix, fp32 math on bf16 io. Per token-tile r the reader supplies the coefficient column tiles
// (bf16, coefficient in column 0); phase A broadcasts each across the 32 columns (column-broadcast datacopy) into a
// resident bf16 CB (exact: the coefficients are bf16 values). Per position (r, c) and output o:
//     acc = sum_i bcast(comb[o*n + i]) * x[r, i, c]  (+ bcast(post[o]) * y[r, c])
// with fp32 SFPU multiplies and adds in the fp32 dest (bf16 operands widen exactly), then rounded to bf16
// (round-to-nearest-even, as ttnn.typecast) and packed.
// Dest slots (fp32 mode, 4 per acquire): 0 = acc, 1 = coefficient / product, 2 = operand.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
constexpr uint32_t CB_COL = get_compile_time_arg_val(2);
constexpr uint32_t CB_BCAST = get_compile_time_arg_val(3);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
constexpr uint32_t N = get_compile_time_arg_val(5);
constexpr uint32_t N_OUT = get_compile_time_arg_val(6);
constexpr bool HAS_Y = get_compile_time_arg_val(7) != 0;
constexpr uint32_t CT = get_compile_time_arg_val(8);
constexpr uint32_t N_COMB = N_OUT * N;
constexpr uint32_t N_COEF = N_COMB + (HAS_Y ? N_OUT : 0);
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

constexpr uint32_t D_ACC = 0, D_COEF = 1, D_OPND = 2;

#if MHC_MODE == 0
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
    if constexpr (HAS_Y) {
        copy_tile(CB_BCAST, N_COMB + o, D_COEF);
        copy_tile(CB_Y, 0, D_OPND);
        mul_binary_tile_init();
        mul_binary_tile(D_COEF, D_OPND, D_COEF);
        add_binary_tile_init();
        add_binary_tile(D_ACC, D_COEF, D_ACC);
    }
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#elif MHC_MODE == 3
// Mode 0 with each later term acc + c * x as one SFPU addcmul (acc + (1 * c) * x, one fused multiply-add) instead of
// a multiply and an add. c and x are bf16 values, so c * x is exact in fp32 and mode 0's multiply does not round it:
// both round acc + c * x once. Bit-identical to mode 0 (checked on the first call, mhc_mix._mix_fma), half the SFPU
// passes for the terms after the first.
constexpr uint32_t ONE = 0x3F800000u;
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
    if constexpr (HAS_Y) {
        copy_tile(CB_BCAST, N_COMB + o, D_COEF);
        copy_tile(CB_Y, 0, D_OPND);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float32>(D_ACC, D_COEF, D_OPND, D_ACC, ONE);
    }
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#elif MHC_MODE == 2
// Mode 0's arithmetic with the products on the FPU: each column-broadcast multiply writes a fresh dest slot (no
// acc_to_dest), so the bf16 x bf16 product is exact in fp32 (as mode 0's SFPU multiply of the same operands); the
// products are then summed in mode 0's order by the same fp32 SFPU adds. Bit-identical to mode 0, without the
// coefficient broadcast tiles and the operand copies. Dest slots (fp32 half sync, 4): 0 = acc, 1-3 = products.
FORCE_INLINE void output_o(uint32_t o) {
    mul_bcast_cols_init(CB_X, CB_COL, false);
    for (uint32_t i = 0; i < N; ++i) {
        mul_tiles_bcast_cols(CB_X, CB_COL, i, o * N + i, i);
    }
    add_binary_tile_init();
    for (uint32_t i = 1; i < N; ++i) {
        add_binary_tile(D_ACC, i, D_ACC);
    }
    if constexpr (HAS_Y) {
        mul_bcast_cols_init(CB_Y, CB_COL, false);
        mul_tiles_bcast_cols(CB_Y, CB_COL, 0, N_COMB + o, 1);
        add_binary_tile_init();
        add_binary_tile(D_ACC, 1, D_ACC);
    }
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#else
// FPU column-broadcast multiply-accumulate into the fp32 dest (acc_to_dest; dest starts at zero). Measured exact on
// bf16 operands (test_mhc_mix: <= 1 bf16 ulp from the float64 mix, as mode 0).
FORCE_INLINE void output_o(uint32_t o) {
    mul_bcast_cols_init(CB_X, CB_COL, true);
    for (uint32_t i = 0; i < N; ++i) {
        mul_tiles_bcast_cols(CB_X, CB_COL, i, o * N + i, D_ACC);
    }
    if constexpr (HAS_Y) {
        mul_bcast_cols_init(CB_Y, CB_COL, true);
        mul_tiles_bcast_cols(CB_Y, CB_COL, 0, N_COMB + o, D_ACC);
    }
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#endif

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    // this core's positions: the column-major deal of MHC_TOTAL over MHC_NCORES cores (defines; no runtime args)
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    CircularBuffer cbx(CB_X), cby(CB_Y), cbcol(CB_COL), cbb(CB_BCAST), cbo(CB_OUT);

    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        if (r != cur_r) {
#if MHC_MODE == 1 || MHC_MODE == 2
            // FPU modes read the column tiles directly (column 0 broadcast by the unpacker)
            if (cur_r != 0xFFFFFFFFu) {
                cbcol.pop_front(N_COEF);
            }
            cbcol.wait_front(N_COEF);
            cur_r = r;
#else
            if (cur_r != 0xFFFFFFFFu) {
                cbb.pop_front(N_COEF);
            }
            cbcol.wait_front(N_COEF);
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
            cbcol.pop_front(N_COEF);
            cbb.wait_front(N_COEF);
            copy_init(CB_X);
            cur_r = r;
#endif
        }

        cbx.wait_front(N);
        if constexpr (HAS_Y) {
            cby.wait_front(1);
        }
        for (uint32_t o = 0; o < N_OUT; ++o) {
            tile_regs_acquire();
            output_o(o);
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(D_ACC, CB_OUT);
            cbo.push_back(1);
            tile_regs_release();
        }
        cbx.pop_front(N);
        if constexpr (HAS_Y) {
            cby.pop_front(1);
        }
    }
    if (cur_r != 0xFFFFFFFFu) {
#if MHC_MODE == 1 || MHC_MODE == 2
        cbcol.pop_front(N_COEF);
#else
        cbb.pop_front(N_COEF);
#endif
    }
}
