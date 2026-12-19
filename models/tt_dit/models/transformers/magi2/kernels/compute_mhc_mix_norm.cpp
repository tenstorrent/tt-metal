// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC pre mix + the sublayer's RMSNorm (mhc_mix.mhc_mix_norm), per row tile r, with the arithmetic of
// mhc_mix(mode 4) -> eltwise_kernel.row_sumsq -> eltwise_kernel.norm_apply (bit-identical to those three ops):
//   1. per column tile c: x = ((c_0 s_0 + c_1 s_1) + c_2 s_2) + c_3 s_3 (compute_mhc_mix.cpp mode 4's SFPI pass from
//      the compact coefficient tile), rounded to bf16, kept in CB_XN (all CT tiles of the row tile).
//   2. the row sums of squares of x: per lane sum_k x_k^2 in tile order (compute_sumsq.cpp's sequence, as SFPI passes
//      over up to 7 tiles in dest), the 32 lanes folded pairwise (fold_lanes) -> CB_SS (column 0); the writer
//      broadcasts it over the columns into CB_RB.
//   3. rs = rsqrt(ss * INV + EPS) -> CB_RS; per column tile out = round((x * rs) * w), the weight row broadcast over
//      the rows, or with the writer's flag (CB_FLAG: a row tile of mixed modalities) the full weight tile
//      (compute_norm_apply.cpp's fp32 multiplies, as one SFPI pass over AB column tiles), packed to CB_OUT.
// Dest: fp32, full sync (8 tiles).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "fold_lanes.hpp"
#include "work_split.hpp"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

// compute_mhc_mix.cpp's mhc_pre_mix_sfpu: dest 0..3 = s_0..3, 4 = the compact coefficient tile; out -> dest 0
inline void mhc_mn_pre_mix_sfpu() {
    // the dest pointer walks the 4-row groups, operands at constant offsets (compute_mhc_post_stats.cpp)
    constexpr int PT = 32;
    constexpr int X0 = 0, X1 = PT, X2 = 2 * PT, X3 = 3 * PT, C = 4 * PT;
#pragma GCC unroll 1
    for (int h = 0; h < 2; h++) {
#pragma GCC unroll 1
        for (int g = 0; g < 4; g++) {
#pragma GCC unroll 4
            for (int s = 0; s < 4; s++) {
                const int p = 8 * (s >> 1) + (s & 1);
                sfpi::vFloat acc = sfpi::dst_reg[X0 + p] * sfpi::dst_reg[C];
                acc = acc + sfpi::dst_reg[X1 + p] * sfpi::dst_reg[C + 1];
                acc = acc + sfpi::dst_reg[X2 + p] * sfpi::dst_reg[C + 8];
                acc = acc + sfpi::dst_reg[X3 + p] * sfpi::dst_reg[C + 9];
                sfpi::dst_reg[X0 + p] = acc;
            }
            sfpi::dst_reg += 2;
        }
        sfpi::dst_reg += 3;  // + 8 in all (one increment moves at most 3)
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
}

// the per-lane sum of squares over dest tiles 1 .. NT into tile 0, in tile order; FIRST (CODE odd): tile 0 starts as
// x_1^2, else tile 0 holds the sum so far; NT = CODE / 2
template <int CODE>
inline void mhc_mn_sumsq_sfpu() {
    constexpr int PT = 32;
    constexpr int NT = CODE / 2;
    constexpr bool FIRST = (CODE & 1) != 0;
#pragma GCC unroll 1
    for (int e = 0; e < PT; e++) {
        sfpi::vFloat x = sfpi::dst_reg[PT];
        sfpi::vFloat acc;
        if constexpr (FIRST) {
            acc = x * x;
        } else {
            acc = sfpi::dst_reg[0] + x * x;
        }
#pragma GCC unroll 7
        for (int k = 2; k <= NT; k++) {
            sfpi::vFloat v = sfpi::dst_reg[k * PT];
            acc = acc + v * v;
        }
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

// the norm apply of NB column tiles: dest 0 = rs (per row), 1 .. NB = x, NB + 1 .. 2 NB = the weights (per column);
// x_j = (x_j * rs) * w_j (compute_norm_apply.cpp's two fp32 multiplies)
template <int NB>
inline void mhc_mn_apply_sfpu() {
    constexpr int PT = 32;
#pragma GCC unroll 1
    for (int e = 0; e < PT; e++) {
        sfpi::vFloat r = sfpi::dst_reg[0];
#pragma GCC unroll 3
        for (int j = 1; j <= NB; j++) {
            sfpi::vFloat v = sfpi::dst_reg[j * PT] * r;
            sfpi::dst_reg[j * PT] = v * sfpi::dst_reg[(NB + j) * PT];
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_COL = get_compile_time_arg_val(1);
constexpr uint32_t CB_XN = get_compile_time_arg_val(2);
constexpr uint32_t CB_SS = get_compile_time_arg_val(3);
constexpr uint32_t CB_RB = get_compile_time_arg_val(4);
constexpr uint32_t CB_RS = get_compile_time_arg_val(5);
constexpr uint32_t CB_W = get_compile_time_arg_val(6);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(7);
constexpr uint32_t N = get_compile_time_arg_val(8);
constexpr uint32_t CT = get_compile_time_arg_val(9);
constexpr uint32_t INV_BITS = get_compile_time_arg_val(10);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(11);
constexpr uint32_t CB_FLAG = get_compile_time_arg_val(12);
constexpr uint32_t AB = get_compile_time_arg_val(13);  // column tiles per apply pass
static_assert(CT % AB == 0 && 1 + 2 * AB <= 8, "apply batches");
constexpr uint32_t BATCH = 7;  // tiles per sum-of-squares pass (dest 1..7)
constexpr uint32_t D_ACC = 0, D_OP = 1;
static_assert(N == 4, "the 4-stream pre mix");
}  // namespace
constexpr uint32_t TC_F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
namespace {

template <uint32_t K0>
FORCE_INLINE void sumsq_batches() {
    if constexpr (K0 < CT) {
        constexpr uint32_t NT = (CT - K0 < BATCH) ? CT - K0 : BATCH;
        copy_init(CB_XN);
        for (uint32_t t = 0; t < NT; ++t) {
            copy_tile(CB_XN, K0 + t, 1 + t);
        }
        constexpr int CODE = 2 * NT + (K0 == 0 ? 1 : 0);
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_mn_sumsq_sfpu<CODE>, 0,
                                               VectorMode::RC_custom)));
        sumsq_batches<K0 + NT>();
    }
}

// the writer's flag word of the current row tile, read by the unpack thread and passed to math / pack
// (compute_norm_apply.cpp)
FORCE_INLINE uint32_t read_flag() {
    uint32_t value = 0;
    UNPACK({
        uint32_t operand_id = get_operand_id(CB_FLAG);
        uint32_t byte_address = get_local_cb_interface(operand_id).fifo_rd_ptr << 4;
        value = reinterpret_cast<volatile uint32_t*>(byte_address)[0];
        mailbox_write(ckernel::ThreadId::MathThreadId, value);
        mailbox_write(ckernel::ThreadId::PackThreadId, value);
    })
    MATH(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return value;
}

FORCE_INLINE void round_to_bf16(uint32_t d) {
    typecast_tile_init<TC_F32, TC_BF16>();
    typecast_tile<TC_F32, TC_BF16>(d);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const uint32_t count = core_work().count;

    CircularBuffer cbx(CB_X), cbcol(CB_COL), cbxn(CB_XN), cbss(CB_SS), cbrb(CB_RB), cbrs(CB_RS), cbw(CB_W),
        cbo(CB_OUT), cbf(CB_FLAG);
    for (uint32_t u = 0; u < count; ++u) {
        // 1. the pre mix of every column tile into CB_XN (device-profiler zones: no-ops without the profiler)
        {
            DeviceZoneScopedN("MNC-MIX");
            reconfig_data_format_srca(CB_X);
            pack_reconfig_data_format(CB_XN);
            cbcol.wait_front(1);
            for (uint32_t c = 0; c < CT; ++c) {
                cbx.wait_front(N);
                tile_regs_acquire();
                copy_init(CB_X);
                for (uint32_t i = 0; i < N; ++i) {
                    copy_tile(CB_X, i, i);
                }
                copy_tile(CB_COL, 0, N);
                MATH((SFPU_UNARY_INIT(unused)));
                MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_mn_pre_mix_sfpu, 0,
                                                       VectorMode::RC_custom)));
                round_to_bf16(D_ACC);
                tile_regs_commit();
                cbx.pop_front(N);
                tile_regs_wait();
                cbxn.reserve_back(1);
                pack_tile(D_ACC, CB_XN);
                cbxn.push_back(1);
                tile_regs_release();
            }
            cbcol.pop_front(1);
        }

        // 2. the row sums of squares
        {
            DeviceZoneScopedN("MNC-SUMSQ");
            cbxn.wait_front(CT);
            tile_regs_acquire();
            sumsq_batches<0>();
            fold_lanes<D_ACC, D_OP>();
            tile_regs_commit();
            tile_regs_wait();
            cbss.reserve_back(1);
            pack_reconfig_data_format(CB_SS);
            pack_tile(D_ACC, CB_SS);
            cbss.push_back(1);
            tile_regs_release();
        }

        // 3. rs, then the apply (compute_norm_apply.cpp)
        DeviceZoneScopedN("MNC-APPLY");
        cbrb.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_RB);
        copy_init(CB_RB);
        copy_tile(CB_RB, 0, D_ACC);
        binop_with_scalar_tile_init();
        mul_unary_tile(D_ACC, INV_BITS);
        add_unary_tile(D_ACC, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(D_ACC);
        tile_regs_commit();
        cbrb.pop_front(1);
        tile_regs_wait();
        cbrs.reserve_back(1);
        pack_reconfig_data_format(CB_RS);
        pack_tile(D_ACC, CB_RS);
        pack_reconfig_data_format(CB_OUT);
        cbrs.push_back(1);
        tile_regs_release();
        cbrs.wait_front(1);
        cbf.wait_front(1);
        const uint32_t mixed = read_flag();
        for (uint32_t c = 0; c < CT; c += AB) {
            // AB column tiles per acquire: dest 0 = rs, 1 .. AB = x, AB + 1 .. 2 AB = the weights
            cbw.wait_front(AB);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_RS);
            copy_init(CB_RS);
            copy_tile(CB_RS, 0, 0);
            if (mixed) {
                copy_init(CB_W);
                for (uint32_t j = 0; j < AB; ++j) {
                    copy_tile(CB_W, j, 1 + AB + j);
                }
            } else {
                unary_bcast_init<BroadcastType::ROW>(CB_W);
                for (uint32_t j = 0; j < AB; ++j) {
                    unary_bcast<BroadcastType::ROW>(CB_W, j, 1 + AB + j);
                }
                unary_bcast_uninit<BroadcastType::ROW>(CB_W);
            }
            reconfig_data_format_srca(CB_XN);
            copy_init(CB_XN);
            for (uint32_t j = 0; j < AB; ++j) {
                copy_tile(CB_XN, c + j, 1 + j);
            }
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_mn_apply_sfpu<AB>, 0,
                                                   VectorMode::RC_custom)));
            typecast_tile_init<TC_F32, TC_BF16>();
            for (uint32_t j = 0; j < AB; ++j) {
                typecast_tile<TC_F32, TC_BF16>(1 + j);
            }
            tile_regs_commit();
            cbw.pop_front(AB);
            tile_regs_wait();
            cbo.reserve_back(AB);
            for (uint32_t j = 0; j < AB; ++j) {
                pack_tile(1 + j, CB_OUT);
            }
            cbo.push_back(AB);
            tile_regs_release();
        }
        cbrs.pop_front(1);
        cbf.pop_front(1);
        cbxn.pop_front(CT);
    }
}
