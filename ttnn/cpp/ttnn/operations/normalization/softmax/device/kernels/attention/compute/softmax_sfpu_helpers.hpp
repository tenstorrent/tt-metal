// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/recip.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

// exp of x - max(x), which is <= 0 or NaN: exp_nonpositive_tile gives exp_tile<false>'s result there, faster.
ALWI void exp_sub_max_tile_init() {
    if constexpr (EXP_APPROX) {
        exp_tile_init<true>();
    } else {
        exp_nonpositive_tile_init();
    }
}

ALWI void exp_sub_max_tile(std::uint32_t idst) {
    if constexpr (EXP_APPROX) {
        exp_tile<true>(idst);
    } else {
        exp_nonpositive_tile(idst);
    }
}

// exp_sub_max_tile as an eltwise_chain op.
struct ExpSubMax : compute_kernel_lib::UnaryOp<ExpSubMax, compute_kernel_lib::Dst::D0> {
    static ALWI void init() { exp_sub_max_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { exp_sub_max_tile(slot_offset); }
};

// Whether a row's max and 1/sum are spread across a full tile once, so each tile takes a plain elementwise SFPU op.
// Below this many tiles per row that extra pass costs more than it saves, and each tile takes a column-broadcast op.
#ifdef ARCH_BLACKHOLE
constexpr std::uint32_t BCAST_FULL_TILE_MIN_TILES = 3;
#else
constexpr std::uint32_t BCAST_FULL_TILE_MIN_TILES = 2;
#endif
constexpr bool bcast_full_tile(std::uint32_t row_tiles) { return row_tiles >= BCAST_FULL_TILE_MIN_TILES; }

// Column 0 of Dest tile `col_dst` spread across all 32 columns of Dest tile `out_dst` (0 + bcast_col(col)).
ALWI void broadcast_col_to_full(std::uint32_t out_dst, std::uint32_t col_dst) {
    fill_tile_init();
    fill_tile(out_dst, 0.0f);
    sfpu_bcast_col_init();
    sfpu_add_bcast_col(out_dst, col_dst);
}

// Replaces the 1-tile column vector at the front of `dfb` (column 0 valid) with the full broadcast tile.
template <typename DFB>
ALWI void broadcast_col_in_place(DFB& dfb_obj) {
    constexpr std::uint32_t full_dst = 0;
    constexpr std::uint32_t col_dst = 1;
    const std::uint32_t dfb = dfb_obj.get_id();
    dfb_obj.wait_front(1);
    reconfig_data_format_srca(dfb);
    pack_reconfig_data_format(dfb);
    tile_regs_acquire();
    copy_init(dfb);
    copy_tile(dfb, 0, col_dst);
    broadcast_col_to_full(full_dst, col_dst);
    tile_regs_commit();
    dfb_obj.pop_front(1);
    dfb_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(full_dst, dfb);
    tile_regs_release();
    dfb_obj.push_back(1);
}

enum class ColOp { Sub, Mul };

// Dest tiles 0..n-1 op= the row vector in Dest tile `col_dst`: elementwise if it is a full broadcast tile (`full`),
// else a column broadcast of its column 0.
template <ColOp op>
ALWI void apply_col(std::uint32_t n, std::uint32_t col_dst, bool full) {
    if (full) {
        if constexpr (op == ColOp::Sub) {
            sub_binary_tile_init();
        } else {
            mul_binary_tile_init();
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            if constexpr (op == ColOp::Sub) {
                sub_binary_tile(i, col_dst, i);
            } else {
                mul_binary_tile(i, col_dst, i);
            }
        }
    } else {
        sfpu_bcast_col_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            if constexpr (op == ColOp::Sub) {
                sfpu_sub_bcast_col(i, col_dst);
            } else {
                sfpu_mul_bcast_col(i, col_dst);
            }
        }
    }
}

// Pushes 1/(row sum) of the elementwise sum of exps at the front of dfb_src to dfb_out: a full broadcast tile if
// `full`, else valid in column 0. dfb_src is popped when it is dfb_out (the running sum); otherwise it is the exps
// buffer, whose only tile is its own sum, and stays for the multiply.
template <typename SrcDFB, typename OutDFB>
void finish_recip_sum(SrcDFB& dfb_src_obj, OutDFB& dfb_out_obj, bool full) {
    constexpr std::uint32_t sum_dst = 0;
    constexpr std::uint32_t full_dst = 1;
    const std::uint32_t dfb_src = dfb_src_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    dfb_src_obj.wait_front(1);
    reconfig_data_format_srca(dfb_src);
    pack_reconfig_data_format(dfb_out);
    tile_regs_acquire();
    copy_init(dfb_src);
    copy_tile(dfb_src, 0, sum_dst);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(sum_dst);
    recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
    recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(sum_dst);
    if (full) {
        broadcast_col_to_full(full_dst, sum_dst);
    }
    tile_regs_commit();
    if (dfb_src == dfb_out) {
        dfb_src_obj.pop_front(1);
    }
    dfb_out_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(full ? full_dst : sum_dst, dfb_out);
    tile_regs_release();
    dfb_out_obj.push_back(1);
}
