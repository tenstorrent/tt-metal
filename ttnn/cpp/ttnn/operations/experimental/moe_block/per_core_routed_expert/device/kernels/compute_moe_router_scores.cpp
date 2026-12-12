// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router scores, compute (the method: moe_router_split.hpp). Per unit (head, expert group, row tile):
//   1. the rows' grids: max over the k tiles of |x| (SFPU), its row max (reduce), then K_0 = 2^floor(log2 max) *
//      1.5 * 2^(25 - kXBits) per row (exponent bits, SFPU; 0 for a row of zeros);
//   2. per k tile: x (bf16 -> fp32 dest) and K_0 (column broadcast); piece_i = (r + K_i) - K_i, r -= piece_i,
//      K_{i+1} = K_i * 2^-kXBits (fp32 SFPU adds), packed as bf16 (exact: at most kXBits significant bits);
//   3. one LoFi matmul into the fp32 dest over the piece pairs (smallest first) and k tiles: exact lane sums;
//   4. scores = sigmoid(logits) (or the logits for softmax routing), biased = scores + bias (row broadcast).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/dataflow/circular_buffer.h"
#include "moe_router_split.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {

// slot 0 = max(|slot 0|, |slot 1|) (32 rows of 32 lanes per fp32 tile)
inline void moe_router_absmax() {
#pragma GCC unroll 4
    for (int p = 0; p < 32; ++p) {
        sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
        const sfpi::vFloat b = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[32]));
        v_if(b > a) { a = b; }
        v_endif;
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg++;
    }
}

// slot 0: the row max of |x| -> K_0 (its exponent bits times 1.5 * 2^(25 - kXBits))
inline void moe_router_k0() {
    const sfpi::vFloat scale = 1.5f * float(1u << (25 - moe_router::kXBits));
#pragma GCC unroll 4
    for (int p = 0; p < 32; ++p) {
        const sfpi::vInt bits = sfpi::as<sfpi::vInt>(sfpi::vFloat(sfpi::dst_reg[0])) & 0x7F800000;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits) * scale;
        sfpi::dst_reg++;
    }
}

// slot 0 = x, slot 1 = K_0: slots 2 + i = piece i
inline void moe_router_split() {
    const sfpi::vFloat step = 1.0f / float(1u << moe_router::kXBits);
#pragma GCC unroll 2
    for (int p = 0; p < 32; ++p) {
        sfpi::vFloat r = sfpi::dst_reg[p];
        sfpi::vFloat k = sfpi::dst_reg[32 + p];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < moe_router::kXPieces; ++i) {
            const sfpi::vFloat q = (r + k) - k;
            sfpi::dst_reg[(2 + i) * 32 + p] = q;
            if (i + 1 < moe_router::kXPieces) {
                r = r - q;
                k = k * step;
            }
        }
    }
}

}  // namespace ckernel::sfpu
#endif

namespace {

constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_k0 = get_named_compile_time_arg_val("cb_k0");
constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
constexpr uint32_t cb_pieces = get_named_compile_time_arg_val("cb_pieces");
constexpr uint32_t cb_bias = get_named_compile_time_arg_val("cb_bias");
constexpr uint32_t cb_absmax = get_named_compile_time_arg_val("cb_absmax");
constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
constexpr uint32_t cb_biased = get_named_compile_time_arg_val("cb_biased");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t EG = get_named_compile_time_arg_val("group_tiles");
constexpr uint32_t RT = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr bool apply_sigmoid = get_named_compile_time_arg_val("apply_sigmoid") != 0;

constexpr uint32_t NX = moe_router::kXPieces;
constexpr uint32_t GATE_TILES = moe_router::kGatePieces * DT * EG;

// A custom SFPU routine on dest slot 0 (it walks the slots it needs itself)
#define MOE_ROUTER_SFPU(fn)  \
    SFPU_UNARY_INIT(unused), \
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, 0, VectorMode::RC_custom)

// dest is not cleared between kernels and the matmul accumulates into it from its first acquire: clear both halves
FORCE_INLINE void clear_dest() {
    MATH(({
        using namespace ckernel;
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
        TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
    }));
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_pieces, cb_gate, cb_scores);
    clear_dest();

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    CircularBuffer cbx_(cb_x), cbk(cb_k0), cbg(cb_gate), cbp(cb_pieces), cbb(cb_bias), cbm(cb_absmax), cbs(cb_scaler),
        cbo(cb_scores), cbo2(cb_biased);
    cbs.wait_front(1);

    uint32_t current = 0xFFFFFFFFu;
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t key = u / RT;
        if (key != current) {
            if (current != 0xFFFFFFFFu) {
                cbg.pop_front(GATE_TILES);
                cbb.pop_front(EG);
            }
            cbg.wait_front(GATE_TILES);
            cbb.wait_front(EG);
            current = key;
        }
        cbx_.wait_front(DT);

        // 1. K_0 of each row
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        copy_init(cb_x);
        copy_tile(cb_x, 0, 0);
        copy_tile(cb_x, 0, 1);
        for (uint32_t c = 0; c < DT; ++c) {
            if (c > 0) {
                copy_tile(cb_x, c, 1);
            }
            MATH((MOE_ROUTER_SFPU(moe_router_absmax)));
        }
        tile_regs_commit();
        tile_regs_wait();
        cbm.reserve_back(1);
        pack_reconfig_data_format(cb_absmax);
        pack_tile(0, cb_absmax);
        cbm.push_back(1);
        tile_regs_release();

        cbm.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format(cb_absmax, cb_scaler);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_absmax, cb_scaler, cb_k0);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_absmax, cb_scaler, 0, 0, 0);
        reduce_uninit();
        MATH((MOE_ROUTER_SFPU(moe_router_k0)));
        tile_regs_commit();
        tile_regs_wait();
        cbk.reserve_back(1);
        pack_reconfig_data_format(cb_k0);
        pack_tile(0, cb_k0);
        cbk.push_back(1);
        tile_regs_release();
        cbm.pop_front(1);

        // 2. x pieces: piece i of k tile c -> page i * DT + c
        cbk.wait_front(1);
        cbp.reserve_back(NX * DT);
        pack_reconfig_data_format(cb_pieces);
        for (uint32_t c = 0; c < DT; ++c) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            copy_tile(cb_x, c, 0);
            reconfig_data_format_srca(cb_k0);
            unary_bcast_init<BroadcastType::COL>(cb_k0);
            unary_bcast<BroadcastType::COL>(cb_k0, 0, 1);
            unary_bcast_uninit<BroadcastType::COL>(cb_k0);
            MATH((MOE_ROUTER_SFPU(moe_router_split)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < NX; ++i) {
                pack_tile<true>(2 + i, cb_pieces, i * DT + c);
            }
            tile_regs_release();
        }
        cbp.push_back(NX * DT);
        cbx_.pop_front(DT);
        cbk.pop_front(1);

        // 3. logits: dest tiles 0 .. EG - 1 += x piece i (k tile c) @ gate piece j (k tile c, the group's EG tiles)
        cbp.wait_front(NX * DT);
        reconfig_data_format(cb_gate, cb_pieces);
        matmul_block_init(cb_pieces, cb_gate, 0, EG, 1, NX * DT);
        tile_regs_acquire();
        for (uint32_t p = 0; p < moe_router::kNumPairs; ++p) {
            const uint32_t i = moe_router::kPairs.v[p] >> 8, j = moe_router::kPairs.v[p] & 0xFF;
            for (uint32_t c = 0; c < DT; ++c) {
                matmul_block(cb_pieces, cb_gate, i * DT + c, (j * DT + c) * EG, 0, 0, EG, 1, NX * DT);
            }
        }
        // 4. scores, biased scores
        if constexpr (apply_sigmoid) {
            sigmoid_tile_init<false>();
            for (uint32_t t = 0; t < EG; ++t) {
                sigmoid_tile<VectorMode::RC, false>(t);
            }
        }
        reconfig_data_format_srca(cb_bias);
        unary_bcast_init<BroadcastType::ROW>(cb_bias);
        for (uint32_t t = 0; t < EG; ++t) {
            unary_bcast<BroadcastType::ROW>(cb_bias, t, EG + t);
        }
        unary_bcast_uninit<BroadcastType::ROW>(cb_bias);
        add_binary_tile_init();
        for (uint32_t t = 0; t < EG; ++t) {
            add_binary_tile(t, EG + t, EG + t);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scores);
        cbo.reserve_back(EG);
        for (uint32_t t = 0; t < EG; ++t) {
            pack_tile(t, cb_scores);
        }
        cbo.push_back(EG);
        cbo2.reserve_back(EG);
        for (uint32_t t = 0; t < EG; ++t) {
            pack_tile(EG + t, cb_biased);
        }
        cbo2.push_back(EG);
        tile_regs_release();
        cbp.pop_front(NX * DT);
    }
    if (current != 0xFFFFFFFFu) {
        cbg.pop_front(GATE_TILES);
        cbb.pop_front(EG);
    }
}
