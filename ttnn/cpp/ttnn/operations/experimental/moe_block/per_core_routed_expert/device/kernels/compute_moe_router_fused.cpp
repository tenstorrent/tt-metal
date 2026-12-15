// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router with the top-k fused, compute. Per unit (head, row tile), as compute_moe_router_scores.cpp but for all the
// head's expert tiles: the rows' grids and x pieces once, then per pass of sub_tiles expert tiles the exact LoFi
// logits, sigmoid and bias, packed to cb_scores / cb_biased (the unit's expert_tiles tiles each, for the writer's
// top-k). Then the previous unit's weights from the writer's selected scores (cb_selected: top_k fp32 tiles, choice j
// of row i at tile j, row i, column 0): w_j = s_j * route_scale / sum_j s_j, fp32 SFPU adds in top-k order, the
// same operations as compute_moe_router_topk.cpp (so the same bits).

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
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"
#include "moe_router_scores_sfpu.hpp"
#include "api/debug/kernel_profiler.hpp"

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
constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
constexpr uint32_t cb_scale = get_named_compile_time_arg_val("cb_scale");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t ET = get_named_compile_time_arg_val("expert_tiles");
constexpr uint32_t SG = get_named_compile_time_arg_val("sub_tiles");
constexpr uint32_t RT = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t route_scale_bits = get_named_compile_time_arg_val("route_scale_bits");
// group_max: per unit one fp32 tile of group maxima to cb_gmax ((row, c) = max of the biased scores of experts c,
// c + 32, ...: the unit's ET biased tiles unpacked back to dest as fp32, lanewise SFPU max) for the selection's
// threshold (moe_router_fused_select.hpp select_row_gm)
constexpr bool group_max = get_named_compile_time_arg_val("group_max") != 0;
constexpr uint32_t cb_gmax = get_named_compile_time_arg_val("cb_gmax");
constexpr uint32_t score_buffers = get_named_compile_time_arg_val("score_buffers");

constexpr uint32_t NX = moe_router::kXPieces;
constexpr uint32_t GATE_TILES = moe_router::kGatePieces * DT * ET;
static_assert(ET % SG == 0 && 2 * SG <= 8, "a pass's scores and biased scores fill at most the 8 fp32 dest tiles");

#define MOE_ROUTER_SFPU(fn)  \
    SFPU_UNARY_INIT(unused), \
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, 0, VectorMode::RC_custom)

FORCE_INLINE void clear_dest() {
    MATH(({
        using namespace ckernel;
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
        TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
    }));
}

FORCE_INLINE void copy_to(uint32_t cb, uint32_t tile, uint32_t slot) {
    copy_init(cb);
    copy_tile(cb, tile, slot);
}

FORCE_INLINE void pack_to(uint32_t slot, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(slot, cb);
    tile_regs_release();
}

// One unit's weights (compute_moe_router_topk.cpp, sigmoid scores)
FORCE_INLINE void weights() {
    CircularBuffer cbsel(cb_selected), cbscale(cb_scale), cbw(cb_weights);
    {
        DeviceZoneScopedN("RC-WAIT-SEL");
        cbsel.wait_front(top_k);
    }
    DeviceZoneScopedN("RC-WEIGHTS");
    reconfig_data_format_srca(cb_selected);
    pack_reconfig_data_format(cb_scale);
    cbscale.reserve_back(1);
    tile_regs_acquire();
    copy_to(cb_selected, 0, 0);
    for (uint32_t j = 1; j < top_k; ++j) {
        copy_to(cb_selected, j, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    recip_tile_init();
    recip_tile(0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, route_scale_bits);
    pack_to(0, cb_scale);
    cbscale.push_back(1);
    cbscale.wait_front(1);

    cbw.reserve_back(top_k);
    for (uint32_t j = 0; j < top_k; ++j) {
        tile_regs_acquire();
        copy_to(cb_selected, j, 0);
        copy_to(cb_scale, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        pack_to(0, cb_weights);
    }
    cbw.push_back(top_k);
    cbscale.pop_front(1);
    cbsel.pop_front(top_k);
}

// The core's n-th unit's group maxima. The biased tiles were pushed to the writer (it pops them after its selection,
// which waits for this tile): the unpacker reads them where the packer put them (slot n % score_buffers of cb_biased,
// whose read pointer the unpacker never moves) once its own count of them says they are in.
FORCE_INLINE void group_maxima(uint32_t n) {
    static_assert(!group_max || ET <= 8,"the group maxima need the unit's biased tiles in the 8 fp32 dest tiles");
    CircularBuffer cbgm(cb_gmax);
    DeviceZoneScopedN("RC-GMAX");
    cb_wait_front(cb_biased, ET);  // (unpacker: received - its own acked count)
    cbgm.reserve_back(1);
    reconfig_data_format_srca(cb_biased);
    pack_reconfig_data_format(cb_gmax);
    tile_regs_acquire();
    copy_init(cb_biased);
    for (uint32_t t = 0; t < ET; ++t) {
        copy_tile(cb_biased, (n % score_buffers) * ET + t, t);
    }
    MATH((MOE_ROUTER_SFPU(moe_router_group_max<ET>)));
    pack_to(0, cb_gmax);
    cbgm.push_back(1);
    UNPACK((get_local_cb_interface(cb_biased).tiles_acked += ET));  // this thread's count only: the writer pops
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
        const uint32_t key = u / RT;  // the head
        {
            DeviceZoneScopedN("RC-WAIT-IN");
            if (key != current) {
                if (current != 0xFFFFFFFFu) {
                    cbg.pop_front(GATE_TILES);
                    cbb.pop_front(ET);
                }
                cbg.wait_front(GATE_TILES);
                cbb.wait_front(ET);
                current = key;
            }
            cbx_.wait_front(DT);
        }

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

        // 3, 4. per pass of SG expert tiles: logits, scores, biased scores
        cbp.wait_front(NX * DT);
        {
            DeviceZoneScopedN("RC-WAIT-OUT");
            cbo.reserve_back(ET);
            cbo2.reserve_back(ET);
        }
        DeviceZoneScopedN("RC-MATMUL");
        for (uint32_t g = 0; g < ET / SG; ++g) {
            reconfig_data_format(cb_gate, cb_pieces);
            matmul_block_init(cb_pieces, cb_gate, 0, SG, 1, NX * DT);
            tile_regs_acquire();
            for (uint32_t p = 0; p < moe_router::kNumPairs; ++p) {
                const uint32_t i = moe_router::kPairs.v[p] >> 8, j = moe_router::kPairs.v[p] & 0xFF;
                for (uint32_t c = 0; c < DT; ++c) {
                    matmul_block(cb_pieces, cb_gate, i * DT + c, (j * DT + c) * ET + g * SG, 0, 0, SG, 1, NX * DT);
                }
            }
            sigmoid_tile_init<false>();
            for (uint32_t t = 0; t < SG; ++t) {
                sigmoid_tile<VectorMode::RC, false>(t);
            }
            reconfig_data_format_srca(cb_bias);
            unary_bcast_init<BroadcastType::ROW>(cb_bias);
            for (uint32_t t = 0; t < SG; ++t) {
                unary_bcast<BroadcastType::ROW>(cb_bias, g * SG + t, SG + t);
            }
            unary_bcast_uninit<BroadcastType::ROW>(cb_bias);
            add_binary_tile_init();
            for (uint32_t t = 0; t < SG; ++t) {
                add_binary_tile(t, SG + t, SG + t);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_scores);
            for (uint32_t t = 0; t < SG; ++t) {
                pack_tile<true>(t, cb_scores, g * SG + t);
            }
            for (uint32_t t = 0; t < SG; ++t) {
                pack_tile<true>(SG + t, cb_biased, g * SG + t);
            }
            tile_regs_release();
        }
        cbo.push_back(ET);
        cbo2.push_back(ET);
        cbp.pop_front(NX * DT);
        if constexpr (group_max) {
            group_maxima(u - start);
        }

        // the previous unit's weights (the writer selects this unit's top-k meanwhile)
        if (u > start) {
            weights();
        }
    }
    if (current != 0xFFFFFFFFu) {
        cbg.pop_front(GATE_TILES);
        cbb.pop_front(ET);
    }
    if (count > 0) {
        weights();
    }
}
