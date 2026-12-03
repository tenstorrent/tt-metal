// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits, two expert tiles per unit (router_kernel.router_logits(pair=True), a36): the arithmetic of
// compute_router.cpp per output element (bit-identical): LANES accumulator lanes, lane l sums j = l, l + LANES, ...
// in order (SFPU multiply, then SFPU addcmul), then the lanes summed pairwise (l_i + l_{i+LANES/2}, ...).
// What changes is the operand traffic: per step one column-broadcast x operand serves both expert tiles (one x
// unpack and one set of inits per two products instead of per product). The lane results go to L1 (CB_LANE, fp32,
// exact) and the pairwise tree runs per output tile afterwards (bit-reversed post-order, as compute_router.cpp).
// Dest (fp32, full sync: 8 tiles): main loop 0 = g of tile 0, 1 = g of tile 1, 2 = x (unpack-to-dest slots below
// 4), 4 / 5 = the two lane accumulators; tree: 3 = unpack slot, stack slots 0, 1, 4, 5, 6.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/copy_dest_values.h"
#if RT_EPI
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#endif
#include "api/compute/compute_kernel_hw_startup.h"
#ifndef RT_DIAG
#define RT_DIAG 0
#endif
#if RT_SFPI || RT_COMPACT
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "magi_router_sfpu.hpp"
#endif
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_GB = get_compile_time_arg_val(0);
constexpr uint32_t CB_XB = get_compile_time_arg_val(1);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
constexpr uint32_t DT = get_compile_time_arg_val(3);
constexpr uint32_t LANES = get_compile_time_arg_val(4);
constexpr uint32_t CB_LANE = get_compile_time_arg_val(5);
constexpr uint32_t LOG_LANES = get_compile_time_arg_val(6);
constexpr uint32_t STEPS = DT * 32 / LANES;
constexpr uint32_t ONE = 0x3F800000u;  // 1.0f: ttnn.addcmul's default value
#ifndef RT_GR
#define RT_GR 1
#endif
// RT_GR (row tiles per unit, 1 or 2; a36 router4): each step's x operands serve both expert tiles and each g operand
// both row tiles. Main-loop slots: g 0 / 1, x 2 (/ 3), accumulators 4 + 2 ri + k (all unpack-to-dest slots below 4).
constexpr uint32_t GR = RT_GR;
constexpr uint32_t NT = 2 * GR;  // output tiles per unit, index ri * 2 + k
constexpr uint32_t D_G0 = 0, D_G1 = 1, D_X = 2, D_U = 3, D_A = 4;
constexpr uint32_t SLOTS[6] = {0, 1, 4, 5, 6, 7};

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_GB, CB_XB, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * RT_GRID_Y + get_absolute_logical_y();
    const uint32_t count = RT_TOTAL / RT_NCORES + (core_i < RT_TOTAL % RT_NCORES ? 1 : 0);

    CircularBuffer cbx(CB_XB), cbg(CB_GB), cbo(CB_OUT), cbl(CB_LANE);
#if RT_EPI
    CircularBuffer cbbias(RT_CB_BIAS), cbo2(RT_CB_OUT2);
#endif
#if RT_GRES
    // a42 "rgres": the (head, ep) gate pages resident in CB_GB (NPG pages, pushed once per (head, ep) by the reader;
    // units (head, ep)-major), indexed lane * (STEPS / 4) + ch
    constexpr uint32_t NPG = LANES * (STEPS / 4);
    constexpr uint32_t RTP_ = (RT_ROWS + GR - 1) / GR;
    const uint32_t start = core_i * (RT_TOTAL / RT_NCORES) + (core_i < RT_TOTAL % RT_NCORES ? core_i : RT_TOTAL % RT_NCORES);
    uint32_t gcur = 0xFFFFFFFFu;
#endif
    for (uint32_t t = 0; t < count; ++t) {
#if RT_GRES
        {
            const uint32_t key = (start + t) / RTP_;
            if (key != gcur) {
                if (gcur != 0xFFFFFFFFu) {
                    cbg.pop_front(NPG);
                }
                cbg.wait_front(NPG);
                gcur = key;
            }
        }
#endif
        // lanes in natural order; each lane's NT accumulators packed to CB_LANE (index NT * lane + tile)
        cbl.reserve_back(NT * LANES);
        for (uint32_t lane = 0; lane < LANES; ++lane) {
            tile_regs_acquire();
#if RT_COMPACT
            // a38: compact operand tiles (writer_router_x3.cpp / reader_router_gate3.cpp): per 4 steps one g tile
            // (slot 0) and GR x tiles (slots 1, 2) unpacked as they are, one SFPI pass per chunk
            // (magi_router_sfpu.hpp magi_router_chunk*): the same products / SFPMADs in the same order
            for (uint32_t ch = 0; ch < STEPS / 4; ++ch) {
                cbx.wait_front(GR);
                cbg.wait_front(1);
                copy_init(CB_GB);
                copy_tile(CB_GB, 0, 0);
                for (uint32_t ri = 0; ri < GR; ++ri) {
                    copy_tile(CB_XB, ri, 1 + ri);
                }
                cbx.pop_front(GR);
                cbg.pop_front(1);
                MATH((SFPU_UNARY_INIT(unused)));
                if (ch == 0) {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_chunk_first, 0, VectorMode::RC_custom)));
                } else {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_chunk, 0, VectorMode::RC_custom)));
                }
            }
#elif RT_B4
            // a38: 4 steps per circular-buffer transaction (x tiles s * GR + ri, g tiles 2 s + k), SFPI products
            for (uint32_t ch = 0; ch < STEPS / 4; ++ch) {
                cbx.wait_front(4 * GR);
                cbg.wait_front(8);
                for (uint32_t s = 0; s < 4; ++s) {
                    unary_bcast_init<BroadcastType::COL>(CB_XB);
                    for (uint32_t ri = 0; ri < GR; ++ri) {
                        unary_bcast<BroadcastType::COL>(CB_XB, s * GR + ri, D_X + ri);
                    }
                    unary_bcast_init<BroadcastType::ROW>(CB_GB);
                    unary_bcast<BroadcastType::ROW>(CB_GB, 2 * s, D_G0);
                    unary_bcast<BroadcastType::ROW>(CB_GB, 2 * s + 1, D_G1);
                    MATH((SFPU_UNARY_INIT(unused)));
                    if (ch == 0 && s == 0) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_first, 0, VectorMode::RC_custom)));
                    } else {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_mad, 0, VectorMode::RC_custom)));
                    }
                }
                cbx.pop_front(4 * GR);
                cbg.pop_front(8);
            }
#elif RT_GC
            // a38: g from precomputed compact tiles (one per 4 steps, unpacked as is: slot 0), x by COLUMN
            // broadcast per step (slots 1 (, 2)); one SFPI pass per step (magi_router_gc_t), the same arithmetic
            for (uint32_t ch = 0; ch < STEPS / 4; ++ch) {
#if !RT_GRES
                cbg.wait_front(1);
#endif
#if RT_XB16
                reconfig_data_format_srca(CB_GB);  // fp32 (unpack to dest) after the bf16 x sources
#endif
                copy_init(CB_GB);
#ifndef RT_DIAGB
#define RT_DIAGB 0
#endif
                if (!(RT_DIAGB & 16)) {  // (a42 timing diagnostic 16: no g tile copies)
#if RT_GRES
                    copy_tile(CB_GB, lane * (STEPS / 4) + ch, 0);
#else
                    copy_tile(CB_GB, 0, 0);
#endif
                }
#if RT_XB16
                reconfig_data_format_srca(CB_XB);  // bf16 x sources (widened exactly into the fp32 dest)
#endif
#if RT_GC4
                // a42: one row tile, the chunk's 4 steps in one SFPI pass (x of step s in slot 1 + s, accumulators in
                // slots 5 / 6, held in LREGs across the steps: magi_router_gc4_t)
                cbx.wait_front(4);
                unary_bcast_init<BroadcastType::COL>(CB_XB);
                for (uint32_t s = 0; s < 4; ++s) {
                    unary_bcast<BroadcastType::COL>(CB_XB, s, 1 + s);
                }
                cbx.pop_front(4);
                MATH((SFPU_UNARY_INIT(unused)));
                if (ch == 0) {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc4_first, 0, VectorMode::RC_custom)));
                } else {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc4, 0, VectorMode::RC_custom)));
                }
                if (false)
#elif RT_GC2
                // one row tile: two steps per SFPI pass (x of step s in slot 1, s + 1 in slot 2)
                for (uint32_t s = 0; s < 4; s += 2) {
                    cbx.wait_front(2);
                    unary_bcast_init<BroadcastType::COL>(CB_XB);
                    unary_bcast<BroadcastType::COL>(CB_XB, 0, 1);
                    unary_bcast<BroadcastType::COL>(CB_XB, 1, 2);
                    cbx.pop_front(2);
                    MATH((SFPU_UNARY_INIT(unused)));
                    if (ch == 0 && s == 0) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc2_first, 0, VectorMode::RC_custom)));
                    } else if (s == 0) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc2_0, 0, VectorMode::RC_custom)));
                    } else {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc2_2, 0, VectorMode::RC_custom)));
                    }
                }
                if (false)
#endif
#ifndef RT_XSB4
#define RT_XSB4 0
#endif
#if RT_XSB4
                cbx.wait_front(4 * GR);  // a42: the chunk's x sources in one CB transaction (writer SB = 4)
#endif
                for (uint32_t s = 0; s < 4; ++s) {
#if !RT_XSB4
                    cbx.wait_front(GR);
#endif
#ifndef RT_DIAGB
#define RT_DIAGB 0  // a42 timing diagnostics (wrong results): 1 no SFPU, 2 no x broadcast unpacks
#endif
                    if (!(RT_DIAGB & 2)) {
                        unary_bcast_init<BroadcastType::COL>(CB_XB);
                        for (uint32_t ri = 0; ri < GR; ++ri) {
                            unary_bcast<BroadcastType::COL>(CB_XB, (RT_XSB4 ? s * GR : 0) + ri, 1 + ri);
                        }
                    }
#if !RT_XSB4
                    cbx.pop_front(GR);
#endif
                    if (!(RT_DIAGB & 1)) {
                        MATH((SFPU_UNARY_INIT(unused)));
                    }
                    if (RT_DIAGB & 1) {
                    } else if (ch == 0 && s == 0) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc_first, 0, VectorMode::RC_custom)));
                    } else if (s == 0) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc_0, 0, VectorMode::RC_custom)));
                    } else if (s == 1) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc_1, 0, VectorMode::RC_custom)));
                    } else if (s == 2) {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc_2, 0, VectorMode::RC_custom)));
                    } else {
                        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                            DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_gc_3, 0, VectorMode::RC_custom)));
                    }
                }
#if RT_XSB4
                cbx.pop_front(4 * GR);
#endif
#if !RT_GRES
                cbg.pop_front(1);
#endif
            }
#else
            for (uint32_t m = 0; m < STEPS; ++m) {
                cbx.wait_front(GR);
                cbg.wait_front(2);
#if RT_DIAG != 2 && RT_DIAG != 3  // (RT_DIAG: timing only, wrong results: 1 no SFPU, 2 no unpacks, 3 neither)
                unary_bcast_init<BroadcastType::COL>(CB_XB);
                for (uint32_t ri = 0; ri < GR; ++ri) {
                    unary_bcast<BroadcastType::COL>(CB_XB, ri, D_X + ri);
                }
                unary_bcast_init<BroadcastType::ROW>(CB_GB);
                unary_bcast<BroadcastType::ROW>(CB_GB, 0, D_G0);
                unary_bcast<BroadcastType::ROW>(CB_GB, 1, D_G1);
#endif
                cbx.pop_front(GR);
                cbg.pop_front(2);
#if RT_SFPI
                // a38: every accumulator of the unit in one SFPI pass (magi_router_sfpu.hpp), same arithmetic
                if (RT_DIAG != 1 && RT_DIAG != 3) {
                    MATH((SFPU_UNARY_INIT(unused)));
                }
                if (RT_DIAG == 1 || RT_DIAG == 3) {
                } else if (m == 0) {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_first, 0, VectorMode::RC_custom)));
                } else {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, magi_router_mad, 0, VectorMode::RC_custom)));
                }
#else
                if (m == 0) {
                    mul_binary_tile_init();
                    for (uint32_t ri = 0; ri < GR; ++ri) {
                        mul_binary_tile(D_X + ri, D_G0, D_A + 2 * ri);
                        mul_binary_tile(D_X + ri, D_G1, D_A + 2 * ri + 1);
                    }
                } else {
                    addcmul_tile_init();
                    for (uint32_t ri = 0; ri < GR; ++ri) {
                        addcmul_tile<DataFormat::Float32>(D_A + 2 * ri, D_X + ri, D_G0, D_A + 2 * ri, ONE);
                        addcmul_tile<DataFormat::Float32>(D_A + 2 * ri + 1, D_X + ri, D_G1, D_A + 2 * ri + 1, ONE);
                    }
                }
#endif
            }
#endif  // RT_COMPACT
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < NT; ++i) {
#if RT_GC4
                pack_tile<true>(5 + i, CB_LANE, NT * lane + i);  // a42 RT_GC4: accumulators in slots 5 / 6
#else
                pack_tile<true>(D_A + i, CB_LANE, NT * lane + i);
#endif
            }
            tile_regs_release();
        }
        cbl.push_back(NT * LANES);
#if RT_XB16
        reconfig_data_format_srca(CB_LANE);  // fp32 again for the lane tree (after the bf16 x sources)
#endif
        // pairwise lane sums per output tile, bit-reversed post-order (compute_router.cpp's stack)
        cbl.wait_front(NT * LANES);
        for (uint32_t k = 0; k < NT; ++k) {
            tile_regs_acquire();
            uint32_t depth = 0;
            uint32_t level[6];
#ifndef RT_DIAGB
#define RT_DIAGB 0
#endif
            // (RT_DIAGB & 8, a42 timing diagnostic: no lane tree, lane 0 only)
            for (uint32_t i = 0; i < ((RT_DIAGB & 8) ? 1u : LANES); ++i) {
                uint32_t lane = 0;
                for (uint32_t b = 0; b < LOG_LANES; ++b) {
                    lane |= ((i >> b) & 1u) << (LOG_LANES - 1 - b);
                }
                copy_init(CB_LANE);
                copy_tile(CB_LANE, NT * lane + k, D_U);
                copy_dest_values_init();
                copy_dest_values<DataFormat::Float32>(D_U, SLOTS[depth]);
                level[depth++] = 0;
                while (depth >= 2 && level[depth - 1] == level[depth - 2]) {
                    add_binary_tile_init();
                    add_binary_tile(SLOTS[depth - 2], SLOTS[depth - 1], SLOTS[depth - 2]);
                    level[depth - 2] += 1;
                    --depth;
                }
            }
#if RT_EPI
            // a36 "rte": scores = sigmoid(logits) (ttnn.sigmoid's precise mode) and scores + bias (row-broadcast
            // expert bias, fp32 SFPU add as ttnn.add) -> CB_OUT / CB_OUT2
            if (k == 0) {
                cbbias.wait_front(2);
            }
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(SLOTS[0]);
            unary_bcast_init<BroadcastType::ROW>(RT_CB_BIAS);
            unary_bcast<BroadcastType::ROW>(RT_CB_BIAS, k & 1, D_U);
            unary_bcast_uninit<BroadcastType::ROW>(RT_CB_BIAS);
            add_binary_tile_init();
            add_binary_tile(SLOTS[0], D_U, D_U);
#endif
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(SLOTS[0], CB_OUT);
            cbo.push_back(1);
#if RT_EPI
            cbo2.reserve_back(1);
            pack_tile(D_U, RT_CB_OUT2);
            cbo2.push_back(1);
#endif
            tile_regs_release();
#if RT_EPI
            if (k + 1 == NT) {
                cbbias.pop_front(2);
            }
#endif
        }
        cbl.pop_front(NT * LANES);
    }
#if RT_GRES
    if (gcur != 0xFFFFFFFFu) {
        cbg.pop_front(NPG);
    }
#endif
}
