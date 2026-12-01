// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits (router_kernel.py): logits[t, e] = sum_j x[t, j] * g[j, e] in fp32, the same arithmetic as
// CoreMultiHeadMoE._router_lanes' ttnn ops (bit-identical): LANES accumulator lanes, lane l sums j = l, l + LANES,
// ... in order (first term an SFPU multiply, then SFPU addcmul, as ttnn.multiply / ttnn.addcmul), then the lanes
// summed pairwise (l_i + l_{i+LANES/2}, ... as the ttnn.add tree). Per output tile, the lanes run in bit-reversed
// order so the pairwise sums happen as soon as both halves exist (a stack of at most log2(LANES) + 1 tiles).
// Operands per step: bcast_col(x[:, j]) and bcast_row(g[j, :]) by the exact fp32 unpack-to-dest broadcasts.
// Dest (fp32, full sync: 8 tiles): 2 = x operand, 3 = g operand (the unpack-to-dest slots: below 4, so the LLK's
// per-bank zero-flag clear hits the slot itself), stack slots 0, 1, 4, 5, 6.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_GB = get_compile_time_arg_val(0);
constexpr uint32_t CB_XB = get_compile_time_arg_val(1);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
constexpr uint32_t DT = get_compile_time_arg_val(3);
constexpr uint32_t LANES = get_compile_time_arg_val(4);
constexpr uint32_t STEPS = DT * 32 / LANES;
constexpr uint32_t ONE = 0x3F800000u;  // 1.0f: ttnn.addcmul's default value
constexpr uint32_t D_X = 2, D_G = 3;
constexpr uint32_t SLOTS[6] = {0, 1, 4, 5, 6, 7};

FORCE_INLINE void operands(CircularBuffer& cbx, CircularBuffer& cbg) {
    cbx.wait_front(1);
    cbg.wait_front(1);
    unary_bcast_init<BroadcastType::COL>(CB_XB);
    unary_bcast<BroadcastType::COL>(CB_XB, 0, D_X);
    unary_bcast_init<BroadcastType::ROW>(CB_GB);
    unary_bcast<BroadcastType::ROW>(CB_GB, 0, D_G);
    cbx.pop_front(1);
    cbg.pop_front(1);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_GB, CB_XB, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * RT_GRID_Y + get_absolute_logical_y();
    const uint32_t count = RT_TOTAL / RT_NCORES + (core_i < RT_TOTAL % RT_NCORES ? 1 : 0);

    CircularBuffer cbx(CB_XB), cbg(CB_GB), cbo(CB_OUT);
    for (uint32_t t = 0; t < count; ++t) {
        tile_regs_acquire();
        uint32_t depth = 0;
        uint32_t level[6];
        for (uint32_t i = 0; i < LANES; ++i) {
            const uint32_t slot = SLOTS[depth];
            for (uint32_t m = 0; m < STEPS; ++m) {
                operands(cbx, cbg);
                if (m == 0) {
                    mul_binary_tile_init();
                    mul_binary_tile(D_X, D_G, slot);
                } else {
                    addcmul_tile_init();
                    addcmul_tile<DataFormat::Float32>(slot, D_X, D_G, slot, ONE);
                }
            }
            level[depth++] = 0;
            while (depth >= 2 && level[depth - 1] == level[depth - 2]) {
                add_binary_tile_init();
                add_binary_tile(SLOTS[depth - 2], SLOTS[depth - 1], SLOTS[depth - 2]);
                level[depth - 2] += 1;
                --depth;
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(SLOTS[0], CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
}
