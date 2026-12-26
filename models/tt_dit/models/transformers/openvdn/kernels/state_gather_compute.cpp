// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN state gather (`ops.gather_linear_state`, bridge "alpha") for one unit (query frame t, head):
//
//     state[t] = before[t] * exp(sum_{u in before range} la[u])  +  after[t] * exp(sum_{u in after range} la[u])
//
// with the products along the key channels (each state column scaled). The bridge sums are matmuls of a selector
// tile (every row the 0/1 indicator of the frames in range, as the composite's bridge matrices) with la's three bf16
// parts (exact products, fp32 sums), so every row of the result already holds the sum: the bridge comes out as a
// tile broadcast over the state's rows. The rest is fp32 on the SFPU (state tiles unpacked to DST, exact).
//
// Compile-time args: none. Runtime args: none (one unit per core).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {
// DST tile 0 -> its bf16 hi part in place (round to nearest, SFPSTOCHRND), the rest x - hi in tile 1: the split the
// readout did itself before (readout_fused_compute.cpp vdn_split_bf16), so its products are unchanged.
__attribute__((noinline)) void gather_split_bf16() {
#pragma GCC unroll 1
    for (int v = 0; v < 32; ++v) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = hi;
        sfpi::dst_reg[32] = x - hi;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t cb_sel = 0;    // bf16 [side][r]
constexpr uint32_t cb_la = 1;     // bf16 [p][r][c4]
constexpr uint32_t cb_state = 2;  // fp32, unpacked to DST: before, after per state tile
constexpr uint32_t cb_bridge = 3;  // fp32, unpacked to DST: [side][c4]
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_out_lo = 17;  // SPLIT: the lo parts (cb_out the hi parts)
constexpr uint32_t TILES = 16;

ALWI void copy_to(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}
}  // namespace

void kernel_main() {
    // SPLIT: write the state as bf16 hi / lo parts (for the readout) instead of fp32.
    constexpr bool SPLIT = get_compile_time_arg_val(0) != 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_sel, cb_la, cb_bridge);
    cb_wait_front(cb_sel, 4);
    cb_wait_front(cb_la, 24);

    for (uint32_t side = 0; side < 2; ++side) {
        for (uint32_t c = 0; c < 4; ++c) {
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_sel, cb_la);
            matmul_init(cb_sel, cb_la);
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t p = 0; p < 3; ++p) {
                    matmul_tiles(cb_sel, cb_la, side * 2 + r, (p * 2 + r) * 4 + c, 0);
                }
            }
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, cb_bridge);
            tile_regs_release();
        }
    }
    cb_pop_front(cb_sel, 4);
    cb_pop_front(cb_la, 24);
    cb_wait_front(cb_bridge, 8);

    for (uint32_t i = 0; i < TILES; ++i) {
        const uint32_t c = i % 4;
        cb_wait_front(cb_state, 2);
        tile_regs_acquire();
        copy_to(cb_state, 0, 0);
        copy_to(cb_bridge, c, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_to(cb_state, 1, 2);
        copy_to(cb_bridge, 4 + c, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        if constexpr (SPLIT) {
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gather_split_bf16, 0, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_out);
        if constexpr (SPLIT) {
            pack_one(1, cb_out_lo);
        }
        tile_regs_release();
        cb_pop_front(cb_state, 2);
    }
    cb_pop_front(cb_bridge, 8);
}
