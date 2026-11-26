// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The compute kernel of the query hub core in program P1 of the attention half (fused/layer_attn/program.py): the
// sum over the chips of the lane sums of q_a's squares. Every chip's statistic tile (a Float32 [8, 32] tile, 1 KB:
// the first quarter of a Float32 [32, 32] page whose rest stays zero) has landed in slot c of the lane landing; the
// slots are added in chip order with Float32 adds in the SFPU (fused/collective/kernels/collective_compute.hpp
// sum_slots, the collective's own reduce), bit-equal on every chip.
//
// HY4A_LANE_FOLD: NOT TO BE ENABLED as it is (program.py AttnLayer(lane_fold=): it ran in P1 alone, and the first
// P1 + P2 trace with it on 32 chips left a chip stalled; see there).
// HY4A_LANE_FOLD (program.py AttnLayer(lane_fold=True); 8 token rows): four chips' statistic tiles land in ONE page,
// chip c in face c % 4 of page c / 4 (a statistic tile is exactly a face's bytes), so the landing is 8 pages instead
// of 32, and the kernel adds only what the hub reads: per page the 2 units of each face that hold the lane sums
// (face 0's rows 0..7, even columns: units 0 and 2; 2 DEST rows a unit, 8 lanes) into two accumulators at units 0
// and 2 of DEST slot 0: 64 unit adds and 8 unpacks instead of 31 full-tile adds and 32 unpacks (6 us of P1's
// critical path on every chip). Fixed order (page, then face), so every chip gets the same bits. The rest of the
// packed tile is whatever DEST held: the hub reads face 0's rows 0..7, even columns, only.
//
// Compile-time args: the landing's circular buffer (unpacked to DEST as Float32), the sum's, the slots (pages).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"

#include "collective_compute.hpp"

#ifdef HY4A_LANE_FOLD
#include "api/compute/eltwise_unary/eltwise_unary.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace {
constexpr int SLOT = 32;  // units of a [32, 32] Float32 page in DEST
constexpr int FACE = 8;   // units of a face

inline void lanes_zero() {
    sfpi::vFloat z = 0.0f;
    sfpi::dst_reg[0] = z;
    sfpi::dst_reg[2] = z;
}

// accumulators (slot 0: units 0, 2) += the lane sums of the 4 faces of the page in slot 1
inline void lanes_add() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat a = sfpi::dst_reg[2 * g];
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
            sfpi::vFloat b = sfpi::dst_reg[SLOT + FACE * k + 2 * g];
            a = a + b;
        }
        sfpi::dst_reg[2 * g] = a;
    }
}
}  // namespace
#endif
#endif

constexpr uint32_t cb_land = get_compile_time_arg_val(0);
constexpr uint32_t cb_sum = get_compile_time_arg_val(1);
constexpr uint32_t slots = get_compile_time_arg_val(2);

void kernel_main() {
    compute_kernel_hw_startup(cb_land, cb_sum);
    cb_wait_front(cb_land, slots);
#ifdef HY4A_LANE_FOLD
    cb_reserve_back(cb_sum, 1);
    copy_init(cb_land);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
    tile_regs_acquire();
    MATH((_llk_math_eltwise_unary_sfpu_params_(lanes_zero, 0, VectorMode::RC_custom)));
    for (uint32_t m = 0; m < slots; ++m) {
        copy_tile(cb_land, m, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(lanes_add, 0, VectorMode::RC_custom)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sum);
    tile_regs_release();
    cb_push_back(cb_sum, 1);
#else
    hy4_collective::sum_slots(cb_land, slots, 1, cb_sum);
#endif
    cb_pop_front(cb_land, slots);
}
