// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {

// One 32-bit hash per SFPU lane over the raw UInt32 tile in Dest. The tile is 32 sfpi vectors of 32 lanes; lane L
// reads vector v's word for v = 0..31 in order (the binding's docstring gives which word that is). Per word, a
// Jenkins one-at-a-time step: h += x; h += h << 10; h ^= h >> 6, then the one-at-a-time final mix. Every step is a
// bijection of h for a fixed x, and h += x of x for a fixed h, so changing any single word changes its lane's hash.
// The 32 lane hashes overwrite vector 0 (face 0, rows 0-3, even columns) for the writer to fold. All lanes start from
// the same seed, so lanes that read the same words hash alike; the writer's fold keeps such tiles apart.
inline void tile_hash_lanes() {
    sfpi::vInt h = static_cast<int>(0x9E3779B9u);
#pragma GCC unroll 32
    for (int v = 0; v < 32; v++) {
        const sfpi::vInt x = sfpi::dst_reg[v].mode<sfpi::DataLayout::I32>();
        h = h + x;
        h = h + (h << 10u);
        h = h ^ sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(h) >> 6u);
    }
    h = h + (h << 3u);
    h = h ^ sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(h) >> 11u);
    h = h + (h << 15u);
    sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = h;
}

}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::out);
    copy_init(dfb::in);
    MATH(SFPU_UNARY_INIT(unused));

    for (uint32_t i = 0; i < num_tiles; ++i) {
        dfb_in.wait_front(1);
        tile_regs_acquire();
        copy_tile(dfb::in, 0, 0);
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, tile_hash_lanes, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        dfb_in.pop_front(1);

        dfb_out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, dfb::out);
        tile_regs_release();
        dfb_out.push_back(1);
    }
}
