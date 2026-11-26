// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The reduce cores' sum of a landing's slots, two slots at a time through the FPU (fused/layer_common/transport.py
// Transport(pair_sum=True); reduce_sum.cpp HY4L_SUM_PAIRS), in place of hy4_collective::sum_slots (every slot copied
// into DEST and added to the running sum in the SFPU: 8 unpacks and 7 SFPU adds a tile for 8 slots, 13.5 us for a
// root reduce core's 12 tiles).
//
// Here a tile's first pair is one element-wise add of two unpacked tiles (SrcA + SrcB -> the Float32 DEST) and
// every further pair one accumulating add (DEST += SrcA + SrcB): 4 unpack pairs and 4 FPU adds a tile for 8 slots,
// up to 4 tiles of a part side by side in DEST and one pack each. The order of the Float32 additions is
//     ((s0 + s1) + (s2 + s3)) + (s4 + s5) ...      (a pair's own sum first, as the FPU forms it)
// which is not sum_slots' ((s0 + s1) + s2) + ...: the two can differ in the last Float32 bit before the one rounding
// to BFloat16 (the slots are BFloat16 values, so a pair's sum is exact in Float32; the accumulating adds round).
// The pattern is the tree's (ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/hybrid_routed_expert_ffn/
// device/kernels/moe_fused_swiglu_compute.cpp fold_dest): the seed overwrites DEST (tile_regs_acquire does not zero
// it), and the accumulate bit is sticky, so it is cleared at the end.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

namespace hy4l {

// `cb` holds members * tiles pages (slot after slot); reserves and pushes `tiles` pages of cb_out. The caller pops
// `cb`. Both buffers BFloat16, Float32 DEST accumulation.
ALWI void sum_pairs(uint32_t cb, uint32_t members, uint32_t tiles, uint32_t cb_out) {
    // Float32 tiles side by side in DEST. 4, not 8: with 8 the first run on the board (log g50m_r16_xfer_pair_row)
    // gave tiles 0..3 of every part the sums of tiles 4..7 (DEST indices 4..7 fell on 0..3) and the rest right.
    constexpr uint32_t BLOCK = 4;
    cb_reserve_back(cb_out, tiles);
    for (uint32_t t0 = 0; t0 < tiles; t0 += BLOCK) {
        const uint32_t w = tiles - t0 < BLOCK ? tiles - t0 : BLOCK;
        tile_regs_acquire();
        uint32_t m;
        if (members & 1u) {  // an odd count: the first slot alone is the seed
            copy_init(cb);
            for (uint32_t i = 0; i < w; ++i) {
                copy_tile(cb, t0 + i, i);
            }
            m = 1;
        } else {
            add_init(cb, cb, false /* acc_to_dest */);
            for (uint32_t i = 0; i < w; ++i) {
                add_tiles(cb, cb, t0 + i, tiles + t0 + i, i);
            }
            m = 2;
        }
        if (m + 1 < members) {
            add_init(cb, cb, true /* acc_to_dest */);
            for (; m + 1 < members; m += 2) {
                for (uint32_t i = 0; i < w; ++i) {
                    add_tiles(cb, cb, m * tiles + t0 + i, (m + 1) * tiles + t0 + i, i);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < w; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
    }
    add_init(cb, cb, false /* acc_to_dest */);  // (the accumulate bit is sticky)
    cb_push_back(cb_out, tiles);
}

}  // namespace hy4l
