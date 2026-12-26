// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The sliced GR programs, compute: the group sum (slices.h GroupSum): the members' fp32 partial tiles added two at a
// time into the 32-bit DEST.
#pragma once
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

template <uint32_t MEMBERS, uint32_t TILES>
void group_sum(uint32_t cb_sum, uint32_t cb_out) {
    CircularBuffer sum(cb_sum), out(cb_out);
    sum.wait_front(MEMBERS * TILES);
    reconfig_data_format(cb_sum, cb_sum);
    pack_reconfig_data_format(cb_out);
    add_init(cb_sum, cb_sum, true);
    for (uint32_t c = 0; c < TILES; c += 4) {
        const uint32_t n = TILES - c < 4 ? TILES - c : 4;
        tile_regs_acquire();
        for (uint32_t m = 0; m < MEMBERS; m += 2) {
            for (uint32_t i = 0; i < n; ++i) {
                add_tiles(cb_sum, cb_sum, m * TILES + c + i, (m + 1) * TILES + c + i, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(n);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        out.push_back(n);
    }
    sum.pop_front(MEMBERS * TILES);
}

// The sums due after row r of `count` (GroupSum::sums).
template <uint32_t MEMBERS, uint32_t TILES>
void group_sums(uint32_t self, uint32_t r, uint32_t count, uint32_t cb_sum, uint32_t cb_out) {
    for (uint32_t q = r < MEMBERS / 2 ? 0 : r - MEMBERS / 2; q < count && (q + MEMBERS / 2 == r || r + 1 == count);
         ++q) {
        if (q % MEMBERS == self) {
            group_sum<MEMBERS, TILES>(cb_sum, cb_out);
        }
    }
}
