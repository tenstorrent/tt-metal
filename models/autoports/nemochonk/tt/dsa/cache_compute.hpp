// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef BFP8_CACHE
#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

namespace packed_kv {
// Unpack and pack the flat row pairs as ordinary TT tiles. With no
// permutation between these operations each group still covers 16 adjacent
// values from a single token and shares one exponent.
template <uint32_t Input, uint32_t Output, uint32_t Tiles, uint32_t Peer = Input, uint32_t Rows = 1>
inline void convert() {
    constexpr uint32_t width = Tiles < 4 ? Tiles : 4;
    static_assert(Tiles % width == 0);
    // Consecutive rows can share the same copy setup. Keep each
    // wait and release separate so a pair may wrap the ring.
    for (uint32_t row = 0; row < Rows; ++row) {
        cb_wait_front(Input, Tiles);
        if constexpr (Peer != Input) {
            cb_wait_front(Peer, Tiles);
        }
        cb_reserve_back(Output, Tiles);
        if (!row) {
            reconfig_data_format(Input, Input);
            pack_reconfig_data_format(Output);
            copy_init(Input);
        }
        for (uint32_t t = 0; t < Tiles; t += width) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < width; ++i) {
                copy_tile(Input, t + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < width; ++i) {
                pack_tile(i, Output);
            }
            tile_regs_release();
        }
        cb_push_back(Output, Tiles);
        cb_pop_front(Input, Tiles);
        if constexpr (Peer != Input) {
            cb_pop_front(Peer, Tiles);
        }
    }
}
}  // namespace packed_kv
#endif
