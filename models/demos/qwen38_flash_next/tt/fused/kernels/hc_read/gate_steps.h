// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The hyper-connection read's gate stage (tt/fused/hc_read.py) as compute steps, in an fp32-dest compute kernel:
// program B's (gate_compute.cpp) and the merged read's (norm_compute.cpp with fuse_gate, QWEN38_HC_READ_V2). One
// LLK sequence for both, so the merged read is bitwise program B:
//   1. hc_gate_tiles: gate = bf16(sigmoid(act @ W_up[:, own columns])) (fp32 accumulation over the nlr act tiles in
//      order, sigmoid on the fp32 dest). The caller sets the data formats first (program B: its hw startup; the merged
//      read: a reconfig from the di product's).
//   2. hc_gated_tiles: gated = bf16(gate * xn) for the worker's tpc tiles.
//   3. hc_stream_sum_tiles (the owner of a hidden column, its stream-0 worker): x = bf16(fp32 sum over the streams of
//      gated, stream 0 first, then 1, 2, ...). batched: the other streams' tiles are copied into dest 1.. together and
//      then added into dest 0 one by one, in the same order (the same fp32 sums: fewer unpacker / SFPU inits per tile).

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tools/profiler/kernel_profiler.hpp"

namespace hc_gate {

using namespace ckernel;  // the compute API (resolved where these templates are defined)

// fp32 dest tiles of one acquire (half of the 8-tile dest with fp32 accumulation).
constexpr uint32_t FP32_DEST_TILES = 4;

// act [1 x nlr] @ W_up [nlr x tpc] -> sigmoid -> cb_gate (tpc bf16 tiles). Waits for and pops cb_act and cb_wup.
template <uint32_t cb_act, uint32_t cb_wup, uint32_t cb_gate, uint32_t nlr, uint32_t tpc>
ALWI void hc_gate_tiles() {
    static_assert(tpc <= FP32_DEST_TILES, "the gate's tpc output tiles share one fp32 dest acquire");
    cb_wait_front(cb_act, nlr);
    cb_wait_front(cb_wup, nlr * tpc);
    {
        DeviceZoneScopedN("B-gate");
        matmul_init(cb_act, cb_wup);
        cb_reserve_back(cb_gate, tpc);
        tile_regs_acquire();
        for (uint32_t r = 0; r < nlr; ++r) {
            for (uint32_t i = 0; i < tpc; ++i) {
                matmul_tiles(cb_act, cb_wup, r, r * tpc + i, i);
            }
        }
        sigmoid_tile_init();
        for (uint32_t i = 0; i < tpc; ++i) {
            sigmoid_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < tpc; ++i) {
            pack_tile(i, cb_gate);
        }
        tile_regs_release();
        cb_push_back(cb_gate, tpc);
    }
    cb_pop_front(cb_act, nlr);
    cb_pop_front(cb_wup, nlr * tpc);
}

// gated = gate * xn (bf16 operands, rounded to bf16) -> cb_gated. Waits for and pops cb_gate and cb_xn.
template <uint32_t cb_gate, uint32_t cb_xn, uint32_t cb_gated, uint32_t tpc>
ALWI void hc_gated_tiles() {
    cb_wait_front(cb_gate, tpc);
    cb_wait_front(cb_xn, tpc);
    {
        DeviceZoneScopedN("B-gated");
        reconfig_data_format(cb_gate, cb_xn);
        pack_reconfig_data_format(cb_gated);
        mul_tiles_init(cb_gate, cb_xn);
        cb_reserve_back(cb_gated, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles(cb_gate, cb_xn, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_gated);
            tile_regs_release();
        }
        cb_push_back(cb_gated, tpc);
    }
    cb_pop_front(cb_gate, tpc);
    cb_pop_front(cb_xn, tpc);
}

// The owner's x = bf16(sum over the streams of gated) per tile: its own (cb_gated, stream 0) in dest 0, then stream
// s = 1.. (cb_sgather page (s - 1) * tpc + i) added in order. Waits for and pops cb_gated and cb_sgather.
template <uint32_t cb_gated, uint32_t cb_sgather, uint32_t cb_x, uint32_t streams, uint32_t tpc, bool batched>
ALWI void hc_stream_sum_tiles() {
    cb_wait_front(cb_gated, tpc);
    cb_wait_front(cb_sgather, (streams - 1) * tpc);
    DeviceZoneScopedN("B-sum");
    reconfig_data_format_srca(cb_gated);
    pack_reconfig_data_format(cb_x);
    cb_reserve_back(cb_x, tpc);
    constexpr uint32_t scratch = FP32_DEST_TILES - 1;  // dest 1..3 hold the next streams' tiles (batched)
    for (uint32_t i = 0; i < tpc; ++i) {
        tile_regs_acquire();
        copy_tile_init(cb_gated);
        copy_tile(cb_gated, i, 0);
        if constexpr (batched) {
            for (uint32_t s0 = 1; s0 < streams; s0 += scratch) {
                const uint32_t m = (streams - s0) < scratch ? (streams - s0) : scratch;
                copy_tile_init(cb_sgather);
                for (uint32_t b = 0; b < m; ++b) {
                    copy_tile(cb_sgather, (s0 + b - 1) * tpc + i, 1 + b);
                }
                add_binary_tile_init();
                for (uint32_t b = 0; b < m; ++b) {
                    add_binary_tile(0, 1 + b, 0);
                }
            }
        } else {
            for (uint32_t s = 1; s < streams; ++s) {
                copy_tile_init(cb_sgather);
                copy_tile(cb_sgather, (s - 1) * tpc + i, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x);
        tile_regs_release();
    }
    cb_push_back(cb_x, tpc);
    cb_pop_front(cb_gated, tpc);
    cb_pop_front(cb_sgather, (streams - 1) * tpc);
}

}  // namespace hc_gate
