// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf experiment batched_dest_tilize — FLOOR PROBE (output is garbage, measurement only).
// Unpack and math do nothing but the CB handshake; the pack thread runs the exact Tilize pack MOP of
// tilize_block for every tile, back to back, from whatever sits in DEST (no math sync, one final
// STALLWAIT for the packer). Its time = the packer's issue/throughput floor for this tile format.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);
    const uint32_t num_pieces = get_arg_val<uint32_t>(0);
    {
        MaybeDeviceZoneScope("compute_startup");
        compute_kernel_hw_startup(cb_in, cb_out);
    }
    MaybeDeviceZoneScope("compute_tilize");
    tilize_init(cb_in, piece_tiles, cb_out);
    for (uint32_t b = 0; b < num_pieces; ++b) {
        cb_wait_front(cb_in, piece_tiles);
        cb_reserve_back(cb_out, piece_tiles);
        for (uint32_t i = 0; i < piece_tiles; ++i) {
            PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(0, cb_out, i)));
        }
        cb_push_back(cb_out, piece_tiles);
        cb_pop_front(cb_in, piece_tiles);
    }
    PACK((TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK)));
}
