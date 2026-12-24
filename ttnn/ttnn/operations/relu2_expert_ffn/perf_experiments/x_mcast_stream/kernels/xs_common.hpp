// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// x_mcast_stream bench: shared schedule. The expert table (16 offsets + 16 counts) comes in as common runtime
// args [2 .. 33]; the round order (expert, chunk, K-block) is the op's.
#pragma once
#include <stdint.h>

namespace xs {

constexpr uint32_t N_EXPERTS = 16;
constexpr uint32_t TILE_ROWS = 32;
constexpr uint32_t M_BLK = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t KB = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t LT = get_named_compile_time_arg_val("lt");
constexpr uint32_t N_PREP = get_named_compile_time_arg_val("n_prep");
constexpr uint32_t ROW_BYTES = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t X_DEPTH = get_named_compile_time_arg_val("x_depth");
constexpr uint32_t NKB = LT / KB;
constexpr uint32_t XBLK = M_BLK * KB;
constexpr uint32_t SEG_BYTES = KB * 64;
constexpr uint32_t cb_x_id = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_x_rm_id = get_named_compile_time_arg_val("cb_x_rm");
constexpr uint32_t cb_x_tilized_id = get_named_compile_time_arg_val("cb_x_tilized");

struct Table {
    uint32_t off[N_EXPERTS];
    uint32_t cnt[N_EXPERTS];
    void load() {
        for (uint32_t e = 0; e < N_EXPERTS; ++e) {
            off[e] = get_common_arg_val<uint32_t>(2 + e);
            cnt[e] = get_common_arg_val<uint32_t>(2 + N_EXPERTS + e);
        }
    }
    uint32_t row_tiles(uint32_t e) const { return (cnt[e] + TILE_ROWS - 1) / TILE_ROWS; }
    uint32_t chunks(uint32_t e) const { return (row_tiles(e) + M_BLK - 1) / M_BLK; }
    uint32_t rounds() const {
        uint32_t r = 0;
        for (uint32_t e = 0; e < N_EXPERTS; ++e) {
            r += chunks(e) * NKB;
        }
        return r;
    }
};

}  // namespace xs
