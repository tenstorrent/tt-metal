// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q writer: the Rb x C output block (subblock-major in cb_q_out) to the head-split q pages, in chunks of out_rows rows
// (nope: one output row group of sb_h rows per chunk as Q compute pushes it; rope_hadamard: the rope chunks), each
// chunk flushed before it is released.
// Column n of the projection is head n / 4, channel tile n % 4: page (h * Rb + i) * 4 + n % 4.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_args.hpp"
#include <api/debug/kernel_profiler.hpp>

void kernel_main() {
    namespace ct = indexer_fused::q_writer_ct;
    namespace ca = indexer_fused::q_writer_common;
    constexpr uint32_t cb_q_out = get_compile_time_arg_val(ct::CB_Q_OUT);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t sb_h = get_compile_time_arg_val(ct::SB_H);
    constexpr uint32_t sb_w = get_compile_time_arg_val(ct::SB_W);
    constexpr uint32_t q_tile_bytes = get_compile_time_arg_val(ct::Q_TILE_BYTES);
    constexpr uint32_t out_rows = get_compile_time_arg_val(ct::OUT_ROWS);
    constexpr uint32_t col_stride = get_compile_time_arg_val(ct::COL_STRIDE);
    constexpr auto q_args = TensorAccessorArgs<ct::COUNT>();
    constexpr uint32_t out_tiles = out_rows * C;
    constexpr uint32_t sb_tiles = sb_h * sb_w;
    constexpr uint32_t in1_num_subblocks = C / sb_w;

    const uint32_t q_addr = get_common_arg_val<uint32_t>(ca::Q_ADDR);
    const uint32_t n0 = get_arg_val<uint32_t>(indexer_fused::q_core_rt::N0);
    const auto q = TensorAccessor(q_args, q_addr, q_tile_bytes);

    for (uint32_t r0 = 0; r0 < Rb; r0 += out_rows) {
        {
            DeviceZoneScopedN("q_wr_wait");
            cb_wait_front(cb_q_out, out_tiles);
        }
        DeviceZoneScopedN("q_wr");
        const uint32_t src = get_read_ptr(cb_q_out);
        for (uint32_t t = 0; t < out_tiles; ++t) {
            const uint32_t sb = t / sb_tiles;
            const uint32_t in_sb = t % sb_tiles;
            const uint32_t i = r0 + (sb / in1_num_subblocks) * sb_h + in_sb / sb_w;
            const uint32_t n = n0 + ((sb % in1_num_subblocks) * sb_w + in_sb % sb_w) * col_stride;
            // q is (1, H, rows, 128): q tile column n is tile n % kTileRowTiles of head n / kTileRowTiles.
            constexpr uint32_t head_tiles = indexer_fused::kTileRowTiles;
            const uint32_t head = n / head_tiles;
            noc_async_write_tile((((head * Rb) + i) * head_tiles) + (n % head_tiles), q, src + t * q_tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_q_out, out_tiles);
    }
    noc_async_write_barrier();
}
