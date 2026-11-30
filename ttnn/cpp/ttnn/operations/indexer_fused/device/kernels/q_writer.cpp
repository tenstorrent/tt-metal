// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q writer: the Rb x C output block (subblock-major in cb_q_out) to the head-split q pages, in chunks of out_rows rows
// (nope: one output row group of sb_h rows per chunk as Q compute pushes it; rope_hadamard: the rope chunks), each
// chunk flushed before it is released.
// wqb_on_writer: first streams this core's wq_b K-blocks (indexer_fused_q.hpp) on this RISC's NoC.
// Column n of the projection is head n / 4, channel tile n % 4: page (h * Rb + i) * 4 + n % 4.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_args.hpp"
#include "indexer_fused_q.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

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
    constexpr bool wqb_on_writer = get_compile_time_arg_val(ct::WQB_ON_WRITER) != 0;
    constexpr uint32_t cb_wqb_block = get_compile_time_arg_val(ct::CB_WQB_BLOCK);
    constexpr uint32_t kb_q = get_compile_time_arg_val(ct::KB_Q);
    constexpr uint32_t Nq_t = get_compile_time_arg_val(ct::NQ_T);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(ct::NUM_K_BLOCKS);
    constexpr uint32_t wqb_tile_bytes = get_compile_time_arg_val(ct::WQB_TILE_BYTES);
    constexpr uint32_t wqb_depth = get_compile_time_arg_val(ct::WQB_DEPTH);
    constexpr uint32_t col_stride = get_compile_time_arg_val(ct::COL_STRIDE);
    constexpr auto q_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto wqb_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr uint32_t out_tiles = out_rows * C;
    constexpr uint32_t sb_tiles = sb_h * sb_w;
    constexpr uint32_t in1_num_subblocks = C / sb_w;

    const uint32_t q_addr = get_common_arg_val<uint32_t>(ca::Q_ADDR);
    const uint32_t n0 = get_arg_val<uint32_t>(indexer_fused::q_core_rt::N0);
    const auto q = TensorAccessor(q_args, q_addr, q_tile_bytes);
#ifdef IF_ABL_Q
    return;
#endif

    if constexpr (wqb_on_writer) {
        MaybeDeviceZoneScope("q_wqb");
        const auto wqb = TensorAccessor(wqb_args, get_common_arg_val<uint32_t>(ca::WQB_ADDR), wqb_tile_bytes);
        indexer_fused::stream_wqb<cb_wqb_block, kb_q, C, Nq_t, num_k_blocks, wqb_tile_bytes, wqb_depth, col_stride>(
            wqb, n0);
    }
    for (uint32_t r0 = 0; r0 < Rb; r0 += out_rows) {
        {
            MaybeDeviceZoneScope("q_wr_wait");
            cb_wait_front(cb_q_out, out_tiles);
        }
        MaybeDeviceZoneScope("q_wr");
#ifdef IF_ABL_QWR
        cb_pop_front(cb_q_out, out_tiles);
        continue;
#endif
        const uint32_t src = get_read_ptr(cb_q_out);
        for (uint32_t t = 0; t < out_tiles; ++t) {
            const uint32_t sb = t / sb_tiles;
            const uint32_t in_sb = t % sb_tiles;
            const uint32_t i = r0 + (sb / in1_num_subblocks) * sb_h + in_sb / sb_w;
            const uint32_t n = n0 + ((sb % in1_num_subblocks) * sb_w + in_sb % sb_w) * col_stride;
            noc_async_write_tile(((n / 4) * Rb + i) * 4 + n % 4, q, src + t * q_tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_q_out, out_tiles);
    }
    noc_async_write_barrier();
}
