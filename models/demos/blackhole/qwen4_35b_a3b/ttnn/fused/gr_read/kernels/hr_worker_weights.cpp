// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), worker c, NOC 1 kernel (the reader slot): streams the worker's weights from its DRAM bank,
// the down block (36 tiles) first and the up block (32 tiles) after it has landed, so the DRAM serves the down blocks
// of all workers first (the critical path) and the up blocks while the partial sums are exchanged.  One contiguous read
// each; the RISC blocks in the issue while the NoC is saturated, which is why the other RISC does everything else.
// Named compile-time args: cb_wd, cb_wu, down_tiles, up_tiles, up_delay_cycles.  Compile-time args:
// TensorAccessorArgs(weights). Runtime args: 0 weights addr, 1 c.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "hr_common.h"

void kernel_main() {
    const uint32_t weights_addr = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_wd = get_named_compile_time_arg_val("cb_wd");
    constexpr uint32_t cb_wu = get_named_compile_time_arg_val("cb_wu");
    constexpr uint32_t down_tiles = get_named_compile_time_arg_val("down_tiles");
    constexpr uint32_t up_tiles = get_named_compile_time_arg_val("up_tiles");
    constexpr uint32_t up_delay = get_named_compile_time_arg_val("up_delay_cycles");
    constexpr uint32_t up_chunks = get_named_compile_time_arg_val("up_chunks");
    constexpr uint32_t up_depth = get_named_compile_time_arg_val("up_depth");
    constexpr uint32_t down_depth = get_named_compile_time_arg_val("down_depth");
    constexpr uint32_t chunk_tiles = up_tiles / up_chunks;
    constexpr auto weights_args = TensorAccessorArgs<0>();

    const auto weights = TensorAccessor(weights_args, weights_addr);
    const Noc noc;
    DataflowBuffer wd(cb_wd);
    DataflowBuffer wu(cb_wu);
    const uint32_t w_bytes = get_tile_size(cb_wd);

    const uint32_t t_start = get_timestamp_32b();
    wd.reserve_back(down_tiles);
    wu.reserve_back(up_tiles);
    {
        // down block: the 4 rank chunks (one per branch, 8 tiles), then the 4 inject tiles; pushed as each lands (the
        // compute kernel accumulates the branches as they arrive), at most `down_depth` reads in flight
        DeviceZoneScopedN("ww_down");
        const uint32_t wd_base = wd.get_write_ptr();
        const uint32_t tile0 = c * (down_tiles + up_tiles);
        constexpr uint32_t rank_chunks = down_tiles / 9;  // = branches
        constexpr uint32_t rank_tiles = 8;
        constexpr uint32_t chunks = rank_chunks + 1;
        auto issue = [&](uint32_t i) {
            NocOptVals trid;
            trid.trid = 8 + i;
            const uint32_t first = i * rank_tiles;  // the inject chunk (i == rank_chunks) starts at tile 32
            const uint32_t tiles = i < rank_chunks ? rank_tiles : rank_chunks;
            noc.async_read<NocOptions::TXN_ID>(
                weights,
                CoreLocalMem<uint32_t>(wd_base + first * w_bytes),
                tiles * w_bytes,
                {.page_id = tile0 + first},
                {},
                trid);
        };
        for (uint32_t i = 0; i < (down_depth < chunks ? down_depth : chunks); ++i) {
            issue(i);
        }
        for (uint32_t i = 0; i < chunks; ++i) {
            NocOptVals trid;
            trid.trid = 8 + i;
            noc.async_read_barrier<NocOptions::TXN_ID>(trid);
            wd.push_back(i < rank_chunks ? rank_tiles : rank_chunks);
            if (i + down_depth < chunks) {
                issue(i + down_depth);
            }
        }
    }
    {
        // The up block streams only after `up_delay` wall-clock cycles from kernel start (~ the time the DRAM needs for
        // the down blocks of all 64 workers): the up reads of workers whose down block arrived early would otherwise
        // take DRAM bandwidth from the workers still waiting for theirs, and the slowest of those sets the exchange
        // start.
        DeviceZoneScopedN("ww_delay");
        while (static_cast<uint32_t>(get_timestamp_32b() - t_start) < up_delay) {
        }
    }
    {
        DeviceZoneScopedN("ww_up");
        // `up_chunks` reads (one per branch with the pipelined gate), at most `up_depth` in flight, each pushed as it
        // lands so the gate compute starts on the first branch while the later ones are still in flight absolute
        // destination addresses: the CB write pointer moves with every push
        const uint32_t wu_base = wu.get_write_ptr();
        auto issue = [&](uint32_t i) {
            NocOptVals trid;
            trid.trid = 4 + i;
            noc.async_read<NocOptions::TXN_ID>(
                weights,
                CoreLocalMem<uint32_t>(wu_base + i * chunk_tiles * w_bytes),
                chunk_tiles * w_bytes,
                {.page_id = c * (down_tiles + up_tiles) + down_tiles + i * chunk_tiles},
                {},
                trid);
        };
        for (uint32_t i = 0; i < (up_depth < up_chunks ? up_depth : up_chunks); ++i) {
            issue(i);
        }
        for (uint32_t i = 0; i < up_chunks; ++i) {
            NocOptVals trid;
            trid.trid = 4 + i;
            noc.async_read_barrier<NocOptions::TXN_ID>(trid);
            wu.push_back(chunk_tiles);
            if (i + up_depth < up_chunks) {
                issue(i + up_depth);
            }
        }
    }
}
