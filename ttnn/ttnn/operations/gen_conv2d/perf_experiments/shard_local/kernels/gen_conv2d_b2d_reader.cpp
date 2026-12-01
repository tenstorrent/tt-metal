// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d block2d regime (Perf 1, tournament 3) — reader (NCRISC, NoC1).
//
// Tile-direct convs (1x1 / stride 1 / unpadded, TILE in + out) on a BLOCK_SHARDED input use the 2D split of
// the shard grid: core (r, c) computes M-tiles [m_lo, m_lo + mr) of shard row r x N-tiles [n0, n0 + nbc)
// over the full K in one block (host _block2d_program).
//
// A side: cb_a holds the row peers' shards back to back ([c'][i][kl], mr x sk tiles per peer), so each peer is
// ONE NoC read of its rows (one read per (row, peer) measured 10 -> 4.5 us on conv2d-017). The gather is split
// by direction: this RISC (NoC1) reads its own shard and the peers east of it; the writer (NoC0) reads the
// peers west of it and hands them over with one cb_tok token. The input is immutable during the op, so the
// reads need no synchronization with the peers.
//
// Output: once the gather is done this RISC drains the output, one tile-row of nbc tiles at a time, through the
// output TensorAccessor (any output placement). DRAM writes on NoC1 measured 13.2 vs 17.8 us on NoC0 (017).
//
// Raw NoC reads (no dataflow helper): the per-peer whole-shard reads into a staged layout have no helper.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/shard_local/kernels/gen_conv2d_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
    constexpr uint32_t sm = get_named_compile_time_arg_val("sm");
    constexpr uint32_t nx = get_named_compile_time_arg_val("nx");
    constexpr uint32_t itb = get_named_compile_time_arg_val("in_tile_bytes");
    constexpr uint32_t otb = get_named_compile_time_arg_val("out_tile_bytes");
    constexpr uint32_t out_ct = get_named_compile_time_arg_val("out_ct");

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t r = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);
    const uint32_t mr = get_arg_val<uint32_t>(4);    // this core's M-tiles (0: nothing to compute)
    const uint32_t m_lo = get_arg_val<uint32_t>(5);  // first of them within the shard row
    const uint32_t n0 = get_arg_val<uint32_t>(6);
    const uint32_t nbc = get_arg_val<uint32_t>(7);  // this core's N-tiles (0: nothing to compute)
    constexpr uint32_t peers_arg = 8;               // nx (x, y) virtual coords of the shard row's cores
    if (mr == 0 || nbc == 0) {
        return;
    }
    constexpr auto o_args = TensorAccessorArgs<0>();
    const auto o_acc = TensorAccessor(o_args, out_addr, otb);

    const uint32_t a_pages = mr * sk * nx;
    const uint32_t peer_bytes = mr * sk * itb;
    const uint32_t src_off = in_addr + m_lo * sk * itb;
    {
        MaybeDeviceZoneScope("b2d_a_gather");
        cb_reserve_back(cb_a, a_pages);
        const uint32_t base = get_write_ptr(cb_a);
        for (uint32_t cc = c; cc < nx; ++cc) {  // own shard + the peers east (the writer reads the west ones)
            noc_async_read(
                get_noc_addr(
                    get_arg_val<uint32_t>(peers_arg + 2 * cc), get_arg_val<uint32_t>(peers_arg + 2 * cc + 1), src_off),
                base + cc * peer_bytes,
                peer_bytes);
        }
        noc_async_read_barrier();
    }
    {
        MaybeDeviceZoneScope("b2d_a_west_wait");  // the writer's half of the gather
        cb_wait_front(cb_tok, 1);
        cb_pop_front(cb_tok, 1);
    }
    cb_push_back(cb_a, a_pages);

    MaybeDeviceZoneScope("b2d_out_write");  // includes the waits on compute's output tile-rows
    for (uint32_t i = 0; i < mr; ++i) {
        cb_wait_front(cb_out, nbc);
        const uint32_t l1 = get_read_ptr(cb_out);
        const uint32_t mt = r * sm + m_lo + i;
        for (uint32_t q = 0; q < nbc; ++q) {
            noc_async_write(l1 + q * otb, o_acc.get_noc_addr(mt * out_ct + n0 + q), otb);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, nbc);
    }
    noc_async_write_barrier();
}
