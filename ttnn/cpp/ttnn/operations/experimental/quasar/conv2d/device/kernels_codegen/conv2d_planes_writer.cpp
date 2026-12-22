// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime PLANES: the cluster's data-movement hart besides the wave.
//
// 1. cb_band is the head of the cluster's plane shard (borrowed from the uploaded tensor): reserved and pushed whole,
//    no byte moved. The NEOs unpack every window tile in place from the shard.
// 2. The output, interleaved in DRAM in tile layout (a convolution run through DRAM leaves its output there):
//    cb_out_tiles is BLOCKED by the block of block_tile_rows x N_sub tiles, block (p N_b / N_sub + s) C + t = NEO t's
//    pass p of its tile-rows over its run s of channel tiles. The NEO's tile-rows and its passes over them are the
//    dealing of conv2d_planes_rows.hpp, which the compute kernel follows too: tile i N_sub + d of the block is output
//    tile (pl_row0 + the NEO's first tile-row + the pass's first + i, col_start + s N_sub + d), page row * n_tiles +
//    col. A pass of fewer tile-rows than the block leaves the block's last tiles unwritten and they are not stored;
//    nor is the block of a pass without rows, which the NEO pushes unwritten. The ring holds every block of the
//    cluster (no slot is reused), so the writes stay in flight and are waited for once, at the end.
//
// Explicit sync on both rings (the host lists them in disable_dfb_implicit_sync_for); every NoC write carries the user
// id 2 (the weight reader's transfers are id 0), handed back as 0 at the end.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_planes_rows.hpp"

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a cluster's channel tiles are whole runs of N_sub");
    constexpr uint32_t num_sub = N_b / N_sub;
    // The dealing's parameters (conv2d_planes_rows.hpp), as the compute kernel takes them.
    constexpr uint32_t pass_rows = get_arg(args::pass_tile_rows);
    constexpr uint32_t block_rows = get_arg(args::block_tile_rows);
    constexpr uint32_t neo_passes = get_arg(args::neo_passes);
    static_assert(pass_rows >= 1 && block_rows >= 1, "a pass and a block take at least one tile-row");
    constexpr uint32_t blk = block_rows * N_sub;
    constexpr uint32_t band_entries = get_arg(args::band_entries);

    const uint32_t rows = get_arg(args::pl_rows);         // the cluster's output tile-rows (0: a cluster without rows)
    const uint32_t row0 = get_arg(args::pl_row0);         // its first output tile-row
    const uint32_t col_start = get_arg(args::col_start);  // its first channel tile (N group n)

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer out(dfb::cb_out_tiles);
    Noc noc;
    const auto acc_out = TensorAccessor(tensor::output);
    constexpr NocOptVals txn = {.trid = 2};

    // 1. the plane shard
    band.reserve_back(band_entries);
    band.push_back(band_entries);
    // 2. the output's blocks, in the ring's order. Each NEO's cut of its tile-rows into the cluster's passes, and the
    // output tile-row its next pass starts at, are set up once: the loop adds up the passes' tile-rows.
    const uint32_t passes = conv2d_planes::cluster_passes(rows, C, pass_rows, block_rows);
    const conv2d_planes::EvenCut neos = conv2d_planes::neo_cut(rows, C);
    conv2d_planes::PassCut cuts[C];
    uint32_t next_row[C];
    for (uint32_t t = 0; t < C; ++t) {
        const conv2d_planes::RowRun neo = neos.part(t);
        cuts[t] = conv2d_planes::PassCut(neo.count, passes, pass_rows, block_rows);
        next_row[t] = row0 + neo.first;
    }
    const uint32_t page_bytes = out.get_entry_size();
    for (uint32_t p = 0; p < neo_passes; ++p) {
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = col_start + s * N_sub;
            for (uint32_t t = 0; t < C; ++t) {
                // The pass's tile-rows (none: the block was pushed unwritten).
                const uint32_t pass_tile_rows = p < passes ? cuts[t].count(p) : 0;
                out.wait_front(blk);
                const uint32_t src = out.get_read_ptr();
                for (uint32_t i = 0; i < pass_tile_rows; ++i) {
                    const uint32_t row = next_row[t] + i;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        noc.async_write<NocOptions::TXN_ID>(
                            UnicastEndpoint{},
                            acc_out,
                            page_bytes,
                            {.addr = src + (i * N_sub + d) * page_bytes},
                            {.page_id = row * n_tiles + col0 + d},
                            txn);
                    }
                }
                out.pop_front(blk);      // the ring holds every block of the cluster: the slot is never written again
                if (s + 1 == num_sub) {  // the pass's last run of channel tiles: the NEO's next pass starts after it
                    next_row[t] += pass_tile_rows;
                }
            }
        }
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(txn);
    // Hand the hart back with id 0 in its tag register: the user id must not outlive the kernel.
    noc_async_write_set_trid(0, noc.get_noc_id());
}
