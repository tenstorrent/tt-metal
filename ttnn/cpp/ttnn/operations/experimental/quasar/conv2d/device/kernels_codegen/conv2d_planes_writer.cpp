// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime PLANES: the cluster's data-movement hart besides the wave.
//
// 1. cb_band is the head of the cluster's plane shard (borrowed from the uploaded tensor): reserved and pushed whole,
//    no byte moved. The NEOs unpack every window tile in place from the shard.
// 2. The output, interleaved in DRAM in tile layout (a convolution run through DRAM leaves its output there):
//    cb_out_tiles is BLOCKED by a pass's 2 x N_sub tiles, block (u num_sub + s) C + t = NEO t's unit u, pass s: tile
//    i N_sub + d of it is output tile (pl_row0 + 2 (u C + t) + i, col_start + s N_sub + d), page row * n_tiles + col.
//    A block of a row-pair past the cluster's real ones (pl_rows) is pushed unwritten by its NEO and is not stored;
//    nor is a tile-row past the output's last (an odd number of tile-rows). The ring holds every block of the cluster
//    (no slot is reused), so the writes stay in flight and are waited for once, at the end.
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

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    constexpr uint32_t m_tiles = get_arg(args::m_tiles);
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t blk = M_b * N_sub;
    constexpr uint32_t U = get_arg(args::units_per_neo);
    constexpr uint32_t band_entries = get_arg(args::band_entries);

    const uint32_t rows = get_arg(args::pl_rows);         // the cluster's real row-pairs (0: a pad)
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
    // 2. the output's blocks, in the ring's order
    const uint32_t page_bytes = out.get_entry_size();
    for (uint32_t b = 0; b < U * num_sub * C; ++b) {
        const uint32_t pass = b / C;                      // u * num_sub + s
        const uint32_t q = (pass / num_sub) * C + b % C;  // the cluster's row-pair
        const uint32_t col0 = col_start + (pass % num_sub) * N_sub;
        out.wait_front(blk);
        if (q < rows) {
            const uint32_t src = out.get_read_ptr();
            for (uint32_t i = 0; i < M_b; ++i) {
                const uint32_t row = row0 + q * M_b + i;
                if (row < m_tiles) {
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
            }
        }
        out.pop_front(blk);  // the ring holds every block of the cluster: the slot is never written again
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(txn);
    // Hand the hart back with id 0 in its tag register: the user id must not outlive the kernel.
    noc_async_write_set_trid(0, noc.get_noc_id());
}
