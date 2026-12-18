// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime NEO_CHANNELS with several N groups: the output's way from a cluster to the output's shard.
//
// M group m's tile-rows are one shard of the output, n_tiles channel tiles wide, on the cluster of N group 0. The
// clusters of the other N groups work on the same tile-rows, each on its own N_b channel tiles from col_start on.
// cb_out_tiles is borrowed from the output on every cluster (the output's allocation is at the same address of every
// core's L1, and only N group 0's cores hold a shard in it), BLOCKED with a block of N_sub tiles: what one pass of a
// NEO packs of one tile-row. Block b is NEO b mod C's.
//
// A cluster of N group 0 (col_start 0) packed its tiles in place: this hart returns the credits of the blocks its NEOs
// push, one a NEO and tile-row, and moves no byte.
// A cluster of another N group packed each block where the ring has it, and its NEOs push a block for every pass and
// tile-row, pass group by pass group (conv2d_neo_channels_compute.cpp): NEO t's block number p * rows + r holds the
// output's tiles (tile-row row_start + r, columns col_start + t * N_neo + p * N_sub ...), which are consecutive pages
// of the shard. This hart sends each block there with one NoC write, as soon as it is pushed; a block of a tile-row
// past the output's last is not sent. No slot of the ring is used twice, so the writes stay in flight and are waited
// for once, at the end. Every transfer with the user id 0.
//
// Through the writer (CONV2D_NEO_CHANNELS_OUT_NATIVE, the host's Plan::out_through_writer; one N group too): the
// output is cut into other shards than the plan's M groups, the native op's, and cb_out_tiles is a ring of the program
// on every cluster. Every cluster packs block by block as the clusters of the other N groups do above, and this hart
// sends each block to its pages of the output, whose place the accessor resolves block by block (a block is
// consecutive pages of one tile-row, which lie in one shard), in writes of up to out_write_tiles tiles. As above the
// writes stay in flight and are waited for once, at the end: the output is whole when the writers have returned,
// and nothing in the program reads it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t m_tiles = get_arg(args::m_tiles);
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);
    constexpr uint32_t N_neo = get_arg(args::n_neo_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_neo % N_sub == 0, "a NEO's channel tiles are whole passes");
    static_assert(get_arg(args::out_block_tiles) == N_sub, "a block of cb_out_tiles is a pass's tiles of one tile-row");
    constexpr uint32_t num_pass = N_neo / N_sub;

    const uint32_t rows = get_arg(args::num_rounds);        // the cluster's tile-rows (0: a pad of the wave)
    const uint32_t row_start = get_arg(args::round_start);  // the first of them: the first tile-row of the shard
    const uint32_t col_start = get_arg(args::col_start);    // the cluster's first channel tile

    DataflowBuffer out(dfb::cb_out_tiles);
    Noc noc;
#ifdef CONV2D_NEO_CHANNELS_OUT_NATIVE
    {
        const auto acc_out = TensorAccessor(tensor::output);
        constexpr NocOptVals user_txn = {.trid = 0};
        constexpr uint32_t write_tiles = get_arg(args::out_write_tiles);  // the most tiles of one write
        static_assert(write_tiles >= 1, "a write holds a tile");
        const uint32_t page_bytes = out.get_entry_size();
        for (uint32_t p = 0; p < num_pass; ++p) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t t = 0; t < C; ++t) {
                    out.wait_front(N_sub);
                    if (row_start + r < m_tiles) {
                        const uint32_t page = (row_start + r) * n_tiles + col_start + t * N_neo + p * N_sub;
                        for (uint32_t d = 0; d < N_sub; d += write_tiles) {
                            const uint32_t part = N_sub - d < write_tiles ? N_sub - d : write_tiles;
                            noc.async_write<NocOptions::TXN_ID>(
                                UnicastEndpoint{},
                                PrecomposedUnicastEndpoint{},
                                part * page_bytes,
                                {.addr = out.get_read_ptr() + d * page_bytes},
                                {.noc_addr = acc_out.get_noc_addr(page + d)},
                                user_txn);
                        }
                    }
                    out.pop_front(N_sub);
                }
            }
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
    }
#else
    if (col_start == 0) {
        for (uint32_t b = 0; b < rows * C; ++b) {
            out.wait_front(N_sub);
            out.pop_front(N_sub);
        }
    } else {
        const auto acc_out = TensorAccessor(tensor::output);
        constexpr NocOptVals user_txn = {.trid = 0};
        const uint32_t page_bytes = out.get_entry_size();
        const uint64_t shard_base = acc_out.get_noc_addr(row_start * n_tiles);
        for (uint32_t p = 0; p < num_pass; ++p) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t t = 0; t < C; ++t) {
                    out.wait_front(N_sub);
                    if (row_start + r < m_tiles) {
                        noc.async_write<NocOptions::TXN_ID>(
                            UnicastEndpoint{},
                            PrecomposedUnicastEndpoint{},
                            N_sub * page_bytes,
                            {.addr = out.get_read_ptr()},
                            {.noc_addr = shard_base + (r * n_tiles + col_start + t * N_neo + p * N_sub) * page_bytes},
                            user_txn);
                    }
                    out.pop_front(N_sub);
                }
            }
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
    }
#endif
    // Hand the hart back with id 0 in its tag register.
    noc_async_write_set_trid(0, noc.get_noc_id());
}
