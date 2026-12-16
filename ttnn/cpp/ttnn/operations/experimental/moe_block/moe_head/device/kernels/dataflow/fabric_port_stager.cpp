// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// BRISC stages packets for one fabric link and X direction using NoC 1.
// Read the leading local X group from DRAM while the engine loads X, then
// read local and relayed shards from L1. After each handoff, copy the
// down projection or latent tiles and return credit when the reads finish.
// Skip padded rows and keep packet groups aligned with the sender.
// Note: in this op the reading side runs on BRISC (RISCV_0) and the sending side on NCRISC (RISCV_1), opposite to
//  tt-metal's Reader/Writer config convention, on purpose; the fabric-landed shards are read on NoC 1, the fabric
//  routers' NoC
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/paired_down.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/x_gather.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/latent_all_to_all.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/reduce_scatter.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"

// (x's accessor args: the kernel's only positional compile-time args, from 0 - the rest are named: x_gather.hpp)
constexpr auto x_accessor_args = TensorAccessorArgs<0>();
constexpr uint32_t direct_packets = get_named_compile_time_arg_val(x_gather_names::kXDirectPackets);

// This kernel's runtime args (head_gather_program.cpp ChipProgram::gather, `reader_args`), read once in kernel_main
namespace pair = moe_head_pair;
constexpr bool paired_down = get_named_compile_time_arg_val(pair::enabled) != 0;

struct FabricPortStagerArgs {
    const volatile tt_l1_ptr uint32_t* paired = nullptr;
    uint32_t x_address;                           // [0] x in DRAM (source_arg(SOURCE_X))
    uint32_t x_own_address;                       // [1] the matmul cores' x-own L1
    uint32_t gather_link;                         // [2] my fabric link
    uint32_t arrival_counter_address;             // [3] groups released by the local watcher
    uint32_t num_entries;                         // [4]
    XGatherEntries entries;                       // [5 ..] num_entries x 3 words
    XGatherDestinationTables destination_tables;  // then: my chip's (HeadModel::tables)
    uint32_t x_loaded_counter_address;            // then: the matmul cores' "own shard loaded" counter here
    uint32_t x_loaded_count;                      // its full count (every matmul core)
    ReduceScatterArgs reduce_scatter;             // then: reduce_scatter_block
    LatentAllToAllArgs latent_all_to_all;         // then: latent_block
    XGatherLiveChunkArgs live_chunks;             // (common args; a padded forward only: skip_padding_chunks)
};

FORCE_INLINE FabricPortStagerArgs read_fabric_port_stager_args() {
    FabricPortStagerArgs args;
    uint32_t arg_index = 0;
    args.x_address = moe_block_args::arg(arg_index++);
    args.x_own_address = moe_block_args::arg(arg_index++);
    args.gather_link = moe_block_args::arg(arg_index++);
    args.arrival_counter_address = moe_block_args::arg(arg_index++);
    args.num_entries = moe_block_args::arg(arg_index++);
    args.entries.words = moe_block_args::arg_pointer(arg_index);
    arg_index += 3 * args.num_entries;
    args.destination_tables.words = moe_block_args::arg_pointer(arg_index);
    arg_index += XGatherDestinationTables::num_words;
    args.x_loaded_counter_address = moe_block_args::arg(arg_index++);
    args.x_loaded_count = moe_block_args::arg(arg_index++);
    if constexpr (paired_down) {
        // Direction, output half, Y address, relay rows and diagonal leaders.
        args.paired = moe_block_args::arg_pointer(arg_index);
        arg_index += 3 + pair::owners + 2 * pair::rows;
    }
    args.reduce_scatter = read_reduce_scatter_args(arg_index);
    args.latent_all_to_all = read_latent_all_to_all_args(arg_index);
    if constexpr (skip_padding_chunks) {
        args.live_chunks = read_x_gather_live_chunk_args();
    }
    return args;
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
// Two links supply each remote rank. Send the strips to the row leader,
// then drain arriving output groups directly to their final DRAM pages.
static void receive_paired(const FabricPortStagerArgs& args) {
    const uint32_t link = args.gather_link, side = args.paired[1], forward = args.paired[0];
    const uint32_t direct = get_semaphore(pair::direct_ready), far = get_semaphore(pair::far_ready),
                   output = get_semaphore(pair::output_ready);
    const uint32_t base = args.x_own_address + pair::wire_offset, gather = args.x_own_address + pair::hidden_offset,
                   bytes = pair::tile_bytes;
    const uint32_t arrived = pair::hidden_ready + 1;
    auto word = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };

    // Each row's diagonal worker multicasts four input slices, starting with its own.
    auto deliver = [&](uint32_t source, uint32_t rank, uint32_t row) {
        const uint32_t x = args.paired[3 + pair::owners + 2 * row];
        const uint32_t y = args.paired[3 + pair::owners + 2 * row + 1];
        const uint32_t target = gather + (rank * pair::slice_tiles + link * pair::strip) * bytes;
        noc_async_write(base + source * bytes, get_noc_addr(x, y, target), pair::strip * bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(arrived + rank - 1)), 1);
    };
    for (uint32_t j = 0; j < pair::rows; ++j) {
        noc_semaphore_wait_min(word(direct), j + 1);
        deliver(pair::direct + j * pair::strip, forward ? 2 : 1, j);
    }

    for (uint32_t j = 0; j < pair::owners; ++j) {
        noc_semaphore_wait_min(word(far), j + 1);
        deliver(pair::far + j * pair::strip, 3, args.paired[3 + j]);
    }

    const uint32_t count = pair::remote_rows(forward);
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t page = (j + (forward ? 0 : pair::local_rows_forward)) * pair::output_columns +
                              (1 - side) * pair::half_columns + link * pair::link_columns;
        for (uint32_t i = 0; i < pair::link_columns; ++i) {
            if (i % pair::segment == 0) {
                noc_semaphore_wait_min(word(output), j * (pair::link_columns / pair::segment) + i / pair::segment + 1);
            }
            const auto yo = TensorAccessor(x_accessor_args, args.paired[2], bytes);
            noc_async_write_page(page + i, yo, base + (pair::incoming + pair::link_columns * j + i) * bytes);
        }
    }
    noc_async_write_barrier();

    noc_async_atomic_barrier();
}

void process_row_block(uint32_t block, const FabricPortStagerArgs& args) {
    x_gather_find_live_chunks(args.live_chunks);  // (a padded forward: the row chunks up to the last with a real row)
    volatile tt_l1_ptr uint32_t* x_loaded =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.x_loaded_counter_address);

    const auto x = TensorAccessor(
        x_accessor_args, args.x_address + block * row_block::kXStrideBytes, moe_block_tiles::kBf16TileBytes);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.arrival_counter_address);
    uint32_t relay_groups = 0;
    uint32_t batch_packets = 0, write_address = 0;
    uint32_t packets_pushed =
        0;  // (the phases after the gather; the gather adds whole groups - the staging buffer stays aligned)
    // (a word a matmul core of my link: kMaxPortCores at most - head_shared_words.hpp, the host checks it)
    uint32_t reduce_scatter_handoffs_seen[moe_head_reduce_scatter_words::kMaxPortCores];
    uint32_t reduce_scatter_chunks = 0;  // (reduce-scatter chunks staged)
    for (uint32_t chunk = 0; chunk < x_gather_num_live_chunks; ++chunk) {
        // In a multi-chunk block, the second word counts the first chunk only.
        const bool first_chunk_only = row_chunks > 1 && chunk == 0;
        auto* loaded = x_loaded + first_chunk_only;
        bool local_ready = false;
        for (uint32_t entry = 0; entry < args.num_entries; ++entry) {
            const uint32_t packets_per_chunk = args.entries.packets_per_chunk(entry);
            uint32_t packets_staged = 0;
            const auto real_row_tiles = x_gather_mask(chunk);  // (chunk's real row tiles)
            x_gather_walk(
                chunk,
                args.entries.shard(entry),
                args.entries.part(entry),
                args.gather_link,
                [&](uint32_t row_tile,
                    uint32_t k_step,
                    uint32_t shard_tile,
                    uint32_t step_tile,
                    uint32_t packet_tiles) {
                    if (batch_packets == 0) {
                        cb_reserve_back(staging_cb, tiles_per_packet * packets_per_group);
                        write_address = get_write_ptr(staging_cb);
                    }
                    const uint32_t cb_address =
                        write_address + batch_packets * tiles_per_packet * moe_block_tiles::kBf16TileBytes;
                    const bool leading_group = chunk == 0 && entry == 0 && packets_staged < direct_packets;
                    if (entry == 0 && !leading_group && !local_ready) {
                        noc_semaphore_wait_min(loaded, args.x_loaded_count);
                        local_ready = true;
                    }
                    if ((real_row_tiles >> (row_tile - chunk * chunk_row_tiles)) & 1) {
                        if (leading_group) {
                            constexpr uint32_t owner_rows = row_chunks > 1 ? chunk_row_tiles / tp_size : 0;
                            const uint32_t row = padded_global_row_tile(
                                0, row_tile, chunk_row_tiles, owner_rows, row_chunks * owner_rows);
                            const uint32_t first_tile = row * k_steps_per_shard * k_step_tiles + shard_tile;
                            for (uint32_t tile = 0; tile < packet_tiles; ++tile) {
                                noc_async_read(
                                    x.get_noc_addr(first_tile + tile),
                                    cb_address + tile * moe_block_tiles::kBf16TileBytes,
                                    moe_block_tiles::kBf16TileBytes);
                            }
                        } else {
                            const XGatherDestination source = args.destination_tables.destination(
                                args.x_own_address, chunk, row_tile, k_step, step_tile);
                            noc_async_read(
                                get_noc_addr(source.noc_x, source.noc_y, source.address),
                                cb_address,
                                packet_tiles * moe_block_tiles::kBf16TileBytes);
                        }
                    }
                    ++batch_packets;
                    ++packets_staged;
                    if (batch_packets == packets_per_group || packets_staged == packets_per_chunk) {
                        noc_async_read_barrier();
                        cb_push_back(staging_cb, tiles_per_packet * packets_per_group);
                        batch_packets = 0;
                    }
                },
                [&] {
                    if (entry && packets_per_chunk) {
                        noc_semaphore_wait_min(arrived, ++relay_groups);
                    }
                });
        }
        if (first_chunk_only) {
            noc_semaphore_wait_min(loaded, args.x_loaded_count);
            noc_semaphore_inc(get_noc_addr(args.x_loaded_counter_address + sizeof(uint32_t)), 0u - args.x_loaded_count);
        }
        if (chunk + 1 == x_gather_num_live_chunks) {
            // (re-arm: every engine core counted itself on every port)
            noc_semaphore_wait_min(x_loaded, args.x_loaded_count);
            noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(x_loaded)), 0u - args.x_loaded_count);
            noc_async_atomic_barrier();
        }
        const uint32_t reduce_scatter_target = paired_down ? 0 : reduce_scatter_chunks_after_gather(chunk);
        if (reduce_scatter_chunks < reduce_scatter_target) {
            for (; reduce_scatter_chunks < reduce_scatter_target; ++reduce_scatter_chunks) {
                latent_all_to_all_gather(
                    args.destination_tables,
                    args.gather_link,
                    args.latent_all_to_all,
                    packets_pushed,
                    reduce_scatter_chunks);
                if constexpr (!owner_down) {
                    reduce_scatter_gather(
                        args.reduce_scatter, packets_pushed, reduce_scatter_chunks, reduce_scatter_handoffs_seen);
                }
            }
            if (chunk + 1 < x_gather_num_live_chunks && packets_pushed % packets_per_group) {
                // (more gather follows: pad to a whole group - the gather writes whole groups; the sender pops it)
                const uint32_t pad = packets_per_group - packets_pushed % packets_per_group;
                cb_reserve_back(staging_cb, pad * tiles_per_packet);
                cb_push_back(staging_cb, pad * tiles_per_packet);
                packets_pushed += pad;
            }
        }
    }
    if constexpr (paired_down) {
        receive_paired(args);
    }
    if (relay_groups) {
        noc_semaphore_inc(get_noc_addr(args.arrival_counter_address), 0u - relay_groups);
        noc_async_atomic_barrier();
    }
    if constexpr (row_block::BLOCKS > 1) {
        if (packets_pushed % packets_per_group) {  // (row blocks: the last group padded - the next block's gather
                                                   // writes whole groups from here)
            cb_reserve_back(staging_cb, (packets_per_group - packets_pushed % packets_per_group) * tiles_per_packet);
            cb_push_back(staging_cb, (packets_per_group - packets_pushed % packets_per_group) * tiles_per_packet);
        }
    }
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const FabricPortStagerArgs args = read_fabric_port_stager_args();
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(block, args);
        row_block::end(block);
    }
}
