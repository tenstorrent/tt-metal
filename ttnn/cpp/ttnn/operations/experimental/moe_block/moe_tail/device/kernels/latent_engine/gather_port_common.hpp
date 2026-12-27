// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The staging reader and fabric sender share the packet order for each direction and link.
// A port normally handles one K half. In the two-block schedule one complete notification
// group moves to the other link in the second block. Each port sends its local shares first,
// then the shares it relays. It reads each share from its owner after tilization or arrival.
// The last packet of each group flushes the preceding writes on that link and increments
// the watcher's landed word. The watcher then signals the other owners in its group.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

// named compile-time args (moe_tail_named_args; moe_tail_program_factory engine_workload, the ports' list)
constexpr uint32_t row_tiles_per_chunk = get_named_compile_time_arg_val(moe_tail_named_args::kRowTilesPerChunk);
// (the fabric's max payload / a tile)
constexpr uint32_t tiles_per_packet = get_named_compile_time_arg_val(moe_tail_named_args::kTilesPerPacket);
// Staging slots are page-aligned even when the payload ends halfway through a tile.
constexpr uint32_t staging_pages = transport::packet_pages(transport_mask, max_share_tiles, tiles_per_packet);
constexpr uint32_t num_pairs = get_named_compile_time_arg_val(moe_tail_named_args::kNumPairs);
constexpr uint32_t landed_group_columns = get_named_compile_time_arg_val(moe_tail_named_args::kLandedGroupColumns);
// landing slots and staging pages: bfloat16 tiles
constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
// the engine's step words (this call's, CB_STEP_WORDS after the landing CB: one address on every engine and port
// core; a step's landed word at 16 B x step) and the zero gate's go a port kernel waits for before it reads or writes
// any of them (engine_common.hpp); BLOCK_GATE_COUNT_SEM: the engine lead's gate count a port reader counts in on
constexpr uint32_t STEP_WORD_BYTES = transport::kStepWordBytes;
// (the go: the engine's lead increments it once a gate - a row block's (engine_common.hpp); re-armed here)
FORCE_INLINE void wait_zero_gate(uint32_t semaphore_id) {
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_id));
    noc_semaphore_wait_min(go, 1);
    noc_semaphore_inc(get_noc_addr(get_semaphore(semaphore_id)), 0u - 1u);
    noc_async_atomic_barrier();
}

// Part 0 covers both panels. Parts 1 and 2 each relay half a row. Both port
// kernels walk identical byte ranges. At seven tiles per share, two 7,168-byte
// packets reconstruct the original tiles contiguously on the receiving worker.
// Each folded relay takes two owners from each panel. Never split a
// notification group between links. Each boundary starts an active pair.
static_assert(
    !finish_workers ||
    (pipeline_blocks && transport_mask == transport::kFolded && num_pairs == transport::kPairs &&
     engine_columns == transport::kColumns && row_tiles_per_chunk == 2 * num_pairs && landed_group_columns == 2));

// Both layouts use one 24-packet staging buffer. The eight-owner layout
// publishes groups of three packets to start sending before a panel is complete.
constexpr uint32_t packets_per_group = transport_mask ? 3 : 8;
constexpr uint32_t group_pages = packets_per_group * staging_pages;
static_assert(transport::kStagingPackets % packets_per_group == 0);

// Row zero of a folded layout uses the alternate coordinates packed in each column.
struct Owner {
    uint32_t x, y;
};

FORCE_INLINE Owner owner_at(uint32_t column_xs, uint32_t column, uint32_t y) {
    const uint32_t xy = moe_block_args::arg(column_xs + column);
    if (finish_workers && y == 0) {
        return {(xy >> 8) & 255, xy >> 24};
    }
    return {xy & 255, y};
}

// In the four-chip ring each active port sends its local chunk and then
// relays half a row at a time. The forward port supplies the first
// neighbor in compute order, so start its next row before finishing this one.
template <typename Port>
FORCE_INLINE void regular_walk(uint32_t units, uint32_t part, uint32_t position, uint32_t share_k_ranges, Port& port) {
    constexpr uint32_t packet_bytes = transport::split_share(transport_mask, max_share_tiles)
                                          ? (transport::kShareTiles * tile_bytes / 2)
                                          : tiles_per_packet * tile_bytes;
    const bool both = finish_workers && part == 0;
    const bool local = transport_mask && part == 0 && share_k_ranges == units + 2;
    const bool forward = local && (moe_block_args::arg(units + 1) & 255) == 1;
    const bool backward = local && (moe_block_args::arg(units + 1) & 255) == 2;
    const uint32_t count = both ? 2 * row_tiles_per_chunk : row_tiles_per_chunk;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t tile = i;
        uint32_t panel = part;
        if (both) {
            // Swap B[i] with A[i+1]. Keep A[0] first and the last B last.
            uint32_t visit = i;
            if (forward && i > 0 && i + 1 < count) {
                visit = (i & 1) ? i + 1 : i - 1;
            }
            tile = visit / 2;
            panel = (visit & 1) + 1;
        }
        // Pair four normally waits for the end of both local transfers.
        // Put it second on the backward port. Relay order stays unchanged.
        if (row_tiles_per_chunk == num_pairs && num_pairs == transport::kPairs && backward) {
            tile = i == 0 ? 0 : (i == 1 ? num_pairs - 1 : i - 1);
        }
        const uint32_t row_tile = position * row_tiles_per_chunk + tile;
        const uint32_t first = panel == 2 ? engine_columns / 2 : 0;
        const uint32_t end = panel == 1 ? engine_columns / 2 : engine_columns;
        for (uint32_t column = first; column < end; ++column) {
            const uint32_t begin_k = moe_block_args::arg(share_k_ranges + 2 * column);
            const uint32_t end_k = moe_block_args::arg(share_k_ranges + 2 * column + 1);
            const uint32_t share_bytes = (end_k - begin_k) * tile_bytes;
            // Empty columns produce no packets. On the split-packet schedule each
            // four-owner panel contains a whole number of notification groups.
            const bool notify = transport_mask
                                    ? (end_k / max_share_tiles) % landed_group_columns == 0
                                    : ((column - first + 1) % landed_group_columns == 0 || column + 1 == end);
            for (uint32_t offset = 0; offset < share_bytes; offset += packet_bytes) {
                const uint32_t remaining = share_bytes - offset;
                port.packet(
                    row_tile % num_pairs,
                    row_tile / num_pairs,
                    column,
                    offset,
                    remaining < packet_bytes ? remaining : packet_bytes,
                    notify && remaining <= packet_bytes);
            }
        }
    }
}

template <typename Port>
FORCE_INLINE void relay_walk(
    uint32_t block,
    uint32_t pair_ys,
    uint32_t units,
    uint32_t part,
    uint32_t position,
    uint32_t share_k_ranges,
    Port& port) {
    if (!finish_workers || part == 0) {
        regular_walk(units, part, position, share_k_ranges, port);
        return;
    }
    // This mask always has eight seven-tile owners. Emit two half-share packets
    // per owner without fetching K ranges. Only the last packet of a pair signals.
    // The forward relay takes columns 0,1 and 5,6. The reverse takes 3,4 and 9,10.
    constexpr uint32_t packet_bytes = transport::kShareTiles * tile_bytes / 2;
    // The folded row starts later than its partner. In the second block, the lower
    // link takes the first owner pair of the upper link in each direction.
    // Keep all four packets and their final notification on the same link.
    const bool upper = moe_block_args::arg(pair_ys) == 0;
    const bool extra = block == 1 && !upper;
    const uint32_t first_group = block == 1 && upper ? 1 : 0;
    for (uint32_t j = first_group; j < 2 * row_tiles_per_chunk + extra; ++j) {
        uint32_t i = extra && j > 0 ? j - 1 : j;
        // In the final block, relay the first panel for each of the last three
        // rows before their second panels. Keep each owner pair and its single
        // notification together. Reader and sender share this traversal.
        constexpr uint32_t begin = 2 * (row_tiles_per_chunk - 3);
        if (block == 1 && i >= begin) {
            const uint32_t q = i - begin;
            i = begin + (q < 3 ? 2 * q : 2 * (q - 3) + 1);
        }
        const uint32_t row_tile = position * row_tiles_per_chunk + i / 2;
        // Both links have the folded row's coordinates in their column table.
        const uint32_t pair = extra && j == 0 ? num_pairs : row_tile % num_pairs;
        const uint32_t first = transport::relay_start(part, i & 1);
        for (uint32_t c = 0; c < 2; ++c) {
            port.packet(pair, row_tile / num_pairs, first + c, 0, packet_bytes, false);
            port.packet(pair, row_tile / num_pairs, first + c, packet_bytes, packet_bytes, c == 1);
        }
    }
}
