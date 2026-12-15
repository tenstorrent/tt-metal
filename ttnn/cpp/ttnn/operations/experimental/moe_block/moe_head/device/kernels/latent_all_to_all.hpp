// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// K3's latent all-to-all on a fabric port core: its args (LatentAllToAllArgs), the stager's half
// (latent_all_to_all_gather: the matmul cores' latent rows into the staging buffer) and the sender's half
// (latent_all_to_all_send: the staging buffer into the destination chips' LATZ over the fabric, multi-hop).
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
// (no public device-side fabric API: the packet header's command types)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/x_gather.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/owner_down.hpp"
namespace owner = moe_head_owner;
constexpr bool owner_down = get_named_compile_time_arg_val(owner::enabled) != 0;

// A unit: one destination chip of my direction
struct LatentAllToAllUnit {
    uint32_t word;     // my slot in its LATZ | its fabric chip id << 16
    uint32_t mesh_id;  // its mesh id
    uint32_t zone_slot() const { return moe_head_port_words::kLatentUnitZoneSlot.get(word); }
    uint16_t chip_id() const { return static_cast<uint16_t>(moe_head_port_words::kLatentUnitChipId.get(word)); }
};
// The sender and the stager walk the same nonempty transfers. A producer's
// rows for different destinations stay together even when a shard splits them.
struct LatentTransfer {
    uint32_t word;
    uint32_t noc_x() const { return moe_head_port_words::kNocX.get(word); }
    uint32_t noc_y() const { return moe_head_port_words::kNocY.get(word); }
    uint32_t index() const { return moe_head_port_words::kLatentCoreIndex.get(word); }
    uint32_t destination() const { return moe_head_port_words::kLatentDestination.get(word); }
    uint32_t first_row() const { return moe_head_port_words::kLatentFirstRow.get(word); }
    uint32_t num_rows() const { return moe_head_port_words::kLatentNumRows.get(word); }
    uint32_t handoffs() const { return moe_head_port_words::kLatentHandoffs.get(word); }
};

// ChipProgram::latent_block writes the destination routes, transfer list,
// eight fixed arguments and the ports to notify at startup.
struct LatentAllToAllArgs {
    uint32_t rank = 0;  // output-owner TP position, after the startup targets
    uint32_t num_units;
    volatile tt_l1_ptr uint32_t* units;  // in place: num_units x (word, mesh id)
    uint32_t num_transfers;
    volatile tt_l1_ptr uint32_t* transfers;
    uint32_t latent_address;               // "lat": a core's latent block [row_tiles_per_core][max_column_tiles]
    uint32_t handoff_words_address;        // my hand-off words: x_gather_handoff_bytes apart, by matmul core index
    uint32_t latent_zone_address;          // "latz": the destination's LATZ (a slot a source chip)
    uint32_t arrival_counter_address;      // a destination core's latent arrival counter
    uint32_t max_column_tiles;             // a latent row's tiles (LWMAX)
    uint32_t fence_address;                // my end-to-end fence word: the destinations' "started"
    uint32_t fence_count;                  // the "started"s my sends need (one a destination chip)
    FabricStartedTargets started_targets;  // the chips I tell "started" (their latent ports toward me)

    LatentAllToAllUnit unit(uint32_t i) const { return {units[2 * i], units[2 * i + 1]}; }
    LatentTransfer transfer(uint32_t i) const { return {transfers[i]}; }
};
// (kernel_main) the block at arg `arg_index`, which it leaves past the block
FORCE_INLINE LatentAllToAllArgs read_latent_all_to_all_args(uint32_t& arg_index) {
    LatentAllToAllArgs args;
    args.num_units = moe_block_args::arg(arg_index);
    args.units = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + 2 * args.num_units;
    args.num_transfers = moe_block_args::arg(arg_index);
    args.transfers = moe_block_args::arg_pointer(arg_index + 1);
    arg_index += 1 + args.num_transfers;
    args.latent_address = moe_block_args::arg(arg_index++);
    args.handoff_words_address = moe_block_args::arg(arg_index++);
    args.latent_zone_address = moe_block_args::arg(arg_index++);
    args.arrival_counter_address = moe_block_args::arg(arg_index++);
    args.max_column_tiles = moe_block_args::arg(arg_index++);
    args.fence_address = moe_block_args::arg(arg_index++);
    args.fence_count = moe_block_args::arg(arg_index++);
    args.started_targets.count = moe_block_args::arg(arg_index++);
    args.started_targets.words = moe_block_args::arg_pointer(arg_index);
    arg_index += 2 * args.started_targets.count;
    if constexpr (owner_down) {
        args.rank = moe_block_args::arg(arg_index++);
    }
    return args;
}

// Two rows of eight K tiles travel as 3+3+2 tiles per half. Insert
// latent transfers after the first three passes produce 19 complete
// pairs. The last full packet before that boundary ends at tile 38.
namespace hidden_packet {
constexpr uint32_t per_group = 6, packets = owner::groups * per_group;
constexpr uint32_t offset(uint32_t i) { return (i % per_group) / 3 * owner::k_step + 3 * (i % 3); }
constexpr uint32_t tiles(uint32_t i) { return i % 3 == 2 ? 2 : 3; }
constexpr uint32_t producers(uint32_t pass) {
    return pass < 2 ? owner::wide_columns : pass == 5 ? owner::columns - owner::wide_columns : owner::columns;
}
// A packet can straddle two passes. Its consumer must have seen the
// completion count for the later pass before reading either fragment.
constexpr uint32_t first_packet(uint32_t pass) {
    uint32_t first_tile = 0;
    for (uint32_t p = 0; p < pass; ++p) {
        first_tile += producers(p) * owner::tile_rows;
    }
    return first_tile / owner::group_tiles * per_group + (first_tile % owner::group_tiles) / owner::k_step * 3 +
           (first_tile % owner::k_step) / 3;
}
constexpr uint32_t split = first_packet(owner::groups / 2);
static_assert(first_packet(owner::groups) == packets);
constexpr uint32_t wait_pass(uint32_t i) {
    for (uint32_t pass = 0; pass < owner::groups; ++pass) {
        if (first_packet(pass) == i) {
            return pass;
        }
    }
    return owner::groups;
}
// In the measured schedule the busier port sends 18 of its 33 latent
// transfers before resuming H. The other ports send nine.
constexpr uint32_t resume(uint32_t transfers) { return transfers == 3 * owner::columns ? 18 : 9; }
}  // namespace hidden_packet

// Each producer packs the whole chunk before notifying its ports. Its first
// transfer waits for all notifications to this port. The last live chunk can
// reset the mailbox immediately because there are no more increments to come.
FORCE_INLINE void latent_all_to_all_gather(
    const XGatherDestinationTables& table,
    uint32_t link,
    const LatentAllToAllArgs& args,
    uint32_t& packets_pushed,
    uint32_t chunk) {
    const uint32_t latent_address = args.latent_address + chunk * latent_chunk_bytes;
    PacketStager stager{packets_pushed};
    constexpr uint32_t xt = XGatherDestinationTables::columns_at + 2 * engine_columns, yt = xt + engine_columns;
    const uint32_t source = args.latent_address - get_named_compile_time_arg_val(owner::local_delta);
    auto stage_hidden = [&](uint32_t start, uint32_t end) {
        stager.flush();

        // Wait once per pass, at the first packet that contains any of
        // its pairs. Multiple ports consume disjoint sets of five rows.
        for (uint32_t idx = start; idx < end; ++idx) {
            const uint32_t pass = hidden_packet::wait_pass(idx);
            if (pass < owner::groups) {
                auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(owner::pass_ready + pass));
                noc_semaphore_wait_min(ready, hidden_packet::producers(pass) * owner::lanes);
            }
            const uint32_t n = hidden_packet::tiles(idx);
            const uint32_t first = (idx / hidden_packet::per_group) * owner::group_tiles + hidden_packet::offset(idx);
            auto address = [&](uint32_t t, uint32_t y) {
                const uint32_t k = owner::pairs.by_k[t / owner::tile_rows], x = owner::producer(k),
                               off = owner::local_index(k);
                return get_noc_addr(
                    table.words[xt + x], y, source + (2 * off + (t & 1)) * moe_block_tiles::kBf16TileBytes);
            };
            const uint32_t left = 2 - (first & 1);
            for (uint32_t lane = 0; lane < owner::lanes; ++lane) {
                const uint32_t ny = table.words[yt + link * owner::lanes + lane];
                if (!stager.pending) {
                    stager.capacity =
                        std::min((packets_per_group + 1u) / 2, packets_per_group - stager.pushed % packets_per_group);
                    cb_reserve_back(staging_cb, stager.capacity * tiles_per_packet);
                    stager.address = get_write_ptr(staging_cb);
                }
                const uint32_t wp =
                    stager.address + stager.pending * tiles_per_packet * moe_block_tiles::kBf16TileBytes;
                noc_async_read(address(first, ny), wp, left * moe_block_tiles::kBf16TileBytes);
                if (left < n) {
                    noc_async_read(
                        address(first + left, ny),
                        wp + left * moe_block_tiles::kBf16TileBytes,
                        (n - left) * moe_block_tiles::kBf16TileBytes);
                }
                if (++stager.pending == stager.capacity) {
                    stager.flush();
                }
            }
        }
        stager.flush();
    };
    if constexpr (owner_down) {
        stage_hidden(0, hidden_packet::split);
    }
    for (uint32_t i = 0; i < args.num_transfers; ++i) {
        if constexpr (owner_down) {
            if (i == hidden_packet::resume(args.num_transfers)) {
                stage_hidden(hidden_packet::split, hidden_packet::packets);
            }
        }

        const auto transfer = args.transfer(i);
        if (transfer.handoffs()) {
            auto* handoff = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                args.handoff_words_address + x_gather_handoff_bytes * transfer.index());
            stager.wait_for_handoff(handoff, (chunk + 1) * transfer.handoffs());
            if (chunk + 1 == x_gather_num_live_chunks) {
                *handoff = 0;
            }
        }
        const uint32_t offset = transfer.first_row() * args.max_column_tiles * moe_block_tiles::kBf16TileBytes;
        stager.stage(
            get_noc_addr(transfer.noc_x(), transfer.noc_y(), latent_address + offset),
            transfer.num_rows() * args.max_column_tiles);
    }
    stager.flush();
}

template <typename Connection, typename Header, typename Poll>
FORCE_INLINE void latent_all_to_all_send(
    const XGatherDestinationTables& table,
    uint32_t link,
    uint32_t neighbor,
    const LatentAllToAllArgs& args,
    Connection& connection,
    Header* packet_headers,
    Poll&& poll_interleaved_sends,
    uint32_t& packets_popped,
    uint32_t chunk) {
    if (args.num_units == 0) {
        return;
    }
    const uint32_t latent_zone_address = args.latent_zone_address + chunk * latent_chunk_bytes;
    const uint32_t tiles_per_row = args.max_column_tiles;
    while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.fence_address) < args.fence_count) {
        invalidate_l1_cache();
        poll_interleaved_sends();
    }
    uint32_t batch_packets = 0, batch_capacity = packets_per_group - packets_popped % packets_per_group;
    auto pop_batch = [&]() {
        noc_async_writes_flushed();
        cb_pop_front(staging_cb, batch_packets * tiles_per_packet);
        packets_popped += batch_packets;
        batch_packets = 0;
        batch_capacity = packets_per_group - packets_popped % packets_per_group;
    };
    constexpr uint32_t xt = XGatherDestinationTables::columns_at + 2 * engine_columns, yt = xt + engine_columns;
    const uint32_t self = args.rank;
    const uint32_t peer = neighbor % owner::ranks;
    const bool east = peer == ((self + 1) % owner::ranks);
    const uint32_t sink = args.latent_address - get_named_compile_time_arg_val(owner::remote_delta);
    auto send_hidden = [&](uint32_t start, uint32_t end) {
        if (batch_packets) {
            pop_batch();
        }

        uint32_t hs[2] = {0, 1};
        for (uint32_t idx = start; idx < end; ++idx) {
            const uint32_t bytes = hidden_packet::tiles(idx) * moe_block_tiles::kBf16TileBytes;
            const uint32_t group = idx / hidden_packet::per_group;
            for (uint32_t lane = 0; lane < owner::lanes; ++lane) {
                const uint32_t source_address = wait_for_staged_packet(batch_packets, poll_interleaved_sends);
                const uint32_t multicast = ((lane + group) & 1) == east;
                const uint32_t ry = table.words[yt + link * owner::lanes + lane];
                const uint32_t target = table.words[xt + owner::receiver(self, group)];
                const uint64_t dst = get_noc_addr(
                    target,
                    ry,
                    sink + owner::slot(group) + moe_block_tiles::kBf16TileBytes * hidden_packet::offset(idx));
                const uint64_t ack = get_noc_addr(target, ry, get_semaphore(owner::group_ready + group));
                uint32_t id = hs[multicast];
                if (id >= packets_per_group) {
                    noc_async_writes_flushed();
                    id = multicast;
                }
                hs[multicast] = id + 2;
                auto header = packet_headers[id];
                if ((idx + 1) % hidden_packet::per_group == 0) {
                    header->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, ack, 1, true}, bytes);
                } else {
                    header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, bytes);
                }
                connection.wait_for_empty_write_slot();
                connection.send_current_slot_non_blocking(source_address, bytes, reinterpret_cast<uint32_t>(header));
                if (++batch_packets == batch_capacity) {
                    pop_batch();
                }
            }
        }
        if (batch_packets) {
            pop_batch();
        }
    };
    if constexpr (owner_down) {
        send_hidden(0, hidden_packet::split);
    }
    for (uint32_t i = 0; i < args.num_transfers; ++i) {
        if constexpr (owner_down) {
            if (i == hidden_packet::resume(args.num_transfers)) {
                send_hidden(hidden_packet::split, hidden_packet::packets);
            }
        }

        const auto transfer = args.transfer(i);
        const uint32_t unit = transfer.destination();
        const uint32_t zone_slot = args.unit(unit).zone_slot();
        Header header = packet_headers[packets_per_group + 1 + unit];
        const uint32_t first_row = transfer.first_row(), tiles = transfer.num_rows() * tiles_per_row;
        const uint32_t noc_x = transfer.noc_x();
        const uint32_t noc_y = owner_down
                                   ? table.words[yt + owner::prep_row(transfer.index() / engine_columns, zone_slot)]
                                   : transfer.noc_y();
        const uint32_t destination_address = latent_zone_address + (zone_slot * row_tiles_per_core + first_row) *
                                                                       tiles_per_row * moe_block_tiles::kBf16TileBytes;
        for (uint32_t first_tile = 0; first_tile < tiles; first_tile += tiles_per_packet) {
            const uint32_t source_address = wait_for_staged_packet(batch_packets, poll_interleaved_sends);
            const uint32_t packet_tiles = tiles - first_tile < tiles_per_packet ? tiles - first_tile : tiles_per_packet;
            const uint64_t destination_noc_address =
                get_noc_addr(noc_x, noc_y, destination_address + first_tile * moe_block_tiles::kBf16TileBytes);
            noc_async_writes_flushed();  // (this unit's one header: its previous packet has left)
            if (first_tile + tiles_per_packet >= tiles) {
                header->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        destination_noc_address, get_noc_addr(noc_x, noc_y, args.arrival_counter_address), 1, true},
                    packet_tiles * moe_block_tiles::kBf16TileBytes);
            } else {
                header->to_noc_unicast_write(
                    tt::tt_fabric::NocUnicastCommandHeader{destination_noc_address},
                    packet_tiles * moe_block_tiles::kBf16TileBytes);
            }
            connection.wait_for_empty_write_slot();
            connection.send_current_slot_non_blocking(
                source_address, packet_tiles * moe_block_tiles::kBf16TileBytes, reinterpret_cast<uint32_t>(header));
            if (++batch_packets == batch_capacity) {
                pop_batch();
            }
        }
    }
    if (batch_packets > 0) {
        pop_batch();
    }
}
