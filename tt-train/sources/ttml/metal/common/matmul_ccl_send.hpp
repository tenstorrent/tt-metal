// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Fabric sender code of the matmuls fused with a CCL (all_gather_minimal_matmul_outer_dim_async and
// minimal_matmul_row_reduce_scatter_async), for their send_on_grid.cpp kernels. A sender reads tiles into L1 slots,
// one router packet per slot, and every packet goes to the next device as a scatter write of its tiles.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"

using PacketHeaderPtr = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

// A unit's landed increment rides behind at most this many tiles as a flushed semaphore chunk: the neighbour's router
// bumps the counter only after the unit's writes have landed. A packet holds no more tiles than this, so the increment
// always fits behind a unit's last packet.
constexpr uint32_t kFusedIncMaxTiles = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;

// One router packet per L1 slot, with the slot's own header right in front of its payload: a packet leaves as a
// single NOC write, and a header is only rewritten once the packet that used it has left.
template <uint32_t tile_size, uint32_t tiles_per_packet, uint32_t header_bytes>
struct SendSlots {
    static constexpr uint32_t kSlotBytes = header_bytes + (tiles_per_packet * tile_size);
    static_assert(sizeof(PACKET_HEADER_TYPE) <= header_bytes);
    // A full packet is exactly the tiles an increment rides behind, so a unit's last packet always takes it.
    static_assert(tiles_per_packet == NOC_SCATTER_WRITE_MIN_CHUNKS && tiles_per_packet == kFusedIncMaxTiles);
    // The factory lays the slots out in alignment units of its own: they have to be the DRAM read's.
    static_assert(header_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0 && kSlotBytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0);

    uint32_t base;

    uint32_t payload(uint32_t slot) const {
        return base + (slot * kSlotBytes) + header_bytes;
    }
    PacketHeaderPtr header(uint32_t slot) const {
        return reinterpret_cast<PacketHeaderPtr>(payload(slot) - sizeof(PACKET_HEADER_TYPE));
    }
    uint32_t packet_bytes(uint32_t slot) const {
        return sizeof(PACKET_HEADER_TYPE) + header(slot)->payload_size_bytes;
    }
};

// Points a slot's scatter header at `count` tiles whose addresses are already in it. A nonzero `landed` is a semaphore
// address bumped by `value` in a flushed chunk behind the writes - one tile + it is a 2-chunk packet, which the router
// accepts.
template <uint32_t tile_size>
inline void set_scatter(PacketHeaderPtr header, uint32_t count, uint64_t landed, uint32_t value = 1) {
    using tt::tt_fabric::NocScatterWriteChunkEncoding;
    // The increment is chunk `count` - the router fuses it behind at most kFusedIncMaxTiles writes.
    ASSERT(landed == 0 || count <= kFusedIncMaxTiles);
    auto& scatter = header->command_fields.unicast_scatter_write;
    for (uint32_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
        scatter.chunk_size[i] = tile_size;
    }
    uint32_t encoding =
        tt::tt_fabric::expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
    if (landed != 0) {
        // The increment value travels in the chunk size.
        scatter.noc_address[count] = landed;
        scatter.chunk_size[count] = static_cast<uint16_t>(value);
        const uint32_t shift = tt::tt_fabric::NOC_SCATTER_CHUNK_ENCODING_BITS * count;
        encoding = (encoding & ~(static_cast<uint32_t>(tt::tt_fabric::NOC_SCATTER_CHUNK_ENCODING_MASK) << shift)) |
                   (NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH << shift);
    }
    scatter.chunk_encoding = static_cast<uint8_t>(encoding);
    scatter.chunk_count = static_cast<uint8_t>(count + (landed != 0 ? 1 : 0));
    header->payload_size_bytes = static_cast<uint16_t>(count * tile_size);
}

// Where the pages of an interleaved DRAM tensor are: they go round the banks, so page p lies p / kBanks pages into its
// bank and the bank starts where page p % kBanks does. page_bytes is the tensor's aligned page size.
template <uint32_t page_bytes>
struct BankedPages {
    static constexpr uint32_t kBanks = NUM_DRAM_BANKS;
    uint64_t bank_start[kBanks] = {};

    template <typename AddressOf>
    void fill(const AddressOf& address_of) {
        for (uint32_t b = 0; b < kBanks; b++) {
            bank_start[b] = address_of(b);
        }
    }
    uint64_t operator()(uint32_t page) const {
        return bank_start[page % kBanks] + ((page / kBanks) * page_bytes);
    }
};
