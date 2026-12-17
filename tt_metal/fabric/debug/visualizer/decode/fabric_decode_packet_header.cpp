// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_header.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <vector>

#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"

namespace tt::tt_fabric::decode {

namespace {

// `width` bits of `value` from bit `offset`. Zero past bit 63, so a layout of any size never shifts out of range.
uint64_t read_bits(uint64_t value, uint32_t offset, uint32_t width) {
    if (offset >= 64) {
        return 0;
    }
    const uint64_t shifted = value >> offset;
    return width >= 64 ? shifted : shifted & ((uint64_t{1} << width) - 1);
}

// A command's flush flag, read from its byte rather than as a bool, since a header may hold any byte there. The router
// flushes for any nonzero byte.
bool read_flush(const bool& flush) { return std::bit_cast<uint8_t>(flush) != 0; }

// The router writes the chunks in order: each but the last a write of its chunk_size, then the last by its encoding
// (the 2 bits at chunk_count - 1): a write of the rest of the payload (size_bytes null), or a semaphore increment by
// its chunk_size. The encodings of the other chunks aren't read. A count past NOC_SCATTER_WRITE_MAX_CHUNKS is cut
// there.
ScatterWriteCommand decode_scatter_write(
    const NocUnicastScatterCommandHeader& scatter, const manifest::NocAddressLayout& layout) {
    constexpr uint32_t k_num_chunk_sizes = NOC_SCATTER_WRITE_MAX_CHUNKS - 1;
    const uint32_t chunk_count = std::min<uint32_t>(scatter.chunk_count, NOC_SCATTER_WRITE_MAX_CHUNKS);
    ScatterWriteCommand out;
    out.chunks.reserve(chunk_count);
    for (uint32_t chunk = 0; chunk + 1 < chunk_count; ++chunk) {
        out.chunks.push_back(ScatterWriteChunk{
            .noc = decode_noc_address(scatter.noc_address[chunk], layout), .size_bytes = scatter.chunk_size[chunk]});
    }
    if (chunk_count > 0) {
        const uint32_t last = chunk_count - 1;
        const auto encoding = static_cast<NocScatterWriteChunkEncoding>(
            (scatter.chunk_encoding >> (last * NOC_SCATTER_CHUNK_ENCODING_BITS)) & NOC_SCATTER_CHUNK_ENCODING_MASK);
        const NocAddress last_noc = decode_noc_address(scatter.noc_address[last], layout);
        switch (encoding) {
            case CHUNK_ENCODING_NOP: out.chunks.push_back(ScatterNopChunk{.noc = last_noc}); break;
            case CHUNK_ENCODING_UNICAST_WRITE:
                out.chunks.push_back(ScatterWriteChunk{.noc = last_noc, .size_bytes = std::nullopt});
                break;
            case CHUNK_ENCODING_SEMINC_NO_FLUSH:
            case CHUNK_ENCODING_SEMINC_FLUSH:
                // The increment is the last chunk's chunk_size, which a fourth chunk has none of.
                out.chunks.push_back(ScatterSemIncChunk{
                    .noc = last_noc,
                    .increment =
                        last < k_num_chunk_sizes ? std::optional<uint16_t>(scatter.chunk_size[last]) : std::nullopt});
                break;
        }
        out.last_chunk = encoding;
    }
    return out;
}

// The targets of the chips the packet still writes, in hop order: from chip_idx to num_chips, counts[chip] addresses
// each, starting at write_idx, as each writing router advances the two. Indices past the arrays are cut there.
SparseMulticastWriteCommand decode_sparse_multicast_write(
    const NocSparseMulticastWriteCommandHeader& sparse, const manifest::NocAddressLayout& layout) {
    const uint32_t num_chips = std::min<uint32_t>(sparse.num_chips, NOC_SPARSE_MCAST_WRITE_MAX_DESTS);
    uint32_t address_index = sparse.write_idx;
    SparseMulticastWriteCommand out;
    for (uint32_t chip = sparse.chip_idx; chip < num_chips; ++chip) {
        std::vector<NocAddress> chip_writes;
        for (uint32_t write = 0; write < sparse.counts[chip] && address_index < NOC_SPARSE_MCAST_WRITE_MAX_DESTS;
             ++write, ++address_index) {
            chip_writes.push_back(decode_noc_address(sparse.noc_address[address_index], layout));
        }
        out.writes.push_back(std::move(chip_writes));
    }
    return out;
}

NocMulticastRect decode_multicast_rect(
    uint32_t address, uint8_t x_start, uint8_t y_start, uint8_t size_x, uint8_t size_y) {
    return NocMulticastRect{
        .address = address, .start = {.x = x_start, .y = y_start}, .size = {.x = size_x, .y = size_y}};
}

}  // namespace

NocAddress decode_noc_address(uint64_t noc_address, const manifest::NocAddressLayout& layout) {
    return NocAddress{
        .x = read_bits(noc_address, layout.local_bits, layout.node_id_bits),
        .y = read_bits(noc_address, layout.local_bits + layout.node_id_bits, layout.node_id_bits),
        .address = read_bits(noc_address, 0, layout.local_bits),
    };
}

std::optional<NocCommand> decode_noc_command(
    const NocCommandFields& command_fields, NocSendType noc_send_type, const ValueContext& context) {
    const manifest::NocAddressLayout& layout = context.rank.facts.arch.noc_address;
    switch (noc_send_type) {
        case NOC_UNICAST_WRITE:
            return UnicastCommand{.noc = decode_noc_address(command_fields.unicast_write.noc_address, layout)};
        // Reserved: no fabric mode builds unicast reads, so the header carries no command fields for it.
        case NOC_UNICAST_READ: return std::nullopt;
        case NOC_UNICAST_INLINE_WRITE: {
            const NocUnicastInlineWriteCommandHeader& inline_write = command_fields.unicast_inline_write;
            return UnicastInlineWriteCommand{
                .noc = decode_noc_address(inline_write.noc_address, layout), .value = inline_write.value};
        }
        case NOC_UNICAST_ATOMIC_INC: {
            const NocUnicastAtomicIncCommandHeader& atomic_inc = command_fields.unicast_seminc;
            return UnicastAtomicIncCommand{
                .noc = decode_noc_address(atomic_inc.noc_address, layout),
                .increment = atomic_inc.val,
                .flush = read_flush(atomic_inc.flush)};
        }
        case NOC_FUSED_UNICAST_ATOMIC_INC: {
            const NocUnicastAtomicIncFusedCommandHeader& fused = command_fields.unicast_seminc_fused;
            return FusedUnicastAtomicIncCommand{
                .noc = decode_noc_address(fused.noc_address, layout),
                .semaphore_noc = decode_noc_address(fused.semaphore_noc_address, layout),
                .increment = fused.val,
                .flush = read_flush(fused.flush)};
        }
        case NOC_UNICAST_SCATTER_WRITE: return decode_scatter_write(command_fields.unicast_scatter_write, layout);
        case NOC_SPARSE_MCAST_WRITE: return decode_sparse_multicast_write(command_fields.sparse_mcast_write, layout);
        case NOC_MULTICAST_WRITE: {
            const NocMulticastCommandHeader& multicast = command_fields.mcast_write;
            return MulticastWriteCommand{
                .rect = decode_multicast_rect(
                    multicast.address,
                    multicast.noc_x_start,
                    multicast.noc_y_start,
                    multicast.mcast_rect_size_x,
                    multicast.mcast_rect_size_y)};
        }
        case NOC_MULTICAST_ATOMIC_INC: {
            const NocMulticastAtomicIncCommandHeader& multicast = command_fields.mcast_seminc;
            return MulticastAtomicIncCommand{
                .rect = decode_multicast_rect(
                    multicast.address,
                    multicast.noc_x_start,
                    multicast.noc_y_start,
                    multicast.size_x,
                    multicast.size_y),
                .increment = multicast.val};
        }
    }
    return std::nullopt;
}

std::vector<RoutingFieldsConstants::LowLatency::HopAction> read_1d_hop_actions(
    uint32_t routing_word, std::span<const uint32_t> extension_words) {
    using LowLatency = RoutingFieldsConstants::LowLatency;
    std::vector<LowLatency::HopAction> actions;
    uint32_t word = routing_word;
    size_t next_extension_word = 0;

    while (true) {
        // Process the next action.
        const auto action = static_cast<LowLatency::HopAction>(word & LowLatency::FIELD_MASK);
        actions.push_back(action);

        // End of the route.
        if ((action & LowLatency::FORWARD_ONLY) == 0) {
            break;
        }

        // Move to the next action, refilling the current word from the extension words if the current word has been
        // used completely.
        word >>= LowLatency::FIELD_WIDTH;
        if (word == 0 && next_extension_word < extension_words.size()) {
            word = extension_words[next_extension_word++];
        }
    }
    return actions;
}

Route1d decode_1d_route(std::span<const RoutingFieldsConstants::LowLatency::HopAction> actions) {
    return Route1d{.actions = std::vector(actions.begin(), actions.end())};
}

std::vector<Routing2DCodec::ActionBit> split_2d_action_bits(uint8_t action) {
    std::vector<Routing2DCodec::ActionBit> bits;
    for (uint32_t bit = 0; bit < 8; ++bit) {
        if ((action & (1u << bit)) != 0) {
            bits.push_back(static_cast<Routing2DCodec::ActionBit>(1u << bit));
        }
    }
    return bits;
}

Route2DMaps split_2d_route_maps(std::span<const uint8_t> route_buffer, const manifest::Mesh& mesh) {
    // The Y map is the first mesh_y_size bytes and the X map the next mesh_x_size, cut at the end of the buffer.
    const std::vector<uint32_t>& shape = mesh.shape;
    const size_t y_size = shape.size() == 2 ? std::min<size_t>(shape[0], route_buffer.size()) : 0;
    const size_t x_size = shape.size() == 2 ? std::min<size_t>(shape[1], route_buffer.size() - y_size) : 0;
    return Route2DMaps{.y = route_buffer.subspan(0, y_size), .x = route_buffer.subspan(y_size, x_size)};
}

Route2d decode_2d_route(const Route2DMaps& maps, FabricNodeId dst_start, const std::array<uint16_t, 4>& mcast_params) {
    const auto decode_map = [](std::span<const uint8_t> map) {
        std::vector<std::vector<Routing2DCodec::ActionBit>> out;
        out.reserve(map.size());
        for (const uint8_t action : map) {
            out.push_back(split_2d_action_bits(action));
        }
        return out;
    };

    Route2d out{
        .y = decode_map(maps.y),
        .x = decode_map(maps.x),
        .dst = dst_start,
    };
    if (std::ranges::any_of(mcast_params, [](uint16_t hops) { return hops != 0; })) {
        out.mcast = McastHops{
            .east = mcast_params[eth_chan_directions::EAST],
            .west = mcast_params[eth_chan_directions::WEST],
            .north = mcast_params[eth_chan_directions::NORTH],
            .south = mcast_params[eth_chan_directions::SOUTH],
        };
    }
    return out;
}

}  // namespace tt::tt_fabric::decode
