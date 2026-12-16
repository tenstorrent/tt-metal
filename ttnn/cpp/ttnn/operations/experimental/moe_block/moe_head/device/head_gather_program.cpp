// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The x gather's port kernels (x, the reduce-scatter's and the latent's blocks, the watcher) and the routing
// exchange's Y senders: ChipProgram::gather, ChipProgram::y_kernels and their arg blocks.
#include "head_chip_program.hpp"

#include <algorithm>
#include <numeric>

namespace ttnn::operations::experimental::moe_block::moe_head {

namespace port_words = moe_head_port_words;  // (the port / router words' fields, shared with the kernels)

// ---- the x gather (port cores) ----

Args ChipProgram::reduce_scatter_block(XDirection direction, uint32_t link) const {
    const ReduceScatterDirection scatter_direction = reduce_scatter_direction(direction);
    const auto downstream = reduce_scatter.down(position, scatter_direction);
    const auto units = downstream ? reduce_scatter.port_units(position, scatter_direction)
                                  : std::vector<ReduceScatterPlan::PortUnit>{};
    auto cores = units.empty() ? std::vector<std::pair<uint32_t, uint32_t>>{} : reduce_scatter.port_cores(link);
    // Both port RISCs walk this list for every pass. Include each producer once, using
    // the same predicate that determines which FINB credits the producer waits for.
    std::erase_if(
        cores, [&](const auto& core) { return !reduce_scatter.reads_final_block(units, core.first, core.second); });
    // Within each half, visit the columns that compute this neighbor first.
    // The stable partition below still puts independent sends ahead of relays.
    if (reduce_scatter.overlap_ring_relay()) {
        const bool backward = scatter_direction == ReduceScatterDirection::Backward;
        std::stable_partition(cores.begin(), cores.end(), [&](const auto& core) {
            return reduce_scatter.backward_neighbor_first(core.first) == backward;
        });
    }
    // On the balanced ring the far half goes first. The other half can start
    // the next reduction without waiting for a relay. Order both port RISCs
    // identically, preserving each producer's packet order and credit chain.
    if (reduce_scatter.kind == ReduceScatterKind::RingBalanced && units.size() > 1) {
        const auto relays = std::stable_partition(cores.begin(), cores.end(), [&](const auto& core) {
            const auto half = reduce_scatter.half(reduce_scatter.core_index(core.first, core.second));
            return !(units.front().mask & (1u << half));
        });
        // A row that straddles two destinations has fewer tiles left to reduce.
        // Send full rows first so their longer final adds overlap the remaining traffic.
        if (reduce_scatter.scatter == -2 && reduce_scatter.block_row_tiles % reduce_scatter.row_tiles_per_core != 0) {
            std::stable_partition(relays, cores.end(), [&](const auto& core) {
                return reduce_scatter.rows_in(core.second, units.back().block).second ==
                       reduce_scatter.row_tiles_per_core;
            });
        }
    }
    namespace words = moe_head_reduce_scatter_words;  // (the unit / core words' fields, shared with the kernels)
    Args out = {u32(units.size())};
    for (const auto& unit : units) {
        out.push_back(
            words::kUnitEntry.pack(unit.entry) | words::kUnitBlock.pack(unit.block) | words::kUnitMask.pack(unit.mask) |
            words::kUnitPieces.pack(static_cast<uint32_t>(unit.pieces)));
        const auto [begin, end] = reduce_scatter.producer_range(unit, cores);
        out.push_back(words::kRangeBegin.pack(begin) | words::kRangeEnd.pack(end));
    }
    out.push_back(u32(cores.size()));
    for (const auto& [core_x, core_y] : cores) {
        const auto engine_core = model.engine_virtual_core(core_x, core_y);
        const uint32_t core_index = reduce_scatter.core_index(core_x, core_y);
        const uint32_t piece_columns =
            reduce_scatter.pass_major
                ? reduce_scatter.piece_columns[reduce_scatter.block_column(core_x, units.front().block)]
                : 0;
        TT_FATAL(
            core_index < words::kMaxPortCores && piece_columns < words::kCorePassColumns.limit(),
            "moe_head: a core word's k {} < {}, pn {} < {}",
            core_index,
            words::kMaxPortCores,
            piece_columns,
            words::kCorePassColumns.limit());
        out.push_back(
            words::kCoreNocX.pack(u32(engine_core.x)) | words::kCoreNocY.pack(u32(engine_core.y)) |
            words::kCoreHalf.pack(reduce_scatter.half(core_index)) | words::kCoreIndex.pack(core_index) |
            words::kCorePassColumns.pack(piece_columns));
        out.push_back(reduce_scatter.counts_word(core_x, core_y));
    }
    const int direction_index = static_cast<int>(direction);
    auto lands = [&](uint32_t at_position, uint32_t core_x, uint32_t core_y, ReduceScatterDirection arrival_direction) {
        return reduce_scatter.arrival_tiles(at_position, core_x, core_y, arrival_direction) != 0;
    };
    const uint32_t router_overlay_flag = sizing.router_overlays_zones ? 1 : 0;
    const ReduceScatterDirection opposite_direction = scatter_direction == ReduceScatterDirection::Forward
                                                          ? ReduceScatterDirection::Backward
                                                          : ReduceScatterDirection::Forward;
    uint32_t zones_needed = 0, zones_expected = 0;
    if (sizing.row_chunks > 1 || router_overlay_flag) {
        for (const auto& [core_x, core_y] : reduce_scatter.port_cores(link)) {
            zones_needed += lands(position, core_x, core_y, opposite_direction) ? 1 : 0;
        }
        if (downstream) {
            bool any = false;
            for (const auto& [core_x, core_y] : reduce_scatter.port_cores(link)) {
                any = any || lands(*downstream, core_x, core_y, scatter_direction);
            }
            zones_expected = any ? sizing.row_chunks - 1 + router_overlay_flag : 0;
        }
    }
    const auto& entries = reduce_scatter.entries(position);
    out.insert(out.end(), entries.begin(), entries.end());
    for (const Arg& value : std::initializer_list<Arg>{
             arena_arg("finb"),
             mailbox,
             direction_index == 0 ? arena_arg("arrf") : arena_arg("arrb"),
             engine_arrival_words[direction_index],
             engine_arrival_words.size() > 3 ? engine_arrival_words[3] : Arg(0u),
             zone_free + kZoneCreditWord,
             zone_free + kZoneFreeWord,
             zones_needed,
             zones_expected,
             sizing.router_overlay ? zone_free + kRouterDoneWord : 0u,
             sizing.router_overlay
                 ? (words::kRouterDoneCount.pack(sizing.engine_columns * sizing.engine_rows) |
                    words::kRouterDoneGatesZone.pack(router_overlay_flag) |
                    words::kRouterDoneGatesLatent.pack(static_cast<uint32_t>(sizing.router_overlays_latent)))
                 : 0u}) {
        out.push_back(value);
    }
    return out;
}

XDirection ChipProgram::latent_direction(uint32_t from, uint32_t to) const {
    return reduce_scatter.kind == ReduceScatterKind::Line ? (to > from ? XDirection::Forward : XDirection::Backward)
                                                          : model.ring_direction(from, to);
}

void ChipProgram::add_peer_port(
    std::vector<uint32_t>& sends, const Coord& peer_coord, XDirection direction, uint32_t link) const {
    const auto peer_port = model.virtual_core(model.chip(peer_coord).port(direction, link));
    const auto peer_node = model.node(peer_coord);
    sends.push_back(
        port_words::kFabricChipId.pack(u32(peer_node.chip_id)) |
        port_words::kFabricMeshId.pack(u32(*peer_node.mesh_id)));
    sends.push_back(noc_word(peer_port));
}

Args ChipProgram::latent_block(XDirection direction, uint32_t link) const {
    if (!sizing.latent_tiles) {
        return Args{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    }
    std::vector<uint32_t> peer_positions;
    for (uint32_t peer_position = 0; peer_position < model.tp_size; ++peer_position) {
        if (peer_position != position && latent_direction(position, peer_position) == direction) {
            peer_positions.push_back(peer_position);
        }
    }
    TT_FATAL(
        peer_positions.size() <= moe_head_port_headers::kMaxLatentDestinations &&
            model.group + moe_head_port_headers::headers_besides_group(peer_positions.size()) <=
                moe_head_port_headers::kHeadersPerRisc,
        "moe_head: packet headers: {} a RISC",
        moe_head_port_headers::kHeadersPerRisc);
    Args out = {u32(peer_positions.size())};
    for (uint32_t peer_position : peer_positions) {
        const auto destination_node = model.node(model.coord_of_position(coord, peer_position));
        out.push_back(
            port_words::kLatentUnitZoneSlot.pack(position < peer_position ? position : position - 1) |
            port_words::kLatentUnitChipId.pack(u32(destination_node.chip_id)));
        out.push_back(u32(*destination_node.mesh_id));
    }
    static_assert(moe_head_port_headers::kMaxLatentDestinations < port_words::kLatentHandoffs.limit());
    std::vector<uint32_t> transfers;
    // Stage columns that finish the latent projection first so the port can
    // send them while the remaining columns are still producing H.
    std::vector<uint32_t> columns(sizing.engine_columns);
    std::iota(columns.begin(), columns.end(), 0);
    std::stable_partition(
        columns.begin(), columns.end(), [&](uint32_t x) { return sizing.gate_up_pass_latent[x].front() != 0; });
    for (uint32_t core_x : columns) {
        for (uint32_t core_y = 0; core_y < sizing.engine_rows; ++core_y) {
            const auto core_index = core_y * sizing.engine_columns + core_x;
            if (core_index % model.gather_links != link) {
                continue;
            }
            TT_FATAL(core_index < port_words::kLatentCoreIndex.limit(), "moe_head: latent core index {}", core_index);
            const uint32_t producer =
                noc_word(model.engine_virtual_core(core_x, core_y)) | port_words::kLatentCoreIndex.pack(core_index);
            const auto first = transfers.size();
            for (uint32_t unit = 0; unit < peer_positions.size(); ++unit) {
                const auto [first_row, num_rows] = sizing.latent_rows(core_y, peer_positions[unit]);
                if (num_rows) {
                    transfers.push_back(
                        producer | port_words::kLatentDestination.pack(unit) |
                        port_words::kLatentFirstRow.pack(first_row) | port_words::kLatentNumRows.pack(num_rows));
                }
            }
            // The producer posts once per destination after packing all its rows.
            // Wait for the whole count on its first transfer, including split rows.
            if (transfers.size() > first) {
                transfers[first] |= port_words::kLatentHandoffs.pack(u32(transfers.size() - first));
            }
        }
    }
    out.push_back(u32(transfers.size()));
    out.insert(out.end(), transfers.begin(), transfers.end());
    const Arg fence = mailbox + model.handoff_bytes * sizing.engine_columns * sizing.engine_rows;
    std::vector<uint32_t> sends;
    for (uint32_t peer_position : peer_positions) {
        add_peer_port(
            sends, model.coord_of_position(coord, peer_position), latent_direction(peer_position, position), link);
    }
    for (const Arg& value : std::initializer_list<Arg>{
             arena_arg("lat"),
             fence + kLatentHandoffsGap,
             arena_arg("latz"),
             engine_arrival_words[2],
             sizing.max_latent_column_tiles,
             fence,
             u32(peer_positions.size()),
             u32(sends.size() / 2)}) {
        out.push_back(value);
    }
    out.insert(out.end(), sends.begin(), sends.end());
    if (model.config.layout.owner_down) {
        add(out, position);
    }
    return out;
}

// The port sender's logits args.
Args ChipProgram::port_block(XDirection direction, uint32_t link) const {
    // (router iterations: my "rit" word - my count of the chip's router cores done at +16, router core 0's count at
    // +0 - router core 0's NoC, the router cores an iteration; every port counts on router core 0, a peer or not)
    Args iteration_args = {0u, 0u, 0u};
    if (model.router_iterations > 1) {
        const auto first_router_core = model.virtual_core(model.router_cores[0]);
        iteration_args = Args{word("rit"), noc_xy_word(first_router_core), model.router_row_tiles_per_iteration};
    }
    if (!model.chip(coord).gather_ring.peer(direction)) {
        // (no peer: no destination, no router core, then the 8 words from partials_address on, all 0 -
        // router_fabric_sends.hpp RouterLogitsStreamArgs)
        constexpr size_t kNoPeerArgs = 1 + 1 + 8;
        Args out(kNoPeerArgs, 0u);
        add(out, iteration_args);
        return out;
    }
    const auto destination_positions = model.destinations(position, direction);
    Args out = {u32(destination_positions.size())};
    for (uint32_t destination : destination_positions) {
        const auto destination_node = model.node(model.coord_of_position(coord, destination));
        out.push_back(
            port_words::kLogitsUnitChipId.pack(u32(destination_node.chip_id)) |
            port_words::kLogitsUnitSlot.pack(position < destination ? position : position - 1));
        out.push_back(u32(*destination_node.mesh_id));
    }
    // Invert engine_destinations: the local slot index selects both the
    // destination chip and its router core. A second bank continues the stripe.
    const auto layout = model.logits_layout(u32(destination_positions.size()));
    const uint32_t slots = layout.slots(link, model.buffered_logits ? model.router_iterations : 1);
    out.push_back(slots);
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const auto [unit, router_core] = layout.destination_core(link, slot);
        const auto core = model.virtual_core(model.router_cores[router_core]);
        out.push_back(noc_word(core) | port_words::kLogitsDestination.pack(unit));
    }
    // logits packet = the fabric payload rounded down to 64 B (router_fabric_sends.hpp splits sub-blocks by bytes)
    const uint32_t packet_bytes = u32(model.max_payload_bytes);
    TT_FATAL(packet_bytes > 0, "moe_head: fabric payload {} B", model.payload);
    TT_FATAL(slots <= model.port_words, "moe_head: the port's sub-block words: {} a port", model.port_words);
    for (const Arg& value : std::initializer_list<Arg>{
             arena_base,
             mailbox + 4 * model.logits_words_offset,
             router_arena_arg("arr"),
             router_arrival0,
             model.expert_tiles,
             packet_bytes,
             model.expert_tiles,
             layout.slots(link, 1)}) {
        out.push_back(value);
    }
    add(out, iteration_args);
    return out;
}

Args ChipProgram::logits_block(XDirection direction, uint32_t link) const {
    const Arg fence = zone_free + kLogitsFenceWord;
    if (!model.chip(coord).gather_ring.peer(direction)) {
        return Args{0u, 0u, 0u};
    }
    const uint32_t need = !model.sends_logits(link) ? 0 : u32(model.destinations(position, direction).size());
    std::vector<uint32_t> sends;
    for (uint32_t peer_position = 0; peer_position < model.tp_size; ++peer_position) {
        if (peer_position == position || model.direction_toward(position, peer_position) != direction ||
            !model.sends_logits(link)) {
            continue;
        }
        const Coord peer_coord = model.coord_of_position(coord, peer_position);
        const XDirection peer_direction = model.direction_toward(peer_position, position);
        if (!model.chip(peer_coord).gather_ring.peer(peer_direction)) {
            continue;
        }
        add_peer_port(sends, peer_coord, peer_direction, link);
    }
    Args out = {(need || !sends.empty()) ? fence : 0u, need, u32(sends.size() / 2)};
    out.insert(out.end(), sends.begin(), sends.end());
    return out;
}

std::vector<KernelDescriptor> ChipProgram::gather(std::vector<CBDescriptor>& cbs) {
    const auto& chip = model.chip(coord);
    const auto& gather_ring = chip.gather_ring;
    const Arg x_own_address = arena_arg("xown");
    const auto tables = model.tables(coord);
    std::vector<CoreCoord> port_cores;
    port_cores.reserve(chip.ports.size());
    for (const auto& [direction, link, core] : chip.ports) {
        port_cores.push_back(core);
    }
    const auto port_core_set = cells(port_cores);
    // (in the arena, as every head CB: no static CB under the arena)
    cbs.push_back(arena_cb(
        buffers[SOURCE_ARENA],
        kXGatherCb,
        model.x_gather_cb_offset,
        u32(model.x_gather_cb_bytes),
        tt::DataFormat::Float16_b,
        kBf16TileBytes,
        port_core_set));
    // the named compile-time args of both port kernels (x_gather.hpp; the accessor args of the stager's x are the
    // kernel's only positional ones)
    namespace names = moe_head_named_args;
    const uint32_t num_passes = reduce_scatter.pass_major ? reduce_scatter.num_passes : 1;
    // A split ring relay brings the opposite shard last. For a row scatter the
    // opposite chip also owns the first down-projection rows we need to send.
    // Finish both steps of the last segment on those rows first. Round to a
    // full link stripe so both directions reach the same row boundary.
    uint32_t priority_rows = 0;
    if (reduce_scatter.kind == ReduceScatterKind::RingBalanced && reduce_scatter.scatter == -2 &&
        sizing.row_tiles_per_core == 2 && sizing.row_chunks == 1 && model.x_segments_per_shard > 1 &&
        model.x_segment_steps == 2 && model.x_gather_steps() == 1 && sizing.engine_rows % model.gather_links == 0) {
        const uint32_t rows = head_math::ceil_div(reduce_scatter.block_row_tiles, sizing.row_tiles_per_core);
        const uint32_t stripe = head_math::ceil_div(rows, model.gather_links) * model.gather_links;
        if (stripe < sizing.engine_rows) {
            priority_rows = stripe;
        }
    }
    const std::vector<std::pair<const char*, int64_t>> port_named_args = {
        {owner::enabled, model.config.layout.owner_down},
        {owner::local_delta, model.config.layout.owner_down ? sizing.at("lat") - sizing.at("hown") : 0},
        {owner::remote_delta, model.config.layout.owner_down ? sizing.at("lat") - sizing.at("arrf") : 0},
        {names::kXPriorityRows, priority_rows},
        {names::kKStepTiles, sizing.k_step_tiles},
        {names::kRowTilesPerCore, sizing.row_tiles_per_core},
        {names::kKStepsPerShard, model.k_steps_per_shard},
        {names::kXSegmentsPerShard, model.x_segments_per_shard},
        {names::kXGatherSteps, model.x_gather_steps()},
        {names::kTilesPerPacket, model.tiles_per_packet},
        {names::kSharedExpertDestTiles, kDestTiles},
        {names::kChunkRowTiles, sizing.chunk_row_tiles},
        {names::kRowChunks, sizing.row_chunks},
        {names::kGatherLinks, model.gather_links},
        {names::kXGatherCb, kXGatherCb},
        {names::kPacketsPerGroup, model.group},
        {names::kEngineColumns, sizing.engine_columns},
        {names::kEngineRows, sizing.engine_rows},
        {names::kFamily0Columns, sizing.family0_size},
        {names::kFamily1Columns, sizing.family1_size},
        {names::kTpSize, model.tp_size},
        {names::kXGatherHandoffBytes, model.handoff_bytes},
        {names::kLatentChunkBytes, sizing.row_chunks > 1 ? sizing.latent_pages * kBf16TileBytes : 0},
        {names::kReduceScatterPasses, num_passes}};
    auto set_port_named_args = [&](KernelDescriptor& kernel_descriptor) {
        named_arg(kernel_descriptor, pair::enabled, model.paired_down);
        for (const auto& [name, value] : port_named_args) {
            named_arg(kernel_descriptor, name, value);
        }
    };
    auto reader = kernel(
        "dataflow/fabric_port_stager.cpp",
        port_core_set,
        data_movement(DataMovementProcessor::RISCV_0, NOC::RISCV_1_default));
    append_accessor(reader.compile_time_args, buffers[SOURCE_X]);
    set_port_named_args(reader);
    // Stage one group per release while the engine loads X. For a split whole shard,
    // overlap these extra DRAM reads only when every column has router work.
    const uint32_t releases = model.x_segment_steps / model.x_gather_steps();
    const bool full_router = model.expert_tiles >= sizing.engine_columns;
    const bool overlap_router = sizing.row_chunks == 1 && releases > 1 && full_router;
    const uint32_t direct_packets = model.x_segments_per_shard > 1 || overlap_router ? model.group * releases : 0;
    named_arg(reader, names::kXDirectPackets, direct_packets);
    auto sender = kernel(
        "dataflow/fabric_port_sender.cpp",
        port_core_set,
        data_movement(DataMovementProcessor::RISCV_1, NOC::RISCV_0_default));
    set_port_named_args(sender);
    // Repeated chunks and iterations need early sends to free the router slots.
    // On a single chunk, polling between packet groups can delay a TP line's relays.
    // On a ring, a full router with only one gate/up pass has little compute to hide scoring.
    const bool logits_first = model.logits_first();
    const bool overlap_scoring = full_router && sizing.gate_up_passes == 1;
    const bool interleave = model.router_iterations > 1 || sizing.row_chunks > 1 ||
                            (model.ring && (model.x_segments_per_shard == 1 || overlap_scoring));
    named_arg(sender, names::kInterleaveLogits, logits_first && interleave);
    named_arg(sender, names::kPollBeforeRelay, model.paired_down || !logits_first);
    named_arg(sender, names::kRouterIterations, model.router_iterations);
    named_arg(sender, names::kLogitsPrefixTiles, model.logits_prefix_tiles());
    named_arg(sender, names::kBufferedLogits, model.buffered_logits);
    routing_args(sender);
    routing_accessors(sender);
    for (const auto& [direction, link, core] : chip.ports) {
        const auto& schedule = gather_ring.schedule[static_cast<int>(direction)];
        std::vector<uint32_t> entries;
        for (const auto& [shard, part] : schedule) {
            entries.insert(entries.end(), {shard, part, model.chunk_packets(link, part)});
        }
        const Args reduce_scatter_args = reduce_scatter_block(direction, link);
        Args reader_args = {source_arg(SOURCE_X)};
        add(reader_args, Args{x_own_address, link, arrival, u32(schedule.size())});
        add(reader_args, entries);
        add(reader_args, tables);
        add(reader_args, Args{x_loaded, sizing.engine_columns * sizing.engine_rows});
        Args pair_args;
        if (model.paired_down) {
            const auto delta = direction == XDirection::Forward ? 1u : 3u;
            const auto previous = (position + pair::ranks - delta) % pair::ranks;
            const auto next = (position + delta) % pair::ranks;
            const auto port = model.virtual_core(core);
            add(pair_args, Args{u32(port.x), u32(port.y), u32(delta == 1)});
            add(reader_args, Args{u32(delta == 1), position % 2, source_arg(SOURCE_Y)});
            // The five rows common to consecutive ranks are the ones requiring a second hop.
            uint32_t sent = 0, received = 0;
            for (uint32_t i = 0; i < pair::rows; ++i) {
                for (uint32_t j = 0; j < pair::rows; ++j) {
                    if (pair::source_row(position, i) == pair::source_row(next, j)) {
                        add(pair_args, i);
                        ++sent;
                    }
                    if (pair::source_row(previous, i) == pair::source_row(position, j)) {
                        add(reader_args, j);
                        ++received;
                    }
                }
            }
            TT_FATAL(sent == pair::owners && received == pair::owners, "paired projection relay rows");
            for (uint32_t r = 0; r < pair::rows; ++r) {
                const auto leader = model.engine_virtual_core(r, r);
                add(reader_args, Args{u32(leader.x), u32(leader.y)});
            }
        }
        add(reader_args, reduce_scatter_args);
        add(reader_args, latent_block(direction, link));
        set_runtime_args(reader, core, reader_args);

        Args blocks = std::move(pair_args);
        add(blocks, reduce_scatter_args);
        add(blocks, port_block(direction, link));
        add(blocks, latent_block(direction, link));
        add(blocks, logits_block(direction, link));
        add(blocks, send_block(SendKey::x(direction, link)));
        Args args = {x_own_address, link, ready, u32(!schedule.empty())};
        const auto& peer = gather_ring.peer(direction);
        if (peer && !gather_ring.links[static_cast<int>(direction)].empty()) {
            const auto& peer_chip = model.chip(*peer);
            const auto peer_opposite_port = model.virtual_core(peer_chip.port(opposite(direction), link)),
                       watcher_core = model.virtual_core(model.watcher);
            const auto peer_node = model.node(*peer);
            add(args,
                Args{
                    u32(!peer_chip.gather_ring.schedule[static_cast<int>(opposite(direction))].empty()),
                    u32(peer_opposite_port.x),
                    u32(peer_opposite_port.y),
                    u32(*peer_node.mesh_id),
                    u32(peer_node.chip_id),
                    u32(watcher_core.x),
                    u32(watcher_core.y),
                    watch.at({direction, link}),
                    u32(schedule.size())});
            add(args, entries);
            add(args, model.tables(*peer));
            add(args, blocks);
            add(args, fabric_connection_args(*peer, gather_ring.links[static_cast<int>(direction)][link], core));
        } else {
            constexpr size_t kPeerArgs = 9;  // (the peer's words above: none, all 0)
            add(args, std::vector<uint32_t>(kPeerArgs, 0));
            add(args, tables);
            add(args, blocks);
        }
        set_runtime_args(sender, core, args);
    }
    // The watcher releases each group of X steps in engine consumption order.
    // One stream counts every group it sends, including groups it relays.
    const auto carry = model.shard_order(coord).second;
    const auto segment_order = model.segment_order(coord);
    const uint32_t group_steps = model.x_gather_steps();
    const uint32_t groups_per_segment = model.x_segment_steps / group_steps;
    const uint32_t groups_per_shard = model.k_steps_per_shard / group_steps;
    const uint32_t num_groups = sizing.num_k_steps / group_steps;
    Args rank_stream_args;
    std::vector<std::pair<Arg, uint32_t>> finals;
    for (uint32_t group = groups_per_shard; group < num_groups; ++group) {
        const uint32_t segment = segment_order[group / groups_per_segment];
        const uint32_t shard = segment / model.x_segments_per_shard;
        const uint32_t shard_group =
            (segment % model.x_segments_per_shard) * groups_per_segment + group % groups_per_segment;
        const auto& carries = carry.at(shard);
        rank_stream_args.push_back(u32(carries.size()));
        // Entry zero is local. Every later entry relays the preceding
        // upstream entry, in group order, on the same link.
        Args relays;
        for (const auto& [carry_direction, carry_link, entry_index, num_entries] : carries) {
            const auto& outgoing = gather_ring.schedule[static_cast<int>(carry_direction)];
            if (entry_index + 1 < outgoing.size() &&
                model.chunk_packets(carry_link, outgoing[entry_index + 1].second)) {
                const auto port = model.virtual_core(chip.port(carry_direction, carry_link));
                add(relays, Args{u32(port.x), u32(port.y)});
            }
            add(rank_stream_args,
                Args{
                    watch.at({carry_direction, carry_link}),
                    entry_index * groups_per_shard + shard_group,
                    num_entries * groups_per_shard});
        }
        rank_stream_args.push_back(u32(relays.size() / 2));
        add(rank_stream_args, relays);
        // The first multicast releases the row. All later owners see it
        // before they can read their own steps from this group.
        // Each of the two final arrivals releases both owners for its own rows.
        const bool paired = priority_rows && group + 2 >= num_groups;
        for (uint32_t step = paired ? num_groups - 2 : group; step < (paired ? num_groups : group + 1); ++step) {
            const uint32_t owner = std::get<0>(sizing.owner(step * group_steps));
            rank_stream_args.push_back(u32(model.engine_virtual_core(owner, 0).x));
        }
    }
    for (XDirection direction : {XDirection::Forward, XDirection::Backward}) {
        const auto& upstream = direction == XDirection::Forward ? gather_ring.previous : gather_ring.next;
        if (upstream && !model.chip(*upstream).gather_ring.schedule[static_cast<int>(direction)].empty()) {
            for (uint32_t link = 0; link < model.gather_links; ++link) {
                finals.emplace_back(
                    watch.at({direction, link}),
                    sizing.row_chunks * groups_per_shard *
                        u32(model.chip(*upstream).gather_ring.schedule[static_cast<int>(direction)].size()));
            }
        }
    }
    Args watcher_args = {
        sizing.row_chunks,
        kXReadySemaphore,
        num_groups - groups_per_shard,
        sizing.engine_rows,
        u32(finals.size()),
        arrival};
    for (const auto& [counter, count] : finals) {
        add(watcher_args, Args{counter, count});
    }
    // List row coordinates once, then the stream counters and first owner per group.
    const uint32_t first_row = priority_rows ? (segment_order.back() / model.x_segments_per_shard) *
                                                   reduce_scatter.block_row_tiles / sizing.row_tiles_per_core
                                             : 0;
    for (uint32_t row = 0; row < sizing.engine_rows; ++row) {
        watcher_args.push_back(u32(model.engine_virtual_core(0, (first_row + row) % sizing.engine_rows).y));
    }
    add(watcher_args, rank_stream_args);
    auto watcher = kernel(
        "dataflow/x_gather_watcher.cpp",
        cells({model.watcher}),
        data_movement(DataMovementProcessor::RISCV_1, NOC::RISCV_1_default));
    // (the second Y direction's sender, after the watch). One program for the mesh: every
    // chip's watcher has it when any chip has a second Y direction - a chip without one sends nothing (an empty send
    // block, no connection); WATCHER_ROUTING_ARGS_OFFSET is a chip value (chip_values) - a define, which also selects
    // the fabric headers the watcher includes
    bool second_y = false;
    for (const auto& [_, served] : model.serves) {
        second_y = second_y ||
                   std::count_if(served.begin(), served.end(), [](const auto& entry) { return entry.first.y; }) >= 2;
    }
    if (second_y) {
        routing_args(watcher);
        define(watcher, "WATCHER_ROUTING_ARGS_OFFSET", integer_literal(watcher_args.size()));
        add(watcher_args, y_keys.size() >= 2 ? y_args(y_keys[1], model.watcher, false) : Args{0u, 0u});
    }
    named_arg(watcher, names::kXPriorityRows, priority_rows);
    set_runtime_args(watcher, model.watcher, watcher_args);
    const std::optional<uint32_t> live_args_at = skip_padding() ? std::optional<uint32_t>(0) : std::nullopt;
    skip_padding_args(watcher, live_args_at);
    if (skip_padding()) {
        set_common(watcher, live_args());
    }
    routing_accessors(watcher);
    for (auto* port_kernel : {&reader, &sender}) {  // (the gather's ports: each reads the live chunks itself)
        skip_padding_args(*port_kernel, live_args_at);
        if (skip_padding()) {
            set_common(*port_kernel, live_args());
        }
    }
    std::vector<KernelDescriptor> kernels;
    push(kernels, reader);
    push(kernels, sender);
    push(kernels, watcher);
    return kernels;
}

Args ChipProgram::y_args(const SendKey& key, const CoreCoord& core, bool with_hellos) {
    const auto& destinations = senders.at(key);
    const uint32_t num_remote = u32(destinations.size()) - (destinations.back() == my_chip ? 1 : 0);
    Args args = send_block(key);
    add(args, u32(num_remote > 0));
    if (num_remote) {
        const int64_t y_step = key.direction_code == 2 ? 1 : -1;
        const Coord peer{u32(positive_modulo(int64_t(coord.first) + y_step, model.mesh_rows)), coord.second};
        add(args, word("yhello"));
        add(args, Args{u32(model.node(peer).chip_id), u32(*model.node(peer).mesh_id)});
        const auto links = tt::tt_fabric::get_forwarding_link_indices(*model.mesh, model.node(coord), model.node(peer));
        TT_FATAL(!links.empty(), "moe_head: no link toward the Y neighbour");
        add(args, fabric_connection_args(peer, links[0], core));
        // (after the connection's args, for the Y sender: the hellos to wait for. The watcher's second Y
        // direction sends no hello and waits for none.)
        if (with_hellos) {
            add(args, model.y_hellos_in(coord));
        }
    }
    return args;
}

std::vector<KernelDescriptor> ChipProgram::y_kernels() {
    std::vector<KernelDescriptor> kernels;
    for (const auto& [key, _] : senders) {
        if (!key.y) {
            continue;
        }
        const CoreCoord core = model.watcher;
        auto y_sender = kernel(
            "dataflow/routing_exchange_y_sender.cpp",
            cells({core}),
            data_movement(DataMovementProcessor::RISCV_0, NOC::RISCV_0_default));
        routing_args(y_sender);
        routing_accessors(y_sender);
        set_runtime_args(y_sender, core, y_args(key, core));
        push(kernels, y_sender);
        break;  // (the first Y direction; the second rides the watcher's NCRISC)
    }
    return kernels;
}

}  // namespace ttnn::operations::experimental::moe_block::moe_head
