// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The x gather's port kernels (x, the reduce-scatter's and the latent's blocks, the watcher) and the routing
// exchange's Y senders: ChipProgram::gather, ChipProgram::y_kernels and their arg blocks.
#include "head_chip_program.hpp"

#include <limits>
#include <set>
#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

namespace ttnn::operations::experimental::moe_block::moe_head {

namespace port_words = moe_head_port_words;  // (the port / router words' fields, shared with the kernels)

// ---- the x gather (port cores) ----

Args ChipProgram::reduce_scatter_block(XDirection direction, uint32_t link) const {
    const ReduceScatterDirection scatter_direction = reduce_scatter_direction(direction);
    const auto downstream = reduce_scatter.down(position, scatter_direction);
    const auto units = downstream ? reduce_scatter.port_units(position, scatter_direction)
                                  : std::vector<ReduceScatterPlan::PortUnit>{};
    const auto cores = units.empty() ? std::vector<std::pair<uint32_t, uint32_t>>{} : reduce_scatter.port_cores(link);
    namespace words = moe_head_reduce_scatter_words;  // (the unit / core words' fields, shared with the kernels)
    Args out = {u32(units.size())};
    for (const auto& unit : units) {
        const uint32_t prefix_mask0 = reduce_scatter.compact_reduce_scatter_zones
                                          ? reduce_scatter.prefix_mask(*downstream, 0, scatter_direction, unit.slot0)
                                          : 0;
        const uint32_t prefix_mask1 = reduce_scatter.compact_reduce_scatter_zones
                                          ? reduce_scatter.prefix_mask(*downstream, 1, scatter_direction, unit.slot1)
                                          : 0;
        out.push_back(
            words::kUnitEntry.pack(unit.entry) | words::kUnitBlock.pack(unit.block) |
            words::kUnitHalfMask.pack(unit.mask) | words::unit_zone_prefix_mask(0).pack(prefix_mask0) |
            words::unit_zone_prefix_mask(1).pack(prefix_mask1) |
            words::kUnitPieces.pack(static_cast<uint32_t>(unit.pieces)));
        out.push_back(words::kUnitSlot0.pack(unit.slot0) | words::kUnitSlot1.pack(unit.slot1));
    }
    out.push_back(u32(cores.size()));
    for (const auto& [core_x, core_y] : cores) {
        const auto engine_core = model.engine_virtual_core(core_x, core_y);
        const uint32_t core_index = reduce_scatter.core_index(core_x, core_y);
        uint32_t pass_width_sum = 0;
        if (reduce_scatter.pass_major) {
            for (uint32_t width : reduce_scatter.pass_widths(core_x)) {
                pass_width_sum += width;
            }
        }
        TT_FATAL(
            core_index < words::kMaxPortCores && pass_width_sum < words::kCorePassColumns.limit(),
            "moe_head: a core word's k {} < {}, pn {} < {}",
            core_index,
            words::kMaxPortCores,
            pass_width_sum,
            words::kCorePassColumns.limit());
        out.push_back(
            words::kCoreNocX.pack(u32(engine_core.x)) | words::kCoreNocY.pack(u32(engine_core.y)) |
            words::kCoreHalf.pack(reduce_scatter.half(core_index)) | words::kCoreIndex.pack(core_index) |
            words::kCorePassColumns.pack(pass_width_sum));
        out.push_back(reduce_scatter.counts_word(core_x, core_y));
    }
    const int direction_index = static_cast<int>(direction);
    auto lands = [&](uint32_t at_position, uint32_t core_x, uint32_t core_y, ReduceScatterDirection arrival_direction) {
        const auto arrivals = reduce_scatter.arrivals(at_position, core_x, core_y);
        for (const auto& scatter_arrival : arrivals[static_cast<int>(arrival_direction)]) {
            if (scatter_arrival.threshold) {
                return true;
            }
        }
        return false;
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
             reduce_scatter.compact_reduce_scatter_zones ? 0u : reduce_scatter.core_block_tiles,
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
            model.group + 4 + peer_positions.size() <= kPacketHeadersPerRisc,  // (head_plan.hpp port_group)
        "moe_head: packet headers: {} a RISC",
        kPacketHeadersPerRisc);
    Args out = {u32(peer_positions.size())};
    for (uint32_t peer_position : peer_positions) {
        const auto destination_node = model.node(model.coord_of_position(coord, peer_position));
        out.push_back(
            port_words::kLatentUnitBlock.pack(peer_position) |
            port_words::kLatentUnitZoneSlot.pack(position < peer_position ? position : position - 1) |
            port_words::kLatentUnitChipId.pack(u32(destination_node.chip_id)));
        out.push_back(u32(*destination_node.mesh_id));
    }
    std::vector<uint32_t> core_words;
    uint32_t num_cores = 0;
    for (uint32_t core_y = 0; core_y < sizing.engine_rows; ++core_y) {
        for (uint32_t core_x = 0; core_x < sizing.engine_columns; ++core_x) {
            if ((core_y * sizing.engine_columns + core_x) % model.gather_links != link) {
                continue;
            }
            const auto engine_core = model.engine_virtual_core(core_x, core_y);
            uint32_t rows = 0;
            for (uint32_t owner = 0; owner < model.tp_size; ++owner) {
                const auto [first_row, num_rows] = sizing.latent_rows(core_y, owner);
                rows |= port_words::latent_first_row(owner).pack(first_row) |
                        port_words::latent_num_rows(owner).pack(num_rows);
            }
            core_words.push_back(
                noc_word(engine_core) | port_words::kLatentCoreIndex.pack(core_y * sizing.engine_columns + core_x));
            core_words.push_back(rows);
            ++num_cores;
        }
    }
    out.push_back(num_cores);
    out.insert(out.end(), core_words.begin(), core_words.end());
    const Arg fence = mailbox + model.handoff_bytes * sizing.engine_columns * sizing.engine_rows;
    std::vector<uint32_t> sends;
    for (uint32_t peer_position = 0; peer_position < model.tp_size; ++peer_position) {
        if (peer_position == position || latent_direction(position, peer_position) != direction) {
            continue;
        }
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
        // (no peer: no destination, no router core, then the 9 words from partials_address on, all 0 -
        // router_fabric_sends.hpp RouterLogitsStreamArgs)
        constexpr size_t kNoPeerArgs = 1 + 1 + 9;
        Args out(kNoPeerArgs, 0u);
        add(out, iteration_args);
        return out;
    }
    const auto destination_positions = model.destinations(position, direction);
    const auto router_core_indices = model.port_layout(link);
    Args out = {u32(destination_positions.size())};
    for (uint32_t destination : destination_positions) {
        const auto destination_node = model.node(model.coord_of_position(coord, destination));
        out.push_back(
            port_words::kLogitsUnitChipId.pack(u32(destination_node.chip_id)) |
            port_words::kLogitsUnitSlot.pack(position < destination ? position : position - 1));
        out.push_back(u32(*destination_node.mesh_id));
    }
    out.push_back(u32(router_core_indices.size()));
    for (uint32_t router_core : router_core_indices) {
        const auto router_virtual_core = model.virtual_core(model.router_cores[router_core]);
        out.push_back(noc_word(router_virtual_core));
    }
    // logits packet = the fabric payload rounded down to 64 B (router_fabric_sends.hpp splits sub-blocks by bytes)
    const uint32_t packet_bytes = u32(model.max_payload_bytes);
    TT_FATAL(packet_bytes > 0, "moe_head: fabric payload {} B", model.payload);
    TT_FATAL(
        destination_positions.size() * router_core_indices.size() <= model.port_words,
        "moe_head: the port's sub-block words: {} a port",
        model.port_words);
    for (const Arg& value : std::initializer_list<Arg>{
             arena_base,
             mailbox + 4 * model.logits_words_offset,
             router_arena_arg("arr"),
             router_arrival0,
             model.expert_tiles,
             packet_bytes,
             model.expert_tiles,
             std::min<uint32_t>(model.router_cores_per_link, u32(router_core_indices.size())),
             slots_free + kSlotFreeUnits * kFlagBytes * static_cast<uint32_t>(direction)}) {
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
    const auto router_core_indices = model.port_layout(link);
    const uint32_t need = router_core_indices.empty() ? 0 : u32(model.destinations(position, direction).size());
    std::vector<uint32_t> sends;
    for (uint32_t peer_position = 0; peer_position < model.tp_size; ++peer_position) {
        if (peer_position == position || model.direction_toward(position, peer_position) != direction ||
            router_core_indices.empty()) {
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
    const std::vector<std::pair<const char*, int64_t>> port_named_args = {
        {names::kKStepTiles, sizing.k_step_tiles},
        {names::kRowTilesPerCore, sizing.row_tiles_per_core},
        {names::kKStepsPerShard, model.k_steps_per_shard},
        {names::kXSegmentsPerShard, model.x_segments_per_shard},
        {names::kTilesPerPacket, model.tiles_per_packet},
        {names::kChunkRowTiles, sizing.chunk_row_tiles},
        {names::kRowChunks, sizing.row_chunks},
        {names::kGatherLinks, model.gather_links},
        {names::kPacketsPerGroup, model.group},
        {names::kPacketsPerArrivalIncrement, kArrivalIncrementEvery},
        {names::kEngineColumns, sizing.engine_columns},
        {names::kEngineRows, sizing.engine_rows},
        {names::kFamily0Columns, sizing.family0_size},
        {names::kFamily1Columns, sizing.family1_size},
        {names::kTpSize, model.tp_size},
        {names::kXGatherHandoffBytes, model.handoff_bytes},
        {names::kLatentChunkBytes, sizing.row_chunks > 1 ? sizing.latent_pages * kBf16TileBytes : 0},
        {names::kReduceScatterPasses, num_passes}};
    auto set_port_named_args = [&](KernelDescriptor& kernel_descriptor) {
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
    auto sender = kernel(
        "dataflow/fabric_port_sender.cpp",
        port_core_set,
        data_movement(DataMovementProcessor::RISCV_1, NOC::RISCV_0_default));
    set_port_named_args(sender);
    sp_defines(sender, true);  // (LAB: the SP dispatch's route-word swap)
    named_arg(sender, names::kRouterLogitsFirst, model.logits_first());
    named_arg(sender, names::kRouterIterations, model.router_iterations);
    routing_args(sender);
    routing_accessors(sender);
    for (const auto& [direction, link, core] : chip.ports) {
        auto port_plan = model.port_plan(coord, direction, link);
        const bool fence = !port_plan.mine.empty();
        std::vector<uint32_t> reader_entries, sender_entries;
        for (const auto& [shard, part, upstream_base, packets] : port_plan.mine) {
            reader_entries.insert(reader_entries.end(), {shard, part, upstream_base, packets});
            sender_entries.insert(sender_entries.end(), {shard, part, packets});
        }
        const Args reduce_scatter_args = reduce_scatter_block(direction, link);
        Args reader_args = {source_arg(SOURCE_X)};
        add(reader_args, Args{x_own_address, link, arrival, u32(port_plan.mine.size()), port_plan.upstream_increments});
        add(reader_args, reader_entries);
        add(reader_args, tables);
        add(reader_args, Args{x_loaded, sizing.engine_columns * sizing.engine_rows});
        add(reader_args, reduce_scatter_args);
        add(reader_args, latent_block(direction, link));
        set_runtime_args(reader, core, reader_args);

        Args blocks = reduce_scatter_args;
        add(blocks, port_block(direction, link));
        add(blocks, latent_block(direction, link));
        add(blocks, logits_block(direction, link));
        add(blocks, send_block(SendKey::x(direction, link)));
        Args args = {x_own_address, link, arrival, port_plan.expected_increments, ready, u32(fence)};
        const auto& peer = gather_ring.peer(direction);
        if (peer && !gather_ring.links[static_cast<int>(direction)].empty()) {
            const auto& peer_chip = model.chip(*peer);
            const auto peer_opposite_port = model.virtual_core(peer_chip.port(opposite(direction), link)),
                       peer_same_port = model.virtual_core(peer_chip.port(direction, link)),
                       watcher_core = model.virtual_core(model.watcher);
            const auto peer_node = model.node(*peer);
            add(args,
                Args{
                    u32(!peer_chip.gather_ring.schedule[static_cast<int>(opposite(direction))].empty()),
                    u32(peer_opposite_port.x),
                    u32(peer_opposite_port.y),
                    u32(peer_same_port.x),
                    u32(peer_same_port.y),
                    u32(*peer_node.mesh_id),
                    u32(peer_node.chip_id),
                    u32(watcher_core.x),
                    u32(watcher_core.y),
                    watch.at({direction, link}),
                    u32(port_plan.mine.size())});
            add(args, sender_entries);
            add(args, model.tables(*peer));
            add(args, blocks);
            add(args, fabric_connection_args(*peer, gather_ring.links[static_cast<int>(direction)][link], core));
        } else {
            constexpr size_t kPeerArgs = 11;  // (the peer's words above: none, all 0)
            add(args, std::vector<uint32_t>(kPeerArgs, 0));
            add(args, tables);
            add(args, blocks);
        }
        set_runtime_args(sender, core, args);
    }
    // the watcher
    std::vector<CoreCoord> engine_virtual_cores;
    for (uint32_t core_x = 0; core_x < sizing.engine_columns; ++core_x) {
        for (uint32_t core_y = 0; core_y < sizing.engine_rows; ++core_y) {
            engine_virtual_cores.push_back(model.engine_virtual_core(core_x, core_y));
        }
    }
    // (per peer segment, in the engine's order: the streams that carry its shard; a stream counts each segment of each
    // shard it sends - entry e's segment s is its count e S + s of a chunk, S segments a shard)
    const auto carry = model.shard_order(coord).second;
    const std::vector<uint32_t> segment_order = model.segment_order(coord);
    const uint32_t segments_per_shard = model.x_segments_per_shard;
    Args rank_stream_args;
    std::vector<std::pair<Arg, uint32_t>> finals;
    for (size_t k = segments_per_shard; k < segment_order.size(); ++k) {
        const uint32_t shard = segment_order[k] / segments_per_shard, segment = segment_order[k] % segments_per_shard;
        const auto& carries = carry.at(shard);
        rank_stream_args.push_back(u32(carries.size()));
        for (const auto& [carry_direction, carry_link, entry_index, num_entries] : carries) {
            add(rank_stream_args,
                Args{
                    watch.at({carry_direction, carry_link}),
                    entry_index * segments_per_shard + segment,
                    num_entries * segments_per_shard});
        }
    }
    for (XDirection direction : {XDirection::Forward, XDirection::Backward}) {
        const auto& upstream = direction == XDirection::Forward ? gather_ring.previous : gather_ring.next;
        if (upstream && !model.chip(*upstream).gather_ring.schedule[static_cast<int>(direction)].empty()) {
            for (uint32_t link = 0; link < model.gather_links; ++link) {
                finals.emplace_back(
                    watch.at({direction, link}),
                    sizing.row_chunks * segments_per_shard *
                        u32(model.chip(*upstream).gather_ring.schedule[static_cast<int>(direction)].size()));
            }
        }
    }
    Args watcher_args = {
        sizing.row_chunks,
        kXReadySemaphore,
        u32(segment_order.size() - segments_per_shard),
        u32(engine_virtual_cores.size()),
        u32(finals.size())};
    for (const auto& [counter, count] : finals) {
        add(watcher_args, Args{counter, count});
    }
    for (const auto& engine_core : engine_virtual_cores) {
        add(watcher_args, Args{u32(engine_core.x), u32(engine_core.y)});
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
        if (y_keys.size() >= 2) {
            if (const auto port = sp_handover_port(y_keys[1])) {  // (LAB: sp_dispatch_port.cpp's hand-over)
                define(watcher, "SPD_HANDOVER", "1");
                define(watcher, "SPD_HANDOVER_ACK", "1");
                add(watcher_args, Args{u32(port->x), u32(port->y)});
            }
        }
    }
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
        Args y_sender_args = y_args(key, core);
        if (const auto port = sp_handover_port(key)) {  // (LAB: sp_dispatch_port.cpp's hand-over)
            define(y_sender, "SPD_HANDOVER", "1");
            define(y_sender, "SPD_HANDOVER_ACK", "0");
            add(y_sender_args, Args{u32(port->x), u32(port->y)});
        }
        set_runtime_args(y_sender, core, y_sender_args);
        push(kernels, y_sender);
        break;  // (the first Y direction; the second rides the watcher's NCRISC)
    }
    return kernels;
}

// LAB (12-08, not for main): the SP dispatch inside the head, stage 2a (timing only - sp_dispatch_port.cpp). One core a
// SP direction on the free cells (the freed engine column, MOE_HEAD_ENGINE_COLUMNS / MOE_HEAD_RESERVE_CELLS), each a
// reader (RISCV_1, NoC 0) and a sender (RISCV_0, NoC 1) on the SP neighbour's fabric link MOE_HEAD_SP_LINK (default 1:
// the watcher's routing exchange holds link 0).
std::vector<CoreCoord> ChipProgram::sp_dispatch_cores() const {
    // [0] the hub (the same free cell on every chip: the signals multicast to it), [1 .. 4] the ports ((+, link 0),
    // (+, link 1), (-, link 0), (-, link 1)) on the other reserved cells, each the cheapest for its link: NoC1 hops to
    // the worker nearest the link's Ethernet core (tt_fabric::get_forwarding_eth_core; as common/port_placement.cpp) -
    // MOE_HEAD_SP_PLACE=0: in order
    const uint32_t router_core_count = u32(model.router_cores.size());
    const auto free_cells = head_free_cells(
        model.grid.x,
        model.grid.y,
        sizing.engine_columns,
        sizing.engine_rows,
        router_core_count + 2 * model.gather_links + 1 > model.grid.y ? router_core_count : 0);
    const uint32_t reserved = head_reserved_cells();
    TT_FATAL(
        free_cells.size() >= reserved && reserved >= 5,
        "moe_head: SP dispatch: {} free cells, {} reserved (MOE_HEAD_ENGINE_COLUMNS / MOE_HEAD_RESERVE_CELLS, >= 5)",
        free_cells.size(),
        reserved);
    // (LAB: MOE_HEAD_SP_HUB_LAST=1 the hub on the last reserved cell - the first ones nearer the Ethernet row)
    const char* hub_last_env = std::getenv("MOE_HEAD_SP_HUB_LAST");
    const uint32_t hub_cell = hub_last_env != nullptr && std::atoi(hub_last_env) != 0 ? reserved - 1 : 0;
    std::vector<CoreCoord> cores = {CoreCoord(free_cells[hub_cell].first, free_cells[hub_cell].second)};
    std::vector<CoreCoord> candidates;
    for (uint32_t i = 0; i < reserved; ++i) {
        if (i != hub_cell) {
            candidates.emplace_back(free_cells[i].first, free_cells[i].second);
        }
    }
    const char* place_env = std::getenv("MOE_HEAD_SP_PLACE");
    if (place_env != nullptr && std::atoi(place_env) == 0) {
        cores.insert(cores.end(), candidates.begin(), candidates.begin() + 4);
        return cores;
    }
    auto* device = tt::tt_metal::internal::get_device(
        *model.mesh, mesh_coord(ChipCoord{coord.first, coord.second}, model.topology()));
    std::set<std::pair<size_t, size_t>> taken;
    // (LAB: MOE_HEAD_SP_PLACE=2 the (-) ports pick first; =3 placed as default, then (+) and (-) cells swapped)
    const int place_mode = place_env != nullptr ? std::atoi(place_env) : 1;
    std::vector<CoreCoord> placed(4);
    for (uint32_t pick = 0; pick < 4; ++pick) {
        const uint32_t port = place_mode == 2 ? (pick + 2) % 4 : pick;
        const int64_t step = port / 2 == 0 ? 1 : -1;
        const Coord peer{u32(positive_modulo(int64_t(coord.first) + step, model.mesh_rows)), coord.second};
        const auto links = tt::tt_fabric::get_forwarding_link_indices(*model.mesh, model.node(coord), model.node(peer));
        TT_FATAL(links.size() > port % 2, "moe_head: SP dispatch: no link {} toward the SP neighbour", port % 2);
        const auto eth = tt::tt_fabric::get_forwarding_eth_core(*model.mesh, model.node(coord), model.node(peer), links[port % 2]);
        const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(*device, eth, NOC::NOC_1);
        std::optional<CoreCoord> best;
        uint32_t best_cost = std::numeric_limits<uint32_t>::max();
        for (const auto& candidate : candidates) {
            if (taken.contains({candidate.x, candidate.y})) {
                continue;
            }
            const uint32_t cost =
                (candidate == closest.logical_coord ? 0u
                                                    : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                                          device, candidate, closest.logical_coord, NOC::NOC_1)) +
                closest.distance_in_noc_hops;
            if (cost < best_cost) {
                best_cost = cost;
                best = candidate;
            }
        }
        TT_FATAL(best.has_value(), "moe_head: SP dispatch: too few reserved cells for the ports");
        taken.insert({best->x, best->y});
        placed[port] = *best;
    }
    if (place_mode == 3) {
        std::swap(placed[0], placed[2]);
        std::swap(placed[1], placed[3]);
    }
    cores.insert(cores.end(), placed.begin(), placed.end());
    return cores;
}

bool ChipProgram::sp_real() {
    const char* e = std::getenv("MOE_HEAD_SP_REAL");
    return sp_dispatch_on() && (e == nullptr || std::atoi(e) != 0);
}

uint32_t ChipProgram::sp_table_offset() const {
    return 1024;  // (the hub cell: the route-word table and staging only; [table - 64, table) its words)
}

void ChipProgram::sp_defines(KernelDescriptor& kernel_descriptor, bool port) const {
    if (!sp_real()) {
        return;
    }
    const auto hub = model.virtual_core(sp_dispatch_cores()[0]);
    define(kernel_descriptor, "SPD_HUB_X", integer_literal(u32(hub.x)));
    define(kernel_descriptor, "SPD_HUB_Y", integer_literal(u32(hub.y)));
    // (the router writer: its tiles into the hub's staging, after the table - its arena from its "out" region)
    define(kernel_descriptor, "SPD_HUB_STAGE_OFFSET",
           integer_literal(sp_table_offset() + 2 * model.mesh_columns * model.tokens_per_chip * 4 + 64));
    define(kernel_descriptor, "SPD_ROUTER_OUT_OFFSET", integer_literal(region_of_router("out")));
    if (spd_prep_sub()) {  // (LAB: the prep's rows ready per chunk and TP position; sp_dispatch_port.cpp)
        define(kernel_descriptor, "SPD_PREP_SUB", "1");
        define(kernel_descriptor, "SPD_PREP_S_ALL", integer_literal(model.tokens_per_chip_all_blocks));
        define(kernel_descriptor, "SPD_PREP_TP", integer_literal(model.mesh_columns));
    }
    if (port) {
        const uint32_t scratch = u32((model.x_gather_cb_offset + model.x_gather_cb_bytes + 63) / 64 * 64);
        TT_FATAL(
            int64_t(scratch) + 448 + model.tokens_per_chip * 4 <= model.args_offset,
            "moe_head: SP dispatch: no port scratch past the x-gather staging ({} B at {}, args at {})",
            448 + model.tokens_per_chip * 4,
            scratch,
            model.args_offset);
        TT_FATAL(
            int64_t(sp_table_offset()) + (2 * model.mesh_columns + 1) * model.tokens_per_chip * 4 + 64 <= model.args_offset,
            "moe_head: SP dispatch: the route-word table at {} past the args region {}",
            sp_table_offset(),
            model.args_offset);
        define(kernel_descriptor, "SPD_XOWN_OFFSET", integer_literal(u32(sizing.at("xown"))));
        define(kernel_descriptor, "SPD_PORT_SCRATCH_OFFSET", integer_literal(scratch));
        define(kernel_descriptor, "SPD_HUB_TABLE_OFFSET", integer_literal(sp_table_offset()));
        define(kernel_descriptor, "SPD_S_BLOCK", integer_literal(model.tokens_per_chip));
        define(kernel_descriptor, "SPD_CHUNKS", integer_literal(sizing.row_chunks));
        define(kernel_descriptor, "SPD_TP", integer_literal(model.mesh_columns));
    }
}

bool ChipProgram::spd_prep_sub() {
    const char* e = std::getenv("MOE_HEAD_SPD_PREP_SUB");
    return e != nullptr && std::atoi(e) != 0;
}

bool ChipProgram::sp_dispatch_on() {
    const char* e = std::getenv("MOE_HEAD_SP_DISPATCH");
    return e != nullptr && std::atoi(e) != 0;
}

uint32_t ChipProgram::y_remote(const SendKey& key) const {
    const auto& destinations = senders.at(key);
    return u32(destinations.size()) - (destinations.back() == my_chip ? 1 : 0);
}

std::optional<CoreCoord> ChipProgram::sp_handover_port(const SendKey& key) const {
    if (!sp_dispatch_on() || y_remote(key) == 0) {
        return std::nullopt;
    }
    const auto cores = sp_dispatch_cores();
    return model.virtual_core(cores[key.direction_code == 2 ? 1 : 3]);  // (the direction's link-0 port)
}

std::vector<KernelDescriptor> ChipProgram::sp_dispatch_kernels() {
    std::vector<KernelDescriptor> kernels;
    const auto cores = sp_dispatch_cores();
    const char* nslot_env = std::getenv("MOE_HEAD_SPD_NSLOT");
    const char* g_env = std::getenv("MOE_HEAD_SPD_G");
    const uint32_t nslot = nslot_env != nullptr ? u32(std::atoi(nslot_env)) : 16u;
    const uint32_t group = g_env != nullptr ? u32(std::atoi(g_env)) : 4u;
    TT_FATAL(nslot % group == 0 && nslot >= 2 * group, "moe_head: SP dispatch: {} slots, groups of {}", nslot, group);
    for (uint32_t id = 0; id < 9; ++id) {  // (0 / 1 the ring, 2 / 3 the hand-over, 4 .. 8 the hub's counts)
        program_descriptor.semaphores.push_back(
            SemaphoreDescriptor{.id = id, .core_ranges = cells(cores), .initial_value = 0});
    }
    // (MOE_HEAD_SP_LINKS: 2 both links, the link-0 ports handing their link to the watcher's routing exchange; 1 link 1)
    const char* links_env = std::getenv("MOE_HEAD_SP_LINKS");
    const uint32_t num_links = links_env != nullptr ? u32(std::atoi(links_env)) : 2u;
    const auto& xbuf = buffers[SOURCE_DISPATCH_BUFFER];
    const auto& route = buffers[SOURCE_ROUTE];
    const uint32_t row_bytes = u32(xbuf->aligned_page_size());
    const uint32_t s_all = model.tokens_per_chip_all_blocks, s_block = model.tokens_per_chip;
    const uint32_t packet = std::min<uint32_t>(row_bytes, model.payload) / 16 * 16;
    const CoreCoord watcher = model.virtual_core(model.watcher);
    const CoreCoord hub_core = model.virtual_core(cores[0]);
    // (a block's rows-ready count: every engine core with prep units signals once a chunk)
    uint32_t prep_cores = 0;
    for (uint32_t x = 0; x < sizing.engine_columns; ++x) {
        for (uint32_t y = 0; y < sizing.engine_rows; ++y) {
            prep_cores += prep_units(x, y).empty() ? 0 : 1;
        }
    }
    TT_FATAL(
        model.tokens_per_chip % (32 * sizing.row_chunks) == 0,
        "moe_head: SP dispatch: {} tokens a chip a block in {} chunks of whole tiles",
        model.tokens_per_chip,
        sizing.row_chunks);
    for (uint32_t port = 0; port < 5; ++port) {  // (4 ports, then the hub: role 2 on cores[0], no connection)
        const bool hub = port == 4;
        const uint32_t d = hub ? 0 : port / 2, link_index = hub ? 0 : port % 2;
        if (!hub && num_links == 1 && link_index == 0) {
            continue;
        }
        const int64_t step = d == 0 ? 1 : -1;  // (d 0: toward SP row r + 1)
        const Coord peer{u32(positive_modulo(int64_t(coord.first) + step, model.mesh_rows)), coord.second};
        const auto links = tt::tt_fabric::get_forwarding_link_indices(*model.mesh, model.node(coord), model.node(peer));
        TT_FATAL(links.size() > link_index, "moe_head: SP dispatch: no link {} toward the SP neighbour", link_index);
        const uint32_t link = links[link_index];
        const CoreCoord core = hub ? cores[0] : cores[1 + port];
        // (a link-0 port whose direction a watcher kernel's routing exchange sends in: one hand-over a block)
        uint32_t handovers = 0, ack_index = 0;
        if (!hub && link_index == 0) {
            for (uint32_t k = 0; k < y_keys.size() && k < 2; ++k) {
                if ((y_keys[k].direction_code == 2) == (d == 0) && y_remote(y_keys[k]) > 0) {
                    handovers = 1;
                    ack_index = k;
                }
            }
        }
        for (uint32_t role = hub ? 2 : 0; role < (hub ? 3 : 2); ++role) {
            auto k = kernel(
                "dataflow/sp_dispatch_port.cpp",
                cells({core}),
                role != 1 ? data_movement(DataMovementProcessor::RISCV_1, NOC::NOC_0)
                          : data_movement(DataMovementProcessor::RISCV_0, NOC::NOC_1));
            if (spd_prep_sub()) {
                define(k, "SPD_PREP_SUB", "1");
            }
            if (const char* far = std::getenv("MOE_HEAD_SPD_D2_PLUS"); far != nullptr && far[0] != 0) {
                define(k, "SPD_D2_PLUS", integer_literal(u32(std::atoi(far))));  // (LAB: (+)'s far items, of 16)
            }
            if (const char* share = std::getenv("MOE_HEAD_SPD_L1_SHARE"); share != nullptr && share[0] != 0) {
                define(k, "SPD_L1_SHARE", integer_literal(u32(std::atoi(share))));  // (LAB: link 1's items, of 16)
                define(k, "SPD_TP_ITEMS", integer_literal(model.mesh_columns));
            }
            tt::tt_metal::TensorAccessorArgs(*xbuf).append_to(k.compile_time_args);
            const uint32_t route_offset = u32(k.compile_time_args.size());
            tt::tt_metal::TensorAccessorArgs(*route).append_to(k.compile_time_args);
            named_arg(k, "spd_role", role);
            named_arg(k, "spd_plus", d == 0);
            named_arg(k, "spd_s_all", s_all);
            named_arg(k, "spd_s_block", s_block);
            named_arg(k, "spd_tp", model.mesh_columns);
            named_arg(k, "spd_sp", model.mesh_rows);
            named_arg(k, "spd_row_bytes", row_bytes);
            named_arg(k, "spd_packet_bytes", packet);
            named_arg(k, "spd_nslot", nslot);
            named_arg(k, "spd_g", group);
            named_arg(k, "spd_route_page_bytes", u32(route->aligned_page_size()));
            named_arg(k, "spd_route_acc_offset", route_offset);
            named_arg(k, "spd_handover_expected", handovers);
            named_arg(k, "spd_links", num_links);
            named_arg(k, "spd_link", link_index);
            named_arg(k, "spd_real", sp_real());
            named_arg(k, "spd_is_hub", 0);
            named_arg(k, "spd_hub_x", u32(hub_core.x));
            named_arg(k, "spd_hub_y", u32(hub_core.y));
            named_arg(k, "spd_table_offset", sp_table_offset());
            named_arg(k, "spd_stage_offset", sp_table_offset() + 2 * model.mesh_columns * model.tokens_per_chip * 4 + 64);
            named_arg(k, "spd_rows_per_chunk", prep_cores);
            named_arg(k, "spd_chunks", sizing.row_chunks);
            named_arg(k, "spd_landings", 4 * num_links);  // (2 directions x links x the 2 chips behind)
            Args args = {source_arg(SOURCE_DISPATCH_BUFFER), source_arg(SOURCE_ROUTE), arena_base,
                         u32(model.node(coord).chip_id), u32(*model.node(coord).mesh_id), coord.first, coord.second,
                         u32(watcher.x), u32(watcher.y), word("yhello") + 16 * (1 + ack_index)};
            if (role == 1) {
                add(args, fabric_connection_args(peer, link, core));
            }
            set_runtime_args(k, core, args);
            push(kernels, k);
        }
    }
    return kernels;
}

}  // namespace ttnn::operations::experimental::moe_block::moe_head
