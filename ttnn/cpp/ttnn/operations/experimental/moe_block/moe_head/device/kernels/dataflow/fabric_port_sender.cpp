// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NCRISC sends packets on one fabric link and X direction using NoC 0.
// It drains the staging buffer into the neighbour's X shard and reduction zones,
// and sends latent rows to the destination's LATZ. Each group of X steps signals
// the neighbour's watcher. Router logits and routing packets use separate L1
// buffers. The sender forwards credits and re-arms the port for the next call.
// Note: in this op the reading side runs on BRISC (RISCV_0) and the sending side on NCRISC (RISCV_1), opposite to
//  tt-metal's Reader/Writer config convention, on purpose
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/paired_down.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
// (no public device-side fabric API: the packet headers, the fabric connection, the header pool, the routes)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/x_gather.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/latent_all_to_all.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/reduce_scatter.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/router_fabric_sends.hpp"

// Named compile-time args besides x_gather.hpp's (head_gather_program.cpp ChipProgram::gather): the router iterations
// (1: one) - the logits of every iteration and a "started" round each; and whether the logits go ahead of the x gather
namespace pair = moe_head_pair;
constexpr bool paired_down = get_named_compile_time_arg_val(pair::enabled) != 0;

namespace names = moe_head_named_args;
constexpr uint32_t router_logits_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr bool iterating = router_logits_iterations > 1;
constexpr bool buffered_logits = get_named_compile_time_arg_val(names::kBufferedLogits) != 0;
constexpr bool interleave_logits = get_named_compile_time_arg_val(names::kInterleaveLogits) != 0;
constexpr bool poll_before_relay = get_named_compile_time_arg_val(names::kPollBeforeRelay) != 0;

// The logits' end-to-end fence (head_gather_program.cpp ChipProgram::logits_block): my fence word, the "started"s my
// logits need (one an owner chip I send to), then the chips whose logits come to me through this port's direction and
// link
struct RouterLogitsFenceArgs {
    uint32_t fence_address;
    uint32_t fence_count;
    FabricStartedTargets started_targets;
};

// This kernel's runtime args (head_gather_program.cpp ChipProgram::gather, `args`), read once in kernel_main. Words [4
// .. 12] are 0 on a port without a peer (no neighbour in its direction).
struct FabricPortSenderArgs {
    const volatile tt_l1_ptr uint32_t* paired = nullptr;
    uint32_t x_own_address;  // [0] the matmul cores' x-own L1 (the neighbour's: the same address)
    uint32_t gather_link;    // [1] my fabric link
    uint32_t ready_address;  // [2] the "ready" fence word
    uint32_t wait_ready;     // [3] wait for my neighbour's "ready" (I have entries to send)
    uint32_t send_ready;     // [4] tell the neighbour's port facing me "ready" (it has entries to send)
    uint32_t facing_port_noc_x, facing_port_noc_y;  // [5], [6] the neighbour's port facing me
    uint16_t neighbour_mesh_id, neighbour_chip_id;  // [7], [8]
    uint32_t watcher_noc_x, watcher_noc_y;          // [9], [10] the neighbour's watcher core
    uint32_t watcher_counter_address;               // [11] my counter there
    uint32_t num_entries;                           // [12]
    XGatherEntries entries;                         // [13 ..] num_entries x 3 words
    XGatherDestinationTables destination_tables;    // then: the neighbour's (HeadModel::tables)
    ReduceScatterArgs reduce_scatter;               // then: reduce_scatter_block
    RouterLogitsStreamArgs logits;                  // then: port_block
    LatentAllToAllArgs latent_all_to_all;           // then: latent_block
    RouterLogitsFenceArgs logits_fence;             // then: logits_block
    RoutingExchangeSendArgs routing_exchange;       // then: send_block
    // then (a port with a peer only: else past the args - read only when the port sends) the fabric connection, in
    // place: its eth channel, teardown and buffer-index semaphores
    size_t fabric_connection_arg;      // where build_from_args reads the connection's args (runtime args)
    XGatherLiveChunkArgs live_chunks;  // (common args; a padded forward only: skip_padding_chunks)
};

FORCE_INLINE FabricPortSenderArgs read_fabric_port_sender_args() {
    FabricPortSenderArgs args;
    uint32_t arg_index = 0;
    args.x_own_address = moe_block_args::arg(arg_index++);
    args.gather_link = moe_block_args::arg(arg_index++);
    args.ready_address = moe_block_args::arg(arg_index++);
    args.wait_ready = moe_block_args::arg(arg_index++);
    args.send_ready = moe_block_args::arg(arg_index++);
    args.facing_port_noc_x = moe_block_args::arg(arg_index++);
    args.facing_port_noc_y = moe_block_args::arg(arg_index++);
    args.neighbour_mesh_id = moe_block_args::arg(arg_index++);
    args.neighbour_chip_id = moe_block_args::arg(arg_index++);
    args.watcher_noc_x = moe_block_args::arg(arg_index++);
    args.watcher_noc_y = moe_block_args::arg(arg_index++);
    args.watcher_counter_address = moe_block_args::arg(arg_index++);
    args.num_entries = moe_block_args::arg(arg_index++);
    args.entries.words = moe_block_args::arg_pointer(arg_index);
    arg_index += 3 * args.num_entries;
    args.destination_tables.words = moe_block_args::arg_pointer(arg_index);
    arg_index += XGatherDestinationTables::num_words;
    if constexpr (paired_down) {
        // Peer port coordinates, direction and the strips for the second hop.
        args.paired = moe_block_args::arg_pointer(arg_index);
        arg_index += 3 + pair::owners;
    }
    args.reduce_scatter = read_reduce_scatter_args(arg_index);
    args.logits = read_router_logits_stream_args(arg_index);
    args.latent_all_to_all = read_latent_all_to_all_args(arg_index);
    args.logits_fence.fence_address = moe_block_args::arg(arg_index++);
    args.logits_fence.fence_count = moe_block_args::arg(arg_index++);
    args.logits_fence.started_targets.count = moe_block_args::arg(arg_index++);
    args.logits_fence.started_targets.words = moe_block_args::arg_pointer(arg_index);
    arg_index += 2 * args.logits_fence.started_targets.count;
    args.routing_exchange = read_routing_exchange_send_args(arg_index);
    // (the fabric connection's args: runtime args - kept from the block, from index 0; their eth channel differs by
    // chip, a per-device runtime arg)
    args.fabric_connection_arg = moe_block_args::kEnabled ? 0 : arg_index;
    arg_index += 3;
    if constexpr (skip_padding_chunks) {
        args.live_chunks = read_x_gather_live_chunk_args();
    }
    return args;
}

// One sender owns the link for this launch. Keep its producer cursor and the
// fixed routes across row blocks. A port with no work never opens a connection.
struct FabricPort {
    using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
    static constexpr uint32_t max_latent_destinations = moe_head_port_headers::kMaxLatentDestinations;
    WorkerToFabricEdmSender connection;
    Header packet_headers[packets_per_group + 1 + max_latent_destinations];
    Header routing_exchange_header, logits_header, latent_started_header;
    bool active = false;

    void open(const FabricPortSenderArgs& args) {
        if (active) {
            return;
        }
        size_t fabric_arg = args.fabric_connection_arg;
        connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
        connection.open_start();
        PacketHeaderPool::reset();
        // Reserve the group and one blocking header for the neighbour. Latent
        // data has a fixed route per destination. Control traffic reroutes its
        // own headers on each send.
        static_assert(
            MEM_PACKET_HEADER_POOL_SIZE / MaxDMProcessorsPerCoreType / PACKET_HEADER_MAX_SIZE ==
                moe_head_port_headers::kHeadersPerRisc,
            "moe_head_port_headers::kHeadersPerRisc must be the packet header pool's per-RISC capacity");
        static_assert(
            packets_per_group + moe_head_port_headers::headers_besides_group(0) <=
                moe_head_port_headers::kHeadersPerRisc,
            "the port's packet group must leave its other headers");
        for (uint32_t header = 0; header <= packets_per_group; ++header) {
            packet_headers[header] = PacketHeaderPool::allocate_header();
            (void)fabric_set_unicast_route(packet_headers[header], args.neighbour_chip_id, args.neighbour_mesh_id);
        }
        routing_exchange_header = PacketHeaderPool::allocate_header();
        logits_header = PacketHeaderPool::allocate_header();
        const auto& latent = args.latent_all_to_all;
        for (uint32_t unit = 0; unit < latent.num_units && unit < max_latent_destinations; ++unit) {
            const LatentAllToAllUnit target = latent.unit(unit);
            auto& header = packet_headers[packets_per_group + 1 + unit];
            header = PacketHeaderPool::allocate_header();
            (void)fabric_set_unicast_route(header, target.chip_id(), static_cast<uint16_t>(target.mesh_id));
        }
        latent_started_header = latent.started_targets.count ? PacketHeaderPool::allocate_header() : nullptr;
        connection.open_finish();
        active = true;
    }
};

void process_row_block(uint32_t block, const FabricPortSenderArgs& args, FabricPort& port) {
    x_gather_find_live_chunks(args.live_chunks);  // (a padded forward: the row chunks up to the last with a real row)
    const ReduceScatterArgs& reduce_scatter = args.reduce_scatter;
    const LatentAllToAllArgs& latent = args.latent_all_to_all;
    const RouterLogitsFenceArgs& logits_fence = args.logits_fence;
    // (chunks: the zone credits - my zone-free word (my chip's cores, a chunk's arrivals from my peer read), the
    // signals a chunk; forwarded to the peer's port facing me (its zone-credit word): row_chunks - 1 a call)
    volatile tt_l1_ptr uint32_t* zone_free =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reduce_scatter.zone_free_address);
    const uint32_t zone_free_signals = reduce_scatter.zone_free_signals_per_chunk;
    const uint32_t zone_credits_expected =
        reduce_scatter.zone_credits_expected
            ? reduce_scatter.zone_credits_expected - (row_chunks - x_gather_num_live_chunks)
            : 0;  // (the credits a call expects: one a live chunk on)
    const uint32_t zone_credit_address = reduce_scatter.zone_credit_address;
    const uint32_t zone_credits_to_forward = zone_free_signals && row_chunks > 1 ? x_gather_num_live_chunks - 1 : 0;
    // (the router's buffers over this chip's arrival zones / LATZ: every matmul core counts its router phase over on
    // my "router done" word (router_done_count of them) - only then the peer's chunk 0 credit and the latent's
    // "started" go)
    volatile tt_l1_ptr uint32_t* router_done =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reduce_scatter.router_done_address);
    const uint32_t router_done_count = reduce_scatter.router_done_count();
    // (what waits for it: chunk 0's credit, "started")
    const bool router_done_gates_zone = reduce_scatter.router_done_gates_zone(),
               router_done_gates_latent = reduce_scatter.router_done_gates_latent();
    bool router_done_told = router_done_count == 0;
    uint32_t zone_credits_forwarded = 0;
    RouterLogitsStream<
        get_named_compile_time_arg_val(names::kLogitsPrefixTiles),
        paired_down,
        moe_head_owner::logits_prefix_parts(owner_down)>
        logits_stream{args.logits};
    // (the latent's end-to-end fence: my fence word, the "started" count my sends need (one a destination chip), then
    // the chips I tell "started" - their latent ports toward me)
    const FabricStartedTargets& latent_started_targets = latent.started_targets;
    // (the logits' end-to-end fence: my fence word, the "started" count my logits need (one an owner chip I send to),
    // then the chips whose logits come to me through this port's direction and link)
    const FabricStartedTargets& logits_started_targets = logits_fence.started_targets;
    volatile tt_l1_ptr uint32_t* logits_fence_word =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits_fence.fence_address);
    RoutingExchangeSend routing_exchange{args.routing_exchange};
    if (args.num_entries > 0 || args.send_ready || reduce_scatter.num_units > 0 || args.logits.num_units > 0 ||
        latent.num_units > 0 || latent_started_targets.count > 0 || logits_started_targets.count > 0 ||
        !routing_exchange.done || zone_credits_to_forward || (router_done_gates_zone && zone_free_signals)) {
        // All buffer credits and ready messages still belong to this block.
        // Only connection state and header storage survive the chip barrier.
        port.open(args);
        auto& connection = port.connection;
        auto& packet_headers = port.packet_headers;
        auto* blocking_header = packet_headers[packets_per_group];
        auto* logits_header = port.logits_header;
        auto* routing_exchange_header = port.routing_exchange_header;
        // a fabric atomic increment of the word at `noc_address` through `header`, flushed blocking
        auto send_increment = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint64_t noc_address) {
            header->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{noc_address, 1, true});
            connection.wait_for_empty_write_slot();
            connection.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
        };
        // "started": +1 on the fence word of every target's port, `header` re-routed to each target
        auto tell_started = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* header,
                                const FabricStartedTargets& targets,
                                uint32_t fence_address) {
            for (uint32_t i = 0; i < targets.count; ++i) {
                (void)fabric_set_unicast_route(header, targets.chip_id(i), targets.mesh_id(i));
                send_increment(header, get_noc_addr(targets.port_noc_x(i), targets.port_noc_y(i), fence_address));
            }
        };
        if (args.send_ready) {  // fence: I started this call - the neighbour's port facing me may write into my L1
            send_increment(
                blocking_header, get_noc_addr(args.facing_port_noc_x, args.facing_port_noc_y, args.ready_address));
        }
        // (every chip sending me latent may write my LATZ - its latent port's fence word)
        auto send_latent_started = [&]() {
            tell_started(port.latent_started_header, latent_started_targets, latent.fence_address);
        };
        if (!router_done_gates_latent) {
            send_latent_started();  // (I started this call: LATZ is free - no router buffers over it)
        }
        if (logits_started_targets.count > 0) {
            // (I started this call: every chip whose logits come to me through this port may write my router cores'
            // arrival zone - its logits port's fence word; my neighbour's ready only fences the first hop. The logits
            // header is free until the first logits packet: re-routed each)
            tell_started(logits_header, logits_started_targets, logits_fence.fence_address);
        }
        bool logits_owners_started = logits_fence.fence_count == 0;  // (every owner I send logits to started)
        // router iterations (iterating): the iteration whose logits I send, and the "started" rounds told past the
        // first - round k once my chip's router cores are all done with iteration k - 1 (their count on my iteration
        // word, + 16)
        uint32_t logits_iteration = 0, logits_started_rounds = 0;
        volatile tt_l1_ptr uint32_t* router_iterations_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.logits.iteration_word_address + 16);
        auto send_logits_started_rounds = [&]() {
            if (logits_started_rounds + 1 < router_logits_iterations && logits_started_targets.count > 0) {
                invalidate_l1_cache();
                if (*router_iterations_done >= args.logits.router_counts_per_iteration * (logits_started_rounds + 1)) {
                    noc_async_writes_flushed();  // (the logits header's last packet left: re-routed here)
                    tell_started(logits_header, logits_started_targets, logits_fence.fence_address);
                    logits_stream.forget_route();
                    ++logits_started_rounds;
                }
            } else if (logits_started_rounds + 1 < router_logits_iterations) {
                ++logits_started_rounds;  // (no chip sends me logits through this port)
            }
        };
        if (args.wait_ready) {
            DeviceZoneScopedN("SE-RDYWAIT");  // (its end: the neighbour's port started - launch skew + a hop)
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.ready_address), 1);
            noc_semaphore_inc(get_noc_addr(args.ready_address), 0u - 1u);
            noc_async_atomic_barrier();
        }
        const uint64_t watcher_address =
            get_noc_addr(args.watcher_noc_x, args.watcher_noc_y, args.watcher_counter_address);
        uint32_t next_header = 0, unflushed_packets = 0;
        // (every matmul core's router phase is over: the zones, LATZ free - also between the x gather's packets: the
        // upstream's chunk 0 reduce-scatter waits for it)
        auto poll_router_done = [&]() {
            if (!router_done_told && *router_done >= router_done_count) {
                if (router_done_gates_zone && zone_free_signals) {  // (chunk 0's credit)
                    send_increment(
                        blocking_header,
                        get_noc_addr(args.facing_port_noc_x, args.facing_port_noc_y, zone_credit_address));
                }
                if (router_done_gates_latent) {
                    send_latent_started();
                }
                router_done_told = true;
            }
        };
        // (my chip's cores read a chunk's zones: credit the peer's sends, a blocking header - the gather's fence /
        // watcher header, never in flight across this)
        auto poll_zone_free = [&]() {
            poll_router_done();
            if (router_done_told && zone_credits_forwarded < zone_credits_to_forward &&
                *zone_free >= (zone_credits_forwarded + 1) * zone_free_signals) {
                send_increment(
                    blocking_header, get_noc_addr(args.facing_port_noc_x, args.facing_port_noc_y, zone_credit_address));
                ++zone_credits_forwarded;
            }
        };
        // (what goes between the x gather's / the latent's / the reduce-scatter's packets: credits, logits, routing)
        auto poll_interleaved_sends = [&]() {
            poll_zone_free();
            if constexpr (iterating) {
                send_logits_started_rounds();
                if (!logits_owners_started) {
                    invalidate_l1_cache();
                    // (every owner I send to: its router cores free for iteration logits_iteration)
                    logits_owners_started = *logits_fence_word >= logits_fence.fence_count * (logits_iteration + 1);
                }
                if (logits_owners_started) {
                    logits_stream.poll(connection, logits_header, false);
                    // (iteration logits_iteration's sub-blocks all left: its slots are free)
                    if (logits_stream.done() && logits_iteration + 1 < router_logits_iterations) {
                        noc_async_writes_flushed();
                        if (!buffered_logits && args.logits.active()) {
                            noc_semaphore_inc(
                                get_noc_addr(
                                    moe_head_port_words::kNocXyX.get(args.logits.router_core_0_noc),
                                    moe_head_port_words::kNocXyY.get(args.logits.router_core_0_noc),
                                    args.logits.iteration_word_address),
                                1);
                        }
                        logits_stream.next_iteration();
                        ++logits_iteration;
                        logits_owners_started = logits_fence.fence_count == 0;
                    }
                }
            } else {
                if (!logits_owners_started) {
                    invalidate_l1_cache();
                    logits_owners_started = *logits_fence_word >= logits_fence.fence_count;
                }
                if (logits_owners_started) {
                    logits_stream.poll(connection, logits_header, false);
                }
            }
            routing_exchange.poll(connection, routing_exchange_header, false, ROUTING_EXCHANGE_MY_CHIP);
        };
        uint32_t packets_popped = 0;         // (as the stager's packets_pushed)
        uint32_t reduce_scatter_chunks = 0;  // (reduce-scatter chunks sent)
        for (uint32_t chunk = 0; chunk < x_gather_num_live_chunks; ++chunk) {
            for (uint32_t entry = 0; entry < args.num_entries; ++entry) {
                if constexpr (poll_before_relay) {
                    // The local shard has gone out. Send ready logits before the
                    // final relay so the router can score during the gather.
                    if (entry != 0 && entry + 1 == args.num_entries) {
                        poll_interleaved_sends();
                    }
                }
                // The neighbour consumes one remote segment immediately after
                // its own. Finish that local shard before polling for logits.
                // Other ports can send logits while the neighbour is busy.
                const bool send_local_x_first = buffered_logits && chunk == 0 && entry == 0 && args.num_entries > 1 &&
                                                args.destination_tables.first_remote_shard(args.entries.shard(entry));
                const uint32_t packets_per_chunk = args.entries.packets_per_chunk(entry);
                uint32_t packets_sent = 0;
                // A flushed increment on the last packet releases both the row and any relay.
                // An empty lane still contributes to the watcher's per-stream count.
                if (!packets_per_chunk) {
                    for (uint32_t group = 0; group < groups_per_shard; ++group) {
                        send_increment(blocking_header, watcher_address);
                    }
                    continue;
                }
                const uint32_t packets_per_release = packets_per_chunk / groups_per_shard;
                uint32_t next_release = packets_per_release;
                const auto real_row_tiles = x_gather_mask(chunk);  // (the chunk's real row tiles)
                x_gather_walk(
                    chunk,
                    args.entries.shard(entry),
                    args.entries.part(entry),
                    args.gather_link,
                    [&](uint32_t row_tile, uint32_t k_step, uint32_t, uint32_t step_tile, uint32_t packet_tiles) {
                        // (the polls between x packets once a packet group, and still while waiting for x - not before
                        // every packet: a K3 carve chunk sends 360 packets a port, K3 carve 5k ~35 us of moe_head)
                        const bool group_start = unflushed_packets == 0;
                        // (chunks: router done may come while the gather runs - the reduce-scatter of chunk 0 goes
                        // out after chunk 1's x; one chunk: after it - no blocking header between the x packets, it
                        // cost K3 640 ~3 us of gather)
                        if (group_start && row_chunks > 1 && !router_done_told) {
                            invalidate_l1_cache();
                            poll_router_done();
                        }
                        if (interleave_logits && !send_local_x_first) {
                            if (group_start) {
                                poll_interleaved_sends();  // Give ready logits priority between packet groups.
                            }
                            while (
                                !cb_pages_available_at_front(staging_cb, tiles_per_packet * (unflushed_packets + 1))) {
                                poll_interleaved_sends();
                            }
                        } else if (reduce_scatter_chunks > 0) {
                            // (a gather after a reduce-scatter: its x may wait on an upstream port whose
                            // reduce-scatter waits on router done - the go of my chip's router cores, which waits on
                            // my logits sends: polled while the x is not here, never between packets - the stager
                            // pushes whole groups, so this waits only when unflushed_packets == 0)
                            while (
                                !cb_pages_available_at_front(staging_cb, tiles_per_packet * (unflushed_packets + 1))) {
                                poll_interleaved_sends();
                            }
                        }
                        cb_wait_front(staging_cb, tiles_per_packet * (unflushed_packets + 1));
                        const uint32_t source_address = get_read_ptr(staging_cb) + unflushed_packets *
                                                                                       tiles_per_packet *
                                                                                       moe_block_tiles::kBf16TileBytes;
                        const bool carries_increment = ++packets_sent == next_release;
                        if (carries_increment) {
                            next_release += packets_per_release;
                            if constexpr (x_priority_rows) {
                                // Each link carries one row tile per assigned engine row.
                                // Keep two increments, now at the ends of the two row ranges.
                                if (args.entries.part(entry) &&
                                    packets_sent >= packets_per_chunk - 2 * packets_per_release) {
                                    constexpr uint32_t prefix_packets =
                                        2 * (x_priority_rows / gather_links) *
                                        ((k_step_tiles + tiles_per_packet - 1) / tiles_per_packet);
                                    next_release = packets_sent == packets_per_chunk - 2 * packets_per_release
                                                       ? packets_sent + prefix_packets
                                                       : packets_per_chunk;
                                }
                            }
                        }
                        if ((real_row_tiles >> (row_tile - chunk * chunk_row_tiles)) & 1) {
                            const XGatherDestination destination = args.destination_tables.destination(
                                args.x_own_address, chunk, row_tile, k_step, step_tile);
                            const uint64_t destination_noc_address =
                                get_noc_addr(destination.noc_x, destination.noc_y, destination.address);
                            volatile tt_l1_ptr PACKET_HEADER_TYPE* header = packet_headers[next_header];
                            next_header = next_header + 1 == packets_per_group ? 0 : next_header + 1;
                            if (carries_increment) {
                                header->to_noc_fused_unicast_write_atomic_inc(
                                    NocUnicastAtomicIncFusedCommandHeader{
                                        destination_noc_address, watcher_address, 1, true},
                                    packet_tiles * moe_block_tiles::kBf16TileBytes);
                            } else {
                                header->to_noc_unicast_write(
                                    NocUnicastCommandHeader{destination_noc_address},
                                    packet_tiles * moe_block_tiles::kBf16TileBytes);
                            }
                            connection.wait_for_empty_write_slot();
                            connection.send_current_slot_non_blocking(
                                source_address,
                                packet_tiles * moe_block_tiles::kBf16TileBytes,
                                reinterpret_cast<uint32_t>(header));
                        } else if (carries_increment) {  // (a padding row tile: no x - only the count its packets
                                                         // carry)
                            send_increment(blocking_header, watcher_address);
                        }
                        if (++unflushed_packets == packets_per_group || packets_sent == packets_per_chunk) {
                            noc_async_writes_flushed();
                            cb_pop_front(staging_cb, tiles_per_packet * packets_per_group);
                            unflushed_packets = 0;
                        }
                    });
            }
            const uint32_t reduce_scatter_target = paired_down ? 0 : reduce_scatter_chunks_after_gather(chunk);
            if (reduce_scatter_chunks < reduce_scatter_target) {
                poll_interleaved_sends();
                for (; reduce_scatter_chunks < reduce_scatter_target; ++reduce_scatter_chunks) {
                    if constexpr (owner_down) {
                        // Even headers stop at the neighbor. Odd headers deliver there
                        // and continue to the opposite rank on the same physical link.
                        // The opposite rank must receive half its rows from each side.
                        const uint32_t rank = latent.rank;
                        const auto* routing = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
                        const uint32_t x_map = routing->mesh_y_size;
                        const uint32_t peer = args.neighbour_chip_id % owner::ranks;
                        const bool east = peer == (rank + 1) % owner::ranks;
                        noc_async_writes_flushed();
                        for (uint32_t i = 1; i < packets_per_group; i += 2) {
                            auto header = packet_headers[i];
                            header->route_buffer[x_map + peer] =
                                Routing2DCodec::ACTION_LOCAL_DELIVER |
                                (east ? Routing2DCodec::ACTION_EAST : Routing2DCodec::ACTION_WEST);
                            header->route_buffer[x_map + (rank + 2) % owner::ranks] =
                                Routing2DCodec::ACTION_LOCAL_DELIVER;
                        }
                    }
                    latent_all_to_all_send(
                        args.destination_tables,
                        args.gather_link,
                        args.neighbour_chip_id,
                        latent,
                        connection,
                        packet_headers,
                        poll_interleaved_sends,
                        packets_popped,
                        reduce_scatter_chunks);
                    if constexpr (owner_down) {
                        noc_async_writes_flushed();
                        for (uint32_t i = 1; i < packets_per_group; i += 2) {
                            (void)fabric_set_unicast_route(
                                packet_headers[i], args.neighbour_chip_id, args.neighbour_mesh_id);
                        }
                    } else {
                        reduce_scatter_send(
                            reduce_scatter,
                            connection,
                            packet_headers,
                            poll_interleaved_sends,
                            packets_popped,
                            reduce_scatter_chunks);
                    }
                }
                if (chunk + 1 < x_gather_num_live_chunks && packets_popped % packets_per_group) {
                    // (more gather follows: the stager's padding to a whole group)
                    const uint32_t pad = packets_per_group - packets_popped % packets_per_group;
                    cb_wait_front(staging_cb, pad * tiles_per_packet);
                    cb_pop_front(staging_cb, pad * tiles_per_packet);
                    packets_popped += pad;
                }
            }
        }
        if constexpr (row_block::BLOCKS > 1) {
            if (packets_popped % packets_per_group) {  // (row blocks: the stager padded its last group - the next
                                                       // block's gather starts aligned)
                cb_wait_front(staging_cb, (packets_per_group - packets_popped % packets_per_group) * tiles_per_packet);
                cb_pop_front(staging_cb, (packets_per_group - packets_popped % packets_per_group) * tiles_per_packet);
            }
        }
        // (the chunks' credits still owed; the router-done credit / "started")
        while (zone_credits_forwarded < zone_credits_to_forward || !router_done_told) {
            invalidate_l1_cache();
            poll_interleaved_sends();
        }
        if constexpr (iterating) {
            // (every iteration's logits; every "started")
            while (logits_iteration + 1 < router_logits_iterations || !logits_stream.done() ||
                   logits_started_rounds + 1 < router_logits_iterations) {
                poll_interleaved_sends();
            }
        } else {
            if (logits_fence.fence_count) {
                noc_semaphore_wait_min(logits_fence_word, logits_fence.fence_count);
            }
            logits_stream.poll(connection, logits_header, true);  // (whatever is left of the logits)
        }
        if constexpr (paired_down) {
            const uint32_t x = args.paired[0], y = args.paired[1], forward = args.paired[2];
            const uint32_t direct = get_semaphore(pair::direct_ready), far = get_semaphore(pair::far_ready),
                           output = get_semaphore(pair::output_ready);
            const uint32_t bytes = pair::tile_bytes, base = args.x_own_address + pair::wire_offset;
            constexpr uint32_t group = packets_per_group;
            auto& headers = packet_headers;

            noc_async_writes_flushed();
            auto wait = [&](uint32_t a, uint32_t n) {
                auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
                while (*flag < n) {
                    invalidate_l1_cache();
                    poll_interleaved_sends();
                }
            };
            uint32_t slot = 0;
            auto send = [&](uint32_t src, uint32_t dst, uint32_t tiles, uint32_t event) {
                for (uint32_t i = 0; i < tiles; i += pair::packet_tiles) {
                    if (slot == group) {
                        noc_async_writes_flushed();
                        slot = 0;
                    }
                    auto* header = headers[slot++];
                    const uint32_t count = tiles - i < pair::packet_tiles ? tiles - i : pair::packet_tiles;
                    const auto target = get_noc_addr(x, y, base + (dst + i) * bytes);
                    if (i + count == tiles) {
                        header->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{target, get_noc_addr(x, y, event), 1, true},
                            count * bytes);
                    } else {
                        header->to_noc_unicast_write(NocUnicastCommandHeader{target}, count * bytes);
                    }
                    connection.wait_for_empty_write_slot();
                    connection.send_current_slot_non_blocking(
                        src + i * bytes, count * bytes, reinterpret_cast<uint32_t>(header));
                }
            };

            for (uint32_t j = 0; j < pair::rows; ++j) {
                wait(
                    get_semaphore(pair::send_hidden + j / pair::group_rows),
                    j == pair::rows - 1 ? 1 : pair::group_rows);
                send(base + j * pair::strip * bytes, pair::direct + j * pair::strip, pair::strip, direct);
            }

            for (uint32_t j = 0; j < pair::owners; ++j) {
                const uint32_t row = args.paired[3 + j];
                wait(direct, row + 1);
                send(base + (pair::direct + row * pair::strip) * bytes, pair::far + j * pair::strip, pair::strip, far);
            }

            for (uint32_t j = 0; j < pair::remote_rows(forward); ++j) {
                wait(get_semaphore(pair::send_output + j), pair::link_columns);
                for (uint32_t t = 0; t < pair::link_columns; t += pair::segment) {
                    send(
                        (args.x_own_address + pair::output_offset) + (j * pair::link_columns + t) * bytes,
                        pair::incoming + j * pair::link_columns + t,
                        pair::segment,
                        output);
                }
            }
            noc_async_writes_flushed();
        }
        routing_exchange.poll(connection, routing_exchange_header, true, ROUTING_EXCHANGE_MY_CHIP);  // (the routing)
        noc_async_writes_flushed();
        if (zone_credits_to_forward) {
            noc_semaphore_inc(
                get_noc_addr(reinterpret_cast<uint32_t>(zone_free)),
                0u - zone_credits_to_forward * zone_free_signals);  // (re-arm)
        }
        if (zone_credits_expected) {  // (every credit of the call came: they were waited for, the last before the
                                      // last chunk)
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zone_credit_address), zone_credits_expected);
            noc_semaphore_inc(get_noc_addr(zone_credit_address), 0u - zone_credits_expected);
        }
        logits_stream.rearm();
        if (latent.fence_count) {  // (re-arm: a next call's early "started" stays)
            noc_semaphore_inc(get_noc_addr(latent.fence_address), 0u - latent.fence_count);
        }
        // (a "started" a router iteration from each owner I send to)
        constexpr uint32_t logits_started_rounds_per_call = router_logits_iterations;
        if (logits_fence.fence_count) {  // (re-arm, as the latent's)
            noc_semaphore_inc(
                get_noc_addr(logits_fence.fence_address),
                0u - logits_fence.fence_count * logits_started_rounds_per_call);
        }
        noc_async_atomic_barrier();
    }
    // After the last send, overlap link teardown with the local counter resets.
    if (row_block::is_last() && port.active) {
        port.connection.close_start();
    }
    if constexpr (iterating) {
        // (re-arm: my chip's router cores counted every iteration but the last here - also on a port with nothing to
        // send)
        volatile tt_l1_ptr uint32_t* router_iterations_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.logits.iteration_word_address + 16);
        noc_semaphore_wait_min(
            router_iterations_done, args.logits.router_counts_per_iteration * (router_logits_iterations - 1));
        noc_semaphore_inc(
            get_noc_addr(args.logits.iteration_word_address + 16),
            0u - args.logits.router_counts_per_iteration * (router_logits_iterations - 1));
        noc_async_atomic_barrier();
    }
    if (router_done_count) {  // (re-arm: every matmul core counted its router phase here - also on a port with
                              // nothing to send)
        noc_semaphore_wait_min(router_done, router_done_count);
        noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(router_done)), 0u - router_done_count);
        noc_async_atomic_barrier();
    }
    if (row_block::is_last() && port.active) {
        port.connection.close_finish();
    }
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const FabricPortSenderArgs args = read_fabric_port_sender_args();
    FabricPort port;
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(block, args, port);
        row_block::end(block);
    }
}
