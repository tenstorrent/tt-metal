// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/fabric/inter_domain.hpp>

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <string>
#include <thread>

#include <enchantum/enchantum.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt_stl/assert.hpp>

#include "erisc_datamover_builder.hpp"
#include "fabric_builder_context.hpp"
#include "fabric_context.hpp"
#include "impl/context/metal_context.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_fabric::internal {

namespace {

using Clock = std::chrono::steady_clock;

tt::tt_metal::MetalContext& metal(const InterDomainPort& port) {
    return tt::tt_metal::MetalContext::instance(tt::tt_metal::ContextId{port.context});
}

const FabricContext& fabric_context(const InterDomainPort& port) {
    return metal(port).get_control_plane().get_fabric_context();
}

const FabricEriscDatamoverConfig& router_config(const InterDomainPort& port) {
    return fabric_context(port).get_builder_context().get_fabric_router_config();
}

tt_cxy_pair router_core(const InterDomainPort& port) {
    const auto& control_plane = fabric_context(port).get_control_plane();
    const ChipId chip = control_plane.get_physical_chip_id_from_fabric_node_id(port.node);
    return tt_cxy_pair(chip, fabric_context(port).get_cluster().get_virtual_eth_core_from_channel(chip, port.eth_chan));
}

void require_inter_domain(const FabricContext& fabric) {
    TT_FATAL(
        fabric.get_builder_context().get_fabric_router_config().inter_domain_ctrl_address != 0,
        "inter-domain fabric is off (TT_METAL_FABRIC_INTER_DOMAIN=1)");
}

uint64_t ctrl_addr(const InterDomainPort& port) {
    require_inter_domain(fabric_context(port));
    return router_config(port).inter_domain_ctrl_address;
}

// The router control block's layout, from the HAL (codegen schema: fabric_telemetry_msgs.h)
using ControlBlock = fabric_telemetry::InterDomainRouterControl;

const fabric_telemetry::Factory& control_layout(const InterDomainPort& port) {
    return fabric_context(port).get_hal().get_fabric_telemetry_factory(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
}

size_t control_offset(const InterDomainPort& port, ControlBlock::Field field) {
    return control_layout(port).offset_of<ControlBlock>(field);
}

void write_and_flush(const tt::Cluster& cluster, const void* data, uint32_t size, tt_cxy_pair core, uint64_t addr) {
    cluster.write_core(data, size, core, addr);
    cluster.l1_barrier(core.chip, {tt::tt_metal::CoreCoord(core.x, core.y)});
}

void write_words(const InterDomainPort& port, size_t offset, std::initializer_list<uint32_t> words) {
    write_and_flush(
        fabric_context(port).get_cluster(),
        words.begin(),
        static_cast<uint32_t>(words.size() * sizeof(uint32_t)),
        router_core(port),
        ctrl_addr(port) + offset);
}

// The router owning a plane that splits onto aux router `port` (scenario 3): its splits on or off.
void set_split(const InterDomainPort& port, bool enabled) {
    if (!port.split_owner_chan) {
        return;
    }
    InterDomainPort owner = port;
    owner.eth_chan = *port.split_owner_chan;
    write_words(owner, control_offset(owner, ControlBlock::Field::split_enabled), {enabled ? 1u : 0u});
    log_info(
        tt::LogFabric,
        "inter-domain: {} eth channel {} {} onto aux eth channel {}",
        port.node,
        owner.eth_chan,
        enabled ? "splits" : "stops splitting",
        port.eth_chan);
}

// Request numbering relies on a single host writer per port.
uint32_t send_command(const InterDomainPort& port, uint32_t replaced, InterDomainCommand command) {
    const uint32_t request = next_inter_domain_request(replaced, command);
    write_words(port, control_offset(port, ControlBlock::Field::command), {request});
    return request;
}

bool request_pending(const InterDomainRouterControl& c) {
    return inter_domain_request_pending(c.command, c.command_ack);
}

template <typename Done>
std::optional<InterDomainRouterControl> wait_for(const InterDomainPort& port, Clock::time_point deadline, Done done) {
    while (true) {
        const auto c = get_inter_domain_control(port);
        if (done(c)) {
            return c;
        }
        if (Clock::now() > deadline) {
            return std::nullopt;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// Whether `request` finished by `deadline` with the router in one of the states `settled` (any state if empty).
// A control block read can span a state transition. Callers that need the outcome must sample the state
// again after observing the acknowledgment.
bool wait_finished(
    const InterDomainPort& port,
    uint32_t request,
    Clock::time_point deadline,
    std::initializer_list<InterDomainState> settled) {
    return wait_for(
               port,
               deadline,
               [request, settled](const InterDomainRouterControl& c) {
                   return c.command_ack == request &&
                          (settled.size() == 0 || std::find(settled.begin(), settled.end(), c.state) != settled.end());
               })
        .has_value();
}

// The time a router takes to finish a request that waits on nothing but itself.
constexpr auto kRouterAnswer = std::chrono::seconds(5);

const RouterChannelLayout& layout_of(const InterDomainPort& port) {
    const auto* layout = fabric_context(port).get_builder_context().find_router_channel_layout(port.node, port.eth_chan);
    TT_FATAL(layout != nullptr, "inter-domain: no router on {} eth channel {}", port.node, port.eth_chan);
    return *layout;
}

// The peer increments this stream directly, so its ID must agree across both router layouts.
uint32_t vc2_packets_received_stream(const InterDomainPort& port) {
    // VC2 follows VC0 directly on routers without VC1, as in VC2_RECEIVER_CHANNEL.
    const uint32_t channel = layout_of(port).senders[1].empty() ? 1 : 2;
    const auto& streams = fabric_context(port).get_builder_context().get_stream_assignment(port.node.mesh_id);
    TT_FATAL(
        streams.has(StreamRole::RECEIVER_PKTS_SENT, channel, 0),
        "inter-domain: {} eth channel {}: no packets-received stream for VC2's receiver channel {}",
        port.node,
        port.eth_chan,
        channel);
    return streams.id(StreamRole::RECEIVER_PKTS_SENT, channel, 0);
}

uint32_t layout_fingerprint(const InterDomainPort& port) {
    const auto& config = router_config(port);
    uint32_t h = 2166136261u;
    for (const size_t v :
         {config.handshake_addr,
          config.inter_domain_ctrl_address,
          control_layout(port).size_of<ControlBlock>(),
          control_offset(port, ControlBlock::Field::command_ack),
          control_offset(port, ControlBlock::Field::peer_marker),
          control_offset(port, ControlBlock::Field::marker),
          control_offset(port, ControlBlock::Field::peer_flag_reserved),
          control_offset(port, ControlBlock::Field::peer_flag),
          // the peer's credit frames copy its receiver's counter block over this sender's
          config.to_sender_channel_remote_ack_counters_base_addr,
          config.to_sender_channel_remote_completion_counters_base_addr,
          config.receiver_channel_remote_ack_counters_base_addr,
          config.receiver_channel_remote_completion_counters_base_addr,
          size_t{vc2_packets_received_stream(port)},
          // the receiver indexes its per-sender-channel credit arrays (NUM_SENDER_CHANNELS) by the peer's channel id
          config.num_used_sender_channels,
          // a VC2 route spans the larger domain's grid: both ends size their headers alike
          fabric_context(port).get_fabric_packet_header_size_bytes()}) {
        h = (h ^ static_cast<uint32_t>(v)) * 16777619u;
    }
    return h;
}

bool wave_pending(const InterDomainPort& port, const InterDomainRouterControl& c) {
    TT_FATAL(
        c.marker_target == 0 || c.marker_count <= c.marker_target,
        "inter-domain: {} eth channel {}: {} drain markers counted, more than its target {}",
        port.node,
        port.eth_chan,
        c.marker_count,
        c.marker_target);
    return c.marker_target != 0 && c.marker_count < c.marker_target;
}

// A complete wave whose drop counters the host has not recorded: its markers came after the cleanup stopped waiting.
bool wave_unrecorded(const InterDomainPort& port, const InterDomainRouterControl& c) {
    return c.marker_target != 0 && !wave_pending(port, c) && c.wave_drops_recorded == 0;
}

bool drops_moved_since_confirmed(const InterDomainPort& port, const InterDomainRouterControl& c) {
    return c.marker_target != 0 && !wave_pending(port, c) &&
           (c.sender_drained_packets != c.confirmed_sender_drained_packets ||
            c.drained_packets != c.confirmed_drained_packets);
}

// The wave line goes first: a stale recorded word left by an interrupted call costs the new wave a restart, while a
// cleared word over the old complete wave would let a retry confirm it.
void write_wave(const InterDomainPort& port, uint32_t count, uint32_t target) {
    write_words(port, control_offset(port, ControlBlock::Field::marker_count), {count, target, 0, 0});
    write_words(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), {0});
}

bool drained(const InterDomainRouterControl& c) { return !request_pending(c) && c.state == InterDomainState::DRAIN; }

const FabricContext& inter_domain_fabric(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto& fabric = tt::tt_metal::MetalContext::instance(mesh_device.impl().get_context_id())
                             .get_control_plane()
                             .get_fabric_context();
    require_inter_domain(fabric);
    return fabric;
}

tt_cxy_pair handler_core(const FabricContext& fabric, const InterDomainRequestHandler& handler) {
    TT_FATAL(
        handler.table_addr % 16 == 0,
        "inter-domain: request handler on {} core {}: exit table address {:#x} is not 16-byte aligned",
        handler.node,
        handler.virtual_core.str(),
        handler.table_addr);
    return tt_cxy_pair(
        fabric.get_control_plane().get_physical_chip_id_from_fabric_node_id(handler.node), handler.virtual_core);
}

InterDomainExitTable read_exit_table(const FabricContext& fabric, const InterDomainRequestHandler& handler) {
    InterDomainExitTable table{};
    fabric.get_cluster().read_core(&table, sizeof(table), handler_core(fabric, handler), handler.table_addr);
    return table;
}

// The table word at byte `offset`, written and flushed.
void write_exit_table_word(
    const FabricContext& fabric, const InterDomainRequestHandler& handler, size_t offset, uint32_t value) {
    write_and_flush(
        fabric.get_cluster(), &value, sizeof(value), handler_core(fabric, handler), handler.table_addr + offset);
}

size_t exit_entry_offset(size_t entry, size_t field) {
    return offsetof(InterDomainExitTable, entries) + entry * sizeof(InterDomainExitEntry) + field;
}

}  // namespace

std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto context = mesh_device.impl().get_context_id();
    auto ports = tt::tt_metal::MetalContext::instance(context)
                     .get_control_plane()
                     .get_fabric_context()
                     .get_builder_context()
                     .get_inter_domain_ports();
    for (auto& port : ports) {
        port.context = context.get();
    }
    return ports;
}

uint64_t get_inter_domain_port_asic(const InterDomainPort& port) {
    return *fabric_context(port).get_control_plane().get_asic_id_from_fabric_node_id(port.node);
}

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id) {
    const auto& vc2_rx = layout_of(port).receivers[2].at(0);
    return InterDomainMetadata{
        .domain_id = domain_id,
        .vc2_receiver_channel_addr = vc2_rx.base_address,
        .vc2_receiver_channel_slots = vc2_rx.num_slots,
        .max_packet_size_bytes = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes),
        .layout_fingerprint = layout_fingerprint(port)};
}

InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port) {
    const size_t size = control_layout(port).size_of<ControlBlock>();
    TT_FATAL(
        size == sizeof(InterDomainRouterControl),
        "inter-domain: the HAL's control block is {} bytes, the router's {}",
        size,
        sizeof(InterDomainRouterControl));
    InterDomainRouterControl c{};
    fabric_context(port).get_cluster().read_core(&c, sizeof(c), router_core(port), ctrl_addr(port));
    return c;
}

void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout) {
    TT_FATAL(
        port.has_router,
        "inter-domain: {} eth channel {} has no router ({}), can't connect over it",
        port.node,
        port.eth_chan,
        port.link_trained ? "Z isn't supported yet"
                          : "its link is down, with no live link on its side to relay through");
    TT_FATAL(
        port.link_trained,
        "inter-domain: {} eth channel {}'s link is down: its router relays through another plane's, connect that one",
        port.node,
        port.eth_chan);
    TT_FATAL(
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: {} eth channel {}: connect timeout {} ms is not in 1..{} ms",
        port.node,
        port.eth_chan,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
    TT_FATAL(
        peer.layout_fingerprint == layout_fingerprint(port),
        "inter-domain: {} eth channel {}: domain {}'s router L1 layout differs from this one's",
        port.node,
        port.eth_chan,
        peer.domain_id);
    const auto before = get_inter_domain_control(port);
    TT_FATAL(
        before.state == InterDomainState::DRAIN,
        "inter-domain: {} eth channel {} is {}, not DRAIN",
        port.node,
        port.eth_chan,
        enchantum::to_string(before.state));
    TT_FATAL(
        !request_pending(before),
        "inter-domain: {} eth channel {} has an unfinished request {:#x} (finished {:#x})",
        port.node,
        port.eth_chan,
        before.command,
        before.command_ack);
    TT_FATAL(
        !wave_pending(port, before),
        "inter-domain: {} eth channel {}: its drain towards domain {} is not confirmed ({} of {} markers)",
        port.node,
        port.eth_chan,
        before.peer_domain_id,
        before.marker_count,
        before.marker_target);
    TT_FATAL(
        !wave_unrecorded(port, before),
        "inter-domain: {} eth channel {}: its drain towards domain {} is not confirmed ({} of {} markers, drop "
        "counters not recorded: run the cleanup again)",
        port.node,
        port.eth_chan,
        before.peer_domain_id,
        before.marker_count,
        before.marker_target);
    TT_FATAL(
        !drops_moved_since_confirmed(port, before),
        "inter-domain: {} eth channel {} dropped packets after its drain was confirmed: sender {} (confirmed {}), "
        "receiver {} (confirmed {})",
        port.node,
        port.eth_chan,
        before.sender_drained_packets,
        before.confirmed_sender_drained_packets,
        before.drained_packets,
        before.confirmed_drained_packets);

    static_assert(
        offsetof(InterDomainRouterControl, peer_max_packet_size_bytes) ==
        offsetof(InterDomainRouterControl, local_domain_id) + 4 * sizeof(uint32_t));
    write_words(
        port,
        control_offset(port, ControlBlock::Field::local_domain_id),
        {domain_id,
         peer.domain_id,
         peer.vc2_receiver_channel_addr,
         peer.vc2_receiver_channel_slots,
         peer.max_packet_size_bytes});
    const uint32_t request = send_command(port, before.command, InterDomainCommand::CONNECT);

    const bool aborted = !wait_finished(port, request, Clock::now() + timeout, {});
    if (aborted) {
        const uint32_t abort = send_command(port, request, InterDomainCommand::ABORT);
        if (!wait_finished(port, abort, Clock::now() + kRouterAnswer, {})) {
            const auto now = get_inter_domain_control(port);
            TT_THROW(
                "inter-domain: {} eth channel {}: router did not answer: connect {:#x} and abort {:#x} unfinished "
                "(finished {:#x}), state {}",
                port.node,
                port.eth_chan,
                request,
                abort,
                now.command_ack,
                enchantum::to_string(now.state));
        }
    }
    const auto c = get_inter_domain_control(port);
    if (c.state != InterDomainState::SERVICE_TRAFFIC) {
        TT_FATAL(
            c.state == InterDomainState::DRAIN,
            "inter-domain: {} eth channel {}: connect to domain {} left the router in {}",
            port.node,
            port.eth_chan,
            peer.domain_id,
            enchantum::to_string(c.state));
        write_words(port, control_offset(port, ControlBlock::Field::peer_domain_id), {before.peer_domain_id});
        TT_THROW(
            "inter-domain: {} eth channel {}: {}",
            port.node,
            port.eth_chan,
            aborted
                ? fmt::format("no peer within {} ms", timeout.count())
                : fmt::format("connect to domain {} failed (peer metadata doesn't match this router)", peer.domain_id));
    }
    if (before.marker_target != 0) {
        write_wave(port, 0, 0);
    }
    log_info(
        tt::LogFabric,
        "inter-domain: {} eth channel {} connected, domain {} -> {}",
        port.node,
        port.eth_chan,
        domain_id,
        peer.domain_id);
    // splits onto an aux router run while it is connected: the peer's end forwards them on its plane, or (an aux router
    // there too) relays them into its own owner's receive relay (scenario 4)
    set_split(port, true);
}

void disconnect_inter_domain(const InterDomainPort& port, std::chrono::milliseconds timeout) {
    TT_FATAL(
        port.has_router && port.link_trained,
        "inter-domain: {} eth channel {} has no connectable router (its link is down or it has none)",
        port.node,
        port.eth_chan);
    TT_FATAL(
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: {} eth channel {}: disconnect timeout {} ms is not in 1..{} ms",
        port.node,
        port.eth_chan,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
    set_split(port, false);
    const auto c = get_inter_domain_control(port);
    if (drained(c)) {
        return;
    }
    write_words(
        port,
        control_offset(port, ControlBlock::Field::disconnect_timeout_ms),
        {static_cast<uint32_t>(timeout.count())});
    const uint32_t request = send_command(port, c.command, InterDomainCommand::DISCONNECT);
    if (!wait_finished(
            port,
            request,
            Clock::now() + timeout + kRouterAnswer,
            {InterDomainState::DRAIN, InterDomainState::NOTIFY_HOST})) {
        const auto now = get_inter_domain_control(port);
        TT_THROW(
            "inter-domain: {} eth channel {}: router did not answer: disconnect {:#x} unfinished (finished {:#x}) {} "
            "s after its {} ms timeout, state {}",
            port.node,
            port.eth_chan,
            request,
            now.command_ack,
            kRouterAnswer.count(),
            timeout.count(),
            enchantum::to_string(now.state));
    }
    const auto now = get_inter_domain_control(port);
    if (now.state != InterDomainState::DRAIN) {
        TT_FATAL(
            now.state == InterDomainState::NOTIFY_HOST,
            "inter-domain: {} eth channel {}: disconnect left the router in {}",
            port.node,
            port.eth_chan,
            enchantum::to_string(now.state));
        TT_THROW(
            "inter-domain: {} eth channel {}: no disconnect marker from the peer: the router timed out waiting and is "
            "in NOTIFY_HOST until force_disconnect_inter_domain_peer resets it",
            port.node,
            port.eth_chan);
    }
}

std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout,
    std::span<const InterDomainRequestHandler> handlers) {
    TT_FATAL(
        mesh_device.is_parent_mesh(),
        "inter-domain: drain towards domain {} needs a root mesh device, not a submesh of {} chips; nothing was "
        "changed",
        peer_domain_id,
        mesh_device.num_devices());
    TT_FATAL(
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: drain towards domain {}: timeout {} ms is not in 1..{} ms; nothing was changed",
        peer_domain_id,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
    if (!handlers.empty()) {
        stop_inter_domain_requests(mesh_device, peer_domain_id, handlers);
    }
    // The exit chip contributes the initial count because the host writes the whole line. Other chips must
    // contribute only after initialization.
    const auto target = static_cast<uint32_t>(mesh_device.num_devices());
    std::vector<InterDomainPort> wave;
    for (const auto& port : get_inter_domain_ports(mesh_device)) {
        if (!port.has_router || !port.link_trained) {
            continue;
        }
        const auto c = get_inter_domain_control(port);
        if (c.peer_domain_id != peer_domain_id) {
            continue;
        }
        const bool pending = wave_pending(port, c);
        const bool unrecorded = wave_unrecorded(port, c);
        if (drained(c) && !pending && !unrecorded && !drops_moved_since_confirmed(port, c)) {
            continue;
        }
        set_split(port, false);
        if (!pending && !unrecorded) {
            if (drops_moved_since_confirmed(port, c)) {
                log_info(
                    tt::LogFabric,
                    "inter-domain: {} eth channel {}: drain towards domain {}: its wave is complete ({} of {} markers) "
                    "but drops moved since it was confirmed (sender {}, confirmed {}; receiver {}, confirmed {}): a "
                    "new wave starts",
                    port.node,
                    port.eth_chan,
                    peer_domain_id,
                    c.marker_count,
                    c.marker_target,
                    c.sender_drained_packets,
                    c.confirmed_sender_drained_packets,
                    c.drained_packets,
                    c.confirmed_drained_packets);
            }
            write_wave(port, 1, target);
        }
        if (!drained(c)) {
            const uint32_t request = send_command(port, c.command, InterDomainCommand::FORCE_DISCONNECT);
            TT_FATAL(
                wait_finished(port, request, Clock::now() + timeout, {InterDomainState::DRAIN}),
                "inter-domain: {} eth channel {}: forced router did not go back to DRAIN within {} ms",
                port.node,
                port.eth_chan,
                timeout.count());
        }
        wave.push_back(port);
    }

    const auto deadline = Clock::now() + timeout;
    std::string missing;
    for (const auto& port : wave) {
        const auto c =
            wait_for(port, deadline, [&](const InterDomainRouterControl& ctrl) { return !wave_pending(port, ctrl); });
        if (!c) {
            const auto now = get_inter_domain_control(port);
            missing += fmt::format(
                " {} eth channel {} ({} of {} markers);", port.node, port.eth_chan, now.marker_count, now.marker_target);
            continue;
        }
        // The read that saw the wave complete read the drop counters before marker_count, so they are read again.
        const auto now = get_inter_domain_control(port);
        // The counters go before the word, so an interrupted call leaves the wave for a retry to record.
        write_words(
            port,
            control_offset(port, ControlBlock::Field::confirmed_sender_drained_packets),
            {now.sender_drained_packets, now.drained_packets});
        write_words(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), {1});
    }
    if (!missing.empty()) {
        TT_THROW(
            "inter-domain: drain towards domain {} not confirmed within {} ms, routers left in DRAIN:{}",
            peer_domain_id,
            timeout.count(),
            missing);
    }
    return wave;
}

InterDomainExitTable get_inter_domain_exit_table(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, const InterDomainRequestHandler& handler) {
    return read_exit_table(inter_domain_fabric(mesh_device), handler);
}

void set_inter_domain_exit(const InterDomainPort& port, std::span<const InterDomainRequestHandler> handlers) {
    TT_FATAL(
        port.has_router && port.link_trained,
        "inter-domain: {} eth channel {} has no connectable router (its link is down or it has none)",
        port.node,
        port.eth_chan);
    const auto c = get_inter_domain_control(port);
    TT_FATAL(
        c.state == InterDomainState::SERVICE_TRAFFIC && !request_pending(c),
        "inter-domain: {} eth channel {} is {} with request {:#x} (finished {:#x}), not in service with no request "
        "unfinished",
        port.node,
        port.eth_chan,
        enchantum::to_string(c.state),
        c.command,
        c.command_ack);
    const auto& fabric = fabric_context(port);
    TT_FATAL(
        port.node.chip_id <= 0xFF && *port.node.mesh_id <= 0xFFFF,
        "inter-domain: {} eth channel {}: chip {} or mesh {} does not fit an exit word",
        port.node,
        port.eth_chan,
        port.node.chip_id,
        *port.node.mesh_id);
    const uint32_t action = 1u << fabric.get_control_plane().routing_direction_to_eth_direction(port.direction);
    const uint32_t exit = inter_domain_exit_word(*port.node.mesh_id, port.node.chip_id, action);
    const uint32_t domain = c.peer_domain_id;

    // Every table is read and given an entry before any is written.
    std::vector<size_t> picks;  // each handler's entry: the one holding the domain, else the first free one
    std::vector<std::vector<size_t>> closes;  // each handler's other open entries whose exit is `port`
    for (const auto& handler : handlers) {
        const auto table = read_exit_table(fabric, handler);
        std::optional<size_t> pick;
        for (size_t i = 0; i < INTER_DOMAIN_EXIT_ENTRIES && !pick; ++i) {
            if (table.entries[i].domain_id == domain) {
                pick = i;
            }
        }
        for (size_t i = 0; i < INTER_DOMAIN_EXIT_ENTRIES && !pick; ++i) {
            if (!inter_domain_exit_open(table.entries[i].exit)) {
                pick = i;
            }
        }
        TT_FATAL(
            pick.has_value(),
            "inter-domain: request handler on {} core {}: no free exit entry for domain {} ({} entries)",
            handler.node,
            handler.virtual_core.str(),
            domain,
            INTER_DOMAIN_EXIT_ENTRIES);
        picks.push_back(*pick);
        auto& names_port = closes.emplace_back();
        for (size_t i = 0; i < INTER_DOMAIN_EXIT_ENTRIES; ++i) {
            if (i != *pick && table.entries[i].exit == exit) {
                names_port.push_back(i);
            }
        }
    }
    for (size_t k = 0; k < handlers.size(); ++k) {
        for (size_t i : closes[k]) {
            write_exit_table_word(fabric, handlers[k], exit_entry_offset(i, offsetof(InterDomainExitEntry, exit)), 0);
        }
        write_exit_table_word(
            fabric, handlers[k], exit_entry_offset(picks[k], offsetof(InterDomainExitEntry, domain_id)), domain);
        write_exit_table_word(
            fabric, handlers[k], exit_entry_offset(picks[k], offsetof(InterDomainExitEntry, exit)), exit);
    }
    log_info(
        tt::LogFabric,
        "inter-domain: {} eth channel {} opened as the exit toward domain {} on {} request handlers",
        port.node,
        port.eth_chan,
        domain,
        handlers.size());
}

void stop_inter_domain_requests(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::span<const InterDomainRequestHandler> handlers) {
    const auto& fabric = inter_domain_fabric(mesh_device);
    for (const auto& handler : handlers) {
        const auto table = read_exit_table(fabric, handler);
        for (size_t i = 0; i < INTER_DOMAIN_EXIT_ENTRIES; ++i) {
            if (table.entries[i].domain_id == peer_domain_id && inter_domain_exit_open(table.entries[i].exit)) {
                write_exit_table_word(fabric, handler, exit_entry_offset(i, offsetof(InterDomainExitEntry, exit)), 0);
            }
        }
    }
}

InterDomainDrainMarker get_inter_domain_drain_marker(const InterDomainPort& port) {
    TT_FATAL(port.has_router, "inter-domain: {} eth channel {} has no router", port.node, port.eth_chan);
    const auto core = router_core(port);
    const uint64_t ctrl = ctrl_addr(port);
    return InterDomainDrainMarker{
        .exit_node = port.node,
        .router_core = tt::tt_metal::CoreCoord(core.x, core.y),
        .payload_addr = static_cast<uint32_t>(ctrl + control_offset(port, ControlBlock::Field::marker_payload)),
        .count_addr = static_cast<uint32_t>(ctrl + control_offset(port, ControlBlock::Field::marker_count))};
}

void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args) {
    const auto& control_plane = fabric_context(port).get_control_plane();
    auto info = control_plane.get_router_connection_info(port.node, port.eth_chan, 0);
    info.edm_direction = control_plane.routing_direction_to_eth_direction(port.direction);
    const auto router = router_core(port);

    const auto& cluster = fabric_context(port).get_cluster();
    const auto worker =
        cluster.get_virtual_coordinate_from_logical_coordinates(router.chip, worker_core, CoreType::WORKER);
    const uint64_t table = metal(port).hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSIX_FABRIC_CONNECTIONS);
    write_and_flush(
        cluster,
        &info,
        sizeof(info),
        tt_cxy_pair(router.chip, worker),
        table + offsetof(tensix_fabric_connections_l1_info_t, read_only) + port.eth_chan * sizeof(info));

    const uint32_t teardown = tt::tt_metal::CreateSemaphore(program, {worker_core}, 0);
    const uint32_t buffer_index = tt::tt_metal::CreateSemaphore(program, {worker_core}, 0);
    append_worker_to_fabric_edm_sender_rt_args(port.eth_chan, teardown, buffer_index, rt_args);
}

}  // namespace tt::tt_fabric::internal
