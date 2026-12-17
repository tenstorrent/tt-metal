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
#include "impl/context/metal_env_impl.hpp"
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

uint64_t ctrl_addr(const InterDomainPort& port) {
    const auto addr = router_config(port).inter_domain_ctrl_address;
    TT_FATAL(addr != 0, "inter-domain fabric is off (TT_METAL_FABRIC_INTER_DOMAIN=1)");
    return addr;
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

void write_word(const InterDomainPort& port, size_t offset, uint32_t value) {
    write_and_flush(fabric_context(port).get_cluster(), &value, sizeof(value), router_core(port), ctrl_addr(port) + offset);
}

// The router owning a plane that splits onto aux router `port` (scenario 3): its splits on or off.
void set_split(const InterDomainPort& port, bool enabled) {
    if (!port.split_owner_chan) {
        return;
    }
    InterDomainPort owner = port;
    owner.eth_chan = *port.split_owner_chan;
    write_word(owner, control_offset(owner, ControlBlock::Field::split_enabled), enabled ? 1u : 0u);
    log_info(
        tt::LogFabric,
        "inter-domain: {} eth channel {} {} onto aux eth channel {}",
        port.node,
        owner.eth_chan,
        enabled ? "splits" : "stops splitting",
        port.eth_chan);
}

// Request numbering relies on a single host writer per port.
uint32_t send_command(const InterDomainPort& port, InterDomainCommand command, uint32_t previous_request) {
    const uint32_t request = next_inter_domain_request(previous_request, command);
    write_word(port, control_offset(port, ControlBlock::Field::command), request);
    return request;
}

bool request_pending(const InterDomainRouterControl& c) {
    return inter_domain_request_pending(c.command, c.command_ack);
}

template <typename Done>
std::optional<InterDomainRouterControl> wait_for(const InterDomainPort& port, Clock::time_point deadline, Done done) {
    while (true) {
        const auto control = get_inter_domain_control(port);
        if (done(control)) {
            return control;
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

constexpr auto kRouterAnswer = std::chrono::seconds(5);

// The peer increments this stream directly, so its ID must agree across both router layouts.
uint32_t vc2_packets_received_stream_id(const InterDomainPort& port) {
    // VC2 follows VC0 directly on routers without VC1, as in VC2_RECEIVER_CHANNEL.
    const auto& builder = fabric_context(port).get_builder_context();
    const uint32_t channel = builder.get_router_channel_layout(port.node, port.eth_chan).senders[1].empty() ? 1 : 2;
    const auto& streams = builder.get_stream_assignment(port.node.mesh_id);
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
         {config.inter_domain_ctrl_address,
          config.inter_domain_ctrl_size,
          control_offset(port, ControlBlock::Field::command_ack),
          control_offset(port, ControlBlock::Field::peer_marker),
          control_offset(port, ControlBlock::Field::peer_connection_id),
          control_offset(port, ControlBlock::Field::peer_mesh_id),
          control_offset(port, ControlBlock::Field::peer_device_id),
          control_offset(port, ControlBlock::Field::marker),
          control_offset(port, ControlBlock::Field::refused_packets),
          control_offset(port, ControlBlock::Field::oversized_drops),
          control_offset(port, ControlBlock::Field::peer_flag_reserved),
          control_offset(port, ControlBlock::Field::peer_flag),
          control_offset(port, ControlBlock::Field::invalid_source_fault),
          control_offset(port, ControlBlock::Field::connection_id),
          // the peer's credit frames copy its receiver's counter block over this sender's
          config.to_sender_channel_remote_ack_counters_base_addr,
          config.to_sender_channel_remote_completion_counters_base_addr,
          config.receiver_channel_remote_ack_counters_base_addr,
          config.receiver_channel_remote_completion_counters_base_addr,
          size_t{vc2_packets_received_stream_id(port)},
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
    write_word(port, control_offset(port, ControlBlock::Field::marker_count), count);
    write_word(port, control_offset(port, ControlBlock::Field::marker_target), target);
    write_word(port, control_offset(port, ControlBlock::Field::confirmed_sender_drained_packets), 0);
    write_word(port, control_offset(port, ControlBlock::Field::confirmed_drained_packets), 0);
    write_word(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), 0);
}

bool drained(const InterDomainRouterControl& c) { return !request_pending(c) && c.state == InterDomainState::DRAIN; }

// Logs the packets too large for the peer's slots that the router dropped since its last connect, if any.
void warn_oversized_drops(const InterDomainPort& port, uint32_t drops) {
    if (drops != 0) {
        log_warning(
            tt::LogFabric,
            "inter-domain: {} eth channel {}: dropped {} packets too large for the peer's slots (only unicast writes, "
            "fused with an atomic increment or not, are split)",
            port.node,
            port.eth_chan,
            drops);
    }
}

}  // namespace

std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto context = mesh_device.impl().get_context_id();
    const auto& fabric = mesh_device.impl().metal_env().get_control_plane().get_fabric_context();
    auto ports = fabric.get_builder_context().get_inter_domain_ports();
    for (auto& port : ports) {
        port.context = context.get();
    }
    return ports;
}

uint64_t get_inter_domain_port_asic(const InterDomainPort& port) {
    return *fabric_context(port).get_control_plane().get_asic_id_from_fabric_node_id(port.node);
}

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id) {
    const auto& builder = fabric_context(port).get_builder_context();
    const auto& vc2_rx = builder.get_router_channel_layout(port.node, port.eth_chan).receivers[2].at(0);
    return InterDomainMetadata{
        .domain_id = domain_id,
        .vc2_receiver_channel_addr = vc2_rx.base_address,
        .vc2_receiver_channel_slots = vc2_rx.num_slots,
        .max_packet_size_bytes = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes),
        .layout_fingerprint = layout_fingerprint(port)};
}

InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port) {
    const auto addr = ctrl_addr(port);
    const size_t size = router_config(port).inter_domain_ctrl_size;
    TT_FATAL(
        size == sizeof(InterDomainRouterControl),
        "inter-domain: the HAL's control block is {} bytes, the router's {}",
        size,
        sizeof(InterDomainRouterControl));
    InterDomainRouterControl control{};
    fabric_context(port).get_cluster().read_core(&control, sizeof(control), router_core(port), addr);
    return control;
}

uint32_t get_inter_domain_oversized_drops(const InterDomainPort& port) {
    return get_inter_domain_control(port).oversized_drops;
}

void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    uint32_t connection_id,
    std::chrono::milliseconds timeout) {
    TT_FATAL(
        connection_id != 0, "inter-domain: {} eth channel {}: connection ID must be nonzero", port.node, port.eth_chan);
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
    // the peer's slots may be smaller than this router's (its packets too large for one go as pieces) or larger
    const auto header_size = static_cast<uint32_t>(fabric_context(port).get_fabric_packet_header_size_bytes());
    const auto slot_size = static_cast<uint32_t>(router_config(port).channel_buffer_size_bytes);
    TT_FATAL(
        peer.max_packet_size_bytes > header_size && peer.max_packet_size_bytes % 16 == 0,
        "inter-domain: {} eth channel {}: domain {}'s packet size {} B isn't a multiple of 16 B over the {} B header",
        port.node,
        port.eth_chan,
        peer.domain_id,
        peer.max_packet_size_bytes,
        header_size);
    if (peer.max_packet_size_bytes < slot_size) {
        const uint32_t peer_payload = peer.max_packet_size_bytes - header_size;
        const uint32_t most_pieces = (slot_size - header_size + peer_payload - 1) / peer_payload;
        TT_FATAL(
            peer.vc2_receiver_channel_slots >= most_pieces,
            "inter-domain: {} eth channel {}: domain {}'s {} receiver slots of {} B can't take one {} B packet",
            port.node,
            port.eth_chan,
            peer.domain_id,
            peer.vc2_receiver_channel_slots,
            peer.max_packet_size_bytes,
            slot_size);
        // a router's piece ledger holds a packet's pieces - 1 in a byte, 0xFF marking a dropped packet
        TT_FATAL(
            most_pieces <= 255,
            "inter-domain: {} eth channel {}: one {} B packet would go as {} of domain {}'s {} B packets, over 255",
            port.node,
            port.eth_chan,
            slot_size,
            most_pieces,
            peer.domain_id,
            peer.max_packet_size_bytes);
        log_info(
            tt::LogFabric,
            "inter-domain: {} eth channel {}: domain {}'s packets are {} B, this domain's {} B: unicast writes over "
            "{} B of payload go as up to {} packets",
            port.node,
            port.eth_chan,
            peer.domain_id,
            peer.max_packet_size_bytes,
            slot_size,
            peer_payload,
            most_pieces);
    }

    write_word(port, control_offset(port, ControlBlock::Field::local_domain_id), domain_id);
    write_word(port, control_offset(port, ControlBlock::Field::peer_domain_id), peer.domain_id);
    write_word(port, control_offset(port, ControlBlock::Field::peer_vc2_receiver_addr), peer.vc2_receiver_channel_addr);
    write_word(port, control_offset(port, ControlBlock::Field::peer_vc2_receiver_slots), peer.vc2_receiver_channel_slots);
    write_word(port, control_offset(port, ControlBlock::Field::peer_max_packet_size_bytes), peer.max_packet_size_bytes);
    write_word(port, control_offset(port, ControlBlock::Field::connection_id), connection_id);
    const uint32_t request = send_command(port, InterDomainCommand::CONNECT, before.command);

    const bool aborted = !wait_finished(port, request, Clock::now() + timeout, {});
    if (aborted) {
        const uint32_t abort = send_command(port, InterDomainCommand::ABORT, request);
        if (!wait_finished(port, abort, Clock::now() + kRouterAnswer, {})) {
            const auto after = get_inter_domain_control(port);
            TT_THROW(
                "inter-domain: {} eth channel {}: router did not answer: connect {:#x} and abort {:#x} unfinished "
                "(finished {:#x}), state {}",
                port.node,
                port.eth_chan,
                request,
                abort,
                after.command_ack,
                enchantum::to_string(after.state));
        }
    }
    const auto after = get_inter_domain_control(port);
    if (after.state != InterDomainState::SERVICE_TRAFFIC) {
        TT_FATAL(
            after.state == InterDomainState::DRAIN,
            "inter-domain: {} eth channel {}: connect to domain {} left the router in {}",
            port.node,
            port.eth_chan,
            peer.domain_id,
            enchantum::to_string(after.state));
        write_word(port, control_offset(port, ControlBlock::Field::peer_domain_id), before.peer_domain_id);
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
    // nothing more splits onto it: what already did drains with the rest of its traffic
    set_split(port, false);
    const auto before = get_inter_domain_control(port);
    if (drained(before)) {
        warn_oversized_drops(port, before.oversized_drops);
        return;
    }
    write_word(
        port, control_offset(port, ControlBlock::Field::disconnect_timeout_ms), static_cast<uint32_t>(timeout.count()));
    const uint32_t request = send_command(port, InterDomainCommand::DISCONNECT, before.command);
    if (!wait_finished(
            port,
            request,
            Clock::now() + timeout + kRouterAnswer,
            {InterDomainState::DRAIN, InterDomainState::NOTIFY_HOST})) {
        const auto after = get_inter_domain_control(port);
        TT_THROW(
            "inter-domain: {} eth channel {}: router did not answer: disconnect {:#x} unfinished (finished {:#x}) {} "
            "s after its {} ms timeout, state {}",
            port.node,
            port.eth_chan,
            request,
            after.command_ack,
            kRouterAnswer.count(),
            timeout.count(),
            enchantum::to_string(after.state));
    }
    const auto after = get_inter_domain_control(port);
    if (after.state != InterDomainState::DRAIN) {
        TT_FATAL(
            after.state == InterDomainState::NOTIFY_HOST,
            "inter-domain: {} eth channel {}: disconnect left the router in {}",
            port.node,
            port.eth_chan,
            enchantum::to_string(after.state));
        TT_FATAL(
            after.invalid_source_fault == 0,
            "inter-domain: {} eth channel {}: invalid source channel {} from domain {}, router in NOTIFY_HOST "
            "until force_disconnect_inter_domain_peer resets it",
            port.node,
            port.eth_chan,
            after.invalid_source_fault,
            after.peer_domain_id);
        TT_THROW(
            "inter-domain: {} eth channel {}: no disconnect marker from the peer: the router timed out waiting and is "
            "in NOTIFY_HOST until force_disconnect_inter_domain_peer resets it",
            port.node,
            port.eth_chan);
    }
    warn_oversized_drops(port, after.oversized_drops);
}

std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout) {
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
    // The host writes the exit chip's contribution as the initial count. Other chips must
    // contribute only after initialization.
    const auto target = static_cast<uint32_t>(mesh_device.num_devices());
    std::vector<InterDomainPort> wave;
    for (const auto& port : get_inter_domain_ports(mesh_device)) {
        if (!port.has_router || !port.link_trained) {
            continue;
        }
        const auto control = get_inter_domain_control(port);
        if (control.peer_domain_id != peer_domain_id) {
            continue;
        }
        const bool pending = wave_pending(port, control);
        const bool unrecorded = wave_unrecorded(port, control);
        if (drained(control) && !pending && !unrecorded && !drops_moved_since_confirmed(port, control)) {
            continue;
        }
        set_split(port, false);
        if (!pending && !unrecorded) {
            if (drops_moved_since_confirmed(port, control)) {
                log_info(
                    tt::LogFabric,
                    "inter-domain: {} eth channel {}: drain towards domain {}: its wave is complete ({} of {} markers) "
                    "but drops moved since it was confirmed (sender {}, confirmed {}; receiver {}, confirmed {}): a "
                    "new wave starts",
                    port.node,
                    port.eth_chan,
                    peer_domain_id,
                    control.marker_count,
                    control.marker_target,
                    control.sender_drained_packets,
                    control.confirmed_sender_drained_packets,
                    control.drained_packets,
                    control.confirmed_drained_packets);
            }
            write_wave(port, 1, target);
        }
        if (!drained(control)) {
            const uint32_t request = send_command(port, InterDomainCommand::FORCE_DISCONNECT, control.command);
            TT_FATAL(
                wait_finished(port, request, Clock::now() + timeout, {InterDomainState::DRAIN}),
                "inter-domain: {} eth channel {}: forced router did not go back to DRAIN within {} ms",
                port.node,
                port.eth_chan,
                timeout.count());
            warn_oversized_drops(port, get_inter_domain_oversized_drops(port));
        }
        wave.push_back(port);
    }

    const auto deadline = Clock::now() + timeout;
    std::string missing;
    for (const auto& port : wave) {
        const auto complete =
            wait_for(port, deadline, [&](const InterDomainRouterControl& ctrl) { return !wave_pending(port, ctrl); });
        if (!complete) {
            const auto control = get_inter_domain_control(port);
            missing += fmt::format(
                " {} eth channel {} ({} of {} markers);",
                port.node,
                port.eth_chan,
                control.marker_count,
                control.marker_target);
            continue;
        }
        // The read that saw the wave complete read the drop counters before marker_count, so they are read again.
        const auto control = get_inter_domain_control(port);
        // The counters go before the word, so an interrupted call leaves the wave for a retry to record.
        write_word(
            port,
            control_offset(port, ControlBlock::Field::confirmed_sender_drained_packets),
            control.sender_drained_packets);
        write_word(port, control_offset(port, ControlBlock::Field::confirmed_drained_packets), control.drained_packets);
        write_word(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), 1);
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
