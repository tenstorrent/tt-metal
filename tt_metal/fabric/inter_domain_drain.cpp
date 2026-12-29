// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/fabric/inter_domain.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

#include "fabric_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "inter_domain_control.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "distributed/mesh_device_view_impl.hpp"

namespace tt::tt_fabric::internal {

using namespace inter_domain_detail;

namespace {

using tt::tt_metal::distributed::multihost::DistributedContext;
using tt::tt_metal::distributed::multihost::ReduceOp;

// Return only chips this process owns in the supplied root. Throws before any port is read for a submesh.
std::vector<FabricNodeId> local_drain_chips(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t peer_domain_id) {
    TT_FATAL(
        mesh_device.is_parent_mesh(),
        "inter-domain: cleanup after domain {} needs a root mesh device, not a submesh of {} chips; nothing was "
        "changed",
        peer_domain_id,
        mesh_device.num_devices());
    std::vector<FabricNodeId> nodes;
    const auto& view = mesh_device.get_view().impl();
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device.shape())) {
        if (view.is_local(coord)) {
            nodes.push_back(mesh_device.get_fabric_node_id(coord));
        }
    }
    return nodes;
}

// Check the timeout in milliseconds before any router is modified.
void check_drain_timeout(uint32_t peer_domain_id, std::chrono::milliseconds timeout) {
    TT_FATAL(
        timeout.count() > 0 && timeout.count() <= std::numeric_limits<uint32_t>::max(),
        "inter-domain: cleanup after domain {}: timeout {} ms is not in 1..{} ms; nothing was changed",
        peer_domain_id,
        timeout.count(),
        std::numeric_limits<uint32_t>::max());
}

struct LocalDrain {
    InterDomainPort port;
    InterDomainRouterControl before;
    uint32_t generation;
    bool initialize;
};

// Read and validate every matching locally owned port before writing any. An existing coordinated wave requires
// its original owner state, which a fresh call cannot reconstruct from the router's aggregate marker count.
std::vector<LocalDrain> prepare_local_drains(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    ttsl::Span<const FabricNodeId> local_chips,
    uint32_t peer_domain_id,
    uint32_t target,
    bool resume_existing) {
    std::vector<LocalDrain> drains;
    std::set<std::pair<FabricNodeId, chan_id_t>> ports;
    for (const auto& port : get_inter_domain_ports(mesh_device)) {
        if (!port.has_router || !port.link_trained || std::ranges::find(local_chips, port.node) == local_chips.end()) {
            continue;
        }
        TT_FATAL(
            ports.emplace(port.node, port.eth_chan).second,
            "inter-domain: duplicate port {} eth channel {}",
            port.node,
            port.eth_chan);
        const auto control = get_inter_domain_control(port);
        if (control.peer_domain_id != peer_domain_id) {
            continue;
        }
        check_wave_target(port, control, target);
        const WaveStatus status = wave_status(port, control);
        const bool unfinished = status == WaveStatus::Pending || status == WaveStatus::Unrecorded;
        if (drained(control) && (status == WaveStatus::None || status == WaveStatus::Confirmed)) {
            continue;
        }
        TT_FATAL(
            resume_existing || !unfinished,
            "inter-domain: {} eth channel {} already has an unfinished drain wave towards domain {}. Resume it "
            "with its original InterDomainPeerDrain",
            port.node,
            port.eth_chan,
            peer_domain_id);
        const bool initialize = !unfinished;
        TT_FATAL(
            !initialize || control.wave_generation < std::numeric_limits<uint32_t>::max(),
            "inter-domain: {} eth channel {} exhausted drain generations at {}",
            port.node,
            port.eth_chan,
            control.wave_generation);
        drains.push_back({port, control, control.wave_generation + static_cast<uint32_t>(initialize), initialize});
    }
    return drains;
}

// Owner only. Start new waves with the exit chip's contribution and force affected ports to DRAIN. Existing waves
// keep their generation and count. Marker producers must wait for the owner before sending.
void force_local_drains(
    ttsl::Span<const LocalDrain> drains, uint32_t peer_domain_id, uint32_t target, std::chrono::milliseconds timeout) {
    for (const auto& [port, control, generation, initialize] : drains) {
        set_split(port, false);
        if (initialize) {
            // A resumed begin can get here with an unrecorded wave, which still logs when its drop counters differ.
            const WaveStatus status = wave_status(port, control);
            if (status == WaveStatus::DropsMoved ||
                (status == WaveStatus::Unrecorded &&
                 (control.sender_drained_packets != control.confirmed_sender_drained_packets ||
                  control.drained_packets != control.confirmed_drained_packets))) {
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
            write_wave(port, 1, target, generation);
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
    }
}

// Validate an active control block against a descriptor on its owning host. Throws before recording any drops.
void check_wave_identity(
    const InterDomainPort& port,
    const InterDomainRouterControl& control,
    const InterDomainDrainWave& wave,
    uint32_t target) {
    check_wave_target(port, control, target);
    TT_FATAL(
        drained(control) && control.marker_target == target && control.peer_domain_id == wave.peer_domain_id &&
            control.wave_generation == wave.generation,
        "inter-domain: {} eth channel {} stale drain wave towards domain {} (generation {}, current {})",
        port.node,
        port.eth_chan,
        wave.peer_domain_id,
        wave.generation,
        control.wave_generation);
}

// Snapshot the drop counts after seeing the matching marker count complete. Returns nullopt on deadline.
std::optional<InterDomainRouterControl> wait_for_wave(
    const InterDomainPort& port, const InterDomainDrainWave& wave, uint32_t target, Clock::time_point deadline) {
    const auto complete = wait_for(port, deadline, [&](const InterDomainRouterControl& control) {
        check_wave_identity(port, control, wave, target);
        return wave_status(port, control) != WaveStatus::Pending;
    });
    if (!complete) {
        return std::nullopt;
    }
    // The read that saw the wave complete read the drop counters before marker_count, so they are read again.
    const auto control = get_inter_domain_control(port);
    check_wave_identity(port, control, wave, target);
    TT_FATAL(
        wave_status(port, control) != WaveStatus::Pending,
        "inter-domain: {} eth channel {} lost drain markers",
        port.node,
        port.eth_chan);
    return control;
}

// Record the fresh snapshot before setting the recorded flag, so interruption leaves the wave resumable.
void record_wave(const InterDomainPort& port, const InterDomainRouterControl& control) {
    write_word(
        port,
        control_offset(port, ControlBlock::Field::confirmed_sender_drained_packets),
        control.sender_drained_packets);
    write_word(port, control_offset(port, ControlBlock::Field::confirmed_drained_packets), control.drained_packets);
    write_word(port, control_offset(port, ControlBlock::Field::wave_drops_recorded), 1);
}

// Format the latest marker count for a drain whose wait expired. Reads the owner's control block.
std::string missing_wave(const InterDomainPort& port) {
    const auto control = get_inter_domain_control(port);
    return fmt::format(
        " {} eth channel {} ({} of {} markers);",
        port.node,
        port.eth_chan,
        control.marker_count,
        control.marker_target);
}

// Describe one initialized local exit so other hosts can route to it using the same preset as their old traffic.
InterDomainDrainWave describe_wave(const LocalDrain& drain, uint32_t peer_domain_id) {
    return {
        .marker = get_inter_domain_drain_marker(drain.port),
        .eth_chan = drain.port.eth_chan,
        .plane = drain.port.plane,
        .direction = drain.port.direction,
        .generation = drain.generation,
        .peer_domain_id = peer_domain_id};
}

}  // namespace

std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout) {
    check_drain_timeout(peer_domain_id, timeout);
    const auto local_chips = local_drain_chips(mesh_device, peer_domain_id);
    const auto& domain =
        mesh_device.impl().metal_env().get_control_plane().get_fabric_context().get_inter_domain_mesh();
    domain.validate_drain_membership(local_chips, peer_domain_id);
    const auto target = static_cast<uint32_t>(domain.domain_chip.size());
    const auto drains = prepare_local_drains(mesh_device, local_chips, peer_domain_id, target, true);
    force_local_drains(drains, peer_domain_id, target, timeout);

    const auto deadline = Clock::now() + timeout;
    std::string missing;
    std::vector<InterDomainPort> ports;
    for (const auto& drain : drains) {
        const auto complete = wait_for_wave(drain.port, describe_wave(drain, peer_domain_id), target, deadline);
        if (complete) {
            record_wave(drain.port, *complete);
            ports.push_back(drain.port);
        } else {
            missing += missing_wave(drain.port);
        }
    }
    if (!missing.empty()) {
        TT_THROW(
            "inter-domain: drain towards domain {} not confirmed within {} ms, routers left in DRAIN:{}",
            peer_domain_id,
            timeout.count(),
            missing);
    }
    return ports;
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

namespace {

enum class DrainPhase : uint32_t { Begin, Resume, ReuseDescriptors, Confirm, DropSource, EndSourceDrop };

// Match the peer and host operation on every healthy rank before branching into further collectives.
void agree_drain_phase(
    const DistributedContext& domain, uint32_t peer, DrainPhase phase, ttsl::Span<const InterDomainDrainWave> waves) {
    std::array<uint32_t, 6> local{peer, static_cast<uint32_t>(phase)};
    if (!waves.empty()) {
        const auto& first = waves.front();
        local[2] = *first.marker.exit_node.mesh_id;
        local[3] = first.marker.exit_node.chip_id;
        local[4] = first.eth_chan;
        local[5] = first.generation;
    }
    std::vector<decltype(local)> all(*domain.size());
    domain.all_gather(ttsl::as_writable_bytes(ttsl::make_span(local)), ttsl::as_writable_bytes(ttsl::Span(all)));
    TT_FATAL(
        std::ranges::all_of(all, [&](const auto& other) { return other == local; }),
        "inter-domain: healthy ranks disagree on the cleanup's peer, operation or wave (peer {}, phase {})",
        peer,
        static_cast<uint32_t>(phase));
}

// Every healthy-domain rank completes the same vote even when only one hits a local error.
template <typename Work>
void drain_collective(const DistributedContext& domain, std::string_view operation, Work work) {
    std::exception_ptr error;
    try {
        work();
    } catch (...) {
        error = std::current_exception();
    }
    uint32_t local_ok = !error;
    uint32_t all_ok = 0;
    domain.all_reduce<uint32_t>({&local_ok, 1}, {&all_ok, 1}, ReduceOp::LAND);
    if (error) {
        std::rethrow_exception(error);
    }
    TT_FATAL(all_ok, "inter-domain: another rank failed the {}", operation);
}

// Collective on the healthy domain. Gather counts and padded records, then flatten each rank's actual contribution.
template <typename Record>
std::vector<Record> gather_drain_records(const DistributedContext& domain, ttsl::Span<const Record> mine) {
    static_assert(std::has_unique_object_representations_v<Record>);
    const int rank_count = *domain.size();
    constexpr int max_ranks = std::numeric_limits<int>::max() / sizeof(uint64_t);
    TT_FATAL(
        rank_count > 0 && rank_count <= max_ranks,
        "inter-domain: invalid rank count {} for a drain exchange",
        rank_count);
    const auto ranks = static_cast<size_t>(rank_count);
    uint64_t count = mine.size();
    std::vector<uint64_t> counts(ranks);
    domain.all_gather(ttsl::as_writable_bytes(ttsl::Span(&count, 1)), ttsl::as_writable_bytes(ttsl::Span(counts)));
    const size_t stride = *std::ranges::max_element(counts);
    if (stride == 0) {
        return {};
    }
    TT_FATAL(
        stride <= std::numeric_limits<int>::max() / sizeof(Record) / ranks,
        "inter-domain: {}-rank drain exchange of {} records per rank exceeds MPI byte counts",
        ranks,
        stride);
    std::vector<Record> send(stride);
    std::ranges::copy(mine, send.begin());
    std::vector<Record> gathered(ranks * stride);
    domain.all_gather(ttsl::as_writable_bytes(ttsl::Span(send)), ttsl::as_writable_bytes(ttsl::Span(gathered)));
    std::vector<Record> records;
    for (size_t rank = 0; rank < counts.size(); ++rank) {
        const auto first = gathered.begin() + rank * stride;
        records.insert(records.end(), first, first + counts[rank]);
    }
    return records;
}

struct DrainParticipant {
    uint32_t mesh;
    uint32_t chip;
};

// Collective across the healthy fabric domain. This rank's chips. Throws on every rank unless the ranks' root meshes
// together hold each of the domain's chips once.
std::vector<FabricNodeId> agree_drain_membership(
    const DistributedContext& context, const tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t peer) {
    const InterDomainMesh* domain = nullptr;
    std::vector<FabricNodeId> local_chips;
    std::vector<DrainParticipant> mine;
    drain_collective(context, "membership", [&] {
        domain = &mesh_device.impl().metal_env().get_control_plane().get_fabric_context().get_inter_domain_mesh();
        local_chips = local_drain_chips(mesh_device, peer);
        TT_FATAL(
            !local_chips.empty() && local_chips.size() <= domain->domain_chip.size(),
            "inter-domain: cleanup after domain {} has {} local chips, expected between 1 and {}",
            peer,
            local_chips.size(),
            domain->domain_chip.size());
        for (const auto& node : local_chips) {
            mine.push_back({*node.mesh_id, node.chip_id});
        }
    });
    const auto participants = gather_drain_records<DrainParticipant>(context, mine);
    drain_collective(context, "membership", [&] {
        std::vector<FabricNodeId> nodes;
        nodes.reserve(participants.size());
        for (const auto& participant : participants) {
            nodes.emplace_back(MeshId{participant.mesh}, participant.chip);
        }
        domain->validate_drain_membership(nodes, peer);
    });
    return local_chips;
}

struct DrainWaveRecord {
    uint32_t mesh;
    uint32_t chip;
    uint32_t eth_chan;
    uint32_t plane;
    uint32_t direction;
    uint32_t core_x;
    uint32_t core_y;
    uint32_t payload_addr;
    uint32_t count_addr;
    uint32_t generation;
    uint32_t peer;
};

// Encode a local descriptor to exchange with other hosts in the healthy domain.
DrainWaveRecord encode_wave(const InterDomainDrainWave& wave) {
    return {
        *wave.marker.exit_node.mesh_id,
        wave.marker.exit_node.chip_id,
        wave.eth_chan,
        wave.plane,
        static_cast<uint32_t>(wave.direction),
        static_cast<uint32_t>(wave.marker.router_core.x),
        static_cast<uint32_t>(wave.marker.router_core.y),
        wave.marker.payload_addr,
        wave.marker.count_addr,
        wave.generation,
        wave.peer_domain_id};
}

// Decode a descriptor produced by encode_wave on a participating rank.
InterDomainDrainWave decode_wave(const DrainWaveRecord& wave) {
    return {
        .marker =
            {.exit_node = FabricNodeId{MeshId{wave.mesh}, wave.chip},
             .router_core = tt::tt_metal::CoreCoord(wave.core_x, wave.core_y),
             .payload_addr = wave.payload_addr,
             .count_addr = wave.count_addr},
        .eth_chan = static_cast<chan_id_t>(wave.eth_chan),
        .plane = wave.plane,
        .direction = static_cast<RoutingDirection>(wave.direction),
        .generation = wave.generation,
        .peer_domain_id = wave.peer};
}

// Resume the local work of an unpublished begin attempt. Installed waves keep their count and generation.
std::vector<LocalDrain> resume_local_drains(
    ttsl::Span<const InterDomainPort> ports, ttsl::Span<const InterDomainDrainWave> waves, uint32_t target) {
    std::vector<LocalDrain> drains;
    for (size_t i = 0; i < ports.size(); ++i) {
        const auto& port = ports[i];
        const auto& wave = waves[i];
        const auto control = get_inter_domain_control(port);
        check_wave_target(port, control, target);
        const bool installed = control.wave_generation == wave.generation && control.marker_target == target;
        const bool not_installed = control.wave_generation == wave.generation - 1;
        TT_FATAL(
            control.peer_domain_id == wave.peer_domain_id && (installed || not_installed),
            "inter-domain: {} eth channel {} cannot resume drain towards domain {} (generation {}, current {})",
            port.node,
            port.eth_chan,
            wave.peer_domain_id,
            wave.generation,
            control.wave_generation);
        drains.push_back({port, control, wave.generation, !installed});
    }
    return drains;
}

}  // namespace

InterDomainPeerDrain::InterDomainPeerDrain(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t peer_domain_id) :
    mesh_device_(mesh_device), peer_domain_id_(peer_domain_id) {}

const std::vector<InterDomainDrainWave>& InterDomainPeerDrain::begin(std::chrono::milliseconds timeout) {
    auto& env = mesh_device_.impl().metal_env();
    const auto& context = env.full_world_distributed_context();
    DrainPhase phase = DrainPhase::Begin;
    if (state_ == State::Prepared) {
        phase = DrainPhase::Resume;
    } else if (state_ == State::Begun || state_ == State::Confirmed) {
        phase = DrainPhase::ReuseDescriptors;
    }
    const bool has_descriptors = phase == DrainPhase::ReuseDescriptors;
    const ttsl::Span<const InterDomainDrainWave> descriptors =
        has_descriptors ? ttsl::Span<const InterDomainDrainWave>(waves_) : ttsl::Span<const InterDomainDrainWave>{};
    agree_drain_phase(context, peer_domain_id_, phase, descriptors);
    drain_collective(context, "begin", [&] {
        check_drain_timeout(peer_domain_id_, timeout);
        TT_FATAL(
            state_ != State::Confirmed, "inter-domain: drain towards domain {} was already confirmed", peer_domain_id_);
        if (has_descriptors) {
            for (size_t i = 0; i < local_ports_.size(); ++i) {
                const auto& port = local_ports_[i];
                check_wave_identity(port, get_inter_domain_control(port), local_waves_[i], target_);
            }
        }
    });
    if (has_descriptors) {
        return waves_;
    }

    local_chips_ = agree_drain_membership(context, mesh_device_, peer_domain_id_);
    std::vector<LocalDrain> drains;
    drain_collective(context, "preflight", [&] {
        target_ = static_cast<uint32_t>(
            env.get_control_plane().get_fabric_context().get_inter_domain_mesh().domain_chip.size());
        if (state_ == State::Prepared) {
            drains = resume_local_drains(local_ports_, local_waves_, target_);
        } else {
            drains = prepare_local_drains(mesh_device_, local_chips_, peer_domain_id_, target_, false);
            local_ports_.clear();
            local_waves_.clear();
            for (const auto& drain : drains) {
                local_ports_.push_back(drain.port);
                local_waves_.push_back(describe_wave(drain, peer_domain_id_));
            }
        }
    });
    state_ = State::Prepared;

    std::vector<DrainWaveRecord> publish;
    drain_collective(context, "force", [&] {
        publish.reserve(local_waves_.size());
        std::ranges::transform(local_waves_, std::back_inserter(publish), encode_wave);
        force_local_drains(drains, peer_domain_id_, target_, timeout);
    });
    const auto records = gather_drain_records<DrainWaveRecord>(context, publish);
    drain_collective(context, "wave exchange", [&] {
        waves_.clear();
        std::ranges::transform(records, std::back_inserter(waves_), decode_wave);
    });
    state_ = State::Begun;
    return waves_;
}

bool InterDomainPeerDrain::claim_marker(const InterDomainDrainWave& wave, FabricNodeId source) {
    TT_FATAL(
        state_ == State::Begun && std::ranges::find(waves_, wave) != waves_.end(),
        "inter-domain: stale drain marker claim for {} eth channel {}, generation {}",
        wave.marker.exit_node,
        wave.eth_chan,
        wave.generation);
    TT_FATAL(
        source != wave.marker.exit_node && std::ranges::find(local_chips_, source) != local_chips_.end(),
        "inter-domain: drain marker producer {} must be a local non-exit chip for {} eth channel {}",
        source,
        wave.marker.exit_node,
        wave.eth_chan);
    return marker_claims_.emplace(wave.marker.exit_node, wave.eth_chan, source).second;
}

std::vector<InterDomainPort> InterDomainPeerDrain::confirm(std::chrono::milliseconds timeout) {
    const auto& context = mesh_device_.impl().metal_env().full_world_distributed_context();
    agree_drain_phase(context, peer_domain_id_, DrainPhase::Confirm, waves_);
    std::vector<InterDomainRouterControl> snapshots;
    drain_collective(context, "confirmation", [&] {
        check_drain_timeout(peer_domain_id_, timeout);
        TT_FATAL(state_ == State::Begun, "inter-domain: drain towards domain {} has no active waves", peer_domain_id_);
        const auto deadline = Clock::now() + timeout;
        std::string missing;
        for (size_t i = 0; i < local_ports_.size(); ++i) {
            const auto& port = local_ports_[i];
            const auto complete = wait_for_wave(port, local_waves_[i], target_, deadline);
            if (complete) {
                TT_FATAL(
                    wave_status(port, *complete) != WaveStatus::DropsMoved,
                    "inter-domain: {} eth channel {} dropped packets after its drain was confirmed",
                    port.node,
                    port.eth_chan);
                snapshots.push_back(*complete);
            } else {
                missing += missing_wave(port);
            }
        }
        TT_FATAL(
            missing.empty(),
            "inter-domain: drain towards domain {} not confirmed within {} ms, routers left in DRAIN:{}",
            peer_domain_id_,
            timeout.count(),
            missing);
        for (const auto& wave : waves_) {
            for (const auto& source : local_chips_) {
                TT_FATAL(
                    source == wave.marker.exit_node ||
                        marker_claims_.contains({wave.marker.exit_node, wave.eth_chan, source}),
                    "inter-domain: chip {} has not claimed a drain marker for {} eth channel {}",
                    source,
                    wave.marker.exit_node,
                    wave.eth_chan);
            }
        }
    });
    drain_collective(context, "drop recording", [&] {
        for (size_t i = 0; i < local_ports_.size(); ++i) {
            record_wave(local_ports_[i], snapshots[i]);
        }
    });
    state_ = State::Confirmed;
    return local_ports_;
}

namespace {

// Collective across the healthy fabric domain. Has every router finish `command` for `source_domain_id`, each with a
// request number of its own, so an answer to an earlier call never counts.
void request_source_drop(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t source_domain_id,
    InterDomainCommand command,
    std::chrono::milliseconds timeout) {
    using Field = ControlBlock::Field;
    const auto& context = mesh_device.impl().metal_env().full_world_distributed_context();
    const bool drop = command == InterDomainCommand::DROP_SOURCE;
    agree_drain_phase(context, source_domain_id, drop ? DrainPhase::DropSource : DrainPhase::EndSourceDrop, {});
    const auto chips = agree_drain_membership(context, mesh_device, source_domain_id);

    std::vector<InterDomainPort> routers;
    std::vector<uint32_t> requests;
    drain_collective(context, "preflight", [&] {
        check_drain_timeout(source_domain_id, timeout);
        routers = source_drop_routers(mesh_device.impl().get_context_id().get(), chips);
        for (const auto& router : routers) {
            const auto control = get_inter_domain_control(router);
            // a router compares every packet with the domain while it drops, so it changes only once no drop is open
            TT_FATAL(
                control.source_drop_domain == source_domain_id ||
                    !inter_domain_source_drop_open(control.source_drop_request, control.source_drop_ack),
                "inter-domain: {} eth channel {} still drops packets from domain {}, not {}: end that drop first",
                router.node,
                router.eth_chan,
                control.source_drop_domain,
                source_domain_id);
            requests.push_back(control.source_drop_request);
        }
    });
    drain_collective(context, "source drop", [&] {
        for (size_t i = 0; i < routers.size(); ++i) {
            write_word(routers[i], control_offset(routers[i], Field::source_drop_domain), source_domain_id);
            requests[i] = send_command(routers[i], command, requests[i], Field::source_drop_request);
        }
        const auto deadline = Clock::now() + timeout;
        std::string missing;
        for (size_t i = 0; i < routers.size(); ++i) {
            const auto answered = [&](const auto& control) { return control.source_drop_ack == requests[i]; };
            if (!wait_for(routers[i], deadline, answered)) {
                missing += fmt::format(" {} eth channel {};", routers[i].node, routers[i].eth_chan);
            }
        }
        TT_FATAL(
            missing.empty(),
            "inter-domain: {} domain {}'s packets not finished within {} ms by routers:{}",
            drop ? "dropping" : "no longer dropping",
            source_domain_id,
            timeout.count(),
            missing);
    });
}

}  // namespace

void drop_inter_domain_source(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t source_domain_id,
    std::chrono::milliseconds timeout) {
    request_source_drop(mesh_device, source_domain_id, InterDomainCommand::DROP_SOURCE, timeout);
}

void end_inter_domain_source_drop(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t source_domain_id,
    std::chrono::milliseconds timeout) {
    request_source_drop(mesh_device, source_domain_id, InterDomainCommand::NONE, timeout);
}

}  // namespace tt::tt_fabric::internal
