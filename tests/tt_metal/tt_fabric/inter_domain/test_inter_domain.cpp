// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <enchantum/enchantum.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/fabric/inter_domain.hpp>
#include "tt_metal/fabric/fabric_telemetry_reader.hpp"

#include <internal/cluster.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

#include "domain_traffic.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "fabric_command_interface.hpp"

namespace tt::tt_fabric::inter_domain_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
using distributed::multihost::SubcontextId;

constexpr uint32_t kNumPackets = 4;  // per pair, each its domain's largest (domains' may differ)
constexpr uint32_t kSemBytes = 16;   // a semaphore per receive slot, after the slots
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kSrcOffset = 4096;  // a sender's data, a pair after another
constexpr uint32_t kDstOffset = 4096;  // on kCore, a slot per sending chip
const CoreCoord kCore{0, 0};           // receives; the senders are on the cores after it

enum class Mode { Sanity, AllPairs, Routes };
enum class PacketFault { None, ChipPastMesh, UnknownMesh, SendType, ScatterSize };
constexpr uint32_t kRejectedPackets = 64;

std::optional<uint32_t> env_u32(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::optional<uint32_t>(std::stoul(v)) : std::nullopt;
}

// TT_INTER_DOMAIN_PAYLOAD_BYTES_<domain>: the domain's packet payload (the fabric's default otherwise)
FabricRouterConfig router_config_from_env(uint32_t domain) {
    FabricRouterConfig config{};
    if (const auto payload = env_u32(("TT_INTER_DOMAIN_PAYLOAD_BYTES_" + std::to_string(domain)).c_str())) {
        config.max_packet_payload_size_bytes = *payload;
    }
    return config;
}

// A domain's packet payload: its routers' largest packet less the header, which both domains share.
uint32_t payload_of(const InterDomainMetadata& md, uint32_t header_bytes) {
    TT_FATAL(
        md.max_packet_size_bytes > header_bytes, "packet of {} B, header {} B", md.max_packet_size_bytes, header_bytes);
    return md.max_packet_size_bytes - header_bytes;
}

struct PortInfo {
    uint64_t asic = 0;
    uint64_t peer_asic = 0;
    uint32_t chan = 0;
    uint32_t peer_chan = 0;
    InterDomainMetadata md{};
    uint32_t mesh = 0, chip = 0, plane = 0;
    uint32_t action = 0;  // its link's direction bit
};
struct RxInfo {
    uint64_t asic = 0;
    uint32_t x = 0, y = 0, addr = 0;
    uint32_t mesh = 0, chip = 0, reserved = 0;
};
static_assert(sizeof(PortInfo) == 80 && std::has_unique_object_representations_v<PortInfo>);
static_assert(sizeof(RxInfo) == 32 && std::has_unique_object_representations_v<RxInfo>);

using RxMap = std::map<uint64_t, RxInfo>;
using CableKey = std::pair<uint64_t, uint64_t>;

struct Cable {
    PortInfo exit;
    PortInfo peer;
    std::optional<InterDomainPort> port;
    uint32_t min_asic_chan = 0;
};
using CableMap = std::map<CableKey, Cable>;

struct LocalChip {
    distributed::MeshCoordinate coord{0, 0};
    ChipId id = 0;
    FabricNodeId node{MeshId{0}, 0};
};
using LocalChipMap = std::map<uint64_t, LocalChip>;

void write_worker_l1(ChipId chip, CoreCoord logical_core, uint32_t addr, const std::vector<uint32_t>& data) {
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto core = cluster.get_virtual_coordinate_from_logical_coordinates(chip, logical_core, CoreType::WORKER);
    cluster.write_core(chip, core, data, addr);
    cluster.l1_barrier(chip, {core});
}

std::vector<uint32_t> read_worker_l1(ChipId chip, CoreCoord logical_core, uint32_t addr, uint32_t bytes) {
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto core = cluster.get_virtual_coordinate_from_logical_coordinates(chip, logical_core, CoreType::WORKER);
    return cluster.read_core(chip, core, addr, bytes);
}

// One worker per sending chip and cable, sending to each destination in `to` in turn.
struct SendSpec {
    uint64_t from = 0;
    const Cable* cable = nullptr;
    std::vector<uint64_t> to;
    PacketFault fault = PacketFault::None;
};

using ChannelTelemetryMap = std::map<std::pair<FabricNodeId, chan_id_t>, uint64_t>;
using LinkPacketMap = std::map<std::pair<FabricNodeId, FabricNodeId>, uint64_t>;

uint32_t domain_of_rank(ttsl::Span<const int> subcontext_sizes, int world_rank) {
    TT_FATAL(world_rank >= 0, "world_rank {} must be non-negative", world_rank);
    int offset = 0;
    for (size_t d = 0; d < subcontext_sizes.size(); ++d) {
        if (world_rank < offset + subcontext_sizes[d]) {
            return static_cast<uint32_t>(d);
        }
        offset += subcontext_sizes[d];
    }
    TT_THROW("world_rank {} out of range for subcontext_sizes sum {}", world_rank, offset);
}

// a chip's slot: its index among its domain's chips
uint32_t slot_of(const RxMap& rx, uint64_t asic) {
    const auto it = rx.find(asic);
    TT_FATAL(it != rx.end(), "unknown asic {}", asic);
    return static_cast<uint32_t>(std::distance(rx.begin(), it));
}

CableMap pair_domain_cables(ttsl::Span<const PortInfo> local_ports, ttsl::Span<const PortInfo> peer_ports) {
    CableMap cables;
    for (const auto& p : local_ports) {
        for (const auto& q : peer_ports) {
            if (q.asic != p.peer_asic || q.chan != p.peer_chan || q.peer_asic != p.asic || q.peer_chan != p.chan) {
                continue;
            }
            const auto key = std::minmax(p.asic, q.asic);
            const uint32_t min_asic_chan = p.asic < q.asic ? p.chan : q.chan;
            auto it = cables.find(key);
            if (it == cables.end() || min_asic_chan < it->second.min_asic_chan) {
                cables[key] = Cable{p, q, std::nullopt, min_asic_chan};
            }
        }
    }
    return cables;
}

// The stream registers whose credit and arrival counts return to their initial values once a cable router drains.
std::vector<uint32_t> router_flow_streams(const StreamAssignment& streams) {
    std::vector<uint32_t> ids = {tt::tt_fabric::connection_interface::sender_channel_0_free_slots_stream_id};
    for (uint32_t vc = 0; vc < tt::tt_fabric::builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t ch = (vc == 0 ? 1u : 0u); streams.has(StreamRole::SENDER_FREE_SLOTS, vc, ch); ++ch) {
            ids.push_back(streams.id(StreamRole::SENDER_FREE_SLOTS, vc, ch));
        }
    }
    for (uint32_t ch = 0; ch < tt::tt_fabric::num_receiver_pkts_sent_names; ++ch) {
        if (streams.has(StreamRole::RECEIVER_PKTS_SENT, ch, 0)) {
            ids.push_back(streams.id(StreamRole::RECEIVER_PKTS_SENT, ch, 0));
        }
    }
    for (uint32_t vc = 0; vc < tt::tt_fabric::builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t edge = 0; streams.has(StreamRole::DOWNSTREAM_FREE_SLOTS, vc, edge); ++edge) {
            ids.push_back(streams.id(StreamRole::DOWNSTREAM_FREE_SLOTS, vc, edge));
        }
    }
    return ids;
}

// Packets each of this process's routers sent, by (chip, eth channel).
ChannelTelemetryMap packets_sent(const distributed::MeshDevice& mesh, const LocalChipMap& chips) {
    ChannelTelemetryMap sent;
    for (const auto& [_, chip] : chips) {
        for (const auto& sample : read_fabric_telemetry(mesh, chip.node)) {
            if (sample.snapshot.dynamic_info) {
                sent[{chip.node, sample.channel_id}] = sample.snapshot.dynamic_info->tx_bandwidth.packets_sent;
            }
        }
    }
    return sent;
}

// The meshes whose cables `mesh` can send on: itself and its neighbours, or with VC1 pass-through every mesh of its
// inter-mesh component.
std::set<uint32_t> meshes_reached(const MeshGraph& mesh_graph, uint32_t mesh, bool pass_through) {
    const auto& inter_mesh = mesh_graph.get_inter_mesh_connectivity();
    std::set<uint32_t> reach{mesh};
    std::vector<uint32_t> pending{mesh};
    while (!pending.empty()) {
        const uint32_t from = pending.back();
        pending.pop_back();
        if (from >= inter_mesh.size()) {
            continue;
        }
        for (const auto& chip : inter_mesh[from]) {
            for (const auto& [neighbour, _] : chip) {
                if (reach.insert(*neighbour).second && pass_through) {
                    pending.push_back(*neighbour);
                }
            }
        }
    }
    return reach;
}

LinkPacketMap measure_vc2_link_packets(
    const ControlPlane& control_plane,
    const InterDomainMesh& dm,
    const ChannelTelemetryMap& before,
    const ChannelTelemetryMap& after) {
    LinkPacketMap measured;
    for (const auto& [key, count] : after) {
        const auto& [node, chan] = key;
        std::optional<FabricNodeId> peer_node;
        if (const auto live = control_plane.try_get_connected_mesh_chip_chan_ids(node, chan)) {
            peer_node = live->first;
        }
        for (const auto& link : dm.vc2_links) {
            if (link.a == node && link.a_chan == chan) {
                peer_node = link.b;
            } else if (link.b == node && link.b_chan == chan) {
                peer_node = link.a;
            }
        }
        if (peer_node && dm.domain_chip.contains(*peer_node)) {
            const auto was = before.find(key);
            measured[{node, *peer_node}] += count - (was == before.end() ? 0 : was->second);
        }
    }
    return measured;
}

// ---------------------------------------------------------------------------------------------------------------------
// Routing plane mismatch, scenario 1 (#65596): the domain routes on more planes than it has live links to the peer.
// TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES (the same on both sides) takes those planes' links down: their routers stay
// and relay into a live link's router on the same side. Every routed port, live or relaying, carries a worker's
// traffic (into the port's router) and traffic from another chip of the domain on the port's plane (through the
// domain's router on that plane, into the port's router); every byte must land at the peer domain.
// ---------------------------------------------------------------------------------------------------------------------

// More than a channel has slots, so every ring wraps; and prime, so no ring's slot count divides it: a stream ends
// mid-ring, and the next round (after a disconnect and reconnect) starts where it ended. A loop that carries on across
// reconnects (the receive relay's, scenario 4) must pick up there, not at its first slot.
constexpr uint32_t kRelayPackets = 31;
// small packets so a Galaxy half's ports (34 routed, three streams each) fit one core's L1 per receiving chip
constexpr uint32_t kRelayPacketSize = 256;
constexpr uint32_t kRelayBytes = kRelayPackets * kRelayPacketSize;
constexpr uint32_t kRelaySrcOffset = 4096;
constexpr uint32_t kRelayDstOffset = kRelaySrcOffset + kRelayBytes;
constexpr uint32_t kRelayMaxSlots = 120;
// after the slots, a semaphore per slot, for fused writes
constexpr uint32_t kRelaySemOffset = kRelayMaxSlots * kRelayBytes;
constexpr uint32_t kRelayRegionBytes = kRelaySemOffset + kRelayMaxSlots * kSemBytes;

// A routed port, as every rank of both domains sees it (all-gathered: no padding).
struct RoutedPort {
    uint64_t asic = 0;
    uint64_t peer_asic = 0;
    uint32_t chan = 0;
    uint32_t peer_chan = 0;
    uint32_t plane = 0;
    uint32_t live = 1;
    uint32_t owned = 1;  // its plane has a domain router (else an aux router: more links than planes)
    int32_t split_owner = -1;  // an aux port: the chan of the same-side port owning a plane that splits onto it
    InterDomainMetadata md;
};
static_assert(std::has_unique_object_representations_v<RoutedPort>);

// Returns a port borrowed from the gathered metadata, or nullptr when that ASIC and channel are absent.
const RoutedPort* find_port(const std::vector<RoutedPort>& ports, uint64_t asic, uint32_t chan) {
    const auto it =
        std::find_if(ports.begin(), ports.end(), [&](const RoutedPort& p) { return p.asic == asic && p.chan == chan; });
    return it == ports.end() ? nullptr : &*it;
}

// One stream sent by itself into a domain, to see which plane its landing chip forwards it on (scenarios 2 and 3)
struct Probe {
    uint64_t from_asic = 0;  // the sending domain's port it leaves by
    uint64_t to_asic = 0;
    uint64_t landing_asic = 0;
    uint32_t from_chan = 0;
    uint32_t own_chan = 0;    // the landing chip's router toward to_asic on the plane it lands on (even chips stay)
    uint32_t other_chan = 0;  // ... on the plane odd chips move to: the scatter partner's, or the split aux link's
    uint32_t scatter = 1;     // scenario 2 (else 3)
    uint32_t odd = 0;
    uint32_t planner = 0;  // the world rank that planned it, and checks it
};
static_assert(std::has_unique_object_representations_v<Probe>);

// One stream a side sends: to its peer's chip `to`, into slot `slot` there.
struct Stream {
    uint64_t to = 0;
    uint32_t slot = 0;
    uint32_t reserved = 0;
};
static_assert(std::has_unique_object_representations_v<Stream>);

// A router's init postcode (EDMStatus) and inter-domain state, for a router that has not settled.
void log_router(const InterDomainPort& port) {
    auto& context = MetalContext::instance();
    const auto& control_plane = context.get_control_plane();
    const auto& config = control_plane.get_fabric_context().get_builder_context().get_fabric_router_config();
    const ChipId chip = control_plane.get_physical_chip_id_from_fabric_node_id(port.node);
    const tt_cxy_pair core(chip, context.get_cluster().get_virtual_eth_core_from_channel(chip, port.eth_chan));
    uint32_t status = 0;
    context.get_cluster().read_core(&status, sizeof(status), core, config.edm_status_address);
    std::string semaphores;
    for (size_t ch = 0; ch < builder_config::num_max_sender_channels; ++ch) {
        uint32_t value = 0;
        context.get_cluster().read_core(
            &value, sizeof(value), core, config.sender_channels_connection_semaphore_address[ch]);
        semaphores += " " + std::to_string(value);
    }
    log_warning(
        tt::LogTest,
        "{} chan {} plane {} ({}): state {}, edm status {:#x}, sender connection semaphores{}",
        port.node,
        int(port.eth_chan),
        port.plane,
        port.link_trained ? "live" : "relaying",
        enchantum::to_string(get_inter_domain_control(port).state),
        status,
        semaphores);
}

// Waits for every routed port's router to settle: DRAIN where its link is up, RELAY where it relays.
bool wait_settled(const std::vector<InterDomainPort>& ports) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto settled = [](const InterDomainPort& p) {
        return get_inter_domain_control(p).state ==
               (p.link_trained ? InterDomainState::DRAIN : InterDomainState::RELAY);
    };
    while (!std::all_of(ports.begin(), ports.end(), settled)) {
        if (std::chrono::steady_clock::now() > deadline) {
            for (const auto& p : ports) {
                log_router(p);
            }
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

// domain + 1: the same words as with domains numbered from 1
uint32_t relay_pattern(uint32_t domain, uint32_t slot, uint32_t round, uint32_t i) {
    return ((domain + 1) << 24) ^ (slot << 16) ^ (round << 12) ^ (i * 0x9E3779B9u);
}

using TxCounts = std::map<std::pair<uint64_t, uint32_t>, uint64_t>;

// One chip's fabric routers' packets sent over their links so far, by (asic, eth channel); empty without bandwidth
// telemetry.
TxCounts packets_sent_by_asic(const distributed::MeshDevice& mesh, uint64_t asic, FabricNodeId node) {
    TxCounts sent;
    for (const auto& sample : read_fabric_telemetry(mesh, node)) {
        if (sample.snapshot.dynamic_info &&
            telemetry_stat_enabled(sample.snapshot.static_info.supported_stats, FabricTelemetryStatistic::Bandwidth)) {
            sent[{asic, sample.channel_id}] = sample.snapshot.dynamic_info->tx_bandwidth.packets_sent;
        }
    }
    return sent;
}

// Packets sent on (ASIC, channel) between samples, or no value if either sample lacks that link.
std::optional<uint64_t> tx_delta(const TxCounts& before, const TxCounts& after, std::pair<uint64_t, uint32_t> link) {
    const auto a = after.find(link);
    const auto b = before.find(link);
    if (a == after.end() || b == before.end()) {
        return std::nullopt;
    }
    return a->second - b->second;
}

class AbortOnFatalFailure : public ::testing::EmptyTestEventListener {
public:
    void OnTestPartResult(const ::testing::TestPartResult& result) override {
        if (result.fatally_failed()) {
            std::fflush(nullptr);
            std::abort();
        }
    }
};

// Each domain is one MPI sub-context (one process per mesh, or per host of a mesh, of its MGD); ranks exchange host
// metadata over the world communicator.
//   - Sanity, AllPairs: every chip of each domain sends to every chip of the other, over a cable this mesh can reach.
//     Without VC1 pass-through that is its own mesh and its neighbours. With pass-through (a domain whose meshes are
//     more than one hop apart) it is every mesh in this mesh's inter-mesh component. The packet rides VC0 in the
//     source mesh, VC1 through later meshes of the source domain to the cable, and VC2 across the destination domain.
//     A chip that is itself this mesh's exit toward a farther cable injects on VC0 onto that inter-mesh link: the
//     unicast map is local-deliver, and the next mesh's landing rebuilds it. An interior chip's packet reaches that
//     same exit with a local-deliver map, and the edge router's exit_action turns it onto the same VC0 link.
//     A sending chip and cable at a time (Sanity), or all together (AllPairs).
//   - Routes: from each exit chip to every chip of the other domain, all together, then the packets each router sent
//     checked against VC2's routes over the domain's mesh.
//   - RelayingPlanes: the routing plane mismatch scenarios (run_relaying_planes).
class InterDomain : public ::testing::Test {
protected:
    inline static ::testing::TestEventListener* abort_listener_ = nullptr;

    DomainProtocol protocol_;
    FabricConfig fabric_ = FabricConfig::DISABLED;
    std::optional<uint8_t> routing_planes_;
    FabricRouterConfig router_config_;
    bool fused_ = false;
    uint32_t payload_ = 0;       // this domain's packets' payload
    uint32_t peer_payload_ = 0;  // the peer domain's, from its ports' metadata
    std::shared_ptr<distributed::MeshDevice> mesh_;
    uint32_t domain_ = 0;
    uint32_t peer_domain_ = 0;
    uint32_t my_mesh_ = 0;
    uint32_t closes_ = 0;
    std::optional<uint32_t> late_domain_;
    bool active_ = false;
    bool saved_graph_builder_ = false;
    bool saved_inter_domain_ = false;

    LocalChipMap chips_;
    CableMap cables_;
    std::optional<CableFlowSnapshot> idle_;
    RxMap local_rx_;
    RxMap peer_rx_;

    static void SetUpTestSuite() {
        if (DistributedContext::get_world_context()->subcontext_count() >= 2) {
            abort_listener_ = new AbortOnFatalFailure();
            ::testing::UnitTest::GetInstance()->listeners().Append(abort_listener_);
        }
    }

    static void TearDownTestSuite() {
        if (abort_listener_ != nullptr) {
            delete ::testing::UnitTest::GetInstance()->listeners().Release(abort_listener_);
            abort_listener_ = nullptr;
        }
    }

    void SetUp() override {
        protocol_.world = DistributedContext::get_world_context();
        if (protocol_.world->subcontext_count() < 2) {
            GTEST_SKIP() << "needs two MPI sub-contexts: see run_inter_domain_sanity.sh";
        }
        ASSERT_EQ(protocol_.world->subcontext_count(), 2);
        const auto sub_id = protocol_.world->subcontext_id();
        ASSERT_TRUE(sub_id.has_value());
        domain_ = static_cast<uint32_t>(**sub_id);
        ASSERT_LT(domain_, 2u);
        peer_domain_ = 1u - domain_;
        protocol_.domain = domain_;
        protocol_.local = DistributedContext::get_current_world();
        ASSERT_EQ(protocol_.world->local_to_world_rank(*sub_id, protocol_.local->rank()), protocol_.world->rank());
        protocol_.peer_leader =
            protocol_.world->local_to_world_rank(SubcontextId{static_cast<int>(peer_domain_)}, Rank{0});
        if (auto seconds = env_u32("TT_INTER_DOMAIN_DEADLINE_S")) {
            protocol_.timeout = std::chrono::seconds(*seconds);
        }

        auto& rto = MetalContext::instance().rtoptions();
        saved_graph_builder_ = rto.get_fabric_graph_builder();
        saved_inter_domain_ = rto.get_fabric_inter_domain();
        active_ = true;
        rto.set_fabric_graph_builder(true);
        rto.set_fabric_inter_domain(true);

        // TT_INTER_DOMAIN_FABRIC: FABRIC_2D by default, or a torus
        const char* fabric_env = std::getenv("TT_INTER_DOMAIN_FABRIC");
        const auto fabric = enchantum::cast<FabricConfig>(fabric_env ? fabric_env : "FABRIC_2D");
        ASSERT_TRUE(fabric.has_value()) << "unknown TT_INTER_DOMAIN_FABRIC " << (fabric_env ? fabric_env : "");
        // TT_INTER_DOMAIN_ROUTING_PLANES_<domain>: this domain routes on fewer planes than it has links
        const auto routing_planes = env_u32(("TT_INTER_DOMAIN_ROUTING_PLANES_" + std::to_string(domain_)).c_str());
        ASSERT_TRUE(!routing_planes || (*routing_planes >= 1 && *routing_planes <= 255))
            << "TT_INTER_DOMAIN_ROUTING_PLANES_" << domain_ << "=" << *routing_planes << ": a plane count is 1 to 255";
        fabric_ = *fabric;
        routing_planes_ = routing_planes;
        // TT_INTER_DOMAIN_PAYLOAD_BYTES_<domain>: a peer with smaller packets gets each of this domain's split.
        // TT_INTER_DOMAIN_FUSED=1: each packet's write fused with a semaphore increment, the semaphore checked against
        // the packets sent (and left at 0 otherwise).
        router_config_ = router_config_from_env(domain_);
        fused_ = env_u32("TT_INTER_DOMAIN_FUSED").value_or(0) != 0;
        const std::string_view test = ::testing::UnitTest::GetInstance()->current_test_info()->name();
        if (test == "LateJoin") {
            late_domain_ = 1;
        } else if (test == "LateJoinReverse") {
            late_domain_ = 0;
        }
        protocol_.world->barrier();
        if (domain_ != late_domain_) {
            open_domain();
        }
    }

    // All ranks in this domain open one epoch together. No peer participation is required.
    void open_domain() {
        ASSERT_FALSE(mesh_) << "domain " << domain_ << " already open at epoch " << protocol_.epoch;
        protocol_.local->barrier();
        SetFabricConfig(
            fabric_,
            FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
            routing_planes_,
            FabricTensixConfig::DISABLED,
            FabricUDMMode::DISABLED,
            FabricManagerMode::DEFAULT,
            router_config_);
        mesh_ =
            distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
        my_mesh_ = *mesh_->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
        payload_ = static_cast<uint32_t>(
            MetalContext::instance().get_control_plane().get_fabric_context().get_fabric_max_payload_size_bytes());
        ASSERT_LT(protocol_.epoch, std::numeric_limits<uint32_t>::max()) << "domain " << domain_;
        ++protocol_.epoch;
        log_info(
            tt::LogTest,
            "world rank {}: domain {}, mesh {}, epoch {}, {} B packets{}",
            *protocol_.world->rank(),
            domain_,
            my_mesh_,
            protocol_.epoch,
            payload_,
            fused_ ? ", fused with a semaphore increment" : "");
        discover_local_chips();
    }

    // All local ranks retire the epoch after workloads and cable users have finished.
    void close_domain() {
        ASSERT_TRUE(mesh_) << "domain " << domain_ << " is closed at epoch " << protocol_.epoch;
        protocol_.local->barrier();
        cables_.clear();
        idle_.reset();
        chips_.clear();
        local_rx_.clear();
        peer_rx_.clear();
        ASSERT_TRUE(mesh_->close()) << "failed to close domain " << domain_ << " at epoch " << protocol_.epoch;
        mesh_.reset();
        SetFabricConfig(FabricConfig::DISABLED);
        ++closes_;
        log_info(tt::LogTest, "domain {} closed epoch {}", domain_, protocol_.epoch);
    }

    void TearDown() override {
        if (!active_) {
            return;
        }
        if (mesh_) {
            close_domain();
        }
        EXPECT_EQ(closes_, protocol_.epoch) << "domain " << domain_ << " must close every opened mesh once";
        protocol_.world->barrier();
        auto& rto = MetalContext::instance().rtoptions();
        rto.set_fabric_graph_builder(saved_graph_builder_);
        rto.set_fabric_inter_domain(saved_inter_domain_);
        active_ = false;
    }

    // Both domains rebuild the cable and receive maps before connecting the current pair of epochs.
    void exchange_with_peer() {
        ASSERT_NO_FATAL_FAILURE(exchange_domain_ports());
        ASSERT_NO_FATAL_FAILURE(exchange_metadata_host_rx());
        check_idle_cables(idle_, snapshot_idle_cables());
        ASSERT_NO_FATAL_FAILURE(set_peer_payload());
    }

    // The peer domain's payload, from its cable ends' metadata: every cable must agree.
    void set_peer_payload() {
        ASSERT_FALSE(cables_.empty());
        const uint32_t header_bytes = cables_.begin()->second.exit.md.max_packet_size_bytes - payload_;
        peer_payload_ = payload_of(cables_.begin()->second.peer.md, header_bytes);
        for (const auto& [_, cable] : cables_) {
            ASSERT_EQ(payload_of(cable.peer.md, header_bytes), peer_payload_)
                << "domain " << peer_domain_ << " asic " << cable.peer.asic << " chan " << cable.peer.chan;
        }
        log_info(
            tt::LogTest, "domain {}: {} B packets, domain {}'s {} B", domain_, payload_, peer_domain_, peer_payload_);
    }

    // What a chip sends each chip of the other domain, and receives from each: a slot per pair holds either.
    uint32_t bytes() const { return kNumPackets * payload_; }
    uint32_t peer_bytes() const { return kNumPackets * peer_payload_; }
    uint32_t slot_bytes() const { return std::max(bytes(), peer_bytes()); }
    // A receive slot's semaphore: after the receiver's `senders` slots, one per slot.
    uint32_t sem_offset(size_t senders, uint32_t slot) const {
        return static_cast<uint32_t>(senders) * slot_bytes() + slot * kSemBytes;
    }
    // An invalid packet's payload, no larger than either domain's: a larger one that cannot be split is dropped by the
    // sending router (oversized_drops) before the receiver's checks see it.
    uint32_t rejected_payload() const { return std::min(payload_, peer_payload_); }
    // The region invalid packets target: after the receiver's `senders` slots and their semaphores.
    uint32_t rejected_offset(size_t senders) const { return sem_offset(senders, static_cast<uint32_t>(senders)); }

    // Both domains reconnect once per round without reopening either mesh.
    void run(
        Mode mode,
        uint32_t rounds = env_u32("TT_INTER_DOMAIN_ROUNDS").value_or(2),
        std::initializer_list<PacketFault> faults = {}) {
        if (mode == Mode::Routes) {
            // the routers count packets only when built with telemetry on, which TT_METAL_FABRIC_TELEMETRY sets
            const auto& rto = MetalContext::instance().rtoptions();
            ASSERT_TRUE(
                rto.get_enable_fabric_telemetry() && rto.get_fabric_telemetry_settings().enabled &&
                rto.get_fabric_telemetry_settings().stats_mask != 0)
                << "AllAtOnce reads router bandwidth telemetry: set TT_METAL_FABRIC_TELEMETRY, e.g. "
                   "\"chips=all;eth=all;erisc=all;stats=BANDWIDTH\" (run_inter_domain_sanity.sh does when TEST "
                   "can select AllAtOnce)";
        }

        for (uint32_t round = 0; round < rounds; ++round) {
            protocol_.begin_attempt();
            if (round == 0) {
                protocol_.announce(Lifecycle::Up);
            }
            serve_traffic(mode, round, faults);
            disconnect_peer_domain(round);
        }
    }

    // Both domains refresh metadata, connect, check one round and drain. The caller owns the disconnect.
    void serve_traffic(Mode mode, uint32_t round, std::initializer_list<PacketFault> faults = {}) {
        exchange_with_peer();
        const auto sends = plan_sends(mode);
        std::vector<SentRecord> planned;
        for (const auto& send : sends) {
            for (uint64_t to : send.to) {
                planned.push_back({send.from, send.cable->peer.asic, to});
            }
        }
        const auto peer_plan = protocol_.all_gather_by_domain<SentRecord>(RecordKind::Planned, planned).second;
        const std::set<SentRecord> expected(peer_plan.begin(), peer_plan.end());
        ASSERT_FALSE(expected.empty()) << "no planned sends from domain " << peer_domain_;
        ASSERT_EQ(expected.size(), peer_plan.size()) << "duplicate planned transfers from domain " << peer_domain_;
        log_info(
            tt::LogTest,
            "domain {} round {}: sequence {}, local epoch {}, peer epoch {}",
            domain_,
            round,
            protocol_.sequence,
            protocol_.epoch,
            protocol_.peer_epoch);
        clear_local_rx_buffers(faults.size() != 0);
        const ChannelTelemetryMap before =
            (mode == Mode::Routes) ? packets_sent(*mesh_, chips_) : ChannelTelemetryMap{};
        uint32_t expected_refusals = 0;
        uint32_t packets_per_fault = 0;
        if (faults.size() != 0) {
            std::set<uint32_t> meshes;
            for (const auto& [_, rx] : local_rx_) {
                meshes.insert(rx.mesh);
            }
            packets_per_fault = static_cast<uint32_t>(kRejectedPackets * cables_.size() * meshes.size());
            expected_refusals = refused_packets();
        }
        ASSERT_NO_FATAL_FAILURE(connect_peer_domain(round));
        for (const auto fault : faults) {
            send_invalid_packets(round, fault);
            expected_refusals += packets_per_fault;
            protocol_.world->barrier();
            EXPECT_EQ(refused_packets(expected_refusals), expected_refusals) << "fault " << static_cast<int>(fault);
        }
        const auto my_sent = enqueue_sends(mode, round, sends);
        stop_new_requests(round, my_sent, expected);
        verify_received_sends(mode, round, expected, protocol_.timeout);
        if (mode == Mode::Routes) {
            ASSERT_NO_FATAL_FAILURE(verify_vc2_routes(round, expected, before));
        }

        distributed::Finish(mesh_->mesh_command_queue(0));
        protocol_.announce(Lifecycle::Finished);
        ASSERT_NO_FATAL_FAILURE(wait_outstanding(round, idle_.value(), protocol_.timeout));
        if (faults.size() != 0) {
            EXPECT_EQ(refused_packets(), expected_refusals) << "valid traffic changed the refusal count";
            const uint32_t offset = rejected_offset(peer_rx_.size());
            for (const auto& [asic, chip] : chips_) {
                const auto got = read_worker_l1(
                    chip.id, kCore, local_rx_.at(asic).addr + offset, kRejectedPackets * rejected_payload());
                EXPECT_TRUE(std::all_of(got.begin(), got.end(), [](uint32_t w) { return w == 0; }))
                    << "round " << round << ": a rejected packet landed on " << chip.node;
            }
        }
    }

    // Collective on the receiving domain. Splits and relays can move a refusal to another cable.
    // With a target, poll until it is reached or any rank times out. Counts wrap modulo 2^32.
    uint32_t refused_packets(std::optional<uint32_t> target = std::nullopt) const {
        const auto deadline = std::chrono::steady_clock::now() + protocol_.timeout;
        while (true) {
            uint32_t local = 0;
            for (const auto& [_, cable] : cables_) {
                if (cable.port) {
                    local += get_inter_domain_control(*cable.port).refused_packets;
                }
            }
            std::array<uint32_t, 2> sample{local, std::chrono::steady_clock::now() >= deadline};
            std::array<uint32_t, 2> total{};
            protocol_.local->all_reduce<uint32_t>(sample, total, distributed::multihost::ReduceOp::SUM);
            if (!target || total[0] == *target || total[1] != 0) {
                return total[0];
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Wait for one invalid batch per cable and peer mesh. The valid traffic uses the same links.
    void send_invalid_packets(uint32_t round, PacketFault fault) {
        std::map<uint32_t, uint64_t> chip_of_mesh;
        for (const auto& [asic, rx] : peer_rx_) {
            chip_of_mesh.try_emplace(rx.mesh, asic);
        }
        std::vector<SendSpec> sends;
        for (const auto& [_, cable] : cables_) {
            if (!cable.port) {
                continue;
            }
            for (const auto& [mesh, asic] : chip_of_mesh) {
                sends.push_back({cable.exit.asic, &cable, {asic}, fault});
            }
        }
        const auto sent = enqueue_sends(Mode::Sanity, round, sends);
        uint32_t submitted = static_cast<uint32_t>(sent.size());
        uint32_t total = 0;
        protocol_.local->all_reduce<uint32_t>({&submitted, 1}, {&total, 1}, distributed::multihost::ReduceOp::SUM);
        ASSERT_EQ(total, cables_.size() * chip_of_mesh.size()) << "domain " << domain_ << " invalid batches";
        for (const auto& send : sends) {
            EXPECT_EQ(get_inter_domain_control(*send.cable->port).state, InterDomainState::SERVICE_TRAFFIC)
                << send.cable->exit.asic;
        }
    }

    // Collective on the live domain. The receiver verifies the session payload before the peer may reopen.
    void verify_survivor_traffic(uint32_t round) const {
        ASSERT_TRUE(mesh_) << "domain " << domain_ << " has no survivor mesh";
        ASSERT_FALSE(local_rx_.empty()) << "domain " << domain_ << " has no receive chips";
        if (local_rx_.size() == 1) {
            log_info(
                tt::LogTest, "domain {} sequence {}: single chip, no survivor transfer", domain_, protocol_.sequence);
            return;
        }

        const auto& src = local_rx_.begin()->second;
        const auto second = std::next(local_rx_.begin());
        const auto same_mesh =
            std::find_if(second, local_rx_.end(), [&](const auto& entry) { return entry.second.mesh == src.mesh; });
        const auto& dst = (same_mesh == local_rx_.end() ? second : same_mesh)->second;
        const FabricNodeId from{MeshId{src.mesh}, src.chip};
        const FabricNodeId to{MeshId{dst.mesh}, dst.chip};
        ASSERT_NE(from, to) << "survivor endpoints must be distinct";

        const uint32_t words = bytes() / sizeof(uint32_t);
        std::vector<uint32_t> payload(words);
        for (uint32_t i = 0; i < words; ++i) {
            payload[i] = pattern(protocol_, domain_, src.asic, dst.asic, round, i);
        }
        const auto receiver = chips_.find(dst.asic);
        if (receiver != chips_.end()) {
            write_worker_l1(receiver->second.id, kCore, dst.addr, std::vector<uint32_t>(words, 0));
        }
        protocol_.local->barrier();
        if (const auto sender = chips_.find(src.asic); sender != chips_.end()) {
            const auto links = get_forwarding_link_indices(*mesh_, from, to);
            ASSERT_FALSE(links.empty()) << "no survivor route from " << from << " to " << to;
            const uint32_t base = mesh_->allocator()->get_base_allocator_addr(HalMemType::L1);
            const CoreCoord core{1, 0};
            write_worker_l1(sender->second.id, core, base + kSrcOffset, payload);
            Program program = CreateProgram();
            const auto kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                core,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::RISCV_0_default,
                    .defines = {{"FABRIC_2D", "1"}}});
            constexpr uint32_t local_unicast = 3;
            std::vector<uint32_t> args = {
                base + kSrcOffset,
                base + kHeaderOffset,
                kNumPackets,
                payload_,
                0,  // not fused
                local_unicast,
                dst.chip,
                dst.mesh,
                0,
                1,
                dst.x,
                dst.y,
                dst.addr,
                dst.mesh,
                dst.chip,
                0};  // no semaphore
            append_fabric_connection_rt_args(*mesh_, from, to, links.front(), program, core, args);
            SetRuntimeArgs(program, kernel, core, args);
            distributed::MeshWorkload workload;
            workload.add_program(distributed::MeshCoordinateRange(sender->second.coord), std::move(program));
            distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, true);
        }
        protocol_.local->barrier();
        uint32_t checked = 0;
        if (receiver != chips_.end()) {
            const auto deadline = std::chrono::steady_clock::now() + protocol_.timeout;
            while (read_worker_l1(receiver->second.id, kCore, dst.addr, bytes()) != payload) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                    << "domain " << domain_ << " sequence " << protocol_.sequence << " survivor transfer " << from
                    << " to " << to << " failed";
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            checked = words;
        }
        uint32_t total = 0;
        protocol_.local->all_reduce<uint32_t>({&checked, 1}, {&total, 1}, distributed::multihost::ReduceOp::SUM);
        ASSERT_EQ(total, words) << "domain " << domain_ << " must verify exactly one survivor transfer";
        log_info(
            tt::LogTest,
            "domain {} sequence {} epoch {}: survivor {} to {} checked {} words",
            domain_,
            protocol_.sequence,
            protocol_.epoch,
            from,
            to,
            total);
    }

    // Each entry names the domain to close after a verified connection. A permanent departure ends the case.
    void run_peer_restart(std::initializer_list<uint32_t> departures, bool permanent = false) {
        ASSERT_FALSE(std::empty(departures)) << "a restart requires a departing domain";
        ASSERT_TRUE(!permanent || departures.size() == 1) << "a permanent leave must end the case";
        protocol_.begin_attempt();
        protocol_.announce(Lifecycle::Up);
        uint32_t round = 0;
        for (uint32_t leaving : departures) {
            ASSERT_LT(leaving, 2u) << "departing domain must be 0 or 1";
            serve_traffic(Mode::Sanity, round);
            if (domain_ == leaving) {
                protocol_.announce(Lifecycle::Leaving, Reply::None);
            } else {
                protocol_.await(Lifecycle::Leaving);
            }
            disconnect_peer_domain(round);
            if (domain_ == leaving) {
                close_domain();
                protocol_.announce(Lifecycle::Down, Reply::None);
                if (!permanent) {
                    protocol_.await(Lifecycle::Resume);
                }
            } else {
                protocol_.await(Lifecycle::Down);
                log_info(
                    tt::LogTest,
                    "domain {} sequence {}: received Down from domain {}",
                    domain_,
                    protocol_.sequence,
                    leaving);
                verify_survivor_traffic(round);
                if (!permanent) {
                    log_info(
                        tt::LogTest,
                        "domain {} sequence {}: sending Resume to domain {}",
                        domain_,
                        protocol_.sequence,
                        leaving);
                    protocol_.announce(Lifecycle::Resume, Reply::None);
                }
            }
            if (permanent) {
                EXPECT_EQ(protocol_.epoch, 1u);
                EXPECT_EQ(mesh_ == nullptr, domain_ == leaving);
                return;
            }

            ++round;
            protocol_.begin_attempt();
            if (domain_ == leaving) {
                open_domain();
                protocol_.announce(Lifecycle::Up, Reply::None);
            } else {
                ASSERT_LT(protocol_.peer_epoch, std::numeric_limits<uint32_t>::max()) << "domain " << peer_domain_;
                ++protocol_.peer_epoch;
                protocol_.await(Lifecycle::Up);
            }
        }
        serve_traffic(Mode::Sanity, round);
        disconnect_peer_domain(round);
        EXPECT_EQ(protocol_.epoch, 1u + std::ranges::count(departures, domain_));
        EXPECT_EQ(protocol_.peer_epoch, 1u + std::ranges::count(departures, peer_domain_));
    }

    // Both domains retire their meshes twice, exchanging Up after every open.
    void run_both_reopen() {
        for (uint32_t round = 0; round < 3; ++round) {
            if (round != 0) {
                close_domain();
                open_domain();
                ++protocol_.peer_epoch;
            }
            protocol_.begin_attempt();
            ASSERT_EQ(protocol_.epoch, round + 1);
            protocol_.announce(Lifecycle::Up);
            serve_traffic(Mode::Sanity, round);
            disconnect_peer_domain(round);
        }
    }

    // The late domain waits for Up before opening and confirms its epoch through metadata.
    void run_late_join() {
        ASSERT_TRUE(late_domain_.has_value());
        protocol_.begin_attempt();
        if (domain_ == late_domain_) {
            ASSERT_FALSE(mesh_);
            protocol_.await(Lifecycle::Up);
            open_domain();
        } else {
            protocol_.announce(Lifecycle::Up, Reply::None);
        }
        ASSERT_EQ(protocol_.epoch, 1u);
        serve_traffic(Mode::Sanity, 0);
        disconnect_peer_domain(0);
    }

    // Routing plane mismatch (scenarios 1 to 4): every routed port, live or relaying, carries streams into the peer
    // domain; the last round sends probes, one at a time, to see the plane each lands on. With `credit_order`, one
    // connection checks instead the worker credits of a router splitting onto its aux link (scenario 3).
    void run_relaying_planes(bool credit_order = false) {
        const bool planes_down = !MetalContext::instance().rtoptions().get_fabric_inter_domain_down_planes().empty();
        const bool fewer_planes = env_u32("TT_INTER_DOMAIN_ROUTING_PLANES_0").has_value() ||
                                  env_u32("TT_INTER_DOMAIN_ROUTING_PLANES_1").has_value();
        // TT_INTER_DOMAIN_AS_FOUND=1: the topology's own mismatches (a Galaxy's sides with more links than planes have
        // aux routers with no knob set)
        const bool as_found = env_u32("TT_INTER_DOMAIN_AS_FOUND").value_or(0) == 1;
        if (!fewer_planes && !as_found && (credit_order || !planes_down)) {
            GTEST_SKIP() << "needs " << (credit_order ? "" : "TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES, ")
                         << "TT_INTER_DOMAIN_ROUTING_PLANES_<domain> "
                            "or TT_INTER_DOMAIN_AS_FOUND=1";
        }
        protocol_.begin_attempt();
        const int my_rank = *protocol_.world->rank();
        const auto sub_sizes = protocol_.world->subcontext_sizes();
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& cluster = MetalContext::instance().get_cluster();
        const uint32_t base = mesh_->allocator()->get_base_allocator_addr(HalMemType::L1);

        // routed ports, in (asic, chan) order: a stream's slot is its port's index
        std::vector<InterDomainPort> ports;
        std::vector<RoutedPort> mine_routed;
        for (const auto& port : get_inter_domain_ports(*mesh_)) {
            if (port.has_router) {
                ports.push_back(port);
            }
        }
        std::sort(ports.begin(), ports.end(), [](const auto& a, const auto& b) {
            return std::pair{get_inter_domain_port_asic(a), a.eth_chan} <
                   std::pair{get_inter_domain_port_asic(b), b.eth_chan};
        });
        ASSERT_TRUE(wait_settled(ports)) << "a router did not reach DRAIN (live) or RELAY (relaying)";
        size_t relaying = 0;
        for (const auto& port : ports) {
            mine_routed.push_back(RoutedPort{
                .asic = get_inter_domain_port_asic(port),
                .peer_asic = port.peer_asic,
                .chan = port.eth_chan,
                .peer_chan = port.peer_chan,
                .plane = port.plane,
                .live = port.link_trained,
                .owned = port.owns_plane,
                .split_owner = port.split_owner_chan ? static_cast<int32_t>(*port.split_owner_chan) : -1,
                .md = get_inter_domain_metadata(port, domain_)});
            EXPECT_EQ(
                get_inter_domain_control(port).state,
                port.link_trained ? InterDomainState::DRAIN : InterDomainState::RELAY)
                << port.node << " chan " << int(port.eth_chan);
            relaying += !port.link_trained;
        }
        log_info(
            tt::LogTest, "domain {} mesh {}: {} routed ports, {} relaying", domain_, my_mesh_, ports.size(), relaying);

        std::vector<RxInfo> my_rx;
        for (const auto& [asic, chip] : chips_) {
            const auto core = cluster.get_virtual_coordinate_from_logical_coordinates(chip.id, kCore, CoreType::WORKER);
            my_rx.push_back(RxInfo{
                .asic = asic,
                .x = static_cast<uint32_t>(core.x),
                .y = static_cast<uint32_t>(core.y),
                .addr = base + kRelayDstOffset,
                .mesh = *chip.node.mesh_id,
                .chip = chip.node.chip_id,
                .reserved = 0});
        }
        // both domains' routed ports and receive cores, every process's (EXCHANGE_METADATA_HOST)
        auto [domain_routed, peer_routed] =
            protocol_.all_gather_by_domain<RoutedPort>(RecordKind::RoutedPorts, mine_routed);
        const auto [domain_rx_all, peer_rx_all] = protocol_.all_gather_by_domain<RxInfo>(RecordKind::Receivers, my_rx);
        RxMap rx, domain_rx, peer_rx;
        for (const auto& r : my_rx) {
            rx.emplace(r.asic, r);
        }
        for (const auto& r : domain_rx_all) {
            ASSERT_TRUE(domain_rx.emplace(r.asic, r).second) << "duplicate asic " << r.asic << " in domain " << domain_;
        }
        for (const auto& r : peer_rx_all) {
            ASSERT_TRUE(peer_rx.emplace(r.asic, r).second)
                << "duplicate asic " << r.asic << " in domain " << peer_domain_;
        }
        const auto by_port = [](const RoutedPort& a, const RoutedPort& b) {
            return std::pair{a.asic, a.chan} < std::pair{b.asic, b.chan};
        };
        std::sort(domain_routed.begin(), domain_routed.end(), by_port);
        std::sort(peer_routed.begin(), peer_routed.end(), by_port);

        if (!credit_order) {
            // Whether this host's wiring can show the scenario, decided from records every process holds alike, so
            // every process skips or none does (a skip after a collective would leave the others waiting on the next).
            const auto any = [&](auto pred) {
                return std::any_of(domain_routed.begin(), domain_routed.end(), pred) ||
                       std::any_of(peer_routed.begin(), peer_routed.end(), pred);
            };
            if (planes_down) {
                // each end numbers its planes in its own link order: on wiring that doesn't keep that order across the
                // cable (a cross-wired P300 QuietBox) the two ends take different links down
                const bool ends_disagree =
                    std::any_of(domain_routed.begin(), domain_routed.end(), [&](const RoutedPort& p) {
                        const auto* q = find_port(peer_routed, p.peer_asic, p.peer_chan);
                        return q != nullptr && q->peer_asic == p.asic && q->peer_chan == p.chan && q->live != p.live;
                    });
                if (ends_disagree) {
                    GTEST_SKIP() << "the two ends of a cable number their planes differently on this host's wiring, so "
                                    "TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES takes down different links at each end";
                }
                // a domain whose down links are past its chips' planes has no router on them, so none relays there
                if (!any([](const RoutedPort& p) { return p.live == 0; })) {
                    GTEST_SKIP() << "no relaying router in either domain: the down planes are past this host's links";
                }
            } else {
                // scenarios 3 and 4: a side with more links than its domain's planes builds aux routers; on one plane
                // the domain's mesh has no routers to carry an aux link's traffic
                if (!any([](const RoutedPort& p) { return p.live != 0 && p.owned == 0; })) {
                    GTEST_SKIP() << "no aux router in either domain: no side has more links than its domain's planes";
                }
                const auto planes_of = [](const std::vector<RoutedPort>& v) {
                    std::set<uint32_t> planes;
                    for (const auto& p : v) {
                        if (p.owned != 0) {
                            planes.insert(p.plane);
                        }
                    }
                    return planes.size();
                };
                if (std::min(planes_of(domain_routed), planes_of(peer_routed)) < 2) {
                    GTEST_SKIP()
                        << "a domain routes on one plane: its mesh has no routers to carry an aux link's traffic";
                }
            }
        }

        // every live link, matched to its far end; both ends must agree it is live
        std::vector<std::pair<InterDomainPort, RoutedPort>> cables;
        for (size_t i = 0; i < ports.size(); ++i) {
            const auto& p = mine_routed[i];
            const auto* q = find_port(peer_routed, p.peer_asic, p.peer_chan);
            if (q != nullptr && q->peer_asic == p.asic && q->peer_chan == p.chan) {
                if (!credit_order) {
                    ASSERT_EQ(q->live, p.live)
                        << "the two ends of chan " << p.chan << " disagree on whether it is down";
                }
                if (p.live != 0 && q->live != 0) {
                    cables.emplace_back(ports[i], *q);
                }
            }
        }
        // connects and disconnects block on the far end: both domains take the links in one order, the lower domain's
        // end's
        std::sort(cables.begin(), cables.end(), [lower = domain_ < peer_domain_](const auto& a, const auto& b) {
            const auto key = [lower](const std::pair<InterDomainPort, RoutedPort>& c) {
                return lower ? std::pair{c.second.peer_asic, c.second.peer_chan}
                             : std::pair{c.second.asic, c.second.chan};
            };
            return key(a) < key(b);
        });
        if (credit_order) {
            check_split_credit_order(ports, domain_routed, peer_routed, domain_rx, peer_rx, cables, base);
            return;
        }

        // those of a domain's ports that lead into the other domain (not to a mesh of its own, or a chip in neither): a
        // stream's slot is its port's index here, times three
        auto into = [](const std::vector<RoutedPort>& routed, const RxMap& other_rx) {
            std::vector<RoutedPort> v;
            std::copy_if(routed.begin(), routed.end(), std::back_inserter(v), [&](const RoutedPort& p) {
                return other_rx.contains(p.peer_asic);
            });
            return v;
        };
        const std::vector<RoutedPort> domain_slotted = into(domain_routed, peer_rx);
        const std::vector<RoutedPort> peer_slotted = into(peer_routed, domain_rx);
        ASSERT_LE(domain_slotted.size() * 3, kRelayMaxSlots);
        ASSERT_LE(peer_slotted.size() * 3, kRelayMaxSlots);
        // each domain's relay packets: kRelayPacketSize, or its payload where smaller (a peer with smaller packets
        // gets them split, by the routers owning planes and their aux routers alike); a stream is kRelayPackets of them
        ASSERT_FALSE(mine_routed.empty() || peer_routed.empty());
        const uint32_t header_bytes = mine_routed.front().md.max_packet_size_bytes - payload_;
        const uint32_t peer_payload = payload_of(peer_routed.front().md, header_bytes);
        const uint32_t relay_packet = std::min(kRelayPacketSize, payload_);
        const uint32_t relay_bytes = kRelayPackets * relay_packet;
        const uint32_t peer_relay_bytes = kRelayPackets * std::min(kRelayPacketSize, peer_payload);
        log_info(
            tt::LogTest,
            "domain {}: {} B payload, {} B relay packets; peer domain {}: {} B payload",
            domain_,
            payload_,
            relay_packet,
            peer_domain_,
            peer_payload);
        // this process's port i sends into slots slot_base[i] + 0..2 (where it leads into the peer domain)
        std::vector<uint32_t> slot_base;
        for (const auto& p : mine_routed) {
            const auto it = std::find_if(domain_slotted.begin(), domain_slotted.end(), [&](const RoutedPort& q) {
                return q.asic == p.asic && q.chan == p.chan;
            });
            slot_base.push_back(
                it == domain_slotted.end() ? ~0u : 3 * static_cast<uint32_t>(it - domain_slotted.begin()));
        }

        ASSERT_TRUE(!cables.empty() || ports.empty())
            << "domain " << domain_ << " mesh " << my_mesh_ << ": routed ports but no live cable";

        const uint32_t rounds = env_u32("TT_INTER_DOMAIN_ROUNDS").value_or(2);

        // The last round sends probes, one at a time: a stream into the peer's chip other than the one it lands on.
        // Only it is in flight, so the landing chip's routers toward its destination show the plane it took: even chips
        // stay on the plane they land on, odd ones move to the scatter partner's plane (scenario 2, by chip; by
        // address, both) or, split off by the peer, arrive on its aux link's plane (scenario 3). Each domain plans the
        // probes into itself (it knows its routing); the peer sends them.
        std::vector<Probe> probes_into_me;
        if (!MetalContext::instance().rtoptions().get_enable_fabric_telemetry()) {
            log_warning(
                tt::LogTest,
                "no fabric telemetry (TT_METAL_FABRIC_TELEMETRY, on the domain's own links): the scatter check is "
                "skipped");
        } else {
            // An arrival crosses the domain on VC2, which routes on the domain's own grid. Where that is the workload's
            // one mesh, the workload's routing gives the landing chip's first hop; where the workload splits the domain
            // into meshes, it does only toward a neighbor on both (the link between them is the first hop on either
            // grid).
            const auto& domain_grid = control_plane.get_fabric_context().get_inter_domain_mesh();
            const bool one_grid = !domain_grid.translates();
            // one even and one odd destination off the landing chip, where its first hop has both planes
            auto plan = [&](const RoutedPort& from, uint64_t landing_asic, uint32_t own, uint32_t other, bool scatter) {
                const auto& landing = chips_.at(landing_asic).node;
                std::array<bool, 2> have{};
                for (const auto& [to_asic, to_chip] : chips_) {
                    const auto& to = to_chip.node;
                    const bool odd = (to.chip_id & 1u) != 0;
                    if (to_asic == landing_asic || have[odd]) {
                        continue;
                    }
                    const auto out = control_plane.get_forwarding_direction(landing, to);
                    if (!out) {
                        continue;
                    }
                    if (!one_grid) {
                        const auto next = control_plane.get_chip_neighbors(landing, *out);
                        const auto it = next.find(to.mesh_id);
                        if (it == next.end() ||
                            std::find(it->second.begin(), it->second.end(), to.chip_id) == it->second.end() ||
                            !domain_grid.direction(landing, to)) {
                            continue;
                        }
                    }
                    const auto chans = control_plane.get_active_fabric_eth_routing_planes_in_direction(landing, *out);
                    if (chans.size() <= std::max(own, other)) {
                        continue;
                    }
                    probes_into_me.push_back(Probe{
                        .from_asic = from.asic,
                        .to_asic = to_asic,
                        .landing_asic = landing_asic,
                        .from_chan = from.chan,
                        .own_chan = chans[own],
                        .other_chan = chans[other],
                        .scatter = scatter,
                        .odd = odd,
                        .planner = static_cast<uint32_t>(my_rank)});
                    have[odd] = true;
                }
            };
            // scenario 2: a live link here whose side has a down one lands on its plane and scatters onto the down
            // one's (the down planes in order relay into the live ones in order)
            std::map<std::pair<uint64_t, uint64_t>, std::pair<std::vector<const RoutedPort*>, std::vector<uint32_t>>>
                sides;
            for (const auto& p : mine_routed) {
                auto& [live, down] = sides[{p.asic, p.peer_asic}];
                if (p.live != 0) {
                    live.push_back(&p);
                } else {
                    down.push_back(p.plane);
                }
            }
            for (auto& [side, planes] : sides) {
                auto& [live, down] = planes;
                std::sort(live.begin(), live.end(), [](const auto* a, const auto* b) { return a->plane < b->plane; });
                std::sort(down.begin(), down.end());
                for (size_t k = 0; k < std::min(live.size(), down.size()); ++k) {
                    const auto* from = find_port(peer_routed, live[k]->peer_asic, live[k]->peer_chan);
                    if (live[k]->owned != 0 && from != nullptr && from->live != 0) {
                        plan(*from, live[k]->asic, live[k]->plane, down[k], true);
                    }
                }
            }
            // scenario 3: the peer's port owning a plane splits onto its aux link where that link's end here owns one
            for (const auto& x : peer_routed) {
                if (x.live == 0 || x.owned != 0 || x.split_owner < 0) {
                    continue;
                }
                const auto* lx = find_port(mine_routed, x.peer_asic, x.peer_chan);
                const auto* o = find_port(peer_routed, x.asic, static_cast<uint32_t>(x.split_owner));
                const auto* lo = o != nullptr ? find_port(mine_routed, o->peer_asic, o->peer_chan) : nullptr;
                if (lx != nullptr && lx->owned != 0 && o != nullptr && o->live != 0 && lo != nullptr &&
                    lo->owned != 0 && lo->asic == lx->asic) {
                    plan(*o, lx->asic, lo->plane, lx->plane, false);
                }
            }
        }
        // every process takes all the probes in one order: by planning rank, so those into domain 0 first. Each is
        // checked by the process that planned it, and sent by the peer's process that has its port.
        enum class Role { Check, Send, None };
        std::vector<std::pair<Role, Probe>> probes;
        const auto gathered_probes = all_gather_by_rank<Probe>(*protocol_.world, probes_into_me);
        for (int r = 0; r < static_cast<int>(gathered_probes.size()); ++r) {
            for (const auto& pr : gathered_probes[r]) {
                ASSERT_EQ(pr.planner, static_cast<uint32_t>(r)) << "a probe from rank " << r << " names planner "
                                                                << pr.planner;
                Role role = Role::None;
                if (r == my_rank) {
                    role = Role::Check;
                } else if (domain_of_rank(sub_sizes, r) == peer_domain_ && chips_.contains(pr.from_asic)) {
                    role = Role::Send;
                }
                probes.emplace_back(role, pr);
            }
        }
        log_info(
            tt::LogTest,
            "domain {} mesh {}: {} probes, {} into it",
            domain_,
            my_mesh_,
            probes.size(),
            probes_into_me.size());
        auto send_probe = [&](const Probe& pr, uint32_t slot, uint32_t probe_round) {
            const auto it = std::find_if(ports.begin(), ports.end(), [&](const InterDomainPort& port) {
                return get_inter_domain_port_asic(port) == pr.from_asic && port.eth_chan == pr.from_chan;
            });
            ASSERT_NE(it, ports.end()) << "the peer planned a probe out of asic " << pr.from_asic << " chan "
                                       << pr.from_chan << ", not a routed port here";
            const auto& to = peer_rx.at(pr.to_asic);
            const auto& from_chip = chips_.at(pr.from_asic);
            const CoreCoord core{0, 1};
            std::vector<uint32_t> data(relay_bytes / 4);
            for (uint32_t w = 0; w < data.size(); ++w) {
                data[w] = relay_pattern(domain_, slot, probe_round, w);
            }
            write_worker_l1(from_chip.id, core, base + kRelaySrcOffset, data);
            Program program = CreateProgram();
            const auto kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                core,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::RISCV_0_default,
                    .defines = {{"FABRIC_2D", "1"}}});
            std::vector<uint32_t> args = {
                base + kRelaySrcOffset,
                base + kHeaderOffset,
                kRelayPackets,
                relay_packet,
                static_cast<uint32_t>(fused_),
                0,  // straight out of its chip
                0,
                0,
                0,
                1,
                to.x,
                to.y,
                to.addr + slot * kRelayBytes,
                to.mesh,
                to.chip,
                to.addr + kRelaySemOffset + slot * kSemBytes};
            append_inter_domain_connection_rt_args(*it, program, core, args);
            SetRuntimeArgs(program, kernel, core, args);
            distributed::MeshWorkload workload;
            workload.add_program(distributed::MeshCoordinateRange(from_chip.coord), std::move(program));
            distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, true);
        };
        auto check_probe = [&](const Probe& pr, uint32_t slot, uint32_t probe_round, const auto& before) {
            // its bytes land first: then the landing chip has forwarded every packet
            uint32_t bad = 0;
            uint32_t increments = 0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            const ChipId to_chip = chips_.at(pr.to_asic).id;
            const uint32_t to_addr = rx.at(pr.to_asic).addr;
            do {
                const auto got = read_worker_l1(to_chip, kCore, to_addr + slot * kRelayBytes, peer_relay_bytes);
                increments =
                    read_worker_l1(to_chip, kCore, to_addr + kRelaySemOffset + slot * kSemBytes, sizeof(uint32_t))[0];
                bad = 0;
                for (uint32_t w = 0; w < peer_relay_bytes / 4; ++w) {
                    bad += got[w] != relay_pattern(peer_domain_, slot, probe_round, w);
                }
            } while ((bad != 0 || (fused_ && increments != kRelayPackets)) &&
                     std::chrono::steady_clock::now() < deadline);
            const auto& landing = chips_.at(pr.landing_asic).node;
            const auto& to = chips_.at(pr.to_asic).node;
            EXPECT_EQ(bad, 0u) << "probe from asic " << pr.from_asic << " chan " << pr.from_chan << " into " << to
                               << " via " << landing << ": " << bad << " bad words";
            if (fused_) {
                EXPECT_EQ(increments, kRelayPackets)
                    << "probe into " << to << ": semaphore increments, one a packet sent";
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const auto after = packets_sent_by_asic(*mesh_, pr.landing_asic, landing);
            const auto own = tx_delta(before, after, {pr.landing_asic, pr.own_chan});
            const auto other = tx_delta(before, after, {pr.landing_asic, pr.other_chan});
            ASSERT_TRUE(own && other) << landing << ": no telemetry on chan " << pr.own_chan << " or "
                                      << pr.other_chan;
            const char* what = pr.scatter != 0 ? "scatter partner" : "split aux";
            log_info(
                tt::LogTest,
                "probe into {} ({}) via {}: chan {} (landing plane) sent {}, chan {} ({}) sent {}",
                to,
                pr.odd != 0 ? "odd" : "even",
                landing,
                pr.own_chan,
                *own,
                pr.other_chan,
                what,
                *other);
            if (pr.odd != 0) {
                EXPECT_GT(*other, 0u) << landing << " toward " << to << ": an odd chip's traffic not on the " << what
                                      << " plane";
                EXPECT_EQ(*own, 0u) << landing << " toward " << to << ": an odd chip's traffic on the landing plane";
            } else {
                EXPECT_GT(*own, 0u) << landing << " toward " << to
                                    << ": an even chip's traffic not on the landing plane";
                EXPECT_EQ(*other, 0u) << landing << " toward " << to << ": an even chip's traffic on the " << what
                                      << " plane";
            }
        };
        // one probe in flight at a time: the checker reads its counters, the sender sends, the checker checks, and
        // every process waits for each step (three barriers per probe)
        auto run_probes = [&]() {
            for (size_t j = 0; j < probes.size(); ++j) {
                const auto& [role, pr] = probes[j];
                const uint32_t slot = j % kRelayMaxSlots;
                const uint32_t probe_round = 100 + static_cast<uint32_t>(j);
                TxCounts before;
                if (role == Role::Check) {
                    before = packets_sent_by_asic(*mesh_, pr.landing_asic, chips_.at(pr.landing_asic).node);
                }
                protocol_.world->barrier();
                if (role == Role::Send) {
                    send_probe(pr, slot, probe_round);
                }
                protocol_.world->barrier();
                if (role == Role::Check) {
                    check_probe(pr, slot, probe_round, before);
                }
                protocol_.world->barrier();
            }
        };

        for (uint32_t round = 0; round <= rounds; ++round) {
            if (round != 0) {
                protocol_.begin_attempt();
            }
            const bool far_only = round == rounds;
            auto step = [&](const std::string& what) {
                log_info(tt::LogTest, "domain {} mesh {} round {}: {}", domain_, my_mesh_, round, what);
                protocol_.world->barrier();
            };
            for (const auto& [asic, chip] : chips_) {
                std::vector<uint32_t> zeros(kRelayRegionBytes / 4, 0);
                write_worker_l1(chip.id, kCore, rx.at(asic).addr, zeros);
            }
            step("ready");
            for (const auto& [port, q] : cables) {
                connect_inter_domain(port, domain_, q.md, protocol_.sequence);
                EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);
            }
            step("connected");

            // per port: slot 3i from a worker on its chip into the chip at the port's far end, slot 3i+1 from another
            // chip of the domain on its plane into the same chip, slot 3i+2 from a worker on its chip into another chip
            // of the peer domain (it crosses the peer domain on the plane it lands on, or its scatter partner's)
            std::map<std::pair<uint32_t, uint64_t>, Program> programs;  // (wave, asic)
            // a worker channel takes one worker at a time: a stream goes in the first wave its channel is free in
            // (chip, port chan) for a perimeter router's own, (chip, direction, plane) for a domain router's
            std::map<std::tuple<uint64_t, uint32_t, uint32_t>, uint32_t> channel_uses;
            std::vector<Stream> streams;
            for (size_t i = 0; i < ports.size(); ++i) {
                const auto port = ports[i];
                if (slot_base[i] == ~0u) {
                    continue;  // its side leads to a chip outside the peer domain
                }
                const uint64_t exit_asic = mine_routed[i].asic;
                const auto exit = chips_.at(exit_asic).node;
                auto add = [&](std::tuple<uint64_t, uint32_t, uint32_t> channel,
                               uint64_t asic,
                               uint64_t to_asic,
                               uint32_t slot,
                               std::optional<FabricNodeId> behind,  // over VC0 to this exit chip first, then the cable
                               uint32_t out_cable,
                               const std::function<void(Program&, const CoreCoord&, std::vector<uint32_t>&)>& connect) {
                    if (far_only) {
                        return;  // probes instead
                    }
                    const auto& to = peer_rx.at(to_asic);
                    const auto& chip = chips_.at(asic);
                    // a core per stream, row 0 left to the receive core
                    const auto grid = mesh_->compute_with_storage_grid_size();
                    const CoreCoord core{slot % grid.x, 1 + slot / grid.x};
                    ASSERT_LT(core.y, grid.y) << "more streams than worker cores";
                    std::vector<uint32_t> data(relay_bytes / 4);
                    for (uint32_t w = 0; w < data.size(); ++w) {
                        data[w] = relay_pattern(domain_, slot, round, w);
                    }
                    write_worker_l1(chip.id, core, base + kRelaySrcOffset, data);
                    auto& program =
                        programs.try_emplace({channel_uses[channel]++, asic}, CreateProgram()).first->second;
                    const auto kernel = CreateKernel(
                        program,
                        "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                        core,
                        DataMovementConfig{
                            .processor = DataMovementProcessor::RISCV_0,
                            .noc = NOC::RISCV_0_default,
                            .defines = {{"FABRIC_2D", "1"}}});
                    std::vector<uint32_t> args = {
                        base + kRelaySrcOffset,
                        base + kHeaderOffset,
                        kRelayPackets,
                        relay_packet,
                        static_cast<uint32_t>(fused_),
                        behind.has_value(),
                        behind ? behind->chip_id : 0,
                        behind ? *behind->mesh_id : 0,
                        out_cable,
                        1,  // one destination
                        to.x,
                        to.y,
                        to.addr + slot * kRelayBytes,
                        to.mesh,
                        to.chip,
                        to.addr + kRelaySemOffset + slot * kSemBytes};
                    connect(program, core, args);
                    SetRuntimeArgs(program, kernel, core, args);
                    streams.push_back(Stream{.to = to_asic, .slot = slot});
                    log_info(
                        tt::LogTest,
                        "domain {}: asic {} ({}) sends slot {} through chan {} plane {} ({})",
                        domain_,
                        asic,
                        chip.node,
                        slot,
                        int(port.eth_chan),
                        port.plane,
                        port.link_trained ? "live" : "relaying");
                };
                const auto through_port = [port](Program& program, const CoreCoord& core, std::vector<uint32_t>& args) {
                    append_inter_domain_connection_rt_args(port, program, core, args);
                };
                const std::tuple<uint64_t, uint32_t, uint32_t> port_channel{exit_asic, port.eth_chan, ~0u};
                add(port_channel, exit_asic, port.peer_asic, slot_base[i], std::nullopt, 0, through_port);
                // into the peer's other chips through any far end: one owning a plane forwards on it, an aux one relays
                // into its owner's receive relay (scenario 4). In the far-only round only from a port owning a plane
                // (so what crosses the peer on an aux link's plane was split off).
                for (const auto& [far, _] : peer_rx) {
                    if (far_only && mine_routed[i].owned == 0) {
                        break;
                    }
                    // (in the mesh it lands in: the peer domain may have several)
                    if (far != port.peer_asic && peer_rx.at(far).mesh == peer_rx.at(port.peer_asic).mesh) {
                        add(port_channel, exit_asic, far, slot_base[i] + 2, std::nullopt, 0, through_port);
                        break;  // one is enough
                    }
                }
                for (const auto& [asic, chip] : chips_) {
                    const auto from = chip.node;
                    const auto out = control_plane.get_forwarding_direction(from, exit);
                    if (asic == exit_asic || !out || control_plane.get_chip_neighbors(from, *out).empty() ||
                        control_plane.get_active_fabric_eth_routing_planes_in_direction(from, *out).size() <=
                            port.plane) {
                        continue;
                    }
                    add({asic, static_cast<uint32_t>(*out), port.plane},
                        asic,
                        port.peer_asic,
                        slot_base[i] + 1,
                        exit,
                        1u << control_plane.routing_direction_to_eth_direction(port.direction),
                        [this, from, exit, plane = port.plane](
                            Program& program, const CoreCoord& core, std::vector<uint32_t>& args) {
                            append_fabric_connection_rt_args(*mesh_, from, exit, plane, program, core, args);
                        });
                    break;  // one chip behind is enough
                }
            }
            for (auto& [wave_asic, program] : programs) {
                const uint64_t asic = wave_asic.second;
                log_info(
                    tt::LogTest,
                    "domain {} round {}: wave {} on asic {} (device {}, {})",
                    domain_,
                    round,
                    wave_asic.first,
                    asic,
                    chips_.at(asic).id,
                    chips_.at(asic).node);
                distributed::MeshWorkload workload;
                workload.add_program(distributed::MeshCoordinateRange(chips_.at(asic).coord), std::move(program));
                distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, true);
            }
            step("sent");

            // every stream the peer's processes sent into this domain
            const std::vector<Stream> peer_streams =
                protocol_.all_gather_by_domain<Stream>(RecordKind::Streams, streams).second;
            std::map<uint64_t, std::vector<uint32_t>> expected;  // my chip -> slots
            for (const auto& st : peer_streams) {
                if (chips_.contains(st.to)) {
                    expected[st.to].push_back(st.slot);
                } else {
                    ASSERT_TRUE(domain_rx.contains(st.to))
                        << "the peer sent to asic " << st.to << ", not in this domain";
                }
            }
            size_t checked = 0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            for (const auto& [asic, slots] : expected) {
                std::map<uint32_t, uint32_t> bad;
                std::map<uint32_t, uint32_t> increments;
                while (true) {
                    const auto got = read_worker_l1(chips_.at(asic).id, kCore, rx.at(asic).addr, kRelayRegionBytes);
                    bad.clear();
                    for (uint32_t slot : slots) {
                        for (uint32_t w = 0; w < peer_relay_bytes / 4; ++w) {
                            bad[slot] += got[slot * kRelayBytes / 4 + w] != relay_pattern(peer_domain_, slot, round, w);
                        }
                        increments[slot] = got[(kRelaySemOffset + slot * kSemBytes) / 4];
                    }
                    const bool done = std::all_of(slots.begin(), slots.end(), [&](uint32_t slot) {
                        return bad[slot] == 0 && (!fused_ || increments[slot] == kRelayPackets);
                    });
                    if (done || std::chrono::steady_clock::now() > deadline) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                for (uint32_t slot : slots) {
                    EXPECT_EQ(bad[slot], 0u) << "round " << round << " asic " << asic << " slot " << slot << ": "
                                             << bad[slot] << " bad words";
                    if (fused_) {
                        EXPECT_EQ(increments[slot], kRelayPackets)
                            << "round " << round << " asic " << asic << " slot " << slot
                            << ": semaphore increments, one a packet sent";
                    }
                    ++checked;
                }
            }
            // scenario 4 (#65599): a link on no plane here (an aux link, more links than planes) relays what it
            // receives into its owner's receive relay, which lands it anywhere in this domain. A stream crosses the
            // link of the port it left by, so streams for other chips cross this domain's aux links, and their bytes
            // were checked above. Each aux link's streams are logged with its direction (cardinal or Z), so a run can
            // show which kinds of aux link the receive relay carried.
            if (chips_.size() > 1 && !far_only) {
                std::map<std::pair<uint64_t, uint32_t>, size_t> to_other_chips;  // aux link here -> streams elsewhere
                for (const auto& st : peer_streams) {
                    const auto& q = peer_slotted.at(st.slot / 3);  // the peer port the stream left by
                    for (const auto& p : mine_routed) {
                        if (p.asic == q.peer_asic && p.chan == q.peer_chan && p.live != 0 && p.owned == 0 &&
                            st.to != p.asic) {
                            to_other_chips[{p.asic, p.chan}]++;
                        }
                    }
                }
                for (const auto& [link, n] : to_other_chips) {
                    const auto it = std::find_if(ports.begin(), ports.end(), [&](const InterDomainPort& port) {
                        return get_inter_domain_port_asic(port) == link.first && port.eth_chan == link.second;
                    });
                    log_info(
                        tt::LogTest,
                        "domain {}: aux chan {} on asic {} ({}) relayed {} stream(s) for other chips",
                        domain_,
                        link.second,
                        link.first,
                        it != ports.end() ? std::string(enchantum::to_string(it->direction)) : std::string("?"),
                        n);
                }
                const bool has_aux = std::any_of(mine_routed.begin(), mine_routed.end(), [](const RoutedPort& p) {
                    return p.live != 0 && p.owned == 0;
                });
                if (has_aux) {
                    EXPECT_FALSE(to_other_chips.empty())
                        << "this domain has aux links but no stream for another chip crossed one";
                }
                if (const char* want = std::getenv("TT_INTER_DOMAIN_EXPECT_Z_AUX"); want != nullptr && *want == '1') {
                    const bool z = std::any_of(to_other_chips.begin(), to_other_chips.end(), [&](const auto& kv) {
                        return std::any_of(ports.begin(), ports.end(), [&](const InterDomainPort& port) {
                            return get_inter_domain_port_asic(port) == kv.first.first &&
                                   port.eth_chan == kv.first.second && port.direction == RoutingDirection::Z;
                        });
                    });
                    EXPECT_TRUE(z) << "TT_INTER_DOMAIN_EXPECT_Z_AUX=1, but no Z aux link relayed a stream";
                }
            }
            if (!far_only) {
                // a worker's stream per peer port into this domain at least, and more where either domain has two chips
                const auto into_here = std::count_if(peer_routed.begin(), peer_routed.end(), [&](const RoutedPort& q) {
                    return chips_.contains(q.peer_asic);
                });
                EXPECT_GE(checked, static_cast<size_t>(into_here));
                EXPECT_GT(checked, 0u);
            } else {
                run_probes();
            }
            step("received");

            for (const auto& [port, q] : cables) {
                disconnect_inter_domain(port);
                EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::DRAIN);
            }
            for (const auto& port : ports) {
                if (!port.link_trained) {
                    EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::RELAY);
                }
            }
            step("done");
        }
    }

    // A worker channel's credits on a router splitting onto its aux link (scenario 3), over one connection. The lower
    // domain with such a router sends from a worker on its chip, through it, packet A to an even chip of the peer
    // domain (over the router's own link) and then B to an odd one (relayed to the aux router), while the peer holds
    // its router at the far end of that link paused, so A stays in flight. The worker's credit count (the router's read
    // counter, which it copies to the worker) must stay 0 while B crosses the aux link and be 2 once the far end
    // resumes. Then a stream alternating between the two chips wraps the worker's ring several times: every payload
    // must land and the count reach every packet sent.
    void check_split_credit_order(
        const std::vector<InterDomainPort>& ports,
        const std::vector<RoutedPort>& domain_routed,
        const std::vector<RoutedPort>& peer_routed,
        const RxMap& domain_rx,
        const RxMap& peer_rx,
        const std::vector<std::pair<InterDomainPort, RoutedPort>>& cables,
        uint32_t base) {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& cluster = MetalContext::instance().get_cluster();
        const RoutedPort* owner = nullptr;
        const RoutedPort* aux = nullptr;
        const RxInfo* even = nullptr;
        const RxInfo* odd = nullptr;
        uint32_t owner_domain = 0;
        for (uint32_t d = 0; d < 2 && owner == nullptr; ++d) {
            const auto& routed = d == domain_ ? domain_routed : peer_routed;
            const auto& far_routed = d == domain_ ? peer_routed : domain_routed;
            const RxMap& far_rx = d == domain_ ? peer_rx : domain_rx;
            const auto connects_to_peer = [&](const RoutedPort& p) {
                const auto* far = find_port(far_routed, p.peer_asic, p.peer_chan);
                return p.live != 0 && far != nullptr && far->live != 0 && far->peer_asic == p.asic &&
                       far->peer_chan == p.chan && far_rx.contains(p.peer_asic);
            };
            for (const auto& candidate : routed) {
                if (candidate.owned != 0 || candidate.split_owner < 0 || !connects_to_peer(candidate)) {
                    continue;
                }
                const auto* split_owner =
                    find_port(routed, candidate.asic, static_cast<uint32_t>(candidate.split_owner));
                if (split_owner == nullptr || split_owner->owned == 0 || !connects_to_peer(*split_owner)) {
                    continue;
                }
                const uint32_t far_mesh = far_rx.at(split_owner->peer_asic).mesh;
                const auto chip_of_parity = [&](uint32_t parity) {
                    return std::find_if(far_rx.begin(), far_rx.end(), [&](const auto& entry) {
                        const auto& r = entry.second;
                        return r.mesh == far_mesh && (r.chip & 1u) == parity;
                    });
                };
                const auto even_chip = chip_of_parity(0);
                const auto odd_chip = chip_of_parity(1);
                if (even_chip != far_rx.end() && odd_chip != far_rx.end()) {
                    owner = split_owner;
                    aux = &candidate;
                    even = &even_chip->second;
                    odd = &odd_chip->second;
                    owner_domain = d;
                    break;
                }
            }
        }
        if (owner == nullptr) {
            GTEST_SKIP() << "needs an owner and its aux with live cables into the peer domain, and an even and an odd "
                            "chip in the receiving mesh";
        }
        const auto find_local_port = [&](uint64_t asic, uint32_t chan) -> const InterDomainPort* {
            const auto it = std::find_if(ports.begin(), ports.end(), [&](const InterDomainPort& p) {
                return get_inter_domain_port_asic(p) == asic && p.eth_chan == chan;
            });
            return it == ports.end() ? nullptr : &*it;
        };
        // this process's roles: the sender has the splitting router's chip, the holder the far end's
        const InterDomainPort* owner_port = find_local_port(owner->asic, owner->chan);
        const InterDomainPort* far_port = find_local_port(owner->peer_asic, owner->peer_chan);
        log_info(
            tt::LogTest,
            "domain {}: credit order through domain {}'s asic {} chan {}, held at asic {} chan {}; A into chip {}, B "
            "into chip {}",
            domain_,
            owner_domain,
            owner->asic,
            owner->chan,
            owner->peer_asic,
            owner->peer_chan,
            even->chip,
            odd->chip);

        // Packet p carries the source's words p * words onward. A and B are packets 0 and 1, at offset 0 of the even
        // and the odd chip's region; the stream's destination d (even chip, odd chip, in turn) gets kStreamPerDst
        // packets from packet 2 + d * kStreamPerDst, at stream_offset(d) of its chip's region.
        constexpr uint32_t kRound = 200;
        constexpr uint32_t kStreamDsts = 32;
        constexpr uint32_t kStreamPerDst = 4;
        constexpr uint32_t kStreamPackets = kStreamDsts * kStreamPerDst;
        const auto header_bytes =
            static_cast<uint32_t>(control_plane.get_fabric_context().get_fabric_packet_header_size_bytes());
        const uint32_t packet = std::min(kRelayPacketSize, payload_of(owner->md, header_bytes));
        const uint32_t words = packet / sizeof(uint32_t);
        const auto word = [&](uint32_t p, uint32_t w) { return relay_pattern(owner_domain, 0, kRound, p * words + w); };
        const auto stream_offset = [&](uint32_t d) { return kRelayBytes + (d / 2) * kStreamPerDst * packet; };
        const auto stream_dst = [&](uint32_t d) { return d % 2 == 0 ? even : odd; };
        static_assert(kStreamDsts % 2 == 0);
        ASSERT_LE(stream_offset(kStreamDsts), kRelaySemOffset);

        // whether packets [first, first + n) are at `offset` of chip `to`'s region (on a chip of this process)
        const auto landed = [&](const RxInfo& to, uint32_t offset, uint32_t first, uint32_t n) {
            const auto got = read_worker_l1(chips_.at(to.asic).id, kCore, to.addr + offset, n * packet);
            for (uint32_t i = 0; i < n * words; ++i) {
                if (got[i] != word(first + i / words, i % words)) {
                    return false;
                }
            }
            return true;
        };
        const auto wait_landed = [&](const RxInfo& to, uint32_t offset, uint32_t first, uint32_t n) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!landed(to, offset, first, n)) {
                if (std::chrono::steady_clock::now() > deadline) {
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return true;
        };
        // the splitting router's credit count for its worker channel: its read counter
        const auto read_counter = [&]() {
            const auto info = control_plane.get_router_connection_info(owner_port->node, owner_port->eth_chan, 0);
            const ChipId chip = control_plane.get_physical_chip_id_from_fabric_node_id(owner_port->node);
            const tt_cxy_pair core(chip, cluster.get_virtual_eth_core_from_channel(chip, owner_port->eth_chan));
            uint32_t value = 0;
            cluster.read_core(
                &value,
                sizeof(value),
                core,
                info.edm_worker_location_info_addr + offsetof(EDMChannelWorkerLocationInfo, edm_read_counter));
            return value;
        };
        const auto wait_counter = [&](uint32_t want) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            uint32_t got = read_counter();
            while (got < want && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                got = read_counter();
            }
            // a credit counted twice would show only later
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return read_counter();
        };
        // from a worker on the splitting router's chip through it: `per` packets to each destination in turn, from
        // packet `first`
        const CoreCoord core{0, 1};
        const auto send =
            [&](const std::vector<std::pair<const RxInfo*, uint32_t>>& dsts, uint32_t per, uint32_t first) {
                const auto& chip = chips_.at(owner->asic);
                std::vector<uint32_t> data(dsts.size() * per * words);
                for (uint32_t i = 0; i < data.size(); ++i) {
                    data[i] = word(first + i / words, i % words);
                }
                write_worker_l1(chip.id, core, base + kRelaySrcOffset, data);
                Program program = CreateProgram();
                const auto kernel = CreateKernel(
                    program,
                    "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                    core,
                    DataMovementConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                        .defines = {{"FABRIC_2D", "1"}}});
                // not fused, straight out of its chip
                std::vector<uint32_t> args = {
                    base + kRelaySrcOffset, base + kHeaderOffset, per, packet, 0, 0, 0, 0, 0, uint32_t(dsts.size())};
                for (const auto& [to, offset] : dsts) {
                    args.insert(
                        args.end(), {to->x, to->y, to->addr + offset, to->mesh, to->chip, to->addr + kRelaySemOffset});
                }
                append_inter_domain_connection_rt_args(*owner_port, program, core, args);
                ASSERT_LE(args.size(), max_runtime_args) << dsts.size() << " destinations";
                SetRuntimeArgs(program, kernel, core, args);
                distributed::MeshWorkload workload;
                workload.add_program(distributed::MeshCoordinateRange(chip.coord), std::move(program));
                distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, false);
            };
        const auto step = [&](const std::string& what) {
            log_info(tt::LogTest, "domain {} mesh {} credit order: {}", domain_, my_mesh_, what);
            protocol_.world->barrier();
        };
        const auto wait_router_state = [&](const FabricCommandInterface& routers, RouterState want) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            RouterState got = routers.read_router_state(far_port->node, far_port->eth_chan);
            while (got != want && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                got = routers.read_router_state(far_port->node, far_port->eth_chan);
            }
            return got;
        };

        const auto owner_link = std::pair{owner->asic, owner->chan};
        const auto aux_link = std::pair{aux->asic, aux->chan};
        TxCounts before;
        if (owner_port != nullptr) {
            before = packets_sent_by_asic(*mesh_, owner->asic, owner_port->node);
            ASSERT_TRUE(before.contains(owner_link) && before.contains(aux_link))
                << "SplitCreditOrder needs BANDWIDTH telemetry on ASIC " << owner->asic << " channels " << owner->chan
                << " and " << aux->chan << " (TT_METAL_FABRIC_TELEMETRY)";
        }

        for (const auto& [asic, chip] : chips_) {
            write_worker_l1(chip.id, kCore, domain_rx.at(asic).addr, std::vector<uint32_t>(kRelayRegionBytes / 4, 0));
        }
        step("ready");
        for (const auto& [port, q] : cables) {
            connect_inter_domain(port, domain_, q.md);
            EXPECT_EQ(get_inter_domain_state(port), InterDomainState::SERVICE_TRAFFIC);
        }
        step("connected");

        const FabricCommandInterface routers(control_plane);
        if (far_port != nullptr) {
            routers.issue_command_to_router(far_port->node, far_port->eth_chan, RouterCommand::PAUSE);
            const RouterState state = wait_router_state(routers, RouterState::PAUSED);
            EXPECT_EQ(state, RouterState::PAUSED)
                << "asic " << owner->peer_asic << " chan " << owner->peer_chan << " did not pause";
        }
        step("far end of the splitting router's link paused");
        if (owner_port != nullptr) {
            send({{even, 0}, {odd, 0}}, 1, 0);
            distributed::Finish(mesh_->mesh_command_queue(0));
            // B can depend on the paused router for delivery when the far domain also has aux routers.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            std::optional<uint64_t> owner_sent;
            std::optional<uint64_t> aux_sent;
            do {
                const auto after = packets_sent_by_asic(*mesh_, owner->asic, owner_port->node);
                owner_sent = tx_delta(before, after, owner_link);
                aux_sent = tx_delta(before, after, aux_link);
                if (owner_sent > 0 && aux_sent > 0) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (std::chrono::steady_clock::now() < deadline);
            EXPECT_EQ(owner_sent, 1u) << "packets sent on owner channel " << owner->chan << " with the far end paused";
            EXPECT_EQ(aux_sent, 1u) << "packets sent on aux channel " << aux->chan << " with the far end paused";
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        step("checked owner and aux transmissions");
        if (chips_.contains(even->asic)) {
            EXPECT_FALSE(landed(*even, 0, 0, 1))
                << "A landed in chip " << even->chip << " while the far end of its link is paused";
        }
        if (owner_port != nullptr) {
            const uint32_t credited = read_counter();
            EXPECT_EQ(credited, 0u) << "the worker was credited " << credited
                                    << " slots while A, its ring's oldest slot, is in flight over the link: B's credit "
                                       "lets the worker write into A's slot";
        }
        step("credits checked with A in flight");
        if (far_port != nullptr) {
            routers.issue_command_to_router(far_port->node, far_port->eth_chan, RouterCommand::RUN);
            const RouterState state = wait_router_state(routers, RouterState::RUNNING);
            EXPECT_EQ(state, RouterState::RUNNING)
                << "asic " << owner->peer_asic << " chan " << owner->peer_chan << " did not resume";
        }
        step("far end resumed");
        if (chips_.contains(even->asic)) {
            EXPECT_TRUE(wait_landed(*even, 0, 0, 1)) << "A did not land in chip " << even->chip;
        }
        if (chips_.contains(odd->asic)) {
            EXPECT_TRUE(wait_landed(*odd, 0, 1, 1)) << "B did not land in chip " << odd->chip << " over the aux link";
        }
        if (owner_port != nullptr) {
            const uint32_t credited = wait_counter(2);
            EXPECT_EQ(credited, 2u) << "the worker's credits for A and B";
            distributed::Finish(mesh_->mesh_command_queue(0));
        }
        step("A landed");

        if (owner_port != nullptr) {
            const uint32_t slots = control_plane.get_router_connection_info(owner_port->node, owner_port->eth_chan, 0)
                                       .num_buffers_per_channel;
            ASSERT_GE(kStreamPackets, 3 * slots) << "the stream wraps a " << slots << "-slot ring fewer than 3 times";
            std::vector<std::pair<const RxInfo*, uint32_t>> dsts;
            dsts.reserve(kStreamDsts);
            for (uint32_t d = 0; d < kStreamDsts; ++d) {
                dsts.emplace_back(stream_dst(d), stream_offset(d));
            }
            send(dsts, kStreamPerDst, 2);
            distributed::Finish(mesh_->mesh_command_queue(0));
            const uint32_t credited = wait_counter(2 + kStreamPackets);
            EXPECT_EQ(credited, 2 + kStreamPackets) << "the worker's credits after the stream";
        }
        step("stream sent");
        for (uint32_t d = 0; d < kStreamDsts; ++d) {
            const RxInfo& to = *stream_dst(d);
            if (chips_.contains(to.asic)) {
                EXPECT_TRUE(wait_landed(to, stream_offset(d), 2 + d * kStreamPerDst, kStreamPerDst))
                    << "stream destination " << d << " (chip " << to.chip << "): packets " << 2 + d * kStreamPerDst
                    << " to " << 1 + (d + 1) * kStreamPerDst << " did not land intact";
            }
        }
        step("stream landed");

        for (const auto& [port, q] : cables) {
            disconnect_inter_domain(port);
            EXPECT_EQ(get_inter_domain_state(port), InterDomainState::DRAIN);
        }
        step("done");
    }

private:
    void discover_local_chips() {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto my_rank = control_plane.get_local_host_rank_id_binding();
        chips_.clear();
        for (const auto& coord : control_plane.get_mesh_graph().get_coord_range(MeshId{my_mesh_}, my_rank)) {
            const auto node = mesh_->get_fabric_node_id(coord);
            const uint64_t asic = *tt::tt_metal::internal::get_chip_unique_id_from_fabric_node_id(*mesh_, node);
            const ChipId chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(node);
            ASSERT_TRUE(chips_.emplace(asic, LocalChip{.coord = coord, .id = chip_id, .node = node}).second)
                << "duplicate local ASIC " << asic;
            log_info(tt::LogTest, "domain {}: {} is device {}, asic {}", domain_, node, chip_id, asic);
        }
    }

    // Exchanges PortInfo across domains (EXCHANGE_METADATA_HOST) and pairs cables between `domain_` and
    // `peer_domain_` in minmax(asic, peer_asic) order, keeping the lowest channel on the lower ASIC.
    void exchange_domain_ports() {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        std::vector<InterDomainPort> local_ports;
        std::vector<PortInfo> my_ports;
        for (const auto& port : get_inter_domain_ports(*mesh_)) {
            if (!port.has_router || !port.link_trained) {  // a router whose link is down relays and never connects
                continue;
            }
            local_ports.push_back(port);
            my_ports.push_back(PortInfo{
                .asic = get_inter_domain_port_asic(port),
                .peer_asic = port.peer_asic,
                .chan = port.eth_chan,
                .peer_chan = port.peer_chan,
                .md = get_inter_domain_metadata(port, domain_),
                .mesh = *port.node.mesh_id,
                .chip = port.node.chip_id,
                .plane = port.plane,
                .action = 1u << control_plane.routing_direction_to_eth_direction(port.direction)});
            ASSERT_EQ(get_inter_domain_control(port).state, InterDomainState::DRAIN);
        }

        log_info(
            tt::LogTest, "domain {} mesh {}: EXCHANGE_METADATA_HOST ({} ports)", domain_, my_mesh_, my_ports.size());
        const auto [mine_all, peer_all] = protocol_.all_gather_by_domain<PortInfo>(RecordKind::Ports, my_ports);
        std::set<std::pair<uint64_t, uint32_t>> owned;
        for (const auto& port : mine_all) {
            ASSERT_TRUE(owned.emplace(port.asic, port.chan).second)
                << "multiple owners for ASIC " << port.asic << " channel " << port.chan;
        }
        cables_ = pair_domain_cables(mine_all, peer_all);
        for (auto& [_, cable] : cables_) {
            for (size_t i = 0; i < local_ports.size(); ++i) {
                if (my_ports[i].asic == cable.exit.asic && my_ports[i].chan == cable.exit.chan) {
                    cable.port = local_ports[i];
                }
            }
        }
        ASSERT_FALSE(cables_.empty()) << "no cable to domain " << peer_domain_;
    }

    // Exchanges RxInfo across domains (EXCHANGE_METADATA_HOST) and indexes `local_rx_` and `peer_rx_` by ASIC ID.
    void exchange_metadata_host_rx() {
        const auto& cluster = MetalContext::instance().get_cluster();
        const uint32_t base = mesh_->allocator()->get_base_allocator_addr(HalMemType::L1);
        std::vector<RxInfo> my_rx;
        my_rx.reserve(chips_.size());
        for (const auto& [asic, chip] : chips_) {
            const auto core = cluster.get_virtual_coordinate_from_logical_coordinates(chip.id, kCore, CoreType::WORKER);
            my_rx.push_back(RxInfo{
                .asic = asic,
                .x = static_cast<uint32_t>(core.x),
                .y = static_cast<uint32_t>(core.y),
                .addr = base + kDstOffset,
                .mesh = *chip.node.mesh_id,
                .chip = chip.node.chip_id,
                .reserved = 0});
        }
        log_info(tt::LogTest, "domain {} mesh {}: EXCHANGE_METADATA_HOST ({} rx)", domain_, my_mesh_, my_rx.size());
        const auto [local_all, peer_all] = protocol_.all_gather_by_domain<RxInfo>(RecordKind::Receivers, my_rx);
        local_rx_.clear();
        peer_rx_.clear();
        for (const auto& rx : local_all) {
            ASSERT_TRUE(local_rx_.emplace(rx.asic, rx).second)
                << "duplicate asic " << rx.asic << " in domain " << domain_;
        }
        for (const auto& rx : peer_all) {
            ASSERT_FALSE(local_rx_.contains(rx.asic)) << "ASIC " << rx.asic << " belongs to both domains";
            ASSERT_TRUE(peer_rx_.emplace(rx.asic, rx).second)
                << "duplicate asic " << rx.asic << " in domain " << peer_domain_;
        }
        ASSERT_FALSE(peer_rx_.empty()) << "no receive chips in domain " << peer_domain_;
        for (const auto& [_, cable] : cables_) {
            ASSERT_TRUE(local_rx_.contains(cable.exit.asic)) << "missing local endpoint " << cable.exit.asic;
            ASSERT_TRUE(peer_rx_.contains(cable.peer.asic)) << "missing peer endpoint " << cable.peer.asic;
        }
    }

    // Connects local cables in `cables_` key order (NOTIFY_PEER_HS_START, WAIT_ROUTER_HS_COMPLETE) with no collective
    // between calls, then synchronizes the domains once all routers reach SERVICE_TRAFFIC (WAIT_DISCONNECT_REQ).
    void connect_peer_domain(uint32_t round) const {
        bool connected = true;
        for (const auto& [_, cable] : cables_) {
            if (!cable.port) {
                continue;
            }
            log_info(
                tt::LogTest,
                "domain {} mesh {} round {}: NOTIFY_PEER_HS_START / WAIT_ROUTER_HS_COMPLETE {} chan {} {} plane {} to "
                "asic {} chan {}",
                domain_,
                my_mesh_,
                round,
                cable.port->node,
                cable.port->eth_chan,
                enchantum::to_string(cable.port->direction),
                cable.port->plane,
                cable.peer.asic,
                cable.peer.chan);
            try {
                connect_inter_domain(*cable.port, domain_, cable.peer.md, protocol_.sequence);
            } catch (const std::runtime_error& error) {
                log_error(
                    tt::LogTest,
                    "domain {} sequence {} connect failed on {} channel {}: {}",
                    domain_,
                    protocol_.sequence,
                    cable.port->node,
                    cable.port->eth_chan,
                    error.what());
                connected = false;
                break;
            }
            const auto state = get_inter_domain_control(*cable.port).state;
            if (state != InterDomainState::SERVICE_TRAFFIC) {
                log_error(
                    tt::LogTest,
                    "domain {} sequence {} {} channel {} in {} after connect",
                    domain_,
                    protocol_.sequence,
                    cable.port->node,
                    cable.port->eth_chan,
                    enchantum::to_string(state));
                connected = false;
                break;
            }
        }
        auto result = protocol_;
        // A peer can still be waiting for a 30-second connect and 5-second abort per cable.
        result.timeout += std::chrono::seconds(35) * cables_.size();
        result.announce(Lifecycle::Connected, Reply::Required, &connected);
        ASSERT_TRUE(connected) << "domain " << domain_ << " sequence " << protocol_.sequence << " failed to connect";
        log_info(
            tt::LogTest, "domain {} mesh {} round {}: WAIT_DISCONNECT_REQ (SERVICE_TRAFFIC)", domain_, my_mesh_, round);
    }

    // Disconnects local cables in `cables_` key order (DISCONNECT_ROUTERS) with no collective between calls, then
    // synchronizes the domains.
    void disconnect_peer_domain(uint32_t round) const {
        log_info(tt::LogTest, "domain {} mesh {} round {}: DISCONNECT_ROUTERS", domain_, my_mesh_, round);
        for (const auto& [_, cable] : cables_) {
            if (cable.port) {
                EXPECT_EQ(get_inter_domain_oversized_drops(*cable.port), 0u)
                    << "cable " << cable.port->node << " chan " << int(cable.port->eth_chan);
                disconnect_inter_domain(*cable.port);
                ASSERT_EQ(get_inter_domain_control(*cable.port).state, InterDomainState::DRAIN);
            }
        }
        protocol_.announce(Lifecycle::Disconnected);
        log_info(tt::LogTest, "domain {} sequence {} disconnected", domain_, protocol_.sequence);
    }

    // Exchanges the round's SentRecords across domains once local sends are enqueued (STOP_NEW_REQUESTS).
    void stop_new_requests(
        uint32_t round, ttsl::Span<const SentRecord> my_sent, const std::set<SentRecord>& expected) const {
        log_info(
            tt::LogTest,
            "domain {} mesh {} round {}: STOP_NEW_REQUESTS ({} sends)",
            domain_,
            my_mesh_,
            round,
            my_sent.size());
        const auto [_, peer_sent] = protocol_.all_gather_by_domain<SentRecord>(RecordKind::Sent, my_sent);
        check_submissions(expected, peer_sent);
    }

    // A cable router's worker, forwarding, receiver and downstream stream registers: idle before traffic, and again
    // once its traffic has drained.
    std::vector<uint32_t> read_router_flow_counts(const InterDomainPort& port) const {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& builder_context = control_plane.get_fabric_context().get_builder_context();
        const auto& cluster = MetalContext::instance().get_cluster();
        const auto& hal = MetalContext::instance().hal();

        const auto it =
            std::find_if(chips_.begin(), chips_.end(), [&](const auto& kv) { return kv.second.node == port.node; });
        TT_FATAL(it != chips_.end(), "cable port {} is not on a local device", port.node);
        const ChipId chip = it->second.id;
        const auto router_xy = tt_cxy_pair(chip, cluster.get_virtual_eth_core_from_channel(chip, port.eth_chan));

        const uint32_t overlay_base = hal.get_noc_overlay_start_addr();
        const uint32_t stream_stride = hal.get_noc_stream_reg_space_size();
        const uint32_t space_avail_offset =
            static_cast<uint32_t>(sizeof(uint32_t)) * hal.get_noc_stream_remote_dest_buf_space_available_reg_index();
        const uint32_t count_mask = (1u << hal.get_noc_stream_remote_dest_words_free_width()) - 1;

        const auto streams = router_flow_streams(builder_context.get_stream_assignment(port.node.mesh_id));
        std::vector<uint32_t> counts;
        counts.reserve(streams.size());
        for (uint32_t stream : streams) {
            uint32_t value = 0;
            cluster.read_reg(&value, router_xy, overlay_base + stream_stride * stream + space_avail_offset);
            counts.push_back(value & count_mask);
        }
        return counts;
    }

    // Read all paired local ports using their physical identity, independent of the peer.
    CableFlowSnapshot snapshot_idle_cables() const {
        CableFlowSnapshot idle;
        for (const auto& [key, cable] : cables_) {
            if (cable.port) {
                idle[{cable.exit.asic, cable.exit.chan}] = read_router_flow_counts(*cable.port);
            }
        }
        return idle;
    }

    // Polls each local cable router until its flow-control stream registers match `idle` within `timeout`
    // (WAIT_OUTSTANDING), then synchronizes the domains.
    void wait_outstanding(uint32_t round, const CableFlowSnapshot& idle, std::chrono::seconds timeout) const {
        log_info(tt::LogTest, "domain {} mesh {} round {}: WAIT_OUTSTANDING", domain_, my_mesh_, round);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (const auto& [key, cable] : cables_) {
            if (!cable.port) {
                continue;
            }
            const auto& baseline = idle.at({cable.exit.asic, cable.exit.chan});
            for (auto cur = read_router_flow_counts(*cable.port); cur != baseline;
                 cur = read_router_flow_counts(*cable.port)) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                    << "cable " << cable.port->node << " never drained: [" << fmt::format("{}", fmt::join(cur, ","))
                    << "], at rest [" << fmt::format("{}", fmt::join(baseline, ",")) << "]";
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        protocol_.announce(Lifecycle::Drained);
    }

    // its slots and their semaphores; invalid packets target a separate region after them
    void clear_local_rx_buffers(bool check_drops) const {
        const size_t bytes =
            rejected_offset(peer_rx_.size()) + (check_drops ? kRejectedPackets * rejected_payload() : 0);
        ASSERT_LE(bytes, mesh_->l1_size_per_core()) << "receive buffer size";
        const std::vector<uint32_t> zeros(bytes / sizeof(uint32_t), 0);
        for (const auto& [asic, chip] : chips_) {
            const auto addr = local_rx_.at(asic).addr;
            ASSERT_LE(addr + bytes, mesh_->l1_size_per_core()) << "receive buffer on " << chip.node;
            write_worker_l1(chip.id, kCore, addr, zeros);
        }
    }

    // Cables this mesh can send on. VC1 crosses one mesh boundary unless pass-through is on, in which case it keeps
    // crossing until the cable. Pass-through is the builder's choice for a domain more than one hop wide.
    std::vector<const Cable*> reachable_cables() const {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const bool pass_through =
            control_plane.get_fabric_context().get_builder_context().requires_intermesh_vc_mesh_pass_through();
        const auto reach = meshes_reached(control_plane.get_mesh_graph(), my_mesh_, pass_through);
        std::vector<const Cable*> out;
        for (const auto& [_, cable] : cables_) {
            if (reach.contains(cable.exit.mesh)) {
                out.push_back(&cable);
            }
        }
        if (out.empty()) {
            log_warning(
                tt::LogTest,
                "domain {} mesh {}: no cable {}, sends nothing",
                domain_,
                my_mesh_,
                pass_through ? "in this mesh's inter-mesh component" : "within one mesh boundary");
        }
        return out;
    }

    std::vector<SendSpec> plan_sends(Mode mode) const {
        std::vector<SendSpec> sends;
        if (mode == Mode::Routes) {
            for (const auto& [_, cable] : cables_) {
                if (!cable.port) {
                    continue;
                }
                SendSpec send{cable.exit.asic, &cable, {}};
                for (const auto& [to, _] : peer_rx_) {
                    send.to.push_back(to);
                }
                sends.push_back(std::move(send));
            }
            return sends;
        }
        const std::vector<const Cable*> by_index = reachable_cables();
        if (by_index.empty()) {
            return sends;
        }
        for (const auto& [from, _] : chips_) {
            std::map<const Cable*, SendSpec> by_cable;
            uint32_t d = 0;
            for (const auto& [to, _] : peer_rx_) {
                const Cable* cable = by_index[(slot_of(local_rx_, from) + d++) % by_index.size()];
                by_cable.try_emplace(cable, SendSpec{from, cable, {}}).first->second.to.push_back(to);
            }
            for (auto& [_, send] : by_cable) {
                sends.push_back(std::move(send));
            }
        }
        return sends;
    }

    // Append one worker's routes and payloads to the caller's program. Faults use the reserved receive
    // region and a batch long enough to exercise credit return. Returns the sender's route mode.
    uint32_t add_sender_worker(
        Program& program, uint32_t slot, uint32_t round, const SendSpec& send, std::vector<SentRecord>& my_sent) const {
        const auto& from_chip = chips_.at(send.from);
        const uint32_t k = 1 + slot;
        const auto grid = mesh_->compute_with_storage_grid_size();
        const CoreCoord core{k % grid.x, k / grid.x};
        const uint32_t base = mesh_->allocator()->get_base_allocator_addr(HalMemType::L1);

        const auto fault = send.fault;
        const bool invalid = fault != PacketFault::None;
        const uint32_t packets = invalid ? kRejectedPackets : kNumPackets;
        const uint32_t packet_payload = invalid ? rejected_payload() : payload_;
        const uint32_t words = packets * packet_payload / sizeof(uint32_t);
        std::vector<uint32_t> data;
        data.reserve(send.to.size() * words);
        for (uint64_t to : send.to) {
            for (uint32_t i = 0; i < words; ++i) {
                data.push_back(pattern(protocol_, domain_, send.from, to, round, i));
            }
        }
        write_worker_l1(from_chip.id, core, base + kSrcOffset, data);

        const char* malformed = "0";
        if (fault == PacketFault::SendType) {
            malformed = "1";
        } else if (fault == PacketFault::ScatterSize) {
            malformed = "2";
        }
        const auto kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .defines = {{"FABRIC_2D", "1"}, {"MALFORMED", malformed}}});

        const auto& exit = send.cable->exit;
        // 0: onto the cable here; 1: to the exit chip on this mesh; 2: toward the exit's mesh.
        uint32_t route = 0;
        if (send.from != exit.asic) {
            route = exit.mesh == my_mesh_ ? 1 : 2;
        }
        std::vector<uint32_t> args = {
            base + kSrcOffset,
            base + kHeaderOffset,
            packets,
            packet_payload,
            static_cast<uint32_t>(fused_),
            route,
            exit.chip,
            exit.mesh,
            exit.action,
            static_cast<uint32_t>(send.to.size())};
        const uint32_t rx_slot = slot_of(local_rx_, send.from);
        for (uint64_t to : send.to) {
            const auto& rx = peer_rx_.at(to);
            uint32_t chip = rx.chip;
            if (fault == PacketFault::ChipPastMesh) {
                chip = static_cast<uint32_t>(std::count_if(
                    peer_rx_.begin(), peer_rx_.end(), [&](const auto& p) { return p.second.mesh == rx.mesh; }));
            }
            const uint32_t mesh = fault == PacketFault::UnknownMesh ? 0xFFFFu : rx.mesh;
            // an invalid packet's write and semaphore both target the reserved region
            const uint32_t dst = rx.addr + (invalid ? rejected_offset(local_rx_.size()) : rx_slot * slot_bytes());
            const uint32_t sem = invalid ? dst : rx.addr + sem_offset(local_rx_.size(), rx_slot);
            args.insert(args.end(), {rx.x, rx.y, dst, mesh, chip, sem});
            my_sent.push_back(SentRecord{send.from, send.cable->peer.asic, to});
        }
        if (route == 0) {
            append_inter_domain_connection_rt_args(*send.cable->port, program, core, args);
        } else {
            append_fabric_connection_rt_args(
                *mesh_, from_chip.node, FabricNodeId(MeshId{exit.mesh}, exit.chip), exit.plane, program, core, args);
        }
        SetRuntimeArgs(program, kernel, core, args);
        return route;
    }

    // Sanity dispatches one send at a time; AllPairs/Routes group per-chip sends into non-colliding waves so two
    // workers on one chip never contend for the same router worker channel.
    std::vector<SentRecord> enqueue_sends(Mode mode, uint32_t round, ttsl::Span<const SendSpec> sends) {
        std::vector<SentRecord> my_sent;
        struct Wave {
            std::map<uint64_t, Program> programs;
            std::vector<SentRecord> records;
        };
        std::map<uint32_t, Wave> waves;
        std::map<uint64_t, uint32_t> cores_used;
        for (const auto& send : sends) {
            if (mode == Mode::Sanity) {
                Program single = CreateProgram();
                std::vector<SentRecord> records;
                const uint32_t route = add_sender_worker(single, 0, round, send, records);
                log_info(
                    tt::LogTest,
                    "domain {}: {} sends {} via {} ({})",
                    domain_,
                    send.from,
                    send.to.size(),
                    send.cable->peer.asic,
                    route == 0   ? "on the exit chip"
                    : route == 1 ? "this mesh"
                                 : "another mesh");
                distributed::MeshWorkload workload;
                workload.add_program(distributed::MeshCoordinateRange(chips_.at(send.from).coord), std::move(single));
                distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, true);
                my_sent.insert(my_sent.end(), records.begin(), records.end());
            } else {
                const uint32_t slot = cores_used[send.from]++;
                const uint32_t wave = (mode == Mode::Routes) ? 0 : slot;
                auto& batch = waves[wave];
                add_sender_worker(batch.programs[send.from], slot, round, send, batch.records);
            }
        }
        for (auto& [_, batch] : waves) {
            distributed::MeshWorkload workload;
            for (auto& [asic, program] : batch.programs) {
                workload.add_program(distributed::MeshCoordinateRange(chips_.at(asic).coord), std::move(program));
            }
            // not waited on until the checks: where a send stalls, the routers' counts show the link
            distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, false);
            my_sent.insert(my_sent.end(), batch.records.begin(), batch.records.end());
        }
        return my_sent;
    }

    // A packet of the peer's, or a piece of one where this domain's packets are smaller.
    uint32_t piece_words() const { return std::min(payload_, peer_payload_) / sizeof(uint32_t); }

    // Each wrong piece: stale (zero or last attempt's), or whose data it holds.
    std::string classify_corrupt_piece(
        uint32_t word, uint32_t offset, uint64_t from, uint64_t to, uint32_t round) const {
        std::string kind = "other";
        auto previous = protocol_;
        --previous.sequence;
        if (word == 0 || (protocol_.sequence > 1 && word == pattern(previous, peer_domain_, from, to, round, offset))) {
            kind = "stale";
        }
        for (const auto& [asic, _] : peer_rx_) {
            for (const auto& [dst, _] : local_rx_) {
                for (uint32_t j = 0; j < peer_bytes() / sizeof(uint32_t); j += piece_words()) {
                    if (word == pattern(protocol_, peer_domain_, asic, dst, round, j)) {
                        kind = fmt::format("asic {} to asic {} byte {}", asic, dst, j * sizeof(uint32_t));
                    }
                }
            }
        }
        return kind;
    }

    void log_rx_timeout_diagnostics(
        const FabricNodeId& dst_node,
        uint64_t from,
        uint64_t to,
        uint32_t round,
        ttsl::Span<const uint32_t> got) const {
        std::map<std::string, uint32_t> kinds;
        for (uint32_t p = 0; p < peer_bytes() / sizeof(uint32_t); p += piece_words()) {
            if (got[p] != pattern(protocol_, peer_domain_, from, to, round, p)) {
                kinds[fmt::format(
                    "byte {}: {}", p * sizeof(uint32_t), classify_corrupt_piece(got[p], p, from, to, round))]++;
            }
        }
        for (const auto& [kind, _] : kinds) {
            log_error(tt::LogTest, "chip {} from asic {}: {}", dst_node, from, kind);
        }
        std::fflush(nullptr);
    }

    void verify_received_sends(
        Mode mode, uint32_t round, const std::set<SentRecord>& expected, std::chrono::seconds timeout) const {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        // a pair sent over several cables (Routes) lands in one slot: the same data, an increment per copy
        std::map<std::pair<uint64_t, uint64_t>, uint32_t> copies;
        for (const auto& [from, via, to] : expected) {
            ++copies[{from, to}];
        }
        uint32_t checked = 0;
        for (const auto& [from, via, to] : expected) {
            const auto chip_it = chips_.find(to);
            if (chip_it == chips_.end()) {
                continue;
            }
            const uint32_t slot = slot_of(peer_rx_, from);
            const uint32_t slot_addr = local_rx_.at(to).addr + slot * slot_bytes();
            const uint32_t sem_addr = local_rx_.at(to).addr + sem_offset(peer_rx_.size(), slot);
            const uint32_t words = peer_bytes() / sizeof(uint32_t);
            const uint32_t expected_increments = fused_ ? kNumPackets * copies.at({from, to}) : 0;
            uint32_t wrong = 0;
            uint32_t increments = 0;
            while (true) {
                const std::vector<uint32_t> got = read_worker_l1(chip_it->second.id, kCore, slot_addr, peer_bytes());
                increments = read_worker_l1(chip_it->second.id, kCore, sem_addr, sizeof(uint32_t))[0];
                wrong = 0;
                for (uint32_t i = 0; i < words; ++i) {
                    wrong += got[i] != pattern(protocol_, peer_domain_, from, to, round, i);
                }
                if (wrong == 0 && increments == expected_increments) {
                    break;
                }
                if (std::chrono::steady_clock::now() > deadline) {
                    log_rx_timeout_diagnostics(chip_it->second.node, from, to, round, got);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_EQ(wrong, 0u) << "round " << round << ": chip " << to << " " << chip_it->second.node << " from asic "
                                 << from << " landing on " << via << ": " << wrong << " of " << words << " words wrong";
            ASSERT_EQ(increments, expected_increments)
                << "round " << round << ": chip " << to << " " << chip_it->second.node << " from asic " << from
                << ": semaphore increments, one a fused packet sent";
            ++checked;
        }
        ASSERT_GT(checked, 0u) << "no verified transfers on rank " << *protocol_.world->rank();
        log_info(tt::LogTest, "domain {} mesh {} round {}: checked {} sends", domain_, my_mesh_, round, checked);
        if (mode != Mode::Routes) {
            std::set<uint64_t> senders;
            for (const auto& sent : expected) {
                senders.insert(sent.from);
            }
            EXPECT_EQ(checked, chips_.size() * senders.size())
                << "round " << round << ": every sending peer chip to each here";
        }
    }

    // VC2 over the domain's mesh, Y then X from the landing chip: the packets each router forwards to a neighbour.
    LinkPacketMap predict_vc2_routes(
        const InterDomainMesh& dm, const std::set<SentRecord>& expected, uint32_t& longest_hops) const {
        const uint32_t cols = dm.shape()[1];
        std::map<ChipId, FabricNodeId> at_domain_chip;
        for (const auto& [node, chip] : dm.domain_chip) {
            at_domain_chip.emplace(chip, node);
        }
        auto domain_chip_of = [&](uint64_t asic) {
            const auto& rx = local_rx_.at(asic);
            return dm.domain_chip.at(FabricNodeId(MeshId{rx.mesh}, rx.chip));
        };

        LinkPacketMap predicted;
        longest_hops = 0;
        for (const auto& [_, via, to] : expected) {
            const ChipId a = domain_chip_of(via);
            const ChipId b = domain_chip_of(to);
            int y = a / cols, x = a % cols;
            const int dy = b / cols, dx = b % cols;
            longest_hops = std::max<uint32_t>(longest_hops, std::abs(y - dy) + std::abs(x - dx));
            while (y != dy || x != dx) {
                const int ny = y != dy ? y + (dy > y ? 1 : -1) : y;
                const int nx = y != dy ? x : x + (dx > x ? 1 : -1);
                // a peer packet larger than this domain's arrives as pieces
                predicted[{at_domain_chip.at(y * cols + x), at_domain_chip.at(ny * cols + nx)}] +=
                    kNumPackets * ((peer_payload_ + payload_ - 1) / payload_);
                y = ny;
                x = nx;
            }
        }
        return predicted;
    }

    void verify_vc2_routes(
        uint32_t round, const std::set<SentRecord>& expected, const ChannelTelemetryMap& before) const {
        // other meshes' traffic may still cross these routers until every process has received
        protocol_.world->barrier();
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& dm = control_plane.get_fabric_context().get_inter_domain_mesh();
        uint32_t longest_hops = 0;
        const LinkPacketMap predicted = predict_vc2_routes(dm, expected, longest_hops);
        const LinkPacketMap measured =
            measure_vc2_link_packets(control_plane, dm, before, packets_sent(*mesh_, chips_));

        uint32_t links = 0;
        for (const auto& [link, count] : measured) {
            const auto it = predicted.find(link);
            EXPECT_EQ(count, it == predicted.end() ? 0 : it->second)
                << "round " << round << ": " << link.first << " -> " << link.second;
            ++links;
        }
        if (dm.domain_chip.size() > 1) {
            ASSERT_GT(links, 0u) << "round " << round << ": no intra-domain router links measured";
        }
        log_info(
            tt::LogTest,
            "domain {} mesh {} round {}: {} links match VC2's routes over the {}x{} domain, longest {} hops",
            domain_,
            my_mesh_,
            round,
            links,
            dm.shape()[0],
            dm.shape()[1],
            longest_hops);
    }
};

TEST_F(InterDomain, Sanity) { run(Mode::Sanity); }

TEST_F(InterDomain, ConnectTimeoutRestoresPeer) {
    run(Mode::Sanity, 1);
    for (uint32_t caller : {0u, 1u}) {
        protocol_.begin_attempt();
        if (domain_ == caller) {
            for (const auto& [_, cable] : cables_) {
                if (!cable.port) {
                    continue;
                }
                const auto& port = *cable.port;
                const auto idle = get_inter_domain_control(port);
                disconnect_inter_domain(port);
                EXPECT_EQ(get_inter_domain_control(port).command, idle.command) << port.node;

                try {
                    connect_inter_domain(port, domain_, cable.peer.md, 0, std::chrono::seconds(2));
                    ADD_FAILURE() << port.node << ": connected with a zero connection ID";
                } catch (const std::runtime_error& e) {
                    EXPECT_NE(std::string_view(e.what()).find("connection ID must be nonzero"), std::string_view::npos)
                        << e.what();
                }
                const auto rejected = get_inter_domain_control(port);
                EXPECT_EQ(rejected.state, idle.state) << port.node;
                EXPECT_EQ(rejected.peer_domain_id, idle.peer_domain_id) << port.node;
                EXPECT_EQ(rejected.command, idle.command) << port.node;
                EXPECT_EQ(rejected.command_ack, idle.command_ack) << port.node;

                auto missing = cable.peer.md;
                missing.domain_id = 2;  // the two live domains are 0 and 1
                EXPECT_THROW(
                    connect_inter_domain(port, domain_, missing, protocol_.sequence, std::chrono::seconds(2)),
                    std::runtime_error);
                const auto after = get_inter_domain_control(port);
                EXPECT_EQ(after.state, InterDomainState::DRAIN) << port.node;
                EXPECT_EQ(after.peer_domain_id, peer_domain_) << port.node;
                const auto connect = next_inter_domain_request(idle.command, InterDomainCommand::CONNECT);
                EXPECT_EQ(after.command, next_inter_domain_request(connect, InterDomainCommand::ABORT)) << port.node;
                EXPECT_EQ(after.command_ack, after.command) << port.node;
            }
        }
        protocol_.world->barrier();
    }
    run(Mode::Sanity, 1);
}

TEST_F(InterDomain, RepeatedReconnect) {
    run(Mode::Sanity, 3);
    EXPECT_EQ(protocol_.sequence, 3u);
    EXPECT_EQ(protocol_.epoch, 1u);
    EXPECT_EQ(protocol_.peer_epoch, 1u);
}

TEST_F(InterDomain, PeerRestart) { run_peer_restart({0}); }

TEST_F(InterDomain, PeerRestartReverse) { run_peer_restart({1}); }

TEST_F(InterDomain, RepeatedPeerRestart) { run_peer_restart({0, 0}); }

TEST_F(InterDomain, RepeatedPeerRestartReverse) { run_peer_restart({1, 1}); }

TEST_F(InterDomain, AlternatingRestarts) { run_peer_restart({0, 1, 0}); }

TEST_F(InterDomain, AlternatingRestartsReverse) { run_peer_restart({1, 0, 1}); }

TEST_F(InterDomain, BothReopen) { run_both_reopen(); }

TEST_F(InterDomain, LateJoin) { run_late_join(); }

TEST_F(InterDomain, LateJoinReverse) { run_late_join(); }

TEST_F(InterDomain, PermanentLeave) { run_peer_restart({0}, true); }

TEST_F(InterDomain, PermanentLeaveReverse) { run_peer_restart({1}, true); }

TEST_F(InterDomain, AllPairs) { run(Mode::AllPairs); }

TEST_F(InterDomain, AllAtOnce) { run(Mode::Routes); }

TEST_F(InterDomain, PeerDropsAChipPastItsMesh) { run(Mode::AllPairs, 1, {PacketFault::ChipPastMesh}); }

TEST_F(InterDomain, PeerDropsALandingOutsideTheDomain) { run(Mode::AllPairs, 1, {PacketFault::UnknownMesh}); }

TEST_F(InterDomain, PeerDropsAMalformedPacket) {
    run(Mode::AllPairs, 1, {PacketFault::SendType, PacketFault::ScatterSize});
}

TEST_F(InterDomain, RelayingPlanes) { run_relaying_planes(); }

TEST_F(InterDomain, SplitCreditOrder) { run_relaying_planes(/*credit_order=*/true); }

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_test
