// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <enchantum/enchantum.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <thread>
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
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/fabric/inter_domain.hpp>
#include <tt-metalium/experimental/fabric/fabric_telemetry_reader.hpp>

#include <internal/cluster.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"

namespace tt::tt_fabric::inter_domain_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
using distributed::multihost::ContextPtr;
using distributed::multihost::DistributedContext;

constexpr uint32_t kNumPackets = 4;  // per pair
constexpr uint32_t kPacketSize = 1024;
constexpr uint32_t kBytes = kNumPackets * kPacketSize;
constexpr uint32_t kWords = kBytes / sizeof(uint32_t);
constexpr uint32_t kWordsPerPacket = kPacketSize / sizeof(uint32_t);
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kSrcOffset = 4096;  // a sender's data, a pair after another
constexpr uint32_t kDstOffset = 4096;  // on kCore, a slot per sending chip
const CoreCoord kCore{0, 0};           // receives; the senders are on the cores after it

enum class Mode { Sanity, AllPairs, Routes };

std::optional<uint32_t> env_u32(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::optional<uint32_t>(std::stoul(v)) : std::nullopt;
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
struct SentRecord {
    uint64_t from = 0, via = 0, to = 0;
    auto operator<=>(const SentRecord&) const = default;
};
static_assert(sizeof(PortInfo) == 72 && std::has_unique_object_representations_v<PortInfo>);
static_assert(sizeof(RxInfo) == 32 && std::has_unique_object_representations_v<RxInfo>);
static_assert(sizeof(SentRecord) == 24 && std::has_unique_object_representations_v<SentRecord>);

using RxMap = std::map<uint64_t, RxInfo>;
using CableKey = std::pair<uint64_t, uint64_t>;

struct Cable {
    PortInfo exit;
    PortInfo peer;
    std::optional<InterDomainPort> port;
    uint32_t min_asic_chan = 0;
};
using CableMap = std::map<CableKey, Cable>;
using CableFlowSnapshot = std::map<CableKey, std::vector<uint32_t>>;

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
};

using ChannelTelemetryMap = std::map<std::pair<FabricNodeId, chan_id_t>, uint64_t>;
using LinkPacketMap = std::map<std::pair<FabricNodeId, FabricNodeId>, uint64_t>;

// All-gathers variable-length record spans across `world`, returning one vector per world rank.
// Collective: every rank of `world` calls it in the same order with the same T (no padding bytes).
template <class T>
    requires std::has_unique_object_representations_v<T> && std::is_default_constructible_v<T>
std::vector<std::vector<T>> all_gather_by_rank(const DistributedContext& world, ttsl::Span<const T> mine) {
    const int n_ranks = *world.size();
    int my_count = static_cast<int>(mine.size());
    std::vector<int> counts(n_ranks, 0);
    world.all_gather(
        ttsl::as_writable_bytes(ttsl::Span<int>(&my_count, 1)),
        ttsl::as_writable_bytes(ttsl::Span<int>(counts.data(), counts.size())));
    const int max_count = *std::ranges::max_element(counts);
    std::vector<std::vector<T>> out(n_ranks);
    if (max_count == 0) {
        return out;
    }
    const size_t stride = static_cast<size_t>(max_count) * sizeof(T);
    std::vector<std::byte> send_buf(stride, std::byte{0});
    if (!mine.empty()) {
        std::memcpy(send_buf.data(), mine.data(), mine.size_bytes());
    }
    std::vector<std::byte> recv_buf(static_cast<size_t>(n_ranks) * stride, std::byte{0});
    world.all_gather(ttsl::Span<std::byte>(send_buf), ttsl::Span<std::byte>(recv_buf));
    for (int r = 0; r < n_ranks; ++r) {
        out[r].resize(counts[r]);
        if (counts[r] > 0) {
            std::memcpy(out[r].data(), recv_buf.data() + static_cast<size_t>(r) * stride, counts[r] * sizeof(T));
        }
    }
    return out;
}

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

// what `from` sends `to`
uint32_t pattern(uint32_t domain, uint64_t from, uint64_t to, uint32_t round, uint32_t i) {
    return (domain << 24) ^ (round << 20) ^ static_cast<uint32_t>(from * 2654435761u) ^
           static_cast<uint32_t>(to * 0x85EBCA77u) ^ (i * 0x9E3779B9u);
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
//   - Sanity, AllPairs: every chip of each domain sends to every chip of the other, over a cable by the pair among
//     those its mesh reaches (its own mesh's and its neighbours'): from the exit chip straight onto it, from its mesh
//     VC0 to the exit chip, from a neighbour VC0 then VC1 across the boundary; landing on the peer's chip, then VC2
//     across its domain. A sending chip and cable at a time (Sanity), or all together (AllPairs).
//   - Routes: from each exit chip to every chip of the other domain, all together, then the packets each router sent
//     checked against VC2's routes over the domain's mesh.
class InterDomain : public ::testing::Test {
protected:
    inline static ::testing::TestEventListener* abort_listener_ = nullptr;

    ContextPtr world_;
    std::shared_ptr<distributed::MeshDevice> mesh_;
    uint32_t domain_ = 0;
    uint32_t peer_domain_ = 0;
    uint32_t my_mesh_ = 0;
    bool active_ = false;
    bool saved_graph_builder_ = false;
    bool saved_inter_domain_ = false;
    bool saved_telemetry_ = false;

    LocalChipMap chips_;
    CableMap cables_;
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
        world_ = DistributedContext::get_world_context();
        if (world_->subcontext_count() < 2) {
            GTEST_SKIP() << "needs two MPI sub-contexts: see run_inter_domain_sanity.sh";
        }
        ASSERT_EQ(world_->subcontext_count(), 2);
        const auto sub_id = world_->subcontext_id();
        ASSERT_TRUE(sub_id.has_value());
        domain_ = static_cast<uint32_t>(**sub_id);
        ASSERT_LT(domain_, 2u);
        peer_domain_ = 1u - domain_;

        auto& rto = MetalContext::instance().rtoptions();
        saved_graph_builder_ = rto.get_fabric_graph_builder();
        saved_inter_domain_ = rto.get_fabric_inter_domain();
        saved_telemetry_ = rto.get_enable_fabric_telemetry();
        active_ = true;
        rto.set_fabric_graph_builder(true);
        rto.set_fabric_inter_domain(true);
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        if (info != nullptr && std::string_view(info->name()) == "AllAtOnce") {
            rto.set_enable_all_telemetry();
        }

        // TT_INTER_DOMAIN_FABRIC: FABRIC_2D by default, or a torus
        const char* fabric_env = std::getenv("TT_INTER_DOMAIN_FABRIC");
        const auto fabric = enchantum::cast<FabricConfig>(fabric_env ? fabric_env : "FABRIC_2D");
        ASSERT_TRUE(fabric.has_value()) << "unknown TT_INTER_DOMAIN_FABRIC " << (fabric_env ? fabric_env : "");
        SetFabricConfig(*fabric);
        mesh_ = distributed::MeshDevice::create(
            distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
        my_mesh_ = *mesh_->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
        log_info(tt::LogTest, "world rank {}: domain {}, mesh {}", *world_->rank(), domain_, my_mesh_);
    }

    void TearDown() override {
        if (!active_) {
            return;
        }
        if (mesh_ != nullptr) {
            mesh_->close();
            mesh_.reset();
        }
        SetFabricConfig(FabricConfig::DISABLED);
        auto& rto = MetalContext::instance().rtoptions();
        rto.set_fabric_graph_builder(saved_graph_builder_);
        rto.set_fabric_inter_domain(saved_inter_domain_);
        rto.set_enable_fabric_telemetry(saved_telemetry_);
        active_ = false;
    }

    void run(Mode mode) {
        discover_local_chips();
        ASSERT_NO_FATAL_FAILURE(exchange_domain_ports());
        ASSERT_NO_FATAL_FAILURE(exchange_metadata_host_rx());
        if (mode == Mode::Routes) {
            ASSERT_TRUE(MetalContext::instance().rtoptions().get_enable_fabric_telemetry());
        }

        const CableFlowSnapshot idle = snapshot_idle_cables();
        const std::vector<SendSpec> sends = plan_sends(mode);
        const uint32_t rounds = env_u32("TT_INTER_DOMAIN_ROUNDS").value_or(2);
        const auto timeout = std::chrono::seconds(env_u32("TT_INTER_DOMAIN_DEADLINE_S").value_or(30));

        for (uint32_t round = 0; round < rounds; ++round) {
            clear_local_rx_buffers();
            const ChannelTelemetryMap before =
                (mode == Mode::Routes) ? packets_sent(*mesh_, chips_) : ChannelTelemetryMap{};

            connect_peer_domain(round);

            const std::vector<SentRecord> my_sent = enqueue_sends(mode, round, sends);
            const std::set<SentRecord> expected = stop_new_requests(round, my_sent);

            verify_received_sends(mode, round, expected, timeout);
            if (mode == Mode::Routes) {
                ASSERT_NO_FATAL_FAILURE(verify_vc2_routes(round, expected, before));
            }

            distributed::Finish(mesh_->mesh_command_queue());
            world_->barrier();

            ASSERT_NO_FATAL_FAILURE(wait_outstanding(round, idle, timeout));
            disconnect_peer_domain(round);
        }
    }

private:
    template <class T>
        requires std::has_unique_object_representations_v<T> && std::is_default_constructible_v<T>
    std::pair<std::vector<T>, std::vector<T>> all_gather_by_domain(ttsl::Span<const T> mine) const {
        const auto gathered = all_gather_by_rank<T>(*world_, mine);
        const auto sub_sizes = world_->subcontext_sizes();
        std::vector<T> local, peer;
        for (int r = 0; r < static_cast<int>(gathered.size()); ++r) {
            const uint32_t d = domain_of_rank(sub_sizes, r);
            if (d == domain_) {
                local.insert(local.end(), gathered[r].begin(), gathered[r].end());
            } else if (d == peer_domain_) {
                peer.insert(peer.end(), gathered[r].begin(), gathered[r].end());
            }
        }
        return {std::move(local), std::move(peer)};
    }

    void discover_local_chips() {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto my_rank = control_plane.get_local_host_rank_id_binding();
        chips_.clear();
        for (const auto& coord : control_plane.get_mesh_graph().get_coord_range(MeshId{my_mesh_}, my_rank)) {
            const auto node = mesh_->get_fabric_node_id(coord);
            const uint64_t asic = *tt::tt_metal::internal::get_chip_unique_id_from_fabric_node_id(*mesh_, node);
            const ChipId chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(node);
            chips_.emplace(asic, LocalChip{.coord = coord, .id = chip_id, .node = node});
            log_info(tt::LogTest, "domain {}: {} is device {}, asic {}", domain_, node, chip_id, asic);
        }
    }

    // Exchanges PortInfo across `world_` (EXCHANGE_METADATA_HOST) and pairs cables between `domain_` and
    // `peer_domain_` in minmax(asic, peer_asic) order, keeping the lowest channel on the lower ASIC.
    void exchange_domain_ports() {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        std::vector<InterDomainPort> local_ports;
        std::vector<PortInfo> my_ports;
        for (const auto& port : get_inter_domain_ports(*mesh_)) {
            if (!port.has_router) {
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
            EXPECT_EQ(get_inter_domain_state(port), InterDomainState::DRAIN);
        }

        log_info(
            tt::LogTest, "domain {} mesh {}: EXCHANGE_METADATA_HOST ({} ports)", domain_, my_mesh_, my_ports.size());
        const auto [mine_all, peer_all] = all_gather_by_domain<PortInfo>(my_ports);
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

    // Exchanges RxInfo across `world_` (EXCHANGE_METADATA_HOST) and indexes `local_rx_` and `peer_rx_` by ASIC ID.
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
        const auto [local_all, peer_all] = all_gather_by_domain<RxInfo>(my_rx);
        local_rx_.clear();
        peer_rx_.clear();
        for (const auto& rx : local_all) {
            ASSERT_TRUE(local_rx_.emplace(rx.asic, rx).second)
                << "duplicate asic " << rx.asic << " in domain " << domain_;
        }
        for (const auto& rx : peer_all) {
            ASSERT_TRUE(peer_rx_.emplace(rx.asic, rx).second)
                << "duplicate asic " << rx.asic << " in domain " << peer_domain_;
        }
        ASSERT_FALSE(peer_rx_.empty()) << "no receive chips in domain " << peer_domain_;
    }

    // Connects local cables in `cables_` key order (NOTIFY_PEER_HS_START, WAIT_ROUTER_HS_COMPLETE) with no collective
    // between calls, then barriers on `world_` once all routers reach SERVICE_TRAFFIC (WAIT_DISCONNECT_REQ).
    void connect_peer_domain(uint32_t round) const {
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
            connect_inter_domain(*cable.port, domain_, cable.peer.md);
            EXPECT_EQ(get_inter_domain_state(*cable.port), InterDomainState::SERVICE_TRAFFIC);
        }
        world_->barrier();
        log_info(
            tt::LogTest, "domain {} mesh {} round {}: WAIT_DISCONNECT_REQ (SERVICE_TRAFFIC)", domain_, my_mesh_, round);
    }

    // Disconnects local cables in `cables_` key order (DISCONNECT_ROUTERS) with no collective between calls, then
    // barriers on `world_`.
    void disconnect_peer_domain(uint32_t round) const {
        log_info(tt::LogTest, "domain {} mesh {} round {}: DISCONNECT_ROUTERS", domain_, my_mesh_, round);
        for (const auto& [_, cable] : cables_) {
            if (cable.port) {
                disconnect_inter_domain(*cable.port);
                EXPECT_EQ(get_inter_domain_state(*cable.port), InterDomainState::DRAIN);
            }
        }
        world_->barrier();
    }

    // Exchanges the round's SentRecords across `world_` once local sends are enqueued (STOP_NEW_REQUESTS).
    std::set<SentRecord> stop_new_requests(uint32_t round, ttsl::Span<const SentRecord> my_sent) const {
        log_info(
            tt::LogTest,
            "domain {} mesh {} round {}: STOP_NEW_REQUESTS ({} sends)",
            domain_,
            my_mesh_,
            round,
            my_sent.size());
        const auto [_, peer_sent] = all_gather_by_domain<SentRecord>(my_sent);
        return {peer_sent.begin(), peer_sent.end()};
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

    CableFlowSnapshot snapshot_idle_cables() const {
        CableFlowSnapshot idle;
        for (const auto& [key, cable] : cables_) {
            if (cable.port) {
                idle[key] = read_router_flow_counts(*cable.port);
            }
        }
        return idle;
    }

    // Polls each local cable router until its flow-control stream registers match `idle` within `timeout`
    // (WAIT_OUTSTANDING), then barriers on `world_`.
    void wait_outstanding(uint32_t round, const CableFlowSnapshot& idle, std::chrono::seconds timeout) const {
        log_info(tt::LogTest, "domain {} mesh {} round {}: WAIT_OUTSTANDING", domain_, my_mesh_, round);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (const auto& [key, cable] : cables_) {
            if (!cable.port) {
                continue;
            }
            for (auto cur = read_router_flow_counts(*cable.port); cur != idle.at(key);
                 cur = read_router_flow_counts(*cable.port)) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                    << "cable " << cable.port->node << " never drained: [" << fmt::format("{}", fmt::join(cur, ","))
                    << "], at rest [" << fmt::format("{}", fmt::join(idle.at(key), ",")) << "]";
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        world_->barrier();
    }

    void clear_local_rx_buffers() const {
        std::vector<uint32_t> zeros(peer_rx_.size() * kWords, 0);
        for (const auto& [asic, chip] : chips_) {
            write_worker_l1(chip.id, kCore, local_rx_.at(asic).addr, zeros);
        }
    }

    // The cables this mesh reaches: its own and its neighbours' (VC1 crosses one mesh boundary, as intermesh traffic).
    std::vector<const Cable*> reachable_cables() const {
        const auto& mesh_graph = MetalContext::instance().get_control_plane().get_mesh_graph();
        std::set<uint32_t> reach{my_mesh_};
        for (const auto& chip : mesh_graph.get_inter_mesh_connectivity()[my_mesh_]) {
            for (const auto& [neighbour, _] : chip) {
                reach.insert(*neighbour);
            }
        }
        std::vector<const Cable*> out;
        for (const auto& [_, cable] : cables_) {
            if (reach.contains(cable.exit.mesh)) {
                out.push_back(&cable);
            }
        }
        if (out.empty()) {
            log_warning(
                tt::LogTest, "domain {} mesh {}: no cable within one mesh boundary, sends nothing", domain_, my_mesh_);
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

    uint32_t add_sender_worker(
        Program& program, uint32_t slot, uint32_t round, const SendSpec& send, std::vector<SentRecord>& my_sent) const {
        const auto& from_chip = chips_.at(send.from);
        const uint32_t k = 1 + slot;
        const auto grid = mesh_->compute_with_storage_grid_size();
        const CoreCoord core{k % grid.x, k / grid.x};
        const uint32_t base = mesh_->allocator()->get_base_allocator_addr(HalMemType::L1);

        std::vector<uint32_t> data;
        data.reserve(send.to.size() * kWords);
        for (uint64_t to : send.to) {
            for (uint32_t i = 0; i < kWords; ++i) {
                data.push_back(pattern(domain_, send.from, to, round, i));
            }
        }
        write_worker_l1(from_chip.id, core, base + kSrcOffset, data);

        const auto kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .defines = {{"FABRIC_2D", "1"}}});

        const auto& exit = send.cable->exit;
        // 0: onto the cable here; 1: to the exit chip on this mesh; 2: toward the exit's mesh.
        uint32_t route = 0;
        if (send.from != exit.asic) {
            route = exit.mesh == my_mesh_ ? 1 : 2;
        }
        std::vector<uint32_t> args = {
            base + kSrcOffset,
            base + kHeaderOffset,
            kNumPackets,
            kPacketSize,
            route,
            exit.chip,
            exit.mesh,
            exit.action,
            static_cast<uint32_t>(send.to.size())};
        const uint32_t slot_offset = slot_of(local_rx_, send.from) * kBytes;
        for (uint64_t to : send.to) {
            const auto& rx = peer_rx_.at(to);
            args.insert(args.end(), {rx.x, rx.y, rx.addr + slot_offset, rx.mesh, rx.chip});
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
        std::map<uint32_t, std::map<uint64_t, Program>> waves;
        std::map<uint64_t, uint32_t> cores_used;
        for (const auto& send : sends) {
            if (mode == Mode::Sanity) {
                Program single = CreateProgram();
                const uint32_t route = add_sender_worker(single, 0, round, send, my_sent);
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
                distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, true);
            } else {
                const uint32_t slot = cores_used[send.from]++;
                const uint32_t wave = (mode == Mode::Routes) ? 0 : slot;
                add_sender_worker(waves[wave][send.from], slot, round, send, my_sent);
            }
        }
        for (auto& [_, programs] : waves) {
            distributed::MeshWorkload workload;
            for (auto& [asic, program] : programs) {
                workload.add_program(distributed::MeshCoordinateRange(chips_.at(asic).coord), std::move(program));
            }
            // not waited on until the checks: where a send stalls, the routers' counts show the link
            distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, false);
        }
        return my_sent;
    }

    // Each wrong packet: stale (zero or last round's), or whose data it holds.
    std::string classify_corrupt_packet(
        uint32_t word, uint32_t offset, uint64_t from, uint64_t to, uint32_t round) const {
        std::string kind = "other";
        if (word == 0 || (round > 0 && word == pattern(peer_domain_, from, to, round - 1, offset))) {
            kind = "stale";
        }
        for (const auto& [asic, _] : peer_rx_) {
            for (const auto& [dst, _] : local_rx_) {
                for (uint32_t j = 0; j < kWords; j += kWordsPerPacket) {
                    if (word == pattern(peer_domain_, asic, dst, round, j)) {
                        kind = fmt::format("asic {} to asic {} packet {}", asic, dst, j / kWordsPerPacket);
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
        for (uint32_t p = 0; p < kWords; p += kWordsPerPacket) {
            if (got[p] != pattern(peer_domain_, from, to, round, p)) {
                kinds[fmt::format(
                    "packet {}: {}", p / kWordsPerPacket, classify_corrupt_packet(got[p], p, from, to, round))]++;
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
        uint32_t checked = 0;
        for (const auto& [from, via, to] : expected) {
            const auto chip_it = chips_.find(to);
            if (chip_it == chips_.end()) {
                continue;
            }
            const uint32_t slot_addr = local_rx_.at(to).addr + slot_of(peer_rx_, from) * kBytes;
            uint32_t wrong = 0;
            while (true) {
                const std::vector<uint32_t> got = read_worker_l1(chip_it->second.id, kCore, slot_addr, kBytes);
                wrong = 0;
                for (uint32_t i = 0; i < kWords; ++i) {
                    wrong += got[i] != pattern(peer_domain_, from, to, round, i);
                }
                if (wrong == 0) {
                    break;
                }
                if (std::chrono::steady_clock::now() > deadline) {
                    log_rx_timeout_diagnostics(chip_it->second.node, from, to, round, got);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ++checked;
            EXPECT_EQ(wrong, 0u) << "round " << round << ": chip " << to << " " << chip_it->second.node << " from asic "
                                 << from << " landing on " << via << ": " << wrong << " of " << kWords
                                 << " words wrong";
        }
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
                predicted[{at_domain_chip.at(y * cols + x), at_domain_chip.at(ny * cols + nx)}] += kNumPackets;
                y = ny;
                x = nx;
            }
        }
        return predicted;
    }

    void verify_vc2_routes(
        uint32_t round, const std::set<SentRecord>& expected, const ChannelTelemetryMap& before) const {
        // other meshes' traffic may still cross these routers until every process has received
        world_->barrier();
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

TEST_F(InterDomain, AllPairs) { run(Mode::AllPairs); }

TEST_F(InterDomain, AllAtOnce) { run(Mode::Routes); }

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_test
