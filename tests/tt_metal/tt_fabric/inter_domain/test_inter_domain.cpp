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
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <distributed/mesh_device_view_impl.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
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
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kSrcOffset = 4096;  // a sender's data, a pair after another
constexpr uint32_t kDstOffset = 4096;  // on kCore, a slot per sending chip
const CoreCoord kCore{0, 0};           // receives; the senders are on the cores after it

std::optional<uint32_t> env_u32(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::optional<uint32_t>(std::stoul(v)) : std::nullopt;
}

// Returns, for each world rank, the records that rank gave. Collective: every rank of
// `world` calls it in the same order with the same T. T has no padding bytes.
template <class T>
    requires std::has_unique_object_representations_v<T> && std::is_default_constructible_v<T>
std::vector<std::vector<T>> all_gather_vec(const DistributedContext& world, ttsl::Span<const T> mine) {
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

struct Cable {
    PortInfo exit;
    PortInfo peer;
    std::optional<InterDomainPort> port;
    uint32_t min_asic_chan = 0;
};
using CableMap = std::map<std::pair<uint64_t, uint64_t>, Cable>;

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

// Packets each of this process's routers sent, by (chip, eth channel).
std::map<std::pair<FabricNodeId, chan_id_t>, uint64_t> packets_sent(
    const distributed::MeshDevice& mesh, const std::map<uint64_t, FabricNodeId>& node_of) {
    std::map<std::pair<FabricNodeId, chan_id_t>, uint64_t> sent;
    for (const auto& [_, node] : node_of) {
        for (const auto& sample : read_fabric_telemetry(mesh, node)) {
            if (sample.snapshot.dynamic_info) {
                sent[{node, sample.channel_id}] = sample.snapshot.dynamic_info->tx_bandwidth.packets_sent;
            }
        }
    }
    return sent;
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

// Exchanges PortInfo across `world` (EXCHANGE_METADATA_HOST) and pairs cables between `domain` and `peer_domain` in
// minmax(asic, peer_asic) order, keeping the lowest channel on the lower ASIC for each ASIC pair.
CableMap exchange_domain_ports(
    const DistributedContext& world,
    const distributed::MeshDevice& mesh,
    uint32_t domain,
    uint32_t peer_domain,
    uint32_t my_mesh) {
    const auto& control_plane = MetalContext::instance().get_control_plane();
    std::vector<InterDomainPort> local_ports;
    for (const auto& port : get_inter_domain_ports(mesh)) {
        if (port.has_router) {
            local_ports.push_back(port);
        }
    }
    std::vector<PortInfo> my_ports;
    my_ports.reserve(local_ports.size());
    for (const auto& port : local_ports) {
        my_ports.push_back(PortInfo{
            .asic = get_inter_domain_port_asic(port),
            .peer_asic = port.peer_asic,
            .chan = port.eth_chan,
            .peer_chan = port.peer_chan,
            .md = get_inter_domain_metadata(port, domain),
            .mesh = *port.node.mesh_id,
            .chip = port.node.chip_id,
            .plane = port.plane,
            .action = 1u << control_plane.routing_direction_to_eth_direction(port.direction)});
        EXPECT_EQ(get_inter_domain_state(port), InterDomainState::DRAIN);
    }

    log_info(tt::LogTest, "domain {} mesh {}: EXCHANGE_METADATA_HOST ({} ports)", domain, my_mesh, my_ports.size());
    const auto gathered = all_gather_vec<PortInfo>(world, my_ports);
    const auto sub_sizes = world.subcontext_sizes();
    std::vector<PortInfo> mine_all, peer_all;
    for (int r = 0; r < static_cast<int>(gathered.size()); ++r) {
        const uint32_t d = domain_of_rank(sub_sizes, r);
        if (d == domain) {
            mine_all.insert(mine_all.end(), gathered[r].begin(), gathered[r].end());
        } else if (d == peer_domain) {
            peer_all.insert(peer_all.end(), gathered[r].begin(), gathered[r].end());
        }
    }

    CableMap cables;
    for (const auto& p : mine_all) {
        for (const auto& q : peer_all) {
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
    for (auto& [_, cable] : cables) {
        for (size_t i = 0; i < local_ports.size(); ++i) {
            if (my_ports[i].asic == cable.exit.asic && my_ports[i].chan == cable.exit.chan) {
                cable.port = local_ports[i];
            }
        }
    }
    return cables;
}

// Connects this process's cables in `cables` key order (NOTIFY_PEER_HS_START, WAIT_ROUTER_HS_COMPLETE) with no
// collective between calls, then barriers on `world` once all routers reach SERVICE_TRAFFIC (WAIT_DISCONNECT_REQ).
void connect_peer_domain(
    const DistributedContext& world, uint32_t domain, uint32_t my_mesh, uint32_t round, const CableMap& cables) {
    for (const auto& [_, cable] : cables) {
        if (!cable.port) {
            continue;
        }
        log_info(
            tt::LogTest,
            "domain {} mesh {} round {}: NOTIFY_PEER_HS_START / WAIT_ROUTER_HS_COMPLETE {} chan {} {} plane {} to asic "
            "{} chan {}",
            domain,
            my_mesh,
            round,
            cable.port->node,
            cable.port->eth_chan,
            enchantum::to_string(cable.port->direction),
            cable.port->plane,
            cable.peer.asic,
            cable.peer.chan);
        connect_inter_domain(*cable.port, domain, cable.peer.md);
        EXPECT_EQ(get_inter_domain_state(*cable.port), InterDomainState::SERVICE_TRAFFIC);
    }
    world.barrier();
    log_info(tt::LogTest, "domain {} mesh {} round {}: WAIT_DISCONNECT_REQ (SERVICE_TRAFFIC)", domain, my_mesh, round);
}

// Disconnects this process's cables in `cables` key order (DISCONNECT_ROUTERS) with no collective between calls, then
// barriers on `world`.
void disconnect_peer_domain(
    const DistributedContext& world, uint32_t domain, uint32_t my_mesh, uint32_t round, const CableMap& cables) {
    log_info(tt::LogTest, "domain {} mesh {} round {}: DISCONNECT_ROUTERS", domain, my_mesh, round);
    for (const auto& [_, cable] : cables) {
        if (cable.port) {
            disconnect_inter_domain(*cable.port);
            EXPECT_EQ(get_inter_domain_state(*cable.port), InterDomainState::DRAIN);
        }
    }
    world.barrier();
}

// Exchanges RxInfo across `world` (EXCHANGE_METADATA_HOST) and populates `my_domain_rx` and `peer_rx` keyed by ASIC ID,
// asserting that no ASIC ID appears twice in one domain.
void exchange_metadata_host_rx(
    const DistributedContext& world,
    uint32_t domain,
    uint32_t peer_domain,
    uint32_t my_mesh,
    ttsl::Span<const RxInfo> my_rx,
    RxMap& my_domain_rx,
    RxMap& peer_rx) {
    log_info(tt::LogTest, "domain {} mesh {}: EXCHANGE_METADATA_HOST ({} rx)", domain, my_mesh, my_rx.size());
    const auto gathered = all_gather_vec<RxInfo>(world, my_rx);
    const auto sub_sizes = world.subcontext_sizes();
    for (int r = 0; r < static_cast<int>(gathered.size()); ++r) {
        const uint32_t d = domain_of_rank(sub_sizes, r);
        RxMap* target = (d == domain) ? &my_domain_rx : (d == peer_domain ? &peer_rx : nullptr);
        if (target == nullptr) {
            continue;
        }
        for (const auto& rx : gathered[r]) {
            const auto [_, inserted] = target->emplace(rx.asic, rx);
            ASSERT_TRUE(inserted) << "duplicate asic " << rx.asic << " in domain " << d;
        }
    }
}

// Exchanges the round's SentRecords across `world` once local sends are enqueued (STOP_NEW_REQUESTS) and returns the
// records sent by `peer_domain`.
std::set<SentRecord> stop_new_requests(
    const DistributedContext& world,
    uint32_t domain,
    uint32_t peer_domain,
    uint32_t my_mesh,
    uint32_t round,
    ttsl::Span<const SentRecord> my_sent) {
    log_info(
        tt::LogTest,
        "domain {} mesh {} round {}: STOP_NEW_REQUESTS ({} sends)",
        domain,
        my_mesh,
        round,
        my_sent.size());
    const auto gathered = all_gather_vec<SentRecord>(world, my_sent);
    const auto sub_sizes = world.subcontext_sizes();
    std::set<SentRecord> peer_sent;
    for (int r = 0; r < static_cast<int>(gathered.size()); ++r) {
        if (domain_of_rank(sub_sizes, r) == peer_domain) {
            peer_sent.insert(gathered[r].begin(), gathered[r].end());
        }
    }
    return peer_sent;
}

// Polls each local cable router until its flow-control stream registers match `idle` within `timeout`
// (WAIT_OUTSTANDING), then barriers on `world`.
template <typename AtRestFn>
void wait_outstanding(
    const DistributedContext& world,
    uint32_t domain,
    uint32_t my_mesh,
    uint32_t round,
    const CableMap& cables,
    const std::map<std::pair<uint64_t, uint64_t>, std::vector<uint32_t>>& idle,
    const AtRestFn& at_rest,
    std::chrono::seconds timeout) {
    log_info(tt::LogTest, "domain {} mesh {} round {}: WAIT_OUTSTANDING", domain, my_mesh, round);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (const auto& [key, cable] : cables) {
        if (!cable.port) {
            continue;
        }
        while (true) {
            const auto current = at_rest(*cable.port);
            if (current == idle.at(key)) {
                break;
            }
            ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                << "cable " << cable.port->node << " never drained: [" << fmt::format("{}", fmt::join(current, ","))
                << "], at rest [" << fmt::format("{}", fmt::join(idle.at(key), ",")) << "]";
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    world.barrier();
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
enum class Mode { Sanity, AllPairs, Routes };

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
            rto.set_enable_fabric_telemetry(true);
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
        const bool all_at_once = mode != Mode::Sanity;
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& mesh_graph = control_plane.get_mesh_graph();
        const auto my_rank = control_plane.get_local_host_rank_id_binding();

        std::map<uint64_t, distributed::MeshCoordinate> coord_of;
        std::map<uint64_t, IDevice*> device_of;
        std::map<uint64_t, tt::tt_fabric::FabricNodeId> node_of;
        for (const auto& coord : mesh_graph.get_coord_range(MeshId{my_mesh_}, my_rank)) {
            const auto node = mesh_->get_fabric_node_id(coord);
            const uint64_t asic = *tt::tt_metal::internal::get_chip_unique_id_from_fabric_node_id(*mesh_, node);
            coord_of.emplace(asic, coord);
            device_of[asic] = mesh_->get_view().impl().get_device(coord);
            node_of.emplace(asic, node);
            log_info(tt::LogTest, "domain {}: {} is device {}, asic {}", domain_, node, device_of[asic]->id(), asic);
        }

        const CableMap cables = exchange_domain_ports(*world_, *mesh_, domain_, peer_domain_, my_mesh_);
        ASSERT_FALSE(cables.empty()) << "no cable to domain " << peer_domain_;

        std::vector<RxInfo> my_rx;
        my_rx.reserve(device_of.size());
        for (const auto& [asic, dev] : device_of) {
            const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
            const auto core = dev->worker_core_from_logical_core(kCore);
            const auto& node = node_of.at(asic);
            my_rx.push_back(RxInfo{
                .asic = asic,
                .x = static_cast<uint32_t>(core.x),
                .y = static_cast<uint32_t>(core.y),
                .addr = base + kDstOffset,
                .mesh = *node.mesh_id,
                .chip = node.chip_id,
                .reserved = 0});
        }
        RxMap my_domain_rx, peer_rx;
        exchange_metadata_host_rx(*world_, domain_, peer_domain_, my_mesh_, my_rx, my_domain_rx, peer_rx);
        ASSERT_FALSE(peer_rx.empty()) << "no receive chips in domain " << peer_domain_;

        const bool check_routes = mode == Mode::Routes;
        if (check_routes) {
            ASSERT_TRUE(MetalContext::instance().rtoptions().get_enable_fabric_telemetry());
        }

        // a cable router's worker, forwarding, receiver and downstream stream registers: idle before traffic, and
        // again once its traffic has drained
        const auto& builder_context = control_plane.get_fabric_context().get_builder_context();
        const auto& hal = MetalContext::instance().hal();
        const uint32_t overlay_base = hal.get_noc_overlay_start_addr();
        const uint32_t stream_stride = hal.get_noc_stream_reg_space_size();
        const uint32_t space_avail_offset =
            static_cast<uint32_t>(sizeof(uint32_t)) * hal.get_noc_stream_remote_dest_buf_space_available_reg_index();
        const uint32_t count_mask = (1u << hal.get_noc_stream_remote_dest_words_free_width()) - 1;
        const auto at_rest = [&](const InterDomainPort& port) {
            const auto& cluster = MetalContext::instance().get_cluster();
            const auto it =
                std::find_if(node_of.begin(), node_of.end(), [&](const auto& kv) { return kv.second == port.node; });
            TT_FATAL(it != node_of.end(), "cable port {} is not on a local device", port.node);
            const auto chip = device_of.at(it->first)->id();
            const auto router_xy = tt_cxy_pair(chip, cluster.get_virtual_eth_core_from_channel(chip, port.eth_chan));
            const auto streams = router_flow_streams(builder_context.get_stream_assignment(port.node.mesh_id));
            std::vector<uint32_t> counts;
            counts.reserve(streams.size());
            for (uint32_t stream : streams) {
                uint32_t value = 0;
                cluster.read_reg(&value, router_xy, overlay_base + stream_stride * stream + space_avail_offset);
                counts.push_back(value & count_mask);
            }
            return counts;
        };

        std::map<std::pair<uint64_t, uint64_t>, std::vector<uint32_t>> idle;
        for (const auto& [key, cable] : cables) {
            if (cable.port) {
                idle[key] = at_rest(*cable.port);
            }
        }

        const uint32_t region = static_cast<uint32_t>(peer_rx.size()) * kBytes;  // a slot per peer chip
        const uint32_t rounds = env_u32("TT_INTER_DOMAIN_ROUNDS").value_or(2);
        const auto deadline_timeout = std::chrono::seconds(env_u32("TT_INTER_DOMAIN_DEADLINE_S").value_or(30));

        for (uint32_t round = 0; round < rounds; ++round) {
            for (const auto& [asic, dev] : device_of) {
                std::vector<uint32_t> zeros(region / 4, 0);
                tt::tt_metal::detail::WriteToDeviceL1(dev, kCore, my_domain_rx.at(asic).addr, zeros);
            }

            const auto before =
                check_routes ? packets_sent(*mesh_, node_of) : decltype(packets_sent(*mesh_, node_of)){};
            connect_peer_domain(*world_, domain_, my_mesh_, round, cables);

            // one worker per sending chip and cable, sending to each of `to` in turn
            struct Send {
                uint64_t from;
                const Cable* cable;
                std::vector<uint64_t> to;
            };
            std::vector<Send> sends;
            // the cables this mesh reaches: its own and its neighbours' (VC1 crosses one mesh boundary, as intermesh
            // traffic does)
            std::set<uint32_t> reach{my_mesh_};
            for (const auto& chip : mesh_graph.get_inter_mesh_connectivity()[my_mesh_]) {
                for (const auto& [neighbour, _] : chip) {
                    reach.insert(*neighbour);
                }
            }
            std::vector<const Cable*> by_index;
            for (const auto& [_, cable] : cables) {
                if (reach.contains(cable.exit.mesh)) {
                    by_index.push_back(&cable);
                }
            }
            if (by_index.empty()) {
                log_warning(
                    tt::LogTest,
                    "domain {} mesh {}: no cable within one mesh boundary, sends nothing",
                    domain_,
                    my_mesh_);
            }
            if (mode == Mode::Routes) {
                for (const auto& [_, cable] : cables) {
                    if (cable.port) {
                        Send send{cable.exit.asic, &cable, {}};
                        for (const auto& [to, _] : peer_rx) {
                            send.to.push_back(to);
                        }
                        sends.push_back(std::move(send));
                    }
                }
            } else if (!by_index.empty()) {
                for (const auto& [from, _] : device_of) {
                    std::map<const Cable*, Send> by_cable;
                    uint32_t d = 0;
                    for (const auto& [to, _] : peer_rx) {
                        const Cable* cable = by_index[(slot_of(my_domain_rx, from) + d++) % by_index.size()];
                        by_cable.try_emplace(cable, Send{from, cable, {}}).first->second.to.push_back(to);
                    }
                    for (auto& [_, send] : by_cable) {
                        sends.push_back(std::move(send));
                    }
                }
            }

            std::vector<SentRecord> my_sent;
            // all at once: in waves, each chip's sends a core each; a chip's next send in the next wave, as two could
            // share a router's worker channel (one worker at a time). Routes' sends each have their cable's own: one
            // wave.
            std::map<uint32_t, std::map<uint64_t, Program>> waves;
            std::map<uint64_t, uint32_t> cores_used;
            for (auto& send : sends) {
                IDevice* dev = device_of.at(send.from);
                const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
                const uint32_t k = 1 + (all_at_once ? cores_used[send.from]++ : 0);
                const auto grid = dev->compute_with_storage_grid_size();
                const CoreCoord core{k % grid.x, k / grid.x};
                std::vector<uint32_t> data;
                for (uint64_t to : send.to) {
                    for (uint32_t i = 0; i < kBytes / 4; ++i) {
                        data.push_back(pattern(domain_, send.from, to, round, i));
                    }
                }
                tt::tt_metal::detail::WriteToDeviceL1(dev, core, base + kSrcOffset, data);
                Program single = CreateProgram();
                Program& program = all_at_once ? waves[mode == Mode::Routes ? 0 : k - 1][send.from] : single;
                const auto kernel = CreateKernel(
                    program,
                    "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                    core,
                    DataMovementConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                        .defines = {{"FABRIC_2D", "1"}}});
                const auto& exit = send.cable->exit;
                // onto the cable here; to the exit chip, on this mesh; or toward the exit's mesh
                uint32_t route = 2;
                if (send.from == exit.asic) {
                    route = 0;
                } else if (exit.mesh == my_mesh_) {
                    route = 1;
                }
                std::vector<uint32_t> args = {
                    base + kSrcOffset,
                    base + kHeaderOffset,
                    kNumPackets,
                    kPacketSize,
                    route,
                    exit.chip,
                    exit.mesh,
                    exit.action};
                args.push_back(static_cast<uint32_t>(send.to.size()));
                for (uint64_t to : send.to) {
                    const auto& rx = peer_rx.at(to);
                    args.insert(
                        args.end(),
                        {rx.x, rx.y, rx.addr + slot_of(my_domain_rx, send.from) * kBytes, rx.mesh, rx.chip});
                    my_sent.push_back(SentRecord{send.from, send.cable->peer.asic, to});
                }
                if (route == 0) {
                    append_inter_domain_connection_rt_args(*send.cable->port, program, core, args);
                } else {
                    append_fabric_connection_rt_args(
                        *mesh_,
                        node_of.at(send.from),
                        FabricNodeId(MeshId{exit.mesh}, exit.chip),
                        exit.plane,
                        program,
                        core,
                        args);
                }
                SetRuntimeArgs(program, kernel, core, args);
                if (!all_at_once) {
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
                    workload.add_program(distributed::MeshCoordinateRange(coord_of.at(send.from)), std::move(single));
                    distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, true);
                }
            }
            for (auto& [_, programs] : waves) {
                distributed::MeshWorkload workload;
                for (auto& [asic, program] : programs) {
                    workload.add_program(distributed::MeshCoordinateRange(coord_of.at(asic)), std::move(program));
                }
                // not waited on until the checks: where a send stalls, the routers' counts show the link
                distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, false);
            }

            const std::set<SentRecord> expected_sent =
                stop_new_requests(*world_, domain_, peer_domain_, my_mesh_, round, my_sent);

            const auto rx_deadline = std::chrono::steady_clock::now() + deadline_timeout;
            uint32_t checked = 0;
            for (const auto& [from, via, to] : expected_sent) {
                if (!device_of.contains(to)) {
                    continue;
                }
                uint32_t wrong = 0;
                while (true) {
                    std::vector<uint32_t> got;
                    tt::tt_metal::detail::ReadFromDeviceL1(
                        device_of.at(to),
                        kCore,
                        my_domain_rx.at(to).addr + slot_of(peer_rx, from) * kBytes,
                        kBytes,
                        got);
                    wrong = 0;
                    for (uint32_t i = 0; i < kBytes / 4; ++i) {
                        wrong += got[i] != pattern(peer_domain_, from, to, round, i);
                    }
                    if (wrong == 0) {
                        break;
                    }
                    if (std::chrono::steady_clock::now() > rx_deadline) {
                        // each wrong packet: stale (zero or last round's), or whose data it holds
                        std::map<std::string, uint32_t> kinds;
                        for (uint32_t p = 0; p < kBytes / 4; p += 256) {
                            if (got[p] == pattern(peer_domain_, from, to, round, p)) {
                                continue;
                            }
                            std::string kind = "other";
                            if (got[p] == 0 ||
                                (round > 0 && got[p] == pattern(peer_domain_, from, to, round - 1, p))) {
                                kind = "stale";
                            }
                            for (const auto& [asic, _] : peer_rx) {
                                for (const auto& [dst, _] : my_domain_rx) {
                                    for (uint32_t j = 0; j < kBytes / 4; j += 256) {
                                        if (got[p] == pattern(peer_domain_, asic, dst, round, j)) {
                                            kind = fmt::format("asic {} to asic {} packet {}", asic, dst, j / 256);
                                        }
                                    }
                                }
                            }
                            kinds[fmt::format("packet {}: {}", p / 256, kind)]++;
                        }
                        for (const auto& [kind, n] : kinds) {
                            log_error(tt::LogTest, "chip {} from asic {}: {}", node_of.at(to), from, kind);
                        }
                        std::fflush(nullptr);
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                ++checked;
                EXPECT_EQ(wrong, 0u) << "round " << round << ": chip " << to << " " << node_of.at(to) << " from asic "
                                     << from << " landing on " << via << ": " << wrong << " of " << kBytes / 4
                                     << " words wrong";
            }
            log_info(tt::LogTest, "domain {} mesh {} round {}: checked {} sends", domain_, my_mesh_, round, checked);
            if (mode != Mode::Routes) {
                std::set<uint64_t> senders;
                for (const auto& [from, via, to] : expected_sent) {
                    senders.insert(from);
                }
                EXPECT_EQ(checked, device_of.size() * senders.size())
                    << "round " << round << ": every sending peer chip to each here";
            }

            if (mode == Mode::Routes) {
                // other meshes' traffic may still cross these routers until every process has received
                world_->barrier();
                // VC2 over the domain's mesh, Y then X from the landing chip: the packets each of this process's
                // routers forwards to a neighbour in the domain, counted, against what each one sent
                const auto& dm = control_plane.get_fabric_context().get_inter_domain_mesh();
                const uint32_t cols = dm.shape()[1];
                std::map<ChipId, FabricNodeId> at_domain_chip;
                for (const auto& [node, chip] : dm.domain_chip) {
                    at_domain_chip.emplace(chip, node);
                }
                std::map<std::pair<FabricNodeId, FabricNodeId>, uint64_t> predicted;
                uint32_t longest = 0;
                auto node_at = [&](uint64_t asic) {
                    const auto& rx = my_domain_rx.at(asic);
                    return FabricNodeId(MeshId{rx.mesh}, rx.chip);
                };
                for (const auto& [from, via, to] : expected_sent) {
                    const auto a = dm.domain_chip.at(node_at(via));
                    const auto b = dm.domain_chip.at(node_at(to));
                    int y = a / cols, x = a % cols;
                    const int dy = b / cols, dx = b % cols;
                    longest = std::max<uint32_t>(longest, std::abs(y - dy) + std::abs(x - dx));
                    while (y != dy || x != dx) {
                        const int ny = y != dy ? y + (dy > y ? 1 : -1) : y;
                        const int nx = y != dy ? x : x + (dx > x ? 1 : -1);
                        predicted[{at_domain_chip.at(y * cols + x), at_domain_chip.at(ny * cols + nx)}] += kNumPackets;
                        y = ny;
                        x = nx;
                    }
                }
                const auto after = packets_sent(*mesh_, node_of);
                std::map<std::pair<FabricNodeId, FabricNodeId>, uint64_t> measured;
                for (const auto& [key, count] : after) {
                    const auto& [node, chan] = key;
                    std::optional<FabricNodeId> peer_node;
                    if (const auto live = control_plane.try_get_connected_mesh_chip_chan_ids(node, chan)) {
                        peer_node = live->first;
                    }
                    for (const auto& l : dm.vc2_links) {
                        if (l.a == node && l.a_chan == chan) {
                            peer_node = l.b;
                        } else if (l.b == node && l.b_chan == chan) {
                            peer_node = l.a;
                        }
                    }
                    if (peer_node && dm.domain_chip.contains(*peer_node)) {
                        const auto was = before.find(key);
                        measured[{node, *peer_node}] += count - (was == before.end() ? 0 : was->second);
                    }
                }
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
                    cols,
                    longest);
            }

            distributed::Finish(mesh_->mesh_command_queue());
            world_->barrier();

            wait_outstanding(*world_, domain_, my_mesh_, round, cables, idle, at_rest, deadline_timeout);
            disconnect_peer_domain(*world_, domain_, my_mesh_, round, cables);
        }
    }
};

TEST_F(InterDomain, Sanity) { run(Mode::Sanity); }

TEST_F(InterDomain, AllPairs) { run(Mode::AllPairs); }

TEST_F(InterDomain, AllAtOnce) { run(Mode::Routes); }

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_test
