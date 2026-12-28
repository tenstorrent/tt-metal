// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <distributed/mesh_device_view_impl.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/fabric/inter_domain.hpp>
#include <internal/cluster.hpp>

#include "domain_traffic.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/inter_domain_control.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include "tests/tt_metal/tt_fabric/common/fabric_command_interface.hpp"

namespace tt::tt_fabric::inter_domain_cleanup_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
using inter_domain_test::DistributedContext;
using inter_domain_test::DomainProtocol;
using inter_domain_test::InterDomainTest;
using inter_domain_test::PortInfo;
using inter_domain_test::RecordKind;
using inter_domain_test::RxInfo;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kPacketSize = 1024;
constexpr uint32_t kPacketsPerSender = 64;
constexpr uint32_t kSenderBytes = kPacketsPerSender * kPacketSize;
constexpr uint32_t kHeaderOffset = 0;
// The sender's progress and hold words, past its packet header.
constexpr uint32_t kProgressOffset = 1024;
constexpr uint32_t kCapacityOffset = kProgressOffset + 4;
constexpr uint32_t kFreeSlotsOffset = kProgressOffset + 8;
constexpr uint32_t kHoldOffset = kProgressOffset + 16;
constexpr uint32_t kSrcOffset = 4096;
constexpr uint32_t kDstOffset = 4096;
const CoreCoord kRxCore{0, 0};
const CoreCoord kTxCore{1, 0};
constexpr auto kStepTimeout = std::chrono::minutes(5);
constexpr auto kSettle = std::chrono::seconds(2);
constexpr auto kFinishDeadline = std::chrono::seconds(30);

uint32_t pattern(uint32_t domain, uint64_t from, uint32_t batch, uint32_t word) {
    return (domain << 24) ^ (batch << 20) ^ static_cast<uint32_t>(from * 2654435761u) ^ (word * 0x9E3779B9u);
}

// Address of the region's fused arrival counter before the payloads. Throws if it would precede L1 storage.
uint32_t counter_addr(const RxInfo& rx, uint32_t region) {
    constexpr uint32_t stride = 16;
    if (region >= kDstOffset / stride) {
        throw std::out_of_range(fmt::format("no space for arrival counter of region {}", region));
    }
    return rx.addr - (region + 1) * stride;
}

// What a run of the sender kernel does beyond Domain::start_senders' defaults.
struct Requests {
    uint32_t count = 1;         // destinations per sender: regions first_region onward
    uint32_t first_region = 0;  // a region is a kSenderBytes slot per sending chip at the peer's receive address
    bool marker = false;        // every non-exit chip posts a drain marker after any requests and holds
    bool every_chip = false;    // every chip sends, the exit chip on the worker channel, in one workload
    bool progress = false;      // each sender counts the packets it published (Domain::published_when_still)
    bool hold = false;          // each sender holds between requests and before its marker or close (Domain::release)
    bool fused = false;         // each packet increments its region's arrival counter
    bool halve_second_request_packets = false;  // same byte count with twice as many writes
    uint32_t packets = kPacketsPerSender;  // 1..kPacketsPerSender packets per request
    uint32_t repeats = 1;                  // times each sender goes through its requests
};

class Domain {
public:
    uint32_t id = 0, peer = 0, failed = 0;
    DomainProtocol protocol;
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::map<uint64_t, IDevice*> device_of;
    std::map<uint64_t, distributed::MeshCoordinate> coord_of;
    std::map<uint64_t, FabricNodeId> node_of;
    std::vector<InterDomainPort> ports;
    std::vector<PortInfo> mine, theirs;
    std::vector<RxInfo> my_rx, peer_rx;
    size_t receiver = 0;  // which chip of the receiving domain takes the requests, the same on both hosts

    std::shared_future<void> finish;

    // A test that ends with sender work still enqueued (a fatal failure or an exception before close) ends the
    // process here: releasing the mesh device would block on that work.
    ~Domain() { exit_if_work_is_stuck(); }

    bool is_failed() const { return id == failed; }

    // Both hosts rendezvous on the test threads, even when a router is paused. Returns the peer's value.
    uint32_t step(std::string_view name, uint32_t value = 0) {
        log_info(tt::LogTest, "domain {}: {}", id, name);
        return protocol.step(name, value);
    }

    // The routing planes TT_INTER_DOMAIN_ROUTING_PLANES_<domain> gives this domain, if any.
    std::optional<uint8_t> routing_planes() const {
        const char* value = std::getenv(fmt::format("TT_INTER_DOMAIN_ROUTING_PLANES_{}", protocol.domain).c_str());
        if (value == nullptr) {
            return std::nullopt;
        }
        const auto planes = std::stoul(value);
        if (planes == 0 || planes > 255) {
            throw std::invalid_argument(fmt::format("{} routing planes: a count is 1 to 255", planes));
        }
        return static_cast<uint8_t>(planes);
    }

    // Opens this host's mesh and collects its ports and receive addresses. Returns false if the test cannot run on it.
    bool open(const FabricRouterConfig& router_config) {
        SetFabricConfig(
            FabricConfig::FABRIC_2D,
            FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
            routing_planes(),
            FabricTensixConfig::DISABLED,
            FabricUDMMode::DISABLED,
            FabricManagerMode::DEFAULT,
            router_config);
        mesh =
            distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& mesh_graph = control_plane.get_mesh_graph();
        const uint32_t my_mesh = *mesh->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
        const auto my_rank = control_plane.get_local_host_rank_id_binding();
        if (mesh_graph.get_mesh_ids().size() != 1 || mesh_graph.get_host_ranks(MeshId{my_mesh}).size() != 1) {
            return false;
        }
        for (const auto& coord : mesh_graph.get_coord_range(MeshId{my_mesh}, my_rank)) {
            const auto node = mesh->get_fabric_node_id(coord);
            const uint64_t asic = *tt::tt_metal::internal::get_chip_unique_id_from_fabric_node_id(*mesh, node);
            coord_of.emplace(asic, coord);
            device_of[asic] = mesh->get_view().impl().get_device(coord);
            node_of.emplace(asic, node);
        }
        for (const auto& port : get_inter_domain_ports(*mesh)) {
            if (port.has_router && port.link_trained) {
                ports.push_back(port);
                mine.push_back(PortInfo{
                    .asic = get_inter_domain_port_asic(port),
                    .peer_asic = port.peer_asic,
                    .chan = port.eth_chan,
                    .peer_chan = port.peer_chan,
                    .md = get_inter_domain_metadata(port, id),
                    .mesh = *port.node.mesh_id,
                    .chip = port.node.chip_id,
                    .plane = port.plane,
                    .action =
                        Routing2DCodec::action_bit(control_plane.routing_direction_to_eth_direction(port.direction))});
            }
        }
        for (const auto& [asic, dev] : device_of) {
            const auto core = dev->worker_core_from_logical_core(kRxCore);
            const auto& node = node_of.at(asic);
            my_rx.push_back(RxInfo{
                asic,
                static_cast<uint32_t>(core.x),
                static_cast<uint32_t>(core.y),
                dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kDstOffset,
                *node.mesh_id,
                node.chip_id});
        }
        return !mine.empty() && !my_rx.empty();
    }

    // Closing a mesh can block on outstanding work, so a stuck queue requires process termination.
    void exit_if_work_is_stuck() const {
        if (finish.valid() && finish.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            log_error(tt::LogTest, "domain {}: enqueued work never finished; exiting without closing the device", id);
            std::fflush(nullptr);
            std::_Exit(1);
        }
    }

    void close() {
        exit_if_work_is_stuck();
        if (mesh) {
            mesh->close();
            mesh.reset();
        }
        SetFabricConfig(FabricConfig::DISABLED);
    }

    std::optional<PortInfo> peer_end(size_t i) const {
        for (const auto& q : theirs) {
            if (q.asic == mine[i].peer_asic && q.chan == mine[i].peer_chan) {
                return q;
            }
        }
        return std::nullopt;
    }

    // Every port's control block, in `ports` order.
    std::vector<InterDomainRouterControl> controls() const {
        std::vector<InterDomainRouterControl> out;
        out.reserve(ports.size());
        for (const auto& port : ports) {
            out.push_back(get_inter_domain_control(port));
        }
        return out;
    }

    // Chips in the healthy domain and in the failed one.
    size_t healthy_chips() const { return is_failed() ? peer_rx.size() : my_rx.size(); }
    size_t failed_chips() const { return is_failed() ? my_rx.size() : peer_rx.size(); }

    // A domain id that is neither this domain's nor its peer's.
    uint32_t unknown_domain() const {
        uint32_t out = 255;
        while (out == id || out == peer) {
            --out;
        }
        return out;
    }

    // Both hosts need the same cable and traversal order because each connect blocks until its peer joins.
    std::vector<size_t> cables() const {
        std::map<std::pair<uint64_t, uint64_t>, std::pair<uint32_t, size_t>> best;
        const bool lower = id < peer;
        for (size_t i = 0; i < mine.size(); ++i) {
            const auto q = peer_end(i);
            if (!q) {
                continue;
            }
            const uint32_t rank = lower ? mine[i].chan : q->chan;
            const auto key = lower ? std::pair{mine[i].asic, q->asic} : std::pair{q->asic, mine[i].asic};
            const auto it = best.find(key);
            if (it == best.end() || rank < it->second.first) {
                best[key] = {rank, i};
            }
        }
        std::vector<size_t> out;
        out.reserve(best.size());
        for (const auto& [_, v] : best) {
            out.push_back(v.second);
        }
        return out;
    }

    // Connects this host's ends of the cables in order, waiting up to timeout per cable.
    // Both hosts reserve the same fresh connection ID before either calls.
    void connect_all(
        const std::vector<size_t>& cables,
        uint32_t connection_id,
        std::chrono::milliseconds timeout = std::chrono::seconds(30)) const {
        for (size_t i : cables) {
            connect_inter_domain(ports[i], id, peer_end(i)->md, connection_id, timeout);
            ASSERT_EQ(get_inter_domain_control(ports[i]).state, InterDomainState::SERVICE_TRAFFIC);
        }
    }

    // Each of `cables` disconnected gracefully, with disconnect_inter_domain's default timeout.
    void disconnect_all(const std::vector<size_t>& cables) const {
        for (size_t i : cables) {
            disconnect_inter_domain(ports[i]);
        }
    }

    // Connects all cables or just the first on both sides, clears `clear_regions` receive regions and waits at
    // "connected". Returns the connected cables. Throws when there is none.
    std::vector<size_t> connect(uint32_t clear_regions = 0, bool first_only = false) {
        auto out = cables();
        if (out.empty()) {
            throw std::runtime_error(fmt::format("domain {}: no cable to domain {}", id, peer));
        }
        if (first_only) {
            out.resize(1);
        }
        connect_all(out, protocol.begin_attempt());
        if (clear_regions != 0) {
            clear_rx(clear_regions);
        }
        step("connected");
        return out;
    }

    // The failed domain parks its routers on `cables` (PAUSE, set_routers); then both sides step "hung".
    void hang(const std::vector<size_t>& cables) {
        if (is_failed()) {
            set_routers(cables, RouterCommand::PAUSE);
        }
        step("hung");
    }

    // Both hosts disconnect `cables` and rendezvous before teardown closes their meshes.
    void done(const std::vector<size_t>& cables = {}) {
        disconnect_all(cables);
        step("done");
    }

    // Sends PAUSE or RUN to all named routers. Returns whether they reached that state within five seconds.
    static bool command_routers(const std::vector<InterDomainPort>& named, RouterCommand command) {
        FabricCommandInterface routers(MetalContext::instance().get_control_plane());
        for (const auto& router : named) {
            routers.issue_command_to_router(router.node, router.eth_chan, command);
        }
        const auto want = command == RouterCommand::PAUSE ? RouterState::PAUSED : RouterState::RUNNING;
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        for (const auto& router : named) {
            while (routers.read_router_state(router.node, router.eth_chan) != want) {
                if (Clock::now() > deadline) {
                    log_error(
                        tt::LogTest,
                        "router {} chan {} never reached state {}",
                        router.node,
                        router.eth_chan,
                        static_cast<uint32_t>(want));
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        return true;
    }
    void set_routers(const std::vector<size_t>& cables, RouterCommand command) const {
        std::vector<InterDomainPort> named;
        named.reserve(cables.size());
        for (size_t i : cables) {
            named.push_back(ports[i]);
        }
        ASSERT_TRUE(command_routers(named, command));
    }

    // Every router that answers a source drop, as the call lists them.
    std::vector<InterDomainPort> routers() const {
        std::vector<FabricNodeId> chips;
        for (const auto& [_, node] : node_of) {
            chips.push_back(node);
        }
        return inter_domain_detail::source_drop_routers(ports.front().context, chips);
    }

    // Those on `node`, or on every chip, that face another chip of this domain.
    std::vector<InterDomainPort> inner_routers(std::optional<FabricNodeId> node = std::nullopt) const {
        auto out = routers();
        std::erase_if(out, [&](const InterDomainPort& router) {
            return (node && router.node != *node) || std::ranges::any_of(ports, [&](const InterDomainPort& port) {
                       return port.node == router.node && port.eth_chan == router.eth_chan;
                   });
        });
        return out;
    }

    // Slots of every channel of these routers.
    static uint32_t slots_of(const std::vector<InterDomainPort>& named) {
        const auto& builder = MetalContext::instance().get_control_plane().get_fabric_context().get_builder_context();
        uint32_t total = 0;
        for (const auto& router : named) {
            const auto& layout = builder.get_router_channel_layout(router.node, router.eth_chan);
            for (const auto* channels : {&layout.senders, &layout.receivers}) {
                for (const auto& vc : *channels) {
                    for (const auto& channel : vc) {
                        total += channel.num_slots;
                    }
                }
            }
        }
        return total;
    }

    // VC2 slots these routers have refused, dropped ones included.
    static uint32_t refused_by(const std::vector<InterDomainPort>& named) {
        uint32_t total = 0;
        for (const auto& router : named) {
            total += get_inter_domain_control(router).refused_packets;
        }
        return total;
    }
    uint32_t refused() const { return refused_by(routers()); }

    // The receiving chip, on either host.
    const RxInfo& receiving() const { return (is_failed() ? peer_rx : my_rx).at(receiver); }
    FabricNodeId receiving_node() const { return FabricNodeId{MeshId{receiving().mesh}, receiving().chip}; }

    // The chips a packet that lands on `from` crosses to `to` in this domain: Y, then X, over the domain's grid.
    static std::vector<FabricNodeId> vc2_path(const FabricNodeId& from, const FabricNodeId& to) {
        const auto& domain = MetalContext::instance().get_control_plane().get_fabric_context().get_inter_domain_mesh();
        const auto cols = static_cast<int>(domain.shape()[1]);
        std::map<int, FabricNodeId> node_at;
        for (const auto& [node, chip] : domain.domain_chip) {
            node_at.emplace(static_cast<int>(chip), node);
        }
        int chip = domain.domain_chip.at(from);
        const int last = domain.domain_chip.at(to);
        std::vector<FabricNodeId> path{from};
        while (chip != last) {
            const int step = chip / cols != last / cols ? cols : 1;
            chip += last > chip ? step : -step;
            path.push_back(node_at.at(chip));
        }
        return path;
    }

    // Collective on both hosts. The healthy one picks links by their indices in `ports`; returns this host's indices of
    // the same links in that order.
    std::vector<size_t> agree_on_links(const std::vector<size_t>& picked) const {
        std::vector<PortInfo> chosen;
        for (size_t i : picked) {
            chosen.push_back(mine[i]);
        }
        const auto theirs_chosen = protocol.all_gather_by_domain<PortInfo>(RecordKind::Ports, chosen).second;
        if (!is_failed()) {
            return picked;
        }
        std::vector<size_t> out;
        for (const auto& far : theirs_chosen) {
            for (size_t i = 0; i < mine.size(); ++i) {
                if (mine[i].asic == far.peer_asic && mine[i].chan == far.peer_chan) {
                    out.push_back(i);
                }
            }
        }
        return out;
    }

    // Those of `cables` whose healthy end is not the chip that receives, so that the healthy domain forwards what comes
    // in over them. The same on both hosts.
    std::vector<size_t> forwarded_cables(const std::vector<size_t>& cables) const {
        std::vector<size_t> out;
        std::ranges::copy_if(cables, std::back_inserter(out), [&](size_t i) {
            return (is_failed() ? mine[i].peer_asic : mine[i].asic) != receiving().asic;
        });
        return out;
    }

    // Polls the port until done accepts its control block, or returns an empty result at kFinishDeadline.
    template <typename Done>
    std::optional<InterDomainRouterControl> control_when(const InterDomainPort& port, Done done) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        while (true) {
            const auto c = get_inter_domain_control(port);
            if (done(c)) {
                return c;
            }
            if (Clock::now() > deadline) {
                return std::nullopt;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // force_disconnect_inter_domain_peer on `mesh` toward `failed_peer`.
    std::vector<InterDomainPort> cleanup(
        uint32_t failed_peer, std::chrono::milliseconds timeout = std::chrono::seconds(30)) const {
        return force_disconnect_inter_domain_peer(*mesh, failed_peer, timeout);
    }

    // Waits for the sender work enqueued so far; throws when it does not finish within kFinishDeadline.
    void wait_for_senders() const {
        if (finish.valid() && !finished_within(kFinishDeadline)) {
            const auto error =
                fmt::format("domain {}: enqueued sender work did not finish within {} s", id, kFinishDeadline.count());
            log_error(tt::LogTest, "{}", error);  // the process exits before the exception is reported
            throw std::runtime_error(error);
        }
    }

    // For each of `cables`, every chip but its exit chip posts its drain marker (a start_senders run with no request),
    // once the sender work enqueued before has finished, so each marker follows its chip's last request. Call it once
    // per wave, while the wave is pending. On a domain of one chip, whose waves need no marker, it only waits. Throws
    // as wait_for_senders.
    void post_markers(const std::vector<size_t>& cables) {
        wait_for_senders();
        if (device_of.size() == 1) {
            return;
        }
        for (size_t i : cables) {
            start_senders(i, 0, false, {.count = 0, .marker = true});
            wait_for_senders();
        }
    }

    // The exit chip uses the worker channel. Other chips exercise the forwarding channels. The cleanup drains both.
    // Returns the packets the run's requests hold.
    uint32_t start_senders(size_t cable, uint32_t batch, bool from_exit_chip = false, Requests requests = {}) {
        if (requests.packets == 0 || requests.packets > kPacketsPerSender) {
            throw std::invalid_argument(fmt::format("invalid request size of {} packets", requests.packets));
        }
        if (requests.halve_second_request_packets && (requests.count != 2 || !requests.hold)) {
            throw std::invalid_argument("halving the packet size requires two requests with a hold between them");
        }
        const auto& port = ports[cable];
        const uint64_t exit_asic = mine[cable].asic;
        const RxInfo& to = peer_rx.at(receiver);
        const uint32_t out_cable = mine[cable].action;
        distributed::MeshWorkload workload;
        uint32_t started = 0;
        uint32_t slot = 0;
        for (const auto& [asic, dev] : device_of) {
            const bool on_exit_chip = asic == exit_asic;
            const bool marker = requests.marker && !on_exit_chip;
            const uint32_t count = requests.every_chip || on_exit_chip == from_exit_chip ? requests.count : 0;
            if (count == 0 && !marker) {
                ++slot;
                continue;
            }
            const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
            if (requests.progress || requests.hold) {
                std::vector<uint32_t> zeros((kHoldOffset + 8 - kProgressOffset) / 4, 0);
                tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, base + kProgressOffset, zeros);
            }
            const uint32_t request_words = requests.packets * kPacketSize / 4;
            constexpr size_t marker_words = sizeof(InterDomainRouterControl::marker_payload) / sizeof(uint32_t);
            std::vector<uint32_t> data(count == 0 ? marker_words : count * request_words, 0);
            for (uint32_t r = 0; r < count; ++r) {
                const uint32_t first_word = (requests.first_region + r) * (kSenderBytes / 4);
                for (uint32_t w = 0; w < request_words; ++w) {
                    data[r * request_words + w] = pattern(id, asic, batch, first_word + w);
                }
            }
            tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, base + kSrcOffset, data);
            Program program = CreateProgram();
            const auto kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                kTxCore,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::RISCV_0_default,
                    .defines = {
                        {"FABRIC_2D", "1"},
                        {"HALVE_SECOND_REQUEST_PACKETS", requests.halve_second_request_packets ? "1" : "0"},
                        {"REPEATS", std::to_string(requests.repeats)}}});
            std::vector<uint32_t> args = {
                base + kSrcOffset,
                base + kHeaderOffset,
                requests.packets,
                kPacketSize,
                static_cast<uint32_t>(requests.fused),
                on_exit_chip ? 0u : 1u,
                port.node.chip_id,
                *port.node.mesh_id,
                out_cable};
            if (marker) {
                const auto m = get_inter_domain_drain_marker(port);
                args.insert(
                    args.end(),
                    {m.exit_node.chip_id,
                     *m.exit_node.mesh_id,
                     static_cast<uint32_t>(m.router_core.x),
                     static_cast<uint32_t>(m.router_core.y),
                     m.payload_addr,
                     m.count_addr});
            } else {
                args.insert(args.end(), {0, 0, 0, 0, 0, 0});
            }
            args.insert(
                args.end(), {requests.progress ? base + kProgressOffset : 0u, requests.hold ? base + kHoldOffset : 0u});
            args.push_back(count);
            for (uint32_t r = 0; r < count; ++r) {
                const uint32_t region = requests.first_region + r;
                args.insert(
                    args.end(),
                    {to.x,
                     to.y,
                     to.addr + (region * static_cast<uint32_t>(device_of.size()) + slot) * kSenderBytes,
                     to.mesh,
                     to.chip,
                     requests.fused ? counter_addr(to, region) : 0u});
            }
            if (on_exit_chip) {
                append_inter_domain_connection_rt_args(port, program, kTxCore, args);
            } else {
                append_fabric_connection_rt_args(
                    *mesh, node_of.at(asic), port.node, port.plane, program, kTxCore, args);
            }
            SetRuntimeArgs(program, kernel, kTxCore, args);
            workload.add_program(distributed::MeshCoordinateRange(coord_of.at(asic)), std::move(program));
            started += count * requests.packets * requests.repeats;
            if (requests.halve_second_request_packets && count > 1) {
                started += requests.packets;
            }
            ++slot;
        }
        distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(0), workload, false);
        auto done = std::make_shared<std::promise<void>>();
        finish = done->get_future().share();
        std::thread([queue = &mesh->mesh_command_queue(0), done] {
            distributed::Finish(*queue);
            done->set_value();
        }).detach();
        return started;
    }

    // Waits up to within for the latest enqueued run. Call after start_senders.
    bool finished_within(std::chrono::seconds within) const {
        return finish.wait_for(within) == std::future_status::ready;
    }

    // The 32-bit word at `offset` past the L1 base of the sender core on `cable`'s exit chip.
    uint32_t exit_chip_sender_word(size_t cable, uint32_t offset) const {
        IDevice* dev = device_of.at(mine[cable].asic);
        std::vector<uint32_t> got;
        tt::tt_metal::detail::ReadFromDeviceL1(
            dev, kTxCore, dev->allocator()->get_base_allocator_addr(HalMemType::L1) + offset, 4, got);
        return got[0];
    }

    // Sample exit-worker progress until it advances past previous and stays fixed for 250 ms.
    // Throws if progress fails to advance and stabilize within kFinishDeadline.
    uint32_t published_when_still(size_t cable, uint32_t previous = 0) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        uint32_t published = previous;
        int still = 0;
        while (Clock::now() < deadline) {
            const uint32_t count = exit_chip_sender_word(cable, kProgressOffset);
            if (count == published && count > previous) {
                if (++still == 5) {
                    return count;
                }
            } else {
                published = count;
                still = 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        throw std::runtime_error(
            fmt::format("domain {} cable {}: sender progress stuck at {} after {}", id, cable, published, previous));
    }

    // Requests::hold: whether the run on `cable`'s exit chip reached its hold `n` (from 1) within kFinishDeadline.
    bool held(size_t cable, uint32_t n) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        while (exit_chip_sender_word(cable, kHoldOffset) < n) {
            if (Clock::now() > deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return true;
    }

    // Releases holds through `n` on the exit chip, or on every other chip for a run with drain markers.
    void release(size_t cable, uint32_t n, bool markers = false) const {
        std::vector<uint32_t> word{n};
        for (const auto& [asic, dev] : device_of) {
            const bool on_exit_chip = asic == mine[cable].asic;
            if (on_exit_chip == markers) {
                continue;
            }
            tt::tt_metal::detail::WriteToDeviceL1(
                dev, kTxCore, dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kHoldOffset + 4, word);
        }
    }

    // Snapshot of the fused increments for all senders into `region` since clear_rx.
    uint32_t arrivals(uint32_t region) const {
        const RxInfo& rx = my_rx.at(receiver);
        std::vector<uint32_t> got;
        tt::tt_metal::detail::ReadFromDeviceL1(device_of.at(rx.asic), kRxCore, counter_addr(rx, region), 4, got);
        return got.at(0);
    }

    // Whole packets of `batch` from each of the peer's chips in its slot of `region` (Requests).
    uint32_t landed(uint32_t batch, uint32_t region = 0) const {
        const RxInfo& rx = my_rx.at(receiver);
        const uint32_t first_word = region * (kSenderBytes / 4);
        uint32_t n = 0;
        for (size_t slot = 0; slot < peer_rx.size(); ++slot) {
            std::vector<uint32_t> got;
            tt::tt_metal::detail::ReadFromDeviceL1(
                device_of.at(rx.asic),
                kRxCore,
                rx.addr + (region * peer_rx.size() + slot) * kSenderBytes,
                kSenderBytes,
                got);
            for (uint32_t p = 0; p < kPacketsPerSender; ++p) {
                bool whole = true;
                for (uint32_t w = p * kPacketSize / 4; w < (p + 1) * kPacketSize / 4; ++w) {
                    whole = whole && got[w] == pattern(peer, peer_rx[slot].asic, batch, first_word + w);
                }
                n += whole;
            }
        }
        return n;
    }

    // Zeroes `regions` regions (Requests) and their counters. Throws when they do not fit the core's L1.
    void clear_rx(uint32_t regions = 1) const {
        const RxInfo& rx = my_rx.at(receiver);
        IDevice* dev = device_of.at(rx.asic);
        const uint64_t needed = uint64_t{kSenderBytes} * peer_rx.size() * regions;
        const uint64_t available = dev->l1_size_per_core() - rx.addr;
        if (needed > available) {
            throw std::runtime_error(fmt::format(
                "domain {}: {} receive regions for {} peer chips need {} bytes of L1 past {:#x}, which has {}",
                id,
                regions,
                peer_rx.size(),
                needed,
                rx.addr,
                available));
        }
        const uint32_t start = regions == 0 ? rx.addr : counter_addr(rx, regions - 1);
        std::vector<uint32_t> zeros((rx.addr - start + needed) / 4, 0);
        tt::tt_metal::detail::WriteToDeviceL1(dev, kRxCore, start, zeros);
    }

    // Wait up to kFinishDeadline for the fused writes in a cleared region, then verify complete kPacketSize blocks.
    void expect_batch(uint32_t batch, uint32_t region, uint32_t expected, uint32_t writes_per_block = 1) const {
        const uint32_t writes = expected * writes_per_block;
        const auto deadline = Clock::now() + kFinishDeadline;
        while (arrivals(region) < writes && Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(arrivals(region), writes) << "region " << region;
        EXPECT_EQ(landed(batch, region), expected) << "region " << region;
    }
};

// Each test uses one rank per domain and a single mesh on each rank.
class InterDomainCleanup : public InterDomainTest {
protected:
    Domain d;

    void SetUp() override {
        const auto world = DistributedContext::get_world_context();
        if (world->subcontext_count() != 2 || *world->size() != 2) {
            GTEST_SKIP() << "needs two MPI sub-contexts with one rank each: see run_inter_domain_sanity.sh";
        }

        d.protocol = DomainProtocol::from_world(world);
        d.protocol.timeout = kStepTimeout;
        d.protocol.epoch = 1;
        d.id = d.protocol.domain + 1;
        d.peer = 3 - d.id;
        const char* env = std::getenv("TT_INTER_DOMAIN_FAILED_ID");
        const std::string_view failed = env ? env : "2";
        if (failed == "1") {
            d.failed = 1;
        } else if (failed == "2") {
            d.failed = 2;
        }

        d.protocol.begin_attempt();
        const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
        const uint32_t peer_failed = d.step(test->name(), d.failed);
        ASSERT_NE(d.failed, 0u) << "TT_INTER_DOMAIN_FAILED_ID must be 1 or 2, got " << failed;
        ASSERT_EQ(peer_failed, d.failed) << "TT_INTER_DOMAIN_FAILED_ID must agree on both hosts";

        FabricRouterConfig router_config{};
        if (std::string_view(test->name()) == "BlockedWorkerWithFragmentedWrites") {
            router_config.max_packet_payload_size_bytes = d.is_failed() ? kPacketSize / 2 : kPacketSize;
        }
        const bool ready = d.open(router_config);
        const bool peer_ready = d.step("domain-ready", ready) != 0;
        if (!ready || !peer_ready) {
            GTEST_SKIP() << "needs one mesh with a trained inter-domain router and receive cores on each rank";
        }
        d.theirs = d.protocol.all_gather_by_domain<PortInfo>(RecordKind::Ports, d.mine).second;
        d.peer_rx = d.protocol.all_gather_by_domain<RxInfo>(RecordKind::Receivers, d.my_rx).second;
    }

    void TearDown() override {
        if (d.mesh) {
            d.close();
        }
    }
};

bool same_block(const InterDomainRouterControl& a, const InterDomainRouterControl& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// Expects every port's control block as `was` holds it (Domain::controls).
void expect_unchanged(const Domain& d, const std::vector<InterDomainRouterControl>& was) {
    for (size_t i = 0; i < d.ports.size(); ++i) {
        EXPECT_TRUE(same_block(was[i], get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
    }
}

template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

std::set<std::pair<FabricNodeId, chan_id_t>> keys(const std::vector<InterDomainPort>& ports) {
    std::set<std::pair<FabricNodeId, chan_id_t>> out;
    for (const auto& p : ports) {
        out.emplace(p.node, p.eth_chan);
    }
    return out;
}
std::set<std::pair<FabricNodeId, chan_id_t>> keys(const Domain& d, const std::vector<size_t>& cables) {
    std::set<std::pair<FabricNodeId, chan_id_t>> out;
    for (size_t i : cables) {
        out.emplace(d.ports[i].node, d.ports[i].eth_chan);
    }
    return out;
}

// After a multi-chip wave completes, the last marker payload must contain a count read before its own increment.
void expect_marker_readback(const InterDomainPort& port) {
    const auto control = get_inter_domain_control(port);
    EXPECT_EQ(control.marker_count, control.marker_target) << port.node;
    EXPECT_GE(control.marker_payload[0], 1u) << port.node;
    EXPECT_LT(control.marker_payload[0], control.marker_target) << port.node;
}

// A cleanup toward the peer that forces exactly `cables` and confirms their drain; each of `cables` is left in DRAIN
// toward the peer. On a domain of more than one chip the first call waits 3 s for the wave's markers and throws
// "not confirmed within"; on one chip it confirms. A second call confirms the wave or any additional drops after
// the senders finish and post their markers. With a held worker on one cable, its first hold proves the credits
// returned and the other chips post their markers in the same workload.
// Throws as Domain::post_markers, or what the second call throws.
void expect_cleaned(Domain& d, const std::vector<size_t>& cables, bool held_worker = false) {
    const bool one_chip = d.device_of.size() == 1;
    std::vector<InterDomainPort> first;
    const auto error =
        error_of([&] { first = d.cleanup(d.peer, one_chip ? std::chrono::seconds(30) : std::chrono::seconds(3)); });
    if (one_chip) {
        EXPECT_EQ(error, "");
    } else {
        EXPECT_THAT(error, HasSubstr("not confirmed within")) << "the call before any marker";
    }
    if (held_worker) {
        ASSERT_EQ(cables.size(), 1u);
        ASSERT_TRUE(d.held(cables.front(), 1)) << "the first request did not recover all credits";
        if (!one_chip) {
            const auto control = get_inter_domain_control(d.ports[cables.front()]);
            ASSERT_EQ(control.state, InterDomainState::DRAIN);
            ASSERT_LT(control.marker_count, control.marker_target);
            d.release(cables.front(), 1, /*markers=*/true);
        }
    } else {
        d.post_markers(cables);
    }
    const auto second = d.cleanup(d.peer);
    EXPECT_EQ(keys(one_chip ? first : second), keys(d, cables));
    for (size_t i : cables) {
        const auto c = get_inter_domain_control(d.ports[i]);
        EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
        EXPECT_EQ(c.peer_domain_id, d.peer) << d.ports[i].node;
    }
}

TEST_F(InterDomainCleanup, CleanupAfterReceiverStall) {
    if (d.healthy_chips() < 2) {
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.connect(2);
    const size_t cable = cables.front();

    d.hang(cables);

    uint32_t sent = 0;
    uint32_t dropped = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0, false, {.fused = true});
        const uint32_t peer_slots = d.peer_end(cable)->md.vc2_receiver_channel_slots;
        log_info(tt::LogTest, "domain {}: {} packets started, peer VC2 channel {} slots", d.id, sent, peer_slots);
        ASSERT_GT(sent, 2 * peer_slots) << "too few packets to fill both ends of the cable";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);

        expect_cleaned(d, cables);

        // Packets already sent to the peer can occupy its VC2 slots without contributing to local drops.
        dropped = get_inter_domain_control(d.ports[cable]).sender_drained_packets - before.sender_drained_packets;
        ASSERT_LE(dropped, sent);
        EXPECT_GE(dropped + peer_slots, sent) << "more packets lost than the peer's VC2 channel can hold";
    }
    const uint32_t peer_arrivals = d.step("cleaned", sent - dropped);
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        d.expect_batch(0, 0, peer_arrivals);
        expect_cleaned(d, cables);
    }
    d.step("both-clean");
    const uint32_t probe_id = d.protocol.begin_attempt();

    if (!d.is_failed()) {
        const auto was = d.controls();
        EXPECT_TRUE(d.cleanup(d.peer).empty());
        expect_unchanged(d, was);

        const uint32_t late = d.start_senders(cable, 1, false);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "senders into a router in DRAIN never finished";
        const uint32_t expected = was[cable].sender_drained_packets + late;
        const auto counted = d.control_when(d.ports[cable], [expected](const InterDomainRouterControl& c) {
            return c.sender_drained_packets == expected;
        });
        const auto moved = get_inter_domain_control(d.ports[cable]);
        EXPECT_TRUE(counted.has_value()) << "dropped "
                                         << moved.sender_drained_packets - was[cable].sender_drained_packets << " of "
                                         << late;
        EXPECT_THAT(
            error_of([&] { d.connect_all({cable}, probe_id, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_TRUE(same_block(moved, get_inter_domain_control(d.ports[cable]))) << "a refused connect changed it";

        const auto& port = d.ports[cable];
        ASSERT_THAT(error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); }), HasSubstr("not confirmed within"));
        const auto pending = get_inter_domain_control(port);
        ASSERT_EQ(pending.state, InterDomainState::DRAIN);
        ASSERT_EQ(pending.marker_count, 1u);
        ASSERT_EQ(pending.marker_target, d.healthy_chips());

        const uint32_t forwarded = d.start_senders(cable, 2, false, {.marker = true, .fused = true});
        ASSERT_EQ(forwarded, (d.healthy_chips() - 1) * kPacketsPerSender);
        ASSERT_TRUE(d.control_when(port, [](const auto& c) { return c.marker_count == c.marker_target; }));
        expect_marker_readback(port);

        // The marker orders the writes and doorbells. The exit router can consume the slots later.
        const uint32_t total = expected + forwarded;
        ASSERT_TRUE(d.control_when(port, [total](const auto& c) { return c.sender_drained_packets == total; }));
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, {cable}));
        d.wait_for_senders();
        EXPECT_EQ(get_inter_domain_control(port).confirmed_sender_drained_packets, total);
    }
    d.step("reconfirmed");

    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 3, false, {.first_region = 1, .fused = true});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    const uint32_t fresh = d.step("resent", sent);
    if (d.is_failed()) {
        d.expect_batch(3, 1, fresh);
        EXPECT_EQ(d.arrivals(0), peer_arrivals);
        EXPECT_EQ(d.landed(0), peer_arrivals);
        EXPECT_EQ(d.landed(1), 0u) << "a packet published in DRAIN reached the peer";
        EXPECT_EQ(d.landed(2), 0u) << "a packet sent before the marker reached the peer";
    }
    d.done(cables);
}

TEST_F(InterDomainCleanup, CleanupIdle) {
    const auto cables = d.connect();
    if (!d.is_failed()) {
        const auto was = d.controls();
        expect_cleaned(d, cables);
        for (size_t i : cables) {
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.sender_drained_packets, was[i].sender_drained_packets) << d.ports[i].node;
            EXPECT_EQ(c.drained_packets, was[i].drained_packets) << d.ports[i].node;
        }
    }
    d.step("cleaned");
    if (d.is_failed()) {
        expect_cleaned(d, cables);
    }
    d.step("both-clean");
    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");

    InterDomainPeerDrain drain(*d.mesh, d.peer);
    const auto& waves = drain.begin();
    ASSERT_EQ(waves.size(), cables.size());
    const auto initialized = d.controls();
    for (size_t i : cables) {
        EXPECT_EQ(initialized[i].marker_count, 1u);
        EXPECT_EQ(initialized[i].marker_target, d.node_of.size());
    }
    for (const auto& wave : waves) {
        ASSERT_NE(wave.generation, 0u);
        EXPECT_THROW(drain.claim_marker(wave, wave.marker.exit_node), std::runtime_error);
        const MeshId foreign{*wave.marker.exit_node.mesh_id == 0 ? 1u : 0u};
        EXPECT_THROW(drain.claim_marker(wave, FabricNodeId{foreign, 0}), std::runtime_error);
        auto stale = wave;
        --stale.generation;
        for (const auto& [_, node] : d.node_of) {
            if (node != wave.marker.exit_node) {
                EXPECT_THROW(drain.claim_marker(stale, node), std::runtime_error);
                ASSERT_TRUE(drain.claim_marker(wave, node));
            }
        }
    }
    if (d.node_of.size() > 1) {
        EXPECT_THROW(drain.confirm(std::chrono::milliseconds(50)), std::runtime_error);
        EXPECT_THROW(InterDomainPeerDrain(*d.mesh, d.peer).begin(), std::runtime_error);
        for (const auto& wave : drain.begin()) {
            for (const auto& [_, node] : d.node_of) {
                if (node != wave.marker.exit_node) {
                    EXPECT_FALSE(drain.claim_marker(wave, node));
                }
            }
        }
    }
    expect_unchanged(d, initialized);
    d.post_markers(cables);
    EXPECT_EQ(keys(drain.confirm()), keys(d, cables));
    d.step("confirmed");
    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reused");
    d.done(cables);
}

TEST_F(InterDomainCleanup, CleanupRefusesASubmesh) {
    const auto cables = d.connect();
    const auto was = d.controls();
    const auto submesh =
        d.mesh->create_submesh(distributed::MeshShape(ttsl::SmallVector<uint32_t>(d.mesh->shape().dims(), 1)));
    EXPECT_THAT(
        error_of([&] { force_disconnect_inter_domain_peer(*submesh, d.peer); }),
        HasSubstr("needs a root mesh device, not a submesh"));
    expect_unchanged(d, was);
    d.step("checked");
    d.done(cables);
}

TEST_F(InterDomainCleanup, CallsInDrainChangeNothing) {
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const auto check_unknown_peer = [&] {
        const auto was = d.controls();
        EXPECT_TRUE(d.cleanup(d.unknown_domain()).empty());
        expect_unchanged(d, was);
    };
    const auto check_idle = [&] {
        const auto was = d.controls();
        EXPECT_TRUE(d.cleanup(d.peer).empty());
        d.disconnect_all(cables);
        expect_unchanged(d, was);
    };
    check_unknown_peer();
    check_idle();
    d.step("never-connected");
    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("connected");
    check_unknown_peer();
    d.step("checked");
    d.disconnect_all(cables);
    d.step("disconnected");
    for (size_t i : cables) {
        const auto c = get_inter_domain_control(d.ports[i]);
        EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
        EXPECT_EQ(c.peer_domain_id, d.peer) << d.ports[i].node;
    }
    check_idle();
    d.step("idle");
    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");
    d.done(cables);
}

TEST_F(InterDomainCleanup, InvalidSourceStopsLink) {
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty());
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const auto& md = d.mine[cable].md;
    auto& context = MetalContext::instance();
    const auto& cluster = context.get_cluster();
    const auto& plane = context.get_control_plane();
    const auto& builder = plane.get_fabric_context().get_builder_context();
    const auto& config = builder.get_fabric_router_config();
    const auto chip = plane.get_physical_chip_id_from_fabric_node_id(port.node);
    const auto eth = cluster.get_virtual_eth_core_from_channel(chip, port.eth_chan);
    const tt_cxy_pair router(chip, eth);
    const size_t channels = config.num_used_sender_channels;
    ASSERT_GT(channels, 1u);
    ASSERT_LT(channels, 255u);
    ASSERT_GT(md.vc2_receiver_channel_slots, 0u);
    const auto counters = [&](size_t addr) { return cluster.read_core(chip, eth, addr, channels * sizeof(uint32_t)); };
    const auto completions = [&] { return counters(config.receiver_channel_remote_completion_counters_base_addr); };
    const auto acks = [&] { return counters(config.receiver_channel_remote_ack_counters_base_addr); };
    const auto& rx = d.my_rx.front();
    IDevice* dev = d.device_of.at(rx.asic);
    enum class Action { Disconnect, Force, HighestValid, Terminate };
    for (Action action : {Action::Disconnect, Action::Force, Action::HighestValid, Action::Terminate}) {
        SCOPED_TRACE(::testing::Message() << "action " << static_cast<int>(action));
        const bool two_channels = action == Action::Disconnect && d.healthy_chips() == 2;
        const bool idle_zero = action == Action::Force && d.healthy_chips() == 2;
        const bool valid = action == Action::HighestValid;
        const uint32_t bad_id = action == Action::Disconnect ? config.num_used_sender_channels : 255u;
        const uint32_t source = valid ? channels - 1 : bad_id;
        const uint32_t warmup = two_channels ? 6 : 0;
        d.connect(2, /*first_only=*/true);
        ASSERT_EQ(get_inter_domain_control(port).invalid_source_fault, 0u);
        if (two_channels && !d.is_failed()) {
            ASSERT_EQ(d.start_senders(cable, 1, true, {.every_chip = true, .fused = true, .packets = 3}), warmup);
            d.wait_for_senders();
        }
        d.step("warmup");
        if (two_channels && d.is_failed()) {
            ASSERT_TRUE(d.control_when(port, [&](const auto&) {
                const auto c = completions();
                return d.arrivals(0) == warmup && c.front() == 3 && std::count(c.begin(), c.end(), 3u) == 2;
            }));
            d.clear_rx();
        }
        d.hang({cable});
        const uint32_t probe_id = action == Action::Force ? d.protocol.begin_attempt() : 0;
        if (!d.is_failed()) {
            d.start_senders(cable, 2, !idle_zero, {.every_chip = two_channels, .fused = true, .packets = 1});
        } else {
            const auto& hal = context.hal();
            const auto& streams = builder.get_stream_assignment(port.node.mesh_id);
            const auto& layout = builder.get_router_channel_layout(port.node, port.eth_chan);
            const auto stream = streams.id(StreamRole::RECEIVER_PKTS_SENT, layout.senders[1].empty() ? 1 : 2, 0);
            const auto count_addr = hal.get_noc_overlay_start_addr() + stream * hal.get_noc_stream_reg_space_size() +
                                    sizeof(uint32_t) * hal.get_noc_stream_remote_dest_buf_space_available_reg_index();
            const auto announced = [&] {
                uint32_t count = 0;
                cluster.read_reg(&count, router, count_addr);
                return count & ((1u << hal.get_noc_stream_remote_dest_words_free_width()) - 1);
            };
            const uint32_t sent = two_channels ? 2 : 1;
            ASSERT_TRUE(d.control_when(port, [&](const auto&) { return announced() == sent; }));
            const auto before = get_inter_domain_control(port);
            auto expected = completions();
            const auto acknowledgments = acks();
            // The sender has stamped and announced every slot. Corrupt the oldest while the receiver is parked.
            using Header = PacketHeaderBase<HybridMeshPacketHeader>;
            const auto addr = md.vc2_receiver_channel_addr +
                              (warmup % md.vc2_receiver_channel_slots) * md.max_packet_size_bytes +
                              offsetof(Header, payload_size_bytes);
            uint32_t word = 0;
            cluster.read_core(&word, sizeof(word), router, addr);
            const auto header = Header::PackedPayloadAndSendType::unpack(word);
            ASSERT_EQ(header.noc_send_type, NOC_FUSED_UNICAST_ATOMIC_INC);
            ASSERT_LT(header.src_ch_id, channels);
            if (idle_zero) {
                ASSERT_NE(header.src_ch_id, 0u);
                ASSERT_EQ(expected.front(), 0u);
            }
            word = (word & 0x00ffffffu) | (source << 24);
            cluster.write_core(&word, sizeof(word), router, addr);
            cluster.l1_barrier(chip, {eth});
            FabricCommandInterface(plane).issue_command_to_router(port.node, port.eth_chan, RouterCommand::RUN);

            if (valid) {
                expected.back()++;
                ASSERT_TRUE(
                    d.control_when(port, [&](const auto&) { return completions() == expected && d.arrivals(0) == 1; }));
                EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);
            } else {
                const auto fault = d.control_when(port, [](const auto& c) { return c.invalid_source_fault != 0; });
                ASSERT_TRUE(fault);
                EXPECT_EQ(fault->invalid_source_fault, source);
                EXPECT_EQ(fault->command, before.command);
                if (action == Action::Disconnect) {
                    const auto start = Clock::now();
                    const auto error = error_of([&] { disconnect_inter_domain(port, std::chrono::seconds(5)); });
                    EXPECT_LT(Clock::now() - start, std::chrono::seconds(5));
                    EXPECT_THAT(
                        error,
                        AllOf(
                            HasSubstr(fmt::format("{} eth channel {}", port.node, port.eth_chan)),
                            HasSubstr(fmt::format("invalid source channel {} from domain {}", source, d.peer)),
                            Not(HasSubstr("no disconnect marker"))));
                }
                if (action == Action::Force) {
                    ASSERT_TRUE(
                        d.control_when(port, [](const auto& c) { return c.state == InterDomainState::NOTIFY_HOST; }));
                    EXPECT_THAT(
                        error_of([&] { d.connect_all({cable}, probe_id); }), HasSubstr("NOTIFY_HOST, not DRAIN"));
                }
                EXPECT_EQ(announced(), sent);
                EXPECT_EQ(d.arrivals(0), 0u);
                std::vector<uint32_t> data;
                ASSERT_TRUE(tt::tt_metal::detail::ReadFromDeviceL1(
                    dev, kRxCore, rx.addr, d.peer_rx.size() * kSenderBytes, data));
                EXPECT_TRUE(std::all_of(data.begin(), data.end(), [](auto word) { return word == 0; }));
            }
            EXPECT_EQ(acks(), acknowledgments);
            EXPECT_EQ(completions(), expected);
        }
        d.step("checked");
        if (!d.is_failed() || action != Action::Terminate) {
            expect_cleaned(d, {cable});
        }
        if (action == Action::Terminate) {
            const auto start = Clock::now();
            d.close();
            EXPECT_LT(Clock::now() - start, kFinishDeadline);
            return;
        }
        if (d.is_failed()) {
            EXPECT_EQ(get_inter_domain_control(port).invalid_source_fault, valid ? 0u : source);
        }
        d.step("cleaned");
        d.connect_all({cable}, d.protocol.begin_attempt());
        EXPECT_EQ(get_inter_domain_control(port).invalid_source_fault, 0u);
        d.step("reconnected");
        if (!d.is_failed()) {
            d.start_senders(cable, 3, true, {.first_region = 1, .fused = true});
            d.wait_for_senders();
        }
        d.step("sent");
        if (d.is_failed()) {
            d.expect_batch(3, 1, kPacketsPerSender);
            EXPECT_EQ(d.landed(2), valid ? 1u : 0u);
            EXPECT_EQ(d.arrivals(0), valid ? 1u : 0u);
            std::vector<uint32_t> fresh(channels);
            fresh.front() = kPacketsPerSender;
            EXPECT_EQ(completions(), fresh);
        }
        d.step("verified");
        d.disconnect_all({cable});
    }
}

// The router waits at least the marker timeout and stays in NOTIFY_HOST even if the marker arrives later.
TEST_F(InterDomainCleanup, DisconnectTimeoutNotifiesTheHost) {
    constexpr auto kTimeout = std::chrono::seconds(2);
    const auto cables = d.connect();
    const uint32_t probe_id = d.protocol.begin_attempt();
    if (!d.is_failed()) {
        for (size_t i : cables) {
            const auto start = Clock::now();
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], kTimeout); }),
                AllOf(HasSubstr("no disconnect marker from the peer"), HasSubstr("NOTIFY_HOST")));
            EXPECT_GE(Clock::now() - start, kTimeout) << d.ports[i].node << ": the router gave up early";
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::NOTIFY_HOST)
                << d.ports[i].node << ": the disconnect forced itself";
            EXPECT_THAT(
                error_of([&] { d.connect_all({i}, probe_id, std::chrono::seconds(5)); }),
                HasSubstr("NOTIFY_HOST, not DRAIN"));
        }
    }
    d.step("timed-out");
    // The healthy router's marker landed while this one served, so this disconnect completes and sends a marker the
    // healthy router no longer waits for.
    if (d.is_failed()) {
        d.disconnect_all(cables);
    }
    d.step("late-marker");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            const auto& port = d.ports[i];
            EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST)
                << port.node << ": a late marker moved the router";
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(port, kTimeout); }),
                HasSubstr("no disconnect marker from the peer"));
            EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST) << port.node;
        }
        expect_cleaned(d, cables);
    }
    d.step("cleaned");
    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");
    d.done(cables);
}

// The chips other than a port's exit chip confirm its drain wave: each posts the port's drain marker, and the cleanup
// waits for the counts those markers raise. Without them the cleanup throws and a connect is refused; with them for
// one cable only, the error names the others; with all, a retry confirms; one more is over the target.
TEST_F(InterDomainCleanup, CleanupConfirmsWithMarkers) {
    if (d.healthy_chips() < 2) {
        GTEST_SKIP() << "a domain of one chip confirms its wave with no marker";
    }
    const auto cables = d.connect();
    const size_t first = cables.front();
    const uint32_t probe_id = d.protocol.begin_attempt();
    if (!d.is_failed()) {
        EXPECT_THAT(error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); }), HasSubstr("not confirmed within"));
        for (size_t i : cables) {
            const auto pending = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(pending.state, InterDomainState::DRAIN) << d.ports[i].node;
            EXPECT_THAT(
                error_of([&] { d.connect_all({i}, probe_id, std::chrono::seconds(5)); }),
                AllOf(HasSubstr("is not confirmed"), HasSubstr("markers)")));
            EXPECT_TRUE(same_block(pending, get_inter_domain_control(d.ports[i])))
                << d.ports[i].node << ": a refused connect changed the router";
        }
        std::vector<size_t> pending = cables;
        if (cables.size() > 1) {
            d.post_markers({first});
            const auto error = error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); });
            EXPECT_THAT(error, HasSubstr("not confirmed within"));
            for (size_t i : cables) {
                const auto named = fmt::format(" {} eth channel {} (", d.ports[i].node, d.ports[i].eth_chan);
                if (i == first) {
                    EXPECT_THAT(error, Not(HasSubstr(named))) << "its markers were posted";
                } else {
                    EXPECT_THAT(error, HasSubstr(named)) << "its markers were not posted";
                }
            }
            pending.erase(pending.begin());
        }
        d.post_markers(pending);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, pending));
        for (size_t i : cables) {
            expect_marker_readback(d.ports[i]);
        }
        d.post_markers({first});
        EXPECT_THAT(error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); }), HasSubstr("more than its target"));
    }
    d.step("cleaned");
    if (d.is_failed()) {
        expect_cleaned(d, cables);
    }
    d.done();
}

// Traffic from the failed domain changes the confirmed receiver drop count in DRAIN and prevents a reconnect.
TEST_F(InterDomainCleanup, CleanupCountsPacketsFromTheFailedDomain) {
    if (d.failed_chips() < 2) {
        GTEST_SKIP() << "the failed domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.connect(1, /*first_only=*/true);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    InterDomainRouterControl confirmed{};
    if (!d.is_failed()) {
        expect_cleaned(d, cables);
        confirmed = get_inter_domain_control(port);
    }
    d.step("cleaned");

    const uint32_t probe_id = d.protocol.begin_attempt();
    if (d.is_failed()) {
        d.start_senders(cable, 0);
    } else {
        const auto moved = d.control_when(port, [&confirmed](const auto& c) {
            return c.state == InterDomainState::DRAIN && c.drained_packets != confirmed.drained_packets;
        });
        EXPECT_TRUE(moved.has_value()) << port.node << ": no packet of the failed domain reached the receiver in DRAIN";
        if (moved) {
            EXPECT_EQ(moved->sender_drained_packets, confirmed.sender_drained_packets);
        }
        EXPECT_THAT(
            error_of([&] { d.connect_all({cable}, probe_id, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
    }
    d.step("connect-refused");

    if (d.is_failed()) {
        expect_cleaned(d, cables);
    }
    d.done();
}

// The receiver drops and counts old-session traffic while CONNECT waits for the peer's first handshake.
TEST_F(InterDomainCleanup, ReconnectWhileThePeerStillSends) {
    const auto cables = d.connect(1, /*first_only=*/true);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];

    const uint32_t connection_id = d.protocol.begin_attempt();
    std::future<std::string> connecting;
    uint32_t drained_before = 0;
    if (!d.is_failed()) {
        expect_cleaned(d, cables);
        drained_before = get_inter_domain_control(port).drained_packets;
        connecting = std::async(std::launch::async, [&, connection_id] {
            return error_of([&] { d.connect_all(cables, connection_id, std::chrono::seconds(60)); });
        });
        EXPECT_TRUE(
            d.control_when(port, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                .has_value())
            << port.node << ": the connect never started";
    }
    d.step("connecting");

    if (d.is_failed()) {
        d.start_senders(cable, 0, /*from_exit_chip=*/true);
    } else {
        EXPECT_TRUE(d.control_when(
                         port,
                         [drained_before](const InterDomainRouterControl& c) {
                             return c.state == InterDomainState::CONNECT && c.drained_packets != drained_before;
                         })
                        .has_value())
            << port.node << ": no packet of the old session was counted in CONNECT";
    }
    d.step("receiver-counted");

    if (d.is_failed()) {
        expect_cleaned(d, cables);
        d.connect_all(cables, connection_id);
    } else {
        EXPECT_EQ(connecting.get(), "");
    }
    d.step("reconnected");
    d.done(cables);
}

TEST_F(InterDomainCleanup, DisconnectWaitsForTheNewSessionsPeer) {
    const auto cables = d.connect(0, /*first_only=*/true);
    const auto& port = d.ports[cables.front()];
    const uint32_t old_connection_id = get_inter_domain_control(port).connection_id;
    EXPECT_NE(old_connection_id, 0u);
    d.disconnect_all(cables);

    const uint32_t connection_id = d.protocol.begin_attempt();
    EXPECT_NE(connection_id, old_connection_id);
    d.connect_all(cables, connection_id);
    d.step("reconnected");

    if (!d.is_failed()) {
        using inter_domain_detail::control_offset;
        using inter_domain_detail::ControlBlock;
        using inter_domain_detail::write_word;
        // CONNECT overwrites the marker line. The peer waits until the stale marker has been tested.
        write_word(port, control_offset(port, ControlBlock::Field::peer_marker), old_connection_id);
        EXPECT_EQ(get_inter_domain_control(port).peer_marker, old_connection_id);
        EXPECT_THAT(
            error_of([&] { disconnect_inter_domain(port, std::chrono::seconds(2)); }),
            AllOf(HasSubstr("no disconnect marker from the peer"), HasSubstr("NOTIFY_HOST")));
        const auto control = get_inter_domain_control(port);
        EXPECT_EQ(control.state, InterDomainState::NOTIFY_HOST);
        EXPECT_EQ(control.peer_marker, old_connection_id);
    }
    d.step("stale-marker-ignored");

    if (d.is_failed()) {
        d.disconnect_all(cables);
        EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::DRAIN);
    }
    d.step("peer-disconnected");
    if (!d.is_failed()) {
        expect_cleaned(d, cables);
    }
    d.done();
}

// A worker stays open across a graceful disconnect with every credit returned, then sends again after reconnect.
// It closes after force drops a later request stalled in NOTIFY_HOST. Workers blocked in service also finish after
// force.
TEST_F(InterDomainCleanup, WorkerKeepsItsConnection) {
    constexpr uint32_t kRequests = 3;
    const auto cables = d.connect(kRequests + 1, /*first_only=*/true);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    if (!d.is_failed()) {
        d.start_senders(cable, 0, true, {.count = kRequests, .progress = true, .hold = true, .fused = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request did not recover all credits";
    } else {
        d.expect_batch(0, 0, kPacketsPerSender);
    }
    d.step("first-verified");

    d.disconnect_all(cables);
    d.step("disconnected");
    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");
    if (!d.is_failed()) {
        d.release(cable, 1);
        ASSERT_TRUE(d.held(cable, 2)) << "the second request did not recover all credits";
    } else {
        d.expect_batch(0, 1, kPacketsPerSender);
    }
    d.step("second-verified");

    if (!d.is_failed()) {
        EXPECT_THAT(
            error_of([&] { disconnect_inter_domain(port, std::chrono::seconds(2)); }),
            AllOf(HasSubstr("no disconnect marker from the peer"), HasSubstr("NOTIFY_HOST")));
        const auto before = get_inter_domain_control(port);
        ASSERT_EQ(before.state, InterDomainState::NOTIFY_HOST);
        d.release(cable, kRequests);

        const uint32_t published = d.published_when_still(cable, 2 * kPacketsPerSender);
        EXPECT_LT(published, kRequests * kPacketsPerSender);
        EXPECT_EQ(d.exit_chip_sender_word(cable, kFreeSlotsOffset), 0u);
        EXPECT_FALSE(d.finished_within(std::chrono::seconds(0)));
        EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST);

        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, cables));
        const auto after = get_inter_domain_control(port);
        EXPECT_EQ(after.sender_drained_packets - before.sender_drained_packets, kPacketsPerSender);
    }
    d.step("notify-host-cleaned");
    if (d.is_failed()) {
        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, cables));
        EXPECT_EQ(d.arrivals(2), 0u);
        EXPECT_EQ(d.landed(0, 2), 0u) << "a packet sent in NOTIFY_HOST was delivered";
    }
    d.step("both-clean");

    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("connected-again");
    d.hang(cables);

    if (!d.is_failed()) {
        const auto before = get_inter_domain_control(port);
        const uint32_t sent =
            d.start_senders(cable, 1, true, {.first_region = kRequests, .every_chip = true, .progress = true});
        const uint32_t published = d.published_when_still(cable);
        ASSERT_GT(published, 0u);
        ASSERT_LT(published, kPacketsPerSender) << "the parked peer did not stall the exit worker";
        ASSERT_FALSE(d.finished_within(std::chrono::seconds(0)));
        ASSERT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);

        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, cables));
        const uint32_t dropped = get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets;
        ASSERT_GT(dropped, 0u);
        ASSERT_LE(dropped, sent);
    }
    d.step("blocked-senders-closed");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, cables));
        EXPECT_EQ(d.arrivals(2), 0u) << "a packet sent in NOTIFY_HOST was delivered";
    }
    d.done();
}

// The healthy domain drops what the failed domain sends, in these tests over a cable whose packets the healthy domain
// forwards at least once.
class InterDomainSourceDrop : public InterDomainCleanup {
protected:
    // 2.6 GB of packets: over 50 ms at any rate a cable reaches (400 Gb/s), for a call that takes a few, and under
    // kFinishDeadline down to 90 MB/s. The cases check that the stream did outlast the call.
    static constexpr uint32_t kStreamRepeats = 40000;

    // For a write a router had issued to its own chip before it answered: it can land after a call has returned.
    static constexpr auto kLanding = std::chrono::milliseconds(1);

    using Routers = std::vector<InterDomainPort>;

    // Pauses routers for as long as it lives. No fatal assertion may run meanwhile: one aborts the process, without
    // destructors, and leaves them paused.
    class Parked {
    public:
        explicit Parked(Routers routers) : routers_(std::move(routers)) {
            if (!Domain::command_routers(routers_, RouterCommand::PAUSE)) {
                Domain::command_routers(routers_, RouterCommand::RUN);
                throw std::runtime_error("routers did not pause");
            }
        }
        ~Parked() { resume(); }
        Parked(const Parked&) = delete;
        Parked& operator=(const Parked&) = delete;

        void resume() {
            if (!routers_.empty()) {
                EXPECT_TRUE(Domain::command_routers(routers_, RouterCommand::RUN));
                routers_.clear();
            }
        }

    private:
        Routers routers_;
    };

    std::vector<size_t> connected;
    size_t cable = 0;

    // Connects the links the healthy domain picked, the first of which becomes `cable`. Skips, naming the layout the
    // case needs, where it picked none.
    void connect_picked(const std::vector<size_t>& picked, const char* needs) {
        connected = d.agree_on_links(picked);
        if (connected.empty()) {
            GTEST_SKIP() << needs;
        }
        cable = connected.front();
        d.connect_all(connected, d.protocol.begin_attempt());
        d.clear_rx(4);
        d.step("connected");
    }

    // Connects every cable and picks `cable`. Skips where the healthy domain would forward nothing.
    void connect_forwarded(uint32_t clear_regions) {
        const auto usable = d.forwarded_cables(d.cables());
        if (usable.empty()) {
            GTEST_SKIP() << "needs a cable into a chip of the healthy domain other than its first";
        }
        cable = usable.front();
        connected = d.connect(clear_regions);
    }

    // The failed domain sends one batch into `region` and its senders finish, so every credit came back. Returns the
    // packets sent, on both hosts.
    uint32_t send_batch(uint32_t batch, uint32_t region) {
        uint32_t sent = 0;
        if (d.is_failed()) {
            sent = d.start_senders(cable, batch, true, {.first_region = region, .fused = true});
            d.wait_for_senders();
        }
        const uint32_t peer_sent = d.step(fmt::format("batch-{}", batch), sent);
        return d.is_failed() ? sent : peer_sent;
    }

    // Polls until the packets that arrived in regions [0, regions) and those refused since `refused_before` add up to
    // `sent`: none lost, none counted twice.
    void expect_all_accounted(uint32_t sent, uint32_t regions, uint32_t refused_before) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        uint32_t arrived = 0;
        uint32_t refused = 0;
        do {
            arrived = 0;
            for (uint32_t region = 0; region < regions; ++region) {
                arrived += d.arrivals(region);
            }
            refused = d.refused() - refused_before;
        } while (arrived + refused != sent && Clock::now() < deadline);
        EXPECT_EQ(arrived + refused, sent) << arrived << " arrived, " << refused << " refused";
    }

    static std::string named(const InterDomainPort& p) {
        return fmt::format(" {} eth channel {};", p.node, p.eth_chan);
    }

    // Those of `upstream` a failed call named that run, saw its request (they refused packets since `refused`, their
    // counts then) and have not answered it: the ones that wait for slots they filled.
    Routers holding_back(
        const std::string& error, const Routers& upstream, const std::vector<uint32_t>& refused) const {
        FabricCommandInterface commands(MetalContext::instance().get_control_plane());
        Routers out;
        for (size_t i = 0; i < upstream.size(); ++i) {
            const auto& router = upstream[i];
            const auto c = get_inter_domain_control(router);
            if (error.find(named(router)) != std::string::npos && c.refused_packets != refused[i] &&
                c.source_drop_ack != c.source_drop_request &&
                commands.read_router_state(router.node, router.eth_chan) == RouterState::RUNNING) {
                out.push_back(router);
            }
        }
        return out;
    }

    // Packets of the failed domain sit in the rings before the healthy domain's paused routers `parked`. One of
    // `upstream`, the running routers that can have filled those slots, must hold back its answer to a drop: the call
    // throws and names it. Nothing depends on how fast a packet moves. Then a retry, and in a second pass an end, takes
    // no answer to that call. On return from the retry every packet is accounted for. Needs regions 0 to 3;
    // disconnects.
    void check_held(const Routers& parked, const Routers& upstream) {
        for (const bool retry : {true, false}) {
            SCOPED_TRACE(retry ? "retry" : "end");
            const uint32_t held_region = retry ? 0 : 2;
            uint32_t refused = 0;
            std::vector<uint32_t> upstream_refused;
            ASSERT_EQ(parked.empty(), d.is_failed());
            Parked pause(parked);
            if (!d.is_failed()) {
                refused = d.refused();
                for (const auto& router : upstream) {
                    upstream_refused.push_back(get_inter_domain_control(router).refused_packets);
                }
            }
            // more packets than the healthy domain and the sending router have slots, so every ring on the way fills
            const uint32_t healthy_slots = d.step("parked", d.is_failed() ? 0 : d.slots_of(d.routers()));
            uint32_t sent = 0;
            if (d.is_failed()) {
                const uint32_t repeats = (healthy_slots + d.slots_of({d.ports[cable]})) / kPacketsPerSender + 1;
                sent =
                    d.start_senders(cable, 0, true, {.first_region = held_region, .fused = true, .repeats = repeats});
                EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the healthy domain held no packet";
            }
            const uint32_t expected = d.step("held", sent);
            if (!d.is_failed()) {
                const auto error =
                    error_of([&] { drop_inter_domain_source(*d.mesh, d.peer, std::chrono::seconds(2)); });
                EXPECT_THAT(error, HasSubstr("not finished within"));
                for (const auto& router : parked) {
                    EXPECT_THAT(error, HasSubstr(named(router)));
                }
                EXPECT_FALSE(holding_back(error, upstream, upstream_refused).empty())
                    << "no running router waits for the slots before the paused ones: " << error;
                EXPECT_EQ(d.arrivals(held_region), 0u);
            } else {
                d.wait_for_senders();
            }
            d.step("timed-out");
            if (!d.is_failed()) {
                if (!retry) {
                    // the parked routers cannot answer; the others can, as they wait for no packet to stop dropping
                    const auto error =
                        error_of([&] { end_inter_domain_source_drop(*d.mesh, d.peer, std::chrono::seconds(2)); });
                    EXPECT_THAT(error, HasSubstr("not finished within"));
                    for (const auto& router : upstream) {
                        EXPECT_THAT(error, Not(HasSubstr(named(router))));
                    }
                }
                pause.resume();
                if (retry) {
                    // the senders are done and every router drops, so the sum falls short by any packet still held
                    drop_inter_domain_source(*d.mesh, d.peer);
                    const uint32_t refused_by_return = d.refused() - refused;
                    std::this_thread::sleep_for(kLanding);
                    EXPECT_EQ(refused_by_return + d.arrivals(held_region), expected);
                }
                end_inter_domain_source_drop(*d.mesh, d.peer);
                const auto deadline = Clock::now() + kFinishDeadline;
                while (d.arrivals(held_region) + d.refused() - refused != expected && Clock::now() < deadline) {
                }
                EXPECT_EQ(d.arrivals(held_region) + d.refused() - refused, expected);
            }
            d.step("released");
            const uint32_t after = send_batch(1, held_region + 1);
            if (!d.is_failed()) {
                d.expect_batch(1, held_region + 1, after);
            }
            d.step("verified");
        }
        d.done(connected);
    }
};

TEST_F(InterDomainSourceDrop, DropsUntilEnded) {
    ASSERT_NO_FATAL_FAILURE(connect_forwarded(3));
    if (IsSkipped()) {
        return;
    }
    const uint32_t before = send_batch(0, 0);
    if (!d.is_failed()) {
        d.expect_batch(0, 0, before);
        drop_inter_domain_source(*d.mesh, d.peer);
    }
    d.step("dropping");
    const uint32_t refused = d.is_failed() ? 0 : d.refused();
    const uint32_t dropped = send_batch(1, 1);
    if (!d.is_failed()) {
        expect_all_accounted(dropped, 0, refused);
        EXPECT_EQ(d.arrivals(1), 0u);
        EXPECT_EQ(d.landed(1, 1), 0u);
        end_inter_domain_source_drop(*d.mesh, d.peer);
    }
    d.step("ended");
    const uint32_t after = send_batch(2, 2);
    if (!d.is_failed()) {
        d.expect_batch(2, 2, after);
        EXPECT_EQ(d.refused() - refused, dropped) << "a packet was dropped after the drop ended";
        EXPECT_EQ(d.arrivals(1), 0u) << "a dropped packet was delivered later";
    }
    d.step("verified");
    d.done(connected);
}

// While the peer streams through the same hops, a drop of a domain that sends nothing returns, again and again, and
// the stream loses nothing.
TEST_F(InterDomainSourceDrop, SteadyTrafficFromAnotherDomainNeitherWaitsNorDelays) {
    ASSERT_NO_FATAL_FAILURE(connect_forwarded(1));
    if (IsSkipped()) {
        return;
    }
    const uint32_t refused = d.is_failed() ? 0 : d.refused();
    const uint32_t sent =
        d.is_failed() ? d.start_senders(cable, 0, true, {.fused = true, .repeats = kStreamRepeats}) : 0;
    const uint32_t expected = d.step("streaming", sent);
    if (!d.is_failed()) {
        uint32_t during = 0;
        while (d.arrivals(0) < expected && during < 1000) {
            const uint32_t first = d.arrivals(0);
            drop_inter_domain_source(*d.mesh, d.unknown_domain(), std::chrono::seconds(5));
            const uint32_t last = d.arrivals(0);
            end_inter_domain_source_drop(*d.mesh, d.unknown_domain(), std::chrono::seconds(5));
            during += first != 0 && last > first && last < expected;
        }
        EXPECT_GT(during, 0u) << "no drop ran while packets were arriving";
        expect_all_accounted(expected, 1, refused);
        EXPECT_EQ(d.refused(), refused);
        EXPECT_EQ(d.landed(0), kPacketsPerSender);
    }
    d.step("verified");
    if (d.is_failed()) {
        d.wait_for_senders();
    }
    d.done(connected);
}

// Nothing arrives after a drop that starts mid-stream has returned, and the senders still finish. With every router
// dropping, a packet left between two of them is refused by one without an inter-domain link, which from the return on
// must refuse none.
TEST_F(InterDomainSourceDrop, StartsMidStream) {
    ASSERT_NO_FATAL_FAILURE(connect_forwarded(2));
    if (IsSkipped()) {
        return;
    }
    const uint32_t refused = d.is_failed() ? 0 : d.refused();
    const uint32_t sent =
        d.is_failed() ? d.start_senders(cable, 0, true, {.fused = true, .repeats = kStreamRepeats}) : 0;
    const uint32_t expected = d.step("streaming", sent);
    uint32_t arrived = 0;
    uint32_t refused_inside = 0;
    if (!d.is_failed()) {
        ASSERT_TRUE(d.control_when(d.ports[cable], [&](const auto&) { return d.arrivals(0) != 0; }));
        drop_inter_domain_source(*d.mesh, d.peer);
        refused_inside = d.refused_by(d.inner_routers());
        std::this_thread::sleep_for(kLanding);
        arrived = d.arrivals(0);
        EXPECT_LT(arrived, expected) << "the stream ended before the drop";
    } else {
        d.wait_for_senders();
    }
    d.step("senders-finished");
    if (!d.is_failed()) {
        expect_all_accounted(expected, 1, refused);
        EXPECT_EQ(d.arrivals(0), arrived) << "a packet was delivered after the drop had returned";
        EXPECT_EQ(d.refused_by(d.inner_routers()), refused_inside) << "a packet was still between two routers";
        end_inter_domain_source_drop(*d.mesh, d.peer);
    }
    d.step("ended");
    const uint32_t after = send_batch(1, 1);
    if (!d.is_failed()) {
        d.expect_batch(1, 1, after);
    }
    d.step("verified");
    d.done(connected);
}

TEST_F(InterDomainSourceDrop, WaitsForPacketsHeldInside) {
    ASSERT_NO_FATAL_FAILURE(connect_forwarded(4));
    if (IsSkipped()) {
        return;
    }
    check_held(d.is_failed() ? Routers{} : d.inner_routers(d.receiving_node()), {d.ports[cable]});
}

// The router that holds back its answer has no inter-domain link: it took the held packets off a link of the domain.
TEST_F(InterDomainSourceDrop, WaitsForPacketsHeldPastTheFirstHop) {
    std::vector<size_t> picked;
    Routers upstream;
    if (!d.is_failed()) {
        for (size_t i : d.cables()) {
            const auto path = d.vc2_path(d.ports[i].node, d.receiving_node());
            if (path.size() > 2) {
                picked = {i};
                upstream = d.inner_routers(path[path.size() - 2]);
                break;
            }
        }
    }
    ASSERT_NO_FATAL_FAILURE(connect_picked(
        picked,
        "needs a healthy domain with a cable two VC2 hops from its first chip, such as a 1x3 or a 2x2 mesh with a "
        "cable at the far corner"));
    if (IsSkipped()) {
        return;
    }
    check_held(d.is_failed() ? Routers{} : d.inner_routers(d.receiving_node()), upstream);
}

// An auxiliary router waits for what it relayed into the ring of the router that owns its plane.
TEST_F(InterDomainSourceDrop, WaitsForPacketsHeldInTheReceiveRelay) {
    std::vector<size_t> picked;
    Routers owners;
    for (size_t aux = 0; !d.is_failed() && aux < d.ports.size() && picked.empty(); ++aux) {
        if (d.ports[aux].owns_plane || !d.peer_end(aux)) {
            continue;
        }
        for (size_t i = 0; i < d.ports.size(); ++i) {
            if (d.ports[i].owns_plane && d.ports[i].node == d.ports[aux].node &&
                d.ports[i].direction == d.ports[aux].direction && d.peer_end(i)) {
                picked.push_back(i);
                owners.push_back(d.ports[i]);
            }
        }
        if (!picked.empty()) {
            picked.insert(picked.begin(), aux);
        }
    }
    ASSERT_NO_FATAL_FAILURE(connect_picked(
        picked,
        "needs a healthy domain of two chips or more with fewer routing planes than cables on one side "
        "(TT_INTER_DOMAIN_ROUTING_PLANES_<healthy domain>)"));
    if (IsSkipped()) {
        return;
    }
    check_held(owners, {d.ports[cable]});
}

// A landing router that scatters waits for the bank on its partner plane too, which takes the odd chips' packets.
TEST_F(InterDomainSourceDrop, WaitsForPacketsHeldInTheScatterBank) {
    std::vector<size_t> picked;
    size_t odd = 0;
    if (!d.is_failed()) {
        for (const auto& down : get_inter_domain_ports(*d.mesh)) {
            if (!down.has_router || down.link_trained) {
                continue;
            }
            // the side's live link on the lowest plane is the first to take a down one as its partner
            std::optional<size_t> live;
            for (size_t i = 0; i < d.ports.size(); ++i) {
                const auto& port = d.ports[i];
                if (port.owns_plane && port.node == down.node && port.direction == down.direction && d.peer_end(i) &&
                    (!live || port.plane < d.ports[*live].plane)) {
                    live = i;
                }
            }
            // RxInfo::chip is what the sender writes to dst_start_chip_id, the number the router scatters by. A landing
            // that translates to the domain's grid puts it back before that.
            const auto to = std::ranges::find_if(d.my_rx, [&](const RxInfo& rx) {
                return (rx.chip & 1u) != 0 && FabricNodeId(MeshId{rx.mesh}, rx.chip) != down.node;
            });
            if (live && to != d.my_rx.end()) {
                picked = {*live};
                odd = static_cast<size_t>(to - d.my_rx.begin());
                break;
            }
        }
    }
    const uint32_t peer_odd = d.step("receiver", static_cast<uint32_t>(odd));
    d.receiver = d.is_failed() ? peer_odd : odd;
    ASSERT_NO_FATAL_FAILURE(connect_picked(
        picked,
        "needs a healthy domain with a relaying router beside a live one and an odd chip elsewhere "
        "(TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES)"));
    if (IsSkipped()) {
        return;
    }
    Routers parked;
    if (!d.is_failed()) {
        parked = d.inner_routers(d.vc2_path(d.ports[cable].node, d.receiving_node()).at(1));
    }
    check_held(parked, {d.ports[cable]});
}

// The failed domain stops for good mid-stream: its ports are forced, its packets dropped and drained, the drop ended.
// Only then does a port take a domain with the same ID, and that one loses nothing.
TEST_F(InterDomainSourceDrop, ReplacesAFailedDomain) {
    ASSERT_NO_FATAL_FAILURE(connect_forwarded(2));
    if (IsSkipped()) {
        return;
    }
    if (d.is_failed()) {
        d.start_senders(cable, 0, true, {.fused = true, .repeats = kStreamRepeats});
    } else {
        ASSERT_TRUE(d.control_when(d.ports[cable], [&](const auto&) { return d.arrivals(0) != 0; }));
    }
    d.step("streaming");
    // packets stay in the rings before the receiving chip's routers while the domain fails and its ports are forced
    Parked pause(d.is_failed() ? Routers{} : d.inner_routers(d.receiving_node()));
    if (!d.is_failed()) {
        std::this_thread::sleep_for(kSettle);
    }
    d.step("held");
    d.hang(connected);

    const uint32_t probe_id = d.protocol.begin_attempt();
    if (!d.is_failed()) {
        EXPECT_THAT(error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); }), HasSubstr("not confirmed within"));
        const auto& landing = d.ports[cable];
        EXPECT_EQ(get_inter_domain_control(landing).state, InterDomainState::DRAIN);
        EXPECT_THAT(
            error_of([&] { drop_inter_domain_source(*d.mesh, d.peer, std::chrono::seconds(2)); }),
            HasSubstr(named(landing)));
        const auto waiting = get_inter_domain_control(landing);
        EXPECT_NE(waiting.source_drop_ack, waiting.source_drop_request) << "it answered in DRAIN for a held packet";

        pause.resume();
        d.post_markers(connected);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, connected));
        drop_inter_domain_source(*d.mesh, d.peer);
        const uint32_t refused_inside = d.refused_by(d.inner_routers());
        std::this_thread::sleep_for(kLanding);
        const uint32_t arrived = d.arrivals(0);
        const auto was = d.controls();
        EXPECT_THAT(
            error_of([&] { d.connect_all({cable}, probe_id, std::chrono::seconds(5)); }),
            HasSubstr("still drops packets from domain"));
        expect_unchanged(d, was);
        end_inter_domain_source_drop(*d.mesh, d.peer);
        std::this_thread::sleep_for(kSettle);
        EXPECT_EQ(d.arrivals(0), arrived) << "a packet of the failed domain outlived its drain";
        EXPECT_EQ(d.refused_by(d.inner_routers()), refused_inside) << "a packet was still between two routers";
    }
    d.step("drained");
    if (d.is_failed()) {
        d.set_routers(connected, RouterCommand::RUN);
        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, connected));
        d.wait_for_senders();
    }
    d.step("failed-domain-clean");
    if (!d.is_failed()) {
        // what the failed domain still sent as it resumed was discarded in DRAIN, which takes a new wave
        std::vector<size_t> moved;
        std::ranges::copy_if(connected, std::back_inserter(moved), [&](size_t i) {
            const auto c = get_inter_domain_control(d.ports[i]);
            return c.drained_packets != c.confirmed_drained_packets;
        });
        if (!moved.empty()) {
            ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, moved));
        }
    }
    d.step("both-clean");

    d.connect_all(connected, d.protocol.begin_attempt());
    d.step("reconnected");
    const uint32_t refused = d.is_failed() ? 0 : d.refused();
    const uint32_t after = send_batch(1, 1);
    if (!d.is_failed()) {
        d.expect_batch(1, 1, after);
        EXPECT_EQ(d.refused(), refused);
    }
    d.step("verified");
    d.done(connected);
}

// Two cables carry two source domains into the healthy domain, the second under an ID of its own. Dropping the first
// takes nothing from the second.
TEST_F(InterDomainSourceDrop, SparesAnotherDomain) {
    const auto usable = d.forwarded_cables(d.cables());
    if (usable.size() < 2) {
        GTEST_SKIP() << "needs two cables into chips of the healthy domain other than its first";
    }
    const std::vector<size_t> pair(usable.begin(), usable.begin() + 2);
    const uint32_t connection_id = d.protocol.begin_attempt();
    const uint32_t other = d.unknown_domain();
    d.connect_all({pair[0]}, connection_id);
    auto md = d.peer_end(pair[1])->md;
    md.domain_id = d.is_failed() ? d.peer : other;
    connect_inter_domain(d.ports[pair[1]], d.is_failed() ? other : d.id, md, connection_id);
    d.clear_rx(2);
    d.step("connected");

    if (!d.is_failed()) {
        drop_inter_domain_source(*d.mesh, d.peer);
    }
    d.step("dropping");
    uint32_t sent = 0;
    if (d.is_failed()) {
        for (uint32_t region = 0; region < 2; ++region) {
            sent = d.start_senders(pair[region], region, true, {.first_region = region, .fused = true});
            d.wait_for_senders();
        }
    }
    const uint32_t each = d.step("sent", sent);
    if (!d.is_failed()) {
        d.expect_batch(1, 1, each);
        EXPECT_EQ(d.arrivals(0), 0u);
        EXPECT_THAT(error_of([&] { drop_inter_domain_source(*d.mesh, other); }), HasSubstr("end that drop first"));
        end_inter_domain_source_drop(*d.mesh, d.peer);
    }
    d.step("verified");
    d.done(pair);
}

// An end that one router did not finish leaves it dropping, and a port that did finish refuses the ID on its account.
TEST_F(InterDomainSourceDrop, ConnectRefusesWhileAnotherRouterDrops) {
    if (d.healthy_chips() < 2) {
        GTEST_SKIP() << "needs a healthy domain of two chips or more, for a router without an inter-domain link";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty());
    const uint32_t connection_id = d.protocol.begin_attempt();
    if (!d.is_failed()) {
        const Routers parked{d.inner_routers().at(0)};
        Parked pause(parked);
        EXPECT_THAT(
            error_of([&] { drop_inter_domain_source(*d.mesh, d.peer, std::chrono::seconds(1)); }),
            HasSubstr(named(parked[0])));
        EXPECT_THAT(
            error_of([&] { end_inter_domain_source_drop(*d.mesh, d.peer, std::chrono::seconds(1)); }),
            HasSubstr(named(parked[0])));
        const auto was = d.controls();
        for (const auto& c : was) {
            EXPECT_FALSE(inter_domain_source_drop_open(c.source_drop_request, c.source_drop_ack));
        }
        EXPECT_THAT(
            error_of([&] { d.connect_all({cables[0]}, connection_id, std::chrono::seconds(1)); }),
            HasSubstr(fmt::format(
                "{} eth channel {} still drops packets from domain {}", parked[0].node, parked[0].eth_chan, d.peer)));
        expect_unchanged(d, was);
        pause.resume();
        end_inter_domain_source_drop(*d.mesh, d.peer);
    }
    d.step("ended");
    d.connect_all({cables[0]}, connection_id);
    d.step("connected");
    d.done({cables[0]});
}

TEST_F(InterDomainSourceDrop, RefusedCallsChangeNothing) {
    const auto was = d.controls();
    const auto submesh =
        d.mesh->create_submesh(distributed::MeshShape(ttsl::SmallVector<uint32_t>(d.mesh->shape().dims(), 1)));
    EXPECT_THAT(
        error_of([&] { drop_inter_domain_source(*submesh, d.peer); }),
        HasSubstr("needs a root mesh device, not a submesh"));
    EXPECT_THAT(
        error_of([&] { drop_inter_domain_source(*d.mesh, d.peer, std::chrono::milliseconds(0)); }),
        HasSubstr("timeout 0 ms"));
    expect_unchanged(d, was);

    // idle routers in DRAIN answer, and each call has a number of its own
    drop_inter_domain_source(*d.mesh, d.peer);
    const auto first = d.controls();
    drop_inter_domain_source(*d.mesh, d.peer);
    const auto second = d.controls();
    end_inter_domain_source_drop(*d.mesh, d.peer);
    end_inter_domain_source_drop(*d.mesh, d.peer);
    for (size_t i = 0; i < d.ports.size(); ++i) {
        EXPECT_NE(first[i].source_drop_ack, second[i].source_drop_ack);
        EXPECT_EQ(second[i].source_drop_ack, second[i].source_drop_request);
        const auto ended = get_inter_domain_control(d.ports[i]);
        EXPECT_FALSE(inter_domain_source_drop_open(ended.source_drop_request, ended.source_drop_ack));
        EXPECT_EQ(ended.state, InterDomainState::DRAIN);
    }
    d.done();
}

// The sending rank issues two requests on one open worker connection. With fragmentation the second uses whole
// peer slots so a stale piece count cannot be overwritten by another split before the first completion.
void check_blocked_worker(Domain& d, bool fragmented) {
    const auto cables = d.connect(2, /*first_only=*/true);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    if (fragmented) {
        const auto header = get_tt_fabric_packet_header_size_bytes();
        const auto payload = d.is_failed() ? kPacketSize / 2 : kPacketSize;
        ASSERT_EQ(d.mine[cable].md.max_packet_size_bytes, header + payload);
    }
    d.hang(cables);

    uint32_t expected_arrivals = 0;
    if (!d.is_failed()) {
        const auto before = get_inter_domain_control(port);
        d.start_senders(
            cable,
            0,
            true,
            {.count = 2,
             .marker = true,
             .progress = true,
             .hold = true,
             .fused = true,
             .halve_second_request_packets = fragmented});
        const uint32_t published = d.published_when_still(cable);
        const uint32_t capacity = d.exit_chip_sender_word(cable, kCapacityOffset);
        ASSERT_GT(capacity, 0u);
        ASSERT_GE(published, capacity) << "the worker never filled its ring";
        ASSERT_LT(published, kPacketsPerSender) << "the peer did not stall the first request";
        ASSERT_EQ(d.exit_chip_sender_word(cable, kFreeSlotsOffset), 0u);
        ASSERT_FALSE(d.finished_within(std::chrono::seconds(0)));
        ASSERT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);

        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, cables, /*held_worker=*/true));
        ASSERT_EQ(d.exit_chip_sender_word(cable, kProgressOffset), kPacketsPerSender);
        const auto after = get_inter_domain_control(port);
        ASSERT_EQ(after.state, InterDomainState::DRAIN);
        const uint32_t dropped = after.sender_drained_packets - before.sender_drained_packets;
        ASSERT_GT(dropped, 0u);
        ASSERT_LE(dropped, kPacketsPerSender);
        expected_arrivals = kPacketsPerSender - dropped;
        if (fragmented) {
            ASSERT_GT(expected_arrivals, 0u) << "no fragmented write entered the link before reset";
            const auto peer = d.peer_end(cable);
            ASSERT_TRUE(peer.has_value());
            EXPECT_LE(2 * expected_arrivals, peer->md.vc2_receiver_channel_slots);
        }
    }
    const uint32_t peer_arrivals = d.step("held-in-drain", expected_arrivals);

    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        d.expect_batch(0, 0, peer_arrivals);
        ASSERT_NO_FATAL_FAILURE(expect_cleaned(d, cables));
    }
    d.step("both-clean");

    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");
    const uint32_t writes_per_block = fragmented ? 2 : 1;
    if (!d.is_failed()) {
        d.release(cable, 1);
        ASSERT_TRUE(d.held(cable, 2)) << "the second request did not recover all credits";
        EXPECT_EQ(d.exit_chip_sender_word(cable, kProgressOffset), (1 + writes_per_block) * kPacketsPerSender);
    } else {
        d.expect_batch(0, 1, kPacketsPerSender, writes_per_block);
        EXPECT_EQ(d.arrivals(0), peer_arrivals);
        EXPECT_EQ(d.landed(0, 0), peer_arrivals);
    }
    d.step("verified");
    if (!d.is_failed()) {
        d.release(cable, 2);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "the worker did not close";
    }
    d.step("closed");
    d.done(cables);
}

TEST_F(InterDomainCleanup, BlockedWorkerKeepsItsConnection) { check_blocked_worker(d, false); }

TEST_F(InterDomainCleanup, BlockedWorkerWithFragmentedWrites) { check_blocked_worker(d, true); }

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_cleanup_test
