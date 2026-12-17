// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>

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
    bool progress = false;      // each sender counts the packets it published (Domain::published_when_still)
    bool hold = false;          // each sender holds between requests and before its close (Domain::held, release)
    bool fused = false;         // each packet increments its region's arrival counter
    bool halve_second_request_packets = false;  // same byte count with twice as many writes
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

    // Opens this host's mesh and collects its ports and receive addresses. Returns false if the test cannot run on it.
    bool open(const FabricRouterConfig& router_config) {
        SetFabricConfig(
            FabricConfig::FABRIC_2D,
            FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
            std::nullopt,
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

    // Number of chips in the healthy domain.
    size_t healthy_chips() const { return is_failed() ? peer_rx.size() : my_rx.size(); }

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

    // Disconnects each cable in order, forcing when requested. Each call uses the default timeout.
    void disconnect_all(const std::vector<size_t>& cables, bool force = false) const {
        for (size_t i : cables) {
            disconnect_inter_domain(ports[i], force);
        }
    }

    // A test's opening, on both sides: its cables (cables), each connected (connect_all), `clear_regions` receive
    // regions cleared when nonzero (clear_rx), then the step "connected". Returns the cables; throws when there is
    // none.
    std::vector<size_t> connect(uint32_t clear_regions = 0) {
        const auto out = cables();
        if (out.empty()) {
            throw std::runtime_error(fmt::format("domain {}: no cable to domain {}", id, peer));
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

    // Sends PAUSE or RUN to all named routers and waits up to five seconds for them to reach that state.
    void set_routers(const std::vector<size_t>& cables, RouterCommand command) const {
        FabricCommandInterface routers(MetalContext::instance().get_control_plane());
        for (size_t i : cables) {
            routers.issue_command_to_router(ports[i].node, ports[i].eth_chan, command);
        }
        const auto want = command == RouterCommand::PAUSE ? RouterState::PAUSED : RouterState::RUNNING;
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        for (size_t i : cables) {
            while (routers.read_router_state(ports[i].node, ports[i].eth_chan) != want) {
                ASSERT_LT(Clock::now(), deadline) << "router " << ports[i].node << " chan " << ports[i].eth_chan
                                                  << " never reached " << static_cast<uint32_t>(want);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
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

    // The exit chip uses the worker channel. Other chips exercise the forwarding channels.
    // Enqueues sender work and returns its packet count, including packets that do not land.
    // Wait for the work to finish before enqueueing another batch or closing.
    uint32_t start_senders(size_t cable, uint32_t batch, bool from_exit_chip = false, Requests requests = {}) {
        if (requests.halve_second_request_packets && (requests.count != 2 || !requests.hold)) {
            throw std::invalid_argument("halving the packet size requires two requests with a hold between them");
        }
        const auto& port = ports[cable];
        const uint64_t exit_asic = mine[cable].asic;
        const RxInfo& to = peer_rx.front();
        const uint32_t out_cable = mine[cable].action;
        distributed::MeshWorkload workload;
        uint32_t started = 0;
        uint32_t slot = 0;
        for (const auto& [asic, dev] : device_of) {
            const bool on_exit_chip = asic == exit_asic;
            if (on_exit_chip != from_exit_chip) {
                ++slot;
                continue;
            }
            const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
            if (requests.progress || requests.hold) {
                std::vector<uint32_t> zeros((kHoldOffset + 8 - kProgressOffset) / 4, 0);
                tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, base + kProgressOffset, zeros);
            }
            std::vector<uint32_t> data(requests.count * kSenderBytes / 4);
            for (uint32_t w = 0; w < data.size(); ++w) {
                data[w] = pattern(id, asic, batch, requests.first_region * (kSenderBytes / 4) + w);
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
                        {"HALVE_SECOND_REQUEST_PACKETS", requests.halve_second_request_packets ? "1" : "0"}}});
            std::vector<uint32_t> args = {
                base + kSrcOffset,
                base + kHeaderOffset,
                kPacketsPerSender,
                kPacketSize,
                static_cast<uint32_t>(requests.fused),
                on_exit_chip ? 0u : 1u,
                port.node.chip_id,
                *port.node.mesh_id,
                out_cable};
            args.insert(
                args.end(), {requests.progress ? base + kProgressOffset : 0u, requests.hold ? base + kHoldOffset : 0u});
            args.push_back(requests.count);
            for (uint32_t r = 0; r < requests.count; ++r) {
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
            started += requests.count * kPacketsPerSender;
            if (requests.halve_second_request_packets && requests.count > 1) {
                started += kPacketsPerSender;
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

    // Requests::hold: lets the run on `cable`'s exit chip go on past its holds up to `n`.
    void release(size_t cable, uint32_t n) const {
        IDevice* dev = device_of.at(mine[cable].asic);
        std::vector<uint32_t> word{n};
        tt::tt_metal::detail::WriteToDeviceL1(
            dev, kTxCore, dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kHoldOffset + 4, word);
    }

    // Snapshot of the fused increments for all senders into `region` since clear_rx.
    uint32_t arrivals(uint32_t region) const {
        const RxInfo& rx = my_rx.front();
        std::vector<uint32_t> got;
        tt::tt_metal::detail::ReadFromDeviceL1(device_of.at(rx.asic), kRxCore, counter_addr(rx, region), 4, got);
        return got.at(0);
    }

    // Whole packets of `batch` from each of the peer's chips in its slot of `region` (Requests).
    uint32_t landed(uint32_t batch, uint32_t region = 0) const {
        const RxInfo& rx = my_rx.front();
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
        const RxInfo& rx = my_rx.front();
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

TEST_F(InterDomainCleanup, CleanupAfterReceiverStall) {
    if (d.healthy_chips() < 2) {
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.connect(2);
    const size_t cable = cables.front();

    d.hang(cables);

    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0);
        const uint32_t peer_slots = d.peer_end(cable)->md.vc2_receiver_channel_slots;
        log_info(tt::LogTest, "domain {}: {} packets started, peer VC2 channel {} slots", d.id, sent, peer_slots);
        ASSERT_GT(sent, 2 * peer_slots) << "too few packets to fill both ends of the cable";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);
        d.disconnect_all(cables, true);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "the forwarded run did not finish with the peer parked";
        const auto stalled = d.control_when(d.ports[cable], [&](const auto& c) {
            return c.sender_drained_packets - before.sender_drained_packets >= sent - peer_slots;
        });
        ASSERT_TRUE(stalled.has_value()) << "too few drops for the stalled peer's VC2 capacity";
        EXPECT_LE(stalled->sender_drained_packets - before.sender_drained_packets, sent);
    }
    d.step("forced");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        d.disconnect_all(cables, true);
    }
    d.step("both-drained");

    if (!d.is_failed()) {
        const auto& port = d.ports[cable];
        const uint32_t before = get_inter_domain_control(port).sender_drained_packets;
        const uint32_t late = d.start_senders(cable, 1);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "forwarded traffic into DRAIN never finished";
        const auto counted = d.control_when(
            port, [expected = before + late](const auto& c) { return c.sender_drained_packets == expected; });
        EXPECT_TRUE(counted.has_value()) << "dropped " << get_inter_domain_control(port).sender_drained_packets - before
                                         << " of " << late;
    }
    d.step("late-dropped");

    d.connect_all(cables, d.protocol.begin_attempt());
    d.step("reconnected");
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 2, false, {.first_region = 1, .fused = true});
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    const uint32_t fresh = d.step("resent", sent);
    if (d.is_failed()) {
        d.expect_batch(2, 1, fresh);
        EXPECT_EQ(d.landed(1), 0u) << "a packet published in DRAIN reached the peer";
    }
    d.done(cables);
}

// A worker keeps one connection through a graceful disconnect and reconnect. After a force, its next
// request is dropped and counted in DRAIN and its close is served.
TEST_F(InterDomainCleanup, WorkerKeepsItsConnection) {
    constexpr uint32_t kRequests = 3;
    const auto cables = d.connect(kRequests);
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
        d.disconnect_all(cables, true);
        const auto before = get_inter_domain_control(port);
        EXPECT_EQ(before.state, InterDomainState::DRAIN);
        d.release(cable, kRequests);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "the worker did not close in DRAIN";
        EXPECT_EQ(d.exit_chip_sender_word(cable, kProgressOffset), kRequests * kPacketsPerSender);
        EXPECT_TRUE(d.control_when(
                         port,
                         [&](const InterDomainRouterControl& c) {
                             return c.sender_drained_packets == before.sender_drained_packets + kPacketsPerSender;
                         })
                        .has_value())
            << port.node << ": dropped "
            << get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets << " of "
            << kPacketsPerSender;
    }
    d.step("forced");
    if (d.is_failed()) {
        EXPECT_EQ(d.arrivals(2), 0u);
        EXPECT_EQ(d.landed(0, 2), 0u) << "traffic sent in DRAIN was delivered";
        d.disconnect_all(cables, true);
    }
    d.done();
}

// The sending rank issues two requests on one open worker connection. With fragmentation the second uses whole
// peer slots so a stale piece count cannot be overwritten by another split before the first completion.
void check_blocked_worker(Domain& d, bool fragmented) {
    const auto cables = d.connect(2);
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
            {.count = 2, .progress = true, .hold = true, .fused = true, .halve_second_request_packets = fragmented});
        const uint32_t published = d.published_when_still(cable);
        const uint32_t capacity = d.exit_chip_sender_word(cable, kCapacityOffset);
        ASSERT_GT(capacity, 0u);
        ASSERT_GE(published, capacity) << "the worker never filled its ring";
        ASSERT_LT(published, kPacketsPerSender) << "the peer did not stall the first request";
        ASSERT_EQ(d.exit_chip_sender_word(cable, kFreeSlotsOffset), 0u);
        ASSERT_FALSE(d.finished_within(std::chrono::seconds(0)));
        ASSERT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);

        d.disconnect_all(cables, true);
        ASSERT_TRUE(d.held(cable, 1)) << "the first request did not recover all credits";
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
        d.disconnect_all(cables, true);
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
