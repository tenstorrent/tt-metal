// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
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

#include "impl/context/metal_context.hpp"
#include "tests/tt_metal/tt_fabric/common/fabric_command_interface.hpp"

// Each process owns one domain. The hosts coordinate through TT_INTER_DOMAIN_DIR so the test can pause
// fabric traffic independently of peer coordination.
namespace tt::tt_fabric::inter_domain_cleanup_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kPacketSize = 1024;
constexpr uint32_t kPacketsPerSender = 64;
constexpr uint32_t kSenderBytes = kPacketsPerSender * kPacketSize;
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kGateOffset = 1024;  // a sender core's InterDomainRequestGate, past its packet header
// The sender's test hooks (Requests::progress, Requests::hold), past its request gate
constexpr uint32_t kProgressOffset = kGateOffset + sizeof(InterDomainRequestGate);
constexpr uint32_t kHoldOffset = kProgressOffset + 16;
constexpr uint32_t kSrcOffset = 4096;
constexpr uint32_t kDstOffset = 4096;
const CoreCoord kRxCore{0, 0};
const CoreCoord kTxCore{1, 0};
constexpr auto kStepTimeout = std::chrono::minutes(5);
constexpr auto kSettle = std::chrono::seconds(2);
constexpr auto kFinishDeadline = std::chrono::seconds(30);

std::optional<uint32_t> env_u32(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::optional<uint32_t>(std::stoul(v)) : std::nullopt;
}

uint32_t pattern(uint32_t domain, uint64_t from, uint32_t batch, uint32_t word) {
    return (domain << 24) ^ (batch << 20) ^ static_cast<uint32_t>(from * 2654435761u) ^ (word * 0x9E3779B9u);
}

struct PortRecord {
    uint64_t asic = 0, peer_asic = 0;
    uint32_t chan = 0, peer_chan = 0;
    InterDomainMetadata md;
};
struct RxRecord {
    uint64_t asic = 0;
    uint32_t x = 0, y = 0, addr = 0, mesh = 0, chip = 0;
};

// What a run of the sender kernel does beyond Domain::start_senders' defaults.
struct Requests {
    uint32_t count = 1;         // destinations per sender: regions first_region onward
    uint32_t first_region = 0;  // a region is a kSenderBytes slot per sending chip at the peer's receive address
    bool open_gate = true;      // allow requests toward the peer (Domain::open_gate) before the run
    bool progress = false;      // each sender counts the packets it published (Domain::published_when_still)
    bool hold = false;          // each sender holds between requests and before its close (Domain::held, release)
};

class Domain {
public:
    uint32_t id = 0, peer = 0, failed = 0;
    fs::path dir;
    std::string test;
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::map<uint64_t, IDevice*> device_of;
    std::map<uint64_t, distributed::MeshCoordinate> coord_of;
    std::map<uint64_t, FabricNodeId> node_of;
    std::vector<InterDomainPort> ports;
    std::vector<PortRecord> mine, theirs;
    std::vector<RxRecord> my_rx, peer_rx;
    std::map<uint64_t, InterDomainRequestHandler> handler_of;  // kTxCore's request gate on each chip

    bool single_process = true;
    std::shared_future<void> finish;

    // A test that ends with sender work still enqueued (a fatal failure or an exception before close) ends the
    // process here: releasing the mesh device would block on that work.
    ~Domain() { exit_if_work_is_stuck(); }
    Domain() = default;
    Domain(Domain&&) = default;
    Domain& operator=(Domain&&) = default;

    bool is_failed() const { return id == failed; }

    // Include the test name because rendezvous files persist across tests in the same run.
    fs::path file(uint32_t domain, const std::string& what) const {
        return dir / fmt::format("d{}.{}.{}", domain, test, what);
    }

    static void put(const fs::path& out, const std::string& text) {
        const fs::path tmp = out.string() + ".tmp";
        std::ofstream(tmp) << text;
        fs::rename(tmp, out);
    }
    // The text of `in`; empty when it cannot be read.
    static std::string get(const fs::path& in) {
        std::ifstream f(in);
        return {std::istreambuf_iterator<char>(f), {}};
    }

    // Both processes must use the same unique step name. The rendezvous throws on timeout.
    void step(const std::string& what, const std::string& text = "") const {
        log_info(tt::LogTest, "domain {}: {}", id, what);
        put(file(id, what), text);
        const fs::path in = file(peer, what);
        const auto deadline = Clock::now() + kStepTimeout;
        while (!fs::exists(in)) {
            if (Clock::now() > deadline) {
                throw std::runtime_error(fmt::format("domain {}: domain {} never reached {}", id, peer, what));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    std::string peer_text(const std::string& what) const { return get(file(peer, what)); }

    void open() {
        SetFabricConfig(FabricConfig::FABRIC_2D);
        mesh = distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& mesh_graph = control_plane.get_mesh_graph();
        const uint32_t my_mesh = *mesh->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
        const auto my_rank = control_plane.get_local_host_rank_id_binding();
        single_process = mesh_graph.get_mesh_ids().size() == 1 && mesh_graph.get_host_ranks(MeshId{my_mesh}).size() == 1;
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
                mine.push_back(PortRecord{
                    get_inter_domain_port_asic(port),
                    port.peer_asic,
                    port.eth_chan,
                    port.peer_chan,
                    get_inter_domain_metadata(port, id)});
            }
        }
        for (const auto& [asic, dev] : device_of) {
            const uint32_t gate = dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kGateOffset;
            std::vector<uint32_t> zeros(sizeof(InterDomainRequestGate) / sizeof(uint32_t), 0);
            tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, gate, zeros);
            handler_of.emplace(
                asic, InterDomainRequestHandler{node_of.at(asic), dev->worker_core_from_logical_core(kTxCore), gate});
        }
        for (const auto& [asic, dev] : device_of) {
            const auto core = dev->worker_core_from_logical_core(kRxCore);
            const auto& node = node_of.at(asic);
            my_rx.push_back(RxRecord{
                asic,
                static_cast<uint32_t>(core.x),
                static_cast<uint32_t>(core.y),
                dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kDstOffset,
                *node.mesh_id,
                node.chip_id});
        }
        std::ostringstream o;
        for (const auto& p : mine) {
            o << "port " << p.asic << " " << p.chan << " " << p.peer_asic << " " << p.peer_chan << " "
              << p.md.domain_id << " " << p.md.vc2_receiver_channel_addr << " " << p.md.vc2_receiver_channel_slots
              << " " << p.md.max_packet_size_bytes << " " << p.md.layout_fingerprint << "\n";
        }
        for (const auto& r : my_rx) {
            o << "rx " << r.asic << " " << r.x << " " << r.y << " " << r.addr << " " << r.mesh << " " << r.chip << "\n";
        }
        step("meta", o.str());
        std::istringstream in(peer_text("meta"));
        std::string kind;
        while (in >> kind) {
            if (kind == "port") {
                PortRecord p;
                in >> p.asic >> p.chan >> p.peer_asic >> p.peer_chan >> p.md.domain_id >>
                    p.md.vc2_receiver_channel_addr >> p.md.vc2_receiver_channel_slots >> p.md.max_packet_size_bytes >>
                    p.md.layout_fingerprint;
                theirs.push_back(p);
            } else {
                RxRecord r;
                in >> r.asic >> r.x >> r.y >> r.addr >> r.mesh >> r.chip;
                peer_rx.push_back(r);
            }
        }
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

    std::optional<PortRecord> peer_end(size_t i) const {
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

    // Connects this host's ends of the cables in order and waits for the peer on each within timeout.
    void connect_all(
        const std::vector<size_t>& cables, std::chrono::milliseconds timeout = std::chrono::seconds(30)) const {
        for (size_t i : cables) {
            connect_inter_domain(ports[i], id, peer_end(i)->md, timeout);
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
    std::vector<size_t> connect(uint32_t clear_regions = 0) const {
        const auto out = cables();
        if (out.empty()) {
            throw std::runtime_error(fmt::format("domain {}: no cable to domain {}", id, peer));
        }
        connect_all(out);
        if (clear_regions != 0) {
            clear_rx(clear_regions);
        }
        step("connected");
        return out;
    }

    // The failed domain parks its routers on `cables` (PAUSE, set_routers); then both sides step "hung".
    void hang(const std::vector<size_t>& cables) const {
        if (is_failed()) {
            set_routers(cables, RouterCommand::PAUSE);
        }
        step("hung");
    }

    // A test's end, on both sides: `cables` disconnected (disconnect_all), the step "done", then close.
    void done(const std::vector<size_t>& cables = {}) {
        disconnect_all(cables);
        step("done");
        close();
    }

    // Both sides step `what`, this one sending `n` with the step. Returns the peer's number.
    uint32_t exchange(const std::string& what, uint32_t n) const {
        step(what, std::to_string(n));
        return static_cast<uint32_t>(std::stoul(peer_text(what)));
    }

    // Both sides step `what`; the failed domain first counts the whole packets of `batch` from the peer in `region`
    // once they stop arriving (landed_when_still) and sends the count with the step. Returns that count on both sides.
    uint32_t landed_at_failed(const std::string& what, uint32_t batch, uint32_t region = 0) const {
        const uint32_t n = is_failed() ? landed_when_still(batch, region) : 0;
        const uint32_t theirs = exchange(what, n);
        return is_failed() ? n : theirs;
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

    // The initialized per-chip request gates on this mesh, in ASIC id order.
    std::vector<InterDomainRequestHandler> handlers() const {
        std::vector<InterDomainRequestHandler> out;
        for (const auto& [_, handler] : handler_of) {
            out.push_back(handler);
        }
        return out;
    }

    // Allows requests toward the peer on every chip's request gate (allow_inter_domain_requests).
    void open_gate() const { allow_inter_domain_requests(*mesh, peer, handlers()); }

    // The exit chip uses the worker channel. Other chips exercise the forwarding channels.
    // Enqueues sender work and returns its packet count, including packets that do not land.
    // Wait for the work to finish before enqueueing another batch or closing.
    uint32_t start_senders(size_t cable, uint32_t batch, bool from_exit_chip = false, Requests requests = {}) {
        const auto& port = ports[cable];
        const uint64_t exit_asic = mine[cable].asic;
        const RxRecord& to = peer_rx.front();
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const uint32_t out_cable =
            Routing2DCodec::action_bit(control_plane.routing_direction_to_eth_direction(port.direction));
        if (requests.open_gate) {
            open_gate();
        }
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
                data[w] = pattern(id, asic, batch, w % (kSenderBytes / 4));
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
                    .defines = {{"FABRIC_2D", "1"}}});
            std::vector<uint32_t> args = {
                base + kSrcOffset,
                base + kHeaderOffset,
                kPacketsPerSender,
                kPacketSize,
                on_exit_chip ? 0u : 1u,
                port.node.chip_id,
                *port.node.mesh_id,
                out_cable,
                static_cast<uint32_t>(handler_of.at(asic).gate_addr),
                peer};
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
                     to.chip});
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

    // What `probe` returns once it has returned the same for 250 ms. Polls without a deadline.
    template <typename Probe>
    static uint32_t when_still(Probe probe) {
        uint32_t n = probe();
        for (int still = 0; still < 5;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint32_t m = probe();
            still = m == n ? still + 1 : 0;
            n = m;
        }
        return n;
    }

    // Requests::progress: the data packets the run on `cable`'s exit chip has published, once the count has not
    // changed for 250 ms.
    uint32_t published_when_still(size_t cable) const {
        return when_still([&] { return exit_chip_sender_word(cable, kProgressOffset); });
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

    // Whole packets of `batch` from each of the peer's chips in its slot of `region` (Requests).
    uint32_t landed(uint32_t batch, uint32_t region = 0) const {
        const RxRecord& rx = my_rx.front();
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
                    whole = whole && got[w] == pattern(peer, peer_rx[slot].asic, batch, w);
                }
                n += whole;
            }
        }
        return n;
    }

    // Zeroes `regions` regions (Requests) at the receive address; throws when they do not fit the core's L1.
    void clear_rx(uint32_t regions = 1) const {
        const RxRecord& rx = my_rx.front();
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
        std::vector<uint32_t> zeros(kSenderBytes / 4 * peer_rx.size() * regions, 0);
        tt::tt_metal::detail::WriteToDeviceL1(dev, kRxCore, rx.addr, zeros);
    }

    uint32_t landed_when_still(uint32_t batch, uint32_t region = 0) const {
        return when_still([&] { return landed(batch, region); });
    }
};

std::optional<Domain> start() {
    const auto id = env_u32("TT_INTER_DOMAIN_ID");
    const auto peer = env_u32("TT_INTER_DOMAIN_PEER_ID");
    const char* dir = std::getenv("TT_INTER_DOMAIN_DIR");
    if (!id || !peer || dir == nullptr) {
        return std::nullopt;
    }
    Domain d;
    d.id = *id;
    d.peer = *peer;
    d.failed = env_u32("TT_INTER_DOMAIN_FAILED_ID").value_or(std::max(*id, *peer));
    d.dir = dir;
    d.test = ::testing::UnitTest::GetInstance()->current_test_info()->name();
    return d;
}

#define START_OR_SKIP(d)                                                       \
    auto started_domain = start();                                             \
    if (!started_domain) {                                                     \
        GTEST_SKIP() << "needs a peer process: see run_inter_domain_sanity.sh"; \
    }                                                                          \
    Domain& d = *started_domain;                                               \
    d.open();                                                                  \
    if (!d.single_process || d.mine.empty()) {                                 \
        d.close();                                                             \
        GTEST_SKIP() << "needs one process per domain with a router";           \
    }

TEST(InterDomainCleanup, CleanupAfterReceiverStall) {
    START_OR_SKIP(d);
    if (d.healthy_chips() < 2) {
        d.close();
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.connect(2);
    const size_t cable = cables.front();

    d.hang(cables);

    uint32_t sent = 0;
    uint32_t drained_before = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0);
        const uint32_t peer_slots = d.peer_end(cable)->md.vc2_receiver_channel_slots;
        log_info(tt::LogTest, "domain {}: {} packets started, peer VC2 channel {} slots", d.id, sent, peer_slots);
        ASSERT_GT(sent, 2 * peer_slots) << "too few packets to fill both ends of the cable";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);
        drained_before = before.sender_drained_packets;
        d.disconnect_all(cables, true);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "the forwarded run did not finish with the peer parked";
    }
    d.step("forced");

    uint32_t landed = 0;
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        landed = d.landed_when_still(0);
        d.disconnect_all(cables, true);
    }
    const uint32_t from_failed = d.exchange("both-drained", landed);

    if (!d.is_failed()) {
        EXPECT_LT(from_failed, sent) << "the stalled run did not drop any packets";
        ASSERT_LE(from_failed, sent);
        const auto& port = d.ports[cable];
        const auto accounted = d.control_when(port, [expected = drained_before + sent - from_failed](const auto& c) {
            return c.sender_drained_packets == expected;
        });
        EXPECT_TRUE(accounted.has_value())
            << "landed " << from_failed << ", dropped "
            << get_inter_domain_control(port).sender_drained_packets - drained_before << " of " << sent;

        const uint32_t before = get_inter_domain_control(port).sender_drained_packets;
        const uint32_t late = d.start_senders(cable, 1);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "forwarded traffic into DRAIN never finished";
        const auto counted = d.control_when(port, [expected = before + late](const auto& c) {
            return c.sender_drained_packets == expected;
        });
        EXPECT_TRUE(counted.has_value())
            << "dropped " << get_inter_domain_control(port).sender_drained_packets - before << " of " << late;
    }
    d.step("late-dropped");

    d.clear_rx(2);
    d.step("cleared");
    d.connect_all(cables);
    d.step("reconnected");
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 2, false, {.first_region = 1});
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("resent");
    landed = d.landed_at_failed("relanded", 2, 1);
    if (d.is_failed()) {
        for (uint32_t batch = 0; batch < 2; ++batch) {
            EXPECT_EQ(d.landed(batch, 0), 0u)
                << "a packet of batch " << batch << " landed after the force";
        }
    } else {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

// Each request looks up its gate at the start. A stop rejects and counts the next request without sending
// any packets. A new run can send after its gate reopens.
TEST(InterDomainCleanup, RequestsStopAtTheGate) {
    constexpr uint32_t kRequests = 2;
    START_OR_SKIP(d);
    const auto cables = d.connect(kRequests + 1);
    const size_t cable = cables.front();
    const auto& handler = d.handler_of.at(d.mine[cable].asic);
    if (!d.is_failed()) {
        const auto was = get_inter_domain_control(d.ports[cable]);
        d.open_gate();
        const auto start = get_inter_domain_request_gate(*d.mesh, handler);
        d.start_senders(cable, 0, true, {.count = kRequests, .open_gate = false, .hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request never finished";
        auto t = get_inter_domain_request_gate(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted + 1) << "the request while the gate is open";
        EXPECT_EQ(t.rejected, start.rejected);
        stop_inter_domain_requests(*d.mesh, d.peer, d.handlers());
        d.release(cable, kRequests);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "a rejected request did not end the run";
        t = get_inter_domain_request_gate(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted + 1) << "a request after the stop was accepted";
        EXPECT_EQ(t.rejected, start.rejected + 1) << "the stopped gate was not consulted";
        const auto c = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(c.state, InterDomainState::SERVICE_TRAFFIC);
        EXPECT_EQ(c.sender_drained_packets, was.sender_drained_packets);
        EXPECT_EQ(c.drained_packets, was.drained_packets);
    }
    d.step("stopped");
    if (d.is_failed()) {
        EXPECT_EQ(d.landed_when_still(0, 0), kPacketsPerSender) << "the request before the stop";
        EXPECT_EQ(d.landed(0, 1), 0u) << "the rejected request landed";
    }
    d.step("checked");
    d.disconnect_all(cables);
    d.step("disconnected");
    d.connect_all(cables);
    d.step("reconnected");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        const auto start = get_inter_domain_request_gate(*d.mesh, handler);
        sent = d.start_senders(cable, 2, true, {.first_region = kRequests});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a request after the gate reopened never finished";
        EXPECT_EQ(get_inter_domain_request_gate(*d.mesh, handler).accepted, start.accepted + 1);
    }
    d.step("resent");
    const uint32_t landed = d.landed_at_failed("landed", 2, kRequests);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

// A worker keeps one connection through a graceful disconnect and reconnect. After a force, its next
// request is dropped and counted in DRAIN and its close is served. A new run lands after both ends reconnect.
TEST(InterDomainCleanup, WorkerKeepsItsConnection) {
    constexpr uint32_t kRequests = 3;
    START_OR_SKIP(d);
    const auto cables = d.connect(kRequests);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    if (!d.is_failed()) {
        d.start_senders(cable, 0, true, {.count = kRequests, .progress = true, .hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request never finished";
    }
    d.step("first-sent");
    uint32_t landed = d.landed_at_failed("first-landed", 0, 0);
    d.disconnect_all(cables);
    d.step("disconnected");
    d.connect_all(cables);
    d.step("reconnected");
    if (!d.is_failed()) {
        EXPECT_EQ(landed, kPacketsPerSender) << "the request before the disconnect";
        d.release(cable, 1);
        ASSERT_TRUE(d.held(cable, 2)) << "the request after the reconnect never finished";
    }
    d.step("second-sent");
    landed = d.landed_at_failed("second-landed", 0, 1);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, kPacketsPerSender) << "the request after the reconnect";
        d.disconnect_all(cables, true);
        const auto before = get_inter_domain_control(port);
        EXPECT_EQ(before.state, InterDomainState::DRAIN);
        d.release(cable, kRequests);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "the worker did not close in DRAIN";
        EXPECT_EQ(d.published_when_still(cable), kRequests * kPacketsPerSender);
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
        EXPECT_EQ(d.landed(0, 2), 0u) << "traffic sent in DRAIN was delivered";
        d.disconnect_all(cables, true);
    }
    d.step("both-drained");
    d.connect_all(cables);
    d.step("connected-again");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 1, true, {.first_region = 2});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a run after the force never finished";
    }
    d.step("resent");
    landed = d.landed_at_failed("relanded", 1, 2);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent) << "the run after the force";
    }
    d.done(cables);
}

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_cleanup_test
