// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <sstream>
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
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kPacketSize = 1024;
constexpr uint32_t kPacketsPerSender = 64;
constexpr uint32_t kSenderBytes = kPacketsPerSender * kPacketSize;
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kTableOffset = 1024;  // a sender core's InterDomainExitTable, past its packet header
// The sender's test hooks (Requests::progress, Requests::hold), past its exit table
constexpr uint32_t kProgressOffset = kTableOffset + sizeof(InterDomainExitTable);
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
    std::optional<uint32_t> to_mesh;  // replaces the destination's mesh id in every packet header
    uint32_t count = 1;         // destinations per sender: regions first_region onward
    uint32_t first_region = 0;  // a region is a kSenderBytes slot per sending chip at the peer's receive address
    bool open_exit = true;      // open the cable's exit (Domain::open_exit) before the run
    bool marker = false;        // after its requests, each sender posts the cable's drain marker
    bool every_chip = false;    // every chip sends, the exit chip on the worker channel, in one workload
    bool progress = false;      // each sender counts the packets it published (Domain::published_when_still)
    bool hold = false;          // each sender holds between requests and before its close (Domain::held, release)
    uint32_t malformed = 0;     // every data packet one the peer drops: the sender kernel's MALFORMED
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
    std::map<uint64_t, InterDomainRequestHandler> handler_of;  // kTxCore's exit table on each chip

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
            const uint32_t table = dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kTableOffset;
            std::vector<uint32_t> zeros(sizeof(InterDomainExitTable) / sizeof(uint32_t), 0);
            tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, table, zeros);
            handler_of.emplace(
                asic, InterDomainRequestHandler{node_of.at(asic), dev->worker_core_from_logical_core(kTxCore), table});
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

    // Every port's control block, in `ports` order.
    std::vector<InterDomainRouterControl> controls() const {
        std::vector<InterDomainRouterControl> out;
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
        for (const auto& [_, v] : best) {
            out.push_back(v.second);
        }
        return out;
    }

    void connect_all(
        const std::vector<size_t>& cables, std::chrono::milliseconds timeout = std::chrono::seconds(30)) const {
        for (size_t i : cables) {
            connect_inter_domain(ports[i], id, peer_end(i)->md, timeout);
            ASSERT_EQ(get_inter_domain_control(ports[i]).state, InterDomainState::SERVICE_TRAFFIC);
        }
    }

    // Each of `cables` disconnected gracefully, with disconnect_inter_domain's default timeout.
    void disconnect_all(const std::vector<size_t>& cables) const {
        for (size_t i : cables) {
            disconnect_inter_domain(ports[i]);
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

    // force_disconnect_inter_domain_peer on `mesh` toward `failed_peer`, naming every chip's handler when
    // `stop_requests`.
    std::vector<InterDomainPort> cleanup(
        uint32_t failed_peer,
        std::chrono::milliseconds timeout = std::chrono::seconds(30),
        bool stop_requests = false) const {
        const auto stopped = stop_requests ? handlers() : std::vector<InterDomainRequestHandler>{};
        return force_disconnect_inter_domain_peer(*mesh, failed_peer, timeout, stopped);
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
            start_senders(i, 0, false, {.count = 0, .open_exit = false, .marker = true});
            wait_for_senders();
        }
    }

    std::vector<InterDomainRequestHandler> handlers() const {
        std::vector<InterDomainRequestHandler> out;
        for (const auto& [_, handler] : handler_of) {
            out.push_back(handler);
        }
        return out;
    }

    // Opens `cable`'s port as the exit toward the peer in every chip's exit table (set_inter_domain_exit), which
    // throws unless its router is in service with no unfinished request.
    void open_exit(size_t cable) const { set_inter_domain_exit(ports[cable], handlers()); }

    // The exit chip uses the worker channel. Other chips exercise the forwarding channels. The cleanup drains both.
    // Returns the packets the run's requests hold, rejected ones included.
    uint32_t start_senders(size_t cable, uint32_t batch, bool from_exit_chip = false, Requests requests = {}) {
        const auto& port = ports[cable];
        const uint64_t exit_asic = mine[cable].asic;
        const RxRecord& to = peer_rx.front();
        if (requests.open_exit) {
            open_exit(cable);
        }
        distributed::MeshWorkload workload;
        uint32_t started = 0;
        uint32_t slot = 0;
        for (const auto& [asic, dev] : device_of) {
            const bool on_exit_chip = asic == exit_asic;
            if (!requests.every_chip && on_exit_chip != from_exit_chip) {
                ++slot;
                continue;
            }
            const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
            if (requests.progress || requests.hold) {
                std::vector<uint32_t> zeros((kHoldOffset + 8 - kProgressOffset) / 4, 0);
                tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, base + kProgressOffset, zeros);
            }
            if (requests.count != 0) {
                std::vector<uint32_t> data(requests.count * kSenderBytes / 4);
                for (uint32_t w = 0; w < data.size(); ++w) {
                    data[w] = pattern(id, asic, batch, w % (kSenderBytes / 4));
                }
                tt::tt_metal::detail::WriteToDeviceL1(dev, kTxCore, base + kSrcOffset, data);
            }
            Program program = CreateProgram();
            const auto kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_fabric/inter_domain/kernels/inter_domain_sender.cpp",
                kTxCore,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::RISCV_0_default,
                    .defines = {{"FABRIC_2D", "1"}, {"MALFORMED", std::to_string(requests.malformed)}}});
            std::vector<uint32_t> args = {
                base + kSrcOffset,
                base + kHeaderOffset,
                kPacketsPerSender,
                kPacketSize,
                on_exit_chip ? 0u : 1u,
                static_cast<uint32_t>(handler_of.at(asic).table_addr),
                peer};
            if (requests.marker && !on_exit_chip) {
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
            args.push_back(requests.count);
            for (uint32_t r = 0; r < requests.count; ++r) {
                const uint32_t region = requests.first_region + r;
                args.insert(
                    args.end(),
                    {to.x,
                     to.y,
                     to.addr + (region * static_cast<uint32_t>(device_of.size()) + slot) * kSenderBytes,
                     requests.to_mesh.value_or(to.mesh),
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

// Whether no chip's exit table holds an open exit toward the peer.
bool exits_stopped(const Domain& d) {
    for (const auto& [_, handler] : d.handler_of) {
        for (const auto& entry : get_inter_domain_exit_table(*d.mesh, handler).entries) {
            if (entry.domain_id == d.peer && inter_domain_exit_open(entry.exit)) {
                return false;
            }
        }
    }
    return true;
}

// A cleanup toward the peer that forces exactly `cables` and confirms their drain, naming every chip's handler when
// `stop_requests`; each of `cables` is left in DRAIN toward the peer. On a domain of more than one chip the first call
// waits 3 s for the wave's markers and throws "not confirmed within"; on one chip it confirms. Then, once the sender
// work enqueued before has finished, the markers are posted (Domain::post_markers) and a second call confirms the
// wave, or on one chip the drops made after the first. Throws as Domain::post_markers, or what the second call throws.
void expect_cleaned(Domain& d, const std::vector<size_t>& cables, bool stop_requests = false) {
    const bool one_chip = d.device_of.size() == 1;
    std::vector<InterDomainPort> first;
    const auto error = error_of([&] {
        first = d.cleanup(d.peer, one_chip ? std::chrono::seconds(30) : std::chrono::seconds(3), stop_requests);
    });
    if (one_chip) {
        EXPECT_EQ(error, "");
    } else {
        EXPECT_THAT(error, HasSubstr("not confirmed within")) << "the call before any marker";
    }
    d.post_markers(cables);
    const auto second = d.cleanup(d.peer);
    EXPECT_EQ(keys(one_chip ? first : second), keys(d, cables));
    for (size_t i : cables) {
        const auto c = get_inter_domain_control(d.ports[i]);
        EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
        EXPECT_EQ(c.peer_domain_id, d.peer) << d.ports[i].node;
    }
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
    uint32_t dropped = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0);
        const uint32_t peer_slots = d.peer_end(cable)->md.vc2_receiver_channel_slots;
        log_info(tt::LogTest, "domain {}: {} packets started, peer VC2 channel {} slots", d.id, sent, peer_slots);
        ASSERT_GT(sent, 2 * peer_slots) << "too few packets to fill both ends of the cable";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);

        expect_cleaned(d, cables);

        // Packets already sent to the peer can occupy its VC2 slots without contributing to local drops.
        dropped = get_inter_domain_control(d.ports[cable]).sender_drained_packets - before.sender_drained_packets;
        EXPECT_LE(dropped, sent);
        EXPECT_GE(dropped + peer_slots, sent) << "more packets lost than the peer's VC2 channel can hold";
    }
    d.step("cleaned");

    uint32_t landed = 0;
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        landed = d.landed_when_still(0);
        expect_cleaned(d, cables);
    }
    const uint32_t from_failed = d.exchange("both-clean", landed);

    if (!d.is_failed()) {
        landed = from_failed;
        EXPECT_EQ(landed + dropped, sent) << "landed " << landed << ", dropped " << dropped;

        const auto was = d.controls();
        EXPECT_TRUE(d.cleanup(d.peer).empty());
        expect_unchanged(d, was);

        // The exit the first run opened is still open: the cleanup named no handler.
        const uint32_t late = d.start_senders(cable, 1, false, {.open_exit = false});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "senders into a router in DRAIN never finished";
        const uint32_t expected = was[cable].sender_drained_packets + late;
        const auto counted = d.control_when(d.ports[cable], [expected](const InterDomainRouterControl& c) {
            return c.sender_drained_packets == expected;
        });
        const auto moved = get_inter_domain_control(d.ports[cable]);
        EXPECT_TRUE(counted.has_value())
            << "dropped " << moved.sender_drained_packets - was[cable].sender_drained_packets << " of " << late;
        EXPECT_THAT(
            error_of([&] { d.connect_all({cable}, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_TRUE(same_block(moved, get_inter_domain_control(d.ports[cable]))) << "a refused connect changed it";

        expect_cleaned(d, {cable});
    }
    d.step("reconfirmed");

    d.clear_rx(2);
    d.step("cleared");
    d.connect_all(cables);
    d.step("reconnected");
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 2, false, {.first_region = 1});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("resent");
    landed = d.landed_at_failed("relanded", 2, 1);
    if (d.is_failed()) {
        for (uint32_t batch = 0; batch < 2; ++batch) {
            EXPECT_EQ(d.landed(batch, 0), 0u)
                << "a packet of batch " << batch << " landed after the cleanup";
        }
    } else {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

TEST(InterDomainCleanup, CleanupIdle) {
    START_OR_SKIP(d);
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
    if (!d.is_failed()) {
        for (size_t i : cables) {
            auto md = d.peer_end(i)->md;
            md.domain_id = d.unknown_domain();
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(d.ports[i], d.id, md, std::chrono::seconds(2)); }),
                HasSubstr("no peer within"));
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
            EXPECT_EQ(c.peer_domain_id, d.peer) << d.ports[i].node << ": the failed connect's peer stayed";
        }
    }
    d.step("timed-out");
    d.connect_all(cables);
    d.step("reconnected");
    d.done(cables);
}

TEST(InterDomainCleanup, CleanupUnknownPeer) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const uint32_t unknown = d.unknown_domain();
    const auto expect_untouched = [&](uint32_t peer) {
        const auto was = d.controls();
        EXPECT_TRUE(d.cleanup(peer, std::chrono::seconds(3)).empty()) << "peer " << peer;
        expect_unchanged(d, was);
    };
    expect_untouched(unknown);
    expect_untouched(d.peer);
    d.connect_all(cables);
    d.step("connected");
    expect_untouched(unknown);
    d.step("checked");
    d.done(cables);
}

TEST(InterDomainCleanup, CleanupRefusesASubmesh) {
    START_OR_SKIP(d);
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

// A cleanup and a disconnect on ports in DRAIN, never connected or disconnected gracefully at both ends, change
// nothing; the ports then connect and carry traffic.
TEST(InterDomainCleanup, CallsInDrainChangeNothing) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto expect_untouched = [&] {
        const auto was = d.controls();
        EXPECT_TRUE(d.cleanup(d.peer).empty());
        for (size_t i : cables) {
            EXPECT_EQ(error_of([&] { disconnect_inter_domain(d.ports[i], std::chrono::seconds(2)); }), "")
                << d.ports[i].node;
        }
        expect_unchanged(d, was);
    };
    expect_untouched();
    d.connect_all(cables);
    d.step("connected");
    d.disconnect_all(cables);
    d.step("disconnected");
    for (size_t i : cables) {
        const auto c = get_inter_domain_control(d.ports[i]);
        EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
        EXPECT_EQ(c.peer_domain_id, d.peer) << d.ports[i].node;
    }
    expect_untouched();
    d.clear_rx();
    d.step("cleared");

    d.connect_all(cables);
    d.step("reconnected");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("sent");
    uint32_t landed = d.landed_at_failed("landed", 0);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

// The router times the marker wait itself: the call returns once the router gives up, well before its own deadline of
// 5 s past the timeout.
TEST(InterDomainCleanup, DisconnectTimeoutNotifiesTheHost) {
    constexpr auto kTimeout = std::chrono::seconds(2);
    START_OR_SKIP(d);
    const auto cables = d.connect();
    if (!d.is_failed()) {
        for (size_t i : cables) {
            const auto start = Clock::now();
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], kTimeout); }),
                AllOf(HasSubstr("no disconnect marker from the peer"), HasSubstr("NOTIFY_HOST")));
            const auto took = Clock::now() - start;
            EXPECT_GE(took, kTimeout) << d.ports[i].node << ": the router gave up early";
            EXPECT_LT(took, kTimeout + std::chrono::seconds(1)) << d.ports[i].node << ": the router did not give up";
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::NOTIFY_HOST)
                << d.ports[i].node << ": the disconnect forced itself";
            EXPECT_THAT(
                error_of([&] { d.connect_all({i}, std::chrono::seconds(5)); }),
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
    d.connect_all(cables);
    d.step("reconnected");
    d.done(cables);
}

// The chips other than a port's exit chip confirm its drain wave: each posts the port's drain marker, and the cleanup
// waits for the counts those markers raise. Without them the cleanup throws and a connect is refused; with them for
// one cable only, the error names the others; with all, a retry confirms; one more is over the target.
TEST(InterDomainCleanup, CleanupConfirmsWithMarkers) {
    START_OR_SKIP(d);
    if (d.healthy_chips() < 2) {
        d.close();
        GTEST_SKIP() << "a domain of one chip confirms its wave with no marker";
    }
    const auto cables = d.connect();
    const size_t first = cables.front();
    if (!d.is_failed()) {
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); }), HasSubstr("not confirmed within"));
        for (size_t i : cables) {
            const auto pending = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(pending.state, InterDomainState::DRAIN) << d.ports[i].node;
            EXPECT_THAT(
                error_of([&] { d.connect_all({i}, std::chrono::seconds(5)); }),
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
        d.post_markers({first});
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, std::chrono::seconds(3)); }), HasSubstr("more than its target"));
    }
    d.step("cleaned");
    if (d.is_failed()) {
        expect_cleaned(d, cables);
    }
    d.done();
}

TEST(InterDomainCleanup, CleanupCountsPacketsFromTheFailedDomain) {
    START_OR_SKIP(d);
    if (d.failed_chips() < 2) {
        d.close();
        GTEST_SKIP() << "the failed domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.connect();
    const size_t cable = cables.front();
    InterDomainRouterControl confirmed{};
    if (!d.is_failed()) {
        expect_cleaned(d, cables);
        confirmed = get_inter_domain_control(d.ports[cable]);
    }
    d.step("cleaned");

    uint32_t sent = 0;
    if (d.is_failed()) {
        sent = d.start_senders(cable, 0);
        ASSERT_GT(sent, d.peer_end(cable)->md.vc2_receiver_channel_slots) << "too few packets to fill the peer's VC2";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the healthy domain returned credits from DRAIN";
    }
    d.step("sent");

    uint32_t received = 0;
    if (!d.is_failed()) {
        const auto moved = get_inter_domain_control(d.ports[cable]);
        received = moved.drained_packets - confirmed.drained_packets;
        EXPECT_GT(received, 0u) << "no packet of the failed domain reached the receiver";
        EXPECT_EQ(moved.sender_drained_packets, confirmed.sender_drained_packets);
        EXPECT_THAT(
            error_of([&] { d.connect_all({cable}, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        expect_cleaned(d, {cable});
    }
    const uint32_t from_healthy = d.exchange("reconfirmed", received);

    if (d.is_failed()) {
        const auto before = get_inter_domain_control(d.ports[cable]);
        expect_cleaned(d, cables);
        received = from_healthy;
        const uint32_t dropped =
            get_inter_domain_control(d.ports[cable]).sender_drained_packets - before.sender_drained_packets;
        EXPECT_EQ(received + dropped, sent) << "received " << received << ", dropped " << dropped;
    }
    d.done();
}

// The failed domain's worker, held after its first request, sends its second while the healthy end connects again:
// what reaches the healthy router then is counted there and none of it is delivered in the new session.
TEST(InterDomainCleanup, ReconnectWhileThePeerStillSends) {
    constexpr uint32_t kRequests = 2;
    START_OR_SKIP(d);
    const auto cables = d.connect(kRequests + 1);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];

    if (d.is_failed()) {
        d.start_senders(cable, 0, true, {.count = kRequests, .hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request never finished";
    }
    d.step("first-sent");

    std::future<std::string> connecting;
    uint32_t drained_before = 0;
    if (!d.is_failed()) {
        EXPECT_EQ(d.landed_when_still(0, 0), kPacketsPerSender) << "the request before the cleanup";
        expect_cleaned(d, cables);
        drained_before = get_inter_domain_control(port).drained_packets;
        connecting = std::async(
            std::launch::async, [&] { return error_of([&] { d.connect_all(cables, std::chrono::seconds(60)); }); });
        EXPECT_TRUE(
            d.control_when(port, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                .has_value())
            << port.node << ": the connect never started";
    }
    d.step("connecting");

    if (d.is_failed()) {
        d.release(cable, kRequests);
    } else {
        EXPECT_TRUE(
            d.control_when(
                 port,
                 [drained_before](const InterDomainRouterControl& c) { return c.drained_packets != drained_before; })
                .has_value())
            << port.node << ": no packet of the old session was counted while the router connects";
    }
    d.step("received");

    uint32_t dropped = 0;
    uint32_t received = 0;
    if (d.is_failed()) {
        const auto before = get_inter_domain_control(port);
        expect_cleaned(d, cables);
        dropped = get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets;
        d.connect_all(cables);
    } else {
        EXPECT_EQ(connecting.get(), "");
        received = get_inter_domain_control(port).drained_packets - drained_before;
    }
    const uint32_t from_healthy = d.exchange("reconnected", received);
    if (d.is_failed()) {
        received = from_healthy;
        EXPECT_EQ(received + dropped, kPacketsPerSender)
            << "the request sent while the peer connected: received " << received << ", dropped " << dropped;
    } else {
        EXPECT_EQ(d.landed(0, 1), 0u) << "a packet of the old session was delivered in the new one";
    }

    const uint32_t sent = d.start_senders(cable, 1, true, {.first_region = kRequests});
    EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the new batch never finished";
    d.step("sent");
    EXPECT_EQ(d.exchange("landed", d.landed_when_still(1, kRequests)), sent);
    d.done(cables);
}

TEST(InterDomainCleanup, DisconnectWaitsForTheNewSessionsPeer) {
    START_OR_SKIP(d);
    const auto cables = d.connect();
    const auto& first = d.ports[cables.front()];

    std::future<std::string> connecting;
    if (!d.is_failed()) {
        expect_cleaned(d, cables);
        connecting = std::async(
            std::launch::async, [&] { return error_of([&] { d.connect_all(cables, std::chrono::seconds(60)); }); });
        EXPECT_TRUE(d.control_when(
                         first, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                        .has_value())
            << first.node << ": the connect never started";
    }
    d.step("connecting");
    if (d.is_failed()) {
        for (size_t i : cables) {
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], std::chrono::seconds(3)); }),
                AllOf(HasSubstr("no disconnect marker from the peer"), HasSubstr("NOTIFY_HOST")));
        }
        expect_cleaned(d, cables);
        d.connect_all(cables);
    } else {
        EXPECT_EQ(connecting.get(), "");
    }
    d.step("reconnected");

    std::future<std::string> disconnecting;
    if (!d.is_failed()) {
        disconnecting = std::async(std::launch::async, [&] { return error_of([&] { d.disconnect_all(cables); }); });
        const auto c = d.control_when(first, [](const InterDomainRouterControl& now) {
            return now.state == InterDomainState::WAIT_PEER_MARKER || now.state == InterDomainState::DRAIN;
        });
        ASSERT_TRUE(c.has_value()) << first.node << ": the disconnect never started";
        EXPECT_EQ(c->state, InterDomainState::WAIT_PEER_MARKER) << first.node << ": the disconnect took an old marker";
        EXPECT_NE(disconnecting.wait_for(std::chrono::seconds(0)), std::future_status::ready)
            << "the disconnect returned while the peer still serves";
    } else {
        for (size_t i : cables) {
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::SERVICE_TRAFFIC) << d.ports[i].node;
        }
    }
    d.step("disconnecting");
    if (d.is_failed()) {
        d.disconnect_all(cables);
    } else {
        EXPECT_EQ(disconnecting.get(), "");
    }
    for (size_t i : cables) {
        EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::DRAIN) << d.ports[i].node;
    }
    d.done();
}

// Every request of the sender kernel is looked up in its exit table as it starts: while the exit is open it is
// accepted and lands; after a stop, or a cleanup that names the handlers, the next is rejected and counted, sends
// nothing, and ends the run; after the reconnect the exit opens again.
TEST(InterDomainCleanup, RequestsStopAtTheGate) {
    constexpr uint32_t kRequests = 2;
    START_OR_SKIP(d);
    const auto cables = d.connect(kRequests + 1);
    const size_t cable = cables.front();
    const auto& handler = d.handler_of.at(d.mine[cable].asic);
    if (!d.is_failed()) {
        const auto was = get_inter_domain_control(d.ports[cable]);
        d.open_exit(cable);
        const auto start = get_inter_domain_exit_table(*d.mesh, handler);
        d.start_senders(cable, 0, true, {.count = kRequests, .open_exit = false, .hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request never finished";
        auto t = get_inter_domain_exit_table(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted + 1) << "the request while the exit is open";
        EXPECT_EQ(t.rejected, start.rejected);
        stop_inter_domain_requests(*d.mesh, d.peer, d.handlers());
        d.release(cable, kRequests);
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "a rejected request did not end the run";
        t = get_inter_domain_exit_table(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted + 1) << "a request after the stop was accepted";
        EXPECT_EQ(t.rejected, start.rejected + 1) << "the stopped exit was not consulted";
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
    if (!d.is_failed()) {
        d.open_exit(cable);
        expect_cleaned(d, cables, true);
        EXPECT_TRUE(exits_stopped(d)) << "the cleanup left an exit open";
        const auto start = get_inter_domain_exit_table(*d.mesh, handler);
        d.start_senders(cable, 1, true, {.open_exit = false});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a rejected request did not end the run";
        const auto t = get_inter_domain_exit_table(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted) << "a request after the cleanup was accepted";
        EXPECT_EQ(t.rejected, start.rejected + 1);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        expect_cleaned(d, cables);
    }
    d.step("both-clean");
    d.connect_all(cables);
    d.step("reconnected");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        const auto start = get_inter_domain_exit_table(*d.mesh, handler);
        sent = d.start_senders(cable, 2, true, {.first_region = kRequests});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a request after the exit reopened never finished";
        EXPECT_EQ(get_inter_domain_exit_table(*d.mesh, handler).accepted, start.accepted + 1);
    }
    d.step("resent");
    const uint32_t landed = d.landed_at_failed("landed", 2, kRequests);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

// Packets from the exit chip cross the link with their landing still to build, so the peer's receiver checks the
// destination: a mesh id past every mesh is dropped there, its slot still credited back.
TEST(InterDomainCleanup, PeerDropsALandingOutsideTheDomain) {
    constexpr uint32_t kNoMesh = 0xFFFF;
    START_OR_SKIP(d);
    const auto cables = d.connect(1);
    const size_t cable = cables.front();
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0, true, {.to_mesh = kNoMesh});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the dropped packets' slots were never credited";
    }
    d.step("sent");
    uint32_t landed = d.landed_at_failed("landed", 0);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, 0u) << "a packet for no mesh landed";
        EXPECT_EQ(get_inter_domain_control(d.ports[cable]).state, InterDomainState::SERVICE_TRAFFIC);
        sent = d.start_senders(cable, 1, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the dropped batch never finished";
    }
    d.step("resent");
    landed = d.landed_at_failed("relanded", 1);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

// The peer's receiver drops a packet whose send type its delivery does not handle and a scatter write whose first
// chunk is longer than its payload, their slots still credited back; later traffic lands.
TEST(InterDomainCleanup, PeerDropsAMalformedPacket) {
    START_OR_SKIP(d);
    const auto cables = d.connect(1);
    const size_t cable = cables.front();
    uint32_t sent = 0;
    if (!d.is_failed()) {
        for (uint32_t malformed : {1u, 2u}) {
            d.start_senders(cable, 0, true, {.malformed = malformed});
            EXPECT_TRUE(d.finished_within(kFinishDeadline))
                << "malformed " << malformed << ": the dropped packets' slots were never credited";
        }
    }
    d.step("sent");
    uint32_t landed = d.landed_at_failed("landed", 0);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, 0u) << "a malformed packet landed";
        EXPECT_EQ(get_inter_domain_control(d.ports[cable]).state, InterDomainState::SERVICE_TRAFFIC);
        sent = d.start_senders(cable, 1, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the dropped batches never finished";
    }
    d.step("resent");
    landed = d.landed_at_failed("relanded", 1);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent);
    }
    d.done(cables);
}

// A worker on the exit chip blocked on credit, its channel full, when the peer domain fails: the cleanup credits it,
// the request it is in runs to its end with the peer still parked and is dropped where it was not sent, its next
// request is rejected, and its close is served. Once both ends reconnect, the same worker channel delivers a new batch
// whole and nothing of the old session. Several rounds in one process; in the last, the healthy domain's other chips,
// where it has them, send through forwarding channels in the same runs.
TEST(InterDomainCleanup, WorkerSurvivesACleanup) {
    constexpr uint32_t kRounds = 3;
    constexpr uint32_t kRequests = 2;             // the second is looked up after the cleanup's stop
    constexpr uint32_t kRegions = kRequests + 1;  // the blocked run's requests, then the new batch
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const std::string name = d.test;
    for (uint32_t round = 0; round < kRounds; ++round) {
        d.test = fmt::format("{}-{}", name, round);  // each round's steps are new rendezvous files
        const bool every_chip = round == kRounds - 1 && d.healthy_chips() > 1;
        const uint32_t blocked_batch = 2 * round;
        const uint32_t new_batch = 2 * round + 1;
        d.connect(kRegions);
        d.hang(cables);

        uint32_t sent = 0;
        uint32_t dropped = 0;
        if (!d.is_failed()) {
            std::map<uint64_t, InterDomainExitTable> tables;
            for (const auto& [asic, _] : d.device_of) {
                if (every_chip || asic == d.mine[cable].asic) {
                    tables[asic] = get_inter_domain_exit_table(*d.mesh, d.handler_of.at(asic));
                }
            }
            const auto before = get_inter_domain_control(port);
            sent = d.start_senders(
                       cable, blocked_batch, true, {.count = kRequests, .every_chip = every_chip, .progress = true}) /
                   kRequests;
            EXPECT_LT(d.published_when_still(cable), kPacketsPerSender) << "the parked peer took every packet";
            for (const auto& [asic, was] : tables) {
                const auto t = get_inter_domain_exit_table(*d.mesh, d.handler_of.at(asic));
                ASSERT_EQ(t.accepted, was.accepted + 1) << asic << ": the run did not stall in its first request";
                ASSERT_EQ(t.rejected, was.rejected) << asic << ": a request was rejected before the cleanup";
            }
            EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);
            EXPECT_FALSE(d.finished_within(std::chrono::seconds(0))) << "the run finished with the peer parked";

            expect_cleaned(d, cables, true);
            for (const auto& [asic, was] : tables) {
                const auto t = get_inter_domain_exit_table(*d.mesh, d.handler_of.at(asic));
                EXPECT_EQ(t.accepted, was.accepted + 1) << asic << ": the request in progress was not run";
                EXPECT_EQ(t.rejected, was.rejected + 1) << asic << ": the next request was not rejected";
            }
            const auto confirmed = get_inter_domain_control(port);
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const auto later = get_inter_domain_control(port);
            EXPECT_EQ(later.sender_drained_packets, confirmed.sender_drained_packets) << "drops after the run finished";
            EXPECT_EQ(later.drained_packets, confirmed.drained_packets);
            dropped = later.sender_drained_packets - before.sender_drained_packets;
        }
        d.step("cleaned");

        uint32_t landed = 0;
        if (d.is_failed()) {
            d.set_routers(cables, RouterCommand::RUN);
            landed = d.landed_when_still(blocked_batch);
            expect_cleaned(d, cables);
            d.clear_rx(kRegions);
        }
        const uint32_t from_failed = d.exchange("both-clean", landed);
        if (!d.is_failed()) {
            EXPECT_EQ(from_failed + dropped, sent)
                << "round " << round << ": landed " << from_failed << ", dropped " << dropped;
        }

        d.connect_all(cables);
        d.step("reconnected");
        uint32_t resent = 0;
        if (!d.is_failed()) {
            resent = d.start_senders(cable, new_batch, true, {.first_region = kRequests, .every_chip = every_chip});
            EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "round " << round << ": traffic after the reconnect";
        }
        d.step("resent");
        if (d.is_failed()) {
            landed = d.landed_when_still(new_batch, kRequests);
            for (uint32_t r = 0; r < kRequests; ++r) {
                EXPECT_EQ(d.landed(blocked_batch, r), 0u)
                    << "round " << round << " region " << r << ": a packet of the old session was delivered";
            }
        }
        const uint32_t relanded = d.exchange("relanded", landed);
        if (!d.is_failed()) {
            EXPECT_EQ(relanded, resent) << "round " << round;
        }
        d.disconnect_all(cables);
        d.step("done");
    }
    d.close();
}

// A worker on the exit chip keeps one connection open, held between its requests, through a graceful disconnect and
// reconnect at both ends, then through a disconnect the peer never answers: what it sends in NOTIFY_HOST waits, and
// once the cleanup forces the router it is dropped and counted whole and the worker's close is served. Its requests
// before land; after both ends reconnect, a new run on the same channel lands whole.
TEST(InterDomainCleanup, WorkerKeepsItsConnection) {
    constexpr uint32_t kRequests = 3;
    START_OR_SKIP(d);
    const auto cables = d.connect(kRequests);
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    if (!d.is_failed()) {
        d.start_senders(cable, 0, true, {.count = kRequests, .hold = true});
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
        EXPECT_THAT(
            error_of([&] { disconnect_inter_domain(port, std::chrono::seconds(2)); }),
            AllOf(HasSubstr("no disconnect marker from the peer"), HasSubstr("NOTIFY_HOST")));
        const auto before = get_inter_domain_control(port);
        d.release(cable, kRequests);
        EXPECT_FALSE(d.finished_within(kSettle)) << "a send was served in NOTIFY_HOST";
        EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST);
        expect_cleaned(d, cables);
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
    d.step("cleaned");
    if (d.is_failed()) {
        EXPECT_EQ(d.landed(0, 2), 0u) << "a packet sent in NOTIFY_HOST was delivered";
        expect_cleaned(d, cables);
    }
    d.step("both-clean");
    d.connect_all(cables);
    d.step("connected-again");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 1, true, {.first_region = 2});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a run after the cleanup never finished";
    }
    d.step("resent");
    landed = d.landed_at_failed("relanded", 1, 2);
    if (!d.is_failed()) {
        EXPECT_EQ(landed, sent) << "the run after the cleanup";
    }
    d.done(cables);
}

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_cleanup_test
