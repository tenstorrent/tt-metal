// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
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
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tests/tt_metal/tt_fabric/common/fabric_command_interface.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

// Each process owns one domain. The hosts coordinate through TT_INTER_DOMAIN_DIR so the test can pause
// fabric traffic independently of peer coordination.
namespace tt::tt_fabric::inter_domain_cleanup_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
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

// A worker channel's words on its router (Domain::worker_channel).
struct WorkerChannelWords {
    uint32_t read_counter = 0;   // slots credited to its workers so far
    uint32_t write_counter = 0;  // the producer cursor's packet count, as the last worker to close left it
    uint32_t semaphore = 0;      // the connection semaphore
    uint32_t slots = 0;
};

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
};

class Domain {
public:
    uint32_t id = 0, peer = 0, failed = 0;
    fs::path dir;
    std::string test;
    uint32_t order = 0;   // tests this process started before this one
    std::string reached;  // the last step this process wrote
    std::string raised;   // what step or open threw
    bool fabric_on = false;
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

    Domain() = default;
    Domain(const Domain&) = delete;
    Domain& operator=(const Domain&) = delete;

    // However the test body ends (its end, a fatal assertion, an exception, a skip), the domain is closed, and a body
    // that ended early tells the peer so (`left`), naming its last step and why.
    ~Domain() {
        if (test.empty()) {
            return;
        }
        if (std::uncaught_exceptions() > 0 || ::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) {
            const auto why = fmt::format("domain {} left {} after step '{}': {}", id, test, reached, why_left());
            log_error(tt::LogTest, "{}", why);
            try {
                put(file(id, "left"), why);
            } catch (const std::exception& e) {
                ADD_FAILURE() << "domain " << id << ": could not tell the peer: " << e.what();
            }
        }
        try {
            close();
        } catch (const std::exception& e) {
            exit_invocation(fmt::format("closing the domain threw: {}", e.what()));
        }
    }

    bool is_failed() const { return id == failed; }

    // Include the test's order and name because rendezvous files persist across tests and repeats in the same run.
    fs::path file(uint32_t domain, const std::string& what) const {
        return dir / fmt::format("d{}.{}.{}.{}", domain, order, test, what);
    }
    fs::path exit_file(uint32_t domain) const { return dir / fmt::format("d{}.exit", domain); }

    static void put(const fs::path& out, const std::string& text) {
        const fs::path tmp = out.string() + ".tmp";
        std::ofstream(tmp) << text;
        fs::rename(tmp, out);
    }

    [[noreturn]] void raise(const std::string& what) {
        raised = what;
        throw std::runtime_error(what);
    }

    // Both processes must use the same unique step name. Throws once the peer has left this test or exited, without
    // writing the step, or after kStepTimeout.
    void step(const std::string& what, const std::string& text = "") {
        log_info(tt::LogTest, "domain {}: {}", id, what);
        put(file(id, what), text);
        reached = what;
        const fs::path in = file(peer, what);
        const auto deadline = Clock::now() + kStepTimeout;
        while (!fs::exists(in)) {
            for (const auto& gone : {file(peer, "left"), exit_file(peer)}) {
                // a peer writes its steps before it leaves
                if (fs::exists(gone) && !fs::exists(in)) {
                    std::ifstream f(gone);
                    raise(fmt::format(
                        "domain {}: {}",
                        id,
                        std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>())));
                }
            }
            if (Clock::now() > deadline) {
                raise(fmt::format("domain {}: domain {} never reached {}", id, peer, what));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    std::string peer_text(const std::string& what) const {
        std::ifstream in(file(peer, what));
        return {std::istreambuf_iterator<char>(in), {}};
    }

    // Throws, after the start step and before the peer can act, when the board is not at the baseline a fresh open
    // leaves (leftovers).
    void open() {
        SetFabricConfig(FabricConfig::FABRIC_2D);
        fabric_on = true;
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
        // before "meta": past it the peer can connect, and its router then writes into this one's control block
        if (const auto dirt = leftovers(); !dirt.empty()) {
            raise(fmt::format("domain {}: the board was not clean at the start of {}:{}", id, test, dirt));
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

    // A fresh open's baseline, what it leaves however the last test ended: router firmware reloaded, each router's
    // control block zeroed before it starts (configure_fabric_cores) and then DRAIN as its state, RUN as each router's
    // command so no router stays paused (ControlPlane::write_routing_info_to_devices), sender-channel bookkeeping
    // zeroed, and each exit table zeroed by open. Worker L1 outside the exit tables keeps its contents: a test clears
    // the regions it reads (clear_rx; start_senders zeroes the hooks it uses). Returns each departure from that
    // baseline, empty when there is none.
    std::string leftovers() const {
        if (ports.empty()) {
            return "";  // the test skips; without inter-domain fabric the exit tables cannot be read
        }
        InterDomainRouterControl fresh{};
        fresh.state = InterDomainState::DRAIN;
        std::string out;
        for (const auto& port : ports) {
            const auto c = control_when(
                               port,
                               [](const InterDomainRouterControl& now) { return now.state == InterDomainState::DRAIN; },
                               std::chrono::seconds(5))
                               .value_or(get_inter_domain_control(port));
            if (std::memcmp(&c, &fresh, sizeof(c)) != 0) {
                out += fmt::format(
                    "\n  {} eth channel {}: state {}, command {:#x} ack {:#x}, domains {} {}, connects {} failed {}, "
                    "drained {} {} confirmed {} {}, wave {}/{} recorded {}, peer marker {} flag {:#x}, split {}, "
                    "disconnect timeout {} (fresh: state DRAIN, every other word 0)",
                    port.node,
                    port.eth_chan,
                    static_cast<uint32_t>(c.state),
                    c.command,
                    c.command_ack,
                    c.local_domain_id,
                    c.peer_domain_id,
                    c.connects,
                    c.connect_failures,
                    c.drained_packets,
                    c.sender_drained_packets,
                    c.confirmed_drained_packets,
                    c.confirmed_sender_drained_packets,
                    c.marker_count,
                    c.marker_target,
                    c.wave_drops_recorded,
                    c.peer_marker,
                    c.peer_flag,
                    c.split_enabled,
                    c.disconnect_timeout_ms);
            }
        }
        for (const auto& [asic, handler] : handler_of) {
            const auto t = get_inter_domain_exit_table(*mesh, handler);
            const InterDomainExitTable zero{};
            if (std::memcmp(&t, &zero, sizeof(t)) != 0) {
                out += fmt::format(
                    "\n  chip {} exit table: accepted {}, rejected {}, first entry domain {} exit {:#x} (fresh: all 0)",
                    asic,
                    t.accepted,
                    t.rejected,
                    t.entries[0].domain_id,
                    t.entries[0].exit);
            }
        }
        return out;
    }

    // Closing a mesh can block on outstanding work. Work still enqueued is first unblocked (unblock_work); work that
    // still does not finish ends the process (exit_invocation). Safe to call again once closed.
    void close() {
        if (finish.valid() && !finished_within(std::chrono::seconds(0))) {
            unblock_work();
            if (!finished_within(kFinishDeadline)) {
                exit_invocation(
                    "enqueued work never finished, with its holds released and this domain's routers resumed and "
                    "forced to DRAIN, so the mesh device cannot be closed");
            }
        }
        if (mesh) {
            mesh->close();
            mesh.reset();
        }
        if (fabric_on) {
            SetFabricConfig(FabricConfig::DISABLED);
            fabric_on = false;
        }
    }

    // What lets a test's enqueued work end once the test has: every sender's holds released, this domain's routers
    // resumed, and the cleanup toward the peer, which drops what they hold and stops new requests. A cleanup error is
    // reported as a test failure.
    void unblock_work() {
        log_error(tt::LogTest, "domain {}: {}: enqueued work has not finished; unblocking it to close", id, test);
        for (const auto& [asic, dev] : device_of) {
            std::vector<uint32_t> all{std::numeric_limits<uint32_t>::max()};
            tt::tt_metal::detail::WriteToDeviceL1(
                dev, kTxCore, dev->allocator()->get_base_allocator_addr(HalMemType::L1) + kHoldOffset + 4, all);
        }
        FabricCommandInterface routers(MetalContext::instance().get_control_plane());
        for (const auto& port : ports) {
            routers.issue_command_to_router(port.node, port.eth_chan, RouterCommand::RUN);
        }
        try {
            cleanup(peer, true, std::chrono::seconds(30), std::chrono::milliseconds(0), true);
        } catch (const std::exception& e) {
            ADD_FAILURE() << "domain " << id << ": the cleanup that unblocks enqueued work threw: " << e.what();
        }
    }

    // Ends the process: the tests after this one in the invocation do not run. The peer learns it at its next step.
    [[noreturn]] void exit_invocation(const std::string& why) const {
        const auto message = fmt::format(
            "domain {} exited in {} after step '{}': {}; the tests after it in this invocation do not run",
            id,
            test,
            reached,
            why);
        log_error(tt::LogTest, "{}", message);
        try {
            put(exit_file(id), message);
        } catch (const std::exception& e) {
            log_error(tt::LogTest, "domain {}: could not tell the peer: {}", id, e.what());
        }
        std::fflush(nullptr);
        std::_Exit(1);
    }

    // Why the body ended early: what step or open threw, another exception, else the test's first fatal failure or
    // skip.
    std::string why_left() const {
        if (!raised.empty()) {
            return raised;
        }
        if (std::uncaught_exceptions() == 0) {
            const auto* result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
            for (int i = 0; i < result->total_part_count(); ++i) {
                const auto& part = result->GetTestPartResult(i);
                if (part.fatally_failed() || part.skipped()) {
                    return part.summary();
                }
            }
        }
        return "an exception, whose message follows in this domain's log";
    }

    std::optional<PortRecord> peer_end(size_t i) const {
        for (const auto& q : theirs) {
            if (q.asic == mine[i].peer_asic && q.chan == mine[i].peer_chan) {
                return q;
            }
        }
        return std::nullopt;
    }

    std::vector<uint64_t> peer_chips() const {
        std::vector<uint64_t> out;
        for (const auto& r : peer_rx) {
            out.push_back(r.asic);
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

    void connect_all(const std::vector<size_t>& cables) const {
        for (size_t i : cables) {
            connect_inter_domain(ports[i], id, peer_end(i)->md);
            ASSERT_EQ(get_inter_domain_control(ports[i]).state, InterDomainState::SERVICE_TRAFFIC);
        }
    }

    tt_cxy_pair router_core(const InterDomainPort& port) const {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const ChipId chip = control_plane.get_physical_chip_id_from_fabric_node_id(port.node);
        return tt_cxy_pair(chip, MetalContext::instance().get_cluster().get_virtual_eth_core_from_channel(chip, port.eth_chan));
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

    void write_control(const InterDomainPort& port, size_t offset, uint32_t value) const {
        const auto addr = MetalContext::instance()
                              .get_control_plane()
                              .get_fabric_context()
                              .get_builder_context()
                              .get_fabric_router_config()
                              .inter_domain_ctrl_address;
        const auto core = router_core(port);
        auto& cluster = MetalContext::instance().get_cluster();
        cluster.write_core(&value, sizeof(value), core, addr + offset);
        cluster.l1_barrier(core.chip, {CoreCoord(core.x, core.y)});
    }

    // Inject a request without a waiting host to model a caller that leaves the transaction outstanding.
    uint32_t request(const InterDomainPort& port, InterDomainCommand command) const {
        const uint32_t word = next_inter_domain_request(get_inter_domain_control(port).command, command);
        write_control(port, offsetof(InterDomainRouterControl, command), word);
        return word;
    }

    template <typename Done>
    std::optional<InterDomainRouterControl> control_when(
        const InterDomainPort& port, Done done, std::chrono::seconds within = kFinishDeadline) const {
        const auto deadline = Clock::now() + within;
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

    void supply_markers(
        const InterDomainPort& port, std::chrono::milliseconds within, std::chrono::milliseconds delay) const {
        std::this_thread::sleep_for(delay);
        const auto deadline = Clock::now() + within;
        while (Clock::now() < deadline) {
            const auto c = get_inter_domain_control(port);
            if (c.marker_target != 0 && c.marker_count < c.marker_target) {
                write_control(port, offsetof(InterDomainRouterControl, marker_count), c.marker_target);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // Fault injection covers the padded block. Only configured channels have meaningful counts.
    std::vector<uint32_t> peer_fed_completions(const InterDomainPort& port, std::optional<uint32_t> value) const {
        const auto& config = MetalContext::instance()
                                 .get_control_plane()
                                 .get_fabric_context()
                                 .get_builder_context()
                                 .get_fabric_router_config();
        const uint64_t addr = config.to_sender_channel_remote_completion_counters_base_addr;
        const auto bytes = static_cast<uint32_t>(addr - config.to_sender_channel_remote_ack_counters_base_addr);
        const auto core = router_core(port);
        auto& cluster = MetalContext::instance().get_cluster();
        std::vector<uint32_t> words(bytes / sizeof(uint32_t), value.value_or(0));
        if (value) {
            cluster.write_core(words.data(), bytes, core, addr);
            cluster.l1_barrier(core.chip, {CoreCoord(core.x, core.y)});
        }
        cluster.read_core(words, bytes, core, addr);
        if (config.num_used_sender_channels > words.size()) {
            throw std::runtime_error(fmt::format(
                "{} sender channels do not fit the {}-word counter array",
                config.num_used_sender_channels,
                words.size()));
        }
        words.resize(config.num_used_sender_channels);
        return words;
    }

    // Mock markers stand in for contributions from the other chips. Disable them to test incomplete drains.
    std::vector<InterDomainPort> cleanup(
        uint32_t failed_peer,
        bool mock_markers = true,
        std::chrono::milliseconds timeout = std::chrono::seconds(30),
        std::chrono::milliseconds marker_delay = std::chrono::milliseconds(0),
        bool stop_requests = false) const {
        std::vector<std::thread> mockers;
        if (mock_markers && device_of.size() > 1) {
            for (const auto& port : ports) {
                mockers.emplace_back(
                    [this, port, marker_delay] { supply_markers(port, std::chrono::seconds(10), marker_delay); });
            }
        }
        std::vector<InterDomainPort> out;
        std::exception_ptr error;
        try {
            const auto stopped = stop_requests ? handlers() : std::vector<InterDomainRequestHandler>{};
            out = force_disconnect_inter_domain_peer(*mesh, failed_peer, timeout, stopped);
        } catch (...) {
            error = std::current_exception();
        }
        for (auto& t : mockers) {
            t.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
        return out;
    }

    std::vector<InterDomainRequestHandler> handlers() const {
        std::vector<InterDomainRequestHandler> out;
        for (const auto& [_, handler] : handler_of) {
            out.push_back(handler);
        }
        return out;
    }

    // Opens `cable`'s port as the exit toward the peer in every chip's exit table: through set_inter_domain_exit while
    // its router is in service with no unfinished request, otherwise by storing the entry directly, as a sender into a
    // router that is not in service needs.
    void open_exit(size_t cable) const {
        const auto& port = ports[cable];
        const auto c = get_inter_domain_control(port);
        if (c.state == InterDomainState::SERVICE_TRAFFIC && !inter_domain_request_pending(c.command, c.command_ack)) {
            set_inter_domain_exit(port, handlers());
            return;
        }
        const uint32_t action =
            1u << MetalContext::instance().get_control_plane().routing_direction_to_eth_direction(port.direction);
        const uint32_t exit = inter_domain_exit_word(*port.node.mesh_id, port.node.chip_id, action);
        std::vector<uint32_t> entry{peer, exit};
        for (const auto& [asic, handler] : handler_of) {
            tt::tt_metal::detail::WriteToDeviceL1(
                device_of.at(asic), kTxCore, static_cast<uint32_t>(handler.table_addr), entry);
        }
    }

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
                    .defines = {{"FABRIC_2D", "1"}}});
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

    // `words` 32-bit words at `offset` past the L1 base of the sender core on `cable`'s exit chip.
    std::vector<uint32_t> exit_chip_sender_words(size_t cable, uint32_t offset, uint32_t words) const {
        IDevice* dev = device_of.at(mine[cable].asic);
        std::vector<uint32_t> got;
        tt::tt_metal::detail::ReadFromDeviceL1(
            dev, kTxCore, dev->allocator()->get_base_allocator_addr(HalMemType::L1) + offset, words * 4, got);
        return got;
    }

    // Requests::progress: the data packets the run on `cable`'s exit chip has published, once the count has not
    // changed for 250 ms.
    uint32_t published_when_still(size_t cable) const {
        uint32_t n = exit_chip_sender_words(cable, kProgressOffset, 1)[0];
        for (int still = 0; still < 5;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint32_t m = exit_chip_sender_words(cable, kProgressOffset, 1)[0];
            still = m == n ? still + 1 : 0;
            n = m;
        }
        return n;
    }

    // Requests::hold: whether the run on `cable`'s exit chip reached its hold `n` (from 1) within kFinishDeadline.
    bool held(size_t cable, uint32_t n) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        while (exit_chip_sender_words(cable, kHoldOffset, 1)[0] < n) {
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

    // `cable`'s worker channel (sender channel 0) on its router, read word by word while the router runs.
    WorkerChannelWords worker_channel(size_t cable) const {
        const auto& port = ports[cable];
        const auto info =
            MetalContext::instance().get_control_plane().get_router_connection_info(port.node, port.eth_chan, 0);
        const auto core = router_core(port);
        const auto& cluster = MetalContext::instance().get_cluster();
        const auto word = [&](uint64_t addr) {
            uint32_t value = 0;
            cluster.read_core(&value, sizeof(value), core, addr);
            return value;
        };
        return WorkerChannelWords{
            word(info.edm_worker_location_info_addr + offsetof(EDMChannelWorkerLocationInfo, edm_read_counter)),
            word(info.buffer_index_semaphore_id + offsetof(SenderChannelProducerCursor, write_counter)),
            word(info.edm_connection_handshake_addr),
            info.num_buffers_per_channel};
    }

    // `cable`'s worker channel once no worker holds it open and every slot its workers published is credited back
    // (write_counter == read_counter); nullopt if that does not happen within kFinishDeadline.
    std::optional<WorkerChannelWords> settled_worker_channel(size_t cable) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        while (true) {
            const auto w = worker_channel(cable);
            if (w.semaphore == connection_interface::unused_connection_value && w.write_counter == w.read_counter) {
                return w;
            }
            if (Clock::now() > deadline) {
                return std::nullopt;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // Whole packets of `batch` from each of `from` in its slot of `region` (Requests).
    uint32_t landed(const std::vector<uint64_t>& from, uint32_t batch, uint32_t region = 0) const {
        const RxRecord& rx = my_rx.front();
        uint32_t n = 0;
        for (size_t slot = 0; slot < from.size(); ++slot) {
            std::vector<uint32_t> got;
            tt::tt_metal::detail::ReadFromDeviceL1(
                device_of.at(rx.asic),
                kRxCore,
                rx.addr + (region * from.size() + slot) * kSenderBytes,
                kSenderBytes,
                got);
            for (uint32_t p = 0; p < kPacketsPerSender; ++p) {
                bool whole = true;
                for (uint32_t w = p * kPacketSize / 4; w < (p + 1) * kPacketSize / 4; ++w) {
                    whole = whole && got[w] == pattern(peer, from[slot], batch, w);
                }
                n += whole;
            }
        }
        return n;
    }

    void clear_rx(uint32_t regions = 1) const {
        const RxRecord& rx = my_rx.front();
        std::vector<uint32_t> zeros(kSenderBytes / 4 * peer_rx.size() * regions, 0);
        tt::tt_metal::detail::WriteToDeviceL1(device_of.at(rx.asic), kRxCore, rx.addr, zeros);
    }

    uint32_t landed_when_still(const std::vector<uint64_t>& from, uint32_t batch, uint32_t region = 0) const {
        uint32_t n = landed(from, batch, region);
        for (int still = 0; still < 5;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint32_t m = landed(from, batch, region);
            still = m == n ? still + 1 : 0;
            n = m;
        }
        return n;
    }
};

// False without a peer process. Otherwise meets the peer at this test before either opens its domain, so the peer's
// previous test has closed its domain, whenever it ended; throws when the peer has exited.
bool start(Domain& d) {
    static uint32_t started = 0;
    const auto id = env_u32("TT_INTER_DOMAIN_ID");
    const auto peer = env_u32("TT_INTER_DOMAIN_PEER_ID");
    const char* dir = std::getenv("TT_INTER_DOMAIN_DIR");
    if (!id || !peer || dir == nullptr) {
        return false;
    }
    d.id = *id;
    d.peer = *peer;
    d.failed = env_u32("TT_INTER_DOMAIN_FAILED_ID").value_or(std::max(*id, *peer));
    d.dir = dir;
    d.order = started++;
    d.test = ::testing::UnitTest::GetInstance()->current_test_info()->name();
    d.step("start");
    return true;
}

#define START_OR_SKIP(d)                                                        \
    Domain d;                                                                   \
    if (!start(d)) {                                                            \
        GTEST_SKIP() << "needs a peer process: see run_inter_domain_sanity.sh"; \
    }                                                                           \
    d.open();                                                                   \
    if (!d.single_process || d.mine.empty()) {                                  \
        d.close();                                                              \
        GTEST_SKIP() << "needs one process per domain with a router";           \
    }

bool same_block(const InterDomainRouterControl& a, const InterDomainRouterControl& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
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

void expect_confirmed(const Domain& d, const std::vector<size_t>& cables) {
    for (size_t i : cables) {
        const auto c = get_inter_domain_control(d.ports[i]);
        EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
        EXPECT_EQ(c.peer_domain_id, d.peer) << d.ports[i].node;
        EXPECT_EQ(c.marker_target, d.device_of.size()) << d.ports[i].node << ": one count per chip";
        EXPECT_EQ(c.marker_count, c.marker_target) << d.ports[i].node << ": drain not confirmed";
        EXPECT_EQ(c.confirmed_sender_drained_packets, c.sender_drained_packets) << d.ports[i].node;
        EXPECT_EQ(c.confirmed_drained_packets, c.drained_packets) << d.ports[i].node;
    }
}

TEST(InterDomainCleanup, CleanupAfterReceiverHang) {
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx();
    d.step("connected");

    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");

    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0);
        const uint32_t peer_slots = d.peer_end(cable)->md.vc2_receiver_channel_slots;
        log_info(tt::LogTest, "domain {}: {} packets started, peer VC2 channel {} slots", d.id, sent, peer_slots);
        ASSERT_GT(sent, 2 * peer_slots) << "too few packets to fill both ends of the cable";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);

        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the senders' work never finished after the cleanup";

        // Packets already sent to the peer can occupy its VC2 slots without contributing to local drops.
        const uint32_t dropped = get_inter_domain_control(d.ports[cable]).sender_drained_packets -
                                 before.sender_drained_packets;
        EXPECT_LE(dropped, sent);
        EXPECT_GE(dropped + peer_slots, sent) << "more packets lost than the peer's VC2 channel can hold";
    }
    d.step("cleaned");

    uint32_t landed = 0;
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        landed = d.landed_when_still(peer_chips, 0);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("both-clean", std::to_string(landed));

    if (!d.is_failed()) {
        landed = std::stoul(d.peer_text("both-clean"));
        const auto c = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(landed + c.sender_drained_packets, sent)
            << "landed " << landed << ", dropped " << c.sender_drained_packets;

        std::vector<InterDomainRouterControl> was;
        for (const auto& port : d.ports) {
            was.push_back(get_inter_domain_control(port));
        }
        EXPECT_TRUE(d.cleanup(d.peer).empty());
        for (size_t i = 0; i < d.ports.size(); ++i) {
            EXPECT_TRUE(same_block(was[i], get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
        }

        const uint32_t late = d.start_senders(cable, 1);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "senders into a router in DRAIN never finished";
        const auto moved = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(moved.sender_drained_packets, was[cable].sender_drained_packets + late);
        EXPECT_THAT(
            error_of(
                [&] { connect_inter_domain(d.ports[cable], d.id, d.peer_end(cable)->md, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_TRUE(same_block(moved, get_inter_domain_control(d.ports[cable]))) << "a refused connect changed it";

        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, {cable}));
        expect_confirmed(d, cables);
    }
    d.step("reconfirmed");

    d.clear_rx();
    d.step("cleared");
    d.connect_all(cables);
    for (size_t i : cables) {
        EXPECT_EQ(get_inter_domain_control(d.ports[i]).marker_target, 0u) << "a successful connect clears the wave";
    }
    d.step("reconnected");
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 2);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("resent");
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 2);
    }
    d.step("relanded", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("relanded")), sent);
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, ReconnectAfterStaleCredit) {
    constexpr uint32_t kStaleCount = 8;
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("both-clean");

    if (!d.is_failed()) {
        for (const uint32_t w : d.peer_fed_completions(d.ports[cable], kStaleCount)) {
            ASSERT_EQ(w, kStaleCount) << "the stale count did not stick";
        }
    }
    d.clear_rx();
    d.step("stale");
    d.connect_all(cables);
    if (!d.is_failed()) {
        for (const uint32_t w : d.peer_fed_completions(d.ports[cable], std::nullopt)) {
            EXPECT_EQ(w, 0u) << "the connect left a count";
        }
    }
    d.step("reconnected");

    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("parked");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0);
        ASSERT_GT(sent, d.peer_end(cable)->md.vc2_receiver_channel_slots + kStaleCount);
        EXPECT_FALSE(d.finished_within(kSettle)) << "the parked peer took every packet";
    }
    d.step("sent");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
    }
    d.step("resumed");
    if (!d.is_failed()) {
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("finished");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0);
    }
    d.step("landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("landed")), sent);
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// The peer must stay paused during injection because its credit frames replace the entire counter block.
void sender_ignores_credit_count(bool from_exit_chip, uint32_t count) {
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (!from_exit_chip && healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx();
    d.step("connected");

    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0, from_exit_chip);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the first batch never finished";
    }
    d.step("sent");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0);
        d.clear_rx();
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("parked", std::to_string(landed));
    if (!d.is_failed()) {
        ASSERT_EQ(std::stoul(d.peer_text("parked")), sent) << "the first batch did not land whole";
        sent = d.start_senders(cable, 1, from_exit_chip);
        EXPECT_FALSE(d.finished_within(kSettle)) << "the parked peer took every packet";
        for (const uint32_t w : d.peer_fed_completions(d.ports[cable], count)) {
            ASSERT_EQ(w, count) << "the written count did not stick";
        }
        std::this_thread::sleep_for(kSettle);
    }
    d.step("written");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
    }
    d.step("resumed");
    if (!d.is_failed()) {
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the second batch never finished";
    }
    d.step("finished");
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 1);
    }
    d.step("landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("landed")), sent);
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// Keep the injected count above the batch size and positive under either signed or unsigned comparison.
constexpr uint32_t kHigherCount = 1u << 20;

TEST(InterDomainCleanup, SenderIgnoresLowerCreditCount) { sender_ignores_credit_count(false, 0); }

TEST(InterDomainCleanup, WorkerSenderIgnoresLowerCreditCount) { sender_ignores_credit_count(true, 0); }

TEST(InterDomainCleanup, SenderIgnoresHigherCreditCount) { sender_ignores_credit_count(false, kHigherCount); }

TEST(InterDomainCleanup, WorkerSenderIgnoresHigherCreditCount) { sender_ignores_credit_count(true, kHigherCount); }

TEST(InterDomainCleanup, CleanupIdle) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        std::vector<InterDomainRouterControl> was;
        for (size_t i : cables) {
            was.push_back(get_inter_domain_control(d.ports[i]));
        }
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        for (size_t k = 0; k < cables.size(); ++k) {
            const auto c = get_inter_domain_control(d.ports[cables[k]]);
            EXPECT_EQ(c.sender_drained_packets, was[k].sender_drained_packets);
            EXPECT_EQ(c.drained_packets, was[k].drained_packets);
        }
        const auto& port = d.ports[cables.front()];
        const auto confirmed = get_inter_domain_control(port);
        EXPECT_THAT(
            error_of(
                [&] { connect_inter_domain(port, d.id, d.peer_end(cables.front())->md, std::chrono::seconds(2)); }),
            HasSubstr("no peer within"));
        const auto failed_connect = get_inter_domain_control(port);
        EXPECT_EQ(failed_connect.state, InterDomainState::DRAIN);
        EXPECT_EQ(failed_connect.marker_target, confirmed.marker_target) << "a failed connect cleared the wave";
        EXPECT_EQ(failed_connect.marker_count, confirmed.marker_count) << "a failed connect cleared the wave";
        d.write_control(port, offsetof(InterDomainRouterControl, marker_count), confirmed.marker_target + 1);
        EXPECT_THAT(error_of([&] { d.cleanup(d.peer, false); }), HasSubstr("more than its target"));
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupUnknownPeer) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    uint32_t unknown = 255;
    while (unknown == d.id || unknown == d.peer) {
        --unknown;
    }
    const auto expect_untouched = [&](uint32_t peer) {
        std::vector<InterDomainRouterControl> was;
        for (const auto& port : d.ports) {
            was.push_back(get_inter_domain_control(port));
        }
        EXPECT_TRUE(d.cleanup(peer, false, std::chrono::seconds(3)).empty()) << "peer " << peer;
        for (size_t i = 0; i < d.ports.size(); ++i) {
            EXPECT_TRUE(same_block(was[i], get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
        }
    };
    expect_untouched(unknown);
    expect_untouched(d.peer);
    d.connect_all(cables);
    d.step("connected");
    expect_untouched(unknown);
    d.step("checked");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupRefusesASubmesh) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    std::vector<InterDomainRouterControl> was;
    for (const auto& port : d.ports) {
        was.push_back(get_inter_domain_control(port));
    }
    const auto submesh =
        d.mesh->create_submesh(distributed::MeshShape(ttsl::SmallVector<uint32_t>(d.mesh->shape().dims(), 1)));
    EXPECT_THAT(
        error_of([&] { force_disconnect_inter_domain_peer(*submesh, d.peer); }),
        HasSubstr("needs a root mesh device, not a submesh"));
    for (size_t i = 0; i < d.ports.size(); ++i) {
        EXPECT_TRUE(same_block(was[i], get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
    }
    d.step("checked");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupAfterHealthyDisconnect) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("disconnected");
    std::vector<InterDomainRouterControl> was;
    for (const auto& port : d.ports) {
        was.push_back(get_inter_domain_control(port));
    }
    for (size_t i : cables) {
        EXPECT_EQ(was[i].state, InterDomainState::DRAIN);
        EXPECT_EQ(was[i].peer_domain_id, d.peer);
    }
    EXPECT_TRUE(d.cleanup(d.peer).empty());
    for (size_t i = 0; i < d.ports.size(); ++i) {
        EXPECT_TRUE(same_block(was[i], get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupAfterHealthyDisconnectTimesOut) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], std::chrono::seconds(2)); }),
                HasSubstr("NOTIFY_HOST"));
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.state, InterDomainState::NOTIFY_HOST) << d.ports[i].node << ": the disconnect forced itself";
            EXPECT_FALSE(inter_domain_request_pending(c.command, c.command_ack)) << d.ports[i].node;
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(d.ports[i], d.id, d.peer_end(i)->md, std::chrono::seconds(5)); }),
                HasSubstr("NOTIFY_HOST, not DRAIN"));
        }
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        d.cleanup(d.peer);
        for (size_t i : cables) {
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::DRAIN);
        }
    }
    d.step("done");
    d.close();
}

// The router times the marker wait itself: the call returns once the router gives up, well before its own deadline of
// 5 s past the timeout.
TEST(InterDomainCleanup, DisconnectTimeoutNotifiesTheHost) {
    constexpr auto kTimeout = std::chrono::seconds(2);
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            const auto start = Clock::now();
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], kTimeout); }),
                HasSubstr("no disconnect marker from the peer"));
            const auto took = Clock::now() - start;
            EXPECT_GE(took, kTimeout) << d.ports[i].node << ": the router gave up early";
            EXPECT_LT(took, kTimeout + std::chrono::seconds(1)) << d.ports[i].node << ": the router did not give up";
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.state, InterDomainState::NOTIFY_HOST) << d.ports[i].node;
            EXPECT_FALSE(inter_domain_request_pending(c.command, c.command_ack))
                << d.ports[i].node << ": the disconnect was not finished";
        }
    }
    d.step("timed-out");
    // The healthy router's marker landed while this one was parked, so this disconnect completes and sends a marker
    // the healthy router no longer waits for.
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        for (size_t i : cables) {
            disconnect_inter_domain(d.ports[i]);
        }
    }
    d.step("late-marker");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            const auto& port = d.ports[i];
            const auto c =
                d.control_when(port, [](const InterDomainRouterControl& now) { return now.peer_marker != 0; });
            ASSERT_TRUE(c.has_value()) << port.node << ": the late marker never landed";
            EXPECT_EQ(c->state, InterDomainState::NOTIFY_HOST) << port.node << ": a late marker moved the router";
            const uint32_t word = d.request(port, InterDomainCommand::CONNECT);
            const auto connect =
                d.control_when(port, [word](const InterDomainRouterControl& now) { return now.command_ack == word; });
            ASSERT_TRUE(connect.has_value()) << port.node << ": a CONNECT in NOTIFY_HOST was never finished";
            EXPECT_EQ(connect->state, InterDomainState::NOTIFY_HOST) << port.node << ": a CONNECT moved the router";
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(port, kTimeout); }),
                HasSubstr("no disconnect marker from the peer"));
            EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST) << port.node;
        }
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    d.connect_all(cables);
    d.step("reconnected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// The cleanup stops new requests toward the failed domain before it forces a router: a request after it is rejected
// and sends nothing, so the confirmed drop counts stay and the next connect is accepted.
TEST(InterDomainCleanup, CleanupStopsNewRequests) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    d.connect_all(cables);
    d.step("connected");
    if (!d.is_failed()) {
        d.start_senders(cable, 0, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the first batch never finished";
    }
    d.step("sent");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        const auto& handler = d.handler_of.at(d.mine[cable].asic);
        EXPECT_EQ(
            keys(d.cleanup(d.peer, true, std::chrono::seconds(30), std::chrono::milliseconds(0), true)),
            keys(d, cables));
        expect_confirmed(d, cables);
        EXPECT_TRUE(exits_stopped(d)) << "the cleanup left an exit open";
        const auto start = get_inter_domain_exit_table(*d.mesh, handler);
        d.start_senders(cable, 1, true, {.open_exit = false});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a rejected request did not end the run";
        const auto t = get_inter_domain_exit_table(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted) << "a request after the cleanup was accepted";
        EXPECT_EQ(t.rejected, start.rejected + 1);
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("both-clean");
    d.connect_all(cables);
    d.step("reconnected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupStopsAtAStuckRouter) {
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    const auto cables = d.cables();
    if (healthy_chips < 2 || cables.size() < 2) {
        d.close();
        GTEST_SKIP() << "needs a domain of more than one chip and more than one cable";
    }
    d.connect_all(cables);
    d.step("connected");
    if (!d.is_failed()) {
        const size_t stuck = *std::min_element(cables.begin(), cables.end());
        d.open_exit(cables.front());
        d.set_routers({stuck}, RouterCommand::PAUSE);
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, false, std::chrono::seconds(3), std::chrono::milliseconds(0), true); }),
            HasSubstr(fmt::format(
                "{} eth channel {}: forced router did not go back to DRAIN",
                d.ports[stuck].node,
                d.ports[stuck].eth_chan)));
        for (size_t i : cables) {
            const auto c = get_inter_domain_control(d.ports[i]);
            if (i == stuck) {
                EXPECT_EQ(c.marker_target, d.device_of.size()) << d.ports[i].node << ": forced without its wave";
                EXPECT_NE(c.state, InterDomainState::DRAIN) << d.ports[i].node;
            } else {
                EXPECT_EQ(c.state, InterDomainState::SERVICE_TRAFFIC)
                    << d.ports[i].node << ": forced after the stuck one";
                EXPECT_EQ(c.marker_target, 0u) << d.ports[i].node << ": given a wave after the stuck one";
            }
        }
        EXPECT_TRUE(exits_stopped(d)) << "the cleanup did not stop requests before it forced a router";
        // RUNNING is optional here because the pending force request takes precedence over resuming service.
        FabricCommandInterface(MetalContext::instance().get_control_plane())
            .issue_command_to_router(d.ports[stuck].node, d.ports[stuck].eth_chan, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer, true, std::chrono::seconds(30), std::chrono::seconds(1))), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

// The chips other than a port's exit chip confirm its drain wave themselves: each posts the port's drain marker on the
// connection its requests took, after them, and the cleanup waits for the counts those markers raise.
TEST(InterDomainCleanup, CleanupConfirmsWithSenderMarkers) {
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "a domain of one chip confirms its wave with no marker";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        d.start_senders(cable, 0);
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, false, std::chrono::seconds(3), std::chrono::milliseconds(0), true); }),
            HasSubstr("not confirmed within"));
        for (size_t i : cables) {
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.marker_target, d.device_of.size()) << d.ports[i].node;
            EXPECT_EQ(c.marker_count, 1u) << d.ports[i].node << ": counted before any marker";
            EXPECT_EQ(c.wave_drops_recorded, 0u) << d.ports[i].node << ": recorded before the wave completed";
        }
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the senders never finished after the cleanup";
        for (size_t i : cables) {
            d.start_senders(i, 0, false, {.count = 0, .open_exit = false, .marker = true});
            EXPECT_TRUE(d.finished_within(kFinishDeadline)) << d.ports[i].node << ": the markers were never posted";
        }
        EXPECT_EQ(
            keys(d.cleanup(d.peer, false, std::chrono::seconds(30), std::chrono::milliseconds(0), true)),
            keys(d, cables));
        expect_confirmed(d, cables);
        for (size_t i : cables) {
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).wave_drops_recorded, 1u)
                << d.ports[i].node << ": drop counters not recorded";
        }
        d.start_senders(cable, 0, false, {.count = 0, .open_exit = false, .marker = true});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the extra markers were never posted";
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, false, std::chrono::seconds(3)); }), HasSubstr("more than its target"));
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

// A zero count distinguishes a resumed wave from a new wave seeded with the exit chip's count of one.
TEST(InterDomainCleanup, CleanupWaveTimeout) {
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "a domain of one chip confirms its wave with no marker";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        try {
            d.cleanup(d.peer, false, std::chrono::seconds(3));
            ADD_FAILURE() << "the wave was confirmed with no marker";
        } catch (const std::runtime_error& e) {
            log_info(tt::LogTest, "domain {}: wave timeout: {}", d.id, e.what());
        }
        std::vector<InterDomainRouterControl> pending;
        for (size_t i : cables) {
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.state, InterDomainState::DRAIN);
            EXPECT_EQ(c.marker_target, d.device_of.size());
            EXPECT_LT(c.marker_count, c.marker_target);
            pending.push_back(c);
        }
        for (size_t i : cables) {
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(d.ports[i], d.id, d.peer_end(i)->md, std::chrono::seconds(5)); }),
                HasSubstr("is not confirmed"));
        }
        for (size_t k = 0; k < cables.size(); ++k) {
            EXPECT_TRUE(same_block(pending[k], get_inter_domain_control(d.ports[cables[k]])))
                << "a refused connect changed the router";
        }
        for (size_t i : cables) {
            d.write_control(d.ports[i], offsetof(InterDomainRouterControl, marker_count), 0);
        }
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, false, std::chrono::seconds(3)); }), HasSubstr("not confirmed within"));
        for (size_t i : cables) {
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).marker_count, 0u) << d.ports[i].node << ": wave restarted";
        }
        EXPECT_EQ(keys(d.cleanup(d.peer, true, std::chrono::seconds(30), std::chrono::seconds(1))), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupConfirmsSomeWaves) {
    constexpr uint32_t kDropped = 5;
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    const auto cables = d.cables();
    if (healthy_chips < 2 || cables.size() < 2) {
        d.close();
        GTEST_SKIP() << "needs a domain of more than one chip and more than one cable";
    }
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        const size_t confirmed = cables.front();
        const std::vector<size_t> rest(cables.begin() + 1, cables.end());
        for (size_t i : cables) {
            d.write_control(d.ports[i], offsetof(InterDomainRouterControl, sender_drained_packets), kDropped);
        }
        std::thread marker(
            [&] { d.supply_markers(d.ports[confirmed], std::chrono::seconds(10), std::chrono::milliseconds(0)); });
        const auto error = error_of([&] { d.cleanup(d.peer, false, std::chrono::seconds(3)); });
        marker.join();
        EXPECT_THAT(error, HasSubstr("not confirmed within"));
        for (size_t i : cables) {
            const auto c = get_inter_domain_control(d.ports[i]);
            const auto named = fmt::format(" {} eth channel {} (", d.ports[i].node, d.ports[i].eth_chan);
            if (i == confirmed) {
                EXPECT_THAT(error, Not(HasSubstr(named)));
                EXPECT_EQ(c.marker_count, c.marker_target) << d.ports[i].node;
                EXPECT_EQ(c.confirmed_sender_drained_packets, kDropped)
                    << d.ports[i].node << ": drop count not recorded";
            } else {
                EXPECT_THAT(error, HasSubstr(named));
                EXPECT_LT(c.marker_count, c.marker_target) << d.ports[i].node;
                EXPECT_EQ(c.confirmed_sender_drained_packets, 0u) << d.ports[i].node;
            }
        }
        EXPECT_EQ(keys(d.cleanup(d.peer, true, std::chrono::seconds(30), std::chrono::seconds(1))), keys(d, rest));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupCountsPacketsFromTheFailedDomain) {
    START_OR_SKIP(d);
    const size_t failed_chips = d.is_failed() ? d.my_rx.size() : d.peer_rx.size();
    if (failed_chips < 2) {
        d.close();
        GTEST_SKIP() << "the failed domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");

    uint32_t sent = 0;
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        sent = d.start_senders(cable, 0);
        ASSERT_GT(sent, d.peer_end(cable)->md.vc2_receiver_channel_slots) << "too few packets to fill the peer's VC2";
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the healthy domain returned credits from DRAIN";
    }
    d.step("sent");

    uint32_t received = 0;
    if (!d.is_failed()) {
        const auto moved = get_inter_domain_control(d.ports[cable]);
        received = moved.drained_packets - moved.confirmed_drained_packets;
        EXPECT_GT(received, 0u) << "no packet of the failed domain reached the receiver";
        EXPECT_EQ(moved.sender_drained_packets, moved.confirmed_sender_drained_packets);
        EXPECT_THAT(
            error_of(
                [&] { connect_inter_domain(d.ports[cable], d.id, d.peer_end(cable)->md, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, {cable}));
        expect_confirmed(d, cables);
    }
    d.step("reconfirmed", std::to_string(received));

    if (d.is_failed()) {
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the senders' work never finished after the cleanup";
        received = std::stoul(d.peer_text("reconfirmed"));
        const uint32_t dropped =
            get_inter_domain_control(d.ports[cable]).sender_drained_packets - before.sender_drained_packets;
        EXPECT_EQ(received + dropped, sent) << "received " << received << ", dropped " << dropped;
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, DisconnectInDrainLeavesThePortConnectable) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto peer_chips = d.peer_chips();
    const auto expect_disconnect_untouched = [&] {
        for (size_t i : cables) {
            const auto was = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(error_of([&] { disconnect_inter_domain(d.ports[i], std::chrono::seconds(2)); }), "")
                << d.ports[i].node;
            EXPECT_TRUE(same_block(was, get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
        }
    };
    expect_disconnect_untouched();
    d.connect_all(cables);
    d.step("connected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("disconnected");
    expect_disconnect_untouched();
    for (size_t i : cables) {
        const uint32_t word = d.request(d.ports[i], InterDomainCommand::FORCE_DISCONNECT);
        EXPECT_TRUE(d.control_when(
                         d.ports[i],
                         [word](const InterDomainRouterControl& c) {
                             return c.command_ack == word && c.state == InterDomainState::DRAIN;
                         })
                        .has_value())
            << d.ports[i].node << ": a forced request in DRAIN was never finished";
    }
    d.clear_rx();
    d.step("forced");

    d.connect_all(cables);
    d.step("reconnected");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("sent");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0);
    }
    d.step("landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("landed")), sent);
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, WorkerSendsIntoDrain) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        const uint32_t dropped_before = get_inter_domain_control(port).sender_drained_packets;
        const uint32_t sent = d.start_senders(cable, 0, true);
        const uint32_t slots = MetalContext::instance()
                                   .get_control_plane()
                                   .get_router_connection_info(port.node, port.eth_chan, 0)
                                   .num_buffers_per_channel;
        ASSERT_GT(sent, slots) << "too few packets to fill the worker channel";
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a worker sending into a router in DRAIN stalled";
        EXPECT_TRUE(
            d.control_when(
                 port,
                 [&](const InterDomainRouterControl& c) { return c.sender_drained_packets == dropped_before + sent; })
                .has_value())
            << port.node << ": dropped " << get_inter_domain_control(port).sender_drained_packets - dropped_before
            << " of " << sent;
        EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::DRAIN) << port.node;
        EXPECT_THAT(
            error_of([&] { connect_inter_domain(port, d.id, d.peer_end(cable)->md, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, {cable}));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.clear_rx();
    d.step("both-clean");
    // the session starts where DRAIN left the worker channel
    d.connect_all(cables);
    d.step("reconnected");
    uint32_t resent = 0;
    if (!d.is_failed()) {
        resent = d.start_senders(cable, 1, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    d.step("resent");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 1);
    }
    d.step("landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("landed")), resent);
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// Packets from the exit chip cross the link with their landing still to build, so the peer's receiver checks the
// destination: a mesh id past every mesh is dropped there, its slot still credited back.
TEST(InterDomainCleanup, PeerDropsALandingOutsideTheDomain) {
    constexpr uint32_t kNoMesh = 0xFFFF;
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx();
    d.step("connected");
    uint32_t sent = 0;
    if (!d.is_failed()) {
        sent = d.start_senders(cable, 0, true, {.to_mesh = kNoMesh});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the dropped packets' slots were never credited";
    }
    d.step("sent");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0);
    }
    d.step("landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("landed")), 0u) << "a packet for no mesh landed";
        EXPECT_EQ(get_inter_domain_control(d.ports[cable]).state, InterDomainState::SERVICE_TRAFFIC);
        sent = d.start_senders(cable, 1, true);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the dropped batch never finished";
    }
    d.step("resent");
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 1);
    }
    d.step("relanded", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("relanded")), sent);
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// Every request of the sender kernel is looked up in its exit table as it starts: while the exit is open each is
// accepted and lands; once the exit is stopped the next is rejected and counted, sends nothing, and ends the run.
TEST(InterDomainCleanup, SubmitsUntilRejected) {
    constexpr uint32_t kAccepted = 3;
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& handler = d.handler_of.at(d.mine[cable].asic);
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx(kAccepted + 1);
    d.step("connected");
    if (!d.is_failed()) {
        const auto was = get_inter_domain_control(d.ports[cable]);
        d.open_exit(cable);
        const auto start = get_inter_domain_exit_table(*d.mesh, handler);
        for (uint32_t r = 0; r < kAccepted; ++r) {
            d.start_senders(cable, r, true, {.first_region = r, .open_exit = false});
            ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "request " << r << " never finished";
            const auto t = get_inter_domain_exit_table(*d.mesh, handler);
            EXPECT_EQ(t.accepted, start.accepted + r + 1) << "request " << r;
            EXPECT_EQ(t.rejected, start.rejected) << "request " << r;
        }
        stop_inter_domain_requests(*d.mesh, d.peer, d.handlers());
        d.start_senders(cable, kAccepted, true, {.first_region = kAccepted, .open_exit = false});
        ASSERT_TRUE(d.finished_within(kFinishDeadline)) << "a rejected request did not end the run";
        const auto t = get_inter_domain_exit_table(*d.mesh, handler);
        EXPECT_EQ(t.accepted, start.accepted + kAccepted);
        EXPECT_EQ(t.rejected, start.rejected + 1) << "the stopped exit was not consulted";
        const auto c = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(c.state, InterDomainState::SERVICE_TRAFFIC);
        EXPECT_EQ(c.sender_drained_packets, was.sender_drained_packets);
        EXPECT_EQ(c.drained_packets, was.drained_packets);
    }
    d.step("submitted");
    if (d.is_failed()) {
        for (uint32_t r = 0; r < kAccepted; ++r) {
            EXPECT_EQ(d.landed_when_still(peer_chips, r, r), kPacketsPerSender) << "request " << r;
        }
        EXPECT_EQ(d.landed(peer_chips, kAccepted, kAccepted), 0u) << "the rejected request landed";
    }
    d.step("checked");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("disconnected");
    d.connect_all(cables);
    d.step("reconnected");
    if (!d.is_failed()) {
        d.open_exit(cable);
        const auto start = get_inter_domain_exit_table(*d.mesh, handler);
        d.start_senders(cable, 0, true, {.open_exit = false});
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "a request after the exit reopened never finished";
        EXPECT_EQ(get_inter_domain_exit_table(*d.mesh, handler).accepted, start.accepted + 1);
    }
    d.step("resent");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// A request already past its lookup when the exit is stopped is sent whole; the run's next request is rejected.
TEST(InterDomainCleanup, StopRejectsTheNextRequest) {
    constexpr uint32_t kRequests = 2;
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& handler = d.handler_of.at(d.mine[cable].asic);
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx(kRequests);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    InterDomainExitTable start{};
    uint32_t in_progress = 0;
    if (!d.is_failed()) {
        d.open_exit(cable);
        start = get_inter_domain_exit_table(*d.mesh, handler);
        d.start_senders(cable, 0, true, {.count = kRequests, .open_exit = false});
        EXPECT_FALSE(d.finished_within(kSettle)) << "the paused peer took every request";
        in_progress = get_inter_domain_exit_table(*d.mesh, handler).accepted - start.accepted;
        EXPECT_GT(in_progress, 0u) << "no request was looked up";
        EXPECT_LT(in_progress, kRequests) << "every request was looked up before the stop";
        stop_inter_domain_requests(*d.mesh, d.peer, d.handlers());
    }
    d.step("stopped");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
    }
    d.step("resumed");
    if (!d.is_failed()) {
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the run never ended after the stop";
        const auto t = get_inter_domain_exit_table(*d.mesh, handler);
        EXPECT_EQ(t.accepted - start.accepted, in_progress) << "a request after the stop was accepted";
        EXPECT_EQ(t.rejected - start.rejected, 1u) << "the request after the stop was not rejected";
    }
    d.step("finished", std::to_string(in_progress));
    if (d.is_failed()) {
        in_progress = std::stoul(d.peer_text("finished"));
        for (uint32_t r = 0; r < kRequests; ++r) {
            EXPECT_EQ(d.landed_when_still(peer_chips, 0, r), r < in_progress ? kPacketsPerSender : 0u)
                << "request " << r << " of " << in_progress << " looked up before the stop";
        }
    }
    d.step("checked");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, CleanupRecoversARouterLeftConnecting) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    if (!d.is_failed()) {
        for (size_t i : cables) {
            const auto& port = d.ports[i];
            const auto& md = d.peer_end(i)->md;
            d.write_control(port, offsetof(InterDomainRouterControl, local_domain_id), d.id);
            d.write_control(port, offsetof(InterDomainRouterControl, peer_domain_id), md.domain_id);
            d.write_control(
                port, offsetof(InterDomainRouterControl, peer_vc2_receiver_addr), md.vc2_receiver_channel_addr);
            d.write_control(
                port, offsetof(InterDomainRouterControl, peer_vc2_receiver_slots), md.vc2_receiver_channel_slots);
            d.write_control(
                port, offsetof(InterDomainRouterControl, peer_max_packet_size_bytes), md.max_packet_size_bytes);
            d.request(port, InterDomainCommand::CONNECT);
            EXPECT_TRUE(
                d.control_when(
                     port, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                    .has_value())
                << port.node << ": the request never started a connect";
        }
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    d.connect_all(cables);
    d.step("connected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, ConnectTimeoutRestoresThePeer) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    d.connect_all(cables);
    d.step("connected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("disconnected");
    if (!d.is_failed()) {
        uint32_t unknown = 255;
        while (unknown == d.id || unknown == d.peer) {
            --unknown;
        }
        for (size_t i : cables) {
            auto md = d.peer_end(i)->md;
            md.domain_id = unknown;
            const auto was = get_inter_domain_control(d.ports[i]);
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(d.ports[i], d.id, md, std::chrono::seconds(2)); }),
                HasSubstr("no peer within"));
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_EQ(c.state, InterDomainState::DRAIN) << d.ports[i].node;
            EXPECT_FALSE(inter_domain_request_pending(c.command, c.command_ack)) << d.ports[i].node;
            EXPECT_EQ(c.peer_domain_id, was.peer_domain_id) << d.ports[i].node << ": the failed connect's peer stayed";
            EXPECT_EQ(c.connect_failures, was.connect_failures + 1) << d.ports[i].node;
        }
    }
    d.step("timed-out");
    d.connect_all(cables);
    d.step("reconnected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, RequestsAreNumberedAndFinished) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    std::map<size_t, uint32_t> number;
    for (size_t i : cables) {
        number[i] = inter_domain_request_number(get_inter_domain_control(d.ports[i]).command);
    }
    const auto expect_requests = [&](uint32_t requests, const char* call) {
        for (size_t i : cables) {
            const auto c = get_inter_domain_control(d.ports[i]);
            EXPECT_FALSE(inter_domain_request_pending(c.command, c.command_ack))
                << d.ports[i].node << " after " << call;
            EXPECT_EQ(inter_domain_request_number(c.command), number[i] + requests)
                << d.ports[i].node << " after " << call;
            number[i] = inter_domain_request_number(c.command);
        }
    };
    uint32_t unknown = 255;
    while (unknown == d.id || unknown == d.peer) {
        --unknown;
    }

    d.connect_all(cables);
    expect_requests(1, "a connect");
    for (size_t i : cables) {
        EXPECT_THAT(
            error_of([&] { connect_inter_domain(d.ports[i], d.id, d.peer_end(i)->md, std::chrono::seconds(2)); }),
            HasSubstr(", not DRAIN"));
    }
    expect_requests(0, "a refused connect");
    d.step("connected");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    expect_requests(1, "a disconnect");
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    expect_requests(0, "a disconnect in DRAIN");
    d.step("disconnected");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            auto md = d.peer_end(i)->md;
            md.domain_id = unknown;
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(d.ports[i], d.id, md, std::chrono::seconds(2)); }),
                HasSubstr("no peer within"));
        }
        expect_requests(2, "a connect that timed out");
    }
    d.step("timed-out");
    d.connect_all(cables);
    expect_requests(1, "a connect");
    d.step("reconnected");
    EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
    expect_requests(1, "a cleanup");
    EXPECT_TRUE(d.cleanup(d.peer).empty());
    expect_requests(0, "a cleanup with nothing to do");
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, DisconnectIgnoresAnOldSessionMarker) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const auto& first = d.ports[cables.front()];
    d.connect_all(cables);
    d.step("connected");

    std::future<std::string> connecting;
    if (!d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        connecting = std::async(std::launch::async, [&] {
            return error_of([&] {
                for (size_t i : cables) {
                    connect_inter_domain(d.ports[i], d.id, d.peer_end(i)->md, std::chrono::seconds(60));
                }
            });
        });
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
                HasSubstr("NOTIFY_HOST"));
        }
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        d.connect_all(cables);
    } else {
        EXPECT_EQ(connecting.get(), "");
    }
    d.step("reconnected");

    std::future<std::string> disconnecting;
    if (!d.is_failed()) {
        disconnecting = std::async(std::launch::async, [&] {
            return error_of([&] {
                for (size_t i : cables) {
                    disconnect_inter_domain(d.ports[i]);
                }
            });
        });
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
        for (size_t i : cables) {
            disconnect_inter_domain(d.ports[i]);
        }
    } else {
        EXPECT_EQ(disconnecting.get(), "");
    }
    for (size_t i : cables) {
        EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::DRAIN) << d.ports[i].node;
    }
    d.step("done");
    d.close();
}

TEST(InterDomainCleanup, ReconnectWhileThePeerStillSends) {
    START_OR_SKIP(d);
    if (d.my_rx.size() < 2 || d.peer_rx.size() < 2) {
        d.close();
        GTEST_SKIP() << "each domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx();
    d.step("connected");

    uint32_t old_sent = 0;
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
        old_sent = d.start_senders(cable, 0);
    }
    d.step("hung");

    std::future<std::string> connecting;
    uint32_t drained_before = 0;
    if (!d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        drained_before = get_inter_domain_control(port).drained_packets;
        connecting = std::async(std::launch::async, [&] {
            return error_of([&] {
                for (size_t i : cables) {
                    connect_inter_domain(d.ports[i], d.id, d.peer_end(i)->md, std::chrono::seconds(60));
                }
            });
        });
        EXPECT_TRUE(
            d.control_when(port, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                .has_value())
            << port.node << ": the connect never started";
    }
    d.step("connecting");

    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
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
    if (d.is_failed()) {
        const auto before = get_inter_domain_control(port);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the old batch never finished after the cleanup";
        // Drain confirmation covers only the drops recorded at confirmation time.
        d.cleanup(d.peer);
        expect_confirmed(d, cables);
        dropped = get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets;
        d.clear_rx();
        d.connect_all(cables);
    } else {
        EXPECT_EQ(connecting.get(), "");
    }
    uint32_t received = 0;
    if (!d.is_failed()) {
        received = get_inter_domain_control(port).drained_packets - drained_before;
    }
    d.step("reconnected", std::to_string(received));
    if (d.is_failed()) {
        received = std::stoul(d.peer_text("reconnected"));
        EXPECT_EQ(received + dropped, old_sent) << "received " << received << ", dropped " << dropped;
    } else {
        EXPECT_EQ(d.landed_when_still(peer_chips, 0), 0u) << "a packet of the old session was delivered in the new one";
    }

    const uint32_t sent = d.start_senders(cable, 1);
    EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the new batch never finished";
    d.step("sent");
    const uint32_t landed = d.landed_when_still(peer_chips, 1);
    d.step("landed", std::to_string(landed));
    EXPECT_EQ(std::stoul(d.peer_text("landed")), sent);
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// A worker on the exit chip blocked on credit, its channel full, when the peer domain fails: the cleanup credits it,
// the request it is in runs to its end with the peer still parked and is dropped where it was not sent, its next
// request is rejected, and its close is served. Once both ends reconnect, the same worker channel delivers a new batch
// whole and nothing of the old session. `rounds` times in one process; with `every_chip`, the domain's other chips send
// through forwarding channels in the same runs.
void resumes_a_blocked_worker(uint32_t rounds, bool every_chip) {
    constexpr uint32_t kRequests = 2;             // the second is looked up after the cleanup's stop
    constexpr uint32_t kRegions = kRequests + 1;  // the blocked run's requests, then the new batch
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (every_chip && healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const auto peer_chips = d.peer_chips();
    std::vector<uint64_t> senders;
    for (const auto& [asic, _] : d.device_of) {
        if (every_chip || asic == d.mine[cable].asic) {
            senders.push_back(asic);
        }
    }
    const uint32_t connects = get_inter_domain_control(port).connects;
    for (uint32_t round = 0; round < rounds; ++round) {
        const auto step = [&](const char* what, const std::string& text = "") {
            d.step(fmt::format("{}-{}", what, round), text);
        };
        const uint32_t blocked_batch = 2 * round;
        const uint32_t new_batch = 2 * round + 1;
        d.connect_all(cables);
        EXPECT_EQ(get_inter_domain_control(port).connects, connects + 2 * round + 1) << port.node << " round " << round;
        d.clear_rx(kRegions);
        step("connected");
        if (d.is_failed()) {
            d.set_routers(cables, RouterCommand::PAUSE);
        }
        step("hung");

        uint32_t sent = 0;
        uint32_t dropped = 0;
        if (!d.is_failed()) {
            const auto idle = d.settled_worker_channel(cable);
            ASSERT_TRUE(idle.has_value()) << port.node << ": the worker channel is not idle before the run";
            ASSERT_GT(kPacketsPerSender, idle->slots) << "too few packets to fill the worker channel";
            std::map<uint64_t, InterDomainExitTable> tables;
            for (uint64_t asic : senders) {
                tables[asic] = get_inter_domain_exit_table(*d.mesh, d.handler_of.at(asic));
            }
            const auto before = get_inter_domain_control(port);
            sent = d.start_senders(
                       cable, blocked_batch, true, {.count = kRequests, .every_chip = every_chip, .progress = true}) /
                   kRequests;
            const uint32_t published = d.published_when_still(cable);
            const auto blocked = d.worker_channel(cable);
            EXPECT_EQ(published - (blocked.read_counter - idle->read_counter), blocked.slots)
                << "published " << published << ", credited " << blocked.read_counter - idle->read_counter
                << ": the worker is not blocked on credit";
            EXPECT_LT(published, kPacketsPerSender) << "the parked peer took every packet";
            EXPECT_EQ(
                get_inter_domain_exit_table(*d.mesh, d.handler_of.at(d.mine[cable].asic)).accepted,
                tables.at(d.mine[cable].asic).accepted + 1);
            EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::SERVICE_TRAFFIC);
            EXPECT_FALSE(d.finished_within(std::chrono::seconds(0))) << "the run finished with the peer parked";

            EXPECT_EQ(
                keys(d.cleanup(d.peer, true, std::chrono::seconds(30), std::chrono::milliseconds(0), true)),
                keys(d, cables));
            expect_confirmed(d, cables);
            EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the blocked worker never finished after the cleanup";
            for (uint64_t asic : senders) {
                const auto t = get_inter_domain_exit_table(*d.mesh, d.handler_of.at(asic));
                EXPECT_EQ(t.accepted, tables.at(asic).accepted + 1) << asic << ": the request in progress was not run";
                EXPECT_EQ(t.rejected, tables.at(asic).rejected + 1) << asic << ": the next request was not rejected";
            }
            const auto ch = d.worker_channel(cable);
            EXPECT_EQ(ch.semaphore, connection_interface::unused_connection_value)
                << "the worker's close was not served";
            EXPECT_EQ(ch.write_counter, ch.read_counter) << "slots credited other than once each";
            EXPECT_EQ(ch.write_counter - idle->write_counter, kPacketsPerSender)
                << "the run published other than its accepted request";
            EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::DRAIN);

            const auto again = keys(d.cleanup(d.peer));
            EXPECT_TRUE(again.empty() || again == keys(d, {cable}));
            expect_confirmed(d, cables);
            const auto confirmed = get_inter_domain_control(port);
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const auto later = get_inter_domain_control(port);
            EXPECT_EQ(later.sender_drained_packets, confirmed.sender_drained_packets) << "drops after the run finished";
            EXPECT_EQ(later.drained_packets, confirmed.drained_packets);
            dropped = later.sender_drained_packets - before.sender_drained_packets;
        }
        step("cleaned");

        uint32_t landed = 0;
        if (d.is_failed()) {
            d.set_routers(cables, RouterCommand::RUN);
            landed = d.landed_when_still(peer_chips, blocked_batch);
            EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
            expect_confirmed(d, cables);
            d.clear_rx(kRegions);
        }
        step("both-clean", std::to_string(landed));
        if (!d.is_failed()) {
            landed = std::stoul(d.peer_text(fmt::format("both-clean-{}", round)));
            EXPECT_EQ(landed + dropped, sent) << "round " << round << ": landed " << landed << ", dropped " << dropped;
        }

        d.connect_all(cables);
        step("reconnected");
        uint32_t resent = 0;
        if (!d.is_failed()) {
            resent = d.start_senders(cable, new_batch, true, {.first_region = kRequests, .every_chip = every_chip});
            EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
            EXPECT_TRUE(d.settled_worker_channel(cable).has_value())
                << port.node << " round " << round << ": slots credited other than once each";
        }
        step("resent");
        if (d.is_failed()) {
            landed = d.landed_when_still(peer_chips, new_batch, kRequests);
            for (uint32_t r = 0; r < kRequests; ++r) {
                EXPECT_EQ(d.landed(peer_chips, blocked_batch, r), 0u)
                    << "round " << round << " region " << r << ": a packet of the old session was delivered";
            }
        }
        step("relanded", std::to_string(landed));
        if (!d.is_failed()) {
            EXPECT_EQ(std::stoul(d.peer_text(fmt::format("relanded-{}", round))), resent) << "round " << round;
        }
        for (size_t i : cables) {
            disconnect_inter_domain(d.ports[i]);
        }
        step("done");
    }
    d.close();
}

TEST(InterDomainCleanup, CleanupResumesABlockedWorker) { resumes_a_blocked_worker(1, false); }

TEST(InterDomainCleanup, CleanupResumesABlockedWorkerRepeatedly) { resumes_a_blocked_worker(3, false); }

TEST(InterDomainCleanup, CleanupResumesABlockedWorkerBesideForwardedTraffic) { resumes_a_blocked_worker(1, true); }

// A worker connected while its router is forced sends into DRAIN, then stays connected through both ends' cleanup and
// reconnect: the request it sent into DRAIN is dropped and counted whole, its next lands whole, and its close is
// served.
TEST(InterDomainCleanup, CleanupKeepsAnOpenWorkerConnection) {
    constexpr uint32_t kRequests = 3;
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx(kRequests);
    d.step("connected");
    std::optional<WorkerChannelWords> idle;
    if (!d.is_failed()) {
        idle = d.settled_worker_channel(cable);
        ASSERT_TRUE(idle.has_value()) << port.node << ": the worker channel is not idle before the run";
        d.start_senders(cable, 0, true, {.count = kRequests, .hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request never finished";
    }
    d.step("first-sent");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0, 0);
    }
    d.step("first-landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("first-landed")), kPacketsPerSender);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        const auto before = get_inter_domain_control(port);
        d.release(cable, 1);
        ASSERT_TRUE(d.held(cable, 2)) << "the request into DRAIN never finished";
        EXPECT_TRUE(d.control_when(
                         port,
                         [&](const InterDomainRouterControl& c) {
                             return c.sender_drained_packets == before.sender_drained_packets + kPacketsPerSender;
                         })
                        .has_value())
            << port.node << ": dropped "
            << get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets << " of "
            << kPacketsPerSender;
        EXPECT_EQ(d.worker_channel(cable).semaphore, connection_interface::open_connection_value)
            << "the worker's connection did not outlast the forced disconnect";
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, {cable}));
        expect_confirmed(d, cables);
    }
    d.step("dropped");
    if (d.is_failed()) {
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("both-clean");
    d.connect_all(cables);
    d.step("reconnected");
    if (!d.is_failed()) {
        d.release(cable, 2);
        ASSERT_TRUE(d.held(cable, 3)) << "the request after the reconnect never finished";
        d.release(cable, 3);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the worker's close was never served";
        const auto ch = d.settled_worker_channel(cable);
        ASSERT_TRUE(ch.has_value()) << port.node << ": slots credited other than once each";
        EXPECT_EQ(ch->write_counter - idle->write_counter, kRequests * kPacketsPerSender);
    }
    d.step("sent");
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0, 2);
        EXPECT_EQ(d.landed(peer_chips, 0, 1), 0u) << "the request dropped in DRAIN was delivered";
    }
    d.step("landed", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("landed")), kPacketsPerSender) << "the request after the reconnect";
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

// NOTIFY_HOST serves no worker: a close requested there waits, and is served once the cleanup forces the router.
TEST(InterDomainCleanup, CleanupServesACloseHeldInNotifyHost) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    d.connect_all(cables);
    d.step("connected");
    if (!d.is_failed()) {
        d.start_senders(cable, 0, true, {.hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the request never finished";
    }
    d.step("sent");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], std::chrono::seconds(2)); }),
                HasSubstr("NOTIFY_HOST"));
        }
        d.release(cable, 1);
        EXPECT_FALSE(d.finished_within(kSettle)) << "a close was served in NOTIFY_HOST";
        EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the close held in NOTIFY_HOST was never served";
        EXPECT_TRUE(d.settled_worker_channel(cable).has_value())
            << port.node << ": slots credited other than once each";
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

// A worker that opens and sends while its router waits in NOTIFY_HOST fills its channel and stalls; once the cleanup
// forces the router, its open is served and every packet it sends is dropped and counted.
TEST(InterDomainCleanup, CleanupServesAnOpenHeldInNotifyHost) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    d.connect_all(cables);
    d.step("connected");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::PAUSE);
    }
    d.step("hung");
    if (!d.is_failed()) {
        for (size_t i : cables) {
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(d.ports[i], std::chrono::seconds(2)); }),
                HasSubstr("NOTIFY_HOST"));
        }
        const auto idle = d.settled_worker_channel(cable);
        ASSERT_TRUE(idle.has_value()) << port.node << ": the worker channel is not idle before the run";
        const auto before = get_inter_domain_control(port);
        const uint32_t sent = d.start_senders(cable, 0, true, {.progress = true});
        ASSERT_GT(sent, idle->slots) << "too few packets to fill the worker channel";
        EXPECT_EQ(d.published_when_still(cable), idle->slots) << "the worker did not stall with its channel full";
        EXPECT_FALSE(d.finished_within(std::chrono::seconds(0))) << "the run finished in NOTIFY_HOST";
        EXPECT_EQ(get_inter_domain_control(port).state, InterDomainState::NOTIFY_HOST);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the stalled worker never finished after the cleanup";
        EXPECT_TRUE(d.control_when(
                         port,
                         [&](const InterDomainRouterControl& c) {
                             return c.sender_drained_packets == before.sender_drained_packets + sent;
                         })
                        .has_value())
            << port.node << ": dropped "
            << get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets << " of " << sent;
        EXPECT_TRUE(d.settled_worker_channel(cable).has_value())
            << port.node << ": slots credited other than once each";
        const auto again = keys(d.cleanup(d.peer));
        EXPECT_TRUE(again.empty() || again == keys(d, {cable}));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        d.set_routers(cables, RouterCommand::RUN);
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("done");
    d.close();
}

// A worker connected across a healthy disconnect and reconnect at both ends keeps a working channel.
TEST(InterDomainCleanup, WorkerKeepsItsConnectionAcrossADisconnect) {
    constexpr uint32_t kRequests = 2;
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    const auto peer_chips = d.peer_chips();
    d.connect_all(cables);
    d.clear_rx(kRequests);
    d.step("connected");
    std::optional<WorkerChannelWords> idle;
    if (!d.is_failed()) {
        idle = d.settled_worker_channel(cable);
        ASSERT_TRUE(idle.has_value()) << port.node << ": the worker channel is not idle before the run";
        d.start_senders(cable, 0, true, {.count = kRequests, .hold = true});
        ASSERT_TRUE(d.held(cable, 1)) << "the first request never finished";
    }
    d.step("sent");
    uint32_t landed = 0;
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0, 0);
    }
    d.step("first-landed", std::to_string(landed));
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("disconnected");
    d.connect_all(cables);
    d.step("reconnected");
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("first-landed")), kPacketsPerSender);
        d.release(cable, 1);
        ASSERT_TRUE(d.held(cable, 2)) << "the request after the reconnect never finished";
        d.release(cable, 2);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the worker's close was never served";
        const auto ch = d.settled_worker_channel(cable);
        ASSERT_TRUE(ch.has_value()) << port.node << ": slots credited other than once each";
        EXPECT_EQ(ch->write_counter - idle->write_counter, kRequests * kPacketsPerSender);
    }
    d.step("resent");
    if (d.is_failed()) {
        landed = d.landed_when_still(peer_chips, 0, 1);
    }
    d.step("relanded", std::to_string(landed));
    if (!d.is_failed()) {
        EXPECT_EQ(std::stoul(d.peer_text("relanded")), kPacketsPerSender) << "the request after the reconnect";
    }
    for (size_t i : cables) {
        disconnect_inter_domain(d.ports[i]);
    }
    d.step("done");
    d.close();
}

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_cleanup_test
