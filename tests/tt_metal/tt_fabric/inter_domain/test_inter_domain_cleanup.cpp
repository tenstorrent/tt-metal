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
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tests/tt_metal/tt_fabric/common/fabric_command_interface.hpp"

// Cleanup towards a failed peer domain: two processes, one domain each, launched by run_inter_domain_sanity.sh with
// TEST=Cleanup<Case>. The test plays both hosts: it decides when the peer has failed, carries the news between the
// processes through files in TT_INTER_DOMAIN_DIR, hangs the failed domain by parking its inter-domain routers with
// the router command PAUSE, and writes a router's marker counter where no service sends the markers.
// TT_INTER_DOMAIN_FAILED_ID names the failed domain, the higher of the two by default.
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

// Word `word` of what chip `from` of `domain` sends in its batch `batch`.
uint32_t pattern(uint32_t domain, uint64_t from, uint32_t batch, uint32_t word) {
    return (domain << 24) ^ (batch << 20) ^ static_cast<uint32_t>(from * 2654435761u) ^ (word * 0x9E3779B9u);
}

// One port's metadata as the peer process needs it.
struct PortRecord {
    uint64_t asic = 0, peer_asic = 0;
    uint32_t chan = 0, peer_chan = 0;
    InterDomainMetadata md;
};
// Where a chip of this domain receives.
struct RxRecord {
    uint64_t asic = 0;
    uint32_t x = 0, y = 0, addr = 0, mesh = 0, chip = 0;
};

// One process: its domain's mesh device, ports and receive cores, and the file rendezvous with the peer process.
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

    bool single_process = true;
    std::shared_future<void> finish;

    bool is_failed() const { return id == failed; }

    // Domain `domain`'s file for `what`, named per test: the tests of one gtest run share the directory, and a file
    // never goes away.
    fs::path file(uint32_t domain, const std::string& what) const {
        return dir / fmt::format("d{}.{}.{}", domain, test, what);
    }

    // Writes `what` for this domain and waits for the peer's. Throws when the peer does not arrive.
    void step(const std::string& what, const std::string& text = "") const {
        log_info(tt::LogTest, "domain {}: {}", id, what);
        const fs::path out = file(id, what);
        const fs::path tmp = out.string() + ".tmp";
        std::ofstream(tmp) << text;
        fs::rename(tmp, out);
        const fs::path in = file(peer, what);
        const auto deadline = Clock::now() + kStepTimeout;
        while (!fs::exists(in)) {
            if (Clock::now() > deadline) {
                throw std::runtime_error(fmt::format("domain {}: domain {} never reached {}", id, peer, what));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    std::string peer_text(const std::string& what) const {
        std::ifstream in(file(peer, what));
        return {std::istreambuf_iterator<char>(in), {}};
    }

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
            if (port.has_router && port.link_trained) {  // a router whose link is down relays and never connects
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

    // A sender still blocked would hang the close, so the process ends with the failures already reported.
    void close() {
        if (finish.valid() && finish.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            log_error(tt::LogTest, "domain {}: enqueued work never finished; exiting without closing the device", id);
            std::_Exit(1);
        }
        if (mesh) {
            mesh->close();
            mesh.reset();
        }
        SetFabricConfig(FabricConfig::DISABLED);
    }

    // The peer's end of `port`'s cable, if the peer has a router there.
    std::optional<PortRecord> peer_end(size_t i) const {
        for (const auto& q : theirs) {
            if (q.asic == mine[i].peer_asic && q.chan == mine[i].peer_chan) {
                return q;
            }
        }
        return std::nullopt;
    }

    // One cable per pair of chips, the lowest channel of the lower domain, as test_inter_domain.cpp picks; both
    // processes list them in the same order, so each connect finds its peer's.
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

    // M-hang: parks both ERISCs of each router in `cables`, or lets them run again.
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

    // Writes `value` into the word at byte `offset` of `port`'s control block, flushed to L1.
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

    // A request for `command` written as the host calls write it, numbered one above the router's request word, and not
    // waited on. Returns the request word.
    uint32_t request(const InterDomainPort& port, InterDomainCommand command) const {
        const uint32_t word = next_inter_domain_request(get_inter_domain_control(port).command, command);
        write_control(port, offsetof(InterDomainRouterControl, command), word);
        return word;
    }

    // `port`'s control block once `done` holds for it; nullopt when it does not within `within`.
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

    // M-marker: once a router has a target, completes its wave by writing the counter, `delay` after the call starts.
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

    // The completion counters the peer feeds `port`'s sender ERISC: every word of the array written with `value` when
    // it is given, then the counts read back, one per sender channel. The array is padded past them, and the router
    // never touches the padding.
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

    // The cleanup call, with the markers supplied on a domain of more than one chip, where no service sends them.
    // `marker_delay` holds the markers back until the call is waiting on a wave an earlier call left pending.
    std::vector<InterDomainPort> cleanup(
        uint32_t failed_peer,
        bool mock_markers = true,
        std::chrono::milliseconds timeout = std::chrono::seconds(30),
        std::chrono::milliseconds marker_delay = std::chrono::milliseconds(0)) const {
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
            out = force_disconnect_inter_domain_peer(*mesh, failed_peer, timeout);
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

    // Starts one sender on every chip of this domain but the exit chip, each through its VC0 routers to the exit
    // chip and out the cable, so every packet passes a forwarding channel of the cable's router. The exit chip sends
    // nothing: the router's own worker channel is not drained. With `from_exit_chip`, the exit chip alone sends,
    // through that worker channel. Each sends kPacketsPerSender packets to the peer's first chip, into the slot of its
    // chip's index, tagged with `batch`. Not waited on. Returns the packets started.
    uint32_t start_senders(size_t cable, uint32_t batch, bool from_exit_chip = false) {
        const auto& control_plane = MetalContext::instance().get_control_plane();
        const auto& port = ports[cable];
        const uint64_t exit_asic = mine[cable].asic;
        const uint32_t action = 1u << control_plane.routing_direction_to_eth_direction(port.direction);
        const RxRecord& to = peer_rx.front();
        distributed::MeshWorkload workload;
        uint32_t started = 0;
        uint32_t slot = 0;
        for (const auto& [asic, dev] : device_of) {
            if ((asic == exit_asic) != from_exit_chip) {
                ++slot;
                continue;
            }
            const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
            std::vector<uint32_t> data(kSenderBytes / 4);
            for (uint32_t w = 0; w < data.size(); ++w) {
                data[w] = pattern(id, asic, batch, w);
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
                from_exit_chip ? 0u : 1u,
                port.node.chip_id,
                *port.node.mesh_id,
                action,
                1,
                to.x,
                to.y,
                to.addr + slot * kSenderBytes,
                to.mesh,
                to.chip};
            if (from_exit_chip) {
                append_inter_domain_connection_rt_args(port, program, kTxCore, args);
            } else {
                append_fabric_connection_rt_args(
                    *mesh, node_of.at(asic), port.node, port.plane, program, kTxCore, args);
            }
            SetRuntimeArgs(program, kernel, kTxCore, args);
            workload.add_program(distributed::MeshCoordinateRange(coord_of.at(asic)), std::move(program));
            started += kPacketsPerSender;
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

    // Whether the senders' work has finished within `within`.
    bool finished_within(std::chrono::seconds within) const {
        return finish.wait_for(within) == std::future_status::ready;
    }

    // Packets of the peer's senders' batch `batch` that have landed on this domain's first chip, every word.
    uint32_t landed(const std::vector<uint64_t>& from, uint32_t batch) const {
        const RxRecord& rx = my_rx.front();
        uint32_t n = 0;
        for (size_t slot = 0; slot < from.size(); ++slot) {
            std::vector<uint32_t> got;
            tt::tt_metal::detail::ReadFromDeviceL1(
                device_of.at(rx.asic), kRxCore, rx.addr + slot * kSenderBytes, kSenderBytes, got);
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

    void clear_rx() const {
        const RxRecord& rx = my_rx.front();
        std::vector<uint32_t> zeros(kSenderBytes / 4 * peer_rx.size(), 0);
        tt::tt_metal::detail::WriteToDeviceL1(device_of.at(rx.asic), kRxCore, rx.addr, zeros);
    }

    // Packets landed once delivery has stopped changing.
    uint32_t landed_when_still(const std::vector<uint64_t>& from, uint32_t batch) const {
        uint32_t n = landed(from, batch);
        for (int still = 0; still < 5;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint32_t m = landed(from, batch);
            still = m == n ? still + 1 : 0;
            n = m;
        }
        return n;
    }
};

// Starts the domain this process plays, or skips without a peer process.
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

// The message of the std::runtime_error `f` throws; empty when `f` returns.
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

// Every router in `cables` rests in DRAIN with its wave confirmed over every chip of the domain.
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

// The healthy domain sends to the failed one, which hangs under back-pressure; the healthy domain cleans up. The
// failed domain then resumes and cleans up too, so every packet either landed or was dropped and counted. A repeated
// cleanup finds nothing. Packets sent after the confirmation move the drop counter: the connect call refuses the
// router and a new cleanup confirms it again. Both domains then reconnect under the same ids and traffic flows.
// TT_INTER_DOMAIN_FAILED_ID swaps the roles. Needs a chip besides the exit chip in the healthy domain.
TEST(InterDomain, CleanupAfterReceiverHang) {
    START_OR_SKIP(d);
    const size_t healthy_chips = d.is_failed() ? d.peer_rx.size() : d.my_rx.size();
    if (healthy_chips < 2) {
        d.close();
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    std::vector<uint64_t> peer_chips;
    for (const auto& r : d.peer_rx) {
        peer_chips.push_back(r.asic);
    }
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
        // M-detect: the sends stop completing.
        EXPECT_FALSE(d.finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);

        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "the senders' work never finished after the cleanup";

        // Nothing landed while the peer was parked; what its VC2 channel holds is lost to this side, uncounted.
        const uint32_t dropped = get_inter_domain_control(d.ports[cable]).sender_drained_packets -
                                 before.sender_drained_packets;
        EXPECT_LE(dropped, sent);
        EXPECT_GE(dropped + peer_slots, sent) << "more packets lost than the peer's VC2 channel can hold";
    }
    d.step("cleaned");

    // The failed domain's host was alive after all: it lets its routers run, which deliver what their VC2 channels
    // hold, and cleans up its side.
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

        // A repeated call finds nothing to do and changes nothing.
        std::vector<InterDomainRouterControl> was;
        for (const auto& port : d.ports) {
            was.push_back(get_inter_domain_control(port));
        }
        EXPECT_TRUE(d.cleanup(d.peer).empty());
        for (size_t i = 0; i < d.ports.size(); ++i) {
            EXPECT_TRUE(same_block(was[i], get_inter_domain_control(d.ports[i]))) << d.ports[i].node;
        }

        // Traffic after the confirmation is dropped and counted; the connect call then refuses the router.
        const uint32_t late = d.start_senders(cable, 1);
        EXPECT_TRUE(d.finished_within(kFinishDeadline)) << "senders into a router in DRAIN never finished";
        const auto moved = get_inter_domain_control(d.ports[cable]);
        EXPECT_EQ(moved.sender_drained_packets, was[cable].sender_drained_packets + late);
        EXPECT_THAT(
            error_of(
                [&] { connect_inter_domain(d.ports[cable], d.id, d.peer_end(cable)->md, std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_TRUE(same_block(moved, get_inter_domain_control(d.ports[cable]))) << "a refused connect changed it";

        // A new cleanup gives the moved router a new wave.
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, {cable}));
        expect_confirmed(d, cables);
    }
    d.step("reconfirmed");

    // Both reconnect under the same ids; every packet sent now lands.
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

// A count from an earlier session left in a sender's peer-fed completion counters when it connects, as a peer's late
// credit frame leaves it: the connect replaces it with the peer's zeroed counts. Both domains clean up from idle, the
// healthy domain's host writes the count while its router rests in DRAIN, and both reconnect. The failed domain parks
// its routers before the healthy one sends, so any credit taken from the stale count sends past the peer's VC2 slots
// and overwrites packets not yet delivered. Every packet lands. Needs a chip besides the exit chip in the healthy
// domain.
TEST(InterDomain, ReconnectAfterStaleCredit) {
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
    std::vector<uint64_t> peer_chips;
    for (const auto& r : d.peer_rx) {
        peer_chips.push_back(r.asic);
    }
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

// A peer-fed completion count that is not the peer's: `count` below what a sender in service already took, or above
// what it has in flight. A first batch lands, so the channel has taken credits; the peer parks its routers, so no
// credit frame overwrites the host's write; a second batch stalls with packets in flight; the host writes `count` into
// the sender router's peer-fed completion counters. A sender that took credit from it would send past the peer's VC2
// slots at shifted addresses. Once the peer runs again, its credit frames carry its true counts: every packet lands and
// the senders finish. `from_exit_chip` sends from the exit chip through the router's worker channel; otherwise the test
// needs a chip besides the exit chip in the healthy domain.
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
    std::vector<uint64_t> peer_chips;
    for (const auto& r : d.peer_rx) {
        peer_chips.push_back(r.asic);
    }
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

// Far above the packets of one test, and below 2^31 so that a count read as signed is positive.
constexpr uint32_t kHigherCount = 1u << 20;

TEST(InterDomain, SenderIgnoresLowerCreditCount) { sender_ignores_credit_count(false, 0); }

TEST(InterDomain, WorkerSenderIgnoresLowerCreditCount) { sender_ignores_credit_count(true, 0); }

TEST(InterDomain, SenderIgnoresHigherCreditCount) { sender_ignores_credit_count(false, kHigherCount); }

TEST(InterDomain, WorkerSenderIgnoresHigherCreditCount) { sender_ignores_credit_count(true, kHigherCount); }

// The peer hangs with nothing in flight: the cleanup drops nothing. A connect that passes its checks and then fails,
// for want of the hung peer, keeps the confirmed wave. A marker count above its target, which no wave produces, makes
// the call throw.
TEST(InterDomain, CleanupIdle) {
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

// No router names the peer, or none has connected to it: nothing is disconnected and nothing changes, before the
// routers connect and while they are connected to another peer.
TEST(InterDomain, CleanupUnknownPeer) {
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

// After a healthy disconnect the routers rest in DRAIN and still name the peer: the cleanup starts no wave there.
TEST(InterDomain, CleanupAfterHealthyDisconnect) {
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

// The peer hangs during a healthy disconnect: the disconnect throws after its timeout and leaves the router waiting for
// the peer's marker, which the connect call refuses. The cleanup call then forces the router and confirms its drain.
TEST(InterDomain, CleanupAfterHealthyDisconnectTimesOut) {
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
            EXPECT_THROW(disconnect_inter_domain(d.ports[i], std::chrono::seconds(2)), std::runtime_error);
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::WAIT_PEER_MARKER)
                << d.ports[i].node << ": the disconnect forced itself";
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(d.ports[i], d.id, d.peer_end(i)->md, std::chrono::seconds(5)); }),
                HasSubstr(", not DRAIN"));
        }
        EXPECT_EQ(keys(d.cleanup(d.peer)), keys(d, cables));
        expect_confirmed(d, cables);
    }
    d.step("cleaned");
    if (d.is_failed()) {
        // Its router may have taken the healthy side's marker once running again, so only the end state is fixed.
        d.set_routers(cables, RouterCommand::RUN);
        d.cleanup(d.peer);
        for (size_t i : cables) {
            EXPECT_EQ(get_inter_domain_control(d.ports[i]).state, InterDomainState::DRAIN);
        }
    }
    d.step("done");
    d.close();
}

// One of the healthy domain's own routers does not take the forced command: the cleanup call throws at it, with its
// wave written, and forces no router after it. Run again, the router reaches DRAIN, and a repeated call resumes its
// wave, forces the others and confirms every router. The first call gets no markers. Needs a domain of more than one
// chip and more than one cable, so that a router follows the stuck one.
TEST(InterDomain, CleanupStopsAtAStuckRouter) {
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
        // the cleanup call visits the ports in d.ports' order, so the lowest index is the first it forces
        const size_t stuck = *std::min_element(cables.begin(), cables.end());
        d.set_routers({stuck}, RouterCommand::PAUSE);
        EXPECT_THAT(
            error_of([&] { d.cleanup(d.peer, false, std::chrono::seconds(3)); }),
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
        // RUN unparks it, but it never reports RUNNING: the pending forced command ends its traffic loop before the
        // router state is written, so this does not wait on that state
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

// The markers are withheld: the wave times out, the routers stay in DRAIN with the wave pending, and the connect
// call refuses them. A later call resumes the same wave: a count it did not write stays, here a host-written 0, where a
// restarted wave would read 1. With the markers then supplied, a last call confirms it. Needs a domain of more than one
// chip, where the exit chip's own count does not confirm the wave.
TEST(InterDomain, CleanupWaveTimeout) {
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

// The markers reach one router's wave and not the others': the call throws naming the others only, and the confirmed
// router has its drop counts recorded, so a later call leaves it alone and resumes only the others. The drop counts are
// host writes, nonzero so that their record shows. Needs a domain of more than one chip and more than one cable.
TEST(InterDomain, CleanupConfirmsSomeWaves) {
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

// The failed domain resumes after the healthy one has cleaned up, and sends: its packets reach the healthy domain's
// router in DRAIN, whose receiver drops and counts them. The connect call then refuses that router on the receiver's
// count alone, and a new cleanup confirms it again with that count recorded. The failed domain's own cleanup drops what
// its routers still hold, so every packet it sent is counted by one side or the other. TT_INTER_DOMAIN_FAILED_ID swaps
// the roles. Needs a chip besides the exit chip in the failed domain.
TEST(InterDomain, CleanupCountsPacketsFromTheFailedDomain) {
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

// A disconnect on a router at rest in DRAIN, never connected and after a completed disconnect, returns with nothing
// written. A FORCE_DISCONNECT request that reaches a router already in DRAIN, as a cleanup's does when the router got
// there between the call's read and its request, is finished there. Each leaves the router connectable, and the session
// after them carries traffic through the cable router's worker channel.
TEST(InterDomain, DisconnectInDrainLeavesThePortConnectable) {
    START_OR_SKIP(d);
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    std::vector<uint64_t> peer_chips;
    for (const auto& r : d.peer_rx) {
        peer_chips.push_back(r.asic);
    }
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

// A router left in CONNECT by a caller that went away: the peer's parameters and a CONNECT request written as the
// connect call writes them, and never waited on, while the peer does not connect. The cleanup call for the peer gives
// up the attempt and brings the router to DRAIN, and a connect after it succeeds at both ends.
TEST(InterDomain, CleanupRecoversARouterLeftConnecting) {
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

// A connect that times out, here towards a domain id no router answers, leaves the router in DRAIN with no unfinished
// request, its peer_domain_id as before the call and one more connect failure; a connect to the real peer right after
// succeeds.
TEST(InterDomain, ConnectTimeoutRestoresThePeer) {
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

// Every host call leaves its last request finished, and numbers its requests one above the last: a connect one, or two
// when it times out and aborts; a refused connect none; a disconnect one, or none on a router in DRAIN; a cleanup one
// per router it forces, none on a router already confirmed.
TEST(InterDomain, RequestsAreNumberedAndFinished) {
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

// A marker of the previous session reaches a router after its next connect began: the healthy domain forces its
// routers and connects again while the failed domain, still in the old session, disconnects, so its marker lands while
// the healthy domain's connect waits; its disconnect times out, it cleans up and connects. In the new session the
// healthy domain's disconnect waits for the failed domain's marker of that session: while the failed domain still
// serves, the call has not returned and the router waits in WAIT_PEER_MARKER. Then the failed domain disconnects and
// both calls succeed. TT_INTER_DOMAIN_FAILED_ID swaps the roles.
TEST(InterDomain, DisconnectIgnoresAnOldSessionMarker) {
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
                HasSubstr("no disconnect from the peer"));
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

// Packets of the old session reach a router while its next connect waits: the failed domain parks its routers with a
// batch queued, the healthy domain cleans up and connects again, and the failed domain then runs its routers, which
// send that batch from the old session into the connecting router. The healthy domain counts what arrives as drops; the
// failed domain cleans up, which drops the rest, and connects. Nothing of the old batch is delivered in the new
// session, and a batch each domain then sends lands whole. TT_INTER_DOMAIN_FAILED_ID swaps the roles. Needs a chip
// besides the exit chip in each domain.
TEST(InterDomain, ReconnectWhileThePeerStillSends) {
    START_OR_SKIP(d);
    if (d.my_rx.size() < 2 || d.peer_rx.size() < 2) {
        d.close();
        GTEST_SKIP() << "each domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const auto cables = d.cables();
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << d.peer;
    const size_t cable = cables.front();
    const auto& port = d.ports[cable];
    std::vector<uint64_t> peer_chips;
    for (const auto& r : d.peer_rx) {
        peer_chips.push_back(r.asic);
    }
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
        // the last packets can be dropped after the first confirmation, which then needs a new wave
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

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_cleanup_test
