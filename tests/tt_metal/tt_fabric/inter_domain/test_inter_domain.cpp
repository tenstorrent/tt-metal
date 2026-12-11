// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <enchantum/enchantum.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>

#include <fmt/ranges.h>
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
#include "tt_metal/fabric/fabric_telemetry_reader.hpp"

#include <internal/cluster.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"

namespace tt::tt_fabric::inter_domain_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
namespace fs = std::filesystem;

constexpr uint32_t kNumPackets = 4;  // per pair, each its domain's largest (domains' may differ)
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kSrcOffset = 4096;  // a sender's data, a pair after another
constexpr uint32_t kDstOffset = 4096;  // on kCore, a slot per sending chip
const CoreCoord kCore{0, 0};           // receives; the senders are on the cores after it

std::optional<uint32_t> env_u32(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::optional<uint32_t>(std::stoul(v)) : std::nullopt;
}

// TT_INTER_DOMAIN_PAYLOAD_BYTES: this domain's packet payload (the fabric's default otherwise)
FabricRouterConfig router_config_from_env() {
    FabricRouterConfig config{};
    if (const auto payload = env_u32("TT_INTER_DOMAIN_PAYLOAD_BYTES")) {
        config.max_packet_payload_size_bytes = *payload;
    }
    return config;
}

struct PortInfo {
    uint64_t asic = 0;
    uint32_t chan = 0;
    uint64_t peer_asic = 0;
    uint32_t peer_chan = 0;
    InterDomainMetadata md;
    uint32_t mesh = 0, chip = 0, plane = 0;
    uint32_t action = 0;  // its link's direction bit
};
struct RxInfo {
    uint32_t x = 0, y = 0, addr = 0;
    uint32_t mesh = 0, chip = 0;
};
// one process's side: its ports, its chips, its packets' payload, and what it sent (from, the chip it landed on, to)
struct Side {
    std::vector<PortInfo> ports;
    std::map<uint64_t, RxInfo> rx;
    uint32_t payload = 0;
    std::set<std::tuple<uint64_t, uint64_t, uint64_t>> sent;
};

void write_file(const fs::path& path, const std::string& text) {
    const fs::path tmp = path.string() + ".tmp";
    std::ofstream(tmp) << text;
    fs::rename(tmp, path);
}

void wait_file(const fs::path& path) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    while (!fs::exists(path)) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "no " << path;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

std::string to_text(const Side& s) {
    std::ostringstream o;
    for (const auto& p : s.ports) {
        o << "port " << p.asic << " " << p.chan << " " << p.peer_asic << " " << p.peer_chan << " " << p.md.domain_id
          << " " << p.md.vc2_receiver_channel_addr << " " << p.md.vc2_receiver_channel_slots << " "
          << p.md.max_packet_size_bytes << " " << p.md.layout_fingerprint << " " << p.mesh << " " << p.chip << " "
          << p.plane << " " << p.action << "\n";
    }
    for (const auto& [asic, r] : s.rx) {
        o << "rx " << asic << " " << r.x << " " << r.y << " " << r.addr << " " << r.mesh << " " << r.chip << "\n";
    }
    if (s.payload != 0) {
        o << "payload " << s.payload << "\n";
    }
    for (const auto& [from, via, to] : s.sent) {
        o << "sent " << from << " " << via << " " << to << "\n";
    }
    return o.str();
}

void from_text(const fs::path& path, Side& s) {
    std::ifstream in(path);
    std::string kind;
    while (in >> kind) {
        if (kind == "port") {
            PortInfo p;
            in >> p.asic >> p.chan >> p.peer_asic >> p.peer_chan >> p.md.domain_id >> p.md.vc2_receiver_channel_addr >>
                p.md.vc2_receiver_channel_slots >> p.md.max_packet_size_bytes >> p.md.layout_fingerprint >> p.mesh >>
                p.chip >> p.plane >> p.action;
            s.ports.push_back(p);
        } else if (kind == "rx") {
            uint64_t asic = 0;
            RxInfo r;
            in >> asic >> r.x >> r.y >> r.addr >> r.mesh >> r.chip;
            s.rx[asic] = r;
        } else if (kind == "payload") {
            uint32_t payload = 0;
            in >> payload;
            s.payload = std::max(s.payload, payload);
        } else {
            uint64_t from = 0, via = 0, to = 0;
            in >> from >> via >> to;
            s.sent.emplace(from, via, to);
        }
    }
}

// what `from` sends `to`
uint32_t pattern(uint32_t domain, uint64_t from, uint64_t to, uint32_t round, uint32_t i) {
    return (domain << 24) ^ (round << 20) ^ static_cast<uint32_t>(from * 2654435761u) ^
           static_cast<uint32_t>(to * 0x85EBCA77u) ^ (i * 0x9E3779B9u);
}

// a chip's slot: its index among its domain's chips
uint32_t slot_of(const Side& domain, uint64_t asic) {
    return static_cast<uint32_t>(std::distance(domain.rx.begin(), domain.rx.find(asic)));
}

// Packets each of this process's routers sent, by (chip, eth channel).
std::map<std::pair<FabricNodeId, chan_id_t>, uint64_t> packets_sent(
    const distributed::MeshDevice& mesh, const std::map<uint64_t, FabricNodeId>& node_of) {
    std::map<std::pair<FabricNodeId, chan_id_t>, uint64_t> sent;
    for (const auto& [_, node] : node_of) {
        try {
            for (const auto& sample : read_fabric_telemetry(mesh, node)) {
                if (sample.snapshot.dynamic_info) {
                    sent[{node, sample.channel_id}] = sample.snapshot.dynamic_info->tx_bandwidth.packets_sent;
                }
            }
        } catch (const std::exception& e) {
            log_error(tt::LogTest, "{}: no telemetry: {}", node, e.what());
        }
    }
    return sent;
}

// Each domain is one process per mesh, or per host of a mesh, of the MGD; processes meet through files in
// TT_INTER_DOMAIN_DIR.
//   - Sanity, AllPairs: every chip of each domain sends to every chip of the other, over a cable by the pair among
//   those
//     its mesh reaches (its own mesh's and its neighbours'): from the exit chip straight onto it, from its mesh VC0 to
//     the exit chip, from a neighbour VC0 then VC1 across the boundary; landing on the peer's chip, then VC2 across its
//     domain. A sending chip and cable at a time (Sanity), or all together (AllPairs).
//   - Routes: from each exit chip to every chip of the other domain, all together, then the packets each router sent
//     checked against VC2's routes over the domain's mesh (TT_METAL_FABRIC_TELEMETRY=1).
// Each domain sends its largest packets: where the other's are smaller (TT_INTER_DOMAIN_PAYLOAD_BYTES), its cable
// routers split them.
enum class Mode { Sanity, AllPairs, Routes };
void run(Mode mode) {
    const bool all_at_once = mode != Mode::Sanity;
    const auto domain = env_u32("TT_INTER_DOMAIN_ID");
    const auto peer_domain = env_u32("TT_INTER_DOMAIN_PEER_ID");
    const char* dir_env = std::getenv("TT_INTER_DOMAIN_DIR");
    if (!domain || !peer_domain || dir_env == nullptr) {
        GTEST_SKIP() << "needs a peer process: see run_inter_domain_sanity.sh";
    }
    ASSERT_TRUE(*domain < 256 && *peer_domain < 256) << "pattern() keeps a domain id in one byte";
    const fs::path dir(dir_env);

    // TT_INTER_DOMAIN_FABRIC: FABRIC_2D by default, or a torus
    const char* fabric_env = std::getenv("TT_INTER_DOMAIN_FABRIC");
    const auto fabric = enchantum::cast<FabricConfig>(fabric_env ? fabric_env : "FABRIC_2D");
    ASSERT_TRUE(fabric.has_value()) << "unknown TT_INTER_DOMAIN_FABRIC " << fabric_env;
    // TT_INTER_DOMAIN_PAYLOAD_BYTES: this domain's packet payload (the fabric's default otherwise); a peer with smaller
    // packets gets each of this one's split. TT_INTER_DOMAIN_FUSED=1: each packet's write fused with a semaphore
    // increment, the semaphore checked against the packets sent (and left at 0 otherwise).
    const FabricRouterConfig router_config = router_config_from_env();
    const bool fused = env_u32("TT_INTER_DOMAIN_FUSED").value_or(0) != 0;
    const uint32_t expected_increments = fused ? kNumPackets : 0;
    SetFabricConfig(
        *fabric,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::DISABLED,
        FabricUDMMode::DISABLED,
        FabricManagerMode::DEFAULT,
        router_config);
    auto mesh =
        distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
    const auto& control_plane = MetalContext::instance().get_control_plane();
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const auto meshes = mesh_graph.get_mesh_ids();
    const uint32_t my_mesh = *mesh->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
    const auto my_rank = control_plane.get_local_host_rank_id_binding();
    // a process: its domain, mesh and host rank
    using Process = std::tuple<uint32_t, uint32_t, uint32_t>;
    auto file = [&](const Process& p, const std::string& what) {
        const auto& [d, m, r] = p;
        return dir / fmt::format("d{}.m{}.r{}.{}", d, m, r, what);
    };
    auto mine = [&](const std::string& what) { return file({*domain, my_mesh, *my_rank}, what); };
    auto processes = [&](uint32_t d) {
        std::set<Process> all;
        for (MeshId m : meshes) {
            for (const auto& r : mesh_graph.get_host_ranks(m).values()) {
                all.emplace(d, *m, *r);
            }
        }
        return all;
    };
    // every process of domain d: each one's file
    auto gather = [&](uint32_t d, const std::string& what) {
        Side all;
        for (const auto& p : processes(d)) {
            wait_file(file(p, what));
            from_text(file(p, what), all);
        }
        return all;
    };

    std::map<uint64_t, distributed::MeshCoordinate> coord_of;
    std::map<uint64_t, IDevice*> device_of;
    std::map<uint64_t, tt::tt_fabric::FabricNodeId> node_of;
    for (const auto& coord : mesh_graph.get_coord_range(MeshId{my_mesh}, my_rank)) {
        const auto node = mesh->get_fabric_node_id(coord);
        const uint64_t asic = *tt::tt_metal::internal::get_chip_unique_id_from_fabric_node_id(*mesh, node);
        coord_of.emplace(asic, coord);
        device_of[asic] = mesh->get_view().impl().get_device(coord);
        node_of.emplace(asic, node);
        log_info(tt::LogTest, "domain {}: {} is device {}, asic {}", *domain, node, device_of[asic]->id(), asic);
    }

    Side me;
    std::vector<InterDomainPort> ports;
    for (const auto& port : get_inter_domain_ports(*mesh)) {
        if (port.has_router && port.link_trained) {  // a router whose link is down relays and never connects
            ports.push_back(port);
        }
    }
    for (const auto& port : ports) {
        me.ports.push_back(PortInfo{
            .asic = get_inter_domain_port_asic(port),
            .chan = port.eth_chan,
            .peer_asic = port.peer_asic,
            .peer_chan = port.peer_chan,
            .md = get_inter_domain_metadata(port, *domain),
            .mesh = *port.node.mesh_id,
            .chip = port.node.chip_id,
            .plane = port.plane,
            .action = 1u << control_plane.routing_direction_to_eth_direction(port.direction)});
        EXPECT_EQ(get_inter_domain_state(port), InterDomainState::DRAIN);
    }
    for (const auto& [asic, dev] : device_of) {
        const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
        const auto core = dev->worker_core_from_logical_core(kCore);
        const auto& node = node_of.at(asic);
        me.rx[asic] = RxInfo{
            static_cast<uint32_t>(core.x),
            static_cast<uint32_t>(core.y),
            base + kDstOffset,
            *node.mesh_id,
            node.chip_id};
    }
    me.payload = static_cast<uint32_t>(control_plane.get_fabric_context().get_fabric_max_payload_size_bytes());
    write_file(mine("meta"), to_text(me));
    const Side mine_all = gather(*domain, "meta");
    const Side peer = gather(*peer_domain, "meta");
    // what a chip of this domain sends each chip of the other, and receives from each; a slot per pair holds either
    const uint32_t packet_size = me.payload;
    const uint32_t peer_packet_size = peer.payload;
    const uint32_t bytes = kNumPackets * packet_size;
    const uint32_t peer_bytes = kNumPackets * peer_packet_size;
    const uint32_t slot_bytes = std::max(bytes, peer_bytes);
    log_info(
        tt::LogTest,
        "domain {}: {} B packets, domain {}'s {} B{}",
        *domain,
        packet_size,
        *peer_domain,
        peer_packet_size,
        fused ? ", fused with a semaphore increment" : "");

    // every cable of this domain (the lower domain's lowest channel where chips have several), and the port where
    // this process has it
    struct Cable {
        PortInfo exit;
        PortInfo peer;
        std::optional<InterDomainPort> port;
        uint32_t rank = 0;
    };
    std::map<std::pair<uint64_t, uint64_t>, Cable> cables;
    for (const auto& p : mine_all.ports) {
        for (const auto& q : peer.ports) {
            if (q.asic != p.peer_asic || q.chan != p.peer_chan || q.peer_asic != p.asic || q.peer_chan != p.chan) {
                continue;
            }
            const bool lower = *domain < *peer_domain;
            const uint32_t rank = lower ? p.chan : q.chan;
            // keyed alike in both domains: each connects (which waits for the peer's end) in the same order
            const auto key = lower ? std::pair{p.asic, q.asic} : std::pair{q.asic, p.asic};
            auto it = cables.find(key);
            if (it == cables.end() || rank < it->second.rank) {
                cables[key] = Cable{p, q, std::nullopt, rank};
            }
        }
    }
    for (auto& [_, cable] : cables) {
        for (size_t i = 0; i < ports.size(); ++i) {
            if (me.ports[i].asic == cable.exit.asic && me.ports[i].chan == cable.exit.chan) {
                cable.port = ports[i];
            }
        }
    }
    ASSERT_FALSE(cables.empty()) << "no cable to domain " << *peer_domain;
    const bool check_routes =
        mode == Mode::Routes && MetalContext::instance().rtoptions().get_enable_fabric_telemetry();

    // a slot per peer chip, then a semaphore per peer chip (16 B apart)
    const uint32_t region = static_cast<uint32_t>(peer.rx.size()) * (slot_bytes + 16);
    auto sem_offset = [&](size_t senders, uint32_t slot) {
        return static_cast<uint32_t>(senders) * slot_bytes + slot * 16;
    };
    const uint32_t rounds = env_u32("TT_INTER_DOMAIN_ROUNDS").value_or(2);
    for (uint32_t round = 0; round < rounds; ++round) {
        // both domains' processes: a mesh can send over another's cable
        auto step = [&](const std::string& what) {
            log_info(tt::LogTest, "domain {} mesh {} round {}: {}", *domain, my_mesh, round, what);
            write_file(mine(std::to_string(round) + "." + what), "");
            for (uint32_t d : {*domain, *peer_domain}) {
                for (const auto& p : processes(d)) {
                    wait_file(file(p, std::to_string(round) + "." + what));
                }
            }
        };
        for (const auto& [asic, dev] : device_of) {
            std::vector<uint32_t> zeros(region / 4, 0);
            tt::tt_metal::detail::WriteToDeviceL1(dev, kCore, me.rx.at(asic).addr, zeros);
        }
        step("ready");

        for (const auto& [_, cable] : cables) {
            if (!cable.port) {
                continue;
            }
            log_info(
                tt::LogTest,
                "domain {}: cable {} chan {} {} plane {} to asic {} chan {}",
                *domain,
                cable.port->node,
                cable.port->eth_chan,
                enchantum::to_string(cable.port->direction),
                cable.port->plane,
                cable.peer.asic,
                cable.peer.chan);
            connect_inter_domain(*cable.port, *domain, cable.peer.md);
            EXPECT_EQ(get_inter_domain_state(*cable.port), InterDomainState::SERVICE_TRAFFIC);
        }
        // a cable router's worker credits and first stream registers (its receivers', then credits): idle now, and
        // again once its traffic has drained
        const auto at_rest = [&](const InterDomainPort& port) {
            const auto& cluster = MetalContext::instance().get_cluster();
            const auto it =
                std::find_if(node_of.begin(), node_of.end(), [&](const auto& kv) { return kv.second == port.node; });
            const auto chip = device_of.at(it->first)->id();
            std::vector<uint32_t> counts;
            for (uint32_t stream :
                 {tt::tt_fabric::connection_interface::sender_channel_0_free_slots_stream_id, 4u, 5u, 6u}) {
                uint32_t value = 0;
                cluster.read_reg(
                    &value,
                    tt_cxy_pair(chip, cluster.get_virtual_eth_core_from_channel(chip, port.eth_chan)),
                    0xFFB40000 + 0x1000 * stream + 4 * 297);
                counts.push_back(value & ((1u << 17) - 1));
            }
            return counts;
        };
        std::map<std::pair<uint64_t, uint64_t>, std::vector<uint32_t>> idle;
        for (const auto& [key, cable] : cables) {
            if (cable.port) {
                idle[key] = at_rest(*cable.port);
            }
        }
        const auto before = check_routes ? packets_sent(*mesh, node_of) : decltype(packets_sent(*mesh, node_of)){};
        step("connected");

        // one worker per sending chip and cable, sending to each of `to` in turn
        struct Send {
            uint64_t from;
            const Cable* cable;
            std::vector<uint64_t> to;
        };
        std::vector<Send> sends;
        // the cables this mesh reaches: its own and its neighbours' (VC1 crosses one mesh boundary, as intermesh
        // traffic does)
        std::set<uint32_t> reach{my_mesh};
        for (const auto& chip : mesh_graph.get_inter_mesh_connectivity()[my_mesh]) {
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
                tt::LogTest, "domain {} mesh {}: no cable within one mesh boundary, sends nothing", *domain, my_mesh);
        }
        if (mode == Mode::Routes) {
            for (const auto& [_, cable] : cables) {
                if (cable.port) {
                    Send send{cable.exit.asic, &cable, {}};
                    for (const auto& [to, _] : peer.rx) {
                        send.to.push_back(to);
                    }
                    sends.push_back(send);
                }
            }
        } else if (!by_index.empty()) {
            for (const auto& [from, _] : device_of) {
                std::map<const Cable*, Send> by_cable;
                uint32_t d = 0;
                for (const auto& [to, _] : peer.rx) {
                    const Cable* cable = by_index[(slot_of(mine_all, from) + d++) % by_index.size()];
                    by_cable.try_emplace(cable, Send{from, cable, {}}).first->second.to.push_back(to);
                }
                for (auto& [_, send] : by_cable) {
                    sends.push_back(std::move(send));
                }
            }
        }
        Side sent;
        // all at once: in waves, each chip's sends a core each; a chip's next send in the next wave, as two could share
        // a router's worker channel (one worker at a time). Routes' sends each have their cable's own: one wave.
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
                for (uint32_t i = 0; i < bytes / 4; ++i) {
                    data.push_back(pattern(*domain, send.from, to, round, i));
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
            } else if (exit.mesh == my_mesh) {
                route = 1;
            }
            std::vector<uint32_t> args = {
                base + kSrcOffset,
                base + kHeaderOffset,
                kNumPackets,
                packet_size,
                static_cast<uint32_t>(fused),
                route,
                exit.chip,
                exit.mesh,
                exit.action};
            args.push_back(static_cast<uint32_t>(send.to.size()));
            for (uint64_t to : send.to) {
                const auto& rx = peer.rx.at(to);
                const uint32_t slot = slot_of(mine_all, send.from);
                args.insert(
                    args.end(),
                    {rx.x,
                     rx.y,
                     rx.addr + slot * slot_bytes,
                     rx.mesh,
                     rx.chip,
                     rx.addr + sem_offset(mine_all.rx.size(), slot)});
                sent.sent.emplace(send.from, send.cable->peer.asic, to);
            }
            if (route == 0) {
                append_inter_domain_connection_rt_args(*send.cable->port, program, core, args);
            } else {
                append_fabric_connection_rt_args(
                    *mesh,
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
                    *domain,
                    send.from,
                    send.to.size(),
                    send.cable->peer.asic,
                    route == 0   ? "on the exit chip"
                    : route == 1 ? "this mesh"
                                 : "another mesh");
                distributed::MeshWorkload workload;
                workload.add_program(distributed::MeshCoordinateRange(coord_of.at(send.from)), std::move(single));
                distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(0), workload, true);
            }
        }
        for (auto& [_, programs] : waves) {
            distributed::MeshWorkload workload;
            for (auto& [asic, program] : programs) {
                workload.add_program(distributed::MeshCoordinateRange(coord_of.at(asic)), std::move(program));
            }
            // not waited on until the checks: where a send stalls, the routers' counts show the link
            distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(0), workload, false);
        }
        log_info(tt::LogTest, "domain {} mesh {} round {}: {} sends", *domain, my_mesh, round, sent.sent.size());
        write_file(mine(std::to_string(round) + ".sent"), to_text(sent));
        const Side expected = gather(*peer_domain, std::to_string(round) + ".sent");

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(env_u32("TT_INTER_DOMAIN_DEADLINE_S").value_or(30));
        uint32_t checked = 0;
        for (const auto& [from, via, to] : expected.sent) {
            if (!device_of.contains(to)) {
                continue;
            }
            // a packet of the peer's, or a piece of one where this domain's packets are smaller
            const uint32_t piece_words = std::min(packet_size, peer_packet_size) / 4;
            const uint32_t addr = me.rx.at(to).addr + slot_of(peer, from) * slot_bytes;
            const uint32_t sem_addr = me.rx.at(to).addr + sem_offset(peer.rx.size(), slot_of(peer, from));
            uint32_t wrong = 0;
            uint32_t increments = 0;
            while (true) {
                std::vector<uint32_t> got;
                std::vector<uint32_t> sem;
                try {
                    tt::tt_metal::detail::ReadFromDeviceL1(device_of.at(to), kCore, addr, peer_bytes, got);
                    tt::tt_metal::detail::ReadFromDeviceL1(device_of.at(to), kCore, sem_addr, 4, sem);
                } catch (const std::exception& e) {
                    log_error(tt::LogTest, "{}: unreadable: {}", node_of.at(to), e.what());
                    got.assign(peer_bytes / 4, 0);
                    sem.assign(1, 0);
                }
                wrong = 0;
                for (uint32_t i = 0; i < peer_bytes / 4; ++i) {
                    wrong += got[i] != pattern(*peer_domain, from, to, round, i);
                }
                increments = sem[0];
                if (wrong == 0 && increments == expected_increments) {
                    break;
                }
                if (std::chrono::steady_clock::now() > deadline) {
                    // each wrong piece: stale (zero or last round's), or whose data it holds
                    std::map<std::string, uint32_t> kinds;
                    for (uint32_t p = 0; p < peer_bytes / 4; p += piece_words) {
                        if (got[p] == pattern(*peer_domain, from, to, round, p)) {
                            continue;
                        }
                        std::string kind = "other";
                        if (got[p] == 0 || (round > 0 && got[p] == pattern(*peer_domain, from, to, round - 1, p))) {
                            kind = "stale";
                        }
                        for (const auto& [asic, _] : peer.rx) {
                            for (const auto& [dst, _] : mine_all.rx) {
                                for (uint32_t j = 0; j < peer_bytes / 4; j += piece_words) {
                                    if (got[p] == pattern(*peer_domain, asic, dst, round, j)) {
                                        kind = fmt::format("asic {} to asic {} byte {}", asic, dst, j * 4);
                                    }
                                }
                            }
                        }
                        kinds[fmt::format("byte {}: {}", p * 4, kind)]++;
                    }
                    for (const auto& [kind, n] : kinds) {
                        log_error(tt::LogTest, "chip {} from asic {}: {}", node_of.at(to), from, kind);
                    }
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ++checked;
            EXPECT_EQ(wrong, 0u) << "round " << round << ": chip " << to << " " << node_of.at(to) << " from asic "
                                 << from << " landing on " << via << ": " << wrong << " of " << peer_bytes / 4
                                 << " words wrong";
            EXPECT_EQ(increments, expected_increments)
                << "round " << round << ": chip " << to << " " << node_of.at(to) << " from asic " << from
                << ": semaphore increments, one a fused packet sent";
        }
        log_info(tt::LogTest, "domain {} mesh {} round {}: checked {} sends", *domain, my_mesh, round, checked);
        if (mode != Mode::Routes) {
            std::set<uint64_t> senders;
            for (const auto& [from, via, to] : expected.sent) {
                senders.insert(from);
            }
            EXPECT_EQ(checked, device_of.size() * senders.size())
                << "round " << round << ": every sending peer chip to each here";
        }

        if (check_routes) {
            // VC2 over the domain's mesh, Y then X from the landing chip: the packets each of this process's routers
            // forwards to a neighbour in the domain, counted, against what each one sent
            const auto& dm = control_plane.get_fabric_context().get_inter_domain_mesh();
            const uint32_t cols = dm.shape()[1];
            std::map<ChipId, FabricNodeId> at_domain_chip;
            for (const auto& [node, chip] : dm.domain_chip) {
                at_domain_chip.emplace(chip, node);
            }
            std::map<std::pair<FabricNodeId, FabricNodeId>, uint64_t> predicted;
            uint32_t longest = 0;
            auto node_at = [&](uint64_t asic) {
                const auto& rx = mine_all.rx.at(asic);
                return FabricNodeId(MeshId{rx.mesh}, rx.chip);
            };
            for (const auto& [from, via, to] : expected.sent) {
                const auto a = dm.domain_chip.at(node_at(via));
                const auto b = dm.domain_chip.at(node_at(to));
                int y = a / cols, x = a % cols;
                const int dy = b / cols, dx = b % cols;
                longest = std::max<uint32_t>(longest, std::abs(y - dy) + std::abs(x - dx));
                while (y != dy || x != dx) {
                    const int ny = y != dy ? y + (dy > y ? 1 : -1) : y;
                    const int nx = y != dy ? x : x + (dx > x ? 1 : -1);
                    // a peer packet larger than this domain's arrives as pieces
                    predicted[{at_domain_chip.at(y * cols + x), at_domain_chip.at(ny * cols + nx)}] +=
                        kNumPackets * ((peer_packet_size + packet_size - 1) / packet_size);
                    y = ny;
                    x = nx;
                }
            }
            step("landed");  // other meshes' traffic may still cross these routers until every process has received
            const auto after = packets_sent(*mesh, node_of);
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
            log_info(
                tt::LogTest,
                "domain {} mesh {} round {}: {} links match VC2's routes over the {}x{} domain, longest {} hops",
                *domain,
                my_mesh,
                round,
                links,
                dm.shape()[0],
                cols,
                longest);
        }
        if (all_at_once) {
            distributed::Finish(mesh->mesh_command_queue(0));
        }
        step("received");

        // no error handling yet: each cable's router drains, its worker credited back and nothing left to land, first
        for (const auto& [key, cable] : cables) {
            if (!cable.port) {
                continue;
            }
            while (at_rest(*cable.port) != idle.at(key)) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                    << "cable " << cable.port->node << " never drained: ["
                    << fmt::format("{}", fmt::join(at_rest(*cable.port), ",")) << "], at rest ["
                    << fmt::format("{}", fmt::join(idle.at(key), ",")) << "]";
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        step("drained");

        for (const auto& [_, cable] : cables) {
            if (cable.port) {
                EXPECT_EQ(get_inter_domain_oversized_drops(*cable.port), 0u)
                    << "cable " << cable.port->node << " chan " << cable.port->eth_chan;
                disconnect_inter_domain(*cable.port);
                EXPECT_EQ(get_inter_domain_state(*cable.port), InterDomainState::DRAIN);
            }
        }
        step("done");
    }
    mesh->close();
    SetFabricConfig(FabricConfig::DISABLED);
}

TEST(InterDomain, Sanity) { run(Mode::Sanity); }

TEST(InterDomain, AllPairs) { run(Mode::AllPairs); }

TEST(InterDomain, AllAtOnce) { run(Mode::Routes); }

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
// after the slots, a semaphore per slot (16 B apart), for fused writes
constexpr uint32_t kRelaySemOffset = kRelayMaxSlots * kRelayBytes;
constexpr uint32_t kRelayRegionBytes = kRelaySemOffset + kRelayMaxSlots * 16;

struct RoutedPort {
    uint64_t asic = 0;
    uint32_t chan = 0;
    uint64_t peer_asic = 0;
    uint32_t peer_chan = 0;
    uint32_t plane = 0;
    bool live = true;
    bool owned = true;  // its plane has a domain router (else an aux router: more links than planes)
    InterDomainMetadata md;
    int32_t split_owner = -1;  // an aux port: the chan of the same-side port owning a plane that splits onto it
};

// One stream sent by itself into a domain, to see which plane its landing chip forwards it on (scenarios 2 and 3)
struct Probe {
    uint64_t from_asic = 0;  // the sending domain's port it leaves by
    uint32_t from_chan = 0;
    uint64_t to_asic = 0;
    uint64_t landing_asic = 0;
    uint32_t own_chan = 0;    // the landing chip's router toward to_asic on the plane it lands on (even chips stay)
    uint32_t other_chan = 0;  // ... on the plane odd chips move to: the scatter partner's, or the split aux link's
    bool scatter = true;      // scenario 2 (else 3)
    bool odd = false;
};

// One stream a side sends: to its peer's chip `to`, into slot `slot` there.
struct Stream {
    uint64_t to = 0;
    uint32_t slot = 0;
};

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
        enchantum::to_string(get_inter_domain_state(port)),
        status,
        semaphores);
}

// Waits for every routed port's router to settle: DRAIN where its link is up, RELAY where it relays.
bool wait_settled(const std::vector<InterDomainPort>& ports) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto settled = [](const InterDomainPort& p) {
        return get_inter_domain_state(p) == (p.link_trained ? InterDomainState::DRAIN : InterDomainState::RELAY);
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

uint32_t relay_pattern(uint32_t domain, uint32_t slot, uint32_t round, uint32_t i) {
    return (domain << 24) ^ (slot << 16) ^ (round << 12) ^ (i * 0x9E3779B9u);
}

// Each fabric router's packets sent over its link so far, by (asic, eth channel); empty without telemetry.
std::map<std::pair<uint64_t, uint32_t>, uint64_t> packets_sent_by_asic(
    const distributed::MeshDevice& mesh, const std::map<uint64_t, tt::tt_fabric::FabricNodeId>& node_of) {
    std::map<std::pair<uint64_t, uint32_t>, uint64_t> sent;
    for (const auto& [asic, node] : node_of) {
        for (const auto& sample : read_fabric_telemetry(mesh, node)) {
            if (sample.snapshot.dynamic_info &&
                telemetry_stat_enabled(
                    sample.snapshot.static_info.supported_stats, FabricTelemetryStatistic::Bandwidth)) {
                sent[{asic, sample.channel_id}] = sample.snapshot.dynamic_info->tx_bandwidth.packets_sent;
            }
        }
    }
    return sent;
}

TEST(InterDomain, RelayingPlanes) {
    const auto domain = env_u32("TT_INTER_DOMAIN_ID");
    const auto peer_domain = env_u32("TT_INTER_DOMAIN_PEER_ID");
    const char* dir_env = std::getenv("TT_INTER_DOMAIN_DIR");
    if (!domain || !peer_domain || dir_env == nullptr) {
        GTEST_SKIP() << "needs a peer process: see run_inter_domain_sanity.sh";
    }
    const bool planes_down = !MetalContext::instance().rtoptions().get_fabric_inter_domain_down_planes().empty();
    const bool fewer_planes = env_u32("TT_INTER_DOMAIN_ROUTING_PLANES_1").has_value() ||
                              env_u32("TT_INTER_DOMAIN_ROUTING_PLANES_2").has_value();
    // TT_INTER_DOMAIN_AS_FOUND=1: the topology's own mismatches (a Galaxy's sides with more links than planes have aux
    // routers with no knob set)
    const bool as_found = env_u32("TT_INTER_DOMAIN_AS_FOUND").value_or(0) == 1;
    if (!planes_down && !fewer_planes && !as_found) {
        GTEST_SKIP() << "needs TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES, TT_INTER_DOMAIN_ROUTING_PLANES_<domain> or "
                        "TT_INTER_DOMAIN_AS_FOUND=1";
    }
    const fs::path dir(dir_env);

    // scenario 3: this domain routes on fewer planes than it has links. TT_INTER_DOMAIN_PAYLOAD_BYTES: this domain's
    // packet payload (the fabric's default otherwise); its relay packets are no larger, and a peer with smaller packets
    // gets them split, by the routers owning planes and their aux routers alike.
    const auto routing_planes = env_u32(("TT_INTER_DOMAIN_ROUTING_PLANES_" + std::to_string(*domain)).c_str());
    const FabricRouterConfig router_config = router_config_from_env();
    // TT_INTER_DOMAIN_FUSED=1: each packet's write fused with an increment of its slot's semaphore
    const bool fused = env_u32("TT_INTER_DOMAIN_FUSED").value_or(0) != 0;
    SetFabricConfig(
        FabricConfig::FABRIC_2D,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        routing_planes ? std::optional<uint8_t>(*routing_planes) : std::nullopt,
        FabricTensixConfig::DISABLED,
        FabricUDMMode::DISABLED,
        FabricManagerMode::DEFAULT,
        router_config);
    auto mesh =
        distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::SystemMesh::instance().shape()));
    const auto& mesh_graph = MetalContext::instance().get_control_plane().get_mesh_graph();
    const uint32_t my_mesh = *mesh->get_fabric_node_id(distributed::MeshCoordinate(0, 0)).mesh_id;
    const auto my_rank = MetalContext::instance().get_control_plane().get_local_host_rank_id_binding();
    // A domain may run several processes (a mesh, or a mesh's host rank, each): each writes its own files, and reads
    // all of the peer domain's
    using Process = std::tuple<uint32_t, uint32_t, uint32_t>;  // domain, mesh, host rank
    auto file = [&](const Process& p, const std::string& what) {
        const auto& [d, m, r] = p;
        return dir / fmt::format("d{}.m{}.r{}.{}", d, m, r, what);
    };
    const Process me{*domain, my_mesh, *my_rank};
    auto mine = [&](const std::string& what) { return file(me, what); };
    auto processes = [&](uint32_t d) {
        std::vector<Process> all;
        for (MeshId m : mesh_graph.get_mesh_ids()) {
            for (const auto& r : mesh_graph.get_host_ranks(m).values()) {
                all.emplace_back(d, *m, *r);
            }
        }
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        return all;
    };
    // every process of both domains has written `what`
    auto wait_all = [&](const std::string& what) {
        for (uint32_t d : {*domain, *peer_domain}) {
            for (const auto& p : processes(d)) {
                wait_file(file(p, what));
            }
        }
    };
    std::map<uint64_t, distributed::MeshCoordinate> coord_of;
    std::map<uint64_t, IDevice*> device_of;
    std::map<uint64_t, tt::tt_fabric::FabricNodeId> node_of;
    for (const auto& coord : mesh_graph.get_coord_range(MeshId{my_mesh}, my_rank)) {
        const auto node = mesh->get_fabric_node_id(coord);
        const uint64_t asic = *tt::tt_metal::internal::get_chip_unique_id_from_fabric_node_id(*mesh, node);
        coord_of.emplace(asic, coord);
        device_of[asic] = mesh->get_view().impl().get_device(coord);
        node_of.emplace(asic, node);
    }

    // routed ports, in (asic, chan) order: a stream's slot is its port's index
    std::vector<InterDomainPort> ports;
    std::vector<RoutedPort> mine_routed;
    for (const auto& port : get_inter_domain_ports(*mesh)) {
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
            .chan = port.eth_chan,
            .peer_asic = port.peer_asic,
            .peer_chan = port.peer_chan,
            .plane = port.plane,
            .live = port.link_trained,
            .owned = port.owns_plane,
            .md = get_inter_domain_metadata(port, *domain),
            .split_owner = port.split_owner_chan ? static_cast<int32_t>(*port.split_owner_chan) : -1});
        EXPECT_EQ(get_inter_domain_state(port), port.link_trained ? InterDomainState::DRAIN : InterDomainState::RELAY)
            << port.node << " chan " << int(port.eth_chan);
        relaying += !port.link_trained;
    }
    log_info(tt::LogTest, "domain {} mesh {}: {} routed ports, {} relaying", *domain, my_mesh, ports.size(), relaying);

    std::map<uint64_t, RxInfo> rx;
    for (const auto& [asic, dev] : device_of) {
        const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
        const auto core = dev->worker_core_from_logical_core(kCore);
        const auto& node = node_of.at(asic);
        rx[asic] = RxInfo{
            static_cast<uint32_t>(core.x),
            static_cast<uint32_t>(core.y),
            base + kRelayDstOffset,
            *node.mesh_id,
            node.chip_id};
    }
    {
        std::ostringstream o;
        for (const auto& p : mine_routed) {
            o << "port " << p.asic << " " << p.chan << " " << p.peer_asic << " " << p.peer_chan << " " << p.plane << " "
              << p.live << " " << p.owned << " " << p.md.domain_id << " " << p.md.vc2_receiver_channel_addr << " "
              << p.md.vc2_receiver_channel_slots << " " << p.md.max_packet_size_bytes << " " << p.md.layout_fingerprint
              << " " << p.split_owner << "\n";
        }
        for (const auto& [asic, r] : rx) {
            o << "rx " << asic << " " << r.x << " " << r.y << " " << r.addr << " " << r.mesh << " " << r.chip << "\n";
        }
        write_file(mine("relay.meta"), o.str());
    }
    // a domain's routed ports, all its processes', in (asic, chan) order
    auto gather = [&](uint32_t d, std::map<uint64_t, RxInfo>& all_rx) {
        std::vector<RoutedPort> all;
        for (const auto& p : processes(d)) {
            wait_file(file(p, "relay.meta"));
            std::ifstream in(file(p, "relay.meta"));
            std::string kind;
            while (in >> kind) {
                if (kind == "port") {
                    RoutedPort q;
                    in >> q.asic >> q.chan >> q.peer_asic >> q.peer_chan >> q.plane >> q.live >> q.owned >>
                        q.md.domain_id >> q.md.vc2_receiver_channel_addr >> q.md.vc2_receiver_channel_slots >>
                        q.md.max_packet_size_bytes >> q.md.layout_fingerprint >> q.split_owner;
                    all.push_back(q);
                } else {
                    uint64_t asic = 0;
                    RxInfo r;
                    in >> asic >> r.x >> r.y >> r.addr >> r.mesh >> r.chip;
                    all_rx[asic] = r;
                }
            }
        }
        std::sort(all.begin(), all.end(), [](const RoutedPort& a, const RoutedPort& b) {
            return std::pair{a.asic, a.chan} < std::pair{b.asic, b.chan};
        });
        return all;
    };
    std::map<uint64_t, RxInfo> domain_rx;
    const std::vector<RoutedPort> domain_routed = gather(*domain, domain_rx);
    std::map<uint64_t, RxInfo> peer_rx;
    const std::vector<RoutedPort> peer_routed = gather(*peer_domain, peer_rx);
    // those of a domain's ports that lead into the other domain (not to a mesh of its own, or a chip in neither): a
    // stream's slot is its port's index here, times three
    auto into = [](const std::vector<RoutedPort>& routed, const std::map<uint64_t, RxInfo>& other_rx) {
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
    // each domain's relay packets: kRelayPacketSize, or its payload where smaller (a slot is its header and payload,
    // the header the same in both domains); a stream is kRelayPackets of them
    ASSERT_FALSE(mine_routed.empty() || peer_routed.empty());
    const auto payload = static_cast<uint32_t>(
        MetalContext::instance().get_control_plane().get_fabric_context().get_fabric_max_payload_size_bytes());
    const uint32_t header_bytes = mine_routed.front().md.max_packet_size_bytes - payload;
    const uint32_t peer_payload = peer_routed.front().md.max_packet_size_bytes - header_bytes;
    const uint32_t relay_packet = std::min(kRelayPacketSize, payload);
    const uint32_t relay_bytes = kRelayPackets * relay_packet;
    const uint32_t peer_relay_bytes = kRelayPackets * std::min(kRelayPacketSize, peer_payload);
    log_info(
        tt::LogTest,
        "domain {}: {} B payload, {} B relay packets; peer domain {}: {} B payload",
        *domain,
        payload,
        relay_packet,
        *peer_domain,
        peer_payload);
    // a plane down: a relaying router in either domain (a domain whose down links are past its chips' planes has no
    // router on them, so none relays there)
    if (planes_down) {
        const auto relays = [](const std::vector<RoutedPort>& v) {
            return std::any_of(v.begin(), v.end(), [](const RoutedPort& p) { return !p.live; });
        };
        ASSERT_TRUE(relays(domain_routed) || relays(peer_routed))
            << "no relaying router in either domain: is a plane down?";
    }
    // this process's port i sends into slots slot_base[i] + 0..2 (where it leads into the peer domain)
    std::vector<uint32_t> slot_base;
    for (const auto& p : mine_routed) {
        const auto it = std::find_if(domain_slotted.begin(), domain_slotted.end(), [&](const RoutedPort& q) {
            return q.asic == p.asic && q.chan == p.chan;
        });
        slot_base.push_back(it == domain_slotted.end() ? ~0u : 3 * static_cast<uint32_t>(it - domain_slotted.begin()));
    }

    // every live link, matched to its far end; both ends must agree it is live
    std::vector<std::pair<InterDomainPort, RoutedPort>> cables;
    for (size_t i = 0; i < ports.size(); ++i) {
        const auto& p = mine_routed[i];
        for (const auto& q : peer_routed) {
            if (q.asic == p.peer_asic && q.chan == p.peer_chan && q.peer_asic == p.asic && q.peer_chan == p.chan) {
                ASSERT_EQ(q.live, p.live) << "the two ends of chan " << p.chan << " disagree on whether it is down";
                if (p.live) {
                    cables.emplace_back(ports[i], q);
                }
            }
        }
    }
    ASSERT_TRUE(!cables.empty() || ports.empty())
        << "domain " << *domain << " mesh " << my_mesh << ": routed ports but no live cable";
    // connects and disconnects block on the far end: both domains take the links in one order, the lower domain's end's
    std::sort(cables.begin(), cables.end(), [lower = *domain < *peer_domain](const auto& a, const auto& b) {
        const auto key = [lower](const std::pair<InterDomainPort, RoutedPort>& c) {
            return lower ? std::pair{c.second.peer_asic, uint32_t(c.second.peer_chan)}
                         : std::pair{c.second.asic, uint32_t(c.second.chan)};
        };
        return key(a) < key(b);
    });

    const auto& control_plane = MetalContext::instance().get_control_plane();
    const uint32_t rounds = env_u32("TT_INTER_DOMAIN_ROUNDS").value_or(2);

    // The last round sends probes, one at a time: a stream into the peer's chip other than the one it lands on. Only
    // it is in flight, so the landing chip's routers toward its destination show the plane it took: even chips stay
    // on the plane they land on, odd ones move to the scatter partner's plane (scenario 2, by chip; by address, both)
    // or, split off by the peer, arrive on its aux link's plane (scenario 3). Each domain plans the probes into
    // itself (it knows its routing); the peer sends them.
    auto find_port = [](const std::vector<RoutedPort>& v, uint64_t asic, uint32_t chan) -> const RoutedPort* {
        const auto it =
            std::find_if(v.begin(), v.end(), [&](const RoutedPort& p) { return p.asic == asic && p.chan == chan; });
        return it == v.end() ? nullptr : &*it;
    };
    std::vector<Probe> probes_into_me;
    if (!MetalContext::instance().rtoptions().get_enable_fabric_telemetry()) {
        log_warning(
            tt::LogTest,
            "no fabric telemetry (TT_METAL_FABRIC_TELEMETRY, on the domain's own links): the scatter check is skipped");
    } else {
        // An arrival crosses the domain on VC2, which routes on the domain's own grid. Where that is the workload's one
        // mesh, the workload's routing gives the landing chip's first hop; where the workload splits the domain into
        // meshes, it does only toward a neighbor on both (the link between them is the first hop on either grid).
        const auto& domain_grid = control_plane.get_fabric_context().get_inter_domain_mesh();
        const bool one_grid = !domain_grid.translates();
        // one even and one odd destination off the landing chip, where its first hop has both planes
        auto plan = [&](const RoutedPort& from, uint64_t landing_asic, uint32_t own, uint32_t other, bool scatter) {
            const auto& landing = node_of.at(landing_asic);
            std::array<bool, 2> have{};
            for (const auto& [to_asic, to] : node_of) {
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
                probes_into_me.push_back(
                    Probe{from.asic, from.chan, to_asic, landing_asic, chans[own], chans[other], scatter, odd});
                have[odd] = true;
            }
        };
        // scenario 2: a live link here whose side has a down one lands on its plane and scatters onto the down one's
        // (the down planes in order relay into the live ones in order)
        std::map<std::pair<uint64_t, uint64_t>, std::pair<std::vector<const RoutedPort*>, std::vector<uint32_t>>> sides;
        for (const auto& p : mine_routed) {
            auto& [live, down] = sides[{p.asic, p.peer_asic}];
            if (p.live) {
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
                if (live[k]->owned && from != nullptr && from->live) {
                    plan(*from, live[k]->asic, live[k]->plane, down[k], true);
                }
            }
        }
        // scenario 3: the peer's port owning a plane splits onto its aux link where that link's end here owns one
        for (const auto& x : peer_routed) {
            if (!x.live || x.owned || x.split_owner < 0) {
                continue;
            }
            const auto* lx = find_port(mine_routed, x.peer_asic, x.peer_chan);
            const auto* o = find_port(peer_routed, x.asic, static_cast<uint32_t>(x.split_owner));
            const auto* lo = o != nullptr ? find_port(mine_routed, o->peer_asic, o->peer_chan) : nullptr;
            if (lx != nullptr && lx->owned && o != nullptr && o->live && lo != nullptr && lo->owned &&
                lo->asic == lx->asic) {
                plan(*o, lx->asic, lo->plane, lx->plane, false);
            }
        }
    }
    {
        std::ostringstream o;
        for (const auto& pr : probes_into_me) {
            o << pr.from_asic << " " << pr.from_chan << " " << pr.to_asic << " " << pr.landing_asic << " "
              << pr.own_chan << " " << pr.other_chan << " " << pr.scatter << " " << pr.odd << "\n";
        }
        write_file(mine("relay.probes"), o.str());
    }
    // every process takes all the probes in one order: those into the lower domain first, by planning process.
    // Each is checked by the process that planned it, and sent by the peer's process that has its port.
    enum class Role { Check, Send, None };
    std::vector<std::pair<Role, Probe>> probes;
    for (uint32_t d : {std::min(*domain, *peer_domain), std::max(*domain, *peer_domain)}) {
        for (const auto& p : processes(d)) {
            wait_file(file(p, "relay.probes"));
            std::ifstream in(file(p, "relay.probes"));
            Probe pr;
            while (in >> pr.from_asic >> pr.from_chan >> pr.to_asic >> pr.landing_asic >> pr.own_chan >>
                   pr.other_chan >> pr.scatter >> pr.odd) {
                Role role = Role::None;
                if (p == me) {
                    role = Role::Check;
                } else if (d == *peer_domain && device_of.contains(pr.from_asic)) {
                    role = Role::Send;
                }
                probes.emplace_back(role, pr);
            }
        }
    }
    log_info(
        tt::LogTest,
        "domain {} mesh {}: {} probes, {} into it",
        *domain,
        my_mesh,
        probes.size(),
        probes_into_me.size());
    auto send_probe = [&](const Probe& pr, uint32_t slot, uint32_t probe_round) {
        const auto it = std::find_if(ports.begin(), ports.end(), [&](const InterDomainPort& port) {
            return get_inter_domain_port_asic(port) == pr.from_asic && port.eth_chan == pr.from_chan;
        });
        ASSERT_NE(it, ports.end()) << "the peer planned a probe out of asic " << pr.from_asic << " chan "
                                   << pr.from_chan << ", not a routed port here";
        const auto& to = peer_rx.at(pr.to_asic);
        IDevice* dev = device_of.at(pr.from_asic);
        const CoreCoord core{0, 1};
        const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
        std::vector<uint32_t> data(relay_bytes / 4);
        for (uint32_t w = 0; w < data.size(); ++w) {
            data[w] = relay_pattern(*domain, slot, probe_round, w);
        }
        tt::tt_metal::detail::WriteToDeviceL1(dev, core, base + kRelaySrcOffset, data);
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
            static_cast<uint32_t>(fused),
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
            to.addr + kRelaySemOffset + slot * 16};
        append_inter_domain_connection_rt_args(*it, program, core, args);
        SetRuntimeArgs(program, kernel, core, args);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(coord_of.at(pr.from_asic)), std::move(program));
        distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(0), workload, true);
    };
    auto check_probe = [&](const Probe& pr, uint32_t slot, uint32_t probe_round, const auto& before) {
        // its bytes land first: then the landing chip has forwarded every packet
        uint32_t bad = 0;
        uint32_t increments = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            std::vector<uint32_t> got;
            std::vector<uint32_t> sem;
            const uint32_t base = rx.at(pr.to_asic).addr;
            tt::tt_metal::detail::ReadFromDeviceL1(
                device_of.at(pr.to_asic), kCore, base + slot * kRelayBytes, peer_relay_bytes, got);
            tt::tt_metal::detail::ReadFromDeviceL1(
                device_of.at(pr.to_asic), kCore, base + kRelaySemOffset + slot * 16, 4, sem);
            bad = 0;
            for (uint32_t w = 0; w < peer_relay_bytes / 4; ++w) {
                bad += got[w] != relay_pattern(*peer_domain, slot, probe_round, w);
            }
            increments = sem[0];
        } while ((bad != 0 || (fused && increments != kRelayPackets)) && std::chrono::steady_clock::now() < deadline);
        const auto& landing = node_of.at(pr.landing_asic);
        const auto& to = node_of.at(pr.to_asic);
        EXPECT_EQ(bad, 0u) << "probe from asic " << pr.from_asic << " chan " << pr.from_chan << " into " << to
                           << " via " << landing << ": " << bad << " bad words";
        if (fused) {
            EXPECT_EQ(increments, kRelayPackets) << "probe into " << to << ": semaphore increments, one a packet sent";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto after = packets_sent_by_asic(*mesh, {{pr.landing_asic, landing}});
        const auto delta = [&](uint32_t chan) -> std::optional<uint64_t> {
            const auto a = after.find({pr.landing_asic, chan});
            const auto b = before.find({pr.landing_asic, chan});
            if (a == after.end() || b == before.end()) {
                return std::nullopt;
            }
            return a->second - b->second;
        };
        const auto own = delta(pr.own_chan);
        const auto other = delta(pr.other_chan);
        ASSERT_TRUE(own && other) << landing << ": no telemetry on chan " << pr.own_chan << " or " << pr.other_chan;
        const char* what = pr.scatter ? "scatter partner" : "split aux";
        log_info(
            tt::LogTest,
            "probe into {} ({}) via {}: chan {} (landing plane) sent {}, chan {} ({}) sent {}",
            to,
            pr.odd ? "odd" : "even",
            landing,
            pr.own_chan,
            *own,
            pr.other_chan,
            what,
            *other);
        if (pr.odd) {
            EXPECT_GT(*other, 0u) << landing << " toward " << to << ": an odd chip's traffic not on the " << what
                                  << " plane";
            EXPECT_EQ(*own, 0u) << landing << " toward " << to << ": an odd chip's traffic on the landing plane";
        } else {
            EXPECT_GT(*own, 0u) << landing << " toward " << to << ": an even chip's traffic not on the landing plane";
            EXPECT_EQ(*other, 0u) << landing << " toward " << to << ": an even chip's traffic on the " << what
                                  << " plane";
        }
    };
    // one probe in flight at a time: its tags are its own (one process checks it and one sends it), and every
    // process waits until it is checked
    auto run_probes = [&]() {
        for (size_t j = 0; j < probes.size(); ++j) {
            const auto& [role, pr] = probes[j];
            const uint32_t slot = j % kRelayMaxSlots;
            const uint32_t probe_round = 100 + static_cast<uint32_t>(j);
            auto tag = [&](const std::string& what) { return dir / fmt::format("probe.{}.{}", j, what); };
            if (role == Role::Check) {
                const auto before = packets_sent_by_asic(*mesh, {{pr.landing_asic, node_of.at(pr.landing_asic)}});
                write_file(tag("armed"), "");
                wait_file(tag("sent"));
                check_probe(pr, slot, probe_round, before);
                write_file(tag("checked"), "");
            } else if (role == Role::Send) {
                wait_file(tag("armed"));
                send_probe(pr, slot, probe_round);
                write_file(tag("sent"), "");
            }
            wait_file(tag("checked"));
        }
    };

    for (uint32_t round = 0; round <= rounds; ++round) {
        const bool far_only = round == rounds;
        auto step = [&](const std::string& what) {
            log_info(tt::LogTest, "domain {} mesh {} round {}: {}", *domain, my_mesh, round, what);
            write_file(mine(std::to_string(round) + ".relay." + what), "");
            wait_all(std::to_string(round) + ".relay." + what);
        };
        for (const auto& [asic, dev] : device_of) {
            std::vector<uint32_t> zeros(kRelayRegionBytes / 4, 0);
            tt::tt_metal::detail::WriteToDeviceL1(dev, kCore, rx.at(asic).addr, zeros);
        }
        step("ready");
        for (const auto& [port, q] : cables) {
            connect_inter_domain(port, *domain, q.md);
            EXPECT_EQ(get_inter_domain_state(port), InterDomainState::SERVICE_TRAFFIC);
        }
        step("connected");

        // per port: slot 3i from a worker on its chip into the chip at the port's far end, slot 3i+1 from another chip
        // of the domain on its plane into the same chip, slot 3i+2 from a worker on its chip into another chip of the
        // peer domain (it crosses the peer domain on the plane it lands on, or its scatter partner's)
        // a port's worker channel takes one worker at a time: its far stream (3i+2) goes in a second program, after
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
            const auto exit = node_of.at(exit_asic);
            auto add = [&](std::tuple<uint64_t, uint32_t, uint32_t> channel,
                           uint64_t asic,
                           uint64_t to_asic,
                           uint32_t slot,
                           std::optional<FabricNodeId> behind,  // over VC0 to this exit chip first, then out the cable
                           uint32_t out_cable,
                           const std::function<void(Program&, const CoreCoord&, std::vector<uint32_t>&)>& connect) {
                if (far_only) {
                    return;  // probes instead
                }
                const auto& to = peer_rx.at(to_asic);
                IDevice* dev = device_of.at(asic);
                // a core per stream, row 0 left to the receive core
                const auto grid = dev->compute_with_storage_grid_size();
                const CoreCoord core{slot % grid.x, 1 + slot / grid.x};
                ASSERT_LT(core.y, grid.y) << "more streams than worker cores";
                const uint32_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
                std::vector<uint32_t> data(relay_bytes / 4);
                for (uint32_t w = 0; w < data.size(); ++w) {
                    data[w] = relay_pattern(*domain, slot, round, w);
                }
                tt::tt_metal::detail::WriteToDeviceL1(dev, core, base + kRelaySrcOffset, data);
                auto& program = programs.try_emplace({channel_uses[channel]++, asic}, CreateProgram()).first->second;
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
                    static_cast<uint32_t>(fused),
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
                    to.addr + kRelaySemOffset + slot * 16};
                connect(program, core, args);
                SetRuntimeArgs(program, kernel, core, args);
                streams.push_back(Stream{to_asic, slot});
                log_info(
                    tt::LogTest,
                    "domain {}: asic {} ({}) sends slot {} through chan {} plane {} ({})",
                    *domain,
                    asic,
                    node_of.at(asic),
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
            // into its owner's receive relay (scenario 4). In the far-only round only from a port owning a plane (so
            // what crosses the peer on an aux link's plane was split off).
            for (const auto& [far, _] : peer_rx) {
                if (far_only && !mine_routed[i].owned) {
                    break;
                }
                // (in the mesh it lands in: the peer domain may have several)
                if (far != port.peer_asic && peer_rx.at(far).mesh == peer_rx.at(port.peer_asic).mesh) {
                    add(port_channel, exit_asic, far, slot_base[i] + 2, std::nullopt, 0, through_port);
                    break;  // one is enough
                }
            }
            for (const auto& [asic, dev] : device_of) {
                const auto from = node_of.at(asic);
                const auto out = control_plane.get_forwarding_direction(from, exit);
                if (asic == exit_asic || !out || control_plane.get_chip_neighbors(from, *out).empty() ||
                    control_plane.get_active_fabric_eth_routing_planes_in_direction(from, *out).size() <= port.plane) {
                    continue;
                }
                add({asic, static_cast<uint32_t>(*out), port.plane},
                    asic,
                    port.peer_asic,
                    slot_base[i] + 1,
                    exit,
                    1u << control_plane.routing_direction_to_eth_direction(port.direction),
                    [&mesh, from, exit, plane = port.plane](
                        Program& program, const CoreCoord& core, std::vector<uint32_t>& args) {
                        append_fabric_connection_rt_args(*mesh, from, exit, plane, program, core, args);
                    });
                break;  // one chip behind is enough
            }
        }
        {
            std::ostringstream o;
            for (const auto& st : streams) {
                o << st.to << " " << st.slot << "\n";
            }
            write_file(mine(std::to_string(round) + ".relay.streams"), o.str());
        }
        for (auto& [wave_asic, program] : programs) {
            const uint64_t asic = wave_asic.second;
            log_info(
                tt::LogTest,
                "domain {} round {}: wave {} on asic {} (device {}, {})",
                *domain,
                round,
                wave_asic.first,
                asic,
                device_of.at(asic)->id(),
                node_of.at(asic));
            distributed::MeshWorkload workload;
            workload.add_program(distributed::MeshCoordinateRange(coord_of.at(asic)), std::move(program));
            distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(0), workload, true);
        }
        step("sent");

        // what the peer sent here
        // every stream the peer's processes sent into this domain
        std::vector<Stream> peer_streams;
        for (const auto& p : processes(*peer_domain)) {
            std::ifstream in(file(p, std::to_string(round) + ".relay.streams"));
            Stream st;
            while (in >> st.to >> st.slot) {
                peer_streams.push_back(st);
            }
        }
        std::map<uint64_t, std::vector<uint32_t>> expected;  // my chip -> slots
        for (const auto& st : peer_streams) {
            if (device_of.contains(st.to)) {
                expected[st.to].push_back(st.slot);
            } else {
                ASSERT_TRUE(domain_rx.contains(st.to)) << "the peer sent to asic " << st.to << ", not in this domain";
            }
        }
        size_t checked = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (const auto& [asic, slots] : expected) {
            std::map<uint32_t, uint32_t> bad;
            std::map<uint32_t, uint32_t> increments;
            while (true) {
                std::vector<uint32_t> got;
                tt::tt_metal::detail::ReadFromDeviceL1(
                    device_of.at(asic), kCore, rx.at(asic).addr, kRelayRegionBytes, got);
                bad.clear();
                for (uint32_t slot : slots) {
                    for (uint32_t w = 0; w < peer_relay_bytes / 4; ++w) {
                        bad[slot] += got[slot * kRelayBytes / 4 + w] != relay_pattern(*peer_domain, slot, round, w);
                    }
                    increments[slot] = got[(kRelaySemOffset + slot * 16) / 4];
                }
                const bool done = std::all_of(slots.begin(), slots.end(), [&](uint32_t slot) {
                    return bad[slot] == 0 && (!fused || increments[slot] == kRelayPackets);
                });
                if (done || std::chrono::steady_clock::now() > deadline) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            for (uint32_t slot : slots) {
                EXPECT_EQ(bad[slot], 0u) << "round " << round << " asic " << asic << " slot " << slot << ": "
                                         << bad[slot] << " bad words";
                if (fused) {
                    EXPECT_EQ(increments[slot], kRelayPackets) << "round " << round << " asic " << asic << " slot "
                                                               << slot << ": semaphore increments, one a packet sent";
                }
                ++checked;
            }
        }
        // scenario 4 (#65599): a link on no plane here (an aux link, more links than planes) relays what it receives
        // into its owner's receive relay, which lands it anywhere in this domain. A stream crosses the link of the
        // port it left by, so streams for other chips cross this domain's aux links, and their bytes were checked
        // above. Each aux link's streams are logged with its direction (cardinal or Z), so a run can show which kinds
        // of aux link the receive relay carried.
        if (node_of.size() > 1 && !far_only) {
            std::map<std::pair<uint64_t, uint32_t>, size_t> to_other_chips;  // aux link here -> streams for elsewhere
            for (const auto& [to, slot] : peer_streams) {
                const auto& q = peer_slotted.at(slot / 3);  // the peer port the stream left by
                for (const auto& p : mine_routed) {
                    if (p.asic == q.peer_asic && p.chan == q.peer_chan && p.live && !p.owned && to != p.asic) {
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
                    *domain,
                    link.second,
                    link.first,
                    it != ports.end() ? std::string(enchantum::to_string(it->direction)) : std::string("?"),
                    n);
            }
            const bool has_aux = std::any_of(
                mine_routed.begin(), mine_routed.end(), [](const RoutedPort& p) { return p.live && !p.owned; });
            if (has_aux) {
                EXPECT_FALSE(to_other_chips.empty())
                    << "this domain has aux links but no stream for another chip crossed one";
            }
            if (const char* want = std::getenv("TT_INTER_DOMAIN_EXPECT_Z_AUX"); want != nullptr && *want == '1') {
                const bool z = std::any_of(to_other_chips.begin(), to_other_chips.end(), [&](const auto& kv) {
                    return std::any_of(ports.begin(), ports.end(), [&](const InterDomainPort& port) {
                        return get_inter_domain_port_asic(port) == kv.first.first && port.eth_chan == kv.first.second &&
                               port.direction == RoutingDirection::Z;
                    });
                });
                EXPECT_TRUE(z) << "TT_INTER_DOMAIN_EXPECT_Z_AUX=1, but no Z aux link relayed a stream";
            }
        }
        if (!far_only) {
            // a worker's stream per peer port into this domain at least, and more where either domain has two chips
            const auto into_here = std::count_if(peer_routed.begin(), peer_routed.end(), [&](const RoutedPort& q) {
                return device_of.contains(q.peer_asic);
            });
            EXPECT_GE(checked, static_cast<size_t>(into_here));
            EXPECT_GT(checked, 0u);
        } else {
            run_probes();
        }
        step("received");

        for (const auto& [port, q] : cables) {
            disconnect_inter_domain(port);
            EXPECT_EQ(get_inter_domain_state(port), InterDomainState::DRAIN);
        }
        for (const auto& port : ports) {
            if (!port.link_trained) {
                EXPECT_EQ(get_inter_domain_state(port), InterDomainState::RELAY);
            }
        }
        step("done");
    }
    mesh->close();
    SetFabricConfig(FabricConfig::DISABLED);
}

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_test
