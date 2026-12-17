// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// host_rdma_driver: functional tests against the host RDMA services a model runner started.
//
// Runs as its own process while the runner holds the chips. It knows the services only from the map files the runner
// published (_host_rdma_services.py, TT_METAL_HOST_RDMA_MAP_DIR) and the model's memory only from the KV chunk table
// the runner exported, as a KV manager would. It opens its own UMD cluster and attaches a HostRdmaClient to each
// service.
//
//   host_rdma_driver --map <file or directory> --kv-table <table.pb> [--chunks 64] [--timeout-s 10]
//
// Tests:
//   alive     every service's heartbeat advances.
//   loopback  KV chunks of slot 0 are copied, one write each, into the last slot (the spare a loopback migration
//             copies into) on another chip; each lands byte for byte and counts once on its flow in the destination's
//             own-domain completion row.
//   batch     the same, every write posted before any is waited on, spread over the source chips and flows.
// Exits non-zero on any failure. The spare slot's contents are overwritten.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/soc_descriptor.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>

#include "llrt/metal_soc_descriptor.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_metal/impl/internal/disaggregation/kv_chunk_address_table_protobuf.hpp"
#include "tt_metal/impl/internal/disaggregation/noc_addr.hpp"
#include <internal/disaggregation/kv_chunk_address_table.hpp>

namespace {

namespace fs = std::filesystem;
namespace host_rdma = tt::tt_fabric::host_rdma;
namespace sabi = tt::tt_fabric::host_rdma::service_abi;
namespace kv = tt::tt_metal::internal::disaggregation;
using tt::ChipId;
using tt::tt_fabric::FabricNodeId;
using tt::tt_fabric::MeshId;

struct Options {
    fs::path map;
    fs::path kv_table;
    uint32_t chunks = 64;
    std::chrono::milliseconds timeout{10000};
    // Cross-host test (--cross-phase plan|prepare|post|verify --cross-dir <shared dir>): writes from this host's chips
    // to another host's, which no one process can both post and check; each phase runs on the host that owns it.
    std::string cross_phase;
    fs::path cross_dir;
};

// A DRAM view's endpoint on a chip: the core a NoC transaction reaches it through, and the offset of its range.
struct DramView {
    tt::umd::CoreCoord core;
    uint64_t address_offset = 0;
};

// One chip of the map, attached.
struct Chip {
    uint64_t asic = 0;
    ChipId umd = 0;
    FabricNodeId node{MeshId{0}, 0};
    host_rdma::ServiceInfo info;
    uint32_t completions_addr = 0;
    uint32_t flows = 0;
    uint32_t own_slot = 0;
    std::vector<DramView> dram_views;
    std::unique_ptr<host_rdma::HostRdmaClient> client;
};

// A chunk of KV memory on a chip, as a write endpoint.
struct Chunk {
    size_t chip = 0;  // index into the attached chips
    host_rdma::DeviceEndpoint at;
    uint32_t bytes = 0;
};

struct ExpectedWrites {
    uint32_t before = 0;
    uint32_t count = 0;
};

int failures = 0;

void fail(const std::string& what) {
    ++failures;
    fmt::print(stderr, "FAIL {}\n", what);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(arg + " needs a value");
            }
            return argv[++i];
        };
        if (arg == "--map") {
            o.map = value();
        } else if (arg == "--kv-table") {
            o.kv_table = value();
        } else if (arg == "--chunks") {
            o.chunks = static_cast<uint32_t>(std::stoul(value()));
        } else if (arg == "--cross-phase") {
            o.cross_phase = value();
        } else if (arg == "--cross-dir") {
            o.cross_dir = value();
        } else if (arg == "--timeout-s") {
            o.timeout = std::chrono::seconds(std::stoul(value()));
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    if (o.map.empty() || (o.kv_table.empty() && (o.cross_phase.empty() || o.cross_phase == "plan"))) {
        throw std::invalid_argument("--map <file or directory> and --kv-table <table.pb> are required");
    }
    return o;
}

// Every chip of every map under `path` (a file, or a directory of fabric_rdma*.json).
nlohmann::json load_chips(const fs::path& path) {
    std::vector<fs::path> files;
    if (fs::is_directory(path)) {
        for (const auto& entry : fs::directory_iterator(path)) {
            const auto name = entry.path().filename().string();
            if (name.starts_with("fabric_rdma") && name.ends_with(".json")) {
                files.push_back(entry.path());
            }
        }
    } else {
        files.push_back(path);
    }
    if (files.empty()) {
        throw std::runtime_error("no fabric_rdma*.json under " + path.string());
    }
    nlohmann::json chips = nlohmann::json::object();
    for (const auto& file : files) {
        std::ifstream in(file);
        const auto doc = nlohmann::json::parse(in);
        for (const auto& [asic, chip] : doc.at("chips").items()) {
            if (chips.contains(asic)) {
                throw std::runtime_error("duplicate host_rdma map for ASIC " + asic);
            }
            chips[asic] = chip;
        }
        fmt::print("map {}: {} chip(s)\n", file.string(), doc.at("chips").size());
    }
    return chips;
}

FabricNodeId parse_node(const std::string& name) {
    const auto colon = name.find(':');
    return FabricNodeId(
        MeshId{static_cast<uint32_t>(std::stoul(name.substr(0, colon)))},
        static_cast<uint32_t>(std::stoul(name.substr(colon + 1))));
}

host_rdma::ServiceInfo service_info(const nlohmann::json& chip) {
    const auto& service = chip.at("service");
    host_rdma::ServiceInfo info{
        .node = FabricNodeId(MeshId{chip.at("mesh").get<uint32_t>()}, chip.at("chip").get<uint32_t>()),
        .domain = chip.at("domain").get<uint32_t>(),
        .virtual_core = {service.at("x").get<uint32_t>(), service.at("y").get<uint32_t>()},
        .on_dram = service.at("on_dram").get<bool>(),
        .l1_noc_offset = service.at("l1_noc_offset").get<uint64_t>(),
        .layout_addr = service.at("layout").get<uint32_t>(),
        .dram_read_alignment = service.at("dram_read_alignment").get<uint32_t>()};
    for (const auto& core : service.at("dram_cores")) {
        info.dram_cores.emplace_back(core.at(0).get<uint32_t>(), core.at(1).get<uint32_t>());
    }
    for (const auto& [node, entries] : service.at("entries").items()) {
        info.channels_toward[parse_node(node)] = entries.get<std::vector<uint32_t>>();
    }
    for (const auto& [domain, entry] : service.at("domains").items()) {
        info.domains[static_cast<uint32_t>(std::stoul(domain))] = entry.get<uint32_t>();
    }
    for (const auto& [domain, slot] : service.at("sources").items()) {
        info.sources[static_cast<uint32_t>(std::stoul(domain))] = slot.get<uint32_t>();
    }
    return info;
}

// The metal SoC descriptor's DRAM views for a chip, as the device-less KV readers resolve them
// (tt_metal/impl/internal/disaggregation/umd_dram_reader.cpp).
std::vector<DramView> dram_views(tt::umd::Cluster& cluster, ChipId chip) {
    tt::umd::SocDescriptor soc = cluster.get_soc_descriptor(chip);
    const char* root_env = std::getenv("TT_METAL_RUNTIME_ROOT");
    if (root_env == nullptr || *root_env == '\0') {
        root_env = std::getenv("TT_METAL_HOME");
    }
    TT_FATAL(root_env != nullptr && *root_env != '\0', "set TT_METAL_RUNTIME_ROOT (or TT_METAL_HOME)");
    TT_FATAL(soc.arch == tt::ARCH::BLACKHOLE, "host_rdma_driver runs on Blackhole");
    soc.device_descriptor_file_path = std::string(root_env) + "/tt_metal/soc_descriptors/blackhole_140_arch.yaml";
    metal_SocDescriptor metal_soc(soc, tt::BoardType::UNKNOWN, read_mrisc_noc2axi_ports(cluster.get_tt_device(chip)));
    std::vector<DramView> views;
    for (int v = 0; v < static_cast<int>(metal_soc.get_num_dram_views()); ++v) {
        const tt::umd::CoreCoord worker = metal_soc.get_preferred_worker_core_for_dram_view(v, /*noc=*/0);
        views.push_back(DramView{
            tt::umd::CoreCoord{worker.x, worker.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED},
            static_cast<uint64_t>(metal_soc.get_address_offset(v))});
    }
    return views;
}

class Driver {
public:
    explicit Driver(Options options) : o_(std::move(options)) {}

    void attach() {
        const auto map = load_chips(o_.map);
        std::map<uint64_t, ChipId> umd_by_asic;
        for (const auto& [chip, asic] : cluster_.get_cluster_description()->get_chip_unique_ids()) {
            umd_by_asic[asic] = chip;
        }
        // Include remote chips. Once a request is posted, its source determines the destination atomic address.
        std::map<uint32_t, host_rdma::CompletionRegion> regions;
        for (const auto& [asic_text, entry] : map.items()) {
            const auto info = service_info(entry);
            const auto& counters = entry.at("completions");
            const host_rdma::CompletionRegion region{
                .virtual_core = {counters.at("x").get<uint32_t>(), counters.at("y").get<uint32_t>()},
                .addr = counters.at("addr").get<uint32_t>()};
            const auto it = regions.try_emplace(info.domain, region).first;
            if (region != info.completions() || region != it->second) {
                throw std::runtime_error(fmt::format(
                    "inconsistent host_rdma completion placement for ASIC {} in domain {}", asic_text, info.domain));
            }
            const uint64_t asic = std::stoull(asic_text);
            map_nodes_[node_key(info.node)] = asic;
            const auto umd = umd_by_asic.find(asic);
            if (umd == umd_by_asic.end()) {
                fmt::print("asic {:#x}: not on this host, skipped\n", asic);
                continue;
            }
            Chip chip{
                .asic = asic,
                .umd = umd->second,
                .info = info,
                .completions_addr = entry.at("completions").at("addr").get<uint32_t>(),
                .flows = entry.at("completions").at("flows").get<uint32_t>(),
                .own_slot = entry.at("service")
                                .at("sources")
                                .at(std::to_string(entry.at("domain").get<uint32_t>()))
                                .get<uint32_t>(),
                .dram_views = dram_views(cluster_, umd->second)};
            chip.node = chip.info.node;
            chip.client = std::make_unique<host_rdma::HostRdmaClient>(
                std::make_unique<host_rdma::UmdServiceL1>(cluster_, chip.umd, chip.info), chip.info);
            chips_.push_back(std::move(chip));
        }
        fmt::print("attached {} service(s)\n", chips_.size());
        if (chips_.size() < 2) {
            throw std::runtime_error("needs services on at least two chips of this host");
        }
    }

    void test_alive() {
        std::vector<uint32_t> before;
        before.reserve(chips_.size());
        for (const Chip& chip : chips_) {
            before.push_back(header(chip).heartbeat);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        size_t alive = 0;
        for (size_t i = 0; i < chips_.size(); ++i) {
            if (header(chips_[i]).heartbeat != before[i]) {
                ++alive;
            } else {
                fail(fmt::format("alive: the service on {} did not advance its heartbeat", name(chips_[i])));
            }
        }
        fmt::print("alive: {}/{} services advancing\n", alive, chips_.size());
    }

    // Pairs every slot-0 chunk (up to --chunks) with a spare-slot chunk on another chip.
    void plan_from_kv_table() {
        const kv::KvChunkAddressTable table = kv::import_from_protobuf_file(o_.kv_table.string());
        const auto& cfg = table.config(0);
        TT_FATAL(
            cfg.num_slots >= 2, "the KV table has {} slot(s); the loopback copies into a spare one", cfg.num_slots);
        const uint32_t spare = cfg.num_slots - 1;
        const uint32_t positions = cfg.max_sequence_length / cfg.chunk_n_tokens;
        std::map<size_t, std::vector<Chunk>> spare_by_chip;
        std::vector<Chunk> sources;
        for (uint32_t layer = 0; layer < cfg.num_layers; ++layer) {
            for (uint32_t p = 0; p < positions; ++p) {
                const uint32_t position = p * cfg.chunk_n_tokens;
                if (auto c = chunk(table, table.lookup(layer, position, 0))) {
                    sources.push_back(*c);
                }
                if (auto c = chunk(table, table.lookup(layer, position, spare))) {
                    spare_by_chip[c->chip].push_back(*c);
                }
            }
        }
        // Spread the sources over chips, then give each a spare chunk on the next chip that has one left.
        std::map<size_t, std::vector<Chunk>> sources_by_chip;
        for (const Chunk& c : sources) {
            sources_by_chip[c.chip].push_back(c);
        }
        for (size_t round = 0; pairs_.size() < o_.chunks; ++round) {
            bool any = false;
            for (auto& [chip, list] : sources_by_chip) {
                if (round >= list.size() || pairs_.size() >= o_.chunks) {
                    continue;
                }
                any = true;
                for (size_t step = 1; step < chips_.size(); ++step) {
                    const size_t dst = (chip + step) % chips_.size();
                    auto& spares = spare_by_chip[dst];
                    if (!spares.empty() && spares.back().bytes == list[round].bytes && reaches(chip, dst)) {
                        pairs_.emplace_back(list[round], spares.back());
                        spares.pop_back();
                        break;
                    }
                }
            }
            if (!any) {
                break;
            }
        }
        fmt::print(
            "kv table {}: {} layer(s), {} slot(s), {} B chunks; {} slot-0 -> slot-{} pair(s) across chips\n",
            o_.kv_table.string(),
            cfg.num_layers,
            cfg.num_slots,
            cfg.chunk_size_bytes,
            pairs_.size(),
            spare);
        if (pairs_.empty()) {
            throw std::runtime_error("no slot-0 chunk has a spare-slot chunk on another chip of this host");
        }
    }

    // One write at a time, each waited on.
    void test_loopback() {
        size_t passed = 0;
        for (size_t i = 0; i < pairs_.size(); ++i) {
            const auto& [src, dst] = pairs_[i];
            const uint32_t flow = static_cast<uint32_t>(i % chips_[src.chip].flows);
            const auto data = read(src);
            clear(dst);
            const uint32_t before = counter(chips_[dst.chip], flow);
            post(src, dst, flow);
            passed += wait_and_verify(src, dst, flow, {before, 1}, data);
        }
        fmt::print("loopback: {}/{} chunk copies landed and counted\n", passed, pairs_.size());
    }

    // Every write posted before any is waited on; flows spread the pairs over each source's routers.
    void test_batch() {
        std::vector<std::vector<uint32_t>> data;
        std::map<std::pair<size_t, uint32_t>, ExpectedWrites> expected;  // (dst chip, flow)
        std::vector<uint32_t> flows;
        for (size_t i = 0; i < pairs_.size(); ++i) {
            const auto& [src, dst] = pairs_[i];
            data.push_back(read(src));
            clear(dst);
            flows.push_back(static_cast<uint32_t>(i % chips_[src.chip].flows));
            auto [it, fresh] = expected.try_emplace({dst.chip, flows.back()});
            if (fresh) {
                it->second.before = counter(chips_[dst.chip], flows.back());
            }
            it->second.count++;
        }
        for (size_t i = 0; i < pairs_.size(); ++i) {
            post(pairs_[i].first, pairs_[i].second, flows[i]);
        }
        size_t passed = 0;
        for (size_t i = 0; i < pairs_.size(); ++i) {
            const auto& [src, dst] = pairs_[i];
            passed += wait_and_verify(src, dst, flows[i], expected.at({dst.chip, flows[i]}), data[i]);
        }
        fmt::print("batch: {}/{} concurrent chunk copies landed and counted\n", passed, pairs_.size());
    }

    void drain() {
        for (Chip& chip : chips_) {
            chip.client->drain();
        }
    }

    // --- Cross-host test: chips of one host write into chips of another. -----------------------------------------

    // Source host: pairs this host's slot-0 chunks with spare-slot chunks on chips of other hosts that the source's
    // service reaches, and writes the plan. The destinations' DRAM endpoints are resolved by their own host (prepare).
    void cross_plan() {
        const kv::KvChunkAddressTable table = kv::import_from_protobuf_file(o_.kv_table.string());
        const auto& cfg = table.config(0);
        TT_FATAL(cfg.num_slots >= 2, "the KV table has {} slot(s); the copies go into a spare one", cfg.num_slots);
        const uint32_t spare = cfg.num_slots - 1;
        const uint32_t positions = cfg.max_sequence_length / cfg.chunk_n_tokens;
        std::vector<Chunk> sources;
        std::map<std::string, std::vector<kv::KvCacheLocation>> remote_spares;  // by node
        for (uint32_t layer = 0; layer < cfg.num_layers; ++layer) {
            for (uint32_t p = 0; p < positions; ++p) {
                const uint32_t position = p * cfg.chunk_n_tokens;
                if (auto c = chunk(table, table.lookup(layer, position, 0))) {
                    sources.push_back(*c);
                }
                const kv::KvCacheLocation loc = table.lookup(layer, position, spare);
                if (loc.size_bytes == 0) {
                    continue;
                }
                const FabricNodeId node = table.get_device_group(loc.device_group_index).fabric_node_ids.front();
                if (map_nodes_.contains(node_key(node)) && !is_local(node)) {
                    remote_spares[node_key(node)].push_back(loc);
                }
            }
        }
        nlohmann::json plan = nlohmann::json::array();
        for (size_t i = 0; i < sources.size() && plan.size() < o_.chunks; ++i) {
            const Chunk& src = sources[i];
            for (auto& [node, spares] : remote_spares) {
                if (spares.empty() || spares.back().size_bytes != src.bytes || !reaches(src.chip, parse_node(node))) {
                    continue;
                }
                const kv::KvCacheLocation dst = spares.back();
                spares.pop_back();
                plan.push_back(
                    {{"src_asic", chips_[src.chip].asic},
                     {"src_x", src.at.virtual_core.x},
                     {"src_y", src.at.virtual_core.y},
                     {"src_addr", src.at.addr},
                     {"bytes", src.bytes},
                     {"dst_node", node},
                     {"dst_asic", map_nodes_.at(node)},
                     {"dst_noc_addr", dst.noc_addr},
                     {"flow", static_cast<uint32_t>(plan.size() % chips_[src.chip].flows)}});
                break;
            }
        }
        TT_FATAL(!plan.empty(), "no slot-0 chunk here has a spare-slot chunk on another host's chip it reaches");
        write_json(o_.cross_dir / "plan.json", plan);
        fmt::print("cross plan: {} write(s) from this host's chips to other hosts' chips\n", plan.size());
    }

    // Destination host: resolves each write's destination on this host's chips, fills it, and records the counters.
    void cross_prepare() {
        nlohmann::json plan = read_json(o_.cross_dir / "plan.json");
        size_t here = 0;
        for (auto& w : plan) {
            const auto chip = local_index(w.at("dst_asic").get<uint64_t>());
            if (!chip) {
                continue;
            }
            const uint64_t noc_addr = w.at("dst_noc_addr").get<uint64_t>();
            const DramView& v = chips_[*chip].dram_views.at(kv::addr_channel(noc_addr));
            const Chunk dst{
                .chip = *chip,
                .at = {{v.core.x, v.core.y}, static_cast<uint32_t>(v.address_offset + kv::addr_local(noc_addr))},
                .bytes = w.at("bytes").get<uint32_t>()};
            w["dst_x"] = dst.at.virtual_core.x;
            w["dst_y"] = dst.at.virtual_core.y;
            w["dst_addr"] = dst.at.addr;
            w["counter_before"] = counter(chips_[*chip], w.at("flow").get<uint32_t>());
            clear(dst);
            ++here;
        }
        write_json(o_.cross_dir / "plan.json", plan);
        fmt::print("cross prepare: {} destination(s) on this host cleared\n", here);
    }

    // Source host: records each source's bytes and posts the writes.
    void cross_post() {
        const nlohmann::json plan = read_json(o_.cross_dir / "plan.json");
        size_t posted = 0;
        for (size_t i = 0; i < plan.size(); ++i) {
            const auto& w = plan[i];
            const auto chip = local_index(w.at("src_asic").get<uint64_t>());
            if (!chip) {
                continue;
            }
            TT_FATAL(w.contains("dst_addr"), "write {} was not prepared on its destination host", i);
            const Chunk src{
                .chip = *chip,
                .at =
                    {{w.at("src_x").get<uint32_t>(), w.at("src_y").get<uint32_t>()}, w.at("src_addr").get<uint32_t>()},
                .bytes = w.at("bytes").get<uint32_t>()};
            const auto data = read(src);
            std::ofstream(o_.cross_dir / fmt::format("data_{}.bin", i), std::ios::binary)
                .write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * 4));
            const host_rdma::WriteRequest request{
                .src = src.at,
                .dst = parse_node(w.at("dst_node").get<std::string>()),
                .dst_at =
                    {{w.at("dst_x").get<uint32_t>(), w.at("dst_y").get<uint32_t>()}, w.at("dst_addr").get<uint32_t>()},
                .size = src.bytes,
                .flow = w.at("flow").get<uint32_t>()};
            chips_[*chip].client->write_batch(std::span<const host_rdma::WriteRequest>(&request, 1));
            ++posted;
        }
        drain();
        fmt::print("cross post: {} write(s) posted\n", posted);
    }

    // Destination host: each write lands, byte for byte, and its flow's counter reaches the count posted on it.
    void cross_verify() {
        const nlohmann::json plan = read_json(o_.cross_dir / "plan.json");
        std::map<std::pair<size_t, uint32_t>, ExpectedWrites> expected;  // (dst chip, flow)
        for (const auto& w : plan) {
            if (const auto chip = local_index(w.at("dst_asic").get<uint64_t>())) {
                auto [it, fresh] = expected.try_emplace({*chip, w.at("flow").get<uint32_t>()});
                if (fresh) {
                    it->second.before = w.at("counter_before").get<uint32_t>();
                }
                it->second.count++;
            }
        }
        size_t passed = 0;
        size_t here = 0;
        for (size_t i = 0; i < plan.size(); ++i) {
            const auto& w = plan[i];
            const auto chip = local_index(w.at("dst_asic").get<uint64_t>());
            if (!chip) {
                continue;
            }
            ++here;
            const uint32_t bytes = w.at("bytes").get<uint32_t>();
            std::vector<uint32_t> data(bytes / 4);
            std::ifstream(o_.cross_dir / fmt::format("data_{}.bin", i), std::ios::binary)
                .read(reinterpret_cast<char*>(data.data()), bytes);
            const Chunk dst{
                .chip = *chip,
                .at =
                    {{w.at("dst_x").get<uint32_t>(), w.at("dst_y").get<uint32_t>()}, w.at("dst_addr").get<uint32_t>()},
                .bytes = bytes};
            const uint32_t flow = w.at("flow").get<uint32_t>();
            const std::string what = fmt::format(
                "asic {:#x} DRAM {:#x} -> {} DRAM {:#x} flow {} ({} B)",
                w.at("src_asic").get<uint64_t>(),
                w.at("src_addr").get<uint32_t>(),
                name(chips_[*chip]),
                dst.at.addr,
                flow,
                bytes);
            if (!wait_for_writes(chips_[*chip], flow, expected.at({*chip, flow}), what)) {
                continue;
            }
            const auto got = read(dst);
            if (got != data) {
                const auto bad = std::mismatch(got.begin(), got.end(), data.begin());
                fail(fmt::format(
                    "{}: data differs at word {} (got {:#x}, want {:#x})",
                    what,
                    bad.first - got.begin(),
                    *bad.first,
                    *bad.second));
                continue;
            }
            ++passed;
        }
        fmt::print("cross verify: {}/{} writes from another host landed and counted\n", passed, here);
        if (here == 0) {
            fail("cross verify: no write in the plan lands on this host");
        }
    }

    void run_cross_phase() {
        if (o_.cross_phase == "plan") {
            cross_plan();
        } else if (o_.cross_phase == "prepare") {
            cross_prepare();
        } else if (o_.cross_phase == "post") {
            cross_post();
        } else if (o_.cross_phase == "verify") {
            cross_verify();
        } else {
            throw std::invalid_argument("--cross-phase is plan, prepare, post or verify");
        }
    }

    bool cross() const { return !o_.cross_phase.empty(); }

private:
    static std::string node_key(const FabricNodeId& node) { return fmt::format("{}:{}", *node.mesh_id, node.chip_id); }

    bool is_local(const FabricNodeId& node) const {
        return std::any_of(chips_.begin(), chips_.end(), [&](const Chip& c) { return c.node == node; });
    }

    std::optional<size_t> local_index(uint64_t asic) const {
        for (size_t i = 0; i < chips_.size(); ++i) {
            if (chips_[i].asic == asic) {
                return i;
            }
        }
        return std::nullopt;
    }

    // Whether the service on chip `src` has a channel toward `node` (on this host or another).
    bool reaches(size_t src, const FabricNodeId& node) const {
        const auto it = chips_[src].info.channels_toward.find(node);
        return it != chips_[src].info.channels_toward.end() && !it->second.empty();
    }

    static nlohmann::json read_json(const fs::path& path) {
        std::ifstream in(path);
        return nlohmann::json::parse(in);
    }

    static void write_json(const fs::path& path, const nlohmann::json& doc) {
        const fs::path tmp = path.string() + ".tmp";
        std::ofstream(tmp) << doc.dump(1);
        fs::rename(tmp, path);
    }

    // Whether the service on chip `src` has a channel toward chip `dst` (not every pair of meshes is connected).
    bool reaches(size_t src, size_t dst) const {
        const auto it = chips_[src].info.channels_toward.find(chips_[dst].node);
        return it != chips_[src].info.channels_toward.end() && !it->second.empty();
    }

    static std::string name(const Chip& chip) {
        return fmt::format("{}:{} (asic {:#x})", *chip.node.mesh_id, chip.node.chip_id, chip.asic);
    }

    tt::umd::CoreCoord service_core(const Chip& chip) const {
        return tt::umd::CoreCoord(
            chip.info.virtual_core.x,
            chip.info.virtual_core.y,
            chip.info.on_dram ? tt::CoreType::DRAM : tt::CoreType::TENSIX,
            tt::CoordSystem::TRANSLATED);
    }

    sabi::Header header(const Chip& chip) {
        sabi::Header h{};
        cluster_.read_from_device(
            &h, chip.umd, service_core(chip), chip.info.l1_noc_offset + chip.info.layout_addr, sizeof(h));
        return h;
    }

    uint32_t counter(const Chip& dst, uint32_t flow) {
        uint32_t value = 0;
        const uint32_t addr = dst.completions_addr + (dst.own_slot * dst.flows + flow) * 4;
        cluster_.read_from_device(&value, dst.umd, service_core(dst), dst.info.l1_noc_offset + addr, sizeof(value));
        return value;
    }

    // The chunk at `loc`, on its group's primary chip, if that chip is one this host attached.
    std::optional<Chunk> chunk(const kv::KvChunkAddressTable& table, const kv::KvCacheLocation& loc) const {
        if (loc.size_bytes == 0 || loc.size_bytes % sabi::NOC_ALIGNMENT != 0) {
            return std::nullopt;
        }
        const FabricNodeId node = table.get_device_group(loc.device_group_index).fabric_node_ids.front();
        for (size_t i = 0; i < chips_.size(); ++i) {
            if (chips_[i].node != node) {
                continue;
            }
            const uint32_t view = kv::addr_channel(loc.noc_addr);
            TT_FATAL(view < chips_[i].dram_views.size(), "DRAM view {} out of range on {}", view, name(chips_[i]));
            const DramView& v = chips_[i].dram_views[view];
            return Chunk{
                .chip = i,
                .at = {{v.core.x, v.core.y}, static_cast<uint32_t>(v.address_offset + kv::addr_local(loc.noc_addr))},
                .bytes = loc.size_bytes};
        }
        return std::nullopt;
    }

    tt::umd::CoreCoord dram_core(const Chunk& c) const {
        return tt::umd::CoreCoord{
            c.at.virtual_core.x, c.at.virtual_core.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED};
    }

    std::vector<uint32_t> read(const Chunk& c) {
        std::vector<uint32_t> words(c.bytes / 4);
        cluster_.read_from_device(words.data(), chips_[c.chip].umd, dram_core(c), c.at.addr, c.bytes);
        return words;
    }

    // Fills a destination with a word the copy must overwrite.
    void clear(const Chunk& c) {
        const std::vector<uint32_t> fill(c.bytes / 4, 0xDEADBEEF);
        cluster_.write_to_device(fill.data(), c.bytes, chips_[c.chip].umd, dram_core(c), c.at.addr);
    }

    void post(const Chunk& src, const Chunk& dst, uint32_t flow) {
        const host_rdma::WriteRequest request{
            .src = src.at, .dst = chips_[dst.chip].node, .dst_at = dst.at, .size = src.bytes, .flow = flow};
        chips_[src.chip].client->write_batch(std::span<const host_rdma::WriteRequest>(&request, 1));
    }

    // Unsigned subtraction handles a wrapping 32-bit counter. An extra completion is also a failure.
    bool wait_for_writes(const Chip& dst, uint32_t flow, ExpectedWrites expected, const std::string& what) {
        const auto deadline = std::chrono::steady_clock::now() + o_.timeout;
        uint32_t landed = counter(dst, flow) - expected.before;
        while (landed < expected.count && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
            landed = counter(dst, flow) - expected.before;
        }
        if (landed != expected.count) {
            fail(fmt::format("{}: {} completions, expected {}", what, landed, expected.count));
            return false;
        }
        return true;
    }

    bool wait_and_verify(
        const Chunk& src, const Chunk& dst, uint32_t flow, ExpectedWrites expected, const std::vector<uint32_t>& data) {
        const Chip& d = chips_[dst.chip];
        const std::string what = fmt::format(
            "{} DRAM {:#x} -> {} DRAM {:#x} flow {} ({} B)",
            name(chips_[src.chip]),
            src.at.addr,
            name(d),
            dst.at.addr,
            flow,
            src.bytes);
        if (!wait_for_writes(d, flow, expected, what)) {
            return false;
        }
        const auto got = read(dst);
        if (got != data) {
            const auto bad = std::mismatch(got.begin(), got.end(), data.begin());
            fail(fmt::format(
                "{}: data differs at word {} (got {:#x}, want {:#x})",
                what,
                bad.first - got.begin(),
                *bad.first,
                *bad.second));
            return false;
        }
        return true;
    }

    Options o_;
    tt::umd::Cluster cluster_{tt::umd::ClusterOptions{.num_host_mem_ch_per_mmio_device = 0}};
    std::vector<Chip> chips_;
    std::vector<std::pair<Chunk, Chunk>> pairs_;
    std::map<std::string, uint64_t> map_nodes_;  // every map chip's node "<mesh>:<chip>" -> asic, any host
};

}  // namespace

int main(int argc, char** argv) {
    try {
        Driver driver(parse(argc, argv));
        driver.attach();
        if (driver.cross()) {
            driver.run_cross_phase();
            fmt::print("{} ({} failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
            return failures == 0 ? 0 : 1;
        }
        driver.test_alive();
        driver.plan_from_kv_table();
        driver.test_loopback();
        driver.test_batch();
        driver.drain();
    } catch (const std::exception& e) {
        fmt::print(stderr, "ERROR {}\n", e.what());
        return 2;
    }
    fmt::print("{} ({} failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
