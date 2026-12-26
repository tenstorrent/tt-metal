// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-logger/tt-logger.hpp>
#include <internal/drisc_service/client.hpp>
#include <cstdlib>
#include <set>
#include <tracy/Tracy.hpp>
#include "flat_routed_expert_program_factory.hpp"
#include "../../common/kernels/packed_expert_rows.hpp"

#include "flat_routed_expert_plan.hpp"
#include "ttnn/operations/experimental/moe_block/common/chip_program.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"

#include <algorithm>
#include <cstdlib>

#include <array>
#include <cmath>
#include <initializer_list>
#include <map>
#include <string>

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/tensor/tensor_utils.hpp"
#include <unordered_map>
#include <sys/resource.h>
#include <memory>
#include <mutex>
#include <cstdio>
#include <optional>
#include "ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp"

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {
namespace {
namespace ds = tt::tt_metal::internal::drisc_service;
using tt::tt_metal::CoreCoord;
// DRISC service gate/up weight streaming (svc_gu): device-seat cache & 512B L1 staging buffer.
struct SvcSeats {
    std::vector<std::unique_ptr<ds::Client>> clients;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> pages;
    // Same logical receivers, but DRISC slot addresses and seat coordinates are per chip.
    std::vector<std::vector<ds::DeviceSeat>> seats;
    std::vector<std::vector<uint32_t>> worker_xy;
    std::vector<uint32_t> page_addr;
    uint32_t persist_addr = 0;  // per-SvcSeats 64B Tensix-only persist line [call_base, seq], zeroed at attach
};

struct SvcSeatsKey {
    const void* mesh = nullptr;
    bool y_row_major = false;
    bool fused = false;
    uint32_t banks = 0;
    uint32_t rg = 0;
    std::vector<std::pair<uint32_t, uint32_t>> gate_up_cores;

    bool operator<(const SvcSeatsKey& o) const {
        return std::tie(mesh, fused, y_row_major, banks, rg, gate_up_cores) <
               std::tie(o.mesh, o.fused, o.y_row_major, o.banks, o.rg, o.gate_up_cores);
    }
};

struct SvcSeatsCache {
    std::mutex mu;
    std::map<SvcSeatsKey, std::shared_ptr<SvcSeats>> entries;
    std::set<const void*> close_hook_registered;
};

SvcSeatsCache& svc_held() {
    static SvcSeatsCache cache;
    return cache;
}

// A fused program is built while the large, temporary expert arena is live.
// Regular L1 allocated then can sit below other programs' static CBs even
// with a top-down allocator. Keep cross-call state in a shard per worker.
std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> svc_buffer(
    tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t bytes, bool fused) {
    using namespace tt::tt_metal;
    const auto grid = mesh_device.compute_with_storage_grid_size();
    const CoreRangeSet cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const uint32_t count = fused ? cores.num_cores() : mesh_device.allocator()->get_num_banks(BufferType::L1);
    tt::tt_metal::distributed::DeviceLocalBufferConfig config{
        .page_size = bytes, .buffer_type = fused ? BufferType::L1_SMALL : BufferType::L1};
    if (fused) {
        auto shard = ShardSpecBuffer(cores, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {count, 1});
        config.sharding_args = BufferShardingArgs(std::move(shard), TensorMemoryLayout::HEIGHT_SHARDED);
    } else {
        config.bottom_up = true;
    }
    const uint64_t size = uint64_t{bytes} * count;
    auto buffer = tt::tt_metal::distributed::MeshBuffer::create(
        tt::tt_metal::distributed::ReplicatedBufferConfig{.size = size}, config, &mesh_device);
    std::vector<uint32_t> zeros(size / sizeof(uint32_t), 0);
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device.shape())) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (!mesh_device.is_local(coord)) {
            continue;
        }
#pragma clang diagnostic pop
        tt::tt_metal::distributed::WriteShard(mesh_device.mesh_command_queue(), buffer, zeros, coord, true);
    }
    return buffer;
}

std::shared_ptr<SvcSeats> svc_seats_for(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const std::vector<CoreCoord>& gate_up_cores,
    const std::vector<CoreCoord>& lead_cores,
    const std::vector<uint32_t>& lead_bank,
    uint32_t banks,
    uint32_t rg,
    bool y_row_major,
    bool fused) {
    SvcSeatsKey key;
    key.fused = fused;
    key.mesh = &mesh_device;
    key.y_row_major = y_row_major;
    key.banks = banks;
    key.rg = rg;
    key.gate_up_cores.reserve(gate_up_cores.size());
    for (const auto& c : gate_up_cores) {
        key.gate_up_cores.emplace_back(static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y));
    }

    auto& cache = svc_held();
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        if (auto it = cache.entries.find(key); it != cache.entries.end() && it->second) {
            return it->second;
        }
    }

    // Never erase prior SvcSeats entries on this mesh while it is open: cached programs in TTNN's Program Cache
    // still reference their DRISC slot, h->pages control page, and persist_addr until MeshDevice::close().
    const auto devices = mesh_device.get_devices();
    TT_FATAL(!devices.empty(), "svc_gu requires at least one local device");
    rlimit limit{};
    if (::getrlimit(RLIMIT_NOFILE, &limit) == 0 && limit.rlim_cur < limit.rlim_max) {
        limit.rlim_cur = std::min(limit.rlim_max, std::max<rlim_t>(limit.rlim_cur, 65536));
        ::setrlimit(RLIMIT_NOFILE, &limit);
    }

    std::vector<std::vector<uint32_t>> in_bank(banks);
    for (uint32_t d = 0; d < lead_cores.size(); ++d) {
        in_bank[lead_bank[d]].push_back(d);
    }
    uint32_t max_b = 0;
    for (const auto& v : in_bank) {
        max_b = std::max<uint32_t>(max_b, v.size());
    }
    const uint32_t C = (max_b + 1) / 2;
    auto h = std::make_shared<SvcSeats>();
    // One control page per client, followed by the persistent sequence line.
    h->pages = svc_buffer(mesh_device, 64u * (C + 1u), fused);
    const uint32_t base = static_cast<uint32_t>(h->pages->address());
    h->persist_addr = base + 64u * C;
    std::set<std::pair<uint32_t, uint32_t>> used;
    for (const auto& c : gate_up_cores) {
        used.insert({c.x, c.y});
    }
    for (const auto& c : lead_cores) {
        used.insert({c.x, c.y});
    }
    std::vector<CoreCoord> spare;
    const auto g = mesh_device.compute_with_storage_grid_size();
    for (uint32_t y = 0; y < g.y; ++y) {
        for (uint32_t x = 0; x < g.x; ++x) {
            if (!used.contains({x, y})) {
                spare.emplace_back(x, y);
            }
        }
    }
    uint32_t next_spare = 0;
    h->seats.reserve(devices.size());
    h->page_addr.resize(lead_cores.size());
    auto& cluster = ds::metal_umd_cluster();
    std::vector<uint32_t> all_banks(banks);
    for (uint32_t b = 0; b < banks; ++b) {
        all_banks[b] = b;
    }
    for (auto* dev : devices) {
        auto& seats = h->seats.emplace_back(lead_cores.size());
        next_spare = 0;
        for (uint32_t c = 0; c < C; ++c) {
            std::map<std::pair<uint32_t, uint32_t>, std::pair<CoreCoord, int>> who;
            for (uint32_t b = 0; b < banks; ++b) {
                for (uint32_t noc = 0; noc < 2; ++noc) {
                    const uint32_t i = 2 * c + noc;
                    if (i < in_bank[b].size()) {
                        who[{b, noc}] = {lead_cores[in_bank[b][i]], int(in_bank[b][i])};
                    } else {
                        who[{b, noc}] = {spare.at(next_spare++), -1};
                    }
                }
            }
            auto page = [&](uint32_t bank, uint32_t noc) -> std::optional<ds::DeviceControlPage> {
                const auto v = dev->worker_core_from_logical_core(who.at({bank, noc}).first);
                return ds::DeviceControlPage{base + 64ull * c, static_cast<uint32_t>((v.y << 6) | v.x)};
            };
            const char* no_mpfe = std::getenv("FLAT_SVC_NO_MPFE");
            ds::MpfeWeights mpfe_weights = (no_mpfe != nullptr && std::strtoul(no_mpfe, nullptr, 0) != 0u)
                                               ? ds::MpfeWeights{0, 0, 0}
                                               : (y_row_major ? ds::MpfeWeights{1, 0, 2} : ds::MpfeWeights{1, 0, 0});
            if (const char* mpfe_env = std::getenv("FLAT_SVC_MPFE"); mpfe_env != nullptr && *mpfe_env != '\0') {
                unsigned int w0 = 0, w1 = 0, w2 = 0;
                if (std::sscanf(mpfe_env, "%u,%u,%u", &w0, &w1, &w2) >= 2) {
                    mpfe_weights =
                        ds::MpfeWeights{static_cast<uint8_t>(w0), static_cast<uint8_t>(w1), static_cast<uint8_t>(w2)};
                }
            }
            h->clients.push_back(
                std::make_unique<ds::Client>(cluster, dev->id(), all_banks, ds::IssuePath::Window, mpfe_weights, page));
            if (c == 0) {
                std::string line = fmt::format(
                    "svc_gu chip={} weights={{{},{},{}}} mpfe_status:",
                    dev->id(),
                    mpfe_weights[0],
                    mpfe_weights[1],
                    mpfe_weights[2]);
                for (uint32_t b = 0; b < banks; ++b) {
                    const auto st = h->clients.back()->seat(b, 1).mpfe_status();
                    line += fmt::format(" b{}=({:#x},{:#x},{:#x})", b, st[0], st[1], st[2]);
                }
                log_info(tt::LogMetal, "{}", line);
            }
            for (const auto& [bn, cd] : who) {
                if (cd.second < 0) {
                    continue;
                }
                seats[cd.second] = h->clients.back()->seat(bn.first, bn.second).device_seat();
                h->page_addr[cd.second] = base + 64 * c;
            }
        }
    }

    // A split pipeline stage builds all chip descriptors on both ranks.
    // Only the host that owns the chip can acquire its DRISC seats.
    namespace ccl_common = ttnn::operations::ccl::common;
    const auto records = ccl_common::exchange_chip_records(
        mesh_device,
        ccl_common::mesh_distributed_context(mesh_device),
        9 * lead_cores.size() + gate_up_cores.size(),
        [&](const auto& coord) {
            auto* dev = mesh_device.get_device(coord[0], coord[1]);
            const auto idx = std::find(devices.begin(), devices.end(), dev) - devices.begin();
            std::vector<uint32_t> out;
            for (const auto& st : h->seats.at(idx)) {
                out.insert(
                    out.end(),
                    {st.drisc_x,
                     st.drisc_y,
                     st.command_queue_addr,
                     st.doorbell_addr,
                     st.stream_desc_addr,
                     st.bank_noc_xy_addr,
                     st.stream_loads_addr,
                     st.stream_ack_base,
                     st.gen});
            }
            for (auto core : gate_up_cores) {
                const auto v = dev->worker_core_from_logical_core(core);
                out.push_back(static_cast<uint32_t>((v.y << 6) | v.x));
            }
            return out;
        });
    h->seats.assign(records.size(), std::vector<ds::DeviceSeat>(lead_cores.size()));
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& rec = records[i];
        size_t j = 0;
        for (auto& st : h->seats[i]) {
            st.drisc_x = rec[j++];
            st.drisc_y = rec[j++];
            st.command_queue_addr = rec[j++];
            st.doorbell_addr = rec[j++];
            st.stream_desc_addr = rec[j++];
            st.bank_noc_xy_addr = rec[j++];
            st.stream_loads_addr = rec[j++];
            st.stream_ack_base = rec[j++];
            st.gen = rec[j++];
        }
        h->worker_xy.emplace_back(rec.begin() + j, rec.end());
    }
    bool register_hook = false;
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        auto [it, inserted] = cache.entries.emplace(key, h);
        if (!inserted) {
            return it->second;
        }
        register_hook = cache.close_hook_registered.insert(&mesh_device).second;
    }
    if (register_hook) {
        ds::at_mesh_close(mesh_device, [mesh = &mesh_device] {
            auto& c = svc_held();
            std::vector<std::shared_ptr<SvcSeats>> to_drop;
            {
                std::lock_guard<std::mutex> lock(c.mu);
                for (auto it = c.entries.begin(); it != c.entries.end();) {
                    if (it->first.mesh == mesh) {
                        to_drop.push_back(std::move(it->second));
                        it = c.entries.erase(it);
                    } else {
                        ++it;
                    }
                }
                c.close_hook_registered.erase(mesh);
            }
            // Destroy outside the mutex so SeatClientImpl::~SeatClientImpl() never runs under lock.
            to_drop.clear();
        });
    }
    return h;
}

uint32_t svc_staging_for(tt::tt_metal::distributed::MeshDevice& mesh_device, bool fused) {
    const auto key = std::make_pair(&mesh_device, fused);
    static std::mutex mu;
    static std::map<
        std::pair<tt::tt_metal::distributed::MeshDevice*, bool>,
        std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>>
        held;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (auto it = held.find(key); it != held.end() && it->second) {
            return static_cast<uint32_t>(it->second->address());
        }
    }
    auto b = svc_buffer(mesh_device, 320u, fused);  // (the last grant slot ends at 320)
    bool register_hook = false;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto [it, inserted] = held.emplace(key, b);
        if (!inserted) {
            return static_cast<uint32_t>(it->second->address());
        }
        register_hook = true;
    }
    if (register_hook) {
        ds::at_mesh_close(mesh_device, [key] {
            std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> drop;
            {
                std::lock_guard<std::mutex> lock(mu);
                if (auto it = held.find(key); it != held.end()) {
                    drop = std::move(it->second);
                    held.erase(it);
                }
            }
            drop.reset();
        });
    }
    return static_cast<uint32_t>(b->address());
}

uint32_t bench_env_u32(const char* name, uint32_t dflt) {
    const char* e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : dflt;
}
}  // namespace

namespace factory_detail {
using tt::tt_metal::CoreCoord;
// The flat expert's compile-time options by name (kernels/flat_options.hpp): every kernel of the program gets all of
// them as named compile-time args; a kernel's own values (its CBs, its semaphores) are added on top
using Options = std::map<std::string, uint32_t>;
using tt::constants::TILE_HEIGHT;

constexpr uint32_t DW_BATCH = 2;
// Semaphore IDs are local to a core. The feeder, gate/up and down roles can reuse IDs across roles.
constexpr uint32_t kFlatSemaphoreCount = 16;
constexpr uint32_t MAILBOX = 0, GRANT = 1, XCONS = 2, XEND = 3;
constexpr uint32_t DATA = 4, HARR = 5, GO = 6, DONE = 7, GATH = 8, XARR = 9, SFREE = 10, SCHED_READY = 11, HSFREE = 12,
                   GATH1 = 14, GATH2 = 15;
constexpr std::array<uint32_t, 4> kFeederArrivalSem = {HARR, DONE, HSFREE, GATH1};
constexpr uint32_t X_HEAD0_FREED = HARR, X_HEAD1_FREED = GO;

constexpr bool valid_role_semaphores(std::initializer_list<uint32_t> ids) {
    uint32_t seen = 0;
    for (uint32_t id : ids) {
        if (id >= kFlatSemaphoreCount || (seen & (1u << id)) != 0) {
            return false;
        }
        seen |= 1u << id;
    }
    return true;
}
static_assert(valid_role_semaphores({SCHED_READY, X_HEAD0_FREED, X_HEAD1_FREED}));
static_assert(valid_role_semaphores(
    {SCHED_READY,
     MAILBOX,
     GRANT,
     XCONS,
     XEND,
     DATA,
     GO,
     XARR,
     SFREE,
     kFeederArrivalSem[0],
     kFeederArrivalSem[1],
     kFeederArrivalSem[2],
     kFeederArrivalSem[3]}));
static_assert(valid_role_semaphores({SCHED_READY, HARR, HSFREE, DONE, GATH, GATH1, GATH2}));

constexpr const char* KDIR = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/device/kernels/";

// A runtime-arg list whose buffer-address words are recorded for the cache-hit patch.
struct Args {
    std::vector<uint32_t> v;
    std::vector<std::tuple<uint32_t, FlatAddr, uint32_t>> addr;
    Args& lit(uint32_t x) {
        v.push_back(x);
        return *this;
    }
    Args& lits(const std::vector<uint32_t>& xs) {
        v.insert(v.end(), xs.begin(), xs.end());
        return *this;
    }
    Args& a(FlatAddr s, uint32_t off = 0) {
        addr.emplace_back(v.size(), s, off);
        v.push_back(off);
        return *this;
    }
    Args& cat(const Args& o) {
        for (const auto& [i, s, off] : o.addr) {
            addr.emplace_back(v.size() + i, s, off);
        }
        v.insert(v.end(), o.v.begin(), o.v.end());
        return *this;
    }
};

tt::DataFormat w_format(bool bf8) { return bf8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b; }

// `options` with some changed (a kernel's own values)
Options with(Options options, std::initializer_list<std::pair<const std::string, uint32_t>> changes) {
    for (const auto& [name, value] : changes) {
        TT_FATAL(options.contains(name), "flat_routed_expert: no option {}", name);
        options[name] = value;
    }
    return options;
}

// `options` with values added (a kernel's own named compile-time args: the names its header lists)
Options with_added(Options options, std::initializer_list<std::pair<const std::string, uint32_t>> values) {
    for (const auto& [name, value] : values) {
        TT_FATAL(!options.contains(name), "flat_routed_expert: option {} is already set", name);
        options[name] = value;
    }
    return options;
}

// A kernel into the program descriptor: its handle is its index in the descriptor's kernels (the Program built from
// the descriptor creates the kernels in that order).
tt::tt_metal::KernelHandle add_kernel(
    tt::tt_metal::ProgramDescriptor& program, tt::tt_metal::KernelDescriptor kernel_descriptor) {
    program.kernels.push_back(std::move(kernel_descriptor));
    return static_cast<tt::tt_metal::KernelHandle>(program.kernels.size() - 1);
}

// A core's runtime args: a second call for the same core replaces its args (the Program API's SetRuntimeArgs).
void set_runtime_args(
    tt::tt_metal::KernelDescriptor& kernel_descriptor, const CoreCoord& core, std::vector<uint32_t> runtime_args) {
    for (auto& [args_core, core_args] : kernel_descriptor.runtime_args) {
        if (args_core == core) {
            core_args = std::move(runtime_args);
            return;
        }
    }
    kernel_descriptor.runtime_args.emplace_back(core, std::move(runtime_args));
}
}  // namespace factory_detail
using namespace factory_detail;

std::vector<std::pair<std::string, uint32_t>> flat_schedule_options(
    const FlatRoutedExpertConfig& /*cfg*/, const FlatRoutedExpertPlan& p) {
    // pin_hot_expert can halve this skew threshold when both projections can reuse a long run's weights.
    constexpr uint32_t kPinMinRatio = 8;
    return {
        {"max_experts", flat_max_experts(p)},
        {"rows_per_sub_block", p.row_tiles_per_sub_block * TILE_HEIGHT},
        {"gate_up_ring_regions", p.gate_up_weight_ring_blocks / p.gate_up_k_blocks},
        {"pin_chunk_sub_blocks", p.pin},
        {"pin_min_ratio", p.pin ? kPinMinRatio : 0u}};
}

FlatProgramHandles add_flat_routed_expert_program(
    tt::tt_metal::ProgramDescriptor& program,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& cfg,
    const FlatRoutedExpertPlan& p,
    const FlatRoutedExpertInputs& t,
    ttsl::optional_reference<const tt::tt_metal::MeshTensor> y_table, uint32_t mesh_index) {
    // The cached plan is commonly created by the arena before the combine is built.
    // Only the program knows whether it has a streaming Y handoff.
    const bool svc_port = cfg.y_l1 && p.gate_up_drisc_stream;
    TT_FATAL(
        !cfg.y_l1 || svc_port == (bench_env_u32("MOE_FLAT_DRISC_GU", 0u) != 0u),
        "CMD_STREAM request and fused program disagree, check the gate/up plan and process environment");
    using namespace tt::tt_metal;
    auto* device = &mesh_device;
    FlatProgramHandles sv;
    const auto phys = [device](const CoreCoord& c) { return device->worker_core_from_logical_core(c); };
    const auto pk = [&](const CoreCoord& c) {
        const auto q = phys(c);
        return static_cast<uint32_t>((q.x << 16) | q.y);
    };
    const uint32_t E = p.experts_per_chip, MT = p.row_tiles_per_sub_block, NP = p.gate_up_pairs_per_core,
                   It = p.intermediate_tiles, Ht = p.hidden_tiles;
    const uint32_t w_tile = p.weight_tile_bytes, banks = p.dram_banks, NR = p.gate_up_rectangles.size();
    constexpr uint32_t num_feeders = kFeederArrivalSem.size();
    TT_FATAL(
        p.x_feeder_cores.size() == num_feeders,
        "flat_routed_expert: expected 4 X feeders, got {}",
        p.x_feeder_cores.size());
    const uint32_t n_slots = p.gate_up_weight_slots, ngu = p.gate_up_cores.size(), ND = p.down_cores.size();
    TT_FATAL(
        n_slots == banks,
        "flat_routed_expert: one gate/up weight slot a DRAM bank ({} slots, {} banks)",
        n_slots,
        banks);
    // x after the tilize and h after gate/up: bfp8 tiles, or bf16 with layout.x_bf16 / h_bf16 (the plan's sizes)
    const uint32_t x_tile = p.x_tile_bytes, h_tile = p.h_tile_bytes;
    // Row passes: when DST cannot hold a whole sub-block's gate/up tiles, the gate/up compute does a sub-block in
    // passes of RP row tiles each (4 DST tiles' worth, at most the sub-block's MT); RP 0: one pass.
    const bool gu_rp = p.gate_up_row_passes && !p.gate_up_full_sync;
    const uint32_t RP = gu_rp ? std::min(MT, std::max(1u, kDstFp32HalfSyncTiles / p.gate_up_weight_tiles_per_row)) : 0;
    // The x path moves x in blocks of XR row tiles: a row pass's rows with row passes, else a sub-block's. Each pass
    // then waits for and frees its own x blocks, so the next sub-block's x streams in during the whole sub-block, not
    // only once the last pass frees the ring. The ring keeps its bytes: p.x_ring_blocks blocks of MT row tiles are
    // MT / XR times as many x blocks.
    const uint32_t XR = gu_rp ? RP : MT;
    TT_FATAL(MT % XR == 0, "flat_routed_expert: x rows {} do not divide the sub-block's {}", XR, MT);
    // (the x path counts an expert's x row groups - XR row tiles over all K blocks - in 16 bits: the x forwarder's
    // list, gate_up_core_reader.cpp)
    TT_FATAL(
        (uint64_t(p.max_tokens_per_expert) + XR * TILE_HEIGHT - 1) / (XR * TILE_HEIGHT) < (1u << 16),
        "flat_routed_expert: {} tokens an expert in x row groups of {} rows: over 65535 row groups",
        p.max_tokens_per_expert,
        XR * TILE_HEIGHT);
    const uint32_t x_blk = MT * kKBlk, x_ring_bytes = p.x_ring_blocks * x_blk * x_tile;
    const uint32_t x_bytes = XR * kKBlk * x_tile;  // an x block
    const uint32_t PIN = p.pin;
    TT_FATAL(NR == 2, "flat_routed_expert: two gate/up rectangles");

    // ---- per-core pieces ----
    std::vector<uint32_t> head_xy, gu_xy;
    const uint32_t coord_xy = pk(p.coordinator_cores[0]);
    for (uint32_t d : p.down_chain_heads) {
        head_xy.push_back(pk(p.down_cores[d]));
    }
    for (uint32_t i = 0; i < ngu; ++i) {
        gu_xy.push_back(pk(p.gate_up_cores[i]));
    }
    std::vector<std::vector<uint32_t>> rect_cores(NR);
    for (uint32_t ci = 0; ci < ngu; ++ci) {
        rect_cores[p.rectangle_of(p.gate_up_cores[ci])].push_back(ci);
    }
    // x delivery: x is read from DRAM once by 4 symmetric direct feeders (one quarter of the super-blocks each) and
    // delivered by unicast "snakes", not multicast (multicast into the rectangle wedged NOC0 beside the weight and DRAM
    // traffic). All feeders write their blocks directly into both rectangles' snake heads; every gate/up core then
    // forwards each block to the next core of its snake (down a column, wrapping inside the rectangle, one column over,
    // on down) once that core has freed the block's ring slot. A block travels as x_pieces pieces, each forwarded as
    // soon as it has arrived (cut-through: the next core need not wait for the whole block). The forwarder runs on the
    // gate/up NCRISC on NOC0 (gate_up_x_forwarder.cpp), the receiver on the BRISC on NOC1 (gate_up_core_reader.cpp). (a
    // piece is one NoC write into L1: its size a multiple of the L1 alignment)
    const auto props = tt::tt_metal::experimental::get_device_properties(mesh_device);
    const uint32_t l1_align = props.node_local_mem_alignment();
    const auto aligned = [&](uint32_t n) { return x_bytes % n == 0 && (x_bytes / n) % l1_align == 0; };
    // Pieces a block: one a row tile when the x path is split by row pass (XR < MT: fewer, larger pieces than 4 a
    // block, so the pieces in flight carry more bytes: GLM-5.3 4x4 M 320 1055 vs 1192 us with 4 a 2-row block); else
    // kXPieces (set with the op), or 2 / 1 when 4 pieces would not be L1-aligned.
    constexpr uint32_t kXPieces = 4;
    const uint32_t x_pieces =
        (XR < MT || XR <= 2) && aligned(XR) ? XR : (aligned(kXPieces) ? kXPieces : (aligned(2) ? 2 : 1));
    // Pieces the forwarder keeps in flight: X_FWD_DEPTH while it forwards a schedule entry (an expert, or a pinned
    // expert's share) of at least X_FWD_DEEP_ROW_TILES row tiles, X_FWD_SHALLOW for shorter entries (whose weight
    // reads, beside it on the NOC, it would slow). Measured against 3 everywhere on a P150: GLM-5.3 4x4 10240 uniform
    // 1218.3 -> 1157 us (-5.1%), DSV4.1-Flash 8x4 5120 hot -12.1%, K3 8x4 5120 hot -2.8%, no case +0.3% or more;
    // short experts (GLM-5.3 8x4 5120 uniform) stay at 3. The forwarder's transaction ids are 1 .. X_FWD_DEPTH; the
    // weight reads' on the same RISC start at 8.
    constexpr uint32_t X_FWD_DEPTH = 6u;
    constexpr uint32_t X_FWD_SHALLOW = 3u, X_FWD_DEEP_ROW_TILES = 6u;
    // (8: kGateUpReadFirstTrid, kernels/gate_up_weight_read.hpp - a kernel header; the forwarder asserts it too)
    static_assert(X_FWD_DEPTH < 8, "the x forwarder's transaction ids 1 .. X_FWD_DEPTH stay below the weight reads");
    log_info(
        tt::LogOp,
        "flat_routed_expert: 4 direct x feeders, unicast snakes: {} pieces a block, {} in flight for schedule "
        "entries of {}+ row tiles, else {}",
        x_pieces,
        X_FWD_DEPTH,
        X_FWD_DEEP_ROW_TILES,
        X_FWD_SHALLOW);
    struct XLink {
        uint32_t pred = 0, succ0 = 0, snake = 0;
    };
    std::vector<XLink> xlink(ngu);
    std::vector<uint32_t> x_head(NR, 0);
    // Start both vertical snakes (west and east) on the row of the first feeder when possible.
    const uint32_t feeder_row = p.x_feeder_cores[0].y;
    for (uint32_t k = 0; k < NR; ++k) {
        const auto [x0, x1, y0, y1] = p.gate_up_rectangles[k];
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> at;
        for (uint32_t ci : rect_cores[k]) {
            at[{p.gate_up_cores[ci].x, p.gate_up_cores[ci].y}] = ci;
        }
        const uint32_t W = x1 - x0 + 1, H = y1 - y0 + 1;
        TT_FATAL(at.size() == W * H, "flat x snakes: rectangle {} is not full of gate/up cores", k);
        std::vector<uint32_t> seq;
        uint32_t row = std::clamp<uint32_t>(feeder_row, y0, y1);
        for (uint32_t i = 0; i < W; ++i) {
            for (uint32_t r = 0; r < H; ++r) {
                const uint32_t y = y0 + (row - y0 + r) % H;
                seq.push_back(at.at({x0 + i, y}));
                if (r + 1 == H) {
                    row = y;
                }
            }
        }
        x_head[k] = seq.front();
        for (size_t j = 0; j < seq.size(); ++j) {
            XLink& l = xlink[seq[j]];
            l.snake = k;
            l.pred = j ? pk(p.gate_up_cores[seq[j - 1]]) : 0;
            l.succ0 = j + 1 < seq.size() ? pk(p.gate_up_cores[seq[j + 1]]) : 0;
        }
    }
    const uint32_t ng_bytes = 4 * p.global_experts;
    // (the schedule args, expert_schedule.hpp: every expert with tokens is served - from 1 token, no upper bound)
    constexpr uint32_t kServeFromTokens = 1, kServeUpToTokens = 1000000000;
    Args dyn;
    dyn.a(FlatAddr::Counts)
        .a(FlatAddr::Regions)
        .lit(ng_bytes)
        .lit(kServeFromTokens)
        .lit(kServeUpToTokens)
        .a(FlatAddr::Ids)
        .lit(4 * E);

    // ---- compile-time options (kernels/flat_options.hpp) ----
    // (the schedule page and one scratch buffer: the plan's sizes, flat_routed_expert_plan.hpp)
    const uint32_t meta_bytes = flat_schedule_page_bytes(E);
    const uint32_t dyn_half = flat_schedule_scratch_bytes(p.global_experts, E, props.dram_alignment());
    const uint32_t nreg_gu = p.gate_up_weight_ring_blocks / p.gate_up_k_blocks;
    bool dn_reg = PIN != 0;
    for (uint32_t d = 0; d < ND && dn_reg; ++d) {
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(p.down_columns_per_core[d], p.down_k_tiles);
        const uint32_t k_blocks = p.down_k_tiles / kd;  // (kd divides p.down_k_tiles)
        const uint32_t dn_ring = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * k_blocks));
        dn_reg = dn_ring % k_blocks == 0 && dn_ring >= nreg_gu * k_blocks;
    }
    // gate/up row passes: DST holds fewer row tiles of gate/up tiles than a sub-block has (4 fp32 tiles, half sync)
    // The program's options; a kernel's own (marked) are set per kernel below. Every kernel builds the schedule from
    // the same schedule options, so every core builds the same schedule.
    Options options;
    for (const auto& [name, value] : flat_schedule_options(cfg, p)) {
        options[name] = value;
    }
    options["down_weights_per_load"] = dn_reg ? 1 : 0;
    const bool fused_bfp4 = cfg.y_l1 && !cfg.weights_bf8;
    // Restrict alternating loads to the 16-chip streaming layout. The schedule checks the
    // actual work per call, since a short replay can share a plan with a full chunk.
    options["alternate_unpinned_loads"] = fused_bfp4 && mesh_device.num_devices() == 16 && MT == 2 && E >= 16;
    options["schedule_order"] = bench_env_u32("FLAT_ORDER", 0u);  // LAB (expert_schedule.hpp)
    options["schedule_scratch_bytes"] = dyn_half;
    options["is_schedule_leader"] = 0;
    options["schedule_leader_xy"] = pk(p.x_feeder_cores[0]);
    options["schedule_ready_sem"] = SCHED_READY;
    options["schedule_page_bytes"] = meta_bytes;
    options["local_experts"] = E;
    options["hidden_tiles"] = Ht;
    options["intermediate_tiles"] = It;
    options["x_tile_bytes"] = x_tile;
    options["h_tile_bytes"] = h_tile;
    options["super_block_tiles"] = p.super_block_tiles;
    options["super_blocks_per_sub_block"] = p.super_blocks;
    options["x_block_k_tiles"] = kKBlk;
    options["x_arrived_sem"] = XARR;
    options["x_slot_free_sem"] = SFREE;
    // The standalone op reads BF16. Only the combined op consumes PackedExpertRows.
    options["x_packed"] = cfg.x_packed;
    options["x_indexed"] = t.token_index.has_value() ? 1 : 0;
    options["x_chain_pieces"] = x_pieces;
    // x (the feeders' writes into the snake heads and the snake's forwarding) gets unicast VC 3 to itself, so it does
    // not queue behind other traffic: h is on VC 0, the weight read requests and the default writes on 1, row-major y
    // on 2 (the combine uses none of them).
    options["x_vc"] = 3;
    options["rs_vc"] = bench_env_u32("FLAT_RS_VC", 1u);            // LAB: the K-split reduce-scatter's unicast VC
    options["h_link_depth"] = bench_env_u32("FLAT_H_LINK", 3u);    // LAB: h pieces in flight a down-chain link
    for (uint32_t feeder_index = 0; feeder_index < num_feeders; ++feeder_index) {
        const auto option_prefix = "x_feeder" + std::to_string(feeder_index);
        options[option_prefix + "_xy"] = pk(p.x_feeder_cores[feeder_index]);
        options[option_prefix + "_arr_sem"] = kFeederArrivalSem[feeder_index];
    }
    options["x_head0_freed_sem"] = X_HEAD0_FREED;
    options["x_head1_freed_sem"] = X_HEAD1_FREED;
    // the gate/up cores: the x receiver's consumed / end counts for the x forwarder (semaphores 2 / 3, free there)
    options["x_consumed_sem"] = XCONS;
    options["x_end_sem"] = XEND;
    // gate/up weights read by the gate/up cores (gate_up_weight_read.hpp): the receiver's grant counter (GRANT) and
    // its landed-blocks count (DATA), semaphore 0 the loads-list mailbox to the NCRISC reader
    options["gate_up_block_tiles"] = p.weight_block_tiles;
    options["gate_up_weight_ring_blocks"] = p.gate_up_weight_ring_blocks;
    options["gate_up_block_bytes"] = p.weight_block_tiles * w_tile;
    options["gate_up_blocks_per_expert"] = p.gate_up_k_blocks;
    options["gate_up_reads_in_flight"] = p.gate_up_reads_in_flight;
    options["gate_up_read_pieces"] = p.gate_up_block_pieces;
    options["gate_up_col_pass_units"] = p.gate_up_col_pass_units;
    options["gate_up_mailbox_sem"] = MAILBOX;
    options["gate_up_grant_sem"] = GRANT;
    options["gate_up_data_sem"] = DATA;
    // Start-up cap: until a gate/up core has its first x row group (all K blocks of the first x_row_tiles rows), it
    // lets its weight reads fill only 8 landing slots of its ring, not the whole ring (two experts' gate/up weights).
    // All 64 cores filling their rings at launch slows the start of the x snake, and the snake's tail paces every core
    // (through the h buffers). Only for loads of 24+ blocks: shorter ones need the full prefetch. 0: no cap. (The
    // reader lifts it early when its x ring holds fewer than K blocks: gate_up_core_reader.cpp.) On a P150, against no
    // cap: GLM-5.3 4x4 10240 -1.4%, 8x4 10240 -1.6%, K2.7 -1.2%; GLM-5.3-Flash's 16-block loads +1.8% at 8.
    constexpr uint32_t kStartCapMinBlocks = 24, kStartCapSlots = 8;
    options["gate_up_w_start"] = p.gate_up_k_blocks >= kStartCapMinBlocks ? kStartCapSlots : 0u;
    // the h exchange: the gate/up cores' slices into the down chain heads' buffers (one gather semaphore a buffer), go
    options["gate_up_core_count"] = ngu;
    options["gate_up_tile_pairs"] = NP;
    options["h_buffers"] = p.down_h_buffers;
    options["h_gather_sem_0"] = GATH;
    options["h_gather_sem_1"] = GATH1;
    options["h_gather_sem_2"] = GATH2;
    options["h_gather_sem_3"] = 0;  // (LAB: free on the down cores)
    options["h_gather_sem_4"] = 1;
    options["h_gather_sem_5"] = 2;
    options["go_sem"] = GO;
    options["half_width_gate_up"] = p.half_width_gate_up ? 1 : 0;
    options["nongated"] = p.nongated ? 1 : 0;
    const uint32_t KS = p.down_ksplit, Ks = p.down_k_tiles;  // (LAB K-split)
    options["down_ksplit"] = KS;
    options["down_out_columns"] = 0;
    options["down_team_columns"] = 0;
    options["down_out_offset"] = 0;
    options["h_gather_slices"] = ngu / KS;
    options["reduce_arrived_sem"] = XARR;
    options["reduce_free_sem"] = SFREE;
    options["reduce_arrived_sem1"] = 13;  // (free on the down cores)
    options["reduce_arrived_sem2"] = 3;
    options["reduce_free_sem1"] = 6;  // (per landing buffer: free on the down cores)
    options["reduce_free_sem2"] = 2;
    options["reduce_depth"] = p.down_rs_depth;
    options["partial_tile_bytes"] = p.down_part_tile_bytes;
    options["down_rs_owner"] = 1;  // (LAB K-split: the kernel group's)
    options["down_rs_owners"] = 1;
    options["rs_arg_base"] = 0;  // (LAB K-split: the reduce-scatter args, down_weight_reader's)
    options["lab_flags"] = [&] {
        const char* e = std::getenv("FLAT_LAB_FLAGS");
        // 16: the down weight reads on NoC 1, the default with a K-split. Without one, on 16-chip stages streaming to
        // the combine: NoC 1 only for calls averaging under 4 sub-blocks an expert (down_weight_reader.cpp). Not on 32
        // chips, where a skewed 5K chunk averages under 4 yet waits on h (GLM 5.3 8x4: +4% to +12%).
        constexpr uint32_t kReadsNoc1 = 16u, kUnder4SubBlocks = (4u << 10) | (1u << 14);
        const bool pick = fused_bfp4 && mesh_device.num_devices() == 16 && MT == 2;
        const uint32_t dflt = p.down_ksplit > 1 ? kReadsNoc1 : pick ? kReadsNoc1 | kUnder4SubBlocks : 0u;
        return e != nullptr && *e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : dflt;
    }();
    options["lab_prof"] = [] {
        const char* e = std::getenv("FLAT_LAB_PROF");
        return e != nullptr && e[0] == '1' ? 1u : 0u;
    }();
    options["gate_up_units"] = p.units_per_core;
    options["gate_up_units_h_tiles"] = p.units_per_core ? p.h_tiles_per_core : 0;
    options["row_tiles_per_pass"] = RP;
    options["x_ring_xblocks"] = p.x_ring_blocks * (MT / XR);  // (the plan's ring in x blocks of XR row tiles)
    options["x_row_tiles"] = XR;
    options["y_row_major"] = cfg.y_row_major ? 1 : 0;
    options["y_row_major_rows"] = 0;  // (the down kernels': their column width's)
    options["down_core_count"] = ND;
    options["h_arrived_sem"] = HARR;
    options["h_slot_free_sem"] = HSFREE;
    options["down_done_sem"] = DONE;
    options["down_weight_banks"] = banks;
    options["down_columns"] = 0;  // (the down kernels': their column width's)
    options["down_k_block_tiles"] = 0;
    options["down_block_tiles"] = 0;
    options["stream_h_halves"] = 0;
    options["down_weight_ring_blocks"] = 0;
    options["down_read_window"] = 0;
    options["combine_writer_index_arg"] = 0;  // (the y writers', running with the combine)
    options["combine_report_arg"] = 0;
    options["combine_handoff_arg"] = 0;
    // h pieces per sub-block down the chains
    const bool short_h = MT == 2 && NP == 1 && E >= 16 && p.gate_up_row_passes;
    const uint32_t H_PIECES = short_h ? 16u : 32u;

    // ---- kernels + runtime args ----
    // combine overlap (cfg.cmb_rt): a writer's own args end with its writer index (option combine_writer_index_arg),
    // then its report block (combine_report_arg: kFlatReportArgs; combine_handoff_arg: the kFlatYL1Args L1 hand-off
    // args) - per-core args, filled by set_flat_combine_report: the destinations differ by chip, and one program for
    // the mesh needs alike common args
    auto add_writer_rt = [&](KernelHandle k, const CoreCoord& c, Args args, uint32_t widx_arg) {
        if (cfg.cmb_rt) {
            TT_FATAL(
                args.v.size() == widx_arg && widx_arg < cfg.cmb_rt,
                "flat_routed_expert: {} writer args, the writer index planned at {} (cmb_rt {})",
                args.v.size(),
                widx_arg,
                cfg.cmb_rt);
            args.v.push_back(0);
            args.v.resize(args.v.size() + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0), 0u);
            sv.y_writers.emplace_back(k, c);
            sv.y_widx_arg = widx_arg;
            sv.y_report_arg = widx_arg + 1;
        }
        return args;
    };
    // the combine overlap (with_combine_overlap: row-major y, the writers report in slot order, cumulative counts)
    TT_FATAL(!cfg.cmb_rt || cfg.y_row_major, "flat_routed_expert: a combine overlap takes row-major y");
    // (a writer's per-core arg indices: the report after the writer index, the L1 hand-off after the report)
    auto writer_options = [&](const Options& base, uint32_t widx_arg) {
        if (!cfg.cmb_rt) {
            return base;
        }
        return with(
            base,
            {{"combine_writer_index_arg", widx_arg},
             {"combine_report_arg", widx_arg + 1},
             // (flat_with_program: y rows straight into the combine's L1)
             {"combine_handoff_arg", cfg.y_l1 ? widx_arg + 1 + kFlatReportArgs : 0u}});
    };
    auto add_rt = [&](KernelHandle k, const CoreCoord& c, const Args& args) {
        set_runtime_args(program.kernels[k], c, args.v);
        for (const auto& [i, s, off] : args.addr) {
            sv.patches.push_back({k, c, i, s, off});
        }
    };
    // Every data-movement kernel's positional compile-time args are the op's DRAM tensors' accessor args (a
    // TensorAccessorArgs chain is offset-based; every other compile-time arg is named), in flat_accessors.hpp's order:
    // x, y, counts, regions, expert ids, token index, the combine's y-row table. A program without a token index or
    // table gets a placeholder, built from no buffer, in its place.
    std::vector<uint32_t> acc_ct;
    for (const Tensor* tensor : {&t.x, &t.output, &t.counts, &t.regions, &t.global_expert_ids}) {
        TensorAccessorArgs(tensor->mesh_tensor()).append_to(acc_ct);
    }
    TensorAccessorArgs(ttnn::as_optional_mesh_tensor(t.token_index)).append_to(acc_ct);
    TT_FATAL(!cfg.y_l1 || y_table.has_value(), "flat_routed_expert: y_l1 needs the combine's row table");
    TensorAccessorArgs(y_table).append_to(acc_ct);
    auto dm = [&](const std::string& name,
                  const std::vector<CoreCoord>& cores,
                  DataMovementProcessor proc,
                  NOC noc,
                  const Options& kernel_options) {
        KernelDescriptor kernel_descriptor;
        kernel_descriptor.kernel_source = std::string(KDIR) + name;
        kernel_descriptor.source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel_descriptor.core_ranges = rect_ranges(cores);
        kernel_descriptor.compile_time_args = acc_ct;
        kernel_descriptor.named_compile_time_args = {kernel_options.begin(), kernel_options.end()};  // (sorted by name)
        // The kernels read the args table's names; standalone they stay runtime args (off, 0). The combine's
        // runtime_args_to_dram overwrites these when it converts the kernel.
        fill_args_table_named_args(kernel_descriptor);
        kernel_descriptor.opt_level = KernelBuildOptLevel::O2;  // (DataMovementConfig's default)
        kernel_descriptor.config =
            DataMovementConfigDescriptor{.processor = proc, .noc = noc, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
        return add_kernel(program, std::move(kernel_descriptor));
    };
    const auto fidelity = static_cast<MathFidelity>(cfg.math_fidelity);
    auto cp = [&](const std::string& name,
                  const std::vector<CoreCoord>& cores,
                  const Options& kernel_options,
                  bool fp32 = false,
                  bool full_sync = false) {
        KernelDescriptor kernel_descriptor;
        kernel_descriptor.kernel_source = std::string(KDIR) + name;
        kernel_descriptor.source_type = KernelDescriptor::SourceType::FILE_PATH;
        kernel_descriptor.core_ranges = rect_ranges(cores);
        kernel_descriptor.named_compile_time_args = {kernel_options.begin(), kernel_options.end()};  // (sorted by name)
        kernel_descriptor.opt_level = KernelBuildOptLevel::O3;  // (ComputeConfig's default)
        kernel_descriptor.config =
            ComputeConfigDescriptor{.math_fidelity = fidelity, .fp32_dest_acc_en = fp32, .dst_full_sync_en = full_sync};
        return add_kernel(program, std::move(kernel_descriptor));
    };

    // row-major y (cfg.y_row_major): the down compute pack-untilizes, the writers send row segments (y_row_major.hpp)
    const bool yrm = cfg.y_row_major;
    // the row-major out CB (bf16 row tiles of PCD pages) takes what the down cores' arena holds after the out region's
    // start up to the CBs every arena core shares (meta 6 / counts 7 at meta_off, past the largest role; the plan's
    // margin kDownOutMarginBytes is kept), at most 2 MT (a virtual expert ahead: kYRowsAheadSubBlocks) and 8 (the
    // writers' transaction ids 8..15: kYRowsMax)
    constexpr uint32_t kYRowsAheadSubBlocks = 2, kYRowsMax = 8;
    auto yrm_rows = [&](uint32_t pw) {
        const uint32_t room = p.schedule_page_offset - p.down_output_offset - kDownOutMarginBytes;
        return std::min({room / (pw * kBf16TileBytes), kYRowsAheadSubBlocks * MT, kYRowsMax});
    };
    constexpr uint32_t X_ROW_MAJOR_CB = 0, X_SUPER_BLOCK_CB = 1, META_CB = 6;
    // Each feeder gathers every fourth super-block, tilizes it and sends it to both snake heads.
    {
        // indexed mode: the token index address is the feeder reader's last runtime arg (after dyn)
        const bool indexed = t.token_index.has_value();
        const uint32_t idx_arg = 3 + static_cast<uint32_t>(dyn.v.size());
        const uint32_t x_page_bytes = t.x.buffer()->page_size();
        if (cfg.x_packed) {
            TT_FATAL(
                !cfg.layout.x_bf16 && indexed && t.x.dtype() == DataType::UINT32 &&
                    x_page_bytes == packed_expert_rows::row_bytes(p.hidden),
                "routed_experts_combine requires indexed packed rows with one slot per token");
        } else {
            // Standalone flat experts also accept BF16 rows striped across DRAM pages.
            const uint32_t seg_bytes = p.row_segment_bytes;
            TT_FATAL(
                x_page_bytes != 0 && (p.hidden * kBf16Bytes) % x_page_bytes == 0 &&
                    (x_page_bytes % seg_bytes == 0 || seg_bytes % x_page_bytes == 0),
                "flat_routed_expert: incompatible BF16 page {} and segment {} sizes",
                x_page_bytes,
                seg_bytes);
        }
        // x reads on NOC1, the feeders' sends on NOC0 (one RISC per NoC on a feeder: dedicated-NoC mode)
        const Options x_options = with_added(
            options,
            {{"x_row_major_cb", X_ROW_MAJOR_CB},
             {"x_super_block_cb", X_SUPER_BLOCK_CB},
             {"x_meta_cb", META_CB},
             {"x_page_bytes", x_page_bytes},
             {"row_chunks_per_read_barrier", cfg.x_packed ? p.gather_batch() : kRmChunks / 2},
             {"token_index_arg", idx_arg}});
        const auto k_x_reader =
            dm("x_injector_reader.cpp", p.x_feeder_cores, DataMovementProcessor::RISCV_0, NOC::NOC_1, x_options);
        cp("x_injector_tilize_compute.cpp", p.x_feeder_cores, x_options);
        std::vector<KernelHandle> k_x_writers;
        k_x_writers.reserve(num_feeders);
        for (uint32_t feeder_index = 0; feeder_index < num_feeders; ++feeder_index) {
            Options x_writer_options = with_added(
                options,
                {{"x_super_block_cb", X_SUPER_BLOCK_CB}, {"x_feeder_arr_sem", kFeederArrivalSem[feeder_index]}});
            if (feeder_index == 0) {
                x_writer_options["is_schedule_leader"] = 1;
            }
            k_x_writers.push_back(
                dm("x_injector_writer.cpp",
                   {p.x_feeder_cores[feeder_index]},
                   DataMovementProcessor::RISCV_1,
                   NOC::NOC_0,
                   x_writer_options));
        }
        // The leader signals its own BRISC locally. Notify every other worker with one unicast.
        auto& schedule_recipients = program.kernels[k_x_writers[0]].common_runtime_args;
        schedule_recipients.push_back(0);
        for (const auto& core : p.work_cores()) {
            if (core != p.x_feeder_cores[0]) {
                schedule_recipients.push_back(pk(core));
            }
        }
        schedule_recipients[0] = static_cast<uint32_t>(schedule_recipients.size() - 1);
        for (uint32_t feeder_index = 0; feeder_index < num_feeders; ++feeder_index) {
            const CoreCoord feeder_core = p.x_feeder_cores[feeder_index];
            Args x_reader_args;
            x_reader_args.a(FlatAddr::X).lit(num_feeders).lit(feeder_index).cat(dyn);
            if (indexed) {
                x_reader_args.a(FlatAddr::TokenIndex);
            }
            add_rt(k_x_reader, feeder_core, x_reader_args);
            Args x_writer_args;
            x_writer_args.a(FlatAddr::Arena, p.x_ring_offset)
                .lit(pk(p.gate_up_cores[x_head[0]]))
                .lit(pk(p.gate_up_cores[x_head[1]]))
                .lit(num_feeders)
                .lit(feeder_index);
            x_writer_args.cat(dyn);
            add_rt(k_x_writers[feeder_index], feeder_core, x_writer_args);
        }
    }

    // gate/up cores
    {
        // the receiver (BRISC) on NOC1: on NOC0 the gate/up cores' h writes, the DRAM weight reads and x deliveries
        // into these same cores wedged the NoC (a relay stuck in noc_cmd_buf_ready or in its write barrier; ~1 in
        // 1e4..2e5 launches, any chip), a hardware hang the NoC probe test reproduces from the traffic alone
        // (tests/ttnn/unit_tests/operations/noc_hang_probe, op_skeleton). The receivers count their grants
        // locally; the x forwarder (NCRISC) on NOC0 reads their consumed count / end marker (options x_consumed_sem /
        // x_end_sem), one successor, X_FWD_SHALLOW / X_FWD_DEPTH pieces in flight
        const Options gu_reader_options = with_added(options, {{"x_cb", 0}, {"weight_cb", 1}, {"h_local_cb", 3}});
        TT_FATAL(
            x_bytes % x_pieces == 0 && (x_bytes / x_pieces) % l1_align == 0,
            "flat_routed_expert: x pieces {} of a {} B x block must be {} B aligned",
            x_pieces,
            x_bytes,
            l1_align);
        const KernelHandle kr = dm(
            "gate_up_core_reader.cpp", p.gate_up_cores, DataMovementProcessor::RISCV_0, NOC::NOC_1, gu_reader_options);
        // (LAB: the cores a DRISC feeds and those that read for themselves run different builds of the forwarder)
        const auto fed = [&](uint32_t r, uint32_t j) {
            return svc_port && j < p.gate_up_seat_cores.at(r)[0] + p.gate_up_seat_cores.at(r)[1];
        };
        std::array<std::vector<CoreCoord>, 2> forwarder_cores;
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t j = 0; j < p.gate_up_cores_per_weight_slot; ++j) {
                forwarder_cores[fed(r, j)].push_back(p.gate_up_cores[p.gate_up_core_index(r, j)]);
            }
        }
        std::array<KernelHandle, 2> k_x_forwarder{};
        for (uint32_t f = 0; f < 2; ++f) {
            if (forwarder_cores[f].empty()) {
                continue;
            }
            k_x_forwarder[f] =
                dm("gate_up_x_forwarder.cpp",
                   forwarder_cores[f],
                   DataMovementProcessor::RISCV_1,
                   NOC::NOC_0,
                   with_added(
                       options,
                       {{"gate_up_svc", f ? 4u : 0u},
                        {"gate_up_svc_args_at", 10u},
                        {"x_forward_depth", X_FWD_DEPTH},
                        {"x_forward_depth_shallow", X_FWD_SHALLOW},
                        {"x_forward_deep_row_tiles", X_FWD_DEEP_ROW_TILES}}));
        }
        TT_FATAL(
            !p.half_width_gate_up || cfg.activation <= 3,
            "flat_routed_expert: half-width gate / up tiles take SiLU / SwiGLU-OAI / SiTU / clamped SiLU GLU only");
        // (column passes run in a half-sync DST)
        const auto kc =
            cp("gate_up_compute.cpp", p.gate_up_cores, options, true, p.gate_up_full_sync && !p.gate_up_col_pass_units);
        // (the activation: its kind and its constants - the defaults the code stands for, routed_activation_code - as
        // named compile-time args, common/kernels/expert_activation.hpp)
        auto& activation_args = program.kernels[kc].named_compile_time_args;
        activation_args.emplace_back(kExpertActivationArgName, cfg.activation);
        for (const auto& arg : expert_activation_constant_args(default_expert_activation(cfg.activation))) {
            activation_args.push_back(arg);
        }
        program.kernels[kr].common_runtime_args =
            head_xy;  // (the down chain heads' xy: the same on every gate/up core)
        std::vector<std::vector<uint32_t>> gu_svc_args;
        if (svc_port) {
            const uint32_t RG = p.gate_up_cores_per_weight_slot;
            TT_FATAL(p.gate_up_weight_ring_blocks <= 0xffffu, "CMD_STREAM ring too large");
            TT_FATAL(E <= 2u * ds::stream_max_loads, "cmd-stream port: {} local experts exceed load list capacity", E);
            std::vector<CoreCoord> lead_cores;
            std::vector<uint32_t> lead_bank, lead_ci;
            for (uint32_t r = 0; r < n_slots; ++r) {
                const auto [n0, n1] = p.gate_up_seat_cores.at(r);
                TT_FATAL(
                    n0 >= 1 && n1 >= 1 && n0 <= ds::stream_max_recv && n1 <= ds::stream_max_recv && n0 + n1 <= RG,
                    "cmd-stream port: bank {} feeds {} + {} receivers",
                    r,
                    n0,
                    n1);
                for (const uint32_t j : {0u, n0}) {
                    const uint32_t ci = p.gate_up_core_index(r, j);
                    lead_cores.push_back(p.gate_up_cores[ci]);
                    lead_bank.push_back(r);
                    lead_ci.push_back(ci);
                }
            }
            auto svc = svc_seats_for(
                mesh_device, p.gate_up_cores, lead_cores, lead_bank, n_slots, RG, cfg.y_row_major, cfg.y_l1);
            TT_FATAL(
                cfg.y_l1 || mesh_device.num_devices() == 1, "svc_gu on a mesh requires per-chip combine descriptors");
            const auto& seats = svc->seats.at(mesh_index);

            const uint32_t staging = svc_staging_for(mesh_device, cfg.y_l1);
            const uint32_t fan = bench_env_u32("FLAT_SVC_GU_FAN", 0u);
            const uint32_t dma_cap = bench_env_u32("FLAT_SVC_GU_DMA_CAP", 2u);
            const bool both_noc0 = bench_env_u32("FLAT_DG_NOC0", bench_env_u32("MOE_FLAT_DRISC_GU", 0u) == 2u ? 1u : 0u) != 0u;
            log_info(
                tt::LogOp,
                "cmd-stream port: svc_gu on, both on NoC 0 {}, RG {}, fan {}, dma_cap {}, ring {} / {} blocks",
                both_noc0,
                RG,
                fan,
                dma_cap,
                p.gate_up_weight_ring_blocks,
                p.gate_up_k_blocks);
            auto xy_of = [&](uint32_t ci) { return svc->worker_xy.at(mesh_index).at(ci); };
            std::map<uint32_t, uint32_t> client_of;
            for (uint32_t c = 0; c < lead_cores.size(); ++c) {
                client_of[lead_ci[c]] = c;
            }
            gu_svc_args.resize(p.gate_up_cores.size());
            for (uint32_t r = 0; r < n_slots; ++r) {
                const auto [n0, n1] = p.gate_up_seat_cores.at(r);
                for (uint32_t j = 0; j < n0 + n1; ++j) {
                    const uint32_t ci = p.gate_up_core_index(r, j);
                    const uint32_t lead_j = (j < n0) ? 0u : n0;
                    const uint32_t r_in_seat = j - lead_j;
                    const uint32_t c = client_of.at(p.gate_up_core_index(r, lead_j));
                    const auto& st = seats[c];
                    std::vector<uint32_t> sa = {
                        st.drisc_x,
                        st.drisc_y,
                        st.command_queue_addr,
                        st.doorbell_addr,
                        st.stream_desc_addr,
                        svc->page_addr[c],
                        st.bank_noc_xy_addr,
                        xy_of(ci),
                        staging};
                    std::vector<uint32_t> recv;
                    if (j == lead_j) {
                        for (uint32_t k = lead_j; k < (lead_j == 0u ? n0 : n0 + n1); ++k) {
                            recv.push_back(xy_of(p.gate_up_core_index(r, k)));
                        }
                    }
                    sa.push_back(static_cast<uint32_t>(recv.size()));
                    for (uint32_t k = 0; k < ds::stream_max_recv; ++k) {
                        sa.push_back(k < recv.size() ? recv[k] : 0u);
                    }
                    // (bit 8: this DRISC pushes on NOC0 although its seat is the NOC1 one, STREAM_OPT_NOC0)
                    sa.push_back(fan | (both_noc0 && lead_j != 0 ? 0x100u : 0u));
                    sa.push_back(st.stream_loads_addr);
                    sa.push_back(st.stream_ack_base + r_in_seat * 16u);
                    sa.push_back(svc->persist_addr);
                    sa.push_back(st.gen);
                    sa.push_back(dma_cap);
                    gu_svc_args[ci] = std::move(sa);
                }
            }
        }
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t j = 0; j < p.gate_up_cores_per_weight_slot; ++j) {
                const uint32_t ci = p.gate_up_core_index(r, j);
                const CoreCoord gc = p.gate_up_cores[ci];
                const uint32_t cg_ = r * p.column_groups_per_weight_slot + j;  // (the core's column group)
                Args a;
                // the grant counter's semaphore id, column group, chain heads, GATH, h_all, head xy
                const uint32_t cg_per_slice = p.column_groups / KS, slice = cg_ / cg_per_slice;
                const uint32_t nh_s = static_cast<uint32_t>(head_xy.size()) / KS;
                a.lit(GRANT)
                    .lit(cg_ % cg_per_slice)
                    .lit(nh_s | ((slice * nh_s) << 16))
                    .lit(GATH)
                    .a(FlatAddr::Arena, p.down_h_offset)
                    .cat(dyn);
                // the gate/up weight reads (gate_up_weight_read.hpp, on this core's NCRISC): weights, bank, this core's
                // first block (block j of its slot's region, which is the whole of bank r's), chunk bytes, landing ring
                // (the arena's start)
                Args gw;
                gw.a(FlatAddr::GateUp)
                    .lit(r)
                    .lit(j * p.weight_block_tiles * w_tile)
                    .lit(p.column_groups_per_weight_slot * p.weight_block_tiles * w_tile)
                    .a(FlatAddr::Arena, 0);
                add_rt(kr, gc, a);
                // x ring, predecessor (+ its free word's sem), successor, snake index (0 or 1)
                Args f;
                f.a(FlatAddr::Arena, p.x_ring_offset)
                    .lit(xlink[ci].pred)
                    .lit(SFREE)
                    .lit(xlink[ci].succ0)
                    .lit(xlink[ci].snake);
                f.cat(gw);
                if (fed(r, j)) {
                    TT_FATAL(f.v.size() == 10, "cmd-stream port: forwarder args end at {}", f.v.size());
                    for (const uint32_t v : gu_svc_args[ci]) {
                        f.lit(v);
                    }
                }
                add_rt(k_x_forwarder[fed(r, j)], gc, f);
                set_runtime_args(program.kernels[kc], gc, std::vector<uint32_t>{(cg_ * p.units_per_core) & 1u});
            }
        }
    }

    // Limit down reads alongside full-width gate/up on tiled output. Row-major writers
    // send Y between batches and need the original batch size to sustain throughput.
    const bool limit_down_reads = !yrm && !p.half_width_gate_up && p.gate_up_reads_in_flight == 1;
    const uint32_t down_reads_per_barrier = limit_down_reads ? 1u : DW_BATCH;

    // down cores, one kernel set per group (column width; LAB K-split: and the columns written)
    const auto dgroups = p.down_groups();
    for (const auto& group : dgroups) {
        const auto& ds = group.cores;
        const uint32_t pw = group.columns;
        const bool owner = group.owner;  // (LAB K-split: the cores that own columns and write y)
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(pw, Ks), nblk = Ks / kd, slot = kd * pw;
        const uint32_t ow = group.out_columns;  // (the columns this core writes)
        const uint32_t ring = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * nblk)), out = MT * ow;
        std::vector<CoreCoord> cores;
        for (uint32_t d : ds) {
            cores.push_back(p.down_cores[d]);
        }
        // row-major y written from the NCRISC on its NOC (down_weight_reader.cpp) instead of the BRISC, whose NOC
        // carries the h chain: bfp8 x + bf16 h at M 512 / 2048 / 5120 -9 / -9 / -11%, bfp8 / bfp8 -4 / -1 / -0%; +1%
        // (~0.4 us) at M <= 64. The h chain / y writes (BRISC) on NOC1, the down-weight reads (NCRISC) on NOC0.
        const bool y_nc = yrm && owner;
        TT_FATAL(
            !cfg.cmb_rt || y_nc || !owner, "flat_routed_expert: a combine overlap writes y from the down NCRISC (row-major)");
        // the y writer's (down_weight_reader) own args: down weights, bank, rotation, the schedule args, y, column 0;
        // then its writer index
        const uint32_t w_widx = 3 + static_cast<uint32_t>(dyn.v.size()) + 2;
        // (LAB K-split: the reduce-scatter args after everything else the reader takes)
        const uint32_t rs_base = 3 + static_cast<uint32_t>(dyn.v.size()) + (y_nc ? 2 : 0) +
                                 (cfg.cmb_rt && y_nc ? 1 + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0) : 0);
        // the column width's: the row-major out CB's row tiles, the down weight ring's blocks, the columns, the K tiles
        // and the tiles of a weight block
        const Options down_options = with(
            options,
            {{"y_row_major_rows", yrm ? yrm_rows(pw) : 0u},
             {"down_weight_ring_blocks", ring},
             {"down_read_window", bench_env_u32("FLAT_DN_WINDOW", 0u)},  // LAB: reads in flight, 0: batches
             {"down_columns", pw},
             {"down_k_block_tiles", kd},
             {"down_block_tiles", slot},
             {"stream_h_halves", short_h && nblk % 2 == 0},
             {"intermediate_tiles", Ks},
             {"down_out_columns", ow},
             {"down_team_columns", pw},
             {"down_out_offset", group.out_offset},
             {"down_rs_owner", owner ? 1u : 0u},
             {"down_rs_owners", KS > 1 ? p.down_owners : 1u}});
        const auto kr =
            dm("down_core_writer.cpp",
               cores,
               DataMovementProcessor::RISCV_0,
               NOC::NOC_1,
               with_added(
                   with(down_options, {{"down_columns", ow}}),
                   {{"h_all_cb", 2},
                    {"h_all_tiles", p.down_h_buffer_tiles},
                    {"h_pieces", H_PIECES},
                    {"out_cb", 16},
                    {"out_tiles", out}}));
        const auto kw =
            dm("down_weight_reader.cpp",
               cores,
               DataMovementProcessor::RISCV_1,
               NOC::NOC_0,
               with_added(
                   [&] {
                       const Options base = KS > 1 ? with(down_options,
                                                          {{"down_columns", ow},
                                                           {"y_row_major_rows", y_nc ? yrm_rows(ow) : 0u},
                                                           {"y_row_major", y_nc ? 1u : 0u},
                                                           {"rs_arg_base", rs_base}})
                                                   : down_options;
                       return owner ? writer_options(base, w_widx) : base;
                   }(),
                   {{"down_weight_cb", 1},
                    {"weight_tile_bytes", w_tile},
                    {"down_weight_reads_per_barrier", down_reads_per_barrier}}));
        program.kernels[kr].common_runtime_args = gu_xy;  // (the gate/up cores' xy: the same on every down core)
        const auto kc = cp("down_compute.cpp", cores, down_options, cfg.down_fp32, cfg.down_fp32);
        for (uint32_t d : ds) {
            const CoreCoord dc = p.down_cores[d];
            const uint32_t pred =
                p.down_chain_predecessor.contains(d) ? pk(p.down_cores[p.down_chain_predecessor.at(d)]) : 0;
            const uint32_t succ =
                p.down_chain_successor.contains(d) ? pk(p.down_cores[p.down_chain_successor.at(d)]) : 0;
            Args a;
            a.a(FlatAddr::Arena, p.down_h_offset)
                .lit(pred)
                .lit(succ)
                .lit(coord_xy)
                .lit(d == 0 ? 1 : 0)
                .lit(ngu)
                .a(FlatAddr::Y)
                .lit(KS > 1 ? p.down_out_first[d] : p.down_first_columns[d])
                .a(FlatAddr::Done)
                .lit(d)
                .cat(dyn);
            add_rt(kr, dc, a);
            Args w;
            w.a(FlatAddr::Down)
                .lit(p.down_bank_pattern[d])
                .lit(p.down_weight_region_base[d] * p.down_weight_region_bytes)
                .cat(dyn);
            if (y_nc) {
                w.a(FlatAddr::Y).lit(KS > 1 ? p.down_out_first[d] : p.down_first_columns[d]);
            }
            Args wr = y_nc ? add_writer_rt(kw, dc, w, w_widx) : w;
            if (KS > 1) {  // (LAB K-split: the reduce-scatter runs on the NCRISC: member, team xy, landing)
                TT_FATAL(wr.v.size() == rs_base, "flat_routed_expert LAB K-split: reader args {} != {}", wr.v.size(), rs_base);
                wr.lit(p.down_member[d]);
                for (uint32_t m : p.down_teams[p.down_team[d]]) {
                    wr.lit(pk(p.down_cores[m]));
                }
                wr.a(FlatAddr::Arena, p.down_reduce_offset);
            }
            add_rt(kw, dc, wr);
            set_runtime_args(program.kernels[kc], dc, std::vector<uint32_t>{0});
        }
    }

    // ---- semaphores, CBs ----
    const auto arena_cores = p.arena_cores();
    const auto all_crs = rect_ranges(arena_cores);
    // semaphore ids 0..15 on every arena core, initial value 0 (the ids the kernels take above: GRANT, DATA, GO, ...):
    // the flat expert is the first fragment of its program, no worker semaphore on these cores precedes them
    TT_FATAL(
        std::none_of(
            program.semaphores.begin(),
            program.semaphores.end(),
            [&](const SemaphoreDescriptor& semaphore) {
                return semaphore.core_type == tt::CoreType::WORKER && semaphore.core_ranges.intersects(all_crs);
            }),
        "flat_routed_expert: a semaphore already on the flat expert's cores (its ids 0..15 are fixed)");
    for (uint32_t semaphore_id = 0; semaphore_id < kFlatSemaphoreCount; ++semaphore_id) {
        program.semaphores.push_back(
            SemaphoreDescriptor{.id = semaphore_id, .core_ranges = all_crs, .initial_value = 0});
    }
    const Buffer& arena = *t.arena.buffer();
    auto arena_cb = [&](uint8_t idx,
                        uint32_t off,
                        uint32_t size,
                        const std::vector<CoreCoord>& cores,
                        tt::DataFormat fmt,
                        uint32_t page) {
        // (every arena-backed CB must lie inside the arena: one past its end overlaps whatever L1 sits above it)
        TT_FATAL(
            off + size <= arena.aligned_size_per_bank(),
            "flat_routed_expert: CB {} at {} + {} B runs past the {} B arena",
            idx,
            off,
            size,
            arena.aligned_size_per_bank());
        CBDescriptor circular_buffer{.total_size = size, .core_ranges = rect_ranges(cores)};
        circular_buffer.format_descriptors.push_back(
            CBFormatDescriptor{.buffer_index = idx, .data_format = fmt, .page_size = page});
        circular_buffer.buffer = const_cast<Buffer*>(&arena);
        circular_buffer.address_offset = off;
        program.cbs.push_back(std::move(circular_buffer));
    };
    const auto wf = w_format(cfg.weights_bf8);
    const auto bfp8 = tt::DataFormat::Bfp8_b;
    const auto xf = cfg.layout.x_bf16 ? tt::DataFormat::Float16_b : bfp8;  // (x after the tilize)
    const auto hf = cfg.layout.h_bf16 ? tt::DataFormat::Float16_b : bfp8;  // (h after gate/up)
    // the down output CB in the arena's out region (bytes = the bfp8 double block): bfp8 tiles, or with row-major y
    // bf16 row tiles of PCD pages each (as many whole row tiles as the region holds: MT for MT <= 16)
    auto out_cb = [&](const std::vector<CoreCoord>& cores, uint32_t pw, uint32_t bytes) {
        if (!yrm) {
            arena_cb(16, p.down_output_offset, bytes, cores, bfp8, kBfp8TileBytes);
            return;
        }
        TT_FATAL(yrm_rows(pw) >= 1, "flat_routed_expert: row-major y: no room for one row tile");
        arena_cb(
            16,
            p.down_output_offset,
            yrm_rows(pw) * pw * kBf16TileBytes,
            cores,
            tt::DataFormat::Float16_b,
            kBf16TileBytes);
    };
    arena_cb(
        X_ROW_MAJOR_CB,
        0,
        p.feeder_input_bytes(cfg.x_packed),
        p.x_feeder_cores,
        cfg.x_packed ? xf : tt::DataFormat::Float16_b,
        cfg.x_packed ? x_tile : p.row_segment_bytes);
    arena_cb(
        X_SUPER_BLOCK_CB,
        p.super_block_offset,
        kSbSlots * MT * p.super_block_tiles * x_tile,
        p.x_feeder_cores,
        xf,
        x_tile);
    arena_cb(1, 0, p.gate_up_weight_ring_blocks * p.weight_block_tiles * w_tile, p.gate_up_cores, wf, w_tile);
    arena_cb(0, p.x_ring_offset, x_ring_bytes, p.gate_up_cores, xf, x_tile);
    arena_cb(3, p.h_local_offset, p.down_h_buffers * MT * p.h_tiles_per_core * h_tile, p.gate_up_cores, hf, h_tile);
    arena_cb(16, p.pack_cb_offset, kBf16TileBytes, p.gate_up_cores, tt::DataFormat::Float16_b, kBf16TileBytes);
    arena_cb(2, p.down_h_offset, p.down_h_buffers * p.down_h_buffer_tiles * h_tile, p.down_cores, hf, h_tile);
    for (const auto& group : dgroups) {
        const auto& ds = group.cores;
        const uint32_t pw = group.columns;
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(pw, Ks);
        const uint32_t k_blocks = Ks / kd;  // (kd divides Ks)
        const uint32_t ring = static_cast<uint32_t>(std::nearbyint(p.down_weight_ring_experts * k_blocks));
        std::vector<CoreCoord> cores;
        for (uint32_t d : ds) {
            cores.push_back(p.down_cores[d]);
        }
        arena_cb(1, 0, ring * kd * pw * w_tile, cores, wf, w_tile);
        const uint32_t ow = group.out_columns;
        out_cb(cores, ow, 2 * MT * ow * kBfp8TileBytes);
        if (KS > 1) {  // (LAB K-split: partials of the team's columns, the reduce landing of k - 1 slots)
            const auto bf16 = p.down_part_tile_bytes == kBfp8TileBytes ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
            const uint32_t pt = p.down_part_tile_bytes;
            const uint32_t rsd = p.down_rs_depth;
            arena_cb(17, p.down_partial_offset, rsd * MT * pw * pt, cores, bf16, pt);
            arena_cb(18, p.down_reduce_offset, rsd * (KS - 1) * MT * ow * pt, cores, bf16, pt);
        }
    }
    // (meta and the dynamic counts: one offset on every arena core, past every role's own bytes - the plan's sizes)
    TT_FATAL(
        meta_bytes == p.schedule_page_bytes && 4 * dyn_half == p.dynamic_counts_bytes,
        "flat_routed_expert: CB 6 / 7 sizes {} / {} B differ from the plan's {} / {} B",
        meta_bytes,
        4 * dyn_half,
        p.schedule_page_bytes,
        p.dynamic_counts_bytes);
    // (on the cores that run kernels: the idle / spare cores' arena is free - FlatRoutedExpertPlan::free_l1)
    const auto work_cores = p.work_cores();
    arena_cb(META_CB, p.schedule_page_offset, meta_bytes, work_cores, tt::DataFormat::UInt32, meta_bytes);
    arena_cb(7, p.dynamic_counts_offset, 4 * dyn_half, work_cores, tt::DataFormat::UInt32, 4 * dyn_half);
    return sv;
}

std::array<uint32_t, static_cast<size_t>(FlatAddr::Count)> flat_source_addresses(const FlatRoutedExpertInputs& t) {
    std::array<uint32_t, static_cast<size_t>(FlatAddr::Count)> addr{};
    addr[size_t(FlatAddr::X)] = t.x.buffer()->address();
    addr[size_t(FlatAddr::Y)] = t.output.buffer()->address();
    addr[size_t(FlatAddr::Counts)] = t.counts.buffer()->address();
    addr[size_t(FlatAddr::Regions)] = t.regions.buffer()->address();
    addr[size_t(FlatAddr::Ids)] = t.global_expert_ids.buffer()->address();
    addr[size_t(FlatAddr::GateUp)] = t.gate_up_weights.buffer()->address();
    addr[size_t(FlatAddr::Down)] = t.down_weights.buffer()->address();
    addr[size_t(FlatAddr::Done)] = t.done_words.buffer()->address();
    addr[size_t(FlatAddr::Arena)] = t.arena.buffer()->address();
    addr[size_t(FlatAddr::TokenIndex)] = t.token_index ? t.token_index->buffer()->address() : 0;
    return addr;
}

FlatRoutedExpertConfig with_combine_overlap(FlatRoutedExpertConfig cfg, const FlatRoutedExpertPlan& plan) {
    cfg.y_row_major = true;
    // (the writers report local experts in slot order, with cumulative counts: combine_done.hpp)
    cfg.cmb_rt = 48 + static_cast<uint32_t>(plan.gate_up_cores.size()) + 2 * cfg.experts_per_chip;
    return cfg;
}

void set_flat_combine_report(
    tt::tt_metal::ProgramDescriptor& program,
    const FlatProgramHandles& handles,
    const FlatRoutedExpertConfig& cfg,
    const FlatCombineReport& report) {
    TT_FATAL(cfg.cmb_rt > 0, "flat_routed_expert: set_flat_combine_report on a program built without cmb_rt");
    TT_FATAL(
        report.l1_args.size() <= kFlatYL1Args,
        "flat_routed_expert: {} L1 hand-off args > {}",
        report.l1_args.size(),
        kFlatYL1Args);
    TT_FATAL(cfg.y_l1 || report.l1_args.empty(), "flat_routed_expert: L1 hand-off args without y_l1");
    // (L1 hand-off arg 4: the writers taking turns on the row trailers - every y writer; y_row_major.hpp
    // kArgTrailerWriters)
    constexpr uint32_t kTrailerWritersArg = 4;
    TT_FATAL(
        report.l1_args.empty() || report.l1_args.size() > kTrailerWritersArg,
        "flat_routed_expert: {} L1 hand-off args, no trailer writer count",
        report.l1_args.size());
    auto args_of = [&](tt::tt_metal::KernelHandle k, const CoreCoord& c) -> std::vector<uint32_t>& {
        for (auto& [core, a] : program.kernels[k].runtime_args) {
            if (core == c) {
                return a;
            }
        }
        TT_THROW("flat_routed_expert: writer core {} has no args", c.str());
    };
    // the report + L1 hand-off and the writer index: each writer's own args (y_report_arg on, y_widx_arg)
    uint32_t widx = 0;
    for (const auto& [k, core] : handles.y_writers) {
        auto& a = args_of(k, core);
        TT_FATAL(
            a.size() >= handles.y_report_arg + kFlatReportArgs + (cfg.y_l1 ? kFlatYL1Args : 0),  // (LAB K-split: RS args after)
            "flat_routed_expert: writer core {} has {} args, its report block planned at {}",
            core.str(),
            a.size(),
            handles.y_report_arg);
        const uint32_t r = handles.y_report_arg;
        a[r + 0] = static_cast<uint32_t>(report.collector.x);
        a[r + 1] = static_cast<uint32_t>(report.collector.y);
        a[r + 2] = report.counts_addr;
        a[r + 3] = 0;  // (unused)
        for (uint32_t j = 0; j < report.l1_args.size(); ++j) {
            a[r + kFlatReportArgs + j] = report.l1_args[j];
        }
        if (cfg.y_l1 && !report.l1_args.empty()) {
            a[r + kFlatReportArgs + kTrailerWritersArg] = static_cast<uint32_t>(handles.y_writers.size());
            a[handles.y_widx_arg] = widx++;
        }
    }
}

std::vector<tt::tt_metal::CoreCoord> flat_y_writers(const FlatRoutedExpertPlan& plan) {
    std::vector<tt::tt_metal::CoreCoord> out;
    for (const auto& group : plan.down_groups()) {
        if (!group.owner) {
            continue;
        }
        for (const uint32_t d : group.cores) {
            out.push_back(plan.down_cores[d]);
        }
    }
    return out;
}

FlatRoutedExpertProgramFactory::cached_mesh_workload_t FlatRoutedExpertProgramFactory::create_mesh_workload(
    const FlatRoutedExpertParams& cfg,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const FlatRoutedExpertInputs& t,
    Tensor& /*output*/) {
    auto& mesh_device = *t.x.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& range : tensor_coords.ranges()) {
        // (every chip's program is the same: one program for the range)
        tt::tt_metal::ProgramDescriptor desc;
        const auto& plan = *flat_routed_expert_plan(mesh_device, cfg);
        auto handles = add_flat_routed_expert_program(desc, mesh_device, cfg, plan, t, std::nullopt);
        // (the args stay runtime args: every address arg is rewritten on a hit, the descriptor holds offsets only)
        ProgramAddresses addresses;
        for (const auto& patch : handles.patches) {
            addresses.args.push_back(ProgramAddresses::AddressArg{
                .kernel = patch.kernel,
                .common = false,
                .core = patch.core,
                .index = patch.index,
                .source = static_cast<uint32_t>(patch.src),
                .offset = patch.offset});
        }
        tt::tt_metal::Program program(mesh_device, desc);
        addresses.arena_cbs = arena_backed_cbs(program, desc, t.arena.buffer());
        write_program_addresses(program, addresses, flat_source_addresses(t), t.arena.buffer());
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(addresses));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void FlatRoutedExpertProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached, const FlatRoutedExpertParams&, const FlatRoutedExpertInputs& t, Tensor&) {
    const auto sources = flat_source_addresses(t);
    for (auto& [range, sv] : cached.shared_variables) {
        write_program_addresses(cached.workload.get_programs().at(range), sv, sources, t.arena.buffer());
    }
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
