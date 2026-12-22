// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "ttnn/kernel_lib/ccl/ccl_helpers_dataflow_host.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::prim {

namespace {

constexpr uint32_t kTile = 32;
constexpr uint32_t kTileBf16 = 2 * kTile * kTile;
constexpr uint32_t kTileFp32 = 4 * kTile * kTile;

constexpr uint32_t kHeadsPerCore = 4;
constexpr uint32_t kHeadsBlock = 4;
constexpr uint32_t kQDepth = 1;
constexpr uint32_t kMaskDepth = 2;
constexpr uint32_t kOutDepth = 1;
constexpr uint32_t kHaloRows = 4;
constexpr uint32_t kWinTiles = kHaloRows + 1;
constexpr uint32_t kNSlots = 17;
constexpr uint32_t kNumMaskTbl = 3;
constexpr uint32_t kNumCol0 = 4;

// Worker CBs
constexpr uint32_t kCbQ = 0, kCbK = 1, kCbV = 2, kCbMask = 3, kCbCol0 = 4, kCbSinkIn = 5, kCbScaler = 6, kCbMeta = 7;
constexpr uint32_t kCbSinkT = 8, kCbS = 9, kCbSm = 10, kCbMax = 11, kCbP = 12, kCbRsum = 13, kCbO = 14, kCbOut = 15;
constexpr uint32_t kCbScalarRd = 16, kCbMaskTbl = 17, kCbPsink = 18;
// Ring core CBs
constexpr uint32_t kCbRin = 0, kCbRout = 1, kCbNin = 2, kCbNout = 3, kCbRmw = 4, kCbRscalar = 5;
constexpr uint32_t kRingDepthRows = 2;
// Fabric core CBs
constexpr uint32_t kCbStage = 0, kCbFscalar = 1;

// Program semaphores
constexpr uint32_t kSemHalo = 0, kSemRingOld = 1, kSemArrived = 2, kSemRows = 3, kSemDefer = 4, kSemQw = 5;
constexpr uint32_t kNumProgramSems = 6;
constexpr uint32_t kScalarSlotBytes = 64;

constexpr const char* kKernelBase = "ttnn/cpp/ttnn/operations/experimental/swa_halo_attention/device/kernels/";

uint32_t pack_xy(const CoreCoord& c) { return (static_cast<uint32_t>(c.y) << 16) | static_cast<uint32_t>(c.x); }

CoreRangeSet make_crs(const std::vector<CoreCoord>& cores) {
    std::map<uint32_t, std::vector<uint32_t>> by_row;
    for (const auto& c : cores) {
        by_row[c.y].push_back(c.x);
    }
    std::set<CoreRange> ranges;
    for (auto& [y, xs] : by_row) {
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        uint32_t start = xs[0], prev = xs[0];
        for (size_t i = 1; i <= xs.size(); ++i) {
            if (i < xs.size() && xs[i] == prev + 1) {
                prev = xs[i];
                continue;
            }
            ranges.emplace(CoreCoord{start, y}, CoreCoord{prev, y});
            if (i < xs.size()) {
                start = prev = xs[i];
            }
        }
    }
    return CoreRangeSet(ranges).merge_ranges();
}

ttnn::MeshCoordinate coord_with(const ttnn::MeshCoordinate& c, uint32_t axis, uint32_t pos) {
    ttsl::SmallVector<uint32_t> vals(c.coords().begin(), c.coords().end());
    vals[axis] = pos;
    return ttnn::MeshCoordinate(vals);
}

std::vector<std::pair<uint32_t, uint32_t>> split_bands(uint32_t num_tiles, uint32_t num_cores) {
    const uint32_t base = num_tiles / num_cores;
    const uint32_t extra = num_tiles % num_cores;
    std::vector<std::pair<uint32_t, uint32_t>> out;
    out.reserve(num_cores);
    uint32_t t = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const uint32_t n = base + (i >= num_cores - extra ? 1u : 0u);
        out.emplace_back(t, n);
        t += n;
    }
    return out;
}

tt::tt_metal::CBDescriptor make_cb(
    uint32_t index, tt::DataFormat fmt, uint32_t page_bytes, uint32_t pages, const CoreRangeSet& crs) {
    tt::tt_metal::CBDescriptor cb;
    cb.total_size = page_bytes * pages;
    cb.core_ranges = crs;
    cb.format_descriptors.push_back(
        tt::tt_metal::CBFormatDescriptor{.buffer_index = static_cast<uint8_t>(index), .data_format = fmt, .page_size = page_bytes});
    return cb;
}

std::vector<std::pair<std::string, std::string>> ablation_defines() {
    std::vector<std::pair<std::string, std::string>> defs;
    const char* env = std::getenv("SWA_ABLATE");
    if (env == nullptr || env[0] == '\0') {
        return defs;
    }
    std::stringstream ss(env);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok.erase(0, tok.find_first_not_of(" \t"));
        tok.erase(tok.find_last_not_of(" \t") + 1);
        if (!tok.empty()) {
            std::transform(tok.begin(), tok.end(), tok.begin(), [](unsigned char c) { return std::toupper(c); });
            defs.emplace_back("SWA_ABL_" + tok, "1");
        }
    }
    return defs;
}

void set_common_buf(tt::tt_metal::KernelDescriptor& kd, uint32_t arg_idx, const tt::tt_metal::Buffer* buf) {
    // Initial address written on cache miss; cache hits patch only changed slots in override_runtime_arguments
    // (skip_unchanged_writes) without running collect_tensor_buffers per program.
    kd.common_runtime_args[arg_idx] = static_cast<uint32_t>(buf->address());
}

struct WorkerSpec {
    CoreCoord core;
    uint32_t stream;
    uint32_t qt0;
    uint32_t band;
    CoreCoord partner_noc;
};

}  // namespace

tt::tt_metal::WorkloadDescriptor SwaHaloAttentionProgramFactory::create_workload_descriptor(
    const SwaHaloAttentionParams& a,
    const SwaHaloAttentionInputs& t,
    Tensor& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    auto* mesh_device = t.q.device();
    const uint32_t num_q_heads = a.num_q_heads;
    const uint32_t num_kv_heads = a.num_kv_heads;
    const uint32_t rows = t.q.logical_shape()[2];
    const uint32_t head_dim = a.head_dim;
    const uint32_t v_head_dim = a.v_head_dim;
    const uint32_t kv_width = head_dim + v_head_dim;
    const uint32_t slots = t.key_ring.logical_shape()[0];
    const uint32_t window = a.window;

    const uint32_t q_rows_t = rows / kTile;
    const uint32_t d_t = head_dim / kTile;
    const uint32_t v_t = v_head_dim / kTile;
    const uint32_t kv_t = d_t + v_t;
    const uint32_t ring_t = window / kTile;
    const uint32_t heads_per_group = num_q_heads / num_kv_heads;
    const uint32_t halves = heads_per_group / kHeadsPerCore;
    const uint32_t num_streams = num_kv_heads * halves;
    const uint32_t out_row_tiles = num_q_heads * v_t;

    // 1. Workload-scoped persistent resources (allocated once on cache miss, owned by WorkloadDescriptor).
    tt::tt_metal::WorkloadDescriptor wd;
    const tt::tt_metal::TensorSpec scratch_spec(
        tt::tt_metal::Shape({1, num_kv_heads, kNSlots * kTile, kv_width}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            tt::tt_metal::MemoryConfig(
                tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM)));
    auto scratch_owner = std::make_shared<Tensor>(ttnn::create_device_tensor(scratch_spec, mesh_device));
    auto* scratch_buf = scratch_owner->buffer();
    wd.buffers.push_back(tt::tt_metal::WorkloadBuffer{.owner = scratch_owner, .buffer = scratch_buf});

    auto ready_sem = ttnn::ccl::dataflow::make_ccl_semaphore(mesh_device, /*initial_value=*/0);
    const uint32_t ready_sem_addr = ready_sem.address();
    wd.semaphores.push_back(std::move(ready_sem));

    // 2. Core layout from device grid (identical to Python program descriptor).
    const auto grid = mesh_device->compute_with_storage_grid_size();
    std::vector<CoreCoord> all_cores;
    all_cores.reserve(grid.x * grid.y);
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            all_cores.emplace_back(x, y);
        }
    }
    const uint32_t n_special = a.num_links + 1;
    uint32_t cps = (static_cast<uint32_t>(all_cores.size()) - n_special) / num_streams;
    TT_FATAL(cps >= 1, "swa_halo_attention: grid {}x{} too small", grid.x, grid.y);
    cps = std::min(cps, q_rows_t);

    std::vector<CoreCoord> fabric_cores(all_cores.end() - a.num_links, all_cores.end());
    const CoreCoord ring_core = *(all_cores.end() - a.num_links - 1);
    const auto bands = split_bands(q_rows_t, cps);
    uint32_t band_max = 0;
    for (const auto& [_, n] : bands) {
        band_max = std::max(band_max, n);
    }
    const uint32_t r_max = band_max + 2 * kHaloRows;

    TT_FATAL(halves == 2, "swa_halo_attention: band sharing pairs exactly two head halves per kv group");
    std::vector<WorkerSpec> workers;
    std::vector<CoreCoord> worker_cores;
    for (uint32_t s = 0; s < num_streams; ++s) {
        for (uint32_t i = 0; i < bands.size(); ++i) {
            const auto [qt0, n] = bands[i];
            if (n == 0) {
                continue;
            }
            const CoreCoord core = all_cores[s * cps + i];
            const CoreCoord partner = all_cores[(s ^ 1u) * cps + i];
            workers.push_back(WorkerSpec{
                .core = core,
                .stream = s,
                .qt0 = qt0,
                .band = n,
                .partner_noc = mesh_device->worker_core_from_logical_core(partner),
            });
            worker_cores.push_back(core);
        }
    }

    // First-window deferral: shared short-band target lists per kv group (in reader common args) + per-core wait/role.
    std::vector<std::vector<uint32_t>> short_xy_by_group(num_kv_heads);
    std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, bool>> defer_role;  // (defer_wait, is_long_leader)
    for (uint32_t gi = 0; gi < num_kv_heads; ++gi) {
        std::vector<const WorkerSpec*> grp;
        uint32_t nmax = 0;
        for (const auto& w : workers) {
            if (w.stream / halves == gi) {
                grp.push_back(&w);
                nmax = std::max(nmax, w.band);
            }
        }
        uint32_t n_long_leaders = 0;
        for (const auto* w : grp) {
            if (w->band < nmax) {
                short_xy_by_group[gi].push_back(pack_xy(mesh_device->worker_core_from_logical_core(w->core)));
            } else if (w->stream % halves == 0) {
                ++n_long_leaders;
            }
        }
        for (const auto* w : grp) {
            if (w->band < nmax) {
                defer_role[{w->core.x, w->core.y}] = {n_long_leaders, false};
            } else if (w->stream % halves == 0) {
                defer_role[{w->core.x, w->core.y}] = {0u, true};
            } else {
                defer_role[{w->core.x, w->core.y}] = {0u, false};
            }
        }
    }

    const CoreRangeSet worker_crs = make_crs(worker_cores);
    const CoreRangeSet ring_crs = make_crs({ring_core});
    const CoreRangeSet fabric_crs = make_crs(fabric_cores);
    std::vector<CoreCoord> union_cores = worker_cores;
    union_cores.push_back(ring_core);
    union_cores.insert(union_cores.end(), fabric_cores.begin(), fabric_cores.end());
    const CoreRangeSet union_crs = make_crs(union_cores);

    std::vector<uint32_t> worker_notify;
    worker_notify.reserve(worker_cores.size());
    for (const auto& c : worker_cores) {
        worker_notify.push_back(pack_xy(mesh_device->worker_core_from_logical_core(c)));
    }
    const CoreCoord ring_noc = mesh_device->worker_core_from_logical_core(ring_core);
    std::vector<uint32_t> fabric_notify = worker_notify;
    fabric_notify.push_back(pack_xy(ring_noc));

    std::vector<CoreCoord> fabric_noc;
    fabric_noc.reserve(fabric_cores.size());
    for (const auto& c : fabric_cores) {
        fabric_noc.push_back(mesh_device->worker_core_from_logical_core(c));
    }

    const uint32_t l1_alignment = tt::tt_metal::hal::get_l1_alignment();
    const uint32_t meta_page = std::max<uint32_t>(64, ((4 * band_max + 63) / 64) * 64);
    const uint32_t bf8_tile = tt::tile_size(tt::DataFormat::Bfp8_b);

    // 3. CB descriptors (shared template across every coord).
    const tt::tt_metal::ProgramDescriptor::CBDescriptors cbs = {
        make_cb(kCbQ, tt::DataFormat::Float16_b, kTileBf16, kHeadsBlock * d_t * kQDepth, worker_crs),
        make_cb(kCbK, tt::DataFormat::Float16_b, kTileBf16, d_t * r_max, worker_crs),
        make_cb(kCbV, tt::DataFormat::Float16_b, kTileBf16, v_t * r_max, worker_crs),
        make_cb(kCbMask, tt::DataFormat::Float16_b, kTileBf16, kWinTiles * kMaskDepth, worker_crs),
        make_cb(kCbCol0, tt::DataFormat::Float16_b, kTileBf16, kNumCol0, worker_crs),
        make_cb(kCbSinkIn, tt::DataFormat::Float32, kTileFp32, kHeadsPerCore, worker_crs),
        make_cb(kCbScaler, tt::DataFormat::Float16_b, kTileBf16, 1, worker_crs),
        make_cb(kCbMeta, tt::DataFormat::UInt32, meta_page, 1, worker_crs),
        make_cb(kCbSinkT, tt::DataFormat::Float32, kTileFp32, kHeadsPerCore, worker_crs),
        make_cb(kCbS, tt::DataFormat::Float32, kTileFp32, kHeadsBlock * kWinTiles, worker_crs),
        make_cb(kCbSm, tt::DataFormat::Float32, kTileFp32, kHeadsBlock * kWinTiles, worker_crs),
        make_cb(kCbMax, tt::DataFormat::Float32, kTileFp32, kHeadsBlock, worker_crs),
        make_cb(kCbP, tt::DataFormat::Float32, kTileFp32, kHeadsBlock * kWinTiles, worker_crs),
        make_cb(kCbPsink, tt::DataFormat::Float32, kTileFp32, 2 * kHeadsPerCore, worker_crs),
        make_cb(kCbRsum, tt::DataFormat::Float32, kTileFp32, kHeadsBlock, worker_crs),
        make_cb(kCbO, tt::DataFormat::Float32, kTileFp32, kHeadsBlock * v_t, worker_crs),
        make_cb(kCbOut, tt::DataFormat::Float16_b, kTileBf16, kHeadsBlock * v_t * kOutDepth, worker_crs),
        make_cb(kCbScalarRd, tt::DataFormat::UInt32, kScalarSlotBytes, 3, worker_crs),
        make_cb(kCbMaskTbl, tt::DataFormat::Float16_b, kTileBf16, kNumMaskTbl, worker_crs),
        // Ring core
        make_cb(kCbRin, tt::DataFormat::Bfp8_b, bf8_tile, kv_t * kRingDepthRows, ring_crs),
        make_cb(kCbRout, tt::DataFormat::Float16_b, kTileBf16, kv_t * kRingDepthRows, ring_crs),
        make_cb(kCbNin, tt::DataFormat::Float16_b, kTileBf16, kv_t * kRingDepthRows, ring_crs),
        make_cb(kCbNout, tt::DataFormat::Bfp8_b, bf8_tile, kv_t * kRingDepthRows, ring_crs),
        make_cb(kCbRmw, tt::DataFormat::Bfp8_b, bf8_tile, kv_t, ring_crs),
        make_cb(kCbRscalar, tt::DataFormat::UInt32, kScalarSlotBytes, 3, ring_crs),
        // Fabric cores
        make_cb(kCbStage, tt::DataFormat::Float16_b, kTileBf16, num_kv_heads * kv_t, fabric_crs),
        make_cb(kCbFscalar, tt::DataFormat::UInt32, kScalarSlotBytes, 3, fabric_crs),
    };

    // 4. Compile-time args.
    const std::vector<uint32_t> geom_ct = {rows, q_rows_t, d_t, v_t, kv_t, ring_t, num_kv_heads, kNSlots, a.num_links};

    std::vector<uint32_t> reader_ct = {
        kCbQ, kCbK, kCbV, kCbMask, kCbCol0, kCbSinkIn, kCbScaler, kCbMeta, kCbScalarRd, kCbMaskTbl,
        kSemHalo, kSemRingOld, kHeadsPerCore};
    reader_ct.insert(reader_ct.end(), geom_ct.begin(), geom_ct.end());
    reader_ct.insert(reader_ct.end(), {r_max, kHeadsBlock, kSemRows, kSemDefer, kSemQw});
    for (const auto* buf : {t.q.buffer(), t.kv.buffer(), scratch_buf, t.sink.buffer(), t.start.buffer(), t.end.buffer()}) {
        tt::tt_metal::TensorAccessorArgs(*buf).append_to(reader_ct);
    }

    const std::vector<uint32_t> compute_ct = {
        kCbQ, kCbK, kCbV, kCbMask, kCbCol0, kCbSinkIn, kCbScaler, kCbMeta, kCbSinkT, kCbS, kCbSm, kCbMax, kCbP,
        kCbRsum, kCbO, kCbOut, kHeadsPerCore, d_t, v_t, std::bit_cast<uint32_t>(a.scale),
        std::bit_cast<uint32_t>(1.0f / a.scale), r_max, kHeadsBlock, kCbPsink};

    std::vector<uint32_t> writer_ct = {
        kCbOut, kHeadsPerCore, v_t, out_row_tiles, kHeadsBlock, kCbQ, d_t, q_rows_t, kSemDefer, kSemQw};
    tt::tt_metal::TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    tt::tt_metal::TensorAccessorArgs(*t.q.buffer()).append_to(writer_ct);

    std::vector<uint32_t> ring_reader_ct = {kCbRin, kCbNin, kCbRscalar, kSemHalo, slots};
    ring_reader_ct.insert(ring_reader_ct.end(), geom_ct.begin(), geom_ct.end());
    for (const auto* buf : {t.key_ring.buffer(), t.value_ring.buffer(), t.kv.buffer(), scratch_buf,
                            t.slot.buffer(), t.start.buffer(), t.end.buffer()}) {
        tt::tt_metal::TensorAccessorArgs(*buf).append_to(ring_reader_ct);
    }

    const std::vector<uint32_t> ring_compute_ct = {
        kCbRin, kCbRout, kCbNin, kCbNout, kv_t, ring_t * num_kv_heads, (kHaloRows + 1) * num_kv_heads};

    std::vector<uint32_t> ring_writer_ct = {kCbRout, kCbNout, kCbRmw, kCbRscalar, kSemRingOld, slots, bf8_tile};
    ring_writer_ct.insert(ring_writer_ct.end(), geom_ct.begin(), geom_ct.end());
    for (const auto* buf : {t.key_ring.buffer(), t.value_ring.buffer(), scratch_buf,
                            t.slot.buffer(), t.start.buffer(), t.end.buffer()}) {
        tt::tt_metal::TensorAccessorArgs(*buf).append_to(ring_writer_ct);
    }

    std::vector<uint32_t> fabric_ct = {kCbStage, kCbFscalar, kSemArrived, kSemHalo, l1_alignment};
    fabric_ct.insert(fabric_ct.end(), geom_ct.begin(), geom_ct.end());
    for (const auto* buf : {t.kv.buffer(), scratch_buf, t.start.buffer(), t.end.buffer()}) {
        tt::tt_metal::TensorAccessorArgs(*buf).append_to(fabric_ct);
    }

    const auto defs = ablation_defines();
    const bool fabric_2d = tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig());

    // Pre-build compact static per-core runtime args for workers (2 words for reader -> 16 B aligned instead of 48-240 B).
    tt::tt_metal::KernelDescriptor::RuntimeArgs reader_pc_rt;
    tt::tt_metal::KernelDescriptor::RuntimeArgs compute_pc_rt;
    tt::tt_metal::KernelDescriptor::RuntimeArgs writer_pc_rt;
    reader_pc_rt.reserve(workers.size());
    compute_pc_rt.reserve(workers.size());
    writer_pc_rt.reserve(workers.size());
    for (const auto& w : workers) {
        const uint32_t g = w.stream / halves;
        const uint32_t head0 = g * heads_per_group + (w.stream % halves) * kHeadsPerCore;
        const auto [defer_wait, is_long_leader] = defer_role.at({w.core.x, w.core.y});
        const uint32_t is_leader = static_cast<uint32_t>(w.stream % halves == 0);
        const uint32_t w0 = (g & 0xFu) | ((head0 & 0xFFu) << 4) | ((w.qt0 & 0x3FFu) << 12) |
                            ((w.band & 0xFFu) << 22) | (is_leader << 30);
        const uint32_t w1 = (static_cast<uint32_t>(w.partner_noc.x) & 0xFFu) |
                            ((static_cast<uint32_t>(w.partner_noc.y) & 0xFFu) << 8) |
                            ((defer_wait & 0xFFu) << 16) | (static_cast<uint32_t>(is_long_leader) << 24);
        reader_pc_rt.emplace_back(w.core, std::vector<uint32_t>{w0, w1});
        compute_pc_rt.emplace_back(w.core, std::vector<uint32_t>{w.band});
        writer_pc_rt.emplace_back(w.core, std::vector<uint32_t>{w.qt0, w.band, head0, defer_wait});
    }

    tt::tt_metal::ProgramDescriptor::SemaphoreDescriptors sems;
    sems.reserve(kNumProgramSems);
    // Scope each semaphore to the exact merged CoreRangeSet that references its L1 address:
    // SEM_HALO and SEM_RING_OLD are signaled across roles (union_crs); SEM_ARRIVED is fabric-only;
    // SEM_ROWS, SEM_DEFER, SEM_QW are worker-only.
    sems.push_back(tt::tt_metal::SemaphoreDescriptor{.id = kSemHalo, .core_type = tt::CoreType::WORKER, .core_ranges = union_crs, .initial_value = 0});
    sems.push_back(tt::tt_metal::SemaphoreDescriptor{.id = kSemRingOld, .core_type = tt::CoreType::WORKER, .core_ranges = union_crs, .initial_value = 0});
    sems.push_back(tt::tt_metal::SemaphoreDescriptor{.id = kSemArrived, .core_type = tt::CoreType::WORKER, .core_ranges = fabric_crs, .initial_value = 0});
    sems.push_back(tt::tt_metal::SemaphoreDescriptor{.id = kSemRows, .core_type = tt::CoreType::WORKER, .core_ranges = worker_crs, .initial_value = 0});
    sems.push_back(tt::tt_metal::SemaphoreDescriptor{.id = kSemDefer, .core_type = tt::CoreType::WORKER, .core_ranges = worker_crs, .initial_value = 0});
    sems.push_back(tt::tt_metal::SemaphoreDescriptor{.id = kSemQw, .core_type = tt::CoreType::WORKER, .core_ranges = worker_crs, .initial_value = 0});

    // 5. One ProgramDescriptor per mesh coordinate.
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        const uint32_t sp_row = coord[a.cluster_axis];
        const auto peer = coord_with(coord, a.cluster_axis, 1u - sp_row);
        const auto src_id = mesh_device->get_fabric_node_id(coord);
        const auto route = ttnn::ccl::dataflow::ccl_dm_route(mesh_device, coord, peer, ttnn::ccl::Topology::Linear);
        uint32_t route_mesh = 0, route_word = route.num_hops;
        if (fabric_2d) {
            const auto peer_id = mesh_device->get_fabric_node_id(peer);
            route_mesh = static_cast<uint32_t>(*peer_id.mesh_id);
            route_word = static_cast<uint32_t>(peer_id.chip_id);
        }

        tt::tt_metal::ProgramDescriptor desc;
        desc.cbs = cbs;
        desc.semaphores = sems;
        desc.kernels.reserve(7);

        // 0: worker reader
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_reader.cpp";
            kd.core_ranges = worker_crs;
            kd.defines = defs;
            kd.compile_time_args = reader_ct;
            kd.runtime_args = reader_pc_rt;
            const auto& sg0 = short_xy_by_group[0];
            const auto& sg1 = short_xy_by_group[1];
            kd.common_runtime_args.assign(9 + sg0.size() + sg1.size(), 0u);
            set_common_buf(kd, 0, t.q.buffer());
            set_common_buf(kd, 1, t.kv.buffer());
            // scratch_buf is persistent on WorkloadDescriptor and never moves: write once, no binding needed.
            kd.common_runtime_args[2] = static_cast<uint32_t>(scratch_buf->address());
            set_common_buf(kd, 3, t.sink.buffer());
            set_common_buf(kd, 4, t.start.buffer());
            set_common_buf(kd, 5, t.end.buffer());
            kd.common_runtime_args[6] = sp_row;
            kd.common_runtime_args[7] = static_cast<uint32_t>(sg0.size());
            kd.common_runtime_args[8] = static_cast<uint32_t>(sg1.size());
            std::copy(sg0.begin(), sg0.end(), kd.common_runtime_args.begin() + 9);
            std::copy(sg1.begin(), sg1.end(), kd.common_runtime_args.begin() + 9 + sg0.size());
            kd.config = tt::tt_metal::ReaderConfigDescriptor{};
            desc.kernels.push_back(std::move(kd));
        }
        // 1: worker compute
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_compute.cpp";
            kd.core_ranges = worker_crs;
            kd.defines = defs;
            kd.compile_time_args = compute_ct;
            kd.runtime_args = compute_pc_rt;
            kd.config = a.compute_kernel_config;
            desc.kernels.push_back(std::move(kd));
        }
        // 2: worker writer
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_writer.cpp";
            kd.core_ranges = worker_crs;
            kd.defines = defs;
            kd.compile_time_args = writer_ct;
            kd.runtime_args = writer_pc_rt;
            kd.common_runtime_args.assign(2, 0u);
            set_common_buf(kd, 0, out.buffer());
            set_common_buf(kd, 1, t.q.buffer());
            kd.config = tt::tt_metal::WriterConfigDescriptor{};
            desc.kernels.push_back(std::move(kd));
        }
        // 3: ring reader
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_ring_reader.cpp";
            kd.core_ranges = ring_crs;
            kd.compile_time_args = ring_reader_ct;
            kd.common_runtime_args.assign(8, 0u);
            set_common_buf(kd, 0, t.key_ring.buffer());
            set_common_buf(kd, 1, t.value_ring.buffer());
            set_common_buf(kd, 2, t.kv.buffer());
            kd.common_runtime_args[3] = static_cast<uint32_t>(scratch_buf->address());
            set_common_buf(kd, 4, t.slot.buffer());
            set_common_buf(kd, 5, t.start.buffer());
            set_common_buf(kd, 6, t.end.buffer());
            kd.common_runtime_args[7] = sp_row;
            kd.config = tt::tt_metal::ReaderConfigDescriptor{};
            desc.kernels.push_back(std::move(kd));
        }
        // 4: ring compute
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_ring_compute.cpp";
            kd.core_ranges = ring_crs;
            kd.compile_time_args = ring_compute_ct;
            kd.config = a.compute_kernel_config;
            desc.kernels.push_back(std::move(kd));
        }
        // 5: ring writer
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_ring_writer.cpp";
            kd.core_ranges = ring_crs;
            kd.compile_time_args = ring_writer_ct;
            kd.common_runtime_args.assign(7 + worker_notify.size(), 0u);
            set_common_buf(kd, 0, t.key_ring.buffer());
            set_common_buf(kd, 1, t.value_ring.buffer());
            kd.common_runtime_args[2] = static_cast<uint32_t>(scratch_buf->address());
            set_common_buf(kd, 3, t.slot.buffer());
            set_common_buf(kd, 4, t.start.buffer());
            set_common_buf(kd, 5, t.end.buffer());
            kd.common_runtime_args[6] = static_cast<uint32_t>(worker_notify.size());
            std::copy(worker_notify.begin(), worker_notify.end(), kd.common_runtime_args.begin() + 7);
            kd.config = tt::tt_metal::WriterConfigDescriptor{};
            desc.kernels.push_back(std::move(kd));
        }
        // 6: fabric sender
        {
            tt::tt_metal::KernelDescriptor kd;
            kd.kernel_source = std::string(kKernelBase) + "swa_halo_attention_fabric.cpp";
            kd.core_ranges = fabric_crs;
            kd.compile_time_args = fabric_ct;
            kd.common_runtime_args.assign(9 + fabric_notify.size(), 0u);
            set_common_buf(kd, 0, t.kv.buffer());
            kd.common_runtime_args[1] = static_cast<uint32_t>(scratch_buf->address());
            set_common_buf(kd, 2, t.start.buffer());
            set_common_buf(kd, 3, t.end.buffer());
            kd.common_runtime_args[4] = sp_row;
            kd.common_runtime_args[5] = ready_sem_addr;
            kd.common_runtime_args[6] = route_mesh;
            kd.common_runtime_args[7] = route_word;
            kd.common_runtime_args[8] = static_cast<uint32_t>(fabric_notify.size());
            std::copy(fabric_notify.begin(), fabric_notify.end(), kd.common_runtime_args.begin() + 9);
            kd.config = tt::tt_metal::WriterConfigDescriptor{};
            desc.kernels.push_back(std::move(kd));
        }

        // Append per-link fabric connection blocks onto kernel 6 (fabric_kernel_idx)
        constexpr size_t kFabricIdx = 6;
        auto& fabric_kd = desc.kernels[kFabricIdx];
        fabric_kd.runtime_args.reserve(fabric_cores.size());
        for (uint32_t link = 0; link < fabric_cores.size(); ++link) {
            const CoreCoord& core = fabric_cores[link];
            auto rt = ttnn::ccl::dataflow::build_ccl_fabric_rt_args(
                *mesh_device, src_id, route.neighbor_id, link, desc, core, route.is_forward);
            const CoreCoord& partner = fabric_noc[link];
            rt.push_back(static_cast<uint32_t>(partner.x));
            rt.push_back(static_cast<uint32_t>(partner.y));
            rt.push_back(link);
            fabric_kd.runtime_args.emplace_back(core, std::move(rt));
        }

        wd.programs.push_back(tt::tt_metal::WorkloadDescriptor::PerCoordProgram{
            .range = ttnn::MeshCoordinateRange(coord, coord),
            .descriptor = std::move(desc),
        });
    }
    return wd;
}

void SwaHaloAttentionProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const SwaHaloAttentionParams& /*attrs*/,
    const SwaHaloAttentionInputs& t,
    Tensor& out,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Kernel indices match create_workload_descriptor's push order:
    //   0: worker reader, 1: worker compute, 2: worker writer,
    //   3: ring reader,   4: ring compute,   5: ring writer,   6: fabric
    // Only write a common-arg slot when its address actually changed (skip_unchanged_writes):
    //   - held steady calls: 0 writes
    //   - default calls:     1 write (out_addr on writer)
    const uint32_t q_addr = static_cast<uint32_t>(t.q.buffer()->address());
    const uint32_t kv_addr = static_cast<uint32_t>(t.kv.buffer()->address());
    const uint32_t kr_addr = static_cast<uint32_t>(t.key_ring.buffer()->address());
    const uint32_t vr_addr = static_cast<uint32_t>(t.value_ring.buffer()->address());
    const uint32_t sink_addr = static_cast<uint32_t>(t.sink.buffer()->address());
    const uint32_t slot_addr = static_cast<uint32_t>(t.slot.buffer()->address());
    const uint32_t start_addr = static_cast<uint32_t>(t.start.buffer()->address());
    const uint32_t end_addr = static_cast<uint32_t>(t.end.buffer()->address());
    const uint32_t out_addr = static_cast<uint32_t>(out.buffer()->address());

    auto patch_if = [](tt::tt_metal::RuntimeArgsData& args, uint32_t idx, uint32_t val) {
        if (args[idx] != val) {
            args[idx] = val;
        }
    };

    // Fast path: check writer [0:out, 1:q] + reader [0:q, 1:kv, 3:sink, 4:start, 5:end] + ring_reader [0:kr, 1:vr, 4:slot].
    // On held steady calls: 0 writes. On default calls (only out_addr changes): 1 write, skip ring_writer & fabric!
    auto& w = tt::tt_metal::GetCommonRuntimeArgs(program, 2);
    patch_if(w, 0, out_addr);
    auto& r = tt::tt_metal::GetCommonRuntimeArgs(program, 0);
    auto& rr = tt::tt_metal::GetCommonRuntimeArgs(program, 3);
    if (r[0] == q_addr && r[1] == kv_addr && r[3] == sink_addr && r[4] == start_addr && r[5] == end_addr &&
        rr[0] == kr_addr && rr[1] == vr_addr && rr[4] == slot_addr) {
        return;
    }
    patch_if(w, 1, q_addr);
    patch_if(r, 0, q_addr);
    patch_if(r, 1, kv_addr);
    patch_if(r, 3, sink_addr);
    patch_if(r, 4, start_addr);
    patch_if(r, 5, end_addr);
    patch_if(rr, 0, kr_addr);
    patch_if(rr, 1, vr_addr);
    patch_if(rr, 2, kv_addr);
    patch_if(rr, 4, slot_addr);
    patch_if(rr, 5, start_addr);
    patch_if(rr, 6, end_addr);
    {
        auto& rw = tt::tt_metal::GetCommonRuntimeArgs(program, 5);
        patch_if(rw, 0, kr_addr);
        patch_if(rw, 1, vr_addr);
        patch_if(rw, 3, slot_addr);
        patch_if(rw, 4, start_addr);
        patch_if(rw, 5, end_addr);
    }
    {
        auto& f = tt::tt_metal::GetCommonRuntimeArgs(program, 6);
        patch_if(f, 0, kv_addr);
        patch_if(f, 2, start_addr);
        patch_if(f, 3, end_addr);
    }
}

}  // namespace ttnn::experimental::prim
