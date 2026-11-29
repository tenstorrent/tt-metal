// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-logger/tt-logger.hpp>
#include "ttnn/per_device_program_merge.hpp"
#include "sparse_kv_dispatch_program_factory.hpp"
#include "sparse_kv_dispatch_device_operation.hpp"
#include "sparse_kv_dispatch_layout.hpp"
#include "kernels/kvd3_common.hpp"
#include "kernels/kvd3_origin.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <cstdlib>
#include <string>
#include <vector>

#include <internal/fabric.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/common/sparse_kv_push_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/common/kernels/sparse_push_constants.hpp"

namespace ttnn::operations::experimental::sparse_kv_push {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

constexpr tt::tt_metal::KernelHandle kSenderKernel = 0;
constexpr tt::tt_metal::KernelHandle kUnpackerKernel = 1;
constexpr tt::tt_metal::KernelHandle kPlannerKernel = 2;

// Port-core CBs (the landing ring first: the same L1 address on every chip, which remote senders rely on).
constexpr uint32_t kCbLand = 0, kCbSend = 1, kCbQin = 2, kCbMisc = 3, kCbUstage = 4;
// Planner-core CBs.
constexpr uint32_t kCbInbox = 0, kCbStage = 1, kCbRow = 2;
// Program semaphores: on the port cores, then on the planner cores.
constexpr uint32_t kSemOwnReady = 0, kSemUnpackDone = 1, kSemCreditOut = 2, kSemQTail0 = 3;  // + stream
// the mux termination handshake: one id on every port core, so a lane's increment lands on its master's word
constexpr uint32_t kSemMuxTermination = 6;
constexpr uint32_t kSemGo = 0;
constexpr uint8_t kMuxBuffersPerChannel = 8;

// Placement mode between SparseKvDispatchMeshWorkloadFactory and the per-chip descriptors (same thread): one program
// for the mesh needs every role's cores over the chips to fit the grid (union placement); when they do not (the
// 40-core beside-attention grid), each chip gets its own program with its own placement (user's choice: per-chip
// programs there rather than one placement for every chip).
thread_local bool g_union_fits = true;      // set false by a descriptor whose union placement did not fit
thread_local bool g_own_placement = false;  // build this chip's descriptor with its own placement only

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/";

std::string join(const std::vector<uint8_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? "," : "") + std::to_string(v[i]);
    }
    return s;
}

// Min-cost assignment of n rows to distinct columns of an n x m cost matrix (n <= m), Hungarian method with potentials
// (O(n^2 m)). Returns each row's column; *total gets the cost.
std::vector<int> min_cost_assignment(const std::vector<std::vector<int64_t>>& a, int64_t* total) {
    const int n = static_cast<int>(a.size());
    const int m = n == 0 ? 0 : static_cast<int>(a[0].size());
    TT_FATAL(n <= m, "min_cost_assignment: {} rows, {} columns", n, m);
    constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> u(n + 1, 0), v(m + 1, 0);
    std::vector<int> pcol(m + 1, 0), way(m + 1, 0);  // pcol[j]: the row (1-based) on column j
    for (int i = 1; i <= n; ++i) {
        pcol[0] = i;
        int j0 = 0;
        std::vector<int64_t> minv(m + 1, kInf);
        std::vector<char> used(m + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = pcol[j0];
            int64_t delta = kInf;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    const int64_t cur = a[i0 - 1][j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[pcol[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (pcol[j0] != 0);
        do {
            const int j1 = way[j0];
            pcol[j0] = pcol[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    std::vector<int> col(n, -1);
    int64_t sum = 0;
    for (int j = 1; j <= m; ++j) {
        if (pcol[j] != 0) {
            col[pcol[j] - 1] = j - 1;
            sum += a[pcol[j] - 1][j - 1];
        }
    }
    if (total != nullptr) {
        *total = sum;
    }
    return col;
}

CoreRangeSet to_range_set(const std::vector<CoreCoord>& cores) {
    std::set<CoreRange> ranges;
    for (const auto& c : cores) {
        ranges.insert(CoreRange(c, c));
    }
    return CoreRangeSet(ranges);
}

tt::tt_metal::KernelDescriptor make_kernel(
    const std::string& file,
    const CoreRangeSet& cores,
    std::vector<uint32_t> ct,
    tt::tt_metal::KernelDescriptor::Defines defines,
    tt::tt_metal::DataMovementProcessor processor,
    tt::tt_metal::NOC noc) {
    tt::tt_metal::KernelDescriptor k;
    k.kernel_source = std::string(kKernelDir) + file;
    k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    k.core_ranges = cores;
    k.compile_time_args = std::move(ct);
    k.defines = std::move(defines);
    k.config = tt::tt_metal::DataMovementConfigDescriptor{.processor = processor, .noc = noc};
    return k;
}

// The kernels use a CB as a raw L1 region (its base from get_write_ptr, aligned up to 64 B): 64 B pages, one of slack.
void add_cb(
    tt::tt_metal::ProgramDescriptor& desc, const CoreRangeSet& cores, uint32_t index, uint32_t page, uint32_t pages) {
    const uint64_t bytes = uint64_t{page} * pages;
    TT_FATAL(bytes < (1u << 24), "sparse_kv_dispatch: a {} B CB does not fit L1", bytes);
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = static_cast<uint32_t>((bytes + 63) / 64 * 64 + 64),
        .core_ranges = cores,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index), .data_format = tt::DataFormat::RawUInt8, .page_size = 64}}},
    });
}

void common_args(tt::tt_metal::KernelDescriptor& k, const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    tt::tt_metal::KernelDescriptor::RTArgList c;
    c.push_back(t.input_tensor.buffer());
    c.push_back(t.output_tensor.buffer());
    c.push_back(t.inbox.buffer());
    c.push_back(t.scratch.buffer());
    if (t.batch_index_tensor.has_value()) {
        c.push_back(t.batch_index_tensor->buffer());
    } else {
        c.push_back(0u);
    }
    c.push_back(p.batch_slot_num_layers);
    c.push_back(p.batch_slot_layer_idx);
    c.push_back(p.batch_index);
    c.push_back(static_cast<uint32_t>(p.fence_semaphore->address()));    // smuggled-rta-ok: semaphore
    c.push_back(static_cast<uint32_t>(p.arrived_semaphore->address()));  // smuggled-rta-ok: semaphore
    c.push_back(static_cast<uint32_t>(p.credit_semaphore->address()));   // smuggled-rta-ok: semaphore
    c.push_back(static_cast<uint32_t>(p.inbox_semaphore->address()));    // smuggled-rta-ok: semaphore
    c.push_back(t.table.buffer());
    if (t.rank_table.has_value()) {  // 13: the rank table (compact landing)
        c.push_back(t.rank_table->buffer());
    } else {
        c.push_back(0u);
    }
    if (t.replay_buffer.has_value()) {  // 14: the routing record (replay)
        c.push_back(t.replay_buffer->buffer());
    } else {
        c.push_back(0u);
    }
    c.push_back(p.replay_generation);  // 15: the plan build's generation (replay)
    k.emplace_common_runtime_args(c);
}

template <typename Args>
void patch_common(Args& c, const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    c[0] = t.input_tensor.buffer()->address();
    c[1] = t.output_tensor.buffer()->address();
    c[2] = t.inbox.buffer()->address();
    c[3] = t.scratch.buffer()->address();
    c[4] = t.batch_index_tensor.has_value() ? t.batch_index_tensor->buffer()->address() : 0u;
    c[5] = p.batch_slot_num_layers;
    c[6] = p.batch_slot_layer_idx;
    c[7] = p.batch_index;
    c[8] = p.fence_semaphore->address();
    c[9] = p.arrived_semaphore->address();
    c[10] = p.credit_semaphore->address();
    c[11] = p.inbox_semaphore->address();
    c[12] = t.table.buffer()->address();
    c[13] = t.rank_table.has_value() ? t.rank_table->buffer()->address() : 0u;
    c[14] = t.replay_buffer.has_value() ? t.replay_buffer->buffer()->address() : 0u;
    c[15] = p.replay_generation;
}

// Ablation knobs (perf experiments only, results may not be exact): KVD_ABL=NAME[=VALUE],... defines KVD_ABL_NAME in
// every kernel (v2 and v3).
void add_abl_defines(tt::tt_metal::KernelDescriptor::Defines& defines) {
    if (const char* abl = std::getenv("KVD_ABL")) {
        std::string s(abl);
        for (size_t at = 0; at < s.size();) {
            size_t end = s.find(',', at);
            end = end == std::string::npos ? s.size() : end;
            if (end > at) {  // NAME or NAME=VALUE
                const std::string item = s.substr(at, end - at);
                const size_t eq = item.find('=');
                const std::string name = item.substr(0, eq);
                TT_FATAL(!name.empty(), "sparse_kv_dispatch: KVD_ABL has an empty knob name ('{}')", item);
                for (char ch : name) {
                    TT_FATAL(
                        (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_',
                        "sparse_kv_dispatch: KVD_ABL knob name '{}' must be [A-Z0-9_]",
                        name);
                }
                defines.emplace_back(
                    "KVD_ABL_" + item.substr(0, eq), eq == std::string::npos ? "1" : item.substr(eq + 1));
            }
            at = end + 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------- v3
constexpr uint32_t kSemWgo = 5;  // v3 worker cores: BRISC releases NCRISC after the chip barrier (WSPLIT=2)
// KVD_DESIGN=3 (experiment): kernels/kvd3_*.cpp, KV_DISPATCH_2D_PLAN.md 10.6. Knobs from
// KVD3="K=4,POOL=2,STAGE=2,IDLE=64".
struct V3Knobs {
    // (2026-11-22 sweep, plan 10.15). pstage 0: automatic, 2 (the old default) up to 8 while the stage CB stays at its
    // 4 G stage slots (8 on the 8x4 torus: K3.1 1M 1081 -> 1052 / 942 -> 890 us, GLM flat; fused plan 11).
    uint32_t K = 3, pool = 5, stage = 2, idle = 64, pstage = 0, lanes = 1, wsplit = 2;
    // planners a core (PPC=2: planner i on planner core i / 2, BRISC for even i, NCRISC for odd; P stays the planner
    // count, so P / 2 planner cores). Default (0 here): 2 with an even planner count and no fused plan, else 1
    // (resolve_ppc); KVD3=PPC=1 keeps one planner a core.
    uint32_t ppc = 0;
    // port placement (PLACE=greedy|opt|optchip): greedy nearest free core role by role (the default); opt: min-cost
    // assignment of every port role to its own Ethernet core's NoC 1 hops (TX x2), one program for the mesh (a role
    // label per core, the same on every chip, searched for the least hops over the chips); optchip: per-chip programs,
    // each chip's own min-cost assignment. Default opt.
    uint32_t place = 1;
    // planners on workers (PONW=1): no planner cores; planner i on the NCRISC of worker core i (the workers on their
    // BRISCs serve every class: WSPLIT=1), as sparse_dispatch_2d's one core type a port. Its class-0 staging: the
    // worker's unused class-0 slots (PONW=1, L x pstage <= STAGE), or slots of its own after the workers' (PONW=2)
    uint32_t ponw = 0;
    // the workers' CPU work (entry decode, routing, onward entry words) on the TRISCs (WTRISC=1): the worker RISCs only
    // move rows over the NoC (kvd3_worker_trisc.cpp)
    uint32_t wtrisc = 0;
    // the planners on the worker cores' TRISCs (PTRISC=1, kvd3_origin.hpp): no planner cores, no planner kernel; the
    // TRISCs route this chip's own rows, BRISC and NCRISC (both forwarding, WSPLIT=2) place them; implies WTRISC and
    // PONW=2 (each worker core a class-0 producer with its own staging)
    uint32_t ptrisc = 0;
    // with PTRISC: first-hop dealing (FH=1, kvd3_origin.hpp): a row's port's own worker core places it
    uint32_t fh = 0;
    // the TX reader's choice on the TX core's TRISC (RTRISC=1, LANES=1, kvd3_txr_trisc.cpp)
    uint32_t rtrisc = 0;
    // (placement A/B) PLSWAP=1: the ports of link 0 and link 1 of a direction take each other's Ethernet core as their
    // placement anchor, so their core groups swap (the link and its fabric channel stay)
    uint32_t plswap = 0;
    // (placement) PLSYM=1: a core's distance to a port's Ethernet core as the fewest hops either NoC, either way (the
    // default counts NoC 1 hops one way only, which makes some cores beside the port look 10+ hops away)
    uint32_t plsym = 0;
    // (placement) PLDIR=1: each role's distance in the direction of its hottest transfer, squared (a min-max-like
    // penalty on outliers): a port core's writer sends to the Ethernet core on NoC 1 (core -> Ethernet), a worker
    // receives the router's landing writes on NoC 1 (Ethernet -> core)
    uint32_t pldir = 0;
    // leaf rows (LEAF=1: relayed and own first-hop leaves; 2: relayed only; kvd3_common.hpp KVD3=LEAF): rows a leaf
    // slot (LEAFB), leaf slots a (port, RISC) (LEAFST), rows an idle leaf slot needs before it goes (LEAFMIN)
    uint32_t leaf = 0, leafb = 4, leafst = 2, leafmin = 1;
    bool K_set = false;  // KVD3=K=... given (else K shrinks to fit a small grid)
};
V3Knobs v3_knobs() {
    V3Knobs k;
    if (const char* e = std::getenv("KVD3")) {
        std::string s(e);
        for (size_t at = 0; at < s.size();) {
            size_t end = s.find(',', at);
            end = end == std::string::npos ? s.size() : end;
            const std::string item = s.substr(at, end - at);
            const size_t eq = item.find('=');
            if (eq != std::string::npos && item.substr(0, eq) == "PLACE") {
                const std::string v = item.substr(eq + 1);
                TT_FATAL(
                    v == "greedy" || v == "opt" || v == "optchip" || v == "group" || v == "hbag",
                    "sparse_kv_dispatch: KVD3=PLACE= must be greedy, opt or optchip, got {}",
                    v);
                k.place = v == "greedy" ? 0 : (v == "opt" ? 1 : (v == "optchip" ? 2 : (v == "group" ? 3 : 4)));
            } else if (eq != std::string::npos) {
                const std::string key = item.substr(0, eq);
                const unsigned long raw = std::stoul(item.substr(eq + 1));
                TT_FATAL(raw <= 4096, "sparse_kv_dispatch v3: KVD3 {} out of range", item);
                const uint32_t v = static_cast<uint32_t>(raw);
                if (key == "K") {
                    k.K = v;
                    k.K_set = true;
                } else if (key == "POOL") {
                    k.pool = v;
                } else if (key == "STAGE") {
                    k.stage = v;
                } else if (key == "IDLE") {
                    k.idle = v;
                } else if (key == "PSTAGE") {
                    TT_FATAL(v >= 1 && v <= 16, "sparse_kv_dispatch: KVD3=PSTAGE= must be in 1..16, got {}", v);
                    k.pstage = v;
                } else if (key == "LANES") {
                    k.lanes = v;
                } else if (key == "WSPLIT") {
                    k.wsplit = v;
                } else if (key == "PLDIR") {
                    k.pldir = v;
                } else if (key == "PLSYM") {
                    k.plsym = v;
                } else if (key == "PLSWAP") {
                    k.plswap = v;
                } else if (key == "RTRISC") {
                    TT_FATAL(v <= 1, "sparse_kv_dispatch: KVD3=RTRISC= must be 0 or 1, got {}", v);
                    k.rtrisc = v;
                } else if (key == "FH") {
                    TT_FATAL(v <= 1, "sparse_kv_dispatch: KVD3=FH= must be 0 or 1, got {}", v);
                    k.fh = v;
                } else if (key == "PTRISC") {
                    TT_FATAL(v <= 1, "sparse_kv_dispatch: KVD3=PTRISC= must be 0 or 1, got {}", v);
                    k.ptrisc = v;
                } else if (key == "WTRISC") {
                    TT_FATAL(v <= 1, "sparse_kv_dispatch: KVD3=WTRISC= must be 0 or 1, got {}", v);
                    k.wtrisc = v;
                } else if (key == "PONW") {
                    TT_FATAL(v <= 2, "sparse_kv_dispatch: KVD3=PONW= must be 0, 1 or 2, got {}", v);
                    k.ponw = v;
                } else if (key == "LEAF") {
                    TT_FATAL(v <= 2, "sparse_kv_dispatch: KVD3=LEAF= must be 0, 1 or 2, got {}", v);
                    k.leaf = v;
                } else if (key == "LEAFB") {
                    TT_FATAL(v >= 1 && v <= 16, "sparse_kv_dispatch: KVD3=LEAFB= must be 1..16, got {}", v);
                    k.leafb = v;
                } else if (key == "LEAFST") {
                    TT_FATAL(v >= 1 && v <= 8, "sparse_kv_dispatch: KVD3=LEAFST= must be 1..8, got {}", v);
                    k.leafst = v;
                } else if (key == "LEAFMIN") {
                    TT_FATAL(v >= 1 && v <= 16, "sparse_kv_dispatch: KVD3=LEAFMIN= must be 1..16, got {}", v);
                    k.leafmin = v;
                } else if (key == "PPC") {
                    TT_FATAL(v == 1 || v == 2, "sparse_kv_dispatch: KVD3=PPC= must be 1 or 2, got {}", v);
                    k.ppc = v;
                }
            }
            at = end + 1;
        }
    }
    if (k.ptrisc) {
        k.ponw = 2;
        k.wtrisc = 1;
    }
    if (k.ponw && !k.ptrisc) {
        k.wsplit = 1;  // (planners on workers: the worker cores' NCRISCs run the planners)
    }
    return k;
}

// the planners a core this call runs with (V3Knobs::ppc): KVD3=PPC= if given, else 2 with an even planner count, no
// fused plan and no KVD_ABL=COPY_LATE (the NCRISC planner has no late-copy list), else 1. The device op's core check
// uses it too (kvd3_planner_cores).
uint32_t resolve_ppc(const V3Knobs& k, const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    tt::tt_metal::KernelDescriptor::Defines abl;
    add_abl_defines(abl);
    const bool copy_late =
        std::any_of(abl.begin(), abl.end(), [](const auto& d) { return d.first == "KVD_ABL_COPY_LATE"; });
    if (k.ponw != 0) {  // (planners on workers: one a worker core's NCRISC)
        TT_FATAL(
            k.ppc != 2 && !copy_late && !t.plan_indices.has_value(),
            "sparse_kv_dispatch: KVD3=PONW=1 runs without PPC=2, KVD_ABL=COPY_LATE and the fused plan");
        return 1;
    }
    if (k.ppc != 0) {
        TT_FATAL(k.ppc == 1 || !copy_late, "sparse_kv_dispatch: KVD_ABL=COPY_LATE needs KVD3=PPC=1");
        TT_FATAL(
            k.ppc == 1 || (p.planners % 2 == 0 && !t.plan_indices.has_value()),
            "sparse_kv_dispatch v3: PPC=2 needs an even planner count ({}) and no fused plan",
            p.planners);
        return k.ppc;
    }
    return p.planners % 2 == 0 && !t.plan_indices.has_value() && !copy_late ? 2u : 1u;
}

tt::tt_metal::ProgramDescriptor create_descriptor_v3(
    const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t, const ttnn::MeshCoordinate& coord) {
    using tt::tt_metal::distributed::MeshCoordinate;
    tt::tt_metal::ProgramDescriptor desc;
    auto* mesh_device = t.input_tensor.device();
    const auto& view = mesh_device->get_view();
    const uint32_t N = view.shape().mesh_size();
    const auto mesh = kv_dispatch_mesh(mesh_device, p.num_links);
    const uint32_t R = mesh.rows, C = mesh.cols;
    const uint32_t me = ttnn::operations::ccl::common::get_linearized_index(coord, view);
    // Classes: a row's hop generation is below (its first leg's hops) + (its turn's hops) <= the deepest span on X plus
    // the deepest on Y (the span tables' largest forward or backward hop count; a line's is n - 1). Tighter than
    // gmax + 1 (8 vs 10 on an 8x4 torus): fewer pools and staging classes in L1.
    auto deepest = [](uint32_t n, bool wrap) {
        if (!wrap) {
            return n - 1;
        }
        uint32_t m = 0;
        for (uint8_t e : ring_span_table(n, wrap)) {
            m = std::max<uint32_t>(m, std::max<uint32_t>(e & 0xF, e >> 4));
        }
        return m;
    };
    const uint32_t G = std::getenv("KVD3_GMAX_CLASSES")
                           ? mesh.gmax() + 1
                           : std::min(mesh.gmax() + 1, deepest(C, mesh.wrap_x) + deepest(R, mesh.wrap_y));
    const uint32_t L = p.num_links;
    V3Knobs kn = v3_knobs();
    kn.ppc = resolve_ppc(kn, p, t);
    // automatic: 2 (the old default), up to 8 while the stage CB keeps its 4 G stage slots (PPC=2: both planners of a
    // core in them, so half the depth each)
    const bool pstage_auto = kn.pstage == 0;
    // (PONW: 2, its staging is extra L1 on every core of the stage CB, after the workers')
    auto auto_pstage = [&]() {
        if (kn.ponw == 1) {
            return std::max(1u, kn.stage / L);  // (the worker's class-0 slots of a direction, split over the links)
        }
        return kn.ponw ? 2u : std::clamp<uint32_t>(G * kn.stage / (kvd::kMaxLinks * kn.ppc), 2u, 8u);
    };
    if (pstage_auto) {
        kn.pstage = auto_pstage();
    }
    // planner cores (resolve_ppc: PPC=2 only with P even; PONW: none, the planners are on worker cores)
    const uint32_t P_cores = kn.ponw ? 0u : p.planners / kn.ppc;
    const bool reserve_back = !kn.ponw;  // cores.back() is planner 0's core, never a port core
    // Default K: the most workers a port that fit the grid with the planners, for every direction of the mesh (as the
    // uniform placement needs them, tried before per-chip programs; one K for the mesh: peers pair workers), each port
    // a TX, K workers and, with LANES=2, a helper (K even); the fused plan also needs a spare core. E.g. K=2 on GLM's
    // 32-core pre-send grid with 4 planners.
    if (!kn.K_set) {
        const uint32_t ports = ((C > 1 ? 2u : 0u) + (R > 1 ? 2u : 0u)) * L;
        const uint32_t spare = t.plan_indices.has_value() ? 1u : 0u;
        const uint32_t step = kn.lanes == 2 ? 2u : 1u;
        if (kn.lanes == 2 && kn.K % 2 != 0) {
            --kn.K;
        }
        while (kn.K > step &&
               ports * (1 + kn.K + (kn.lanes == 2 ? 1 : 0)) + P_cores + spare > p.core_grid.num_cores()) {
            kn.K -= step;
        }
        log_debug(tt::LogOp, "sparse_kv_dispatch v3: K {} ({} ports, {} cores)", kn.K, ports, p.core_grid.num_cores());
    }
    const uint32_t K = kn.K, P = p.planners;
    TT_FATAL(K >= 1 && K <= kvd3::kMaxK, "sparse_kv_dispatch v3: K {} out of range", K);
    TT_FATAL(
        G <= kvd3::kMaxClasses && P + 4 * K <= kvd3::kMaxProducers,
        "sparse_kv_dispatch v3: too many classes/producers");
    TT_FATAL(
        (kn.lanes == 1 || (kn.lanes == 2 && K % 2 == 0 && P % 2 == 0)) && (kn.wsplit == 1 || kn.wsplit == 2) &&
            L <= kvd::kMaxLinks && kn.stage >= 1 && kn.stage <= 16 && kn.pool >= 1 && kn.pool <= 16 && kn.pstage >= 1 &&
            kn.pstage <= 16 && kn.idle >= 1,
        "sparse_kv_dispatch v3: bad links/stage/pool/idle");

    auto neighbour_of = [&](const MeshCoordinate& at, uint32_t d) -> std::optional<MeshCoordinate> {
        int32_t r = static_cast<int32_t>(at[0]), c = static_cast<int32_t>(at[1]);
        const bool wrap = d < 2 ? mesh.wrap_x : mesh.wrap_y;
        const int32_t n = static_cast<int32_t>(d < 2 ? C : R);
        int32_t& v = d < 2 ? c : r;
        v += (d % 2 == 0) ? 1 : -1;
        if (!wrap && (v < 0 || v >= n)) {
            return std::nullopt;
        }
        v = (v % n + n) % n;
        return MeshCoordinate(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
    };
    // per chip: TX(d, l), W(d, l, k) (the workers receiving from the neighbour in d on link l), planners
    struct Chip {
        std::array<std::optional<FabricDirection>, 4> dir;
        std::array<std::array<CoreCoord, kvd::kMaxLinks>, 4> tx{};
        std::array<std::array<std::array<CoreCoord, kvd3::kMaxK>, kvd::kMaxLinks>, 4> w{};
        std::array<std::array<CoreCoord, kvd::kMaxLinks>, 4> hlp{};  // lane-1 reader of TX(d, l) (LANES=2)
        std::vector<CoreCoord> planners;
    };
    const auto cores = corerange_to_cores(p.core_grid, std::nullopt, true);
    // The fabric directions of chip `at`, by mesh direction d (0 +X, 1 -X, 2 +Y, 3 -Y); none where it has no neighbour.
    auto dirs_of = [&](const MeshCoordinate& at) {
        std::array<std::optional<FabricDirection>, 4> dirs;
        const auto at_dirs = fabric_directions(mesh_device, at, L);
        for (uint32_t d = 0; d < 4; ++d) {
            const auto tc = neighbour_of(at, d);
            for (const auto& x : at_dirs) {
                if (tc && x.neighbor == *tc) {
                    dirs[d] = x;
                }
            }
        }
        return dirs;
    };
    // Placement, one program per mesh (as high_bw_all_gather): each chip puts its port cores next to its own Ethernet
    // cores, and the program runs each role's kernel on the union of that role's cores over the chips; a core that is
    // another chip's TX (or worker, or helper) idles on this one (present = 0: it only takes part in the chip barrier).
    // Roles get disjoint cores so that no core carries two kernels: TX cores first (no chip's worker or helper takes
    // a core any chip's TX took), then workers, then helpers; planners on cores of no role, the same on every chip.
    // When the unions do not fit the grid (a small sub-device grid), every chip uses one placement: each direction's
    // cores next to the Ethernet cores of the first chip that has it (uniform; slower on chips whose Ethernet cores
    // are elsewhere: GLM 1M real top-k up to +38%).
    using CoreKey = std::pair<size_t, size_t>;
    auto key_of = [](const CoreCoord& c) { return CoreKey{c.x, c.y}; };
    const auto mesh_coords = tt::tt_metal::distributed::MeshCoordinateRange(view.shape());
    std::map<std::pair<uint32_t, uint32_t>, Chip> placed;
    std::array<std::set<CoreKey>, 3> role_cores;  // 0 TX, 1 workers, 2 helpers: the union over the chips
    auto nearest_free = [&](tt::tt_metal::IDevice* dev,
                            const CoreCoord& eth,
                            const std::set<CoreKey>& taken,
                            const std::set<CoreKey>& blocked) -> std::optional<CoreCoord> {
        const auto closest =
            tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(*dev, eth, tt::tt_metal::NOC::NOC_1);
        std::optional<CoreCoord> best;
        uint32_t best_hops = std::numeric_limits<uint32_t>::max();
        for (const auto& cand : cores) {
            const auto k = key_of(cand);
            if (taken.contains(k) || blocked.contains(k) || (reserve_back && cand == cores.back())) {  // (planner 0)
                continue;
            }
            const uint32_t h =
                (cand == closest.logical_coord ? 0u
                                               : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                                     dev, cand, closest.logical_coord, tt::tt_metal::NOC::NOC_1)) +
                closest.distance_in_noc_hops;
            if (h < best_hops) {
                best_hops = h;
                best = cand;
            }
        }
        return best;
    };
    // a chip's Ethernet core of (d, l), or none when the chip has no direction d
    auto eth_of = [&](const MeshCoordinate& at, const Chip& ch, uint32_t d, uint32_t l) -> std::optional<CoreCoord> {
        if (!ch.dir[d]) {
            return std::nullopt;
        }
        return tt::tt_fabric::get_forwarding_eth_core(
            *mesh_device,
            mesh_device->get_fabric_node_id(at),
            mesh_device->get_fabric_node_id(*neighbour_of(at, d)),
            ch.dir[d]->links[l]);
    };
    // P / ppc planner cores; planner i on core i / ppc (PPC=2: each core listed twice, BRISC's planner then NCRISC's)
    auto choose_planners = [&](const std::set<CoreKey>& used) -> std::optional<std::vector<CoreCoord>> {
        if (kn.ponw) {
            return std::vector<CoreCoord>{};  // (on the worker cores: chip_planners below)
        }
        std::vector<CoreCoord> pl{cores.back()};
        for (const auto& c : cores) {
            if (pl.size() == P_cores) {
                break;
            }
            if (c != cores.back() && !used.contains(key_of(c))) {
                pl.push_back(c);
            }
        }
        if (pl.size() != P_cores) {
            return std::nullopt;
        }
        std::vector<CoreCoord> per_planner;
        for (const auto& c : pl) {
            per_planner.insert(per_planner.end(), kn.ppc, c);
        }
        return per_planner;
    };
    auto place_per_chip = [&]() -> bool {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        for (const auto& at : mesh_coords) {
            placed[{at[0], at[1]}].dir = dirs_of(at);
        }
        std::map<std::pair<uint32_t, uint32_t>, std::set<CoreKey>> taken;  // per chip, every role
        for (uint32_t role = 0; role < (kn.lanes == 2 ? 3u : 2u); ++role) {
            std::set<CoreKey> blocked;  // the earlier roles' cores on any chip
            for (uint32_t r = 0; r < role; ++r) {
                blocked.insert(role_cores[r].begin(), role_cores[r].end());
            }
            for (const auto& at : mesh_coords) {
                Chip& ch = placed[{at[0], at[1]}];
                auto& tk = taken[{at[0], at[1]}];
                auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
                for (uint32_t d = 0; d < 4; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        const auto eth = eth_of(at, ch, d, l);
                        if (!eth) {
                            continue;
                        }
                        const uint32_t n = role == 1 ? K : 1;
                        for (uint32_t k = 0; k < n; ++k) {
                            const auto c = nearest_free(dev, *eth, tk, blocked);
                            if (!c) {
                                return false;
                            }
                            tk.insert(key_of(*c));
                            role_cores[role].insert(key_of(*c));
                            (role == 0 ? ch.tx[d][l] : role == 1 ? ch.w[d][l][k] : ch.hlp[d][l]) = *c;
                        }
                    }
                }
            }
        }
        std::set<CoreKey> used;
        for (const auto& r : role_cores) {
            used.insert(r.begin(), r.end());
        }
        const auto pl = choose_planners(used);
        // (the fused plan also needs a core of no role: else per-chip programs, each with its own placement)
        if (!pl || (t.plan_indices.has_value() && used.size() + P_cores + 1 > cores.size())) {
            return false;
        }
        for (auto& [_, ch] : placed) {
            ch.planners = *pl;
        }
        return true;
    };
    auto place_uniform = [&]() {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        Chip uniform;
        std::set<CoreKey> taken;
        for (uint32_t d = 0; d < 4; ++d) {
            for (const auto& at : mesh_coords) {
                Chip probe;
                probe.dir = dirs_of(at);
                if (!probe.dir[d]) {
                    continue;
                }
                auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
                for (uint32_t l = 0; l < L; ++l) {
                    const auto eth = *eth_of(at, probe, d, l);
                    auto pick = [&](uint32_t role) {
                        const auto c = nearest_free(dev, eth, taken, {});
                        TT_FATAL(
                            c.has_value(),
                            "sparse_kv_dispatch v3: too few grid cores for the port cores (directions x links x (1 + "
                            "K, + 1 helper with LANES=2), plus planner 0; K = {}): lower K (KVD3=K=..)",
                            K);
                        taken.insert(key_of(*c));
                        role_cores[role].insert(key_of(*c));
                        return *c;
                    };
                    uniform.tx[d][l] = pick(0);
                    for (uint32_t k = 0; k < K; ++k) {
                        uniform.w[d][l][k] = pick(1);
                    }
                    if (kn.lanes == 2) {
                        uniform.hlp[d][l] = pick(2);
                    }
                }
                break;
            }
        }
        const auto pl = choose_planners(taken);
        TT_FATAL(pl.has_value(), "sparse_kv_dispatch v3: too few cores for {} planners", P);
        uniform.planners = *pl;
        for (const auto& at : mesh_coords) {
            Chip ch = uniform;
            ch.dir = dirs_of(at);
            placed[{at[0], at[1]}] = std::move(ch);
        }
    };
    // own placement (per-chip programs): every chip's ports next to its own Ethernet cores, no union; the kernels run
    // on this chip's cores only
    auto place_own = [&]() {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        for (const auto& at : mesh_coords) {
            Chip& ch = placed[{at[0], at[1]}];
            ch.dir = dirs_of(at);
            auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
            std::set<CoreKey> tk;
            for (uint32_t role = 0; role < (kn.lanes == 2 ? 3u : 2u); ++role) {
                for (uint32_t d = 0; d < 4; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        const auto eth = eth_of(at, ch, d, l);
                        if (!eth) {
                            continue;
                        }
                        for (uint32_t k = 0; k < (role == 1 ? K : 1u); ++k) {
                            const auto c = nearest_free(dev, *eth, tk, {});
                            TT_FATAL(c.has_value(), "sparse_kv_dispatch v3: too few grid cores for the port cores");
                            tk.insert(key_of(*c));
                            if (at == coord) {
                                role_cores[role].insert(key_of(*c));
                            }
                            (role == 0 ? ch.tx[d][l] : role == 1 ? ch.w[d][l][k] : ch.hlp[d][l]) = *c;
                        }
                    }
                }
            }
            const auto pl = choose_planners(tk);
            TT_FATAL(pl.has_value(), "sparse_kv_dispatch v3: too few cores for {} planners", P);
            ch.planners = *pl;
        }
    };
    // ---- PLACE=opt / optchip: every port role (TX(d, l) weight 2, its K workers and helper weight 1) costs its NoC 1
    // hops to the port's own Ethernet core (as nearest_free measures them); roles are assigned jointly (min-cost
    // assignment) instead of greedily one by one. Planner 0's core (cores.back()) is never a port core.
    const uint32_t n_roles_types = kn.lanes == 2 ? 3u : 2u;
    struct RoleRef {
        uint32_t d, l, k;
    };
    auto chip_roles = [&](const Chip& ch, uint32_t role) {  // this chip's roles of a type
        std::vector<RoleRef> v;
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                for (uint32_t k = 0; k < (role == 1 ? K : 1u); ++k) {
                    v.push_back({d, l, k});
                }
            }
        }
        return v;
    };
    constexpr int64_t kForbidden = 1'000'000;
    // hops[q][i]: core i's hops to port q = d * L + l's Ethernet core (absent ports: empty)
    // (PLDIR: rows 4 L.. are the workers' rows, Ethernet -> core; rows 0.. the port cores', core -> Ethernet)
    auto port_hops = [&](const MeshCoordinate& at, const Chip& ch) {
        std::vector<std::vector<int64_t>> h(kn.pldir ? 8 * L : 4 * L);
        auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                const auto eth = *eth_of(at, ch, d, kn.plswap && L == 2 ? l ^ 1 : l);
                const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                    *dev, eth, tt::tt_metal::NOC::NOC_1);
                auto& row = h[d * L + l];
                if (kn.pldir) {
                    namespace ttx = tt::tt_metal::experimental::Device;
                    auto& wrow = h[4 * L + d * L + l];
                    for (const auto& c : cores) {
                        if (reserve_back && c == cores.back()) {
                            row.push_back(kForbidden);
                            wrow.push_back(kForbidden);
                            continue;
                        }
                        const int64_t to_eth = (c == closest.logical_coord
                                                    ? 0
                                                    : ttx::get_worker_noc_hop_distance(
                                                          dev, c, closest.logical_coord, tt::tt_metal::NOC::NOC_1)) +
                                               closest.distance_in_noc_hops;
                        const int64_t from_eth = (c == closest.logical_coord
                                                      ? 0
                                                      : ttx::get_worker_noc_hop_distance(
                                                            dev, closest.logical_coord, c, tt::tt_metal::NOC::NOC_1)) +
                                                 closest.distance_in_noc_hops;
                        row.push_back(to_eth * to_eth);
                        wrow.push_back(from_eth * from_eth);
                    }
                    continue;
                }
                for (const auto& c : cores) {
                    if (kn.plsym && !(reserve_back && c == cores.back())) {
                        namespace ttx = tt::tt_metal::experimental::Device;
                        uint32_t best = 0;
                        if (c != closest.logical_coord) {
                            best = std::min(
                                {ttx::get_worker_noc_hop_distance(
                                     dev, c, closest.logical_coord, tt::tt_metal::NOC::NOC_1),
                                 ttx::get_worker_noc_hop_distance(
                                     dev, c, closest.logical_coord, tt::tt_metal::NOC::NOC_0),
                                 ttx::get_worker_noc_hop_distance(
                                     dev, closest.logical_coord, c, tt::tt_metal::NOC::NOC_1),
                                 ttx::get_worker_noc_hop_distance(
                                     dev, closest.logical_coord, c, tt::tt_metal::NOC::NOC_0)});
                        }
                        row.push_back(static_cast<int64_t>(best + closest.distance_in_noc_hops));
                        continue;
                    }
                    row.push_back(
                        reserve_back && c == cores.back()
                            ? kForbidden
                            : static_cast<int64_t>(
                                  (c == closest.logical_coord
                                       ? 0u
                                       : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                             dev, c, closest.logical_coord, tt::tt_metal::NOC::NOC_1)) +
                                  closest.distance_in_noc_hops));
                }
            }
        }
        return h;
    };
    auto role_weight = [](uint32_t role) -> int64_t { return role == 0 ? 2 : 1; };
    auto set_role = [&](Chip& ch, uint32_t role, const RoleRef& r, const CoreCoord& c) {
        (role == 0 ? ch.tx[r.d][r.l] : role == 1 ? ch.w[r.d][r.l][r.k] : ch.hlp[r.d][r.l]) = c;
    };
    // a chip's roles of one type onto the given core indices: min-cost; returns the cost (and places them when asked)
    auto assign_type = [&](Chip* ch,
                           const Chip& chip,
                           const std::vector<std::vector<int64_t>>& hop,
                           uint32_t role,
                           const std::vector<uint32_t>& on) -> int64_t {
        const auto roles = chip_roles(chip, role);
        if (roles.empty()) {
            return 0;
        }
        if (roles.size() > on.size()) {
            return kForbidden * 1000;
        }
        std::vector<std::vector<int64_t>> a(roles.size(), std::vector<int64_t>(on.size()));
        for (size_t r = 0; r < roles.size(); ++r) {
            for (size_t j = 0; j < on.size(); ++j) {
                a[r][j] =
                    role_weight(role) * hop[(kn.pldir && role != 0 ? 4 * L : 0) + roles[r].d * L + roles[r].l][on[j]];
            }
        }
        int64_t total = 0;
        const auto col = min_cost_assignment(a, &total);
        if (ch != nullptr) {
            for (size_t r = 0; r < roles.size(); ++r) {
                set_role(*ch, role, roles[r], cores[on[col[r]]]);
            }
        }
        return total;
    };
    // per chip (own programs): all of the chip's port roles at once over the grid's cores, planners on the rest
    // PLACE=group (K=2, per-chip programs): a port and its 2 workers as one group of 3 cores in the grid's top 2 rows,
    // groups never interleaved: each block of 3 columns c0..c2 holds 2 slots, port (c0, y0) with workers (c0, y0 + 1)
    // and (c1, y0), and port (c2, y0) with workers (c2, y0 + 1) and (c1, y0 + 1). A chip's ports take the slots by
    // min-cost assignment (each core's NoC 1 hops to the port's Ethernet core, the port core x2).
    auto place_group_own = [&]() {
        TT_FATAL(K == 2 && kn.lanes == 1, "sparse_kv_dispatch v3: PLACE=group needs K=2, LANES=1");
        size_t x0 = std::numeric_limits<size_t>::max(), x1 = 0, y0 = std::numeric_limits<size_t>::max();
        std::map<CoreKey, uint32_t> index_of;
        for (uint32_t i = 0; i < cores.size(); ++i) {
            x0 = std::min(x0, cores[i].x);
            x1 = std::max(x1, cores[i].x);
            y0 = std::min(y0, cores[i].y);
            index_of[key_of(cores[i])] = i;
        }
        struct Slot {
            CoreCoord port, w0, w1;
        };
        std::vector<Slot> slots;
        for (size_t c0 = x0; c0 + 2 <= x1; c0 += 3) {
            slots.push_back({CoreCoord(c0, y0), CoreCoord(c0, y0 + 1), CoreCoord(c0 + 1, y0)});
            slots.push_back({CoreCoord(c0 + 2, y0), CoreCoord(c0 + 2, y0 + 1), CoreCoord(c0 + 1, y0 + 1)});
        }
        for (const auto& sl : slots) {
            for (const auto& c : {sl.port, sl.w0, sl.w1}) {
                TT_FATAL(
                    index_of.contains(key_of(c)), "sparse_kv_dispatch v3: PLACE=group: core {} not in the grid", c);
            }
        }
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        for (const auto& at : mesh_coords) {
            Chip& ch = placed[{at[0], at[1]}];
            ch.dir = dirs_of(at);
            const auto hop = port_hops(at, ch);
            std::vector<std::pair<uint32_t, uint32_t>> ports;  // (d, l)
            for (uint32_t d = 0; d < 4; ++d) {
                for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                    ports.emplace_back(d, l);
                }
            }
            TT_FATAL(
                ports.size() <= slots.size(),
                "sparse_kv_dispatch v3: PLACE=group: {} ports, {} slots",
                ports.size(),
                slots.size());
            std::vector<std::vector<int64_t>> a(ports.size(), std::vector<int64_t>(slots.size()));
            for (size_t i = 0; i < ports.size(); ++i) {
                const auto& h = hop[ports[i].first * L + ports[i].second];
                for (size_t j = 0; j < slots.size(); ++j) {
                    a[i][j] = 2 * h[index_of[key_of(slots[j].port)]] + h[index_of[key_of(slots[j].w0)]] +
                              h[index_of[key_of(slots[j].w1)]];
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            for (size_t i = 0; i < ports.size(); ++i) {
                const auto [d, l] = ports[i];
                const Slot& sl = slots[col[i]];
                ch.tx[d][l] = sl.port;
                ch.w[d][l][0] = sl.w0;
                ch.w[d][l][1] = sl.w1;
                if (at == coord) {
                    role_cores[0].insert(key_of(sl.port));
                    role_cores[1].insert(key_of(sl.w0));
                    role_cores[1].insert(key_of(sl.w1));
                }
            }
            std::set<CoreKey> tk;
            for (const auto& [x, y] : role_cores[0]) {
                tk.insert({x, y});
            }
            const auto pl = choose_planners(tk);
            TT_FATAL(pl.has_value(), "sparse_kv_dispatch v3: too few cores for {} planners", P);
            ch.planners = *pl;
        }
    };
    auto place_own_opt = [&]() {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        for (const auto& at : mesh_coords) {
            Chip& ch = placed[{at[0], at[1]}];
            ch.dir = dirs_of(at);
            const auto hop = port_hops(at, ch);
            std::vector<std::pair<uint32_t, RoleRef>> roles;
            // PLACE=hbag (as high_bw_all_gather): the port cores first, greedily, each the free core fewest NoC 1 hops
            // from its link's Ethernet core's closest worker; then the other roles min-cost on the rest
            std::set<uint32_t> greedy_taken;
            if (kn.place == 4) {
                for (const auto& r : chip_roles(ch, 0)) {
                    const auto& row = hop[r.d * L + r.l];
                    uint32_t best = 0;
                    int64_t best_h = std::numeric_limits<int64_t>::max();
                    for (uint32_t j = 0; j < cores.size(); ++j) {
                        if (!greedy_taken.contains(j) && row[j] < best_h) {
                            best_h = row[j];
                            best = j;
                        }
                    }
                    greedy_taken.insert(best);
                    set_role(ch, 0, r, cores[best]);
                    if (at == coord) {
                        role_cores[0].insert(key_of(cores[best]));
                    }
                }
            }
            for (uint32_t role = kn.place == 4 ? 1 : 0; role < n_roles_types; ++role) {
                for (const auto& r : chip_roles(ch, role)) {
                    roles.emplace_back(role, r);
                }
            }
            TT_FATAL(
                roles.size() + P_cores <= cores.size(), "sparse_kv_dispatch v3: too few grid cores for the port cores");
            std::vector<std::vector<int64_t>> a(roles.size(), std::vector<int64_t>(cores.size()));
            for (size_t r = 0; r < roles.size(); ++r) {
                for (size_t j = 0; j < cores.size(); ++j) {
                    const auto& [role, rr] = roles[r];
                    a[r][j] = greedy_taken.contains(j)
                                  ? kForbidden
                                  : role_weight(role) * hop[(kn.pldir && role != 0 ? 4 * L : 0) + rr.d * L + rr.l][j];
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            std::set<CoreKey> tk;
            for (const auto j : greedy_taken) {
                tk.insert(key_of(cores[j]));
            }
            for (size_t r = 0; r < roles.size(); ++r) {
                const auto& [role, rr] = roles[r];
                set_role(ch, role, rr, cores[col[r]]);
                tk.insert(key_of(cores[col[r]]));
                if (at == coord) {
                    role_cores[role].insert(key_of(cores[col[r]]));
                }
            }
            const auto pl = choose_planners(tk);
            TT_FATAL(pl.has_value(), "sparse_kv_dispatch v3: too few cores for {} planners", P);
            ch.planners = *pl;
        }
    };
    // one program for the mesh: a role label per core (TX, worker, helper or none), the same on every chip; each chip
    // assigns its roles of a type to that type's cores (min-cost). The labels start from the chip with the most ports'
    // own optimum and improve by pairwise swaps while the hops summed over the chips fall. False: does not fit.
    auto place_union_opt = [&]() -> bool {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        std::vector<Chip> chips;
        std::vector<std::vector<std::vector<int64_t>>> hops;
        for (const auto& at : mesh_coords) {
            Chip ch;
            ch.dir = dirs_of(at);
            hops.push_back(port_hops(at, ch));
            chips.push_back(ch);
        }
        std::array<uint32_t, 3> need{};
        size_t richest = 0;
        for (size_t c = 0; c < chips.size(); ++c) {
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                need[role] = std::max<uint32_t>(need[role], chip_roles(chips[c], role).size());
            }
            if (chip_roles(chips[c], 0).size() > chip_roles(chips[richest], 0).size()) {
                richest = c;
            }
        }
        const uint32_t n_port = need[0] + need[1] + need[2];
        if (n_port + P_cores + (t.plan_indices.has_value() ? 1u : 0u) > cores.size()) {  // (+ the fused plan's spare)
            return false;
        }
        // initial labels: the richest chip's own optimum over all roles (3: no port role)
        std::vector<uint32_t> label(cores.size(), 3);
        {
            std::vector<std::pair<uint32_t, uint32_t>> slots;  // (role, port q) per needed role slot
            std::vector<std::vector<int64_t>> a;
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                const auto roles = chip_roles(chips[richest], role);
                for (const auto& r : roles) {
                    std::vector<int64_t> row(cores.size());
                    for (size_t j = 0; j < cores.size(); ++j) {
                        row[j] =
                            role_weight(role) * hops[richest][(kn.pldir && role != 0 ? 4 * L : 0) + r.d * L + r.l][j];
                    }
                    a.push_back(row);
                    slots.emplace_back(role, 0);
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            for (size_t r = 0; r < col.size(); ++r) {
                label[col[r]] = slots[r].first;
            }
        }
        // cost cache per (chip, type)
        auto on_type = [&](uint32_t role) {
            std::vector<uint32_t> on;
            for (uint32_t j = 0; j < cores.size(); ++j) {
                if (label[j] == role) {
                    on.push_back(j);
                }
            }
            return on;
        };
        auto type_cost = [&](uint32_t role) {
            const auto on = on_type(role);
            int64_t t = 0;
            for (size_t c = 0; c < chips.size(); ++c) {
                t += assign_type(nullptr, chips[c], hops[c], role, on);
            }
            return t;
        };
        std::array<int64_t, 4> cost{};
        for (uint32_t role = 0; role < n_roles_types; ++role) {
            cost[role] = type_cost(role);
        }
        auto total = [&]() { return cost[0] + cost[1] + cost[2]; };
        const int64_t start = total();
        // swap candidates (a large grid: a few seconds otherwise): the labelled cores and the 2 x (port roles) cores
        // nearest any chip's Ethernet cores; never cores.back() (planner 0)
        std::vector<uint32_t> cand;
        {
            std::vector<std::pair<int64_t, uint32_t>> near;
            for (uint32_t j = 0; j + (reserve_back ? 1 : 0) < cores.size(); ++j) {
                int64_t best = kForbidden;
                for (const auto& chip_hops : hops) {
                    for (const auto& row : chip_hops) {
                        if (!row.empty()) {
                            best = std::min(best, row[j]);
                        }
                    }
                }
                near.emplace_back(best, j);
            }
            std::sort(near.begin(), near.end());
            std::set<uint32_t> keep;
            for (uint32_t j = 0; j + (reserve_back ? 1 : 0) < cores.size(); ++j) {
                if (label[j] < 3) {
                    keep.insert(j);
                }
            }
            for (size_t r = 0; r < near.size() && r < 2 * n_port; ++r) {
                keep.insert(near[r].second);
            }
            cand.assign(keep.begin(), keep.end());
        }
        for (uint32_t pass = 0; pass < 8; ++pass) {
            bool better = false;
            for (uint32_t ii = 0; ii < cand.size(); ++ii) {
                for (uint32_t jj = ii + 1; jj < cand.size(); ++jj) {
                    const uint32_t i = cand[ii], j = cand[jj];
                    if (label[i] == label[j]) {
                        continue;
                    }
                    const uint32_t ri = label[i], rj = label[j];
                    std::swap(label[i], label[j]);
                    const int64_t ci = ri < 3 ? type_cost(ri) : 0, cj = rj < 3 ? type_cost(rj) : 0;
                    const int64_t before = (ri < 3 ? cost[ri] : 0) + (rj < 3 ? cost[rj] : 0);
                    if (ci + cj < before) {
                        if (ri < 3) {
                            cost[ri] = ci;
                        }
                        if (rj < 3) {
                            cost[rj] = cj;
                        }
                        better = true;
                    } else {
                        std::swap(label[i], label[j]);
                    }
                }
            }
            if (!better) {
                break;
            }
        }
        size_t c = 0;
        std::set<CoreKey> used;
        for (const auto& at : mesh_coords) {
            Chip ch = chips[c];
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                assign_type(&ch, chips[c], hops[c], role, on_type(role));
            }
            ++c;
            placed[{at[0], at[1]}] = ch;
        }
        for (uint32_t j = 0; j < cores.size(); ++j) {
            if (label[j] < 3) {
                role_cores[label[j]].insert(key_of(cores[j]));
                used.insert(key_of(cores[j]));
            }
        }
        const auto pl = choose_planners(used);
        if (!pl) {
            return false;
        }
        for (auto& [_, ch] : placed) {
            ch.planners = *pl;
        }
        log_info(
            tt::LogOp,
            "sparse_kv_dispatch PLACE=opt union: weighted hops over {} chips {} -> {} (TX x2)",
            chips.size(),
            start,
            total());
        return true;
    };
    // Placement walks the fabric of every chip (directions, Ethernet cores, NoC hops): computed once per mesh, grid and
    // geometry, and reused by every chip's descriptor and every later program build (the fabric cannot change while a
    // mesh is open; a mesh reopened with another fabric config gets another key).
    struct PlacementMemo {
        std::map<std::pair<uint32_t, uint32_t>, Chip> placed;
        std::array<std::set<CoreKey>, 3> role_cores;
        bool per_chip = true;
    };
    static std::map<std::string, PlacementMemo> placement_memo;
    const std::string memo_key = fmt::format(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),
        mesh_device->id(),
        L,
        static_cast<uint32_t>(tt::tt_fabric::GetFabricConfig()),
        p.core_grid.str(),
        P,
        kn.ppc,
        kn.place,
        kn.ponw * 16 + kn.plswap + 4 * kn.plsym + 8 * kn.pldir,
        K,
        kn.lanes,
        g_own_placement ? "own" : "union",
        t.plan_indices.has_value() ? "fused" : "plain");  // (the fused plan's spare core decides the union's fit)
    bool per_chip = true;
    if (auto it = placement_memo.find(memo_key); it != placement_memo.end()) {
        placed = it->second.placed;
        role_cores = it->second.role_cores;
        per_chip = it->second.per_chip;
    } else {
        if (g_own_placement) {
            if (kn.place == 3) {
                place_group_own();
            } else if (kn.place == 4) {
                place_own_opt();  // (hbag: ports greedy first)
            } else if (kn.place != 0) {
                place_own_opt();
            } else {
                place_own();
            }
        } else if (kn.place != 0 && place_union_opt()) {
            per_chip =
                kn.place == 1;  // (optchip, group, hbag: the mesh factory rebuilds this range as per-chip programs)
        } else {
            per_chip = place_per_chip();
            if (!per_chip) {
                place_uniform();  // (kept with single_program; else the mesh factory rebuilds this range as per-chip
                                  // programs)
            }
        }
        placement_memo[memo_key] = PlacementMemo{placed, role_cores, per_chip};
    }
    if (g_own_placement) {  // this chip's own cores (the memo holds every chip's placement)
        for (auto& r : role_cores) {
            r.clear();
        }
        const Chip& ch = placed.at({coord[0], coord[1]});
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                role_cores[0].insert(key_of(ch.tx[d][l]));
                for (uint32_t k = 0; k < K; ++k) {
                    role_cores[1].insert(key_of(ch.w[d][l][k]));
                }
                if (kn.lanes == 2) {
                    role_cores[2].insert(key_of(ch.hlp[d][l]));
                }
            }
        }
    }
    if (!per_chip) {
        g_union_fits = false;
    }
    log_debug(
        tt::LogOp,
        "sparse_kv_dispatch placement on {} cores, {} planners: per-chip {} (TX {} / workers {} / helpers {} cores "
        "over "
        "the chips)",
        cores.size(),
        P,
        g_own_placement ? "own (per-chip program)" : (per_chip ? "fits" : "does not fit"),
        role_cores[0].size(),
        role_cores[1].size(),
        role_cores[2].size());
    auto place = [&](const MeshCoordinate& at) -> const Chip& { return placed.at({at[0], at[1]}); };
    const Chip& mine = place(coord);
    // the planners' cores, planner i on [i] (PPC=2: each core twice); PONW: the first P worker cores of the program
    // (the role's cores over the chips: the same on every chip), each worker core's NCRISC
    std::vector<CoreCoord> chip_planners = mine.planners;
    if (kn.ponw) {
        chip_planners.clear();
        for (const auto& [x, y] : role_cores[1]) {
            if (chip_planners.size() < P) {
                chip_planners.emplace_back(x, y);
            }
        }
        TT_FATAL(
            chip_planners.size() == P,
            "sparse_kv_dispatch v3: PONW=1 needs a worker core a planner ({} planners, {} worker cores)",
            P,
            role_cores[1].size());
        if (g_own_placement) {
            // (per-chip programs) planner 0 is the inbox and barrier core, which other chips' TX cores address by its
            // coordinates on their own chip: it must be the same core on every chip, so a worker core of every chip
            std::set<CoreKey> common;
            bool first = true;
            for (const auto& [_, ch] : placed) {
                std::set<CoreKey> ws;
                for (uint32_t d = 0; d < 4; ++d) {
                    for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                        for (uint32_t k = 0; k < K; ++k) {
                            ws.insert(key_of(ch.w[d][l][k]));
                        }
                    }
                }
                if (first) {
                    common = ws;
                    first = false;
                } else {
                    std::set<CoreKey> both;
                    for (const auto& c : common) {
                        if (ws.contains(c)) {
                            both.insert(c);
                        }
                    }
                    common = both;
                }
            }
            TT_FATAL(
                !common.empty(),
                "sparse_kv_dispatch v3: PONW with per-chip placement: no worker core common to every chip for planner "
                "0");
            const CoreCoord p0(common.begin()->first, common.begin()->second);
            auto it = std::find(chip_planners.begin(), chip_planners.end(), p0);
            TT_FATAL(it != chip_planners.end(), "sparse_kv_dispatch v3: planner 0's core is not this chip's worker");
            std::iter_swap(chip_planners.begin(), it);
        }
    }
    auto virt = [&](const CoreCoord& c) { return mesh_device->worker_core_from_logical_core(c); };
    if (std::getenv("KVD_PLACEMENT_LOG") != nullptr) {  // SCRATCH: each port's cores against its Ethernet core
        auto* dev = tt::tt_metal::internal::get_device(*mesh_device, coord);
        uint32_t sum_tx = 0, sum_w = 0, sum_h = 0, max_tx = 0, max_w = 0;
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && mine.dir[d]; ++l) {
                const auto eth = eth_of(coord, mine, d, l);
                const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                    *dev, *eth, tt::tt_metal::NOC::NOC_1);
                auto hops = [&](const CoreCoord& c) {  // NOC1 hops Ethernet core -> c (as placement measures them)
                    return (c == closest.logical_coord
                                ? 0u
                                : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                      dev, c, closest.logical_coord, tt::tt_metal::NOC::NOC_1)) +
                           closest.distance_in_noc_hops;
                };
                std::string ws;
                for (uint32_t k = 0; k < K; ++k) {
                    ws += fmt::format(" w{} {} ({})", k, mine.w[d][l][k], hops(mine.w[d][l][k]));
                    sum_w += hops(mine.w[d][l][k]);
                    max_w = std::max(max_w, hops(mine.w[d][l][k]));
                }
                sum_tx += hops(mine.tx[d][l]);
                max_tx = std::max(max_tx, hops(mine.tx[d][l]));
                if (kn.lanes == 2) {
                    sum_h += hops(mine.hlp[d][l]);
                }
                log_info(
                    tt::LogOp,
                    "KVDPL grid {} chip {} d{} l{}: eth {} closest worker {} ({} hops) | tx {} ({} hops){}",
                    p.core_grid.str(),
                    coord,
                    d,
                    l,
                    *eth,
                    closest.logical_coord,
                    closest.distance_in_noc_hops,
                    mine.tx[d][l],
                    hops(mine.tx[d][l]),
                    ws);
            }
        }
        log_info(
            tt::LogOp,
            "KVDPLS grid {} chip {} place {} {}: hops TX sum {} max {} | workers sum {} max {} | helpers sum {}",
            p.core_grid.str(),
            coord,
            kn.place,
            g_own_placement ? "own" : (per_chip ? "union" : "uniform"),
            sum_tx,
            max_tx,
            sum_w,
            max_w,
            sum_h);
    }

    if (std::getenv("KVD_PLACEMENT_LOG") != nullptr) {  // SCRATCH: this chip's role per core, for the layout figure
        std::string m;
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && mine.dir[d]; ++l) {
                m += fmt::format(" T{}{}:{},{}", d, l, mine.tx[d][l].x, mine.tx[d][l].y);
                if (kn.lanes == 2) {
                    m += fmt::format(" H{}{}:{},{}", d, l, mine.hlp[d][l].x, mine.hlp[d][l].y);
                }
                for (uint32_t k = 0; k < K; ++k) {
                    m += fmt::format(" W{}{}{}:{},{}", d, l, k, mine.w[d][l][k].x, mine.w[d][l][k].y);
                }
                const auto eth = eth_of(coord, mine, d, l);
                m += fmt::format(" E{}{}:{},{}", d, l, eth->x, eth->y);
            }
        }
        for (const auto& c : chip_planners) {
            m += fmt::format(" P:{},{}", c.x, c.y);
        }
        for (uint32_t r = 0; r < 3; ++r) {
            for (const auto& [x, y] : role_cores[r]) {
                m += fmt::format(" U{}:{},{}", r, x, y);
            }
        }
        log_info(tt::LogOp, "KVDMAP grid {} chip {} K {} lanes {} roles{}", p.core_grid.str(), coord, K, kn.lanes, m);
    }

    // every role's cores over the chips (the program runs each role's kernel on all of them), then the planners
    auto sorted_cores = [](const std::set<CoreKey>& keys) {
        std::vector<CoreCoord> v;
        for (const auto& [x, y] : keys) {
            v.emplace_back(x, y);
        }
        return v;
    };
    std::vector<CoreCoord> tx_cores = sorted_cores(role_cores[0]), w_cores = sorted_cores(role_cores[1]),
                           hlp_cores = sorted_cores(role_cores[2]), all_cores;
    all_cores = tx_cores;
    all_cores.insert(all_cores.end(), w_cores.begin(), w_cores.end());
    all_cores.insert(all_cores.end(), hlp_cores.begin(), hlp_cores.end());
    std::vector<CoreCoord> planner_cores;  // (unique: PPC=2 lists each planner core twice in chip_planners)
    for (uint32_t i = 0; i < P; i += kn.ppc) {
        planner_cores.push_back(chip_planners[i]);
    }
    if (!kn.ponw) {  // (PONW: the planners' cores are worker cores, already in)
        all_cores.insert(all_cores.end(), planner_cores.begin(), planner_cores.end());
    }
    const auto tx_range = to_range_set(tx_cores);
    const auto w_range = to_range_set(w_cores);
    auto send_cores = tx_cores;
    send_cores.insert(send_cores.end(), hlp_cores.begin(), hlp_cores.end());
    const auto send_range = to_range_set(send_cores);  // TX and helpers: ring buffers at the same address
    const auto planner_range = to_range_set(planner_cores);
    const auto all_range = to_range_set(all_cores);
    const uint32_t n_cores = static_cast<uint32_t>(all_cores.size());

    // geometry
    const uint32_t row_bytes = t.input_tensor.buffer()->aligned_page_size();
    const auto max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    uint32_t B = 0;
    while (kvd::slot_rows_offset(B + 1) + (B + 1) * row_bytes <= max_payload) {
        ++B;
    }
    if (p.rows_per_packet) {
        B = std::min(B, p.rows_per_packet);
    }
    TT_FATAL(B >= 1, "sparse_kv_dispatch v3: a {} B row does not fit the {} B payload", row_bytes, max_payload);
    uint32_t sbytes = kvd::slot_bytes(B, row_bytes);  // (the L1 fit below may take fewer rows a packet)
    // compact landing (a rank table given): rows land at compact_page(run_base[owner], rank) (sparse_push_plan)
    const bool compact = t.rank_table.has_value();
    const uint32_t rank_page_words = std::max(2u * p.stripe_chunk / 32u, 32u);
    const uint32_t rank_page_bytes = rank_page_words * 4;
    const uint32_t owner_slot_rows = t.output_tensor.padded_shape()[2] / N;
    const uint32_t inbox_slot = inbox_slot_bytes(p.max_rows, p.stripe_chunk, N);
    const uint32_t num_slots = t.input_tensor.padded_shape()[0];
    const uint32_t pages_per_slot = t.input_tensor.buffer()->num_pages() / num_slots;
    const bool has_batch = t.batch_index_tensor.has_value();
    const uint32_t owner_blocks = tt::div_up(p.max_rows / p.stripe_chunk, N);

    // CBs: ctrl, stage and pool on every core, first and in this order (the same L1 address on every core of every
    // chip: remote cores address them); then each role's own.
    // the reader ring's depth (kvd3_common.hpp kRing: 8, or KVD_ABL=RING=n), for the send CB
    // (from the same parsed defines the kernels compile with; one RING at most, canonical decimal, so the host and the
    // kernel's KVD_ABL_RING literal cannot read it differently)
    uint32_t ring_depth = 8;
    tt::tt_metal::KernelDescriptor::Defines abl_defs;  // parsed once: sizing here and the kernels' defines below
    add_abl_defines(abl_defs);
    {
        // Stamped arrivals (KVD_SEQ, kvd3_common.hpp): packets land without the router's per-packet write flush,
        // which serialises every link at ~0.25 us a packet (K3.1 1M, 7168 B: 1051 -> 838 us). The stamp sits in row
        // padding, so it needs 16 B of it; else, or with KVD_ABL=NOSEQ, packets flush as before (PIGGY,
        // BATCH_ARRIVE and NO_STATEFUL keep their own arrival path; NOFLUSH_ARRIVE drops both: timing only).
        // (both tensors: the stamp also reaches the output's rows, in their padding)
        const uint32_t logical = std::max(
            t.input_tensor.logical_shape()[-1] * t.input_tensor.element_size(),
            t.output_tensor.logical_shape()[-1] * t.output_tensor.element_size());
        // A packet must be one NoC burst (Blackhole: 256 x 64 B, noc_parameters.h): the router's local write is then a
        // single NoC packet, and we rely on its flits landing in order, so the trailer stamp is written last. Blackhole
        // only (Wormhole's burst is 8 KB).
        constexpr uint32_t kMaxNocBurstBlackhole = 16384;
        bool seq = t.input_tensor.device()->arch() == tt::ARCH::BLACKHOLE && max_payload <= kMaxNocBurstBlackhole &&
                   row_bytes >= logical + 16 && t.output_tensor.buffer()->aligned_page_size() == row_bytes;
        for (const auto& [name, value] : abl_defs) {
            if (name == "KVD_ABL_NOSEQ" || name == "KVD_ABL_PIGGY" || name == "KVD_ABL_BATCH_ARRIVE" ||
                name == "KVD_ABL_NOFLUSH_ARRIVE" || name == "KVD_ABL_NO_STATEFUL") {
                seq = false;
            }
        }
        if (seq) {
            abl_defs.emplace_back("KVD_SEQ", "1");
        }
    }
    // KVD_ABL=PSPLIT=S: the planners' units are 1/S of a 2-word group, so a planner reads up to S/2 x the lines
    uint32_t psplit = 1, pdeal = 2;
    for (const auto& [name, value] : abl_defs) {
        const bool num = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
        if (name == "KVD_ABL_PSPLIT" || name == "KVD_ABL_HSPLIT" || name == "KVD_ABL_PDEAL") {
            TT_FATAL(
                num && value.size() <= 2, "sparse_kv_dispatch v3: KVD_ABL {}={} must be a small decimal", name, value);
            const uint32_t v = static_cast<uint32_t>(std::stoul(value));
            TT_FATAL(
                (name == "KVD_ABL_PSPLIT" ? v <= 32 : v >= 1 && v <= 32) && (v == 0 || 32 % v == 0),
                "sparse_kv_dispatch v3: KVD_ABL {}={} must divide 32",
                name,
                value);
            if (name == "KVD_ABL_PSPLIT") {
                psplit = std::max(v, 1u);
            } else if (name == "KVD_ABL_PDEAL") {
                pdeal = v;
            }
        }
        if (name == "KVD_ABL_TX_DELAY" || name == "KVD_ABL_P_DELAY") {
            TT_FATAL(
                num && value.size() <= 9, "sparse_kv_dispatch v3: KVD_ABL {}={} must be < 1e9 cycles", name, value);
        }
    }
    const uint32_t psplit_lines = std::max(1u, psplit / std::min(pdeal, psplit));
    // The planner's line sets (one a dealt unit; kvd3_planner.cpp): the whole groups' share, times PSPLIT / 2, plus
    // 4 for the adaptive cold split (at most ~2 units a planner) and the split hot groups. The kernel splits only
    // within this.
    const uint32_t planner_units = tt::div_up(owner_blocks * (p.stripe_chunk / 32) * psplit_lines, p.planners) + 4;
    {
        uint32_t rings_seen = 0;
        for (const auto& [name, value] : abl_defs) {
            if (name == "KVD_ABL_RING") {
                TT_FATAL(++rings_seen == 1, "sparse_kv_dispatch v3: KVD_ABL sets RING more than once");
                TT_FATAL(
                    !value.empty() && value[0] >= '1' && value[0] <= '9',
                    "sparse_kv_dispatch v3: KVD_ABL RING={} must be a decimal without leading zeros or sign",
                    value);
                size_t used = 0;
                unsigned long v = 0;
                try {
                    v = std::stoul(value, &used, 10);
                } catch (const std::exception&) {
                    used = 0;
                }
                TT_FATAL(
                    used == value.size() && v >= 1 && v <= kvd3::kMaxRing,
                    "sparse_kv_dispatch v3: KVD_ABL RING={} must be a decimal 1..{}",
                    value,
                    kvd3::kMaxRing);
                ring_depth = static_cast<uint32_t>(v);
            }
        }
    }
    constexpr uint32_t kCtrl = 0, kStage = 1, kPool = 2, kSend = 3, kInbox = 4, kRow = 5, kRank = 6, kRec = 7;
    // PPC=2: the NCRISC planner's own inbox, row and record CBs, and its scratch (the BRISC's is in the control block)
    constexpr uint32_t kInbox2 = 8, kRow2 = 9, kRec2 = 10, kPscr2 = 11;
    constexpr uint32_t kPscrBytes = 4 * kvd3::kCtrlWords - 1024;  // (control words 256.. as kvd3_planner.cpp's)
    // the stage CB: the workers' 4 G stage slots, or the planners' 4 kMaxLinks ports of pstage (PPC=2: twice)
    // (PONW: the workers' slots, then the planner's 4 kMaxLinks ports at KVD3_PONW_STAGE_OFF)
    // the workers' staging slots a port (kvd3_common.hpp stage_depth: KVD_ABL=STAGE1 / STAGE_HI per-class depths)
    uint32_t st1 = 0, sthi = 0;
    for (const auto& [name, value] : abl_defs) {
        if (name == "KVD_ABL_STAGE1" || name == "KVD_ABL_STAGE_HI") {
            const bool num =
                !value.empty() && value.size() <= 2 && value.find_first_not_of("0123456789") == std::string::npos;
            TT_FATAL(
                num && std::stoul(value) >= 1 && std::stoul(value) <= 16, "KVD_ABL {}={} must be 1..16", name, value);
            (name == "KVD_ABL_STAGE1" ? st1 : sthi) = static_cast<uint32_t>(std::stoul(value));
        }
    }
    auto wstage = [&]() {
        uint32_t n = 0;
        for (uint32_t c = 0; c < G; ++c) {
            n += c == 1 && st1 != 0 ? st1 : (c >= 5 && sthi != 0 ? sthi : kn.stage);
        }
        return n;
    };
    auto stage_pages = [&]() {
        if (kn.ponw == 1) {
            return 4 * wstage();  // (the planner in the workers' class-0 slots)
        }
        if (kn.ptrisc && kn.fh) {
            return 4 * wstage() + kn.pstage;  // (first-hop dealing: a producer publishes to its own port only)
        }
        return kn.ponw ? 4 * wstage() + 4 * kvd::kMaxLinks * kn.pstage
                       : std::max(4 * wstage(), kn.ppc * 4 * kvd::kMaxLinks * kn.pstage);
    };
    // the routing record's L1 (replay): its header page, then a batch of 64 entries
    constexpr uint32_t kRecBytes = 4096 + 2 * 64 * 16;  // (recording: a 64-entry batch a stream)
    // (on the whole grid, not just this chip's cores: a CB's base is the L1 high-water mark of the cores it is on, and
    // the placed cores differ by chip; on the grid it is the same on every chip)
    const auto& grid_range = p.core_grid;
    // Fit the landing and staging CBs to the free L1, [allocator base, lowest live L1 buffer) as sparse_sdpa_msa
    // computes it: both scale with the classes G (more on lines and partial tori) and the slot size. Cheapest first
    // (GLM 1M real top-k, 8x4): pool depth to 2 (~4%), then fewer rows a packet, halving to 4 (8 rows: ~20% on the
    // full grid, faster on 40 cores), and staging depth last (1 is ~6x slower: TX and workers stop overlapping).
    {
        bool pool0 = false;
        for (const auto& [name, value] : abl_defs) {
            pool0 = pool0 || name == "KVD_ABL_POOL0";
        }
        const uint64_t align = 64;
        auto cb = [&](uint64_t bytes) { return tt::round_up(bytes, align); };
        const uint64_t l1_base = mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
        const uint64_t l1_end = l1_base + mesh_device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
        const uint64_t l1_top =
            std::min<uint64_t>(mesh_device->lowest_occupied_compute_l1_address().value_or(l1_end), l1_end);
        const uint64_t free_l1 = l1_top - l1_base;
        const uint64_t ctrl = cb(4 * kvd3::kCtrlWords);
        const uint64_t send = cb(
            std::max<uint64_t>(kvd3::send_cb_bytes(sbytes, ring_depth, kn.lanes), tt::round_up(max_payload, 64) + 64));
        const uint64_t inbox = cb(std::max(inbox_slot, N * 64 + planner_units * N * 64));
        // (the copy batch, plus KVD_ABL=PDEFER's deferred lists, counted always)
        const uint64_t rows =
            cb(static_cast<uint64_t>(std::max(row_bytes, 64u)) * 8 + 4 * kvd::kMaxLinks * 32 * 16 + row_bytes);
        auto need = [&]() {
            const uint64_t stage = cb(uint64_t{sbytes} * stage_pages());
            const uint64_t rank = compact ? cb(uint64_t{rank_page_bytes} * (3 + 2 * std::max(B, 8u))) : 0;
            const uint64_t rec = p.replay != 0 ? cb(kRecBytes + 64) : 0;  // (on the whole grid)
            // (WTRISC: the workers' plan CB, a plan a landing slot)
            const uint64_t wplan = kn.wtrisc ? cb(uint64_t{kvd3::plan_slot_bytes(B)} * G * kn.pool + 64 + 64 +
                                                  (kn.ptrisc ? kvd3::origin_bytes(P) : 0))
                                             : 0;
            const uint64_t port = ctrl + rank + rec + stage + cb(uint64_t{sbytes} * G * kn.pool) + send + wplan;
            // (PPC=2: the NCRISC planner's inbox, rows, record and scratch too)
            const uint64_t planner = ctrl + rank + rec + stage + kn.ppc * (inbox + rows + 64) +
                                     (kn.ppc == 2 ? rec + cb(kPscrBytes + 64) : 0);
            // (PONW: a worker core also holds its planner's inbox and rows; no planner cores. Worker and TX cores hold
            // different CBs past the pool: the plan CB, inbox and rows on one, the send ring on the other)
            const uint64_t pool_top = ctrl + rank + rec + stage + cb(uint64_t{sbytes} * G * kn.pool);
            return kn.ponw ? std::max(pool_top + send, pool_top + wplan + inbox + rows + 64) : std::max(port, planner);
        };
        const uint32_t pool_in = kn.pool, stage_in = kn.stage, b_in = B;
        while (!pool0 && need() > free_l1 && (kn.pool > 2 || B > 4 || kn.stage > 1)) {
            if (kn.pool > 2) {
                --kn.pool;
            } else if (B > 4) {
                B = (B + 1) / 2;
                sbytes = kvd::slot_bytes(B, row_bytes);
            } else {
                --kn.stage;
                kn.pstage = kn.ppc == 1 && !kn.ponw ? std::clamp<uint32_t>(G * kn.stage / kvd::kMaxLinks, 2u, 8u)
                                                    : (pstage_auto ? auto_pstage() : kn.pstage);
            }
        }
        if (kn.pool != pool_in || kn.stage != stage_in || B != b_in) {
            log_info(
                tt::LogOp,
                "sparse_kv_dispatch L1 fit: G {} stage {} pool {} pstage {} rows/packet {}: need {} B of {} B free (L1 "
                "base "
                "{}, top {})",
                G,
                kn.stage,
                kn.pool,
                kn.pstage,
                B,
                need(),
                free_l1,
                l1_base,
                l1_top);
        }
        if (std::getenv("KVD_PLACEMENT_LOG") != nullptr) {  // SCRATCH: the L1 budget a core
            const uint64_t stage = cb(uint64_t{sbytes} * stage_pages());
            const uint64_t rank = compact ? cb(uint64_t{rank_page_bytes} * (3 + 2 * std::max(B, 8u))) : 0;
            const uint64_t rec = p.replay != 0 ? cb(kRecBytes + 64) : 0;
            log_info(
                tt::LogOp,
                "KVDL1 ponw {} ppc {} G {} B {} slot {} B | ctrl {} rank {} rec {} stage {} ({} slots, pstage {}) pool "
                "{} "
                "({} slots) send {} | planner inbox {} rows {} | need {} of {} free",
                kn.ponw,
                kn.ppc,
                G,
                B,
                sbytes,
                ctrl,
                rank,
                rec,
                stage,
                stage_pages(),
                kn.pstage,
                cb(uint64_t{sbytes} * G * kn.pool),
                G * kn.pool,
                send,
                inbox,
                rows,
                need(),
                free_l1);
        }
        TT_FATAL(
            pool0 || need() <= free_l1,
            "sparse_kv_dispatch: {} classes do not fit L1 ({} B needed at stage 1, pool 2; {} B free): fewer planners "
            "or rows_per_packet",
            G,
            need(),
            free_l1);
    }
    add_cb(desc, grid_range, kCtrl, 4 * kvd3::kCtrlWords, 1);
    if (compact) {  // compact landing: the run bases (page 0), then the rank pages of a slot's (or copy batch's) rows
        add_cb(desc, grid_range, kRank, rank_page_bytes, 3 + 2 * std::max(B, 8u));  // (2 RISCs, + 64 B slack)
    }
    if (p.replay != 0) {  // (+ 64 B: the kernel aligns its base to 64)
        add_cb(desc, grid_range, kRec, 64, kRecBytes / 64 + 1);
    }
    add_cb(desc, grid_range, kStage, sbytes, stage_pages());
    uint32_t pool_pages = G * kn.pool;  // (KVD_ABL=POOL0=n: class 0 has n slots)
    for (const auto& [name, value] : abl_defs) {
        if (name == "KVD_ABL_POOL0") {
            // canonical decimal 1..32 (the kernels read the literal: no leading zero, which C++ reads as octal)
            const bool num = !value.empty() && value.size() <= 2 && value[0] != '0' &&
                             value.find_first_not_of("0123456789") == std::string::npos;
            TT_FATAL(num && std::stoul(value) <= 32, "KVD_ABL=POOL0 must be 1..32 in canonical decimal");
            pool_pages = G * kn.pool - kn.pool + std::stoul(value);
        }
    }
    // Landing pools on the port cores only: planners never land packets, and their L1 holds the inbox copy (which
    // grows as planners get fewer). The pools still start at the same address on every chip: kCtrl and kStage, the
    // only CBs below them, cover the whole grid.
    std::vector<CoreCoord> port_cores = tx_cores;
    port_cores.insert(port_cores.end(), w_cores.begin(), w_cores.end());
    port_cores.insert(port_cores.end(), hlp_cores.begin(), hlp_cores.end());
    add_cb(desc, to_range_set(port_cores), kPool, sbytes, pool_pages);
    constexpr uint32_t kWplan = 12;  // WTRISC: the TRISCs' plans, a landing slot each (worker cores)
    constexpr uint32_t kRq = 14;     // RTRISC: the TX reader's command queue (TX cores)
    if (kn.rtrisc) {
        add_cb(desc, tx_range, kRq, 64, tt::div_up(kvd3::rq_bytes(), 64u));
    }
    if (kn.wtrisc) {
        const uint32_t origin_off = tt::round_up(pool_pages * kvd3::plan_slot_bytes(B), 64u);
        add_cb(desc, w_range, kWplan, 64, tt::div_up(origin_off + (kn.ptrisc ? kvd3::origin_bytes(P) : 0u), 64u));
    }
    add_cb(
        desc,
        send_range,
        kSend,
        std::max(kvd3::send_cb_bytes(sbytes, ring_depth, kn.lanes), tt::round_up(max_payload, 64) + 64),
        1);  // the reader->writer ring, credits, descriptors
    add_cb(desc, planner_range, kInbox, std::max(inbox_slot, N * 64 + planner_units * N * 64), 1);
    {
        // the planner's copy batch (8 rows); KVD_ABL=PDEFER: then its deferred rows, 32 a port of 16 B
        uint32_t row_pages = 8;
        for (const auto& [name, value] : abl_defs) {
            if (name == "KVD_ABL_PDEFER") {
                row_pages += (4 * kvd::kMaxLinks * 32 * 16 + row_bytes - 1) / row_bytes;
            }
        }
        add_cb(desc, planner_range, kRow, std::max(row_bytes, 64u), row_pages);
        if (kn.ppc == 2) {  // the NCRISC planner's (planner cores only: no other core addresses them)
            add_cb(desc, planner_range, kInbox2, std::max(inbox_slot, N * 64 + planner_units * N * 64), 1);
            add_cb(desc, planner_range, kRow2, std::max(row_bytes, 64u), row_pages);
            if (p.replay != 0) {
                add_cb(desc, planner_range, kRec2, 64, kRecBytes / 64 + 1);
            }
            add_cb(desc, planner_range, kPscr2, 64, kPscrBytes / 64 + 1);
        }
    }
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = kSemGo, .core_type = tt::CoreType::WORKER, .core_ranges = planner_range, .initial_value = 0});
    constexpr uint32_t kSemGo2 = 6;  // PPC=2: the NCRISC planner's go
    if (kn.ppc == 2) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = kSemGo2, .core_type = tt::CoreType::WORKER, .core_ranges = planner_range, .initial_value = 0});
    }
    constexpr uint32_t kSemTxGo = 1, kSemFilled = 2, kSemDrained = 3, kSemRdone = 4;  // TX cores: writer <-> reader
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = kSemWgo, .core_type = tt::CoreType::WORKER, .core_ranges = w_range, .initial_value = 0});
    for (uint32_t id : {kSemTxGo, kSemFilled, kSemDrained, kSemRdone}) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = tx_range, .initial_value = 0});
    }

    // defines (as v2)
    tt::tt_metal::KernelDescriptor::Defines ring_defines = {
        {"KVD_XRING", join(ring_span_table(C, mesh.wrap_x))},
        {"KVD_YRING", join(ring_span_table(R, mesh.wrap_y))},
    };
    if (std::getenv("KVD_STATS") != nullptr) {
        ring_defines.emplace_back("KVD_STATS", "1");
    }
    ring_defines.insert(ring_defines.end(), abl_defs.begin(), abl_defs.end());
    // which rows of each requester this call sends (planners: kvd3_planner.cpp route_word)
    ring_defines.emplace_back("KVD_PART", std::to_string(p.part));
    ring_defines.emplace_back("KVD_SKIP_XCHG", p.skip_exchange ? "1" : "0");
    // owner o <-> physical (row-major) chip: kvd3_common.hpp owner_chip / chip_owner
    ring_defines.emplace_back("KVD_SP_AXIS", std::to_string(p.sp_axis));
    if (p.replay != 0) {  // (planners: kvd3_planner.cpp record / replay)
        ring_defines.emplace_back("KVD_REPLAY", std::to_string(p.replay));
        ring_defines.emplace_back("KVD_CB_REC", std::to_string(kRec));
    }
    ring_defines.emplace_back("KVD_ROWS", std::to_string(R));
    ring_defines.emplace_back("KVD_COLS", std::to_string(C));
    if (compact) {
        const auto shape = packet_shape(mesh_device, row_bytes);  // (the plan's compact layout: its packet shape)
        ring_defines.emplace_back("KVD_COMPACT", "1");
        ring_defines.emplace_back("KVD_PPP", std::to_string(shape.pages_per_packet));
        ring_defines.emplace_back("KVD_BANKS", std::to_string(shape.banks));
        ring_defines.emplace_back("KVD_RANK_PAGE_WORDS", std::to_string(rank_page_words));
        ring_defines.emplace_back("KVD_CB_RANK", std::to_string(kRank));
    }
    ring_defines.emplace_back("KVD3_RINGS", std::to_string(kn.lanes));  // (send CB layout: one ring per lane)
    ring_defines.emplace_back("KVD3_PLANNER_UNITS", std::to_string(planner_units));
    if (kn.rtrisc) {
        TT_FATAL(
            kn.lanes == 1 && !t.plan_indices.has_value(),
            "sparse_kv_dispatch v3: RTRISC=1 needs LANES=1, no fused plan");
        ring_defines.emplace_back("KVD3_RTRISC", "1");
        ring_defines.emplace_back("KVD3_CB_RQ", std::to_string(kRq));
    }
    if (kn.wtrisc) {
        ring_defines.emplace_back("KVD3_WTRISC", "1");
        ring_defines.emplace_back("KVD3_CB_WPLAN", std::to_string(kWplan));
        ring_defines.emplace_back("KVD3_WPLAN_SLOTS", std::to_string(pool_pages));
    }
    if (kn.ptrisc) {
        bool abl_deal = false;
        for (const auto& [name, value] : abl_defs) {
            abl_deal = abl_deal || name == "KVD_ABL_PSPLIT" || name == "KVD_ABL_HSPLIT" || name == "KVD_ABL_PDEAL" ||
                       name == "KVD_ABL_PFLUSH" || name == "KVD_ABL_PDEFER";
        }
        TT_FATAL(
            !compact && !abl_deal && P == w_cores.size() && (p.replay == 0 || (!kn.fh && 2 * P < 63)),
            "sparse_kv_dispatch v3: PTRISC=1 (first cut) needs no compact landing, no planner KVD_ABL knobs, a planner "
            "a worker core, and replay without FH ({} planners, {} worker cores)",
            P,
            w_cores.size());
        ring_defines.emplace_back("KVD3_PTRISC", "1");
        if (kn.fh) {
            TT_FATAL(P <= 32, "sparse_kv_dispatch v3: FH=1 with {} planners (32 at most)", P);
            ring_defines.emplace_back("KVD3_PT_FH", "1");
        }
        ring_defines.emplace_back(
            "KVD3_ORIGIN_OFF", std::to_string(tt::round_up(pool_pages * kvd3::plan_slot_bytes(B), 64u)));
        ring_defines.emplace_back("KVD3_PT_P", std::to_string(P));
        ring_defines.emplace_back("KVD3_PT_L", std::to_string(L));
        ring_defines.emplace_back("KVD3_PT_LANES3", std::to_string(kn.lanes));
        ring_defines.emplace_back("KVD3_PT_PSTAGE", std::to_string(kn.pstage));
        ring_defines.emplace_back("KVD3_PT_NCORES", std::to_string(n_cores));
        ring_defines.emplace_back("KVD3_PT_SEM_GO", std::to_string(kSemGo));
        ring_defines.emplace_back("KVD3_PT_INBOX_SLOT", std::to_string(inbox_slot));
        ring_defines.emplace_back("KVD3_PT_PAGES_PER_SLOT", std::to_string(pages_per_slot));
        ring_defines.emplace_back("KVD3_PT_HAS_BATCH", has_batch ? "1" : "0");
        ring_defines.emplace_back("KVD3_PT_NUM_SLOTS", std::to_string(num_slots));
        ring_defines.emplace_back("KVD3_PT_OWNER_BLOCKS", std::to_string(owner_blocks));
        ring_defines.emplace_back("KVD3_PT_CB_INBOX", std::to_string(kInbox));
        ring_defines.emplace_back("KVD3_PT_CB_ROW", std::to_string(kRow));
    }
    if (kn.ponw) {  // (every kernel: the TX readers address the planners' staging and freed words on worker cores)
        ring_defines.emplace_back("KVD3_PONW", "1");
        ring_defines.emplace_back("KVD3_PONW_STAGE_OFF", std::to_string(4 * wstage() * sbytes) + "u");
        if (kn.ponw == 1) {
            TT_FATAL(
                L * kn.pstage <= kn.stage,
                "sparse_kv_dispatch v3: PONW=1 stages in the workers' class-0 slots: links x PSTAGE ({} x {}) must be "
                "<= "
                "STAGE ({})",
                L,
                kn.pstage,
                kn.stage);
            ring_defines.emplace_back("KVD3_PONW_SHARE", "1");
            ring_defines.emplace_back("KVD3_PONW_G", std::to_string(G));
            ring_defines.emplace_back("KVD3_PONW_WSTAGE", std::to_string(kn.stage));
            ring_defines.emplace_back("KVD3_PONW_L", std::to_string(L));
            ring_defines.emplace_back("KVD3_PONW_PSTAGE", std::to_string(kn.pstage));
        }
    }
    if (kn.leaf != 0) {  // (kvd3_common.hpp KVD3=LEAF)
        const uint32_t lbytes = kvd::slot_bytes(kn.leafb, row_bytes);
        TT_FATAL(
            kn.wtrisc && kn.lanes == 1 && kn.ponw != 1 && !compact && (kn.leaf == 2 || kn.ptrisc) &&
                G + kn.wsplit <= kvd3::kMaxClasses && kn.wsplit * kn.leafst * lbytes <= kn.stage * sbytes,
            "sparse_kv_dispatch v3: LEAF={} needs WTRISC, LANES=1, PONW != 1, uncompacted output, PTRISC for LEAF=1, G "
            "+ "
            "WSPLIT <= {} and the leaf slots ({} x {} x {} B) in a port's class-0 staging ({} x {} B)",
            kn.leaf,
            kvd3::kMaxClasses,
            kn.wsplit,
            kn.leafst,
            lbytes,
            kn.stage,
            sbytes);
        ring_defines.emplace_back("KVD3_LEAF", std::to_string(kn.leaf));
        ring_defines.emplace_back("KVD3_LEAF_B", std::to_string(kn.leafb));
        ring_defines.emplace_back("KVD3_LEAF_STAGE", std::to_string(kn.leafst));
        ring_defines.emplace_back("KVD3_LEAF_MIN", std::to_string(kn.leafmin));
        ring_defines.emplace_back("KVD3_LEAF_WS", std::to_string(kn.wsplit));
    }
    if (kn.ppc == 2) {  // (every kernel: the TX readers address the NCRISC planners' staging and freed words)
        ring_defines.emplace_back("KVD3_PPC", "2");
        ring_defines.emplace_back("KVD3_SEM_GO2", std::to_string(kSemGo2));
    }
    auto tx_defines = ring_defines;
    {
        std::vector<uint32_t> chip_ids, mesh_ids;
        for (const auto& c : tt::tt_metal::distributed::MeshCoordinateRange(view.shape())) {
            const auto node = mesh_device->get_fabric_node_id(c);
            chip_ids.push_back(static_cast<uint32_t>(node.chip_id));
            mesh_ids.push_back(static_cast<uint32_t>(*node.mesh_id));
        }
        tx_defines.emplace_back("DEST_CHIP_ID", ttnn::operations::ccl::common::stringify(chip_ids));
        tx_defines.emplace_back("DEST_MESH_ID", ttnn::operations::ccl::common::stringify(mesh_ids));
        for (const auto& d :
             tt::tt_metal::internal::get_fabric_kernel_defines(*mesh_device, tt::tt_fabric::FabricApiType::Mesh)) {
            tx_defines.push_back(d);
        }
    }
    auto acc = [](std::vector<uint32_t>& ct, const Tensor& x) {
        tt::tt_metal::TensorAccessorArgs(x.buffer()).append_to(ct);
    };
    const Tensor& batch_or_dummy = has_batch ? *t.batch_index_tensor : t.scratch;

    std::vector<uint32_t> tx_ct = {
        N,
        L,
        K,
        P,
        G,
        B,
        kn.pool,
        kn.stage,
        row_bytes,
        p.stripe_chunk,
        inbox_slot,
        max_payload,
        owner_blocks,
        kCtrl,
        kStage,
        kPool,
        kSend,
        n_cores,
        kSemTxGo,
        kSemFilled,
        kSemDrained,
        kSemRdone,
        kn.lanes,
        kn.wsplit};
    acc(tx_ct, t.table);
    std::vector<uint32_t> txr_ct = {L,        K,          P,           G,         B,         kn.pool,
                                    kn.stage, row_bytes,  kCtrl,       kStage,    kPool,     kSend,
                                    kSemTxGo, kSemFilled, kSemDrained, kSemRdone, kn.pstage, kn.lanes,
                                    0u,  // lane
                                    0u,  // push
                                    n_cores};
    auto hlp_ct = txr_ct;
    hlp_ct[18] = 1;  // lane 1
    hlp_ct[19] = 1;  // push into ring B
    acc(tx_ct, t.inbox);
    if (kn.leaf != 0) {  // (kvd3_tx.cpp: the leaf rows' output pages on the neighbour)
        acc(tx_ct, t.output_tensor);
    }
    std::vector<uint32_t> w_ct = {
        N,        R,         C,         mesh.wrap_x ? 1u : 0u, mesh.wrap_y ? 1u : 0u, K,     P,      G,     B,
        kn.pool,  kn.stage,  row_bytes, p.stripe_chunk,        owner_slot_rows,       kCtrl, kStage, kPool, kn.idle,
        kn.lanes, kn.wsplit,
        0u,  // class parity (BRISC)
        kSemWgo};
    acc(w_ct, t.output_tensor);
    acc(w_ct, compact ? *t.rank_table : t.output_tensor);  // (the rank table; any valid accessor without one)
    if (kn.ptrisc) {                                       // (the planner's tensors: kvd3_worker.cpp pt_*_args)
        acc(w_ct, t.input_tensor);
        acc(w_ct, t.inbox);
        acc(w_ct, t.table);
        acc(w_ct, batch_or_dummy);
        if (p.replay != 0) {
            acc(w_ct, *t.replay_buffer);
        }
    }
    std::vector<uint32_t> planner_ct = {
        N,
        R,
        C,
        mesh.wrap_x ? 1u : 0u,
        mesh.wrap_y ? 1u : 0u,
        L,
        p.stripe_chunk,
        owner_slot_rows,
        inbox_slot,
        row_bytes,
        P,
        kn.pstage,
        pages_per_slot,
        has_batch ? 1u : 0u,
        num_slots,
        owner_blocks,
        kInbox,
        kStage,
        kRow,
        G,
        B,
        kCtrl,
        n_cores,
        kn.lanes};
    acc(planner_ct, t.input_tensor);
    acc(planner_ct, t.output_tensor);
    acc(planner_ct, t.inbox);
    acc(planner_ct, t.scratch);
    acc(planner_ct, t.table);
    acc(planner_ct, batch_or_dummy);
    acc(planner_ct, compact ? *t.rank_table : t.output_tensor);
    if (p.replay != 0) {
        acc(planner_ct, *t.replay_buffer);
    }

    auto tx = make_kernel(
        "kvd3_tx.cpp",
        tx_range,
        tx_ct,
        tx_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_1_default);
    auto wk = make_kernel(
        "kvd3_worker.cpp",
        w_range,
        w_ct,
        ring_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_0_default);
    auto w_ct1 = w_ct;
    w_ct1[20] = 1;  // the NCRISC serves the odd classes (WSPLIT=2)
    auto wk1 = make_kernel(
        "kvd3_worker.cpp",
        w_range,
        w_ct1,
        ring_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_1_default);
    auto planner = make_kernel(  // (PONW: the worker cores' NCRISCs)
        "kvd3_planner.cpp",
        planner_range,
        planner_ct,
        ring_defines,
        kn.ponw ? tt::tt_metal::DataMovementProcessor::RISCV_1 : tt::tt_metal::DataMovementProcessor::RISCV_0,
        kn.ponw ? tt::tt_metal::NOC::RISCV_1_default : tt::tt_metal::NOC::RISCV_0_default);
    // PPC=2: the planner cores' NCRISC planners (odd indices), with their own inbox, row, record and scratch CBs
    auto planner_ct2 = planner_ct;
    planner_ct2[16] = kInbox2;
    planner_ct2[18] = kRow2;
    auto planner2_defines = ring_defines;
    if (kn.ppc == 2) {
        for (auto& [name, value] : planner2_defines) {
            if (name == "KVD_CB_REC") {
                value = std::to_string(kRec2);
            }
        }
        planner2_defines.emplace_back("KVD3_PLANNER_SECOND", "1");
        planner2_defines.emplace_back("KVD3_CB_PSCR", std::to_string(kPscr2));
    }
    auto planner2 = make_kernel(
        "kvd3_planner.cpp",
        planner_range,
        planner_ct2,
        planner2_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_1_default);
    auto txr = make_kernel(
        "kvd3_txr.cpp",
        tx_range,
        txr_ct,
        ring_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_0_default);
    auto hlp = make_kernel(
        "kvd3_txr.cpp",
        to_range_set(hlp_cores.empty() ? tx_cores : hlp_cores),  // (no helpers: a kernel with no runtime args)
        hlp_ct,
        ring_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_0_default);
    common_args(hlp, p, t);
    common_args(tx, p, t);
    common_args(wk, p, t);
    common_args(planner, p, t);
    common_args(planner2, p, t);
    if (kn.ptrisc) {
        common_args(wk1, p, t);  // (early: the planners' coordinates follow)
    }

    const auto bar = virt(chip_planners[0]);
    const auto sync = bar;  // planner 0 is the same logical core on every chip
    // Per core: every core of a role's union starts idle (another chip's TX, worker or helper), then this chip's own
    // cores get their real args; each core's args are set once, below.
    std::map<CoreKey, std::vector<uint32_t>> tx_rt, txr_rt, hlp_rt, w_rt;
    {
        const std::vector<uint32_t> idle = {0u, static_cast<uint32_t>(bar.x), static_cast<uint32_t>(bar.y)};
        for (const auto& c : tx_cores) {
            tx_rt[key_of(c)] = idle;
            txr_rt[key_of(c)] = {0u};
        }
        for (const auto& c : w_cores) {
            w_rt[key_of(c)] = idle;
        }
        for (const auto& c : hlp_cores) {  // (the helper reads its TX core before the present check)
            hlp_rt[key_of(c)] = {0u, static_cast<uint32_t>(bar.x), static_cast<uint32_t>(bar.y), 0u, 0u};
        }
    }
    for (uint32_t d = 0; d < 4; ++d) {
        if (!mine.dir[d]) {
            continue;
        }
        const auto nb = *neighbour_of(coord, d);
        const Chip& nbc = place(nb);
        const auto nb_node = mesh_device->get_fabric_node_id(nb);
        uint32_t faces = 0;
        for (uint32_t f = 0; f < 4; ++f) {
            faces += mine.dir[f] ? 1 : 0;
        }
        for (uint32_t l = 0; l < L; ++l) {
            // TX(d, l)
            std::vector<uint32_t> a = {
                1u,
                static_cast<uint32_t>(bar.x),
                static_cast<uint32_t>(bar.y),
                d,
                l,
                me,
                mine.dir[d]->eth_direction,
                static_cast<uint32_t>(nb_node.chip_id),
                static_cast<uint32_t>(*nb_node.mesh_id)};
            const auto nbtx = virt(nbc.tx[d ^ 1][l]);
            a.push_back(nbtx.x);
            a.push_back(nbtx.y);
            a.push_back(sync.x);
            a.push_back(sync.y);
            for (uint32_t k = 0; k < K; ++k) {
                const auto c = virt(nbc.w[d ^ 1][l][k]);
                a.push_back(c.x);
                a.push_back(c.y);
            }
            // (the planners, the first producers: common args, see KVD_XY_COMMON_BASE)
            for (uint32_t f = 0; f < 4; ++f) {
                for (uint32_t k = 0; k < K; ++k) {
                    const auto c = mine.dir[f] ? virt(mine.w[f][l][k]) : CoreCoord{0, 0};
                    a.push_back(c.x);
                    a.push_back(c.y);
                }
            }
            a.push_back(faces * K);
            {  // the reader: present, d, l, producers, workers; the helper: present, barrier, TX core, then the same
                std::vector<uint32_t> r = {1u, d, l};
                r.insert(r.end(), a.end() - (2 * 4 * K + 1), a.end());
                txr_rt[key_of(mine.tx[d][l])] = r;
                if (kn.lanes == 2) {
                    const auto txc = virt(mine.tx[d][l]);
                    std::vector<uint32_t> h = {
                        1u, static_cast<uint32_t>(bar.x), static_cast<uint32_t>(bar.y), txc.x, txc.y, d, l};
                    h.insert(h.end(), r.begin() + 3, r.end());
                    hlp_rt[key_of(mine.hlp[d][l])] = h;
                }
            }
            {  // my helper, and the neighbour TX's helper (credit copies)
                const auto mh = kn.lanes == 2 ? virt(mine.hlp[d][l]) : CoreCoord{0, 0};
                const auto nh = kn.lanes == 2 ? virt(nbc.hlp[d ^ 1][l]) : CoreCoord{0, 0};
                a.push_back(mh.x);
                a.push_back(mh.y);
                a.push_back(nh.x);
                a.push_back(nh.y);
            }
            tt::tt_fabric::append_fabric_connection_rt_args(
                *mesh_device,
                mesh_device->get_fabric_node_id(coord),
                nb_node,
                mine.dir[d]->links[l],
                desc,
                mine.tx[d][l],
                a);
            tx_rt[key_of(mine.tx[d][l])] = a;
            // W(d, l, k)
            uint32_t tx_present = 0;
            for (uint32_t td = 0; td < 4; ++td) {
                tx_present |= (mine.dir[td] ? 1u : 0u) << td;
            }
            for (uint32_t k = 0; k < K; ++k) {
                std::vector<uint32_t> w = {
                    1u,
                    static_cast<uint32_t>(bar.x),
                    static_cast<uint32_t>(bar.y),
                    d,
                    l,
                    k,
                    me,
                    kvd3::worker_producer(P, K, d, k),
                    tx_present};
                for (uint32_t td = 0; td < 4; ++td) {
                    const auto c = mine.dir[td] ? virt(mine.tx[td][l]) : CoreCoord{0, 0};
                    w.push_back(c.x);
                    w.push_back(c.y);
                }
                // this worker's lane reader of each TX(td, l): lane = producer index parity (P even: k parity)
                const bool lane1 = kn.lanes == 2 && (kvd3::worker_producer(P, K, d, k) & 1) != 0;
                for (uint32_t td = 0; td < 4; ++td) {
                    const auto c = !mine.dir[td] ? CoreCoord{0, 0}
                                   : lane1       ? virt(mine.hlp[td][l])
                                                 : virt(mine.tx[td][l]);
                    w.push_back(c.x);
                    w.push_back(c.y);
                }
                if (kn.ptrisc) {  // this core as planner pi: its index, the ports, its lane reader of each port
                    uint32_t pi = 0;
                    while (pi < P && !(chip_planners[pi] == mine.w[d][l][k])) {
                        ++pi;
                    }
                    TT_FATAL(pi < P, "sparse_kv_dispatch v3: PTRISC: worker core {} is no planner", mine.w[d][l][k]);
                    uint32_t pp = 0;
                    for (uint32_t dd = 0; dd < 4; ++dd) {
                        for (uint32_t ll = 0; ll < L; ++ll) {
                            pp |= (mine.dir[dd] ? 1u : 0u) << (dd * L + ll);
                        }
                    }
                    w.push_back(pi);
                    w.push_back(pp);
                    for (uint32_t q = 0; q < 4 * kvd::kMaxLinks; ++q) {
                        const uint32_t dq = q / L, lq = q % L;
                        const bool plane1 = kn.lanes == 2 && (pi & 1) != 0;
                        const auto c = !(q < 4 * L && mine.dir[dq]) ? CoreCoord{0, 0}
                                       : plane1                     ? virt(mine.hlp[dq][lq])
                                                                    : virt(mine.tx[dq][lq]);
                        w.push_back(c.x);
                        w.push_back(c.y);
                    }
                    // (FH) this core's port, then each port's K worker cores: x, y, planner index
                    w.push_back(d * L + l);
                    for (uint32_t q = 0; q < 4 * kvd::kMaxLinks; ++q) {
                        for (uint32_t kk = 0; kk < K; ++kk) {
                            const uint32_t dq = q / L, lq = q % L;
                            if (!(q < 4 * L && mine.dir[dq])) {
                                w.insert(w.end(), {0u, 0u, 0xFFFFu});
                                continue;
                            }
                            const CoreCoord wc = mine.w[dq][lq][kk];
                            uint32_t wpi = 0;
                            while (wpi < P && !(chip_planners[wpi] == wc)) {
                                ++wpi;
                            }
                            const auto v = virt(wc);
                            w.insert(w.end(), {static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), wpi});
                        }
                    }
                }
                w_rt[key_of(mine.w[d][l][k])] = w;
            }
        }
    }
    {
        auto emit = [](tt::tt_metal::KernelDescriptor& k, const std::map<CoreKey, std::vector<uint32_t>>& rt_of) {
            for (const auto& [c, v] : rt_of) {
                tt::tt_metal::KernelDescriptor::RTArgList rt;
                rt.append(v);
                k.emplace_runtime_args(CoreCoord(c.first, c.second), rt);
            }
        };
        if (kn.ptrisc) {  // (every worker core is a planner: it must run here, not idle as another chip's)
            for (const auto& [c, v] : w_rt) {
                TT_FATAL(v[0] == 1, "sparse_kv_dispatch v3: PTRISC=1 needs every worker core present on every chip");
            }
        }
        emit(tx, tx_rt);
        emit(txr, txr_rt);
        emit(wk, w_rt);
        if (kn.wsplit == 2) {
            emit(wk1, w_rt);
        }
        if (kn.lanes == 2) {
            emit(hlp, hlp_rt);
        }
    }
    size_t rt_words = 0;
    uint32_t ports_present = 0;
    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t l = 0; l < L; ++l) {
            ports_present |= (mine.dir[d] ? 1u : 0u) << (d * L + l);
        }
    }
    for (uint32_t i = 0; i < P; ++i) {
        const bool second = kn.ppc == 2 && (i & 1) != 0;  // (the NCRISC planner of core i / 2)
        std::vector<uint32_t> a = {i, me, second ? kSemGo2 : kSemGo, ports_present};
        for (uint32_t q = 0; q < 4 * kvd::kMaxLinks; ++q) {
            const uint32_t d = q / L, l = q % L;
            const auto c = (q < 4 * L && mine.dir[d]) ? virt(mine.tx[d][l]) : CoreCoord{0, 0};
            a.push_back(c.x);
            a.push_back(c.y);
        }
        for (uint32_t q = 0; q < 4 * kvd::kMaxLinks; ++q) {  // this planner's lane reader (lane = index parity)
            const uint32_t d = q / L, l = q % L;
            const bool lane1 = kn.lanes == 2 && (i & 1) != 0;
            const auto c = !(q < 4 * L && mine.dir[d]) ? CoreCoord{0, 0}
                           : lane1                     ? virt(mine.hlp[d][l])
                                                       : virt(mine.tx[d][l]);
            a.push_back(c.x);
            a.push_back(c.y);
        }
        // (the planners' and every core's coordinates, the same on every chip and planner: common args, below)
        tt::tt_metal::KernelDescriptor::RTArgList rt;
        rt.append(a);
        (second ? planner2 : planner).emplace_runtime_args(chip_planners[i], rt);
        rt_words += a.size();
    }
    {
        // (the per-core runtime args each launch carries to this chip: candidates for a DRAM args table)
        for (const auto* m : {&tx_rt, &txr_rt, &w_rt, &hlp_rt}) {
            for (const auto& [_, v] : *m) {
                rt_words += v.size() * (m == &w_rt && kn.wsplit == 2 ? 2 : 1);
            }
        }
        log_debug(tt::LogOp, "sparse_kv_dispatch: {} runtime-arg words a launch on chip {}", rt_words, me);
    }
    // ---- Fused plan (kvd4: plan_indices given). Every core of the grid runs the dispatch-only plan on its five RISCs
    // first (sparse_push_plan.cpp built with PLAN_FUSED as plan_prologue(), then the dispatch kernel's own work):
    // the dispatch kernels call it first; the spare cores and the planners' NCRISCs run a plan-only kernel; every
    // core's TRISCs run sparse_push_plan_trisc.cpp. Its buffers overlay the stage + pool CBs (grid-wide, contiguous):
    // no traffic writes a chip's stage or pool before every chip has its slices, which exist only after its plan.
    // The slot builders count in on the TX cores and planner 0 (kPlanSemReady) once the table holds their slots.
    std::vector<tt::tt_metal::KernelDescriptor> plan_kernels;
    const bool fused = t.plan_indices.has_value();
    if (fused) {
        TT_FATAL(kn.lanes == 1 && kn.wsplit == 2, "sparse_kv_dispatch: the fused plan needs LANES=1, WSPLIT=2");
        TT_FATAL(
            p.core_grid.ranges().size() == 1,
            "sparse_kv_dispatch fused plan: the core grid must be one rectangle (the plan's exchanges multicast to "
            "it)");
        using namespace ::sparse_push_plan;
        auto* idx_buf = t.plan_indices->buffer();
        auto* table_buf = t.table.buffer();
        const auto layout = PlanTableLayout::make(p.max_rows, p.stripe_chunk);
        const uint32_t rows = t.plan_indices->padded_shape()[2], topk = t.plan_indices->padded_shape()[3];
        const auto shape = packet_shape(mesh_device, t.output_tensor.buffer()->aligned_page_size());
        const uint32_t pc = static_cast<uint32_t>(cores.size());
        TT_FATAL(pc >= N, "sparse_kv_dispatch fused plan: {} cores, a slot builder per chip ({}) needed", pc, N);
        const uint32_t total_idx = rows * topk;
        const uint32_t per_core = tt::round_up(tt::div_up(total_idx, pc), kPlanIdxAlign);
        const uint32_t chunks = layout.bitmap_words / kChunkWords;
        const uint32_t max_chunks = tt::div_up(chunks, pc);
        TT_FATAL(max_chunks <= kMaxChunksPerCore, "sparse_kv_dispatch fused plan: {} reduce chunks a core", max_chunks);
        constexpr uint32_t kW = 5;
        const uint32_t bucket_cap = pad_words(tt::div_up(per_core, kW) + 1);
        uint32_t range_blocks = 4 * N;
        while (range_blocks % 16 != 0) {
            range_blocks += N;
        }
        const uint32_t max_ranges = tt::div_up(layout.num_blocks, range_blocks);
        const uint32_t slot_bytes = inbox_slot_bytes(p.max_rows, p.stripe_chunk, N);
        const uint32_t array_words = dirty_array_words(pc);
        // the plan's buffers (its CB ids) at 64 B aligned offsets in the overlay
        std::array<uint32_t, 9> sizes{};
        sizes[kTableImage] = layout.image_words * 4;
        sizes[kIdx] = per_core * 4;
        sizes[kDirtyChunks] = chunks;
        sizes[kDirtyMaps] = kNumDirtyMaps * array_words * 4;
        sizes[kScratch] = std::max(max_chunks * pc * kChunkWords * 4, slot_bytes);
        sizes[kPartials] = max_ranges * owner_stride(N) * 4;
        sizes[kMisc] = misc_words(max_chunks, kW) * 4;
        sizes[kBuckets] = std::max(kW * kW * bucket_cap, tt::div_up(max_chunks * pc * 2, 4u)) * 4;
        sizes[kWordRanks] = 64;  // (unused by the dispatch-only plan)
        std::string offsets;
        uint32_t off = 0;
        for (uint32_t i = 0; i < sizes.size(); ++i) {
            offsets += (i ? "," : "") + std::to_string(off);
            off += tt::round_up(sizes[i], 64u);
        }
        const uint32_t stage_pages = std::max(4 * G * kn.stage, 4 * kvd::kMaxLinks * kn.pstage);
        const uint64_t overlay = uint64_t{sbytes} * stage_pages + uint64_t{sbytes} * pool_pages;  // (minus slack)
        TT_FATAL(
            off <= overlay,
            "sparse_kv_dispatch fused plan: {} B of plan buffers exceed the {} B stage + pool overlay",
            off,
            overlay);
        constexpr uint32_t kPlanSemBase = 8, kPlanReleaseCb = 16;
        for (uint32_t i = 0; i < 3; ++i) {  // arrive, go, table ready
            desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
                .id = kPlanSemBase + i,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = grid_range,
                .initial_value = 0});
        }
        add_cb(desc, grid_range, kPlanReleaseCb, 64, 1);
        const auto split_src = t.plan_chunk_start_tensor.has_value() ? kSplitTensor
                               : p.plan_chunk_start.has_value()      ? kSplitValue
                                                                     : kNoSplit;
        auto plan_ct = [&](uint32_t role) {
            std::vector<uint32_t> ct = {
                N,
                p.stripe_chunk,
                shape.pages_per_packet,
                shape.banks,
                pc,
                chunks,
                static_cast<uint32_t>(split_src),
                layout.bitmap_words,
                bucket_cap,
                range_blocks,
                topk,
                role};
            tt::tt_metal::TensorAccessorArgs(idx_buf).append_to(ct);
            tt::tt_metal::TensorAccessorArgs(table_buf).append_to(ct);
            tt::tt_metal::TensorAccessorArgs(table_buf).append_to(ct);  // (compact: unused)
            if (split_src == kSplitTensor) {
                tt::tt_metal::TensorAccessorArgs(t.plan_chunk_start_tensor->buffer()).append_to(ct);
            }
            return ct;
        };
        tt::tt_metal::KernelDescriptor::RTArgList plan_common;
        plan_common.push_back(idx_buf);
        plan_common.push_back(table_buf);
        if (split_src == kSplitTensor) {
            plan_common.push_back(t.plan_chunk_start_tensor->buffer());
        } else {
            plan_common.push_back(p.plan_chunk_start.value_or(0));
        }
        for (const auto& c : cores) {
            const auto v = virt(c);
            plan_common.push_back(static_cast<uint32_t>(v.x | v.y << 16));
        }
        const auto r0 = virt(cores.front()), r1 = virt(cores.back());
        plan_common.push_back(static_cast<uint32_t>(r0.x | r0.y << 16));
        plan_common.push_back(static_cast<uint32_t>(r1.x | r1.y << 16));
        plan_common.push_back(static_cast<uint32_t>(tx_cores.size() + 1));  // table-ready targets
        for (const auto& c : tx_cores) {
            const auto v = virt(c);
            plan_common.push_back(static_cast<uint32_t>(v.x | v.y << 16));
        }
        plan_common.push_back(static_cast<uint32_t>(virt(chip_planners[0]).x | virt(chip_planners[0]).y << 16));
        tt::tt_metal::KernelDescriptor::Defines plan_defs = {
            {"PLAN_FUSED", "1"},
            {"PLAN_ABL_DISPATCH_ONLY", "1"},
            {"PLAN_WORKERS", "5"},
            {"PLAN_OWNER_MAJOR", "1"},
            {"PLAN_SLOT_BYTES", std::to_string(slot_bytes)},
            {"PLAN_SEM_BASE", std::to_string(kPlanSemBase)},
            {"PLAN_OVERLAY_CB", std::to_string(kStage)},
            {"PLAN_RELEASE_CB", std::to_string(kPlanReleaseCb)},
            {"PLAN_BUF_OFFSETS", offsets},
            {"PLAN_TOTAL_IDX", std::to_string(total_idx)},
            {"PLAN_PER_CORE", std::to_string(per_core)},
        };
        if (std::getenv("PLAN_STATS") != nullptr) {
            plan_defs.emplace_back("PLAN_STATS", "1");
        }
        for (const auto& d : abl_defs) {  // (the plan-only and TRISC kernels see the KVD_ABL knobs too)
            if (d.first == "KVD_ABL_FUSED_NOPLAN") {
                plan_defs.push_back(d);
            }
        }
        // a dispatch kernel: the plan's compile-time and common args after its own, the plan's defines
        auto fuse = [&](tt::tt_metal::KernelDescriptor& k, uint32_t role) {
            const uint32_t ct_base = k.compile_time_args.size();
            const auto ct = plan_ct(role);
            k.compile_time_args.insert(k.compile_time_args.end(), ct.begin(), ct.end());
            const uint32_t common_base = k.common_runtime_args.size();
            k.emplace_common_runtime_args(plan_common);
            k.defines.insert(k.defines.end(), plan_defs.begin(), plan_defs.end());
            k.defines.emplace_back("KVD_FUSED_PLAN", "1");
            k.defines.emplace_back("PLAN_CT_BASE", std::to_string(ct_base));
            k.defines.emplace_back("PLAN_COMMON_BASE", std::to_string(common_base));
            k.defines.emplace_back("KVD_PLAN_READY", std::to_string(kPlanSemBase + 2));
        };
        fuse(tx, 0);
        fuse(wk, 0);
        fuse(planner, 0);
        fuse(txr, 1);
        common_args(wk1, p, t);  // (pushed below without common_args again)
        fuse(wk1, 1);
        // the plan-only kernels: spare cores (BRISC + NCRISC), planner cores (NCRISC)
        std::vector<CoreCoord> spare;
        {
            std::set<std::pair<size_t, size_t>> used;
            for (const auto& c : all_cores) {
                used.insert({c.x, c.y});
            }
            for (const auto& c : cores) {
                if (!used.contains({c.x, c.y})) {
                    spare.push_back(c);
                }
            }
        }
        std::vector<CoreCoord> ncrisc_only = spare;
        ncrisc_only.insert(ncrisc_only.end(), chip_planners.begin(), chip_planners.end());
        auto plan_only = [&](const std::vector<CoreCoord>& on, uint32_t role) {
            auto k = make_kernel(
                "kvd4_plan_only.cpp",
                to_range_set(on),
                {},
                {},
                role == 0 ? tt::tt_metal::DataMovementProcessor::RISCV_0 : tt::tt_metal::DataMovementProcessor::RISCV_1,
                role == 0 ? tt::tt_metal::NOC::RISCV_0_default : tt::tt_metal::NOC::RISCV_1_default);
            fuse(k, role);
            k.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
            return k;
        };
        tt::tt_metal::KernelDescriptor trisc;
        trisc.kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/plan/device/kernels/sparse_push_plan_trisc.cpp";
        trisc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        trisc.core_ranges = grid_range;
        trisc.compile_time_args = {layout.bitmap_words, pc, chunks, bucket_cap, N, p.stripe_chunk / 32};
        trisc.defines = plan_defs;
        trisc.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        trisc.config = tt::tt_metal::ComputeConfigDescriptor{};
        // handles (override_runtime_arguments): 5 the TRISCs, 6 the NCRISC plan-only kernel, 7 the spare BRISCs
        plan_kernels.push_back(std::move(trisc));
        TT_FATAL(
            !spare.empty(), "sparse_kv_dispatch fused plan: needs grid cores beyond the dispatch's (spare BRISCs)");
        plan_kernels.push_back(plan_only(ncrisc_only, 1));
        plan_kernels.push_back(plan_only(spare, 0));
    }
    if (std::getenv("KVD3_OS") == nullptr) {  // O3 unless asked for the default (size) build
        for (auto* k : {&tx, &wk, &planner, &txr, &hlp, &planner2}) {
            k->opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        }
    }
    {  // the planners' coordinates (planner 0 is the barrier), then every core of the op (planner 0's release): the
       // same on every chip, so common args after the kernel's own (and the fused plan's), not per-core args
        tt::tt_metal::KernelDescriptor::RTArgList c;
        for (const auto& core : chip_planners) {
            const auto v = virt(core);
            c.push_back(v.x);
            c.push_back(v.y);
        }
        for (auto* k : {&tx, &txr, &hlp}) {  // (TX, reader, helper: the planners, their first producers)
            k->defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(k->common_runtime_args.size()));
            k->emplace_common_runtime_args(c);
        }
        for (const auto& core : all_cores) {  // (the planner: every core too, planner 0's release)
            const auto v = virt(core);
            c.push_back(v.x);
            c.push_back(v.y);
        }
        planner.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner.common_runtime_args.size()));
        planner.emplace_common_runtime_args(c);
        planner2.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner2.common_runtime_args.size()));
        planner2.emplace_common_runtime_args(c);
        if (kn.ptrisc) {  // (the workers: planner 0's release and the slice exchange)
            for (auto* k : {&wk, &wk1}) {
                k->defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(k->common_runtime_args.size()));
                k->emplace_common_runtime_args(c);
            }
        }
    }
    desc.kernels.push_back(std::move(tx));
    desc.kernels.push_back(std::move(wk));
    if (kn.ptrisc) {  // (no planner kernel: the NCRISC workers take handle 2, their common args patched as its)
        if (std::getenv("KVD3_OS") == nullptr) {
            wk1.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        }
        desc.kernels.push_back(std::move(wk1));
    } else {
        desc.kernels.push_back(std::move(planner));
    }
    desc.kernels.push_back(std::move(txr));  // (handle 3: no common args to patch)
    if (kn.lanes == 2) {
        desc.kernels.push_back(std::move(hlp));  // (handle 4: common args 9, 10 are the persistent barrier words)
    }
    if (kn.wsplit == 2 && !kn.ptrisc) {
        if (!fused) {
            common_args(wk1, p, t);
        }
        if (std::getenv("KVD3_OS") == nullptr) {
            wk1.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        }
        desc.kernels.push_back(std::move(wk1));  // (handle 4, or 5 after the helpers: common args patched)
    }
    if (kn.ppc == 2) {
        desc.kernels.push_back(std::move(planner2));  // (after the helpers and NCRISC workers: common args patched)
    }
    if (kn.rtrisc) {  // the TX cores' TRISC: the reader's choice (no common args)
        tt::tt_metal::KernelDescriptor rt;
        rt.kernel_source = std::string(kKernelDir) + "kvd3_txr_trisc.cpp";
        rt.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        rt.core_ranges = tx_range;
        rt.compile_time_args = {L, K, P, G, B, kn.pool, kn.stage, row_bytes, kCtrl, kPool, kRq, kn.pstage};
        rt.defines = ring_defines;
        rt.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        rt.config = tt::tt_metal::ComputeConfigDescriptor{};
        for (const auto& [c, v] : txr_rt) {
            tt::tt_metal::KernelDescriptor::RTArgList ra;
            ra.append(v);
            rt.emplace_runtime_args(CoreCoord(c.first, c.second), ra);
        }
        desc.kernels.push_back(std::move(rt));
    }
    if (kn.wtrisc) {  // the workers' TRISCs (last: no common args)
        TT_FATAL(!fused, "sparse_kv_dispatch v3: WTRISC=1 with the fused plan (both use the TRISCs)");
        tt::tt_metal::KernelDescriptor wt;
        wt.kernel_source = std::string(kKernelDir) + "kvd3_worker_trisc.cpp";
        wt.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        wt.core_ranges = w_range;
        wt.compile_time_args = {
            N,
            R,
            C,
            mesh.wrap_x ? 1u : 0u,
            mesh.wrap_y ? 1u : 0u,
            G,
            B,
            kn.pool,
            row_bytes,
            p.stripe_chunk,
            owner_slot_rows,
            kCtrl,
            kPool,
            kWplan};
        wt.defines = ring_defines;
        wt.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        wt.config = tt::tt_metal::ComputeConfigDescriptor{};
        for (const auto& [c, v] : w_rt) {
            tt::tt_metal::KernelDescriptor::RTArgList rt;
            rt.append(v);
            wt.emplace_runtime_args(CoreCoord(c.first, c.second), rt);
        }
        desc.kernels.push_back(std::move(wt));
    }
    for (auto& k : plan_kernels) {  // (fused: after the dispatch kernels, so their handles stay)
        desc.kernels.push_back(std::move(k));
    }
    return desc;
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

uint32_t kvd3_planner_cores(const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    const auto k = v3_knobs();
    const uint32_t ppc = resolve_ppc(k, p, t);
    return k.ponw ? 0u : tt::div_up(p.planners, ppc);  // (PONW: on the worker cores)
}

uint32_t kvd3_min_port_cores(const KvDispatchMesh& mesh, uint32_t num_links) {
    const auto k = v3_knobs();
    // ports a chip: the most any chip has (an open axis of 2 chips: one direction each) for the optimized placements,
    // which place by the chips' own directions; the greedy one's uniform fallback takes every direction any chip has
    auto axis = [&](uint32_t n, bool wrap) -> uint32_t {
        if (n <= 1) {
            return 0;
        }
        return k.place == 0 || wrap || n > 2 ? 2u : 1u;
    };
    const uint32_t ports = (axis(mesh.cols, mesh.wrap_x) + axis(mesh.rows, mesh.wrap_y)) * num_links;
    // a port's fewest cores: its TX and its workers (K given: K; else the fewest K shrinks to, 1, or 2 with LANES=2
    // as K stays even), and with LANES=2 a helper
    const uint32_t workers = k.K_set ? k.K : (k.lanes == 2 ? 2u : 1u);
    return ports * (1 + workers + (k.lanes == 2 ? 1u : 0u));
}

tt::tt_metal::ProgramDescriptor SparseKvDispatchProgramFactory::create_descriptor(
    const SparseKvDispatchParams& p,
    const SparseKvDispatchInputs& t,
    Tensor& /*output_tensor*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    using tt::tt_metal::distributed::MeshCoordinate;
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "sparse_kv_dispatch programs are per device");
    const auto& coord = *mesh_dispatch_coordinate;
    if (const char* design = std::getenv("KVD_DESIGN"); design != nullptr && std::string(design) == "3") {
        return create_descriptor_v3(p, t, coord);
    }
    TT_FATAL(!t.plan_indices.has_value(), "sparse_kv_dispatch: plan_indices (the fused plan) needs KVD_DESIGN=3");
    TT_FATAL(p.replay == 0, "sparse_kv_dispatch: replay needs KVD_DESIGN=3 (the v2 planners never write a record)");
    tt::tt_metal::ProgramDescriptor desc;
    auto* mesh_device = t.input_tensor.device();
    const auto& view = mesh_device->get_view();
    const uint32_t N = view.shape().mesh_size();
    const auto mesh = kv_dispatch_mesh(mesh_device, p.num_links);
    const uint32_t R = mesh.rows, C = mesh.cols;
    const uint32_t me = ttnn::operations::ccl::common::get_linearized_index(coord, view);
    const uint32_t my_r = coord[0], my_c = coord[1];
    const uint32_t gmax = mesh.gmax();
    // Lanes: independent instances of the protocol; lane l rides fabric link l % links. More than one lane a link
    // shares the link through a fabric mux core.
    const uint32_t K = p.lanes_per_link;
    const uint32_t lanes = p.num_links * K;
    const bool use_mux = K > 1;
    const uint32_t nports = kvd::kDirections * lanes;

    // Ports: model direction d (0 X+, 1 X-, 2 Y+, 3 Y-) -> the fabric direction whose neighbour is there.
    const auto dirs = fabric_directions(mesh_device, coord, p.num_links);
    struct Port {
        bool present = false;
        uint32_t eth_dir = 0, link_idx = 0;
        MeshCoordinate neighbor{0, 0};
    };
    std::array<Port, kvd::kMaxPorts> ports{};
    auto neighbour_of = [&](const MeshCoordinate& at, uint32_t d) -> std::optional<MeshCoordinate> {
        int32_t r = static_cast<int32_t>(at[0]), c = static_cast<int32_t>(at[1]);
        const bool wrap = d < 2 ? mesh.wrap_x : mesh.wrap_y;
        const int32_t n = static_cast<int32_t>(d < 2 ? C : R);
        int32_t& v = d < 2 ? c : r;
        v += (d % 2 == 0) ? 1 : -1;
        if (!wrap && (v < 0 || v >= n)) {
            return std::nullopt;
        }
        v = (v % n + n) % n;
        return MeshCoordinate(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
    };
    for (uint32_t d = 0; d < kvd::kDirections; ++d) {
        const auto tc = neighbour_of(coord, d);
        if (!tc) {
            continue;
        }
        for (const auto& fd : dirs) {
            if (fd.neighbor == *tc) {
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    ports[kvd::port_index(lane, d)] = Port{
                        .present = true,
                        .eth_dir = fd.eth_direction,
                        .link_idx = fd.links[lane % p.num_links],
                        .neighbor = *tc};
                }
            }
        }
    }
    uint32_t present_mask = 0;
    for (uint32_t i = 0; i < kvd::kMaxPorts; ++i) {
        present_mask |= (ports[i].present ? 1u : 0u) << i;
    }
    auto has = [&](uint32_t l, uint32_t d) { return ports[kvd::port_index(l, d)].present; };

    // Cores, per chip (as sparse_dispatch_2d and high_bw_all_gather place their link workers): every port core, and
    // every mux core, is the free grid core fewest NoC1 hops from its link's Ethernet core (greedy per direction, then
    // link: the mux first, then its lanes' ports). Planner 0 (the slice-exchange sync core, which remote chips address)
    // is the grid's last core on every chip and never a port; the other planners are the grid's remaining cores in
    // order. Port placement only changes performance; neighbours' cores come from the same function.
    // Placing a neighbour chip's cores needs its device (internal::get_device): single-host meshes only (a neighbour
    // owned by another rank would need its placement from that rank).
    const auto cores = corerange_to_cores(p.core_grid, std::nullopt, true);
    const uint32_t mux_count = use_mux ? kvd::kDirections * p.num_links : 0;
    TT_FATAL(
        cores.size() >= nports + mux_count + p.planners,
        "sparse_kv_dispatch: {} cores in the grid, {} needed",
        cores.size(),
        nports + mux_count + p.planners);
    auto ports_at = [&](const MeshCoordinate& at) {
        std::array<bool, kvd::kMaxPorts> pr{};
        const auto at_dirs = fabric_directions(mesh_device, at, p.num_links);
        for (uint32_t d = 0; d < kvd::kDirections; ++d) {
            const auto tc = neighbour_of(at, d);
            for (const auto& x : at_dirs) {
                if (tc && x.neighbor == *tc) {
                    for (uint32_t lane = 0; lane < lanes; ++lane) {
                        pr[kvd::port_index(lane, d)] = true;
                    }
                }
            }
        }
        return pr;
    };
    struct ChipCores {
        std::vector<CoreCoord> ports, muxes, planners;  // ports[port_index], muxes[link * 4 + d]
    };
    auto place = [&](const MeshCoordinate& at) {
        ChipCores cc;
        cc.ports.assign(nports, cores.front());
        cc.muxes.assign(kvd::kDirections * p.num_links, cores.front());
        const auto at_dirs = fabric_directions(mesh_device, at, p.num_links);
        auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
        std::set<std::pair<size_t, size_t>> taken{{cores.back().x, cores.back().y}};
        const auto at_node = mesh_device->get_fabric_node_id(at);
        auto nearest = [&](const tt::tt_metal::experimental::Device::CoreAtNocHops& closest) {
            std::optional<CoreCoord> best;
            uint32_t best_hops = std::numeric_limits<uint32_t>::max();
            for (const auto& cand : cores) {
                if (taken.contains({cand.x, cand.y})) {
                    continue;
                }
                const uint32_t h =
                    (cand == closest.logical_coord ? 0u
                                                   : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                                         dev, cand, closest.logical_coord, tt::tt_metal::NOC::NOC_1)) +
                    closest.distance_in_noc_hops;
                if (h < best_hops) {
                    best_hops = h;
                    best = cand;
                }
            }
            TT_FATAL(best.has_value(), "sparse_kv_dispatch: too few cores for the ports");
            taken.insert({best->x, best->y});
            return *best;
        };
        for (uint32_t d = 0; d < kvd::kDirections; ++d) {
            const auto tc = neighbour_of(at, d);
            const FabricDirection* fd = nullptr;
            for (const auto& x : at_dirs) {
                if (tc && x.neighbor == *tc) {
                    fd = &x;
                }
            }
            if (fd == nullptr) {
                continue;
            }
            const auto nb_node = mesh_device->get_fabric_node_id(*tc);
            for (uint32_t link = 0; link < p.num_links; ++link) {
                const auto eth =
                    tt::tt_fabric::get_forwarding_eth_core(*mesh_device, at_node, nb_node, fd->links[link]);
                const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                    *dev, eth, tt::tt_metal::NOC::NOC_1);
                if (use_mux) {
                    cc.muxes[link * kvd::kDirections + d] = nearest(closest);
                }
                for (uint32_t lane = link; lane < lanes; lane += p.num_links) {
                    cc.ports[kvd::port_index(lane, d)] = nearest(closest);
                }
            }
        }
        // ports of absent directions, then planners: the free cores in order
        for (uint32_t i = 0; i < nports; ++i) {
            if (!ports_at(at)[i]) {
                for (const auto& c : cores) {
                    if (!taken.contains({c.x, c.y})) {
                        cc.ports[i] = c;
                        taken.insert({c.x, c.y});
                        break;
                    }
                }
            }
        }
        cc.planners.push_back(cores.back());
        for (const auto& c : cores) {
            if (cc.planners.size() == p.planners) {
                break;
            }
            if (!taken.contains({c.x, c.y})) {
                cc.planners.push_back(c);
                taken.insert({c.x, c.y});
            }
        }
        return cc;
    };
    const ChipCores mine = place(coord);
    const std::vector<CoreCoord>& port_cores = mine.ports;
    const std::vector<CoreCoord>& planner_cores = mine.planners;
    const auto port_range = to_range_set(port_cores);
    const auto planner_range = to_range_set(planner_cores);
    auto virt = [&](const CoreCoord& c) { return mesh_device->worker_core_from_logical_core(c); };

    // Geometry.
    const uint32_t row_bytes = t.input_tensor.buffer()->aligned_page_size();
    const auto max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    // The most rows whose packet (header, entries, then 64 B aligned rows) fits the payload.
    uint32_t B = 0;
    while (kvd::slot_rows_offset(B + 1) + (B + 1) * row_bytes <= max_payload) {
        ++B;
    }
    if (p.rows_per_packet) {
        B = std::min(B, p.rows_per_packet);
    }
    TT_FATAL(B >= 1, "sparse_kv_dispatch: a {} B row does not fit the {} B fabric payload", row_bytes, max_payload);
    TT_FATAL(kvd::slot_rows_offset(B) + B * row_bytes <= max_payload, "sparse_kv_dispatch: packet exceeds the payload");
    const uint32_t sbytes = kvd::slot_bytes(B, row_bytes);
    const uint32_t owner_slot_rows = t.output_tensor.padded_shape()[2] / N;
    const uint32_t inbox_slot = inbox_slot_bytes(p.max_rows, p.stripe_chunk, N);
    const auto scratch = KvDispatchScratch::make(p.max_rows, p.stripe_chunk, N, p.planners, gmax, lanes);
    const uint32_t num_slots = t.input_tensor.padded_shape()[0];
    const uint32_t pages_per_slot = t.input_tensor.buffer()->num_pages() / num_slots;
    const bool has_batch = t.batch_index_tensor.has_value();
    const uint32_t owner_blocks = tt::div_up(p.max_rows / p.stripe_chunk, N);

    // CBs.
    add_cb(desc, port_range, kCbLand, sbytes, p.landing_slots);
    add_cb(desc, port_range, kCbSend, std::max(sbytes * kvd::kRoundPackets, tt::round_up(max_payload, 64)), 1);
    add_cb(desc, port_range, kCbQin, kvd::kScratchPageBytes, 4);
    add_cb(desc, port_range, kCbMisc, 64 + 64 * p.planners, 1);
    add_cb(desc, port_range, kCbUstage, kvd::kScratchPageBytes, 3);
    add_cb(
        desc,
        planner_range,
        kCbInbox,
        std::max(inbox_slot, N * 64 + tt::div_up(owner_blocks * (p.stripe_chunk / 32), p.planners) * N * 64),
        1);
    add_cb(desc, planner_range, kCbStage, kvd::kScratchPageBytes, nports);
    add_cb(desc, planner_range, kCbRow, std::max(row_bytes, 64u), 8);  // kCopyBatch rows

    // Program semaphores.
    for (uint32_t id :
         {kSemOwnReady,
          kSemUnpackDone,
          kSemCreditOut,
          kSemQTail0,
          kSemQTail0 + 1,
          kSemQTail0 + 2,
          kSemMuxTermination}) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = port_range, .initial_value = 0});
    }
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = kSemGo, .core_type = tt::CoreType::WORKER, .core_ranges = planner_range, .initial_value = 0});

    // Defines.
    tt::tt_metal::KernelDescriptor::Defines ring_defines = {
        {"KVD_XRING", join(ring_span_table(C, mesh.wrap_x))},
        {"KVD_YRING", join(ring_span_table(R, mesh.wrap_y))},
    };
    if (std::getenv("KVD_STATS") != nullptr) {
        ring_defines.emplace_back("KVD_STATS", "1");  // per-core counters, profiler zones, one DPRINT a core
    }
    // Ablation knobs (perf experiments only, results are not exact): KVD_ABL=NO_ROW_READ,HDR_ONLY,... defines
    // KVD_ABL_NO_ROW_READ etc. in every kernel.
    add_abl_defines(ring_defines);
    auto sender_defines = ring_defines;
    {
        std::vector<uint32_t> chip_ids, mesh_ids;
        for (const auto& c : tt::tt_metal::distributed::MeshCoordinateRange(view.shape())) {
            const auto node = mesh_device->get_fabric_node_id(c);
            chip_ids.push_back(static_cast<uint32_t>(node.chip_id));
            mesh_ids.push_back(static_cast<uint32_t>(*node.mesh_id));
        }
        sender_defines.emplace_back("DEST_CHIP_ID", ttnn::operations::ccl::common::stringify(chip_ids));
        sender_defines.emplace_back("DEST_MESH_ID", ttnn::operations::ccl::common::stringify(mesh_ids));
        for (const auto& d :
             tt::tt_metal::internal::get_fabric_kernel_defines(*mesh_device, tt::tt_fabric::FabricApiType::Mesh)) {
            sender_defines.push_back(d);
        }
    }

    // Accessor args (a missing batch tensor gets a placeholder; has_batch keeps it unused).
    auto acc = [](std::vector<uint32_t>& ct, const Tensor& x) {
        tt::tt_metal::TensorAccessorArgs(x.buffer()).append_to(ct);
    };
    const Tensor& batch_or_dummy = has_batch ? *t.batch_index_tensor : t.scratch;

    std::vector<uint32_t> sender_ct = {
        N,
        lanes,
        p.stripe_chunk,
        owner_slot_rows,
        inbox_slot,
        row_bytes,
        B,
        p.landing_slots,
        gmax,
        p.planners,
        scratch.pages_own,
        pages_per_slot,
        has_batch ? 1u : 0u,
        max_payload,
        kCbLand,
        kCbSend,
        kCbQin,
        kCbMisc,
        num_slots,
        owner_blocks};  // the sender's compile-time args 18, 19; its accessors start at 20
    // With a mux, its connection's compile-time args follow (5 words, ttnn::ccl::fabric_mux_connection_ct_args); the
    // sender's accessors then start at 25 instead of 20 (KVD_MUX).
    std::optional<tt::tt_fabric::FabricMuxConfig> mux;
    CoreRangeSet mux_range;
    if (use_mux) {
        std::vector<CoreCoord> present_mux;
        for (uint32_t l = 0; l < p.num_links; ++l) {
            for (uint32_t d = 0; d < kvd::kDirections; ++d) {
                if (ports[kvd::port_index(l, d)].present) {
                    present_mux.push_back(mine.muxes[l * kvd::kDirections + d]);
                }
            }
        }
        mux_range = to_range_set(present_mux);
        mux.emplace(
            *mesh_device,
            /*num_full_size_channels=*/K,
            /*num_header_only_channels=*/0,
            /*num_buffers_full_size_channel=*/kMuxBuffersPerChannel,
            /*num_buffers_header_only_channel=*/0,
            /*buffer_size_bytes_full_size_channel=*/
            tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device),
            /*base_l1_address=*/0);
        mux->place_in_program_local_l1(desc, mux_range);
        ttnn::ccl::fabric_mux_connection_ct_args(
            K, tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, *mux, sender_ct);
        sender_defines.emplace_back("KVD_MUX", "1");
    }
    acc(sender_ct, t.input_tensor);
    acc(sender_ct, t.output_tensor);
    acc(sender_ct, t.table);
    acc(sender_ct, t.inbox);
    acc(sender_ct, t.scratch);
    acc(sender_ct, batch_or_dummy);
    std::vector<uint32_t> unpacker_ct = {
        N,
        R,
        C,
        mesh.wrap_x ? 1u : 0u,
        mesh.wrap_y ? 1u : 0u,
        p.stripe_chunk,
        owner_slot_rows,
        row_bytes,
        B,
        p.landing_slots,
        gmax,
        kCbLand,
        kCbUstage};
    acc(unpacker_ct, t.output_tensor);
    acc(unpacker_ct, t.scratch);
    std::vector<uint32_t> planner_ct = {
        N,
        R,
        C,
        mesh.wrap_x ? 1u : 0u,
        mesh.wrap_y ? 1u : 0u,
        lanes,
        p.stripe_chunk,
        owner_slot_rows,
        inbox_slot,
        row_bytes,
        p.planners,
        scratch.pages_own,
        pages_per_slot,
        has_batch ? 1u : 0u,
        num_slots,
        owner_blocks,
        kCbInbox,
        kCbStage,
        kCbRow};
    acc(planner_ct, t.input_tensor);
    acc(planner_ct, t.output_tensor);
    acc(planner_ct, t.inbox);
    acc(planner_ct, t.scratch);
    acc(planner_ct, t.table);
    acc(planner_ct, batch_or_dummy);

    auto sender = make_kernel(
        "kvd_port_sender.cpp",
        port_range,
        sender_ct,
        sender_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_1_default);
    auto unpacker = make_kernel(
        "kvd_port_unpacker.cpp",
        port_range,
        unpacker_ct,
        ring_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_0_default);
    auto planner = make_kernel(
        "kvd_planner.cpp",
        planner_range,
        planner_ct,
        ring_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_0_default);
    common_args(sender, p, t);
    common_args(unpacker, p, t);
    common_args(planner, p, t);

    const auto sync = virt(planner_cores[0]);
    for (uint32_t l = 0; l < lanes; ++l) {  // l: the lane
        for (uint32_t d = 0; d < kvd::kDirections; ++d) {
            const uint32_t pi = kvd::port_index(l, d);
            const auto& core = port_cores[pi];
            const Port& port = ports[pi];
            // sender
            std::vector<uint32_t> s;
            if (!port.present) {
                s = {0u};
            } else {
                const auto nb_node = mesh_device->get_fabric_node_id(port.neighbor);
                const auto nb_core = virt(place(port.neighbor).ports[kvd::port_index(l, d ^ 1)]);
                s = {
                    1u,
                    d,
                    l,
                    me,
                    port.eth_dir,
                    static_cast<uint32_t>(nb_node.chip_id),
                    static_cast<uint32_t>(*nb_node.mesh_id),
                    static_cast<uint32_t>(nb_core.x),
                    static_cast<uint32_t>(nb_core.y),
                    static_cast<uint32_t>(sync.x),
                    static_cast<uint32_t>(sync.y),
                    kSemOwnReady,
                    kSemUnpackDone,
                    kSemCreditOut};
                const uint32_t other[2] = {d < 2 ? 2u : 0u, d < 2 ? 3u : 1u};
                const bool stream_on[3] = {has(l, d ^ 1), has(l, other[1]), has(l, other[0])};
                for (uint32_t k = 0; k < 3; ++k) {
                    s.push_back(stream_on[k] ? 1u : 0u);
                    s.push_back(scratch.queue_page(pi, k));
                    s.push_back(kSemQTail0 + k);
                }
                s.push_back(scratch.own_base(pi));
                s.push_back(scratch.count_base + pi);
                if (use_mux) {
                    // lanes of link `link`: lane = sub * links + link; sub 0 is the mux's termination master
                    const uint32_t link = l % p.num_links, sub = l / p.num_links;
                    const auto mux_core = mine.muxes[link * kvd::kDirections + d];
                    ttnn::ccl::fabric_mux_connection_rt_args(
                        /*mux_connection_valid=*/true,
                        /*is_termination_master=*/sub == 0,
                        tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                        virt(mux_core),
                        /*worker_id=*/sub,
                        core,
                        *mux,
                        desc,
                        virt(port_cores[kvd::port_index(link, d)]),
                        s,
                        kSemMuxTermination);
                } else {
                    tt::tt_fabric::append_fabric_connection_rt_args(
                        *mesh_device, mesh_device->get_fabric_node_id(coord), nb_node, port.link_idx, desc, core, s);
                }
            }
            tt::tt_metal::KernelDescriptor::RTArgList srt;
            srt.append(s);
            sender.emplace_runtime_args(core, srt);
            // unpacker: packets from the neighbour in d (moving d ^ 1)
            std::vector<uint32_t> u = {port.present ? 1u : 0u, d, me, kSemUnpackDone, kSemCreditOut};
            const uint32_t move = d ^ 1;
            const uint32_t turn_plus = move < 2 ? 2u : 0u, turn_minus = move < 2 ? 3u : 1u;
            const uint32_t turn_stream = 1 + (move & 1);
            const struct {
                uint32_t dir, stream;
            } outs[3] = {{move, 0}, {turn_plus, turn_stream}, {turn_minus, turn_stream}};
            for (const auto& o : outs) {
                const bool on = port.present && has(l, o.dir);
                const auto consumer = virt(port_cores[kvd::port_index(l, o.dir)]);
                u.push_back(on ? 1u : 0u);
                u.push_back(scratch.queue_page(kvd::port_index(l, o.dir), o.stream));
                u.push_back(static_cast<uint32_t>(consumer.x));
                u.push_back(static_cast<uint32_t>(consumer.y));
                u.push_back(kSemQTail0 + o.stream);
            }
            tt::tt_metal::KernelDescriptor::RTArgList urt;
            urt.append(u);
            unpacker.emplace_runtime_args(core, urt);
        }
    }
    for (uint32_t i = 0; i < p.planners; ++i) {
        std::vector<uint32_t> a = {i, me, kSemGo, kSemOwnReady, present_mask};
        for (uint32_t pi = 0; pi < kvd::kMaxPorts; ++pi) {  // kMaxPorts pairs; ports past 4 x lanes are absent
            const auto c = pi < nports ? virt(port_cores[pi]) : CoreCoord{0, 0};
            a.push_back(static_cast<uint32_t>(c.x));
            a.push_back(static_cast<uint32_t>(c.y));
        }
        a.push_back(scratch.count_base);
        a.push_back(i == 0 ? 1u : 0u);
        for (uint32_t j = 0; j < p.planners; ++j) {
            const auto c = virt(planner_cores[j]);
            a.push_back(static_cast<uint32_t>(c.x));
            a.push_back(static_cast<uint32_t>(c.y));
        }
        tt::tt_metal::KernelDescriptor::RTArgList prt;
        prt.append(a);
        planner.emplace_runtime_args(planner_cores[i], prt);
    }
    (void)my_r;
    (void)my_c;

    // In the order of kSenderKernel, kUnpackerKernel, kPlannerKernel (then the mux, whose args are never patched).
    desc.kernels.push_back(std::move(sender));
    desc.kernels.push_back(std::move(unpacker));
    desc.kernels.push_back(std::move(planner));
    if (use_mux) {
        tt::tt_metal::KernelDescriptor mux_kernel;
        mux_kernel.kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp";
        mux_kernel.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        mux_kernel.core_ranges = mux_range;
        mux_kernel.compile_time_args = mux->get_fabric_mux_compile_time_args();
        mux_kernel.config = tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default};
        mux_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        for (uint32_t l = 0; l < p.num_links; ++l) {
            for (uint32_t d = 0; d < kvd::kDirections; ++d) {
                const Port& port = ports[kvd::port_index(l, d)];
                if (!port.present) {
                    continue;
                }
                const auto mux_core = mine.muxes[l * kvd::kDirections + d];
                tt::tt_metal::KernelDescriptor::RTArgList rt;
                rt.append(mux->get_fabric_mux_run_time_args(
                    *mesh_device,
                    mesh_device->get_fabric_node_id(coord),
                    mesh_device->get_fabric_node_id(port.neighbor),
                    port.link_idx,
                    desc,
                    mux_core));
                mux_kernel.emplace_runtime_args(mux_core, rt);
            }
        }
        desc.kernels.push_back(std::move(mux_kernel));
    }
    return desc;
}

void SparseKvDispatchProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const SparseKvDispatchParams& p,
    const SparseKvDispatchInputs& t,
    Tensor& /*output_tensor*/,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    for (auto k : {kSenderKernel, kUnpackerKernel, kPlannerKernel}) {
        auto& c = tt::tt_metal::GetCommonRuntimeArgs(program, k);
        patch_common(c, p, t);
    }
    // v3 with LANES=2: the helper readers (handle 4) read the barrier words from their common args too
    const char* design = std::getenv("KVD_DESIGN");
    if (design != nullptr && std::string(design) == "3") {
        auto kn = v3_knobs();
        kn.ppc = resolve_ppc(kn, p, t);
        uint32_t h = 4;
        if (kn.lanes == 2) {
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }
        if (kn.wsplit == 2 && !kn.ptrisc) {  // the NCRISC workers (PTRISC: handle 2, patched above)
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }
        if (kn.ppc == 2) {  // the NCRISC planners (no fused plan with PPC=2)
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }
        // the fused plan's common args 0-2 (indices, table, chunk start: tensor address or value) after each kernel's
        // own (16 or 0): tx, wk, planner, txr, wk1, then the plan-only kernels at 6 and 7; 5 is the TRISC kernel
        if (t.plan_indices.has_value()) {
            auto patch = [&](tt::tt_metal::KernelHandle k, uint32_t base) {
                auto& c = tt::tt_metal::GetCommonRuntimeArgs(program, k);
                c[base] = t.plan_indices->buffer()->address();
                c[base + 1] = t.table.buffer()->address();
                c[base + 2] = t.plan_chunk_start_tensor.has_value() ? t.plan_chunk_start_tensor->buffer()->address()
                                                                    : p.plan_chunk_start.value_or(0);
            };
            const std::array<uint32_t, 5> base = {16, 16, 16, 0, 16};
            for (uint32_t k = 0; k < base.size(); ++k) {
                patch(k, base[k]);
            }
            patch(6, 0);
            patch(7, 0);
        }
    }
}

SparseKvDispatchMeshWorkloadFactory::cached_mesh_workload_t SparseKvDispatchMeshWorkloadFactory::create_mesh_workload(
    const SparseKvDispatchParams& p,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SparseKvDispatchInputs& t,
    Tensor& output_tensor) {
    auto* mesh_device = t.input_tensor.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    for (const auto& range : tensor_coords.ranges()) {
        std::vector<tt::tt_metal::ProgramDescriptor> descriptors;
        g_union_fits = true;
        for (const auto& coord : range) {
            descriptors.push_back(SparseKvDispatchProgramFactory::create_descriptor(p, t, output_tensor, coord));
        }
        // (single_program: keep the uniform placement's one program, not per-chip programs: one enqueue)
        if (!g_union_fits && !p.single_program) {
            // the chips' port cores do not fit one program's grid: one program per chip, each with its own placement
            g_own_placement = true;
            for (const auto& coord : range) {
                workload.add_program(
                    ttnn::MeshCoordinateRange(coord),
                    tt::tt_metal::Program{
                        *mesh_device, SparseKvDispatchProgramFactory::create_descriptor(p, t, output_tensor, coord)});
                shared_variables[ttnn::MeshCoordinateRange(coord)] = {};
            }
            g_own_placement = false;
            continue;
        }
        if (range.shape().mesh_size() < 2) {
            workload.add_program(range, tt::tt_metal::Program{*mesh_device, descriptors.front()});
            shared_variables[range] = {};
            continue;
        }
        TT_FATAL(
            tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*mesh_device, range),
            "sparse_kv_dispatch runs one program per mesh, which needs per-device runtime args on {}",
            range);
        // A direction a chip lacks has shorter (idle) runtime args on its cores: zero padded, never read.
        ttnn::ProgramMergeOptions options;
        options.pad_runtime_args = true;
        auto merged = ttnn::merge_per_device_program_descriptors(descriptors, options);
        TT_FATAL(
            merged.has_value(),
            "sparse_kv_dispatch: the per-chip programs of {} differ beyond runtime-arg values (kernels, compile-time "
            "args, CBs or semaphores must be the same on every chip)",
            range);
        workload.add_program(range, tt::tt_metal::Program{*mesh_device, merged->descriptor});
        ttnn::apply_per_device_runtime_args(workload, range, merged->per_device_runtime_args);
        shared_variables[range] = {};
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void SparseKvDispatchMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const SparseKvDispatchParams& p,
    const SparseKvDispatchInputs& t,
    Tensor& output_tensor) {
    // (common runtime args only: the same on every chip, so set on the merged program as a whole)
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        SparseKvDispatchProgramFactory::override_runtime_arguments(program, p, t, output_tensor, std::nullopt);
    }
}

}  // namespace ttnn::operations::experimental::sparse_kv_push
