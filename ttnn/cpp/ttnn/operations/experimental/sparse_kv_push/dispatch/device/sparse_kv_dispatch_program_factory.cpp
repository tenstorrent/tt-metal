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

// Kernel handles (override_runtime_arguments patches the common args of 0..2)
constexpr tt::tt_metal::KernelHandle kTxKernel = 0, kWorkerKernel = 1, kWorkerKernel1 = 2;
// CBs: ctrl, rank, record, stage and pool first, in this order, on the whole grid or the port cores (the same L1
// address on every core of every chip: remote cores address them); then each role's own.
constexpr uint32_t kCtrl = 0, kStage = 1, kPool = 2, kSend = 3, kInbox = 4, kRow = 5, kRank = 6, kRec = 7, kPlan = 8,
                   kRq = 9, kTxScr = 10;
// Program semaphores: the worker cores' planner release and NCRISC release; the TX cores' writer <-> reader words
constexpr uint32_t kSemGo = 0, kSemTxGo = 1, kSemFilled = 2, kSemDrained = 3, kSemRdone = 4, kSemWgo = 5;
// Geometry defaults (GLM real top-k on 8x4 and 4x4 tori): workers a port, landing slots a class, staging slots a
// (port, class) (class 1: kvd3::kStage1), class-0 staging slots a port, idle spins before partial slots go, rows a
// packet. The L1 fit lowers pool, rows a packet, then staging.
constexpr uint32_t kDefaultK = 3, kDefaultPool = 5, kDefaultStage = 2, kPstageDefault = 4, kIdle = 64,
                   kDefaultRows = 12;
constexpr uint32_t kCopyBatchRows = 8;  // (kvd3_worker.cpp kCopyBatch)

// Placement mode between SparseKvDispatchMeshWorkloadFactory and the per-chip descriptors (same thread): a program
// per chip, each with its own placement (the default), or one program for the mesh (single_program), which needs every
// chip's port cores on the same cores, every one of them in use on every chip.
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
    if (t.rank_table.has_value()) {  // 12: the rank table (compact landing)
        c.push_back(t.rank_table->buffer());
    } else {
        c.push_back(0u);
    }
    if (t.replay_buffer.has_value()) {  // 13: the routing record (replay)
        c.push_back(t.replay_buffer->buffer());
    } else {
        c.push_back(0u);
    }
    c.push_back(p.replay_generation);  // 14: the plan build's generation (replay)
    k.emplace_common_runtime_args(c);
}

template <typename Args>
void patch_common(Args& c, const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    c[0] = t.input_tensor.buffer()->address();
    c[1] = t.output_tensor.buffer()->address();
    c[2] = t.inbox.buffer()->address();
    c[3] = t.batch_index_tensor.has_value() ? t.batch_index_tensor->buffer()->address() : 0u;
    c[4] = p.batch_slot_num_layers;
    c[5] = p.batch_slot_layer_idx;
    c[6] = p.batch_index;
    c[7] = p.fence_semaphore->address();
    c[8] = p.arrived_semaphore->address();
    c[9] = p.credit_semaphore->address();
    c[10] = p.inbox_semaphore->address();
    c[11] = t.table.buffer()->address();
    c[12] = t.rank_table.has_value() ? t.rank_table->buffer()->address() : 0u;
    c[13] = t.replay_buffer.has_value() ? t.replay_buffer->buffer()->address() : 0u;
    c[14] = p.replay_generation;
}

// a port's directions: 2 a cyclic or longer axis, else 1 (an open axis of 2 chips) or 0 (one chip)
uint32_t max_ports(const KvDispatchMesh& mesh, uint32_t num_links) {
    auto axis = [](uint32_t n, bool wrap) -> uint32_t { return n <= 1 ? 0u : (wrap || n > 2 ? 2u : 1u); };
    return (axis(mesh.cols, mesh.wrap_x) + axis(mesh.rows, mesh.wrap_y)) * num_links;
}

// Classes: a row's hop generation is below (its first leg's hops) + (its turn's hops) <= the deepest span on X plus the
// deepest on Y (the span tables' largest forward or backward hop count; a line's is n - 1). Tighter than gmax + 1 (8 vs
// 10 on an 8x4 torus): fewer pools and staging classes in L1.
uint32_t kvd3_classes(const KvDispatchMesh& mesh) {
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
    return std::min(mesh.gmax() + 1, deepest(mesh.cols, mesh.wrap_x) + deepest(mesh.rows, mesh.wrap_y));
}

// K: kDefaultK workers a port, fewer if the grid holds fewer (every port a TX and K workers)
uint32_t kvd3_workers_per_port(const KvDispatchMesh& mesh, uint32_t num_links, size_t num_cores) {
    uint32_t K = std::getenv("KVD_K") != nullptr ? std::stoul(std::getenv("KVD_K")) : kDefaultK;  // SCRATCH
    while (K > 1 && max_ports(mesh, num_links) * (1 + K) > num_cores) {
        --K;
    }
    return K;
}

// The TX chooser's stack bound and the producer limits, for P worker cores
bool kvd3_counts_fit(uint32_t K, uint32_t P, uint32_t G) {
    return K <= kvd3::kMaxK && P + 4 * K <= kvd3::kMaxProducers && 2 * P < 63 && (P + 4 * K) * G <= 640;
}

tt::tt_metal::ProgramDescriptor create_descriptor_impl(
    const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t, const ttnn::MeshCoordinate& coord) {
    using tt::tt_metal::distributed::MeshCoordinate;
    tt::tt_metal::ProgramDescriptor desc;
    auto* mesh_device = t.input_tensor.device();
    const auto& view = mesh_device->get_view();
    const uint32_t N = view.shape().mesh_size();
    const auto mesh = kv_dispatch_mesh(mesh_device, p.num_links);
    const uint32_t R = mesh.rows, C = mesh.cols;
    const uint32_t me = ttnn::operations::ccl::common::get_linearized_index(coord, view);
    const uint32_t G = kvd3_classes(mesh);
    const uint32_t L = p.num_links;
    const auto cores = corerange_to_cores(p.core_grid, std::nullopt, true);
    const uint32_t K = kvd3_workers_per_port(mesh, L, cores.size());
    TT_FATAL(G <= kvd3::kMaxClasses && L <= kvd::kMaxLinks, "sparse_kv_dispatch: too many classes or links");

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
    // per chip: TX(d, l) and W(d, l, k) (the workers receiving from the neighbour in d on link l)
    struct Chip {
        std::array<std::optional<FabricDirection>, 4> dir;
        std::array<std::array<CoreCoord, kvd::kMaxLinks>, 4> tx{};
        std::array<std::array<std::array<CoreCoord, kvd3::kMaxK>, kvd::kMaxLinks>, 4> w{};
    };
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
    using CoreKey = std::pair<size_t, size_t>;
    auto key_of = [](const CoreCoord& c) { return CoreKey{c.x, c.y}; };
    const auto mesh_coords = tt::tt_metal::distributed::MeshCoordinateRange(view.shape());
    std::map<std::pair<uint32_t, uint32_t>, Chip> placed;
    std::array<std::set<CoreKey>, 2> role_cores;  // 0 TX, 1 workers: this program's cores of the role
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
    // ---- Placement: every port role (TX(d, l) weight 2, its K workers weight 1) costs its NoC 1 hops to the port's
    // own Ethernet core; a chip's roles are assigned jointly (min-cost assignment).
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
    // hops[q][i]: core i's NoC 1 hops to port q = d * L + l's Ethernet core (absent ports: empty)
    auto port_hops = [&](const MeshCoordinate& at, const Chip& ch) {
        std::vector<std::vector<int64_t>> h(4 * L);
        auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                const auto eth = *eth_of(at, ch, d, l);
                const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                    *dev, eth, tt::tt_metal::NOC::NOC_1);
                auto& row = h[d * L + l];
                for (const auto& c : cores) {
                    row.push_back(static_cast<int64_t>(
                        (c == closest.logical_coord ? 0u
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
        (role == 0 ? ch.tx[r.d][r.l] : ch.w[r.d][r.l][r.k]) = c;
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
                a[r][j] = role_weight(role) * hop[roles[r].d * L + roles[r].l][on[j]];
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
    // a program per chip: every chip's port roles at once over the grid's cores
    auto place_own = [&]() {
        placed.clear();
        for (const auto& at : mesh_coords) {
            Chip& ch = placed[{at[0], at[1]}];
            ch.dir = dirs_of(at);
            const auto hop = port_hops(at, ch);
            std::vector<std::pair<uint32_t, RoleRef>> roles;
            for (uint32_t role = 0; role < 2; ++role) {
                for (const auto& r : chip_roles(ch, role)) {
                    roles.emplace_back(role, r);
                }
            }
            TT_FATAL(roles.size() <= cores.size(), "sparse_kv_dispatch: too few grid cores for the port cores");
            std::vector<std::vector<int64_t>> a(roles.size(), std::vector<int64_t>(cores.size()));
            for (size_t r = 0; r < roles.size(); ++r) {
                const auto& [role, rr] = roles[r];
                for (size_t j = 0; j < cores.size(); ++j) {
                    a[r][j] = role_weight(role) * hop[rr.d * L + rr.l][j];
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            for (size_t r = 0; r < roles.size(); ++r) {
                set_role(ch, roles[r].first, roles[r].second, cores[col[r]]);
            }
        }
    };
    // one program for the mesh: a role label per core (TX, worker or none), the same on every chip; each chip assigns
    // its roles of a type to that type's cores (min-cost). The labels start from the chip with the most ports' own
    // optimum and improve by pairwise swaps while the hops summed over the chips fall. False: some chip leaves a
    // labelled core unused (its workers must all run: each is a planner) or the roles do not fit.
    auto place_union = [&]() -> bool {
        placed.clear();
        std::vector<Chip> chips;
        std::vector<std::vector<std::vector<int64_t>>> hops;
        for (const auto& at : mesh_coords) {
            Chip ch;
            ch.dir = dirs_of(at);
            hops.push_back(port_hops(at, ch));
            chips.push_back(ch);
        }
        std::array<uint32_t, 2> need{};
        size_t richest = 0;
        for (size_t c = 0; c < chips.size(); ++c) {
            for (uint32_t role = 0; role < 2; ++role) {
                const uint32_t n = chip_roles(chips[c], role).size();
                if (c > 0 && n != need[role]) {
                    return false;  // (a chip with fewer ports would leave cores of the union idle)
                }
                need[role] = n;
            }
        }
        const uint32_t n_port = need[0] + need[1];
        if (n_port > cores.size()) {
            return false;
        }
        std::vector<uint32_t> label(cores.size(), 2);  // (2: no port role)
        {
            std::vector<std::vector<int64_t>> a;
            std::vector<uint32_t> slot_role;
            for (uint32_t role = 0; role < 2; ++role) {
                for (const auto& r : chip_roles(chips[richest], role)) {
                    std::vector<int64_t> row(cores.size());
                    for (size_t j = 0; j < cores.size(); ++j) {
                        row[j] = role_weight(role) * hops[richest][r.d * L + r.l][j];
                    }
                    a.push_back(row);
                    slot_role.push_back(role);
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            for (size_t r = 0; r < col.size(); ++r) {
                label[col[r]] = slot_role[r];
            }
        }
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
            int64_t s = 0;
            for (size_t c = 0; c < chips.size(); ++c) {
                s += assign_type(nullptr, chips[c], hops[c], role, on);
            }
            return s;
        };
        std::array<int64_t, 2> cost{type_cost(0), type_cost(1)};
        // swap candidates (a large grid: a few seconds otherwise): the labelled cores and the 2 x (port roles) cores
        // nearest any chip's Ethernet cores
        std::vector<uint32_t> cand;
        {
            std::vector<std::pair<int64_t, uint32_t>> near;
            for (uint32_t j = 0; j < cores.size(); ++j) {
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
            for (uint32_t j = 0; j < cores.size(); ++j) {
                if (label[j] < 2) {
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
                    const int64_t ci = ri < 2 ? type_cost(ri) : 0, cj = rj < 2 ? type_cost(rj) : 0;
                    const int64_t before = (ri < 2 ? cost[ri] : 0) + (rj < 2 ? cost[rj] : 0);
                    if (ci + cj < before) {
                        if (ri < 2) {
                            cost[ri] = ci;
                        }
                        if (rj < 2) {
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
        for (const auto& at : mesh_coords) {
            Chip ch = chips[c];
            for (uint32_t role = 0; role < 2; ++role) {
                assign_type(&ch, chips[c], hops[c], role, on_type(role));
            }
            ++c;
            placed[{at[0], at[1]}] = ch;
        }
        return true;
    };
    // Placement walks the fabric of every chip (directions, Ethernet cores, NoC hops): computed once per mesh, grid and
    // geometry, and reused by every chip's descriptor and every later program build (the fabric cannot change while a
    // mesh is open; a mesh reopened with another fabric config gets another key).
    struct PlacementMemo {
        std::map<std::pair<uint32_t, uint32_t>, Chip> placed;
        bool fits = true;
    };
    static std::map<std::string, PlacementMemo> placement_memo;
    std::string chips;  // (the mesh's shape and chips: a reshaped mesh keeps its pointer and id)
    for (const auto& at : mesh_coords) {
        chips += fmt::format("{},", mesh_device->get_fabric_node_id(at).chip_id);
    }
    const std::string memo_key = fmt::format(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),
        mesh_device->id(),
        view.shape(),
        chips,
        L,
        static_cast<uint32_t>(tt::tt_fabric::GetFabricConfig()),
        p.core_grid.str(),
        K,
        g_own_placement ? "own" : "union");
    bool fits = true;
    if (auto it = placement_memo.find(memo_key); it != placement_memo.end()) {
        placed = it->second.placed;
        fits = it->second.fits;
    } else {
        if (g_own_placement) {
            place_own();
        } else {
            fits = place_union();
        }
        placement_memo[memo_key] = PlacementMemo{placed, fits};
    }
    if (!fits) {
        g_union_fits = false;  // (the mesh factory builds a program per chip instead)
        return desc;
    }
    auto place = [&](const MeshCoordinate& at) -> const Chip& { return placed.at({at[0], at[1]}); };
    const Chip& mine = place(coord);
    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t l = 0; l < L && mine.dir[d]; ++l) {
            role_cores[0].insert(key_of(mine.tx[d][l]));
            for (uint32_t k = 0; k < K; ++k) {
                role_cores[1].insert(key_of(mine.w[d][l][k]));
            }
        }
    }
    // Planners: one a worker core, planner i on chip_planners[i]. Planner 0 is the inbox and barrier core, which other
    // chips' TX cores address by its coordinates on their own chip: a worker core of every chip.
    std::vector<CoreCoord> chip_planners;
    for (const auto& [x, y] : role_cores[1]) {
        chip_planners.emplace_back(x, y);
    }
    const uint32_t P = chip_planners.size();
    {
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
        TT_FATAL(!common.empty(), "sparse_kv_dispatch: no worker core common to every chip for planner 0");
        const CoreCoord p0(common.begin()->first, common.begin()->second);
        auto it = std::find(chip_planners.begin(), chip_planners.end(), p0);
        TT_FATAL(it != chip_planners.end(), "sparse_kv_dispatch: planner 0's core is not this chip's worker");
        std::iter_swap(chip_planners.begin(), it);
    }
    // (the TX chooser keeps per-producer, per-class counts on its TRISC's stack: (P + 4 K) x G words, kept small)
    TT_FATAL(
        kvd3_counts_fit(K, P, G),
        "sparse_kv_dispatch: {} workers a port, {} worker cores, {} classes: too many",
        K,
        P,
        G);
    // The packet geometry (rows a packet, pool and staging depths) must be the same on every chip: a TX addresses its
    // neighbour's landing slots by its own. Fit it to the chip with the fewest planners (the largest line sets).
    uint32_t P_fit = P;
    for (const auto& [_, ch] : placed) {
        uint32_t n = 0;
        for (uint32_t d = 0; d < 4; ++d) {
            n += ch.dir[d] ? L * K : 0;
        }
        P_fit = std::min(P_fit, n);
    }
    auto virt = [&](const CoreCoord& c) { return mesh_device->worker_core_from_logical_core(c); };

    auto sorted_cores = [](const std::set<CoreKey>& keys) {
        std::vector<CoreCoord> v;
        for (const auto& [x, y] : keys) {
            v.emplace_back(x, y);
        }
        return v;
    };
    const std::vector<CoreCoord> tx_cores = sorted_cores(role_cores[0]), w_cores = sorted_cores(role_cores[1]);
    std::vector<CoreCoord> all_cores = tx_cores;
    all_cores.insert(all_cores.end(), w_cores.begin(), w_cores.end());
    const auto tx_range = to_range_set(tx_cores);
    const auto w_range = to_range_set(w_cores);
    const uint32_t n_cores = static_cast<uint32_t>(all_cores.size());

    // geometry
    const uint32_t row_bytes = t.input_tensor.buffer()->aligned_page_size();
    const auto max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    uint32_t B = 0;
    while (kvd::slot_rows_offset(B + 1) + (B + 1) * row_bytes <= max_payload) {
        ++B;
    }
    B = std::min(B, p.rows_per_packet != 0 ? p.rows_per_packet : kDefaultRows);
    TT_FATAL(B >= 1, "sparse_kv_dispatch: a {} B row does not fit the {} B payload", row_bytes, max_payload);
    uint32_t sbytes = kvd::slot_bytes(B, row_bytes);
    uint32_t pool = kDefaultPool, stage = kDefaultStage;
    const uint32_t kPstage =
        std::getenv("KVD_PSTAGE") != nullptr ? std::stoul(std::getenv("KVD_PSTAGE")) : kPstageDefault;  // SCRATCH
    if (const char* pm = std::getenv("KVD_POOL_MAX"); pm != nullptr) {                                  // SCRATCH
        pool = std::min<uint32_t>(pool, std::stoul(pm));
    }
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
    // Stamped arrivals (KVD_SEQ, kvd3_common.hpp): packets land without the router's per-packet write flush, which
    // serialises every link at ~0.25 us a packet (K3.1 1M, 7168 B: 1051 -> 838 us). The stamp sits in row padding, so
    // it needs 16 B of it (both tensors: the stamp also reaches the output's rows, in their padding). A packet must be
    // one NoC burst (Blackhole: 256 x 64 B, noc_parameters.h): the router's local write is then a single NoC packet,
    // whose flits land in order, so the trailer stamp lands last. Blackhole only (Wormhole's burst is 8 KB).
    bool seq = false;
    {
        const uint32_t logical = std::max(
            t.input_tensor.logical_shape()[-1] * t.input_tensor.element_size(),
            t.output_tensor.logical_shape()[-1] * t.output_tensor.element_size());
        constexpr uint32_t kMaxNocBurstBlackhole = 16384;
        seq = t.input_tensor.device()->arch() == tt::ARCH::BLACKHOLE && max_payload <= kMaxNocBurstBlackhole &&
              row_bytes >= logical + 16 && t.output_tensor.buffer()->aligned_page_size() == row_bytes;
    }
    const bool txr_stats = seq && std::getenv("KVD_STATS") != nullptr;  // SCRATCH (the chooser's timeline)
    // The planner's line sets (one a dealt unit): the whole groups' share, plus 4 for the adaptive cold split (at most
    // ~2 units a planner) and the split hot groups. The kernel splits only within this.
    auto units_of = [&](uint32_t planners) { return tt::div_up(owner_blocks * (p.stripe_chunk / 32), planners) + 4; };
    const uint32_t planner_units = units_of(P);
    const uint32_t inbox_bytes = std::max(inbox_slot, N * 64 + planner_units * N * 64);
    const uint32_t inbox_fit_bytes = std::max(inbox_slot, N * 64 + units_of(P_fit) * N * 64);
    // the routing record's L1 (replay): its header page, then a batch of 64 entries a DM RISC
    constexpr uint32_t kRecBytes = 4096 + 4 * 64 * 16;  // (page 0, then a batch a stream (prefix, rest) a RISC)
    auto stage_pages = [&]() { return kvd3::worker_stage_slots(G, stage) + 4 * kvd::kMaxLinks * kPstage; };
    auto plan_bytes = [&]() {  // the plan CB: a plan a landing slot, then the origin area
        return tt::round_up(G * pool * kvd3::plan_slot_bytes(B), 64u) + kvd3::origin_bytes();
    };
    // (on the whole grid, not just this chip's cores: a CB's base is the L1 high-water mark of the cores it is on, and
    // the placed cores differ by chip; on the grid it is the same on every chip)
    const auto& grid_range = p.core_grid;
    // Fit the landing and staging CBs to the free L1, [allocator base, lowest live L1 buffer) as sparse_sdpa_msa
    // computes it: both scale with the classes G and the slot size. Cheapest first: pool depth to 2, then fewer rows a
    // packet, halving to 4, and staging depth last (1 is ~6x slower: TX and workers stop overlapping).
    {
        auto cb = [&](uint64_t bytes) { return tt::round_up(bytes, uint64_t{64}); };
        const uint64_t l1_base = mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
        const uint64_t l1_end = l1_base + mesh_device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
        const uint64_t l1_top =
            std::min<uint64_t>(mesh_device->lowest_occupied_compute_l1_address().value_or(l1_end), l1_end);
        const uint64_t free_l1 = l1_top - l1_base;
        auto need = [&]() {
            const uint64_t base =
                cb(4 * kvd3::kCtrlWords) +
                (compact ? cb(uint64_t{rank_page_bytes} * (3 + 2 * std::max(B, kCopyBatchRows))) : 0) +
                (p.replay != 0 ? cb(kRecBytes + 64) : 0) + cb(uint64_t{sbytes} * stage_pages()) +
                cb(uint64_t{sbytes} * G * pool);
            const uint64_t send =
                cb(std::max<uint64_t>(kvd3::send_cb_bytes(sbytes), tt::round_up(max_payload, 64) + 64)) +
                cb(kvd3::rq_bytes() + 64) + cb(4 * kvd3::txr_scratch_words(K, P, G, txr_stats));
            const uint64_t worker = cb(plan_bytes() + 64) + cb(inbox_fit_bytes + 64) +
                                    cb(uint64_t{std::max(row_bytes, 64u)} * kCopyBatchRows + 64);
            return base + std::max(send, worker);
        };
        while (need() > free_l1 && (pool > 2 || B > 4 || stage > 1)) {
            if (pool > 2) {
                --pool;
            } else if (B > 4) {
                B = (B + 1) / 2;
                sbytes = kvd::slot_bytes(B, row_bytes);
            } else {
                --stage;
            }
        }
        if (std::getenv("KVD_LOG_GEOM") != nullptr) {  // SCRATCH
            log_warning(
                tt::LogOp,
                "KVDGEOM part {} replay {} G {} K {} B {} pool {} stage {} need {} free_l1 {} (l1_top {:#x}) | "
                "stage_pages {} "
                "sbytes {} plan {} origin {} inbox_fit {} send {} rec {}",
                p.part,
                p.replay,
                G,
                K,
                B,
                pool,
                stage,
                need(),
                free_l1,
                l1_top,
                stage_pages(),
                sbytes,
                plan_bytes(),
                kvd3::origin_bytes(),
                inbox_fit_bytes,
                std::max<uint64_t>(kvd3::send_cb_bytes(sbytes), tt::round_up(max_payload, 64) + 64) + kvd3::rq_bytes() +
                    64,
                kRecBytes);
        }
        TT_FATAL(
            need() <= free_l1,
            "sparse_kv_dispatch: {} classes do not fit L1 ({} B needed at stage 1, pool 2; {} B free)",
            G,
            need(),
            free_l1);
    }
    add_cb(desc, grid_range, kCtrl, 4 * kvd3::kCtrlWords, 1);
    if (compact) {  // compact landing: the run bases (page 0), then the rank pages of a slot's (or copy batch's) rows
        add_cb(desc, grid_range, kRank, rank_page_bytes, 3 + 2 * std::max(B, kCopyBatchRows));  // (2 RISCs, + 64 B)
    }
    if (p.replay != 0) {  // (+ 64 B: the kernel aligns its base to 64)
        add_cb(desc, grid_range, kRec, 64, kRecBytes / 64 + 1);
    }
    add_cb(desc, grid_range, kStage, sbytes, stage_pages());
    const uint32_t pool_pages = G * pool;
    add_cb(desc, to_range_set(all_cores), kPool, sbytes, pool_pages);
    add_cb(desc, tx_range, kRq, 64, tt::div_up(kvd3::rq_bytes(), 64u));
    add_cb(desc, tx_range, kTxScr, 64, tt::div_up(4 * kvd3::txr_scratch_words(K, P, G, txr_stats), 64u));
    add_cb(
        desc,
        tx_range,
        kSend,
        std::max(kvd3::send_cb_bytes(sbytes), tt::round_up(max_payload, 64) + 64),
        1);  // the reader->writer ring, credits, descriptors
    add_cb(desc, w_range, kPlan, 64, tt::div_up(plan_bytes(), 64u));
    add_cb(desc, w_range, kInbox, inbox_bytes, 1);
    add_cb(desc, w_range, kRow, std::max(row_bytes, 64u), kCopyBatchRows);
    for (uint32_t id : {kSemGo, kSemWgo}) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = w_range, .initial_value = 0});
    }
    for (uint32_t id : {kSemTxGo, kSemFilled, kSemDrained, kSemRdone}) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = tx_range, .initial_value = 0});
    }

    tt::tt_metal::KernelDescriptor::Defines defines = {
        {"KVD_XRING", join(ring_span_table(C, mesh.wrap_x))},
        {"KVD_YRING", join(ring_span_table(R, mesh.wrap_y))},
        {"KVD_PART", std::to_string(p.part)},  // which rows of each requester this call sends
        {"KVD_SKIP_XCHG", p.skip_exchange ? "1" : "0"},
        {"KVD_SP_AXIS", std::to_string(p.sp_axis)},  // owner o <-> physical chip: kvd3_common.hpp owner_chip
        {"KVD_ROWS", std::to_string(R)},
        {"KVD_COLS", std::to_string(C)},
        {"KVD3_PLANNER_UNITS", std::to_string(planner_units)},
        {"KVD3_CB_RQ", std::to_string(kRq)},
        {"KVD3_CB_WPLAN", std::to_string(kPlan)},
        {"KVD3_WPLAN_SLOTS", std::to_string(pool_pages)},
        {"KVD3_ORIGIN_OFF", std::to_string(tt::round_up(pool_pages * kvd3::plan_slot_bytes(B), 64u))},
        {"KVD3_PT_P", std::to_string(P)},
        {"KVD3_PT_L", std::to_string(L)},
        {"KVD3_PT_PSTAGE", std::to_string(kPstage)},
        {"KVD3_PT_NCORES", std::to_string(n_cores)},
        {"KVD3_PT_SEM_GO", std::to_string(kSemGo)},
        {"KVD3_PT_INBOX_SLOT", std::to_string(inbox_slot)},
        {"KVD3_PT_PAGES_PER_SLOT", std::to_string(pages_per_slot)},
        {"KVD3_PT_HAS_BATCH", has_batch ? "1" : "0"},
        {"KVD3_PT_NUM_SLOTS", std::to_string(num_slots)},
        {"KVD3_PT_OWNER_BLOCKS", std::to_string(owner_blocks)},
        {"KVD3_PT_CB_INBOX", std::to_string(kInbox)},
        {"KVD3_PT_CB_ROW", std::to_string(kRow)},
    };
    if (seq) {
        defines.emplace_back("KVD_SEQ", "1");
        if (std::getenv("KVD_STATS") != nullptr) {  // SCRATCH
            defines.emplace_back("KVD_STATS", "1");
        }
    }
    if (p.replay != 0) {
        defines.emplace_back("KVD_REPLAY", std::to_string(p.replay));
        defines.emplace_back("KVD_CB_REC", std::to_string(kRec));
    }
    if (compact) {
        defines.emplace_back("KVD_COMPACT", "1");
        defines.emplace_back("KVD_RANK_PAGE_WORDS", std::to_string(rank_page_words));
        defines.emplace_back("KVD_CB_RANK", std::to_string(kRank));
    }
    if (std::getenv("KVD_FASTCOPY") != nullptr) {  // SCRATCH (lever 1): merged onward copies, one-packet writes
        defines.emplace_back("KVD_FASTCOPY", "1");
    }
    if (std::getenv("KVD_COUNT_END") != nullptr) {  // SCRATCH (a): count-based termination instead of the END chain
        defines.emplace_back("KVD_COUNT_END", "1");
        if (const char* fa = std::getenv("KVD_FLUSH_AGE"); fa != nullptr) {
            defines.emplace_back("KVD_FLUSH_AGE", fa);
        }
    }
    if (std::getenv("KVD_REC_FLUSHED") != nullptr) {  // SCRATCH: record batches without the write barrier
        defines.emplace_back("KVD_REC_FLUSHED", "1");
    }
    if (std::getenv("KVD_WPOSTED") != nullptr) {  // SCRATCH: posted landing writes
        defines.emplace_back("KVD_WPOSTED", "1");
    }
    if (std::getenv("KVD_WSORT") != nullptr) {  // SCRATCH: landing writes by bank, then page
        defines.emplace_back("KVD_WSORT", "1");
    }
    if (const char* wr = std::getenv("KVD_WRATE"); wr != nullptr) {  // SCRATCH: landing bytes per 1000 cycles
        defines.emplace_back("KVD_WRATE", wr);
    }
    for (const char* abl : {"KVD_ABL_NOLAND", "KVD_ABL_NOREAD"}) {  // SCRATCH: DRAM traffic ablations (wrong rows)
        if (std::getenv(abl) != nullptr) {
            defines.emplace_back(abl, "1");
        }
    }
    if (std::getenv("KVD_FAST_PROLOGUE") != nullptr) {  // SCRATCH: replay without the slices' headers and lines
        defines.emplace_back("KVD_FAST_PROLOGUE", "1");
    }
    if (const char* geff = std::getenv("KVD_GEFF"); geff != nullptr && p.part == 2) {  // SCRATCH: classes in use
        defines.emplace_back("KVD_GEFF", geff);
    }
    if (const char* ls = std::getenv("KVD_LSTREAM"); ls != nullptr) {  // SCRATCH: stream the planner lines
        defines.emplace_back("KVD_LSTREAM", ls);
    }
    if (const char* rp = std::getenv("KVD_RPUB"); rp != nullptr) {  // SCRATCH: routed rows between ring publishes
        defines.emplace_back("KVD_RPUB", rp);
    }
    if (const char* ob = std::getenv("KVD_OBUDGET"); ob != nullptr) {  // SCRATCH: own rows a busy pass
        defines.emplace_back("KVD_OBUDGET", ob);
    }
    if (const char* md = std::getenv("KVD_MAX_DEPTH"); md != nullptr) {  // SCRATCH: cap the tree depth (order choice)
        defines.emplace_back("KVD_MAX_DEPTH", md);
    }
    auto tx_defines = defines;
    {
        std::vector<uint32_t> chip_ids, mesh_ids;
        for (const auto& c : mesh_coords) {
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
    std::vector<uint32_t> tx_ct = {
        N,
        L,
        K,
        G,
        B,
        row_bytes,
        p.stripe_chunk,
        inbox_slot,
        max_payload,
        owner_blocks,
        kCtrl,
        kSend,
        kSemTxGo,
        kSemFilled,
        kSemDrained,
        kSemRdone};
    acc(tx_ct, t.table);
    acc(tx_ct, t.inbox);
    const std::vector<uint32_t> txr_ct = {
        L, K, P, B, row_bytes, kCtrl, kStage, kSend, kRq, kSemTxGo, kSemFilled, kSemDrained, kSemRdone};
    std::vector<uint32_t> w_ct = {
        N,      R,     C,         mesh.wrap_x ? 1u : 0u, mesh.wrap_y ? 1u : 0u, K,     P,      G,     B,
        pool,   stage, row_bytes, p.stripe_chunk,        owner_slot_rows,       kCtrl, kStage, kPool, kIdle,
        0u,  // class parity (BRISC)
        kSemWgo};
    acc(w_ct, t.output_tensor);
    acc(w_ct, compact ? *t.rank_table : t.output_tensor);  // (the rank table; any valid accessor without one)
    acc(w_ct, t.input_tensor);
    acc(w_ct, t.inbox);
    acc(w_ct, t.table);
    acc(w_ct, has_batch ? *t.batch_index_tensor : t.table);  // (any valid accessor without one)
    if (p.replay != 0) {
        acc(w_ct, *t.replay_buffer);
    }
    auto w_ct1 = w_ct;
    w_ct1[18] = 1;  // the NCRISC serves the odd classes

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
        defines,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_0_default);
    auto wk1 = make_kernel(
        "kvd3_worker.cpp",
        w_range,
        w_ct1,
        defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_1_default);
    auto txr = make_kernel(
        "kvd3_txr.cpp",
        tx_range,
        txr_ct,
        defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_0_default);
    common_args(tx, p, t);
    common_args(wk, p, t);
    common_args(wk1, p, t);

    const auto bar = virt(chip_planners[0]);  // (planner 0: the chip barrier and the inbox word, the same core on
                                              // every chip)
    // Per core: every core of a role starts idle, then this chip's own cores get their real args.
    std::map<CoreKey, std::vector<uint32_t>> tx_rt, txr_rt, w_rt;
    {
        const std::vector<uint32_t> idle = {0u, static_cast<uint32_t>(bar.x), static_cast<uint32_t>(bar.y)};
        for (const auto& c : tx_cores) {
            tx_rt[key_of(c)] = idle;
            txr_rt[key_of(c)] = {0u};
        }
        for (const auto& c : w_cores) {
            w_rt[key_of(c)] = idle;
        }
    }
    uint32_t ports_present = 0;
    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t l = 0; l < L; ++l) {
            ports_present |= (mine.dir[d] ? 1u : 0u) << (d * L + l);
        }
    }
    uint32_t faces = 0, tx_present = 0;  // (bit d: TX(d, l) exists)
    for (uint32_t f = 0; f < 4; ++f) {
        faces += mine.dir[f] ? 1 : 0;
        tx_present |= (mine.dir[f] ? 1u : 0u) << f;
    }
    for (uint32_t d = 0; d < 4; ++d) {
        if (!mine.dir[d]) {
            continue;
        }
        const auto nb = *neighbour_of(coord, d);
        const Chip& nbc = place(nb);
        const auto nb_node = mesh_device->get_fabric_node_id(nb);
        for (uint32_t l = 0; l < L; ++l) {
            // TX(d, l): the writer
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
            a.push_back(bar.x);  // (the neighbour's planner 0: the same core)
            a.push_back(bar.y);
            for (uint32_t k = 0; k < K; ++k) {
                const auto c = virt(nbc.w[d ^ 1][l][k]);
                a.push_back(c.x);
                a.push_back(c.y);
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
            // the reader and its chooser: present, d, l, my workers W(f, l, k) (producers P + f K + k; absent: 0),
            // their count
            std::vector<uint32_t> r = {1u, d, l};
            for (uint32_t f = 0; f < 4; ++f) {
                for (uint32_t k = 0; k < K; ++k) {
                    const auto c = mine.dir[f] ? virt(mine.w[f][l][k]) : CoreCoord{0, 0};
                    r.push_back(c.x);
                    r.push_back(c.y);
                }
            }
            r.push_back(faces * K);
            txr_rt[key_of(mine.tx[d][l])] = r;
            // W(d, l, k) (kvd3_common.hpp kWArgPi)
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
                // this core as planner pi: its index, the ports, the TX core of each port
                const uint32_t pi = static_cast<uint32_t>(
                    std::find(chip_planners.begin(), chip_planners.end(), mine.w[d][l][k]) - chip_planners.begin());
                TT_FATAL(pi < P, "sparse_kv_dispatch: worker core {} is no planner", mine.w[d][l][k]);
                w.push_back(pi);
                w.push_back(ports_present);
                for (uint32_t q = 0; q < 4 * kvd::kMaxLinks; ++q) {
                    const uint32_t dq = q / L, lq = q % L;
                    const auto c = q < 4 * L && mine.dir[dq] ? virt(mine.tx[dq][lq]) : CoreCoord{0, 0};
                    w.push_back(c.x);
                    w.push_back(c.y);
                }
                w_rt[key_of(mine.w[d][l][k])] = w;
            }
        }
    }
    for (const auto& [c, v] : w_rt) {  // (every worker core is a planner: it must run here)
        TT_FATAL(v[0] == 1, "sparse_kv_dispatch: a worker core idles on chip {}", coord);
    }
    auto emit = [](tt::tt_metal::KernelDescriptor& k, const std::map<CoreKey, std::vector<uint32_t>>& rt_of) {
        for (const auto& [c, v] : rt_of) {
            tt::tt_metal::KernelDescriptor::RTArgList rt;
            rt.append(v);
            k.emplace_runtime_args(CoreCoord(c.first, c.second), rt);
        }
    };
    emit(tx, tx_rt);
    emit(txr, txr_rt);
    emit(wk, w_rt);
    emit(wk1, w_rt);
    {  // the planners' coordinates (planner 0 is the barrier), then every core of the op (planner 0's release): the
       // same on every core, so common args after the kernel's own
        tt::tt_metal::KernelDescriptor::RTArgList c;
        for (const auto& core : chip_planners) {
            const auto v = virt(core);
            c.push_back(v.x);
            c.push_back(v.y);
        }
        txr.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(txr.common_runtime_args.size()));
        txr.emplace_common_runtime_args(c);
        for (const auto& core : all_cores) {
            const auto v = virt(core);
            c.push_back(v.x);
            c.push_back(v.y);
        }
        for (auto* k : {&wk, &wk1}) {
            k->defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(k->common_runtime_args.size()));
            k->emplace_common_runtime_args(c);
        }
    }
    for (auto* k : {&tx, &wk, &wk1, &txr}) {
        k->opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
    }
    desc.kernels.push_back(std::move(tx));   // kTxKernel
    desc.kernels.push_back(std::move(wk));   // kWorkerKernel
    desc.kernels.push_back(std::move(wk1));  // kWorkerKernel1
    desc.kernels.push_back(std::move(txr));  // (no common args to patch)
    auto trisc_kernel = [&](const char* file, const CoreRangeSet& on, std::vector<uint32_t> ct, const auto& rt_of) {
        tt::tt_metal::KernelDescriptor k;
        k.kernel_source = std::string(kKernelDir) + file;
        k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = on;
        k.compile_time_args = std::move(ct);
        k.defines = defines;
        k.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        k.config = tt::tt_metal::ComputeConfigDescriptor{};
        emit(k, rt_of);
        desc.kernels.push_back(std::move(k));
    };
    // the TX cores' TRISC: the reader's choice; the workers' TRISCs: decode and own-row routing (no common args)
    trisc_kernel(
        "kvd3_txr_trisc.cpp",
        tx_range,
        {L, K, P, G, B, pool, stage, row_bytes, kCtrl, kPool, kRq, kPstage, kTxScr},
        txr_rt);
    trisc_kernel(
        "kvd3_worker_trisc.cpp",
        w_range,
        {N,
         R,
         C,
         mesh.wrap_x ? 1u : 0u,
         mesh.wrap_y ? 1u : 0u,
         G,
         B,
         pool,
         row_bytes,
         p.stripe_chunk,
         owner_slot_rows,
         kCtrl,
         kPool,
         kPlan},
        w_rt);
    return desc;
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

uint32_t kvd3_min_port_cores(const KvDispatchMesh& mesh, uint32_t num_links) {
    return max_ports(mesh, num_links) * 2;  // (a TX and one worker a port)
}

bool kvd3_geometry_fits(const KvDispatchMesh& mesh, uint32_t num_links, size_t num_cores) {
    const uint32_t K = kvd3_workers_per_port(mesh, num_links, num_cores);
    const uint32_t G = kvd3_classes(mesh);
    // (P at most: every port's K workers on cores of their own)
    return G <= kvd3::kMaxClasses && num_links <= kvd::kMaxLinks &&
           kvd3_counts_fit(K, max_ports(mesh, num_links) * K, G);
}

tt::tt_metal::ProgramDescriptor SparseKvDispatchProgramFactory::create_descriptor(
    const SparseKvDispatchParams& p,
    const SparseKvDispatchInputs& t,
    Tensor& /*output_tensor*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "sparse_kv_dispatch programs are per device");
    return create_descriptor_impl(p, t, *mesh_dispatch_coordinate);
}

void SparseKvDispatchProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const SparseKvDispatchParams& p,
    const SparseKvDispatchInputs& t,
    Tensor& /*output_tensor*/,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    for (auto k : {kTxKernel, kWorkerKernel, kWorkerKernel1}) {
        patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, k), p, t);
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
        g_union_fits = p.single_program && range.shape().mesh_size() >= 2;
        if (g_union_fits) {  // one program: the union placement, if every chip's cores fit it
            for (const auto& coord : range) {
                descriptors.push_back(SparseKvDispatchProgramFactory::create_descriptor(p, t, output_tensor, coord));
                if (!g_union_fits) {
                    break;
                }
            }
        }
        if (!g_union_fits) {  // a program per chip, each with its own placement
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
        TT_FATAL(
            tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*mesh_device, range),
            "sparse_kv_dispatch's single program needs per-device runtime args on {}",
            range);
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
    // (common runtime args only: the same on every chip)
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        SparseKvDispatchProgramFactory::override_runtime_arguments(program, p, t, output_tensor, std::nullopt);
    }
}

}  // namespace ttnn::operations::experimental::sparse_kv_push
