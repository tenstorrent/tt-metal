// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/per_device_program_merge.hpp"
#include "sparse_kv_dispatch_program_factory.hpp"
#include "sparse_kv_dispatch_device_operation.hpp"
#include "ttnn/operations/experimental/moe_block/common/mesh_routing.hpp"
#include "ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp"
#include "kernels/dispatch_common.hpp"
#include "kernels/worker_origin.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <internal/fabric.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/sparse_kv_dispatch_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Kernel handles (override_runtime_arguments patches the common args of 0..3)
constexpr tt::tt_metal::KernelHandle kTxKernel = 0, kWorkerKernel = 1, kWorkerKernel1 = 2, kReaderKernel = 3;
// CBs: ctrl, chunk start, rank, record, stage and pool first, in this order, on the whole grid or the port cores (the
// same L1 address on every core of every chip: remote cores address them); then each role's own.
constexpr uint32_t kCtrl = 0, kStage = 1, kPool = 2, kSend = 3, kInbox = 4, kRow = 5, kRank = 6, kRec = 7, kPlan = 8,
                   kReaderQueue = 9, kChooserScratch = 10, kChunkStart = 11;
// Program semaphores: the worker cores' planner release and NCRISC release; the TX cores' writer <-> reader words
constexpr uint32_t kSemGo = 0, kSemTxGo = 1, kSemFilled = 2, kSemDrained = 3, kSemReaderDone = 4, kSemWorkerGo = 5;
// Geometry defaults: workers a port, landing slots a class, staging slots a
// (port, class) (class 1 uses kFirstForwardClassDepth), class-0 staging slots a port, idle spins before partial slots
// go, rows a packet. The L1 fit lowers pool, rows a packet, then staging.
constexpr uint32_t kDefaultK = 3, kDefaultPool = 5, kDefaultStage = 2, kPstage = 4, kIdle = 64, kDefaultRows = 12;

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/dispatch/device/kernels/";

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

tt::tt_metal::KernelDescriptor make_kernel(
    const std::string& file,
    const CoreRangeSet& cores,
    std::vector<uint32_t> ct,
    tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs named_args,
    tt::tt_metal::DataMovementProcessor processor,
    tt::tt_metal::NOC noc) {
    tt::tt_metal::KernelDescriptor k;
    k.kernel_source = std::string(kKernelDir) + file;
    k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    k.core_ranges = cores;
    k.compile_time_args = std::move(ct);
    k.named_compile_time_args = std::move(named_args);
    k.config = tt::tt_metal::DataMovementConfigDescriptor{.processor = processor, .noc = noc};
    return k;
}

// Raw L1 regions use 64-byte pages and one extra page so kernels can align their base.
struct DispatchBuffer {
    enum Cores { Grid, Active, Port, Worker };
    uint32_t index;
    Cores cores;
    uint64_t payload_bytes;

    uint64_t allocated_bytes() const { return tt::round_up(payload_bytes, uint64_t{64}) + 64; }
};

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
    c.push_back(static_cast<uint32_t>(p.barrier_semaphore->address()));  // smuggled-rta-ok: semaphore
    c.push_back(static_cast<uint32_t>(p.inbox_semaphore->address()));    // smuggled-rta-ok: semaphore
    c.push_back(t.table.buffer());
    if (t.rank_table.has_value()) {  // 12: the rank table (not with natural_landing)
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
    if (t.chunk_start_tensor.has_value()) {  // 15: the chunk start (active_from)
        c.push_back(t.chunk_start_tensor->buffer());
    } else {
        c.push_back(0u);
    }
    k.emplace_common_runtime_args(c);
}

template <typename Args>
void patch_common(Args& c, const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    c[DispatchRuntimeArgs::input] = t.input_tensor.buffer()->address();
    c[DispatchRuntimeArgs::output] = t.output_tensor.buffer()->address();
    c[DispatchRuntimeArgs::inbox] = t.inbox.buffer()->address();
    c[DispatchRuntimeArgs::batch_index_tensor] =
        t.batch_index_tensor.has_value() ? t.batch_index_tensor->buffer()->address() : 0u;
    c[DispatchRuntimeArgs::layers_per_slot] = p.batch_slot_num_layers;
    c[DispatchRuntimeArgs::layer_index] = p.batch_slot_layer_idx;
    c[DispatchRuntimeArgs::batch_index] = p.batch_index;
    c[DispatchRuntimeArgs::fence_semaphore] = p.fence_semaphore->address();
    c[DispatchRuntimeArgs::arrived_semaphore] = p.arrived_semaphore->address();
    c[DispatchRuntimeArgs::barrier_semaphore] = p.barrier_semaphore->address();
    c[DispatchRuntimeArgs::inbox_semaphore] = p.inbox_semaphore->address();
    c[DispatchRuntimeArgs::plan_table] = t.table.buffer()->address();
    c[DispatchRuntimeArgs::rank_table] = t.rank_table.has_value() ? t.rank_table->buffer()->address() : 0u;
    c[DispatchRuntimeArgs::replay_buffer] = t.replay_buffer.has_value() ? t.replay_buffer->buffer()->address() : 0u;
    c[DispatchRuntimeArgs::replay_generation] = p.replay_generation;
    c[DispatchRuntimeArgs::chunk_start] =
        t.chunk_start_tensor.has_value() ? t.chunk_start_tensor->buffer()->address() : 0u;
}

// a port's directions: 2 a cyclic or longer axis, else 1 (an open axis of 2 chips) or 0 (one chip)
uint32_t max_ports(const KvDispatchMesh& mesh, uint32_t num_links) {
    auto axis = [](uint32_t n, bool wrap) -> uint32_t { return n <= 1 ? 0u : (wrap || n > 2 ? 2u : 1u); };
    return (axis(mesh.cols, mesh.wrap_x) + axis(mesh.rows, mesh.wrap_y)) * num_links;
}

// Classes: a row's hop generation is below (its first leg's hops) + (its turn's hops) <= the deepest span on X plus the
// deepest on Y (the span tables' largest forward or backward hop count; a line's is n - 1). Tighter than gmax + 1 (8 vs
// 10 on an 8x4 torus): fewer pools and staging classes in L1.
uint32_t hop_class_count(const KvDispatchMesh& mesh, const moe_block::SpanTables& spans) {
    auto deepest = [](uint32_t n, bool wrap, const std::vector<uint8_t>& ring) {
        if (!wrap) {
            return n - 1;
        }
        uint32_t m = 0;
        for (uint8_t e : ring) {
            m = std::max({m, static_cast<uint32_t>(e & 0xF), static_cast<uint32_t>(e >> 4)});
        }
        return m;
    };
    return std::min(
        mesh.gmax() + 1, deepest(mesh.cols, mesh.wrap_x, spans.xring) + deepest(mesh.rows, mesh.wrap_y, spans.yring));
}

// K: kDefaultK workers a port, fewer if the grid holds fewer (every port a TX and K workers)
uint32_t workers_per_port(const KvDispatchMesh& mesh, uint32_t num_links, size_t num_cores) {
    uint32_t K = kDefaultK;
    while (K > 1 && max_ports(mesh, num_links) * (1 + K) > num_cores) {
        --K;
    }
    return K;
}

// The producer limits, for P worker cores (2 P recorders a record header)
bool producer_counts_fit(uint32_t K, uint32_t P) {
    return K <= kMaxWorkersPerLink && P + 4 * K <= kMaxProducers && kDataMovementRiscs * P < kRecorderSlots;
}

struct ChipPlacement {
    std::array<const FabricDirection*, 4> dir{};
    std::array<std::array<CoreCoord, kMaxLinks>, 4> tx{};
    std::array<std::array<std::array<CoreCoord, kMaxWorkersPerLink>, kMaxLinks>, 4> w{};
    std::vector<CoreCoord> port_cores, worker_cores;
};

struct MeshPlacement {
    std::vector<ChipPlacement> chips;
    uint32_t workers_per_port;
    bool shared;
    uint32_t min_planners = UINT32_MAX, max_planners = 0;
    CoreCoord barrier;
    std::vector<uint32_t> destinations;
};

// A chip's NoC hop table (build_placement's port_hops: one row per port slot, direction * num_links + link, with a
// hop count per grid core; empty for an absent port) as the record the ranks exchange: row after row, `num_cores`
// words each, zeros for an absent port.
std::vector<uint32_t> encode_hop_table(const std::vector<std::vector<int64_t>>& hop_table, size_t num_cores) {
    std::vector<uint32_t> record(hop_table.size() * num_cores, 0);
    for (size_t port_slot = 0; port_slot < hop_table.size(); ++port_slot) {
        const auto& row = hop_table[port_slot];
        TT_FATAL(row.empty() || row.size() == num_cores, "sparse_kv_dispatch: hop row of {} cores", row.size());
        for (size_t core = 0; core < row.size(); ++core) {
            TT_FATAL(
                row[core] >= 0 && row[core] <= int64_t{std::numeric_limits<uint32_t>::max()},
                "sparse_kv_dispatch: NoC hop count {} out of range",
                row[core]);
            record[port_slot * num_cores + core] = static_cast<uint32_t>(row[core]);
        }
    }
    return record;
}

// The inverse of encode_hop_table for `chip`: a row for each port it has, empty for each it lacks.
std::vector<std::vector<int64_t>> decode_hop_table(
    std::span<const uint32_t> record, const ChipPlacement& chip, uint32_t num_links, size_t num_cores) {
    std::vector<std::vector<int64_t>> hop_table(kMeshDirections * num_links);
    for (uint32_t direction = 0; direction < kMeshDirections; ++direction) {
        if (chip.dir[direction] == nullptr) {
            continue;
        }
        for (uint32_t link = 0; link < num_links; ++link) {
            const size_t port_slot = direction * num_links + link;
            const auto row = record.subspan(port_slot * num_cores, num_cores);
            hop_table[port_slot].assign(row.begin(), row.end());
        }
    }
    return hop_table;
}

MeshPlacement build_placement(
    ttnn::MeshDevice* mesh_device, const FabricRoutes& routes, const SparseKvDispatchParams& p, bool request_shared) {
    const auto& view = mesh_device->get_view();
    const auto cores = corerange_to_cores(p.core_grid, std::nullopt, true);
    const uint32_t L = p.num_links, K = workers_per_port(routes.mesh, L, cores.size());
    MeshPlacement placement{
        .chips = std::vector<ChipPlacement>(routes.chips.size()),
        .workers_per_port = K,
        .shared = false,
        .barrier = {},
        .destinations = {}};
    auto& chips = placement.chips;
    // ---- Placement: every port role (TX(d, l) weight 2, its K workers weight 1) costs its NoC 1 hops to the port's
    // own Ethernet core; a chip's roles are assigned jointly (min-cost assignment).
    struct RoleRef {
        uint32_t d, l, k;
    };
    auto chip_roles = [&](const ChipPlacement& ch, uint32_t role) {  // this chip's roles of a type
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
    auto port_hops = [&](const ttnn::MeshCoordinate& at, const ChipPlacement& ch) {
        std::vector<std::vector<int64_t>> h(4 * L);
        auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                const auto eth = tt::tt_fabric::get_forwarding_eth_core(
                    *mesh_device,
                    mesh_device->get_fabric_node_id(at),
                    mesh_device->get_fabric_node_id(ch.dir[d]->neighbor),
                    ch.dir[d]->links[l]);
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
    // When set, the shared program's port roles take this block of an edge row and its worker roles stay off that
    // row: a core on the wrong side costs kOffRow, more than a chip's summed role hops.
    struct PortBlock {
        uint32_t row, first_column, last_column;
    };
    std::optional<PortBlock> port_block;
    constexpr int64_t kOffRow = 100'000;
    auto row_penalty = [&](uint32_t role, size_t j) -> int64_t {
        if (!port_block) {
            return 0;
        }
        const bool in_row = cores[j].y == port_block->row;
        const bool in_block = in_row && cores[j].x >= port_block->first_column && cores[j].x <= port_block->last_column;
        return (role == 0 ? !in_block : in_row) ? kOffRow : 0;
    };
    auto set_role = [&](ChipPlacement& ch, uint32_t role, const RoleRef& r, const CoreCoord& c) {
        (role == 0 ? ch.tx[r.d][r.l] : ch.w[r.d][r.l][r.k]) = c;
    };
    // a chip's roles of one type onto the given core indices: min-cost; returns the cost (and places them when asked)
    auto assign_type = [&](ChipPlacement* ch,
                           const ChipPlacement& chip,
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
                a[r][j] = role_weight(role) * hop[roles[r].d * L + roles[r].l][on[j]] + row_penalty(role, on[j]);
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
    // Assign port and worker roles together. The first chip's assignment also seeds the mesh-wide role labels.
    // `barrier`: a core index that must take one of the chip's worker roles (planner 0, the same core on every chip).
    // Returns the cost, which with a barrier carries a penalty that depends only on the chip's worker count.
    auto assign_chip =
        [&](const ChipPlacement& chip, const auto& hops, auto apply, std::optional<size_t> barrier = std::nullopt) {
            std::vector<std::pair<uint32_t, RoleRef>> roles;
            std::vector<std::vector<int64_t>> costs;
            for (uint32_t role = 0; role < 2; ++role) {
                for (const auto& r : chip_roles(chip, role)) {
                    roles.emplace_back(role, r);
                    auto& row = costs.emplace_back(hops[r.d * L + r.l]);
                    for (size_t j = 0; j < row.size(); ++j) {
                        row[j] = row[j] * role_weight(role) + row_penalty(role, j);
                        // every worker role but one off the barrier costs kForbidden, a TX role on it too
                        if (barrier && (role == 0) == (j == *barrier)) {
                            row[j] += kForbidden;
                        }
                    }
                }
            }
            TT_FATAL(roles.size() <= cores.size(), "sparse_kv_dispatch: too few grid cores for the port cores");
            int64_t total = 0;
            const auto columns = min_cost_assignment(costs, &total);
            for (size_t i = 0; i < roles.size(); ++i) {
                apply(roles[i].first, roles[i].second, columns[i]);
            }
            return total;
        };
    // A chip's ports come from the fabric routes, which cover the whole mesh; its NoC hops to them need the chip
    // itself, which only its owning host can query. So each rank computes the hop tables of its own chips and the ranks
    // exchange them (as the MoE block places its ports): every rank places every chip from the same numbers and builds
    // the same programs.
    for (const auto& coord : ttnn::MeshCoordinateRange(view.shape())) {
        const size_t chip_index = coord.to_linear_index(view.shape());
        for (const auto& route : routes.chips[chip_index]) {
            chips[chip_index].dir[route.port] = &route;
        }
        const auto node = mesh_device->get_fabric_node_id(coord);
        placement.destinations.push_back(static_cast<uint32_t>(node.chip_id));
        placement.destinations.push_back(static_cast<uint32_t>(*node.mesh_id));
    }
    const uint32_t words_per_chip = kMeshDirections * L * static_cast<uint32_t>(cores.size());
    const auto records = ttnn::operations::ccl::common::exchange_chip_records(
        *mesh_device,
        ttnn::operations::ccl::common::mesh_distributed_context(*mesh_device),
        words_per_chip,
        [&](const ttnn::MeshCoordinate& coord) {
            return encode_hop_table(port_hops(coord, chips[coord.to_linear_index(view.shape())]), cores.size());
        },
        // the records depend on the routes (fixed per mesh, fabric config and link count), the grid and the link count
        "sparse_kv_dispatch:" + p.core_grid.str() + ":links" + std::to_string(L) + ":fabric" +
            std::to_string(static_cast<int>(p.fabric_config)));
    std::vector<std::vector<std::vector<int64_t>>> hops;
    hops.reserve(chips.size());
    for (size_t chip_index = 0; chip_index < chips.size(); ++chip_index) {
        hops.push_back(decode_hop_table(records[chip_index], chips[chip_index], L, cores.size()));
    }
    // The shared program launches right after the KV cache write (a short program), which cannot hide the writing of
    // its kernel binaries: the dispatcher writes them once per kernel-group core range, and the device idles for them.
    // So on a rectangular grid, when an edge row fits them, its port roles take a block of adjacent cores on that row
    // (of every block on either edge, the one with the lowest summed port assignment cost) and its worker roles the
    // rows past it. That keeps the workers, the largest binaries, in one range when they fill those rows, and the ports
    // in one. Per-chip programs (the pre-send, beside attention, whose time grows with the context, and the fallback
    // when the chips' role counts differ) keep the unconstrained hop optimum, and so does the shared program when this
    // cannot apply (a perf choice only).
    if (request_shared && cores.size() == p.core_grid.bounding_box().size()) {
        const auto role_counts = [&](uint32_t role) {
            return std::ranges::minmax(
                chips | std::views::transform([&](const ChipPlacement& ch) { return chip_roles(ch, role).size(); }));
        };
        // (equal counts on every chip, else the chips share no placement)
        const auto [ports, ports_max] = role_counts(0);
        const auto [workers, workers_max] = role_counts(1);
        int64_t widest = 0;
        for (const auto& chip_hops : hops) {
            for (const auto& row : chip_hops) {
                for (const int64_t h : row) {
                    widest = std::max(widest, h);
                }
            }
        }
        const CoreRange box = p.core_grid.bounding_box();
        const size_t width = box.end_coord.x - box.start_coord.x + 1;
        // the penalty must outweigh a chip's summed role hops
        const bool applies = ports > 0 && ports == ports_max && workers == workers_max && ports <= width &&
                             workers <= cores.size() - width &&
                             static_cast<int64_t>(ports + workers) * role_weight(0) * widest < kOffRow;
        if (applies) {
            std::optional<PortBlock> best;  // searched with no row penalty: port_block stays unset until the end
            int64_t best_cost = 0;
            for (const size_t y : {box.start_coord.y, box.end_coord.y}) {
                for (size_t x = box.start_coord.x; x + ports <= box.end_coord.x + 1; ++x) {
                    std::vector<uint32_t> on;
                    for (uint32_t j = 0; j < cores.size(); ++j) {
                        if (cores[j].y == y && cores[j].x >= x && cores[j].x < x + ports) {
                            on.push_back(j);
                        }
                    }
                    int64_t cost = 0;
                    for (size_t c = 0; c < chips.size(); ++c) {
                        cost += assign_type(nullptr, chips[c], hops[c], 0, on);
                    }
                    if (!best || cost < best_cost) {
                        best_cost = cost;
                        best = PortBlock{
                            static_cast<uint32_t>(y), static_cast<uint32_t>(x), static_cast<uint32_t>(x + ports - 1)};
                    }
                }
            }
            port_block = best;
        }
    }
    // one program for the mesh: a role label per core (TX, worker or none), the same on every chip; each chip assigns
    // its roles of a type to that type's cores (min-cost). The labels start from the first chip's own
    // optimum and improve by pairwise swaps while the hops summed over the chips fall. False: some chip leaves a
    // labelled core unused (its workers must all run: each is a planner) or the roles do not fit.
    auto place_union = [&]() -> bool {
        std::array<uint32_t, 2> need{};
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
        assign_chip(
            chips.front(), hops.front(), [&](uint32_t role, const RoleRef&, size_t column) { label[column] = role; });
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
        // swap candidates: the labelled cores and the 2 x (port roles) cores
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
        for (size_t c = 0; c < chips.size(); ++c) {
            for (uint32_t role = 0; role < 2; ++role) {
                assign_type(&chips[c], chips[c], hops[c], role, on_type(role));
            }
        }
        return true;
    };
    placement.shared = request_shared && place_union();
    // Per chip (no shared program): each chip's own min-cost roles. Planner 0 (the barrier) must be one core that is a
    // worker on every chip; the chips' own optima need not share one (their hops differ with harvesting and with the
    // ports they have, e.g. a torus's line-axis edge rows). If they share none, every chip is placed again with a
    // worker on one barrier core: of the cores some chip already uses as a worker, the one with the lowest weighted NoC
    // hop cost over the mesh.
    auto place_chips = [&](std::optional<size_t> barrier) {
        int64_t total = 0;
        for (size_t i = 0; i < chips.size(); ++i) {
            total += assign_chip(
                chips[i],
                hops[i],
                [&](uint32_t role, const RoleRef& r, size_t column) { set_role(chips[i], role, r, cores[column]); },
                barrier);
        }
        return total;
    };
    auto chip_workers = [&](const ChipPlacement& chip) {
        std::set<size_t> on;
        for (const auto& r : chip_roles(chip, 1)) {
            on.insert(std::ranges::find(cores, chip.w[r.d][r.l][r.k]) - cores.begin());
        }
        return on;
    };
    std::optional<size_t> chosen_barrier;
    if (!placement.shared) {
        // per-chip programs keep the unconstrained hop optimum
        port_block.reset();
        place_chips(std::nullopt);
        std::set<size_t> common = chip_workers(chips.front()), candidates;
        for (const auto& chip : chips) {
            const auto on = chip_workers(chip);
            std::erase_if(common, [&](size_t j) { return !on.contains(j); });
            candidates.insert(on.begin(), on.end());
        }
        if (common.empty()) {
            std::optional<std::pair<int64_t, size_t>> best;
            for (const size_t j : candidates) {
                const int64_t cost = place_chips(j);
                if (!best || cost < best->first) {
                    best = {cost, j};
                }
            }
            TT_FATAL(best.has_value(), "sparse_kv_dispatch: no worker cores to place planner 0 on");
            place_chips(best->second);
            chosen_barrier = best->second;
        }
    }
    std::set<CoreCoord> common_workers;
    for (size_t i = 0; i < chips.size(); ++i) {
        auto& chip = chips[i];
        for (const auto& r : chip_roles(chip, 0)) {
            chip.port_cores.push_back(chip.tx[r.d][r.l]);
        }
        for (const auto& r : chip_roles(chip, 1)) {
            chip.worker_cores.push_back(chip.w[r.d][r.l][r.k]);
        }
        std::ranges::sort(chip.port_cores, std::less<CoreCoord>{});
        std::ranges::sort(chip.worker_cores, std::less<CoreCoord>{});
        if (i == 0) {
            common_workers.insert(chip.worker_cores.begin(), chip.worker_cores.end());
        } else {
            std::erase_if(common_workers, [&](CoreCoord c) {
                return !std::binary_search(chip.worker_cores.begin(), chip.worker_cores.end(), c);
            });
        }
        const uint32_t planners = chip.worker_cores.size();
        placement.min_planners = std::min(placement.min_planners, planners);
        placement.max_planners = std::max(placement.max_planners, planners);
    }
    TT_FATAL(!common_workers.empty(), "sparse_kv_dispatch: no worker core common to every chip for planner 0");
    placement.barrier = chosen_barrier ? cores[*chosen_barrier] : *common_workers.begin();
    TT_FATAL(common_workers.contains(placement.barrier), "sparse_kv_dispatch: planner 0 is not a worker on every chip");
    return placement;
}

const MeshPlacement& cached_placement(
    ttnn::MeshDevice* mesh_device, const FabricRoutes& routes, const SparseKvDispatchParams& p, bool request_shared) {
    // Fabric routes have a stable address for the lifetime of the process, including across mesh reshapes.
    using Key = std::tuple<const FabricRoutes*, std::string, bool>;
    static std::map<Key, MeshPlacement> cache;
    static std::mutex mutex;
    const Key key{&routes, p.core_grid.str(), request_shared};
    std::unique_lock lock(mutex);
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    lock.unlock();
    auto placement = build_placement(mesh_device, routes, p, request_shared);
    lock.lock();
    return cache.try_emplace(key, std::move(placement)).first->second;
}

tt::tt_metal::ProgramDescriptor create_descriptor(
    const SparseKvDispatchParams& p,
    const SparseKvDispatchInputs& t,
    const ttnn::MeshCoordinate& coord,
    const KvDispatchMesh& mesh,
    const MeshPlacement& placement,
    uint32_t hop_classes,
    const std::vector<uint32_t>& routing_args) {
    tt::tt_metal::ProgramDescriptor desc;
    auto* mesh_device = t.input_tensor.device();
    const uint32_t R = mesh.rows, C = mesh.cols, N = R * C, me = coord[0] * C + coord[1];
    const uint32_t L = p.num_links;
    const uint32_t K = placement.workers_per_port;
    const uint32_t G = hop_classes;
    TT_FATAL(G <= kMaxClasses && L <= kMaxLinks, "sparse_kv_dispatch: too many classes or links");
    const auto& mine = placement.chips[me];
    const auto& tx_cores = mine.port_cores;
    const auto& w_cores = mine.worker_cores;
    auto chip_planners = w_cores;
    std::iter_swap(
        chip_planners.begin(), std::lower_bound(chip_planners.begin(), chip_planners.end(), placement.barrier));
    const uint32_t P = chip_planners.size(), P_fit = placement.min_planners, P_max = placement.max_planners;
    TT_FATAL(producer_counts_fit(K, P), "sparse_kv_dispatch: {} workers a port, {} worker cores: too many", K, P);
    auto virt = [&](const CoreCoord& c) { return mesh_device->worker_core_from_logical_core(c); };
    std::vector<CoreCoord> all_cores = tx_cores;
    all_cores.insert(all_cores.end(), w_cores.begin(), w_cores.end());
    const auto tx_range = CoreRangeSet(ttsl::Span<const CoreCoord>(tx_cores));
    const auto w_range = CoreRangeSet(ttsl::Span<const CoreCoord>(w_cores));
    const uint32_t n_cores = static_cast<uint32_t>(all_cores.size());

    // geometry
    const uint32_t row_bytes = t.input_tensor.buffer()->aligned_page_size();
    const auto max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(*mesh_device));
    uint32_t B = 0;
    while (slot_rows_offset(B + 1) + (B + 1) * row_bytes <= max_payload) {
        ++B;
    }
    B = std::min(B, kDefaultRows);
    TT_FATAL(B >= 1, "sparse_kv_dispatch: a {} B row does not fit the {} B payload", row_bytes, max_payload);
    uint32_t pool = kDefaultPool, stage = kDefaultStage;
    // the landing: a row lands at its owner's run base + its rank (sparse_kv_plan's rank table)
    const uint32_t rank_page_words = rank_table_page_words(p.stripe_chunk);
    const uint32_t rank_page_bytes = rank_page_words * 4;
    const uint32_t inbox_slot = inbox_slot_bytes(p.max_rows, p.stripe_chunk, N);
    const uint32_t num_slots = t.input_tensor.padded_shape()[0];
    const uint32_t pages_per_slot = t.input_tensor.buffer()->num_pages() / num_slots;
    const bool has_batch = t.batch_index_tensor.has_value();
    const uint32_t owner_blocks = tt::div_up(p.max_rows / p.stripe_chunk, N);
    // Stamped arrivals (dispatch_common.hpp): packets land without the router's per-packet write flush, which
    // serialises every link. The stamp sits in row padding, so it needs 16 B of it (both tensors: the stamp also
    // reaches the output's rows, in their padding). A packet must be one NoC burst (Blackhole: 256 x 64 B,
    // noc_parameters.h): the router's local write is then a single NoC packet, whose flits land in order, so the
    // trailer stamp lands last. Blackhole only (Wormhole's burst is 8 KB).
    bool seq = false;
    {
        const uint32_t logical = std::max(
            t.input_tensor.logical_shape()[-1] * t.input_tensor.element_size(),
            t.output_tensor.logical_shape()[-1] * t.output_tensor.element_size());
        constexpr uint32_t kMaxNocBurstBlackhole = 16384;
        seq = t.input_tensor.device()->arch() == tt::ARCH::BLACKHOLE && max_payload <= kMaxNocBurstBlackhole &&
              row_bytes >= logical + 16 && t.output_tensor.buffer()->aligned_page_size() == row_bytes;
    }
    // The planner's line sets (one a dealt unit): the whole groups' share, plus 4 for the adaptive cold split (at most
    // ~2 units a planner) and the split hot groups. The kernel splits only within this.
    auto units_of = [&](uint32_t planners) { return tt::div_up(owner_blocks * (p.stripe_chunk / 32), planners) + 4; };
    const uint32_t planner_units = units_of(P);
    // Fit to the chip with the largest inbox so every chip chooses the same packet geometry.
    auto origin_offset = [&] { return tt::round_up(G * pool * plan_slot_bytes(B), 64u); };
    auto buffer_layout = [&](uint32_t inbox_units) {
        const uint64_t slot = slot_bytes(B, row_bytes);
        const uint32_t stage_slots = worker_stage_slots(G, stage) + 4 * kMaxLinks * kPstage;
        const uint64_t inbox = std::max<uint64_t>(inbox_slot, uint64_t{N} * 64 * (1ull + inbox_units));
        // The common buffers come first: remote workers and ports rely on the same L1 base on every chip.
        return std::array<DispatchBuffer, 12>{{
            {kCtrl, DispatchBuffer::Grid, kControlBufferBytes},
            // active_from: each data movement RISC's read of the chunk start (dispatch_active.hpp), its own 64 B
            {kChunkStart, DispatchBuffer::Grid, p.active_from != 0 ? uint64_t{kDataMovementRiscs} * 64 : 0u},
            {kRank, DispatchBuffer::Grid, uint64_t{rank_page_bytes} * (3 + 2 * std::max(B, kCopyBatchRows))},
            {kRec,
             DispatchBuffer::Grid,
             p.replay ? kReplayPageBytes + 2 * kDataMovementRiscs * kRecordBatchEntries * sizeof(OriginEntry) + 64
                      : 0u},
            {kStage, DispatchBuffer::Grid, slot * stage_slots},
            {kPool, DispatchBuffer::Active, slot * G * pool},
            {kReaderQueue, DispatchBuffer::Port, reader_queue_bytes()},
            {kChooserScratch, DispatchBuffer::Port, 4 * slot_chooser_scratch_words(K, P_max, G)},
            {kSend, DispatchBuffer::Port, std::max(send_cb_bytes(slot), tt::round_up(max_payload, 64) + 64)},
            {kPlan, DispatchBuffer::Worker, origin_offset() + origin_bytes()},
            {kInbox, DispatchBuffer::Worker, inbox},
            {kRow, DispatchBuffer::Worker, uint64_t{std::max(row_bytes, 64u)} * kCopyBatchRows},
        }};
    };
    const uint64_t l1_budget = sparse_kv_dispatch_l1_budget(mesh_device);
    const auto fit_units = units_of(P_fit);
    for (;;) {
        std::array<uint64_t, 4> bytes{};
        for (const auto& buffer : buffer_layout(fit_units)) {
            if (buffer.payload_bytes) {
                bytes[buffer.cores] += buffer.allocated_bytes();
            }
        }
        const auto needed = bytes[DispatchBuffer::Grid] + bytes[DispatchBuffer::Active] +
                            std::max(bytes[DispatchBuffer::Port], bytes[DispatchBuffer::Worker]);
        if (needed <= l1_budget) {
            break;
        }
        // Preserve overlap as long as possible: reduce landing depth, then rows per packet, then staging depth.
        if (pool > 2) {
            --pool;
        } else if (B > 4) {
            B = (B + 1) / 2;
        } else {
            TT_FATAL(
                stage > 1, "sparse_kv_dispatch: {} classes need {} B of L1, its budget is {} B", G, needed, l1_budget);
            --stage;
        }
    }
    const auto active_range = CoreRangeSet(ttsl::Span<const CoreCoord>(all_cores));
    const std::array ranges = {&p.core_grid, &active_range, &tx_range, &w_range};
    for (const auto& buffer : buffer_layout(planner_units)) {
        if (buffer.payload_bytes) {
            TT_FATAL(
                buffer.payload_bytes < (1u << 24),
                "sparse_kv_dispatch: a {} B CB does not fit L1",
                buffer.payload_bytes);
            desc.cbs.push_back(tt::tt_metal::CBDescriptor{
                .total_size = static_cast<uint32_t>(buffer.allocated_bytes()),
                .core_ranges = *ranges[buffer.cores],
                .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(buffer.index),
                    .data_format = tt::DataFormat::RawUInt8,
                    .page_size = 64}}},
            });
        }
    }
    const uint32_t pool_pages = G * pool;
    for (uint32_t id : {kSemGo, kSemWorkerGo}) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = w_range, .initial_value = 0});
    }
    for (uint32_t id : {kSemTxGo, kSemFilled, kSemDrained, kSemReaderDone}) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = tx_range, .initial_value = 0});
    }

    auto acc = [](std::vector<uint32_t>& ct, const Tensor& x) {
        tt::tt_metal::TensorAccessorArgs(x.mesh_tensor()).append_to(ct);
    };
    // Last on every data movement kernel: the chunk start's accessor (dispatch_active.hpp), at the named arg
    // chunk_start_args_base (without one, any valid accessor).
    const Tensor& chunk_start = t.chunk_start_tensor.has_value() ? *t.chunk_start_tensor : t.table;
    std::vector<uint32_t> tx_ct;
    acc(tx_ct, t.table);
    acc(tx_ct, t.inbox);
    tx_ct.insert(tx_ct.end(), placement.destinations.begin(), placement.destinations.end());
    const uint32_t tx_chunk_start_base = tx_ct.size();
    acc(tx_ct, chunk_start);
    std::vector<uint32_t> w_ct;
    acc(w_ct, t.output_tensor);
    acc(w_ct, t.rank_table.has_value() ? *t.rank_table : t.output_tensor);  // (any valid accessor without one)
    acc(w_ct, t.input_tensor);
    acc(w_ct, t.inbox);
    acc(w_ct, t.table);
    acc(w_ct, has_batch ? *t.batch_index_tensor : t.table);  // (any valid accessor without one)
    if (p.replay != 0) {
        acc(w_ct, *t.replay_buffer);
    }
    const uint32_t w_chunk_start_base = w_ct.size();
    acc(w_ct, chunk_start);
    std::vector<uint32_t> reader_ct;
    acc(reader_ct, chunk_start);
    auto tx = make_kernel(
        "port_sender.cpp",
        tx_range,
        tx_ct,
        {{"chip_count", N},
         {"links_per_direction", L},
         {"workers_per_link", K},
         {"hop_class_count", G},
         {"rows_per_packet", B},
         {"row_bytes", row_bytes},
         {"stripe", p.stripe_chunk},
         {"inbox_slot_bytes", inbox_slot},
         {"max_payload", max_payload},
         {"owner_blocks_max", owner_blocks},
         {"cb_ctrl", kCtrl},
         {"cb_send", kSend},
         {"sem_go", kSemTxGo},
         {"sem_filled", kSemFilled},
         {"sem_drained", kSemDrained},
         {"reader_done_semaphore", kSemReaderDone},
         {"skip_exchange", p.skip_exchange},
         {"active_from", p.active_from},
         {"chunk_start_cb", kChunkStart},
         {"sequence_stamps", seq},
         {"sequence_parallel_axis", p.sp_axis},
         {"mesh_rows", R},
         {"mesh_columns", C},
         {"chunk_start_args_base", tx_chunk_start_base}},
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_1_default);
    for (const auto& define :
         tt::tt_metal::internal::get_fabric_kernel_defines(*mesh_device, tt::tt_fabric::FabricApiType::Mesh)) {
        tx.defines.push_back(define);
    }
    const tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs worker_options = {
        {"chip_count", N},
        {"planner_count", P},
        {"hop_class_count", G},
        {"rows_per_packet", B},
        {"pool", pool},
        {"stage", stage},
        {"row_bytes", row_bytes},
        {"stripe", p.stripe_chunk},
        {"cb_ctrl", kCtrl},
        {"cb_stage", kStage},
        {"cb_pool", kPool},
        {"idle_flush", kIdle},
        {"worker_go_semaphore", kSemWorkerGo},
        {"part", p.part},
        {"replay_mode", p.replay},
        {"sequence_stamps", seq},
        {"skip_exchange", p.skip_exchange},
        {"sequence_parallel_axis", p.sp_axis},
        {"mesh_rows", R},
        {"mesh_columns", C},
        {"output_rows", t.output_tensor.padded_shape()[2]},
        {"planner_units", planner_units},
        {"worker_plan_cb", kPlan},
        {"worker_plan_slots", pool_pages},
        {"origin_offset", origin_offset()},
        {"link_count", L},
        {"origin_stage_depth", kPstage},
        {"core_count", n_cores},
        {"start_semaphore", kSemGo},
        {"inbox_slot_bytes", inbox_slot},
        {"pages_per_slot", pages_per_slot},
        {"has_batch_index", has_batch},
        {"slot_count", num_slots},
        {"owner_blocks", owner_blocks},
        {"inbox_cb", kInbox},
        {"row_cb", kRow},
        {"record_cb", kRec},
        {"rank_page_words", rank_page_words},
        {"rank_cb", kRank},
        {"active_from", p.active_from},
        {"chunk_start_cb", kChunkStart},
        {"natural_landing", p.natural_landing},
        {"chunk_start_args_base", w_chunk_start_base}};
    auto wk = make_kernel(
        "worker.cpp",
        w_range,
        w_ct,
        worker_options,
        tt::tt_metal::DataMovementProcessor::RISCV_0,
        tt::tt_metal::NOC::RISCV_0_default);
    auto wk1 = make_kernel(
        "worker.cpp",
        w_range,
        w_ct,
        worker_options,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_1_default);
    wk.named_compile_time_args.emplace_back("class_parity", 0);
    wk1.named_compile_time_args.emplace_back("class_parity", 1);
    auto reader_kernel = make_kernel(
        "port_reader.cpp",
        tx_range,
        reader_ct,
        {{"links_per_direction", L},
         {"workers_per_link", K},
         {"planner_count", P},
         {"rows_per_packet", B},
         {"row_bytes", row_bytes},
         {"cb_ctrl", kCtrl},
         {"cb_stage", kStage},
         {"cb_send", kSend},
         {"reader_queue_cb", kReaderQueue},
         {"sem_go", kSemTxGo},
         {"sem_filled", kSemFilled},
         {"sem_drained", kSemDrained},
         {"reader_done_semaphore", kSemReaderDone},
         {"sequence_stamps", seq},
         {"active_from", p.active_from},
         {"chunk_start_cb", kChunkStart},
         {"chunk_start_args_base", 0}},
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_0_default);
    common_args(tx, p, t);
    common_args(wk, p, t);
    common_args(wk1, p, t);
    common_args(reader_kernel, p, t);  // (the chunk start, active_from)

    const auto bar = virt(chip_planners[0]);  // (planner 0: the chip barrier and the inbox word, the same core on
                                              // every chip)
    std::map<CoreCoord, std::vector<uint32_t>> tx_rt, reader_args, w_rt;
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
        const auto neighbor_coord = mine.dir[d]->neighbor;
        const ChipPlacement& neighbor_placement = placement.chips[neighbor_coord[0] * C + neighbor_coord[1]];
        const auto neighbor_node = mesh_device->get_fabric_node_id(neighbor_coord);
        for (uint32_t l = 0; l < L; ++l) {
            // TX(d, l): the writer
            std::vector<uint32_t> a = {
                static_cast<uint32_t>(bar.x),
                static_cast<uint32_t>(bar.y),
                l,
                me,
                mine.dir[d]->eth_direction,
                static_cast<uint32_t>(neighbor_node.chip_id),
                static_cast<uint32_t>(*neighbor_node.mesh_id)};
            const auto neighbor_sender = virt(neighbor_placement.tx[opposite_direction(d)][l]);
            a.push_back(neighbor_sender.x);
            a.push_back(neighbor_sender.y);
            a.push_back(bar.x);  // (the neighbour's planner 0: the same core)
            a.push_back(bar.y);
            for (uint32_t k = 0; k < K; ++k) {
                const auto c = virt(neighbor_placement.w[opposite_direction(d)][l][k]);
                a.push_back(c.x);
                a.push_back(c.y);
            }
            tt::tt_fabric::append_fabric_connection_rt_args(
                *mesh_device,
                mesh_device->get_fabric_node_id(coord),
                neighbor_node,
                mine.dir[d]->links[l],
                desc,
                mine.tx[d][l],
                a);
            tx_rt[mine.tx[d][l]] = a;
            // the reader and its chooser: d, l, my workers W(f, l, k) (producers P + f K + k; absent: 0),
            // their count
            std::vector<uint32_t> r = {d, l};
            for (uint32_t f = 0; f < 4; ++f) {
                for (uint32_t k = 0; k < K; ++k) {
                    const auto c = mine.dir[f] ? virt(mine.w[f][l][k]) : CoreCoord{0, 0};
                    r.push_back(c.x);
                    r.push_back(c.y);
                }
            }
            r.push_back(faces * K);
            reader_args[mine.tx[d][l]] = r;
            // WorkerRuntimeArgs for each worker on this link.
            for (uint32_t k = 0; k < K; ++k) {
                std::vector<uint32_t> w = {
                    static_cast<uint32_t>(bar.x),
                    static_cast<uint32_t>(bar.y),
                    d,
                    k,
                    me,
                    worker_producer(P, K, d, k),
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
                for (uint32_t q = 0; q < 4 * kMaxLinks; ++q) {
                    const uint32_t dq = q / L, lq = q % L;
                    const auto c = q < 4 * L && mine.dir[dq] ? virt(mine.tx[dq][lq]) : CoreCoord{0, 0};
                    w.push_back(c.x);
                    w.push_back(c.y);
                }
                w_rt[mine.w[d][l][k]] = w;
            }
        }
    }
    auto emit = [](tt::tt_metal::KernelDescriptor& k, const std::map<CoreCoord, std::vector<uint32_t>>& rt_of) {
        for (const auto& [c, v] : rt_of) {
            tt::tt_metal::KernelDescriptor::RTArgList rt;
            rt.append(v);
            k.emplace_runtime_args(c, rt);
        }
    };
    emit(tx, tx_rt);
    emit(reader_kernel, reader_args);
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
        reader_kernel.named_compile_time_args.emplace_back(
            "coordinate_args_base", reader_kernel.common_runtime_args.size());
        reader_kernel.emplace_common_runtime_args(c);
        for (const auto& core : all_cores) {
            const auto v = virt(core);
            c.push_back(v.x);
            c.push_back(v.y);
        }
        for (auto* k : {&wk, &wk1}) {
            k->named_compile_time_args.emplace_back("coordinate_args_base", k->common_runtime_args.size());
            k->emplace_common_runtime_args(c);
        }
    }
    for (auto* k : {&tx, &wk, &wk1, &reader_kernel}) {
        k->opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
    }
    desc.kernels.push_back(std::move(tx));             // kTxKernel
    desc.kernels.push_back(std::move(wk));             // kWorkerKernel
    desc.kernels.push_back(std::move(wk1));            // kWorkerKernel1
    desc.kernels.push_back(std::move(reader_kernel));  // kReaderKernel
    auto trisc_kernel = [&](const char* file,
                            const CoreRangeSet& on,
                            std::vector<uint32_t> ct,
                            tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs options,
                            const auto& rt_of) {
        tt::tt_metal::KernelDescriptor k;
        k.kernel_source = std::string(kKernelDir) + file;
        k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = on;
        k.compile_time_args = std::move(ct);
        k.named_compile_time_args = std::move(options);
        k.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        k.config = tt::tt_metal::ComputeConfigDescriptor{};
        emit(k, rt_of);
        desc.kernels.push_back(std::move(k));
    };
    // the TX cores' TRISC: the reader's choice; the workers' TRISCs: decode and own-row routing (no common args)
    trisc_kernel(
        "port_slot_chooser_trisc.cpp",
        tx_range,
        {},
        {{"links_per_direction", L},
         {"workers_per_link", K},
         {"planner_count", P},
         {"hop_class_count", G},
         {"rows_per_packet", B},
         {"pool", pool},
         {"stage", stage},
         {"row_bytes", row_bytes},
         {"cb_ctrl", kCtrl},
         {"cb_pool", kPool},
         {"reader_queue_cb", kReaderQueue},
         {"origin_stage_depth", kPstage},
         {"scratch_cb", kChooserScratch}},
        reader_args);
    trisc_kernel(
        "worker_routing_trisc.cpp",
        w_range,
        routing_args,
        {{"chip_count", N},
         {"mesh_rows", R},
         {"mesh_columns", C},
         {"wrap_columns", mesh.wrap_x},
         {"wrap_rows", mesh.wrap_y},
         {"hop_class_count", G},
         {"rows_per_packet", B},
         {"pool", pool},
         {"row_bytes", row_bytes},
         {"stripe", p.stripe_chunk},
         {"cb_ctrl", kCtrl},
         {"cb_pool", kPool},
         {"cb_plan", kPlan},
         {"planner_count", P},
         {"link_count", L},
         {"origin_offset", origin_offset()},
         {"part", p.part},
         {"replay_mode", p.replay},
         {"sequence_stamps", seq}},
        w_rt);
    return desc;
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

uint32_t minimum_port_cores(const KvDispatchMesh& mesh, uint32_t num_links) {
    return max_ports(mesh, num_links) * 2;  // (a TX and one worker a port)
}

bool dispatch_geometry_fits(const KvDispatchMesh& mesh, uint32_t num_links, size_t num_cores) {
    const uint32_t K = workers_per_port(mesh, num_links, num_cores);
    const auto spans = moe_block::span_subs(mesh.rows, mesh.cols, mesh.wrap_x, mesh.wrap_y);
    const uint32_t G = hop_class_count(mesh, spans);
    // (P at most: every port's K workers on cores of their own)
    return G <= kMaxClasses && num_links <= kMaxLinks && producer_counts_fit(K, max_ports(mesh, num_links) * K);
}

SparseKvDispatchMeshWorkloadFactory::cached_mesh_workload_t SparseKvDispatchMeshWorkloadFactory::create_mesh_workload(
    const SparseKvDispatchParams& p,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SparseKvDispatchInputs& t,
    Tensor& /*output_tensor*/) {
    auto* mesh_device = t.input_tensor.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    const auto& routes = fabric_routes(mesh_device, p.num_links);
    const auto& mesh = routes.mesh;
    const auto spans = moe_block::span_subs(mesh.rows, mesh.cols, mesh.wrap_x, mesh.wrap_y);
    const uint32_t hop_classes = hop_class_count(mesh, spans);
    std::vector<uint32_t> routing_args(spans.xring.begin(), spans.xring.end());
    routing_args.insert(routing_args.end(), spans.yring.begin(), spans.yring.end());
    // One placement for every range: a chip's programs address its neighbours' cores, and on a mesh shared by several
    // hosts each host launches only on its own chips, so a placement chosen per range could differ between hosts (and
    // every rank must reach the collective in build_placement, even one with no range here).
    const auto& placement = cached_placement(mesh_device, routes, p, p.single_program);
    for (const auto& range : tensor_coords.ranges()) {
        const bool merge_range = placement.shared && range.shape().mesh_size() >= 2;
        std::vector<tt::tt_metal::ProgramDescriptor> descriptors;
        for (const auto& coord : range) {
            auto descriptor = create_descriptor(p, t, coord, mesh, placement, hop_classes, routing_args);
            if (merge_range) {
                descriptors.push_back(std::move(descriptor));
            } else {
                workload.add_program(ttnn::MeshCoordinateRange(coord), tt::tt_metal::Program{*mesh_device, descriptor});
                shared_variables[ttnn::MeshCoordinateRange(coord)] = {};
            }
        }
        if (!merge_range) {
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
    Tensor& /*output_tensor*/) {
    // (common runtime args only: the same on every chip)
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        for (auto kernel : {kTxKernel, kWorkerKernel, kWorkerKernel1, kReaderKernel}) {
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, kernel), p, t);
        }
    }
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
