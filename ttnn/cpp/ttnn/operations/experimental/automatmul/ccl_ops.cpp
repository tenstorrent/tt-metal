// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ccl_ops.hpp"

#include <cstring>
#include <mutex>
#include <stdexcept>

#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif
#include <tt-metalium/experimental/fabric/fabric.hpp>
#if __has_include(<tt-metalium/workload/legacy/tensor_accessor_args.hpp>)  // tt-metal main
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#else
#include <tt-metalium/tensor_accessor_args.hpp>
#endif

#include "automatmul.hpp"
#include "die_contour.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "device/amm_hw.hpp"
#include "device/amm_debug.hpp"
#include "device/amm_guard.hpp"
#include "device/amm_dram_audit.hpp"
#include "device/amm_lock_scheme.hpp"  // GCL2: FabricScope
#include "device/arg_tables.hpp"
#include "device/automatmul_device_operation.hpp"
#include "device/ccl/ccl_program.hpp"
#include "device/ccl/rs_tern.hpp"
#include "device/model/clock.hpp"
#include "device/model/call_path.hpp"  // GCL2: cb_room_from_allocator
#include "device/model/planner.hpp"
#include "native_matmul.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/all_gather/all_gather.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"  // GCL4 (C8): the chunks route
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/eltwise/ternary/ternary.hpp"  // GCL5 (C9): the RS addcmul off a ring
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/reduce_scatter_minimal_async.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "weight_prep.hpp"

namespace ttnn::experimental::automatmul {

namespace prim = ttnn::experimental::prim::automatmul;
namespace cost = prim::cost;
namespace ccl = prim::ccl;
using tt::tt_metal::distributed::MeshCoordinate;
using tt::tt_metal::distributed::MeshDevice;

constexpr uint32_t ARENA_CCL_KB = 32;  // _dispatch.ARENA_CCL_KB (X7): the collectives' tables, reserved at prep

// ------------------------------------------------------------------------------------------------ fabric (compat)
namespace {
// tt-metal 27250736+ resolves fabric connections in a mesh device's context (mesh-first overloads); older trees do not
template <typename M, typename F>
std::vector<uint32_t> forwarding_links(const M& mesh, const F& src, const F& dst) {
    if constexpr (requires { tt::tt_fabric::get_forwarding_link_indices(mesh, src, dst); }) {
        return tt::tt_fabric::get_forwarding_link_indices(mesh, src, dst);
    } else {
        return tt::tt_fabric::get_forwarding_link_indices(src, dst);
    }
}

template <typename M, typename F, typename PD>
std::vector<uint32_t> fabric_args(const M& mesh, const F& src, const F& dst, uint32_t link, PD& pd, CoreCoord core) {
    std::vector<uint32_t> a;
    if constexpr (requires { tt::tt_fabric::append_fabric_connection_rt_args<PD>(mesh, src, dst, link, pd, core, a, tt::CoreType::WORKER); }) {
        tt::tt_fabric::append_fabric_connection_rt_args<PD>(mesh, src, dst, link, pd, core, a, tt::CoreType::WORKER);
    } else {
        tt::tt_fabric::append_fabric_connection_rt_args<PD>(src, dst, link, pd, core, a, tt::CoreType::WORKER);
    }
    return a;
}

template <typename M, typename F>
std::optional<int> eth_dir(const M& mesh, const F& src, const F& dst) {
    std::optional<int> out;
    if constexpr (requires { tt::tt_fabric::get_eth_forwarding_direction(mesh, src, dst); }) {
        if (const auto d = tt::tt_fabric::get_eth_forwarding_direction(mesh, src, dst)) {
            out = int(*d);
        }
    } else {
        if (const auto d = tt::tt_fabric::get_eth_forwarding_direction(src, dst)) {
            out = int(*d);
        }
    }
    return out;
}

// GCL2 (DESIGN.md 2.52, GCL-6): a 2D fabric config (FABRIC_2D, the 2D tori). The fused kernels use the 1D fabric API
// (LowLatency 1D headers, 1-hop unicasts), so under a 2D config the collectives run the split paths with tt-metal's own
// collectives (ttnn::all_gather, reduce_scatter_minimal_async: they take any fabric config) and automatmul's matmul
template <typename M>
bool fabric_2d_of(const M& mesh) {
    tt::tt_fabric::FabricConfig c{};
    if constexpr (requires { tt::tt_fabric::GetFabricConfig(mesh); }) {
        c = tt::tt_fabric::GetFabricConfig(mesh);
    } else {
        c = tt::tt_fabric::GetFabricConfig();
    }
    return c == tt::tt_fabric::FabricConfig::FABRIC_2D || c == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X ||
           c == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y || c == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY;
}

// _ccl.Ring + eth_channels, GCL (2026-12-01): the groups of one mesh axis (axis 1: each mesh row, axis 0: each column),
// n dies each, rank = the index along the axis. A group is a ring when the fabric connects its ends directly (the
// direction from rank n - 1 to 0 differs from the one to n - 2, and from 0 to n - 1 from the one to 1: a wrap link,
// not a route back along the line), for every group; else a line (debug hook CCL_LINE=1 forces a line).
struct MeshRing {
    uint32_t axis = 1, n = 0, groups = 0, R = 1, C = 1;
    std::vector<std::vector<tt::tt_fabric::FabricNodeId>> nodes;  // [group][rank]
    std::vector<std::vector<uint32_t>> lin;                         // [group][rank]: row-major die index
    std::vector<std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>>> links;  // [group][(rank, rank')]
    ccl::RingGeo geo;  // n, ring, L, the grid; eth keyed by (group * n + rank, dir, link)
};

std::mutex g_ccl_mu;
// The per-mesh state below holds device objects (global semaphores, buffers): it lives on the heap and is never
// destroyed, since at process exit its meshes are already closed (destroying their semaphores then crashes), as the
// device objects a Python process holds in module globals are never torn down after the device either.
// keyed by (MeshDevice::id(), axis) (an id is unique per opened mesh: a closed mesh's pointer is reused by the next one)
std::map<std::tuple<int, uint32_t, bool>, std::unique_ptr<MeshRing>>& g_rings =
    *new std::map<std::tuple<int, uint32_t, bool>, std::unique_ptr<MeshRing>>();
// per (mesh, worker cores): (arrival, ready) global semaphores (_ccl.sems: made once, before any trace)
using SemMap = std::map<std::pair<int, std::vector<prim::Core>>, std::pair<GlobalSemaphore, GlobalSemaphore>>;
SemMap& g_sems = *new SemMap();
// persistent DRAM buffers shared by every fused call of a shape (_ccl._buf: G, P, R)
using BufMap = std::map<std::tuple<int, std::string, std::vector<uint32_t>>, Tensor>;
BufMap& g_bufs = *new BufMap();
// tt_reduce_scatter's two alternating semaphore sets per mesh
struct RsSems {
    uint32_t i = 0;
    std::vector<std::vector<GlobalSemaphore>> rs;
    std::vector<GlobalSemaphore> bar;
};
std::map<int, RsSems>& g_rs_sems = *new std::map<int, RsSems>();

// the axis a collective runs on: the given one, else the only axis longer than 1 (QB2's (1, 4): axis 1)
uint32_t axis_of(MeshDevice* mesh, std::optional<uint32_t> axis) {
    const auto& shape = mesh->shape();
    if (shape.dims() != 2) {
        throw std::invalid_argument("automatmul: the fused collectives need a 2D mesh");
    }
    if (axis) {
        if (*axis > 1 || shape[*axis] < 2) {
            throw std::invalid_argument("automatmul: cluster_axis " + std::to_string(*axis) + " of the mesh (" +
                                        std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
                                        ") has no group of >= 2 dies");
        }
        return *axis;
    }
    if ((shape[0] > 1) == (shape[1] > 1)) {
        throw std::invalid_argument("automatmul: the mesh (" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
                                    ") has two axes: pass cluster_axis");
    }
    return shape[0] > 1 ? 0 : 1;
}

MeshRing& ring_of(MeshDevice* mesh, uint32_t axis, bool force_line = false) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    auto& p = g_rings[{mesh->id(), axis, force_line}];
    if (p) {
        return *p;
    }
    const auto& shape = mesh->shape();
    TT_FATAL(shape.dims() == 2 && axis <= 1 && shape[axis] >= 2, "automatmul: no collective group on axis {}", axis);
    auto r_ = std::make_unique<MeshRing>();
    r_->axis = axis;
    r_->R = shape[0];
    r_->C = shape[1];
    r_->n = shape[axis];
    r_->groups = shape[1 - axis];
    const uint32_t n = r_->n;
    for (uint32_t gi = 0; gi < r_->groups; ++gi) {
        std::vector<tt::tt_fabric::FabricNodeId> nd;
        std::vector<uint32_t> li;
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t row = axis == 1 ? gi : r, col = axis == 1 ? r : gi;
            nd.push_back(mesh->get_fabric_node_id(MeshCoordinate(row, col)));
            li.push_back(row * r_->C + col);
        }
        r_->nodes.push_back(nd);
        r_->lin.push_back(li);
    }
    // ring: every group's ends are fabric neighbours (an even group of >= 4: the gather's halves)
    bool ring = n >= 4 && n % 2 == 0 && !force_line;
    for (uint32_t gi = 0; gi < r_->groups && ring; ++gi) {
        const auto& nd = r_->nodes[gi];
        const auto a = eth_dir(*mesh, nd[n - 1], nd[0]), b = eth_dir(*mesh, nd[n - 1], nd[n - 2]);
        const auto c = eth_dir(*mesh, nd[0], nd[n - 1]), d = eth_dir(*mesh, nd[0], nd[1]);
        ring = a && b && c && d && *a != *b && *c != *d && !forwarding_links(*mesh, nd[n - 1], nd[0]).empty() &&
               !forwarding_links(*mesh, nd[0], nd[n - 1]).empty();
    }
    if (!galaxy() && r_->groups == 1 && n == ccl::N && !force_line) {
        ring = true;  // QB2's (1, 4) mesh: a ring over the 2 x 2 box by construction (X1), as before
    }
    r_->geo.n = n;
    r_->geo.ring = ring;
    // GCL9 (DESIGN.md 2.89): under a 2D fabric config a group whose consecutive ranks are fabric neighbours (every
    // group of a Galaxy's axes) runs automatmul's gather with the 2D packet header (geo.f2d): its links are the
    // forwarding links of each neighbour pair, a ring where the fabric joins its ends (a torus axis). A group that is
    // not a neighbour chain keeps GCL2's route (geo.L = 0: tt-metal's all_gather, then automatmul's matmul). Debug hook
    // CCL_F2D=0 (A / B only): GCL2's route on every 2D group
    const bool f2d = fabric_2d_of(*mesh);
    bool chain = f2d && prim::debug::get_or("CCL_F2D", "1") != "0";
    for (uint32_t gi = 0; gi < r_->groups && chain; ++gi) {
        for (uint32_t r = 0; r + 1 < n && chain; ++r) {
            chain = tt::tt_fabric::are_intra_mesh_neighbors(*mesh, r_->nodes[gi][r], r_->nodes[gi][r + 1]);
        }
    }
    if (chain) {
        ring = n >= 4 && n % 2 == 0 && !force_line;
        for (uint32_t gi = 0; gi < r_->groups && ring; ++gi) {
            ring = tt::tt_fabric::are_intra_mesh_neighbors(*mesh, r_->nodes[gi][n - 1], r_->nodes[gi][0]);
        }
        r_->geo.ring = ring;
        r_->geo.f2d = true;
        r_->geo.hdr_b = uint32_t(tt::tt_fabric::get_tt_fabric_packet_header_size_bytes());
    }
    if (f2d && !chain) {  // GCL2: no 1D fabric connections to probe; geo.L = 0 marks the tt-collective split paths
        r_->geo.ring = false;
        r_->geo.L = 0;
        const auto g = mesh->compute_with_storage_grid_size();
        r_->geo.fx = g.x;
        r_->geo.fy = g.y;
        r_->geo.groups = r_->groups;
        r_->geo.galaxy = galaxy();
        p = std::move(r_);
        return *p;
    }
    uint32_t L = 1000;
    for (uint32_t gi = 0; gi < r_->groups; ++gi) {
        std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> lk;
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t d = 0; d < 2; ++d) {
                const auto o = ccl::nbr(r_->geo, r, d);
                if (!o) {
                    continue;
                }
                lk[{r, *o}] = forwarding_links(*mesh, r_->nodes[gi][r], r_->nodes[gi][*o]);
                L = std::min<uint32_t>(L, lk[{r, *o}].size());
            }
        }
        r_->links.push_back(lk);
    }
    TT_FATAL(L >= 1 && L < 1000, "automatmul: the fabric connects no neighbours of the group");
    r_->geo.L = L;
    const auto g = mesh->compute_with_storage_grid_size();
    r_->geo.fx = g.x;
    r_->geo.fy = g.y;
    // the Ethernet channel of each (die, dir, link): setup_fabric_connection's first argument on a throw-away program
    for (uint32_t gi = 0; gi < r_->groups; ++gi) {
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t d = 0; d < 2; ++d) {
                const auto o = ccl::nbr(r_->geo, r, d);
                if (!o) {
                    continue;
                }
                for (uint32_t l = 0; l < L; ++l) {
                    tt::tt_metal::ProgramDescriptor seed;
                    const auto a = fabric_args(*mesh, r_->nodes[gi][r], r_->nodes[gi][*o], r_->links[gi][{r, *o}][l], seed,
                                               CoreCoord{0, 0});
                    r_->geo.eth[{gi * n + r, d, l}] = int(a.at(0));
                }
            }
        }
    }
    r_->geo.groups = r_->groups;
    r_->geo.galaxy = galaxy();
    // GCL13 (DESIGN.md 2.109): bubble flow control on the fabric's rings (tt-metal: a ring / torus topology)
    {
        tt::tt_fabric::FabricConfig c{};
        if constexpr (requires { tt::tt_fabric::GetFabricConfig(*mesh); }) {
            c = tt::tt_fabric::GetFabricConfig(*mesh);
        } else {
            c = tt::tt_fabric::GetFabricConfig();
        }
        r_->geo.bfc = c == tt::tt_fabric::FabricConfig::FABRIC_1D_RING;
    }
    p = std::move(r_);
    return *p;
}

std::pair<uint32_t, uint32_t> sems_of(MeshDevice* mesh, const std::vector<prim::Core>& cores) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    const auto key = std::make_pair(mesh->id(), cores);
    auto it = g_sems.find(key);
    if (it == g_sems.end()) {
        std::vector<CoreRange> rs;
        for (const auto& c : cores) {
            rs.emplace_back(CoreCoord{c.first, c.second}, CoreCoord{c.first, c.second});
        }
        const CoreRangeSet crs(rs);
        auto a = ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0);
        auto b = ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0);
        it = g_sems.emplace(key, std::make_pair(std::move(a), std::move(b))).first;
    }
    return {uint32_t(ttnn::global_semaphore::get_global_semaphore_address(it->second.first)),
            uint32_t(ttnn::global_semaphore::get_global_semaphore_address(it->second.second))};
}

// GCL: k global semaphores per (mesh, worker cores) beyond the (arrival, ready) pair: the multicast gather's per-rank
// arrival counters (made once, before any trace)
using SemNMap = std::map<std::tuple<int, std::vector<prim::Core>, uint32_t>, std::vector<GlobalSemaphore>>;
SemNMap& g_sems_n = *new SemNMap();
std::vector<uint32_t> sems_n_of(MeshDevice* mesh, const std::vector<prim::Core>& cores, uint32_t k) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    const auto key = std::make_tuple(mesh->id(), cores, k);
    auto it = g_sems_n.find(key);
    if (it == g_sems_n.end()) {
        std::vector<CoreRange> rs;
        for (const auto& c : cores) {
            rs.emplace_back(CoreCoord{c.first, c.second}, CoreCoord{c.first, c.second});
        }
        const CoreRangeSet crs(rs);
        std::vector<GlobalSemaphore> v;
        for (uint32_t i = 0; i < k; ++i) {
            v.push_back(ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0));
        }
        it = g_sems_n.emplace(key, std::move(v)).first;
    }
    std::vector<uint32_t> out;
    for (const auto& g : it->second) {
        out.push_back(uint32_t(ttnn::global_semaphore::get_global_semaphore_address(g)));
    }
    return out;
}

// GCL2: dtype other than bf16 is part of the name (the gathered pages of a bf8 / bf4 x: "G/<dtype>")
Tensor buf(MeshDevice* mesh, const std::string& key, const std::vector<uint32_t>& shape,
           tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    const std::string name = dtype == tt::tt_metal::DataType::BFLOAT16 ? key : key + "/" + std::to_string(int(dtype));
    const auto k = std::make_tuple(mesh->id(), name, shape);
    auto it = g_bufs.find(k);
    if (it == g_bufs.end()) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({shape[0], shape[1], shape[2], shape[3]}),
            tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                       tt::tt_metal::MemoryConfig{}));
        it = g_bufs.emplace(k, ttnn::create_device_tensor(spec, mesh)).first;
    }
    return it->second;
}

// GCL11 (DESIGN.md 2.100): a packed gather buffer (xag_common.h XAG_PK4 / GCL12 XAG_PK2): DRAM interleaved with
// pk-tile pages, as a row-major uint32 tensor of [rows, pk tb / 4] (one row = one pk x tb B page); the same cache as buf()
Tensor buf_pk(MeshDevice* mesh, const std::string& key, uint32_t pk, uint32_t rows, uint32_t tb) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    TT_FATAL((pk * tb) % 4 == 0, "automatmul: a packed G page of {} tiles of {} B is not whole words", pk, tb);
    const uint32_t wpp = pk * tb / 4;
    const std::vector<uint32_t> shape{1, 1, rows, wpp};
    const auto k = std::make_tuple(mesh->id(), key + "/pk" + std::to_string(pk), shape);
    auto it = g_bufs.find(k);
    if (it == g_bufs.end()) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, rows, wpp}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32,
                                       tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
                                       tt::tt_metal::MemoryConfig{}));
        it = g_bufs.emplace(k, ttnn::create_device_tensor(spec, mesh)).first;
    }
    return it->second;
}

uint32_t addr_of(const Tensor& t) { return uint32_t(t.mesh_buffer().address()); }

std::vector<uint32_t> accessor_ct(const Tensor& t) {
    return tt::tt_metal::TensorAccessorArgs(*t.buffer()).get_compile_time_args();
}

ccl::CclEnv env_of(MeshDevice* mesh, MeshRing& ring, uint32_t gi, const std::string& kernel_dir, const Tensor& a,
                   const Tensor& out, const Tensor& w, const std::optional<Tensor>& bias = std::nullopt) {
    ccl::CclEnv e;
    e.ring = ring.geo;
    e.link_index = [&ring, gi](uint32_t r, uint32_t o, uint32_t link) { return ring.links.at(gi).at({r, o}).at(link); };
    e.xy = [mesh](const prim::Core& c) {
        const auto v = mesh->worker_core_from_logical_core(CoreCoord{c.first, c.second});
        return std::make_pair(uint32_t(v.x), uint32_t(v.y));
    };
    e.fabric = [mesh, &ring, gi](uint32_t r, uint32_t o, uint32_t li, tt::tt_metal::ProgramDescriptor& pd,
                                 const prim::Core& core) {
        return fabric_args(*mesh, ring.nodes[gi][r], ring.nodes[gi][o], li, pd, CoreCoord{core.first, core.second});
    };
    if (ring.geo.f2d) {  // GCL9 (DESIGN.md 2.89): the 2D routes (chip, mesh, eth direction of the first hop)
        e.node2d = [mesh, &ring, gi](uint32_t r, uint32_t o) {
            const auto& src = ring.nodes[gi][r];
            const auto& dst = ring.nodes[gi][o];
            const auto d = eth_dir(*mesh, src, dst);
            TT_FATAL(d && *d < 4, "automatmul CCL: no cardinal fabric direction from rank {} to {}", r, o);
            return std::array<uint32_t, 3>{uint32_t(dst.chip_id), uint32_t(*dst.mesh_id), uint32_t(*d)};
        };
    }
    e.sems = [mesh](const std::vector<prim::Core>& cores) { return sems_of(mesh, cores); };
    e.sems_n = [mesh](const std::vector<prim::Core>& cores, uint32_t k) { return sems_n_of(mesh, cores, k); };
    e.kernel_dir = kernel_dir;
    e.a_accessor_ct = accessor_ct(a);
    e.out_accessor_ct = accessor_ct(out);
    e.w_accessor_ct = accessor_ct(w);
    if (bias) {
        e.bias_accessor_ct = accessor_ct(*bias);  // GCL2: the fused bias
    }
    return e;
}

// GCL: a builder run once per group of the axis (its env binds the group's fabric nodes), its per-rank programs placed
// at the dies' row-major mesh indices
template <typename B>
std::vector<ccl::CclLaunch> per_group(MeshDevice* mesh, MeshRing& ring, const std::string& kernel_dir, const Tensor& a,
                                      const Tensor& out, const Tensor& w, const B& build,
                                      const std::optional<Tensor>& bias = std::nullopt) {
    std::vector<ccl::CclLaunch> all;
    for (uint32_t gi = 0; gi < ring.groups; ++gi) {
        auto ls = build(env_of(mesh, ring, gi, kernel_dir, a, out, w, bias));
        if (all.empty()) {
            all = ls;
            for (auto& ln : all) {
                ln.dies.assign(ring.R * ring.C, {});
            }
        }
        TT_FATAL(ls.size() == all.size(), "automatmul CCL: groups planned different launch counts");
        for (size_t i = 0; i < ls.size(); ++i) {
            TT_FATAL(ls[i].dies.size() == ring.n, "automatmul CCL: a launch with {} programs for {} ranks",
                     ls[i].dies.size(), ring.n);
            for (uint32_t r = 0; r < ring.n; ++r) {
                all[i].dies[ring.lin[gi][r]] = std::move(ls[i].dies[r]);
            }
        }
    }
    return all;
}

// one converted launch (_dispatch.MeshLauncher): SPMD if the dies agree after the table conversion, else per die
struct Launch {
    std::shared_ptr<prim::LaunchSpec> spmd;
    std::shared_ptr<prim::MeshLaunchSpec> mesh;
    std::vector<std::shared_ptr<prim::LaunchSpec>> keep;
};

Launch convert(MeshDevice* mesh, ccl::CclLaunch ln, const std::vector<uint32_t>& addrs, const std::string& kernel_dir) {
    if (prim::guard::enabled()) {  // GRD: K5 / K6 / K7 on every die's program before launch (DESIGN.md §1.2 K6)
        prim::WeightLayout geo;
        probe_geometry(mesh, geo);
        for (const auto& pd : ln.dies) {  // HRV2: on the column model and every die's columns
            prim::guard::check_program(pd, geo, "collective program");
        }
    }
    // KRN (DESIGN.md 2.41): the DRAM doors, the response-VC lock and the posted writes' fence on every die's program
    // before launch, as native_create does for the matmul programs (always on; once per call signature, never on a
    // cached launch). fabric: the routers' acked NoC1 DRAM writes count, so every NoC1 DRAM read must be <= 1 KiB
    // HANG2 (DESIGN.md 2.108): debug hook DRAMCHK=0 skips the DRAM check, only to reproduce a known hang (X9-4 / PF-7
    // A / B under the hang rules: watchdog, kill, reset); never set otherwise
    const bool dramchk = prim::debug::get_or("DRAMCHK", "1") != "0";
    // HANG2 (X9-4 A / B only): CCL_RD1=b reads NoC1 DRAM in b-byte commands in every kernel of the call (amm_rd1.h
    // AMM_RD1_MAX; 65536: unsplit, as before the KRN fix); refused below unless DRAMCHK=0
    if (const auto h = prim::debug::get("CCL_RD1")) {
        for (auto& pd : ln.dies) {
            for (auto& k : pd.kernels) {
                k.defines.emplace_back("AMM_RD1_MAX", *h + "u");
            }
        }
    }
    for (const auto& pd : ln.dies) {
        if (!dramchk) {
            ccl::check_no_vc_map(pd);
            continue;
        }
        prim::guard::dram::check_program_all_tables(pd, "collective program", /*fabric=*/true);  // FAB: both door tables
        ccl::check_no_vc_map(pd);  // no R2D6 in1 VC map in a collective (Mm2dExtra::collective)
    }
    // GCL4 (C8): the output chunks' slots hold their chunk's address before the conversion (it derives each fixup's
    // offset from the arg's value; mm2d wrote the output's address there: native_create does the same)
    for (const auto& s : ln.slots) {
        if (s.io < prim::kIoChunk1 || s.io >= prim::kIoAfterChunks) {  // (the chunk slots only, as native_create)
            continue;
        }
        TT_FATAL(s.io < addrs.size(), "automatmul CCL: io slot {} without an address", s.io);
        for (auto& pd : ln.dies) {
            if (s.kernel >= pd.kernels.size()) {
                continue;
            }
            for (auto& [c, v] : pd.kernels[s.kernel].runtime_args) {
                if (c.x == s.core.first && c.y == s.core.second && s.index < v.size()) {
                    v[s.index] = addrs[s.io] + s.offset;
                }
            }
        }
    }
    std::vector<prim::argtab::AddrSlot> slots;
    for (const auto& s : ln.slots) {
        slots.push_back(prim::argtab::AddrSlot{s.kernel, s.core, s.index, s.io});
    }
    auto& store = prim::argtab::Store::of(mesh);
    const bool tables = prim::debug::get("ARGTAB") != std::optional<std::string>("0");  // ARGTAB=0: per-core args
    auto mc = prim::argtab::convert_mesh(
        ln.dies, slots, addrs, ln.weights,
        [&store, tables](const std::map<uint32_t, prim::argtab::Rows>& per_die) -> std::optional<uint32_t> {
            if (!tables) {
                return std::nullopt;
            }
            return store.place_per_die(per_die);
        },
        kernel_dir + "/amm_args.h");
    Launch out;
    if (mc.spmd) {
        out.spmd = std::make_shared<prim::LaunchSpec>(ln.dies[0], mc.common_slots, std::vector<prim::CoreSlot>{});
        return out;
    }
    std::vector<std::pair<ttnn::MeshCoordinateRange, std::shared_ptr<const prim::LaunchSpec>>> progs;
    for (uint32_t d = 0; d < ln.dies.size(); ++d) {
        auto spec = std::make_shared<prim::LaunchSpec>(ln.dies[d], mc.common_slots, mc.core_slots[d]);
        out.keep.push_back(spec);
        const auto& shape = mesh->shape();  // dies in row-major mesh order (per_group)
        const uint32_t cols = shape[shape.dims() - 1];
        const MeshCoordinate mc(d / cols, d % cols);
        progs.emplace_back(ttnn::MeshCoordinateRange(mc, mc), spec);
    }
    out.mesh = std::make_shared<prim::MeshLaunchSpec>(std::move(progs));
    return out;
}

void run(const Launch& L, const Tensor& a, const Tensor& w, const Tensor& out, const std::vector<Tensor>& outs = {},
         const std::optional<Tensor>& ta = std::nullopt, const std::optional<Tensor>& tb = std::nullopt) {
    if (L.spmd) {
        ttnn::prim::automatmul_launch(a, w, out, *L.spmd, outs, ta, tb);  // (GCL5: the addcmul operands at io kIoTern / + 1)
    } else {
        ttnn::prim::automatmul_mesh_launch(a, w, out, *L.mesh, outs, ta, tb);
    }
}

// FIX-1: the collectives' x placement (its buffer type and memory layout: part of the call key) and the DRAM
// interleaved x the kernels read (the gather reader computes DRAM bank pages; program_2d's in0 sender bakes IN0_DRAM)
std::string x_sig(const Tensor& x) {
    const auto mc = x.memory_config();
    return std::to_string(int(mc.buffer_type())) + "/" + std::to_string(int(mc.memory_layout()));
}
bool x_is_dram(const Tensor& x) {
    const auto mc = x.memory_config();
    return mc.buffer_type() == tt::tt_metal::BufferType::DRAM &&
           mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}
Tensor x_dram(const Tensor& x) { return x_is_dram(x) ? x : ttnn::to_memory_config(x, ttnn::DRAM_MEMORY_CONFIG); }

// GCL: any 2D mesh; the collective's axis and its groups (ring_of): the group size n of the weight's split
// the debug hook CCL_LINE=1 at prep: the weight's groups run the line schedule even where the fabric closes the ring
bool line_hook() { return prim::debug::get("CCL_LINE") == std::optional<std::string>("1"); }
// GCL4: the split paths' matmul forced to a plan (CCL_MM_PLAN=ROWS|2D|BANDS|...; the bias / activation test of every
// plan kind, A / B only)
std::optional<std::string> split_mm_plan() { return prim::debug::get("CCL_MM_PLAN"); }
// GCL4: a conversion the collective ran around its programs, appended to the weight's last_info()["io"] (after the
// split matmul's own entries; REL side finding 3)
void add_io(const prim::WeightLayout& L, const std::string& e) {
    auto ci = last_info(L);
    std::vector<std::string> io = ci ? ci->io : std::vector<std::string>{};
    io.push_back(e);
    set_last_io(L, io);
}

MeshRing& mesh_check(MeshDevice* mesh, std::optional<uint32_t> axis) {
    return ring_of(mesh, axis_of(mesh, axis), line_hook());
}

uint32_t ag_kbw(uint32_t Ktl, uint32_t kbw) {
    if (Ktl % 2) {
        throw std::invalid_argument("automatmul: K / n = " + std::to_string(Ktl * 32) +
                                    " must be an even number of tiles (the gather's K blocks are tile pairs)");
    }
    kbw = kbw ? kbw : ccl::default_kbw(Ktl);
    if (kbw % 2 || Ktl % kbw) {
        throw std::invalid_argument("automatmul: kbw = " + std::to_string(kbw) + " must be even and divide the slice's " +
                                    std::to_string(Ktl) + " tiles");
    }
    return kbw;
}

std::string key_of(const std::string& kind, uint32_t S, const std::optional<std::string>& act) {
    return kind + ":" + std::to_string(S) + ":" + act.value_or("");
}

// a call's cache key: the shape, the forced path and the debug hooks in effect (forced and unforced calls never share
// programs, as _ccl's key (..., _debug.key()))
std::string call_key(const std::string& kind, uint32_t S, const std::optional<std::string>& act,
                     const std::optional<std::string>& path, const Tensor& x) {
    // CLK (DESIGN §2.47): + the pinned clock the plan is priced at (amm.set_clock / AMM_AICLK_MHZ); CAL: + the mesh's
    // contour id (the caller's clk::ModelScope)
    const auto pin = prim::clk::pin();
    const std::string pk = (pin ? ":clk" + std::to_string(pin->f) + (pin->all ? "a" : "m") : "") + ":c" +
                           std::to_string(prim::clk::model().cid);
    return key_of(kind, S, act) + ":" + path.value_or("") + ":" + x_sig(x) + ":" + prim::debug::key() + pk;
}

// GCL2 (DESIGN.md 2.52): x [..., S, K'] per die, bf16 / bf8_b / bf4_b / fp32 in TILE 32x32, S a multiple of 32: the
// leading dims fold into M as a zero-copy [1, 1, M, K'] view (each batch whole tile rows), the output unfolds back.
// User-input refusals are ValueError (std::invalid_argument).
struct XFold {
    Tensor x;                        // the [1, 1, M, K'] view (x itself when already so)
    std::vector<uint32_t> lead;      // the leading dims ([..]) of x
    uint32_t M = 0, K = 0;
};
XFold fold_x(const Tensor& x) {
    const auto& s = x.logical_shape();
    if (s.rank() < 2) {
        throw std::invalid_argument("automatmul: x must be [..., S, K'] per die (rank >= 2)");
    }
    const auto tile = x.tensor_spec().tile();
    const auto dt = x.dtype();
    if (!(x.layout() == tt::tt_metal::Layout::TILE && tile.get_height() == 32 && tile.get_width() == 32) ||
        !(dt == tt::tt_metal::DataType::BFLOAT16 || dt == tt::tt_metal::DataType::BFLOAT8_B ||
          dt == tt::tt_metal::DataType::BFLOAT4_B || dt == tt::tt_metal::DataType::FLOAT32)) {
        throw std::invalid_argument(
            "automatmul: x must be bfloat16 / bfloat8_b / bfloat4_b / float32 in TILE layout with 32x32 tiles");
    }
    XFold f;
    const uint32_t S = s[-2];
    f.K = s[-1];
    if (S % 32 || f.K % 32) {
        throw std::invalid_argument("automatmul: x [..., S, K'] needs S and K' multiples of 32 (got S = " +
                                    std::to_string(S) + ", K' = " + std::to_string(f.K) + ")");
    }
    uint64_t M = S;
    for (size_t i = 0; i + 2 < s.rank(); ++i) {
        f.lead.push_back(s[i]);
        M *= s[i];
    }
    if (M == 0 || M > (1u << 24)) {
        throw std::invalid_argument("automatmul: x has " + std::to_string(M) + " rows");
    }
    f.M = uint32_t(M);
    const bool flat = s.rank() == 4 && s[0] == 1 && s[1] == 1;
    f.x = flat ? x : ttnn::experimental::view(x, ttnn::Shape({1, 1, f.M, f.K}));
    return f;
}
// the output [.., S, N] of a folded call (y is [1, 1, M, N])
Tensor unfold(const Tensor& y, const XFold& f) {
    if (f.lead.size() == 2 && f.lead[0] == 1 && f.lead[1] == 1) {
        return y;
    }
    ttsl::SmallVector<uint32_t> d(f.lead.begin(), f.lead.end());
    uint64_t lead = 1;
    for (auto v : f.lead) {
        lead *= v;
    }
    d.push_back(uint32_t(f.M / lead));
    d.push_back(y.logical_shape()[-1]);
    return ttnn::experimental::view(y, ttnn::Shape(d));
}

// GCL2 (DESIGN.md 2.52): the CB room of the mesh's L1 for a collective's fused programs (as native_matmul's cb_room;
// out_pb: an L1 output about to be allocated, its bytes per bank); nullopt: the full budget
std::optional<uint32_t> ccl_room(MeshDevice* mesh, uint32_t out_pb = 0) {
    return cost::call_cb_room(cost::cb_room_from_allocator(mesh, out_pb));
}
std::string room_sig(std::optional<uint32_t> r) { return r ? std::to_string(*r) : std::string("-"); }

cost::PlanC amm_plan(const prim::WeightLayout& w, const cost::CostEpi& epi, uint32_t S) {
    // GCL2: the split path's matmul runs on the fabric-enabled mesh, under the fabric bit (native_matmul's FabricScope)
    const prim::FabricScope fab_scope(true);
    cost::Planner pl(w, epi, std::nullopt);
    return pl.plan(S, std::nullopt, cost::Force{}, false, false).first;
}
}  // namespace

// ------------------------------------------------------------------------------------------------ a call's state
struct CclCall {
    std::string path;  // "fused" | "split" | "decoupled"
    std::string program;  // "FusedAG" | "AllGather" | "FusedRS" | "FusedRS1" | "FusedRSD" | "split"
    std::optional<ccl::AgPlan> ag;
    std::optional<ccl::RsPlan> rs;
    std::vector<Launch> launches;
    std::optional<Tensor> G;  // the gather buffer (split AG) / unused
    tt::tt_metal::TensorSpec out_spec{ttnn::Shape({1, 1, 32, 32}),
                                      tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16,
                                                                 tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                                                 tt::tt_metal::MemoryConfig{})};
};

// ------------------------------------------------------------------------------------------------ weights
// GCL: die r's weight rows in its G K order (ccl::ring_order of its group): own slice, then (ilv 2) every gather K
// block of the remote slices in G block order; [n K, N'] row-major in and out
std::vector<float> permute_k_order(const std::vector<float>& w_full, const std::vector<uint32_t>& order, uint32_t K,
                                   uint32_t Nc, uint32_t kbw, uint32_t ilv) {
    const uint32_t n = order.size();
    TT_FATAL(w_full.size() == size_t(n) * K * Nc, "automatmul: permute_k needs [{} K, N'] rows", n);
    std::vector<float> out;
    out.reserve(w_full.size());
    auto rows = [&](uint32_t b, uint32_t r0, uint32_t r1) {  // rows [r0, r1) of slice b
        const size_t at = (size_t(b) * K + r0) * Nc;
        out.insert(out.end(), w_full.begin() + at, w_full.begin() + at + size_t(r1 - r0) * Nc);
    };
    rows(order[0], 0, K);
    if (kbw && ilv == 2) {
        for (uint32_t i = 0; i < K / kbw; ++i) {
            for (uint32_t s = 1; s < n; ++s) {
                rows(order[s], i * kbw, (i + 1) * kbw);
            }
        }
    } else if (kbw) {
        TT_FATAL(n == ccl::N, "automatmul: the K interleave {} is the 4-die ring's only", ilv);
        for (uint32_t i = 0; i < K / kbw; ++i) {
            rows(order[1], i * kbw, (i + 1) * kbw);
            rows(order[2], i * kbw, (i + 1) * kbw);
        }
        rows(order[3], 0, K);
    } else {
        for (uint32_t s = 1; s < n; ++s) {
            rows(order[s], 0, K);
        }
    }
    return out;
}

std::vector<float> permute_k(const std::vector<float>& w_full, uint32_t r, uint32_t K, uint32_t Nc, uint32_t kbw,
                             uint32_t ilv) {
    return permute_k_order(w_full, ccl::ring_order(r), K, Nc, kbw, ilv);
}

namespace {
// GCL: per-die weights of a collective: one per mesh die (row-major), or one per rank of the group, the same on every
// group of the axis
std::vector<std::vector<float>> all_dies(MeshDevice* mesh, const MeshRing& ring, const std::vector<std::vector<float>>& w,
                                         const char* who) {
    const uint32_t nd = mesh->num_devices();
    if (w.size() == nd) {
        return w;
    }
    if (w.size() != ring.n) {
        throw std::invalid_argument(std::string("automatmul: ") + who + " needs " + std::to_string(ring.n) +
                                    " per-rank or " + std::to_string(nd) + " per-die weights, got " +
                                    std::to_string(w.size()));
    }
    std::vector<std::vector<float>> out(nd);
    for (uint32_t gi = 0; gi < ring.groups; ++gi) {
        for (uint32_t r = 0; r < ring.n; ++r) {
            out[ring.lin[gi][r]] = w[r];
        }
    }
    return out;
}
// the rank of die d (row-major) in its group
uint32_t rank_of(const MeshRing& ring, uint32_t d) { return ring.axis == 1 ? d % ring.C : d / ring.C; }
}  // namespace

namespace {
uint32_t ag_slice(const MeshRing& ring, uint32_t K, uint32_t ilv) {
    if (K % (32 * ring.n)) {
        throw std::invalid_argument("automatmul: K = " + std::to_string(K) + " must split into " + std::to_string(ring.n) +
                                    " whole-tile slices");
    }
    if (ccl::gen(ring.geo) && ilv != 2) {
        throw std::invalid_argument("automatmul: the gather of a group other than the 4-die ring needs ilv = 2");
    }
    return K / ring.n / 32;
}
}  // namespace

CollectiveWeightPtr prepare_ag_weight(
    MeshDevice* mesh, const std::vector<std::vector<float>>& per_die, uint32_t K, uint32_t N,
    tt::tt_metal::DataType dtype, prim::Fidelity fid, uint32_t kbw, uint32_t ilv, std::optional<uint32_t> axis) {
    auto& ring = mesh_check(mesh, axis);
    const auto all = all_dies(mesh, ring, per_die, "prepare_ag_weight");
    const uint32_t Ktl = ag_slice(ring, K, ilv);
    kbw = ag_kbw(Ktl, kbw);
    std::vector<std::vector<float>> dies;
    for (uint32_t d = 0; d < all.size(); ++d) {
        dies.push_back(permute_k_order(all[d], ccl::ring_order(ring.geo, rank_of(ring, d)), K / ring.n, N, kbw * 32, ilv));
    }
    auto [W, layout] = prepare_weight_dies(mesh, dies, K, N, dtype, fid);
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);  // X7: the collectives' tables, while L1 is still empty
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "ag";
    cw->W = W;
    cw->layout = layout;
    cw->mesh = mesh;
    cw->mesh_id = mesh->id();
    cw->Ktl = Ktl;
    cw->kbw = kbw;
    cw->ilv = ilv;
    cw->axis = ring.axis;
    cw->force_line = line_hook();
    return cw;
}

CollectiveWeightPtr prepare_ag_swiglu_weight(
    MeshDevice* mesh, const std::vector<std::vector<float>>& gates, const std::vector<std::vector<float>>& ups,
    uint32_t K, uint32_t n, tt::tt_metal::DataType dtype, prim::Fidelity fid, uint32_t kbw, uint32_t ilv,
    std::optional<uint32_t> axis) {
    auto& ring = mesh_check(mesh, axis);
    const auto ga = all_dies(mesh, ring, gates, "prepare_ag_weight (gates)");
    const auto ua = all_dies(mesh, ring, ups, "prepare_ag_weight (ups)");
    const uint32_t Ktl = ag_slice(ring, K, ilv);
    kbw = ag_kbw(Ktl, kbw);
    std::vector<std::vector<float>> dies;
    for (uint32_t d = 0; d < ga.size(); ++d) {
        const auto order = ccl::ring_order(ring.geo, rank_of(ring, d));
        const auto g = permute_k_order(ga[d], order, K / ring.n, n, kbw * 32, ilv);
        const auto u = permute_k_order(ua[d], order, K / ring.n, n, kbw * 32, ilv);
        dies.push_back(pair_columns(g, u, K, n));
    }
    const uint32_t Np = 2 * ((n + 31) / 32 * 32);
    auto [W, layout] = prepare_weight_dies(mesh, dies, K, Np, dtype, fid, true, n);
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "ag";
    cw->W = W;
    cw->layout = layout;
    cw->mesh = mesh;
    cw->mesh_id = mesh->id();
    cw->Ktl = Ktl;
    cw->kbw = kbw;
    cw->ilv = ilv;
    cw->axis = ring.axis;
    cw->force_line = line_hook();
    return cw;
}

CollectiveWeightPtr prepare_rs_weight(
    MeshDevice* mesh, const std::vector<std::vector<float>>& per_die, uint32_t K, uint32_t N,
    tt::tt_metal::DataType dtype, prim::Fidelity fid, std::optional<uint32_t> axis) {
    auto& ring = mesh_check(mesh, axis);
    const auto all = all_dies(mesh, ring, per_die, "prepare_rs_weight");
    if (N % (64 * ring.n)) {
        throw std::invalid_argument("automatmul: N = " + std::to_string(N) + " must split into " + std::to_string(ring.n) +
                                    " blocks of whole-tile halves");
    }
    // natural column order: each step's program reads its two half blocks in place (step_runs), so the same weight
    // also serves a plain automatmul matmul (the split path)
    auto [W, layout] = prepare_weight_dies(mesh, all, K, N, dtype, fid);
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "rs";
    cw->W = W;
    cw->layout = layout;
    cw->mesh = mesh;
    cw->mesh_id = mesh->id();
    cw->Nb = N / ring.n;
    cw->axis = ring.axis;
    cw->force_line = line_hook();
    return cw;
}

// ------------------------------------------------------------------------------------------------ prices
std::vector<std::pair<std::string, double>> ccl_prices(
    CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
    // CAL (DESIGN §2.57): priced under the weight's mesh's clock model
    const prim::clk::ModelScope clk_scope(w.layout && w.layout->clock ? w.layout->clock->get() : nullptr);
    const auto& L = *w.layout;
    // GCL2: a 2D fabric config: tt-metal's collectives. GCL9 (DESIGN.md 2.89): a 2D fabric's neighbour chain prices
    // the all-gather (automatmul's gather on the 2D header); its reduce-scatter stays tt-metal's (split)
    if (const auto& g2 = ring_of(w.mesh, w.axis, w.force_line).geo; g2.L == 0 || (g2.f2d && w.kind != "ag")) {
        return {{"split", 0.0}};
    }
    const ccl::CclRoomScope room_scope(ccl_room(w.mesh));
    if (w.kind == "ag") {
        const auto epi = ccl::ccl_epi(activation);
        auto& ring = ring_of(w.mesh, w.axis, w.force_line);
        const auto geo = cost::geometry(L);
        const auto p = ccl::price_ag(L, epi, w.Ktl, w.kbw, w.ilv, S, [&](uint32_t M) { return amm_plan(L, epi, M); },
                                     &ring.geo, &geo, false, w.natural);
        if (!p.planned) {
            return {{"fused", p.fused}, {"split", p.split}, {"gather", p.gather}};
        }
        // GCL6: "tr" 1 where the fused path's 2D plan is transposed (in0 senders / gate cores in row 0); GCL7 (DESIGN.md
        // 2.83): "mc" 1 when the fused path's gather is the multicast one
        const bool tr = p.plan && !p.plan->chunks.empty() && p.plan->chunks[0].cfg.tr;
        return {{"fused", p.fused},       {"split", p.split},       {"gather", p.gather}, {"stall", p.stall},
                {"amm_full", p.amm_full}, {"amm_grid", p.amm_grid}, {"clk", p.clk},       {"tr", tr ? 1.0 : 0.0},
                {"mc", p.mc ? 1.0 : 0.0}, {"kbw", double(p.kbw)},
                // GCL16 (DESIGN.md 2.117): the forwarding granularity price_ag chose (0 per K block, 1 per chunk; -1 the
                // packet-count rule's, not priced)
                {"segk", double(p.segk)}};
    }
    auto& ring = ring_of(w.mesh, w.axis, w.force_line);
    const auto geo = cost::geometry(L);
    const auto epi = ccl::ccl_epi(std::nullopt);
    return ccl::rs_prices(L, w.Nb, S, ring.geo, geo, [&](uint32_t M) { return amm_plan(L, epi, M); });
}

std::string ccl_path(const CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
    const auto pre = key_of(w.kind, S, w.kind == "ag" ? activation : std::nullopt) + ":";
    std::string out;
    for (const auto& [k, e] : w.calls) {  // every path this shape ran (forced paths are keyed apart)
        if (k.rfind(pre, 0) == 0) {
            out += (out.empty() ? "" : ",") + e->path + ":" + e->program;
        }
    }
    return out;
}

// IO-6 (NAT): the input's mesh, which must be the one the weight was prepared on (an id match: a closed mesh's id is
// never reused, its pointer may be). A weight kept past its mesh's close (a cache keyed by the Python mesh object's
// id(), which the next mesh can reuse) was a segfault inside the call (w.mesh freed); now a ValueError
MeshDevice* live_mesh(const CollectiveWeight& w, const Tensor& x) {
    MeshDevice* m = x.device();
    if (m == nullptr || m->id() != w.mesh_id) {
        throw std::invalid_argument(
            "automatmul: this collective weight was prepared on mesh " + std::to_string(w.mesh_id) +
            ", the input is on mesh " + (m ? std::to_string(m->id()) : std::string("(none)")) +
            ": prepare the weight on the input's mesh (a mesh closed since the weight's preparation took its buffers)");
    }
    return m;
}

// ------------------------------------------------------------------------------------------------ GCL2: call I/O
namespace {
using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;

bool is_interleaved(const MemoryConfig& mc) { return mc.memory_layout() == TensorMemoryLayout::INTERLEAVED; }
bool tile32(const Tensor& t) {
    const auto tl = t.tensor_spec().tile();
    return t.layout() == Layout::TILE && tl.get_height() == 32 && tl.get_width() == 32;
}
std::string dtype_name(DataType d) { return prim::hw::dt_name(dt_of(d)); }

// the weight tensor of this call: a natural weight's caller tensor (CclOpts::w_tensor; its spec is the wrapped one's),
// else the prepared one
const Tensor& weight_of(const CollectiveWeight& w, const CclOpts& o) {
    if (!w.natural) {
        if (o.w_tensor) {
            throw std::invalid_argument("automatmul: a prepared collective weight takes no w_tensor");
        }
        return w.W;
    }
    if (!o.w_tensor) {
        throw std::invalid_argument("automatmul: this collective weight wraps a ttnn weight: pass the tensor (w_tensor)");
    }
    const auto& t = *o.w_tensor;
    const auto& L = *w.layout;
    const auto& ps = t.padded_shape();
    if (ps.rank() < 2 || ps[-2] != L.Kt * 32 || ps[-1] != L.Nt * 32 || !tile32(t)) {
        throw std::invalid_argument("automatmul: w_tensor's spec differs from the wrapped weight's");
    }
    return t;
}

// the output's placement: DRAM / L1 interleaved native, any other memory_config converted from DRAM interleaved
struct OutPlace {
    MemoryConfig mc{};
    std::optional<MemoryConfig> convert_to;
};
OutPlace out_place(const CclOpts& o) {
    OutPlace p;
    if (o.memory_config) {
        if (is_interleaved(*o.memory_config)) {
            p.mc = *o.memory_config;
        } else {
            p.convert_to = *o.memory_config;
        }
    }
    return p;
}
// GCL4 (C3): a 2D shard spec in the call key (its grid, shape and orientation: the accessor's compile-time args)
std::string shard_sig(const MemoryConfig& mc) {
    const auto& ss = *mc.shard_spec();
    std::string r = std::to_string(ss.shape[0]) + "x" + std::to_string(ss.shape[1]) + "o" +
                    std::to_string(int(ss.orientation));
    for (const auto& cr : ss.grid.ranges()) {
        r += ":" + std::to_string(cr.start_coord.x) + "," + std::to_string(cr.start_coord.y) + "-" +
             std::to_string(cr.end_coord.x) + "," + std::to_string(cr.end_coord.y);
    }
    return r;
}
std::string mc_sig(const MemoryConfig& mc) {
    return std::to_string(int(mc.buffer_type())) + "/" + std::to_string(int(mc.memory_layout()));
}

// a persistent output: [..., M, N] in the call's dtype, TILE 32x32, interleaved: written in place through a
// [1, 1, M, N] view of its buffer
std::optional<Tensor> out_view(const CclOpts& o, uint32_t M, uint32_t N, DataType odt) {
    if (!o.output) {
        return std::nullopt;
    }
    const auto& t = *o.output;
    const auto& s = t.logical_shape();
    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < s.rank(); ++i) {
        rows *= s[i];
    }
    if (s.rank() < 2 || s[-1] != N || rows != M || s[-2] % 32 || t.dtype() != odt || !tile32(t) ||
        !is_interleaved(t.memory_config())) {
        throw std::invalid_argument("automatmul: the persistent output must be [..., " + std::to_string(M) + ", " +
                                    std::to_string(N) + "] " + dtype_name(odt) +
                                    " in TILE 32x32, DRAM or L1 interleaved (the call's output spec)");
    }
    const bool flat = s.rank() == 4 && s[0] == 1 && s[1] == 1;
    return flat ? t : ttnn::experimental::view(t, ttnn::Shape({1, 1, M, N}));
}

// a fused bias: [..., 1, N] (every dim but the last 1), TILE 32x32, bf16 / bf8_b / bf4_b / fp32, interleaved
void check_bias(const Tensor& b, uint32_t N) {
    const auto& s = b.logical_shape();
    uint64_t other = 1;
    for (size_t i = 0; i + 1 < s.rank(); ++i) {
        other *= s[i];
    }
    const auto dt = b.dtype();
    if (s.rank() < 1 || s[-1] != N || other != 1 || !tile32(b) || !is_interleaved(b.memory_config()) ||
        !(dt == DataType::BFLOAT16 || dt == DataType::BFLOAT8_B || dt == DataType::BFLOAT4_B ||
          dt == DataType::FLOAT32)) {
        throw std::invalid_argument("automatmul: bias must be [..., 1, " + std::to_string(N) +
                                    "] per die (every other dim 1), bfloat16 / bfloat8_b / bfloat4_b / float32 in "
                                    "TILE 32x32, interleaved");
    }
}

// GCL5 (C9, DESIGN.md 2.76): an addcmul operand per die: [..., M, N] (row_ok: or [..., 1, N] with every other dim 1),
// TILE 32x32, bf16 / bf8_b / bf4_b / fp32, any placement (the kernels read it through its TensorAccessor); returned as
// the call's flat [1, 1, M, N] view (a row as it is: ttnn.addcmul broadcasts it); *row: it is one row
Tensor check_tern(const Tensor& t, uint32_t M, uint32_t N, bool row_ok, const char* name, bool* row = nullptr) {
    const auto& s = t.logical_shape();
    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < s.rank(); ++i) {
        rows *= s[i];
    }
    const auto dt = t.dtype();
    const bool is_row = row_ok && rows == 1 && s.rank() >= 1;
    if (s.rank() < 2 || s[-1] != N || !(rows == M || is_row) || !tile32(t) ||
        !(dt == DataType::BFLOAT16 || dt == DataType::BFLOAT8_B || dt == DataType::BFLOAT4_B ||
          dt == DataType::FLOAT32) ||
        t.storage_type() != StorageType::DEVICE || !t.is_allocated()) {
        throw std::invalid_argument(std::string("automatmul: ") + name + " must be [..., " + std::to_string(M) + ", " +
                                    std::to_string(N) + "]" + (row_ok ? " or [..., 1, " + std::to_string(N) + "]" : "") +
                                    " per die (the output's rows), bfloat16 / bfloat8_b / bfloat4_b / float32 in TILE "
                                    "32x32 on the mesh");
    }
    if (row != nullptr) {
        *row = is_row;
    }
    const bool flat = s.rank() == 4 && s[0] == 1 && s[1] == 1;
    return (is_row || flat) ? t : ttnn::experimental::view(t, ttnn::Shape({1, 1, M, N}));
}

// the gather buffer a caller passes (tt-metal's persistent_output_buffer): [..., >= M rows, n K'] in x's dtype, TILE,
// DRAM interleaved (the gather writes DRAM bank pages)
void check_gbuf(const Tensor& g, uint32_t M, uint32_t width, DataType dt) {
    const auto& s = g.logical_shape();
    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < s.rank(); ++i) {
        rows *= s[i];
    }
    const auto mc = g.memory_config();
    if (s.rank() < 2 || s[-1] != width || rows < M || s[-2] % 32 || g.dtype() != dt || !tile32(g) ||
        mc.buffer_type() != BufferType::DRAM || !is_interleaved(mc)) {
        throw std::invalid_argument("automatmul: the persistent gather buffer must be [..., >= " + std::to_string(M) +
                                    ", " + std::to_string(width) + "] " + dtype_name(dt) +
                                    " in TILE 32x32, DRAM interleaved");
    }
}
}  // namespace

// ------------------------------------------------------------------------------------------------ GCL2: wrapped weights
CollectiveWeightPtr wrap_ag_weight(const Tensor& t, prim::Fidelity fid, uint32_t kbw, std::optional<uint32_t> axis,
                                   bool swiglu) {
    MeshDevice* mesh = t.device();
    if (mesh == nullptr) {
        throw std::invalid_argument("automatmul: the weight must be a device tensor on the mesh");
    }
    auto& ring = mesh_check(mesh, axis);
    if (t.logical_shape().rank() > 2) {
        for (size_t i = 0; i + 2 < t.logical_shape().rank(); ++i) {
            if (t.logical_shape()[i] != 1) {
                throw std::invalid_argument("automatmul: an all-gather weight is [K, N'] per die (leading dims 1)");
            }
        }
    }
    // GCL4 (F22): a SwiGLU weight read in place keeps its gate / up tile pairs adjacent: natural column order (an
    // interleaved weight at Nt % 8 == 0 was read as bank-major strips, computed column b Wb + j = weight column
    // b + 8 j, so the pair fold took two gates or two ups: wrong output, NaN at N' 4352, 294213)
    auto base = wrap_weight(t, fid, false, false, swiglu);
    if (base->tw != 32) {  // NAT8 (DESIGN §2.73): the fused collectives' programs take 32x32 weight tiles
        throw std::invalid_argument("automatmul: a fused collective's weight must be in 32x32 tiles (32x16: DESIGN 2.73)");
    }
    // GCL4 (L1 weight, (b)): an L1-interleaved weight is read in place by the fused AG's 2D in1 sender (tile by tile
    // through its accessor, as the 2D matmul reads one; tt-metal's fused AG takes it, Galaxy 291832 probe ag_w_l1);
    // an L1-sharded one stays refused
    if (base->batch > 1 || (base->l1_banks && t.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) ||
        base->trb) {
        throw std::invalid_argument("automatmul: an all-gather weight is a [K, N'] matrix per die, DRAM or L1 interleaved");
    }
    auto lay = std::make_shared<prim::WeightLayout>(*base);
    lay->cached_hash_ = 0;
    lay->call_cache.reset();
    if (swiglu) {  // tt-metal's fuse_swiglu weight: gate / up tile pairs [g0, u0, g1, u1, ...] per die
        if (lay->N % 64) {
            throw std::invalid_argument("automatmul: a SwiGLU weight's N' must be a multiple of 64 (tile pairs)");
        }
        lay->pairs = true;
        lay->n_half = lay->N / 2;
    }
    const uint32_t Ktl = ag_slice(ring, lay->K, 2);
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "ag";
    cw->layout = lay;
    cw->mesh = mesh;
    cw->mesh_id = mesh->id();
    cw->Ktl = Ktl;
    cw->kbw = ag_kbw(Ktl, kbw);
    cw->ilv = 2;
    cw->axis = ring.axis;
    cw->force_line = line_hook();
    cw->natural = true;
    return cw;
}

CollectiveWeightPtr wrap_rs_weight(const Tensor& t, prim::Fidelity fid, std::optional<uint32_t> axis) {
    MeshDevice* mesh = t.device();
    if (mesh == nullptr) {
        throw std::invalid_argument("automatmul: the weight must be a device tensor on the mesh");
    }
    auto& ring = mesh_check(mesh, axis);
    auto lay = wrap_weight(t, fid, false);
    if (lay->tw != 32) {  // NAT8 (DESIGN §2.73)
        throw std::invalid_argument("automatmul: a fused collective's weight must be in 32x32 tiles (32x16: DESIGN 2.73)");
    }
    if (lay->batch > 1 || lay->l1_banks || lay->trb) {
        throw std::invalid_argument("automatmul: a reduce-scatter weight is a DRAM [K_r, N] matrix per die");
    }
    if (lay->N % (32 * ring.n)) {
        throw std::invalid_argument("automatmul: N = " + std::to_string(lay->N) + " must split into " +
                                    std::to_string(ring.n) + " whole-tile blocks");
    }
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "rs";
    cw->layout = lay;
    cw->mesh = mesh;
    cw->mesh_id = mesh->id();
    cw->Nb = lay->N / ring.n;
    cw->axis = ring.axis;
    cw->force_line = line_hook();
    cw->natural = true;
    return cw;
}

// ------------------------------------------------------------------------------------------------ all_gather_matmul
Tensor all_gather_matmul(
    const Tensor& x_in, CollectiveWeight& w, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir, const CclOpts& o) {
    if (w.kind != "ag") {
        throw std::invalid_argument("automatmul: all_gather_matmul needs an all-gather weight (prepare_ag_weight / "
                                    "wrap_ag_weight)");
    }
    const XFold f = fold_x(x_in);
    const Tensor& x = f.x;
    const uint32_t S = f.M;
    if (f.K != w.Ktl * 32) {
        throw std::invalid_argument("automatmul: x K' = " + std::to_string(f.K) + " does not match the weight's slice " +
                                    std::to_string(w.Ktl * 32));
    }
    MeshDevice* mesh = live_mesh(w, x);
    // CAL (DESIGN §2.57): priced under the weight's mesh's clock model
    const prim::clk::ModelScope clk_scope(w.layout && w.layout->clock ? w.layout->clock->get() : nullptr);
    const Tensor& W = weight_of(w, o);
    const auto& L = *w.layout;
    auto& ring = ring_of(mesh, w.axis, w.force_line);
    const prim::Dt idt = dt_of(x.dtype());
    const DataType odt_t = o.dtype.value_or(x.dtype());  // tt-metal: dtype, else the input's
    const prim::Dt odt = dt_of(odt_t);
    const bool pair = prim::hw::is_pair(ccl::ccl_epi(activation).act);
    if (pair && !L.pairs) {
        throw std::invalid_argument("automatmul: SwiGLU needs a paired weight (swiglu=True at prep / wrap)");
    }
    const uint32_t outN = pair ? L.N / 2 : L.N;
    const uint32_t nch = std::max<uint32_t>(1, o.chunks);  // GCL4 (C8)
    if (nch > 1 && (o.chunk_outs == nullptr || o.output || outN % (32 * nch) || nch > prim::kMaxOutChunks)) {
        throw std::invalid_argument("automatmul: chunks=" + std::to_string(nch) + " must split N' = " +
                                    std::to_string(outN) + " into tile-aligned parts (at most " +
                                    std::to_string(prim::kMaxOutChunks) + ", no persistent output)");
    }
    // GCL4 (F22): a bias with SwiGLU (tt-metal's fused AG takes it: Galaxy 293045 probe, PCC 1.0, the bias added before
    // the gate / up fold): the 2D program fuses the bias before the fold, on the split path (matmul_io) and (F22b) in
    // the fused AG's 2D program, the path priced as any other (the split path alone was 0.99-1.04 x tt at S 2048 on the
    // Galaxy, 295601: its gather is not overlapped). Debug hook SWIGLU_BIAS=0: refused (A / B)
    const bool pair_bias = pair && o.bias.has_value() && prim::debug::get_or("SWIGLU_BIAS", "") != "0";
    if (o.bias) {
        if (pair && !pair_bias) {
            throw std::invalid_argument("automatmul: a bias with the SwiGLU epilogue is not served (the 2D program "
                                        "fuses a bias before a plain activation only)");
        }
        check_bias(*o.bias, L.N);
    }
    // GCL5 (C9, DESIGN.md 2.76): tt-metal's fused addcmul (no activation with it, as tt-metal's op): the 2D programs
    // (FusedAG, the split path's 2D plan) apply it in their kernels; with one the split path's planner offers 2D only
    if (o.tern_a.has_value() != o.tern_b.has_value()) {
        throw std::invalid_argument("automatmul: addcmul_input_tensor1 and addcmul_input_tensor2 go together");
    }
    std::optional<Tern> tern;
    bool tern_row = false;
    if (o.tern_a) {
        if (activation.has_value()) {
            throw std::invalid_argument("automatmul: a fused activation (or SwiGLU) together with the addcmul ternary is "
                                        "not supported (as tt-metal's all_gather_minimal_matmul_async)");
        }
        tern = Tern{check_tern(*o.tern_a, S, outN, false, "addcmul_input_tensor1"),
                                       check_tern(*o.tern_b, S, outN, true, "addcmul_input_tensor2", &tern_row),
                                       o.tern_s};
    }
    // A 2D fabric config whose groups are not fabric neighbour chains (GCL-6; GCL9, DESIGN.md 2.89: a chain runs
    // automatmul's gather on the 2D header, fused or split as priced): tt-metal's all_gather (natural K order), then
    // automatmul's matmul (DESIGN.md 2.52). GCL3 (DESIGN.md 2.55) / GCL7 (DESIGN.md 2.83): a float32 x is gathered
    // by automatmul's store-and-forward gather in 1-tile packets (fused or split, priced) whatever the gather kinds
    const bool x32 = ring.geo.L == 0;
    if (x32 && !w.natural) {
        throw std::invalid_argument(
            "automatmul: under a 2D fabric config x is gathered by ttnn.all_gather in natural K order: pass the weight "
            "as a ttnn tensor (read in place), not prepare_ag_weight's K-permuted copy");
    }
    if (x32 && path && *path == "fused") {
        throw std::invalid_argument("automatmul: a 2D fabric config runs the split path only");
    }
    // GCL4 (C1, AG): x not DRAM interleaved (L1 interleaved, L1 / DRAM sharded: tt-metal's fused AG takes each, GCL4's
    // probes) with a weight read in place: tt-metal's all_gather reads x where it is (natural K order) into G, then
    // automatmul's matmul (was: one to_memory_config copy of x to DRAM before automatmul's gather). A forced fused path,
    // a prepared (K-permuted) weight, or the debug hook CCL_XCONV=1 keep that copy
    const bool xn = !x32 && !x_is_dram(x) && w.natural && !(path && *path == "fused") &&
                    prim::debug::get_or("CCL_XCONV", "") != "1";
    const uint32_t gw = ring.n * w.Ktl * 32;  // the gathered width
    if (o.gather_buffer) {
        check_gbuf(*o.gather_buffer, S, gw, x.dtype());
    }
    const auto place = out_place(o);
    // GCL4 (C3): an L1 output sharded by a 2D shard spec (x not folded) is written by the fused program's writers
    // through its TensorAccessor (as the split path's matmul writes it), not converted after
    uint64_t lead = 1;
    for (auto v : f.lead) {
        lead *= v;
    }
    const bool sh_out = place.convert_to && place.convert_to->buffer_type() == BufferType::L1 &&
                        place.convert_to->shard_spec().has_value() && lead == 1 && !o.output && nch == 1;
    const MemoryConfig out_mc = sh_out ? *place.convert_to : place.mc;
    const bool out_l1 = out_mc.buffer_type() == BufferType::L1;
    auto epi = ccl::ccl_epi(activation, idt, odt, o.bias.has_value(), o.bias ? dt_of(o.bias->dtype()) : prim::Dt::BF16);
    if (tern) {  // GCL5 (C9): priced in both paths (the 2D programs' pass and operand reads)
        epi.tern = tern_row ? 2 : 1;
        epi.tadt = dt_of(tern->a.dtype());
        epi.tbdt = dt_of(tern->b.dtype());
        epi.tern_s1 = tern->s == 1.0f;
    }
    // GCL4 (C8): output chunks written natively by the fused program too (CCL_OCHUNK=1 while it is checked; the split
    // path's native chunks below share the hook): the plans (fused and split prices) under the chunk constraint. Not
    // with SwiGLU, an L1-sharded output, a permuted in-place weight (its output columns scatter over every chunk)
    // (the fused program's chunk writes: their own hook CCL_OCHUNK_FUSED=1, checked apart from the split path's)
    // (not with GCL5's fused addcmul: the combination is unchecked; such a call slices the one output)
    const bool fused_och = nch > 1 && prim::debug::get("CCL_OCHUNK_FUSED") == std::optional<std::string>("1") && !pair &&
                           !sh_out && !L.out_perm && !o.output && !tern;
    if (fused_och) {
        epi.ochunk = (outN / 32) / nch;
    }
    uint32_t out_pb = 0;  // an L1 interleaved output about to be allocated lowers every bank
    if (out_l1 && !o.output) {
        const uint32_t banks = mesh->allocator()->get_num_banks(BufferType::L1);
        out_pb = ((S / 32) * (outN / 32) + banks - 1) / banks * prim::hw::out_tile_bytes(32, odt);
    }
    const auto room = ccl_room(mesh, out_pb);
    const ccl::CclRoomScope room_scope(room);
    // the call key: shape, forced path, hooks, x placement, then GCL2's dtypes, bias, output placement and the
    // caller's gather buffer (its address is baked into the fused programs)
    const auto key = call_key("ag", S, activation, path, x) + ":" + std::to_string(int(x.dtype())) + "/" +
                     std::to_string(int(odt_t)) + "/" + mc_sig(out_mc) + "/" +
                     (sh_out ? shard_sig(out_mc) + "/" : std::string()) +
                     (o.bias ? std::to_string(addr_of(*o.bias)) + "." + std::to_string(int(o.bias->dtype())) : "-") +
                     "/" + (o.gather_buffer ? std::to_string(addr_of(*o.gather_buffer)) : "-") + "/" + room_sig(room) +
                     (fused_och ? "/oc" + std::to_string(nch) : std::string()) +
                     // GCL5 (C9): the addcmul's form, scalar and operand placements (their accessors are compiled in;
                     // their addresses are io slots, patched per call)
                     (tern ? "/t" + std::to_string(epi.tern) + "." + std::to_string(int(tern->a.dtype())) + "." +
                                 std::to_string(int(tern->b.dtype())) + "." + std::to_string(tern->s) + "." +
                                 mc_sig(tern->a.memory_config()) + "." + mc_sig(tern->b.memory_config())
                           : std::string());
    std::shared_ptr<CclCall> ent;
    if (auto it = w.calls.find(key); it != w.calls.end()) {
        ent = it->second;
    } else {  // planned into a local entry: a refused plan (forced path that cannot run) leaves no entry behind
        ent = std::make_shared<CclCall>();
        std::string kind = path.value_or("");
        std::optional<ccl::AgPrice> priced;  // GCL6: the choice's price, reused by plan_fused_ag (priced once)
        if (x32 || xn) {  // (GCL4: an L1 weight and F22b's SwiGLU bias are priced as any other call)
            kind = "split";
        } else if (kind.empty()) {
            const auto geo = cost::geometry(L);
            priced = ccl::price_ag(L, epi, w.Ktl, w.kbw, w.ilv, S, [&](uint32_t M) { return amm_plan(L, epi, M); },
                                   &ring.geo, &geo, out_l1, w.natural);
            kind = ccl::choose_ag(*priced);
        }
        ent->path = kind;
        ent->out_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, S, outN}),
            tt::tt_metal::TensorLayout(odt_t, tt::tt_metal::PageConfig(Layout::TILE), out_mc));
        if (kind == "fused") {
            ent->program = "FusedAG";
            ent->ag = ccl::plan_fused_ag(L, epi, w.kbw, S, ring.geo, cost::geometry(L), out_l1, w.ilv,
                                         priced ? &*priced : nullptr);
        } else {
            ent->program = x32 || xn ? "tt_all_gather" : "AllGather";
        }
        w.calls[key] = ent;
    }
    // FIX-1: the kernels read DRAM interleaved pages (a copy is freed after the launch); GCL4 C1: x itself for xn
    const Tensor xd = xn ? x : x_dram(x);
    struct Free {
        const Tensor& t;
        bool own;
        ~Free() {
            if (own) {
                const_cast<Tensor&>(t).deallocate(true);
            }
        }
    } free_xd{xd, !x_is_dram(x) && !xn};
    const auto user_out = out_view(o, S, outN, odt_t);
    // GCL4 (C8): output chunks the program did not write itself: one ttnn.slice each (recorded in last_info io)
    auto slice_chunks = [&](Tensor y) -> Tensor {
        const uint32_t nc = outN / nch;
        o.chunk_outs->clear();
        const auto mc = place.convert_to.value_or(y.memory_config());
        for (uint32_t c = 0; c < nch; ++c) {
            const ttsl::SmallVector<uint32_t> b{0, 0, 0, c * nc}, e{1, 1, S, (c + 1) * nc}, st{1, 1, 1, 1};
            o.chunk_outs->push_back(unfold(ttnn::slice(y, b, e, st, mc), f));
        }
        y.deallocate(true);
        add_io(L, "ag out: " + std::to_string(nch) + " chunks by ttnn.slice (the program wrote one output)");
        return o.chunk_outs->front();
    };
    auto finish = [&](Tensor y) -> Tensor {  // a non-interleaved memory_config: converted; then the caller's shape
        if (o.output) {
            return *o.output;
        }
        if (nch > 1) {
            return slice_chunks(y);
        }
        if (place.convert_to && !sh_out) {
            Tensor z = ttnn::to_memory_config(y, *place.convert_to);
            y.deallocate(true);
            y = z;
        }
        return unfold(y, f);
    };
    if (ent->path == "fused") {
        // GCL11 (DESIGN.md 2.100): automatmul's own G in 4-tile super-pages where the plan's gather packs it; GCL12
        // (DESIGN.md 2.100): in 2-tile pages where its packets are two page-aligned pairs (gather_pk)
        ccl::AgIo pk_io;
        pk_io.g_internal = !o.gather_buffer.has_value();
        pk_io.nat = w.natural;
        // GCL13 (DESIGN.md 2.109): the gather K block width the plan was priced at (a natural weight's may differ from
        // w.kbw on QB2's ring)
        const uint32_t kbw_c = ent->ag->kbw ? ent->ag->kbw : w.kbw;
        const uint32_t pk = ccl::gather_pk(*ent->ag, ring.geo, pk_io, w.Ktl, kbw_c);
        const uint32_t g_tb = prim::hw::dt_tile_bytes(idt, 32);
        const Tensor G = o.gather_buffer ? *o.gather_buffer
                         : pk          ? buf_pk(mesh, "G/" + std::to_string(int(x.dtype())), pk, (S / 32) * (gw / 32) / pk, g_tb)
                                       : buf(mesh, "G", {1, 1, S, gw}, x.dtype());
        // GCL4 (C8): with output chunks, chunk 0 is the program's output (io 2) and chunks 1.. ride io_of_chunk(c)
        std::vector<Tensor> chunks;
        if (fused_och) {
            ttnn::Shape cs({1, 1, S, outN / nch});
            const tt::tt_metal::TensorSpec cspec(cs, ent->out_spec.tensor_layout());
            for (uint32_t c = 0; c < nch; ++c) {
                chunks.push_back(ttnn::create_device_tensor(cspec, mesh));
            }
        }
        Tensor out = fused_och ? chunks[0] : (user_out ? *user_out : ttnn::create_device_tensor(ent->out_spec, mesh));
        std::vector<uint32_t> addrs{addr_of(xd), addr_of(W), addr_of(out)};
        if (fused_och) {
            addrs.resize(prim::kIoAfterChunks, 0u);
            for (uint32_t c = 1; c < nch; ++c) {
                addrs[prim::io_of_chunk(c)] = addr_of(chunks[c]);
            }
        }
        if (tern) {  // GCL5 (C9): the operands at io kIoTern / + 1 (io_addresses' order)
            addrs.resize(prim::kIoTern, 0u);
            addrs.push_back(addr_of(tern->a));
            addrs.push_back(addr_of(tern->b));
        }
        if (ent->launches.empty()) {
            prim::Epilogue e;
            e.ochunk = epi.ochunk;  // GCL4 (C8)
            e.act = epi.act;
            e.odt = odt;
            e.idt = idt;  // GCL2: the gathered pages' dtype (the in0 CB)
            e.bias = o.bias.has_value();
            e.bdt = epi.bdt;
            ccl::AgIo io{addrs[0], addrs[1], addrs[2], addr_of(G)};
            io.tb = prim::hw::dt_tile_bytes(idt, 32);
            io.nat = w.natural;
            io.g_internal = pk_io.g_internal;  // GCL11 (DESIGN.md 2.100): build_fused_ag packs G under gather_pk
            io.bias = o.bias ? addr_of(*o.bias) : 0;
            io.out_l1 = out_l1;
            io.out_sharded = sh_out;  // GCL4 (C3)
            if (tern) {  // GCL5 (C9)
                e.tern = true;
                e.tern_brow = tern_row;
                e.tadt = epi.tadt;
                e.tbdt = epi.tbdt;
                std::memcpy(&e.tern_sc, &tern->s, sizeof(e.tern_sc));
                io.tern_a = addr_of(tern->a);
                io.tern_b = addr_of(tern->b);
                io.tern_a_ct = accessor_ct(tern->a);
                io.tern_b_ct = accessor_ct(tern->b);
            }
            const auto ls = per_group(
                mesh, ring, kernel_dir, G, out, W,
                [&](const ccl::CclEnv& env) { return ccl::build_fused_ag(L, e, w.Ktl, kbw_c, w.ilv, S, *ent->ag, env, io); },
                o.bias);
            for (const auto& ln : ls) {
                ent->launches.push_back(convert(mesh, ln, addrs, kernel_dir));
            }
        }
        const std::vector<Tensor> rest = fused_och ? std::vector<Tensor>(chunks.begin() + 1, chunks.end())
                                                   : std::vector<Tensor>{};
        for (const auto& ln : ent->launches) {
            run(ln, xd, W, out, rest, tern ? std::optional<Tensor>(tern->a) : std::nullopt,
                tern ? std::optional<Tensor>(tern->b) : std::nullopt);
        }
        if (fused_och) {
            o.chunk_outs->clear();
            for (auto& t : chunks) {
                o.chunk_outs->push_back(unfold(t, f));
            }
            return o.chunk_outs->front();
        }
        return finish(out);
    }
    // split: the gather into G (own kernels; fp32 x: tt-metal's all_gather), then automatmul on the full grid
    // the caller's gather buffer when it holds exactly the call's rows (a [1, 1, M, n K'] view of it); else the op's own
    std::optional<Tensor> g_user;
    if (o.gather_buffer && o.gather_buffer->logical_shape().volume() == uint64_t(S) * gw) {
        const auto& gs = o.gather_buffer->logical_shape();
        const bool flat = gs.rank() == 4 && gs[0] == 1 && gs[1] == 1;
        g_user = flat ? *o.gather_buffer : ttnn::experimental::view(*o.gather_buffer, ttnn::Shape({1, 1, S, gw}));
    }
    Tensor G;
    bool own_g = false;
    if (x32 || xn) {
        G = ttnn::all_gather(xd, 3, ring.axis, ttnn::DRAM_MEMORY_CONFIG, g_user);
        own_g = !g_user.has_value();
    } else {
        G = g_user ? *g_user : buf(mesh, "G", {1, 1, S, gw}, x.dtype());
        if (ent->launches.empty()) {
            auto ln = per_group(mesh, ring, kernel_dir, xd, G, xd, [&](const ccl::CclEnv& env) {
                return std::vector<ccl::CclLaunch>{ccl::build_all_gather(S, w.Ktl * 32, w.kbw, w.ilv, ring.geo.L, env,
                                                                         addr_of(xd), addr_of(G),
                                                                         prim::hw::dt_tile_bytes(idt, 32), w.natural)};
            })[0];
            for (auto& s : ln.slots) {
                s.io = s.io == 1 ? 2 : s.io;  // io [x, g] -> (x, -, g): g is the launch's output
            }
            ent->launches.push_back(convert(mesh, ln, {addr_of(xd), addr_of(xd), addr_of(G)}, kernel_dir));
        }
        run(ent->launches[0], xd, xd, G);
    }
    // GCL4: through matmul_io, as amm.matmul: a bias the picked plan cannot fuse (and the activation after it) is added
    // after the call, and the output placement / dtype go through the same io routes (was matmul(): dropped both)
    // GCL4 hotfix (2026-12-18): the 2D program's chunk writes returned wrong data on QB2 (291947: chunk 0 PCC 0.28-0.76,
    // its bench process killed twice): off until fixed; chunked calls slice the one output (as before C8). Debug hook
    // CCL_OCHUNK=1 runs the native chunk writes (diagnosis only)
    if (nch > 1 && !place.convert_to && !pair && !tern && prim::debug::get("CCL_OCHUNK") == std::optional<std::string>("1")) {
        // (not with GCL5's fused addcmul: chunks + addcmul unchecked; the matmul_io route below slices)
        // GCL4 (C8): the chunks written by the 2D program itself (each core's block into its chunk tensors)
        OutChunks oc;
        oc.n = nch;
        try {
            const auto mc = o.memory_config;
            Tensor y0 = matmul(G, W, w.layout, activation, odt, mc, std::nullopt, split_mm_plan(), kernel_dir, true,
                               o.bias, false, std::nullopt, &oc, false, nullptr, tern);  // (GCL5: the addcmul in the same program)
            (void)y0;
            if (own_g) {
                G.deallocate(true);
            }
            o.chunk_outs->clear();
            for (auto& t : oc.outs) {
                o.chunk_outs->push_back(unfold(t, f));
            }
            return o.chunk_outs->front();
        } catch (const std::invalid_argument&) {  // no 2D plan for the chunks (nothing ran): the route below
        }
    }
    Tensor y = matmul_io(G, W, w.layout, activation, odt_t, o.memory_config, user_out, o.bias, false, split_mm_plan(),
                         kernel_dir, true, std::nullopt, std::nullopt, false, tern);  // (GCL5: the addcmul, C9)
    if (own_g) {
        G.deallocate(true);
    }
    if (xn) {  // GCL4 (C1, AG): recorded on the weight's last call (after the matmul's own record)
        add_io(L, "ag x " + x_sig(x) + ": gathered in place by ttnn.all_gather (no copy), then the matmul");
    }
    if (o.output) {
        return *o.output;
    }
    if (nch > 1) {
        return slice_chunks(y);
    }
    return unfold(y, f);
}

// ------------------------------------------------------------------------------------------------ matmul_reduce_scatter
namespace {
// tt-metal's reduce-scatter of p [1, 1, S, N] over the weight's group. GCL4: out_mc is the output's placement, sharded
// included (C6: tt-metal's RS writes L1 / DRAM sharded outputs itself), and a persistent output `out` is written in
// place (C7: reduce_scatter_minimal_async's persistent output buffers: the intermediate the op would allocate itself,
// then the caller's output). The output dtype is p's (C5: the partials in the output's dtype, as tt-metal's fused RS
// ops: the matmul's dtype is the reduce-scatter's).
Tensor tt_reduce_scatter(const Tensor& p, MeshDevice* mesh, uint32_t L, uint32_t axis, bool ring,
                         const tt::tt_metal::MemoryConfig& out_mc = tt::tt_metal::MemoryConfig{},
                         const std::optional<Tensor>& out = std::nullopt) {
    auto& st = g_rs_sems[mesh->id()];
    if (st.rs.empty()) {  // two sets, alternating per call (tt_transformers' TT_CCL); made on the first call
        const auto g = mesh->compute_with_storage_grid_size();
        const CoreRangeSet crs(CoreRange(CoreCoord{0, 0}, CoreCoord{g.x - 1, g.y - 1}));
        for (int s = 0; s < 2; ++s) {
            std::vector<GlobalSemaphore> v;
            for (int i = 0; i < 3; ++i) {
                v.push_back(ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0));
            }
            st.rs.push_back(v);
            st.bar.push_back(ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0));
        }
    }
    const uint32_t i = st.i;
    st.i ^= 1;
    const tt::tt_metal::MemoryConfig dram{};
    const auto topo = ring ? ttnn::ccl::Topology::Ring : ttnn::ccl::Topology::Linear;
    std::optional<std::vector<Tensor>> bufs;
    std::vector<Tensor> own;  // the intermediates allocated here for a persistent output (the op's own otherwise)
    if (out) {
        // the intermediate(s) the op would allocate itself: the contiguous ring staging pair, else the input-shaped tiled
        // one (doubled on a line)
        if (ring) {
            try {
                own = ttnn::experimental::reduce_scatter_minimal_async_create_intermediate_buffer(p, 3, topo, axis);
            } catch (const std::exception&) {  // (the op uses the tiled layout here: below)
                own.clear();
            }
        }
        if (own.empty()) {
            auto sh = p.padded_shape();
            if (!ring) {
                sh[0] *= 2;
            }
            own.push_back(ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(sh, tt::tt_metal::TensorLayout(p.dtype(), p.tensor_spec().page_config(), dram)),
                mesh));
        }
        std::vector<Tensor> v{own[0], *out};
        if (own.size() > 1) {
            v.push_back(own[1]);
        }
        bufs = v;
    }
    Tensor y = ttnn::experimental::reduce_scatter_minimal_async(p, bufs, 3, st.rs[i], st.bar[i], std::max<uint32_t>(L, 1),
                                                                out ? out->memory_config() : out_mc, dram, topo,
                                                                std::nullopt, axis, 10, 8, 8);
    for (auto& t : own) {
        t.deallocate(true);
    }
    return out ? *out : y;
}
}  // namespace

Tensor matmul_reduce_scatter(
    const Tensor& x_in, CollectiveWeight& w, const std::optional<std::string>& path_in, const std::string& kernel_dir,
    const CclOpts& o) {
    if (w.kind != "rs") {
        throw std::invalid_argument("automatmul: matmul_reduce_scatter needs a reduce-scatter weight (prepare_rs_weight "
                                    "/ wrap_rs_weight)");
    }
    const XFold f = fold_x(x_in);
    const Tensor& x = f.x;
    const uint32_t S = f.M;
    MeshDevice* mesh = live_mesh(w, x);
    // CAL (DESIGN §2.57): priced under the weight's mesh's clock model
    const prim::clk::ModelScope clk_scope(w.layout && w.layout->clock ? w.layout->clock->get() : nullptr);
    const Tensor& W = weight_of(w, o);
    const auto& L = *w.layout;
    if (f.K != L.K) {
        throw std::invalid_argument("automatmul: x K = " + std::to_string(f.K) + " does not match the weight's per-die K " +
                                    std::to_string(L.K));
    }
    auto& ring = ring_of(mesh, w.axis, w.force_line);
    // GCL9 (DESIGN.md 2.89): under a 2D fabric the reduce-scatter stays tt-metal's line RS on one link, as
    // before GCL9 (the gather alone ports to the 2D header)
    const uint32_t rs_L = ring.geo.f2d ? 0 : ring.geo.L;
    const bool rs_ring = ring.geo.ring && !ring.geo.f2d;
    const DataType odt_t = o.dtype.value_or(x.dtype());  // tt-metal: the matmul's dtype, else the input's
    if (o.bias) {
        check_bias(*o.bias, L.N);
    }
    const auto place = out_place(o);
    const auto user_out = out_view(o, S, w.Nb, odt_t);
    // GCL2 (DESIGN.md 2.52): the fused RS programs serve X8's call (bf16 x and output, DRAM interleaved, a prepared
    // weight, no bias); any other option runs the split path (automatmul's matmul with the option, tt-metal's RS)
    const bool plain = x.dtype() == DataType::BFLOAT16 && odt_t == DataType::BFLOAT16 && !o.bias && !w.natural &&
                       !o.memory_config.has_value() && rs_L > 0;  // GCL2: L 0 = a 2D fabric config (GCL-6)
    if (!plain && path_in && *path_in != "split") {
        throw std::invalid_argument("automatmul matmul_reduce_scatter: the " + *path_in +
                                    " path serves bf16 x and output, DRAM interleaved, a prepared weight and no bias");
    }
    // GCL4 (C1): a priced call with x not in DRAM interleaved takes the split path, whose matmul reads L1 / sharded x
    // as it is (the fused programs read DRAM pages and copy x there first, FIX-1; a forced fused path still does)
    const std::optional<std::string> path =
        plain && (path_in || x_is_dram(x)) ? path_in : std::optional<std::string>("split");
    if (!plain || (!path_in && !x_is_dram(x))) {
        // split: automatmul's matmul (through matmul_io), then tt-metal's RS. GCL4: the partials in the output's dtype
        // (C5: bf8_b / bf4_b reduced as tt-metal's fused RS ops reduce them, no typecast after), the output written in
        // its placement (C6) and into the persistent output (C7) by the RS itself
        Tensor p = matmul_io(x, W, w.layout, std::nullopt, odt_t, std::nullopt, std::nullopt, o.bias, false,
                             split_mm_plan(), kernel_dir, true);
        const auto out_mc = place.convert_to.value_or(place.mc);
        Tensor y;
        try {
            y = tt_reduce_scatter(p, mesh, rs_L, ring.axis, rs_ring, out_mc, user_out);
        } catch (const std::exception&) {
            if (!place.convert_to || user_out) {
                throw;
            }
            // a sharded placement tt-metal's RS refuses (its validation runs before anything): DRAM, then converted
            y = tt_reduce_scatter(p, mesh, rs_L, ring.axis, rs_ring, place.mc);
            Tensor z = ttnn::to_memory_config(y, *place.convert_to);
            y.deallocate(true);
            y = z;
            add_io(L, "rs out: interleaved -> " + mc_sig(*place.convert_to) +
                          " (to_memory_config; tt-metal's reduce-scatter does not write this placement)");
        }
        p.deallocate(true);
        if (user_out) {
            return *o.output;
        }
        return unfold(y, f);
    }
    const auto room = ccl_room(mesh);
    const ccl::CclRoomScope room_scope(room);
    const auto key = call_key("rs", S, std::nullopt, path, x) + "/" + room_sig(room);
    std::shared_ptr<CclCall> ent;
    if (auto it = w.calls.find(key); it != w.calls.end()) {
        ent = it->second;
    } else {  // planned into a local entry: a refused plan (forced path that cannot run) leaves no entry behind
        ent = std::make_shared<CclCall>();
        const auto geo = cost::geometry(L);
        std::string kind = path.value_or("");
        if (kind.empty()) {
            const auto epi = ccl::ccl_epi(std::nullopt);
            kind = ccl::choose_rs(
                ccl::rs_prices(L, w.Nb, S, ring.geo, geo, [&](uint32_t M) { return amm_plan(L, epi, M); }));
        }
        ent->path = kind;
        ent->out_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, S, w.Nb}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                       tt::tt_metal::MemoryConfig{}));
        if (kind == "decoupled") {  // the chooser never picks it for a plan FusedRSD cannot take; forced: throws
            ent->program = "FusedRSD";
            ent->rs = ccl::plan_fused_rsd(L, w.Nb, S, ring.geo, geo);
        } else if (kind == "fused") {
            try {  // the single multi-phase program; the 4-program set where the plan needs it
                ent->rs = ccl::plan_fused_rs1(L, w.Nb, S, ring.geo, geo);
                ent->program = "FusedRS1";
            } catch (const std::invalid_argument&) {
                ent->rs = ccl::plan_fused_rs(L, w.Nb, S, ring.geo);
                ent->program = "FusedRS";
            }
        } else {
            ent->program = "split";
        }
        w.calls[key] = ent;
    }
    if (ent->program == "split") {
        Tensor p = matmul_io(x, w.W, w.layout, std::nullopt, DataType::BFLOAT16, std::nullopt, std::nullopt, std::nullopt,
                             false, split_mm_plan(), kernel_dir, true);
        Tensor y = tt_reduce_scatter(p, mesh, rs_L, ring.axis, rs_ring, tt::tt_metal::MemoryConfig{},
                                     user_out);  // GCL4 (C7): a persistent output written in place
        p.deallocate(true);
        if (user_out) {
            return *o.output;
        }
        return unfold(y, f);
    }
    const Tensor xd = x_dram(x);  // FIX-1: program_2d's in0 sender bakes the DRAM bank table (copy freed after)
    struct Free {
        const Tensor& t;
        bool own;
        ~Free() {
            if (own) {
                const_cast<Tensor&>(t).deallocate(true);
            }
        }
    } free_xd{xd, !x_is_dram(x)};
    Tensor out = user_out ? *user_out : ttnn::create_device_tensor(ent->out_spec, mesh);
    const std::vector<uint32_t> addrs{addr_of(xd), addr_of(w.W), addr_of(out)};
    if (ent->launches.empty()) {
        ccl::RsIo io;
        io.x = addrs[0];
        io.w = addrs[1];
        io.out = addrs[2];
        std::vector<ccl::CclLaunch> ls;
        const uint32_t Nb = w.Nb;
        if (ent->program == "FusedRS") {
            const Tensor P0 = buf(mesh, "P0", {1, 1, S, Nb}), P1 = buf(mesh, "P1", {1, 1, S, Nb});
            const Tensor R = buf(mesh, "R", {1, 1, S, Nb});
            io.P = {addr_of(P0), addr_of(P1)};
            io.R = addr_of(R);
            ls = per_group(mesh, ring, kernel_dir, xd, P0, w.W,
                           [&](const ccl::CclEnv& env) { return ccl::build_fused_rs(L, Nb, S, *ent->rs, env, io); });
        } else if (ent->program == "FusedRS1") {
            const uint32_t n = ring.n;  // GCL: n - 1 stacked partials / received partials
            const Tensor P = buf(mesh, "PS3", {1, 1, (n - 1) * S, Nb}), R = buf(mesh, "RS3", {1, 1, (n - 1) * S, Nb});
            io.P = {addr_of(P)};
            io.R = addr_of(R);
            ls = per_group(mesh, ring, kernel_dir, xd, P, w.W,
                           [&](const ccl::CclEnv& env) { return ccl::build_fused_rs1(L, Nb, S, *ent->rs, env, io); });
        } else {
            const uint32_t n = ring.n;
            const Tensor P = buf(mesh, "PD4", {1, 1, n * S, Nb}), R = buf(mesh, "RD3", {1, 1, (n - 1) * S, Nb});
            io.P = {addr_of(P)};
            io.R = addr_of(R);
            ls = per_group(mesh, ring, kernel_dir, xd, P, w.W,
                           [&](const ccl::CclEnv& env) { return ccl::build_fused_rsd(L, Nb, S, *ent->rs, env, io); });
        }
        for (const auto& ln : ls) {
            ent->launches.push_back(convert(mesh, ln, addrs, kernel_dir));
        }
    }
    for (const auto& ln : ent->launches) {
        run(ln, xd, w.W, out);
    }
    return o.output ? *o.output : unfold(out, f);
}

// GCL2: tt-metal's reduce-scatter (reduce_scatter_minimal_async, the split path's) of a matmul output p [..., S, N] over
// the weight's groups: the tt-metal fused RS signatures' second half (automatmul's matmul is the first)
Tensor ccl_tt_rs(const Tensor& p_in, CollectiveWeight& w, const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
                 const std::optional<Tensor>& output, const std::optional<Tensor>& tern_a,
                 const std::optional<Tensor>& tern_b, float tern_s) {
    if (w.kind != "rs") {
        throw std::invalid_argument("automatmul: ccl_tt_rs needs a reduce-scatter weight");
    }
    const XFold f = fold_x(p_in);
    MeshDevice* mesh = live_mesh(w, f.x);
    auto& ring = ring_of(mesh, w.axis, w.force_line);
    // GCL9 (DESIGN.md 2.89): under a 2D fabric the reduce-scatter stays tt-metal's line RS on one link, as
    // before GCL9 (the gather alone ports to the 2D header)
    const uint32_t rs_L = ring.geo.f2d ? 0 : ring.geo.L;
    const bool rs_ring = ring.geo.ring && !ring.geo.f2d;
    if (f.K % (32 * ring.n)) {
        throw std::invalid_argument("automatmul: N = " + std::to_string(f.K) + " must split into " +
                                    std::to_string(ring.n) + " whole-tile blocks");
    }
    CclOpts o;
    o.memory_config = memory_config;
    o.output = output;
    const auto place = out_place(o);
    const auto user_out = out_view(o, f.M, f.K / ring.n, p_in.dtype());
    if (tern_a.has_value() != tern_b.has_value()) {
        throw std::invalid_argument("automatmul: addcmul_input_tensor1 and addcmul_input_tensor2 go together");
    }
    if (tern_a) {
        // GCL5 (C9, DESIGN.md 2.76): out = a + s RS(p) b. a [.., S, N / n], b that or one row, in p's dtype (the RS's
        // scratch CBs are p's format), TILE 32x32
        const uint32_t Nr = f.K / ring.n;
        bool row = false;
        const Tensor ta = check_tern(*tern_a, f.M, Nr, false, "addcmul_input_tensor1");
        const Tensor tb = check_tern(*tern_b, f.M, Nr, true, "addcmul_input_tensor2", &row);
        // native: the ring strided RS with its fused addcmul (rs_tern, tt-metal's MMRS RS step) on a closed ring with
        // the operands in p's dtype, into an interleaved output (DRAM / L1, as asked). A sharded memory_config: written
        // interleaved, then one to_memory_config (beyond tt-metal: its strided RS writer does not build with a sharded
        // output, defect T-8). Off a closed ring (tt-metal's MMRS: Ring only) the RS as below, then one ttnn.addcmul
        // (beyond tt-metal). Operands in another dtype: the same (tt-metal returns wrong data there, T-9; DESIGN.md 2.76)
        const bool conv = place.convert_to.has_value() && !user_out;
        const auto omc = place.mc;
        if (rs_ring && ta.dtype() == f.x.dtype() && tb.dtype() == f.x.dtype()) {
            auto& st = g_rs_sems[mesh->id()];
            if (st.rs.empty()) {
                const auto g = mesh->compute_with_storage_grid_size();
                const CoreRangeSet crs(CoreRange(CoreCoord{0, 0}, CoreCoord{g.x - 1, g.y - 1}));
                for (int s = 0; s < 2; ++s) {
                    std::vector<GlobalSemaphore> v;
                    for (int i = 0; i < 3; ++i) {
                        v.push_back(ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0));
                    }
                    st.rs.push_back(v);
                    st.bar.push_back(ttnn::global_semaphore::create_global_semaphore(mesh, crs, 0));
                }
            }
            const uint32_t si = st.i;
            st.i ^= 1;
            // the strided order's unit block (tt-metal's MMRS passes its matmul's M / N blocks): up to 8 x 8 tiles,
            // N a divisor of the slice's tile columns
            const uint32_t Mt = f.M / 32, Nrt = Nr / 32;
            uint32_t bw = 1;
            for (uint32_t d = 1; d <= 8; ++d) {
                if (Nrt % d == 0) {
                    bw = d;
                }
            }
            const auto r = prim::rs_tern::launch(f.x, user_out, std::max<uint32_t>(rs_L, 1), ring.n, omc,
                                                 st.rs[si], st.bar[si], ring.axis, std::min<uint32_t>(8, Mt), bw, ta, tb,
                                                 tern_s);
            Tensor inter = r.at(0);
            inter.deallocate(true);
            if (user_out) {
                return *output;
            }
            if (conv) {
                Tensor y = r.at(1);
                Tensor z = ttnn::to_memory_config(y, *place.convert_to);
                y.deallocate(true);
                add_io(*w.layout, "rs addcmul out: sharded placement by one to_memory_config (tt-metal's strided RS "
                                  "writer does not build with a sharded output: beyond tt-metal)");
                return unfold(z, f);
            }
            return unfold(r.at(1), f);
        }
        Tensor y0 = ccl_tt_rs(p_in, w, memory_config, std::nullopt);
        const auto& ys = y0.logical_shape();
        const Tensor yv = (ys.rank() == 4 && ys[0] == 1 && ys[1] == 1)
                              ? y0
                              : ttnn::experimental::view(y0, ttnn::Shape({1, 1, f.M, Nr}));
        Tensor z = ttnn::addcmul(ta, yv, tb, tern_s, yv.memory_config(), user_out);
        y0.deallocate(true);
        add_io(*w.layout, "rs addcmul: ttnn.addcmul after the reduce-scatter (" +
                              std::string(!rs_ring ? "not a closed ring: beyond tt-metal's Ring-only MMRS"
                                                         : "operands not in p's dtype") +
                              ")");
        if (user_out) {
            return *output;
        }
        return unfold(z, f);
    }
    // GCL4: the placement (C6) and the persistent output (C7) written by the RS itself
    Tensor y;
    try {
        y = tt_reduce_scatter(f.x, mesh, rs_L, ring.axis, rs_ring, place.convert_to.value_or(place.mc),
                              user_out);
    } catch (const std::exception&) {
        if (!place.convert_to || user_out) {
            throw;
        }
        y = tt_reduce_scatter(f.x, mesh, rs_L, ring.axis, rs_ring, place.mc);
        Tensor z = ttnn::to_memory_config(y, *place.convert_to);
        y.deallocate(true);
        y = z;
    }
    if (user_out) {
        return *output;
    }
    return unfold(y, f);
}

// ------------------------------------------------------------------------------------------------ introspection
std::string ccl_choose(CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
    // CAL (DESIGN §2.57): priced under the weight's mesh's clock model
    const prim::clk::ModelScope clk_scope(w.layout && w.layout->clock ? w.layout->clock->get() : nullptr);
    const auto& L = *w.layout;
    auto& ring = ring_of(w.mesh, w.axis, w.force_line);
    if (ring.geo.L == 0 || (ring.geo.f2d && w.kind != "ag")) {  // GCL2: a 2D fabric config (GCL9: its RS)
        return "split";
    }
    const ccl::CclRoomScope room_scope(ccl_room(w.mesh));
    const auto geo = cost::geometry(L);
    if (w.kind == "ag") {
        const auto epi = ccl::ccl_epi(activation);
        return ccl::choose_ag(ccl::price_ag(L, epi, w.Ktl, w.kbw, w.ilv, S,
                                            [&](uint32_t M) { return amm_plan(L, epi, M); }, &ring.geo, &geo, false,
                                            w.natural));
    }
    const auto epi = ccl::ccl_epi(std::nullopt);
    return ccl::choose_rs(ccl::rs_prices(L, w.Nb, S, ring.geo, geo, [&](uint32_t M) { return amm_plan(L, epi, M); }));
}

std::tuple<uint32_t, bool, uint32_t, uint32_t> ccl_topology(MeshDevice* mesh, uint32_t axis) {
    const auto& r = ring_of(mesh, axis_of(mesh, axis), line_hook());
    return {r.n, r.geo.ring, r.geo.L, r.groups};
}

std::vector<std::pair<std::string, CclCallInfo>> ccl_calls(const CollectiveWeight& w) {
    std::vector<std::pair<std::string, CclCallInfo>> out;
    for (const auto& [k, e] : w.calls) {
        CclCallInfo ci;
        ci.path = e->path;
        ci.program = e->program;
        for (const auto& ln : e->launches) {
            CclLaunchInfo li;
            li.spmd = ln.spmd != nullptr;
            if (ln.spmd) {
                li.core_slots = ln.spmd->core_slots.size();
            }
            for (const auto& sp : ln.keep) {
                li.core_slots += sp->core_slots.size();
            }
            ci.launchers.push_back(li);
        }
        out.emplace_back(k, std::move(ci));
    }
    return out;
}

void ccl_clear_calls(CollectiveWeight& w) { w.calls.clear(); }

std::vector<std::tuple<uint64_t, std::string, std::vector<uint32_t>, Tensor>> ccl_bufs() {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    std::vector<std::tuple<uint64_t, std::string, std::vector<uint32_t>, Tensor>> out;
    for (const auto& [k, t] : g_bufs) {
        out.emplace_back(uint64_t(std::get<0>(k)), std::get<1>(k), std::get<2>(k), t);
    }
    return out;
}

bool ccl_drop_buf(uint64_t mesh, const std::string& name, const std::vector<uint32_t>& shape) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    return g_bufs.erase(std::make_tuple(int(mesh), name, shape)) > 0;
}

}  // namespace ttnn::experimental::automatmul
