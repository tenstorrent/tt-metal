// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ccl_ops.hpp"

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
#include "device/arg_tables.hpp"
#include "device/automatmul_device_operation.hpp"
#include "device/ccl/ccl_program.hpp"
#include "device/model/planner.hpp"
#include "native_matmul.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/reduce_scatter_minimal_async.hpp"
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

// _ccl.Ring + eth_channels: the (1, 4) mesh as a ring
struct MeshRing {
    std::vector<tt::tt_fabric::FabricNodeId> nodes;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> links;
    ccl::RingGeo geo;
};

std::mutex g_ccl_mu;
// The per-mesh state below holds device objects (global semaphores, buffers): it lives on the heap and is never
// destroyed, since at process exit its meshes are already closed (destroying their semaphores then crashes), as the
// device objects a Python process holds in module globals are never torn down after the device either.
// keyed by MeshDevice::id() (unique per opened mesh: a closed mesh's pointer is reused by the next one)
std::map<int, std::unique_ptr<MeshRing>>& g_rings = *new std::map<int, std::unique_ptr<MeshRing>>();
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

MeshRing& ring_of(MeshDevice* mesh) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    auto& p = g_rings[mesh->id()];
    if (p) {
        return *p;
    }
    if (galaxy()) {  // GLX: QB2-only for this release (N = 4 is built into the schedules; a Galaxy's TP8 needs N = 8)
        throw std::runtime_error(
            "automatmul fused collectives (all_gather_matmul / matmul_reduce_scatter) run on QB2's (1, 4) ring only; on a "
            "Blackhole Galaxy use ttnn's collectives around automatmul.matmul");
    }
    const auto& shape = mesh->shape();
    TT_FATAL(shape.dims() == 2 && shape[0] == 1 && shape[1] == ccl::N, "automatmul: the fused collectives need the "
             "(1, {}) mesh", ccl::N);
    auto r_ = std::make_unique<MeshRing>();
    for (uint32_t r = 0; r < ccl::N; ++r) {
        r_->nodes.push_back(mesh->get_fabric_node_id(MeshCoordinate(0, r)));
    }
    uint32_t L = 1000;
    for (uint32_t r = 0; r < ccl::N; ++r) {
        for (int d : {1, -1}) {
            const uint32_t o = (r + ccl::N + d) % ccl::N;
            r_->links[{r, o}] = forwarding_links(*mesh, r_->nodes[r], r_->nodes[o]);
            L = std::min<uint32_t>(L, r_->links[{r, o}].size());
        }
    }
    TT_FATAL(L >= 1 && L < 1000, "automatmul: not a ring on this fabric");
    r_->geo.L = L;
    const auto g = mesh->compute_with_storage_grid_size();
    r_->geo.fx = g.x;
    r_->geo.fy = g.y;
    // the Ethernet channel of each (die, dir, link): setup_fabric_connection's first argument on a throw-away program
    for (uint32_t r = 0; r < ccl::N; ++r) {
        for (uint32_t d = 0; d < 2; ++d) {
            const uint32_t o = d == 0 ? (r + 1) % ccl::N : (r + ccl::N - 1) % ccl::N;
            for (uint32_t l = 0; l < L; ++l) {
                tt::tt_metal::ProgramDescriptor seed;
                const auto a = fabric_args(*mesh, r_->nodes[r], r_->nodes[o], r_->links[{r, o}][l], seed, CoreCoord{0, 0});
                r_->geo.eth[{r, d, l}] = int(a.at(0));
            }
        }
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

Tensor buf(MeshDevice* mesh, const std::string& key, const std::vector<uint32_t>& shape) {
    std::lock_guard<std::mutex> lock(g_ccl_mu);
    const auto k = std::make_tuple(mesh->id(), key, shape);
    auto it = g_bufs.find(k);
    if (it == g_bufs.end()) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({shape[0], shape[1], shape[2], shape[3]}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                       tt::tt_metal::MemoryConfig{}));
        it = g_bufs.emplace(k, ttnn::create_device_tensor(spec, mesh)).first;
    }
    return it->second;
}

uint32_t addr_of(const Tensor& t) { return uint32_t(t.mesh_buffer().address()); }

std::vector<uint32_t> accessor_ct(const Tensor& t) {
    return tt::tt_metal::TensorAccessorArgs(*t.buffer()).get_compile_time_args();
}

ccl::CclEnv env_of(MeshDevice* mesh, const std::string& kernel_dir, const Tensor& a, const Tensor& out, const Tensor& w) {
    auto& ring = ring_of(mesh);
    ccl::CclEnv e;
    e.ring = ring.geo;
    e.link_index = [&ring](uint32_t r, uint32_t o, uint32_t link) { return ring.links.at({r, o}).at(link); };
    e.xy = [mesh](const prim::Core& c) {
        const auto v = mesh->worker_core_from_logical_core(CoreCoord{c.first, c.second});
        return std::make_pair(uint32_t(v.x), uint32_t(v.y));
    };
    e.fabric = [mesh, &ring](uint32_t r, uint32_t o, uint32_t li, tt::tt_metal::ProgramDescriptor& pd,
                             const prim::Core& core) {
        return fabric_args(*mesh, ring.nodes[r], ring.nodes[o], li, pd, CoreCoord{core.first, core.second});
    };
    e.sems = [mesh](const std::vector<prim::Core>& cores) { return sems_of(mesh, cores); };
    e.kernel_dir = kernel_dir;
    e.a_accessor_ct = accessor_ct(a);
    e.out_accessor_ct = accessor_ct(out);
    e.w_accessor_ct = accessor_ct(w);
    return e;
}

// one converted launch (_dispatch.MeshLauncher): SPMD if the dies agree after the table conversion, else per die
struct Launch {
    std::shared_ptr<prim::LaunchSpec> spmd;
    std::shared_ptr<prim::MeshLaunchSpec> mesh;
    std::vector<std::shared_ptr<prim::LaunchSpec>> keep;
};

Launch convert(MeshDevice* mesh, ccl::CclLaunch ln, const std::vector<uint32_t>& addrs, const std::string& kernel_dir) {
    {  // GRD: K5 / K6 / K7 on every die's program before launch (DESIGN.md §1.2 K6)
        prim::WeightLayout geo;
        probe_geometry(mesh, geo);
        const auto g = cost::geometry(geo);
        for (const auto& pd : ln.dies) {
            prim::guard::check_program(pd, g, "collective program");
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
        progs.emplace_back(ttnn::MeshCoordinateRange(MeshCoordinate(0, d), MeshCoordinate(0, d)), spec);
    }
    out.mesh = std::make_shared<prim::MeshLaunchSpec>(std::move(progs));
    return out;
}

void run(const Launch& L, const Tensor& a, const Tensor& w, const Tensor& out) {
    if (L.spmd) {
        ttnn::prim::automatmul_launch(a, w, out, *L.spmd);
    } else {
        ttnn::prim::automatmul_mesh_launch(a, w, out, *L.mesh);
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

void mesh_check(MeshDevice* mesh) {
    const auto& shape = mesh->shape();
    if (!(shape.dims() == 2 && shape[0] == 1 && shape[1] == ccl::N)) {
        throw std::invalid_argument("automatmul: the fused collectives need the (1, 4) mesh");
    }
}

uint32_t ag_kbw(uint32_t Ktl, uint32_t kbw) {
    if (Ktl % 2) {
        throw std::invalid_argument("automatmul: K / 4 = " + std::to_string(Ktl * 32) +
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
    return key_of(kind, S, act) + ":" + path.value_or("") + ":" + x_sig(x) + ":" + prim::debug::key();
}

uint32_t rows_of(const Tensor& x) {
    const auto& s = x.logical_shape();
    TT_FATAL(s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] % 32 == 0,
             "automatmul: x must be [1, 1, S, K'] per die with S a multiple of 32");
    const auto tile = x.tensor_spec().tile();
    if (!(x.dtype() == tt::tt_metal::DataType::BFLOAT16 && x.layout() == tt::tt_metal::Layout::TILE &&
          tile.get_height() == 32 && tile.get_width() == 32)) {
        throw std::invalid_argument("automatmul: x must be bfloat16 in TILE layout with 32x32 tiles");
    }
    return s[2];
}

cost::PlanC amm_plan(const prim::WeightLayout& w, const cost::CostEpi& epi, uint32_t S) {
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
std::vector<float> permute_k(const std::vector<float>& w_full, uint32_t r, uint32_t K, uint32_t Nc, uint32_t kbw,
                             uint32_t ilv) {
    TT_FATAL(w_full.size() == size_t(ccl::N) * K * Nc, "automatmul: permute_k needs [4 K, N'] rows");
    const auto order = ccl::ring_order(r);
    std::vector<float> out;
    out.reserve(w_full.size());
    auto rows = [&](uint32_t b, uint32_t r0, uint32_t r1) {  // rows [r0, r1) of slice b
        const size_t at = (size_t(b) * K + r0) * Nc;
        out.insert(out.end(), w_full.begin() + at, w_full.begin() + at + size_t(r1 - r0) * Nc);
    };
    rows(order[0], 0, K);
    if (kbw && ilv == 2) {
        for (uint32_t i = 0; i < K / kbw; ++i) {
            for (uint32_t s : {1u, 2u, 3u}) {
                rows(order[s], i * kbw, (i + 1) * kbw);
            }
        }
    } else if (kbw) {
        for (uint32_t i = 0; i < K / kbw; ++i) {
            rows(order[1], i * kbw, (i + 1) * kbw);
            rows(order[2], i * kbw, (i + 1) * kbw);
        }
        rows(order[3], 0, K);
    } else {
        for (uint32_t s : {1u, 2u, 3u}) {
            rows(order[s], 0, K);
        }
    }
    return out;
}

CollectiveWeightPtr prepare_ag_weight(
    MeshDevice* mesh, const std::vector<std::vector<float>>& per_die, uint32_t K, uint32_t N,
    tt::tt_metal::DataType dtype, prim::Fidelity fid, uint32_t kbw, uint32_t ilv) {
    mesh_check(mesh);
    TT_FATAL(per_die.size() == ccl::N, "automatmul: prepare_ag_weight needs {} per-die weights", ccl::N);
    TT_FATAL(K % (32 * ccl::N) == 0, "automatmul: K = {} must split into {} whole-tile slices", K, ccl::N);
    const uint32_t Ktl = K / ccl::N / 32;
    kbw = ag_kbw(Ktl, kbw);
    std::vector<std::vector<float>> dies;
    for (uint32_t r = 0; r < ccl::N; ++r) {
        dies.push_back(permute_k(per_die[r], r, K / ccl::N, N, kbw * 32, ilv));
    }
    auto [W, layout] = prepare_weight_dies(mesh, dies, K, N, dtype, fid);
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);  // X7: the collectives' tables, while L1 is still empty
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "ag";
    cw->W = W;
    cw->layout = layout;
    cw->mesh = mesh;
    cw->Ktl = Ktl;
    cw->kbw = kbw;
    cw->ilv = ilv;
    return cw;
}

CollectiveWeightPtr prepare_ag_swiglu_weight(
    MeshDevice* mesh, const std::vector<std::vector<float>>& gates, const std::vector<std::vector<float>>& ups,
    uint32_t K, uint32_t n, tt::tt_metal::DataType dtype, prim::Fidelity fid, uint32_t kbw, uint32_t ilv) {
    mesh_check(mesh);
    TT_FATAL(gates.size() == ccl::N && ups.size() == ccl::N, "automatmul: {} per-die gate / up weights", ccl::N);
    TT_FATAL(K % (32 * ccl::N) == 0, "automatmul: K = {} must split into {} whole-tile slices", K, ccl::N);
    const uint32_t Ktl = K / ccl::N / 32;
    kbw = ag_kbw(Ktl, kbw);
    std::vector<std::vector<float>> dies;
    for (uint32_t r = 0; r < ccl::N; ++r) {
        const auto g = permute_k(gates[r], r, K / ccl::N, n, kbw * 32, ilv);
        const auto u = permute_k(ups[r], r, K / ccl::N, n, kbw * 32, ilv);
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
    cw->Ktl = Ktl;
    cw->kbw = kbw;
    cw->ilv = ilv;
    return cw;
}

CollectiveWeightPtr prepare_rs_weight(
    MeshDevice* mesh, const std::vector<std::vector<float>>& per_die, uint32_t K, uint32_t N,
    tt::tt_metal::DataType dtype, prim::Fidelity fid) {
    mesh_check(mesh);
    TT_FATAL(per_die.size() == ccl::N, "automatmul: prepare_rs_weight needs {} per-die weights", ccl::N);
    TT_FATAL(N % (64 * ccl::N) == 0, "automatmul: N = {} must split into {} blocks of whole-tile halves", N, ccl::N);
    // natural column order: each step's program reads its two half blocks in place (step_runs), so the same weight
    // also serves a plain automatmul matmul (the split path)
    auto [W, layout] = prepare_weight_dies(mesh, per_die, K, N, dtype, fid);
    prim::argtab::Store::of(mesh).reserve(ARENA_CCL_KB);
    auto cw = std::make_shared<CollectiveWeight>();
    cw->kind = "rs";
    cw->W = W;
    cw->layout = layout;
    cw->mesh = mesh;
    cw->Nb = N / ccl::N;
    return cw;
}

// ------------------------------------------------------------------------------------------------ prices
std::vector<std::pair<std::string, double>> ccl_prices(
    CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
    const auto& L = *w.layout;
    if (w.kind == "ag") {
        const auto epi = ccl::ccl_epi(activation);
        auto& ring = ring_of(w.mesh);
        const auto geo = cost::geometry(L);
        const auto p = ccl::price_ag(L, epi, w.Ktl, w.kbw, w.ilv, S, [&](uint32_t M) { return amm_plan(L, epi, M); },
                                     &ring.geo, &geo);
        if (!p.planned) {
            return {{"fused", p.fused}, {"split", p.split}, {"gather", p.gather}};
        }
        return {{"fused", p.fused}, {"split", p.split},       {"gather", p.gather}, {"stall", p.stall},
                {"amm_full", p.amm_full}, {"amm_grid", p.amm_grid}, {"clk", p.clk}};
    }
    auto& ring = ring_of(w.mesh);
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

// ------------------------------------------------------------------------------------------------ all_gather_matmul
Tensor all_gather_matmul(
    const Tensor& x, CollectiveWeight& w, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir) {
    TT_FATAL(w.kind == "ag", "automatmul: all_gather_matmul needs prepare_ag_weight's weight");
    const uint32_t S = rows_of(x);
    TT_FATAL(x.logical_shape()[3] == w.Ktl * 32, "automatmul: x K = {} does not match the weight's slice {}",
             x.logical_shape()[3], w.Ktl * 32);
    MeshDevice* mesh = w.mesh;
    const auto& L = *w.layout;
    const auto key = call_key("ag", S, activation, path, x);
    std::shared_ptr<CclCall> ent;
    if (auto it = w.calls.find(key); it != w.calls.end()) {
        ent = it->second;
    } else {  // planned into a local entry: a refused plan (forced path that cannot run) leaves no entry behind
        ent = std::make_shared<CclCall>();
        const auto epi = ccl::ccl_epi(activation);
        std::string kind = path.value_or("");
        if (kind.empty()) {
            const auto geo = cost::geometry(L);
            kind = ccl::choose_ag(ccl::price_ag(L, epi, w.Ktl, w.kbw, w.ilv, S,
                                                [&](uint32_t M) { return amm_plan(L, epi, M); }, &ring_of(mesh).geo,
                                                &geo));
        }
        ent->path = kind;
        const uint32_t outN = prim::hw::is_pair(epi.act) ? L.N / 2 : L.N;
        ent->out_spec = tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, S, outN}),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                                       tt::tt_metal::MemoryConfig{}));
        if (kind == "fused") {
            ent->program = "FusedAG";
            ent->ag = ccl::plan_fused_ag(L, epi, w.kbw, S, ring_of(mesh).geo, cost::geometry(L));
        } else {
            ent->program = "AllGather";
        }
        w.calls[key] = ent;
    }
    const Tensor G = buf(mesh, "G", {1, 1, S, 4 * w.Ktl * 32});
    const Tensor xd = x_dram(x);  // FIX-1: the kernels read DRAM interleaved pages (a copy is freed after the launch)
    struct Free {
        const Tensor& t;
        bool own;
        ~Free() {
            if (own) {
                const_cast<Tensor&>(t).deallocate(true);
            }
        }
    } free_xd{xd, !x_is_dram(x)};
    if (ent->path == "fused") {
        Tensor out = ttnn::create_device_tensor(ent->out_spec, mesh);
        const std::vector<uint32_t> addrs{addr_of(xd), addr_of(w.W), addr_of(out)};
        if (ent->launches.empty()) {
            const auto env = env_of(mesh, kernel_dir, G, out, w.W);
            prim::Epilogue e;
            e.act = ccl::ccl_epi(activation).act;
            e.fp32_out = false;
            const auto ls = ccl::build_fused_ag(L, e, w.Ktl, w.kbw, w.ilv, S, *ent->ag, env,
                                                ccl::AgIo{addrs[0], addrs[1], addrs[2], addr_of(G)});
            for (const auto& ln : ls) {
                ent->launches.push_back(convert(mesh, ln, addrs, kernel_dir));
            }
        }
        for (const auto& ln : ent->launches) {
            run(ln, xd, w.W, out);
        }
        return out;
    }
    // split: own gather into G, then automatmul on the full grid
    if (ent->launches.empty()) {
        const auto env = env_of(mesh, kernel_dir, xd, G, xd);
        auto ln = ccl::build_all_gather(S, w.Ktl * 32, w.kbw, w.ilv, ring_of(mesh).geo.L, env, addr_of(xd), addr_of(G));
        for (auto& s : ln.slots) {
            s.io = s.io == 1 ? 2 : s.io;  // io [x, g] -> (x, -, g): g is the launch's output
        }
        ent->launches.push_back(convert(mesh, ln, {addr_of(xd), addr_of(xd), addr_of(G)}, kernel_dir));
    }
    run(ent->launches[0], xd, xd, G);
    return matmul(G, w.W, w.layout, activation, false, std::nullopt, std::nullopt, std::nullopt, kernel_dir, true);
}

// ------------------------------------------------------------------------------------------------ matmul_reduce_scatter
namespace {
Tensor tt_reduce_scatter(const Tensor& p, MeshDevice* mesh, uint32_t L) {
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
    return ttnn::experimental::reduce_scatter_minimal_async(
        p, std::nullopt, 3, st.rs[i], st.bar[i], L, dram, dram, ttnn::ccl::Topology::Ring, std::nullopt, 1, 10, 8, 8);
}
}  // namespace

Tensor matmul_reduce_scatter(
    const Tensor& x, CollectiveWeight& w, const std::optional<std::string>& path, const std::string& kernel_dir) {
    TT_FATAL(w.kind == "rs", "automatmul: matmul_reduce_scatter needs prepare_rs_weight's weight");
    const uint32_t S = rows_of(x);
    MeshDevice* mesh = w.mesh;
    const auto& L = *w.layout;
    if (x.logical_shape()[3] != L.K) {
        throw std::invalid_argument("automatmul: x K = " + std::to_string(x.logical_shape()[3]) +
                                    " does not match the weight's per-die K " + std::to_string(L.K));
    }
    auto& ring = ring_of(mesh);
    const auto key = call_key("rs", S, std::nullopt, path, x);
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
        Tensor p = matmul(x, w.W, w.layout, std::nullopt, false, std::nullopt, std::nullopt, std::nullopt, kernel_dir, true);
        Tensor y = tt_reduce_scatter(p, mesh, ring.geo.L);
        p.deallocate(true);
        return y;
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
    Tensor out = ttnn::create_device_tensor(ent->out_spec, mesh);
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
            const auto env = env_of(mesh, kernel_dir, xd, P0, w.W);
            ls = ccl::build_fused_rs(L, Nb, S, *ent->rs, env, io);
        } else if (ent->program == "FusedRS1") {
            const Tensor P = buf(mesh, "PS3", {1, 1, 3 * S, Nb}), R = buf(mesh, "RS3", {1, 1, 3 * S, Nb});
            io.P = {addr_of(P)};
            io.R = addr_of(R);
            const auto env = env_of(mesh, kernel_dir, xd, P, w.W);
            ls = ccl::build_fused_rs1(L, Nb, S, *ent->rs, env, io);
        } else {
            const Tensor P = buf(mesh, "PD4", {1, 1, 4 * S, Nb}), R = buf(mesh, "RD3", {1, 1, 3 * S, Nb});
            io.P = {addr_of(P)};
            io.R = addr_of(R);
            const auto env = env_of(mesh, kernel_dir, xd, P, w.W);
            ls = ccl::build_fused_rsd(L, Nb, S, *ent->rs, env, io);
        }
        for (const auto& ln : ls) {
            ent->launches.push_back(convert(mesh, ln, addrs, kernel_dir));
        }
    }
    for (const auto& ln : ent->launches) {
        run(ln, xd, w.W, out);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ introspection
std::string ccl_choose(CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation) {
    const auto& L = *w.layout;
    auto& ring = ring_of(w.mesh);
    const auto geo = cost::geometry(L);
    if (w.kind == "ag") {
        const auto epi = ccl::ccl_epi(activation);
        return ccl::choose_ag(ccl::price_ag(L, epi, w.Ktl, w.kbw, w.ilv, S,
                                            [&](uint32_t M) { return amm_plan(L, epi, M); }, &ring.geo, &geo));
    }
    const auto epi = ccl::ccl_epi(std::nullopt);
    return ccl::choose_rs(ccl::rs_prices(L, w.Nb, S, ring.geo, geo, [&](uint32_t M) { return amm_plan(L, epi, M); }));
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
