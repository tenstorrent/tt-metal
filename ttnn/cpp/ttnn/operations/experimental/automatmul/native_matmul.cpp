// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "native_matmul.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include <unistd.h>  // (environ: the AMM_* switches in an exported plan file's identity)

#include <nlohmann/json.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>
#if __has_include(<tt_metal/impl/version.hpp>)  // USE2: the tree's identity in exported plans (generated at configure)
#include <tt_metal/impl/version.hpp>
#define AMM_TREE_SHA std::string(tt::tt_metal::kGitSha) + (tt::tt_metal::kGitDirty ? "-dirty" : "")
#else
#define AMM_TREE_SHA std::string("unknown")
#endif
#if __has_include(<tt-metalium/mesh/allocator.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/allocator.hpp>
#else
#include <tt-metalium/allocator.hpp>
#endif
#if __has_include(<tt-metalium/memory/buffer/buffer_types.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#else
#include <tt-metalium/buffer_types.hpp>
#endif

#include "automatmul.hpp"
#include "device/amm_hw.hpp"
#include "device/amm_debug.hpp"
#include "device/amm_lock_scheme.hpp"
#include "device/arg_tables.hpp"
#include "device/bands/bands_program.hpp"
#include "device/model/call_path.hpp"
#include "device/model/clock.hpp"
#include "device/model/plan_json.hpp"
#include "die_contour.hpp"
#include "device/l1s/l1s_geometry.hpp"
#include "die_contour.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"

namespace ttnn::experimental::automatmul::native_detail {

namespace prim = ttnn::experimental::prim::automatmul;
namespace cost = prim::cost;

struct Entry {
    std::optional<uint32_t> cb_room;
    bool l1s = false;
    cost::CallPlan call;
    cost::L1sChoice l1s_choice;
};
// (M, th, tile width, in L1, out L1, in sharded, out sharded, activation, output dtype, plan, the preallocated output's
// shape / dtype / tile ("" when allocated by the call): FIX-5; input dtype (NAT); a fused bias and its dtype (NAT);
// the L1-sharded output's geometry (ISR-5))
// (+ NAT-4: transpose_a; + CLK: the pinned clock in GHz, 0 when none, and whether every die is pinned; + CAL: the
// device's contour id, clk::Model::cid)
using Key = std::tuple<uint32_t, uint32_t, uint32_t, bool, bool, bool, bool, std::string, uint8_t, std::string, std::string,
                       uint8_t, bool, uint8_t, std::string, bool, bool, double, bool, uint64_t, uint64_t>;  // (FAB: the
                                                                     // fabric bit; CLK: the pin; CAL: the contour id;
                                                                     // NAT5: in0 window koff << 32 | ktf)
struct Last {
    std::shared_ptr<const Entry> e;
    uint32_t M = 0, th = 32;
    cost::CostEpi epi;
    std::string mlp_mode;  // set by mlp() on the gate / up weight
    std::vector<std::string> io;  // set by matmul_io() after the call
    bool bias_fused = false;      // NAT: the call's bias was added in the kernels
    bool act_after = false;       // NAT13: the call ran without its UNARY activation (the caller applies it)
    bool tern_fused = false;      // GCL5 (C9): the call's addcmul was applied in the kernels
};

}  // namespace ttnn::experimental::automatmul::native_detail

namespace ttnn::experimental::prim::automatmul {
// a weight's planned call signatures (the Python op's w._memo / w._plans, per weight): valid for one generation.
// USE (DESIGN §2.40): bounded, least recently used first out (PLAN_CACHE_MAX)
struct CallCache {
    using Key = ttnn::experimental::automatmul::native_detail::Key;
    using EntryPtr = std::shared_ptr<const ttnn::experimental::automatmul::native_detail::Entry>;
    std::mutex mu;
    uint64_t gen = 0;
    uint64_t fp = 0;       // USE2: the weight layout's plan fingerprint (layout_fp; exported plans are keyed on it)
    std::list<Key> order;  // most recently used first
    std::map<Key, std::pair<EntryPtr, std::list<Key>::iterator>> plans;
    std::optional<ttnn::experimental::automatmul::native_detail::Last> last;
    void clear() {
        plans.clear();
        order.clear();
    }
    EntryPtr find(const Key& k) {  // (touches the entry)
        auto it = plans.find(k);
        if (it == plans.end()) {
            return nullptr;
        }
        order.splice(order.begin(), order, it->second.second);
        return it->second.first;
    }
    // -> the number of entries dropped to stay within the bound
    uint64_t put(const Key& k, EntryPtr e) {
        auto it = plans.find(k);
        if (it != plans.end()) {
            it->second.first = std::move(e);
            order.splice(order.begin(), order, it->second.second);
            return 0;
        }
        order.push_front(k);
        plans.emplace(k, std::make_pair(std::move(e), order.begin()));
        uint64_t dropped = 0;
        while (plans.size() > ttnn::experimental::automatmul::plan_cache_max()) {
            plans.erase(order.back());
            order.pop_back();
            ++dropped;
        }
        return dropped;
    }
};
}  // namespace ttnn::experimental::prim::automatmul

namespace ttnn::experimental::automatmul {

using native_detail::Entry;
using native_detail::Key;
using native_detail::Last;

namespace {

namespace prim = ttnn::experimental::prim::automatmul;
namespace cost = prim::cost;

std::mutex g_mu;
MatmulStats g_stats;
std::atomic<size_t> g_plan_cache_max{PLAN_CACHE_MAX};
// USE2 (DESIGN.md 2.51): every weight layout's call cache (export_plans walks them); the devices logged on first sight
std::vector<std::weak_ptr<prim::CallCache>> g_caches;
std::set<int> g_seen_devices;

void fp_combine(uint64_t& h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }

// USE2: what a plan depends on in a weight layout: its content hash (shape, dtype, strips, grid, NoC coordinates,
// columns, ...; the program-cache key's) and the members the hash leaves out but the planner reads (CLK's act_exact:
// the activation form its epilogue is priced with)
uint64_t layout_fp(const prim::WeightLayout& w) {
    uint64_t h = w.content_hash();
    fp_combine(h, w.num_devices);
    fp_combine(h, w.act_exact);
    for (auto b : w.l1_bank_core) {
        fp_combine(h, b);
    }
    return h;
}

prim::CallCache& cache_of(const prim::WeightLayout& w) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (!w.call_cache) {
        w.call_cache = std::make_shared<prim::CallCache>();
        w.call_cache->fp = layout_fp(w);
        if (g_caches.size() >= 1024) {  // (drop the caches of weights that are gone)
            std::erase_if(g_caches, [](const auto& c) { return c.expired(); });
        }
        g_caches.push_back(w.call_cache);
    }
    return *w.call_cache;
}

// USE2: plans read by import_plans, by (layout fingerprint, key); valid for the generation they were imported in (a
// debug hook, a new die's contour or a pinned clock since then: none is used)
std::mutex g_imp_mu;
std::map<std::pair<uint64_t, Key>, std::shared_ptr<const Entry>> g_imported;
uint64_t g_imported_gen = 0;

std::shared_ptr<const Entry> imported_entry(uint64_t fp, const Key& key) {
    std::lock_guard<std::mutex> lock(g_imp_mu);
    if (g_imported.empty() || g_imported_gen != generation()) {
        return nullptr;
    }
    const auto it = g_imported.find({fp, key});
    return it == g_imported.end() ? nullptr : it->second;
}

// USE2: a conversion route ran (one ttnn op around the call): logged once per kind and process (last_info()["io"]
// lists every call's); views (a batch folded into M) are not conversions
void log_conversions(const std::vector<std::string>& io) {
    static std::mutex mu;
    static std::set<std::string> seen;
    for (const auto& s : io) {
        if (s.find("view)") != std::string::npos) {
            continue;
        }
        std::lock_guard<std::mutex> lock(mu);
        if (seen.size() < 512 && seen.insert(s).second) {
            log_info(tt::LogOp, "automatmul: a converted call (one ttnn op): {} (logged once per kind; "
                     "last_info()['io'] lists each call's)", s);
        }
    }
}

// "gather" | "gather:P=..,cs=..,ks=..,S=.." (_l1s.matmul's experiments) -> overrides; nullopt: not a gather plan
std::optional<std::map<std::string, uint32_t>> gather_overrides(const std::optional<std::string>& f) {
    if (!f.has_value() || f->substr(0, f->find(':')) != "gather") {
        return std::nullopt;
    }
    std::map<std::string, uint32_t> ov;
    const auto c = f->find(':');
    if (c == std::string::npos) {
        return ov;
    }
    std::string rest = f->substr(c + 1);
    size_t at = 0;
    while (at < rest.size()) {
        const auto comma = rest.find(',', at);
        const std::string kv = rest.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        at = comma == std::string::npos ? rest.size() : comma + 1;
        if (kv.empty()) {
            continue;
        }
        const auto eq = kv.find('=');
        if (eq == std::string::npos) {
            throw std::invalid_argument("automatmul: gather plan entry " + kv + " is not name=value");
        }
        ov[kv.substr(0, eq)] = uint32_t(std::stoul(kv.substr(eq + 1)));
    }
    if (ov.count("pr")) {
        throw std::invalid_argument(
            "the pull-relay path ('gather:pr=...') was removed (2026-11-18): it never measured faster than the BANDS "
            "noswap variants (MEAS_dm s10.12-10.18); use plan='gather' or None");
    }
    return ov;
}

bool sharded(const tt::tt_metal::MemoryConfig& mc) {
    return mc.memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

prim::BandsActGroups act_groups(const std::string& a) {
    return a == "aside" ? prim::BandsActGroups::Aside
                        : (a == "split" ? prim::BandsActGroups::Split : prim::BandsActGroups::OneRect);
}

prim::AutomatmulBandsProgramConfig bands_cfg(
    uint32_t P, uint32_t cs, uint32_t ks, uint32_t th, const cost::BandsVariant& v) {
    prim::AutomatmulBandsProgramConfig c;
    c.P = P;
    c.cs = cs;
    c.ks = ks;
    c.tile_h = th;
    c.swap = v.swap;
    c.act = act_groups(v.act);
    c.compact = v.compact;
    c.l1b_kb = v.l1b;
    return c;
}

cost::Force force_of(const std::optional<std::string>& f) {
    if (!f.has_value()) {
        return std::monostate{};
    }
    if (std::regex_match(*f, std::regex(R"(\d+)"))) {
        return uint32_t(std::stoul(*f));
    }
    return *f;
}

// the bytes per L1 bank of an output the call is about to allocate (its CB room is planned below them)
uint32_t pending_out_bytes(
    const Tensor& a, const prim::WeightLayout& w, const cost::CostEpi& epi, uint32_t M, uint32_t th, bool out_l1,
    bool out_sh, bool out_given, const tt::tt_metal::MemoryConfig& omc) {
    auto* dev = a.device();
    uint32_t out_pb = 0;
    if (!out_given && out_l1 && !out_sh) {  // an L1 interleaved output about to be allocated (_cb_room)
        const uint32_t Mt = (M + th - 1) / th;
        const uint32_t out_Nt = prim::hw::is_pair(epi.act) ? w.Nt / 2 : w.Nt;
        const uint32_t banks = dev->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
        out_pb = (Mt * out_Nt + banks - 1) / banks * prim::hw::out_tile_bytes(th, epi.odt);
    }
    if (!out_given && out_sh) {  // NAT: a sharded output about to be allocated (launch: default_out_mc): its shard
        const uint32_t Mt = (M + th - 1) / th;  // lowers every core's L1 bank by its size (lockstep L1 allocator)
        const uint32_t out_Nt = prim::hw::is_pair(epi.act) ? w.Nt / 2 : w.Nt;
        const auto mc = prim::l1s::default_out_mc(a.memory_config(), omc, w.Kt, out_Nt, Mt, th, w.gx, w.gy);
        if (mc.shard_spec().has_value()) {
            const auto& sh = mc.shard_spec()->shape;
            out_pb = ((sh[0] + th - 1) / th) * ((sh[1] + 31) / 32) * prim::hw::out_tile_bytes(th, epi.odt);
        }
    }
    return out_pb;
}

// USE2 (DESIGN.md 2.51): whether the caller's L1 now leaves less CB room than the plan was made in (cb_room: the
// planned room, nullopt for at least both full budgets; now: the room the allocator leaves now). A plan never uses more
// than its room, so a launch failure with the room intact is not a CB clash.
bool room_shrank(const std::optional<uint32_t>& planned, uint32_t now) {
    return planned.has_value() ? now < *planned : cost::call_cb_room(now).has_value();
}

Entry plan_entry(
    const Tensor& a, const prim::WeightLayout& w, const cost::CostEpi& epi, uint32_t M, uint32_t th, bool in_l1,
    bool out_l1, bool in_sh, bool out_sh, bool out_given, const std::optional<std::string>& force,
    const tt::tt_metal::MemoryConfig& omc) {
    const auto ov = gather_overrides(force);
    Entry e;
    e.cb_room = cost::call_cb_room(
        cost::cb_room_from_allocator(a.device(), pending_out_bytes(a, w, epi, M, th, out_l1, out_sh, out_given, omc)));
    // PRVB2 (DESIGN §2.45): the L1-sharded output's shard geometry for its routed writes (cost2d::out_l1_link_cycles,
    // debug hook 2D_OWL1): the given output config, else the one the call allocates; a grid not anchored at (0, 0): none
    uint64_t out_sg = 0;
    if (out_sh && th == 32) {
        const uint32_t Mt = (M + th - 1) / th;
        const uint32_t out_Nt = prim::hw::is_pair(epi.act) ? w.Nt / 2 : w.Nt;
        const auto mc = out_given ? omc : prim::l1s::default_out_mc(a.memory_config(), omc, w.Kt, out_Nt, Mt, th, w.gx, w.gy);
        if (mc.buffer_type() == tt::tt_metal::BufferType::L1 && mc.shard_spec().has_value()) {
            const auto& ss = *mc.shard_spec();
            const auto bb = ss.grid.bounding_box();
            if (bb.start_coord.x == 0 && bb.start_coord.y == 0) {
                out_sg = prim::cost2d::out_sg_pack(ss.shape[0] / 32, ss.shape[1] / 32, uint32_t(bb.end_coord.x + 1),
                                                   ss.orientation == tt::tt_metal::ShardOrientation::COL_MAJOR);
            }
        }
    }
    if (in_sh || out_sh || ov) {  // sharded input or output, or the activation-relay program forced (_l1s.matmul)
        e.l1s = true;
        uint32_t in_mh = 0, in_kw = 0;  // the input's shard in tiles (NAT: the native 2D plan's source pricing)
        if (in_sh) {
            if (const auto g = prim::l1s::shard_geom(a.memory_config(), (M + th - 1) / th, w.Kt, th)) {
                in_mh = g->mh;
                in_kw = g->kw;
            } else if (w.batch > 1 && a.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
                       a.memory_config().shard_spec().has_value()) {
                // NAT-14: a batched activation height-sharded over its batches: the shard's tile rows (the batched
                // price's in0 serving term)
                in_mh = a.memory_config().shard_spec()->shape[0] / th;
                in_kw = w.Kt;
            }
        }
        // R2D2 (DESIGN §2.56, R2D-1): the input's shard grid for the tt in0 senders' routed shard reads
        // (cost2d::in0_l1_link_cycles); a grid not anchored at (0, 0): none
        uint64_t in_sg = 0;
        if (in_sh && th == 32 && a.memory_config().buffer_type() == tt::tt_metal::BufferType::L1 &&
            a.memory_config().shard_spec().has_value()) {
            const auto& ss = *a.memory_config().shard_spec();
            const auto bb = ss.grid.bounding_box();
            if (bb.start_coord.x == 0 && bb.start_coord.y == 0) {
                in_sg = prim::cost2d::out_sg_pack(ss.shape[0] / 32, ss.shape[1] / 32, uint32_t(bb.end_coord.x + 1),
                                                  ss.orientation == tt::tt_metal::ShardOrientation::COL_MAJOR);
            }
        }
        e.l1s_choice = cost::l1s_choice(w, epi, e.cb_room, M, th, in_l1, out_l1, in_sh, out_sh,
                                        !ov && force && *force == "2D", ov ? std::nullopt : force,
                                        ov.value_or(std::map<std::string, uint32_t>{}), ov.has_value(), in_mh, in_kw, out_sg,
                                        in_sg);
    } else {
        e.call = cost::plan_call(w, epi, e.cb_room, M, th, force_of(force), in_l1, out_l1);
    }
    return e;
}

std::vector<prim::Automatmul2DChunk> chunks_of(const cost::PlanC& p) {
    std::vector<prim::Automatmul2DChunk> chunks;
    for (const auto& ch : p.chunks) {
        const auto& c = ch.cfg;
        prim::Automatmul2DChunk k;
        k.Mt = ch.Mt;
        k.Nt = ch.Nt;
        k.mt0 = ch.mt0;
        k.nt0 = ch.nt0;
        k.ibw = c.ibw;
        k.sub_h = c.sh;
        k.sub_w = c.sw;
        k.rem = c.rem;
        k.pcm = c.pcm;
        k.pcn = c.pcn;
        k.l1acc = c.l1acc;
        k.read_ahead = c.read_ahead;
        k.cb_budget = c.budget;
        k.in0_amm = c.in0_amm;
        k.tr = c.tr;
        k.nob = c.nob;
        k.nobw = c.nobw;
        k.bq = c.bq;  // NAT round 3: the batched mode
        k.bg = c.bg;
        k.bl1 = c.bl1;  // NWT-3
        k.natw = c.natw;  // R2D: the in-place weight read in natural column order
        k.hb0 = c.hb0;    // NAT29: block 0 in two half-depth parts
        chunks.push_back(k);
    }
    return chunks;
}

// NAT: the plans that add a bias in their kernels: BANDS, GATHER, 2D, 1D and ROWS (NAT5) (an in-place interleaved
// weight's permuted columns read their bias tiles through the same permutation); not with SwiGLU. NAT6 (R9e): the L1S
// conversion route passes the bias (and the activation after it) to its interleaved call, whose plan fuses it (every
// interleaved family does); that call records whether it did (l1s_route below)
bool bias_fusable(const Entry& e, const std::optional<std::string>& activation) {
    if (prim::hw::is_pair(prim::hw::act_key(activation))) {
        // SwiGLU (GCL4 F22): the 2D program's bias before the fold (matmul_io serves it on a natural-order paired weight;
        // debug hook SWIGLU_BIAS=0: never)
        return prim::debug::get_or("SWIGLU_BIAS", "") != "0" && !e.l1s && e.call.plan.mode == "2D";
    }
    // Debug hook BIAS_NOFUSE (_debug.py): "1" runs every plan without its bias (and activation), matmul_io adds both
    // after: exercises the unfused paths (NAT6: the in-place add into an output_tensor) on plans that fuse
    if (prim::debug::get_or("BIAS_NOFUSE", "") == "1") {
        return false;
    }
    if (e.l1s) {
        return true;  // GATHER / native 2D fuse it; the conversion route's interleaved call does (NAT6)
    }
    const auto& m = e.call.plan.mode;
    return m == "BANDS" || m == "2D" || (m == "1D" && e.call.plan.cfg1d) || m == "ROWS";  // NAT5: ROWS too
}

// GCL5 (C9, DESIGN.md 2.76): the plans that apply a fused addcmul in their kernels: the 2D program (automatmul's in0
// sender, one output block per core), interleaved or the L1S native 2D; the planners offer nothing else with one
bool tern_fusable(const Entry& e) {
    return e.l1s ? (e.l1s_choice.native2d && e.l1s_choice.interleaved.has_value()) : e.call.plan.mode == "2D";
}

Tensor launch(
    const Entry& e, const Tensor& a, const Tensor& w, const std::shared_ptr<const prim::WeightLayout>& layout,
    const std::optional<std::string>& activation_in, prim::Dt odt, const tt::tt_metal::MemoryConfig& omc,
    const std::optional<Tensor>& output, const std::string& kernel_dir, bool arg_tables, uint32_t th,
    const std::optional<std::string>& force, const std::optional<Tensor>& bias_in, bool tra = false, uint32_t koff = 0,
    uint32_t ktf = 0, bool rm = false, const std::optional<Tern>& tern = std::nullopt,
    const std::optional<Tensor>& a2 = std::nullopt) {
    const auto bt = omc.buffer_type();
    // GCL4 (two-tensor input): only the 2D programs read it (the planners offer nothing else; checked by the caller)
    TT_FATAL(!a2.has_value() || tern_fusable(e), "automatmul: internal: a two-tensor input reached a plan without it");
    // NAT: BANDS / GATHER / 2D / 1D fuse a bias (before the activation); any other mode runs without both
    // and the caller adds them after (matmul_io)
    const bool fuse = bias_in.has_value() && bias_fusable(e, activation_in);
    const std::optional<Tensor> bias = fuse ? bias_in : std::nullopt;
    const std::optional<std::string> activation = (bias_in.has_value() && !fuse) ? std::nullopt : activation_in;
    // NAT5: an in0_column_offset window is read only by the interleaved families' programs (never the L1S paths)
    TT_FATAL(!ktf || !e.l1s, "automatmul: in0_column_offset reached the L1S path");
    if (e.l1s) {
        const auto& c = e.l1s_choice;
        if (c.gather) {
            prim::AutomatmulGatherProgramConfig g;
            g.bands = bands_cfg(c.P, c.cs, c.ks, th, c.variant);
            g.s_force = c.s_force;
            return automatmul_gather(a, w, layout, g, activation, odt, omc, e.cb_room, kernel_dir, output,
                                     arg_tables, bias);
        }
        if (c.native2d && c.interleaved) {
            // NAT: the 2D program on the tensors as they are: the sharded input read through the tt in0 sender's
            // TensorAccessor, the output (sharded or interleaved) written through the writers'
            std::optional<Tensor> out = output;
            if (!out) {
                const uint32_t th_ = 32;
                const uint32_t Mt = (a.logical_shape()[-2] + th_ - 1) / th_;
                const bool pair = prim::hw::is_pair(prim::hw::act_key(activation));
                const uint32_t out_Nt = pair ? layout->Nt / 2 : layout->Nt;
                const auto mc = sharded(omc) ? prim::l1s::default_out_mc(a.memory_config(), omc, layout->Kt, out_Nt, Mt,
                                                                         th_, layout->gx, layout->gy)
                                             : omc;
                ttnn::Shape shape = a.logical_shape();
                shape[shape.rank() - 1] = pair ? layout->n_half : layout->N;
                out = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(shape, tt::tt_metal::TensorLayout(data_type_of(odt),
                                                                               tt::tt_metal::PageConfig(
                                                                                   tt::tt_metal::Layout::TILE,
                                                                                   tt::tt_metal::Tile({th_, layout->tw})),
                                                                               mc)),
                    a.device());
            }
            // GCL5 (C9): the fused addcmul's operands and s (fp32 bits) to the 2D program
            uint32_t sc = 0x3f800000u;
            if (tern) {
                std::memcpy(&sc, &tern->s, sizeof(sc));
            }
            return automatmul_2d(a, w, layout, chunks_of(*c.interleaved), activation, odt, bt, e.cb_room, kernel_dir,
                                 out, arg_tables, bias, false, 0, 0, 1, nullptr, false,
                                 tern ? std::optional<Tensor>(tern->a) : std::nullopt,
                                 tern ? std::optional<Tensor>(tern->b) : std::nullopt, sc, a2);
        }
        // prefill-sized M: the interleaved path on a converted input, the output converted back (_l1s.matmul)
        Tensor ai = a;
        if (sharded(a.memory_config())) {
            try {
                ai = ttnn::to_memory_config(a, ttnn::L1_MEMORY_CONFIG);
            } catch (const std::exception&) {  // the shards leave no room for an L1 copy (1 MB per core): via DRAM
                ai = ttnn::to_memory_config(a, ttnn::DRAM_MEMORY_CONFIG);
            }
        }
        // NAT6 (R9e): the bias goes with the interleaved call (fused there, before the activation), not added after
        Tensor yi = matmul(ai, w, layout, activation, odt,
                           sharded(omc) ? std::optional(ttnn::L1_MEMORY_CONFIG) : std::optional(omc), std::nullopt,
                           force && *force == "2D" ? force : std::nullopt, kernel_dir, arg_tables, bias);
        const bool ai_l1 = ai.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
        if (sharded(a.memory_config())) {
            ai.deallocate(true);
        }
        {  // the conversion route's copies, for last_info()["io"] (the inner call recorded itself as the last call)
            auto& cache = cache_of(*layout);
            std::lock_guard<std::mutex> lock(cache.mu);
            if (cache.last) {
                if (sharded(a.memory_config())) {
                    cache.last->io.push_back("route: in0 sharded -> " +
                                             std::string(ai_l1 ? "L1" : "DRAM") +
                                             " interleaved (to_memory_config; the planner's conversion route)");
                }
                if (sharded(omc)) {
                    cache.last->io.push_back("route: out L1 interleaved -> sharded (to_memory_config)");
                }
            }
        }
        if (sharded(omc)) {
            const uint32_t Mt = (a.logical_shape()[-2] + th - 1) / th;
            const uint32_t out_Nt = prim::hw::is_pair(prim::hw::act_key(activation)) ? layout->Nt / 2 : layout->Nt;
            const auto mc = prim::l1s::default_out_mc(a.memory_config(), omc, layout->Kt, out_Nt, Mt, th, layout->gx,
                                                      layout->gy);
            Tensor y = ttnn::to_memory_config(yi, mc);
            yi.deallocate(true);
            if (output.has_value()) {  // a preallocated output: one more copy
                ttnn::copy(y, *output);
                y.deallocate(true);
                return *output;
            }
            return y;
        }
        if (output.has_value()) {
            ttnn::copy(yi, *output);
            yi.deallocate(true);
            return *output;
        }
        return yi;
    }
    const auto& p = e.call.plan;
    // NAT12b / NAT17: a row-major output is planned on 1D / 2D / BANDS / ROWS (CostEpi::rm; 32-row tiles)
    TT_FATAL(!rm || p.mode == "2D" || (p.mode == "1D" && p.cfg1d) || (p.mode == "BANDS" && p.tile_h == 32) ||
                 p.mode == "ROWS",
             "automatmul: a row-major output planned as {}", p.mode);
    if (p.mode == "BANDS") {
        return automatmul_bands(a, w, layout, bands_cfg(p.P, p.cs, p.ks, p.tile_h, *p.variant), activation, odt,
                                bt, e.cb_room, kernel_dir, output, arg_tables, bias, koff, ktf, rm);
    }
    if (p.mode == "2D") {
        // GCL5 (C9): the fused addcmul's operands and s (fp32 bits) to the 2D program
        const bool tf = tern.has_value() && tern_fusable(e);
        uint32_t sc = 0x3f800000u;
        if (tf) {
            std::memcpy(&sc, &tern->s, sizeof(sc));
        }
        return automatmul_2d(a, w, layout, chunks_of(p), activation, odt, bt, e.cb_room, kernel_dir, output, arg_tables,
                             bias, tra, koff, ktf, 1, nullptr, rm, tf ? std::optional<Tensor>(tern->a) : std::nullopt,
                             tf ? std::optional<Tensor>(tern->b) : std::nullopt, sc, a2);
    }
    if (p.mode == "1D" && p.cfg1d) {
        const auto& c = *p.cfg1d;
        prim::Automatmul1DProgramConfig k;
        k.Mt = c.pk ? c.pk_mt : c.Mt;  // PK (DESIGN.md 2.103): the program's Mt counts the tensor's th-row tiles
        k.pk = c.pk;
        k.pcn = c.pcn;
        k.ibw = c.ibw;
        k.sub_h = c.sh;
        k.sub_w = c.sw;
        k.nslot0 = c.nslot0;
        k.nslot1 = c.nslot1;
        k.in0_amm = c.in0_amm;
        k.corner = c.corner;
        k.w_interleaved = c.w_interleaved;
        k.fence_early = c.fence_early;
        k.ded = c.ded;  // FAB
        k.place = c.place == prim::cost1d::Place::Rows
                      ? prim::Placement1D::Rows
                      : (c.place == prim::cost1d::Place::Near ? prim::Placement1D::Near : prim::Placement1D::Blind);
        if (c.geo) {
            k.east_anchor = c.geo->east;
            k.geo_gx = c.geo->gx;
            k.geo_gy = c.geo->gy;
            if (c.geo->phys_x) {
                k.phys_x = *c.geo->phys_x;
            }
        }
        return automatmul_1d(a, w, layout, k, activation, odt, bt, e.cb_room, kernel_dir, output, arg_tables, bias, tra,
                             koff, ktf, rm);
    }
    if (p.mode == "ROWS") {
        return automatmul_rows(a, w, layout, prim::AutomatmulRowsProgramConfig{}, activation, odt, bt, e.cb_room,
                               kernel_dir, output, arg_tables, bias, koff, ktf, rm);
    }
    // USE2: a forced plan that left no program this path builds (user input: std::invalid_argument)
    throw std::invalid_argument("automatmul: plan " + (force ? "'" + *force + "'" : std::string("(priced)")) +
                                " gave mode " + p.mode +
                                ", which has no program for this call; pass plan=None (or another plan)");
}

}  // namespace

// GCL4: open BiasAfterScopes on this thread (a named variable: the unity build's anonymous namespaces collide)
static thread_local int amm_bias_after_depth = 0;
BiasAfterScope::BiasAfterScope() { ++amm_bias_after_depth; }
BiasAfterScope::~BiasAfterScope() { --amm_bias_after_depth; }
// NAT13: open ActAfterScopes on this thread
static thread_local int amm_act_after_depth = 0;
ActAfterScope::ActAfterScope() { ++amm_act_after_depth; }
ActAfterScope::~ActAfterScope() { --amm_act_after_depth; }

Tensor matmul(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const prim::WeightLayout>& layout,
    const std::optional<std::string>& activation,
    prim::Dt odt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<std::string>& force,
    const std::string& kernel_dir,
    bool arg_tables,
    const std::optional<Tensor>& bias,
    bool tra,
    std::optional<uint32_t> in0_column_offset,
    OutChunks* out_chunks,
    bool rm,
    bool* rm_native_out,
    const std::optional<Tern>& tern,
    const std::optional<Tensor>& a2) {
    const auto& shape = a.logical_shape();
    auto refuse = [](const std::string& m) { throw std::invalid_argument("automatmul: " + m); };
    // CAL (DESIGN §2.57): every price of this call under the weight's device's clock model (its contour and pin only)
    const auto mdl = layout->clock ? layout->clock->get() : model_of(a.device());
    const prim::clk::ModelScope clk_scope(mdl);
    if (shape.rank() < 2) {
        refuse("input must be [..., M, K]");
    }
    uint32_t lead = 1;
    for (size_t i = 0; i + 2 < shape.rank(); ++i) {
        lead *= shape[i];
    }
    if (lead != layout->batch) {  // (NAT round 3: a batched weight takes one input batch per matrix)
        refuse(layout->batch > 1 ? "input batch must equal the batched weight's " + std::to_string(layout->batch)
                                 : std::string("leading dims must be 1; fold them into M"));
    }
    // NAT-4 transpose_a: a is [..., K, M] (the 1D / 2D in0 reads swap the tile strides, compute transposes the tiles)
    uint32_t a_K = tra ? shape[-2] : shape[-1];
    // NAT5 in0_column_offset (ttnn.linear's wider-input read, as tt-metal's validate_matmul_in0_column_window): a's K
    // columns [offset, offset + K) of a tile-aligned window of an interleaved TILE a, no transpose_a; read in place (the
    // in0 readers' row stride: a's padded width in tiles, start tile + offset / 32; BANDS / ROWS: astream_out's Kt_in /
    // AMM_IN_KOFF on a natural-K-order weight, the planner keeps a bank-major one on 1D / 2D)
    uint32_t koff = 0, ktf = 0;
    if (in0_column_offset.has_value()) {
        const uint32_t off = *in0_column_offset, Kp = layout->K;
        if (tra || sharded(a.memory_config()) || a.layout() != tt::tt_metal::Layout::TILE || off % 32 != 0 ||
            off + Kp > a.padded_shape()[-1] || a.tensor_spec().tile().get_height() != 32 || layout->batch > 1) {
            refuse("in0_column_offset=" + std::to_string(off) + " needs a tile-aligned window [offset, offset + K = " +
                   std::to_string(off + Kp) + ") inside an interleaved 32x32-tile input of width " +
                   std::to_string(shape[-1]) + ", no transpose_a, one weight matrix (as ttnn.linear)");
        }
        koff = off / 32;
        ktf = a.padded_shape()[-1] / 32;
        a_K = Kp;
    }
    // GCL4 (two-tensor input): a is the K prefix, a2 the K suffix (tt-metal's two-tensor reduce-scatter x); the K they
    // span together is compared below. TILE 32x32 in one dtype, any placement each (interleaved or sharded, L1 or DRAM:
    // the in0 sender's bank walk for two interleaved tensors in one buffer type, else their TensorAccessors), the same
    // leading dims and rows, each on its own padded tiles; one weight matrix; no transpose_a / in0_column_offset /
    // addcmul (matmul_io refuses these first)
    uint32_t kspl = 0;
    if (a2.has_value()) {
        const auto& s2 = a2->logical_shape();
        bool same = s2.rank() == shape.rank() && a2->padded_shape()[-2] == a.padded_shape()[-2];
        for (size_t i = 0; same && i + 1 < shape.rank(); ++i) {
            same = s2[i] == shape[i];
        }
        const auto t1 = a.tensor_spec().tile(), t2 = a2->tensor_spec().tile();
        if (!same || tra || in0_column_offset.has_value() || tern.has_value() || layout->batch > 1 ||
            a.layout() != tt::tt_metal::Layout::TILE || a2->layout() != tt::tt_metal::Layout::TILE ||
            t1.get_height() != 32 || t1.get_width() != 32 || t2.get_height() != 32 || t2.get_width() != 32 ||
            a.dtype() != a2->dtype() || shape[-1] == 0 || s2[-1] == 0) {
            refuse("a two-tensor input (concatenated over K) is read in place as two 32x32-tile tensors in one dtype, "
                   "with the same leading dims and rows (each on its own padded tiles); with one weight matrix, no "
                   "transpose_a, in0_column_offset or fused addcmul");
        }
        kspl = (shape[-1] + 31) / 32;  // (each tensor on its own padded tiles, as tt-metal's fused concat)
        a_K = kspl * 32 + (s2[-1] + 31) / 32 * 32;
        if (kspl >= layout->Kt) {
            refuse("a two-tensor input's first tensor spans the whole K (" + std::to_string(shape[-1]) + ")");
        }
    }
    // NWT: K is compared in whole tiles, as tt-metal's matmul (validate_matmul_matrix_dimensions: Kt of the padded
    // shapes): a logical K that is not a multiple of 32 (gemma4-26B's MoE combine, K = 8) runs on the padded tile, whose
    // padding is zero in both operands as tt-metal assumes. layout->K is the weight's padded K.
    if ((a_K + 31) / 32 * 32 != layout->K) {
        refuse("input K = " + std::to_string(a_K) + " does not match weight K = " + std::to_string(layout->K));
    }
    if (a.layout() != tt::tt_metal::Layout::TILE) {
        refuse("input must be in TILE layout");
    }
    if (tra && (a.tensor_spec().tile().get_height() != 32 || sharded(a.memory_config()) ||
                (memory_config.has_value() && sharded(*memory_config)) ||
                (output.has_value() && sharded(output->memory_config())) || layout->batch > 1)) {
        refuse("transpose_a is read in place on interleaved 32x32-tile inputs with an interleaved output");
    }
    const prim::Dt idt = dt_of(a.dtype());  // bf16 / fp32 / bf8 / bf4 (NAT: unpacked as given)
    const uint32_t M = tra ? shape[-1] : shape[-2];
    const auto tile = a.tensor_spec().tile();
    const uint32_t th = tile.get_height();
    if ((idt == prim::Dt::BF8 || idt == prim::Dt::BF4) && th == 8) {
        refuse("block-float inputs are read in 16x32 / 32x32 tiles only (tt-metal refuses 8x32 too)");
    }
    if ((odt == prim::Dt::BF8 || odt == prim::Dt::BF4) && th == 8) {
        refuse("block-float outputs are written in 16x32 / 32x32 tiles only");
    }
    if (tile.get_width() != 32) {
        refuse("input tile width " + std::to_string(tile.get_width()) + " unsupported (need [8|16|32, 32])");
    }
    const auto omc = output.has_value() ? output->memory_config()
                                        : memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    const bool in_l1 = a.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    const bool out_l1 = omc.buffer_type() == tt::tt_metal::BufferType::L1;
    // (GCL4: a two-tensor input's sharded parts are read in place by the 2D program's own in0 sender through their
    // accessors: planned as interleaved, never the L1S routes)
    const bool in_sh = sharded(a.memory_config()) && kspl == 0, out_sh = sharded(omc);
    if (in_sh && !in_l1) {
        refuse("sharded inputs must be in L1");
    }
    if (out_sh && !out_l1) {
        refuse("sharded outputs must be in L1; for a DRAM-sharded result use an interleaved or L1-sharded output and "
               "ttnn.to_memory_config");
    }
    // NAT8 (DESIGN §2.73): a weight in 32x16 tiles runs the 1D / 2D programs on interleaved 32x32-tile inputs and outputs
    // (the L1S / GATHER programs and the tiny-tile plans are 32-wide); a bias in the output's [32, 16] tiles is fused
    if (layout->tw != 32 && (th != 32 || in_sh || out_sh ||
                             (bias.has_value() && bias->tensor_spec().tile().get_width() != layout->tw))) {
        refuse("a weight in 32x16 tiles takes an interleaved input in 32x32 tiles, an interleaved output and a bias in "
               "32x16 tiles (DESIGN 2.73)");
    }
    // GCL4 (F22): SwiGLU folds adjacent computed columns; an in-place weight read as permuted strips (out_perm) would
    // pair two gates or two ups (wrap_ag_weight reads a SwiGLU weight in natural order; checked here, before planning)
    TT_FATAL(!(activation.has_value() && prim::hw::is_pair(prim::hw::act_key(activation)) && layout->out_perm),
             "automatmul: internal: a SwiGLU weight read with permuted output columns (out_perm {})", layout->out_perm);
    std::string out_sig;
    if (output.has_value()) {  // FIX-5: a preallocated output must be the default output's spec
        const uint32_t out_N = activation.has_value() && prim::hw::is_pair(prim::hw::act_key(activation)) ? layout->n_half
                                                                                                          : layout->N;
        const auto& os = output->logical_shape();
        bool ok = os.rank() == shape.rank() && os[-1] == out_N;
        for (size_t i = 0; ok && i + 1 < shape.rank(); ++i) {
            ok = os[i] == (i + 2 == shape.rank() ? M : shape[i]);  // (NAT-4: M is shape[-1] with transpose_a)
        }
        const auto ot = output->tensor_spec().tile();
        const auto want_dt = data_type_of(odt);
        // (NAT12b: a row-major output_tensor for a row-major call; NAT8: [th, 16] tiles with a 32x16-tile weight)
        const bool lay_ok = rm ? output->layout() == tt::tt_metal::Layout::ROW_MAJOR
                               : (output->layout() == tt::tt_metal::Layout::TILE && ot.get_height() == th &&
                                  ot.get_width() == layout->tw);
        if (!ok || output->dtype() != want_dt || !lay_ok) {
            refuse("output_tensor must be [..., " + std::to_string(M) + ", " + std::to_string(out_N) + "] " +
                   prim::hw::dt_name(odt) + " in TILE layout with [" + std::to_string(th) + ", " +
                   std::to_string(layout->tw) + "] tiles");
        }
        for (size_t i = 0; i < os.rank(); ++i) {
            out_sig += std::to_string(os[i]) + ",";
        }
        out_sig += std::to_string(int(output->dtype())) + "," + std::to_string(ot.get_height());
    }
    cost::CostEpi epi;
    epi.act = prim::hw::act_variant(prim::hw::act_key(activation), odt, layout->act_exact);
    epi.odt = odt;
    epi.idt = idt;
    epi.bias = bias.has_value();
    epi.bdt = bias.has_value() ? dt_of(bias->dtype()) : prim::Dt::BF16;
    epi.tra = tra;  // NAT-4
    epi.coff = ktf != 0;  // NAT5
    epi.rm = rm;          // NAT12b
    if (kspl) {  // GCL4 (two-tensor input): 2D with automatmul's in0 sender, K blocks inside one tensor; keyed
        epi.kspl = kspl;
        // (both placements in the key: buffer type and memory layout of each tensor)
        auto pl = [](const tt::tt_metal::MemoryConfig& m) {
            return std::to_string(int(m.buffer_type())) + "." + std::to_string(int(m.memory_layout()));
        };
        out_sig += "|kspl" + std::to_string(kspl) + "." + pl(a.memory_config()) + "." + pl(a2->memory_config());
    }
    if (tern.has_value()) {  // GCL5 (C9): priced (2D plans only, which apply it in their kernels) and keyed
        epi.tern = tern->brow() ? 2 : 1;
        epi.tadt = dt_of(tern->a.dtype());
        epi.tbdt = dt_of(tern->b.dtype());
        epi.tern_s1 = tern->s == 1.0f;
        out_sig += "|tern" + std::to_string(epi.tern) + "." + std::to_string(int(epi.tadt)) + "." +
                   std::to_string(int(epi.tbdt)) + "." + (epi.tern_s1 ? "1" : "s");
    }
    // GCL4 (C8): output chunks: a 2D plan whose cores' output blocks each sit inside one chunk (the planner's grids)
    const uint32_t nch = out_chunks ? out_chunks->n : 1;
    std::optional<std::string> force_c = force;
    if (nch > 1) {
        if (output.has_value() || in_sh || out_sh || th != 32 || layout->batch > 1 || tra || prim::hw::is_pair(epi.act) ||
            nch > prim::kMaxOutChunks || layout->Nt % nch || (force && *force != "2D") || ktf != 0 || tern.has_value() ||
            kspl != 0) {
            refuse("output chunks are written natively by the 2D program on interleaved 32x32-tile tensors with N in "
                   "whole tiles per chunk (no preallocated output, SwiGLU, transpose_a, fused addcmul or two-tensor "
                   "input)");
        }
        epi.ochunk = layout->Nt / nch;
        out_sig += ";oc" + std::to_string(nch);
        force_c = std::string("2D");
    }
    // ISR-5 (_l1s.matmul w.out_geo): the planner prices an L1-sharded output's writes on their routes to its shard
    // cores, so the geometry the output will have is part of the plan and its key
    std::string og_sig;
    if (out_sh) {
        try {
            const uint32_t Mt = (M + th - 1) / th;
            const uint32_t out_Nt = prim::hw::is_pair(epi.act) ? layout->Nt / 2 : layout->Nt;
            const auto mc = output.has_value() ? omc
                                               : prim::l1s::default_out_mc(a.memory_config(), omc, layout->Kt, out_Nt,
                                                                           Mt, th, layout->gx, layout->gy);
            if (const auto g = prim::l1s::shard_geom(mc, Mt, out_Nt, th)) {
                epi.out_geo = cost::OutGeo{g->mh, g->kw, g->ncol, g->cores};
                og_sig = std::to_string(g->mh) + "," + std::to_string(g->kw) + "," + std::to_string(g->ncol);
                for (const auto& c : g->cores) {
                    og_sig += ";" + std::to_string(c.first) + "," + std::to_string(c.second);
                }
            }
        } catch (const std::exception&) {  // a geometry GATHER cannot write (the conversion route takes it)
            epi.out_geo.reset();
        }
    }
    // USE (DESIGN §2.40): planned and keyed on whole input tiles (plan_rows), not the exact M: M 33 and M 64 share
    // one plan (the programs, keyed on the exact shape, still build per M)
    const uint32_t Mp = plan_rows(M, th);
    // FAB (DESIGN.md 2.41 item 4): the fabric bit, planned and built under it (prim::FabricScope: the split reads' prices,
    // no transposed 2D / swapped BANDS) and part of the plan key
    const bool fab = fabric_enabled(a.device());
    const prim::FabricScope fab_scope(fab);
    // CLK (DESIGN §2.47): the pinned clock the plan is priced at (amm.set_clock / AMM_AICLK_MHZ): a new pin re-plans
    const auto pin = prim::clk::pin();
    const Key key{Mp, th, tile.get_width(), in_l1, out_l1, in_sh, out_sh, activation.value_or(""), uint8_t(odt),
                  force_c.value_or(""), out_sig, uint8_t(idt), bias.has_value(), uint8_t(epi.bdt), og_sig, tra, fab,
                  pin ? pin->f : 0.0, pin ? pin->all : true, prim::clk::model().cid, (uint64_t(koff) << 32) | ktf | (uint64_t(rm) << 63)};
    auto plan_timed = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        auto en = std::make_shared<const Entry>(
            plan_entry(a, *layout, epi, Mp, th, in_l1, out_l1, in_sh, out_sh, output.has_value(), force_c, omc));
        const uint64_t ns = uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        std::lock_guard<std::mutex> g(g_mu);
        g_stats.plan_ns += ns;
        g_stats.plan_max_ns = std::max(g_stats.plan_max_ns, ns);
        return en;
    };
    auto& cache = cache_of(*layout);
    {  // USE2 (DESIGN.md 2.51): the device's store and plan-cache sizes, logged once per device
        bool first = false;
        {
            std::lock_guard<std::mutex> g(g_mu);
            first = g_seen_devices.insert(a.device()->id()).second;
        }
        if (first) {
            auto& st = prim::argtab::Store::of(a.device());
            log_info(tt::LogOp,
                     "automatmul: device {}: argument-table store {} KB of L1 per worker core held ({} KB used, grows "
                     "to 64 KB; amm.release(device) frees it); call plans cached per weight, at most {} signatures "
                     "(least recently used dropped; amm.stats())",
                     a.device()->id(), st.bytes_per_core() / 1024, st.used_bytes_per_core() / 1024, plan_cache_max());
        }
    }
    std::shared_ptr<const Entry> e;
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        {
            std::lock_guard<std::mutex> g(g_mu);
            ++g_stats.calls;
        }
        if (cache.gen != generation()) {  // a debug hook, switch or new die since: re-derive every signature
            cache.clear();
            cache.gen = generation();
        }
        e = cache.find(key);
        if (!e) {
            e = imported_entry(cache.fp, key);  // USE2: a plan read by import_plans (no planning)
            if (e) {
                std::lock_guard<std::mutex> g(g_mu);
                ++g_stats.imported;
            } else {
                {
                    std::lock_guard<std::mutex> g(g_mu);
                    ++g_stats.planned;
                }
                e = plan_timed();
            }
            const uint64_t dropped = cache.put(key, e);
            std::lock_guard<std::mutex> g(g_mu);
            g_stats.evicted += dropped;
        }
        cache.last = Last{e, M, th, epi, {}};  // (an L1S fallback's inner call records itself after this)
    }
    // NAT: the call, and whether its bias was fused (recorded on the weight's last call for matmul_io)
    auto launch_rec = [&](const Entry& en) {
        // GCL4: a bias the plan does not fuse is run without it and without the activation; only a caller that adds
        // both after (matmul_io's BiasAfterScope) may get that (checked before anything runs)
        TT_FATAL(!bias.has_value() || bias_fusable(en, activation) || amm_bias_after_depth > 0,
                 "automatmul: internal: plan {} does not fuse the bias and the caller does not add it after (only "
                 "matmul_io may pass matmul() a bias its plan cannot fuse; route the call through matmul_io)",
                 en.l1s ? std::string("L1S") : en.call.plan.mode);
        // GCL5 (C9): an addcmul only on a plan that applies it (the planners offer no other: never a ttnn.addcmul after)
        TT_FATAL(!tern.has_value() || tern_fusable(en), "automatmul: internal: plan {} does not apply the fused addcmul",
                 en.l1s ? std::string("L1S") : en.call.plan.mode);
        // GCL4 (two-tensor input): only on a 2D plan (the planners offer no other)
        TT_FATAL(!a2.has_value() || tern_fusable(en), "automatmul: internal: plan {} does not read a two-tensor input",
                 en.l1s ? std::string("L1S") : en.call.plan.mode);
        if (nch > 1) {  // GCL4 (C8): the 2D program writes the chunk tensors
            const bool tf = tern.has_value();  // GCL5 (C9): a 2D plan (checked above): it applies the addcmul too
            uint32_t sc = 0x3f800000u;
            if (tf) {
                std::memcpy(&sc, &tern->s, sizeof(sc));
            }
            TT_FATAL(!en.l1s && en.call.plan.mode == "2D", "automatmul: output chunks need a 2D plan (got {})",
                     en.l1s ? std::string("L1S") : en.call.plan.mode);
            Tensor y = automatmul_2d(a, w, layout, chunks_of(en.call.plan), activation, odt, omc.buffer_type(),
                                     en.cb_room, kernel_dir, std::nullopt, arg_tables, bias, false, 0, 0, nch,
                                     &out_chunks->outs, false, tf ? std::optional<Tensor>(tern->a) : std::nullopt,
                                     tf ? std::optional<Tensor>(tern->b) : std::nullopt, sc);  // (GCL5: the addcmul)
            if (bias.has_value() || tern.has_value()) {
                std::lock_guard<std::mutex> lock(cache.mu);
                if (cache.last) {
                    cache.last->bias_fused = bias.has_value();
                    cache.last->tern_fused = tf;  // GCL5 (C9)
                }
            }
            return y;
        }
        const bool rm_native = rm && !en.l1s && !en.call.rm_tiled;  // NAT13: else the tiled route (plan_call)
        if (rm_native_out) {
            *rm_native_out = rm_native;
        }
        // NAT13: a plan priced cheaper with its UNARY activation after the call runs without it (matmul_io only)
        const bool act_after = !en.l1s && en.call.act_after && amm_act_after_depth > 0;
        Tensor y = launch(en, a, w, layout, act_after ? std::nullopt : activation, odt, omc,
                          rm && !rm_native ? std::nullopt : output, kernel_dir, arg_tables, th, force, bias, tra, koff,
                          ktf, rm_native, tern, a2);
        {
            std::lock_guard<std::mutex> lock(cache.mu);
            if (cache.last) {
                cache.last->act_after = act_after;
            }
        }
        // (NAT6: the L1S conversion route's interleaved call recorded its own fusion as the last call: kept)
        const bool l1s_route = en.l1s && !en.l1s_choice.gather && !en.l1s_choice.native2d;
        if ((bias.has_value() || tern.has_value()) && !l1s_route) {
            std::lock_guard<std::mutex> lock(cache.mu);
            if (cache.last) {
                cache.last->bias_fused = bias.has_value() && bias_fusable(en, activation);
                cache.last->tern_fused = tern.has_value() && tern_fusable(en);  // GCL5 (C9)
            }
        }
        return y;
    };
    try {
        return launch_rec(*e);
    } catch (const std::exception&) {
        // USE2 (DESIGN.md 2.51; was a match on the message's "ircular buffer"): the room check through tt-metal's
        // allocator decides. A plan's circular buffers never exceed the room it was planned in, so with that room still
        // free the failure is not a CB clash and propagates; with less room left (the caller's L1 tensors grew into it)
        // the call is planned again for the room left and launched once more.
        const uint32_t now = cost::cb_room_from_allocator(
            a.device(), pending_out_bytes(a, *layout, epi, Mp, th, out_l1, out_sh, output.has_value(), omc));
        if (!room_shrank(e->cb_room, now)) {
            throw;
        }
        log_warning(tt::LogOp,
                    "automatmul: the caller's L1 tensors now reach into the CB room a {} x {} call (M = {}) was "
                    "planned in ({} KB per core; {} KB left): planned again for the room left (amm.stats()['replanned']). "
                    "Allocate long-lived L1 tensors before a signature's first call, or warm it up with them in place",
                    layout->K, layout->N, M, e->cb_room ? *e->cb_room / 1024 : 1400u, now / 1024);
        {
            std::lock_guard<std::mutex> lock(cache.mu);
            {
                std::lock_guard<std::mutex> g(g_mu);
                ++g_stats.replanned;
            }
            e = plan_timed();
            const uint64_t dropped = cache.put(key, e);
            {
                std::lock_guard<std::mutex> g(g_mu);
                g_stats.evicted += dropped;
            }
            cache.last = Last{e, M, th, epi, {}};
        }
        return launch_rec(*e);
    }
}

Tensor mlp(
    const Tensor& a,
    const Tensor& w_gu,
    const std::shared_ptr<const prim::WeightLayout>& layout_gu,
    const Tensor& w_dn,
    const std::shared_ptr<const prim::WeightLayout>& layout_dn,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<std::string>& plan,
    const std::string& kernel_dir,
    bool arg_tables) {
    // USE2 (DESIGN.md 2.51; DROPIN_AUDIT item 22): the input goes through matmul_io's checks and conversions as every
    // automatmul call does. The fused program (plan="fused") reads a bf16 TILE interleaved [1, .., M, K] input with an
    // interleaved output as it is; any other input or output runs the split pair, each half through matmul_io.
    const auto omc = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    const bool fused = plan.has_value() && *plan == "fused";  // FUSED_AUTO off
    const auto& sh = a.logical_shape();
    bool lead1 = sh.rank() >= 2;
    for (size_t i = 0; lead1 && i + 2 < sh.rank(); ++i) {
        lead1 = sh[i] == 1;
    }
    const bool fused_reads = a.is_allocated() && a.storage_type() == StorageType::DEVICE && lead1 &&
                             a.device() == w_gu.device() && sh[-1] == layout_gu->K &&
                             a.dtype() == tt::tt_metal::DataType::BFLOAT16 && a.layout() == tt::tt_metal::Layout::TILE &&
                             a.tensor_spec().tile().get_width() == 32 && !sharded(a.memory_config()) && !sharded(omc);
    if (fused && fused_reads) {
        const uint32_t M = sh[-2];
        const uint32_t th = a.tensor_spec().tile().get_height();
        const bool in_l1 = a.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
        const bool out_l1 = omc.buffer_type() == tt::tt_metal::BufferType::L1;
        const prim::FabricScope fab_scope(fabric_enabled(a.device()));  // FAB: mlp_price under the fabric bit
        // CAL (DESIGN §2.57): mlp_price under the weights' device's clock model
        const prim::clk::ModelScope clk_scope(layout_gu->clock ? layout_gu->clock->get() : model_of(a.device()));
        // the CB room the caller leaves (_cb_room(a, dn, M, th, omc, None): an L1 output about to be allocated)
        uint32_t out_pb = 0;
        if (out_l1) {
            const uint32_t Mt = (M + th - 1) / th;
            const uint32_t banks = a.device()->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
            out_pb = (Mt * layout_dn->Nt + banks - 1) / banks * prim::hw::out_tile_bytes(th, prim::Dt::BF16);
        }
        const auto room = cost::call_cb_room(cost::cb_room_from_allocator(a.device(), out_pb));
        const auto c = cost::mlp_price(*layout_gu, *layout_dn, M, th, in_l1, out_l1, room);
        if (c.fused_us.has_value()) {
            prim::AutomatmulMlpProgramConfig cfg;
            cfg.phase_a = bands_cfg(1, c.csA, 1, th, c.vA);
            cfg.phase_b = bands_cfg(1, c.csB, 1, th, c.vB);
            cfg.room_a = c.roomA;
            cfg.room_b = c.roomB;
            Tensor y = automatmul_mlp(a, w_gu, w_dn, layout_gu, layout_dn, cfg, omc.buffer_type(), kernel_dir,
                                      std::nullopt, arg_tables);
            auto& cache = cache_of(*layout_gu);
            std::lock_guard<std::mutex> lock(cache.mu);
            cache.last = Last{nullptr, M, th, {}, "MLP_FUSED"};
            return y;
        }
    }
    auto last_io = [](const prim::WeightLayout& w) {
        auto& c = cache_of(w);
        std::lock_guard<std::mutex> lock(c.mu);
        return c.last ? c.last->io : std::vector<std::string>{};
    };
    Tensor h = matmul_io(a, w_gu, layout_gu, std::string("swiglu"), tt::tt_metal::DataType::BFLOAT16,
                         ttnn::L1_MEMORY_CONFIG, std::nullopt, std::nullopt, false, std::nullopt, kernel_dir, arg_tables);
    std::vector<std::string> io = last_io(*layout_gu);
    Tensor y = matmul_io(h, w_dn, layout_dn, std::nullopt, tt::tt_metal::DataType::BFLOAT16, omc, std::nullopt,
                         std::nullopt, false, std::nullopt, kernel_dir, arg_tables);
    for (const auto& s : last_io(*layout_dn)) {
        io.push_back("down: " + s);
    }
    h.deallocate(true);
    auto& cache = cache_of(*layout_gu);
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.last = Last{nullptr, uint32_t(y.logical_shape()[-2]), y.tensor_spec().tile().get_height(), {}, "MLP_SPLIT", io};
    return y;
}

bool last_act_after(const prim::WeightLayout& w) {
    auto& cache = cache_of(w);
    std::lock_guard<std::mutex> lock(cache.mu);
    return cache.last && cache.last->act_after;
}

bool Tern::brow() const { return b.logical_shape().volume() == uint64_t(b.logical_shape()[-1]); }

bool last_tern_fused(const prim::WeightLayout& w) {
    auto& cache = cache_of(w);
    std::lock_guard<std::mutex> lock(cache.mu);
    return cache.last && cache.last->tern_fused;
}

bool last_bias_fused(const prim::WeightLayout& w) {
    auto& cache = cache_of(w);
    std::lock_guard<std::mutex> lock(cache.mu);
    return cache.last && cache.last->bias_fused;
}

void share_last(const prim::WeightLayout& from, const prim::WeightLayout& to) {
    std::optional<Last> L;
    {
        auto& c = cache_of(from);
        std::lock_guard<std::mutex> lock(c.mu);
        L = c.last;
    }
    auto& c = cache_of(to);
    std::lock_guard<std::mutex> lock(c.mu);
    c.last = L;
}

void set_last_io(const prim::WeightLayout& w, const std::vector<std::string>& io) {
    auto& cache = cache_of(w);
    std::lock_guard<std::mutex> lock(cache.mu);
    if (cache.last) {  // the adapter's conversions, then the call's own (the L1S conversion route)
        std::vector<std::string> all(io);
        all.insert(all.end(), cache.last->io.begin(), cache.last->io.end());
        cache.last->io = std::move(all);
        log_conversions(cache.last->io);  // USE2: once per kind
    }
}

size_t plan_cache_max() { return g_plan_cache_max.load(); }
void set_plan_cache_max(size_t n) { g_plan_cache_max.store(std::max<size_t>(1, n)); }

MatmulStats matmul_stats() {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_stats;
}

void clear_plans() { bump_generation(); }

std::optional<CallInfo> last_info(const prim::WeightLayout& w) {
    auto& cache = cache_of(w);
    std::optional<Last> L;
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        L = cache.last;
    }
    if (!L) {
        return std::nullopt;
    }
    CallInfo ci;
    ci.io = L->io;
    if (L->e) {  // USE2: the price's terms of the plan that ran (none for GATHER and the fused MLP)
        const Entry& en = *L->e;
        if (!en.l1s) {
            ci.terms = en.call.plan.terms;
        } else if (en.l1s_choice.native2d && en.l1s_choice.interleaved) {
            ci.terms = en.l1s_choice.interleaved->terms;
        }
    }
    if (!L->mlp_mode.empty()) {
        ci.mode = L->mlp_mode;
        return ci;
    }
    const Entry& e = *L->e;
    prim::Epilogue epi;
    epi.act = L->epi.act;
    epi.odt = L->epi.odt;
    epi.idt = L->epi.idt;
    epi.bias = L->epi.bias;
    epi.bdt = L->epi.bdt;
    auto bands = [&](const prim::AutomatmulBandsProgramConfig& c) {
        ci.P = c.P;
        ci.cs = c.cs;
        ci.ks = c.ks;
        ci.tile_h = c.tile_h;
        ci.swap = c.swap;
        ci.compact = c.compact;
        ci.act_groups = c.act == prim::BandsActGroups::Aside ? "aside"
                                                             : (c.act == prim::BandsActGroups::Split ? "split" : "onerect");
        if (const auto g = prim::bands::bands_geom_info(w, epi, L->M, e.cb_room, c)) {
            ci.wslot = g->wslot;
            ci.spill = g->spill;
            ci.m_r = g->m_r;
            ci.kb = g->kb;
            ci.NB = g->NB;
        }
    };
    if (e.l1s && e.l1s_choice.gather) {
        const auto& c = e.l1s_choice;
        ci.mode = "L1S_GATHER";
        ci.s_force = c.s_force;
        bands(bands_cfg(c.P, c.cs, c.ks, L->th, c.variant));
        return ci;
    }
    if (e.l1s) {  // the native 2D plan (NAT), or the converted fallback (whose inner call records itself)
        ci.mode = e.l1s_choice.interleaved ? e.l1s_choice.interleaved->mode : "2D";
        if (e.l1s_choice.native2d && e.l1s_choice.interleaved) {
            ci.t_us = e.l1s_choice.interleaved->t_us;
            ci.chunks = uint32_t(e.l1s_choice.interleaved->chunks.size());
            if (!e.l1s_choice.interleaved->chunks.empty()) {  // NAT-4: the first chunk's configuration (probes)
                const auto& c = e.l1s_choice.interleaved->chunks[0].cfg;
                ci.in0 = c.in0_amm ? "amm" : "tt";
                ci.ibw = c.ibw;
                ci.sub = std::make_pair(c.sh, c.sw);
                ci.pcn = c.pcn;
                ci.cores = c.grid_x * c.grid_y;
                ci.place = std::string(c.tr ? "tr" : "") + "pcm" + std::to_string(c.pcm);
            }
        }
        return ci;
    }
    const auto& p = e.call.plan;
    ci.mode = p.mode;
    ci.t_us = p.t_us;
    if (p.mode == "BANDS") {
        ci.half32 = e.call.half32;
        bands(bands_cfg(p.P, p.cs, p.ks, p.tile_h, *p.variant));
    } else if (p.mode == "2D") {
        ci.chunks = uint32_t(p.chunks.size());
        if (!p.chunks.empty()) {  // NAT-4: the first chunk's configuration (pricing probes)
            const auto& c = p.chunks[0].cfg;
            ci.in0 = c.in0_amm ? "amm" : "tt";
            ci.ibw = c.ibw;
            ci.sub = std::make_pair(c.sh, c.sw);
            ci.pcn = c.pcn;
            ci.cores = c.grid_x * c.grid_y;
            ci.place = std::string(c.tr ? "tr" : "") + "pcm" + std::to_string(c.pcm);
        }
    } else if (p.mode == "1D" && p.cfg1d) {
        const auto& c = *p.cfg1d;
        ci.tile_h = p.tile_h;  // TINY10: the 1D on tiny tiles
        ci.in0 = c.ded ? "ded" : (c.pk ? "pk" + std::to_string(c.pk) : (c.in0_amm ? "amm" : "tt"));  // (FAB: the dedicated in0 sender; PK)
        ci.corner = c.corner;
        ci.place = c.place == prim::cost1d::Place::Rows ? "rows"
                                                        : (c.place == prim::cost1d::Place::Near ? "near" : "blind");
        ci.ibw = c.ibw;
        ci.sub = std::make_pair(c.sh, c.sw);
        ci.pcn = c.pcn;
        ci.cores = c.n;
        ci.w_read = c.w_interleaved ? "interleaved" : "strips";
        ci.fence = c.fence_early ? "early" : "flush";
    }
    return ci;
}

// ------------------------------------------------------------------------------------------------ plan export / import
// USE2 (DESIGN.md 2.51): every planned call signature as JSON, so a deployment loads the plans instead of planning on
// its first calls. A file holds the planning identity it was written under; import_plans refuses a file whose identity
// differs in any field (another tree, firmware, clock contour, debug hooks, AMM_* switches, Galaxy setting), and the
// plans it reads are used only in the generation they were read in. Plans are keyed by (weight-layout fingerprint, call
// key): a call whose signature is not in the file is planned as usual.
namespace {

constexpr const char* PLAN_FORMAT = "automatmul-plans";
constexpr int PLAN_FORMAT_VERSION = 1;

std::string hex64(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
    return b;
}

// the clock contour in use (every (dtype, fidelity) curve's points), hashed
std::string contour_fp() {
    uint64_t h = 0xC0;
    for (const auto& [k, pts] : prim::clk::tdp()) {
        for (char c : k.first + "/" + k.second) {
            fp_combine(h, uint64_t(uint8_t(c)));
        }
        for (const auto& [f, g] : pts) {
            uint64_t bf = 0, bg = 0;
            std::memcpy(&bf, &f, sizeof f);
            std::memcpy(&bg, &g, sizeof g);
            fp_combine(h, bf);
            fp_combine(h, bg);
        }
    }
    return hex64(h);
}

nlohmann::json plan_identity(tt::tt_metal::distributed::MeshDevice* device) {
    new_device(device);  // (the die's contour installed: the identity reads the contour in use)
    // CAL (DESIGN §2.57): the contour in use is the device's own model's
    const prim::clk::ModelScope clk_scope(model_of(device));
    nlohmann::json env = nlohmann::json::object();
    // the AMM_* switches (paths that do not change a plan are left out: kernel / cache directories, the contour file,
    // whose contents the contour fingerprint covers, and the fallback switch)
    static const std::set<std::string> skip{"AMM_KERNEL_DIR", "AMM_CACHE_DIR", "AMM_DIE_CONTOUR", "AMM_FALLBACK"};
    for (char** e = environ; e && *e; ++e) {
        const std::string kv(*e);
        const auto eq = kv.find('=');
        if (kv.rfind("AMM_", 0) == 0 && eq != std::string::npos && !skip.count(kv.substr(0, eq))) {
            env[kv.substr(0, eq)] = kv.substr(eq + 1);
        }
    }
    const auto g = device->compute_with_storage_grid_size();
    return nlohmann::json{{"tree", AMM_TREE_SHA},
                          {"firmware", firmware_version(device).value_or("unknown")},
                          {"grid", std::to_string(g.x) + "x" + std::to_string(g.y)},
                          {"galaxy", galaxy()},
                          {"glx_wlat", cost::wlat_start()},
                          {"contour", contour_fp()},
                          {"debug", prim::debug::key()},
                          {"env", env}};
}

template <size_t I = 0>
void key_to_json(const Key& k, nlohmann::json& out) {
    if constexpr (I < std::tuple_size_v<Key>) {
        out.push_back(std::get<I>(k));
        key_to_json<I + 1>(k, out);
    }
}

template <size_t I = 0>
void key_from_json(const nlohmann::json& j, Key& k) {
    if constexpr (I < std::tuple_size_v<Key>) {
        using T = std::tuple_element_t<I, Key>;
        const auto& v = j.at(I);
        const bool ok = std::is_same_v<T, bool>             ? v.is_boolean()
                        : std::is_same_v<T, std::string>    ? v.is_string()
                        : std::is_floating_point_v<T>       ? v.is_number()
                                                            : v.is_number_integer();
        if (!ok) {
            throw std::invalid_argument("automatmul: plan file: call key element " + std::to_string(I) +
                                        " has the wrong type");
        }
        std::get<I>(k) = v.get<T>();
        key_from_json<I + 1>(j, k);
    }
}

nlohmann::json entry_to_json(uint64_t fp, const Key& key, const Entry& e) {
    nlohmann::json k = nlohmann::json::array();
    key_to_json(key, k);
    return nlohmann::json{{"layout", hex64(fp)},
                          {"key", k},
                          {"cb_room", e.cb_room ? nlohmann::json(*e.cb_room) : nlohmann::json(nullptr)},
                          {"l1s", e.l1s},
                          {"call", cost::plan_json::encode(e.call)},
                          {"l1s_choice", cost::plan_json::encode(e.l1s_choice)}};
}

}  // namespace

std::string export_plans(tt::tt_metal::distributed::MeshDevice* device) {
    const auto id = plan_identity(device);
    const uint64_t gen = generation();
    std::map<std::pair<uint64_t, Key>, std::shared_ptr<const Entry>> all;
    std::vector<std::shared_ptr<prim::CallCache>> caches;
    {
        std::lock_guard<std::mutex> g(g_mu);
        for (const auto& w : g_caches) {
            if (auto c = w.lock()) {
                caches.push_back(std::move(c));
            }
        }
    }
    for (const auto& c : caches) {
        std::lock_guard<std::mutex> lock(c->mu);
        if (c->gen != gen) {
            continue;
        }
        for (const auto& [k, v] : c->plans) {
            all[{c->fp, k}] = v.first;
        }
    }
    {  // plans imported in this generation and not called since are kept too
        std::lock_guard<std::mutex> lock(g_imp_mu);
        if (g_imported_gen == gen) {
            for (const auto& [k, e] : g_imported) {
                all.emplace(k, e);
            }
        }
    }
    nlohmann::json plans = nlohmann::json::array();
    for (const auto& [k, e] : all) {
        plans.push_back(entry_to_json(k.first, k.second, *e));
    }
    return nlohmann::json{{"format", PLAN_FORMAT},
                          {"version", PLAN_FORMAT_VERSION},
                          {"identity", id},
                          {"plans", plans}}
        .dump(1);
}

size_t import_plans(tt::tt_metal::distributed::MeshDevice* device, const std::string& text) {
    auto refuse = [](const std::string& m) { throw std::invalid_argument("automatmul.import_plans: " + m); };
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(text);
    } catch (const std::exception& ex) {
        refuse(std::string("not a JSON plan file (") + ex.what() + ")");
    }
    if (!j.is_object() || j.value("format", std::string()) != PLAN_FORMAT) {
        refuse("not an automatmul plan file (format != \"" + std::string(PLAN_FORMAT) + "\")");
    }
    if (!j.contains("version") || !j["version"].is_number_integer() || j["version"].get<int>() != PLAN_FORMAT_VERSION) {
        refuse("plan file format version " + (j.contains("version") ? j["version"].dump() : std::string("(none)")) +
               ", this tree reads version " + std::to_string(PLAN_FORMAT_VERSION));
    }
    const auto here = plan_identity(device);
    const auto& there = j.contains("identity") ? j["identity"] : nlohmann::json::object();
    std::string diff;
    for (auto it = here.begin(); it != here.end(); ++it) {
        const std::string k = it.key();
        if (!there.contains(k) || there.at(k) != it.value()) {
            diff += "\n  " + k + ": file " + (there.contains(k) ? there.at(k).dump() : std::string("(none)")) +
                    ", here " + it.value().dump();
        }
    }
    if (there.is_object()) {
        for (auto it = there.begin(); it != there.end(); ++it) {
            if (!here.contains(it.key())) {
                diff += "\n  " + it.key() + ": file " + it.value().dump() + ", here (none)";
            }
        }
    }
    if (!diff.empty()) {
        refuse("the file was written under another planning identity; its plans would not be this process's plans. "
               "Differences:" + diff + "\nPlan here (amm.warmup) and export again");
    }
    if (!j.contains("plans") || !j["plans"].is_array()) {
        refuse("no plans array");
    }
    std::map<std::pair<uint64_t, Key>, std::shared_ptr<const Entry>> read;
    for (const auto& p : j["plans"]) {
        if (!p.is_object() || !p.contains("layout") || !p["layout"].is_string() || !p.contains("key") || !p["key"].is_array() ||
            p["key"].size() != std::tuple_size_v<Key>) {
            refuse("a plan without its layout fingerprint or call key (or a key of another length)");
        }
        Key key;
        key_from_json(p["key"], key);
        Entry e;
        const auto& cr = p.value("cb_room", nlohmann::json(nullptr));
        if (!cr.is_null()) {
            if (!cr.is_number_unsigned()) {
                refuse("cb_room is not a number");
            }
            e.cb_room = cr.get<uint32_t>();
        }
        if (!p.contains("l1s") || !p["l1s"].is_boolean() || !p.contains("call") || !p.contains("l1s_choice")) {
            refuse("a plan without l1s / call / l1s_choice");
        }
        e.l1s = p["l1s"].get<bool>();
        e.call = cost::plan_json::decode_call(p["call"]);
        e.l1s_choice = cost::plan_json::decode_l1s(p["l1s_choice"]);
        const uint64_t fp = std::stoull(p["layout"].get<std::string>(), nullptr, 16);
        read[{fp, key}] = std::make_shared<const Entry>(std::move(e));
    }
    std::lock_guard<std::mutex> lock(g_imp_mu);
    if (g_imported_gen != generation()) {
        g_imported.clear();
        g_imported_gen = generation();
    }
    for (auto& [k, e] : read) {
        g_imported[k] = std::move(e);
    }
    return read.size();
}

std::pair<PlanInfo, std::vector<PlanInfo>> plan_info(
    const prim::WeightLayout& w, uint32_t M, std::optional<uint32_t> th, const std::optional<std::string>& force,
    bool in_l1, bool out_l1, const std::optional<std::string>& activation, bool fp32_out,
    std::optional<uint32_t> cb_room) {
    cost::CostEpi epi;
    epi.act = prim::hw::act_key(activation);  // as given (the weight's act; no implementation bits added)
    epi.odt = fp32_out ? prim::Dt::FP32 : prim::Dt::BF16;
    // CAL (DESIGN §2.57): the weight's device's clock model (the default model for a weight without a device)
    const prim::clk::ModelScope clk_scope(w.clock ? w.clock->get() : nullptr);
    cost::Planner pl(w, epi, cb_room);
    const auto [pick, cands] = pl.plan(M, th, force_of(force), in_l1, out_l1);
    auto info = [](const cost::PlanC& p) {
        return PlanInfo{p.mode, p.t_us, p.tile_h, p.Mt, p.blocks, p.P, p.cs, p.ks};
    };
    std::vector<PlanInfo> cs;
    for (const auto& c : cands) {
        cs.push_back(info(c));
    }
    return {info(pick), cs};
}

}  // namespace ttnn::experimental::automatmul
